//! Official 0.85B DFly2.1 speculative drafter for Hy4.1-flash.
//!
//! Zero-dependency Safetensors reader (memory-mapped BF16 weights), on-load
//! Q4_K quantization + Tensor-Core repacking of the large 2D linear matrices
//! (so the whole drafter fits in ~0.6 GiB VRAM and reuses the repacked SM86
//! GEMV/GEMM kernels; small `cols % 256 != 0` synthetic shapes fall back to
//! Q8_0), and the exact DFly2.1 block-8 forward: 5-layer MLA sharing the target's latent KV caches,
//! MTP fusion (`enorm`/`hnorm`/`eh_proj` + `gate`/`gate1`/`gate2`), batched base
//! logits through the target head, sequential low-rank SwiGLU Logit Correction
//! with per-slot scales, and the confidence head.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use memmap2::Mmap;
use serde_json::Value;

use crate::cuda_ffi::{
    argmax_f32_at, copy_d2d, dfly_build_fused_block_f16, dfly_concat_rmsnorm_f16,
    dfly_kv_norm_rope_direct_f16, dfly_logit_add_and_conf, dfly_mla_attn_reuse_f16_v2,
    dfly_residual_post_norm_f16, ffn_gate_up_swiglu_quant_f16, gate_sigmoid_mul_f16,
    hy41_bf16_linear_f32, hy41_embd_lookup_f16, hy41_f32_linear_f32, hy41_mla_q_absorb_rope,
    hy41_mla_v_absorb, linear_quant_f16, linear_quant_f32, repack_quant_bytes,
    repack_quant_weights, rms_norm_f16, swiglu_f16, CublasHandle, CudaGraph, CudaStream,
    DeviceBuf, PinnedHostBuf,
};
use crate::types::{GgmlType, Hy41Config};

/// Hard upper bound on DFly2.1 draft block rows (block size 8 -> 7 draft slots).
pub const MAX_DFLY_ROWS: usize = 8;

/// Shared CPU/GPU `tok_embd` source for DFly2.1 embedding lookups.
#[derive(Clone, Copy)]
pub enum DflyTokenEmbd<'a> {
    Gpu(&'a DeviceBuf, GgmlType),
    Cpu(&'a [u8], GgmlType),
}

/// Dequantize one token embedding row from a raw host GGML table into FP16 bits.
///
/// Supports Q8_0, F16, BF16, and F32. The destination slice must have at least
/// `n_embd` elements; only `dst_f16[..n_embd]` is written.
pub fn dequant_embd_row_to_f16(
    table: &[u8],
    dtype: GgmlType,
    token_id: usize,
    n_embd: usize,
    dst_f16: &mut [u16],
) -> Result<()> {
    ensure!(
        dst_f16.len() >= n_embd,
        "dequant_embd_row_to_f16: destination {}-element slice smaller than n_embd {n_embd}",
        dst_f16.len()
    );
    let row_bytes = match dtype {
        GgmlType::Q8_0 => {
            ensure!(
                n_embd % 32 == 0,
                "dequant_embd_row_to_f16: Q8_0 requires n_embd multiple of 32, got {n_embd}"
            );
            (n_embd / 32)
                .checked_mul(34)
                .ok_or_else(|| anyhow!("Q8_0 embedding row size overflow"))?
        }
        GgmlType::F16 | GgmlType::Bf16 => n_embd
            .checked_mul(2)
            .ok_or_else(|| anyhow!("embedding row size overflow"))?,
        GgmlType::F32 => n_embd
            .checked_mul(4)
            .ok_or_else(|| anyhow!("embedding row size overflow"))?,
        other => bail!("dequant_embd_row_to_f16: unsupported dtype {other:?}"),
    };
    let start = token_id
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("embedding row offset overflow for token {token_id}"))?;
    let end = start
        .checked_add(row_bytes)
        .ok_or_else(|| anyhow!("embedding row end overflow for token {token_id}"))?;
    ensure!(
        end <= table.len(),
        "dequant_embd_row_to_f16: token {token_id} row [{start}..{end}) exceeds table size {}",
        table.len()
    );
    let row = &table[start..end];
    match dtype {
        GgmlType::Q8_0 => {
            debug_assert_eq!(row.len(), (n_embd / 32) * 34);
            for blk in 0..n_embd / 32 {
                let ob = blk * 34;
                let d = half::f16::from_bits(u16::from_le_bytes([row[ob], row[ob + 1]])).to_f32();
                for j in 0..32 {
                    let q = row[ob + 2 + j] as i8;
                    let v = d * (q as f32);
                    dst_f16[blk * 32 + j] = half::f16::from_f32(v).to_bits();
                }
            }
        }
        GgmlType::F16 => {
            for (i, out) in dst_f16[..n_embd].iter_mut().enumerate() {
                let off = i * 2;
                *out = u16::from_le_bytes([row[off], row[off + 1]]);
            }
        }
        GgmlType::Bf16 => {
            for (i, out) in dst_f16[..n_embd].iter_mut().enumerate() {
                let off = i * 2;
                let bits = u16::from_le_bytes([row[off], row[off + 1]]);
                let v = f32::from_bits((bits as u32) << 16);
                *out = half::f16::from_f32(v).to_bits();
            }
        }
        GgmlType::F32 => {
            for (i, out) in dst_f16[..n_embd].iter_mut().enumerate() {
                let off = i * 4;
                let v = f32::from_le_bytes([
                    row[off],
                    row[off + 1],
                    row[off + 2],
                    row[off + 3],
                ]);
                *out = half::f16::from_f32(v).to_bits();
            }
        }
        _ => unreachable!("unsupported dtype rejected above"),
    }
    Ok(())
}

/// Geometry and behavioral configuration of the DFly2.1 drafter.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly21Config {
    pub n_layers: usize,
    pub n_head: usize,
    pub n_embd: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub intermediate_size: usize,
    pub lc_inter: usize,
    pub lc_rank: usize,
    /// Target layer indices whose latent KV cache each drafter layer reuses.
    pub target_kv_layers: Vec<usize>,
    pub n_vocab: usize,
    pub mask_token_id: u32,
    pub block_size: usize,
    pub max_draft_slots: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sample_from_anchor: bool,
    pub fuse012: bool,
    pub conf_with_lc: bool,
    /// Number of `logit_correction.slot_scale` entries.
    pub num_slots: usize,
}

impl Dfly21Config {
    /// Exact Hy4.1-flash DFly2.1 configuration.
    pub fn hy41_flash() -> Self {
        Self {
            n_layers: 5,
            n_head: 32,
            n_embd: 3072,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            intermediate_size: 9216,
            lc_inter: 3072,
            lc_rank: 128,
            target_kv_layers: vec![25, 29, 33, 37, 41],
            n_vocab: 120832,
            mask_token_id: 120009,
            block_size: 8,
            max_draft_slots: 7,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000_000.0,
            sample_from_anchor: true,
            fuse012: true,
            conf_with_lc: true,
            num_slots: 7,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.n_layers > 0, "DFly2.1 n_layers must be > 0");
        ensure!(
            self.target_kv_layers.len() == self.n_layers,
            "DFly2.1 target_kv_layers length {} != n_layers {}",
            self.target_kv_layers.len(),
            self.n_layers
        );
        ensure!(self.n_head > 0, "DFly2.1 n_head must be > 0");
        ensure!(self.n_embd > 0, "DFly2.1 n_embd must be > 0");
        ensure!(self.q_lora_rank > 0, "DFly2.1 q_lora_rank must be > 0");
        ensure!(self.kv_lora_rank > 0, "DFly2.1 kv_lora_rank must be > 0");
        ensure!(
            self.qk_nope_head_dim % 32 == 0,
            "DFly2.1 qk_nope_head_dim {} must be a multiple of 32",
            self.qk_nope_head_dim
        );
        ensure!(
            self.qk_rope_head_dim % 2 == 0 && self.qk_rope_head_dim > 0,
            "DFly2.1 qk_rope_head_dim must be positive and even"
        );
        ensure!(self.v_head_dim > 0, "DFly2.1 v_head_dim must be > 0");
        ensure!(
            self.kv_lora_rank % 32 == 0,
            "DFly2.1 kv_lora_rank {} must be a multiple of 32",
            self.kv_lora_rank
        );
        ensure!(self.intermediate_size > 0, "DFly2.1 intermediate_size must be > 0");
        ensure!(self.lc_inter > 0, "DFly2.1 lc_inter must be > 0");
        ensure!(self.lc_rank > 0, "DFly2.1 lc_rank must be > 0");
        ensure!(self.n_vocab > 0, "DFly2.1 n_vocab must be > 0");
        ensure!(
            self.max_draft_slots <= MAX_DFLY_ROWS,
            "DFly2.1 max_draft_slots {} exceeds {MAX_DFLY_ROWS}",
            self.max_draft_slots
        );
        ensure!(
            self.num_slots >= self.max_draft_slots,
            "DFly2.1 num_slots {} < max_draft_slots {}",
            self.num_slots,
            self.max_draft_slots
        );
        Ok(())
    }

    /// Validate that this drafter configuration matches the target Hy4.1 model.
    pub fn validate_for_target(&self, target: &Hy41Config) -> Result<()> {
        self.validate()?;
        ensure!(
            target.n_embd == self.n_embd,
            "DFly2.1 n_embd {} != target n_embd {}",
            self.n_embd,
            target.n_embd
        );
        ensure!(
            target.n_vocab == self.n_vocab,
            "DFly2.1 n_vocab {} != target n_vocab {}",
            self.n_vocab,
            target.n_vocab
        );
        ensure!(
            target.q_lora_rank == self.q_lora_rank,
            "DFly2.1 q_lora_rank {} != target q_lora_rank {}",
            self.q_lora_rank,
            target.q_lora_rank
        );
        ensure!(
            target.kv_lora_rank == self.kv_lora_rank,
            "DFly2.1 kv_lora_rank {} != target kv_lora_rank {}",
            self.kv_lora_rank,
            target.kv_lora_rank
        );
        ensure!(
            target.qk_nope_head_dim == self.qk_nope_head_dim,
            "DFly2.1 qk_nope_head_dim {} != target {}",
            self.qk_nope_head_dim,
            target.qk_nope_head_dim
        );
        ensure!(
            target.qk_rope_head_dim == self.qk_rope_head_dim,
            "DFly2.1 qk_rope_head_dim {} != target {}",
            self.qk_rope_head_dim,
            target.qk_rope_head_dim
        );
        ensure!(
            target.v_head_dim == self.v_head_dim,
            "DFly2.1 v_head_dim {} != target {}",
            self.v_head_dim,
            target.v_head_dim
        );
        for (i, &tl) in self.target_kv_layers.iter().enumerate() {
            ensure!(
                tl < target.n_layer,
                "DFly2.1 layer {i} target layer {tl} out of range (n_layer={})",
                target.n_layer
            );
            ensure!(
                !target.is_swa(tl) && target.has_indexer(tl),
                "DFly2.1 layer {i} target layer {tl} must be an indexed DSA layer"
            );
            ensure!(
                target.head_count(tl) == self.n_head,
                "DFly2.1 layer {i} target layer {tl} head_count {} != drafter n_head {}",
                target.head_count(tl),
                self.n_head
            );
        }
        Ok(())
    }
}

impl Default for Dfly21Config {
    fn default() -> Self {
        Self::hy41_flash()
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency Safetensors reader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SafetensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Byte offsets relative to the end of the JSON header.
    pub start: usize,
    pub end: usize,
}

/// Memory-mapped `.safetensors` file. Dropping it releases the mapping and
/// evicts its clean pages from the Linux page cache so host RAM stays free for
/// CPU-resident MoE experts.
pub struct SafetensorsFile {
    #[allow(dead_code)]
    file: File,
    mmap: Mmap,
    data_start: usize,
    tensors: HashMap<String, SafetensorInfo>,
}

/// Host RAM below which dropping the drafter mapping evicts its pages; on
/// hosts with at least 64 GiB the ~1.6 GiB `dfly2.1.safetensors` is kept warm
/// in the page cache so the next model swap reloads it without disk I/O.
#[cfg(target_os = "linux")]
const KEEP_WARM_MIN_HOST_RAM_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// Total host RAM from `/proc/meminfo` (`MemTotal`), or `None` if unreadable.
#[cfg(target_os = "linux")]
fn linux_host_mem_total_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

impl Drop for SafetensorsFile {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            if linux_host_mem_total_bytes()
                .map(|total| total >= KEEP_WARM_MIN_HOST_RAM_BYTES)
                .unwrap_or(false)
            {
                // Plenty of host RAM: keep the drafter weights warm in the page
                // cache so reloading on a model swap skips disk reads.
                return;
            }
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            unsafe {
                let _ = posix_fadvise(self.file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
            }
        }
    }
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open Safetensors file {}", path.display()))?;
        // SAFETY: read-only file mapping; the mapping lives for the lifetime of
        // this struct.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap Safetensors file {}", path.display()))?;
        if mmap.len() < 8 {
            bail!("Safetensors file {} is too small", path.display());
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("Safetensors header length overflow"))?;
        if data_start > mmap.len() {
            bail!(
                "Safetensors header length {header_len} exceeds file length {}",
                mmap.len()
            );
        }
        let header: Value = serde_json::from_slice(&mmap[8..data_start])
            .with_context(|| format!("failed to parse Safetensors JSON header in {}", path.display()))?;
        let obj = header
            .as_object()
            .ok_or_else(|| anyhow!("Safetensors header is not a JSON object"))?;
        let mut tensors = HashMap::with_capacity(obj.len());
        let data_len = mmap.len() - data_start;
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("Safetensors tensor '{name}' missing dtype"))?
                .to_string();
            let shape_arr = val
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("Safetensors tensor '{name}' missing shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                let du = d
                    .as_u64()
                    .ok_or_else(|| anyhow!("Safetensors tensor '{name}' has non-integer shape"))?;
                shape.push(
                    usize::try_from(du)
                        .map_err(|_| anyhow!("Safetensors tensor '{name}' dimension overflow"))?,
                );
            }
            let offsets = val
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("Safetensors tensor '{name}' missing data_offsets"))?;
            if offsets.len() != 2 {
                bail!("Safetensors tensor '{name}' data_offsets must have 2 entries");
            }
            let start = offsets[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| anyhow!("Safetensors tensor '{name}' invalid start offset"))?;
            let end = offsets[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| anyhow!("Safetensors tensor '{name}' invalid end offset"))?;
            if end < start || end > data_len {
                bail!(
                    "Safetensors tensor '{name}' data_offsets {start}..{end} out of range (data_len={data_len})"
                );
            }
            tensors.insert(
                name.clone(),
                SafetensorInfo {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            file,
            mmap,
            data_start,
            tensors,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Option<&SafetensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing Safetensors tensor '{name}'"))?;
        let start = self.data_start + info.start;
        let end = self.data_start + info.end;
        Ok(&self.mmap[start..end])
    }
}

// ---------------------------------------------------------------------------
// BF16 helpers, Q8_0 quantization, kv_b_proj split
// ---------------------------------------------------------------------------

/// Convert little-endian BF16 bytes to FP32 values.
pub fn bf16_to_f32_vec(src: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() / 2);
    for chunk in src.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32::from_bits((bits as u32) << 16));
    }
    out
}

/// Quantize one row of BF16 values (`cols` elements, `cols % 32 == 0`) into
/// GGML `Q8_0` blocks (`cols / 32 * 34` bytes).
pub fn quantize_bf16_row_to_q8_0(src: &[u8], dst: &mut [u8], cols: usize) {
    let n_blocks = cols / 32;
    debug_assert_eq!(src.len(), cols * 2);
    debug_assert_eq!(dst.len(), n_blocks * 34);
    for b in 0..n_blocks {
        let mut vals = [0.0f32; 32];
        let mut amax = 0.0f32;
        for (j, v) in vals.iter_mut().enumerate() {
            let off = (b * 32 + j) * 2;
            let bits = u16::from_le_bytes([src[off], src[off + 1]]);
            let x = f32::from_bits((bits as u32) << 16);
            *v = x;
            let ax = x.abs();
            if ax > amax {
                amax = ax;
            }
        }
        let d = amax / 127.0;
        let d_f16 = half::f16::from_f32(d);
        let d_bytes = d_f16.to_bits().to_le_bytes();
        let ob = b * 34;
        dst[ob] = d_bytes[0];
        dst[ob + 1] = d_bytes[1];
        if d > 0.0 && d.is_finite() {
            let id = 1.0f32 / d;
            for (j, &v) in vals.iter().enumerate() {
                let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                dst[ob + 2 + j] = q as u8;
            }
        } else {
            for j in 0..32 {
                dst[ob + 2 + j] = 0;
            }
        }
    }
}

/// Quantize a BF16 matrix `[rows, cols]` to `Q8_0` in parallel (scoped threads).
pub fn quantize_bf16_matrix_to_q8_0(src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    ensure!(cols % 32 == 0, "Q8_0 quantization requires cols % 32 == 0, got {cols}");
    let in_row = cols * 2;
    let out_row = (cols / 32) * 34;
    let need = rows
        .checked_mul(in_row)
        .ok_or_else(|| anyhow!("BF16 matrix size overflow"))?;
    ensure!(
        src.len() == need,
        "quantize_bf16_matrix_to_q8_0: expected {need} bytes for [{rows}, {cols}], got {}",
        src.len()
    );
    let mut out = vec![0u8; rows * out_row];
    if rows == 0 {
        return Ok(out);
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16);
    if rows < 64 || n_threads <= 1 {
        for r in 0..rows {
            quantize_bf16_row_to_q8_0(
                &src[r * in_row..(r + 1) * in_row],
                &mut out[r * out_row..(r + 1) * out_row],
                cols,
            );
        }
        return Ok(out);
    }
    let chunk_rows = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|scope| {
        let mut out_rest: &mut [u8] = &mut out;
        let mut row0 = 0usize;
        while row0 < rows {
            let row1 = (row0 + chunk_rows).min(rows);
            let n = row1 - row0;
            let (out_chunk, rest) = out_rest.split_at_mut(n * out_row);
            out_rest = rest;
            let in_chunk = &src[row0 * in_row..row1 * in_row];
            scope.spawn(move || {
                for r in 0..n {
                    quantize_bf16_row_to_q8_0(
                        &in_chunk[r * in_row..(r + 1) * in_row],
                        &mut out_chunk[r * out_row..(r + 1) * out_row],
                        cols,
                    );
                }
            });
            row0 = row1;
        }
    });
    Ok(out)
}

/// Quantize one 256-element block of FP32 values into an exact GGML
/// `block_q4_K` (144 bytes: d, dmin, packed 6-bit scales/mins, 128 nibble
/// bytes).
fn quantize_q4_k_block(x: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(x.len(), 256);
    debug_assert_eq!(dst.len(), 144);
    let mut s = [0.0f32; 8];
    let mut mn = [0.0f32; 8];
    for j in 0..8 {
        let xs = &x[j * 32..(j + 1) * 32];
        let mut min_v = 0.0f32;
        let mut max_v = f32::NEG_INFINITY;
        for &v in xs {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        s[j] = (max_v - min_v) / 15.0;
        mn[j] = -min_v;
    }
    let max_s = s.iter().copied().fold(0.0f32, f32::max);
    let max_mn = mn.iter().copied().fold(0.0f32, f32::max);
    let d_f16 = half::f16::from_f32(max_s / 63.0);
    let dmin_f16 = half::f16::from_f32(max_mn / 63.0);
    let d_f32 = d_f16.to_f32();
    let dmin_f32 = dmin_f16.to_f32();
    let mut sc = [0u8; 8];
    let mut mm = [0u8; 8];
    for j in 0..8 {
        sc[j] = if d_f32 > 0.0 {
            (s[j] / d_f32).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        mm[j] = if dmin_f32 > 0.0 {
            (mn[j] / dmin_f32).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }
    let d_bytes = d_f16.to_le_bytes();
    let dmin_bytes = dmin_f16.to_le_bytes();
    dst[0] = d_bytes[0];
    dst[1] = d_bytes[1];
    dst[2] = dmin_bytes[0];
    dst[3] = dmin_bytes[1];
    // Pack the 8 six-bit scales `sc` and 8 six-bit mins `mm` exactly per GGML
    // `get_scale_min_k4`:
    //   scales[0..4]  = (sc[k] & 63) | ((sc[k+4] >> 4) << 6)
    //   scales[4..8]  = (mm[k] & 63) | ((mm[k+4] >> 4) << 6)
    //   scales[8..12] = (sc[k+4] & 0xF) | ((mm[k+4] & 0xF) << 4)
    for k in 0..4 {
        dst[4 + k] = (sc[k] & 63) | ((sc[k + 4] >> 4) << 6);
        dst[8 + k] = (mm[k] & 63) | ((mm[k + 4] >> 4) << 6);
        dst[12 + k] = (sc[k + 4] & 0x0F) | ((mm[k + 4] & 0x0F) << 4);
    }
    let qs = &mut dst[16..144];
    qs.fill(0);
    for j in 0..8 {
        let eff_s = d_f32 * sc[j] as f32;
        let eff_m = dmin_f32 * mm[j] as f32;
        if eff_s <= 0.0 {
            continue;
        }
        let xs = &x[j * 32..(j + 1) * 32];
        let c = j >> 1;
        let hi = (j & 1) == 1;
        let q = &mut qs[c * 32..(c + 1) * 32];
        for l in 0..32 {
            let v = ((xs[l] + eff_m) / eff_s).round().clamp(0.0, 15.0) as u8;
            if hi {
                q[l] |= v << 4;
            } else {
                q[l] |= v;
            }
        }
    }
}

fn quantize_bf16_row_to_q4_k(src: &[u8], dst: &mut [u8], cols: usize) {
    let n_blocks = cols / 256;
    debug_assert_eq!(src.len(), cols * 2);
    debug_assert_eq!(dst.len(), n_blocks * 144);
    let mut vals = [0.0f32; 256];
    for b in 0..n_blocks {
        let base = b * 256;
        for (j, v) in vals.iter_mut().enumerate() {
            let off = (base + j) * 2;
            let bits = u16::from_le_bytes([src[off], src[off + 1]]);
            *v = f32::from_bits((bits as u32) << 16);
        }
        quantize_q4_k_block(&vals, &mut dst[b * 144..(b + 1) * 144]);
    }
}

fn quantize_q8_0_row_to_q4_k(src: &[u8], dst: &mut [u8], cols: usize) {
    let n_q8 = cols / 32;
    let n_blocks = cols / 256;
    debug_assert_eq!(src.len(), n_q8 * 34);
    debug_assert_eq!(dst.len(), n_blocks * 144);
    let mut vals = [0.0f32; 256];
    for b in 0..n_blocks {
        for ib in 0..8 {
            let qbase = (b * 8 + ib) * 34;
            let d = half::f16::from_le_bytes([src[qbase], src[qbase + 1]]).to_f32();
            let vbase = ib * 32;
            for j in 0..32 {
                let q = src[qbase + 2 + j] as i8;
                vals[vbase + j] = d * q as f32;
            }
        }
        quantize_q4_k_block(&vals, &mut dst[b * 144..(b + 1) * 144]);
    }
}

/// Quantize a BF16 matrix `[rows, cols]` directly to exact GGML `Q4_K`
/// (`144` bytes per 256-element super-block) in parallel across rows.
pub fn quantize_bf16_matrix_to_q4_k(
    src_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    ensure!(
        cols % 256 == 0,
        "Q4_K quantization requires cols % 256 == 0, got {cols}"
    );
    let in_row = cols
        .checked_mul(2)
        .ok_or_else(|| anyhow!("BF16 row size overflow"))?;
    let out_row = (cols / 256)
        .checked_mul(144)
        .ok_or_else(|| anyhow!("Q4_K row size overflow"))?;
    let need = rows
        .checked_mul(in_row)
        .ok_or_else(|| anyhow!("BF16 matrix size overflow"))?;
    ensure!(
        src_bf16.len() == need,
        "quantize_bf16_matrix_to_q4_k: expected {need} bytes for [{rows}, {cols}], got {}",
        src_bf16.len()
    );
    let out_len = rows
        .checked_mul(out_row)
        .ok_or_else(|| anyhow!("Q4_K matrix size overflow"))?;
    let mut out = vec![0u8; out_len];
    if rows == 0 {
        return Ok(out);
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 32);
    if rows < 64 || n_threads <= 1 {
        for r in 0..rows {
            quantize_bf16_row_to_q4_k(
                &src_bf16[r * in_row..(r + 1) * in_row],
                &mut out[r * out_row..(r + 1) * out_row],
                cols,
            );
        }
        return Ok(out);
    }
    let chunk_rows = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|scope| {
        let mut out_rest: &mut [u8] = &mut out;
        let mut row0 = 0usize;
        while row0 < rows {
            let row1 = (row0 + chunk_rows).min(rows);
            let n = row1 - row0;
            let (out_chunk, rest) = out_rest.split_at_mut(n * out_row);
            out_rest = rest;
            let in_chunk = &src_bf16[row0 * in_row..row1 * in_row];
            scope.spawn(move || {
                for r in 0..n {
                    quantize_bf16_row_to_q4_k(
                        &in_chunk[r * in_row..(r + 1) * in_row],
                        &mut out_chunk[r * out_row..(r + 1) * out_row],
                        cols,
                    );
                }
            });
            row0 = row1;
        }
    });
    Ok(out)
}

/// Quantize a GGML `Q8_0` matrix `[rows, cols]` (cols % 256 == 0) to exact
/// GGML `Q4_K` in parallel across rows by dequantizing each 256-element
/// super-block into a stack buffer before re-quantizing.
pub fn quantize_q8_0_matrix_to_q4_k(
    src_q8_0: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    ensure!(
        cols % 256 == 0,
        "Q4_K quantization requires cols % 256 == 0, got {cols}"
    );
    let in_row = (cols / 32)
        .checked_mul(34)
        .ok_or_else(|| anyhow!("Q8_0 row size overflow"))?;
    let out_row = (cols / 256)
        .checked_mul(144)
        .ok_or_else(|| anyhow!("Q4_K row size overflow"))?;
    let need = rows
        .checked_mul(in_row)
        .ok_or_else(|| anyhow!("Q8_0 matrix size overflow"))?;
    ensure!(
        src_q8_0.len() == need,
        "quantize_q8_0_matrix_to_q4_k: expected {need} bytes for [{rows}, {cols}], got {}",
        src_q8_0.len()
    );
    let out_len = rows
        .checked_mul(out_row)
        .ok_or_else(|| anyhow!("Q4_K matrix size overflow"))?;
    let mut out = vec![0u8; out_len];
    if rows == 0 {
        return Ok(out);
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 32);
    if rows < 64 || n_threads <= 1 {
        for r in 0..rows {
            quantize_q8_0_row_to_q4_k(
                &src_q8_0[r * in_row..(r + 1) * in_row],
                &mut out[r * out_row..(r + 1) * out_row],
                cols,
            );
        }
        return Ok(out);
    }
    let chunk_rows = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|scope| {
        let mut out_rest: &mut [u8] = &mut out;
        let mut row0 = 0usize;
        while row0 < rows {
            let row1 = (row0 + chunk_rows).min(rows);
            let n = row1 - row0;
            let (out_chunk, rest) = out_rest.split_at_mut(n * out_row);
            out_rest = rest;
            let in_chunk = &src_q8_0[row0 * in_row..row1 * in_row];
            scope.spawn(move || {
                for r in 0..n {
                    quantize_q8_0_row_to_q4_k(
                        &in_chunk[r * in_row..(r + 1) * in_row],
                        &mut out_chunk[r * out_row..(r + 1) * out_row],
                        cols,
                    );
                }
            });
            row0 = row1;
        }
    });
    Ok(out)
}

/// Split DFly2.1 `kv_b_proj.weight` (`[n_head * (qk_nope + v_head), kv_rank]`)
/// into `wk_b` (`[n_head, kv_rank, qk_nope]`, transposed) and `wv_b`
/// (`[n_head, v_head, kv_rank]`), both Q8_0-quantized per row.
pub fn split_kv_b_proj_bf16(
    src: &[u8],
    n_head: usize,
    qk_nope: usize,
    v_head: usize,
    kv_rank: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let rows = n_head * (qk_nope + v_head);
    let need = rows
        .checked_mul(kv_rank)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow!("kv_b_proj size overflow"))?;
    ensure!(
        src.len() == need,
        "kv_b_proj: expected {need} BF16 bytes for [{rows}, {kv_rank}], got {}",
        src.len()
    );
    let per_head = qk_nope + v_head;
    // wk_b [n_head, kv_rank, qk_nope]: transpose rows 0..qk_nope of each head.
    let mut wk_bf16 = vec![0u8; n_head * kv_rank * qk_nope * 2];
    for h in 0..n_head {
        let src_head = h * per_head;
        let dst_head = h * kv_rank * qk_nope;
        for d in 0..kv_rank {
            for j in 0..qk_nope {
                let src_row = src_head + j;
                let so = (src_row * kv_rank + d) * 2;
                let dof = (dst_head + d * qk_nope + j) * 2;
                wk_bf16[dof..dof + 2].copy_from_slice(&src[so..so + 2]);
            }
        }
    }
    // wv_b [n_head, v_head, kv_rank]: rows qk_nope..per_head directly.
    let mut wv_bf16 = vec![0u8; n_head * v_head * kv_rank * 2];
    for h in 0..n_head {
        let so = (h * per_head + qk_nope) * kv_rank * 2;
        let len = v_head * kv_rank * 2;
        let dof = h * v_head * kv_rank * 2;
        wv_bf16[dof..dof + len].copy_from_slice(&src[so..so + len]);
    }
    let wk = quantize_bf16_matrix_to_q8_0(&wk_bf16, n_head * kv_rank, qk_nope)?;
    let wv = quantize_bf16_matrix_to_q8_0(&wv_bf16, n_head * v_head, kv_rank)?;
    Ok((wk, wv))
}

// ---------------------------------------------------------------------------
// Drafter weights and runtime workspace
// ---------------------------------------------------------------------------

/// A quantized 2D linear weight stored on device together with its layout.
struct DflyQuant {
    buf: DeviceBuf,
    dtype: GgmlType,
}

impl DflyQuant {
    fn bytes(&self) -> usize {
        self.buf.bytes()
    }
}

struct DflyLayerWeights {
    input_layernorm: DeviceBuf,
    post_attention_layernorm: DeviceBuf,
    q_a_proj: DflyQuant,
    q_a_layernorm: DeviceBuf,
    q_b_proj: DflyQuant,
    kv_a_proj: DflyQuant,
    kv_a_layernorm: DeviceBuf,
    wk_b: DeviceBuf,
    wv_b: DeviceBuf,
    attn_sinks: DeviceBuf,
    linear_gate: DflyQuant,
    o_proj: DflyQuant,
    post_proj_norm: DeviceBuf,
    mlp_gate: DflyQuant,
    mlp_up: DflyQuant,
    mlp_down: DflyQuant,
}

/// Target-owned resources the drafter borrows during one drafting round.
pub struct DflyTargetCtx<'a> {
    pub cublas: &'a CublasHandle,
    pub stream: &'a CudaStream,
    pub tok_embd: DflyTokenEmbd<'a>,
    pub output_weight: &'a DeviceBuf,
    pub output_weight_dtype: GgmlType,
    /// Target KV caches indexed by absolute target layer index.
    pub kv_caches: &'a [DeviceBuf],
    pub kv_cache_caps: &'a [usize],
    /// Exported target selections for the last accepted token, indexed by
    /// drafter layer (`None` => dense history `0..anchor_pos`).
    pub selected_pools: &'a [Option<&'a DeviceBuf>],
    pub kpool: usize,
    pub n_sel_pools: usize,
    /// Shift between sequential KV cache index (`anchor_pos`) and scalar RoPE
    /// position (`rope_pos = anchor_pos - rope_delta`). Zero for text-only
    /// turns; positive after multimodal image prefill under M-RoPE.
    pub rope_delta: i32,
}

fn alloc_dev(bytes: usize, what: &str) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating DFly2.1 {what} ({bytes} bytes)"))
}

fn require_shape<'a>(sf: &'a SafetensorsFile, name: &str, shape: &[usize]) -> Result<&'a [u8]> {
    let info = sf
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing DFly2.1 tensor: {name}"))?;
    ensure!(
        info.dtype == "BF16",
        "DFly2.1 tensor {name}: expected BF16, found {}",
        info.dtype
    );
    ensure!(
        info.shape.as_slice() == shape,
        "DFly2.1 tensor {name}: expected shape {:?}, found {:?}",
        shape,
        info.shape
    );
    sf.tensor_bytes(name)
}

fn require_1d_or_row<'a>(sf: &'a SafetensorsFile, name: &str, len: usize) -> Result<&'a [u8]> {
    let info = sf
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing DFly2.1 tensor: {name}"))?;
    ensure!(
        info.dtype == "BF16",
        "DFly2.1 tensor {name}: expected BF16, found {}",
        info.dtype
    );
    ensure!(
        info.shape.as_slice() == [len] || info.shape.as_slice() == [1, len],
        "DFly2.1 tensor {name}: expected shape [{len}] or [1, {len}], found {:?}",
        info.shape
    );
    sf.tensor_bytes(name)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn upload_f32_tensor(
    sf: &SafetensorsFile,
    name: &str,
    len: usize,
    stream: &CudaStream,
    pending: &mut Vec<Vec<u8>>,
) -> Result<DeviceBuf> {
    let raw = require_1d_or_row(sf, name, len)?;
    let vals = bf16_to_f32_vec(raw);
    ensure!(vals.len() == len, "DFly2.1 tensor {name}: unexpected length");
    let bytes = f32_bytes(&vals);
    let mut dev = alloc_dev(bytes.len(), name)?;
    dev.copy_from_host_on(&bytes, stream.raw())?;
    pending.push(bytes);
    Ok(dev)
}

/// Upload a 2D linear tensor `[rows, cols]`, preferring Q4_K (repacked for
/// Tensor Cores when CUDA is available) when `cols % 256 == 0`, and falling
/// back to Q8_0 for small synthetic geometries.
fn upload_linear_tensor(
    sf: &SafetensorsFile,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
    pending: &mut Vec<Vec<u8>>,
    q4_stage: &mut Option<DeviceBuf>,
    q4_repack_bytes: &mut usize,
) -> Result<DflyQuant> {
    let raw = require_shape(sf, name, &[rows, cols])?;
    if cols % 256 == 0 {
        let q4 = quantize_bf16_matrix_to_q4_k(raw, rows, cols)
            .with_context(|| format!("quantizing {name} to Q4_K"))?;
        let repack_bytes = repack_quant_bytes(GgmlType::Q4K, rows, cols);
        if repack_bytes > 0 {
            let mut dst = alloc_dev(repack_bytes, name)?;
            // The staging buffer is reused across tensors; wait for any prior
            // repack kernel to finish reading it before overwriting (and
            // before dropping an old larger buffer).
            stream.sync()?;
            if q4_stage.as_ref().map(|b| b.bytes() < q4.len()).unwrap_or(true) {
                *q4_stage = Some(alloc_dev(q4.len(), "Q4_K staging")?);
            }
            {
                let stage = q4_stage.as_mut().unwrap();
                stage.copy_from_host_on(&q4, stream.raw())?;
                repack_quant_weights(GgmlType::Q4K, stage, &mut dst, rows, cols, stream)
                    .with_context(|| format!("repacking {name} to Q4_K_REPACK"))?;
            }
            // Staging (and host staging) must remain valid until the repack
            // kernel has consumed it.
            stream.sync()?;
            drop(q4);
            *q4_repack_bytes += dst.bytes();
            Ok(DflyQuant {
                buf: dst,
                dtype: GgmlType::Q4KRepack,
            })
        } else {
            let mut dev = alloc_dev(q4.len(), name)?;
            dev.copy_from_host_on(&q4, stream.raw())?;
            pending.push(q4);
            Ok(DflyQuant {
                buf: dev,
                dtype: GgmlType::Q4K,
            })
        }
    } else {
        let q8 = quantize_bf16_matrix_to_q8_0(raw, rows, cols)
            .with_context(|| format!("quantizing {name} to Q8_0"))?;
        let mut dev = alloc_dev(q8.len(), name)?;
        dev.copy_from_host_on(&q8, stream.raw())?;
        pending.push(q8);
        Ok(DflyQuant {
            buf: dev,
            dtype: GgmlType::Q8_0,
        })
    }
}

fn upload_bf16_2d_tensor(
    sf: &SafetensorsFile,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let raw = require_shape(sf, name, &[rows, cols])?;
    let mut dev = alloc_dev(raw.len(), name)?;
    dev.copy_from_host_on(raw, stream.raw())?;
    Ok(dev)
}

/// Result of one DFly2.1 draft step: emitted draft tokens plus the
/// per-slot confidence probability for each token.
#[derive(Debug, Clone, Default)]
pub struct DraftStepResult {
    pub tokens: Vec<u32>,
    pub confs: Vec<f32>,
}

/// Choose the throughput-optimal number of draft tokens `m in 0..=confs.len()`
/// maximizing:
///
/// ```text
///   E[committed(m)] / (t_draft_ms + t_verify_ms[m + 1])
/// ```
///
/// where `E[committed(m)] = 1.0 + sum_{i=0..m} prod_{j=0..=i} clamp(confs[j], 0, 1)`
/// (the sum is over the first `m` slots; `m = 0` commits exactly 1 token).
///
/// `t_verify_ms` is indexed by verify batch size `M = m + 1` (`1..=8`; index 0
/// unused). At most 7 slots are evaluated (`m <= 7`), matching DFly2.1's
/// `max_draft_slots`. Ties prefer the smaller `m` (strict `>`) to avoid wasted
/// speculative CPU MoE work.
pub fn select_optimal_draft_len(
    confs: &[f32],
    t_draft_ms: f64,
    t_verify_ms: &[f64; 9],
) -> usize {
    let t_draft = t_draft_ms.max(0.0);
    let max_m = confs.len().min(7);
    let mut best_m = 0usize;
    let mut best_rate = f64::NEG_INFINITY;
    // E[committed(m)] = 1 + sum_{i=0..m-1} prod_{j=0..=i} c_j, accumulated
    // incrementally as m grows.
    let mut exp_committed = 1.0f64;
    let mut cum = 1.0f64;
    for m in 0..=max_m {
        if m > 0 {
            let raw = confs[m - 1];
            let c = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= c as f64;
            exp_committed += cum;
        }
        let t_verify = t_verify_ms[m + 1].max(1e-3);
        let denom = t_draft + t_verify;
        let rate = exp_committed / denom;
        if rate > best_rate {
            best_rate = rate;
            best_m = m;
        }
    }
    best_m
}

/// Loaded DFly2.1 drafter weights + reusable GPU workspaces.
pub struct DFly21Drafter {
    pub cfg: Dfly21Config,

    // mtp_fusion
    enorm: DeviceBuf,
    hnorm: DeviceBuf,
    eh_proj: DflyQuant,
    gate: DeviceBuf,
    gate1: DeviceBuf,
    gate2: DeviceBuf,

    layers: Vec<DflyLayerWeights>,
    final_norm: DeviceBuf,

    // logit_correction
    lc_hidden_norm: DeviceBuf,
    lc_embed_norm: DeviceBuf,
    lc_gate: DflyQuant,
    lc_up: DflyQuant,
    lc_down_bf16: DeviceBuf,
    lc_out_bf16: DeviceBuf,
    slot_scale: Vec<f32>,

    // confidence_head
    conf_w: DeviceBuf,
    conf_bias: f32,

    // lazy mask embedding
    mask_emb_f16: Option<DeviceBuf>,

    // runtime host staging
    mask_token_host: PinnedHostBuf,
    seed_token_host: PinnedHostBuf,
    step_token_host: PinnedHostBuf,
    positions_host: PinnedHostBuf,
    anchor_pos_host: PinnedHostBuf,
    /// Single 8-byte contiguous host result slot: `[0..4)` = argmax token id
    /// (i32), `[4..8)` = confidence probability (f32). One D2H per draft slot.
    lc_result_host: PinnedHostBuf,
    emb_stage_host: PinnedHostBuf,

    // CUDA Graph cache + toggle for the MLA/final_norm/LM-head block.
    use_cuda_graph: bool,
    cuda_graphs: HashMap<(usize, u8, usize, usize, usize, usize), CudaGraph>,
    /// Per-draft-slot CUDA Graphs for the 7-kernel logit-correction step plus
    /// its single 8-byte result D2H.
    lc_graphs: Vec<Option<CudaGraph>>,

    // runtime device buffers
    positions_dev: DeviceBuf,
    anchor_pos_dev: DeviceBuf,
    token_id_dev: DeviceBuf,
    seed_emb_f16: DeviceBuf,
    prev_emb_f16: DeviceBuf,
    concat_f16: DeviceBuf,
    fused_f16: DeviceBuf,
    block_f16: DeviceBuf,
    cur_f16: DeviceBuf,
    q_a_f16: DeviceBuf,
    qr_f16: DeviceBuf,
    q_raw_f16: DeviceBuf,
    q_full_f16: DeviceBuf,
    kv_cmpr_pe_f16: DeviceBuf,
    draft_kv_f16: DeviceBuf,
    attn_latent_f16: DeviceBuf,
    attn_v_f16: DeviceBuf,
    attn_gate_f16: DeviceBuf,
    gated_f16: DeviceBuf,
    o_out_f16: DeviceBuf,
    ffn_gate_f16: DeviceBuf,
    ffn_up_f16: DeviceBuf,
    ffn_act_f16: DeviceBuf,
    ffn_out_f16: DeviceBuf,
    step_states_f16: DeviceBuf,
    base_logits_f32: DeviceBuf,
    lc_concat_f16: DeviceBuf,
    lc_gate_f16: DeviceBuf,
    lc_up_f16: DeviceBuf,
    lc_act_f16: DeviceBuf,
    low_f32: DeviceBuf,
    /// Single 8-byte contiguous device result slot: `[0..4)` = argmax token id
    /// (i32), `[4..8)` = confidence probability (f32).
    lc_result_dev: DeviceBuf,
    scratch_f16: DeviceBuf,
}

impl DFly21Drafter {
    /// Load a DFly2.1 safetensors checkpoint from `path`, quantizing the large
    /// 2D linears to Q4_K (repacked on CUDA) on upload.
    pub fn load(path: &Path, cfg: Dfly21Config, stream: &CudaStream) -> Result<Self> {
        cfg.validate()?;
        let sf = SafetensorsFile::open(path)?;
        let p = "model.dfly_layers";
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let q_lora = cfg.q_lora_rank;
        let kv_rank = cfg.kv_lora_rank;
        let qk_nope = cfg.qk_nope_head_dim;
        let qk_rope = cfg.qk_rope_head_dim;
        let v_head = cfg.v_head_dim;
        let qk_tot = qk_nope + qk_rope;
        let inter = cfg.intermediate_size;
        let lc_inter = cfg.lc_inter;
        let lc_rank = cfg.lc_rank;
        let n_vocab = cfg.n_vocab;

        let mut pending: Vec<Vec<u8>> = Vec::new();
        let mut q4_stage: Option<DeviceBuf> = None;
        let mut q4_repack_bytes = 0usize;

        // mtp_fusion
        let enorm = upload_f32_tensor(&sf, &format!("{p}.mtp_fusion.enorm.weight"), n_embd, stream, &mut pending)?;
        let hnorm = upload_f32_tensor(&sf, &format!("{p}.mtp_fusion.hnorm.weight"), n_embd, stream, &mut pending)?;
        let eh_proj = upload_linear_tensor(
            &sf,
            &format!("{p}.mtp_fusion.eh_proj.weight"),
            n_embd,
            2 * n_embd,
            stream,
            &mut pending,
            &mut q4_stage,
            &mut q4_repack_bytes,
        )?;
        let gate = upload_f32_tensor(&sf, &format!("{p}.mtp_fusion.gate"), n_embd, stream, &mut pending)?;
        let gate1 = upload_f32_tensor(&sf, &format!("{p}.mtp_fusion.gate1"), n_embd, stream, &mut pending)?;
        let gate2 = upload_f32_tensor(&sf, &format!("{p}.mtp_fusion.gate2"), n_embd, stream, &mut pending)?;

        // layers
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let lp = format!("{p}.{i}");
            let input_layernorm = upload_f32_tensor(
                &sf,
                &format!("{lp}.input_layernorm.weight"),
                n_embd,
                stream,
                &mut pending,
            )?;
            let post_attention_layernorm = upload_f32_tensor(
                &sf,
                &format!("{lp}.post_attention_layernorm.weight"),
                n_embd,
                stream,
                &mut pending,
            )?;
            let q_a_proj = upload_linear_tensor(
                &sf,
                &format!("{lp}.self_attn.q_a_proj.weight"),
                q_lora,
                n_embd,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let q_a_layernorm = upload_f32_tensor(
                &sf,
                &format!("{lp}.self_attn.q_a_layernorm.weight"),
                q_lora,
                stream,
                &mut pending,
            )?;
            let q_b_proj = upload_linear_tensor(
                &sf,
                &format!("{lp}.self_attn.q_b_proj.weight"),
                n_head * qk_tot,
                q_lora,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let kv_a_proj = upload_linear_tensor(
                &sf,
                &format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
                kv_rank + qk_rope,
                n_embd,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let kv_a_layernorm = upload_f32_tensor(
                &sf,
                &format!("{lp}.self_attn.kv_a_layernorm.weight"),
                kv_rank,
                stream,
                &mut pending,
            )?;
            let kv_b_name = format!("{lp}.self_attn.kv_b_proj.weight");
            let kv_b_raw = require_shape(
                &sf,
                &kv_b_name,
                &[n_head * (qk_nope + v_head), kv_rank],
            )?;
            let (wk_q8, wv_q8) = split_kv_b_proj_bf16(kv_b_raw, n_head, qk_nope, v_head, kv_rank)
                .with_context(|| format!("splitting {kv_b_name}"))?;
            let mut wk_b = alloc_dev(wk_q8.len(), &kv_b_name)?;
            wk_b.copy_from_host_on(&wk_q8, stream.raw())?;
            pending.push(wk_q8);
            let mut wv_b = alloc_dev(wv_q8.len(), &kv_b_name)?;
            wv_b.copy_from_host_on(&wv_q8, stream.raw())?;
            pending.push(wv_q8);
            let attn_sinks = upload_f32_tensor(
                &sf,
                &format!("{lp}.self_attn.learnable_sink_param"),
                n_head,
                stream,
                &mut pending,
            )?;
            let linear_gate = upload_linear_tensor(
                &sf,
                &format!("{lp}.self_attn.linear_gate.weight"),
                n_head * v_head,
                n_embd,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let o_proj = upload_linear_tensor(
                &sf,
                &format!("{lp}.self_attn.o_proj.weight"),
                n_embd,
                n_head * v_head,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let post_proj_norm = upload_f32_tensor(
                &sf,
                &format!("{lp}.self_attn.post_proj_norm.weight"),
                n_embd,
                stream,
                &mut pending,
            )?;
            let mlp_gate = upload_linear_tensor(
                &sf,
                &format!("{lp}.mlp.gate_proj.weight"),
                inter,
                n_embd,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let mlp_up = upload_linear_tensor(
                &sf,
                &format!("{lp}.mlp.up_proj.weight"),
                inter,
                n_embd,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            let mlp_down = upload_linear_tensor(
                &sf,
                &format!("{lp}.mlp.down_proj.weight"),
                n_embd,
                inter,
                stream,
                &mut pending,
                &mut q4_stage,
                &mut q4_repack_bytes,
            )?;
            layers.push(DflyLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
                kv_a_proj,
                kv_a_layernorm,
                wk_b,
                wv_b,
                attn_sinks,
                linear_gate,
                o_proj,
                post_proj_norm,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
        }

        let final_norm = upload_f32_tensor(
            &sf,
            &format!("{p}.final_norm.weight"),
            n_embd,
            stream,
            &mut pending,
        )?;

        // logit_correction
        let lc_p = format!("{p}.logit_correction");
        let lc_hidden_norm = upload_f32_tensor(
            &sf,
            &format!("{lc_p}.hidden_norm.weight"),
            n_embd,
            stream,
            &mut pending,
        )?;
        let lc_embed_norm = upload_f32_tensor(
            &sf,
            &format!("{lc_p}.embed_norm.weight"),
            n_embd,
            stream,
            &mut pending,
        )?;
        let lc_gate = upload_linear_tensor(
            &sf,
            &format!("{lc_p}.gate_proj.weight"),
            lc_inter,
            2 * n_embd,
            stream,
            &mut pending,
            &mut q4_stage,
            &mut q4_repack_bytes,
        )?;
        let lc_up = upload_linear_tensor(
            &sf,
            &format!("{lc_p}.up_proj.weight"),
            lc_inter,
            2 * n_embd,
            stream,
            &mut pending,
            &mut q4_stage,
            &mut q4_repack_bytes,
        )?;
        let lc_down_bf16 = upload_bf16_2d_tensor(
            &sf,
            &format!("{lc_p}.down_proj.weight"),
            lc_rank,
            lc_inter,
            stream,
        )?;
        let lc_out_bf16 = upload_bf16_2d_tensor(
            &sf,
            &format!("{lc_p}.out_proj.weight"),
            n_vocab,
            lc_rank,
            stream,
        )?;

        let slot_scale_raw = {
            let info = sf
                .tensor_info(&format!("{lc_p}.slot_scale"))
                .ok_or_else(|| anyhow!("missing DFly2.1 tensor: {lc_p}.slot_scale"))?;
            ensure!(
                info.dtype == "BF16",
                "DFly2.1 slot_scale: expected BF16, found {}",
                info.dtype
            );
            ensure!(
                info.shape.as_slice() == [cfg.num_slots] || info.shape.as_slice() == [1, cfg.num_slots],
                "DFly2.1 slot_scale: expected [{}], found {:?}",
                cfg.num_slots,
                info.shape
            );
            sf.tensor_bytes(&format!("{lc_p}.slot_scale"))?
        };
        let slot_scale = bf16_to_f32_vec(slot_scale_raw);
        ensure!(
            slot_scale.len() == cfg.num_slots,
            "DFly2.1 slot_scale length mismatch"
        );

        // confidence_head.proj
        let conf_in = n_embd + if cfg.conf_with_lc { lc_rank } else { 0 };
        let conf_w_raw = require_shape(
            &sf,
            &format!("{p}.confidence_head.proj.weight"),
            &[1, conf_in],
        )?;
        let conf_w_vals = f32_bytes(&bf16_to_f32_vec(conf_w_raw));
        let mut conf_w = alloc_dev(conf_w_vals.len(), "confidence_head weight")?;
        conf_w.copy_from_host_on(&conf_w_vals, stream.raw())?;
        pending.push(conf_w_vals);
        let conf_bias_raw = require_1d_or_row(&sf, &format!("{p}.confidence_head.proj.bias"), 1)?;
        let conf_bias = bf16_to_f32_vec(conf_bias_raw)[0];

        // All host sources may now be released.
        stream.sync()?;
        drop(pending);
        drop(q4_stage);
        drop(sf);
        if q4_repack_bytes > 0 {
            eprintln!(
                "DFly2.1 weights quantized to Q4_K_REPACK: {:.1} MiB",
                q4_repack_bytes as f64 / (1024.0 * 1024.0)
            );
        }

        let rows = MAX_DFLY_ROWS;
        let alloc = |n: usize, what: &str| alloc_dev(n, what);
        let scratch_bytes = 8usize << 20;

        let drafter = Self {
            cfg: cfg.clone(),
            enorm,
            hnorm,
            eh_proj,
            gate,
            gate1,
            gate2,
            layers,
            final_norm,
            lc_hidden_norm,
            lc_embed_norm,
            lc_gate,
            lc_up,
            lc_down_bf16,
            lc_out_bf16,
            slot_scale,
            conf_w,
            conf_bias,
            mask_emb_f16: None,
            mask_token_host: PinnedHostBuf::new(4)?,
            seed_token_host: PinnedHostBuf::new(4)?,
            step_token_host: PinnedHostBuf::new(4)?,
            positions_host: PinnedHostBuf::new(rows * 4)?,
            anchor_pos_host: PinnedHostBuf::new(4)?,
            lc_result_host: PinnedHostBuf::new(8)?,
            emb_stage_host: PinnedHostBuf::new(n_embd * 2)?,
            use_cuda_graph: true,
            cuda_graphs: HashMap::new(),
            lc_graphs: (0..rows).map(|_| None).collect(),
            positions_dev: alloc(rows * 4, "positions")?,
            anchor_pos_dev: alloc(4, "anchor_pos")?,
            token_id_dev: alloc(4, "token_id")?,
            seed_emb_f16: alloc(n_embd * 2, "seed_emb")?,
            prev_emb_f16: alloc(n_embd * 2, "prev_emb")?,
            concat_f16: alloc(2 * n_embd * 2, "concat")?,
            fused_f16: alloc(n_embd * 2, "fused")?,
            block_f16: alloc(rows * n_embd * 2, "block")?,
            cur_f16: alloc(rows * n_embd * 2, "cur")?,
            q_a_f16: alloc(rows * q_lora * 2, "q_a")?,
            qr_f16: alloc(rows * q_lora * 2, "qr")?,
            q_raw_f16: alloc(rows * n_head * qk_tot * 2, "q_raw")?,
            q_full_f16: alloc(rows * n_head * (kv_rank + qk_rope) * 2, "q_full")?,
            kv_cmpr_pe_f16: alloc(rows * (kv_rank + qk_rope) * 2, "kv_cmpr_pe")?,
            draft_kv_f16: alloc(rows * (kv_rank + qk_rope) * 2, "draft_kv")?,
            attn_latent_f16: alloc(rows * n_head * kv_rank * 2, "attn_latent")?,
            attn_v_f16: alloc(rows * n_head * v_head * 2, "attn_v")?,
            attn_gate_f16: alloc(rows * n_head * v_head * 2, "attn_gate")?,
            gated_f16: alloc(rows * n_head * v_head * 2, "gated")?,
            o_out_f16: alloc(rows * n_embd * 2, "o_out")?,
            ffn_gate_f16: alloc(rows * inter * 2, "ffn_gate")?,
            ffn_up_f16: alloc(rows * inter * 2, "ffn_up")?,
            ffn_act_f16: alloc(rows * inter * 2, "ffn_act")?,
            ffn_out_f16: alloc(rows * n_embd * 2, "ffn_out")?,
            step_states_f16: alloc(rows * n_embd * 2, "step_states")?,
            base_logits_f32: alloc(rows * n_vocab * 4, "base_logits")?,
            lc_concat_f16: alloc(2 * n_embd * 2, "lc_concat")?,
            lc_gate_f16: alloc(lc_inter * 2, "lc_gate")?,
            lc_up_f16: alloc(lc_inter * 2, "lc_up")?,
            lc_act_f16: alloc(lc_inter * 2, "lc_act")?,
            low_f32: alloc(lc_rank * 4, "lc_low")?,
            lc_result_dev: alloc(8, "lc_result")?,
            scratch_f16: alloc(scratch_bytes, "scratch")?,
        };
        Ok(drafter)
    }

    fn ensure_mask_emb(&mut self, ctx: &DflyTargetCtx<'_>) -> Result<()> {
        if self.mask_emb_f16.is_some() {
            return Ok(());
        }
        let n_embd = self.cfg.n_embd;
        let mask_token_id = self.cfg.mask_token_id;
        let mut mask_emb = alloc_dev(n_embd * 2, "mask_emb")?;
        Self::lookup_embd_to_dev(
            ctx.tok_embd,
            mask_token_id,
            &mut mask_emb,
            n_embd,
            &mut self.emb_stage_host,
            &mut self.mask_token_host,
            &mut self.token_id_dev,
            ctx.stream,
        )
        .context("DFly2.1 mask embedding lookup")?;
        self.mask_emb_f16 = Some(mask_emb);
        Ok(())
    }

    /// Switch CUDA Graph capture/replay of the 5-layer MLA + final_norm +
    /// batched LM-head block on or off.
    pub fn set_use_cuda_graph(&mut self, enabled: bool) {
        self.use_cuda_graph = enabled;
    }

    /// Whether CUDA Graph capture/replay is enabled.
    pub fn use_cuda_graph(&self) -> bool {
        self.use_cuda_graph
    }

    /// Dequantize/delegate one token embedding row into a device FP16 row.
    fn lookup_embd_to_dev(
        embd: DflyTokenEmbd<'_>,
        token_id: u32,
        dst: &mut DeviceBuf,
        n_embd: usize,
        emb_stage_host: &mut PinnedHostBuf,
        token_host: &mut PinnedHostBuf,
        token_id_dev: &mut DeviceBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        match embd {
            DflyTokenEmbd::Gpu(buf, dtype) => {
                token_host.as_i32_mut_slice()[0] = token_id as i32;
                token_host.copy_to_device_range_on(token_id_dev, 0, 0, 4, stream)?;
                hy41_embd_lookup_f16(buf, dtype, token_id_dev, dst, 1, n_embd, stream)
            }
            DflyTokenEmbd::Cpu(bytes, dtype) => {
                {
                    let dst_u16 = unsafe {
                        std::slice::from_raw_parts_mut(
                            emb_stage_host.as_mut_ptr() as *mut u16,
                            n_embd,
                        )
                    };
                    dequant_embd_row_to_f16(bytes, dtype, token_id as usize, n_embd, dst_u16)?;
                }
                emb_stage_host.copy_to_device_range_on(dst, 0, 0, n_embd * 2, stream)
            }
        }
    }

    /// CUDA-Graph-safe block: MTP fusion + 5 MLA layers + final_norm + batched
    /// LM head. Writes `step_states_f16` and `base_logits_f32`.
    fn run_draft_block(
        &mut self,
        ctx: &DflyTargetCtx<'_>,
        target_hidden_f16: &DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let q_lora = self.cfg.q_lora_rank;
        let kv_rank = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let qk_rope = self.cfg.qk_rope_head_dim;
        let qk_tot = qk_nope + qk_rope;
        let v_head = self.cfg.v_head_dim;
        let inter = self.cfg.intermediate_size;
        let n_vocab = self.cfg.n_vocab;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let attn_scale = 1.0f32 / ((qk_nope + qk_rope) as f32).sqrt();
        let stream = ctx.stream;
        let cublas = ctx.cublas;

        // MTP fusion -> fused -> block.
        dfly_concat_rmsnorm_f16(
            &self.seed_emb_f16,
            0,
            &self.enorm,
            target_hidden_f16,
            0,
            &self.hnorm,
            &mut self.concat_f16,
            n_embd,
            eps,
            stream,
        )
        .context("DFly2.1 concat_rmsnorm")?;
        linear_quant_f16(
            cublas,
            &self.eh_proj.buf,
            self.eh_proj.dtype,
            &self.concat_f16,
            &mut self.fused_f16,
            &mut self.scratch_f16,
            1,
            n_embd,
            2 * n_embd,
            stream,
        )
        .context("DFly2.1 eh_proj")?;
        let mask_emb = self
            .mask_emb_f16
            .as_ref()
            .ok_or_else(|| anyhow!("DFly2.1 mask embedding missing"))?;
        dfly_build_fused_block_f16(
            &self.seed_emb_f16,
            mask_emb,
            &self.fused_f16,
            &self.gate,
            Some(&self.gate1),
            Some(&self.gate2),
            &mut self.block_f16,
            rows,
            n_embd,
            stream,
        )
        .context("DFly2.1 build_fused_block")?;

        // Five MLA layers reusing target KV caches.
        for i in 0..self.cfg.n_layers {
            let tl = self.cfg.target_kv_layers[i];
            let layer = &self.layers[i];

            rms_norm_f16(
                &self.block_f16,
                Some(&layer.input_layernorm),
                &mut self.cur_f16,
                rows,
                n_embd,
                eps,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: input_layernorm"))?;
            linear_quant_f16(
                cublas,
                &layer.q_a_proj.buf,
                layer.q_a_proj.dtype,
                &self.cur_f16,
                &mut self.q_a_f16,
                &mut self.scratch_f16,
                rows,
                q_lora,
                n_embd,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: q_a_proj"))?;
            rms_norm_f16(
                &self.q_a_f16,
                Some(&layer.q_a_layernorm),
                &mut self.qr_f16,
                rows,
                q_lora,
                eps,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: q_a_layernorm"))?;
            linear_quant_f16(
                cublas,
                &layer.q_b_proj.buf,
                layer.q_b_proj.dtype,
                &self.qr_f16,
                &mut self.q_raw_f16,
                &mut self.scratch_f16,
                rows,
                n_head * qk_tot,
                q_lora,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: q_b_proj"))?;
            linear_quant_f16(
                cublas,
                &layer.kv_a_proj.buf,
                layer.kv_a_proj.dtype,
                &self.cur_f16,
                &mut self.kv_cmpr_pe_f16,
                &mut self.scratch_f16,
                rows,
                kv_rank + qk_rope,
                n_embd,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: kv_a_proj"))?;
            hy41_mla_q_absorb_rope(
                &self.q_raw_f16,
                &layer.wk_b,
                GgmlType::Q8_0,
                &self.positions_dev,
                &mut self.q_full_f16,
                rows,
                n_head,
                qk_nope,
                qk_rope,
                kv_rank,
                rope_theta,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: mla_q_absorb_rope"))?;

            // Direct per-row norm+RoPE write; positions_dev[0] is the anchor.
            dfly_kv_norm_rope_direct_f16(
                &self.kv_cmpr_pe_f16,
                &layer.kv_a_layernorm,
                &self.positions_dev,
                &mut self.draft_kv_f16,
                rows,
                kv_rank,
                qk_rope,
                eps,
                rope_theta,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: kv_norm_rope_direct"))?;

            let selection = ctx.selected_pools[i];
            dfly_mla_attn_reuse_f16_v2(
                &self.q_full_f16,
                &ctx.kv_caches[tl],
                &self.draft_kv_f16,
                Some(&layer.attn_sinks),
                selection,
                &self.anchor_pos_dev,
                &mut self.attn_latent_f16,
                rows,
                n_head,
                kv_rank,
                qk_rope,
                attn_scale,
                ctx.kv_cache_caps[tl],
                ctx.kpool,
                ctx.n_sel_pools,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: mla_attn_reuse"))?;
            hy41_mla_v_absorb(
                &self.attn_latent_f16,
                &layer.wv_b,
                GgmlType::Q8_0,
                &mut self.attn_v_f16,
                rows,
                n_head,
                kv_rank,
                v_head,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: mla_v_absorb"))?;
            linear_quant_f16(
                cublas,
                &layer.linear_gate.buf,
                layer.linear_gate.dtype,
                &self.cur_f16,
                &mut self.attn_gate_f16,
                &mut self.scratch_f16,
                rows,
                n_head * v_head,
                n_embd,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: linear_gate"))?;
            gate_sigmoid_mul_f16(
                &self.attn_v_f16,
                &self.attn_gate_f16,
                &mut self.gated_f16,
                rows * n_head * v_head,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: gate_sigmoid_mul"))?;
            linear_quant_f16(
                cublas,
                &layer.o_proj.buf,
                layer.o_proj.dtype,
                &self.gated_f16,
                &mut self.o_out_f16,
                &mut self.scratch_f16,
                rows,
                n_embd,
                n_head * v_head,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: o_proj"))?;
            dfly_residual_post_norm_f16(
                &mut self.block_f16,
                &self.o_out_f16,
                Some(&layer.post_proj_norm),
                rows,
                n_embd,
                eps,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: attn residual"))?;

            rms_norm_f16(
                &self.block_f16,
                Some(&layer.post_attention_layernorm),
                &mut self.cur_f16,
                rows,
                n_embd,
                eps,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: post_attention_layernorm"))?;
            ffn_gate_up_swiglu_quant_f16(
                cublas,
                &layer.mlp_gate.buf,
                layer.mlp_gate.dtype,
                &layer.mlp_up.buf,
                layer.mlp_up.dtype,
                &self.cur_f16,
                &mut self.ffn_act_f16,
                Some(&mut self.ffn_gate_f16),
                Some(&mut self.ffn_up_f16),
                &mut self.scratch_f16,
                rows,
                inter,
                n_embd,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: mlp gate/up"))?;
            linear_quant_f16(
                cublas,
                &layer.mlp_down.buf,
                layer.mlp_down.dtype,
                &self.ffn_act_f16,
                &mut self.ffn_out_f16,
                &mut self.scratch_f16,
                rows,
                n_embd,
                inter,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: mlp down"))?;
            dfly_residual_post_norm_f16(
                &mut self.block_f16,
                &self.ffn_out_f16,
                None,
                rows,
                n_embd,
                eps,
                stream,
            )
            .with_context(|| format!("DFly2.1 layer {i}: mlp residual"))?;
        }

        // Final norm -> step states.
        rms_norm_f16(
            &self.block_f16,
            Some(&self.final_norm),
            &mut self.step_states_f16,
            rows,
            n_embd,
            eps,
            stream,
        )
        .context("DFly2.1 final_norm")?;

        // Batched base logits through the target's LM head.
        match ctx.output_weight_dtype {
            GgmlType::Bf16 => hy41_bf16_linear_f32(
                ctx.output_weight,
                &self.step_states_f16,
                &mut self.base_logits_f32,
                rows,
                n_vocab,
                n_embd,
                stream,
            )
            .context("DFly2.1 base logits (bf16)")?,
            GgmlType::F32 => hy41_f32_linear_f32(
                ctx.output_weight,
                &self.step_states_f16,
                &mut self.base_logits_f32,
                rows,
                n_vocab,
                n_embd,
                stream,
            )
            .context("DFly2.1 base logits (f32)")?,
            dt => linear_quant_f32(
                cublas,
                ctx.output_weight,
                dt,
                &self.step_states_f16,
                &mut self.base_logits_f32,
                &mut self.scratch_f16,
                rows,
                n_vocab,
                n_embd,
                stream,
            )
            .context("DFly2.1 base logits (quant)")?,
        }
        Ok(())
    }

    /// Enqueue the 7-kernel DFly2.1 logit-correction step for draft slot
    /// `step`: concat+RMSNorm, gate/up projections, SwiGLU, bf16 down
    /// projection, logit add + confidence head, and argmax. `tok_dev` (4 B)
    /// receives the winning token id and `conf_dev` (4 B) the confidence
    /// probability. Capture-safe: only kernels and cuBLAS GEMMs.
    fn launch_lc_step(
        &mut self,
        step: usize,
        cublas: &CublasHandle,
        stream: &CudaStream,
        tok_dev: &mut DeviceBuf,
        conf_dev: &mut DeviceBuf,
    ) -> Result<()> {
        let n_embd = self.cfg.n_embd;
        let lc_inter = self.cfg.lc_inter;
        let lc_rank = self.cfg.lc_rank;
        let n_vocab = self.cfg.n_vocab;
        let eps = self.cfg.rms_norm_eps;
        let step_h_off = step * n_embd * 2;
        let logits_off = step * n_vocab * 4;

        dfly_concat_rmsnorm_f16(
            &self.step_states_f16,
            step_h_off,
            &self.lc_hidden_norm,
            &self.prev_emb_f16,
            0,
            &self.lc_embed_norm,
            &mut self.lc_concat_f16,
            n_embd,
            eps,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: concat_rmsnorm"))?;
        linear_quant_f16(
            cublas,
            &self.lc_gate.buf,
            self.lc_gate.dtype,
            &self.lc_concat_f16,
            &mut self.lc_gate_f16,
            &mut self.scratch_f16,
            1,
            lc_inter,
            2 * n_embd,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: gate_proj"))?;
        linear_quant_f16(
            cublas,
            &self.lc_up.buf,
            self.lc_up.dtype,
            &self.lc_concat_f16,
            &mut self.lc_up_f16,
            &mut self.scratch_f16,
            1,
            lc_inter,
            2 * n_embd,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: up_proj"))?;
        swiglu_f16(
            &self.lc_gate_f16,
            &self.lc_up_f16,
            &mut self.lc_act_f16,
            lc_inter,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: swiglu"))?;
        hy41_bf16_linear_f32(
            &self.lc_down_bf16,
            &self.lc_act_f16,
            &mut self.low_f32,
            1,
            lc_rank,
            lc_inter,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: down_proj"))?;
        dfly_logit_add_and_conf(
            &mut self.base_logits_f32,
            logits_off,
            &self.lc_out_bf16,
            &self.low_f32,
            self.slot_scale[step],
            &self.step_states_f16,
            step_h_off,
            &self.conf_w,
            self.conf_bias,
            conf_dev,
            n_vocab,
            n_embd,
            lc_rank,
            self.cfg.conf_with_lc,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: logit_add_and_conf"))?;
        argmax_f32_at(
            &self.base_logits_f32,
            logits_off,
            n_vocab,
            tok_dev,
            stream,
        )
        .with_context(|| format!("DFly2.1 LC step {step}: argmax"))
    }

    /// Capture (lazily) the logit-correction CUDA Graph for draft slot `step`:
    /// the 7-kernel sequence followed by the single 8-byte result D2H.
    fn capture_lc_graph(
        &mut self,
        step: usize,
        cublas: &CublasHandle,
        stream: &CudaStream,
    ) -> Result<()> {
        stream
            .sync()
            .context("syncing stream before DFly2.1 LC CUDA graph capture")?;
        let mut graph = self.lc_graphs[step].take().unwrap_or_default();
        graph.begin_capture(stream)?;
        let res: Result<()> = (|| {
            // SAFETY: the views alias the owning 8-byte `lc_result_dev` for
            // the duration of capture; the owner is never reallocated.
            let mut tok_view = unsafe { self.lc_result_dev.alias_slice(0, 4)? };
            let mut conf_view = unsafe { self.lc_result_dev.alias_slice(4, 4)? };
            self.launch_lc_step(step, cublas, stream, &mut tok_view, &mut conf_view)?;
            self.lc_result_host
                .copy_from_device_range_on(&self.lc_result_dev, 0, 0, 8, stream)?;
            Ok(())
        })();
        match res {
            Ok(()) => {
                graph.end_capture(stream)?;
                self.lc_graphs[step] = Some(graph);
                Ok(())
            }
            Err(err) => {
                let _ = graph.end_capture(stream);
                Err(err).with_context(|| {
                    format!("capturing DFly2.1 LC CUDA graph (step {step})")
                })
            }
        }
    }

    /// Draft up to `draft_n` greedy tokens starting after `seed_token` at
    /// `anchor_pos`. `target_hidden_f16` is the target's post-`output_norm`
    /// hidden state at position `anchor_pos - 1`.
    ///
    /// Stops early when the cumulative confidence probability drops below
    /// `conf_thresh` (the rejected token itself is not included).
    pub fn draft_tokens(
        &mut self,
        seed_token: u32,
        anchor_pos: usize,
        target_hidden_f16: &DeviceBuf,
        draft_n: usize,
        conf_thresh: f32,
        ctx: &DflyTargetCtx<'_>,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_with_confs(
            seed_token,
            anchor_pos,
            target_hidden_f16,
            draft_n,
            conf_thresh,
            ctx,
        )
        .map(|r| r.tokens)
    }

    /// Same as [`Self::draft_tokens`], but also returns the per-slot
    /// confidence probability for every emitted draft token. Used by the
    /// throughput-optimal dynamic draft-length scheduler
    /// ([`select_optimal_draft_len`]).
    ///
    /// Stops early when `early_cum_floor > 0.0` and the cumulative confidence
    /// probability drops below it (the rejected token itself is not included).
    pub fn draft_tokens_with_confs(
        &mut self,
        seed_token: u32,
        anchor_pos: usize,
        target_hidden_f16: &DeviceBuf,
        draft_n: usize,
        early_cum_floor: f32,
        ctx: &DflyTargetCtx<'_>,
    ) -> Result<DraftStepResult> {
        let n_embd = self.cfg.n_embd;

        let rows = draft_n
            .min(self.cfg.max_draft_slots)
            .min(MAX_DFLY_ROWS);
        if rows == 0 {
            return Ok(DraftStepResult::default());
        }
        ensure!(
            target_hidden_f16.bytes() >= n_embd * 2,
            "DFly2.1 target_hidden buffer too small: {} < {}",
            target_hidden_f16.bytes(),
            n_embd * 2
        );
        ensure!(
            anchor_pos < i32::MAX as usize && anchor_pos + rows <= i32::MAX as usize,
            "DFly2.1 anchor_pos {anchor_pos} out of i32 range"
        );
        ensure!(
            self.layers.len() == self.cfg.n_layers
                && ctx.kv_caches.len() > *self.cfg.target_kv_layers.iter().max().unwrap()
                && ctx.kv_cache_caps.len() > *self.cfg.target_kv_layers.iter().max().unwrap()
                && ctx.selected_pools.len() >= self.cfg.n_layers,
            "DFly2.1 target context mismatch"
        );

        let stream = ctx.stream;
        let cublas = ctx.cublas;

        self.ensure_mask_emb(ctx)?;

        // 1. Seed embedding from target tok_embd (GPU table or host bytes).
        Self::lookup_embd_to_dev(
            ctx.tok_embd,
            seed_token,
            &mut self.seed_emb_f16,
            n_embd,
            &mut self.emb_stage_host,
            &mut self.seed_token_host,
            &mut self.token_id_dev,
            stream,
        )
        .context("DFly2.1 seed embedding lookup")?;

        // 2. RoPE positions [(anchor_pos - rope_delta) .. + rows) and target
        //    KV cache anchor [anchor_pos]. For pure text (rope_delta == 0)
        //    they are identical; after multimodal M-RoPE prefill they split
        //    cleanly while keeping CUDA Graph capture/replay intact.
        {
            let rope_start = (anchor_pos as i32) - ctx.rope_delta;
            let h = self.positions_host.as_i32_mut_slice();
            for i in 0..rows {
                h[i] = rope_start + (i as i32);
            }
            self.anchor_pos_host.as_i32_mut_slice()[0] = anchor_pos as i32;
        }
        self.positions_host
            .copy_to_device_range_on(&mut self.positions_dev, 0, 0, rows * 4, stream)?;
        self.anchor_pos_host
            .copy_to_device_range_on(&mut self.anchor_pos_dev, 0, 0, 4, stream)?;

        // prev_emb starts as seed embedding.
        copy_d2d(
            &mut self.prev_emb_f16,
            0,
            &self.seed_emb_f16,
            0,
            n_embd * 2,
            stream,
        )?;

        // 3. MTP fusion + 5 MLA layers + final_norm + batched LM head.
        //    Captured as one CUDA Graph keyed by all fixed shape/pointer inputs.
        let mut sparse_mask = 0u8;
        for (i, sel) in ctx.selected_pools[..self.cfg.n_layers].iter().enumerate() {
            if sel.is_some() && i < 8 {
                sparse_mask |= 1u8 << i;
            }
        }
        // Hash every reused target KV cache pointer (+ capacity) and every
        // exported `selected_pools` pointer so the cached graph can never be
        // replayed against reallocated KV pools or selections.
        let mut kv_hash: usize = 0;
        for &tl in &self.cfg.target_kv_layers {
            kv_hash = kv_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(ctx.kv_caches[tl].as_ptr() as usize)
                .wrapping_add(ctx.kv_cache_caps[tl].wrapping_mul(0x1000_0000_1B3));
        }
        let mut sel_hash: usize = 0;
        for sel in ctx.selected_pools[..self.cfg.n_layers].iter() {
            let p = sel.map(|b| b.as_ptr() as usize).unwrap_or(0);
            sel_hash = sel_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(p);
        }
        let key = (
            rows,
            sparse_mask,
            ctx.output_weight.as_ptr() as usize,
            target_hidden_f16.as_ptr() as usize,
            kv_hash,
            sel_hash,
        );
        let mut ran_graph = false;
        if self.use_cuda_graph {
            if !self.cuda_graphs.contains_key(&key) {
                // Ensure pre-capture staging is complete before capture begins.
                stream.sync()?;
                let mut graph = CudaGraph::new();
                let capture_res: Result<()> = (|| {
                    graph.begin_capture(stream)?;
                    if let Err(e) = self.run_draft_block(ctx, target_hidden_f16, rows) {
                        let _ = graph.end_capture(stream);
                        return Err(e);
                    }
                    graph.end_capture(stream)
                })();
                if let Ok(()) = capture_res {
                    self.cuda_graphs.insert(key, graph);
                }
            }
            if let Some(graph) = self.cuda_graphs.get(&key) {
                graph.launch(stream)?;
                ran_graph = true;
            }
        }
        if !ran_graph {
            self.run_draft_block(ctx, target_hidden_f16, rows)?;
        }

        // 7. Sequential Logit Correction + argmax + confidence gate.
        //    Each step's 7-kernel sequence + single 8-byte result D2H is
        //    captured into `lc_graphs[step]` when CUDA Graphs are enabled.
        let prof_conf = std::env::var_os("BAKU2_PROFILE").is_some();
        let mut conf_trace: Vec<(f32, f32)> = Vec::with_capacity(rows);
        let mut cum_prob = 1.0f32;
        let mut draft_tokens = Vec::with_capacity(rows);
        let mut draft_confs = Vec::with_capacity(rows);
        for step in 0..rows {
            let (tok_id, conf_prob) = if self.use_cuda_graph {
                let captured = self.lc_graphs[step]
                    .as_ref()
                    .map(|g| g.is_captured())
                    .unwrap_or(false);
                if !captured {
                    self.capture_lc_graph(step, cublas, stream)?;
                }
                self.lc_graphs[step]
                    .as_ref()
                    .ok_or_else(|| {
                        anyhow!("DFly2.1 LC CUDA graph missing after capture (step {step})")
                    })?
                    .launch(stream)?;
                stream.sync()?;
                let tok = self.lc_result_host.as_i32_slice()[0] as u32;
                let conf = self.lc_result_host.as_f32_slice()[1];
                (tok, conf)
            } else {
                // Eager fallback: one contiguous 8-byte D2H per slot.
                let mut tok_view = unsafe { self.lc_result_dev.alias_slice(0, 4)? };
                let mut conf_view = unsafe { self.lc_result_dev.alias_slice(4, 4)? };
                self.launch_lc_step(step, cublas, stream, &mut tok_view, &mut conf_view)?;
                self.lc_result_host
                    .copy_from_device_range_on(&self.lc_result_dev, 0, 0, 8, stream)?;
                stream.sync()?;
                let tok = self.lc_result_host.as_i32_slice()[0] as u32;
                let conf = self.lc_result_host.as_f32_slice()[1];
                (tok, conf)
            };
            cum_prob *= conf_prob;
            if prof_conf {
                conf_trace.push((conf_prob, cum_prob));
            }
            if early_cum_floor > 0.0 && cum_prob < early_cum_floor {
                break;
            }
            draft_tokens.push(tok_id);
            draft_confs.push(conf_prob);
            if step + 1 < rows {
                Self::lookup_embd_to_dev(
                    ctx.tok_embd,
                    tok_id,
                    &mut self.prev_emb_f16,
                    n_embd,
                    &mut self.emb_stage_host,
                    &mut self.step_token_host,
                    &mut self.token_id_dev,
                    stream,
                )
                .with_context(|| format!("DFly2.1 LC step {step}: next prev_emb lookup"))?;
            }
        }
        if prof_conf {
            let slots: Vec<String> = conf_trace
                .iter()
                .map(|(c, cu)| format!("({c:.3},{cu:.3})"))
                .collect();
            eprintln!(
                "[PROF DFLY_CONF pos={anchor_pos}] drafted={}/{} thresh={:.2} slots=[{}]",
                draft_tokens.len(),
                rows,
                early_cum_floor,
                slots.join(", ")
            );
        }
        Ok(DraftStepResult {
            tokens: draft_tokens,
            confs: draft_confs,
        })
    }

    /// Total GPU bytes owned by this drafter (weights, reusable workspaces,
    /// and the lazily allocated mask embedding if present).
    pub fn vram_bytes(&self) -> usize {
        let mut total = self.enorm.bytes()
            + self.hnorm.bytes()
            + self.eh_proj.bytes()
            + self.gate.bytes()
            + self.gate1.bytes()
            + self.gate2.bytes()
            + self.final_norm.bytes()
            + self.lc_hidden_norm.bytes()
            + self.lc_embed_norm.bytes()
            + self.lc_gate.bytes()
            + self.lc_up.bytes()
            + self.lc_down_bf16.bytes()
            + self.lc_out_bf16.bytes()
            + self.conf_w.bytes();
        if let Some(mask) = &self.mask_emb_f16 {
            total += mask.bytes();
        }
        for layer in &self.layers {
            total += layer.input_layernorm.bytes()
                + layer.post_attention_layernorm.bytes()
                + layer.q_a_proj.bytes()
                + layer.q_a_layernorm.bytes()
                + layer.q_b_proj.bytes()
                + layer.kv_a_proj.bytes()
                + layer.kv_a_layernorm.bytes()
                + layer.wk_b.bytes()
                + layer.wv_b.bytes()
                + layer.attn_sinks.bytes()
                + layer.linear_gate.bytes()
                + layer.o_proj.bytes()
                + layer.post_proj_norm.bytes()
                + layer.mlp_gate.bytes()
                + layer.mlp_up.bytes()
                + layer.mlp_down.bytes();
        }
        total
            + self.positions_dev.bytes()
            + self.token_id_dev.bytes()
            + self.seed_emb_f16.bytes()
            + self.prev_emb_f16.bytes()
            + self.concat_f16.bytes()
            + self.fused_f16.bytes()
            + self.block_f16.bytes()
            + self.cur_f16.bytes()
            + self.q_a_f16.bytes()
            + self.qr_f16.bytes()
            + self.q_raw_f16.bytes()
            + self.q_full_f16.bytes()
            + self.kv_cmpr_pe_f16.bytes()
            + self.draft_kv_f16.bytes()
            + self.attn_latent_f16.bytes()
            + self.attn_v_f16.bytes()
            + self.attn_gate_f16.bytes()
            + self.gated_f16.bytes()
            + self.o_out_f16.bytes()
            + self.ffn_gate_f16.bytes()
            + self.ffn_up_f16.bytes()
            + self.ffn_act_f16.bytes()
            + self.ffn_out_f16.bytes()
            + self.step_states_f16.bytes()
            + self.base_logits_f32.bytes()
            + self.lc_concat_f16.bytes()
            + self.lc_gate_f16.bytes()
            + self.lc_up_f16.bytes()
            + self.lc_act_f16.bytes()
            + self.low_f32.bytes()
            + self.lc_result_dev.bytes()
            + self.scratch_f16.bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = vec![0u8; vals.len() * 2];
        for (i, &v) in vals.iter().enumerate() {
            let bits = v.to_bits();
            let bf = ((bits + 0x8000 + ((bits >> 16) & 1)) >> 16) as u16;
            out[i * 2..i * 2 + 2].copy_from_slice(&bf.to_le_bytes());
        }
        out
    }

    #[test]
    fn dfly_config_defaults() {
        let cfg = Dfly21Config::hy41_flash();
        cfg.validate().unwrap();
        assert_eq!(cfg.n_layers, 5);
        assert_eq!(cfg.target_kv_layers, vec![25, 29, 33, 37, 41]);
        assert_eq!(cfg.n_head, 32);
        assert_eq!(cfg.n_embd, 3072);
        assert_eq!(cfg.mask_token_id, 120009);
        assert_eq!(cfg.max_draft_slots, 7);
    }

    const TEST_T_VERIFY_MS: [f64; 9] =
        [0.0, 55.0, 72.0, 88.0, 102.0, 115.0, 128.0, 140.0, 152.0];

    #[test]
    fn test_select_optimal_draft_len_high_conf_takes_all_7() {
        let confs = [0.98f32; 7];
        assert_eq!(
            select_optimal_draft_len(&confs, 2.15, &TEST_T_VERIFY_MS),
            7
        );
    }

    #[test]
    fn test_select_optimal_draft_len_keeps_profitable_mid_conf() {
        // Real Phase 8 trace where cum = 0.496 < 0.55 (old fixed floor cut at 3).
        let confs = [0.994f32, 0.800, 0.735, 0.848];
        assert_eq!(
            select_optimal_draft_len(&confs, 2.15, &TEST_T_VERIFY_MS),
            4
        );
    }

    #[test]
    fn test_select_optimal_draft_len_drops_marginal_junk() {
        let confs = [0.95f32, 0.90, 0.12, 0.90];
        assert_eq!(
            select_optimal_draft_len(&confs, 2.15, &TEST_T_VERIFY_MS),
            2
        );
    }

    #[test]
    fn test_select_optimal_draft_len_low_slot0_returns_0() {
        let confs = [0.10f32, 0.90];
        assert_eq!(
            select_optimal_draft_len(&confs, 2.15, &TEST_T_VERIFY_MS),
            0
        );
    }

    #[test]
    fn test_select_optimal_draft_len_empty_and_nan() {
        assert_eq!(
            select_optimal_draft_len(&[], 2.15, &TEST_T_VERIFY_MS),
            0
        );
        let confs = [f32::NAN, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98];
        assert_eq!(
            select_optimal_draft_len(&confs, 2.15, &TEST_T_VERIFY_MS),
            0
        );
        // NaN is treated as 0.0, so it must not be preferred over m = 0.
        let confs = [0.9f32, f32::INFINITY, 0.9];
        assert_eq!(
            select_optimal_draft_len(&confs, 2.15, &TEST_T_VERIFY_MS),
            1
        );
        // Negative timing is clamped: t_draft=-5.0 behaves like 0.0, and
        // t_verify=0.0 is floored to 1e-3 (flat verify cost -> take all 7).
        let bad_tv = [0.0; 9];
        assert_eq!(
            select_optimal_draft_len(&[0.98f32; 7], -5.0, &bad_tv),
            select_optimal_draft_len(&[0.98f32; 7], 0.0, &bad_tv)
        );
        assert_eq!(select_optimal_draft_len(&[0.98f32; 7], 0.0, &bad_tv), 7);
    }

    #[test]
    fn safetensors_roundtrip_and_shape_validation() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("baku2_dfly_test_{}.safetensors", std::process::id()));
        let a_vals = vec![1.0f32, -2.0, 0.5, 3.0];
        let a_bytes = bf16_bytes(&a_vals);
        let b_vals = vec![0.25f32, 0.5, 0.75, 1.0, -1.0, 2.0];
        let b_bytes = bf16_bytes(&b_vals);
        let header = serde_json::json!({
            "a.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, a_bytes.len()]},
            "b.weight": {"dtype": "BF16", "shape": [6], "data_offsets": [a_bytes.len(), a_bytes.len() + b_bytes.len()]},
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&a_bytes);
        file_bytes.extend_from_slice(&b_bytes);
        std::fs::write(&path, &file_bytes).unwrap();

        let sf = SafetensorsFile::open(&path).unwrap();
        let info = sf.tensor_info("a.weight").unwrap();
        assert_eq!(info.shape, vec![2, 2]);
        assert_eq!(bf16_to_f32_vec(sf.tensor_bytes("a.weight").unwrap()), a_vals);
        assert_eq!(bf16_to_f32_vec(sf.tensor_bytes("b.weight").unwrap()), b_vals);
        let err = require_shape(&sf, "a.weight", &[4, 1]).unwrap_err();
        assert!(err.to_string().contains("expected shape"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn q8_0_quantize_bf16_accuracy() {
        let mut rng = 0x1234_5678u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 48) as u32 as f32 / 65536.0 - 1.0) * 1.7
        };
        let rows = 5usize;
        let cols = 64usize;
        let vals: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
        let bf = bf16_bytes(&vals);
        let q8 = quantize_bf16_matrix_to_q8_0(&bf, rows, cols).unwrap();
        assert_eq!(q8.len(), rows * (cols / 32) * 34);
        // Dequantize and check max error stays within Q8_0 error bounds.
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for b in 0..cols / 32 {
                let base = r * (cols / 32) * 34 + b * 34;
                let d = half::f16::from_le_bytes([q8[base], q8[base + 1]]).to_f32();
                for j in 0..32 {
                    let q = q8[base + 2 + j] as i8 as f32;
                    let orig = vals[r * cols + b * 32 + j];
                    max_err = max_err.max((d * q - orig).abs());
                }
            }
        }
        assert!(max_err < 0.05, "Q8_0 max error too high: {max_err}");
    }

    #[test]
    fn kv_b_proj_split_layout_and_quantization() {
        let n_head = 2usize;
        let qk_nope = 32usize;
        let v_head = 32usize;
        let kv_rank = 32usize;
        let per_head = qk_nope + v_head;
        let rows = n_head * per_head;
        let mut vals = vec![0.0f32; rows * kv_rank];
        for r in 0..rows {
            for c in 0..kv_rank {
                vals[r * kv_rank + c] = ((r * 131 + c * 17) % 97) as f32 / 97.0 - 0.5;
            }
        }
        let bf = bf16_bytes(&vals);
        let (wk_q8, wv_q8) = split_kv_b_proj_bf16(&bf, n_head, qk_nope, v_head, kv_rank).unwrap();
        assert_eq!(wk_q8.len(), n_head * kv_rank * (qk_nope / 32) * 34);
        assert_eq!(wv_q8.len(), n_head * v_head * (kv_rank / 32) * 34);
        // Verify selected dequantized entries of wk_b[h][d][j] == src[h*per_head + j][d].
        let deq_q8 = |q8: &[u8], row: usize, col: usize, cols: usize| -> f32 {
            let out_row = (cols / 32) * 34;
            let b = col / 32;
            let j = col % 32;
            let base = row * out_row + b * 34;
            let d = half::f16::from_le_bytes([q8[base], q8[base + 1]]).to_f32();
            d * (q8[base + 2 + j] as i8 as f32)
        };
        for h in 0..n_head {
            for d in 0..kv_rank {
                for j in 0..qk_nope {
                    let got = deq_q8(&wk_q8, h * kv_rank + d, j, qk_nope);
                    let want = vals[(h * per_head + j) * kv_rank + d];
                    assert!((got - want).abs() < 0.05, "wk_b mismatch at {h},{d},{j}: {got} vs {want}");
                }
                for v in 0..v_head {
                    let got = deq_q8(&wv_q8, h * v_head + v, d, kv_rank);
                    let want = vals[(h * per_head + qk_nope + v) * kv_rank + d];
                    assert!((got - want).abs() < 0.05, "wv_b mismatch at {h},{v},{d}: {got} vs {want}");
                }
            }
        }
    }

    fn f16_bits(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    fn f16_val(bits: u16) -> f32 {
        half::f16::from_bits(bits).to_f32()
    }

    #[test]
    fn dequant_embd_row_q8_0() {
        let n_embd = 32usize;
        let mut table = vec![0u8; 2 * 34];
        let row1 = 34;
        let d_bits = f16_bits(0.5);
        table[row1..row1 + 2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..32 {
            let q = (j as i32 - 16) as i8;
            table[row1 + 2 + j] = q as u8;
        }
        let mut dst = vec![0u16; n_embd];
        dequant_embd_row_to_f16(&table, GgmlType::Q8_0, 1, n_embd, &mut dst).unwrap();
        for j in 0..32 {
            let q = (j as i32 - 16) as f32;
            assert_eq!(f16_val(dst[j]), f16_val(f16_bits(0.5 * q)), "Q8_0 elem {j}");
            assert_eq!(dst[j], f16_bits(0.5 * q));
        }
    }

    #[test]
    fn dequant_embd_row_f16_bf16_f32() {
        let n_embd = 8usize;
        let vals: Vec<f32> = vec![0.0, 1.0, -2.5, 0.25, 3.5, -0.125, 7.0, 0.5];

        // F16
        let mut f16_table = vec![0u8; 2 * n_embd * 2];
        for (i, &v) in vals.iter().enumerate() {
            let off = n_embd * 2 + i * 2;
            let bits = f16_bits(v).to_le_bytes();
            f16_table[off..off + 2].copy_from_slice(&bits);
        }
        let mut dst = vec![0u16; n_embd];
        dequant_embd_row_to_f16(&f16_table, GgmlType::F16, 1, n_embd, &mut dst).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(dst[i], f16_bits(v), "F16 elem {i}");
        }

        // BF16
        let row_bf16 = bf16_bytes(&vals);
        let mut bf16_table = vec![0u8; row_bf16.len() * 2];
        bf16_table[row_bf16.len()..].copy_from_slice(&row_bf16);
        let mut dst = vec![0u16; n_embd];
        dequant_embd_row_to_f16(&bf16_table, GgmlType::Bf16, 1, n_embd, &mut dst).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(dst[i], f16_bits(v), "BF16 elem {i}");
        }

        // F32
        let mut f32_table = vec![0u8; 2 * n_embd * 4];
        for (i, &v) in vals.iter().enumerate() {
            let off = n_embd * 4 + i * 4;
            f32_table[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut dst = vec![0u16; n_embd];
        dequant_embd_row_to_f16(&f32_table, GgmlType::F32, 1, n_embd, &mut dst).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(f16_val(dst[i]), f16_val(f16_bits(v)), "F32 elem {i}");
            assert_eq!(dst[i], f16_bits(v));
        }
    }

    #[test]
    fn dequant_embd_row_bounds_and_errors() {
        let mut dst = vec![0u16; 32];
        // Token out of range.
        let table = vec![0u8; 34];
        assert!(dequant_embd_row_to_f16(&table, GgmlType::Q8_0, 1, 32, &mut dst).is_err());
        // Destination too small.
        let mut small = vec![0u16; 16];
        assert!(dequant_embd_row_to_f16(&table, GgmlType::Q8_0, 0, 32, &mut small).is_err());
        // Q8_0 n_embd must be multiple of 32.
        assert!(dequant_embd_row_to_f16(&table, GgmlType::Q8_0, 0, 16, &mut dst).is_err());
        // Unsupported dtype.
        assert!(dequant_embd_row_to_f16(&table, GgmlType::Q4_0, 0, 32, &mut dst).is_err());
        // Short row.
        let short = vec![0u8; 33];
        assert!(dequant_embd_row_to_f16(&short, GgmlType::Q8_0, 0, 32, &mut dst).is_err());
    }

    /// Pure-Rust reference decoder mirroring GGML `get_scale_min_k4` and the
    /// `block_q4_K` nibble layout from `kernels/ggml_quants.cuh`.
    fn dequant_q4_k_block(blk: &[u8], out: &mut [f32; 256]) {
        assert_eq!(blk.len(), 144);
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for j in 0..8 {
            let (sc, m) = if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            };
            let eff_s = d * sc as f32;
            let eff_m = dmin * m as f32;
            let c = j / 2;
            let hi = j % 2 == 1;
            for l in 0..32 {
                let byte = qs[c * 32 + l];
                let q = if hi { byte >> 4 } else { byte & 0x0F };
                out[j * 32 + l] = eff_s * q as f32 - eff_m;
            }
        }
    }

    fn dequant_q4_k_matrix(q4: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let n_blocks = cols / 256;
        let row_bytes = n_blocks * 144;
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for b in 0..n_blocks {
                let mut block = [0.0f32; 256];
                dequant_q4_k_block(
                    &q4[r * row_bytes + b * 144..r * row_bytes + (b + 1) * 144],
                    &mut block,
                );
                out.extend_from_slice(&block);
            }
        }
        out
    }

    fn lcg_uniform(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn lcg_normal(state: &mut u64) -> f32 {
        let u1 = lcg_uniform(state).max(1e-6);
        let u2 = lcg_uniform(state);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    fn rms_and_max_err(got: &[f32], want: &[f32]) -> (f32, f32) {
        let mut sq = 0.0f64;
        let mut max_err = 0.0f32;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let e = (g - w).abs();
            if e > max_err {
                max_err = e;
            }
            sq += (e as f64) * (e as f64);
        }
        let rms = if got.is_empty() {
            0.0
        } else {
            (sq / got.len() as f64).sqrt() as f32
        };
        (rms, max_err)
    }

    #[test]
    fn test_quantize_bf16_and_q8_0_to_q4_k_roundtrip() {
        // Unit-normal random weights: both BF16->Q4_K and BF16->Q8_0->Q4_K
        // must decode cleanly under the exact GGML layout.
        let rows = 16usize;
        let cols = 512usize;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let vals: Vec<f32> = (0..rows * cols).map(|_| lcg_normal(&mut rng)).collect();
        let bf = bf16_bytes(&vals);
        let want = bf16_to_f32_vec(&bf);

        let q4 = quantize_bf16_matrix_to_q4_k(&bf, rows, cols).unwrap();
        assert_eq!(q4.len(), rows * (cols / 256) * 144);
        let deq = dequant_q4_k_matrix(&q4, rows, cols);
        let (rms, max_err) = rms_and_max_err(&deq, &want);
        assert!(rms < 0.08, "BF16->Q4_K RMS too high: {rms}");
        assert!(max_err < 0.4, "BF16->Q4_K max error too high: {max_err}");

        let q8 = quantize_bf16_matrix_to_q8_0(&bf, rows, cols).unwrap();
        let q4_from_q8 = quantize_q8_0_matrix_to_q4_k(&q8, rows, cols).unwrap();
        assert_eq!(q4_from_q8.len(), q4.len());
        let deq_q8 = dequant_q4_k_matrix(&q4_from_q8, rows, cols);
        let (rms_q8, max_err_q8) = rms_and_max_err(&deq_q8, &want);
        assert!(rms_q8 < 0.08, "BF16->Q8_0->Q4_K RMS too high: {rms_q8}");
        assert!(
            max_err_q8 < 0.4,
            "BF16->Q8_0->Q4_K max error too high: {max_err_q8}"
        );
        // Both paths should agree closely (Q8_0 adds only tiny rounding noise).
        let (diff_rms, diff_max) = rms_and_max_err(&deq_q8, &deq);
        assert!(
            diff_rms < 0.08 && diff_max < 0.5,
            "Q4_K paths diverged: rms={diff_rms}, max={diff_max}"
        );

        // Exact 4-bit representable ramps (16 binary-exact levels per
        // sub-block) must reconstruct within 1e-3.
        let ramp: Vec<f32> = (0..256)
            .map(|i| {
                let level = (i % 16) as f32;
                (level - 7.5) * 0.0625
            })
            .collect();
        let ramp_bf = bf16_bytes(&ramp);
        let ramp_q4 = quantize_bf16_matrix_to_q4_k(&ramp_bf, 1, 256).unwrap();
        assert_eq!(ramp_q4.len(), 144);
        let ramp_deq = dequant_q4_k_matrix(&ramp_q4, 1, 256);
        let ramp_want = bf16_to_f32_vec(&ramp_bf);
        let (ramp_rms, ramp_max) = rms_and_max_err(&ramp_deq, &ramp_want);
        assert!(
            ramp_rms < 1e-3 && ramp_max < 1e-3,
            "ramp reconstruction error too high: rms={ramp_rms}, max={ramp_max}"
        );

        // All-zero input must reconstruct exactly zero from both paths.
        let zeros = vec![0u8; 2 * 256 * 2];
        let q4_zero = quantize_bf16_matrix_to_q4_k(&zeros, 2, 256).unwrap();
        let zero_deq = dequant_q4_k_matrix(&q4_zero, 2, 256);
        assert!(zero_deq.iter().all(|&v| v == 0.0), "zeros did not decode to 0");
        let q8_zero = quantize_bf16_matrix_to_q8_0(&zeros, 2, 256).unwrap();
        let q4_zero_from_q8 = quantize_q8_0_matrix_to_q4_k(&q8_zero, 2, 256).unwrap();
        let zero_deq2 = dequant_q4_k_matrix(&q4_zero_from_q8, 2, 256);
        assert!(
            zero_deq2.iter().all(|&v| v == 0.0),
            "zeros (Q8_0 path) did not decode to 0"
        );

        // Geometry validation.
        assert!(quantize_bf16_matrix_to_q4_k(&vec![0u8; 256], 1, 128).is_err());
        assert!(quantize_q8_0_matrix_to_q4_k(&vec![0u8; 136], 1, 128).is_err());
        assert!(quantize_bf16_matrix_to_q4_k(&vec![0u8; 256], 1, 256).is_err());
        assert!(quantize_q8_0_matrix_to_q4_k(&vec![0u8; 272], 2, 256).is_err());
        assert_eq!(quantize_bf16_matrix_to_q4_k(&[], 0, 256).unwrap().len(), 0);
        assert_eq!(quantize_q8_0_matrix_to_q4_k(&[], 0, 256).unwrap().len(), 0);
    }
}

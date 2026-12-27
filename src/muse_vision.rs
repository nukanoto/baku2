//! Muse Glimmer 1.5 Multimodal Vision (50-layer Perception Encoder ViT) image
//! preprocessing and low-VRAM streaming GPU encoder.
//!
//! Mirrors llama.cpp's `tools/mtmd/models/muse-glimmer.cpp`,
//! `tools/mtmd/mtmd-image.cpp` (`mtmd_image_preprocessor_muse_glimmer`), and
//! `tools/mtmd/mtmd-subcontext.cpp` (`PROJECTOR_TYPE_MUSE_GLIMMER_1_5`):
//!
//! 1. Decode image bytes to RGB8.
//! 2. `calc_muse_image_size` (aspect-ratio-preserving grid under `max_tokens`,
//!    aligned to `patch_size * spatial_merge = 28`).
//! 3. Lanczos3 stretch resize (`PAD_NONE`) and `(pixel / 255 - mean) / std`
//!    patch extraction (`[c][ky][kx]` order).
//! 4. Still-image temporal Conv3d (`v.patch_embd.weight + v.patch_embd.weight.1`)
//!    + bilinearly interpolated learned position embedding (`GGML_SCALE_MODE_BILINEAR`,
//!    `pixel_offset = 0.5`).
//! 5. Sparse `pgrid x pgrid` window grouping permutation (`sp_perm`), `v.pre_ln`,
//!    50 ViT layers (LayerNorm `eps=1e-5`, 2D NORM RoPE `theta=10000` with
//!    1-indexed `(x, y)` positions, block-diagonal window attention on sparse
//!    layers and full global attention every 4th + last layer, exact erf GELU),
//!    `v.post_ln`, `inv_perm`, 2x2 pixel-shuffle merge (`1536 -> 6144`), and
//!    3-linear MLP projector (`6144 -> 4096 -> 4096 -> 6656`, exact erf GELU,
//!    no biases).
//!
//! To coexist with Muse Glimmer 1.5 30B (17 GiB) + DFlash-2 (1.8 GiB) +
//! 720K global KV cache on a 24 GiB RTX 3090 without shrinking context length,
//! all 303 large linear matrices (`Q8_0` / `BF16` / `F16` / `F32`) remain
//! zero-copy mmap-backed in host RAM and stream layer-by-layer through a
//! double-buffered pinned host uploader into a single reusable GPU staging
//! buffer (~105 MiB startup VRAM, ~235 MiB peak during encode).

use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::{bf16, f16};

use crate::cuda_ffi::{self, CudaEvent, CudaStream, DeviceBuf, PinnedHostBuf};
use crate::gguf::{GgufFile, MetadataValue};
use crate::types::GgmlType;
use crate::vision::EncodedImage;

/// Default maximum merged image tokens (`32 * 32 = 1024`), matching
/// llama.cpp's `hparams.set_default_max_tokens(32*32)` for Muse Glimmer 1.5.
pub const DEFAULT_MUSE_IMAGE_MAX_TOKENS: usize = 1024;

/// Absolute upper bound on merged image tokens (`4096`), matching llama.cpp's
/// `hparams.set_limit_image_tokens(1, 4096)`.
pub const MAX_MUSE_IMAGE_TOKENS: usize = 4096;

/// Vision encoder configuration parsed from a Muse Glimmer `mmproj` GGUF.
#[derive(Debug, Clone)]
pub struct MuseVisionConfig {
    pub projector_type: String,
    pub swap_pos_wh: bool,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub sparse_factor: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub max_image_tokens: usize,
    pub pos_grid_side: usize,
}

// ---------------------------------------------------------------------------
// Image size calculation (llama.cpp muse_glimmer_grid_size)
// ---------------------------------------------------------------------------

/// Compute the resized `(width, height)` for a Muse Glimmer image, preserving
/// aspect ratio under `max_tokens` merged output tokens and aligning to
/// `patch_hw = patch_size * spatial_merge` (28 for Muse Glimmer 1.5).
///
/// Mirrors `llama.cpp/tools/mtmd/mtmd-image.cpp` `muse_glimmer_grid_size`.
pub fn calc_muse_image_size(
    orig_w: usize,
    orig_h: usize,
    patch_hw: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let patch_hw = patch_hw.max(1);
    let max_tokens = max_tokens.max(1);
    let img_w = orig_w.max(1);
    let img_h = orig_h.max(1);

    let mut i_nph = img_h as f64 / patch_hw as f64;
    let mut i_npw = img_w as f64 / patch_hw as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as i64, i_nph.ceil() as i64];
    let ws = [i_npw.floor() as i64, i_npw.ceil() as i64];
    let target_ar = img_h as f64 / img_w as f64;
    let mut best_nph: i64 = -1;
    let mut best_npw: i64 = -1;
    let mut best_d: f64 = 0.0;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph * npw > max_tokens as i64 {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let n_tokens = nph * npw;
            let best_n_tokens = best_nph * best_npw;
            if best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if best_nph < 0 {
        best_nph = (i_nph.round() as i64).max(1);
        best_npw = (i_npw.round() as i64).max(1);
    }
    ((best_npw as usize) * patch_hw, (best_nph as usize) * patch_hw)
}

// ---------------------------------------------------------------------------
// Bilinear position embedding interpolation (GGML_SCALE_MODE_BILINEAR)
// ---------------------------------------------------------------------------

/// Bilinearly interpolate `v.position_embd.weight` (`[n_per_side * n_per_side, n_embd]`)
/// to `[grid_h * grid_w, n_embd]` FP16, matching `ggml_compute_forward_upscale_f32`
/// (`GGML_SCALE_MODE_BILINEAR`, `pixel_offset = 0.5`, `align_corners = false`).
pub fn interpolate_muse_pos_embd_f32(
    src: &[f32],
    n_per_side: usize,
    n_embd: usize,
    grid_w: usize,
    grid_h: usize,
    swap_pos_wh: bool,
) -> Vec<u16> {
    let needed = n_per_side
        .checked_mul(n_per_side)
        .and_then(|v| v.checked_mul(n_embd))
        .expect("muse position embedding size overflow");
    assert!(
        src.len() >= needed,
        "interpolate_muse_pos_embd_f32: src has {} elems, need {needed}",
        src.len()
    );
    let w_out = if swap_pos_wh { grid_h } else { grid_w };
    let h_out = if swap_pos_wh { grid_w } else { grid_h };
    let mut dst = vec![0u16; h_out * w_out * n_embd];
    if w_out == 0 || h_out == 0 || n_embd == 0 || n_per_side == 0 {
        return dst;
    }

    let sf0 = w_out as f32 / n_per_side as f32;
    let sf1 = h_out as f32 / n_per_side as f32;
    let max_idx = (n_per_side - 1) as isize;

    for i1 in 0..h_out {
        let y = (i1 as f32 + 0.5) / sf1 - 0.5;
        let y0 = (y.floor() as isize).clamp(0, max_idx) as usize;
        let y1 = (y0 as isize + 1).clamp(0, max_idx) as usize;
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - dy;
        let wy1 = dy;

        for i0 in 0..w_out {
            let x = (i0 as f32 + 0.5) / sf0 - 0.5;
            let x0 = (x.floor() as isize).clamp(0, max_idx) as usize;
            let x1 = (x0 as isize + 1).clamp(0, max_idx) as usize;
            let dx = (x - x0 as f32).clamp(0.0, 1.0);
            let wx0 = 1.0 - dx;
            let wx1 = dx;

            let s00 = &src[(y0 * n_per_side + x0) * n_embd..(y0 * n_per_side + x0 + 1) * n_embd];
            let s01 = &src[(y0 * n_per_side + x1) * n_embd..(y0 * n_per_side + x1 + 1) * n_embd];
            let s10 = &src[(y1 * n_per_side + x0) * n_embd..(y1 * n_per_side + x0 + 1) * n_embd];
            let s11 = &src[(y1 * n_per_side + x1) * n_embd..(y1 * n_per_side + x1 + 1) * n_embd];
            let out = &mut dst[(i1 * w_out + i0) * n_embd..(i1 * w_out + i0 + 1) * n_embd];

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;
            for c in 0..n_embd {
                let v = s00[c] * w00 + s01[c] * w01 + s10[c] * w10 + s11[c] * w11;
                out[c] = f16::from_f32(v).to_bits();
            }
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Sparse window permutation & 2D RoPE coordinates
// ---------------------------------------------------------------------------

/// Precomputed sparse window grouping permutation and 1-indexed 2D RoPE
/// coordinates, matching `llama.cpp/tools/mtmd/mtmd-subcontext.cpp:1549-1577`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseWindowPlan {
    pub sp_perm: Vec<i32>,
    pub inv_perm: Vec<i32>,
    pub sp_slens: Vec<usize>,
    pub rpos_w: Vec<i32>,
    pub rpos_h: Vec<i32>,
}

pub fn build_sparse_window_plan(grid_w: usize, grid_h: usize, win: usize) -> SparseWindowPlan {
    let win = win.max(1);
    let n_tok = grid_w * grid_h;
    let nwin_h = (grid_h + win - 1) / win;
    let nwin_w = (grid_w + win - 1) / win;
    let mut sp_perm = Vec::with_capacity(n_tok);
    let mut sp_slens = Vec::with_capacity(nwin_h * nwin_w);
    for wy in 0..nwin_h {
        for wx in 0..nwin_w {
            let mut cnt = 0usize;
            for hh in 0..win {
                for ww in 0..win {
                    let gy = wy * win + hh;
                    let gx = wx * win + ww;
                    if gy < grid_h && gx < grid_w {
                        sp_perm.push((gy * grid_w + gx) as i32);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                sp_slens.push(cnt);
            }
        }
    }
    let mut rpos_w = vec![0i32; n_tok];
    let mut rpos_h = vec![0i32; n_tok];
    let mut inv_perm = vec![0i32; n_tok];
    for (i, &orig_i32) in sp_perm.iter().enumerate() {
        let orig = orig_i32 as usize;
        rpos_w[i] = (orig % grid_w) as i32 + 1; // 1-indexed
        rpos_h[i] = (orig / grid_w) as i32 + 1;
        inv_perm[orig] = i as i32;
    }
    SparseWindowPlan {
        sp_perm,
        inv_perm,
        sp_slens,
        rpos_w,
        rpos_h,
    }
}

/// Extract normalized RGB patches in `[py][px][c][ky][kx]` row-major FP16 order.
fn extract_muse_patches_f16(
    rgb: &[u8],
    width: usize,
    height: usize,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<u16> {
    let pw = width / patch_size;
    let ph = height / patch_size;
    let p2 = patch_size * patch_size;
    let patch_dim = 3 * p2;
    let inv_scale = [
        1.0 / (255.0 * std[0]),
        1.0 / (255.0 * std[1]),
        1.0 / (255.0 * std[2]),
    ];
    let bias = [-mean[0] / std[0], -mean[1] / std[1], -mean[2] / std[2]];
    let mut out = vec![0u16; ph * pw * patch_dim];
    for py in 0..ph {
        for px in 0..pw {
            let dst = &mut out[(py * pw + px) * patch_dim..(py * pw + px + 1) * patch_dim];
            for ky in 0..patch_size {
                let y = py * patch_size + ky;
                let row_off = (y * width + px * patch_size) * 3;
                for kx in 0..patch_size {
                    let p = row_off + kx * 3;
                    let idx_spatial = ky * patch_size + kx;
                    for c in 0..3 {
                        let v = rgb[p + c] as f32 * inv_scale[c] + bias[c];
                        dst[c * p2 + idx_spatial] = f16::from_f32(v).to_bits();
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GGUF metadata & tensor helpers
// ---------------------------------------------------------------------------

fn meta_usize(gguf: &GgufFile, key: &str, default: usize) -> usize {
    gguf.get_meta(key)
        .and_then(MetadataValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn meta_f32(gguf: &GgufFile, key: &str, default: f32) -> f32 {
    gguf.get_meta(key)
        .and_then(MetadataValue::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn meta_f32x3(gguf: &GgufFile, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(arr) = gguf.get_meta(key).and_then(MetadataValue::as_array) else {
        return default;
    };
    if arr.len() < 3 {
        return default;
    }
    [
        arr[0].as_f64().map(|v| v as f32).unwrap_or(default[0]),
        arr[1].as_f64().map(|v| v as f32).unwrap_or(default[1]),
        arr[2].as_f64().map(|v| v as f32).unwrap_or(default[2]),
    ]
}

fn read_tensor_as_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow!("mmproj missing tensor '{name}'"))?;
    let raw = gguf.tensor_bytes(name)?;
    let n = info.dims.iter().product::<u64>() as usize;
    match info.dtype {
        GgmlType::F32 => {
            ensure!(raw.len() == n * 4, "tensor '{name}' byte length mismatch");
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            ensure!(raw.len() == n * 2, "tensor '{name}' byte length mismatch");
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(2) {
                out.push(f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32());
            }
            Ok(out)
        }
        GgmlType::Bf16 => {
            ensure!(raw.len() == n * 2, "tensor '{name}' byte length mismatch");
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(2) {
                out.push(bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32());
            }
            Ok(out)
        }
        other => bail!("unsupported dtype {other:?} for FP32 tensor '{name}'"),
    }
}

fn upload_f32_tensor(gguf: &GgufFile, name: &str) -> Result<DeviceBuf> {
    let vals = read_tensor_as_f32(gguf, name)?;
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    DeviceBuf::from_slice(bytes).with_context(|| format!("upload F32 tensor '{name}'"))
}

#[derive(Debug, Clone)]
struct MatrixRef {
    name: String,
    dtype: GgmlType,
    rows: usize,
    cols: usize,
    raw_bytes: usize,
}

impl MatrixRef {
    fn from_gguf(gguf: &GgufFile, name: &str, expected_rows: usize, expected_cols: usize) -> Result<Self> {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| anyhow!("mmproj missing weight tensor '{name}'"))?;
        ensure!(
            info.dims.len() == 2,
            "mmproj tensor '{name}' expected 2D, got dims {:?}",
            info.dims
        );
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        ensure!(
            rows == expected_rows && cols == expected_cols,
            "mmproj tensor '{name}' shape mismatch: got [{cols}, {rows}], expected [{expected_cols}, {expected_rows}]"
        );
        match info.dtype {
            GgmlType::Q8_0 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32 => {}
            other => bail!(
                "mmproj tensor '{name}' has unsupported dtype {other:?} (use Q8_0 or BF16/F16/F32 mmproj)"
            ),
        }
        let raw_bytes = gguf.tensor_bytes(name)?.len();
        Ok(Self {
            name: name.to_string(),
            dtype: info.dtype,
            rows,
            cols,
            raw_bytes,
        })
    }
}

struct MuseVitLayer {
    ln1_w: DeviceBuf,
    ln1_b: DeviceBuf,
    ln2_w: DeviceBuf,
    ln2_b: DeviceBuf,
    q_b: DeviceBuf,
    k_b: DeviceBuf,
    v_b: DeviceBuf,
    out_b: DeviceBuf,
    ffn_up_b: DeviceBuf,
    ffn_down_b: DeviceBuf,
    q_w: MatrixRef,
    k_w: MatrixRef,
    v_w: MatrixRef,
    out_w: MatrixRef,
    ffn_up_w: MatrixRef,
    ffn_down_w: MatrixRef,
}

impl MuseVitLayer {
    fn vram_bytes(&self) -> usize {
        self.ln1_w.bytes()
            + self.ln1_b.bytes()
            + self.ln2_w.bytes()
            + self.ln2_b.bytes()
            + self.q_b.bytes()
            + self.k_b.bytes()
            + self.v_b.bytes()
            + self.out_b.bytes()
            + self.ffn_up_b.bytes()
            + self.ffn_down_b.bytes()
    }
}

/// Reusable double-buffered pinned host staging + GPU staging for streaming
/// vision weights without occupying 2 GiB VRAM permanently.
struct WeightStreamer {
    pinned: [PinnedHostBuf; 2],
    events: [CudaEvent; 2],
    slot: usize,
    raw_dev: DeviceBuf,
    f16_dev: DeviceBuf,
}

impl WeightStreamer {
    fn new(max_raw_bytes: usize, max_f16_bytes: usize) -> Result<Self> {
        let pinned_bytes = max_raw_bytes.max(max_f16_bytes).max(4096);
        let p0 = PinnedHostBuf::new(pinned_bytes).context("alloc muse vision pinned[0]")?;
        let p1 = PinnedHostBuf::new(pinned_bytes).context("alloc muse vision pinned[1]")?;
        let e0 = CudaEvent::new().context("create muse vision event[0]")?;
        let e1 = CudaEvent::new().context("create muse vision event[1]")?;
        let raw_dev = DeviceBuf::alloc(max_raw_bytes.max(4096))
            .context("alloc muse vision raw weight stage")?;
        let f16_dev = DeviceBuf::alloc(max_f16_bytes.max(4096))
            .context("alloc muse vision f16 weight stage")?;
        Ok(Self {
            pinned: [p0, p1],
            events: [e0, e1],
            slot: 0,
            raw_dev,
            f16_dev,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.raw_dev.bytes() + self.f16_dev.bytes()
    }

    /// Stage `mat` from `gguf` into `self.f16_dev` on `stream`.
    fn stage_f16(&mut self, gguf: &GgufFile, mat: &MatrixRef, stream: &CudaStream) -> Result<()> {
        let s = self.slot;
        self.slot ^= 1;
        // Wait until any previous H2D from this pinned slot has completed.
        self.events[s].synchronize()?;
        let raw = gguf.tensor_bytes(&mat.name)?;
        let n_elems = mat.rows * mat.cols;
        match mat.dtype {
            GgmlType::Q8_0 => {
                ensure!(raw.len() == mat.raw_bytes, "Q8_0 size mismatch for {}", mat.name);
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(self.pinned[s].as_mut_ptr(), raw.len())
                };
                dst_bytes.copy_from_slice(raw);
                self.pinned[s].copy_to_device_range_on(&mut self.raw_dev, 0, 0, raw.len(), stream)?;
                self.events[s].record(stream)?;
                cuda_ffi::vision_dequant_q8_0_to_f16(&self.raw_dev, &mut self.f16_dev, n_elems, stream)?;
            }
            GgmlType::F16 => {
                let bytes = n_elems * 2;
                ensure!(raw.len() == bytes, "F16 size mismatch for {}", mat.name);
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(self.pinned[s].as_mut_ptr(), bytes)
                };
                dst_bytes.copy_from_slice(raw);
                self.pinned[s].copy_to_device_range_on(&mut self.f16_dev, 0, 0, bytes, stream)?;
                self.events[s].record(stream)?;
            }
            GgmlType::Bf16 => {
                let bytes = n_elems * 2;
                ensure!(raw.len() == bytes, "BF16 size mismatch for {}", mat.name);
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(self.pinned[s].as_mut_ptr(), bytes)
                };
                for (src_c, dst_c) in raw.chunks_exact(2).zip(dst_bytes.chunks_exact_mut(2)) {
                    let v = bf16::from_bits(u16::from_le_bytes([src_c[0], src_c[1]])).to_f32();
                    dst_c.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
                self.pinned[s].copy_to_device_range_on(&mut self.f16_dev, 0, 0, bytes, stream)?;
                self.events[s].record(stream)?;
            }
            GgmlType::F32 => {
                let bytes = n_elems * 2;
                ensure!(raw.len() == n_elems * 4, "F32 size mismatch for {}", mat.name);
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(self.pinned[s].as_mut_ptr(), bytes)
                };
                for (src_c, dst_c) in raw.chunks_exact(4).zip(dst_bytes.chunks_exact_mut(2)) {
                    let v = f32::from_le_bytes([src_c[0], src_c[1], src_c[2], src_c[3]]);
                    dst_c.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
                self.pinned[s].copy_to_device_range_on(&mut self.f16_dev, 0, 0, bytes, stream)?;
                self.events[s].record(stream)?;
            }
            other => bail!("unsupported vision matrix dtype {other:?} for {}", mat.name),
        }
        Ok(())
    }
}

struct MuseVisionScratch {
    cap_tok: usize,
    cap_out: usize,
    patch_in: DeviceBuf,
    x_a: DeviceBuf,
    x_b: DeviceBuf,
    norm_buf: DeviceBuf,
    q_buf: DeviceBuf,
    k_buf: DeviceBuf,
    v_buf: DeviceBuf,
    attn_out: DeviceBuf,
    ffn_buf: DeviceBuf,
    merged_buf: DeviceBuf,
    mm_a: DeviceBuf,
    mm_b: DeviceBuf,
    pos_w_dev: DeviceBuf,
    pos_h_dev: DeviceBuf,
    sp_perm_dev: DeviceBuf,
    inv_perm_dev: DeviceBuf,
}

impl MuseVisionScratch {
    fn alloc(
        n_tok: usize,
        n_out: usize,
        cfg: &MuseVisionConfig,
        mm0_out: usize,
        mm1_out: usize,
    ) -> Result<Self> {
        let patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        let merge_dim = cfg.n_embd * cfg.spatial_merge * cfg.spatial_merge;
        let tok_embd = n_tok * cfg.n_embd * 2;
        Ok(Self {
            cap_tok: n_tok,
            cap_out: n_out,
            patch_in: DeviceBuf::alloc(n_tok * patch_dim * 2)?,
            x_a: DeviceBuf::alloc(tok_embd)?,
            x_b: DeviceBuf::alloc(tok_embd)?,
            norm_buf: DeviceBuf::alloc(tok_embd)?,
            q_buf: DeviceBuf::alloc(tok_embd)?,
            k_buf: DeviceBuf::alloc(tok_embd)?,
            v_buf: DeviceBuf::alloc(tok_embd)?,
            attn_out: DeviceBuf::alloc(tok_embd)?,
            ffn_buf: DeviceBuf::alloc(n_tok * cfg.n_ff * 2)?,
            merged_buf: DeviceBuf::alloc(n_out * merge_dim * 2)?,
            mm_a: DeviceBuf::alloc(n_out * mm0_out.max(cfg.projection_dim) * 2)?,
            mm_b: DeviceBuf::alloc(n_out * mm1_out * 2)?,
            pos_w_dev: DeviceBuf::alloc(n_tok * 4)?,
            pos_h_dev: DeviceBuf::alloc(n_tok * 4)?,
            sp_perm_dev: DeviceBuf::alloc(n_tok * 4)?,
            inv_perm_dev: DeviceBuf::alloc(n_tok * 4)?,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.patch_in.bytes()
            + self.x_a.bytes()
            + self.x_b.bytes()
            + self.norm_buf.bytes()
            + self.q_buf.bytes()
            + self.k_buf.bytes()
            + self.v_buf.bytes()
            + self.attn_out.bytes()
            + self.ffn_buf.bytes()
            + self.merged_buf.bytes()
            + self.mm_a.bytes()
            + self.mm_b.bytes()
            + self.pos_w_dev.bytes()
            + self.pos_h_dev.bytes()
            + self.sp_perm_dev.bytes()
            + self.inv_perm_dev.bytes()
    }
}

/// Muse Glimmer 1.5 Vision Encoder (50-layer Perception Encoder + 3-linear MLP).
pub struct MuseVisionEncoder {
    cfg: MuseVisionConfig,
    gguf: GgufFile,
    stream: CudaStream,
    patch_w_f16: DeviceBuf,
    pos_embd_f32: Vec<f32>,
    pre_ln_w: DeviceBuf,
    pre_ln_b: DeviceBuf,
    post_ln_w: DeviceBuf,
    post_ln_b: DeviceBuf,
    layers: Vec<MuseVitLayer>,
    mm0_w: MatrixRef,
    mm1_w: MatrixRef,
    mm2_w: MatrixRef,
    streamer: WeightStreamer,
    scratch: Option<MuseVisionScratch>,
}

impl MuseVisionEncoder {
    /// Load a Muse Glimmer `mmproj` GGUF (`Q8_0`, `BF16`, `F16`, or `F32`).
    pub fn load(path: &Path, max_image_tokens_override: Option<usize>) -> Result<Self> {
        let gguf = GgufFile::open(path)
            .with_context(|| format!("failed to open Muse Glimmer mmproj '{}'", path.display()))?;

        let projector_type = gguf
            .get_meta("clip.vision.projector_type")
            .and_then(MetadataValue::as_str)
            .unwrap_or("muse-glimmer-1.5")
            .to_string();
        ensure!(
            projector_type == "muse-glimmer-1.5" || projector_type == "muse-glimmer",
            "expected Muse Glimmer mmproj projector_type ('muse-glimmer-1.5' or 'muse-glimmer'), got '{projector_type}'"
        );
        let swap_pos_wh = projector_type == "muse-glimmer";

        let n_embd = meta_usize(&gguf, "clip.vision.embedding_length", 1536);
        let n_ff = meta_usize(&gguf, "clip.vision.feed_forward_length", 8960);
        let n_layer = meta_usize(&gguf, "clip.vision.block_count", 50);
        let n_head = meta_usize(&gguf, "clip.vision.attention.head_count", 16);
        ensure!(
            n_head > 0 && n_embd % n_head == 0,
            "invalid vision n_embd={n_embd} / n_head={n_head}"
        );
        let head_dim = n_embd / n_head;
        ensure!(
            head_dim % 4 == 0 && head_dim <= 128,
            "unsupported Muse vision head_dim={head_dim} (must be multiple of 4 and <= 128)"
        );
        let patch_size = meta_usize(&gguf, "clip.vision.patch_size", 14);
        let spatial_merge = meta_usize(&gguf, "clip.vision.spatial_merge_size", 2);
        ensure!(
            spatial_merge == 2,
            "Muse vision currently requires spatial_merge_size == 2 (got {spatial_merge})"
        );
        let projection_dim = meta_usize(&gguf, "clip.vision.projection_dim", 6656);
        let layer_norm_eps = meta_f32(&gguf, "clip.vision.attention.layer_norm_epsilon", 1e-5);
        let image_mean = meta_f32x3(&gguf, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = meta_f32x3(&gguf, "clip.vision.image_std", [0.5, 0.5, 0.5]);
        let max_image_tokens = max_image_tokens_override
            .unwrap_or(DEFAULT_MUSE_IMAGE_MAX_TOKENS)
            .clamp(1, MAX_MUSE_IMAGE_TOKENS);

        // Position embeddings stay on CPU (6 MiB) for fast bilinear interpolation.
        let pos_info = gguf
            .tensor_info("v.position_embd.weight")
            .ok_or_else(|| anyhow!("mmproj missing 'v.position_embd.weight'"))?;
        ensure!(
            pos_info.dims.len() == 2 && pos_info.dims[0] as usize == n_embd,
            "unexpected v.position_embd.weight dims {:?}",
            pos_info.dims
        );
        let n_pos = pos_info.dims[1] as usize;
        let pos_grid_side = (n_pos as f64).sqrt().round() as usize;
        ensure!(
            pos_grid_side * pos_grid_side == n_pos,
            "v.position_embd.weight rows {n_pos} is not a perfect square"
        );
        let pos_embd_f32 = read_tensor_as_f32(&gguf, "v.position_embd.weight")?;

        // Still-image Conv3d (pt=2): conv2d(w0, x) + conv2d(w1, x) == conv2d(w0 + w1, x).
        let mut patch_w = read_tensor_as_f32(&gguf, "v.patch_embd.weight")?;
        if gguf.tensor_info("v.patch_embd.weight.1").is_some() {
            let patch_w1 = read_tensor_as_f32(&gguf, "v.patch_embd.weight.1")?;
            ensure!(
                patch_w.len() == patch_w1.len(),
                "v.patch_embd.weight and v.patch_embd.weight.1 length mismatch"
            );
            for (a, b) in patch_w.iter_mut().zip(patch_w1.iter()) {
                *a += *b;
            }
        }
        let patch_dim = 3 * patch_size * patch_size;
        ensure!(
            patch_w.len() == n_embd * patch_dim,
            "v.patch_embd.weight length {} != n_embd({}) * patch_dim({})",
            patch_w.len(),
            n_embd,
            patch_dim
        );
        let patch_f16: Vec<u16> = patch_w.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let patch_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(patch_f16.as_ptr() as *const u8, patch_f16.len() * 2)
        };
        let patch_w_f16 = DeviceBuf::from_slice(patch_bytes)
            .context("upload Muse vision patch_embd weight")?;

        let pre_ln_w = upload_f32_tensor(&gguf, "v.pre_ln.weight")?;
        let pre_ln_b = upload_f32_tensor(&gguf, "v.pre_ln.bias")?;
        let post_ln_w = upload_f32_tensor(&gguf, "v.post_ln.weight")?;
        let post_ln_b = upload_f32_tensor(&gguf, "v.post_ln.bias")?;

        let mut max_raw_bytes = 0usize;
        let mut max_f16_bytes = 0usize;
        let mut track_mat = |m: &MatrixRef| {
            max_raw_bytes = max_raw_bytes.max(m.raw_bytes);
            max_f16_bytes = max_f16_bytes.max(m.rows * m.cols * 2);
        };

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let q_w = MatrixRef::from_gguf(&gguf, &format!("v.blk.{il}.attn_q.weight"), n_embd, n_embd)?;
            let k_w = MatrixRef::from_gguf(&gguf, &format!("v.blk.{il}.attn_k.weight"), n_embd, n_embd)?;
            let v_w = MatrixRef::from_gguf(&gguf, &format!("v.blk.{il}.attn_v.weight"), n_embd, n_embd)?;
            let out_w = MatrixRef::from_gguf(&gguf, &format!("v.blk.{il}.attn_out.weight"), n_embd, n_embd)?;
            let ffn_up_w = MatrixRef::from_gguf(&gguf, &format!("v.blk.{il}.ffn_up.weight"), n_ff, n_embd)?;
            let ffn_down_w = MatrixRef::from_gguf(&gguf, &format!("v.blk.{il}.ffn_down.weight"), n_embd, n_ff)?;
            for m in [&q_w, &k_w, &v_w, &out_w, &ffn_up_w, &ffn_down_w] {
                track_mat(m);
            }
            layers.push(MuseVitLayer {
                ln1_w: upload_f32_tensor(&gguf, &format!("v.blk.{il}.ln1.weight"))?,
                ln1_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.ln1.bias"))?,
                ln2_w: upload_f32_tensor(&gguf, &format!("v.blk.{il}.ln2.weight"))?,
                ln2_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.ln2.bias"))?,
                q_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.attn_q.bias"))?,
                k_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.attn_k.bias"))?,
                v_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.attn_v.bias"))?,
                out_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.attn_out.bias"))?,
                ffn_up_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.ffn_up.bias"))?,
                ffn_down_b: upload_f32_tensor(&gguf, &format!("v.blk.{il}.ffn_down.bias"))?,
                q_w,
                k_w,
                v_w,
                out_w,
                ffn_up_w,
                ffn_down_w,
            });
        }

        let merge_dim = n_embd * spatial_merge * spatial_merge;
        let mm0_info = gguf
            .tensor_info("mm.0.weight")
            .ok_or_else(|| anyhow!("mmproj missing 'mm.0.weight'"))?;
        let mm0_out = mm0_info.dims[1] as usize;
        let mm1_info = gguf
            .tensor_info("mm.1.weight")
            .ok_or_else(|| anyhow!("mmproj missing 'mm.1.weight'"))?;
        let mm1_out = mm1_info.dims[1] as usize;

        let mm0_w = MatrixRef::from_gguf(&gguf, "mm.0.weight", mm0_out, merge_dim)?;
        let mm1_w = MatrixRef::from_gguf(&gguf, "mm.1.weight", mm1_out, mm0_out)?;
        let mm2_w = MatrixRef::from_gguf(&gguf, "mm.2.weight", projection_dim, mm1_out)?;
        for m in [&mm0_w, &mm1_w, &mm2_w] {
            track_mat(m);
        }

        let streamer = WeightStreamer::new(max_raw_bytes, max_f16_bytes)?;
        let stream = CudaStream::new().context("create Muse vision CUDA stream")?;
        let cfg = MuseVisionConfig {
            projector_type,
            swap_pos_wh,
            n_embd,
            n_ff,
            n_layer,
            n_head,
            head_dim,
            patch_size,
            spatial_merge,
            sparse_factor: 4,
            projection_dim,
            layer_norm_eps,
            rope_theta: 10_000.0,
            image_mean,
            image_std,
            max_image_tokens,
            pos_grid_side,
        };

        Ok(Self {
            cfg,
            gguf,
            stream,
            patch_w_f16,
            pos_embd_f32,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0_w,
            mm1_w,
            mm2_w,
            streamer,
            scratch: None,
        })
    }

    pub fn config(&self) -> &MuseVisionConfig {
        &self.cfg
    }

    pub fn max_image_tokens(&self) -> usize {
        self.cfg.max_image_tokens
    }

    /// Total GPU VRAM currently held by the vision encoder (startup + scratch).
    pub fn vram_bytes(&self) -> usize {
        let base = self.patch_w_f16.bytes()
            + self.pre_ln_w.bytes()
            + self.pre_ln_b.bytes()
            + self.post_ln_w.bytes()
            + self.post_ln_b.bytes()
            + self.layers.iter().map(|l| l.vram_bytes()).sum::<usize>()
            + self.streamer.vram_bytes();
        base + self.scratch.as_ref().map(|s| s.vram_bytes()).unwrap_or(0)
    }

    /// Encode raw PNG/JPEG/WebP/GIF/BMP image bytes into projected `[n_out, projection_dim]`
    /// IEEE FP16 embeddings ready for injection into `MuseGlimmerModel`.
    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<EncodedImage> {
        let img = image::load_from_memory(bytes)
            .context("failed to decode image bytes (supported: png, jpeg, webp, gif, bmp)")?;
        let rgb_orig = img.to_rgb8();
        let orig_w = rgb_orig.width() as usize;
        let orig_h = rgb_orig.height() as usize;
        let patch_hw = self.cfg.patch_size * self.cfg.spatial_merge;
        let (nx, ny) = calc_muse_image_size(orig_w, orig_h, patch_hw, self.cfg.max_image_tokens);
        let resized = if orig_w == nx && orig_h == ny {
            rgb_orig
        } else {
            image::imageops::resize(
                &rgb_orig,
                nx as u32,
                ny as u32,
                image::imageops::FilterType::Lanczos3,
            )
        };

        let grid_w = nx / self.cfg.patch_size;
        let grid_h = ny / self.cfg.patch_size;
        let n_tok = grid_w * grid_h;
        let ow = grid_w / self.cfg.spatial_merge;
        let oh = grid_h / self.cfg.spatial_merge;
        let n_out = ow * oh;

        let patches_f16 = extract_muse_patches_f16(
            resized.as_raw(),
            nx,
            ny,
            self.cfg.patch_size,
            self.cfg.image_mean,
            self.cfg.image_std,
        );
        let pos_f16 = interpolate_muse_pos_embd_f32(
            &self.pos_embd_f32,
            self.cfg.pos_grid_side,
            self.cfg.n_embd,
            grid_w,
            grid_h,
            self.cfg.swap_pos_wh,
        );
        let plan = build_sparse_window_plan(grid_w, grid_h, self.cfg.pos_grid_side);

        let need_realloc = match &self.scratch {
            Some(sc) => sc.cap_tok < n_tok || sc.cap_out < n_out,
            None => true,
        };
        if need_realloc {
            self.scratch = None; // free old before allocating larger
            self.scratch = Some(MuseVisionScratch::alloc(
                n_tok,
                n_out,
                &self.cfg,
                self.mm0_w.rows,
                self.mm1_w.rows,
            )?);
        }
        let sc = self.scratch.as_mut().unwrap();

        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;
        let n_head = self.cfg.n_head;
        let head_dim = self.cfg.head_dim;
        let eps = self.cfg.layer_norm_eps;
        let theta = self.cfg.rope_theta;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let patch_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;

        // Upload patches, interpolated pos_embd, and permutation/RoPE index buffers.
        let patch_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(patches_f16.as_ptr() as *const u8, patches_f16.len() * 2)
        };
        let pos_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(pos_f16.as_ptr() as *const u8, pos_f16.len() * 2)
        };
        let as_i32_bytes = |v: &[i32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
        };
        sc.patch_in
            .copy_from_host_at_on(0, patch_bytes, self.stream.raw())?;
        sc.x_b
            .copy_from_host_at_on(0, pos_bytes, self.stream.raw())?;
        sc.pos_w_dev
            .copy_from_host_at_on(0, as_i32_bytes(&plan.rpos_w), self.stream.raw())?;
        sc.pos_h_dev
            .copy_from_host_at_on(0, as_i32_bytes(&plan.rpos_h), self.stream.raw())?;
        sc.sp_perm_dev
            .copy_from_host_at_on(0, as_i32_bytes(&plan.sp_perm), self.stream.raw())?;
        sc.inv_perm_dev
            .copy_from_host_at_on(0, as_i32_bytes(&plan.inv_perm), self.stream.raw())?;

        // 1. Patch projection + pos_embd add -> x_b
        cuda_ffi::vision_gemm_f16(
            &sc.patch_in,
            &self.patch_w_f16,
            None,
            &mut sc.x_b,
            n_tok,
            n_embd,
            patch_dim,
            true,
            &self.stream,
        )?;

        // 2. Permute into sparse window order (x_b -> x_a), then pre_ln (x_a -> x_b)
        cuda_ffi::vision_gather_rows_f16(&sc.x_b, &sc.sp_perm_dev, &mut sc.x_a, n_tok, n_embd, &self.stream)?;
        cuda_ffi::vision_layernorm_f16(
            &sc.x_a,
            &self.pre_ln_w,
            &self.pre_ln_b,
            &mut sc.x_b,
            n_tok,
            n_embd,
            eps,
            &self.stream,
        )?;
        // Residual stream lives in `sc.x_b` across all 50 ViT layers.

        // 3. 50 ViT layers
        let sf = self.cfg.sparse_factor;
        for (il, layer) in self.layers.iter().enumerate() {
            let is_global = (il == self.cfg.n_layer - 1) || ((il + 1) % sf == 0);

            // ln1
            cuda_ffi::vision_layernorm_f16(
                &sc.x_b,
                &layer.ln1_w,
                &layer.ln1_b,
                &mut sc.norm_buf,
                n_tok,
                n_embd,
                eps,
                &self.stream,
            )?;

            // Q, K, V projections
            self.streamer.stage_f16(&self.gguf, &layer.q_w, &self.stream)?;
            cuda_ffi::vision_gemm_f16(
                &sc.norm_buf,
                &self.streamer.f16_dev,
                Some(&layer.q_b),
                &mut sc.q_buf,
                n_tok,
                n_embd,
                n_embd,
                false,
                &self.stream,
            )?;

            self.streamer.stage_f16(&self.gguf, &layer.k_w, &self.stream)?;
            cuda_ffi::vision_gemm_f16(
                &sc.norm_buf,
                &self.streamer.f16_dev,
                Some(&layer.k_b),
                &mut sc.k_buf,
                n_tok,
                n_embd,
                n_embd,
                false,
                &self.stream,
            )?;

            self.streamer.stage_f16(&self.gguf, &layer.v_w, &self.stream)?;
            cuda_ffi::vision_gemm_f16(
                &sc.norm_buf,
                &self.streamer.f16_dev,
                Some(&layer.v_b),
                &mut sc.v_buf,
                n_tok,
                n_embd,
                n_embd,
                false,
                &self.stream,
            )?;

            // 2D NORM RoPE on Q and K
            cuda_ffi::vision_rope_2d_f16(
                &mut sc.q_buf,
                &sc.pos_w_dev,
                &sc.pos_h_dev,
                n_tok,
                n_head,
                head_dim,
                theta,
                &self.stream,
            )?;
            cuda_ffi::vision_rope_2d_f16(
                &mut sc.k_buf,
                &sc.pos_w_dev,
                &sc.pos_h_dev,
                n_tok,
                n_head,
                head_dim,
                theta,
                &self.stream,
            )?;

            // Attention: full global or per-window contiguous slices
            if is_global || plan.sp_slens.len() <= 1 {
                cuda_ffi::vision_attn_f16(
                    &sc.q_buf,
                    &sc.k_buf,
                    &sc.v_buf,
                    &mut sc.attn_out,
                    n_tok,
                    n_head,
                    head_dim,
                    attn_scale,
                    &self.stream,
                )?;
            } else {
                let row_bytes = n_embd * 2;
                let mut off_tok = 0usize;
                for &s in &plan.sp_slens {
                    let off_b = off_tok * row_bytes;
                    let len_b = s * row_bytes;
                    let q_sl = unsafe { sc.q_buf.alias_slice(off_b, len_b)? };
                    let k_sl = unsafe { sc.k_buf.alias_slice(off_b, len_b)? };
                    let v_sl = unsafe { sc.v_buf.alias_slice(off_b, len_b)? };
                    let mut o_sl = unsafe { sc.attn_out.alias_slice(off_b, len_b)? };
                    cuda_ffi::vision_attn_f16(
                        &q_sl,
                        &k_sl,
                        &v_sl,
                        &mut o_sl,
                        s,
                        n_head,
                        head_dim,
                        attn_scale,
                        &self.stream,
                    )?;
                    off_tok += s;
                }
            }

            // Output projection + residual add into x_b
            self.streamer.stage_f16(&self.gguf, &layer.out_w, &self.stream)?;
            cuda_ffi::vision_gemm_f16(
                &sc.attn_out,
                &self.streamer.f16_dev,
                Some(&layer.out_b),
                &mut sc.x_b,
                n_tok,
                n_embd,
                n_embd,
                true,
                &self.stream,
            )?;

            // ln2
            cuda_ffi::vision_layernorm_f16(
                &sc.x_b,
                &layer.ln2_w,
                &layer.ln2_b,
                &mut sc.norm_buf,
                n_tok,
                n_embd,
                eps,
                &self.stream,
            )?;

            // FFN up + exact erf GELU + FFN down + residual add into x_b
            self.streamer.stage_f16(&self.gguf, &layer.ffn_up_w, &self.stream)?;
            cuda_ffi::vision_gemm_f16(
                &sc.norm_buf,
                &self.streamer.f16_dev,
                Some(&layer.ffn_up_b),
                &mut sc.ffn_buf,
                n_tok,
                n_ff,
                n_embd,
                false,
                &self.stream,
            )?;
            cuda_ffi::vision_gelu_f16(&mut sc.ffn_buf, n_tok * n_ff, true, &self.stream)?;

            self.streamer.stage_f16(&self.gguf, &layer.ffn_down_w, &self.stream)?;
            cuda_ffi::vision_gemm_f16(
                &sc.ffn_buf,
                &self.streamer.f16_dev,
                Some(&layer.ffn_down_b),
                &mut sc.x_b,
                n_tok,
                n_embd,
                n_ff,
                true,
                &self.stream,
            )?;
        }

        // 4. post_ln (x_b -> x_a), then inv_perm back to raster order (x_a -> x_b)
        cuda_ffi::vision_layernorm_f16(
            &sc.x_b,
            &self.post_ln_w,
            &self.post_ln_b,
            &mut sc.x_a,
            n_tok,
            n_embd,
            eps,
            &self.stream,
        )?;
        cuda_ffi::vision_gather_rows_f16(
            &sc.x_a,
            &sc.inv_perm_dev,
            &mut sc.x_b,
            n_tok,
            n_embd,
            &self.stream,
        )?;

        // 5. 2x2 pixel-shuffle merge: [grid_h * grid_w, n_embd] -> [n_out, n_embd * 4]
        cuda_ffi::vision_spatial_merge_2x2_f16(
            &sc.x_b,
            &mut sc.merged_buf,
            grid_h,
            grid_w,
            n_embd,
            &self.stream,
        )?;

        // 6. 3-linear MLP adapter + LLM vision projection (exact erf GELU, no biases)
        let mm0_out = self.mm0_w.rows;
        let mm1_out = self.mm1_w.rows;
        let out_dim = self.cfg.projection_dim;

        self.streamer.stage_f16(&self.gguf, &self.mm0_w, &self.stream)?;
        cuda_ffi::vision_gemm_f16(
            &sc.merged_buf,
            &self.streamer.f16_dev,
            None,
            &mut sc.mm_a,
            n_out,
            mm0_out,
            self.mm0_w.cols,
            false,
            &self.stream,
        )?;
        cuda_ffi::vision_gelu_f16(&mut sc.mm_a, n_out * mm0_out, true, &self.stream)?;

        self.streamer.stage_f16(&self.gguf, &self.mm1_w, &self.stream)?;
        cuda_ffi::vision_gemm_f16(
            &sc.mm_a,
            &self.streamer.f16_dev,
            None,
            &mut sc.mm_b,
            n_out,
            mm1_out,
            mm0_out,
            false,
            &self.stream,
        )?;
        cuda_ffi::vision_gelu_f16(&mut sc.mm_b, n_out * mm1_out, true, &self.stream)?;

        self.streamer.stage_f16(&self.gguf, &self.mm2_w, &self.stream)?;
        cuda_ffi::vision_gemm_f16(
            &sc.mm_b,
            &self.streamer.f16_dev,
            None,
            &mut sc.mm_a,
            n_out,
            out_dim,
            mm1_out,
            false,
            &self.stream,
        )?;

        // Read projected FP16 embeddings back to host.
        let out_elems = n_out * out_dim;
        let mut out_bytes = vec![0u8; out_elems * 2];
        sc.mm_a.copy_to_host_on(&mut out_bytes, self.stream.raw())?;
        self.stream.sync()?;
        // Release activation scratch immediately so Muse Glimmer + DFlash-2
        // keep full VRAM headroom during prefill and speculative decode.
        self.scratch = None;

        let mut embd_f16 = Vec::with_capacity(out_elems);
        for chunk in out_bytes.chunks_exact(2) {
            embd_f16.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }

        Ok(EncodedImage {
            nx,
            ny,
            grid_nx: ow,
            grid_ny: oh,
            n_tokens: n_out,
            out_dim,
            embd_f16,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_image_size_preserves_ratio_and_cap() {
        // 896x896 -> 32x32 = 1024 tokens exact
        assert_eq!(calc_muse_image_size(896, 896, 28, 1024), (896, 896));
        // 1920x1080 -> 16:9 under 1024 tokens
        let (w, h) = calc_muse_image_size(1920, 1080, 28, 1024);
        assert_eq!(w % 28, 0);
        assert_eq!(h % 28, 0);
        assert!((w / 28) * (h / 28) <= 1024);
        let ar_diff = ((w as f64 / h as f64) - (1920.0 / 1080.0)).abs();
        assert!(ar_diff < 0.08, "ar_diff={ar_diff}, got {w}x{h}");
        // Small image (64x64) -> aligns to patch_hw=28
        let (sw, sh) = calc_muse_image_size(64, 64, 28, 1024);
        assert_eq!(sw % 28, 0);
        assert_eq!(sh % 28, 0);
        assert!(sw >= 28 && sh >= 28);
    }

    #[test]
    fn sparse_window_plan_bijection_and_one_indexed_coords() {
        let plan = build_sparse_window_plan(40, 34, 32);
        let n = 40 * 34;
        assert_eq!(plan.sp_perm.len(), n);
        assert_eq!(plan.inv_perm.len(), n);
        assert_eq!(plan.sp_slens, vec![32 * 32, 32 * 8, 2 * 32, 2 * 8]);
        assert_eq!(plan.sp_slens.iter().sum::<usize>(), n);
        for orig in 0..n {
            let p = plan.inv_perm[orig] as usize;
            assert_eq!(plan.sp_perm[p] as usize, orig);
            assert_eq!(plan.rpos_w[p], (orig % 40) as i32 + 1);
            assert_eq!(plan.rpos_h[p], (orig / 40) as i32 + 1);
        }
    }

    #[test]
    fn bilinear_pos_embd_identity_when_same_grid() {
        let side = 4;
        let dim = 3;
        let src: Vec<f32> = (0..(side * side * dim)).map(|i| i as f32 * 0.25).collect();
        let out = interpolate_muse_pos_embd_f32(&src, side, dim, side, side, false);
        assert_eq!(out.len(), src.len());
        for (a, &b_bits) in src.iter().zip(out.iter()) {
            let b = f16::from_bits(b_bits).to_f32();
            assert!((a - b).abs() < 1e-2, "a={a} b={b}");
        }
    }
}

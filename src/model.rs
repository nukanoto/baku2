//! Muse Glimmer 1.5 model loader and forward-pass orchestrator.

use anyhow::{bail, ensure, Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::cuda_ffi::{
    argmax_batch_f32, argmax_f32, attention_f16, copy_d2d, embed_lookup_q8_0,
    ffn_gate_up_swiglu_quant_f16, gate_sigmoid_mul_f16, linear_qkvg_quant_f16,
    linear_quant_f16, linear_quant_f32, logit_scale_softcap_f32, qk_norm_rope_kv_write_f16,
    repack_quant_bytes, repack_quant_weights, residual_add_rms_norm_f16, rms_norm_f16,
    topk_batch_f32, CublasHandle, CudaGraph, CudaStream, DeviceBuf,
};
use crate::dflash2::{DFlash2Drafter, DFlashKvSnapshot};
use crate::gguf::GgufFile;
use crate::kv_cache::{HybridKvCache, HybridKvSnapshot};
use crate::types::{GgmlType, KvDtype, ModelConfig};

/// Default prefill micro-batch (chunk) size.
pub const DEFAULT_UBATCH: usize = 1024;

/// Maximum supported prefill micro-batch (chunk) size.
pub const MAX_UBATCH: usize = 2048;

/// Default maximum number of tokens verified in one speculative forward batch
/// (`n_draft + 1`). Larger drafter `block_size` values grow this lazily.
pub const MAX_VERIFY_TOKENS: usize = 16;

/// Maximum GPU top-k width used by sampled speculative verification.
pub const VERIFY_TOPK_MAX: usize = 64;

/// Result of one DFlash-2 speculative decoding step.
#[derive(Debug, Clone)]
pub struct SpecStepResult {
    /// All newly emitted tokens (accepted drafts + bonus/corrected token).
    /// Always non-empty.
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed in this step.
    pub n_drafted: usize,
    /// Number of draft tokens accepted (`0..=n_drafted`).
    pub n_accepted: usize,
}

/// One session snapshot held in the host-RAM LRU KV cache.
#[derive(Debug, Clone)]
struct RamKvEntry {
    /// Exact token sequence captured by `kv`/`dflash_kv`.
    tokens: Vec<u32>,
    /// Target KV cache active prefix snapshot.
    kv: HybridKvSnapshot,
    /// Drafter KV ring snapshot when DFlash-2 is attached.
    dflash_kv: Option<DFlashKvSnapshot>,
    /// Sum of target + drafter snapshot bytes.
    byte_size: usize,
    /// Monotonic clock tick of the most recent use.
    last_used: u64,
}

/// Target-side DFlash-2 integration state. Allocated only when a drafter is
/// attached so non-speculative runs pay zero extra VRAM.
struct DFlashState {
    drafter: DFlash2Drafter,
    /// The five target layer ids (`drafter.config().target_layers`).
    target_layers: [usize; 5],
    /// Rows stored in each feature buffer (`ubatch_max.max(MAX_VERIFY_TOKENS)`).
    feature_rows: usize,
    /// Reusable target-layer feature buffers (FP16 `[feature_rows, n_embd]`).
    features: [DeviceBuf; 5],
    /// Reusable batched verify logits (F32 `[verify_rows, n_vocab]`).
    verify_logits: DeviceBuf,
    verify_rows: usize,
    /// Host copy of verified logits for sampled speculative verification
    /// (lazily sized on first sampled call).
    verify_logits_host: Vec<f32>,
    /// Reusable batched argmax token ids (I32 `[verify_rows]`).
    verify_argmax_ids: DeviceBuf,
    /// Reusable GPU top-k ids/vals (I32/F32 `[verify_rows, 64]`).
    verify_topk_ids: DeviceBuf,
    verify_topk_vals: DeviceBuf,
    /// Persistent host staging for GPU top-k verification.
    verify_topk_ids_host: Vec<i32>,
    verify_topk_vals_host: Vec<f32>,
    /// Speculative rejection-sampling RNG (reseeded when sampler seed changes).
    spec_rng: StdRng,
    spec_rng_seed: Option<u64>,
    /// True when feature injection was enqueued on the drafter stream and the
    /// drafter stream has not yet been synchronized since.
    pending_feature_inject: bool,
}

impl DFlashState {
    fn vram_bytes(&self) -> usize {
        let mut total = self.verify_logits.bytes()
            + self.verify_argmax_ids.bytes()
            + self.verify_topk_ids.bytes()
            + self.verify_topk_vals.bytes();
        for f in &self.features {
            total += f.bytes();
        }
        total
    }
}

/// Build the normalized target distribution `(token_id, probability)` from
/// raw candidate logits using the exact same temperature-scale, top-k,
/// tie-breaking and top-p nucleus truncation as [`crate::sampler::Sampler`].
fn verify_distribution_from_candidates(
    candidates: &mut Vec<(u32, f32)>,
    top_k: usize,
    temperature: f32,
    top_p: f32,
    out: &mut Vec<(u32, f64)>,
) {
    out.clear();
    candidates.retain(|&(_, v)| !v.is_nan());
    if candidates.is_empty() {
        return;
    }
    if top_k > 0 && top_k < candidates.len() {
        candidates.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_logit = candidates[0].1;
    let inv_temp = 1.0f64 / temperature as f64;
    let mut probs: Vec<f64> = candidates
        .iter()
        .map(|&(_, v)| {
            let diff = (v as f64 - max_logit as f64) * inv_temp;
            if diff.is_finite() {
                diff.exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = probs.iter().sum();
    if !(total > 0.0) || !total.is_finite() {
        out.push((candidates[0].0, 1.0));
        return;
    }
    for p in &mut probs {
        *p /= total;
    }

    let keep = if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        keep.max(1)
    } else if top_p <= 0.0 {
        1
    } else {
        probs.len()
    };
    let kept_total: f64 = probs[..keep].iter().sum();
    if !(kept_total > 0.0) || !kept_total.is_finite() {
        out.push((candidates[0].0, 1.0));
        return;
    }
    for i in 0..keep {
        out.push((candidates[i].0, probs[i] / kept_total));
    }
}

fn sample_token_from_dist(dist: &[(u32, f64)], rng: &mut impl Rng) -> u32 {
    if dist.is_empty() {
        return 0;
    }
    let u = rng.gen::<f64>();
    let mut acc = 0.0f64;
    for &(id, p) in dist {
        acc += p;
        if u < acc {
            return id;
        }
    }
    dist[dist.len() - 1].0
}

fn reject_resample_from_dist(
    p: &[(u32, f64)],
    q: &[(u32, f32)],
    rng: &mut impl Rng,
) -> u32 {
    let mut residual: Vec<(u32, f64)> = Vec::with_capacity(p.len());
    let mut r_sum = 0.0f64;
    for &(id, p_id) in p {
        let q_id = q
            .iter()
            .find(|&&(qid, _)| qid == id)
            .map(|&(_, pr)| pr as f64)
            .unwrap_or(0.0);
        let r = (p_id - q_id).max(0.0);
        if r > 0.0 {
            residual.push((id, r));
            r_sum += r;
        }
    }
    if r_sum > 0.0 && r_sum.is_finite() {
        let u = rng.gen::<f64>() * r_sum;
        let mut acc = 0.0f64;
        for &(id, r) in &residual {
            acc += r;
            if u < acc {
                return id;
            }
        }
        residual[residual.len() - 1].0
    } else {
        sample_token_from_dist(p, rng)
    }
}

/// Exact Leviathan rejection sampling over a single verify batch, given a
/// per-row candidate provider (`fill_row`). Returns `(emitted, n_accepted)`.
fn sample_verify_step<F>(
    m: usize,
    n_drafted: usize,
    drafts: &[u32],
    draft_q: &[Vec<(u32, f32)>],
    top_k: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut impl Rng,
    mut fill_row: F,
) -> (Vec<u32>, usize)
where
    F: FnMut(usize, &mut Vec<(u32, f32)>),
{
    let mut candidates: Vec<(u32, f32)> = Vec::new();
    let mut p: Vec<(u32, f64)> = Vec::new();
    let mut emitted: Vec<u32> = Vec::with_capacity(m);
    let mut n_accepted = 0usize;
    for i in 0..=n_drafted {
        candidates.clear();
        fill_row(i, &mut candidates);
        verify_distribution_from_candidates(
            &mut candidates,
            top_k,
            temperature,
            top_p,
            &mut p,
        );
        if p.is_empty() {
            break;
        }
        if i == n_drafted {
            let tok = sample_token_from_dist(&p, rng);
            emitted.push(tok);
            break;
        }
        let d = drafts[i];
        let q_row = &draft_q[i];
        let p_d = p
            .iter()
            .find(|&&(id, _)| id == d)
            .map(|&(_, pr)| pr)
            .unwrap_or(0.0);
        let q_d = q_row
            .iter()
            .find(|&&(id, _)| id == d)
            .map(|&(_, pr)| pr as f64)
            .unwrap_or(0.0);
        let u = rng.gen::<f64>();
        if q_d > 0.0 && u * q_d < p_d {
            emitted.push(d);
            n_accepted += 1;
        } else {
            let tok = reject_resample_from_dist(&p, q_row, rng);
            emitted.push(tok);
            break;
        }
    }
    (emitted, n_accepted)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    /// Layers only (no final norm / LM head).
    None,
    /// Final output_norm + LM head for the last token only.
    Last,
    /// Final output_norm + LM head for every token into `verify_logits`.
    All,
}

/// All per-layer weight tensors for Muse Glimmer 1.5.
///
/// Norm weights are stored in F32; the projection matrices keep their GGML
/// quantized bytes on-device and carry their dtype alongside them.
pub struct LayerWeights {
    pub attn_norm: DeviceBuf,
    pub attn_q: DeviceBuf,
    pub attn_q_dtype: GgmlType,
    pub attn_k: DeviceBuf,
    pub attn_k_dtype: GgmlType,
    pub attn_v: DeviceBuf,
    pub attn_v_dtype: GgmlType,
    /// Fused stacked `[Q | K | V | Gate]` weight loaded for real models
    /// (`Q4KRepack`); when present, `attn_q/k/v/gate` are empty placeholders.
    pub attn_qkvg: Option<(DeviceBuf, GgmlType)>,
    pub attn_q_norm: DeviceBuf,
    pub attn_k_norm: DeviceBuf,
    pub attn_gate: DeviceBuf,
    pub attn_gate_dtype: GgmlType,
    pub attn_output: DeviceBuf,
    pub attn_output_dtype: GgmlType,
    pub post_attention_norm: DeviceBuf,
    pub ffn_norm: DeviceBuf,
    pub ffn_gate: DeviceBuf,
    pub ffn_gate_dtype: GgmlType,
    pub ffn_up: DeviceBuf,
    pub ffn_up_dtype: GgmlType,
    pub ffn_down: DeviceBuf,
    pub ffn_down_dtype: GgmlType,
    pub post_ffw_norm: DeviceBuf,
}

const QUANT_LINEAR_DTYPES: [GgmlType; 3] =
    [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0];

fn tensor_exists(gguf: &GgufFile, name: &str) -> Result<()> {
    if gguf.tensor_info(name).is_none() {
        bail!("missing tensor in GGUF: {name}");
    }
    Ok(())
}

fn load_f32_tensor(gguf: &GgufFile, name: &str, n_elems: usize) -> Result<DeviceBuf> {
    tensor_exists(gguf, name)?;
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let expected = n_elems
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("byte size overflow for {name}"))?;
    ensure!(
        bytes.len() == expected,
        "tensor {name}: expected {expected} F32 bytes for {n_elems} elements, got {}",
        bytes.len()
    );
    DeviceBuf::from_slice(bytes)
}

fn detect_quant_dtype(
    name: &str,
    bytes_len: usize,
    n_elems: usize,
    allowed: &[GgmlType],
) -> Result<GgmlType> {
    for &ty in allowed {
        if n_elems % ty.block_size() != 0 {
            continue;
        }
        if ty.tensor_bytes(n_elems) == bytes_len {
            return Ok(ty);
        }
    }
    bail!(
        "tensor {name}: no supported quantization matches {n_elems} elements / {bytes_len} bytes"
    )
}

fn load_quant_tensor(
    gguf: &GgufFile,
    name: &str,
    n_elems: usize,
    allowed: &[GgmlType],
) -> Result<(DeviceBuf, GgmlType)> {
    tensor_exists(gguf, name)?;
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let dtype = detect_quant_dtype(name, bytes.len(), n_elems, allowed)?;
    let buf = DeviceBuf::from_slice(bytes)?;
    Ok((buf, dtype))
}

fn ensure_staging(
    staging: &mut Option<DeviceBuf>,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    if staging
        .as_ref()
        .map(|b| b.bytes() >= bytes)
        .unwrap_or(false)
    {
        return Ok(());
    }
    // Any previous repack reading the old staging buffer must finish before
    // it is freed/replaced.
    stream.sync()?;
    let new_buf = DeviceBuf::alloc(bytes).context("growing load-time repack staging")?;
    *staging = Some(new_buf);
    Ok(())
}

fn load_and_repack_quant_tensor(
    gguf: &GgufFile,
    name: &str,
    n_out: usize,
    k_in: usize,
    staging: &mut Option<DeviceBuf>,
    stream: &CudaStream,
) -> Result<(DeviceBuf, GgmlType)> {
    tensor_exists(gguf, name)?;
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let n_elems = checked_elems(n_out, k_in, name)?;
    let dtype = detect_quant_dtype(name, bytes.len(), n_elems, &QUANT_LINEAR_DTYPES)?;
    let repacked = dtype.repacked_dtype();
    let repack_bytes = if k_in > 1024 && k_in % 256 == 0 && repacked.is_some() {
        repack_quant_bytes(dtype, n_out, k_in)
    } else {
        0
    };
    if repack_bytes > 0 {
        let rep_dtype = repacked.unwrap();
        ensure_staging(staging, bytes.len(), stream)?;
        let st = staging.as_mut().unwrap();
        st.copy_from_host_on(bytes, stream.raw())
            .with_context(|| format!("uploading {name} to repack staging"))?;
        let mut dst = DeviceBuf::alloc(repack_bytes)
            .with_context(|| format!("allocating repacked weight {name} ({repack_bytes} bytes)"))?;
        repack_quant_weights(dtype, st, &mut dst, n_out, k_in, stream)
            .with_context(|| format!("repacking weight {name} ({dtype:?} -> {rep_dtype:?})"))?;
        Ok((dst, rep_dtype))
    } else {
        let buf = DeviceBuf::from_slice(bytes)?;
        Ok((buf, dtype))
    }
}

fn checked_elems(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow::anyhow!("element count overflow for {what}"))
}

fn alloc_u16(elems: usize, what: &str) -> Result<DeviceBuf> {
    let bytes = elems
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("FP16 allocation overflow for {what}"))?;
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what} ({bytes} bytes)"))
}

fn alloc_bytes(elems: usize, elem_bytes: usize, what: &str) -> Result<DeviceBuf> {
    let bytes = elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| anyhow::anyhow!("allocation overflow for {what}"))?;
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what} ({bytes} bytes)"))
}

fn scratch_bytes_for(cfg: &ModelConfig, ubatch: usize) -> usize {
    // Repacked Q4_K/Q6_K prefill only needs Q8_K activation scratch:
    //   M=256, K=19968 -> 5.9 MiB (16 MiB covers fallback tiles too)
    //   M=512, K=19968 -> 11.7 MiB (24 MiB covers fallback tiles too)
    //   M>512          -> 64 MiB
    let cap_mib = if ubatch <= 256 {
        16usize
    } else if ubatch <= 512 {
        24usize
    } else {
        64usize
    };
    let scaled = (cap_mib << 20).saturating_mul(cfg.n_embd.max(1)) / 6656;
    let clamped = scaled.clamp(4 << 20, cap_mib << 20);
    // Round up to the next MiB.
    (clamped + (1 << 20) - 1) & !((1 << 20) - 1)
}

/// Loaded Muse Glimmer 1.5 model with all weights, hybrid KV cache, and
/// reusable forward-pass workspaces on device.
pub struct MuseGlimmerModel {
    cfg: ModelConfig,
    tok_embd: DeviceBuf,
    output_norm: DeviceBuf,
    output_weight: DeviceBuf,
    output_dtype: GgmlType,
    layers: Vec<LayerWeights>,
    kv_cache: HybridKvCache,
    scratch: DeviceBuf,
    stream: CudaStream,
    cublas: CublasHandle,

    // Reusable per-chunk activation buffers (sized for UBATCH_MAX tokens).
    x: DeviceBuf,
    x_next: DeviceBuf,
    attn_inp: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    attn_out: DeviceBuf,
    gate: DeviceBuf,
    gated: DeviceBuf,
    proj: DeviceBuf,
    ffn_inp: DeviceBuf,
    ffn_normed: DeviceBuf,
    ffn_gate: DeviceBuf,
    ffn_up: DeviceBuf,
    ffn_act: DeviceBuf,

    // Small per-chunk token metadata and final output buffers.
    token_ids: DeviceBuf,
    positions: DeviceBuf,
    // Persistent host staging for token/position uploads (zero per-call alloc).
    host_token_ids: Vec<i32>,
    host_positions: Vec<i32>,
    last_hidden: DeviceBuf,
    last_normed: DeviceBuf,
    logits: DeviceBuf,
    argmax_token: DeviceBuf,

    current_pos: usize,
    /// Exact token ids currently written into the target KV cache at
    /// positions `0..current_pos` (cleared on cache reset).
    cached_tokens: Vec<u32>,
    /// Configured prefill micro-batch size (`1..=MAX_UBATCH`, <= `max_ctx`).
    ubatch_max: usize,
    use_cuda_graph: bool,
    graph: CudaGraph,
    /// Per-batch-size CUDA Graph cache for speculative verify (`m=1..=16`,
    /// indexed by `m - 1`): captures forward verify + GPU batch argmax.
    verify_graphs: Vec<CudaGraph>,
    /// Adaptive DFlash-2 draft truncation threshold (0.0 disables).
    draft_p_min: f32,
    /// Host-RAM KV snapshot LRU cache capacity in bytes (0 = disabled).
    ram_cache_max_bytes: usize,
    /// Host-RAM LRU cache of multi-session KV snapshots.
    ram_cache: Vec<RamKvEntry>,
    /// Total bytes currently used by `ram_cache`.
    ram_cache_bytes: usize,
    /// Monotonic clock used for LRU eviction.
    ram_cache_clock: u64,
    dflash2: Option<DFlashState>,
}

impl MuseGlimmerModel {
    /// Load all tensors of a Muse Glimmer 1.5 GGUF into device memory using the
    /// default prefill micro-batch size (`min(1024, max_ctx)`).
    pub fn load(
        gguf: &GgufFile,
        max_ctx: usize,
        global_kv_dtype: KvDtype,
    ) -> Result<Self> {
        let ubatch = DEFAULT_UBATCH.min(max_ctx.max(1));
        Self::load_with_ubatch(gguf, max_ctx, global_kv_dtype, ubatch)
    }

    /// Load all tensors with an explicit prefill micro-batch size (clamped to
    /// `1..=MAX_UBATCH` and `<= max_ctx`).
    pub fn load_with_ubatch(
        gguf: &GgufFile,
        max_ctx: usize,
        global_kv_dtype: KvDtype,
        ubatch: usize,
    ) -> Result<Self> {
        let cfg = gguf.model_config(max_ctx, global_kv_dtype)?;
        ensure!(cfg.n_layer > 0, "model has no layers");
        ensure!(max_ctx > 0, "max_ctx must be > 0");
        let ubatch_max = ubatch.clamp(1, MAX_UBATCH).min(max_ctx);

        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let n_vocab = cfg.n_vocab;
        let attn_dim = checked_elems(n_head, head_dim, "attn_dim")?;
        let kv_dim = checked_elems(n_head_kv, head_dim, "kv_dim")?;

        let (tok_embd, tok_dtype) = load_quant_tensor(
            gguf,
            "token_embd.weight",
            checked_elems(n_vocab, n_embd, "token_embd")?,
            &[GgmlType::Q8_0],
        )?;
        ensure!(
            tok_dtype == GgmlType::Q8_0,
            "token_embd.weight must be Q8_0, got {tok_dtype:?}"
        );

        let output_norm = load_f32_tensor(gguf, "output_norm.weight", n_embd)?;
        let embd_elems = checked_elems(n_vocab, n_embd, "output weight")?;
        let (output_weight, output_dtype) = load_quant_tensor(
            gguf,
            "output.weight",
            embd_elems,
            &QUANT_LINEAR_DTYPES,
        )?;

        // Reusable temporary staging for load-time GPU weight repacking; max
        // size ~105 MiB (largest raw ffn_down tensor), dropped after sync.
        let repack_stream =
            CudaStream::new().context("creating load-time weight-repack stream")?;
        let mut staging: Option<DeviceBuf> = None;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let attn_norm = load_f32_tensor(gguf, &format!("{p}.attn_norm.weight"), n_embd)?;

            let q_name = format!("{p}.attn_q.weight");
            let k_name = format!("{p}.attn_k.weight");
            let v_name = format!("{p}.attn_v.weight");
            let gate_name = format!("{p}.attn_gate.weight");
            let total_qkvg_out = attn_dim
                .checked_mul(2)
                .and_then(|v| kv_dim.checked_mul(2).and_then(|kv| v.checked_add(kv)))
                .ok_or_else(|| anyhow::anyhow!("QKVG weight row count overflow"))?;
            let qkvg_repack_bytes =
                repack_quant_bytes(GgmlType::Q4K, total_qkvg_out, n_embd);
            let all_q4k = [&q_name, &k_name, &v_name, &gate_name]
                .iter()
                .all(|name| {
                    gguf.tensor_info(name)
                        .map(|info| info.dtype == GgmlType::Q4K)
                        .unwrap_or(false)
                });
            let fuse_qkvg = all_q4k
                && n_embd > 1024
                && n_embd % 256 == 0
                && qkvg_repack_bytes > 0;

            let (
                attn_q,
                attn_q_dtype,
                attn_k,
                attn_k_dtype,
                attn_v,
                attn_v_dtype,
                attn_gate,
                attn_gate_dtype,
                attn_qkvg,
            ) = if fuse_qkvg {
                let q_bytes = gguf.tensor_bytes(&q_name)?;
                let k_bytes = gguf.tensor_bytes(&k_name)?;
                let v_bytes = gguf.tensor_bytes(&v_name)?;
                let gate_bytes = gguf.tensor_bytes(&gate_name)?;
                ensure!(
                    q_bytes.len() == GgmlType::Q4K.tensor_bytes(attn_dim * n_embd)
                        && k_bytes.len() == GgmlType::Q4K.tensor_bytes(kv_dim * n_embd)
                        && v_bytes.len() == GgmlType::Q4K.tensor_bytes(kv_dim * n_embd)
                        && gate_bytes.len() == GgmlType::Q4K.tensor_bytes(attn_dim * n_embd),
                    "layer {il}: unexpected attn Q/K/V/Gate raw byte sizes for QKVG fusion"
                );
                let total_raw = q_bytes.len() + k_bytes.len() + v_bytes.len() + gate_bytes.len();
                ensure_staging(&mut staging, total_raw, &repack_stream)?;
                {
                    let st = staging.as_mut().unwrap();
                    st.copy_from_host_at_on(0, q_bytes, repack_stream.raw())?;
                    st.copy_from_host_at_on(q_bytes.len(), k_bytes, repack_stream.raw())?;
                    st.copy_from_host_at_on(
                        q_bytes.len() + k_bytes.len(),
                        v_bytes,
                        repack_stream.raw(),
                    )?;
                    st.copy_from_host_at_on(
                        q_bytes.len() + k_bytes.len() + v_bytes.len(),
                        gate_bytes,
                        repack_stream.raw(),
                    )?;
                }
                let mut qkvg_buf = DeviceBuf::alloc(qkvg_repack_bytes).with_context(|| {
                    format!(
                        "allocating fused QKVG weight for layer {il} ({qkvg_repack_bytes} bytes)"
                    )
                })?;
                repack_quant_weights(
                    GgmlType::Q4K,
                    staging.as_ref().unwrap(),
                    &mut qkvg_buf,
                    total_qkvg_out,
                    n_embd,
                    &repack_stream,
                )
                .with_context(|| format!("layer {il}: repacking fused QKVG weight"))?;
                (
                    DeviceBuf::alloc(0)?,
                    GgmlType::Q4KRepack,
                    DeviceBuf::alloc(0)?,
                    GgmlType::Q4KRepack,
                    DeviceBuf::alloc(0)?,
                    GgmlType::Q4KRepack,
                    DeviceBuf::alloc(0)?,
                    GgmlType::Q4KRepack,
                    Some((qkvg_buf, GgmlType::Q4KRepack)),
                )
            } else {
                let (attn_q, attn_q_dtype) = load_and_repack_quant_tensor(
                    gguf,
                    &q_name,
                    attn_dim,
                    n_embd,
                    &mut staging,
                    &repack_stream,
                )?;
                let (attn_k, attn_k_dtype) = load_and_repack_quant_tensor(
                    gguf,
                    &k_name,
                    kv_dim,
                    n_embd,
                    &mut staging,
                    &repack_stream,
                )?;
                let (attn_v, attn_v_dtype) = load_and_repack_quant_tensor(
                    gguf,
                    &v_name,
                    kv_dim,
                    n_embd,
                    &mut staging,
                    &repack_stream,
                )?;
                let (attn_gate, attn_gate_dtype) = load_and_repack_quant_tensor(
                    gguf,
                    &gate_name,
                    attn_dim,
                    n_embd,
                    &mut staging,
                    &repack_stream,
                )?;
                (
                    attn_q,
                    attn_q_dtype,
                    attn_k,
                    attn_k_dtype,
                    attn_v,
                    attn_v_dtype,
                    attn_gate,
                    attn_gate_dtype,
                    None,
                )
            };

            let attn_q_norm = load_f32_tensor(gguf, &format!("{p}.attn_q_norm.weight"), head_dim)?;
            let attn_k_norm = load_f32_tensor(gguf, &format!("{p}.attn_k_norm.weight"), head_dim)?;
            let (attn_output, attn_output_dtype) = load_and_repack_quant_tensor(
                gguf,
                &format!("{p}.attn_output.weight"),
                n_embd,
                attn_dim,
                &mut staging,
                &repack_stream,
            )?;
            let post_attention_norm =
                load_f32_tensor(gguf, &format!("{p}.post_attention_norm.weight"), n_embd)?;
            let ffn_norm = load_f32_tensor(gguf, &format!("{p}.ffn_norm.weight"), n_embd)?;
            let (ffn_gate, ffn_gate_dtype) = load_and_repack_quant_tensor(
                gguf,
                &format!("{p}.ffn_gate.weight"),
                n_ff,
                n_embd,
                &mut staging,
                &repack_stream,
            )?;
            let (ffn_up, ffn_up_dtype) = load_and_repack_quant_tensor(
                gguf,
                &format!("{p}.ffn_up.weight"),
                n_ff,
                n_embd,
                &mut staging,
                &repack_stream,
            )?;
            let (ffn_down, ffn_down_dtype) = load_and_repack_quant_tensor(
                gguf,
                &format!("{p}.ffn_down.weight"),
                n_embd,
                n_ff,
                &mut staging,
                &repack_stream,
            )?;
            let post_ffw_norm =
                load_f32_tensor(gguf, &format!("{p}.post_ffw_norm.weight"), n_embd)?;

            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_q_dtype,
                attn_k,
                attn_k_dtype,
                attn_v,
                attn_v_dtype,
                attn_qkvg,
                attn_q_norm,
                attn_k_norm,
                attn_gate,
                attn_gate_dtype,
                attn_output,
                attn_output_dtype,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_gate_dtype,
                ffn_up,
                ffn_up_dtype,
                ffn_down,
                ffn_down_dtype,
                post_ffw_norm,
            });
        }

        // Finish all pending repacks and release the temporary staging buffer.
        repack_stream
            .sync()
            .context("syncing load-time weight-repack stream")?;
        drop(staging);

        Self::from_raw_weights_with_ubatch(
            cfg,
            tok_embd,
            output_norm,
            output_weight,
            output_dtype,
            layers,
            ubatch_max,
        )
    }

    /// Construct a model from already-on-device weights. Used by the load path
    /// and by synthetic GPU integration tests.
    pub fn from_raw_weights_for_test(
        cfg: ModelConfig,
        tok_embd: DeviceBuf,
        output_norm: DeviceBuf,
        output: DeviceBuf,
        output_dtype: GgmlType,
        layers: Vec<LayerWeights>,
    ) -> Result<Self> {
        let ubatch = DEFAULT_UBATCH.min(cfg.max_ctx.max(1)).max(1);
        Self::from_raw_weights_with_ubatch(
            cfg,
            tok_embd,
            output_norm,
            output,
            output_dtype,
            layers,
            ubatch,
        )
    }

    fn from_raw_weights_with_ubatch(
        cfg: ModelConfig,
        tok_embd: DeviceBuf,
        output_norm: DeviceBuf,
        output: DeviceBuf,
        output_dtype: GgmlType,
        layers: Vec<LayerWeights>,
        ubatch: usize,
    ) -> Result<Self> {
        ensure!(
            layers.len() == cfg.n_layer,
            "expected {} layers, got {}",
            cfg.n_layer,
            layers.len()
        );
        ensure!(cfg.n_layer > 0, "model has no layers");
        ensure!(
            cfg.head_dim % 2 == 0,
            "NORM RoPE requires even head_dim, got {}",
            cfg.head_dim
        );

        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let n_vocab = cfg.n_vocab;
        let attn_dim = checked_elems(n_head, head_dim, "attn_dim")?;
        let kv_dim = checked_elems(n_head_kv, head_dim, "kv_dim")?;
        let ubatch_max = ubatch.clamp(1, MAX_UBATCH).min(cfg.max_ctx.max(1));
        // Workspaces must also fit a speculative verification batch.
        let u = ubatch_max.max(MAX_VERIFY_TOKENS);

        let stream = CudaStream::new().context("creating CUDA stream")?;
        let cublas = CublasHandle::new().context("creating cuBLAS handle")?;
        cublas.set_stream(&stream)?;

        let kv_cache = HybridKvCache::new_with_headroom(&cfg, ubatch_max)?;
        let scratch = DeviceBuf::alloc(scratch_bytes_for(&cfg, ubatch_max))
            .context("allocating FP16 dequant scratch")?;

        let x = alloc_u16(checked_elems(u, n_embd, "x")?, "x")?;
        let x_next = alloc_u16(checked_elems(u, n_embd, "x_next")?, "x_next")?;
        let attn_inp = alloc_u16(checked_elems(u, n_embd, "attn_inp")?, "attn_inp")?;
        let q = alloc_u16(checked_elems(u, attn_dim, "q")?, "q")?;
        let k = alloc_u16(checked_elems(u, kv_dim, "k")?, "k")?;
        let v = alloc_u16(checked_elems(u, kv_dim, "v")?, "v")?;
        let attn_out = alloc_u16(checked_elems(u, attn_dim, "attn_out")?, "attn_out")?;
        let gate = alloc_u16(checked_elems(u, attn_dim, "gate")?, "gate")?;
        let gated = alloc_u16(checked_elems(u, attn_dim, "gated")?, "gated")?;
        let proj = alloc_u16(checked_elems(u, n_embd, "proj")?, "proj")?;
        let ffn_inp = alloc_u16(checked_elems(u, n_embd, "ffn_inp")?, "ffn_inp")?;
        let ffn_normed = alloc_u16(checked_elems(u, n_embd, "ffn_normed")?, "ffn_normed")?;
        let ffn_gate = alloc_u16(checked_elems(u, n_ff, "ffn_gate")?, "ffn_gate")?;
        let ffn_up = alloc_u16(checked_elems(u, n_ff, "ffn_up")?, "ffn_up")?;
        let ffn_act = alloc_u16(checked_elems(u, n_ff, "ffn_act")?, "ffn_act")?;

        let token_ids = alloc_bytes(u, 4, "token_ids")?;
        let positions = alloc_bytes(u, 4, "positions")?;
        let last_hidden = alloc_u16(n_embd, "last_hidden")?;
        let last_normed = alloc_u16(n_embd, "last_normed")?;
        let logits = alloc_bytes(n_vocab, 4, "logits")?;
        let argmax_token = DeviceBuf::alloc(4).context("allocating argmax output")?;
        // CUDA Graph capture is safe for even layer counts because the hidden
        // buffer swap parity returns to the same buffer pointers each pass.
        let default_use_cuda_graph = cfg.n_layer % 2 == 0;

        Ok(Self {
            cfg,
            tok_embd,
            output_norm,
            output_weight: output,
            output_dtype,
            layers,
            kv_cache,
            scratch,
            stream,
            cublas,
            x,
            x_next,
            attn_inp,
            q,
            k,
            v,
            attn_out,
            gate,
            gated,
            proj,
            ffn_inp,
            ffn_normed,
            ffn_gate,
            ffn_up,
            ffn_act,
            token_ids,
            positions,
            host_token_ids: vec![0i32; u],
            host_positions: vec![0i32; u],
            last_hidden,
            last_normed,
            logits,
            argmax_token,
            current_pos: 0,
            cached_tokens: Vec::new(),
            ubatch_max,
            use_cuda_graph: default_use_cuda_graph,
            graph: CudaGraph::new(),
            verify_graphs: (0..MAX_VERIFY_TOKENS).map(|_| CudaGraph::new()).collect(),
            draft_p_min: 0.0,
            ram_cache_max_bytes: 0,
            ram_cache: Vec::new(),
            ram_cache_bytes: 0,
            ram_cache_clock: 0,
            dflash2: None,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Configured prefill micro-batch (chunk) size.
    pub fn ubatch_max(&self) -> usize {
        self.ubatch_max
    }

    pub fn kv_cache(&self) -> &HybridKvCache {
        &self.kv_cache
    }

    pub fn kv_cache_vram_bytes(&self) -> usize {
        self.kv_cache.vram_bytes()
    }

    /// Configure the host-RAM KV snapshot cache budget (MiB). `0` disables
    /// host caching and frees all cached snapshots. Shrinking evicts LRU
    /// entries until the remaining set fits the new budget.
    pub fn set_ram_cache_limit_mb(&mut self, max_mb: usize) {
        self.ram_cache_max_bytes = max_mb.saturating_mul(1024 * 1024);
        if self.ram_cache_max_bytes == 0 {
            self.ram_cache.clear();
            self.ram_cache_bytes = 0;
            return;
        }
        self.evict_ram_cache_to_fit(0);
    }

    /// Return `(entry_count, total_bytes_used)` for the host-RAM KV cache.
    pub fn ram_cache_stats(&self) -> (usize, usize) {
        (self.ram_cache.len(), self.ram_cache_bytes)
    }

    fn evict_ram_cache_to_fit(&mut self, extra_bytes: usize) {
        while self.ram_cache_bytes.saturating_add(extra_bytes) > self.ram_cache_max_bytes
            && !self.ram_cache.is_empty()
        {
            let oldest = self
                .ram_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .unwrap();
            let removed = self.ram_cache.remove(oldest);
            self.ram_cache_bytes = self.ram_cache_bytes.saturating_sub(removed.byte_size);
        }
    }

    fn snapshot_active_session(
        &mut self,
    ) -> Result<(HybridKvSnapshot, Option<DFlashKvSnapshot>)> {
        self.sync_drafter_stream()?;
        let active = self.cached_tokens.len();
        let kv = self.kv_cache.snapshot_active(active, &self.stream)?;
        let dflash_kv = if let Some(state) = self.dflash2.as_ref() {
            Some(state.drafter.snapshot_kv(active)?)
        } else {
            None
        };
        Ok((kv, dflash_kv))
    }

    /// Snapshot the currently active KV sequence into the host-RAM LRU cache.
    /// Returns `true` if an entry was stored.
    pub fn save_current_to_ram_cache(&mut self) -> Result<bool> {
        if self.ram_cache_max_bytes == 0 || self.cached_tokens.len() < 32 {
            return Ok(false);
        }
        let tokens = self.cached_tokens.clone();
        let (kv, dflash_kv) = self.snapshot_active_session()?;
        let byte_size =
            kv.byte_size() + dflash_kv.as_ref().map(|s| s.byte_size()).unwrap_or(0);
        if byte_size > self.ram_cache_max_bytes {
            return Ok(false);
        }
        // Replace any entry whose snapshot is a prefix of (or equal to) the
        // sequence being saved, since this snapshot supersedes it.
        let mut i = 0usize;
        while i < self.ram_cache.len() {
            let existing = &self.ram_cache[i];
            if existing.tokens.len() <= tokens.len()
                && tokens[..existing.tokens.len()] == existing.tokens[..]
            {
                let removed = self.ram_cache.remove(i);
                self.ram_cache_bytes = self.ram_cache_bytes.saturating_sub(removed.byte_size);
            } else {
                i += 1;
            }
        }
        self.evict_ram_cache_to_fit(byte_size);
        if self.ram_cache_bytes.saturating_add(byte_size) > self.ram_cache_max_bytes {
            return Ok(false);
        }
        self.ram_cache_clock = self.ram_cache_clock.wrapping_add(1);
        let last_used = self.ram_cache_clock;
        self.ram_cache_bytes = self.ram_cache_bytes.saturating_add(byte_size);
        self.ram_cache.push(RamKvEntry {
            tokens,
            kv,
            dflash_kv,
            byte_size,
            last_used,
        });
        Ok(true)
    }

    /// Enable single-token CUDA Graph capture/replay for [`Self::decode_token`]
    /// and [`Self::decode_token_greedy`]. Enabled by default on even-layer
    /// models (Muse Glimmer 1.5 has 52 layers); requires an even layer count so
    /// the alternating hidden buffers return to the same pointers each pass.
    pub fn set_use_cuda_graph(&mut self, enabled: bool) {
        self.use_cuda_graph = enabled && self.cfg.n_layer % 2 == 0;
        if let Some(state) = self.dflash2.as_mut() {
            state.drafter.set_use_cuda_graph(self.use_cuda_graph);
        }
    }

    /// Whether single-token CUDA Graph capture/replay is currently enabled.
    pub fn cuda_graph_enabled(&self) -> bool {
        self.use_cuda_graph
    }

    /// Whether a decode graph has already been captured.
    pub fn cuda_graph_captured(&self) -> bool {
        self.graph.is_captured()
    }

    /// Number of per-batch-size speculative verify CUDA Graphs captured so far.
    pub fn verify_cuda_graphs_captured(&self) -> usize {
        self.verify_graphs
            .iter()
            .filter(|g| g.is_captured())
            .count()
    }

    /// Set the DFlash-2 draft truncation probability threshold (`0.0`
    /// disables; llama.cpp default `0.10`).
    pub fn set_draft_p_min(&mut self, p_min: f32) {
        self.draft_p_min = p_min;
    }

    /// Current DFlash-2 draft truncation probability threshold.
    pub fn draft_p_min(&self) -> f32 {
        self.draft_p_min
    }

    /// Load and attach a DFlash-2 drafter GGUF sharing this model's `tok_embd`
    /// and `output_weight` device buffers.
    pub fn load_dflash2(&mut self, draft_gguf: &GgufFile) -> Result<()> {
        let drafter = DFlash2Drafter::load(
            draft_gguf,
            &self.tok_embd,
            &self.output_weight,
            self.output_dtype,
            self.cfg.max_ctx,
        )
        .context("loading DFlash-2 drafter")?;
        self.attach_dflash2(drafter)
    }

    /// Attach an already-constructed DFlash-2 drafter and allocate the
    /// target-layer feature capture buffers plus batched verify logits.
    pub fn attach_dflash2(&mut self, mut drafter: DFlash2Drafter) -> Result<()> {
        let dcfg = drafter.config().clone();
        ensure!(
            dcfg.n_embd == self.cfg.n_embd,
            "DFlash-2 n_embd {} does not match target n_embd {}",
            dcfg.n_embd,
            self.cfg.n_embd
        );
        ensure!(
            dcfg.n_vocab == self.cfg.n_vocab,
            "DFlash-2 n_vocab {} does not match target n_vocab {}",
            dcfg.n_vocab,
            self.cfg.n_vocab
        );
        ensure!(
            dcfg.target_layers.len() == 5,
            "DFlash-2 requires exactly 5 target layers, got {}",
            dcfg.target_layers.len()
        );
        let mut target_layers = [0usize; 5];
        for (k, &il) in dcfg.target_layers.iter().enumerate() {
            ensure!(
                il < self.cfg.n_layer,
                "DFlash-2 target layer {il} out of range for {}-layer target model",
                self.cfg.n_layer
            );
            target_layers[k] = il;
        }

        let n_embd = self.cfg.n_embd;
        let feature_rows = self.ubatch_max.max(MAX_VERIFY_TOKENS);
        ensure!(feature_rows > 0, "feature_rows must be > 0");
        let feature_elems = checked_elems(feature_rows, n_embd, "DFlash-2 feature buffer")?;
        let features = [
            alloc_u16(feature_elems, "DFlash-2 feature 0")?,
            alloc_u16(feature_elems, "DFlash-2 feature 1")?,
            alloc_u16(feature_elems, "DFlash-2 feature 2")?,
            alloc_u16(feature_elems, "DFlash-2 feature 3")?,
            alloc_u16(feature_elems, "DFlash-2 feature 4")?,
        ];
        let verify_rows = MAX_VERIFY_TOKENS.max(dcfg.block_size);
        let verify_elems = checked_elems(verify_rows, self.cfg.n_vocab, "DFlash-2 verify logits")?;
        let verify_logits = alloc_bytes(verify_elems, 4, "DFlash-2 verify logits")?;
        let verify_argmax_ids = alloc_bytes(verify_rows, 4, "DFlash-2 verify argmax ids")?;
        let topk_elems = checked_elems(
            verify_rows,
            VERIFY_TOPK_MAX,
            "DFlash-2 verify top-k staging",
        )?;
        let verify_topk_ids =
            alloc_bytes(topk_elems, 4, "DFlash-2 verify top-k ids")?;
        let verify_topk_vals =
            alloc_bytes(topk_elems, 4, "DFlash-2 verify top-k vals")?;

        // Start from a clean drafter context cache on attach, and propagate
        // the target's CUDA Graph setting to the drafter.
        drafter.set_use_cuda_graph(self.use_cuda_graph);
        drafter.reset().context("resetting DFlash-2 drafter")?;
        self.verify_graphs = (0..MAX_VERIFY_TOKENS).map(|_| CudaGraph::new()).collect();
        self.dflash2 = Some(DFlashState {
            drafter,
            target_layers,
            feature_rows,
            features,
            verify_logits,
            verify_rows,
            verify_logits_host: Vec::new(),
            verify_argmax_ids,
            verify_topk_ids,
            verify_topk_vals,
            verify_topk_ids_host: vec![0i32; topk_elems],
            verify_topk_vals_host: vec![0.0f32; topk_elems],
            spec_rng: StdRng::seed_from_u64(0),
            spec_rng_seed: None,
            pending_feature_inject: false,
        });
        Ok(())
    }

    /// Whether a DFlash-2 drafter is currently attached.
    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Wait for any pending feature-injection work on the drafter stream.
    fn sync_drafter_stream(&mut self) -> Result<()> {
        let pending = self
            .dflash2
            .as_ref()
            .map(|s| s.pending_feature_inject)
            .unwrap_or(false);
        if !pending {
            return Ok(());
        }
        let state = self.dflash2.as_mut().unwrap();
        state
            .drafter
            .sync_stream()
            .context("synchronizing DFlash-2 stream")?;
        state.pending_feature_inject = false;
        Ok(())
    }

    /// Reset all KV cache buffers, drafter context caches, and sequence
    /// position tracking.
    pub fn reset_cache(&mut self) -> Result<()> {
        self.sync_drafter_stream()?;
        self.kv_cache.reset(&self.stream)?;
        if let Some(state) = self.dflash2.as_mut() {
            state.drafter.reset()?;
            state.pending_feature_inject = false;
        }
        self.current_pos = 0;
        self.cached_tokens.clear();
        Ok(())
    }

    fn upload_token_and_positions(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
    ) -> Result<()> {
        ensure!(
            tokens.len() == positions.len(),
            "token/position count mismatch: {} vs {}",
            tokens.len(),
            positions.len()
        );
        ensure!(
            tokens.len() <= self.host_token_ids.len(),
            "upload of {} tokens exceeds staging capacity {}",
            tokens.len(),
            self.host_token_ids.len()
        );
        for (i, &t) in tokens.iter().enumerate() {
            self.host_token_ids[i] = t as i32;
        }
        for (i, &p) in positions.iter().enumerate() {
            self.host_positions[i] = p as i32;
        }
        let stream_raw = self.stream.raw();
        // The persistent staging vectors stay valid for the lifetime of the
        // model, and pageable host copies are staged by cudaMemcpyAsync before
        // returning, so no extra stream sync is needed before kernel launch.
        self.token_ids.copy_from_host_on(
            bytemuck::cast_slice(&self.host_token_ids[..tokens.len()]),
            stream_raw,
        )?;
        self.positions.copy_from_host_on(
            bytemuck::cast_slice(&self.host_positions[..positions.len()]),
            stream_raw,
        )?;
        Ok(())
    }

    /// Run the embedding, transformer layers, and optionally the final norm /
    /// LM head for `n_tokens` tokens whose ids and positions are already in
    /// `self.token_ids` / `self.positions`.
    fn forward_core(&mut self, n_tokens: usize, compute_logits: bool) -> Result<()> {
        let mode = if compute_logits {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        self.forward_core_mode(n_tokens, mode, false)
    }

    fn forward_core_with_capture(
        &mut self,
        n_tokens: usize,
        compute_logits: bool,
        capture_features: bool,
    ) -> Result<()> {
        let mode = if compute_logits {
            LogitsMode::Last
        } else {
            LogitsMode::None
        };
        self.forward_core_mode(n_tokens, mode, capture_features)
    }

    fn forward_core_mode(
        &mut self,
        n_tokens: usize,
        logits_mode: LogitsMode,
        capture_features: bool,
    ) -> Result<()> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let n_vocab = self.cfg.n_vocab;
        let attn_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let attn_scale = self.cfg.attn_scale();
        let rms_eps = self.cfg.rms_norm_eps;
        let post_eps = self.cfg.post_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let swa_window = self.cfg.swa_window;
        let max_ctx = self.cfg.max_ctx;
        let logit_scale = self.cfg.logit_scale;
        let softcap = self.cfg.final_logit_softcapping;
        let u = n_tokens;

        ensure!(
            u > 0 && u <= self.ubatch_max.max(MAX_VERIFY_TOKENS),
            "invalid chunk size {u} (ubatch_max={})",
            self.ubatch_max
        );

        // 1. Embedding lookup, then unweighted embedding RMS norm (eps=1e-5).
        // The normed residual lives in `self.x`; the initial per-layer
        // attention pre-norm (layer 0) is computed once here.
        embed_lookup_q8_0(
            &self.tok_embd,
            &self.token_ids,
            &mut self.x_next,
            u,
            n_embd,
            &self.stream,
        )
        .context("embedding lookup")?;
        rms_norm_f16(
            &self.x_next,
            None,
            &mut self.x,
            u,
            n_embd,
            rms_eps,
            &self.stream,
        )
        .context("unweighted embd_norm")?;
        if self.cfg.n_layer > 0 {
            rms_norm_f16(
                &self.x,
                Some(&self.layers[0].attn_norm),
                &mut self.attn_inp,
                u,
                n_embd,
                rms_eps,
                &self.stream,
            )
            .context("layer 0: attn_norm")?;
        }

        for il in 0..self.cfg.n_layer {
            let is_swa = self.cfg.is_swa(il);

            // DFlash-2 target feature extraction: capture the layer input
            // (`inpL`, i.e. current residual stream self.x before attention)
            // for every drafter target layer occurrence. Skipped entirely on
            // non-tail prefill chunks and plain single-token decode.
            if capture_features {
                if let Some(state) = self.dflash2.as_mut() {
                    ensure!(
                        u <= state.feature_rows,
                        "chunk size {u} exceeds DFlash-2 feature buffer rows {}",
                        state.feature_rows
                    );
                    let copy_bytes = u * n_embd * 2;
                    for k in 0..5 {
                        if state.target_layers[k] == il {
                            copy_d2d(
                                &mut state.features[k],
                                0,
                                &self.x,
                                0,
                                copy_bytes,
                                &self.stream,
                            )
                            .with_context(|| {
                                format!("layer {il}: capture DFlash-2 target feature {k}")
                            })?;
                        }
                    }
                }
            }

            // 2. `attn_inp` already holds rms_norm(x, layers[il].attn_norm)
            // from the previous layer's fused post-FFN residual kernel (or
            // the pre-loop norm above for layer 0).

            // Q/K/V projections (fused single QKVG call when stacked weight
            // was loaded; otherwise separate raw/repacked linear calls).
            if let Some((qkvg_w, qkvg_dtype)) = &self.layers[il].attn_qkvg {
                linear_qkvg_quant_f16(
                    &self.cublas,
                    qkvg_w,
                    *qkvg_dtype,
                    &self.attn_inp,
                    &mut self.q,
                    &mut self.k,
                    &mut self.v,
                    &mut self.gate,
                    &mut self.scratch,
                    u,
                    attn_dim,
                    kv_dim,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: attn_qkvg"))?;
            } else {
                linear_quant_f16(
                    &self.cublas,
                    &self.layers[il].attn_q,
                    self.layers[il].attn_q_dtype,
                    &self.attn_inp,
                    &mut self.q,
                    &mut self.scratch,
                    u,
                    attn_dim,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: attn_q"))?;
                linear_quant_f16(
                    &self.cublas,
                    &self.layers[il].attn_k,
                    self.layers[il].attn_k_dtype,
                    &self.attn_inp,
                    &mut self.k,
                    &mut self.scratch,
                    u,
                    kv_dim,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: attn_k"))?;
                linear_quant_f16(
                    &self.cublas,
                    &self.layers[il].attn_v,
                    self.layers[il].attn_v_dtype,
                    &self.attn_inp,
                    &mut self.v,
                    &mut self.scratch,
                    u,
                    kv_dim,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: attn_v"))?;
            }

            // QK-norm (eps=1e-5), NORM-RoPE on SWA layers only, KV write.
            {
                let layer_w = &self.layers[il];
                let cache = self.kv_cache.layer_mut(il);
                let kv_is_q4_1 = cache.is_q4_1();
                let ring_or_max = if is_swa { cache.capacity } else { max_ctx };
                qk_norm_rope_kv_write_f16(
                    &mut self.q,
                    &mut self.k,
                    &self.v,
                    &layer_w.attn_q_norm,
                    &layer_w.attn_k_norm,
                    &self.positions,
                    cache.k_f16.as_mut(),
                    cache.v_f16.as_mut(),
                    cache.k_q4_1.as_mut(),
                    cache.v_q4_1.as_mut(),
                    kv_is_q4_1,
                    u,
                    n_head,
                    n_head_kv,
                    head_dim,
                    is_swa,
                    swa_window,
                    ring_or_max,
                    rope_theta,
                    rms_eps,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: qk_norm_rope_kv_write"))?;
            }

            // Causal GQA attention (SWA or Global cache).
            {
                let cache = self.kv_cache.layer(il);
                let kv_is_q4_1 = cache.is_q4_1();
                let ring_or_max = if is_swa { cache.capacity } else { max_ctx };
                attention_f16(
                    &self.q,
                    cache.k_f16.as_ref(),
                    cache.v_f16.as_ref(),
                    cache.k_q4_1.as_ref(),
                    cache.v_q4_1.as_ref(),
                    kv_is_q4_1,
                    &mut self.attn_out,
                    &self.positions,
                    u,
                    n_head,
                    n_head_kv,
                    head_dim,
                    is_swa,
                    swa_window,
                    ring_or_max,
                    attn_scale,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: attention"))?;
            }

            // attn_gate projection (already produced by fused QKVG), then
            // sigmoid-gate multiply and attn_output.
            if self.layers[il].attn_qkvg.is_none() {
                linear_quant_f16(
                    &self.cublas,
                    &self.layers[il].attn_gate,
                    self.layers[il].attn_gate_dtype,
                    &self.attn_inp,
                    &mut self.gate,
                    &mut self.scratch,
                    u,
                    attn_dim,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: attn_gate"))?;
            }
            gate_sigmoid_mul_f16(
                &self.attn_out,
                &self.gate,
                &mut self.gated,
                u * attn_dim,
                &self.stream,
            )
            .with_context(|| format!("layer {il}: gate_sigmoid_mul"))?;
            linear_quant_f16(
                &self.cublas,
                &self.layers[il].attn_output,
                self.layers[il].attn_output_dtype,
                &self.gated,
                &mut self.proj,
                &mut self.scratch,
                u,
                n_embd,
                attn_dim,
                &self.stream,
            )
            .with_context(|| format!("layer {il}: attn_output"))?;

            // Fused post_attention_norm (eps=1e-8) + residual + ffn_norm (1e-5).
            residual_add_rms_norm_f16(
                &self.x,
                &self.proj,
                &self.layers[il].post_attention_norm,
                post_eps,
                Some(&self.layers[il].ffn_norm),
                rms_eps,
                &mut self.ffn_inp,
                Some(&mut self.ffn_normed),
                u,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {il}: post_attention residual+norm"))?;

            // Fused FFN gate + up quantized linear + SwiGLU (subagent A
            // dual-GEMV+SwiGLU for M <= 8, prefill GEMM path for M > 8), then
            // down projection.
            ffn_gate_up_swiglu_quant_f16(
                &self.cublas,
                &self.layers[il].ffn_gate,
                self.layers[il].ffn_gate_dtype,
                &self.layers[il].ffn_up,
                self.layers[il].ffn_up_dtype,
                &self.ffn_normed,
                &mut self.ffn_act,
                Some(&mut self.ffn_gate),
                Some(&mut self.ffn_up),
                &mut self.scratch,
                u,
                n_ff,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {il}: ffn_gate_up_swiglu"))?;
            linear_quant_f16(
                &self.cublas,
                &self.layers[il].ffn_down,
                self.layers[il].ffn_down_dtype,
                &self.ffn_act,
                &mut self.proj,
                &mut self.scratch,
                u,
                n_embd,
                n_ff,
                &self.stream,
            )
            .with_context(|| format!("layer {il}: ffn_down"))?;

            // Fused post_ffw_norm (eps=1e-8) + residual, fused with the next
            // RMSNorm so each layer needs no separate attention pre-norm:
            //  * non-final layers: next_norm = layers[il+1].attn_norm -> attn_inp
            //  * final layer with a single token (decode): next_norm =
            //    output_norm -> last_normed (skips copy_d2d + output_norm!)
            //  * final prefill layer: no next norm; the last token is extracted
            //    and output-normed below.
            if il + 1 < self.cfg.n_layer {
                residual_add_rms_norm_f16(
                    &self.ffn_inp,
                    &self.proj,
                    &self.layers[il].post_ffw_norm,
                    post_eps,
                    Some(&self.layers[il + 1].attn_norm),
                    rms_eps,
                    &mut self.x_next,
                    Some(&mut self.attn_inp),
                    u,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: post_ffw residual+next_attn_norm"))?;
            } else if u == 1 && logits_mode == LogitsMode::Last {
                residual_add_rms_norm_f16(
                    &self.ffn_inp,
                    &self.proj,
                    &self.layers[il].post_ffw_norm,
                    post_eps,
                    Some(&self.output_norm),
                    rms_eps,
                    &mut self.x_next,
                    Some(&mut self.last_normed),
                    u,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: post_ffw residual+output_norm"))?;
            } else {
                residual_add_rms_norm_f16(
                    &self.ffn_inp,
                    &self.proj,
                    &self.layers[il].post_ffw_norm,
                    post_eps,
                    None,
                    0.0,
                    &mut self.x_next,
                    None,
                    u,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {il}: post_ffw residual+norm"))?;
            }

            // Alternate hidden buffers between layers. For every even layer
            // count (4, 52, ...) `self.x` ends up pointing at the same buffer
            // at the start and end of a forward pass, which keeps captured
            // single-token CUDA Graphs replay-safe.
            std::mem::swap(&mut self.x, &mut self.x_next);
        }

        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::Last => {
                // 3. Final output_norm (eps=1e-5) on the last token only, LM head.
                // For single-token decode the final residual kernel above already
                // produced `last_normed`, eliminating copy_d2d + output_norm.
                if u > 1 {
                    let row_bytes = n_embd * 2;
                    let last_row_offset = (u - 1) * row_bytes;
                    copy_d2d(
                        &mut self.last_hidden,
                        0,
                        &self.x,
                        last_row_offset,
                        row_bytes,
                        &self.stream,
                    )
                    .context("copy last hidden row")?;
                    rms_norm_f16(
                        &self.last_hidden,
                        Some(&self.output_norm),
                        &mut self.last_normed,
                        1,
                        n_embd,
                        rms_eps,
                        &self.stream,
                    )
                    .context("output_norm")?;
                }
                linear_quant_f32(
                    &self.cublas,
                    &self.output_weight,
                    self.output_dtype,
                    &self.last_normed,
                    &mut self.logits,
                    &mut self.scratch,
                    1,
                    n_vocab,
                    n_embd,
                    &self.stream,
                )
                .context("output projection")?;
                // 4. Logit scale + softcap.
                logit_scale_softcap_f32(
                    &mut self.logits,
                    1,
                    n_vocab,
                    logit_scale,
                    softcap,
                    &self.stream,
                )
                .context("logit_scale_softcap")?;
            }
            LogitsMode::All => {
                // Speculative verification batch: output-norm all m tokens and
                // project all m logits into `verify_logits`, then apply the
                // exact same logit scale/softcap as single-token decode so
                // greedy and sampled verification share one captured graph.
                ensure!(
                    self.dflash2.is_some(),
                    "LogitsMode::All requires an attached DFlash-2 drafter"
                );
                let verify_rows = self.dflash2.as_ref().unwrap().verify_rows;
                ensure!(
                    u <= verify_rows,
                    "verify batch size {u} exceeds allocated verify_rows {verify_rows}"
                );
                rms_norm_f16(
                    &self.x,
                    Some(&self.output_norm),
                    &mut self.x_next,
                    u,
                    n_embd,
                    rms_eps,
                    &self.stream,
                )
                .context("output_norm (verify batch)")?;
                {
                    let state = self.dflash2.as_mut().unwrap();
                    linear_quant_f32(
                        &self.cublas,
                        &self.output_weight,
                        self.output_dtype,
                        &self.x_next,
                        &mut state.verify_logits,
                        &mut self.scratch,
                        u,
                        n_vocab,
                        n_embd,
                        &self.stream,
                    )
                    .context("output projection (verify batch)")?;
                    logit_scale_softcap_f32(
                        &mut state.verify_logits,
                        u,
                        n_vocab,
                        logit_scale,
                        softcap,
                        &self.stream,
                    )
                    .context("logit_scale_softcap (verify batch)")?;
                }
            }
        }

        Ok(())
    }

    fn read_logits(&self) -> Result<Vec<f32>> {
        let n_vocab = self.cfg.n_vocab;
        let mut bytes = vec![0u8; n_vocab * 4];
        // Queue the D2H copy on the same stream after the forward kernels and
        // synchronize once; stream order guarantees the bytes are ready.
        self.logits.copy_to_host_on(&mut bytes, self.stream.raw())?;
        self.stream.sync()?;
        let mut out = Vec::with_capacity(n_vocab);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Read the 4-byte GPU argmax result (single D2H copy + one stream sync).
    fn read_token_id(&self) -> Result<u32> {
        let mut bytes = [0u8; 4];
        self.argmax_token
            .copy_to_host_on(&mut bytes, self.stream.raw())?;
        self.stream.sync()?;
        let id = i32::from_ne_bytes(bytes);
        ensure!(
            id >= 0 && (id as usize) < self.cfg.n_vocab,
            "GPU argmax returned invalid token id {id}"
        );
        Ok(id as u32)
    }

    /// Run a single-token decode step (forward + logit softcap, plus argmax
    /// inside the graph so both decode APIs share the same captured graph).
    fn run_decode_forward(&mut self) -> Result<()> {
        if self.use_cuda_graph {
            if !self.graph.is_captured() {
                // Wait for token/position uploads before capture (one-time).
                self.stream.sync()?;
                self.graph.begin_capture(&self.stream)?;
                // Capture forward pass + GPU argmax together so the single
                // graph supports both logits and greedy decode; token_ids and
                // positions are read from device buffers updated before launch.
                let capture_res = self.forward_core(1, true).and_then(|_| {
                    argmax_f32(
                        &self.logits,
                        self.cfg.n_vocab,
                        &mut self.argmax_token,
                        &self.stream,
                    )
                });
                if let Err(err) = capture_res {
                    // Attempt to end capture so the stream is left in a valid
                    // state; propagate the original error.
                    let _ = self.graph.end_capture(&self.stream);
                    return Err(err);
                }
                self.graph.end_capture(&self.stream)?;
            }
            self.graph.launch(&self.stream)?;
        } else {
            self.forward_core(1, true)?;
        }
        Ok(())
    }

    /// Longest common prefix length of two token sequences.
    fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    /// Prefill `tokens` starting from the model's current sequence position
    /// (normally 0 after [`Self::reset_cache`]). Returns the post-softcap
    /// logits for the final token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let start = self.current_pos;
        self.prefill_from(tokens, start)
    }

    /// Prefix-cache-aware prefill: reuses the matching KV prefix when safe
    /// for both the target SWA ring headroom and the drafter context ring,
    /// otherwise falls back to a fresh prefill. Returns `(logits, common)`.
    pub fn prefill_with_prefix_cache(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(
            !tokens.is_empty(),
            "prefix-cache prefill requires at least one token"
        );
        ensure!(
            tokens.len() <= self.cfg.max_ctx,
            "prefill positions 0..{} exceed max_ctx {}",
            tokens.len(),
            self.cfg.max_ctx
        );
        let common =
            Self::common_prefix_len(&self.cached_tokens, tokens).min(tokens.len().saturating_sub(1));
        let prev_len = self.cached_tokens.len();
        let target_swa_cap = (0..self.cfg.n_layer)
            .filter(|&il| self.cfg.is_swa(il))
            .map(|il| self.kv_cache.layer(il).capacity)
            .min()
            .unwrap_or(self.cfg.swa_window.max(1));
        let target_swa_headroom = target_swa_cap.saturating_sub(self.cfg.swa_window);
        let drafter_swa_headroom = self
            .dflash2
            .as_ref()
            .map(|state| {
                state
                    .drafter
                    .ctx_capacity()
                    .saturating_sub(state.drafter.config().swa_window)
            })
            .unwrap_or(usize::MAX);
        let min_headroom = target_swa_headroom.min(drafter_swa_headroom);
        let vram_reusable = common > 0
            && (prev_len <= self.cfg.swa_window
                || prev_len.saturating_sub(common) <= min_headroom);

        // Find the best reusable host-RAM snapshot (if host caching enabled).
        let mut best_ram: Option<(usize, usize)> = None;
        if self.ram_cache_max_bytes > 0 {
            for (idx, entry) in self.ram_cache.iter().enumerate() {
                // A drafter-enabled model cannot restore a target-only entry.
                if self.dflash2.is_some() && entry.dflash_kv.is_none() {
                    continue;
                }
                let entry_common = Self::common_prefix_len(&entry.tokens, tokens)
                    .min(tokens.len().saturating_sub(1));
                if entry_common == 0 {
                    continue;
                }
                let entry_len = entry.tokens.len();
                let reusable = entry_len <= self.cfg.swa_window
                    || entry_len.saturating_sub(entry_common) <= min_headroom;
                if reusable
                    && best_ram
                        .map(|(_, best_common)| entry_common > best_common)
                        .unwrap_or(true)
                {
                    best_ram = Some((idx, entry_common));
                }
            }
        }
        let ram_common = best_ram.map(|(_, c)| c).unwrap_or(0);

        if vram_reusable && common >= ram_common {
            // If switching away from a longer cached session (e.g., two users
            // sharing only the system header), save the old session to RAM
            // before truncating its tail.
            if prev_len.saturating_sub(common) >= 32 {
                let _ = self.save_current_to_ram_cache()?;
            }
            self.sync_drafter_stream()?;
            self.cached_tokens.truncate(common);
            self.current_pos = common;
            let logits = self.prefill_from(&tokens[common..], common)?;
            Ok((logits, common))
        } else if let Some((idx, ram_common)) = best_ram {
            // Remove the matching entry before saving the current session so
            // LRU eviction during the save cannot discard the entry we are
            // about to restore.
            let mut entry = self.ram_cache.remove(idx);
            self.ram_cache_bytes = self.ram_cache_bytes.saturating_sub(entry.byte_size);
            let _ = self.save_current_to_ram_cache()?;
            self.sync_drafter_stream()?;
            self.kv_cache.restore_snapshot(&entry.kv, &self.stream)?;
            if let Some(ref snap) = entry.dflash_kv {
                if let Some(state) = self.dflash2.as_mut() {
                    state.drafter.restore_kv(snap)?;
                    state.pending_feature_inject = false;
                }
            }
            self.cached_tokens = entry.tokens[..ram_common].to_vec();
            self.current_pos = ram_common;
            // Keep the restored snapshot in the LRU cache, marking it most
            // recently used so a subsequent session switch can reuse it.
            self.ram_cache_clock = self.ram_cache_clock.wrapping_add(1);
            entry.last_used = self.ram_cache_clock;
            self.evict_ram_cache_to_fit(entry.byte_size);
            if self.ram_cache_bytes.saturating_add(entry.byte_size) <= self.ram_cache_max_bytes {
                self.ram_cache_bytes = self.ram_cache_bytes.saturating_add(entry.byte_size);
                self.ram_cache.push(entry);
            }
            let logits = self.prefill_from(&tokens[ram_common..], ram_common)?;
            Ok((logits, ram_common))
        } else {
            // Save the active session before replacing it so a switch to a
            // disjoint sequence does not lose the current KV state.
            let _ = self.save_current_to_ram_cache()?;
            self.reset_cache()?;
            let logits = self.prefill_from(tokens, 0)?;
            Ok((logits, 0))
        }
    }

    fn prefill_from(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        let total = tokens.len();
        ensure!(
            start + total <= self.cfg.max_ctx,
            "prefill positions {}..{} exceed max_ctx {}",
            start,
            start + total,
            self.cfg.max_ctx
        );
        let has_swa = (0..self.cfg.n_layer).any(|il| self.cfg.is_swa(il));
        let swa_window = self.cfg.swa_window.max(1);
        // Safe chunk size when SWA ring buffer has headroom `ring_cap - swa_window + 1`.
        let swa_safe_chunk = if has_swa {
            let ring_cap = (0..self.cfg.n_layer)
                .filter(|&il| self.cfg.is_swa(il))
                .map(|il| self.kv_cache.layer(il).capacity)
                .min()
                .unwrap_or(swa_window);
            (ring_cap.saturating_sub(swa_window) + 1).max(1)
        } else {
            self.ubatch_max
        };

        // Ensure any feature injection from a previous speculative step has
        // finished reading the feature buffers before we overwrite them.
        self.sync_drafter_stream()?;

        let drafter_info = self.dflash2.as_ref().map(|s| {
            let c = s.drafter.config();
            (c.swa_window.max(1), c.max_draft_tokens() > 0)
        });
        let inject_dflash = drafter_info.map(|(_, can_draft)| can_draft).unwrap_or(false);
        let drafter_swa = drafter_info.map(|(w, _)| w).unwrap_or(1);
        let end_pos_total = start + total;
        let dflash_tail_start = if inject_dflash {
            end_pos_total.saturating_sub(drafter_swa)
        } else {
            usize::MAX
        };

        let mut offset = 0usize;
        let mut last_logits: Option<Vec<f32>> = None;

        while offset < total {
            let pos = start + offset;
            let remaining = total - offset;
            let mut chunk = remaining.min(self.ubatch_max);
            if has_swa {
                if pos < swa_window {
                    chunk = chunk.min((swa_window - pos).max(swa_safe_chunk));
                } else {
                    chunk = chunk.min(swa_safe_chunk);
                }
            }
            if inject_dflash {
                // Keep each injected batch within the drafter's context ring
                // capacity (positions must be unique modulo drafter_swa) and
                // split cleanly at the tail-window boundary so only the tail
                // positions are injected.
                chunk = chunk.min(drafter_swa);
                if pos < dflash_tail_start && pos + chunk > dflash_tail_start {
                    chunk = dflash_tail_start - pos;
                }
                if pos >= dflash_tail_start {
                    // DFlash-2 activation scratch fits 64 MiB at <=1024
                    // tokens; non-tail chunks still run at full ubatch_max.
                    chunk = chunk.min(1024);
                }
            }
            chunk = chunk.max(1);

            let chunk_tokens = &tokens[offset..offset + chunk];
            let mut positions_arr = [0usize; MAX_UBATCH];
            for (i, p) in positions_arr.iter_mut().enumerate().take(chunk) {
                *p = pos + i;
            }
            self.upload_token_and_positions(chunk_tokens, &positions_arr[..chunk])?;

            let is_last = offset + chunk == total;
            let chunk_end = pos + chunk;
            let should_capture = inject_dflash && chunk_end > dflash_tail_start;
            self.forward_core_with_capture(chunk, is_last, should_capture)?;
            if should_capture {
                // Target stream must finish writing feature buffers before
                // the drafter stream reads them.
                self.stream.sync()?;
                let mut inject_positions = [0i32; MAX_UBATCH];
                for (i, p) in inject_positions.iter_mut().enumerate().take(chunk) {
                    *p = (pos + i) as i32;
                }
                {
                    let state = self.dflash2.as_mut().unwrap();
                    let DFlashState {
                        drafter,
                        features,
                        pending_feature_inject,
                        ..
                    } = state;
                    let feature_refs = [
                        &features[0],
                        &features[1],
                        &features[2],
                        &features[3],
                        &features[4],
                    ];
                    drafter
                        .inject_target_features(&feature_refs, &inject_positions[..chunk])
                        .with_context(|| {
                            format!(
                                "prefill positions {pos}..{chunk_end}: DFlash-2 feature injection"
                            )
                        })?;
                    *pending_feature_inject = true;
                }
                if !is_last {
                    // Wait for the drafter to finish reading the feature
                    // buffers before the next chunk overwrites them. On the
                    // last chunk, drafter injection runs asynchronously in
                    // parallel with host logits readback/sampling; the next
                    // draft/verify on drafter.stream is stream-ordered after
                    // it and needs no extra host sync.
                    self.sync_drafter_stream()?;
                }
            }
            if is_last {
                last_logits = Some(self.read_logits()?);
            }
            offset += chunk;
        }

        self.current_pos = start + total;
        if self.cached_tokens.len() == start {
            self.cached_tokens.extend_from_slice(tokens);
        } else if self.cached_tokens.len() > start {
            self.cached_tokens.truncate(start);
            self.cached_tokens.extend_from_slice(tokens);
        } else {
            // Non-contiguous start: sequence tracking cannot be represented
            // exactly, so invalidate prefix-cache tracking conservatively.
            self.cached_tokens.clear();
        }
        last_logits.ok_or_else(|| anyhow::anyhow!("prefill produced no logits"))
    }

    /// Decode a single token at absolute sequence position `pos`. Returns the
    /// post-softcap logits over the vocabulary.
    pub fn decode_token(&mut self, token: u32, pos: usize) -> Result<Vec<f32>> {
        ensure!(
            pos < self.cfg.max_ctx,
            "decode position {pos} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        self.sync_drafter_stream()?;
        self.upload_token_and_positions(&[token], &[pos])?;
        self.run_decode_forward()?;
        self.current_pos = pos + 1;
        if pos <= self.cached_tokens.len() {
            self.cached_tokens.truncate(pos);
            self.cached_tokens.push(token);
        } else {
            self.cached_tokens.clear();
        }
        self.read_logits()
    }

    /// Greedy single-token decode: runs the same forward/graph as
    /// [`Self::decode_token`], computes argmax on the GPU, and copies only 4
    /// bytes back to the host instead of the full vocabulary logits.
    pub fn decode_token_greedy(&mut self, token: u32, pos: usize) -> Result<u32> {
        ensure!(
            pos < self.cfg.max_ctx,
            "decode position {pos} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        self.sync_drafter_stream()?;
        self.upload_token_and_positions(&[token], &[pos])?;
        if self.use_cuda_graph {
            self.run_decode_forward()?;
        } else {
            self.forward_core(1, true)?;
            argmax_f32(
                &self.logits,
                self.cfg.n_vocab,
                &mut self.argmax_token,
                &self.stream,
            )?;
        }
        self.current_pos = pos + 1;
        if pos <= self.cached_tokens.len() {
            self.cached_tokens.truncate(pos);
            self.cached_tokens.push(token);
        } else {
            self.cached_tokens.clear();
        }
        self.read_token_id()
    }

    /// Batched target forward + GPU batch argmax for speculative verify.
    /// When CUDA Graphs are enabled, captures one graph per batch size `m`
    /// on first use and replays it thereafter (zero per-step host launches).
    fn forward_verify_batch(&mut self, tokens: &[u32], positions: &[usize]) -> Result<()> {
        ensure!(
            tokens.len() == positions.len(),
            "verify batch tokens/positions length mismatch"
        );
        ensure!(!tokens.is_empty(), "verify batch must not be empty");
        ensure!(
            tokens.len() <= MAX_VERIFY_TOKENS,
            "verify batch size {} exceeds MAX_VERIFY_TOKENS {MAX_VERIFY_TOKENS}",
            tokens.len()
        );
        for (i, &p) in positions.iter().enumerate() {
            ensure!(
                p < self.cfg.max_ctx,
                "verify position[{i}]={p} exceeds max_ctx {}",
                self.cfg.max_ctx
            );
        }
        let m = tokens.len();
        self.upload_token_and_positions(tokens, positions)?;

        if self.use_cuda_graph && self.cfg.n_layer % 2 == 0 {
            let slot = m - 1;
            if !self.verify_graphs[slot].is_captured() {
                // Wait for the token/position uploads before starting capture
                // (only on the one-time capture, never on graph replay).
                self.stream.sync()?;
                self.verify_graphs[slot].begin_capture(&self.stream)?;
                let capture_res = match self.forward_core_mode(m, LogitsMode::All, true) {
                    Ok(()) => {
                        let n_vocab = self.cfg.n_vocab;
                        let state = self.dflash2.as_mut().ok_or_else(|| {
                            anyhow::anyhow!(
                                "forward_verify_batch requires an attached DFlash-2 drafter"
                            )
                        })?;
                        argmax_batch_f32(
                            &state.verify_logits,
                            m,
                            n_vocab,
                            &mut state.verify_argmax_ids,
                            &self.stream,
                        )
                    }
                    Err(err) => Err(err),
                };
                if let Err(err) = capture_res {
                    // End capture so the stream is left in a valid state.
                    let _ = self.verify_graphs[slot].end_capture(&self.stream);
                    return Err(err);
                }
                self.verify_graphs[slot].end_capture(&self.stream)?;
            }
            self.verify_graphs[slot].launch(&self.stream)?;
        } else {
            self.forward_core_mode(m, LogitsMode::All, true)?;
            let n_vocab = self.cfg.n_vocab;
            let state = self.dflash2.as_mut().ok_or_else(|| {
                anyhow::anyhow!("forward_verify_batch requires an attached DFlash-2 drafter")
            })?;
            argmax_batch_f32(
                &state.verify_logits,
                m,
                n_vocab,
                &mut state.verify_argmax_ids,
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// Inject target-layer features for the accepted speculative prefix
    /// (`anchor` + accepted drafts at positions `pos0..=pos0+n_accepted`).
    fn inject_accepted_features(&mut self, pos0: usize, n_accepted: usize) -> Result<()> {
        let n_inject = n_accepted + 1;
        let mut inject_positions = [0i32; MAX_VERIFY_TOKENS];
        for (i, slot) in inject_positions.iter_mut().enumerate().take(n_inject) {
            *slot = (pos0 + i) as i32;
        }
        let state = self.dflash2.as_mut().unwrap();
        let DFlashState {
            drafter,
            features,
            pending_feature_inject,
            ..
        } = state;
        let feature_refs = [
            &features[0],
            &features[1],
            &features[2],
            &features[3],
            &features[4],
        ];
        drafter
            .inject_target_features(&feature_refs, &inject_positions[..n_inject])
            .with_context(|| {
                format!(
                    "DFlash-2 inject accepted features positions {pos0}..{}",
                    pos0 + n_inject
                )
            })?;
        *pending_feature_inject = true;
        Ok(())
    }

    /// Record the exact token ids now present in the target KV cache after a
    /// speculative step: `anchor` at `pos0`, accepted drafts at `pos0+1..`.
    fn record_cached_speculative(
        &mut self,
        pos0: usize,
        anchor_token: u32,
        drafts: &[u32],
        n_accepted: usize,
    ) {
        if self.cached_tokens.len() >= pos0 {
            self.cached_tokens.truncate(pos0);
            self.cached_tokens.push(anchor_token);
            self.cached_tokens.extend_from_slice(&drafts[..n_accepted]);
        } else {
            self.cached_tokens.clear();
        }
    }

    /// Run one DFlash-2 speculative decoding step starting from `anchor_token`
    /// at absolute position `pos0`.
    ///
    /// Drafts up to `n_draft` tokens, verifies `[anchor, d0..d_{k-1}]` in one
    /// batched target forward pass, injects the accepted tokens' target-layer
    /// features into the drafter, advances `current_pos`, and returns all
    /// newly emitted tokens (accepted drafts plus correction/bonus token).
    pub fn decode_speculative_step(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        n_draft: usize,
    ) -> Result<SpecStepResult> {
        ensure!(
            self.dflash2.is_some(),
            "no DFlash-2 drafter attached; call load_dflash2/attach_dflash2 first"
        );
        ensure!(
            (anchor_token as usize) < self.cfg.n_vocab,
            "anchor token {anchor_token} out of range for vocab {}",
            self.cfg.n_vocab
        );
        ensure!(
            pos0 < self.cfg.max_ctx,
            "speculative position {pos0} exceeds max_ctx {}",
            self.cfg.max_ctx
        );

        let req_draft = {
            let state = self.dflash2.as_ref().unwrap();
            let max_by_ctx = self.cfg.max_ctx.saturating_sub(pos0).saturating_sub(1);
            n_draft
                .min(state.drafter.config().max_draft_tokens())
                .min(max_by_ctx)
                .min(state.feature_rows.saturating_sub(1))
                .min(state.verify_rows.saturating_sub(1))
                .min(MAX_VERIFY_TOKENS.saturating_sub(1))
        };
        let will_run_draft = req_draft > 0;

        if !will_run_draft {
            // No drafter block will execute to synchronize its stream; make
            // sure a prior feature injection finished before the target
            // forward below overwrites the feature buffers.
            self.sync_drafter_stream()?;
        }

        let p_min = self.draft_p_min;
        let drafts = {
            let state = self.dflash2.as_mut().unwrap();
            let drafts = state
                .drafter
                .draft_tokens_with_pmin(anchor_token, pos0, req_draft, p_min)
                .with_context(|| {
                    format!("DFlash-2 draft_tokens_with_pmin at pos0={pos0} p_min={p_min}")
                })?;
            if will_run_draft {
                // draft_tokens_with_pmin synchronizes its stream before returning.
                state.pending_feature_inject = false;
            }
            drafts
        };
        let n_drafted = drafts.len();
        let m = n_drafted + 1;
        ensure!(
            pos0 + m <= self.cfg.max_ctx,
            "speculative verify batch positions {}..{} exceed max_ctx {}",
            pos0,
            pos0 + m,
            self.cfg.max_ctx
        );

        // Verification writes K/V for positions pos0..pos0+m-1. Rejected
        // drafts leave stale entries above next_pos0, which causal attention
        // never reads; the only requirement is ring headroom (`>= swa_window
        // + m`) so those writes cannot overwrite active keys `< pos0`.
        let swa_window = self.cfg.swa_window.max(1);
        if let Some(min_cap) = (0..self.cfg.n_layer)
            .filter(|&il| self.cfg.is_swa(il))
            .map(|il| self.kv_cache.layer(il).capacity)
            .min()
        {
            ensure!(
                min_cap >= swa_window + m,
                "SWA ring capacity {min_cap} lacks speculative headroom for verify batch m={m} \
                 (need >= swa_window {swa_window} + m)"
            );
        }
        {
            let state = self.dflash2.as_ref().unwrap();
            ensure!(
                m <= state.verify_rows,
                "verify batch size {m} exceeds allocated verify_rows {}",
                state.verify_rows
            );
            ensure!(
                m <= state.feature_rows,
                "verify batch size {m} exceeds DFlash-2 feature rows {}",
                state.feature_rows
            );
        }

        let mut batch_tokens = [0u32; MAX_VERIFY_TOKENS];
        batch_tokens[0] = anchor_token;
        batch_tokens[1..m].copy_from_slice(&drafts);
        let mut positions = [0usize; MAX_VERIFY_TOKENS];
        for (i, slot) in positions.iter_mut().enumerate().take(m) {
            *slot = pos0 + i;
        }
        self.forward_verify_batch(&batch_tokens[..m], &positions[..m])
            .with_context(|| format!("DFlash-2 verify batch at pos0={pos0} m={m}"))?;

        // Copy back only the m GPU argmax token ids (*4 bytes), never the
        // m*n_vocab logits.
        let m_words = m
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("verify argmax byte size overflow"))?;
        let mut id_bytes = [0u8; MAX_VERIFY_TOKENS * 4];
        ensure!(
            m_words <= id_bytes.len(),
            "verify argmax copy ({m_words} bytes) exceeds stack buffer"
        );
        {
            let state = self.dflash2.as_ref().unwrap();
            state
                .verify_argmax_ids
                .copy_to_host_on(&mut id_bytes[..m_words], self.stream.raw())?;
        }
        self.stream.sync()?;

        let n_vocab = self.cfg.n_vocab;
        let mut target_ids = [0u32; MAX_VERIFY_TOKENS];
        for (i, slot) in target_ids.iter_mut().enumerate().take(m) {
            let off = i * 4;
            let raw = i32::from_ne_bytes([
                id_bytes[off],
                id_bytes[off + 1],
                id_bytes[off + 2],
                id_bytes[off + 3],
            ]);
            ensure!(
                raw >= 0 && (raw as usize) < n_vocab,
                "GPU batch argmax row {i} returned invalid token id {raw}"
            );
            *slot = raw as u32;
        }

        // Exact greedy verification against the GPU argmax ids.
        let mut emitted: Vec<u32> = Vec::with_capacity(m);
        let mut n_accepted = 0usize;
        for i in 0..n_drafted {
            let t = target_ids[i];
            emitted.push(t);
            if t == drafts[i] {
                n_accepted += 1;
            } else {
                break;
            }
        }
        if n_accepted == n_drafted {
            emitted.push(target_ids[n_drafted]);
        }
        ensure!(
            !emitted.is_empty(),
            "DFlash-2 greedy verification produced no emitted tokens"
        );
        ensure!(
            n_accepted <= n_drafted,
            "greedy verification accepted {n_accepted} of {n_drafted} drafts"
        );

        self.inject_accepted_features(pos0, n_accepted)?;
        self.current_pos = pos0 + 1 + n_accepted;
        self.record_cached_speculative(pos0, anchor_token, &drafts, n_accepted);
        Ok(SpecStepResult {
            tokens: emitted,
            n_drafted,
            n_accepted,
        })
    }

    /// Sampled DFlash-2 speculative step (for `temperature > 0`).
    ///
    /// Runs probabilistic CPU lattice drafting from the shared draft graph,
    /// verifies `[anchor, d0..d_{k-1}]` in one batched target forward pass,
    /// computes the exact target distribution (GPU top-k fast path for
    /// `0 < top_k <= 64`, full-logits fallback otherwise), and applies exact
    /// Leviathan rejection sampling.
    pub fn decode_speculative_step_sampled(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
    ) -> Result<SpecStepResult> {
        let params = sampler.params().clone();
        if !(params.temperature > 0.0) || !params.temperature.is_finite() {
            return self.decode_speculative_step(anchor_token, pos0, n_draft);
        }
        ensure!(
            self.dflash2.is_some(),
            "no DFlash-2 drafter attached; call load_dflash2/attach_dflash2 first"
        );
        ensure!(
            (anchor_token as usize) < self.cfg.n_vocab,
            "anchor token {anchor_token} out of range for vocab {}",
            self.cfg.n_vocab
        );
        ensure!(
            pos0 < self.cfg.max_ctx,
            "speculative position {pos0} exceeds max_ctx {}",
            self.cfg.max_ctx
        );

        let req_draft = {
            let state = self.dflash2.as_ref().unwrap();
            let max_by_ctx = self.cfg.max_ctx.saturating_sub(pos0).saturating_sub(1);
            n_draft
                .min(state.drafter.config().max_draft_tokens())
                .min(max_by_ctx)
                .min(state.feature_rows.saturating_sub(1))
                .min(state.verify_rows.saturating_sub(1))
                .min(MAX_VERIFY_TOKENS.saturating_sub(1))
        };
        let will_run_draft = req_draft > 0;
        if !will_run_draft {
            self.sync_drafter_stream()?;
        }

        let p_min = self.draft_p_min;
        let (drafts, draft_q) = {
            let state = self.dflash2.as_mut().unwrap();
            if state.spec_rng_seed != Some(params.seed) {
                state.spec_rng = StdRng::seed_from_u64(params.seed ^ 0xD1A5_5EED);
                state.spec_rng_seed = Some(params.seed);
            }
            let DFlashState {
                drafter,
                spec_rng,
                pending_feature_inject,
                ..
            } = state;
            let res = drafter
                .draft_tokens_probabilistic(
                    anchor_token,
                    pos0,
                    req_draft,
                    p_min,
                    params.temperature,
                    spec_rng,
                )
                .with_context(|| {
                    format!(
                        "DFlash-2 probabilistic draft at pos0={pos0} p_min={p_min} temp={}",
                        params.temperature
                    )
                })?;
            if will_run_draft {
                *pending_feature_inject = false;
            }
            res
        };
        let n_drafted = drafts.len();
        ensure!(
            draft_q.len() == n_drafted,
            "DFlash-2 probabilistic draft length mismatch: {} tokens vs {} distributions",
            n_drafted,
            draft_q.len()
        );
        let m = n_drafted + 1;
        ensure!(
            pos0 + m <= self.cfg.max_ctx,
            "speculative verify batch positions {}..{} exceed max_ctx {}",
            pos0,
            pos0 + m,
            self.cfg.max_ctx
        );
        let swa_window = self.cfg.swa_window.max(1);
        if let Some(min_cap) = (0..self.cfg.n_layer)
            .filter(|&il| self.cfg.is_swa(il))
            .map(|il| self.kv_cache.layer(il).capacity)
            .min()
        {
            ensure!(
                min_cap >= swa_window + m,
                "SWA ring capacity {min_cap} lacks speculative headroom for verify batch m={m} \
                 (need >= swa_window {swa_window} + m)"
            );
        }
        {
            let state = self.dflash2.as_ref().unwrap();
            ensure!(
                m <= state.verify_rows,
                "verify batch size {m} exceeds allocated verify_rows {}",
                state.verify_rows
            );
            ensure!(
                m <= state.feature_rows,
                "verify batch size {m} exceeds DFlash-2 feature rows {}",
                state.feature_rows
            );
        }

        let mut batch_tokens = [0u32; MAX_VERIFY_TOKENS];
        batch_tokens[0] = anchor_token;
        batch_tokens[1..m].copy_from_slice(&drafts);
        let mut positions = [0usize; MAX_VERIFY_TOKENS];
        for (i, slot) in positions.iter_mut().enumerate().take(m) {
            *slot = pos0 + i;
        }
        self.forward_verify_batch(&batch_tokens[..m], &positions[..m])
            .with_context(|| format!("DFlash-2 sampled verify batch at pos0={pos0} m={m}"))?;

        // Build the exact target distribution per verify row and apply
        // Leviathan rejection sampling against the probabilistic drafter.
        let n_vocab = self.cfg.n_vocab;
        let top_k = params.top_k;
        let use_fast_topk = top_k > 0 && top_k <= VERIFY_TOPK_MAX && top_k <= n_vocab;
        let (emitted, n_accepted) = if use_fast_topk {
            let total_topk = m
                .checked_mul(top_k)
                .ok_or_else(|| anyhow::anyhow!("verify top-k element count overflow"))?;
            {
                let state = self.dflash2.as_mut().unwrap();
                ensure!(
                    state.verify_topk_ids_host.len() >= total_topk
                        && state.verify_topk_vals_host.len() >= total_topk,
                    "DFlash-2 verify top-k staging too small for {total_topk} elements"
                );
                topk_batch_f32(
                    &state.verify_logits,
                    m,
                    n_vocab,
                    top_k,
                    &mut state.verify_topk_ids,
                    &mut state.verify_topk_vals,
                    &self.stream,
                )
                .context("DFlash-2 verify top-k")?;
                let stream_raw = self.stream.raw();
                let DFlashState {
                    verify_topk_ids,
                    verify_topk_vals,
                    verify_topk_ids_host,
                    verify_topk_vals_host,
                    ..
                } = state;
                let ids_bytes: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut verify_topk_ids_host[..total_topk]);
                verify_topk_ids.copy_to_host_on(ids_bytes, stream_raw)?;
                let vals_bytes: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut verify_topk_vals_host[..total_topk]);
                verify_topk_vals.copy_to_host_on(vals_bytes, stream_raw)?;
            }
            self.stream.sync()?;
            let state = self.dflash2.as_mut().unwrap();
            let DFlashState {
                spec_rng,
                verify_topk_ids_host,
                verify_topk_vals_host,
                ..
            } = state;
            let ids: &[i32] = &verify_topk_ids_host[..total_topk];
            let vals: &[f32] = &verify_topk_vals_host[..total_topk];
            sample_verify_step(
                m,
                n_drafted,
                &drafts,
                &draft_q,
                top_k,
                params.temperature,
                params.top_p,
                spec_rng,
                |i, cands| {
                    let base = i * top_k;
                    for j in 0..top_k {
                        let id = ids[base + j];
                        if id >= 0 && (id as usize) < n_vocab {
                            cands.push((id as u32, vals[base + j]));
                        }
                    }
                },
            )
        } else {
            // Fallback: copy all m verify logit rows and build the target
            // distribution over the full vocabulary.
            let total = m
                .checked_mul(n_vocab)
                .ok_or_else(|| anyhow::anyhow!("verify logits element count overflow"))?;
            let stream_raw = self.stream.raw();
            {
                let state = self.dflash2.as_mut().unwrap();
                if state.verify_logits_host.len() < total {
                    state.verify_logits_host.resize(total, 0.0);
                }
                let DFlashState {
                    verify_logits,
                    verify_logits_host,
                    ..
                } = state;
                let host_bytes: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut verify_logits_host[..total]);
                verify_logits.copy_to_host_on(host_bytes, stream_raw)?;
            }
            self.stream.sync()?;
            let state = self.dflash2.as_mut().unwrap();
            let DFlashState {
                spec_rng,
                verify_logits_host,
                ..
            } = state;
            let host_logits = &verify_logits_host[..total];
            sample_verify_step(
                m,
                n_drafted,
                &drafts,
                &draft_q,
                top_k,
                params.temperature,
                params.top_p,
                spec_rng,
                |i, cands| {
                    let row = &host_logits[i * n_vocab..(i + 1) * n_vocab];
                    for (j, &v) in row.iter().enumerate() {
                        if !v.is_nan() {
                            cands.push((j as u32, v));
                        }
                    }
                },
            )
        };
        ensure!(
            !emitted.is_empty(),
            "DFlash-2 sampled verification produced no emitted tokens"
        );
        ensure!(
            n_accepted <= n_drafted,
            "sampled verification accepted {n_accepted} of {n_drafted} drafts"
        );
        ensure!(
            emitted.len() == n_accepted + 1,
            "sampled verification emitted {} tokens for {n_accepted} accepted drafts",
            emitted.len()
        );

        self.inject_accepted_features(pos0, n_accepted)?;
        self.current_pos = pos0 + 1 + n_accepted;
        self.record_cached_speculative(pos0, anchor_token, &drafts, n_accepted);
        Ok(SpecStepResult {
            tokens: emitted,
            n_drafted,
            n_accepted,
        })
    }

    /// Byte sizes of the reusable workspaces and KV cache (for test/VRAM
    /// budget assertions). Weight sizes are intentionally excluded.
    pub fn workspace_vram_bytes(&self) -> usize {
        let mut total = self.kv_cache.vram_bytes() + self.scratch.bytes();
        for buf in [
            &self.x,
            &self.x_next,
            &self.attn_inp,
            &self.q,
            &self.k,
            &self.v,
            &self.attn_out,
            &self.gate,
            &self.gated,
            &self.proj,
            &self.ffn_inp,
            &self.ffn_normed,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_act,
            &self.token_ids,
            &self.positions,
            &self.last_hidden,
            &self.last_normed,
            &self.logits,
            &self.argmax_token,
        ] {
            total += buf.bytes();
        }
        if let Some(state) = self.dflash2.as_ref() {
            total += state.vram_bytes();
        }
        total
    }
}

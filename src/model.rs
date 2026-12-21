//! Muse Glimmer 1.5 model loader and forward-pass orchestrator.

use anyhow::{bail, ensure, Context, Result};

use crate::cuda_ffi::{
    argmax_f32, attention_f16, copy_d2d, embed_lookup_q8_0, ffn_gate_up_swiglu_quant_f16,
    gate_sigmoid_mul_f16, linear_quant_f16, linear_quant_f32, logit_scale_softcap_f32,
    qk_norm_rope_kv_write_f16, residual_add_rms_norm_f16, rms_norm_f16, CublasHandle, CudaGraph,
    CudaStream, DeviceBuf,
};
use crate::gguf::GgufFile;
use crate::kv_cache::HybridKvCache;
use crate::types::{GgmlType, KvDtype, ModelConfig};

/// Maximum number of tokens processed by a single forward chunk.
pub const UBATCH_MAX: usize = 512;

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
    let mut found = None;
    for &ty in allowed {
        if n_elems % ty.block_size() != 0 {
            continue;
        }
        if ty.tensor_bytes(n_elems) == bytes.len() {
            found = Some(ty);
            break;
        }
    }
    let dtype = found.ok_or_else(|| {
        anyhow::anyhow!(
            "tensor {name}: no supported quantization matches {} elements / {} bytes",
            n_elems,
            bytes.len()
        )
    })?;
    let buf = DeviceBuf::from_slice(bytes)?;
    Ok((buf, dtype))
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

fn scratch_bytes_for(cfg: &ModelConfig) -> usize {
    // 64 MiB for the full 6656-wide 30B model, scaled down for tiny synthetic
    // models, with a 4 MiB floor so tiled dequantization always fits.
    let scaled = (64usize << 20).saturating_mul(cfg.n_embd.max(1)) / 6656;
    let clamped = scaled.clamp(4 << 20, 64 << 20);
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
    last_hidden: DeviceBuf,
    last_normed: DeviceBuf,
    logits: DeviceBuf,
    argmax_token: DeviceBuf,

    current_pos: usize,
    use_cuda_graph: bool,
    graph: CudaGraph,
}

impl MuseGlimmerModel {
    /// Load all tensors of a Muse Glimmer 1.5 GGUF into device memory.
    pub fn load(
        gguf: &GgufFile,
        max_ctx: usize,
        global_kv_dtype: KvDtype,
    ) -> Result<Self> {
        let cfg = gguf.model_config(max_ctx, global_kv_dtype)?;
        ensure!(cfg.n_layer > 0, "model has no layers");
        ensure!(max_ctx > 0, "max_ctx must be > 0");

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

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let attn_norm = load_f32_tensor(gguf, &format!("{p}.attn_norm.weight"), n_embd)?;
            let (attn_q, attn_q_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.attn_q.weight"),
                checked_elems(attn_dim, n_embd, "attn_q")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let (attn_k, attn_k_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.attn_k.weight"),
                checked_elems(kv_dim, n_embd, "attn_k")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let (attn_v, attn_v_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.attn_v.weight"),
                checked_elems(kv_dim, n_embd, "attn_v")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let attn_q_norm = load_f32_tensor(gguf, &format!("{p}.attn_q_norm.weight"), head_dim)?;
            let attn_k_norm = load_f32_tensor(gguf, &format!("{p}.attn_k_norm.weight"), head_dim)?;
            let (attn_gate, attn_gate_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.attn_gate.weight"),
                checked_elems(attn_dim, n_embd, "attn_gate")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let (attn_output, attn_output_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.attn_output.weight"),
                checked_elems(n_embd, attn_dim, "attn_output")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let post_attention_norm =
                load_f32_tensor(gguf, &format!("{p}.post_attention_norm.weight"), n_embd)?;
            let ffn_norm = load_f32_tensor(gguf, &format!("{p}.ffn_norm.weight"), n_embd)?;
            let (ffn_gate, ffn_gate_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.ffn_gate.weight"),
                checked_elems(n_ff, n_embd, "ffn_gate")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let (ffn_up, ffn_up_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.ffn_up.weight"),
                checked_elems(n_ff, n_embd, "ffn_up")?,
                &QUANT_LINEAR_DTYPES,
            )?;
            let (ffn_down, ffn_down_dtype) = load_quant_tensor(
                gguf,
                &format!("{p}.ffn_down.weight"),
                checked_elems(n_embd, n_ff, "ffn_down")?,
                &QUANT_LINEAR_DTYPES,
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

        Self::from_raw_weights_for_test(
            cfg,
            tok_embd,
            output_norm,
            output_weight,
            output_dtype,
            layers,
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
        let u = UBATCH_MAX;

        let stream = CudaStream::new().context("creating CUDA stream")?;
        let cublas = CublasHandle::new().context("creating cuBLAS handle")?;
        cublas.set_stream(&stream)?;

        let kv_cache = HybridKvCache::new(&cfg)?;
        let scratch = DeviceBuf::alloc(scratch_bytes_for(&cfg))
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
            last_hidden,
            last_normed,
            logits,
            argmax_token,
            current_pos: 0,
            use_cuda_graph: default_use_cuda_graph,
            graph: CudaGraph::new(),
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn kv_cache(&self) -> &HybridKvCache {
        &self.kv_cache
    }

    pub fn kv_cache_vram_bytes(&self) -> usize {
        self.kv_cache.vram_bytes()
    }

    /// Enable single-token CUDA Graph capture/replay for [`Self::decode_token`]
    /// and [`Self::decode_token_greedy`]. Enabled by default on even-layer
    /// models (Muse Glimmer 1.5 has 52 layers); requires an even layer count so
    /// the alternating hidden buffers return to the same pointers each pass.
    pub fn set_use_cuda_graph(&mut self, enabled: bool) {
        self.use_cuda_graph = enabled && self.cfg.n_layer % 2 == 0;
    }

    /// Whether single-token CUDA Graph capture/replay is currently enabled.
    pub fn cuda_graph_enabled(&self) -> bool {
        self.use_cuda_graph
    }

    /// Whether a decode graph has already been captured.
    pub fn cuda_graph_captured(&self) -> bool {
        self.graph.is_captured()
    }

    /// Reset all KV cache buffers and sequence position tracking.
    pub fn reset_cache(&mut self) -> Result<()> {
        self.kv_cache.reset(&self.stream)?;
        self.current_pos = 0;
        Ok(())
    }

    fn upload_token_and_positions(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
    ) -> Result<()> {
        debug_assert_eq!(tokens.len(), positions.len());
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let id_bytes: &[u8] = bytemuck::cast_slice(&ids);
        let pos_bytes: &[u8] = bytemuck::cast_slice(&pos);
        let stream_raw = self.stream.raw();
        self.token_ids
            .copy_from_host_on(id_bytes, stream_raw)?;
        self.positions
            .copy_from_host_on(pos_bytes, stream_raw)?;
        // Ensure the host vectors stay alive until the copies complete.
        self.stream.sync()?;
        Ok(())
    }

    /// Run the embedding, transformer layers, and optionally the final norm /
    /// LM head for `n_tokens` tokens whose ids and positions are already in
    /// `self.token_ids` / `self.positions`.
    fn forward_core(&mut self, n_tokens: usize, compute_logits: bool) -> Result<()> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let n_vocab = self.cfg.n_vocab;
        let attn_dim = n_head * head_dim;
        let attn_scale = self.cfg.attn_scale();
        let rms_eps = self.cfg.rms_norm_eps;
        let post_eps = self.cfg.post_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let swa_window = self.cfg.swa_window;
        let max_ctx = self.cfg.max_ctx;
        let logit_scale = self.cfg.logit_scale;
        let softcap = self.cfg.final_logit_softcapping;
        let u = n_tokens;

        ensure!(u > 0 && u <= UBATCH_MAX, "invalid chunk size {u}");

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

            // 2. `attn_inp` already holds rms_norm(x, layers[il].attn_norm)
            // from the previous layer's fused post-FFN residual kernel (or
            // the pre-loop norm above for layer 0).

            // Q/K/V projections.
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
                n_head_kv * head_dim,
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
                n_head_kv * head_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {il}: attn_v"))?;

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

            // attn_gate projection, sigmoid-gate multiply, attn_output.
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
            } else if u == 1 && compute_logits {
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

        if compute_logits {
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

    /// Prefill `tokens` starting from the model's current sequence position
    /// (normally 0 after [`Self::reset_cache`]). Returns the post-softcap
    /// logits for the final token.
    ///
    /// While the SWA ring cache has not wrapped, chunks of up to 512 tokens
    /// are processed together. Once `pos >= swa_window`, a multi-token chunk
    /// would overwrite ring entries that earlier queries in the same chunk
    /// still need, so tokens are processed one at a time to preserve exact
    /// sliding-window attention semantics.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        let start = self.current_pos;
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
            UBATCH_MAX
        };

        let mut offset = 0usize;
        let mut last_logits: Option<Vec<f32>> = None;

        while offset < total {
            let pos = start + offset;
            let remaining = total - offset;
            let mut chunk = remaining.min(UBATCH_MAX);
            if has_swa {
                if pos < swa_window {
                    chunk = chunk.min((swa_window - pos).max(swa_safe_chunk));
                } else {
                    chunk = chunk.min(swa_safe_chunk);
                }
            }
            chunk = chunk.max(1);

            let chunk_tokens = &tokens[offset..offset + chunk];
            let positions: Vec<usize> = (pos..pos + chunk).collect();
            self.upload_token_and_positions(chunk_tokens, &positions)?;

            let is_last = offset + chunk == total;
            self.forward_core(chunk, is_last)?;
            if is_last {
                last_logits = Some(self.read_logits()?);
            }
            offset += chunk;
        }

        self.current_pos = start + total;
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
        self.upload_token_and_positions(&[token], &[pos])?;
        self.run_decode_forward()?;
        self.current_pos = pos + 1;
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
        self.read_token_id()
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
        total
    }
}

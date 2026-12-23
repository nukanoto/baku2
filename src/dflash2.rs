//! Native DFlash-2 speculative decoding module for Muse Glimmer 1.5 30B.
//!
//! This module is standalone and self-contained: it parses the DFlash-2 drafter
//! GGUF metadata/tensors, runs the two drafter phases, and implements greedy
//! verification.
//!
//! * **Encoder / injection** (`inject_target_features`): concatenates the five
//!   target-layer feature buffers `[token, 5 * n_embd]` -> `fc` (Q4_K) ->
//!   `enc.output_norm` (RMSNorm eps=1e-5) -> per-drafter-layer K/V projection
//!   -> per-head K RMSNorm + NEOX RoPE -> writes into each layer's FP16 SWA
//!   context ring buffer at slot `pos % ctx_capacity`.
//! * **Draft block decode** (`draft_tokens`): embeds `[anchor, MASK, ...]` with
//!   the target model's shared Q8_0 token embeddings, runs the 5 drafter layers
//!   (RMSNorm -> dynamic 2-tap conv -> Q/K/V -> QK-norm + NEOX RoPE ->
//!   non-causal SWA GQA attention -> output projection -> dynamic conv ->
//!   residual -> FFN SwiGLU with dynamic convs -> residual), applies the
//!   drafter `output_norm`, projects through the target's shared LM head, and
//!   runs the DFlash-2 selector lattice greedy walk on GPU.
//!
//! The drafter reuses (borrows) the target model's `token_embd.weight` (Q8_0)
//! and `output.weight` device buffers; the caller must keep those buffers alive
//! for the lifetime of [`DFlash2Drafter`].

use std::collections::HashSet;
use std::os::raw::c_void;

use anyhow::{bail, ensure, Context, Result};
use rand::Rng;

use crate::cuda_ffi::{
    self, ffn_gate_up_swiglu_quant_f16, logit_scale_softcap_f32, rms_norm_f16, CublasHandle,
    CudaGraph, CudaStream, DeviceBuf,
};
use crate::gguf::{GgufFile, MetadataValue};
use crate::types::GgmlType;

const DEFAULT_INJECT_CAP: usize = 256;
const SCRATCH_BYTES: usize = 24 << 20;
const QUANT_LINEAR_DTYPES: [GgmlType; 3] = [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0];

#[cfg(has_cuda)]
mod raw {
    use std::os::raw::c_void;

    extern "C" {
        pub fn baku2_embed_lookup_q8_0(
            tok_embd_q8_0: *const c_void,
            token_ids_dev: *const i32,
            out_f16: *mut u16,
            n_tokens: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_linear_quant_f32(
            cublas_handle: *mut c_void,
            weight: *const c_void,
            w_dtype: i32,
            x_f16: *const u16,
            y_f32: *mut f32,
            scratch_f16: *mut u16,
            scratch_bytes: usize,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_bf16_linear_f16(
            weight_bf16: *const u16,
            x_f16: *const u16,
            y_f16: *mut u16,
            m: i32,
            n_out: i32,
            k_in: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dflash_dynamic_conv_f16(
            hidden: *const u16,
            dynamic: *const u16,
            conv_base: *const f32,
            out: *mut u16,
            n_tokens: i32,
            hidden_size: i32,
            kernel_size: i32,
            group_size: i32,
            side: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dflash_noncausal_swa_attn_f16_v2(
            q: *const u16,
            k_block: *const u16,
            v_block: *const u16,
            k_ctx_cache: *const u16,
            v_ctx_cache: *const u16,
            out: *mut u16,
            d_positions: *const i32,
            n_block: i32,
            swa_window: i32,
            ctx_capacity: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            attn_scale: f32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(dead_code)]
        pub fn baku2_dflash2_lattice_workspace_bytes(
            n_tokens: i32,
            rank: i32,
            top_k: i32,
        ) -> usize;

        pub fn baku2_dflash2_lattice_select_v2(
            hidden: *const u16,
            logits: *const f32,
            selector_hidden: *const u16,
            selector_predecessor: *const u16,
            selector_successor: *const u16,
            d_anchor_token: *const i32,
            d_p_min: *const f32,
            workspace: *mut c_void,
            workspace_bytes: usize,
            out_tokens: *mut i32,
            out_candidates: *mut i32,
            out_scores: *mut f32,
            n_rows: i32,
            n_embd: i32,
            n_vocab: i32,
            rank: i32,
            top_k: i32,
            softcap_post: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_rms_norm_f16(
            x: *const u16,
            weight_or_null: *const f32,
            out: *mut u16,
            n_tokens: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dflash2_concat_features_f16(
            f0: *const u16,
            f1: *const u16,
            f2: *const u16,
            f3: *const u16,
            f4: *const u16,
            out: *mut u16,
            n_tokens: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dflash_inject_kv_f16(
            k_in: *const u16,
            v_in: *const u16,
            k_norm_w: *const f32,
            positions: *const i32,
            k_cache: *mut u16,
            v_cache: *mut u16,
            n_tokens: i32,
            n_head_kv: i32,
            head_dim: i32,
            cache_capacity: i32,
            rope_theta: f32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dflash_qk_norm_rope_f16(
            q: *mut u16,
            k: *mut u16,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            positions: *const i32,
            n_tokens: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            rope_theta: f32,
            rms_eps: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn baku2_dflash_residual_add_f16(
            a: *const u16,
            b: *const u16,
            out: *mut u16,
            n_elems: usize,
            stream: *mut c_void,
        ) -> i32;
    }
}

#[cfg(not(has_cuda))]
#[allow(unused_variables)]
mod raw {
    use std::os::raw::c_void;

    pub const NO_CUDA: i32 = -1000;

    pub unsafe fn baku2_embed_lookup_q8_0(
        tok_embd_q8_0: *const c_void,
        token_ids_dev: *const i32,
        out_f16: *mut u16,
        n_tokens: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_linear_quant_f32(
        cublas_handle: *mut c_void,
        weight: *const c_void,
        w_dtype: i32,
        x_f16: *const u16,
        y_f32: *mut f32,
        scratch_f16: *mut u16,
        scratch_bytes: usize,
        m: i32,
        n_out: i32,
        k_in: i32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_bf16_linear_f16(
        weight_bf16: *const u16,
        x_f16: *const u16,
        y_f16: *mut u16,
        m: i32,
        n_out: i32,
        k_in: i32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_dflash_dynamic_conv_f16(
        hidden: *const u16,
        dynamic: *const u16,
        conv_base: *const f32,
        out: *mut u16,
        n_tokens: i32,
        hidden_size: i32,
        kernel_size: i32,
        group_size: i32,
        side: i32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_dflash_noncausal_swa_attn_f16_v2(
        q: *const u16,
        k_block: *const u16,
        v_block: *const u16,
        k_ctx_cache: *const u16,
        v_ctx_cache: *const u16,
        out: *mut u16,
        d_positions: *const i32,
        n_block: i32,
        swa_window: i32,
        ctx_capacity: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    #[allow(dead_code)]
    pub unsafe fn baku2_dflash2_lattice_workspace_bytes(
        n_tokens: i32,
        rank: i32,
        top_k: i32,
    ) -> usize {
        0
    }
    pub unsafe fn baku2_dflash2_lattice_select_v2(
        hidden: *const u16,
        logits: *const f32,
        selector_hidden: *const u16,
        selector_predecessor: *const u16,
        selector_successor: *const u16,
        d_anchor_token: *const i32,
        d_p_min: *const f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out_tokens: *mut i32,
        out_candidates: *mut i32,
        out_scores: *mut f32,
        n_rows: i32,
        n_embd: i32,
        n_vocab: i32,
        rank: i32,
        top_k: i32,
        softcap_post: f32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_rms_norm_f16(
        x: *const u16,
        weight_or_null: *const f32,
        out: *mut u16,
        n_tokens: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_dflash2_concat_features_f16(
        f0: *const u16,
        f1: *const u16,
        f2: *const u16,
        f3: *const u16,
        f4: *const u16,
        out: *mut u16,
        n_tokens: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_dflash_inject_kv_f16(
        k_in: *const u16,
        v_in: *const u16,
        k_norm_w: *const f32,
        positions: *const i32,
        k_cache: *mut u16,
        v_cache: *mut u16,
        n_tokens: i32,
        n_head_kv: i32,
        head_dim: i32,
        cache_capacity: i32,
        rope_theta: f32,
        rms_eps: f32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_dflash_qk_norm_rope_f16(
        q: *mut u16,
        k: *mut u16,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        positions: *const i32,
        n_tokens: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
    pub unsafe fn baku2_dflash_residual_add_f16(
        a: *const u16,
        b: *const u16,
        out: *mut u16,
        n_elems: usize,
        stream: *mut c_void,
    ) -> i32 {
        NO_CUDA
    }
}

fn check_cuda(rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        bail!("CUDA error {rc} in {what}")
    }
}

fn as_i32(v: usize, what: &str) -> Result<i32> {
    i32::try_from(v).with_context(|| format!("{what} ({v}) does not fit in i32"))
}

fn align256(x: usize) -> usize {
    (x + 255) & !255usize
}

fn lattice_workspace_bytes(n_tokens: usize, rank: usize, top_k: usize) -> usize {
    align256(n_tokens * top_k * 4)
        + align256(n_tokens * top_k * 4)
        + align256(n_tokens * rank * 2)
        + align256(n_tokens * top_k * top_k * 4)
}

fn alloc_u16(elems: usize, what: &str) -> Result<DeviceBuf> {
    let bytes = elems
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("allocation overflow for {what}"))?;
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what} ({bytes} bytes)"))
}

fn alloc_f32(elems: usize, what: &str) -> Result<DeviceBuf> {
    let bytes = elems
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("allocation overflow for {what}"))?;
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what} ({bytes} bytes)"))
}

fn alloc_i32(elems: usize, what: &str) -> Result<DeviceBuf> {
    let elems = elems.max(1);
    let bytes = elems
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("allocation overflow for {what}"))?;
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what} ({bytes} bytes)"))
}

fn copy_i32_to_device(
    buf: &mut DeviceBuf,
    data: &[i32],
    stream: &CudaStream,
) -> Result<()> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    buf.copy_from_host_on(bytes, stream.raw())?;
    Ok(())
}

// ===========================================================================
// Configuration
// ===========================================================================

/// Parsed `dflash.*` metadata for a Muse Glimmer 1.5 DFlash-2 drafter.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub swa_window: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
    /// If 0, no logit scaling is applied (llama.cpp DFlash default).
    pub logit_scale: f32,
    /// If 0, no final logit softcap is applied (llama.cpp DFlash default).
    pub final_logit_softcapping: f32,
    /// If true, softcap is applied to selector scores instead of logits.
    pub selector_softcap_post: bool,
    /// DFlash-2 requires non-causal attention (`dflash.attention.causal = false`).
    pub causal: bool,
}

impl DFlash2Config {
    /// Ground-truth defaults for `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
    pub fn defaults() -> Self {
        Self {
            n_layer: 5,
            n_embd: 6656,
            n_ff: 19968,
            n_head: 32,
            n_head_kv: 8,
            head_dim: 128,
            n_vocab: 202048,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            swa_window: 2048,
            block_size: 16,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            target_layers: vec![2, 14, 26, 38, 50],
            mask_token_id: 201818,
            logit_scale: 0.0,
            final_logit_softcapping: 0.0,
            selector_softcap_post: false,
            causal: false,
        }
    }

    /// Parse `dflash.*` and `tokenizer.ggml.*` metadata from a drafter GGUF.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        if let Some(arch) = gguf
            .get_meta("general.architecture")
            .and_then(MetadataValue::as_str)
        {
            ensure!(
                arch == "dflash",
                "drafter GGUF architecture is '{arch}', expected 'dflash'"
            );
        }

        let mut cfg = Self::defaults();

        if let Some(v) = meta_u64(gguf, &["dflash.block_count"]) {
            cfg.n_layer = usize::try_from(v).context("invalid dflash.block_count")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.embedding_length"]) {
            cfg.n_embd = usize::try_from(v).context("invalid dflash.embedding_length")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.feed_forward_length"]) {
            cfg.n_ff = usize::try_from(v).context("invalid dflash.feed_forward_length")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.attention.head_count"]) {
            cfg.n_head = usize::try_from(v).context("invalid dflash.attention.head_count")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.attention.head_count_kv"]) {
            cfg.n_head_kv =
                usize::try_from(v).context("invalid dflash.attention.head_count_kv")?;
        }
        if let Some(v) = meta_u64(
            gguf,
            &[
                "dflash.attention.key_length",
                "dflash.attention.value_length",
            ],
        ) {
            cfg.head_dim = usize::try_from(v).context("invalid dflash head_dim")?;
        } else if (cfg.n_embd != Self::defaults().n_embd || cfg.n_head != Self::defaults().n_head)
            && cfg.n_head > 0
            && cfg.n_embd % cfg.n_head == 0
        {
            cfg.head_dim = cfg.n_embd / cfg.n_head;
        }
        if let Some(tokens) = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
        {
            cfg.n_vocab = tokens.len();
        } else if let Some(v) = meta_u64(gguf, &["dflash.vocab_size", "dflash.n_vocab"]) {
            cfg.n_vocab = usize::try_from(v).context("invalid dflash n_vocab")?;
        }
        if let Some(v) = meta_f64(
            gguf,
            &[
                "dflash.attention.layer_norm_rms_epsilon",
                "dflash.rms_norm_eps",
            ],
        ) {
            cfg.rms_norm_eps = v as f32;
        }
        if let Some(v) = meta_f64(gguf, &["dflash.rope.freq_base", "dflash.rope_theta"]) {
            cfg.rope_theta = v as f32;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.attention.sliding_window"]) {
            cfg.swa_window =
                usize::try_from(v).context("invalid dflash.attention.sliding_window")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.block_size"]) {
            cfg.block_size = usize::try_from(v).context("invalid dflash.block_size")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.conv_kernel_size"]) {
            cfg.conv_kernel_size =
                usize::try_from(v).context("invalid dflash.conv_kernel_size")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.conv_group_size"]) {
            cfg.conv_group_size =
                usize::try_from(v).context("invalid dflash.conv_group_size")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.selector_rank"]) {
            cfg.selector_rank = usize::try_from(v).context("invalid dflash.selector_rank")?;
        }
        if let Some(v) = meta_u64(gguf, &["dflash.selector_top_k"]) {
            cfg.selector_top_k =
                usize::try_from(v).context("invalid dflash.selector_top_k")?;
        }
        if let Some(v) = gguf.get_meta("dflash.target_layers") {
            let arr = v
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("dflash.target_layers is not an array"))?;
            ensure!(!arr.is_empty(), "dflash.target_layers is empty");
            let mut layers = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let id = item
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("dflash.target_layers[{i}] is not non-negative"))?;
                layers.push(usize::try_from(id).context("target layer id overflow")?);
            }
            cfg.target_layers = layers;
        } else {
            bail!("drafter GGUF is missing required metadata key 'dflash.target_layers'");
        }
        if let Some(v) = meta_u64(gguf, &["tokenizer.ggml.mask_token_id"]) {
            cfg.mask_token_id = u32::try_from(v).context("invalid tokenizer.ggml.mask_token_id")?;
        }
        if let Some(v) = meta_f64(gguf, &["dflash.logit_scale"]) {
            cfg.logit_scale = v as f32;
        }
        if let Some(v) = meta_f64(
            gguf,
            &["dflash.final_logit_softcapping", "dflash.logit_softcapping"],
        ) {
            cfg.final_logit_softcapping = v as f32;
        }
        if let Some(v) = meta_bool(gguf, &["dflash.selector_softcap_after_correction"]) {
            cfg.selector_softcap_post = v;
        }
        if let Some(v) = meta_bool(gguf, &["dflash.attention.causal"]) {
            cfg.causal = v;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.n_layer > 0, "dflash n_layer must be > 0");
        ensure!(self.n_embd > 0, "dflash n_embd must be > 0");
        ensure!(self.n_ff > 0, "dflash n_ff must be > 0");
        ensure!(self.n_head > 0, "dflash n_head must be > 0");
        ensure!(self.n_head_kv > 0, "dflash n_head_kv must be > 0");
        ensure!(
            self.n_head % self.n_head_kv == 0,
            "n_head ({}) must be divisible by n_head_kv ({})",
            self.n_head,
            self.n_head_kv
        );
        ensure!(
            self.head_dim > 0 && self.head_dim <= 128,
            "head_dim ({}) must be in 1..=128 for DFlash-2 kernels",
            self.head_dim
        );
        ensure!(self.n_vocab > 0, "dflash n_vocab must be > 0");
        ensure!(self.swa_window > 0, "dflash sliding_window must be > 0");
        ensure!(self.block_size > 0, "dflash block_size must be > 0");
        ensure!(self.selector_rank > 0, "dflash selector_rank must be > 0");
        ensure!(
            (1..=64).contains(&self.selector_top_k),
            "dflash selector_top_k ({}) must be in 1..=64",
            self.selector_top_k
        );
        ensure!(
            self.selector_top_k <= self.n_vocab,
            "selector_top_k exceeds n_vocab"
        );
        ensure!(
            !self.target_layers.is_empty(),
            "dflash target_layers must not be empty"
        );
        ensure!(
            self.target_layers.len() == 5,
            "DFlash-2 module expects 5 target layers, got {}",
            self.target_layers.len()
        );
        ensure!(
            self.mask_token_id < self.n_vocab as u32,
            "mask_token_id {} out of range for vocab {}",
            self.mask_token_id,
            self.n_vocab
        );
        ensure!(
            self.conv_kernel_size > 0 && self.conv_group_size > 0,
            "DFlash-2 requires positive conv_kernel_size and conv_group_size metadata"
        );
        ensure!(
            self.n_embd % self.conv_group_size == 0,
            "n_embd ({}) must be divisible by conv_group_size ({})",
            self.n_embd,
            self.conv_group_size
        );
        ensure!(!self.causal, "DFlash-2 requires non-causal attention");
        Ok(())
    }

    pub fn has_conv(&self) -> bool {
        self.conv_kernel_size > 0 && self.conv_group_size > 0
    }

    pub fn fc_in_dim(&self) -> usize {
        self.target_layers.len() * self.n_embd
    }

    pub fn attn_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    pub fn conv_groups(&self) -> usize {
        self.n_embd / self.conv_group_size.max(1)
    }

    pub fn conv_proj_dim(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_groups()
    }

    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Maximum number of draft tokens a block can produce.
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

fn meta_u64(gguf: &GgufFile, keys: &[&str]) -> Option<u64> {
    keys.iter()
        .filter_map(|k| gguf.get_meta(k))
        .find_map(MetadataValue::as_u64)
}

fn meta_f64(gguf: &GgufFile, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .filter_map(|k| gguf.get_meta(k))
        .find_map(MetadataValue::as_f64)
}

fn meta_bool(gguf: &GgufFile, keys: &[&str]) -> Option<bool> {
    keys.iter()
        .filter_map(|k| gguf.get_meta(k))
        .find_map(MetadataValue::as_bool)
}

// ===========================================================================
// Drafter weights
// ===========================================================================

struct DFlashLayerWeights {
    attn_norm: DeviceBuf,
    attn_q: DeviceBuf,
    attn_q_dtype: GgmlType,
    attn_k: DeviceBuf,
    attn_k_dtype: GgmlType,
    attn_v: DeviceBuf,
    attn_v_dtype: GgmlType,
    attn_q_norm: DeviceBuf,
    attn_k_norm: DeviceBuf,
    attn_output: DeviceBuf,
    attn_output_dtype: GgmlType,
    attn_conv_base: DeviceBuf,
    attn_conv_proj: DeviceBuf,
    ffn_norm: DeviceBuf,
    ffn_gate: DeviceBuf,
    ffn_gate_dtype: GgmlType,
    ffn_up: DeviceBuf,
    ffn_up_dtype: GgmlType,
    ffn_down: DeviceBuf,
    ffn_down_dtype: GgmlType,
    ffn_conv_base: DeviceBuf,
    ffn_conv_proj: DeviceBuf,
}

fn tensor_bytes_checked(
    gguf: &GgufFile,
    name: &str,
    expected_elems: usize,
    expected_dtype: Option<GgmlType>,
    allowed_dtypes: Option<&[GgmlType]>,
) -> Result<(DeviceBuf, GgmlType)> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow::anyhow!("missing tensor in DFlash-2 GGUF: {name}"))?;
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let dtype = info.dtype;
    if let Some(exp) = expected_dtype {
        ensure!(
            dtype == exp,
            "tensor {name}: expected dtype {exp:?}, got {dtype:?}"
        );
    }
    if let Some(allowed) = allowed_dtypes {
        ensure!(
            allowed.contains(&dtype),
            "tensor {name}: dtype {dtype:?} not in supported set {allowed:?}"
        );
    }
    let block_size = dtype.block_size();
    ensure!(
        expected_elems % block_size == 0,
        "tensor {name}: {expected_elems} elements not divisible by {dtype:?} block size {block_size}"
    );
    let expected_bytes = dtype.tensor_bytes(expected_elems);
    ensure!(
        bytes.len() == expected_bytes,
        "tensor {name}: expected {expected_bytes} bytes for {expected_elems} {dtype:?} elements, got {}",
        bytes.len()
    );
    let buf = DeviceBuf::from_slice(bytes)
        .with_context(|| format!("uploading tensor {name} ({} bytes)", bytes.len()))?;
    Ok((buf, dtype))
}

fn load_f32_tensor(gguf: &GgufFile, name: &str, elems: usize) -> Result<DeviceBuf> {
    // F32 elements are unquantized; validate dtype F32 and element count.
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow::anyhow!("missing tensor in DFlash-2 GGUF: {name}"))?;
    ensure!(
        info.dtype == GgmlType::F32,
        "tensor {name}: expected F32, got {:?}",
        info.dtype
    );
    let bytes = gguf.tensor_bytes(name)?;
    ensure!(
        bytes.len() == elems * 4,
        "tensor {name}: expected {} F32 bytes for {elems} elements, got {}",
        elems * 4,
        bytes.len()
    );
    DeviceBuf::from_slice(bytes).with_context(|| format!("uploading tensor {name}"))
}

fn load_bf16_tensor(gguf: &GgufFile, name: &str, elems: usize) -> Result<DeviceBuf> {
    let (buf, _) = tensor_bytes_checked(
        gguf,
        name,
        elems,
        Some(GgmlType::Bf16),
        None,
    )?;
    Ok(buf)
}

fn ensure_repack_staging(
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
    stream.sync()?;
    *staging = Some(
        DeviceBuf::alloc(bytes).context("growing DFlash-2 repack staging buffer")?,
    );
    Ok(())
}

fn load_quant_tensor(
    gguf: &GgufFile,
    name: &str,
    n_out: usize,
    k_in: usize,
    staging: &mut Option<DeviceBuf>,
    stream: &CudaStream,
) -> Result<(DeviceBuf, GgmlType)> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow::anyhow!("missing tensor in DFlash-2 GGUF: {name}"))?;
    let dtype = info.dtype;
    ensure!(
        QUANT_LINEAR_DTYPES.contains(&dtype),
        "tensor {name}: dtype {dtype:?} not in supported raw quant set {QUANT_LINEAR_DTYPES:?}"
    );
    let elems = n_out
        .checked_mul(k_in)
        .ok_or_else(|| anyhow::anyhow!("tensor {name}: element count overflow"))?;
    let block_size = dtype.block_size();
    ensure!(
        elems % block_size == 0,
        "tensor {name}: {elems} elements not divisible by {dtype:?} block size {block_size}"
    );
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let expected_bytes = dtype.tensor_bytes(elems);
    ensure!(
        bytes.len() == expected_bytes,
        "tensor {name}: expected {expected_bytes} bytes for {elems} {dtype:?} elements, got {}",
        bytes.len()
    );

    let repacked = dtype.repacked_dtype();
    let repack_bytes = if k_in > 1024 && k_in % 256 == 0 && repacked.is_some() {
        cuda_ffi::repack_quant_bytes(dtype, n_out, k_in)
    } else {
        0
    };
    if repack_bytes > 0 {
        let rep_dtype = repacked.unwrap();
        ensure_repack_staging(staging, bytes.len(), stream)?;
        let st = staging.as_mut().unwrap();
        st.copy_from_host_on(bytes, stream.raw())
            .with_context(|| format!("uploading tensor {name} to DFlash-2 repack staging"))?;
        let mut dst = DeviceBuf::alloc(repack_bytes)
            .with_context(|| format!("allocating repacked DFlash-2 tensor {name} ({repack_bytes} bytes)"))?;
        cuda_ffi::repack_quant_weights(dtype, st, &mut dst, n_out, k_in, stream)
            .with_context(|| format!("repacking DFlash-2 tensor {name} ({dtype:?} -> {rep_dtype:?})"))?;
        Ok((dst, rep_dtype))
    } else {
        let buf = DeviceBuf::from_slice(bytes)
            .with_context(|| format!("uploading tensor {name} ({} bytes)", bytes.len()))?;
        Ok((buf, dtype))
    }
}

/// Host-RAM snapshot of the drafter's injected-context SWA ring caches.
#[derive(Debug, Clone)]
pub struct DFlashKvSnapshot {
    /// Per-layer K bytes (ring slots `0..slots`).
    pub k_layers: Vec<Vec<u8>>,
    /// Per-layer V bytes (ring slots `0..slots`).
    pub v_layers: Vec<Vec<u8>>,
}

impl DFlashKvSnapshot {
    /// Total host bytes held by this snapshot (K + V across all layers).
    pub fn byte_size(&self) -> usize {
        self.k_layers
            .iter()
            .chain(self.v_layers.iter())
            .map(|v| v.len())
            .sum()
    }
}

/// Loaded DFlash-2 drafter (weights, SWA context caches, workspaces).
pub struct DFlash2Drafter {
    cfg: DFlash2Config,
    shared_tok_embd: *const c_void,
    shared_output_weight: *const c_void,
    shared_output_dtype: GgmlType,
    max_ctx: usize,

    fc_weight: DeviceBuf,
    fc_dtype: GgmlType,
    enc_output_norm: DeviceBuf,
    output_norm: DeviceBuf,
    selector_hidden: DeviceBuf,
    selector_prev: DeviceBuf,
    selector_next: DeviceBuf,
    layers: Vec<DFlashLayerWeights>,

    /// Per-layer injected-context SWA ring caches
    /// `[ctx_capacity, n_head_kv, head_dim]` FP16.
    k_ctx: Vec<DeviceBuf>,
    v_ctx: Vec<DeviceBuf>,
    ctx_capacity: usize,

    stream: CudaStream,
    cublas: CublasHandle,
    scratch: DeviceBuf,

    // Encoder / injection workspace.
    inject_cap: usize,
    features_f16: DeviceBuf,
    fc_out_f16: DeviceBuf,
    inp_g_f16: DeviceBuf,
    inj_k_f16: DeviceBuf,
    inj_v_f16: DeviceBuf,
    inject_positions: DeviceBuf,

    // Draft block workspace.
    d_tokens: DeviceBuf,
    d_positions: DeviceBuf,
    d_p_min: DeviceBuf,
    x: DeviceBuf,
    x_out: DeviceBuf,
    normed: DeviceBuf,
    conv_tmp: DeviceBuf,
    x_mid: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    attn_out: DeviceBuf,
    proj: DeviceBuf,
    conv_dynamic: DeviceBuf,
    ffn_gate: DeviceBuf,
    ffn_up: DeviceBuf,
    ffn_act: DeviceBuf,
    logits: DeviceBuf,
    lattice_workspace: DeviceBuf,
    lattice_out_tokens: DeviceBuf,
    lattice_out_candidates: DeviceBuf,
    lattice_out_scores: DeviceBuf,

    // Per-n_block CUDA Graphs (indexed by n_block; 0/1 unused).
    draft_graphs: Vec<CudaGraph>,
    use_cuda_graph: bool,

    // Persistent zero-alloc host staging buffers (kept alive across async
    // H2D copies until the single end-of-step stream sync).
    stage_tokens: Vec<i32>,
    stage_positions: Vec<i32>,
    stage_p_min: [f32; 1],
    stage_out: Vec<i32>,
    stage_cand_ids: Vec<i32>,
    stage_scores: Vec<f32>,
    inject_pos_host: Vec<i32>,
}

// The drafter borrows the target model's token embedding and output weight
// device buffers. Those buffers live in the same `MuseGlimmerModel` (and the
// target model is never used concurrently), so moving the drafter between
// threads is sound as long as the owning target buffers outlive it.
unsafe impl Send for DFlash2Drafter {}

impl DFlash2Drafter {
    /// Load the DFlash-2 drafter weights from `draft_gguf` and borrow the
    /// target model's shared Q8_0 token embedding and LM-head output weights.
    ///
    /// `shared_tok_embd`: target `token_embd.weight` Q8_0 device buffer.
    /// `shared_output_weight`: target `output.weight` device buffer.
    /// `shared_output_dtype`: GGML type of `shared_output_weight` (Q8_0 in Muse
    ///   Glimmer 1.5 30B; Q4_K/Q6_K/Q8_0 supported by the shared quant linear).
    /// `max_ctx`: target model's maximum context length (bounds draft positions).
    pub fn load(
        draft_gguf: &GgufFile,
        shared_tok_embd: &DeviceBuf,
        shared_output_weight: &DeviceBuf,
        shared_output_dtype: GgmlType,
        max_ctx: usize,
    ) -> Result<Self> {
        let cfg = DFlash2Config::from_gguf(draft_gguf)?;
        ensure!(max_ctx > 0, "max_ctx must be > 0");
        ensure!(
            QUANT_LINEAR_DTYPES.contains(&shared_output_dtype),
            "shared output weight dtype {shared_output_dtype:?} is not supported (expected Q4_K/Q6_K/Q8_0)"
        );

        // Validate that the shared target buffers are large enough.
        let vocab_elems = cfg
            .n_vocab
            .checked_mul(cfg.n_embd)
            .ok_or_else(|| anyhow::anyhow!("vocab * n_embd overflow"))?;
        ensure!(
            cfg.n_embd % 32 == 0,
            "n_embd ({}) must be divisible by 32 for Q8_0 token embeddings",
            cfg.n_embd
        );
        let tok_embd_bytes = (cfg.n_vocab) * (cfg.n_embd / 32) * 34;
        ensure!(
            shared_tok_embd.bytes() >= tok_embd_bytes,
            "shared token embedding buffer too small: {} bytes < expected {}",
            shared_tok_embd.bytes(),
            tok_embd_bytes
        );
        let out_block = shared_output_dtype.block_size();
        ensure!(
            vocab_elems % out_block == 0,
            "vocab elements not divisible by output weight block size"
        );
        let out_bytes = shared_output_dtype.tensor_bytes(vocab_elems);
        ensure!(
            shared_output_weight.bytes() >= out_bytes,
            "shared output weight buffer too small: {} bytes < expected {}",
            shared_output_weight.bytes(),
            out_bytes
        );

        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let attn_dim = cfg.attn_dim();
        let kv_dim = cfg.kv_dim();
        let fc_in = cfg.fc_in_dim();
        let conv_proj_dim = cfg.conv_proj_dim();
        let rank = cfg.selector_rank;

        let stream = CudaStream::new().context("creating DFlash-2 CUDA stream")?;
        let cublas = CublasHandle::new().context("creating DFlash-2 cuBLAS handle")?;
        cublas
            .set_stream(&stream)
            .context("binding cuBLAS handle to DFlash-2 stream")?;
        let mut staging: Option<DeviceBuf> = None;

        // Global encoder / selector weights.
        let (fc_weight, fc_dtype) = load_quant_tensor(
            draft_gguf,
            "fc.weight",
            n_embd,
            fc_in,
            &mut staging,
            &stream,
        )?;
        let enc_output_norm =
            load_f32_tensor(draft_gguf, "enc.output_norm.weight", n_embd)?;
        let output_norm = load_f32_tensor(draft_gguf, "output_norm.weight", n_embd)?;
        let selector_hidden =
            load_bf16_tensor(draft_gguf, "selector_hidden.weight", rank * n_embd)?;
        let selector_prev = load_bf16_tensor(
            draft_gguf,
            "selector_predecessor.weight",
            rank * cfg.n_vocab,
        )?;
        let selector_next =
            load_bf16_tensor(draft_gguf, "selector_successor.weight", rank * cfg.n_vocab)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = format!("blk.{il}");
            let attn_norm =
                load_f32_tensor(draft_gguf, &format!("{p}.attn_norm.weight"), n_embd)?;
            let (attn_q, attn_q_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.attn_q.weight"),
                attn_dim,
                n_embd,
                &mut staging,
                &stream,
            )?;
            let (attn_k, attn_k_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.attn_k.weight"),
                kv_dim,
                n_embd,
                &mut staging,
                &stream,
            )?;
            let (attn_v, attn_v_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.attn_v.weight"),
                kv_dim,
                n_embd,
                &mut staging,
                &stream,
            )?;
            let attn_q_norm =
                load_f32_tensor(draft_gguf, &format!("{p}.attn_q_norm.weight"), head_dim)?;
            let attn_k_norm =
                load_f32_tensor(draft_gguf, &format!("{p}.attn_k_norm.weight"), head_dim)?;
            let (attn_output, attn_output_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.attn_output.weight"),
                n_embd,
                attn_dim,
                &mut staging,
                &stream,
            )?;
            let attn_conv_base = load_f32_tensor(
                draft_gguf,
                &format!("{p}.attn_conv_base"),
                n_embd * cfg.conv_kernel_size * 2,
            )?;
            let attn_conv_proj = load_bf16_tensor(
                draft_gguf,
                &format!("{p}.attn_conv_proj.weight"),
                conv_proj_dim * n_embd,
            )?;
            let ffn_norm =
                load_f32_tensor(draft_gguf, &format!("{p}.ffn_norm.weight"), n_embd)?;
            let (ffn_gate, ffn_gate_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.ffn_gate.weight"),
                n_ff,
                n_embd,
                &mut staging,
                &stream,
            )?;
            let (ffn_up, ffn_up_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.ffn_up.weight"),
                n_ff,
                n_embd,
                &mut staging,
                &stream,
            )?;
            let (ffn_down, ffn_down_dtype) = load_quant_tensor(
                draft_gguf,
                &format!("{p}.ffn_down.weight"),
                n_embd,
                n_ff,
                &mut staging,
                &stream,
            )?;
            let ffn_conv_base = load_f32_tensor(
                draft_gguf,
                &format!("{p}.ffn_conv_base"),
                n_embd * cfg.conv_kernel_size * 2,
            )?;
            let ffn_conv_proj = load_bf16_tensor(
                draft_gguf,
                &format!("{p}.ffn_conv_proj.weight"),
                conv_proj_dim * n_embd,
            )?;
            layers.push(DFlashLayerWeights {
                attn_norm,
                attn_q,
                attn_q_dtype,
                attn_k,
                attn_k_dtype,
                attn_v,
                attn_v_dtype,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                attn_output_dtype,
                attn_conv_base,
                attn_conv_proj,
                ffn_norm,
                ffn_gate,
                ffn_gate_dtype,
                ffn_up,
                ffn_up_dtype,
                ffn_down,
                ffn_down_dtype,
                ffn_conv_base,
                ffn_conv_proj,
            });
        }

        // Finish all pending repacks and release the temporary staging buffer
        // before allocating the long-lived drafter workspaces.
        stream
            .sync()
            .context("syncing DFlash-2 weight-repack stream")?;
        drop(staging);
        let scratch = DeviceBuf::alloc(SCRATCH_BYTES)
            .with_context(|| format!("allocating DFlash-2 scratch ({SCRATCH_BYTES} bytes)"))?;

        // Per-layer SWA context ring buffers (FP16, layout
        // [ctx_capacity, n_head_kv, head_dim]). Extra 256-slot headroom lets
        // small prefix rollbacks retain valid drafter context without
        // invalidating the ring.
        let ctx_capacity = if max_ctx > cfg.swa_window {
            cfg.swa_window.saturating_add(256).min(max_ctx)
        } else {
            cfg.swa_window.min(max_ctx).max(1)
        };
        let ctx_elems = ctx_capacity
            .checked_mul(n_head_kv)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 context cache size overflow"))?;
        let ctx_bytes = ctx_elems
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 context cache byte size overflow"))?;
        let mut k_ctx = Vec::with_capacity(cfg.n_layer);
        let mut v_ctx = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let kb = DeviceBuf::alloc(ctx_bytes)
                .with_context(|| format!("allocating DFlash-2 layer {il} K context cache"))?;
            let vb = DeviceBuf::alloc(ctx_bytes)
                .with_context(|| format!("allocating DFlash-2 layer {il} V context cache"))?;
            let mut kb = kb;
            let mut vb = vb;
            kb.zero_on(stream.raw())?;
            vb.zero_on(stream.raw())?;
            k_ctx.push(kb);
            v_ctx.push(vb);
        }

        // Encoder / injection workspaces.
        let inject_cap = DEFAULT_INJECT_CAP;
        let feature_rows = inject_cap.max(9);
        let mut features_f16 = alloc_u16(
            feature_rows * fc_in,
            "DFlash-2 concatenated target features",
        )?;
        features_f16.zero_on(stream.raw())?;
        let mut fc_out_f16 = alloc_u16(feature_rows * n_embd, "DFlash-2 fc output")?;
        fc_out_f16.zero_on(stream.raw())?;
        let inp_g_f16 = alloc_u16(inject_cap * n_embd, "DFlash-2 injected encoder hidden")?;
        let inj_k_f16 = alloc_u16(inject_cap * kv_dim, "DFlash-2 injection K")?;
        let inj_v_f16 = alloc_u16(inject_cap * kv_dim, "DFlash-2 injection V")?;
        let inject_positions = alloc_i32(inject_cap, "DFlash-2 injection positions")?;

        // Draft block workspaces sized for one full block (block_size tokens).
        let bt = cfg.block_size;
        let d_tokens = alloc_i32(bt, "DFlash-2 draft token ids")?;
        let d_positions = alloc_i32(bt, "DFlash-2 draft positions")?;
        let d_p_min = alloc_f32(1, "DFlash-2 draft p_min")?;
        let x = alloc_u16(bt * n_embd, "DFlash-2 x")?;
        let x_out = alloc_u16(bt * n_embd, "DFlash-2 x_out")?;
        let normed = alloc_u16(bt * n_embd, "DFlash-2 normed")?;
        let conv_tmp = alloc_u16(bt * n_embd, "DFlash-2 conv_tmp")?;
        let x_mid = alloc_u16(bt * n_embd, "DFlash-2 x_mid")?;
        let q = alloc_u16(bt * attn_dim, "DFlash-2 q")?;
        let k = alloc_u16(bt * kv_dim, "DFlash-2 k")?;
        let v = alloc_u16(bt * kv_dim, "DFlash-2 v")?;
        let attn_out = alloc_u16(bt * attn_dim, "DFlash-2 attn_out")?;
        let proj = alloc_u16(bt * n_embd, "DFlash-2 proj")?;
        let conv_dynamic = alloc_u16(bt * conv_proj_dim, "DFlash-2 conv dynamic")?;
        let ffn_gate = alloc_u16(bt * n_ff, "DFlash-2 ffn gate")?;
        let ffn_up = alloc_u16(bt * n_ff, "DFlash-2 ffn up")?;
        let ffn_act = alloc_u16(bt * n_ff, "DFlash-2 ffn act")?;
        let logits = alloc_f32(bt * cfg.n_vocab, "DFlash-2 logits")?;
        let ws_bytes = lattice_workspace_bytes(bt, rank, cfg.selector_top_k);
        let lattice_workspace = DeviceBuf::alloc(ws_bytes)
            .with_context(|| format!("allocating DFlash-2 lattice workspace ({ws_bytes} bytes)"))?;
        let lattice_out_tokens =
            alloc_i32(bt.saturating_sub(1), "DFlash-2 lattice out tokens")?;
        let max_m_draft = bt.saturating_sub(1).max(1);
        let cand_elems = max_m_draft
            .checked_mul(cfg.selector_top_k)
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 lattice candidate count overflow"))?;
        let score_elems = cand_elems
            .checked_mul(cfg.selector_top_k)
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 lattice score count overflow"))?;
        let lattice_out_candidates =
            alloc_i32(cand_elems, "DFlash-2 lattice out candidates")?;
        let lattice_out_scores = alloc_f32(score_elems, "DFlash-2 lattice out scores")?;

        Ok(Self {
            cfg,
            shared_tok_embd: shared_tok_embd.as_ptr() as *const c_void,
            shared_output_weight: shared_output_weight.as_ptr() as *const c_void,
            shared_output_dtype,
            max_ctx,
            fc_weight,
            fc_dtype,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_prev,
            selector_next,
            layers,
            k_ctx,
            v_ctx,
            ctx_capacity,
            stream,
            cublas,
            scratch,
            inject_cap,
            features_f16,
            fc_out_f16,
            inp_g_f16,
            inj_k_f16,
            inj_v_f16,
            inject_positions,
            d_tokens,
            d_positions,
            d_p_min,
            x,
            x_out,
            normed,
            conv_tmp,
            x_mid,
            q,
            k,
            v,
            attn_out,
            proj,
            conv_dynamic,
            ffn_gate,
            ffn_up,
            ffn_act,
            logits,
            lattice_workspace,
            lattice_out_tokens,
            lattice_out_candidates,
            lattice_out_scores,
            draft_graphs: (0..=bt).map(|_| CudaGraph::new()).collect(),
            use_cuda_graph: true,
            stage_tokens: vec![0i32; bt],
            stage_positions: vec![0i32; bt],
            stage_p_min: [0.0f32; 1],
            stage_out: vec![0i32; bt],
            stage_cand_ids: vec![0i32; cand_elems],
            stage_scores: vec![0.0f32; score_elems],
            inject_pos_host: vec![0i32; inject_cap],
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// Enable/disable CUDA Graph capture for `draft_tokens*` (default enabled).
    pub fn set_use_cuda_graph(&mut self, enabled: bool) {
        self.use_cuda_graph = enabled;
    }

    /// Whether CUDA Graph capture for draft steps is currently enabled.
    pub fn use_cuda_graph(&self) -> bool {
        self.use_cuda_graph
    }

    /// Injected-context SWA ring capacity (slots).
    pub fn ctx_capacity(&self) -> usize {
        self.ctx_capacity
    }

    /// Bytes per token position for one of K or V in a drafter layer (FP16).
    pub fn row_bytes(&self) -> usize {
        self.cfg
            .n_head_kv
            .saturating_mul(self.cfg.head_dim)
            .saturating_mul(2)
    }

    /// Wait for all queued drafter-stream work.
    pub fn sync_stream(&self) -> Result<()> {
        self.stream.sync().context("syncing DFlash-2 stream")
    }

    /// Snapshot the active prefix of the injected-context SWA ring caches to
    /// host RAM (at most `min(active_pos, ctx_capacity)` slots per layer).
    pub fn snapshot_kv(&self, active_pos: usize) -> Result<DFlashKvSnapshot> {
        self.stream.sync().context("syncing DFlash-2 stream")?;
        let slots = active_pos.min(self.ctx_capacity);
        let bytes = slots
            .checked_mul(self.row_bytes())
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 snapshot size overflow"))?;
        let mut k_layers = Vec::with_capacity(self.k_ctx.len());
        let mut v_layers = Vec::with_capacity(self.v_ctx.len());
        for il in 0..self.k_ctx.len() {
            let mut k_host = vec![0u8; bytes];
            let mut v_host = vec![0u8; bytes];
            if bytes > 0 {
                self.k_ctx[il].copy_to_host_on(&mut k_host, self.stream.raw())?;
                self.v_ctx[il].copy_to_host_on(&mut v_host, self.stream.raw())?;
            }
            k_layers.push(k_host);
            v_layers.push(v_host);
        }
        self.stream.sync().context("syncing DFlash-2 stream")?;
        Ok(DFlashKvSnapshot {
            k_layers,
            v_layers,
        })
    }

    /// Restore host-RAM drafter K/V snapshots back to the device ring caches.
    pub fn restore_kv(&mut self, snap: &DFlashKvSnapshot) -> Result<()> {
        ensure!(
            snap.k_layers.len() == self.k_ctx.len() && snap.v_layers.len() == self.v_ctx.len(),
            "DFlash-2 snapshot layer count mismatch: expected {}, got K={} V={}",
            self.k_ctx.len(),
            snap.k_layers.len(),
            snap.v_layers.len()
        );
        let max_bytes = self.ctx_capacity.saturating_mul(self.row_bytes());
        for il in 0..self.k_ctx.len() {
            let k_bytes = &snap.k_layers[il];
            let v_bytes = &snap.v_layers[il];
            ensure!(
                k_bytes.len() == v_bytes.len() && k_bytes.len() <= max_bytes,
                "layer {il}: invalid DFlash-2 snapshot sizes K={} V={} (max {max_bytes})",
                k_bytes.len(),
                v_bytes.len()
            );
            if !k_bytes.is_empty() {
                self.k_ctx[il].copy_from_host_at_on(0, k_bytes, self.stream.raw())?;
                self.v_ctx[il].copy_from_host_at_on(0, v_bytes, self.stream.raw())?;
            }
        }
        self.stream.sync().context("syncing DFlash-2 stream")?;
        Ok(())
    }

    /// Zero the injected-context KV ring caches (call at the start of a new
    /// sequence / when resetting the target model).
    pub fn reset(&mut self) -> Result<()> {
        for buf in self.k_ctx.iter_mut().chain(self.v_ctx.iter_mut()) {
            buf.zero_on(self.stream.raw())?;
        }
        Ok(())
    }

    fn ensure_inject_capacity(&mut self, n_tokens: usize) -> Result<()> {
        if n_tokens <= self.inject_cap {
            return Ok(());
        }
        let new_cap = n_tokens
            .next_power_of_two()
            .max(DEFAULT_INJECT_CAP)
            .max(n_tokens);
        self.stream.sync()?;
        let n_embd = self.cfg.n_embd;
        let kv_dim = self.cfg.kv_dim();
        let fc_in = self.cfg.fc_in_dim();
        let feature_rows = new_cap.max(9);
        let mut features = alloc_u16(feature_rows * fc_in, "DFlash-2 concatenated target features")?;
        features.zero_on(self.stream.raw())?;
        let mut fc_out = alloc_u16(feature_rows * n_embd, "DFlash-2 fc output")?;
        fc_out.zero_on(self.stream.raw())?;
        let inp_g = alloc_u16(new_cap * n_embd, "DFlash-2 injected encoder hidden")?;
        let inj_k = alloc_u16(new_cap * kv_dim, "DFlash-2 injection K")?;
        let inj_v = alloc_u16(new_cap * kv_dim, "DFlash-2 injection V")?;
        let positions = alloc_i32(new_cap, "DFlash-2 injection positions")?;
        self.features_f16 = features;
        self.fc_out_f16 = fc_out;
        self.inp_g_f16 = inp_g;
        self.inj_k_f16 = inj_k;
        self.inj_v_f16 = inj_v;
        self.inject_positions = positions;
        self.inject_pos_host.resize(new_cap, 0);
        self.inject_cap = new_cap;
        Ok(())
    }

    /// Run the DFlash-2 encoder over target-layer features and inject the
    /// resulting per-layer K/V into the drafter's SWA context caches.
    ///
    /// `target_layer_inputs[k]` is FP16 `[n_tokens, n_embd]` contiguous,
    /// matching `cfg.target_layers` order. `positions[t]` is the absolute
    /// target sequence position of token `t`.
    pub fn inject_target_features(
        &mut self,
        target_layer_inputs: &[&DeviceBuf; 5],
        positions: &[i32],
    ) -> Result<()> {
        let n_tokens = positions.len();
        if n_tokens == 0 {
            return Ok(());
        }
        let cfg = self.cfg.clone();
        ensure!(
            cfg.target_layers.len() == 5,
            "DFlash-2 module expects 5 target layer inputs"
        );
        let n_embd = cfg.n_embd;
        let kv_dim = cfg.kv_dim();
        let fc_in = cfg.fc_in_dim();
        let ctx_capacity = self.ctx_capacity;
        let row_bytes = n_tokens
            .checked_mul(n_embd)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("feature size overflow"))?;
        for (k, buf) in target_layer_inputs.iter().enumerate() {
            ensure!(
                buf.bytes() >= row_bytes,
                "target_layer_inputs[{k}] too small: {} bytes < {row_bytes} bytes for {n_tokens} tokens",
                buf.bytes()
            );
        }
        let mut slots = HashSet::with_capacity(positions.len());
        for (i, &p) in positions.iter().enumerate() {
            ensure!(p >= 0, "positions[{i}] is negative ({p})");
            ensure!(
                (p as usize) < self.max_ctx,
                "positions[{i}]={p} exceeds target max_ctx {}",
                self.max_ctx
            );
            // The context cache is a ring of `ctx_capacity` slots; a single
            // injection batch must not contain two tokens targeting the same
            // slot (caller should inject in position-ordered chunks).
            ensure!(
                slots.insert((p as usize) % ctx_capacity),
                "inject_target_features: positions collide in SWA ring slot (position {p}); \
                 inject batches must span fewer than ctx_capacity ({ctx_capacity}) positions"
            );
        }
        self.ensure_inject_capacity(n_tokens)?;

        self.inject_pos_host[..n_tokens].copy_from_slice(positions);
        copy_i32_to_device(
            &mut self.inject_positions,
            &self.inject_pos_host[..n_tokens],
            &self.stream,
        )
        .context("uploading injection positions")?;
        // No intermediate sync: inject_pos_host is persistent and stays alive
        // on self.stream until the next draft step's end-of-step sync.

        // 1. Pack 5 target feature buffers -> [n_tokens, 5*n_embd] FP16.
        let rc = unsafe {
            raw::baku2_dflash2_concat_features_f16(
                target_layer_inputs[0].as_ptr() as *const u16,
                target_layer_inputs[1].as_ptr() as *const u16,
                target_layer_inputs[2].as_ptr() as *const u16,
                target_layer_inputs[3].as_ptr() as *const u16,
                target_layer_inputs[4].as_ptr() as *const u16,
                self.features_f16.as_mut_ptr() as *mut u16,
                as_i32(n_tokens, "n_tokens")?,
                as_i32(n_embd, "n_embd")?,
                self.stream.raw(),
            )
        };
        check_cuda(rc, "baku2_dflash2_concat_features_f16")?;

        // 2. fc projection (Q4_K). Track 1's GEMV path now supports k_in up to
        // 65536 (fc_in = 5 * 6656 = 33280), so use the true batch size directly.
        cuda_ffi::linear_quant_f16(
            &self.cublas,
            &self.fc_weight,
            self.fc_dtype,
            &self.features_f16,
            &mut self.fc_out_f16,
            &mut self.scratch,
            n_tokens,
            n_embd,
            fc_in,
            &self.stream,
        )
        .context("DFlash-2 fc projection")?;

        // 3. enc.output_norm.
        rms_norm_f16(
            &self.fc_out_f16,
            Some(&self.enc_output_norm),
            &mut self.inp_g_f16,
            n_tokens,
            n_embd,
            cfg.rms_norm_eps,
            &self.stream,
        )
        .context("DFlash-2 enc.output_norm")?;

        // 4. Per-layer K/V projection + K norm + RoPE + ring cache write.
        for il in 0..cfg.n_layer {
            let layer = &self.layers[il];
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.attn_k,
                layer.attn_k_dtype,
                &self.inp_g_f16,
                &mut self.inj_k_f16,
                &mut self.scratch,
                n_tokens,
                kv_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 injection layer {il} attn_k"))?;
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.attn_v,
                layer.attn_v_dtype,
                &self.inp_g_f16,
                &mut self.inj_v_f16,
                &mut self.scratch,
                n_tokens,
                kv_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 injection layer {il} attn_v"))?;

            let rc = unsafe {
                raw::baku2_dflash_inject_kv_f16(
                    self.inj_k_f16.as_ptr() as *const u16,
                    self.inj_v_f16.as_ptr() as *const u16,
                    layer.attn_k_norm.as_ptr() as *const f32,
                    self.inject_positions.as_ptr() as *const i32,
                    self.k_ctx[il].as_mut_ptr() as *mut u16,
                    self.v_ctx[il].as_mut_ptr() as *mut u16,
                    as_i32(n_tokens, "n_tokens")?,
                    as_i32(cfg.n_head_kv, "n_head_kv")?,
                    as_i32(cfg.head_dim, "head_dim")?,
                    as_i32(ctx_capacity, "ctx_capacity")?,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_inject_kv_f16")?;
        }
        Ok(())
    }

    /// Run a single-pass non-causal block decode of
    /// `[anchor, MASK, ..., MASK]` at positions `pos0..pos0+n_draft`, then run
    /// the DFlash-2 selector lattice greedy walk with no confidence truncation
    /// (`p_min = 0.0`).
    pub fn draft_tokens(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        n_draft: usize,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_with_pmin(anchor_token, pos0, n_draft, 0.0)
    }

    /// Upload block inputs, run (or capture) the shared draft graph, and
    /// return `(cfg, m_draft, n_block)`. Returns `m_draft = 0` for empty
    /// requests without touching the stream.
    fn run_draft_block(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        n_draft: usize,
        gpu_p_min: f32,
    ) -> Result<(DFlash2Config, usize, usize)> {
        let cfg = self.cfg.clone();
        let max_draft_block = cfg.max_draft_tokens();
        let mut n_draft_eff = n_draft.min(max_draft_block);
        if pos0 >= self.max_ctx || n_draft_eff == 0 {
            return Ok((cfg, 0, 0));
        }
        let room = self.max_ctx - pos0 - 1;
        n_draft_eff = n_draft_eff.min(room);
        if n_draft_eff == 0 {
            return Ok((cfg, 0, 0));
        }
        let n_block = n_draft_eff + 1;
        let m_draft = n_draft_eff;
        ensure!(
            (anchor_token as usize) < cfg.n_vocab,
            "anchor token {anchor_token} out of range for vocab {}",
            cfg.n_vocab
        );
        ensure!(
            n_block < self.draft_graphs.len(),
            "n_block {n_block} exceeds draft graph cache ({})",
            self.draft_graphs.len()
        );
        let pos0_i = as_i32(pos0, "pos0")?;

        // Persistent zero-alloc host staging buffers. They remain alive until
        // the end-of-step stream sync, so no intermediate sync is needed.
        self.stage_tokens[0] = anchor_token as i32;
        self.stage_positions[0] = pos0_i;
        for i in 1..n_block {
            self.stage_tokens[i] = cfg.mask_token_id as i32;
            self.stage_positions[i] = pos0_i + i as i32;
        }
        self.stage_p_min[0] = gpu_p_min;
        let stream_raw = self.stream.raw();
        self.d_tokens.copy_from_host_on(
            bytemuck::cast_slice(&self.stage_tokens[..n_block]),
            stream_raw,
        )?;
        self.d_positions.copy_from_host_on(
            bytemuck::cast_slice(&self.stage_positions[..n_block]),
            stream_raw,
        )?;
        self.d_p_min
            .copy_from_host_on(bytemuck::cast_slice(&self.stage_p_min), stream_raw)?;

        if self.use_cuda_graph {
            let gidx = n_block;
            if !self.draft_graphs[gidx].is_captured() {
                // Drain the H2D copies before starting capture, then capture
                // the entire kernel sequence once per n_block. Inputs (pos0,
                // anchor_token, p_min) are read from device buffers at launch.
                self.stream.sync()?;
                self.draft_graphs[gidx].begin_capture(&self.stream)?;
                let capture_res = self.launch_draft_compute(&cfg, n_block, m_draft);
                if let Err(err) = capture_res {
                    let _ = self.draft_graphs[gidx].end_capture(&self.stream);
                    return Err(err);
                }
                self.draft_graphs[gidx].end_capture(&self.stream)?;
            }
            self.draft_graphs[gidx].launch(&self.stream)?;
        } else {
            self.launch_draft_compute(&cfg, n_block, m_draft)?;
        }
        Ok((cfg, m_draft, n_block))
    }

    /// Draft up to `n_draft` tokens with optional `p_min` confidence
    /// truncation. Returns 0..=n_draft_eff tokens (empty if the first token's
    /// softmax confidence is below `p_min`).
    pub fn draft_tokens_with_pmin(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
    ) -> Result<Vec<u32>> {
        let (cfg, m_draft, _n_block) =
            self.run_draft_block(anchor_token, pos0, n_draft, p_min)?;
        if m_draft == 0 {
            return Ok(Vec::new());
        }

        // Single end-of-step D2H + sync: read m_draft output token ids.
        let out_count = m_draft;
        let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut self.stage_out[..out_count]);
        self.lattice_out_tokens
            .copy_to_host_on(out_bytes, self.stream.raw())?;
        self.stream.sync()?;

        let mut out = Vec::new();
        for &v in &self.stage_out[..out_count] {
            if v < 0 {
                break;  // p_min early-stop sentinel
            }
            ensure!(
                (v as usize) < cfg.n_vocab,
                "DFlash-2 lattice produced out-of-range token id {v}"
            );
            out.push(v as u32);
        }
        Ok(out)
    }

    /// Probabilistic DFlash-2 lattice drafting.
    ///
    /// Runs the same captured draft graph as [`Self::draft_tokens_with_pmin`]
    /// (with the GPU greedy walk disabled), copies back only the selector
    /// lattice candidates/scores for `m_draft <= block_size - 1` rows, and
    /// performs temperature-scaled probabilistic lattice sampling on the CPU.
    /// Returns `(drafts, draft_q)` where each `draft_q[r]` is the normalized
    /// proposal distribution over `(token_id, probability)` at position `r`.
    pub fn draft_tokens_probabilistic(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        n_draft: usize,
        p_min: f32,
        temperature: f32,
        rng: &mut impl Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)> {
        ensure!(
            temperature > 0.0 && temperature.is_finite(),
            "DFlash-2 probabilistic drafting requires finite temperature > 0, got {temperature}"
        );
        let (cfg, m_draft, _n_block) =
            self.run_draft_block(anchor_token, pos0, n_draft, 0.0)?;
        if m_draft == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let top_k = cfg.selector_top_k;
        let n_cand = m_draft
            .checked_mul(top_k)
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 candidate count overflow"))?;
        let n_scores = n_cand
            .checked_mul(top_k)
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 score count overflow"))?;
        ensure!(
            n_cand <= self.stage_cand_ids.len() && n_scores <= self.stage_scores.len(),
            "DFlash-2 lattice staging too small: need cand={n_cand} scores={n_scores}"
        );

        // Copy only cand_ids [m_draft, top_k] and scores [m_draft, top_k, top_k].
        let stream_raw = self.stream.raw();
        {
            let cand_bytes: &mut [u8] =
                bytemuck::cast_slice_mut(&mut self.stage_cand_ids[..n_cand]);
            self.lattice_out_candidates
                .copy_to_host_on(cand_bytes, stream_raw)?;
            let score_bytes: &mut [u8] =
                bytemuck::cast_slice_mut(&mut self.stage_scores[..n_scores]);
            self.lattice_out_scores
                .copy_to_host_on(score_bytes, stream_raw)?;
        }
        self.stream.sync()?;

        let inv_temp = 1.0f64 / temperature as f64;
        let p_min_f = p_min as f64;
        let mut pred = 0usize;
        let mut drafts = Vec::with_capacity(m_draft);
        let mut draft_q = Vec::with_capacity(m_draft);
        let mut probs = vec![0.0f64; top_k];
        let mut order: Vec<usize> = (0..top_k).collect();

        for r in 0..m_draft {
            let row_cands = &self.stage_cand_ids[r * top_k..(r + 1) * top_k];
            let score_base = (r * top_k + pred) * top_k;
            let row_scores = &self.stage_scores[score_base..score_base + top_k];

            let mut best_k = 0usize;
            let mut best_v = row_scores[0];
            for k in 1..top_k {
                let v = row_scores[k];
                if v > best_v {
                    best_v = v;
                    best_k = k;
                }
            }
            let mut sum = 0.0f64;
            for k in 0..top_k {
                let diff = (row_scores[k] as f64 - best_v as f64) * inv_temp;
                let p = if diff.is_finite() { diff.exp() } else { 0.0 };
                probs[k] = p;
                sum += p;
            }
            if !(sum > 0.0) || !sum.is_finite() {
                probs.fill(0.0);
                probs[best_k] = 1.0;
                sum = 1.0;
            }
            if p_min > 0.0 && (1.0 / sum) < p_min_f {
                break;
            }
            for p in probs.iter_mut() {
                *p /= sum;
            }

            // Deterministic ordering by candidate token id for seed stability.
            for (idx, slot) in order.iter_mut().enumerate() {
                *slot = idx;
            }
            order.sort_by_key(|&k| row_cands[k]);
            let u = rng.gen::<f64>();
            let mut acc = 0.0f64;
            let mut chosen = *order.last().unwrap();
            for &k in &order {
                acc += probs[k];
                if u < acc {
                    chosen = k;
                    break;
                }
            }
            pred = chosen;
            let chosen_id = row_cands[pred];
            ensure!(
                chosen_id >= 0 && (chosen_id as usize) < cfg.n_vocab,
                "DFlash-2 lattice produced out-of-range token id {chosen_id}"
            );
            drafts.push(chosen_id as u32);
            let mut q_row = Vec::with_capacity(top_k);
            for k in 0..top_k {
                let cid = row_cands[k];
                ensure!(
                    cid >= 0 && (cid as usize) < cfg.n_vocab,
                    "DFlash-2 lattice produced out-of-range candidate id {cid}"
                );
                q_row.push((cid as u32, probs[k] as f32));
            }
            draft_q.push(q_row);
        }
        Ok((drafts, draft_q))
    }

    /// Launch the full draft kernel sequence for one block size. Restores the
    /// x/x_out swap parity after even an odd layer count so every launch and
    /// captured graph uses identical device pointers.
    fn launch_draft_compute(
        &mut self,
        cfg: &DFlash2Config,
        n_block: usize,
        m_draft: usize,
    ) -> Result<()> {
        let result = self.draft_compute_inner(cfg, n_block, m_draft);
        if cfg.n_layer % 2 == 1 {
            std::mem::swap(&mut self.x, &mut self.x_out);
        }
        result
    }

    fn draft_compute_inner(
        &mut self,
        cfg: &DFlash2Config,
        n_block: usize,
        m_draft: usize,
    ) -> Result<()> {
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let attn_dim = cfg.attn_dim();
        let kv_dim = cfg.kv_dim();
        let conv_proj_dim = cfg.conv_proj_dim();
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        let rope_theta = cfg.rope_theta;
        let swa_window = cfg.swa_window;
        let ctx_capacity = self.ctx_capacity;
        let kernel = cfg.conv_kernel_size;
        let group = cfg.conv_group_size;

        // Embedding lookup using the target model's shared Q8_0 token_embd.
        let rc = unsafe {
            raw::baku2_embed_lookup_q8_0(
                self.shared_tok_embd,
                self.d_tokens.as_ptr() as *const i32,
                self.x.as_mut_ptr() as *mut u16,
                as_i32(n_block, "n_block")?,
                as_i32(n_embd, "n_embd")?,
                self.stream.raw(),
            )
        };
        check_cuda(rc, "baku2_embed_lookup_q8_0 (shared target token_embd)")?;

        // 5 drafter layers.
        for il in 0..cfg.n_layer {
            let layer = &self.layers[il];

            // Pre-attention norm.
            rms_norm_f16(
                &self.x,
                Some(&layer.attn_norm),
                &mut self.normed,
                n_block,
                n_embd,
                eps,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} attn_norm"))?;

            // Attention dynamic conv (input side 0).
            if cfg.has_conv() {
                let rc = unsafe {
                    raw::baku2_bf16_linear_f16(
                        layer.attn_conv_proj.as_ptr() as *const u16,
                        self.normed.as_ptr() as *const u16,
                        self.conv_dynamic.as_mut_ptr() as *mut u16,
                        as_i32(n_block, "n_block")?,
                        as_i32(conv_proj_dim, "conv_proj_dim")?,
                        as_i32(n_embd, "n_embd")?,
                        self.stream.raw(),
                    )
                };
                check_cuda(rc, "baku2_bf16_linear_f16 (attn_conv_proj)")?;
                let rc = unsafe {
                    raw::baku2_dflash_dynamic_conv_f16(
                        self.normed.as_ptr() as *const u16,
                        self.conv_dynamic.as_ptr() as *const u16,
                        layer.attn_conv_base.as_ptr() as *const f32,
                        self.conv_tmp.as_mut_ptr() as *mut u16,
                        as_i32(n_block, "n_block")?,
                        as_i32(n_embd, "n_embd")?,
                        as_i32(kernel, "conv_kernel_size")?,
                        as_i32(group, "conv_group_size")?,
                        0,
                        self.stream.raw(),
                    )
                };
                check_cuda(rc, "baku2_dflash_dynamic_conv_f16 (attn side 0)")?;
            } else {
                // No conv metadata: copy normed -> conv_tmp via residual add with zero? Fallback not used.
                bail!("DFlash-2 drafter requires conv metadata (dflash.conv_kernel_size/group_size)");
            }

            // Q/K/V projections.
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.attn_q,
                layer.attn_q_dtype,
                &self.conv_tmp,
                &mut self.q,
                &mut self.scratch,
                n_block,
                attn_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} attn_q"))?;
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.attn_k,
                layer.attn_k_dtype,
                &self.conv_tmp,
                &mut self.k,
                &mut self.scratch,
                n_block,
                kv_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} attn_k"))?;
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.attn_v,
                layer.attn_v_dtype,
                &self.conv_tmp,
                &mut self.v,
                &mut self.scratch,
                n_block,
                kv_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} attn_v"))?;

            // QK-norm + NEOX RoPE (all DFlash-2 layers use NEOX RoPE).
            let rc = unsafe {
                raw::baku2_dflash_qk_norm_rope_f16(
                    self.q.as_mut_ptr() as *mut u16,
                    self.k.as_mut_ptr() as *mut u16,
                    layer.attn_q_norm.as_ptr() as *const f32,
                    layer.attn_k_norm.as_ptr() as *const f32,
                    self.d_positions.as_ptr() as *const i32,
                    as_i32(n_block, "n_block")?,
                    as_i32(n_head, "n_head")?,
                    as_i32(n_head_kv, "n_head_kv")?,
                    as_i32(head_dim, "head_dim")?,
                    rope_theta,
                    eps,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_qk_norm_rope_f16")?;

            // Non-causal SWA GQA attention over injected context + block K/V.
            // pos0 is read from device memory (d_positions[0]) so this launch
            // is CUDA-Graph capture safe.
            let rc = unsafe {
                raw::baku2_dflash_noncausal_swa_attn_f16_v2(
                    self.q.as_ptr() as *const u16,
                    self.k.as_ptr() as *const u16,
                    self.v.as_ptr() as *const u16,
                    self.k_ctx[il].as_ptr() as *const u16,
                    self.v_ctx[il].as_ptr() as *const u16,
                    self.attn_out.as_mut_ptr() as *mut u16,
                    self.d_positions.as_ptr() as *const i32,
                    as_i32(n_block, "n_block")?,
                    as_i32(swa_window, "swa_window")?,
                    as_i32(ctx_capacity, "ctx_capacity")?,
                    as_i32(n_head, "n_head")?,
                    as_i32(n_head_kv, "n_head_kv")?,
                    as_i32(head_dim, "head_dim")?,
                    cfg.attn_scale(),
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_noncausal_swa_attn_f16_v2")?;

            // Attention output projection.
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.attn_output,
                layer.attn_output_dtype,
                &self.attn_out,
                &mut self.proj,
                &mut self.scratch,
                n_block,
                n_embd,
                attn_dim,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} attn_output"))?;

            // Attention dynamic conv (output side 1).
            let rc = unsafe {
                raw::baku2_dflash_dynamic_conv_f16(
                    self.proj.as_ptr() as *const u16,
                    self.conv_dynamic.as_ptr() as *const u16,
                    layer.attn_conv_base.as_ptr() as *const f32,
                    self.conv_tmp.as_mut_ptr() as *mut u16,
                    as_i32(n_block, "n_block")?,
                    as_i32(n_embd, "n_embd")?,
                    as_i32(kernel, "conv_kernel_size")?,
                    as_i32(group, "conv_group_size")?,
                    1,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_dynamic_conv_f16 (attn side 1)")?;

            // ffn_inp = x + attn_branch.
            let elem_count = n_block * n_embd;
            let rc = unsafe {
                raw::baku2_dflash_residual_add_f16(
                    self.x.as_ptr() as *const u16,
                    self.conv_tmp.as_ptr() as *const u16,
                    self.x_mid.as_mut_ptr() as *mut u16,
                    elem_count,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_residual_add_f16 (ffn_inp)")?;

            // FFN pre-norm.
            rms_norm_f16(
                &self.x_mid,
                Some(&layer.ffn_norm),
                &mut self.normed,
                n_block,
                n_embd,
                eps,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} ffn_norm"))?;

            // FFN dynamic conv (input side 0).
            let rc = unsafe {
                raw::baku2_bf16_linear_f16(
                    layer.ffn_conv_proj.as_ptr() as *const u16,
                    self.normed.as_ptr() as *const u16,
                    self.conv_dynamic.as_mut_ptr() as *mut u16,
                    as_i32(n_block, "n_block")?,
                    as_i32(conv_proj_dim, "conv_proj_dim")?,
                    as_i32(n_embd, "n_embd")?,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_bf16_linear_f16 (ffn_conv_proj)")?;
            let rc = unsafe {
                raw::baku2_dflash_dynamic_conv_f16(
                    self.normed.as_ptr() as *const u16,
                    self.conv_dynamic.as_ptr() as *const u16,
                    layer.ffn_conv_base.as_ptr() as *const f32,
                    self.conv_tmp.as_mut_ptr() as *mut u16,
                    as_i32(n_block, "n_block")?,
                    as_i32(n_embd, "n_embd")?,
                    as_i32(kernel, "conv_kernel_size")?,
                    as_i32(group, "conv_group_size")?,
                    0,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_dynamic_conv_f16 (ffn side 0)")?;

            // Fused FFN gate/up quantized linear + SwiGLU, then down projection.
            ffn_gate_up_swiglu_quant_f16(
                &self.cublas,
                &layer.ffn_gate,
                layer.ffn_gate_dtype,
                &layer.ffn_up,
                layer.ffn_up_dtype,
                &self.conv_tmp,
                &mut self.ffn_act,
                Some(&mut self.ffn_gate),
                Some(&mut self.ffn_up),
                &mut self.scratch,
                n_block,
                n_ff,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} ffn_gate_up_swiglu"))?;
            cuda_ffi::linear_quant_f16(
                &self.cublas,
                &layer.ffn_down,
                layer.ffn_down_dtype,
                &self.ffn_act,
                &mut self.proj,
                &mut self.scratch,
                n_block,
                n_embd,
                n_ff,
                &self.stream,
            )
            .with_context(|| format!("DFlash-2 layer {il} ffn_down"))?;

            // FFN dynamic conv (output side 1).
            let rc = unsafe {
                raw::baku2_dflash_dynamic_conv_f16(
                    self.proj.as_ptr() as *const u16,
                    self.conv_dynamic.as_ptr() as *const u16,
                    layer.ffn_conv_base.as_ptr() as *const f32,
                    self.conv_tmp.as_mut_ptr() as *mut u16,
                    as_i32(n_block, "n_block")?,
                    as_i32(n_embd, "n_embd")?,
                    as_i32(kernel, "conv_kernel_size")?,
                    as_i32(group, "conv_group_size")?,
                    1,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_dynamic_conv_f16 (ffn side 1)")?;

            // x_out = ffn_inp + ffn_branch, then swap residual buffers.
            let rc = unsafe {
                raw::baku2_dflash_residual_add_f16(
                    self.x_mid.as_ptr() as *const u16,
                    self.conv_tmp.as_ptr() as *const u16,
                    self.x_out.as_mut_ptr() as *mut u16,
                    elem_count,
                    self.stream.raw(),
                )
            };
            check_cuda(rc, "baku2_dflash_residual_add_f16 (layer out)")?;
            std::mem::swap(&mut self.x, &mut self.x_out);
        }

        // Skip full-block row 0 (the anchor token, never used by the selector):
        // slice the final hidden state at rows 1..n_block-1 and run output_norm
        // + the shared lm_head on only m_draft = n_block - 1 rows.
        let hidden_base = self.x.as_ptr() as *const u16;
        let hidden_skip_row0 = unsafe { hidden_base.add(n_embd) };
        let rc = unsafe {
            raw::baku2_rms_norm_f16(
                hidden_skip_row0,
                self.output_norm.as_ptr() as *const f32,
                self.normed.as_mut_ptr() as *mut u16,
                as_i32(m_draft, "m_draft")?,
                as_i32(n_embd, "n_embd")?,
                eps,
                self.stream.raw(),
            )
        };
        check_cuda(rc, "baku2_rms_norm_f16 (DFlash-2 output_norm)")?;

        // Shared target LM head -> raw F32 logits [m_draft, n_vocab].
        let rc = unsafe {
            raw::baku2_linear_quant_f32(
                self.cublas.raw(),
                self.shared_output_weight,
                self.shared_output_dtype as i32,
                self.normed.as_ptr() as *const u16,
                self.logits.as_mut_ptr() as *mut f32,
                self.scratch.as_mut_ptr() as *mut u16,
                self.scratch.bytes(),
                as_i32(m_draft, "m_draft")?,
                as_i32(cfg.n_vocab, "n_vocab")?,
                as_i32(n_embd, "n_embd")?,
                self.stream.raw(),
            )
        };
        check_cuda(rc, "baku2_linear_quant_f32 (shared target output.weight)")?;

        // Optional logit scale / softcap (matching dflash.cpp build_logits).
        let softcap_post = if cfg.selector_softcap_post && cfg.final_logit_softcapping > 0.0 {
            cfg.final_logit_softcapping
        } else {
            0.0
        };
        let logit_softcap = if !cfg.selector_softcap_post && cfg.final_logit_softcapping > 0.0 {
            cfg.final_logit_softcapping
        } else {
            0.0
        };
        let logit_scale = if cfg.logit_scale != 0.0 {
            cfg.logit_scale
        } else {
            1.0
        };
        if cfg.logit_scale != 0.0 || logit_softcap > 0.0 {
            logit_scale_softcap_f32(
                &mut self.logits,
                m_draft,
                cfg.n_vocab,
                logit_scale,
                logit_softcap,
                &self.stream,
            )
            .context("DFlash-2 logit scale/softcap")?;
        }

        // selector_hidden gate + top-k + lattice scores + greedy walk on GPU
        // for rows 0..m_draft-1 (block positions 1..n_block-1). anchor_token
        // and p_min are read from device buffers for CUDA Graph reuse.
        let rc = unsafe {
            raw::baku2_dflash2_lattice_select_v2(
                self.normed.as_ptr() as *const u16,
                self.logits.as_ptr() as *const f32,
                self.selector_hidden.as_ptr() as *const u16,
                self.selector_prev.as_ptr() as *const u16,
                self.selector_next.as_ptr() as *const u16,
                self.d_tokens.as_ptr() as *const i32,
                self.d_p_min.as_ptr() as *const f32,
                self.lattice_workspace.as_mut_ptr(),
                self.lattice_workspace.bytes(),
                self.lattice_out_tokens.as_mut_ptr() as *mut i32,
                self.lattice_out_candidates.as_mut_ptr() as *mut i32,
                self.lattice_out_scores.as_mut_ptr() as *mut f32,
                as_i32(m_draft, "m_draft")?,
                as_i32(n_embd, "n_embd")?,
                as_i32(cfg.n_vocab, "n_vocab")?,
                as_i32(cfg.selector_rank, "selector_rank")?,
                as_i32(cfg.selector_top_k, "selector_top_k")?,
                softcap_post,
                self.stream.raw(),
            )
        };
        check_cuda(rc, "baku2_dflash2_lattice_select_v2")?;
        Ok(())
    }

    /// Exact greedy speculative verification.
    ///
    /// `target_logits_per_pos[i]` are the target model's logits predicting the
    /// token after position `i` of the draft (so it has `draft_tokens.len() + 1`
    /// entries when a bonus token is available). Returns
    /// `(tokens_to_append, n_accepted_draft_tokens)`:
    ///   - accepted draft prefix is returned verbatim,
    ///   - on the first mismatch at position `i`, the target's argmax token is
    ///     appended as the correction and verification stops,
    ///   - if all draft tokens match and a bonus logits row is provided, the
    ///     target's argmax at `target_logits_per_pos[draft.len()]` is appended.
    pub fn verify_greedy(
        draft_tokens: &[u32],
        target_logits_per_pos: &[&[f32]],
    ) -> (Vec<u32>, usize) {
        let mut out = Vec::new();
        let mut accepted = 0usize;
        let pairs = draft_tokens.len().min(target_logits_per_pos.len());
        for i in 0..pairs {
            let best = argmax_f32(target_logits_per_pos[i]);
            if best == draft_tokens[i] {
                out.push(draft_tokens[i]);
                accepted += 1;
            } else {
                out.push(best);
                return (out, accepted);
            }
        }
        if accepted == draft_tokens.len() {
            if let Some(bonus_logits) = target_logits_per_pos.get(draft_tokens.len()) {
                if !bonus_logits.is_empty() {
                    out.push(argmax_f32(bonus_logits));
                }
            }
        }
        (out, accepted)
    }
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut found = false;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if !found || v > best_val {
            best_val = v;
            best_idx = i;
            found = true;
        }
    }
    best_idx as u32
}

/// Free-function alias for [`DFlash2Drafter::verify_greedy`].
pub fn verify_greedy(
    draft_tokens: &[u32],
    target_logits_per_pos: &[&[f32]],
) -> (Vec<u32>, usize) {
    DFlash2Drafter::verify_greedy(draft_tokens, target_logits_per_pos)
}

/// Host-side greedy walk over DFlash-2 lattice outputs, mirroring the CUDA
/// `lattice_walk_kernel` and llama.cpp `common_speculative_impl_draft_dflash2`:
///   prev = 0
///   for pos in 1..n_tokens:
///     choose cur = argmax_k scores[pos][prev][cur] (first maximum on ties)
///     push candidates[pos][cur]
///     prev = cur
///
/// `candidates` is `[n_tokens, top_k]` int32 token ids; `scores` is
/// `[n_tokens, top_k, top_k]` f32 laid out `[pos][prev][cur]`.
pub fn lattice_greedy_walk(
    candidates: &[i32],
    scores: &[f32],
    n_tokens: usize,
    top_k: usize,
) -> Vec<u32> {
    if n_tokens <= 1 || top_k == 0 {
        return Vec::new();
    }
    debug_assert_eq!(candidates.len(), n_tokens * top_k);
    debug_assert_eq!(scores.len(), n_tokens * top_k * top_k);
    let mut out = Vec::with_capacity(n_tokens - 1);
    let mut prev = 0usize;
    for pos in 1..n_tokens {
        let row_base = (pos * top_k + prev) * top_k;
        let mut best_k = 0usize;
        let mut best_v = scores[row_base];
        for k in 1..top_k {
            let v = scores[row_base + k];
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        out.push(candidates[pos * top_k + best_k] as u32);
        prev = best_k;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    // Minimal GGUF v3 writer for config parsing tests.
    struct MiniGguf {
        kvs: Vec<(String, MetaTest)>, // (key, value)
    }

    enum MetaTest {
        U32(u32),
        F32(f32),
        Bool(bool),
        Str(&'static str),
        ArrU32(Vec<u32>),
        ArrStr(Vec<&'static str>),
    }

    impl MiniGguf {
        fn new() -> Self {
            Self { kvs: Vec::new() }
        }
        fn u32(mut self, k: &str, v: u32) -> Self {
            self.kvs.push((k.to_string(), MetaTest::U32(v)));
            self
        }
        fn f32(mut self, k: &str, v: f32) -> Self {
            self.kvs.push((k.to_string(), MetaTest::F32(v)));
            self
        }
        fn bool(mut self, k: &str, v: bool) -> Self {
            self.kvs.push((k.to_string(), MetaTest::Bool(v)));
            self
        }
        fn str(mut self, k: &str, v: &'static str) -> Self {
            self.kvs.push((k.to_string(), MetaTest::Str(v)));
            self
        }
        fn arr_u32(mut self, k: &str, v: Vec<u32>) -> Self {
            self.kvs.push((k.to_string(), MetaTest::ArrU32(v)));
            self
        }
        fn arr_str(mut self, k: &str, v: Vec<&'static str>) -> Self {
            self.kvs.push((k.to_string(), MetaTest::ArrStr(v)));
            self
        }
        fn build(&self) -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            w_u32(&mut b, 3);
            w_u64(&mut b, 0); // tensors
            w_u64(&mut b, self.kvs.len() as u64);
            for (k, v) in &self.kvs {
                w_str(&mut b, k);
                match v {
                    MetaTest::U32(x) => {
                        w_u32(&mut b, 4);
                        w_u32(&mut b, *x);
                    }
                    MetaTest::F32(x) => {
                        w_u32(&mut b, 6);
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    MetaTest::Bool(x) => {
                        w_u32(&mut b, 7);
                        b.push(if *x { 1 } else { 0 });
                    }
                    MetaTest::Str(s) => {
                        w_u32(&mut b, 8);
                        w_str(&mut b, s);
                    }
                    MetaTest::ArrU32(arr) => {
                        w_u32(&mut b, 9);
                        w_u32(&mut b, 4);
                        w_u64(&mut b, arr.len() as u64);
                        for &x in arr {
                            w_u32(&mut b, x);
                        }
                    }
                    MetaTest::ArrStr(arr) => {
                        w_u32(&mut b, 9);
                        w_u32(&mut b, 8);
                        w_u64(&mut b, arr.len() as u64);
                        for s in arr {
                            w_str(&mut b, s);
                        }
                    }
                }
            }
            // Align end (not strictly needed with zero tensors, but keep valid).
            while b.len() % 32 != 0 {
                b.push(0);
            }
            b
        }
        fn open(&self) -> GgufFile {
            let bytes = self.build();
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "baku2_dflash2_test_{}_{}.gguf",
                std::process::id(),
                id
            ));
            std::fs::write(&path, bytes).unwrap();
            let gguf = GgufFile::open(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            gguf
        }
    }

    fn w_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn w_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn w_str(b: &mut Vec<u8>, s: &str) {
        w_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn real_draft_gguf() -> GgufFile {
        MiniGguf::new()
            .str("general.architecture", "dflash")
            .u32("dflash.block_count", 5)
            .u32("dflash.embedding_length", 6656)
            .u32("dflash.feed_forward_length", 19968)
            .u32("dflash.attention.head_count", 32)
            .u32("dflash.attention.head_count_kv", 8)
            .bool("dflash.attention.causal", false)
            .f32("dflash.rope.freq_base", 500000.0)
            .f32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
            .u32("dflash.attention.key_length", 128)
            .u32("dflash.attention.value_length", 128)
            .u32("dflash.block_size", 16)
            .u32("dflash.conv_kernel_size", 2)
            .u32("dflash.conv_group_size", 16)
            .u32("dflash.selector_rank", 256)
            .u32("dflash.selector_top_k", 16)
            .arr_u32("dflash.target_layers", vec![2, 14, 26, 38, 50])
            .u32("dflash.attention.sliding_window", 2048)
            .arr_str("tokenizer.ggml.tokens", vec!["a"; 16])
            .u32("tokenizer.ggml.mask_token_id", 2)
            .u32("tokenizer.ggml.bos_token_id", 0)
            .u32("tokenizer.ggml.eos_token_id", 1)
            .open()
    }

    #[test]
    fn config_parses_real_spec_metadata() {
        let gguf = real_draft_gguf();
        let cfg = DFlash2Config::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.n_layer, 5);
        assert_eq!(cfg.n_embd, 6656);
        assert_eq!(cfg.n_ff, 19968);
        assert_eq!(cfg.n_head, 32);
        assert_eq!(cfg.n_head_kv, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.n_vocab, 16); // tokenizer.ggml.tokens length
        assert_eq!(cfg.rms_norm_eps, 1e-5);
        assert_eq!(cfg.rope_theta, 500000.0);
        assert_eq!(cfg.swa_window, 2048);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert_eq!(cfg.target_layers, vec![2, 14, 26, 38, 50]);
        assert_eq!(cfg.mask_token_id, 2);
        assert_eq!(cfg.logit_scale, 0.0);
        assert_eq!(cfg.final_logit_softcapping, 0.0);
        assert!(!cfg.selector_softcap_post);
        assert!(!cfg.causal);

        assert_eq!(cfg.fc_in_dim(), 33280);
        assert_eq!(cfg.attn_dim(), 4096);
        assert_eq!(cfg.kv_dim(), 1024);
        assert_eq!(cfg.conv_groups(), 416);
        assert_eq!(cfg.conv_proj_dim(), 1664);
        assert_eq!(cfg.max_draft_tokens(), 15);
        assert!((cfg.attn_scale() - 1.0 / 128.0f32.sqrt()).abs() < 1e-7);
    }

    #[test]
    fn config_defaults_and_optional_fields() {
        let gguf = real_draft_gguf();
        let defaults = DFlash2Config::defaults();
        // Without tokenizer.ggml.tokens the default vocab is used.
        let gguf2 = MiniGguf::new()
            .str("general.architecture", "dflash")
            .arr_u32("dflash.target_layers", vec![2, 14, 26, 38, 50])
            .f32("dflash.logit_scale", 0.25)
            .f32("dflash.final_logit_softcapping", 20.0)
            .bool("dflash.selector_softcap_after_correction", true)
            .open();
        let cfg = DFlash2Config::from_gguf(&gguf2).unwrap();
        assert_eq!(cfg.n_layer, defaults.n_layer);
        assert_eq!(cfg.n_embd, defaults.n_embd);
        assert_eq!(cfg.n_vocab, defaults.n_vocab);
        assert_eq!(cfg.logit_scale, 0.25);
        assert_eq!(cfg.final_logit_softcapping, 20.0);
        assert!(cfg.selector_softcap_post);

        // Real GGUF has no optional logit scale/softcap keys.
        let cfg_real = DFlash2Config::from_gguf(&gguf).unwrap();
        assert_eq!(cfg_real.logit_scale, 0.0);
        assert_eq!(cfg_real.final_logit_softcapping, 0.0);
    }

    #[test]
    fn config_rejects_invalid_metadata() {
        // Wrong architecture.
        let gguf = MiniGguf::new()
            .str("general.architecture", "muse-glimmer")
            .arr_u32("dflash.target_layers", vec![2, 14, 26, 38, 50])
            .open();
        assert!(DFlash2Config::from_gguf(&gguf).is_err());

        // Missing target_layers.
        let gguf = MiniGguf::new()
            .str("general.architecture", "dflash")
            .open();
        assert!(DFlash2Config::from_gguf(&gguf).is_err());

        // n_embd not divisible by conv_group_size.
        let gguf = MiniGguf::new()
            .str("general.architecture", "dflash")
            .u32("dflash.embedding_length", 10)
            .u32("dflash.conv_group_size", 16)
            .arr_u32("dflash.target_layers", vec![2, 14, 26, 38, 50])
            .open();
        assert!(DFlash2Config::from_gguf(&gguf).is_err());

        // causal attention is not supported by DFlash-2.
        let gguf = MiniGguf::new()
            .str("general.architecture", "dflash")
            .bool("dflash.attention.causal", true)
            .arr_u32("dflash.target_layers", vec![2, 14, 26, 38, 50])
            .open();
        assert!(DFlash2Config::from_gguf(&gguf).is_err());
    }

    #[test]
    fn verify_greedy_all_accepted_with_bonus() {
        let draft = [1u32, 2, 3];
        let r0 = [0.0f32, 5.0, 1.0, 0.0]; // argmax 1
        let r1 = [0.0, 0.0, 5.0, 1.0]; // argmax 2
        let r2 = [0.0, 0.0, 1.0, 5.0]; // argmax 3
        let r3 = [1.0, 0.0, 0.0, 7.0]; // bonus argmax 3
        let (tokens, accepted) =
            DFlash2Drafter::verify_greedy(&draft, &[&r0, &r1, &r2, &r3]);
        assert_eq!(accepted, 3);
        assert_eq!(tokens, vec![1, 2, 3, 3]);
    }

    #[test]
    fn verify_greedy_all_accepted_without_bonus() {
        let draft = [1u32, 2];
        let r0 = [0.0f32, 3.0];
        let r1 = [0.0, 0.0, 4.0, 0.0]; // argmax 2 matches draft[1]
        // Only 2 logits rows: no bonus row available.
        let (tokens, accepted) = DFlash2Drafter::verify_greedy(&draft, &[&r0, &r1]);
        assert_eq!(accepted, 2);
        assert_eq!(tokens, vec![1, 2]);
    }

    #[test]
    fn verify_greedy_mismatch_positions() {
        let draft = [1u32, 2, 3];
        let r0 = [0.0f32, 4.0, 1.0]; // match 1
        let r1 = [5.0, 0.0, 0.0]; // mismatch -> target picks 0
        let r2 = [0.0, 0.0, 0.0, 9.0];
        let (tokens, accepted) =
            DFlash2Drafter::verify_greedy(&draft, &[&r0, &r1, &r2]);
        assert_eq!(accepted, 1);
        assert_eq!(tokens, vec![1, 0]);

        // Immediate mismatch.
        let r0 = [0.0f32, 1.0, 8.0]; // target picks 2 != 1
        let (tokens, accepted) =
            DFlash2Drafter::verify_greedy(&draft, &[&r0]);
        assert_eq!(accepted, 0);
        assert_eq!(tokens, vec![2]);
    }

    #[test]
    fn verify_greedy_empty_and_ties() {
        // Empty draft with a bonus row produces that argmax token.
        let r0 = [1.0f32, 3.0, 3.0, 0.0]; // tie 1/2 -> first max index 1
        let (tokens, accepted) = verify_greedy(&[], &[&r0]);
        assert_eq!(accepted, 0);
        assert_eq!(tokens, vec![1]);

        // NaN logits are ignored; all-NaN falls back to token 0.
        let r_nan = [f32::NAN, f32::NAN];
        assert_eq!(argmax_f32(&r_nan), 0);
        assert_eq!(argmax_f32(&[1.0, f32::NAN, 2.0]), 2);
    }

    #[test]
    fn lattice_greedy_walk_follows_lattice_transitions() {
        // 3 positions (n_tokens=3), top_k=3.
        // candidates[pos][k]:
        let candidates = vec![
            // pos 0 (unused by walk, but kernel produces it)
            10, 11, 12, // pos 1
            20, 21, 22, // pos 2
            30, 31, 32,
        ];
        // scores[pos][prev][cur], only pos 1,2 matter.
        let mut scores = vec![0.0f32; 3 * 3 * 3];
        let idx = |pos: usize, prev: usize, cur: usize| (pos * 3 + prev) * 3 + cur;

        // Position 1: repeated anchor column across prev (only prev=0 used init).
        for prev in 0..3 {
            scores[idx(1, prev, 0)] = 1.0;
            scores[idx(1, prev, 1)] = 5.0; // best cur = 1 -> candidate 21
            scores[idx(1, prev, 2)] = 3.0;
        }
        // Position 2: prev = 1 selected above; cur 0 -> 2.0, cur 1 -> 2.5, cur 2 -> 1.0
        scores[idx(2, 1, 0)] = 2.0;
        scores[idx(2, 1, 1)] = 2.5; // best cur = 1 -> candidate 31
        scores[idx(2, 1, 2)] = 1.0;
        // Decoy high scores on other prev columns that must not be followed.
        scores[idx(2, 0, 2)] = 100.0;
        scores[idx(2, 2, 0)] = 100.0;

        let out = lattice_greedy_walk(&candidates, &scores, 3, 3);
        assert_eq!(out, vec![21, 31]);

        // Tie at position 2: first maximum (lowest candidate index) wins.
        let mut tie_scores = scores.clone();
        tie_scores[idx(2, 1, 0)] = 5.0;
        tie_scores[idx(2, 1, 1)] = 5.0;
        let out = lattice_greedy_walk(&candidates, &tie_scores, 3, 3);
        assert_eq!(out, vec![21, 30]);
        // No draft positions => empty.
        assert!(lattice_greedy_walk(&candidates, &scores, 1, 3).is_empty());
    }

    #[test]
    fn lattice_workspace_layout_positive() {
        let ws = lattice_workspace_bytes(16, 256, 16);
        assert!(ws >= 16 * 16 * 16 * 4);
        assert_eq!(ws % 256, 0);
    }
}

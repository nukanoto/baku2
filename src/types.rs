use serde::{Deserialize, Serialize};

/// GGML tensor data types used by Muse Glimmer 1.5 and baku2 KV caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
    Bf16 = 30,
    /// Internal GPU-only Tensor-Core-repacked Q4_K layout.
    Q4KRepack = 104,
    /// Internal GPU-only Tensor-Core-repacked Q6_K layout.
    Q6KRepack = 106,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            30 => Some(Self::Bf16),
            _ => None,
        }
    }

    /// Number of elements per quantization block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K | Self::Q4KRepack | Self::Q6KRepack => 256,
        }
    }

    /// Byte size of one quantization block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
            Self::Q4K | Self::Q4KRepack => 144,
            Self::Q6K | Self::Q6KRepack => 210,
        }
    }

    /// Returns the corresponding internal repacked GPU dtype if supported.
    pub fn repacked_dtype(self) -> Option<Self> {
        match self {
            Self::Q4K => Some(Self::Q4KRepack),
            Self::Q6K => Some(Self::Q6KRepack),
            _ => None,
        }
    }

    /// Total byte size for `n_elems` elements (must be divisible by `block_size()`).
    pub fn tensor_bytes(self, n_elems: usize) -> usize {
        let bs = self.block_size();
        assert!(
            n_elems % bs == 0,
            "n_elems ({n_elems}) not divisible by block_size ({bs}) for {self:?}"
        );
        (n_elems / bs) * self.block_bytes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDtype {
    F16,
    Q4_1,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f32,
    pub swa_window: usize,
    /// Per-layer flag: true = SWA (with NORM RoPE), false = Global (NoPE).
    pub swa_pattern: Vec<bool>,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eot_token_id: u32,
    pub pad_token_id: u32,
    pub max_ctx: usize,
    pub global_kv_dtype: KvDtype,
}

impl ModelConfig {
    /// Ground-truth defaults for Muse Glimmer 1.5 30B.
    pub fn muse_glimmer_1_5_30b(max_ctx: usize, global_kv_dtype: KvDtype) -> Self {
        let n_layer = 52;
        let swa_pattern = (0..n_layer).map(|i| i % 4 != 3).collect();
        Self {
            n_layer,
            n_embd: 6656,
            n_ff: 19968,
            n_head: 32,
            n_head_kv: 2,
            head_dim: 128,
            n_vocab: 202048,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            rope_theta: 500_000.0,
            swa_window: 2048,
            swa_pattern,
            logit_scale: 0.1961161345243454,
            final_logit_softcapping: 20.0,
            bos_token_id: 200000,
            eos_token_id: 200001,
            eot_token_id: 200008,
            pad_token_id: 200018,
            max_ctx,
            global_kv_dtype,
        }
    }

    pub fn is_swa(&self, layer: usize) -> bool {
        self.swa_pattern.get(layer).copied().unwrap_or(layer % 4 != 3)
    }

    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            seed: 42,
        }
    }
}

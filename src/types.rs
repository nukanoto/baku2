use serde::{Deserialize, Serialize};

/// GGML tensor data types used by Muse Glimmer 1.5, Hy4.1-flash, and baku2 KV caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq3Xxs = 18,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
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
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            16 => Some(Self::Iq2Xxs),
            18 => Some(Self::Iq3Xxs),
            20 => Some(Self::Iq4Nl),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            30 => Some(Self::Bf16),
            _ => None,
        }
    }

    /// Number of elements per quantization block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq2Xxs
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Q4KRepack
            | Self::Q6KRepack => 256,
        }
    }

    /// Byte size of one quantization block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
            Self::Iq2Xxs => 66,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Q4K | Self::Q4KRepack => 144,
            Self::Q5K => 176,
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

/// Configuration for Tencent Hy4.1-flash (`hy_v4_flash`) hybrid GPU+CPU+NVMe engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hy41Config {
    pub n_layer: usize,
    pub n_layer_dense_lead: usize,
    pub n_embd: usize,
    pub n_ff_dense: usize,
    pub n_vocab: usize,
    pub rms_norm_eps: f32,

    // Identity Hyper-Connections (iHC)
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,

    // Absorbed Gated MLA + Hybrid DSA/SWA
    pub n_head: Vec<usize>,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta_dsa: f32,
    pub rope_theta_swa: f32,
    /// Interleaved M-RoPE dimension sections `[sec0, sec1, sec2, 0]` parsed from
    /// `hy_v4_flash.rope.dimension_sections` (default `[12, 10, 10, 0]`).
    pub rope_sections: [i32; 4],
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,

    // IndexPool (DSA sparse selector)
    pub indexer_layers: Vec<bool>,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub indexer_kpool_select_tail: bool,

    // LatentMoE
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_latent: usize,
    pub n_ff_exp: usize,
    pub n_expert_shared: usize,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub swiglu_clamp_exp: Vec<f32>,

    // Engram (PLE)
    pub engram_layers: Vec<usize>,
    pub engram_ngram_size: usize,
    pub engram_heads_per_ngram: usize,
    pub engram_head_dim: usize,
    pub engram_multipliers: Vec<u64>,
    pub engram_head_offsets: Vec<u32>,
    pub engram_head_vocab_sizes: Vec<u32>,
    pub engram_pad_token_id: u32,
    pub engram_token_map: Vec<i32>,

    // Special tokens & runtime limits
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub max_ctx: usize,
}

impl Hy41Config {
    pub fn is_swa(&self, layer: usize) -> bool {
        self.swa_pattern.get(layer).copied().unwrap_or(false)
    }

    pub fn has_indexer(&self, layer: usize) -> bool {
        self.indexer_layers.get(layer).copied().unwrap_or(false)
    }

    pub fn head_count(&self, layer: usize) -> usize {
        self.n_head.get(layer).copied().unwrap_or(32)
    }

    pub fn rope_theta(&self, layer: usize) -> f32 {
        if self.is_swa(layer) {
            self.rope_theta_swa
        } else {
            self.rope_theta_dsa
        }
    }

    pub fn mla_attn_scale(&self) -> f32 {
        1.0 / ((self.qk_nope_head_dim + self.qk_rope_head_dim) as f32).sqrt()
    }

    pub fn engram_module_index(&self, layer: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == layer)
    }

    pub fn engram_n_cols(&self) -> usize {
        if self.engram_ngram_size >= 2 {
            (self.engram_ngram_size - 1) * self.engram_heads_per_ngram
        } else {
            0
        }
    }

    pub fn swiglu_limit(&self, layer: usize) -> f32 {
        self.swiglu_clamp_exp.get(layer).copied().unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::GgmlType;

    #[test]
    fn iq2_iq3_dtype_codes_and_block_sizes() {
        let cases = [
            (16u32, GgmlType::Iq2Xxs, 66usize),
            (18, GgmlType::Iq3Xxs, 98),
            (21, GgmlType::Iq3S, 110),
            (22, GgmlType::Iq2S, 82),
        ];
        for (code, dtype, block_bytes) in cases {
            assert_eq!(GgmlType::from_u32(code), Some(dtype));
            assert_eq!(dtype as i32, code as i32);
            assert_eq!(dtype.block_size(), 256);
            assert_eq!(dtype.block_bytes(), block_bytes);
            // 512 elements = 2 blocks.
            assert_eq!(dtype.tensor_bytes(512), 2 * block_bytes);
            // 2560 elements = 10 blocks (typical expert row width).
            assert_eq!(dtype.tensor_bytes(2560), 10 * block_bytes);
        }
        assert_eq_roundtrip();
    }

    fn assert_eq_roundtrip() {
        for dtype in [
            GgmlType::Iq2Xxs,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq2S,
        ] {
            assert_eq!(GgmlType::from_u32(dtype as u32), Some(dtype));
        }
    }
}

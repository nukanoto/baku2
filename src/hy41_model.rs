//! Tencent Hy4.1-flash (`hy_v4_flash`) hybrid GPU + CPU + NVMe engine.
//!
//! Placement:
//! * Non-expert backbone + KV/IndexPool caches + workspaces live in VRAM.
//! * Leading `gpu_moe_layers` routed MoE layers are uploaded to VRAM.
//! * Remaining routed MoE layers stay resident in the memory-mapped GGUF shard
//!   (zero-copy) and execute on the persistent CPU AVX-512 VNNI worker pool
//!   concurrently with the GPU Shared Expert.
//! * The 35.64 GB Engram table is streamed from NVMe via `pread` + LRU cache
//!   with async prefetch started before Layer 0 and awaited before the first
//!   Engram layer.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::cpu_moe::CpuMoePool;
use crate::cuda_ffi::{
    argmax_batch_f32, argmax_f32, copy_d2d, cuda_mem_info, ffn_gate_up_swiglu_quant_f16,
    gate_sigmoid_mul_f16, hy41_add_ihc_post_add, hy41_bf16_linear_f32, hy41_cast_f16_to_f32,
    hy41_embd_to_streams_f32, hy41_engram_gate_add, hy41_engram_norm_rows, hy41_f32_linear_f32,
    hy41_ihc_head_norm, hy41_ihc_post_add, hy41_ihc_pre_norm, hy41_indexer_build_pools,
    hy41_indexer_build_pools_mrope, hy41_indexer_prep, hy41_indexer_prep_mrope,
    hy41_indexer_select_pools, hy41_merge_routed_f32_to_f16,
    hy41_mla_attention_f16, hy41_mla_kv_norm_mrope_write, hy41_mla_kv_norm_rope_write,
    hy41_mla_q_absorb_mrope, hy41_mla_q_absorb_rope,
    hy41_mla_v_absorb, hy41_moe_experts_gpu, hy41_moe_experts_gpu_cached, hy41_moe_router,
    hy41_split_qkvg_f16, linear_quant_f16, linear_quant_f32, repack_quant_bytes,
    repack_quant_weights, rms_norm_f16, topk_batch_f32, CublasHandle, CudaEvent, CudaGraph,
    CudaStream, DeviceBuf, PinnedHostBuf,
};
use crate::dfly21::{
    dequant_embd_row_to_f16, quantize_bf16_matrix_to_q8_0, quantize_q8_0_matrix_to_q4_k,
    select_optimal_draft_len, Dfly21Config, DflyTokenEmbd, DflyTargetCtx, DFly21Drafter,
};
use crate::engram::{EngramModuleData, EngramPrefetchHandle, EngramTable};
use crate::gguf::GgufSet;
use crate::prompt_lookup::PromptLookupDrafter;
use crate::types::{GgmlType, Hy41Config};

const DEFAULT_UBATCH: usize = 512;
const MAX_UBATCH: usize = 2048;
const DEFAULT_VRAM_MIB: usize = 24_000;
/// 960 MiB safety headroom reserved for CUDA context, cuBLAS, static device
/// globals, and per-layer CUDA Graphs on 24 GiB RTX 3090 (24,123 MiB usable).
const VRAM_HEADROOM_MIB: usize = 960;
const INDEXER_SCORE_SCRATCH_BUDGET: usize = 32 * 1024 * 1024;
/// Minimum number of hot slots per MoE layer when the VRAM budget allows it.
const MIN_HOT_SLOTS_PER_LAYER: usize = 16;
/// Maximum number of tokens processed in one speculative verification batch
/// (`seed` + up to 7 draft tokens).
pub const MAX_VERIFY_ROWS: usize = 8;
/// Maximum GPU top-k width used by sampled speculative verification.
pub const VERIFY_TOPK_MAX: usize = 64;
/// VRAM set aside for the compressed DFly2.1 drafter weights + workspaces
/// when `reserve_dfly_vram` is enabled (~680 MiB).
const DFLY_VRAM_RESERVE_BYTES: usize = 680 * 1024 * 1024;
/// Maximum number of tokens per DualPipe microbatch (`MAX_VERIFY_ROWS / 2`).
const DUALPIPE_MAX_MB_TOKENS: usize = MAX_VERIFY_ROWS / 2;

/// Sentinel token id for image-token positions in a multimodal prompt.
///
/// Engram's `token_map.get(token)` returns `None` for any id `>= token_map.len()`
/// (including `u32::MAX`), which hashes as `HY_V4_FLASH_ENGRAM_DEAD` and emits
/// `valid = 0.0` so image positions contribute no Engram memory rows.
pub const ENGRAM_DEAD_TOKEN: u32 = u32::MAX;

/// Multimodal prompt ready for [`Hy41Model::prefill_multimodal`].
///
/// * `tokens`: token ids; image-span positions carry [`ENGRAM_DEAD_TOKEN`].
/// * `mrope_pos`: per-token interleaved M-RoPE `(t, y, x)` positions.
/// * `next_rope_pos`: scalar RoPE position following the last token (used to
///   derive `rope_delta = tokens.len() - next_rope_pos` for post-image decode).
/// * `image_spans`: `(start_token_idx, n_tokens, embd_f16_bits)` per image,
///   where `embd_f16_bits.len() == n_tokens * n_embd`.
#[derive(Debug, Clone)]
pub struct MultimodalPrompt {
    pub tokens: Vec<u32>,
    pub mrope_pos: Vec<[i32; 3]>,
    pub next_rope_pos: i32,
    pub image_spans: Vec<(usize, usize, Vec<u16>)>,
}

/// Loading options for [`Hy41Model::load`].
#[derive(Debug, Clone)]
pub struct Hy41LoadOptions {
    pub max_ctx: usize,
    pub ubatch_max: usize,
    /// `Some(k)` = legacy full-layer offload of the first `k` MoE layers.
    /// `None` = Per-Layer Hot-Expert VRAM Cache across all MoE layers.
    pub gpu_moe_layers: Option<usize>,
    /// Number of hot experts cached per MoE layer in hot-cache mode.
    /// `None` = auto-size from remaining VRAM.
    pub expert_cache_slots: Option<usize>,
    /// `0` = auto-detect.
    pub cpu_threads: usize,
    pub engram_cache_mb: usize,
    /// Reserve ~1.05 GiB of VRAM for the DFly2.1 drafter when sizing the hot
    /// expert cache.
    pub reserve_dfly_vram: bool,
    /// Skip the parallel CPU MoE page warm-up sweep at load time.
    pub no_prewarm: bool,
    /// Enable per-layer SWA pre-CPU CUDA Graph capture/replay.
    pub use_cuda_graph: bool,
    /// Optional pre-calibrated hot-expert frequency profile. When present the
    /// hot-expert VRAM cache is allocated non-uniformly across layers.
    pub hot_experts: Option<HotExpertProfile>,
    /// Keep `output.weight` in its native BF16 dtype instead of quantizing it
    /// to Q8_0 on load (saves ~347 MiB VRAM and speeds up `lm_head`).
    pub keep_lm_head_bf16: bool,
    /// Enable the DualPipe microbatch-overlapped verification schedule for
    /// speculative batches (`M = 4..=8`). Default `false`: Phase 5 ablations
    /// showed single-batch is faster for single-request `M=4..8` because it
    /// avoids duplicate cold-expert reads across mb0/mb1.
    pub use_dualpipe: bool,
    /// Keep the non-expert backbone weights in raw `Q8_0` instead of
    /// compressing the large selected matrices to `Q4_K_REPACK`. Default
    /// `true` to preserve original Q8_0 accuracy and high DFly2.1 acceptance.
    pub keep_backbone_q8: bool,
    /// Optional opt-in hot-aware cold-tail expert pruning cap (`None` = exact,
    /// all experts run).
    pub moe_cold_cap: Option<usize>,
    /// Optional opt-in weight-mass cold pruning threshold in `(0.0, 1.0)`
    /// (`None` = exact). Keeps all GPU-hot experts plus the highest-weight CPU
    /// cold experts until `kept_mass >= orig_mass * moe_cold_mass`, then
    /// resurrects any pruned cold expert already loaded by another token in
    /// the same verify batch for zero extra DDR4 reads.
    pub moe_cold_mass: Option<f32>,
    /// Enable zero-cost prompt-lookup n-gram speculation ahead of DFly2.1.
    /// Default `true`.
    pub use_prompt_lookup: bool,
    /// When `true` (default), DFly2.1 uses the empirical throughput-optimal
    /// draft-length scheduler (`select_optimal_draft_len` + `t_verify_ema`).
    /// When `false` (legacy `--dfly-policy cum`), the cumulative `--dfly-conf`
    /// cutoff is used instead.
    pub dfly_dynamic_len: bool,
    /// Additional VRAM bytes to reserve when sizing the hot-expert cache
    /// (e.g. `VISION_VRAM_RESERVE_BYTES` when a vision encoder will be loaded
    /// after the language model). Default `0`.
    pub extra_vram_reserve_bytes: usize,
}

impl Default for Hy41LoadOptions {
    fn default() -> Self {
        Self {
            max_ctx: 4096,
            ubatch_max: DEFAULT_UBATCH,
            gpu_moe_layers: None,
            expert_cache_slots: None,
            cpu_threads: 0,
            engram_cache_mb: 256,
            reserve_dfly_vram: true,
            no_prewarm: false,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        }
    }
}

/// Pre-calibrated per-layer expert routing frequency profile used to seed a
/// non-uniform Hot-Expert VRAM cache.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct HotExpertProfile {
    pub n_layer: usize,
    pub n_expert: usize,
    pub total_tokens: u64,
    /// Indexed `[layer][expert]`: dense layers are empty, MoE layers have
    /// length `n_expert`.
    pub counts: Vec<Vec<u64>>,
    /// Indexed `[layer][expert]`: verify-step-deduplicated selection counts
    /// (each expert counted at most once per verify/decode step or per
    /// 6-token prefill window). Backward-compatible: older `hot_experts.json`
    /// files without this field deserialize with an empty vector and fall back
    /// to `counts`.
    #[serde(default)]
    pub step_counts: Vec<Vec<u64>>,
}

impl HotExpertProfile {
    /// True when the profile carries a populated verify-step-deduplicated
    /// count matrix (non-empty with at least one non-zero entry).
    pub fn has_step_counts(&self) -> bool {
        !self.step_counts.is_empty()
            && self
                .step_counts
                .iter()
                .any(|layer| layer.iter().any(|&c| c != 0))
    }

    /// Per-layer counts used for hot-expert ranking/allocation: the
    /// verify-step-deduplicated `step_counts` when populated, otherwise the
    /// legacy raw token-hit `counts`.
    pub fn effective_counts(&self) -> &[Vec<u64>] {
        if self.has_step_counts() {
            &self.step_counts
        } else {
            &self.counts
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "creating hot-expert profile parent directory {}",
                        parent.display()
                    )
                })?;
            }
        }
        let bytes = serde_json::to_vec_pretty(self).context("serializing hot-expert profile")?;
        std::fs::write(path, bytes).with_context(|| {
            format!("writing hot-expert profile to {}", path.display())
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| {
            format!("reading hot-expert profile from {}", path.display())
        })?;
        serde_json::from_slice(&bytes).with_context(|| {
            format!("parsing hot-expert profile JSON {}", path.display())
        })
    }

    pub fn validate_for(&self, cfg: &Hy41Config) -> Result<()> {
        ensure!(
            self.n_layer == cfg.n_layer,
            "hot-expert profile has n_layer={} but model has {}",
            self.n_layer,
            cfg.n_layer
        );
        ensure!(
            self.n_expert == cfg.n_expert,
            "hot-expert profile has n_expert={} but model has {}",
            self.n_expert,
            cfg.n_expert
        );
        ensure!(
            self.counts.len() == cfg.n_layer,
            "hot-expert profile counts length {} != n_layer {}",
            self.counts.len(),
            cfg.n_layer
        );
        for l in 0..cfg.n_layer {
            if l < cfg.n_layer_dense_lead {
                ensure!(
                    self.counts[l].is_empty(),
                    "hot-expert profile layer {l} is dense and must have empty counts"
                );
            } else {
                ensure!(
                    self.counts[l].len() == cfg.n_expert,
                    "hot-expert profile layer {l} has {} expert counts, expected {}",
                    self.counts[l].len(),
                    cfg.n_expert
                );
            }
        }
        if !self.step_counts.is_empty() {
            ensure!(
                self.step_counts.len() == cfg.n_layer,
                "hot-expert profile step_counts length {} != n_layer {}",
                self.step_counts.len(),
                cfg.n_layer
            );
            for l in 0..cfg.n_layer {
                if l < cfg.n_layer_dense_lead {
                    ensure!(
                        self.step_counts[l].is_empty(),
                        "hot-expert profile step_counts layer {l} is dense and must be empty"
                    );
                } else {
                    ensure!(
                        self.step_counts[l].len() == cfg.n_expert,
                        "hot-expert profile step_counts layer {l} has {} entries, expected {}",
                        self.step_counts[l].len(),
                        cfg.n_expert
                    );
                }
            }
        }
        Ok(())
    }
}

fn sorted_experts_by_count(counts: &[u64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
    order
}

#[derive(Debug, Clone, Copy)]
struct SlotGain {
    score: f64,
    layer: usize,
}

impl PartialEq for SlotGain {
    fn eq(&self, other: &Self) -> bool {
        self.score.total_cmp(&other.score) == Ordering::Equal && self.layer == other.layer
    }
}

impl Eq for SlotGain {}

impl PartialOrd for SlotGain {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SlotGain {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by hit-rate gain per VRAM byte; lower layer index wins ties
        // for deterministic allocation.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.layer.cmp(&self.layer))
    }
}

/// Greedily allocate hot-expert VRAM slots across MoE layers by marginal
/// hit-rate gain per byte.
///
/// `counts[l][e]` is the observed routing count for expert `e` in layer `l`
/// (dense layers have empty vectors). `exp_bytes[l]` is the VRAM cost of one
/// cached expert in layer `l`. Returns the number of slots allocated to each
/// layer, respecting `total_budget_bytes`.
pub fn allocate_nonuniform_slots(
    counts: &[Vec<u64>],
    exp_bytes: &[usize],
    total_budget_bytes: usize,
) -> Result<Vec<usize>> {
    allocate_nonuniform_slots_impl(counts, exp_bytes, total_budget_bytes, true)
}

/// Verify-step-deduplicated variant of [`allocate_nonuniform_slots`].
///
/// Physically, caching expert `e` in layer `l` costs `exp_bytes[l]` VRAM and
/// saves `P(e used in step) * exp_bytes[l]` DDR4 bytes per step, so the
/// marginal DDR4 bytes saved per VRAM byte is proportional to
/// `step_counts[l][e]` (without dividing by the layer's total hit count):
/// flat layers with many unique experts per step save just as many DDR4 bytes
/// per VRAM byte as peaked layers when an expert has equal step frequency.
pub fn allocate_nonuniform_slots_by_step_savings(
    step_counts: &[Vec<u64>],
    exp_bytes: &[usize],
    total_budget_bytes: usize,
) -> Result<Vec<usize>> {
    allocate_nonuniform_slots_impl(step_counts, exp_bytes, total_budget_bytes, false)
}

fn allocate_nonuniform_slots_impl(
    counts: &[Vec<u64>],
    exp_bytes: &[usize],
    total_budget_bytes: usize,
    normalize_by_layer_total: bool,
) -> Result<Vec<usize>> {
    ensure!(
        counts.len() == exp_bytes.len(),
        "allocate_nonuniform_slots: counts/exp_bytes layer count mismatch ({} != {})",
        counts.len(),
        exp_bytes.len()
    );
    let n_layer = counts.len();
    let mut slots = vec![0usize; n_layer];
    let mut orders: Vec<Vec<usize>> = vec![Vec::new(); n_layer];
    let mut total_hits = vec![1.0f64; n_layer];
    let mut moe_layers = Vec::new();
    for l in 0..n_layer {
        if counts[l].is_empty() {
            continue;
        }
        ensure!(
            exp_bytes[l] > 0,
            "allocate_nonuniform_slots: layer {l} expert byte size must be > 0"
        );
        let order = sorted_experts_by_count(&counts[l]);
        let sum = counts[l]
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add);
        total_hits[l] = if normalize_by_layer_total {
            sum.max(1) as f64
        } else {
            1.0
        };
        orders[l] = order;
        moe_layers.push(l);
    }
    if moe_layers.is_empty() {
        return Ok(slots);
    }

    let mut budget = total_budget_bytes;
    let floor_cost: usize = moe_layers
        .iter()
        .map(|&l| {
            MIN_HOT_SLOTS_PER_LAYER
                .min(orders[l].len())
                .saturating_mul(exp_bytes[l])
        })
        .fold(0usize, usize::saturating_add);
    if floor_cost <= budget {
        budget -= floor_cost;
        for &l in &moe_layers {
            slots[l] = MIN_HOT_SLOTS_PER_LAYER.min(orders[l].len());
        }
    }

    let min_exp_bytes = moe_layers
        .iter()
        .map(|&l| exp_bytes[l])
        .min()
        .unwrap_or(1);
    let marginal_gain = |l: usize, slot_idx: usize| -> f64 {
        let expert = orders[l][slot_idx];
        counts[l][expert] as f64 / total_hits[l] / exp_bytes[l] as f64
    };

    let mut heap = BinaryHeap::new();
    for &l in &moe_layers {
        let next_idx = slots[l];
        if next_idx < orders[l].len() {
            heap.push(SlotGain {
                score: marginal_gain(l, next_idx),
                layer: l,
            });
        }
    }

    while budget >= min_exp_bytes {
        let Some(top) = heap.pop() else {
            break;
        };
        let l = top.layer;
        let cost = exp_bytes[l];
        if cost > budget {
            // This layer's next expert is unaffordable; cheaper layers may
            // still fit, so keep draining the heap.
            continue;
        }
        budget -= cost;
        slots[l] += 1;
        let next_idx = slots[l];
        if next_idx < orders[l].len() {
            heap.push(SlotGain {
                score: marginal_gain(l, next_idx),
                layer: l,
            });
        }
    }
    Ok(slots)
}

/// Record verify-step-deduplicated expert hits into `counts`.
///
/// For verify/decode batches (`n_tokens <= MAX_VERIFY_ROWS`) each expert is
/// counted at most once across the whole batch. Larger prefill chunks are
/// sliced into 6-token windows, deduplicating within each window to
/// approximate verify-step deduplication.
fn record_step_dedup_counts(counts: &mut [u64], ids: &[i32], n_tokens: usize, top_k: usize) {
    let n_expert = counts.len();
    if n_expert == 0 || n_tokens == 0 || top_k == 0 {
        return;
    }
    let window_tokens = if n_tokens <= MAX_VERIFY_ROWS {
        n_tokens
    } else {
        6
    };
    let mut seen_large: Vec<bool> = if n_expert > 512 {
        vec![false; n_expert]
    } else {
        Vec::new()
    };
    let mut t = 0usize;
    while t < n_tokens {
        let mut seen = [0u64; 8];
        if !seen_large.is_empty() {
            seen_large.fill(false);
        }
        let t_end = (t + window_tokens).min(n_tokens);
        let start = (t * top_k).min(ids.len());
        let end = (t_end * top_k).min(ids.len());
        for &eid in &ids[start..end] {
            if eid < 0 {
                continue;
            }
            let e = eid as usize;
            if e >= n_expert {
                continue;
            }
            let first = if e < 512 {
                let w = e >> 6;
                let b = e & 63;
                if (seen[w] >> b) & 1 == 0 {
                    seen[w] |= 1u64 << b;
                    true
                } else {
                    false
                }
            } else if !seen_large[e] {
                seen_large[e] = true;
                true
            } else {
                false
            };
            if first {
                counts[e] = counts[e].saturating_add(1);
            }
        }
        t = t_end;
    }
}

/// Opt-in hot-aware cold-tail pruning supporting either a per-token cold count
/// cap (`cold_cap`), a cumulative router weight-mass target (`cold_mass` in
/// `(0.0, 1.0)`), or both, with zero-cost batch-union recovery:
///
/// 1. Pass 1: for each token keep all GPU-hot experts (`gpu_slots[i] >= 0`),
///    sort CPU cold experts by router weight descending (ties by lower slot
///    index), and keep the prefix required by `cold_mass` and/or `cold_cap`.
///    Record every kept cold expert ID in a batch-wide `loaded_cold` set.
/// 2. Pass 2 (batch-union freebie): when `n_tokens > 1`, any provisionally
///    pruned cold expert already present in `loaded_cold` is kept for free
///    (another token in the same verify batch already forces CPU DDR4 to read
///    its weights). Remaining pruned cold entries are cleared to `(-1, 0.0)`,
///    and surviving weights are rescaled per token to preserve `orig_sum`.
pub fn apply_hot_aware_cold_pruning(
    gpu_slots: &[i32],
    cpu_ids: &mut [i32],
    weights: &mut [f32],
    n_tokens: usize,
    top_k: usize,
    cold_cap: Option<usize>,
    cold_mass: Option<f32>,
) {
    let eff_mass = cold_mass.filter(|&m| m.is_finite() && m > 0.0 && m < 1.0);
    if top_k == 0 || n_tokens == 0 || (cold_cap.is_none() && eff_mass.is_none()) {
        return;
    }
    let sel_len = n_tokens.saturating_mul(top_k);
    let limit = sel_len.min(cpu_ids.len()).min(weights.len());
    if limit == 0 {
        return;
    }

    // Track provisionally pruned slots across the batch so Pass 2 can resurrect
    // cold experts already loaded by sibling tokens in the same verify batch.
    let mut pruned_stack = [false; MAX_VERIFY_ROWS * 32];
    let mut pruned_heap: Vec<bool> = Vec::new();
    let pruned: &mut [bool] = if limit <= pruned_stack.len() {
        &mut pruned_stack[..limit]
    } else {
        pruned_heap.resize(limit, false);
        &mut pruned_heap[..]
    };

    let mut orig_sums_stack = [0.0f32; MAX_VERIFY_ROWS];
    let mut orig_sums_heap: Vec<f32> = Vec::new();
    let orig_sums: &mut [f32] = if n_tokens <= orig_sums_stack.len() {
        &mut orig_sums_stack[..n_tokens]
    } else {
        orig_sums_heap.resize(n_tokens, 0.0);
        &mut orig_sums_heap[..]
    };

    let mut loaded_bits = [0u64; 8]; // covers expert IDs 0..512 on stack
    let mut loaded_extra: Vec<i32> = Vec::new();
    let mut cold_stack = [0usize; 32];
    let mut cold_heap: Vec<usize> = Vec::new();
    let mut any_pruned = false;

    // Pass 1: determine per-token kept cold experts and build `loaded_cold`.
    for t in 0..n_tokens {
        let base = t * top_k;
        if base >= limit {
            break;
        }
        let end = (base + top_k).min(limit);
        let mut orig_sum = 0.0f32;
        let mut hot_sum = 0.0f32;
        let mut n_cold = 0usize;
        if top_k <= cold_stack.len() {
            for i in base..end {
                let w = weights[i];
                orig_sum += w;
                if cpu_ids[i] >= 0 {
                    cold_stack[n_cold] = i;
                    n_cold += 1;
                } else if gpu_slots.get(i).copied().unwrap_or(-1) >= 0 {
                    hot_sum += w;
                }
            }
        } else {
            cold_heap.clear();
            for i in base..end {
                let w = weights[i];
                orig_sum += w;
                if cpu_ids[i] >= 0 {
                    cold_heap.push(i);
                } else if gpu_slots.get(i).copied().unwrap_or(-1) >= 0 {
                    hot_sum += w;
                }
            }
            n_cold = cold_heap.len();
        }
        orig_sums[t] = orig_sum;
        if n_cold == 0 {
            continue;
        }
        let cold: &mut [usize] = if top_k <= cold_stack.len() {
            &mut cold_stack[..n_cold]
        } else {
            &mut cold_heap[..n_cold]
        };
        cold.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then_with(|| a.cmp(&b)));

        let mut keep_n = n_cold;
        if let Some(mass) = eff_mass {
            let target = orig_sum * mass;
            let mut acc = hot_sum;
            let mut m_keep = 0usize;
            while m_keep < n_cold && acc < target {
                acc += weights[cold[m_keep]];
                m_keep += 1;
            }
            keep_n = keep_n.min(m_keep);
        }
        if let Some(cap) = cold_cap {
            keep_n = keep_n.min(cap);
        }

        for &idx in &cold[..keep_n] {
            let eid = cpu_ids[idx];
            if eid >= 0 {
                let e = eid as usize;
                if e < 512 {
                    loaded_bits[e >> 6] |= 1u64 << (e & 63);
                } else if !loaded_extra.contains(&eid) {
                    loaded_extra.push(eid);
                }
            }
        }
        if keep_n < n_cold {
            any_pruned = true;
            for &idx in &cold[keep_n..] {
                pruned[idx] = true;
            }
        }
    }

    if !any_pruned {
        return;
    }

    // Pass 2: resurrect batch-shared cold experts for free, drop the rest,
    // and rescale surviving weights per token to preserve `orig_sum`.
    let enable_union_freebie = n_tokens > 1 && n_tokens <= MAX_VERIFY_ROWS;
    for t in 0..n_tokens {
        let base = t * top_k;
        if base >= limit {
            break;
        }
        let end = (base + top_k).min(limit);
        let mut token_dropped_any = false;
        for i in base..end {
            if !pruned[i] {
                continue;
            }
            let eid = cpu_ids[i];
            let already_loaded = if enable_union_freebie && eid >= 0 {
                let e = eid as usize;
                if e < 512 {
                    (loaded_bits[e >> 6] & (1u64 << (e & 63))) != 0
                } else {
                    loaded_extra.contains(&eid)
                }
            } else {
                false
            };
            if !already_loaded {
                cpu_ids[i] = -1;
                weights[i] = 0.0;
                token_dropped_any = true;
            }
        }
        if !token_dropped_any {
            continue;
        }
        let orig_sum = orig_sums[t];
        let mut kept_sum = 0.0f32;
        for i in base..end {
            let slot = gpu_slots.get(i).copied().unwrap_or(-1);
            if slot >= 0 || cpu_ids[i] >= 0 {
                kept_sum += weights[i];
            }
        }
        if kept_sum > 0.0 && kept_sum.is_finite() {
            let scale = orig_sum / kept_sum;
            for i in base..end {
                let slot = gpu_slots.get(i).copied().unwrap_or(-1);
                if slot >= 0 || cpu_ids[i] >= 0 {
                    weights[i] *= scale;
                }
            }
        }
    }
}

/// Opt-in hot-aware cold-tail pruning: for every token keep all GPU-hot
/// experts plus at most `cap` CPU cold experts (highest router weight first,
/// ties broken by lower slot index), zero/drop the rest, and rescale the
/// surviving weights so the original routed weight sum is preserved.
pub fn apply_hot_aware_cold_cap(
    gpu_slots: &[i32],
    cpu_ids: &mut [i32],
    weights: &mut [f32],
    n_tokens: usize,
    top_k: usize,
    cap: usize,
) {
    apply_hot_aware_cold_pruning(gpu_slots, cpu_ids, weights, n_tokens, top_k, Some(cap), None);
}

/// GPU-resident quantized matrix (raw GGML blocks + dtype).
pub struct GpuQuant {
    pub buf: DeviceBuf,
    pub dtype: GgmlType,
}

impl GpuQuant {
    fn bytes(&self) -> usize {
        self.buf.bytes()
    }
}

/// A CPU-resident tensor slice: either a zero-copy view into a GGUF shard
/// (backed by an `Arc<GgufSet>` so the mapping stays alive) or an owned byte
/// vector for synthetic tests.
#[derive(Clone)]
pub enum CpuTensorData {
    Gguf { gguf: Arc<GgufSet>, name: String },
    Owned(Arc<Vec<u8>>),
}

#[derive(Clone)]
pub struct CpuTensor {
    data: CpuTensorData,
    dtype: GgmlType,
    byte_len: usize,
}

impl CpuTensor {
    /// Create an owned CPU tensor (for tests / synthetic models).
    pub fn owned(bytes: Vec<u8>, dtype: GgmlType) -> Self {
        let byte_len = bytes.len();
        Self {
            data: CpuTensorData::Owned(Arc::new(bytes)),
            dtype,
            byte_len,
        }
    }

    /// Create a zero-copy GGUF-backed CPU tensor reference.
    pub fn from_gguf(gguf: Arc<GgufSet>, name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        let info = gguf
            .tensor_info(&name)
            .ok_or_else(|| anyhow!("missing tensor in GGUF: {name}"))?;
        let dtype = info.dtype;
        let byte_len = info.byte_size;
        Ok(Self {
            data: CpuTensorData::Gguf { gguf, name },
            dtype,
            byte_len,
        })
    }

    pub fn dtype(&self) -> GgmlType {
        self.dtype
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn as_slice(&self) -> Result<&[u8]> {
        match &self.data {
            CpuTensorData::Owned(v) => Ok(v.as_slice()),
            CpuTensorData::Gguf { gguf, name } => gguf
                .tensor_bytes(name)
                .with_context(|| format!("failed to access CPU-resident tensor {name}")),
        }
    }
}

/// Per-layer IndexPool weights (only present on DSA layers).
pub struct Hy41IndexerWeights {
    pub attn_q_b: GpuQuant,
    pub attn_k: GpuQuant,
    pub k_norm: DeviceBuf,
    pub proj: DeviceBuf,
    pub comp_val: DeviceBuf,
    pub comp_gate: DeviceBuf,
    pub comp_ape: DeviceBuf,
    pub comp_norm: DeviceBuf,
}

impl Hy41IndexerWeights {
    fn vram_bytes(&self) -> usize {
        self.attn_q_b.bytes()
            + self.attn_k.bytes()
            + self.k_norm.bytes()
            + self.proj.bytes()
            + self.comp_val.bytes()
            + self.comp_gate.bytes()
            + self.comp_ape.bytes()
            + self.comp_norm.bytes()
    }
}

/// Per-layer Engram projection weights (only present on Engram layers).
pub struct Hy41EngramWeights {
    pub kv: GpuQuant,
    pub kv_b: DeviceBuf,
    pub gate: DeviceBuf,
    pub lookup_norm: DeviceBuf,
    pub pre_gamma: DeviceBuf,
    pub hc_scale: DeviceBuf,
}

impl Hy41EngramWeights {
    fn vram_bytes(&self) -> usize {
        self.kv.bytes()
            + self.kv_b.bytes()
            + self.gate.bytes()
            + self.lookup_norm.bytes()
            + self.pre_gamma.bytes()
            + self.hc_scale.bytes()
    }
}

/// Layer-0 dense FFN weights.
pub struct Hy41DenseFfn {
    pub gate: GpuQuant,
    pub up: GpuQuant,
    pub down: GpuQuant,
}

impl Hy41DenseFfn {
    fn vram_bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

/// Router + shared/down/up non-expert LatentMoE weights.
pub struct Hy41MoeWeights {
    pub gate_inp: DeviceBuf,
    pub exp_probs_b: Option<DeviceBuf>,
    pub routed_down: GpuQuant,
    pub routed_up: GpuQuant,
    pub gate_shexp: GpuQuant,
    pub up_shexp: GpuQuant,
    pub down_shexp: GpuQuant,
}

impl Hy41MoeWeights {
    fn vram_bytes(&self) -> usize {
        self.gate_inp.bytes()
            + self.exp_probs_b.as_ref().map(|b| b.bytes()).unwrap_or(0)
            + self.routed_down.bytes()
            + self.routed_up.bytes()
            + self.gate_shexp.bytes()
            + self.up_shexp.bytes()
            + self.down_shexp.bytes()
    }
}

/// GPU-resident routed expert tensors for one MoE layer.
pub struct Hy41GpuExperts {
    pub gate: GpuQuant,
    pub up: GpuQuant,
    pub down: GpuQuant,
}

impl Hy41GpuExperts {
    fn vram_bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

/// CPU-resident routed expert tensor references for one MoE layer.
pub struct Hy41CpuExperts {
    pub gate: CpuTensor,
    pub up: CpuTensor,
    pub down: CpuTensor,
}

impl Hy41CpuExperts {
    fn bytes(&self) -> usize {
        self.gate.byte_len() + self.up.byte_len() + self.down.byte_len()
    }
}

/// Pure-CPU bookkeeping for a per-layer LFU hot-expert cache. Kept free of
/// CUDA objects so the eviction/promotion policy is unit-testable on hosts.
#[derive(Debug, Clone)]
pub struct HotExpertSlotState {
    pub n_expert: usize,
    pub n_slots: usize,
    /// `expert_to_slot[e]` = slot index, or `-1` if expert `e` is cold.
    pub expert_to_slot: Vec<i32>,
    /// `slot_to_expert[s]` = expert id currently stored in slot `s`.
    pub slot_to_expert: Vec<i32>,
    /// Routed hit count per expert (decayed on eviction).
    pub hits: Vec<u32>,
    /// Access count accumulated by the current occupant of each slot.
    pub slot_hits: Vec<u32>,
    /// Normalized `[0..1]` calibrated prior score per expert (all `0.0` when
    /// no calibrated profile was supplied).
    pub prior_score: Vec<f32>,
    /// Deduplicated step occurrences in the current conversation.
    pub session_dedup: Vec<f32>,
    /// Deduplicated step occurrences decayed by `* 0.90` every 8 verify steps.
    pub recent_ewma: Vec<f32>,
    /// Number of leading workhorse slots protected from adaptive eviction
    /// during decode (`(n_slots * 55) / 100` when calibrated, else `0`).
    pub core_slots: usize,
    /// True when a calibrated prior was configured.
    pub has_prior: bool,
}

impl HotExpertSlotState {
    pub fn new(n_expert: usize, n_slots: usize) -> Result<Self> {
        ensure!(n_expert > 0, "n_expert must be > 0");
        ensure!(
            n_slots <= n_expert,
            "expert cache slots ({n_slots}) cannot exceed n_expert ({n_expert})"
        );
        let mut expert_to_slot = vec![-1i32; n_expert];
        let mut slot_to_expert = Vec::with_capacity(n_slots);
        for s in 0..n_slots {
            expert_to_slot[s] = s as i32;
            slot_to_expert.push(s as i32);
        }
        Ok(Self {
            n_expert,
            n_slots,
            expert_to_slot,
            slot_to_expert,
            hits: vec![0; n_expert],
            slot_hits: vec![0; n_slots],
            prior_score: vec![0.0; n_expert],
            session_dedup: vec![0.0; n_expert],
            recent_ewma: vec![0.0; n_expert],
            core_slots: 0,
            has_prior: false,
        })
    }

    /// Build a slot map pre-populated with `slot_to_expert[s]` and seeded
    /// per-expert hit counts (used by the calibrated hot-expert profile path).
    pub fn new_with_experts(
        n_expert: usize,
        slot_to_expert: &[usize],
        hits: &[u64],
    ) -> Result<Self> {
        ensure!(n_expert > 0, "n_expert must be > 0");
        let n_slots = slot_to_expert.len();
        ensure!(
            n_slots <= n_expert,
            "expert cache slots ({n_slots}) cannot exceed n_expert ({n_expert})"
        );
        ensure!(
            hits.len() == n_expert,
            "hot-expert hit count length {} != n_expert {n_expert}",
            hits.len()
        );
        let mut expert_to_slot = vec![-1i32; n_expert];
        let mut slots = Vec::with_capacity(n_slots);
        let mut slot_hits = Vec::with_capacity(n_slots);
        let hits_u32: Vec<u32> = hits
            .iter()
            .map(|&h| h.min(u32::MAX as u64) as u32)
            .collect();
        for (s, &e) in slot_to_expert.iter().enumerate() {
            ensure!(
                e < n_expert,
                "hot-expert initial slot {s} expert {e} out of range 0..{n_expert}"
            );
            ensure!(
                expert_to_slot[e] < 0,
                "hot-expert initial slot map has duplicate expert {e}"
            );
            expert_to_slot[e] = s as i32;
            slots.push(e as i32);
            slot_hits.push(hits_u32[e]);
        }
        Ok(Self {
            n_expert,
            n_slots,
            expert_to_slot,
            slot_to_expert: slots,
            hits: hits_u32,
            slot_hits,
            prior_score: vec![0.0; n_expert],
            session_dedup: vec![0.0; n_expert],
            recent_ewma: vec![0.0; n_expert],
            core_slots: 0,
            has_prior: false,
        })
    }

    /// Configure a calibrated prior score (`prior_counts` normalized to
    /// `[0..1]`) and protect the top `core_slots` workhorse slots from
    /// adaptive eviction during decode.
    pub fn configure_prior(&mut self, prior_counts: &[u64], core_slots: usize) {
        if prior_counts.len() == self.n_expert {
            let max = prior_counts
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .max(1) as f32;
            self.prior_score = prior_counts.iter().map(|&c| c as f32 / max).collect();
            self.has_prior = prior_counts.iter().any(|&c| c > 0);
        } else {
            self.prior_score = vec![0.0; self.n_expert];
            self.has_prior = false;
        }
        self.core_slots = core_slots.min(self.n_slots);
    }

    /// Split router selections into GPU slot ids (hot, else `-1`) and CPU
    /// expert ids (cold, else `-1`), updating hit counters. Returns
    /// `(hot_hits, total_routes)`.
    pub fn partition(
        &mut self,
        ids: &[i32],
        gpu_slots: &mut [i32],
        cpu_ids: &mut [i32],
    ) -> Result<(u64, u64)> {
        ensure!(
            ids.len() == gpu_slots.len() && ids.len() == cpu_ids.len(),
            "partition buffer length mismatch"
        );
        let mut hot_hits = 0u64;
        let mut total = 0u64;
        for i in 0..ids.len() {
            let eid = ids[i];
            ensure!(
                eid >= 0 && (eid as usize) < self.n_expert,
                "router expert id {eid} out of range 0..{}",
                self.n_expert
            );
            let e = eid as usize;
            self.hits[e] = self.hits[e].saturating_add(1);
            let slot = self.expert_to_slot[e];
            if slot >= 0 {
                let s = slot as usize;
                self.slot_hits[s] = self.slot_hits[s].saturating_add(1);
                gpu_slots[i] = slot;
                cpu_ids[i] = -1;
                hot_hits += 1;
            } else {
                gpu_slots[i] = -1;
                cpu_ids[i] = eid;
            }
            total += 1;
        }
        Ok((hot_hits, total))
    }

    /// Verify-step-deduplicated partition. Behaves like [`Self::partition`]
    /// (same `hits` / `slot_hits` accounting) and additionally:
    /// * increments `session_dedup[e]` and `recent_ewma[e]` at most once per
    ///   expert within each dedup window (`window_elems` entries, defaulting
    ///   to the whole `ids` slice = one verify step), and
    /// * returns `(hot_hits, total_routes, unique_cold_experts)` where
    ///   `unique_cold_experts` is the exact number of distinct cold experts
    ///   routed in this call.
    pub fn partition_step(
        &mut self,
        ids: &[i32],
        gpu_slots: &mut [i32],
        cpu_ids: &mut [i32],
    ) -> Result<(u64, u64, u64)> {
        let window = ids.len().max(1);
        self.partition_step_windowed(ids, gpu_slots, cpu_ids, window)
    }

    /// Windowed variant of [`Self::partition_step`]: `session_dedup` /
    /// `recent_ewma` deduplicate within consecutive windows of `window_elems`
    /// entries. Callers pass `n_tokens * top_k` for a verify/decode step and
    /// `6 * top_k` for prefill chunks.
    pub fn partition_step_windowed(
        &mut self,
        ids: &[i32],
        gpu_slots: &mut [i32],
        cpu_ids: &mut [i32],
        window_elems: usize,
    ) -> Result<(u64, u64, u64)> {
        ensure!(
            ids.len() == gpu_slots.len() && ids.len() == cpu_ids.len(),
            "partition buffer length mismatch"
        );
        let window = window_elems.max(1);
        let mut hot_hits = 0u64;
        let mut total = 0u64;
        let mut unique_cold = 0u64;
        // Dedup bitsets: 512 experts in a stack bitset, larger fallback Vec.
        let mut seen = [0u64; 8];
        let mut seen_large: Vec<bool> = if self.n_expert > 512 {
            vec![false; self.n_expert]
        } else {
            Vec::new()
        };
        let mut seen_cold = [0u64; 8];
        let mut seen_cold_large: Vec<bool> = if self.n_expert > 512 {
            vec![false; self.n_expert]
        } else {
            Vec::new()
        };
        for i in 0..ids.len() {
            if i > 0 && i % window == 0 {
                seen = [0u64; 8];
                if !seen_large.is_empty() {
                    seen_large.fill(false);
                }
            }
            let eid = ids[i];
            ensure!(
                eid >= 0 && (eid as usize) < self.n_expert,
                "router expert id {eid} out of range 0..{}",
                self.n_expert
            );
            let e = eid as usize;
            self.hits[e] = self.hits[e].saturating_add(1);
            let first_in_window = if e < 512 {
                let w = e >> 6;
                let b = e & 63;
                if (seen[w] >> b) & 1 == 0 {
                    seen[w] |= 1u64 << b;
                    true
                } else {
                    false
                }
            } else if !seen_large[e] {
                seen_large[e] = true;
                true
            } else {
                false
            };
            if first_in_window {
                self.session_dedup[e] += 1.0;
                self.recent_ewma[e] += 1.0;
            }
            let slot = self.expert_to_slot[e];
            if slot >= 0 {
                let s = slot as usize;
                self.slot_hits[s] = self.slot_hits[s].saturating_add(1);
                gpu_slots[i] = slot;
                cpu_ids[i] = -1;
                hot_hits += 1;
            } else {
                gpu_slots[i] = -1;
                cpu_ids[i] = eid;
                let first_cold = if e < 512 {
                    let w = e >> 6;
                    let b = e & 63;
                    if (seen_cold[w] >> b) & 1 == 0 {
                        seen_cold[w] |= 1u64 << b;
                        true
                    } else {
                        false
                    }
                } else if !seen_cold_large[e] {
                    seen_cold_large[e] = true;
                    true
                } else {
                    false
                };
                if first_cold {
                    unique_cold += 1;
                }
            }
            total += 1;
        }
        Ok((hot_hits, total, unique_cold))
    }

    /// Combined three-timescale adaptive score for expert `e`.
    pub fn expert_score(&self, e: usize) -> f32 {
        let max_session = self
            .session_dedup
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .max(1.0);
        let max_recent = self
            .recent_ewma
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            .max(1.0);
        let norm_session = self.session_dedup.get(e).copied().unwrap_or(0.0) / max_session;
        let norm_recent = self.recent_ewma.get(e).copied().unwrap_or(0.0) / max_recent;
        if self.has_prior {
            0.25 * self.prior_score.get(e).copied().unwrap_or(0.0)
                + 0.35 * norm_session
                + 0.40 * norm_recent
        } else {
            0.45 * norm_session + 0.55 * norm_recent
        }
    }

    /// Adaptive promotion under the three-timescale score with core-slot
    /// protection and 1.35x hysteresis. Returns `(victim_slot, cold_expert,
    /// gain)` or `None` when no adaptive slot should be replaced.
    pub fn pick_adaptive_promotion(&self) -> Option<(usize, usize, f32)> {
        if self.n_slots == 0 || self.n_slots >= self.n_expert || self.core_slots >= self.n_slots {
            return None;
        }
        let mut victim: Option<(usize, f32)> = None;
        for slot in self.core_slots..self.n_slots {
            let e = self.slot_to_expert[slot];
            if e < 0 {
                continue;
            }
            let score = self.expert_score(e as usize);
            if victim.map(|(_, ms)| score < ms).unwrap_or(true) {
                victim = Some((slot, score));
            }
        }
        let (victim_slot, min_score) = victim?;
        let mut best_cold: Option<(usize, f32)> = None;
        for e in 0..self.n_expert {
            if self.expert_to_slot[e] >= 0 {
                continue;
            }
            if self.session_dedup[e] < 2.0 && self.recent_ewma[e] < 1.5 {
                continue;
            }
            let score = self.expert_score(e);
            if best_cold.map(|(_, bs)| score > bs).unwrap_or(true) {
                best_cold = Some((e, score));
            }
        }
        let (best_cold_e, max_cold_score) = best_cold?;
        if max_cold_score > min_score * 1.35 + 0.05 {
            Some((victim_slot, best_cold_e, max_cold_score - min_score))
        } else {
            None
        }
    }

    /// Decay the recent-timescale EWMA by `* 0.90` (called every 8 verify
    /// steps).
    pub fn decay_recent(&mut self) {
        for v in &mut self.recent_ewma {
            *v *= 0.90;
        }
    }

    /// Pick `(slot, cold_expert)` to promote under LFU-with-decay. Returns
    /// `None` when no cold expert has strictly out-hit the coldest slot.
    pub fn pick_promotion(&self) -> Option<(usize, usize)> {
        if self.n_slots == 0 || self.n_slots >= self.n_expert {
            return None;
        }
        let (min_slot, min_hits) = self
            .slot_hits
            .iter()
            .enumerate()
            .min_by_key(|&(s, &h)| (h, s))
            .map(|(s, &h)| (s, h))?;
        let mut best: Option<(usize, u32)> = None;
        for e in 0..self.n_expert {
            if self.expert_to_slot[e] < 0 && self.hits[e] > 0 {
                let h = self.hits[e];
                if best.map(|(_, bh)| h > bh).unwrap_or(true) {
                    best = Some((e, h));
                }
            }
        }
        let (cold_e, cold_hits) = best?;
        let threshold = if min_hits == 0 {
            0
        } else {
            min_hits.saturating_add(1)
        };
        if cold_hits > threshold {
            Some((min_slot, cold_e))
        } else {
            None
        }
    }

    /// Apply a previously chosen promotion, returning the evicted expert id.
    pub fn apply_promotion(&mut self, slot: usize, cold_e: usize) -> usize {
        let old_e = self.slot_to_expert[slot] as usize;
        if old_e < self.n_expert && old_e != cold_e {
            self.expert_to_slot[old_e] = -1;
            // Decay the evicted expert so it does not immediately thrash back in.
            self.hits[old_e] = 0;
        }
        self.slot_to_expert[slot] = cold_e as i32;
        self.expert_to_slot[cold_e] = slot as i32;
        self.slot_hits[slot] = self.hits[cold_e];
        old_e
    }

    /// Gently decay hit statistics at a conversation boundary (`reset_cache`)
    /// so a new conversation starts warm from the current slots yet can adapt
    /// immediately on its first prefill.
    pub fn decay_for_conversation_reset(&mut self) {
        for h in &mut self.hits {
            *h >>= 1;
        }
        for s in &mut self.slot_hits {
            *s = (*s).min(2);
        }
        for v in &mut self.session_dedup {
            *v = 0.0;
        }
        for v in &mut self.recent_ewma {
            *v *= 0.25;
        }
    }
}

/// GPU-resident per-layer hot-expert VRAM cache (contiguous slot expert
/// weights + slot map / hit counters).
pub struct HotExpertLayerCache {
    pub n_slots: usize,
    pub gate: DeviceBuf,
    pub up: DeviceBuf,
    pub down: DeviceBuf,
    pub gate_dtype: GgmlType,
    pub up_dtype: GgmlType,
    pub down_dtype: GgmlType,
    pub gate_expert_bytes: usize,
    pub up_expert_bytes: usize,
    pub down_expert_bytes: usize,
    pub state: HotExpertSlotState,
}

/// Collect the byte slices of `experts` from a contiguous stacked CPU expert
/// tensor, validating each `[expert * expert_bytes, (expert+1) * expert_bytes)`
/// range.
fn expert_slices<'a>(
    tensor: &'a CpuTensor,
    experts: &[usize],
    expert_bytes: usize,
    what: &str,
) -> Result<Vec<&'a [u8]>> {
    let bytes = tensor.as_slice()?;
    let mut out = Vec::with_capacity(experts.len());
    for &expert in experts {
        let off = expert
            .checked_mul(expert_bytes)
            .ok_or_else(|| anyhow!("{what}: expert offset overflow"))?;
        let end = off
            .checked_add(expert_bytes)
            .ok_or_else(|| anyhow!("{what}: expert end overflow"))?;
        ensure!(
            end <= bytes.len(),
            "{what}: expert {expert} range {off}..{end} exceeds tensor bytes {}",
            bytes.len()
        );
        out.push(&bytes[off..end]);
    }
    Ok(out)
}

impl HotExpertLayerCache {
    pub fn new_from_cpu(
        n_expert: usize,
        n_slots: usize,
        cpu: &Hy41CpuExperts,
        n_latent: usize,
        n_ff_exp: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let initial: Vec<usize> = (0..n_slots).collect();
        let hits = vec![0u64; n_expert];
        Self::new_from_cpu_with_experts(
            n_expert,
            n_slots,
            &initial,
            &hits,
            cpu,
            n_latent,
            n_ff_exp,
            stream,
        )
    }

    /// Build a hot-expert layer cache with an explicit slot->expert mapping
    /// (top-profiled experts) and seeded hit counters.
    #[allow(clippy::too_many_arguments)]
    pub fn new_from_cpu_with_experts(
        n_expert: usize,
        n_slots: usize,
        initial_experts: &[usize],
        hits: &[u64],
        cpu: &Hy41CpuExperts,
        n_latent: usize,
        n_ff_exp: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let mut uploader = PinnedUploader::with_default_chunk()
            .context("allocating pinned upload staging for hot expert cache")?;
        let cache = Self::new_from_cpu_with_experts_pinned(
            n_expert,
            n_slots,
            initial_experts,
            hits,
            cpu,
            n_latent,
            n_ff_exp,
            &mut uploader,
            stream,
        )?;
        uploader.finish(stream)?;
        Ok(cache)
    }

    /// Same as [`Self::new_from_cpu_with_experts`] but reuses a caller-owned
    /// double-buffered [`PinnedUploader`] so multiple layers share one pinned
    /// staging allocation and pack several experts into each contiguous 32 MiB
    /// DMA instead of issuing one pageable copy per expert.
    #[allow(clippy::too_many_arguments)]
    pub fn new_from_cpu_with_experts_pinned(
        n_expert: usize,
        n_slots: usize,
        initial_experts: &[usize],
        hits: &[u64],
        cpu: &Hy41CpuExperts,
        n_latent: usize,
        n_ff_exp: usize,
        uploader: &mut PinnedUploader,
        stream: &CudaStream,
    ) -> Result<Self> {
        ensure!(
            initial_experts.len() == n_slots,
            "initial hot-expert map length {} != n_slots {n_slots}",
            initial_experts.len()
        );
        let state = HotExpertSlotState::new_with_experts(n_expert, initial_experts, hits)?;
        let n_elems = n_ff_exp
            .checked_mul(n_latent)
            .ok_or_else(|| anyhow!("hot expert element count overflow"))?;
        let gate_dtype = cpu.gate.dtype();
        let up_dtype = cpu.up.dtype();
        let down_dtype = cpu.down.dtype();
        let gate_expert_bytes = gate_dtype.tensor_bytes(n_elems);
        let up_expert_bytes = up_dtype.tensor_bytes(n_elems);
        let down_expert_bytes = down_dtype.tensor_bytes(n_elems);
        let gate = alloc_dev(gate_expert_bytes * n_slots, "hot cache gate")?;
        let up = alloc_dev(up_expert_bytes * n_slots, "hot cache up")?;
        let down = alloc_dev(down_expert_bytes * n_slots, "hot cache down")?;
        let mut cache = Self {
            n_slots,
            gate,
            up,
            down,
            gate_dtype,
            up_dtype,
            down_dtype,
            gate_expert_bytes,
            up_expert_bytes,
            down_expert_bytes,
            state,
        };
        // Slot `i` maps to contiguous device offsets starting at 0, so each
        // tensor's initial experts can be streamed as one packed H2D upload.
        let gate_segs =
            expert_slices(&cpu.gate, initial_experts, gate_expert_bytes, "hot gate")?;
        uploader
            .upload_segments(&mut cache.gate, 0, gate_segs, stream)
            .with_context(|| "uploading hot gate experts")?;
        let up_segs = expert_slices(&cpu.up, initial_experts, up_expert_bytes, "hot up")?;
        uploader
            .upload_segments(&mut cache.up, 0, up_segs, stream)
            .with_context(|| "uploading hot up experts")?;
        let down_segs =
            expert_slices(&cpu.down, initial_experts, down_expert_bytes, "hot down")?;
        uploader
            .upload_segments(&mut cache.down, 0, down_segs, stream)
            .with_context(|| "uploading hot down experts")?;
        Ok(cache)
    }

    pub fn vram_bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }

    /// Asynchronously copy expert `expert`'s gate/up/down matrices into `slot`.
    pub fn upload_expert(
        &mut self,
        cpu: &Hy41CpuExperts,
        expert: usize,
        slot: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        ensure!(slot < self.n_slots, "hot cache slot {slot} out of range");
        let copy_one = |dev: &mut DeviceBuf,
                        tensor: &CpuTensor,
                        expert_bytes: usize,
                        what: &str|
         -> Result<()> {
            let bytes = tensor.as_slice()?;
            let off = expert
                .checked_mul(expert_bytes)
                .ok_or_else(|| anyhow!("{what}: expert offset overflow"))?;
            let end = off
                .checked_add(expert_bytes)
                .ok_or_else(|| anyhow!("{what}: expert end overflow"))?;
            ensure!(
                end <= bytes.len(),
                "{what}: expert {expert} range {off}..{end} exceeds tensor bytes {}",
                bytes.len()
            );
            let dst_off = slot
                .checked_mul(expert_bytes)
                .ok_or_else(|| anyhow!("{what}: slot offset overflow"))?;
            dev.copy_from_host_at_on(dst_off, &bytes[off..end], stream.raw())
                .with_context(|| format!("{what}: H2D expert {expert} -> slot {slot}"))
        };
        copy_one(&mut self.gate, &cpu.gate, self.gate_expert_bytes, "hot gate")?;
        copy_one(&mut self.up, &cpu.up, self.up_expert_bytes, "hot up")?;
        copy_one(&mut self.down, &cpu.down, self.down_expert_bytes, "hot down")?;
        Ok(())
    }

    /// Asynchronously copy expert `expert`'s gate/up/down matrices into `slot`
    /// through a pinned host staging buffer (`stage`), avoiding pageable-mmap
    /// CUDA stream stalls during online promotion.
    pub fn upload_expert_pinned(
        &mut self,
        cpu: &Hy41CpuExperts,
        expert: usize,
        slot: usize,
        stage: &mut PinnedHostBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        ensure!(slot < self.n_slots, "hot cache slot {slot} out of range");
        ensure!(
            expert < self.state.n_expert,
            "hot cache expert {expert} out of range 0..{}",
            self.state.n_expert
        );
        let g = self.gate_expert_bytes;
        let u = self.up_expert_bytes;
        let d = self.down_expert_bytes;
        let total = g
            .checked_add(u)
            .and_then(|v| v.checked_add(d))
            .ok_or_else(|| anyhow!("hot cache expert byte count overflow"))?;
        ensure!(
            stage.len() >= total,
            "hot cache promote stage too small: {} < {total}",
            stage.len()
        );

        {
            let stage_slice = &mut stage.as_mut_slice()[..total];
            let mut stage_one = |tensor: &CpuTensor,
                                 expert_bytes: usize,
                                 dst_off: usize,
                                 what: &str|
             -> Result<()> {
                let bytes = tensor.as_slice()?;
                let off = expert
                    .checked_mul(expert_bytes)
                    .ok_or_else(|| anyhow!("{what}: expert offset overflow"))?;
                let end = off
                    .checked_add(expert_bytes)
                    .ok_or_else(|| anyhow!("{what}: expert end overflow"))?;
                ensure!(
                    end <= bytes.len(),
                    "{what}: expert {expert} range {off}..{end} exceeds tensor bytes {}",
                    bytes.len()
                );
                stage_slice[dst_off..dst_off + expert_bytes]
                    .copy_from_slice(&bytes[off..end]);
                Ok(())
            };
            stage_one(&cpu.gate, g, 0, "hot gate")?;
            stage_one(&cpu.up, u, g, "hot up")?;
            stage_one(&cpu.down, d, g + u, "hot down")?;
        }

        let gate_dst = slot
            .checked_mul(g)
            .ok_or_else(|| anyhow!("hot gate: slot offset overflow"))?;
        let up_dst = slot
            .checked_mul(u)
            .ok_or_else(|| anyhow!("hot up: slot offset overflow"))?;
        let down_dst = slot
            .checked_mul(d)
            .ok_or_else(|| anyhow!("hot down: slot offset overflow"))?;
        stage
            .copy_to_device_range_on(&mut self.gate, gate_dst, 0, g, stream)
            .with_context(|| format!("hot gate: pinned H2D expert {expert} -> slot {slot}"))?;
        stage
            .copy_to_device_range_on(&mut self.up, up_dst, g, u, stream)
            .with_context(|| format!("hot up: pinned H2D expert {expert} -> slot {slot}"))?;
        stage
            .copy_to_device_range_on(&mut self.down, down_dst, g + u, d, stream)
            .with_context(|| format!("hot down: pinned H2D expert {expert} -> slot {slot}"))?;
        Ok(())
    }
}

/// All GPU-resident weights for one Hy4.1 layer.
pub struct Hy41LayerWeights {
    // iHC
    pub hc_attn_fn: DeviceBuf,
    pub hc_attn_base: DeviceBuf,
    pub hc_attn_scale: DeviceBuf,
    pub hc_ffn_fn: DeviceBuf,
    pub hc_ffn_base: DeviceBuf,
    pub hc_ffn_scale: DeviceBuf,
    // Norms
    pub attn_norm: DeviceBuf,
    pub post_attention_norm: DeviceBuf,
    pub ffn_norm: DeviceBuf,
    pub post_ffw_norm: DeviceBuf,
    // MLA
    pub attn_q_a: GpuQuant,
    pub attn_q_a_norm: DeviceBuf,
    pub attn_q_b: GpuQuant,
    pub attn_kv_a_mqa: GpuQuant,
    pub attn_kv_a_norm: DeviceBuf,
    pub attn_k_b: GpuQuant,
    pub attn_v_b: GpuQuant,
    pub attn_sinks: DeviceBuf,
    pub attn_gate: GpuQuant,
    /// Optional stacked `[attn_q_a | attn_kv_a_mqa | attn_gate]` weight matrix
    /// (one `DeviceBuf`, zero extra VRAM; the three separate fields above are
    /// 0-byte placeholders when present).
    pub attn_qkvg: Option<GpuQuant>,
    pub attn_output: GpuQuant,
    // Optional sub-modules
    pub indexer: Option<Hy41IndexerWeights>,
    pub engram: Option<Hy41EngramWeights>,
    pub ffn_dense: Option<Hy41DenseFfn>,
    pub moe: Option<Hy41MoeWeights>,
    pub gpu_experts: Option<Hy41GpuExperts>,
    pub cpu_experts: Option<Hy41CpuExperts>,
    pub hot_experts: Option<HotExpertLayerCache>,
}

impl Hy41LayerWeights {
    fn vram_bytes(&self) -> usize {
        let mut total = self.hc_attn_fn.bytes()
            + self.hc_attn_base.bytes()
            + self.hc_attn_scale.bytes()
            + self.hc_ffn_fn.bytes()
            + self.hc_ffn_base.bytes()
            + self.hc_ffn_scale.bytes()
            + self.attn_norm.bytes()
            + self.post_attention_norm.bytes()
            + self.ffn_norm.bytes()
            + self.post_ffw_norm.bytes()
            + self.attn_q_a.bytes()
            + self.attn_q_a_norm.bytes()
            + self.attn_q_b.bytes()
            + self.attn_kv_a_mqa.bytes()
            + self.attn_kv_a_norm.bytes()
            + self.attn_k_b.bytes()
            + self.attn_v_b.bytes()
            + self.attn_sinks.bytes()
            + self.attn_gate.bytes()
            + self
                .attn_qkvg
                .as_ref()
                .map(|q| q.bytes())
                .unwrap_or(0)
            + self.attn_output.bytes();
        if let Some(ix) = &self.indexer {
            total += ix.vram_bytes();
        }
        if let Some(en) = &self.engram {
            total += en.vram_bytes();
        }
        if let Some(ffn) = &self.ffn_dense {
            total += ffn.vram_bytes();
        }
        if let Some(moe) = &self.moe {
            total += moe.vram_bytes();
        }
        if let Some(ex) = &self.gpu_experts {
            total += ex.vram_bytes();
        }
        if let Some(hot) = &self.hot_experts {
            total += hot.vram_bytes();
        }
        total
    }
}

/// Raw component bundle used by [`Hy41Model::from_raw_for_test`].
pub struct Hy41RawParts {
    /// CPU-resident token embedding table (zero-copy GGUF view in production).
    pub tok_embd_cpu: CpuTensor,
    pub output_hc_fn: DeviceBuf,
    pub output_hc_base: DeviceBuf,
    pub output_hc_scale: DeviceBuf,
    pub output_norm: DeviceBuf,
    pub output_weight: DeviceBuf,
    pub output_weight_dtype: GgmlType,
    pub layers: Vec<Hy41LayerWeights>,
    pub engram_table: Option<EngramTable>,
}

struct Hy41IndexerCache {
    lid_cache: DeviceBuf,
    pool_k_cache: DeviceBuf,
    pool_built_count: usize,
}

// ---------------------------------------------------------------------------
// Size planning helpers
// ---------------------------------------------------------------------------

fn mul_bytes(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow!("byte size overflow for {what}"))
}

fn alloc_dev(bytes: usize, what: &str) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what} ({bytes} bytes)"))
}

const MOE_D2H_ALIGN: usize = 16;

fn align_up_moe_d2h(n: usize) -> usize {
    (n + (MOE_D2H_ALIGN - 1)) & !(MOE_D2H_ALIGN - 1)
}

/// Contiguous D2H pack layout for `n_tokens` MoE rows:
/// `routed_in_f32` at offset `0`, `moe_ids` at `off_ids`, `moe_weights` at
/// `off_w`, total size `total_bytes`. All section starts are 16-byte aligned
/// so the single packed copy can be sliced into non-owning `DeviceBuf` views.
fn moe_d2h_pack_layout(n_tokens: usize, n_latent: usize, top_k: usize) -> (usize, usize, usize) {
    let routed_bytes = n_tokens * n_latent * 4;
    let sel_bytes = n_tokens * top_k * 4;
    let off_ids = align_up_moe_d2h(routed_bytes);
    let off_w = off_ids + align_up_moe_d2h(sel_bytes);
    (off_ids, off_w, off_w + sel_bytes)
}

/// Split the contiguous MoE host pack buffer into disjoint mutable id and
/// weight slices. Used only when a cold-tail cap rewrites both in place.
fn pack_ids_weights_mut(
    pack: &mut PinnedHostBuf,
    ids_byte_off: usize,
    weights_byte_off: usize,
    sel_elems: usize,
) -> (&mut [i32], &mut [f32]) {
    let sel_bytes = sel_elems * 4;
    debug_assert_eq!(ids_byte_off % 4, 0);
    debug_assert_eq!(weights_byte_off % 4, 0);
    debug_assert!(ids_byte_off + sel_bytes <= weights_byte_off);
    debug_assert!(weights_byte_off + sel_bytes <= pack.len());
    let base = pack.as_mut_ptr();
    // SAFETY: both ranges are 4-byte aligned, in bounds, and disjoint (the id
    // range ends at or before the weight range starts).
    unsafe {
        let ids = std::slice::from_raw_parts_mut(base.add(ids_byte_off) as *mut i32, sel_elems);
        let weights =
            std::slice::from_raw_parts_mut(base.add(weights_byte_off) as *mut f32, sel_elems);
        (ids, weights)
    }
}

/// Reinterpret a pinned host buffer as mutable `u16` elements (for F16 token
/// embeddings). Pinned allocations are at least 16-byte aligned on CUDA and
/// system allocators normally return aligned pointers on host builds.
fn pinned_u16_mut_slice(buf: &mut PinnedHostBuf) -> &mut [u16] {
    let len = buf.len() / 2;
    let ptr = buf.as_mut_ptr() as *mut u16;
    debug_assert_eq!(
        ptr as usize % std::mem::align_of::<u16>(),
        0,
        "pinned host buffer is not 2-byte aligned"
    );
    // SAFETY: pointer is valid for `buf.len()` bytes and `len` u16 elements
    // fit exactly within the allocation.
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}

/// LM-head projection `y[m, n_vocab] = x_f16[m, n_embd] @ output_weight^T`.
#[allow(clippy::too_many_arguments)]
/// Compute the three attention input projections (`attn_q_a`, `attn_kv_a_mqa`,
/// `attn_gate`) from `ws.cur_f16`. Uses the stacked `attn_qkvg` weight (one
/// GEMM + one split kernel) when available, otherwise falls back to three
/// separate quantized GEMMs.
#[allow(clippy::too_many_arguments)]
fn launch_attn_qkvg(
    cublas: &CublasHandle,
    layer: &Hy41LayerWeights,
    ws: &mut Hy41Workspace,
    n_tokens: usize,
    n_embd: usize,
    q_lora_rank: usize,
    kv_tot: usize,
    gate_dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    let Hy41Workspace {
        cur_f16,
        qkvg_f16,
        q_a_f16,
        kv_cmpr_pe_f16,
        attn_gate_f16,
        scratch_f16,
        ..
    } = ws;
    if let Some(qkvg) = &layer.attn_qkvg {
        linear_quant_f16(
            cublas,
            &qkvg.buf,
            qkvg.dtype,
            cur_f16,
            qkvg_f16,
            scratch_f16,
            n_tokens,
            q_lora_rank + kv_tot + gate_dim,
            n_embd,
            stream,
        )
        .context("attn_qkvg linear")?;
        hy41_split_qkvg_f16(
            qkvg_f16,
            q_a_f16,
            kv_cmpr_pe_f16,
            attn_gate_f16,
            n_tokens,
            q_lora_rank,
            kv_tot,
            gate_dim,
            stream,
        )
        .context("attn_qkvg split")?;
    } else {
        linear_quant_f16(
            cublas,
            &layer.attn_q_a.buf,
            layer.attn_q_a.dtype,
            cur_f16,
            q_a_f16,
            scratch_f16,
            n_tokens,
            q_lora_rank,
            n_embd,
            stream,
        )
        .context("attn_q_a")?;
        linear_quant_f16(
            cublas,
            &layer.attn_kv_a_mqa.buf,
            layer.attn_kv_a_mqa.dtype,
            cur_f16,
            kv_cmpr_pe_f16,
            scratch_f16,
            n_tokens,
            kv_tot,
            n_embd,
            stream,
        )
        .context("attn_kv_a_mqa")?;
        linear_quant_f16(
            cublas,
            &layer.attn_gate.buf,
            layer.attn_gate.dtype,
            cur_f16,
            attn_gate_f16,
            scratch_f16,
            n_tokens,
            gate_dim,
            n_embd,
            stream,
        )
        .context("attn_gate")?;
    }
    Ok(())
}

fn output_projection(
    output_weight: &DeviceBuf,
    output_weight_dtype: GgmlType,
    cublas: &CublasHandle,
    x_f16: &DeviceBuf,
    y_f32: &mut DeviceBuf,
    scratch_f16: &mut DeviceBuf,
    m: usize,
    n_vocab: usize,
    n_embd: usize,
    stream: &CudaStream,
) -> Result<()> {
    match output_weight_dtype {
        GgmlType::Bf16 => {
            hy41_bf16_linear_f32(output_weight, x_f16, y_f32, m, n_vocab, n_embd, stream)
                .context("output projection (bf16)")?
        }
        GgmlType::F32 => {
            hy41_f32_linear_f32(output_weight, x_f16, y_f32, m, n_vocab, n_embd, stream)
                .context("output projection (f32)")?
        }
        dt => linear_quant_f32(
            cublas,
            output_weight,
            dt,
            x_f16,
            y_f32,
            scratch_f16,
            m,
            n_vocab,
            n_embd,
            stream,
        )
        .context("output projection")?,
    }
    Ok(())
}

fn validate_ctx(cfg: &Hy41Config, max_ctx: usize) -> Result<()> {
    ensure!(max_ctx > 0, "max_ctx must be > 0");
    ensure!(cfg.n_layer > 0, "model has no layers");
    ensure!(cfg.n_embd > 0, "n_embd must be > 0");
    ensure!(cfg.hc_mult > 0, "hc_mult must be > 0");
    ensure!(cfg.q_lora_rank > 0, "q_lora_rank must be > 0");
    ensure!(cfg.kv_lora_rank > 0, "kv_lora_rank must be > 0");
    ensure!(cfg.qk_rope_head_dim % 2 == 0, "qk_rope_head_dim must be even");
    ensure!(cfg.v_head_dim > 0, "v_head_dim must be > 0");
    ensure!(cfg.n_vocab > 0, "n_vocab must be > 0");
    Ok(())
}

fn swa_cache_cap(cfg: &Hy41Config, ubatch_max: usize) -> usize {
    let want = cfg.swa_window.saturating_add(ubatch_max).max(1);
    want.min(cfg.max_ctx.max(1)).max(1)
}

fn layer_cache_cap(cfg: &Hy41Config, layer: usize, ubatch_max: usize) -> usize {
    if cfg.is_swa(layer) {
        swa_cache_cap(cfg, ubatch_max)
    } else {
        cfg.max_ctx.max(1)
    }
}

fn kv_cache_bytes(cfg: &Hy41Config, ubatch_max: usize) -> Result<usize> {
    let kv_row = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let mut total = 0usize;
    for l in 0..cfg.n_layer {
        let cap = layer_cache_cap(cfg, l, ubatch_max);
        total += mul_bytes(cap * kv_row, 2, "kv cache")?;
    }
    Ok(total)
}

fn max_pools_for(cfg: &Hy41Config) -> usize {
    let kpool = cfg.indexer_kpool.max(1);
    (cfg.max_ctx / kpool).max(1)
}

fn n_sel_pools_for(cfg: &Hy41Config) -> usize {
    let kpool = cfg.indexer_kpool.max(1);
    (cfg.indexer_top_k / kpool).max(1)
}

fn indexer_cache_bytes(cfg: &Hy41Config, ubatch_max: usize) -> Result<usize> {
    let _ = ubatch_max;
    let idx_dim = cfg.indexer_head_dim;
    let max_pools = max_pools_for(cfg);
    let lid_bytes = mul_bytes(cfg.max_ctx * (2 * idx_dim), 2, "lid cache")?;
    let pool_bytes = mul_bytes(max_pools * idx_dim, 2, "pool_k cache")?;
    let mut total = 0usize;
    for l in 0..cfg.n_layer {
        if cfg.has_indexer(l) {
            total += lid_bytes + pool_bytes;
        }
    }
    Ok(total)
}

fn scratch_bytes_for_hy41(cfg: &Hy41Config, ubatch: usize) -> usize {
    let cap_mib = if ubatch <= 256 {
        16usize
    } else if ubatch <= 512 {
        24usize
    } else {
        64usize
    };
    let scaled = (cap_mib << 20).saturating_mul(cfg.n_embd.max(1)) / 6656;
    let clamped = scaled.clamp(4 << 20, cap_mib << 20);
    (clamped + (1 << 20) - 1) & !((1 << 20) - 1)
}

#[derive(Clone, Copy)]
struct WorkspaceSizes {
    token_ids: usize,
    positions: usize,
    seq_ids: usize,
    tok_embd_dev: usize,
    x_streams: usize,
    cur_f16: usize,
    post_f32: usize,
    qkvg_f16: usize,
    q_a_f16: usize,
    qr_f16: usize,
    q_raw_f16: usize,
    q_full_f16: usize,
    kv_cmpr_pe_f16: usize,
    attn_latent_f16: usize,
    attn_v_f16: usize,
    attn_gate_f16: usize,
    gated_f16: usize,
    attn_out_f16: usize,
    ffn_gate_f16: usize,
    ffn_up_f16: usize,
    ffn_act_f16: usize,
    ffn_out_f16: usize,
    branch_a_f16: usize,
    branch_b_f16: usize,
    routed_in_f16: usize,
    routed_out_f16: usize,
    routed_in_f32: usize,
    routed_out_f32: usize,
    moe_ids: usize,
    moe_weights: usize,
    expert_scratch_f32: usize,
    routed_in_host: usize,
    moe_ids_host: usize,
    moe_weights_host: usize,
    routed_out_host: usize,
    iq_raw_f16: usize,
    ik_raw_f16: usize,
    iq_rot_f32: usize,
    idx_weights_f32: usize,
    selected_pools: usize,
    scratch_scores_f32: usize,
    scratch_scores_rows: usize,
    engram_rows_f32: usize,
    engram_valid_f32: usize,
    engram_r_f16: usize,
    engram_kv_f16: usize,
    engram_rows_host: usize,
    engram_valid_host: usize,
    head_normed_f16: usize,
    logits_f32: usize,
    argmax_token: usize,
    scratch_f16: usize,
    head_normed_batch_f16: usize,
    verify_logits_f32: usize,
    argmax_batch: usize,
    moe_slot_ids: usize,
    moe_slot_ids_host: usize,
}

impl WorkspaceSizes {
    fn compute(cfg: &Hy41Config, ubatch: usize) -> Result<Self> {
        let n_embd = cfg.n_embd;
        let hc = cfg.hc_mult;
        let max_head = cfg.n_head.iter().copied().max().unwrap_or(1).max(1);
        let qk_tot = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let kv_tot = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let ffn_dim = cfg
            .n_ff_dense
            .max(cfg.n_ff_exp)
            .max(cfg.n_expert_latent)
            .max(1);
        let top_k = cfg.n_expert_used.max(1);
        let n_latent = cfg.n_expert_latent.max(1);
        let idx_head = cfg.indexer_n_head.max(1);
        let idx_dim = cfg.indexer_head_dim.max(1);
        let max_pools = max_pools_for(cfg);
        let n_sel = n_sel_pools_for(cfg);
        let score_row_bytes = mul_bytes(max_pools, 4, "indexer score row")?;
        let scratch_rows = (INDEXER_SCORE_SCRATCH_BUDGET / score_row_bytes.max(1))
            .clamp(1, ubatch.max(1));
        let n_cols = cfg.engram_n_cols();
        let has_engram = !cfg.engram_layers.is_empty() && n_cols > 0;
        let engram_head_dim = cfg.engram_head_dim;
        let engram_rows = if has_engram {
            mul_bytes(ubatch * n_cols * engram_head_dim, 4, "engram rows")?
        } else {
            0
        };
        let engram_valid = if has_engram {
            mul_bytes(ubatch * n_cols, 4, "engram valid")?
        } else {
            0
        };
        let engram_r = if has_engram {
            mul_bytes(ubatch * n_cols * engram_head_dim, 2, "engram r")?
        } else {
            0
        };
        let engram_kv = if has_engram {
            mul_bytes(ubatch * (hc + 1) * n_embd, 2, "engram kv")?
        } else {
            0
        };
        Ok(Self {
            token_ids: mul_bytes(ubatch, 4, "token_ids")?,
            positions: mul_bytes(ubatch, 4, "positions")?,
            seq_ids: mul_bytes(ubatch, 4, "seq_ids")?,
            tok_embd_dev: mul_bytes(ubatch * n_embd, 2, "tok_embd_dev")?,
            x_streams: mul_bytes(ubatch * hc * n_embd, 4, "x_streams")?,
            cur_f16: mul_bytes(ubatch * n_embd, 2, "cur_f16")?,
            post_f32: mul_bytes(ubatch * hc, 4, "post_f32")?,
            qkvg_f16: mul_bytes(
                ubatch * (cfg.q_lora_rank + kv_tot + max_head * cfg.v_head_dim),
                2,
                "qkvg_f16",
            )?,
            q_a_f16: mul_bytes(ubatch * cfg.q_lora_rank, 2, "q_a_f16")?,
            qr_f16: mul_bytes(ubatch * cfg.q_lora_rank, 2, "qr_f16")?,
            q_raw_f16: mul_bytes(ubatch * max_head * qk_tot, 2, "q_raw_f16")?,
            q_full_f16: mul_bytes(ubatch * max_head * kv_tot, 2, "q_full_f16")?,
            kv_cmpr_pe_f16: mul_bytes(ubatch * kv_tot, 2, "kv_cmpr_pe_f16")?,
            attn_latent_f16: mul_bytes(ubatch * max_head * cfg.kv_lora_rank, 2, "attn_latent")?,
            attn_v_f16: mul_bytes(ubatch * max_head * cfg.v_head_dim, 2, "attn_v")?,
            attn_gate_f16: mul_bytes(ubatch * max_head * cfg.v_head_dim, 2, "attn_gate")?,
            gated_f16: mul_bytes(ubatch * max_head * cfg.v_head_dim, 2, "gated")?,
            attn_out_f16: mul_bytes(ubatch * n_embd, 2, "attn_out")?,
            ffn_gate_f16: mul_bytes(ubatch * ffn_dim, 2, "ffn_gate")?,
            ffn_up_f16: mul_bytes(ubatch * ffn_dim, 2, "ffn_up")?,
            ffn_act_f16: mul_bytes(ubatch * ffn_dim, 2, "ffn_act")?,
            ffn_out_f16: mul_bytes(ubatch * n_embd, 2, "ffn_out")?,
            branch_a_f16: mul_bytes(ubatch * n_embd, 2, "branch_a")?,
            branch_b_f16: mul_bytes(ubatch * n_embd, 2, "branch_b")?,
            routed_in_f16: mul_bytes(ubatch * n_latent, 2, "routed_in_f16")?,
            routed_out_f16: mul_bytes(ubatch * n_latent, 2, "routed_out_f16")?,
            routed_in_f32: mul_bytes(ubatch * n_latent, 4, "routed_in_f32")?,
            routed_out_f32: mul_bytes(ubatch * n_latent, 4, "routed_out_f32")?,
            moe_ids: mul_bytes(ubatch * top_k, 4, "moe_ids")?,
            moe_weights: mul_bytes(ubatch * top_k, 4, "moe_weights")?,
            expert_scratch_f32: mul_bytes(
                ubatch * top_k * cfg.n_ff_exp.max(1),
                4,
                "expert_scratch_f32",
            )?,
            routed_in_host: mul_bytes(ubatch * n_latent, 4, "routed_in_host")?,
            moe_ids_host: mul_bytes(ubatch * top_k, 4, "moe_ids_host")?,
            moe_weights_host: mul_bytes(ubatch * top_k, 4, "moe_weights_host")?,
            routed_out_host: mul_bytes(ubatch * n_latent, 4, "routed_out_host")?,
            iq_raw_f16: mul_bytes(ubatch * idx_head * idx_dim, 2, "iq_raw_f16")?,
            ik_raw_f16: mul_bytes(ubatch * idx_dim, 2, "ik_raw_f16")?,
            iq_rot_f32: mul_bytes(ubatch * idx_head * idx_dim, 4, "iq_rot_f32")?,
            idx_weights_f32: mul_bytes(ubatch * idx_head, 4, "idx_weights_f32")?,
            selected_pools: mul_bytes(ubatch * n_sel, 4, "selected_pools")?,
            scratch_scores_f32: mul_bytes(scratch_rows * max_pools, 4, "scratch_scores_f32")?,
            scratch_scores_rows: scratch_rows,
            engram_rows_f32: engram_rows,
            engram_valid_f32: engram_valid,
            engram_r_f16: engram_r,
            engram_kv_f16: engram_kv,
            engram_rows_host: engram_rows,
            engram_valid_host: engram_valid,
            head_normed_f16: mul_bytes(n_embd, 2, "head_normed")?,
            logits_f32: mul_bytes(cfg.n_vocab, 4, "logits")?,
            argmax_token: 4,
            scratch_f16: scratch_bytes_for_hy41(cfg, ubatch),
            head_normed_batch_f16: mul_bytes(MAX_VERIFY_ROWS * n_embd, 2, "head_normed_batch")?,
            verify_logits_f32: mul_bytes(MAX_VERIFY_ROWS * cfg.n_vocab, 4, "verify_logits")?,
            argmax_batch: mul_bytes(MAX_VERIFY_ROWS, 4, "argmax_batch")?,
            moe_slot_ids: mul_bytes(ubatch * top_k, 4, "moe_slot_ids")?,
            moe_slot_ids_host: mul_bytes(ubatch * top_k, 4, "moe_slot_ids_host")?,
        })
    }

}

fn alloc_two_dev(bytes: usize, what: &str) -> Result<[DeviceBuf; 2]> {
    Ok([alloc_dev(bytes, what)?, alloc_dev(bytes, what)?])
}

fn pinned_two(bytes: usize, what: &str) -> Result<[PinnedHostBuf; 2]> {
    let a = PinnedHostBuf::new(bytes).with_context(|| format!("allocating {what} host buffer"))?;
    let b = PinnedHostBuf::new(bytes).with_context(|| format!("allocating {what} host buffer"))?;
    Ok([a, b])
}

/// Double-buffered tiny DualPipe workspace for `M = 4..=8` verification:
/// two microbatches of at most [`DUALPIPE_MAX_MB_TOKENS`] tokens each survive
/// across the overlapping CPU-MoE window (< 2 MiB total VRAM).
struct DualPipeWs {
    x_streams: [DeviceBuf; 2],
    positions: [DeviceBuf; 2],
    post_f32: [DeviceBuf; 2],
    shexp_out_f16: [DeviceBuf; 2],
    routed_in_f16: [DeviceBuf; 2],
    routed_in_host: [PinnedHostBuf; 2],
    moe_ids: [DeviceBuf; 2],
    moe_weights: [DeviceBuf; 2],
    moe_slot_ids: [DeviceBuf; 2],
    moe_ids_host: [PinnedHostBuf; 2],
    moe_weights_host: [PinnedHostBuf; 2],
    moe_slot_ids_host: [PinnedHostBuf; 2],
    routed_out_host: [PinnedHostBuf; 2],
    routed_out_f32: [DeviceBuf; 2],
    routed_out_f16: [DeviceBuf; 2],
    selected_pools: [DeviceBuf; 2],
    ev_pre: [CudaEvent; 2],
}

impl DualPipeWs {
    fn new(cfg: &Hy41Config) -> Result<Self> {
        let max_mb = DUALPIPE_MAX_MB_TOKENS.max(1);
        let n_embd = cfg.n_embd;
        let hc = cfg.hc_mult;
        let top_k = cfg.n_expert_used.max(1);
        let n_latent = cfg.n_expert_latent.max(1);
        let n_sel = n_sel_pools_for(cfg);
        let x_bytes = mul_bytes(max_mb * hc * n_embd, 4, "dualpipe x_streams")?;
        let pos_bytes = mul_bytes(max_mb, 4, "dualpipe positions")?;
        let post_bytes = mul_bytes(max_mb * hc, 4, "dualpipe post_f32")?;
        let shexp_bytes = mul_bytes(max_mb * n_embd, 2, "dualpipe shexp_out")?;
        let rin_dev_bytes = mul_bytes(max_mb * n_latent, 2, "dualpipe routed_in_f16")?;
        let rin_host_bytes = mul_bytes(max_mb * n_latent, 4, "dualpipe routed_in_host")?;
        let sel_bytes = mul_bytes(max_mb * top_k, 4, "dualpipe moe selections")?;
        let rout_host_bytes = mul_bytes(max_mb * n_latent, 4, "dualpipe routed_out_host")?;
        let rout_f32_bytes = mul_bytes(max_mb * n_latent, 4, "dualpipe routed_out_f32")?;
        let rout_f16_bytes = mul_bytes(max_mb * n_latent, 2, "dualpipe routed_out_f16")?;
        let pools_bytes = mul_bytes(max_mb * n_sel, 4, "dualpipe selected_pools")?;
        Ok(Self {
            x_streams: alloc_two_dev(x_bytes, "dualpipe x_streams")?,
            positions: alloc_two_dev(pos_bytes, "dualpipe positions")?,
            post_f32: alloc_two_dev(post_bytes, "dualpipe post_f32")?,
            shexp_out_f16: alloc_two_dev(shexp_bytes, "dualpipe shexp_out_f16")?,
            routed_in_f16: alloc_two_dev(rin_dev_bytes, "dualpipe routed_in_f16")?,
            routed_in_host: pinned_two(rin_host_bytes, "dualpipe routed_in")?,
            moe_ids: alloc_two_dev(sel_bytes, "dualpipe moe_ids")?,
            moe_weights: alloc_two_dev(sel_bytes, "dualpipe moe_weights")?,
            moe_slot_ids: alloc_two_dev(sel_bytes, "dualpipe moe_slot_ids")?,
            moe_ids_host: pinned_two(sel_bytes, "dualpipe moe_ids")?,
            moe_weights_host: pinned_two(sel_bytes, "dualpipe moe_weights")?,
            moe_slot_ids_host: pinned_two(sel_bytes, "dualpipe moe_slot_ids")?,
            routed_out_host: pinned_two(rout_host_bytes, "dualpipe routed_out")?,
            routed_out_f32: alloc_two_dev(rout_f32_bytes, "dualpipe routed_out_f32")?,
            routed_out_f16: alloc_two_dev(rout_f16_bytes, "dualpipe routed_out_f16")?,
            selected_pools: alloc_two_dev(pools_bytes, "dualpipe selected_pools")?,
            ev_pre: [CudaEvent::new()?, CudaEvent::new()?],
        })
    }
}

/// Per-microbatch hot/cold partition result used by the DualPipe schedule.
/// Cold expert ids live in `ws.cpu_ids_scratch[mb * stride ..]` (zero per-layer
/// heap allocation).
struct DpPrep {
    mb: usize,
    any_gpu: bool,
    any_cpu: bool,
}

struct Hy41Workspace {
    token_ids: DeviceBuf,
    positions: DeviceBuf,
    seq_ids_dev: DeviceBuf,
    tok_embd_dev: DeviceBuf,
    tok_embd_host: PinnedHostBuf,
    promote_stage: PinnedHostBuf,
    token_ids_host: PinnedHostBuf,
    positions_host: PinnedHostBuf,
    x_streams: DeviceBuf,
    cur_f16: DeviceBuf,
    post_f32: DeviceBuf,
    qkvg_f16: DeviceBuf,
    q_a_f16: DeviceBuf,
    qr_f16: DeviceBuf,
    q_raw_f16: DeviceBuf,
    q_full_f16: DeviceBuf,
    kv_cmpr_pe_f16: DeviceBuf,
    attn_latent_f16: DeviceBuf,
    attn_v_f16: DeviceBuf,
    attn_gate_f16: DeviceBuf,
    gated_f16: DeviceBuf,
    attn_out_f16: DeviceBuf,
    ffn_gate_f16: DeviceBuf,
    ffn_up_f16: DeviceBuf,
    ffn_act_f16: DeviceBuf,
    ffn_out_f16: DeviceBuf,
    branch_a_f16: DeviceBuf,
    branch_b_f16: DeviceBuf,
    routed_in_f16: DeviceBuf,
    routed_out_f16: DeviceBuf,
    routed_in_f32: DeviceBuf,
    routed_out_f32: DeviceBuf,
    moe_ids: DeviceBuf,
    moe_weights: DeviceBuf,
    expert_scratch_f32: DeviceBuf,
    routed_in_host: PinnedHostBuf,
    moe_ids_host: PinnedHostBuf,
    moe_weights_host: PinnedHostBuf,
    /// Contiguous D2H pack buffer (`routed_in_f32 | moe_ids | moe_weights`)
    /// for `n_tokens <= MAX_VERIFY_ROWS`. A single captured `cudaMemcpyAsync`
    /// transfers all three tensors at the tail of each pre-MoE CUDA Graph.
    moe_d2h_pack_dev: DeviceBuf,
    moe_d2h_pack_host: PinnedHostBuf,
    routed_out_host: PinnedHostBuf,
    iq_raw_f16: DeviceBuf,
    ik_raw_f16: DeviceBuf,
    iq_rot_f32: DeviceBuf,
    idx_weights_f32: DeviceBuf,
    selected_pools: DeviceBuf,
    scratch_scores_f32: DeviceBuf,
    scratch_scores_rows: usize,
    engram_rows_f32: DeviceBuf,
    engram_valid_f32: DeviceBuf,
    engram_r_f16: DeviceBuf,
    engram_kv_f16: DeviceBuf,
    engram_rows_host: PinnedHostBuf,
    engram_valid_host: PinnedHostBuf,
    head_normed_f16: DeviceBuf,
    logits_f32: DeviceBuf,
    argmax_token: DeviceBuf,
    scratch_f16: DeviceBuf,
    head_normed_batch_f16: DeviceBuf,
    verify_logits_f32: DeviceBuf,
    argmax_batch: DeviceBuf,
    /// Per-row GPU top-k ids/vals for sampled speculative verification
    /// (`MAX_VERIFY_ROWS * VERIFY_TOPK_MAX` i32/f32 elements each).
    verify_topk_ids: DeviceBuf,
    verify_topk_vals: DeviceBuf,
    verify_topk_ids_host: PinnedHostBuf,
    verify_topk_vals_host: PinnedHostBuf,
    /// Per-token interleaved M-RoPE `(t, y, x)` positions `[ubatch, 3]` i32.
    mrope_pos_dev: DeviceBuf,
    /// Per-pool M-RoPE positions indexed by global pool index `g` `[max_pools+1, 3]` i32.
    pool_mrope_pos_dev: DeviceBuf,
    moe_slot_ids: DeviceBuf,
    moe_slot_ids_host: PinnedHostBuf,
    /// Persistent hot/cold partition scratch (`[2][ubatch * top_k]` i32) reused
    /// across every MoE layer so the hot path performs zero per-layer heap
    /// allocation. Slot 0 serves the single-batch path, slots 0/1 the two
    /// DualPipe microbatches.
    cpu_ids_scratch: Vec<i32>,
}

impl Hy41Workspace {
    fn new(cfg: &Hy41Config, ubatch: usize, promote_stage_bytes: usize) -> Result<Self> {
        let s = WorkspaceSizes::compute(cfg, ubatch)?;
        let mut seq_ids_bytes = vec![0u8; s.seq_ids];
        for (i, chunk) in seq_ids_bytes.chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&(i as i32).to_le_bytes());
        }
        let seq_ids_dev = DeviceBuf::from_slice(&seq_ids_bytes)
            .context("initializing seq_ids device buffer")?;
        let (_, _, moe_pack_bytes) = moe_d2h_pack_layout(
            MAX_VERIFY_ROWS,
            cfg.n_expert_latent.max(1),
            cfg.n_expert_used.max(1),
        );
        let verify_topk_bytes = mul_bytes(
            MAX_VERIFY_ROWS * VERIFY_TOPK_MAX,
            4,
            "verify_topk staging",
        )?;
        let mrope_pos_bytes = mul_bytes(ubatch.max(1) * 3, 4, "mrope_pos_dev")?;
        let max_pools_plus_one = max_pools_for(cfg).saturating_add(1);
        let pool_mrope_pos_bytes =
            mul_bytes(max_pools_plus_one * 3, 4, "pool_mrope_pos_dev")?;
        Ok(Self {
            token_ids: alloc_dev(s.token_ids, "token_ids")?,
            positions: alloc_dev(s.positions, "positions")?,
            seq_ids_dev,
            tok_embd_dev: alloc_dev(s.tok_embd_dev, "tok_embd_dev")?,
            tok_embd_host: PinnedHostBuf::new(s.tok_embd_dev)
                .context("allocating pinned tok_embd host buffer")?,
            promote_stage: PinnedHostBuf::new(promote_stage_bytes)
                .context("allocating pinned hot-expert promote stage")?,
            token_ids_host: PinnedHostBuf::new(s.token_ids)
                .context("allocating pinned token_ids host buffer")?,
            positions_host: PinnedHostBuf::new(s.positions)
                .context("allocating pinned positions host buffer")?,
            x_streams: alloc_dev(s.x_streams, "x_streams")?,
            cur_f16: alloc_dev(s.cur_f16, "cur_f16")?,
            post_f32: alloc_dev(s.post_f32, "post_f32")?,
            qkvg_f16: alloc_dev(s.qkvg_f16, "qkvg_f16")?,
            q_a_f16: alloc_dev(s.q_a_f16, "q_a_f16")?,
            qr_f16: alloc_dev(s.qr_f16, "qr_f16")?,
            q_raw_f16: alloc_dev(s.q_raw_f16, "q_raw_f16")?,
            q_full_f16: alloc_dev(s.q_full_f16, "q_full_f16")?,
            kv_cmpr_pe_f16: alloc_dev(s.kv_cmpr_pe_f16, "kv_cmpr_pe_f16")?,
            attn_latent_f16: alloc_dev(s.attn_latent_f16, "attn_latent_f16")?,
            attn_v_f16: alloc_dev(s.attn_v_f16, "attn_v_f16")?,
            attn_gate_f16: alloc_dev(s.attn_gate_f16, "attn_gate_f16")?,
            gated_f16: alloc_dev(s.gated_f16, "gated_f16")?,
            attn_out_f16: alloc_dev(s.attn_out_f16, "attn_out_f16")?,
            ffn_gate_f16: alloc_dev(s.ffn_gate_f16, "ffn_gate_f16")?,
            ffn_up_f16: alloc_dev(s.ffn_up_f16, "ffn_up_f16")?,
            ffn_act_f16: alloc_dev(s.ffn_act_f16, "ffn_act_f16")?,
            ffn_out_f16: alloc_dev(s.ffn_out_f16, "ffn_out_f16")?,
            branch_a_f16: alloc_dev(s.branch_a_f16, "branch_a_f16")?,
            branch_b_f16: alloc_dev(s.branch_b_f16, "branch_b_f16")?,
            routed_in_f16: alloc_dev(s.routed_in_f16, "routed_in_f16")?,
            routed_out_f16: alloc_dev(s.routed_out_f16, "routed_out_f16")?,
            routed_in_f32: alloc_dev(s.routed_in_f32, "routed_in_f32")?,
            routed_out_f32: alloc_dev(s.routed_out_f32, "routed_out_f32")?,
            moe_ids: alloc_dev(s.moe_ids, "moe_ids")?,
            moe_weights: alloc_dev(s.moe_weights, "moe_weights")?,
            expert_scratch_f32: alloc_dev(s.expert_scratch_f32, "expert_scratch_f32")?,
            routed_in_host: PinnedHostBuf::new(s.routed_in_host)
                .context("allocating pinned routed_in host buffer")?,
            moe_ids_host: PinnedHostBuf::new(s.moe_ids_host)
                .context("allocating pinned moe_ids host buffer")?,
            moe_weights_host: PinnedHostBuf::new(s.moe_weights_host)
                .context("allocating pinned moe_weights host buffer")?,
            moe_d2h_pack_dev: alloc_dev(moe_pack_bytes, "moe_d2h_pack_dev")?,
            moe_d2h_pack_host: PinnedHostBuf::new(moe_pack_bytes)
                .context("allocating pinned moe_d2h_pack host buffer")?,
            routed_out_host: PinnedHostBuf::new(s.routed_out_host)
                .context("allocating pinned routed_out host buffer")?,
            iq_raw_f16: alloc_dev(s.iq_raw_f16, "iq_raw_f16")?,
            ik_raw_f16: alloc_dev(s.ik_raw_f16, "ik_raw_f16")?,
            iq_rot_f32: alloc_dev(s.iq_rot_f32, "iq_rot_f32")?,
            idx_weights_f32: alloc_dev(s.idx_weights_f32, "idx_weights_f32")?,
            selected_pools: alloc_dev(s.selected_pools, "selected_pools")?,
            scratch_scores_f32: alloc_dev(s.scratch_scores_f32, "scratch_scores_f32")?,
            scratch_scores_rows: s.scratch_scores_rows,
            engram_rows_f32: alloc_dev(s.engram_rows_f32, "engram_rows_f32")?,
            engram_valid_f32: alloc_dev(s.engram_valid_f32, "engram_valid_f32")?,
            engram_r_f16: alloc_dev(s.engram_r_f16, "engram_r_f16")?,
            engram_kv_f16: alloc_dev(s.engram_kv_f16, "engram_kv_f16")?,
            engram_rows_host: PinnedHostBuf::new(s.engram_rows_host)
                .context("allocating pinned engram rows host buffer")?,
            engram_valid_host: PinnedHostBuf::new(s.engram_valid_host)
                .context("allocating pinned engram valid host buffer")?,
            head_normed_f16: alloc_dev(s.head_normed_f16, "head_normed_f16")?,
            logits_f32: alloc_dev(s.logits_f32, "logits_f32")?,
            argmax_token: alloc_dev(s.argmax_token, "argmax_token")?,
            scratch_f16: alloc_dev(s.scratch_f16, "scratch_f16")?,
            head_normed_batch_f16: alloc_dev(
                s.head_normed_batch_f16,
                "head_normed_batch_f16",
            )?,
            verify_logits_f32: alloc_dev(s.verify_logits_f32, "verify_logits_f32")?,
            argmax_batch: alloc_dev(s.argmax_batch, "argmax_batch")?,
            verify_topk_ids: alloc_dev(verify_topk_bytes, "verify_topk_ids")?,
            verify_topk_vals: alloc_dev(verify_topk_bytes, "verify_topk_vals")?,
            verify_topk_ids_host: PinnedHostBuf::new(verify_topk_bytes)
                .context("allocating pinned verify_topk_ids host buffer")?,
            verify_topk_vals_host: PinnedHostBuf::new(verify_topk_bytes)
                .context("allocating pinned verify_topk_vals host buffer")?,
            mrope_pos_dev: alloc_dev(mrope_pos_bytes, "mrope_pos_dev")?,
            pool_mrope_pos_dev: alloc_dev(pool_mrope_pos_bytes, "pool_mrope_pos_dev")?,
            moe_slot_ids: alloc_dev(s.moe_slot_ids, "moe_slot_ids")?,
            moe_slot_ids_host: PinnedHostBuf::new(s.moe_slot_ids_host)
                .context("allocating pinned moe_slot_ids host buffer")?,
            cpu_ids_scratch: vec![
                -1i32;
                2 * ubatch.saturating_mul(cfg.n_expert_used.max(1)).max(1)
            ],
        })
    }

    fn vram_bytes(&self) -> usize {
        self.token_ids.bytes()
            + self.positions.bytes()
            + self.seq_ids_dev.bytes()
            + self.tok_embd_dev.bytes()
            + self.x_streams.bytes()
            + self.cur_f16.bytes()
            + self.post_f32.bytes()
            + self.qkvg_f16.bytes()
            + self.q_a_f16.bytes()
            + self.qr_f16.bytes()
            + self.q_raw_f16.bytes()
            + self.q_full_f16.bytes()
            + self.kv_cmpr_pe_f16.bytes()
            + self.attn_latent_f16.bytes()
            + self.attn_v_f16.bytes()
            + self.attn_gate_f16.bytes()
            + self.gated_f16.bytes()
            + self.attn_out_f16.bytes()
            + self.ffn_gate_f16.bytes()
            + self.ffn_up_f16.bytes()
            + self.ffn_act_f16.bytes()
            + self.ffn_out_f16.bytes()
            + self.branch_a_f16.bytes()
            + self.branch_b_f16.bytes()
            + self.routed_in_f16.bytes()
            + self.routed_out_f16.bytes()
            + self.routed_in_f32.bytes()
            + self.routed_out_f32.bytes()
            + self.moe_ids.bytes()
            + self.moe_weights.bytes()
            + self.moe_d2h_pack_dev.bytes()
            + self.expert_scratch_f32.bytes()
            + self.iq_raw_f16.bytes()
            + self.ik_raw_f16.bytes()
            + self.iq_rot_f32.bytes()
            + self.idx_weights_f32.bytes()
            + self.selected_pools.bytes()
            + self.scratch_scores_f32.bytes()
            + self.engram_rows_f32.bytes()
            + self.engram_valid_f32.bytes()
            + self.engram_r_f16.bytes()
            + self.engram_kv_f16.bytes()
            + self.head_normed_f16.bytes()
            + self.logits_f32.bytes()
            + self.argmax_token.bytes()
            + self.scratch_f16.bytes()
            + self.head_normed_batch_f16.bytes()
            + self.verify_logits_f32.bytes()
            + self.argmax_batch.bytes()
            + self.verify_topk_ids.bytes()
            + self.verify_topk_vals.bytes()
            + self.mrope_pos_dev.bytes()
            + self.pool_mrope_pos_dev.bytes()
            + self.moe_slot_ids.bytes()
    }
}

// ---------------------------------------------------------------------------
// GGUF loading utilities
// ---------------------------------------------------------------------------

const LINEAR_QUANT_DTYPES: [GgmlType; 3] = [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K];
const MLA_ABSORB_DTYPES: [GgmlType; 4] = [
    GgmlType::Q8_0,
    GgmlType::F16,
    GgmlType::Bf16,
    GgmlType::F32,
];
const EXPERT_DTYPES: [GgmlType; 12] = [
    GgmlType::Iq4Xs,
    GgmlType::Iq3S,
    GgmlType::Iq3Xxs,
    GgmlType::Iq2S,
    GgmlType::Iq2Xxs,
    GgmlType::Q5K,
    GgmlType::Q4K,
    GgmlType::Q6K,
    GgmlType::Q8_0,
    GgmlType::F16,
    GgmlType::Bf16,
    GgmlType::F32,
];

fn detect_dtype(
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
        "tensor {name}: no supported dtype matches {n_elems} elements / {bytes_len} bytes"
    )
}

/// Double-buffered pinned host staging uploader (2 x 32 MiB [`PinnedHostBuf`]
/// + 2 [`CudaEvent`]s) that streams large host slices to GPU memory at full
/// PCIe DMA bandwidth by overlapping CPU `memcpy` with device DMA.
///
/// Each flush records a [`CudaEvent`] on the stream right after enqueuing the
/// H2D copy; before the CPU reuses that staging buffer for a later chunk it
/// waits only for that event, so one buffer is being filled by the CPU while
/// the other is being drained by the GPU.
pub struct PinnedUploader {
    bufs: [PinnedHostBuf; 2],
    events: [CudaEvent; 2],
    pending: [bool; 2],
    cur: usize,
}

impl PinnedUploader {
    /// Default staging chunk size per buffer (32 MiB; 64 MiB total).
    pub const DEFAULT_CHUNK_BYTES: usize = 32 * 1024 * 1024;
    /// Slices at or below this size use the direct pageable copy path.
    pub const DIRECT_COPY_MAX_BYTES: usize = 256 * 1024;

    /// Allocate a double-buffered uploader with `chunk_bytes` per buffer.
    pub fn new(chunk_bytes: usize) -> Result<Self> {
        let chunk_bytes = chunk_bytes.max(1);
        let a = PinnedHostBuf::new(chunk_bytes).context("allocating pinned upload buffer 0")?;
        let b = PinnedHostBuf::new(chunk_bytes).context("allocating pinned upload buffer 1")?;
        Ok(Self {
            bufs: [a, b],
            events: [
                CudaEvent::new().context("creating pinned upload event 0")?,
                CudaEvent::new().context("creating pinned upload event 1")?,
            ],
            pending: [false, false],
            cur: 0,
        })
    }

    /// Allocate an uploader with the default 2 x 32 MiB staging buffers.
    pub fn with_default_chunk() -> Result<Self> {
        Self::new(Self::DEFAULT_CHUNK_BYTES)
    }

    /// Wait for every H2D copy enqueued by this uploader to complete on
    /// `stream`. Must be called before the uploader (and its pinned staging
    /// memory) is dropped so no in-flight DMA reads freed host memory.
    pub fn finish(&self, stream: &CudaStream) -> Result<()> {
        stream.sync()
    }

    /// Enqueue an H2D copy of `src` into `dst` at byte offset `dst_off` using
    /// the double-buffered pinned staging pipeline.
    pub fn upload_slice(
        &mut self,
        dst: &mut DeviceBuf,
        dst_off: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        self.upload_segments(dst, dst_off, std::iter::once(src), stream)
    }

    /// Enqueue an H2D copy of the concatenation of `segments` into `dst` at
    /// `dst_off`, packing multiple small source slices (e.g. hot experts) into
    /// contiguous 32 MiB DMAs.
    pub fn upload_segments<'a, I>(
        &mut self,
        dst: &mut DeviceBuf,
        dst_off: usize,
        segments: I,
        stream: &CudaStream,
    ) -> Result<()>
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let cap = self.bufs[0].len();
        let mut pos = 0usize;
        let mut staged = 0usize;
        let mut chunk_dst_off = dst_off;
        for seg in segments {
            let mut off = 0usize;
            while off < seg.len() {
                if staged == cap {
                    self.flush(dst, chunk_dst_off, staged, stream)?;
                    staged = 0;
                }
                if staged == 0 {
                    chunk_dst_off = dst_off
                        .checked_add(pos)
                        .ok_or_else(|| anyhow!("pinned upload destination offset overflow"))?;
                    if self.pending[self.cur] {
                        self.events[self.cur].synchronize()?;
                        self.pending[self.cur] = false;
                    }
                }
                let n = (cap - staged).min(seg.len() - off);
                self.bufs[self.cur].as_mut_slice()[staged..staged + n]
                    .copy_from_slice(&seg[off..off + n]);
                staged += n;
                off += n;
                pos += n;
            }
        }
        if staged > 0 {
            self.flush(dst, chunk_dst_off, staged, stream)?;
        }
        Ok(())
    }

    /// Upload a tensor: slices up to 256 KiB use the direct pageable copy path
    /// (avoids pinned staging overhead for tiny norm/bias tensors); larger
    /// slices use the double-buffered pinned pipeline.
    pub fn upload_tensor(
        &mut self,
        dst: &mut DeviceBuf,
        dst_off: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        if src.len() <= Self::DIRECT_COPY_MAX_BYTES {
            dst.copy_from_host_at_on(dst_off, src, stream.raw())
        } else {
            self.upload_slice(dst, dst_off, src, stream)
        }
    }

    fn flush(
        &mut self,
        dst: &mut DeviceBuf,
        dst_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.bufs[self.cur]
            .copy_to_device_range_on(dst, dst_off, 0, bytes, stream)
            .context("pinned H2D upload chunk")?;
        self.events[self.cur].record(stream)?;
        self.pending[self.cur] = true;
        self.cur = 1 - self.cur;
        Ok(())
    }
}

impl Drop for PinnedUploader {
    fn drop(&mut self) {
        // Ensure no in-flight H2D DMA is still reading from our pinned buffers
        // even if the caller returns early via `?` before calling `finish()`.
        for i in 0..2 {
            if self.pending[i] {
                let _ = self.events[i].synchronize();
                self.pending[i] = false;
            }
        }
    }
}

/// Total host RAM reported by `/proc/meminfo` (`MemTotal`) on Linux;
/// `usize::MAX` when unavailable (non-Linux or unreadable).
fn host_mem_total_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kib) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                    {
                        return usize::try_from(kib.saturating_mul(1024)).unwrap_or(usize::MAX);
                    }
                }
            }
        }
        usize::MAX
    }
    #[cfg(not(target_os = "linux"))]
    {
        usize::MAX
    }
}

/// Total byte size of the **mmapped** GGUF shard files backing `gguf`.
///
/// Lazy NVMe-only shards (such as the `per_layer_token_embd.weight` Engram
/// shard, which is never mmapped and manages its own `POSIX_FADV_DONTNEED`)
/// are excluded so host RAM budgeting reflects actual page-cache residency.
fn gguf_mmapped_bytes(gguf: &GgufSet) -> usize {
    let engram_shard = gguf
        .tensor_file_location("per_layer_token_embd.weight")
        .map(|(path, _, _)| path.to_path_buf());
    gguf.shard_paths()
        .iter()
        .filter(|p| engram_shard.as_deref() != Some(p.as_path()))
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| usize::try_from(m.len()).unwrap_or(usize::MAX))
        .fold(0usize, usize::saturating_add)
}

/// Decide whether GPU-uploaded GGUF pages should be evicted from the host
/// page cache (`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`).
///
/// Eviction is only needed when the mmapped model shards occupy more than 78%
/// of host RAM (e.g. a 92 GiB `Q4_K_M` on 98 GiB RAM); otherwise the mmapped
/// backbone and hot experts stay warm in host RAM so subsequent model swaps
/// skip disk reads entirely.
fn should_evict_pages(gguf: &GgufSet) -> bool {
    let mem_total = host_mem_total_bytes();
    if mem_total == usize::MAX {
        return false;
    }
    let model_bytes = gguf_mmapped_bytes(gguf);
    (model_bytes as u128) * 100 > (mem_total as u128) * 78
}

fn load_gpu_f32(
    gguf: &GgufSet,
    name: &str,
    n_elems: usize,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<DeviceBuf> {
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let expected = n_elems
        .checked_mul(4)
        .ok_or_else(|| anyhow!("byte size overflow for {name}"))?;
    ensure!(
        bytes.len() == expected,
        "tensor {name}: expected {expected} F32 bytes for {n_elems} elements, got {}",
        bytes.len()
    );
    let mut buf = DeviceBuf::alloc(bytes.len())
        .with_context(|| format!("allocating GPU buffer for {name}"))?;
    uploader
        .upload_tensor(&mut buf, 0, bytes, stream)
        .with_context(|| format!("uploading {name}"))?;
    if evict_pages {
        gguf.advise_dontneed_tensor(name);
    }
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn load_gpu_f32_opt(
    gguf: &GgufSet,
    name: &str,
    n_elems: usize,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<Option<DeviceBuf>> {
    if gguf.tensor_info(name).is_none() {
        return Ok(None);
    }
    load_gpu_f32(gguf, name, n_elems, uploader, stream, evict_pages).map(Some)
}

fn load_gpu_quant(
    gguf: &GgufSet,
    name: &str,
    n_elems: usize,
    allowed: &[GgmlType],
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<GpuQuant> {
    let bytes = gguf
        .tensor_bytes(name)
        .with_context(|| format!("failed to access tensor bytes for {name}"))?;
    let dtype = detect_dtype(name, bytes.len(), n_elems, allowed)?;
    let mut buf = DeviceBuf::alloc(bytes.len())
        .with_context(|| format!("allocating GPU buffer for {name}"))?;
    uploader
        .upload_tensor(&mut buf, 0, bytes, stream)
        .with_context(|| format!("uploading {name}"))?;
    if evict_pages {
        gguf.advise_dontneed_tensor(name);
    }
    Ok(GpuQuant { buf, dtype })
}

/// Load a linear/backbone weight matrix, optionally compressing `Q8_0`
/// tensors to GPU Tensor-Core-native `Q4_K_REPACK` (via an exact GGML `Q4_K`
/// re-quantization and a reusable raw-Q4_K staging device buffer).
fn load_gpu_quant_maybe_q4k(
    gguf: &GgufSet,
    name: &str,
    n_out: usize,
    k_in: usize,
    compress_to_q4k: bool,
    stage: &mut DeviceBuf,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<GpuQuant> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing tensor in GGUF: {name}"))?;
    let n_elems = tensor_elems(n_out, k_in)?;
    if compress_to_q4k && info.dtype == GgmlType::Q8_0 && k_in % 256 == 0 {
        let bytes = gguf
            .tensor_bytes(name)
            .with_context(|| format!("failed to access tensor bytes for {name}"))?;
        ensure!(
            bytes.len() == GgmlType::Q8_0.tensor_bytes(n_elems),
            "tensor {name}: Q8_0 byte size mismatch ({} != {})",
            bytes.len(),
            GgmlType::Q8_0.tensor_bytes(n_elems)
        );
        let q4 = quantize_q8_0_matrix_to_q4_k(bytes, n_out, k_in)
            .with_context(|| format!("quantizing {name} Q8_0 -> Q4_K"))?;
        ensure!(
            q4.len() == GgmlType::Q4K.tensor_bytes(n_elems),
            "tensor {name}: Q4_K byte size mismatch ({} != {})",
            q4.len(),
            GgmlType::Q4K.tensor_bytes(n_elems)
        );
        let repack_bytes = repack_quant_bytes(GgmlType::Q4K, n_out, k_in);
        if repack_bytes > 0 {
            if stage.bytes() < q4.len() {
                // A previous repack kernel may still be reading the old
                // staging allocation; drain it before freeing/replacing.
                stream.sync()?;
                *stage = DeviceBuf::alloc(q4.len())
                    .with_context(|| format!("allocating Q4_K staging for {name}"))?;
            }
            uploader
                .upload_slice(stage, 0, &q4, stream)
                .with_context(|| format!("uploading {name} to Q4_K staging"))?;
            let mut dst = DeviceBuf::alloc(repack_bytes)
                .with_context(|| format!("allocating Q4_K_REPACK weight {name}"))?;
            repack_quant_weights(GgmlType::Q4K, stage, &mut dst, n_out, k_in, stream)
                .with_context(|| format!("repacking {name} Q4_K -> Q4_K_REPACK"))?;
            if evict_pages {
                gguf.advise_dontneed_tensor(name);
            }
            return Ok(GpuQuant {
                buf: dst,
                dtype: GgmlType::Q4KRepack,
            });
        }
        let mut dev = DeviceBuf::alloc(q4.len())
            .with_context(|| format!("allocating raw Q4_K weight {name}"))?;
        uploader
            .upload_slice(&mut dev, 0, &q4, stream)
            .with_context(|| format!("uploading {name} raw Q4_K"))?;
        if evict_pages {
            gguf.advise_dontneed_tensor(name);
        }
        return Ok(GpuQuant {
            buf: dev,
            dtype: GgmlType::Q4K,
        });
    }
    load_gpu_quant(
        gguf,
        name,
        n_elems,
        &LINEAR_QUANT_DTYPES,
        uploader,
        stream,
        evict_pages,
    )
}

fn tensor_elems(n_out: usize, k_in: usize) -> Result<usize> {
    n_out
        .checked_mul(k_in)
        .ok_or_else(|| anyhow!("element count overflow ({n_out} x {k_in})"))
}

#[allow(clippy::too_many_arguments)]
fn load_linear_quant(
    gguf: &GgufSet,
    name: &str,
    n_out: usize,
    k_in: usize,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<GpuQuant> {
    let n_elems = tensor_elems(n_out, k_in)?;
    load_gpu_quant(
        gguf,
        name,
        n_elems,
        &LINEAR_QUANT_DTYPES,
        uploader,
        stream,
        evict_pages,
    )
}

fn load_mla_absorb(
    gguf: &GgufSet,
    name: &str,
    n_elems: usize,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<GpuQuant> {
    load_gpu_quant(
        gguf,
        name,
        n_elems,
        &MLA_ABSORB_DTYPES,
        uploader,
        stream,
        evict_pages,
    )
}

fn vram_budget_bytes() -> usize {
    let mib = std::env::var("BAKU2_VRAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_VRAM_MIB);
    mib.saturating_mul(1024 * 1024)
}

fn read_cpu_tensor(gguf: &Arc<GgufSet>, name: &str) -> Result<CpuTensor> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow!("missing tensor in GGUF: {name}"))?;
    if !EXPERT_DTYPES.contains(&info.dtype) {
        bail!(
            "routed expert tensor {name} has unsupported dtype {:?}",
            info.dtype
        );
    }
    let tensor = CpuTensor::from_gguf(Arc::clone(gguf), name)?;
    // Verify the expected expert shape and byte count.
    Ok(tensor)
}

#[allow(clippy::too_many_arguments)]
fn load_layer_weights(
    gguf: &GgufSet,
    cfg: &Hy41Config,
    layer: usize,
    compress_backbone_q4k: bool,
    q4_stage: &mut DeviceBuf,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<Hy41LayerWeights> {
    let p = format!("blk.{layer}");
    let n_embd = cfg.n_embd;
    let hc = cfg.hc_mult;
    let n_head = cfg.head_count(layer);
    let qk_tot = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    let kv_tot = cfg.kv_lora_rank + cfg.qk_rope_head_dim;

    let hc_fn_elems = 2 * hc * hc * n_embd;
    let hc_base_elems = 2 * hc;
    let hc_attn_fn = load_gpu_f32(
        gguf,
        &format!("{p}.hc_attn_fn.weight"),
        hc_fn_elems,
        uploader,
        stream,
        evict_pages,
    )?;
    let hc_attn_base = load_gpu_f32(
        gguf,
        &format!("{p}.hc_attn_base.weight"),
        hc_base_elems,
        uploader,
        stream,
        evict_pages,
    )?;
    let hc_attn_scale = load_gpu_f32(
        gguf,
        &format!("{p}.hc_attn_scale.weight"),
        2,
        uploader,
        stream,
        evict_pages,
    )?;
    let hc_ffn_fn = load_gpu_f32(
        gguf,
        &format!("{p}.hc_ffn_fn.weight"),
        hc_fn_elems,
        uploader,
        stream,
        evict_pages,
    )?;
    let hc_ffn_base = load_gpu_f32(
        gguf,
        &format!("{p}.hc_ffn_base.weight"),
        hc_base_elems,
        uploader,
        stream,
        evict_pages,
    )?;
    let hc_ffn_scale = load_gpu_f32(
        gguf,
        &format!("{p}.hc_ffn_scale.weight"),
        2,
        uploader,
        stream,
        evict_pages,
    )?;

    let attn_norm = load_gpu_f32(
        gguf,
        &format!("{p}.attn_norm.weight"),
        n_embd,
        uploader,
        stream,
        evict_pages,
    )?;
    let post_attention_norm = load_gpu_f32(
        gguf,
        &format!("{p}.post_attention_norm.weight"),
        n_embd,
        uploader,
        stream,
        evict_pages,
    )?;
    let ffn_norm = load_gpu_f32(
        gguf,
        &format!("{p}.ffn_norm.weight"),
        n_embd,
        uploader,
        stream,
        evict_pages,
    )?;
    let post_ffw_norm = load_gpu_f32(
        gguf,
        &format!("{p}.post_ffw_norm.weight"),
        n_embd,
        uploader,
        stream,
        evict_pages,
    )?;

    let attn_q_a_name = format!("{p}.attn_q_a.weight");
    let attn_kv_a_name = format!("{p}.attn_kv_a_mqa.weight");
    let attn_gate_name = format!("{p}.attn_gate.weight");
    let gate_dim = n_head * cfg.v_head_dim;
    // Stack `[attn_q_a | attn_kv_a_mqa | attn_gate]` into one weight matrix
    // when all three share the exact same raw GGML dtype and none of them is
    // being re-quantized to `Q4_K_REPACK`. This saves two GEMM launches per
    // layer per step at zero extra VRAM.
    let gate_would_compress = compress_backbone_q4k
        && n_embd % 256 == 0
        && gguf
            .tensor_info(&attn_gate_name)
            .map(|info| info.dtype == GgmlType::Q8_0)
            .unwrap_or(false);
    let fuse_qkvg = if gate_would_compress {
        false
    } else {
        match (
            gguf.tensor_info(&attn_q_a_name).map(|i| i.dtype),
            gguf.tensor_info(&attn_kv_a_name).map(|i| i.dtype),
            gguf.tensor_info(&attn_gate_name).map(|i| i.dtype),
        ) {
            (Some(a), Some(b), Some(c)) => {
                a == b && b == c && LINEAR_QUANT_DTYPES.contains(&a)
            }
            _ => false,
        }
    };
    let (attn_q_a, attn_kv_a_mqa, attn_gate, attn_qkvg) = if fuse_qkvg {
        let dtype = gguf
            .tensor_info(&attn_q_a_name)
            .map(|i| i.dtype)
            .ok_or_else(|| anyhow!("missing tensor in GGUF: {attn_q_a_name}"))?;
        let q_bytes = gguf.tensor_bytes(&attn_q_a_name)?;
        let kv_bytes = gguf.tensor_bytes(&attn_kv_a_name)?;
        let gate_bytes = gguf.tensor_bytes(&attn_gate_name)?;
        let n_q = tensor_elems(cfg.q_lora_rank, n_embd)?;
        let n_kv = tensor_elems(kv_tot, n_embd)?;
        let n_gate = tensor_elems(gate_dim, n_embd)?;
        ensure!(
            q_bytes.len() == dtype.tensor_bytes(n_q)
                && kv_bytes.len() == dtype.tensor_bytes(n_kv)
                && gate_bytes.len() == dtype.tensor_bytes(n_gate),
            "layer {layer}: unexpected raw byte sizes for stacked attn_qkvg fusion"
        );
        let total_bytes = q_bytes
            .len()
            .checked_add(kv_bytes.len())
            .and_then(|v| v.checked_add(gate_bytes.len()))
            .ok_or_else(|| anyhow!("layer {layer}: attn_qkvg byte size overflow"))?;
        let mut buf = DeviceBuf::alloc(total_bytes)
            .with_context(|| format!("allocating stacked attn_qkvg weight for layer {layer}"))?;
        uploader
            .upload_segments(&mut buf, 0, [q_bytes, kv_bytes, gate_bytes], stream)
            .with_context(|| format!("uploading stacked attn_qkvg weight for layer {layer}"))?;
        if evict_pages {
            gguf.advise_dontneed_tensor(&attn_q_a_name);
            gguf.advise_dontneed_tensor(&attn_kv_a_name);
            gguf.advise_dontneed_tensor(&attn_gate_name);
        }
        (
            GpuQuant {
                buf: DeviceBuf::alloc(0)?,
                dtype,
            },
            GpuQuant {
                buf: DeviceBuf::alloc(0)?,
                dtype,
            },
            GpuQuant {
                buf: DeviceBuf::alloc(0)?,
                dtype,
            },
            Some(GpuQuant { buf, dtype }),
        )
    } else {
        let q_a = load_linear_quant(
            gguf,
            &attn_q_a_name,
            cfg.q_lora_rank,
            n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let kv_a = load_linear_quant(
            gguf,
            &attn_kv_a_name,
            kv_tot,
            n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let gate = load_gpu_quant_maybe_q4k(
            gguf,
            &attn_gate_name,
            gate_dim,
            n_embd,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        (q_a, kv_a, gate, None)
    };
    let attn_q_a_norm = load_gpu_f32(
        gguf,
        &format!("{p}.attn_q_a_norm.weight"),
        cfg.q_lora_rank,
        uploader,
        stream,
        evict_pages,
    )?;
    let attn_q_b = load_linear_quant(
        gguf,
        &format!("{p}.attn_q_b.weight"),
        n_head * qk_tot,
        cfg.q_lora_rank,
        uploader,
        stream,
        evict_pages,
    )?;
    let attn_kv_a_norm = load_gpu_f32(
        gguf,
        &format!("{p}.attn_kv_a_norm.weight"),
        cfg.kv_lora_rank,
        uploader,
        stream,
        evict_pages,
    )?;
    // k_b: [n_head, kv_lora_rank, qk_nope_head_dim], v_b: [n_head, v_head_dim, kv_lora_rank]
    let k_b_elems = n_head * cfg.kv_lora_rank * cfg.qk_nope_head_dim;
    let attn_k_b = load_mla_absorb(
        gguf,
        &format!("{p}.attn_k_b.weight"),
        k_b_elems,
        uploader,
        stream,
        evict_pages,
    )?;
    let v_b_elems = n_head * cfg.v_head_dim * cfg.kv_lora_rank;
    let attn_v_b = load_mla_absorb(
        gguf,
        &format!("{p}.attn_v_b.weight"),
        v_b_elems,
        uploader,
        stream,
        evict_pages,
    )?;
    let attn_sinks = load_gpu_f32(
        gguf,
        &format!("{p}.attn_sinks.weight"),
        n_head,
        uploader,
        stream,
        evict_pages,
    )?;
    let attn_output = load_gpu_quant_maybe_q4k(
        gguf,
        &format!("{p}.attn_output.weight"),
        n_embd,
        n_head * cfg.v_head_dim,
        compress_backbone_q4k,
        q4_stage,
        uploader,
        stream,
        evict_pages,
    )?;

    let indexer = if cfg.has_indexer(layer) {
        let idx_head = cfg.indexer_n_head;
        let idx_dim = cfg.indexer_head_dim;
        let attn_q_b = load_linear_quant(
            gguf,
            &format!("{p}.indexer.attn_q_b.weight"),
            idx_head * idx_dim,
            cfg.q_lora_rank,
            uploader,
            stream,
            evict_pages,
        )?;
        let attn_k = load_linear_quant(
            gguf,
            &format!("{p}.indexer.attn_k.weight"),
            idx_dim,
            n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let k_norm = load_gpu_f32(
            gguf,
            &format!("{p}.indexer.k_norm.weight"),
            idx_dim,
            uploader,
            stream,
            evict_pages,
        )?;
        let proj = load_gpu_f32(
            gguf,
            &format!("{p}.indexer.proj.weight"),
            idx_head * n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let comp_val = load_gpu_f32(
            gguf,
            &format!("{p}.indexer_compressor_value.weight"),
            idx_dim * idx_dim,
            uploader,
            stream,
            evict_pages,
        )?;
        let comp_gate = load_gpu_f32(
            gguf,
            &format!("{p}.indexer_compressor_gate.weight"),
            idx_dim * idx_dim,
            uploader,
            stream,
            evict_pages,
        )?;
        let comp_ape = load_gpu_f32(
            gguf,
            &format!("{p}.indexer_compressor_ape.weight"),
            idx_dim * cfg.indexer_kpool.max(1),
            uploader,
            stream,
            evict_pages,
        )?;
        let comp_norm = load_gpu_f32(
            gguf,
            &format!("{p}.indexer_compressor_norm.weight"),
            idx_dim,
            uploader,
            stream,
            evict_pages,
        )?;
        Some(Hy41IndexerWeights {
            attn_q_b,
            attn_k,
            k_norm,
            proj,
            comp_val,
            comp_gate,
            comp_ape,
            comp_norm,
        })
    } else {
        None
    };

    let engram = if cfg.engram_layers.contains(&layer) {
        let n_cols = cfg.engram_n_cols();
        let head_dim = cfg.engram_head_dim;
        let kv = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.engram_kv.weight"),
            (hc + 1) * n_embd,
            n_cols * head_dim,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let kv_b = load_gpu_f32(
            gguf,
            &format!("{p}.engram_kv_b.weight"),
            (hc + 1) * n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let gate = load_gpu_f32(
            gguf,
            &format!("{p}.engram_gate.weight"),
            hc * n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let lookup_norm = load_gpu_f32(
            gguf,
            &format!("{p}.engram_lookup_norm.weight"),
            n_cols * head_dim,
            uploader,
            stream,
            evict_pages,
        )?;
        let pre_gamma = load_gpu_f32(
            gguf,
            &format!("{p}.engram_pre_gamma.weight"),
            n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let hc_scale = load_gpu_f32(
            gguf,
            &format!("{p}.engram_hc_scale.weight"),
            hc * n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        Some(Hy41EngramWeights {
            kv,
            kv_b,
            gate,
            lookup_norm,
            pre_gamma,
            hc_scale,
        })
    } else {
        None
    };

    let is_dense = layer < cfg.n_layer_dense_lead;
    let (ffn_dense, moe) = if is_dense {
        let gate = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_gate.weight"),
            cfg.n_ff_dense,
            n_embd,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let up = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_up.weight"),
            cfg.n_ff_dense,
            n_embd,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let down = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_down.weight"),
            n_embd,
            cfg.n_ff_dense,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        (Some(Hy41DenseFfn { gate, up, down }), None)
    } else {
        let gate_inp = load_gpu_f32(
            gguf,
            &format!("{p}.ffn_gate_inp.weight"),
            cfg.n_expert * n_embd,
            uploader,
            stream,
            evict_pages,
        )?;
        let exp_probs_b = load_gpu_f32_opt(
            gguf,
            &format!("{p}.exp_probs_b.bias"),
            cfg.n_expert,
            uploader,
            stream,
            evict_pages,
        )?;
        let routed_down = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_routed_down.weight"),
            cfg.n_expert_latent,
            n_embd,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let routed_up = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_routed_up.weight"),
            n_embd,
            cfg.n_expert_latent,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let gate_shexp = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_gate_shexp.weight"),
            cfg.n_ff_exp,
            n_embd,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let up_shexp = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_up_shexp.weight"),
            cfg.n_ff_exp,
            n_embd,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        let down_shexp = load_gpu_quant_maybe_q4k(
            gguf,
            &format!("{p}.ffn_down_shexp.weight"),
            n_embd,
            cfg.n_ff_exp,
            compress_backbone_q4k,
            q4_stage,
            uploader,
            stream,
            evict_pages,
        )?;
        (
            None,
            Some(Hy41MoeWeights {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                gate_shexp,
                up_shexp,
                down_shexp,
            }),
        )
    };

    Ok(Hy41LayerWeights {
        hc_attn_fn,
        hc_attn_base,
        hc_attn_scale,
        hc_ffn_fn,
        hc_ffn_base,
        hc_ffn_scale,
        attn_norm,
        post_attention_norm,
        ffn_norm,
        post_ffw_norm,
        attn_q_a,
        attn_q_a_norm,
        attn_q_b,
        attn_kv_a_mqa,
        attn_kv_a_norm,
        attn_k_b,
        attn_v_b,
        attn_sinks,
        attn_gate,
        attn_qkvg,
        attn_output,
        indexer,
        engram,
        ffn_dense,
        moe,
        gpu_experts: None,
        cpu_experts: None,
        hot_experts: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_gpu_experts(
    gguf: &GgufSet,
    cfg: &Hy41Config,
    layer: usize,
    uploader: &mut PinnedUploader,
    stream: &CudaStream,
    evict_pages: bool,
) -> Result<Hy41GpuExperts> {
    let p = format!("blk.{layer}");
    let n_elems = cfg
        .n_expert
        .checked_mul(cfg.n_ff_exp)
        .and_then(|v| v.checked_mul(cfg.n_expert_latent))
        .ok_or_else(|| anyhow!("routed expert element count overflow"))?;
    let gate = load_gpu_quant(
        gguf,
        &format!("{p}.ffn_gate_exps.weight"),
        n_elems,
        &EXPERT_DTYPES,
        uploader,
        stream,
        evict_pages,
    )?;
    let up = load_gpu_quant(
        gguf,
        &format!("{p}.ffn_up_exps.weight"),
        n_elems,
        &EXPERT_DTYPES,
        uploader,
        stream,
        evict_pages,
    )?;
    let down = load_gpu_quant(
        gguf,
        &format!("{p}.ffn_down_exps.weight"),
        n_elems,
        &EXPERT_DTYPES,
        uploader,
        stream,
        evict_pages,
    )?;
    Ok(Hy41GpuExperts { gate, up, down })
}

fn load_cpu_experts(gguf: &Arc<GgufSet>, layer: usize) -> Result<Hy41CpuExperts> {
    let p = format!("blk.{layer}");
    let gate = read_cpu_tensor(gguf, &format!("{p}.ffn_gate_exps.weight"))?;
    let up = read_cpu_tensor(gguf, &format!("{p}.ffn_up_exps.weight"))?;
    let down = read_cpu_tensor(gguf, &format!("{p}.ffn_down_exps.weight"))?;
    Ok(Hy41CpuExperts { gate, up, down })
}

fn exp_bytes_of_layer(layer: &Hy41LayerWeights, n_expert: usize) -> usize {
    layer
        .cpu_experts
        .as_ref()
        .map(|c| c.bytes() / n_expert.max(1))
        .unwrap_or(0)
}

/// Account for VRAM saved by loading the large backbone matrices as
/// `Q4_K_REPACK` instead of raw `Q8_0` (returns `(saved_bytes, matrix_count)`).
fn backbone_q4k_saved_stats(cfg: &Hy41Config, layers: &[Hy41LayerWeights]) -> (usize, usize) {
    let mut saved = 0usize;
    let mut count = 0usize;
    let mut account = |q: &GpuQuant, n_out: usize, k_in: usize| {
        if q.dtype != GgmlType::Q4KRepack {
            return;
        }
        let n_elems = n_out.saturating_mul(k_in);
        let orig_q8 = (n_elems / 32).saturating_mul(34);
        saved = saved.saturating_add(orig_q8.saturating_sub(q.buf.bytes()));
        count += 1;
    };
    let n_embd = cfg.n_embd;
    let hc = cfg.hc_mult;
    let n_latent = cfg.n_expert_latent;
    let n_ff_exp = cfg.n_ff_exp;
    for (l, layer) in layers.iter().enumerate() {
        let n_head = cfg.head_count(l);
        let v_head = cfg.v_head_dim;
        account(&layer.attn_gate, n_head * v_head, n_embd);
        account(&layer.attn_output, n_embd, n_head * v_head);
        if let Some(en) = &layer.engram {
            let n_cols = cfg.engram_n_cols();
            account(&en.kv, (hc + 1) * n_embd, n_cols * cfg.engram_head_dim);
        }
        if let Some(dense) = &layer.ffn_dense {
            account(&dense.gate, cfg.n_ff_dense, n_embd);
            account(&dense.up, cfg.n_ff_dense, n_embd);
            account(&dense.down, n_embd, cfg.n_ff_dense);
        }
        if let Some(moe) = &layer.moe {
            account(&moe.gate_shexp, n_ff_exp, n_embd);
            account(&moe.up_shexp, n_ff_exp, n_embd);
            account(&moe.down_shexp, n_embd, n_ff_exp);
            account(&moe.routed_down, n_latent, n_embd);
            account(&moe.routed_up, n_embd, n_latent);
        }
    }
    (saved, count)
}

fn open_engram(
    cfg: &Hy41Config,
    gguf: &GgufSet,
    cache_mb: usize,
) -> Result<Option<EngramTable>> {
    if cfg.engram_layers.is_empty() {
        return Ok(None);
    }
    let name = "per_layer_token_embd.weight";
    let (path, offset, info) = gguf
        .tensor_file_location(name)
        .ok_or_else(|| anyhow!("missing Engram tensor {name}"))?;
    let path: &Path = path;
    let table = EngramTable::open(cfg, path, offset, info.dtype, cache_mb)
        .with_context(|| format!("opening NVMe Engram table {name}"))?;
    Ok(Some(table))
}

/// Owned per-layer descriptor for the background CPU MoE page-cache pre-warm
/// sweep (avoids borrowing `Hy41Model::layers` from another thread).
struct PrewarmLayerInfo {
    layer: usize,
    cached_mask: Option<Vec<bool>>,
}

/// Parallel CPU MoE page-cache pre-warming sweep across `threads` scoped
/// workers. Returns total bytes warmed. Skips experts already cached in GPU
/// VRAM (`cached_mask`) and, when `evict_pages` is set, evicts those GPU-cached
/// ranges from the OS page cache first so cold CPU experts fit comfortably in
/// host RAM with zero major page faults.
fn prewarm_cpu_moe(
    gguf: &GgufSet,
    layers: &[PrewarmLayerInfo],
    n_expert: usize,
    threads: usize,
    evict_pages: bool,
) -> Result<usize> {
    struct WarmItem<'a> {
        name: String,
        slice: &'a [u8],
        exp_bytes: usize,
        cached_mask: Option<Vec<bool>>,
    }
    let mut items: Vec<WarmItem<'_>> = Vec::new();
    for info in layers {
        let cached_mask = info.cached_mask.clone();
        for suffix in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let name = format!("blk.{}.{suffix}", info.layer);
            let slice = gguf
                .tensor_bytes(&name)
                .with_context(|| format!("failed to access CPU-resident tensor {name}"))?;
            let exp_bytes = if n_expert > 0 { slice.len() / n_expert } else { 0 };
            if evict_pages {
                if let Some(mask) = &cached_mask {
                    for (e, &is_hot) in mask.iter().enumerate() {
                        if is_hot && exp_bytes > 0 {
                            gguf.advise_dontneed_tensor_range(&name, e * exp_bytes, exp_bytes);
                        }
                    }
                }
            }
            items.push(WarmItem {
                name,
                slice,
                exp_bytes,
                cached_mask: cached_mask.clone(),
            });
        }
    }
    if items.is_empty() {
        return Ok(0);
    }
    let total_bytes = AtomicUsize::new(0);
    let n_threads = threads.clamp(1, 16).min(items.len().max(1));
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let items = &items;
            let next = &next;
            let total_bytes = &total_bytes;
            scope.spawn(move || loop {
                let idx = next.fetch_add(1, AtomicOrdering::Relaxed);
                if idx >= items.len() {
                    break;
                }
                let item = &items[idx];
                if let Some(mask) = &item.cached_mask {
                    let mut warmed = 0usize;
                    for (e, &is_hot) in mask.iter().enumerate() {
                        if is_hot {
                            continue;
                        }
                        let start = e * item.exp_bytes;
                        let end = (start + item.exp_bytes).min(item.slice.len());
                        let mut off = start;
                        while off < end {
                            let b = unsafe { std::ptr::read_volatile(item.slice.as_ptr().add(off)) };
                            std::hint::black_box(b);
                            off += 4096;
                        }
                        warmed += end - start;
                    }
                    total_bytes.fetch_add(warmed, AtomicOrdering::Relaxed);
                } else {
                    gguf.advise_willneed_tensor(&item.name);
                    let mut off = 0usize;
                    while off < item.slice.len() {
                        // SAFETY: `off < slice.len()`; volatile load forces the page
                        // fault so the OS populates the page in parallel.
                        let b = unsafe { std::ptr::read_volatile(item.slice.as_ptr().add(off)) };
                        std::hint::black_box(b);
                        off += 4096;
                    }
                    total_bytes.fetch_add(item.slice.len(), AtomicOrdering::Relaxed);
                }
            });
        }
    });
    Ok(total_bytes.load(AtomicOrdering::Relaxed))
}

// ---------------------------------------------------------------------------
// Hy41Model
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Zero-overhead `BAKU2_GPU_TRACE=1` CUDA-event profiler
// ---------------------------------------------------------------------------

const TRACE_EV_TOTAL_START: usize = 0;
const TRACE_EV_TOTAL_END: usize = 1;
const TRACE_EV_L0_START: usize = 2;
const TRACE_EV_L0_END: usize = 3;
const TRACE_EV_HEAD_START: usize = 4;
const TRACE_EV_HEAD_END: usize = 5;
const TRACE_EV_HEADER: usize = 6;
const TRACE_EV_PER_LAYER: usize = 6;
const TRACE_OFF_PRE_START: usize = 0;
const TRACE_OFF_PRE_END: usize = 1;
const TRACE_OFF_MID_START: usize = 2;
const TRACE_OFF_MID_END: usize = 3;
const TRACE_OFF_POST_START: usize = 4;
const TRACE_OFF_POST_END: usize = 5;

/// Lazily allocated CUDA-event profiler state (only when `BAKU2_GPU_TRACE=1`).
/// Events are recorded on the main stream without adding syncs during a step
/// and read back once after the final stream sync.
struct GpuTrace {
    events: Vec<CudaEvent>,
    recorded: Vec<bool>,
    /// Per-MoE-layer CPU MoE duration in microseconds (overrun calculation).
    layer_cpu_us: Vec<u32>,
    cpu_moe_us: u64,
    host_part_us: u64,
    host_api_us: u64,
}

impl GpuTrace {
    fn new(n_layer: usize, dense_lead: usize) -> Result<Self> {
        let n_moe = n_layer.saturating_sub(dense_lead);
        let n_events = TRACE_EV_HEADER + n_moe * TRACE_EV_PER_LAYER;
        let mut events = Vec::with_capacity(n_events);
        for _ in 0..n_events {
            events.push(CudaEvent::new_timed().context("allocating GPU trace event")?);
        }
        Ok(Self {
            events,
            recorded: vec![false; n_events],
            layer_cpu_us: vec![0u32; n_moe],
            cpu_moe_us: 0,
            host_part_us: 0,
            host_api_us: 0,
        })
    }

    fn reset(&mut self) {
        self.recorded.fill(false);
        self.layer_cpu_us.fill(0);
        self.cpu_moe_us = 0;
        self.host_part_us = 0;
        self.host_api_us = 0;
    }
}

/// Rich per-run hot-cache + speculative-decoding telemetry snapshot.
#[derive(Debug, Clone, Default)]
pub struct Hy41HotCacheTelemetry {
    pub slots_min: usize,
    pub slots_mean: f64,
    pub slots_max: usize,
    pub slots_total: usize,
    pub cache_mib: f64,
    pub prefill_hot_hits: u64,
    pub prefill_total_routes: u64,
    pub verify_hot_hits: u64,
    pub verify_total_routes: u64,
    pub verify_steps: u64,
    pub verify_committed_tokens: u64,
    pub verify_unique_cold_experts_total: u64,
    pub verify_cold_bytes_total: u64,
    pub verify_cpu_moe_ms_total: f64,
    pub dfly_steps: u64,
    pub dfly_total_drafted: u64,
    pub dfly_total_accepted: u64,
    pub lookup_steps: u64,
    pub lookup_total_drafted: u64,
    pub lookup_total_accepted: u64,
    pub promotions_applied: u64,
}

/// Loaded Tencent Hy4.1-flash hybrid engine.
pub struct Hy41Model {
    cfg: Hy41Config,
    gguf: Option<Arc<GgufSet>>,
    stream: CudaStream,
    cublas: CublasHandle,

    tok_embd_cpu: CpuTensor,
    output_hc_fn: DeviceBuf,
    output_hc_base: DeviceBuf,
    output_hc_scale: DeviceBuf,
    output_norm: DeviceBuf,
    output_weight: DeviceBuf,
    output_weight_dtype: GgmlType,

    layers: Vec<Hy41LayerWeights>,
    kv_caches: Vec<DeviceBuf>,
    cache_caps: Vec<usize>,
    indexer_caches: Vec<Option<Hy41IndexerCache>>,
    ws: Hy41Workspace,

    engram_table: Option<EngramTable>,
    cpu_moe_pool: Option<CpuMoePool>,

    gpu_moe_layers: usize,
    ubatch_max: usize,
    vram_bytes: usize,
    cpu_moe_bytes: usize,

    current_pos: usize,
    cached_tokens: Vec<u32>,
    /// `0` for pure-text sequences; `(kv_len as i32) - next_rope_pos` after a
    /// multimodal prefill so post-image decode uses `[kv_pos - rope_delta; 3]`.
    rope_delta: i32,
    /// M-RoPE `[t, y, x]` of the first token of each KV pool `g = 0, 1, ...`
    /// (indexed by global pool index for the IndexPool M-RoPE builder).
    pool_mrope_pos: Vec<[i32; 3]>,

    // Phase 2: dynamic per-layer hot-expert cache stats/state
    hot_cache_slots: usize,
    hot_cache_min_slots: usize,
    hot_cache_total_experts: usize,
    hot_cache_hits: u64,
    hot_cache_total: u64,
    /// Raw routed-expert selection counts accumulated across all CPU-MoE /
    /// hot-cache layers, used to export a calibrated `HotExpertProfile`.
    hot_expert_counts: Vec<Vec<u64>>,
    /// Verify-step-deduplicated routed-expert selection counts (each expert
    /// counted at most once per verify step / 6-token prefill window).
    step_routed_counts: Vec<Vec<u64>>,
    profile_total_tokens: u64,
    /// Legacy flag retained for API compatibility (`false`: adaptive slots are
    /// never hard-frozen during decode; core slots protect the top 55%).
    freeze_decode_promotion: bool,
    /// Monotonic decode/verify step counter driving the adaptive promotion
    /// scheduler (independent of `current_pos`).
    verify_step_counter: u64,
    /// Per-run telemetry counters (reset in `reset_cache`).
    prefill_hot_hits: u64,
    prefill_total_routes: u64,
    verify_hot_hits: u64,
    verify_total_routes: u64,
    verify_steps: u64,
    verify_committed_tokens: u64,
    verify_unique_cold_experts_total: u64,
    verify_cold_bytes_total: u64,
    verify_cpu_moe_ms_total: f64,
    dfly_steps: u64,
    dfly_total_drafted: u64,
    dfly_total_accepted: u64,
    lookup_steps: u64,
    lookup_total_drafted: u64,
    lookup_total_accepted: u64,
    promotions_applied: u64,

    // Phase 3/6: full-layer CUDA Graphs
    use_cuda_graph: bool,
    /// MoE pre-CPU graphs indexed `[layer][n_tokens - 1]` (SWA, DSA dense
    /// regime, and Engram layers).
    layer_graphs: Vec<Vec<Option<CudaGraph>>>,
    /// Layer-0 dense full-layer graphs indexed `[n_tokens - 1]`.
    layer0_graphs: Vec<Option<CudaGraph>>,
    /// Mid-MoE graphs indexed `[layer][n_tokens - 1][mode]` where `mode` is
    /// `0 = shared_expert only`, `1 = shared_expert + hy41_moe_experts_gpu_cached`.
    /// Captured lazily before the concurrent CPU MoE pool runs, collapsing the
    /// 5–7 eager launches per layer into a single graph launch.
    mid_graphs: Vec<Vec<[Option<CudaGraph>; 2]>>,
    /// Post-MoE graphs indexed `[layer][n_tokens - 1][mode]` where `mode` is
    /// `0 = cpu_only`, `1 = hot_only`, `2 = both_hot_and_cpu`.
    post_graphs: Vec<Vec<[Option<CudaGraph>; 3]>>,
    /// Final head graphs indexed `[n_tokens - 1][logits_mode]` where
    /// `logits_mode` is `0 = LastOnly`, `1 = AllRows`.
    head_graphs: Vec<[Option<CudaGraph>; 2]>,

    /// Per-layer hot-expert VRAM cache mode (as opposed to legacy full-layer
    /// GPU-offload mode).
    hot_mode: bool,
    /// DualPipe microbatch-overlapped verification enabled.
    use_dualpipe: bool,
    /// Opt-in hot-aware cold-tail pruning cap (`None` = exact).
    moe_cold_cap: Option<usize>,
    /// Opt-in hot-aware weight-mass cold pruning target (`None` = exact).
    moe_cold_mass: Option<f32>,
    /// Lazily allocated double-buffered DualPipe workspace.
    dualpipe_ws: Option<DualPipeWs>,

    // Phase 2: DFly2.1 drafter + exported target state
    dfly: Option<DFly21Drafter>,
    last_head_hidden_f16: DeviceBuf,
    dfly_target_layers: Vec<usize>,
    dfly_layer_slot: Vec<Option<usize>>,
    dfly_saved_pools: Vec<Option<DeviceBuf>>,
    dfly_saved_active: Vec<bool>,
    dfly_pool_rows: Option<DeviceBuf>,
    dfly_pool_row_stride: usize,
    dfly_forward_active: Vec<bool>,
    dfly_export_enabled: bool,

    // Phase 9 Track 2: zero-cost prompt-lookup speculation + dynamic draft len
    prompt_lookup: PromptLookupDrafter,
    t_verify_ema: [f64; 9],
    t_draft_ema: f64,
    use_prompt_lookup: bool,
    dfly_dynamic_len: bool,

    /// Sampled speculative rejection-sampling RNG (reseeded when the sampler
    /// seed changes).
    spec_rng: StdRng,
    spec_rng_seed: Option<u64>,
    /// Lazily grown host copy of full verify logits for the sampled
    /// speculative fallback path (`top_k == 0` or `top_k > VERIFY_TOPK_MAX`).
    verify_logits_host: Vec<f32>,

    /// Lazily initialized `BAKU2_GPU_TRACE=1` event profiler (`None` when off).
    gpu_trace: Option<GpuTrace>,
}

/// Per-chunk M-RoPE metadata for `forward_chunk_impl` (multimodal prefill).
struct MmChunk<'a> {
    /// Per-token `(t, y, x)` positions for the chunk.
    pos: &'a [[i32; 3]],
    /// Optional per-chunk-token embedding overrides (`Some(row)` replaces the
    /// token embedding lookup for that chunk-local index).
    embd_overrides: Option<&'a [Option<&'a [u16]>]>,
}

/// Which target head outputs a forward pass should compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    LastOnly,
    AllRows,
}

/// Stack-backed copy of the last `engram_ngram_size - 1` preceding tokens
/// (only 1..=2 for Hy4.1) so decode/verify never clones the full context.
enum PrevTokens {
    Stack([u32; 4], usize),
    Heap(Vec<u32>),
}

impl PrevTokens {
    fn from_cached(cached: &[u32], n_gram: usize) -> Self {
        let need = n_gram.saturating_sub(1).min(cached.len());
        let start = cached.len() - need;
        if need <= 4 {
            let mut stack = [0u32; 4];
            stack[..need].copy_from_slice(&cached[start..]);
            Self::Stack(stack, need)
        } else {
            Self::Heap(cached[start..].to_vec())
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Stack(buf, len) => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Result of one Hy4.1-flash speculative decoding step.
#[derive(Debug, Clone)]
pub struct Hy41SpecStepResult {
    /// Newly emitted tokens after the seed: accepted drafts + bonus token.
    /// Always non-empty.
    pub tokens: Vec<u32>,
    /// Number of draft tokens actually proposed by DFly2.1.
    pub n_drafted: usize,
    /// Number of draft tokens accepted (`0..=n_drafted`).
    pub n_accepted: usize,
}

/// Build the exact normalized target distribution `(token_id, probability)`
/// from raw candidate logits using the same temperature scaling, top-k,
/// descending-logit/ascending-id tie-breaking and top-p nucleus truncation as
/// [`crate::sampler::Sampler`]. A non-positive or non-finite temperature
/// collapses to the greedy argmax point mass.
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
    if !(temperature > 0.0) || !temperature.is_finite() {
        // Greedy argmax matching `Sampler`: highest logit wins, ties break by
        // ascending token id.
        let mut best = candidates[0];
        for &(id, v) in candidates.iter().skip(1) {
            if v > best.1 || (v == best.1 && id < best.0) {
                best = (id, v);
            }
        }
        out.push((best.0, 1.0));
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

/// Public helper: build the exact target distribution for one verify row from
/// raw logits, matching [`crate::sampler::Sampler`] semantics.
pub fn hy41_target_distribution(
    logits: &[f32],
    top_k: usize,
    temperature: f32,
    top_p: f32,
) -> Vec<(u32, f64)> {
    let mut candidates: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    let mut out = Vec::new();
    verify_distribution_from_candidates(&mut candidates, top_k, temperature, top_p, &mut out);
    out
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

/// Exact Dirac-delta Leviathan rejection step for one row: `p` is the target
/// distribution and `draft` is the deterministic draft token (draft proposal
/// distribution is a point mass on `draft`).
///
/// Returns `(accepted, emitted_token)`. With probability `p(draft)` the draft
/// is accepted and `emitted_token == draft`; otherwise a bonus token is drawn
/// from the residual `p(v)` for `v != draft`, renormalized by `1 - p(draft)`
/// (falling back to the full `p` when `1 - p(draft) <= 1e-12`).
pub fn hy41_dirac_rejection_step(
    p: &[(u32, f64)],
    draft: u32,
    rng: &mut impl Rng,
) -> (bool, u32) {
    if p.is_empty() {
        return (false, 0);
    }
    let p_d = p
        .iter()
        .find(|&&(id, _)| id == draft)
        .map(|&(_, pr)| pr)
        .unwrap_or(0.0);
    let u = rng.gen::<f64>();
    if p_d > 0.0 && u < p_d {
        return (true, draft);
    }
    let denom = 1.0 - p_d;
    if denom <= 1e-12 {
        return (false, sample_token_from_dist(p, rng));
    }
    let u2 = rng.gen::<f64>();
    let mut acc = 0.0f64;
    let mut last = None;
    for &(id, prob) in p {
        if id == draft {
            continue;
        }
        let r = prob / denom;
        if r > 0.0 {
            last = Some(id);
            acc += r;
            if u2 < acc {
                return (false, id);
            }
        }
    }
    (false, last.unwrap_or_else(|| p[0].0))
}

/// Exact Dirac-delta Leviathan rejection sampling over a verify batch, given a
/// per-row candidate provider (`fill_row`). Returns `(emitted, n_accepted)`.
fn sample_verify_step_dirac<F>(
    m: usize,
    n_drafted: usize,
    drafts: &[u32],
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
        verify_distribution_from_candidates(&mut candidates, top_k, temperature, top_p, &mut p);
        if p.is_empty() {
            break;
        }
        if i == n_drafted {
            emitted.push(sample_token_from_dist(&p, rng));
            break;
        }
        let (accepted, tok) = hy41_dirac_rejection_step(&p, drafts[i], rng);
        emitted.push(tok);
        if accepted {
            n_accepted += 1;
        } else {
            break;
        }
    }
    (emitted, n_accepted)
}

impl Hy41Model {
    /// Load a Hy4.1-flash model from a multi-split [`GgufSet`].
    pub fn load(gguf: Arc<GgufSet>, opts: Hy41LoadOptions) -> Result<Self> {
        let max_ctx = opts.max_ctx;
        ensure!(max_ctx > 0, "max_ctx must be > 0");
        let cfg = gguf
            .hy41_config(max_ctx)
            .context("failed to parse hy_v4_flash config from GGUF")?;
        validate_ctx(&cfg, max_ctx)?;
        let ubatch_max = opts
            .ubatch_max
            .clamp(1, MAX_UBATCH)
            .min(cfg.max_ctx.max(1));

        let n_embd = cfg.n_embd;
        let hc = cfg.hc_mult;
        let n_vocab = cfg.n_vocab;
        // Keep GPU-uploaded GGUF pages warm in the host page cache whenever the
        // model fits comfortably in RAM; only evict when model files exceed 78%
        // of host RAM (large Q4_K_M on tight RAM). This makes model swaps fast
        // because the backbone + hot experts never re-read from disk.
        let evict_pages = should_evict_pages(&gguf);

        let tok_embd_cpu = CpuTensor::from_gguf(Arc::clone(&gguf), "token_embd.weight")
            .context("missing token_embd.weight")?;
        detect_dtype(
            "token_embd.weight",
            tok_embd_cpu.byte_len(),
            n_vocab * n_embd,
            &MLA_ABSORB_DTYPES,
        )?;

        let load_stream = CudaStream::new().context("creating weight-load CUDA stream")?;
        let mut uploader = PinnedUploader::with_default_chunk()
            .context("allocating pinned weight upload staging")?;

        let output_hc_fn = load_gpu_f32(
            &gguf,
            "output_hc_fn.weight",
            hc * hc * n_embd,
            &mut uploader,
            &load_stream,
            evict_pages,
        )?;
        let output_hc_base = load_gpu_f32(
            &gguf,
            "output_hc_base.weight",
            hc,
            &mut uploader,
            &load_stream,
            evict_pages,
        )?;
        let output_hc_scale = load_gpu_f32(
            &gguf,
            "output_hc_scale.weight",
            1,
            &mut uploader,
            &load_stream,
            evict_pages,
        )?;
        let output_norm = load_gpu_f32(
            &gguf,
            "output_norm.weight",
            n_embd,
            &mut uploader,
            &load_stream,
            evict_pages,
        )?;
        let output_bytes = gguf.tensor_bytes("output.weight")?;
        let mut output_weight_dtype = detect_dtype(
            "output.weight",
            output_bytes.len(),
            n_vocab * n_embd,
            &[
                GgmlType::Bf16,
                GgmlType::Q8_0,
                GgmlType::Q4K,
                GgmlType::Q6K,
                GgmlType::F32,
                GgmlType::F16,
            ],
        )?;
        let output_weight = if output_weight_dtype == GgmlType::Bf16
            && !opts.keep_lm_head_bf16
            && n_embd % 32 == 0
        {
            let q8 = quantize_bf16_matrix_to_q8_0(output_bytes, n_vocab, n_embd)
                .context("quantizing output.weight BF16 -> Q8_0")?;
            tracing::info!(
                "lm_head quantized BF16 -> Q8_0: {:.1} MiB -> {:.1} MiB",
                output_bytes.len() as f64 / (1024.0 * 1024.0),
                q8.len() as f64 / (1024.0 * 1024.0)
            );
            let mut buf = DeviceBuf::alloc(q8.len())
                .context("allocating quantized lm_head weight")?;
            uploader
                .upload_slice(&mut buf, 0, &q8, &load_stream)
                .context("uploading quantized lm_head weight")?;
            output_weight_dtype = GgmlType::Q8_0;
            buf
        } else {
            let mut buf = DeviceBuf::alloc(output_bytes.len())
                .context("allocating lm_head weight")?;
            uploader
                .upload_slice(&mut buf, 0, output_bytes, &load_stream)
                .context("uploading lm_head weight")?;
            buf
        };
        if evict_pages {
            gguf.advise_dontneed_tensor("output.weight");
        }

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let compress_backbone_q4k = !opts.keep_backbone_q8;
        let mut q4_stage = DeviceBuf::alloc(0).context("allocating Q4_K staging placeholder")?;
        for l in 0..cfg.n_layer {
            layers.push(
                load_layer_weights(
                    &gguf,
                    &cfg,
                    l,
                    compress_backbone_q4k,
                    &mut q4_stage,
                    &mut uploader,
                    &load_stream,
                    evict_pages,
                )
                .with_context(|| format!("loading layer {l} weights"))?,
            );
        }
        // Drain the Q4_K staging repacks before the temporary staging
        // allocation is released; remaining pinned uploads finish after the
        // optional full-layer GPU expert loads below.
        load_stream.sync()?;
        drop(q4_stage);
        let (backbone_saved_bytes, backbone_saved_mats) =
            backbone_q4k_saved_stats(&cfg, &layers);
        if backbone_saved_mats > 0 {
            tracing::info!(
                backbone_q4k_saved_mib = backbone_saved_bytes as f64 / (1024.0 * 1024.0),
                backbone_q4k_matrices = backbone_saved_mats,
                "Hy4.1-flash backbone Q8_0 -> Q4_K_REPACK compression"
            );
        } else {
            tracing::info!(
                backbone_q4k_saved_mib = 0.0,
                backbone_q4k_matrices = 0,
                keep_backbone_q8 = opts.keep_backbone_q8,
                "Hy4.1-flash backbone Q8_0 -> Q4_K_REPACK compression"
            );
        }

        // Mode selection:
        //   gpu_moe_layers = Some(k) -> legacy full-layer offload of layers 1..=k
        //   gpu_moe_layers = None    -> Per-Layer Hot-Expert VRAM Cache across
        //                               all MoE layers (CPU cold experts from
        //                               zero-copy GGUF + GPU hot slots)
        let hot_mode = opts.gpu_moe_layers.is_none();
        let moe_count = cfg.n_layer.saturating_sub(cfg.n_layer_dense_lead);
        let gpu_moe_layers = match opts.gpu_moe_layers {
            Some(n) => n.min(moe_count),
            None => 0,
        };

        let mut cpu_moe_bytes = 0usize;
        if hot_mode {
            for l in cfg.n_layer_dense_lead..cfg.n_layer {
                let cpu = load_cpu_experts(&gguf, l)?;
                cpu_moe_bytes += cpu.bytes();
                layers[l].cpu_experts = Some(cpu);
            }
        } else {
            for l in cfg.n_layer_dense_lead..cfg.n_layer {
                let moe_index = l.saturating_sub(cfg.n_layer_dense_lead);
                if moe_index < gpu_moe_layers {
                    layers[l].gpu_experts = Some(load_gpu_experts(
                        &gguf,
                        &cfg,
                        l,
                        &mut uploader,
                        &load_stream,
                        evict_pages,
                    )?);
                } else {
                    let cpu = load_cpu_experts(&gguf, l)?;
                    cpu_moe_bytes += cpu.bytes();
                    layers[l].cpu_experts = Some(cpu);
                }
            }
        }
        // Drain all asynchronous pinned uploads before the pinned staging
        // memory and load stream are released and the model is used.
        uploader.finish(&load_stream)?;
        load_stream.sync()?;
        drop(uploader);
        drop(load_stream);

        let engram_table = open_engram(&cfg, &gguf, opts.engram_cache_mb)?;

        let mut model = Self::from_parts_inner(
            cfg.clone(),
            Some(Arc::clone(&gguf)),
            Hy41RawParts {
                tok_embd_cpu,
                output_hc_fn,
                output_hc_base,
                output_hc_scale,
                output_norm,
                output_weight,
                output_weight_dtype,
                layers,
                engram_table,
            },
            &opts,
            gpu_moe_layers,
            hot_mode,
        )?;
        model.cpu_moe_bytes = cpu_moe_bytes;

        // Parallel CPU MoE pre-warming eliminates cold NVMe page-fault spikes
        // on the first prefill/decode passes. It runs on a detached background
        // thread so `Hy41Model::load` returns immediately (fast `/health`) and
        // pages are warmed while the server finishes startup.
        if !opts.no_prewarm && cpu_moe_bytes > 0 {
            let threads = if opts.cpu_threads > 0 {
                opts.cpu_threads
            } else {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            }
            .clamp(1, 16);
            let infos: Vec<PrewarmLayerInfo> = model
                .layers
                .iter()
                .enumerate()
                .filter_map(|(l, layer)| {
                    layer.cpu_experts.as_ref()?;
                    let cached_mask = layer.hot_experts.as_ref().map(|hot| {
                        (0..cfg.n_expert)
                            .map(|e| {
                                e < hot.state.expert_to_slot.len()
                                    && hot.state.expert_to_slot[e] >= 0
                            })
                            .collect::<Vec<bool>>()
                    });
                    Some(PrewarmLayerInfo {
                        layer: l,
                        cached_mask,
                    })
                })
                .collect();
            if !infos.is_empty() {
                let gguf_bg = Arc::clone(&gguf);
                let n_expert = cfg.n_expert;
                let bg_threads = threads.min(4).max(1);
                match std::thread::Builder::new()
                    .name("hy41-prewarm".to_string())
                    .spawn(move || {
                        let t0 = std::time::Instant::now();
                        match prewarm_cpu_moe(&gguf_bg, &infos, n_expert, bg_threads, evict_pages) {
                            Ok(warmed_bytes) => {
                                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                tracing::info!(
                                    prewarm_threads = bg_threads,
                                    prewarm_ms = ms,
                                    prewarm_gb = warmed_bytes as f64
                                        / (1024.0 * 1024.0 * 1024.0),
                                    "Hy4.1-flash CPU MoE pre-warm complete"
                                );
                            }
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    "Hy4.1-flash CPU MoE pre-warm failed"
                                );
                            }
                        }
                    }) {
                    Ok(_handle) => {} // detached background thread
                    Err(e) => tracing::warn!(
                        error = %e,
                        "failed to spawn Hy4.1-flash CPU MoE pre-warm thread"
                    ),
                }
            }
        }

        let gpu_non_expert_mib = (model.vram_bytes.saturating_sub(
            (0..model.gpu_moe_layers)
                .filter_map(|i| model.layers.get(cfg.n_layer_dense_lead + i))
                .filter_map(|l| l.gpu_experts.as_ref())
                .map(|e| e.vram_bytes())
                .sum::<usize>(),
        )) as f64
            / (1024.0 * 1024.0);
        let gpu_moe_mib = (model.vram_bytes as f64) / (1024.0 * 1024.0)
            - gpu_non_expert_mib;
        let moe_total = cfg.n_layer.saturating_sub(cfg.n_layer_dense_lead);
        let cpu_moe_mib = cpu_moe_bytes as f64 / (1024.0 * 1024.0);
        let kv_index_bytes = kv_cache_bytes(&cfg, ubatch_max)?
            + indexer_cache_bytes(&cfg, ubatch_max)?;
        tracing::info!(
            gpu_non_expert_mib,
            gpu_kv_index_mib = kv_index_bytes as f64 / (1024.0 * 1024.0),
            gpu_moe_layers = model.gpu_moe_layers,
            expert_cache_slots = model.hot_cache_slots,
            moe_total_layers = moe_total,
            gpu_moe_mib,
            cpu_moe_layers = moe_total.saturating_sub(model.gpu_moe_layers),
            cpu_moe_mib,
            cpu_threads = model.cpu_moe_pool.as_ref().map(|p| p.threads()).unwrap_or(0),
            avx512_vnni = CpuMoePool::has_avx512_vnni(),
            engram_backend = if model.engram_table.is_some() { "nvme-pread" } else { "none" },
            engram_cache_mb = opts.engram_cache_mb,
            keep_gpu_pages_in_ram = !evict_pages,
            total_vram_mib = model.vram_bytes as f64 / (1024.0 * 1024.0),
            "Hy4.1-flash hybrid placement ready"
        );
        Ok(model)
    }

    /// Construct a model directly from already-prepared GPU/CPU weights (used
    /// by synthetic integration tests). KV/IndexPool caches and workspaces are
    /// allocated from `opts`.
    pub fn from_raw_for_test(
        cfg: Hy41Config,
        parts: Hy41RawParts,
        opts: Hy41LoadOptions,
    ) -> Result<Self> {
        ensure!(cfg.max_ctx > 0, "max_ctx must be > 0");
        let mut cfg = cfg;
        if opts.max_ctx > 0 {
            cfg.max_ctx = opts.max_ctx;
        }
        validate_ctx(&cfg, cfg.max_ctx)?;
        let gpu_layers_in_parts = (0..cfg.n_layer)
            .filter(|&l| l >= cfg.n_layer_dense_lead)
            .filter(|&l| {
                parts
                    .layers
                    .get(l)
                    .map(|lw| lw.gpu_experts.is_some())
                    .unwrap_or(false)
            })
            .count();
        let resolved = opts.gpu_moe_layers.unwrap_or(gpu_layers_in_parts);
        let moe_count = cfg.n_layer.saturating_sub(cfg.n_layer_dense_lead);
        let resolved = resolved.min(moe_count);
        let has_cpu_moe_in_parts = parts.layers.iter().any(|l| l.cpu_experts.is_some());
        let hot_cache_requested =
            opts.gpu_moe_layers.is_none() && gpu_layers_in_parts == 0 && has_cpu_moe_in_parts;
        let mut model =
            Self::from_parts_inner(cfg, None, parts, &opts, resolved, hot_cache_requested)?;
        let mut cpu_bytes = 0usize;
        for l in &model.layers {
            if let Some(cpu) = &l.cpu_experts {
                cpu_bytes += cpu.bytes();
            }
        }
        model.cpu_moe_bytes = cpu_bytes;
        Ok(model)
    }

    fn from_parts_inner(
        cfg: Hy41Config,
        gguf: Option<Arc<GgufSet>>,
        parts: Hy41RawParts,
        opts: &Hy41LoadOptions,
        gpu_moe_layers: usize,
        hot_cache_requested: bool,
    ) -> Result<Self> {
        let max_ctx = cfg.max_ctx;
        validate_ctx(&cfg, max_ctx)?;
        ensure!(
            parts.layers.len() == cfg.n_layer,
            "expected {} layers, got {}",
            cfg.n_layer,
            parts.layers.len()
        );
        ensure!(
            cfg.engram_layers.is_empty() || parts.engram_table.is_some(),
            "config has {} Engram layers but no EngramTable was provided",
            cfg.engram_layers.len()
        );
        let ubatch_max = opts
            .ubatch_max
            .clamp(1, MAX_UBATCH)
            .min(max_ctx.max(1));

        let stream = CudaStream::new().context("creating CUDA stream")?;
        let cublas = CublasHandle::new().context("creating cuBLAS handle")?;
        cublas.set_stream(&stream)?;

        let kv_row = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let mut kv_caches = Vec::with_capacity(cfg.n_layer);
        let mut cache_caps = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let cap = layer_cache_cap(&cfg, l, ubatch_max);
            let bytes = mul_bytes(cap * kv_row, 2, "kv cache")?;
            kv_caches.push(alloc_dev(bytes, &format!("layer {l} KV cache"))?);
            cache_caps.push(cap);
        }

        let idx_dim = cfg.indexer_head_dim;
        let max_pools = max_pools_for(&cfg);
        let mut indexer_caches = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            if cfg.has_indexer(l) {
                let lid_bytes = mul_bytes(max_ctx * (2 * idx_dim), 2, "lid cache")?;
                let pool_bytes = mul_bytes(max_pools * idx_dim, 2, "pool_k cache")?;
                indexer_caches.push(Some(Hy41IndexerCache {
                    lid_cache: alloc_dev(lid_bytes, &format!("layer {l} lid cache"))?,
                    pool_k_cache: alloc_dev(pool_bytes, &format!("layer {l} pool_k cache"))?,
                    pool_built_count: 0,
                }));
            } else {
                indexer_caches.push(None);
            }
        }

        let promote_stage_bytes = if hot_cache_requested {
            let n_expert_cfg = cfg.n_expert.max(1);
            parts
                .layers
                .iter()
                .filter_map(|l| l.cpu_experts.as_ref())
                .map(|cpu| {
                    cpu.gate.byte_len() / n_expert_cfg
                        + cpu.up.byte_len() / n_expert_cfg
                        + cpu.down.byte_len() / n_expert_cfg
                })
                .max()
                .unwrap_or(0)
                .max(4096)
        } else {
            4096
        };
        let ws = Hy41Workspace::new(&cfg, ubatch_max, promote_stage_bytes)?;

        let has_cpu_moe = parts
            .layers
            .iter()
            .any(|l| l.cpu_experts.is_some());
        let cpu_moe_pool = if has_cpu_moe {
            Some(
                CpuMoePool::new(opts.cpu_threads)
                    .context("creating persistent CPU MoE worker pool")?,
            )
        } else {
            None
        };

        let n_embd = cfg.n_embd;
        let n_layer = cfg.n_layer;
        let n_expert = cfg.n_expert;
        let dense_lead = cfg.n_layer_dense_lead;
        let last_head_hidden_f16 = alloc_dev(n_embd * 2, "last_head_hidden_f16")?;
        let hot_expert_counts: Vec<Vec<u64>> = (0..n_layer)
            .map(|l| {
                if l < dense_lead {
                    Vec::new()
                } else {
                    vec![0u64; n_expert]
                }
            })
            .collect();
        let step_routed_counts: Vec<Vec<u64>> = hot_expert_counts.clone();
        let layer_graphs: Vec<Vec<Option<CudaGraph>>> = (0..n_layer)
            .map(|_| (0..MAX_VERIFY_ROWS).map(|_| None).collect())
            .collect();
        let layer0_graphs: Vec<Option<CudaGraph>> = (0..MAX_VERIFY_ROWS).map(|_| None).collect();
        let mid_graphs: Vec<Vec<[Option<CudaGraph>; 2]>> = (0..n_layer)
            .map(|_| (0..MAX_VERIFY_ROWS).map(|_| [None, None]).collect())
            .collect();
        let post_graphs: Vec<Vec<[Option<CudaGraph>; 3]>> = (0..n_layer)
            .map(|_| (0..MAX_VERIFY_ROWS).map(|_| [None, None, None]).collect())
            .collect();
        let head_graphs: Vec<[Option<CudaGraph>; 2]> =
            (0..MAX_VERIFY_ROWS).map(|_| [None, None]).collect();
        let mut model = Self {
            cfg,
            gguf,
            stream,
            cublas,
            tok_embd_cpu: parts.tok_embd_cpu,
            output_hc_fn: parts.output_hc_fn,
            output_hc_base: parts.output_hc_base,
            output_hc_scale: parts.output_hc_scale,
            output_norm: parts.output_norm,
            output_weight: parts.output_weight,
            output_weight_dtype: parts.output_weight_dtype,
            layers: parts.layers,
            kv_caches,
            cache_caps,
            indexer_caches,
            ws,
            engram_table: parts.engram_table,
            cpu_moe_pool,
            gpu_moe_layers,
            ubatch_max,
            vram_bytes: 0,
            cpu_moe_bytes: 0,
            current_pos: 0,
            cached_tokens: Vec::new(),
            rope_delta: 0,
            pool_mrope_pos: Vec::new(),
            hot_cache_slots: 0,
            hot_cache_min_slots: 0,
            hot_cache_total_experts: 0,
            hot_cache_hits: 0,
            hot_cache_total: 0,
            hot_expert_counts,
            step_routed_counts,
            profile_total_tokens: 0,
            freeze_decode_promotion: false,
            verify_step_counter: 0,
            prefill_hot_hits: 0,
            prefill_total_routes: 0,
            verify_hot_hits: 0,
            verify_total_routes: 0,
            verify_steps: 0,
            verify_committed_tokens: 0,
            verify_unique_cold_experts_total: 0,
            verify_cold_bytes_total: 0,
            verify_cpu_moe_ms_total: 0.0,
            dfly_steps: 0,
            dfly_total_drafted: 0,
            dfly_total_accepted: 0,
            lookup_steps: 0,
            lookup_total_drafted: 0,
            lookup_total_accepted: 0,
            promotions_applied: 0,
            use_cuda_graph: opts.use_cuda_graph,
            layer_graphs,
            layer0_graphs,
            mid_graphs,
            post_graphs,
            head_graphs,
            hot_mode: hot_cache_requested,
            use_dualpipe: opts.use_dualpipe,
            moe_cold_cap: opts.moe_cold_cap,
            moe_cold_mass: opts.moe_cold_mass,
            dualpipe_ws: None,
            dfly: None,
            last_head_hidden_f16,
            dfly_target_layers: Vec::new(),
            dfly_layer_slot: Vec::new(),
            dfly_saved_pools: Vec::new(),
            dfly_saved_active: Vec::new(),
            dfly_pool_rows: None,
            dfly_pool_row_stride: 0,
            dfly_forward_active: Vec::new(),
            dfly_export_enabled: false,
            prompt_lookup: PromptLookupDrafter::default_hy41(),
            t_verify_ema: [0.0, 55.0, 72.0, 88.0, 102.0, 115.0, 128.0, 140.0, 152.0],
            t_draft_ema: 2.15,
            use_prompt_lookup: opts.use_prompt_lookup,
            dfly_dynamic_len: opts.dfly_dynamic_len,
            spec_rng: StdRng::seed_from_u64(0),
            spec_rng_seed: None,
            verify_logits_host: Vec::new(),
            gpu_trace: None,
        };

        // Build per-layer Hot-Expert VRAM caches when in hot-cache mode.
        if hot_cache_requested {
            let moe_layers: Vec<usize> = (0..model.layers.len())
                .filter(|&l| {
                    model.layers[l].cpu_experts.is_some()
                        && model.layers[l].gpu_experts.is_none()
                })
                .collect();
            if !moe_layers.is_empty() {
                let base_vram = model.compute_vram_bytes();
                let reserve = if opts.reserve_dfly_vram {
                    DFLY_VRAM_RESERVE_BYTES
                } else {
                    0
                }
                .saturating_add(opts.extra_vram_reserve_bytes);
                let fixed = base_vram + VRAM_HEADROOM_MIB * 1024 * 1024 + reserve;
                let remaining = if std::env::var("BAKU2_VRAM_MB").is_err() {
                    match cuda_mem_info() {
                        Ok((free_bytes, total_bytes)) if free_bytes > 0 => {
                            let headroom: usize = 384 * 1024 * 1024;
                            let budget =
                                free_bytes.saturating_sub(reserve.saturating_add(headroom));
                            tracing::info!(
                                "hot_cache VRAM sizing: free={:.1} MiB total={:.1} MiB reserve={:.1} MiB headroom=384 MiB -> budget={:.1} MiB",
                                free_bytes as f64 / (1024.0 * 1024.0),
                                total_bytes as f64 / (1024.0 * 1024.0),
                                reserve as f64 / (1024.0 * 1024.0),
                                budget as f64 / (1024.0 * 1024.0),
                            );
                            budget
                        }
                        _ => vram_budget_bytes().saturating_sub(fixed),
                    }
                } else {
                    vram_budget_bytes().saturating_sub(fixed)
                };
                let n_latent = model.cfg.n_expert_latent;
                let n_ff_exp = model.cfg.n_ff_exp;

                let mut slots_per_layer = vec![0usize; n_layer];
                let mut calibrated = false;
                if let Some(profile) = opts.hot_experts.as_ref() {
                    profile
                        .validate_for(&model.cfg)
                        .context("validating calibrated hot-expert profile")?;
                    let exp_bytes: Vec<usize> = (0..n_layer)
                        .map(|l| {
                            model.layers[l]
                                .cpu_experts
                                .as_ref()
                                .map(|c| c.bytes() / n_expert.max(1))
                                .unwrap_or(0)
                        })
                        .collect();
                    slots_per_layer = if profile.has_step_counts() {
                        allocate_nonuniform_slots_by_step_savings(
                            &profile.step_counts,
                            &exp_bytes,
                            remaining,
                        )
                        .context("allocating non-uniform hot-expert slots (step savings)")?
                    } else {
                        allocate_nonuniform_slots(&profile.counts, &exp_bytes, remaining)
                            .context("allocating non-uniform hot-expert slots")?
                    };
                    calibrated = true;
                } else {
                    let uniform = match opts.expert_cache_slots {
                        Some(s) => s.min(n_expert),
                        None => {
                            let per_slot_total: usize = moe_layers
                                .iter()
                                .map(|&l| exp_bytes_of_layer(&model.layers[l], n_expert))
                                .sum();
                            if per_slot_total > 0 {
                                (remaining / per_slot_total).min(n_expert)
                            } else {
                                0
                            }
                        }
                    };
                    for &l in &moe_layers {
                        slots_per_layer[l] = uniform;
                    }
                }

                if slots_per_layer.iter().any(|&s| s > 0) {
                    // One shared double-buffered pinned uploader for all layers
                    // so initial hot-expert uploads stream at full PCIe DMA
                    // bandwidth with CPU packing overlapped.
                    let mut uploader = PinnedUploader::with_default_chunk()
                        .context("allocating pinned upload staging for hot expert cache")?;
                    if let Some(profile) = opts.hot_experts.as_ref() {
                        let effective_counts = profile.effective_counts();
                        for &l in &moe_layers {
                            let n_slots = slots_per_layer[l];
                            if n_slots == 0 {
                                continue;
                            }
                            let order = sorted_experts_by_count(&effective_counts[l]);
                            let top_experts: Vec<usize> =
                                order.into_iter().take(n_slots).collect();
                            // Seed calibrated slots with a light prior (2) and
                            // cold experts with 0 so token #1 starts warm while
                            // real prompt prefills (n_tokens >= 32) can quickly
                            // adapt slots to the active conversation's local hot
                            // experts.
                            let mut prior_hits = vec![0u64; n_expert];
                            for &e in &top_experts {
                                prior_hits[e] = 2;
                            }
                            let stream_ref = &model.stream;
                            let layer = &mut model.layers[l];
                            let cpu = layer
                                .cpu_experts
                                .as_ref()
                                .ok_or_else(|| anyhow!("layer {l}: missing CPU experts"))?;
                            let mut cache =
                                HotExpertLayerCache::new_from_cpu_with_experts_pinned(
                                    n_expert,
                                    n_slots,
                                    &top_experts,
                                    &prior_hits,
                                    cpu,
                                    n_latent,
                                    n_ff_exp,
                                    &mut uploader,
                                    stream_ref,
                                )
                                .with_context(|| {
                                    format!("layer {l}: building calibrated hot expert cache")
                                })?;
                            // Protect the top 55% workhorse slots from adaptive
                            // eviction during decode while keeping 45% adaptive.
                            let core_slots = (n_slots * 55) / 100;
                            cache
                                .state
                                .configure_prior(&effective_counts[l], core_slots);
                            layer.hot_experts = Some(cache);
                        }
                    } else {
                        for &l in &moe_layers {
                            let n_slots = slots_per_layer[l];
                            if n_slots == 0 {
                                continue;
                            }
                            let stream_ref = &model.stream;
                            let layer = &mut model.layers[l];
                            let cpu = layer
                                .cpu_experts
                                .as_ref()
                                .ok_or_else(|| anyhow!("layer {l}: missing CPU experts"))?;
                            let initial: Vec<usize> = (0..n_slots).collect();
                            let hits = vec![0u64; n_expert];
                            let cache =
                                HotExpertLayerCache::new_from_cpu_with_experts_pinned(
                                    n_expert,
                                    n_slots,
                                    &initial,
                                    &hits,
                                    cpu,
                                    n_latent,
                                    n_ff_exp,
                                    &mut uploader,
                                    stream_ref,
                                )
                                .with_context(|| format!("layer {l}: building hot expert cache"))?;
                            layer.hot_experts = Some(cache);
                        }
                    }
                    uploader.finish(&model.stream)?;
                }

                let hot_slots: Vec<usize> = moe_layers
                    .iter()
                    .map(|&l| {
                        model.layers[l]
                            .hot_experts
                            .as_ref()
                            .map(|h| h.n_slots)
                            .unwrap_or(0)
                    })
                    .collect();
                let total_experts: usize = hot_slots.iter().sum();
                if total_experts > 0 {
                    let min_slots = *hot_slots.iter().min().unwrap_or(&0);
                    let max_slots = *hot_slots.iter().max().unwrap_or(&0);
                    let avg_slots = total_experts as f64 / hot_slots.len() as f64;
                    model.hot_cache_slots = max_slots;
                    model.hot_cache_min_slots = min_slots;
                    model.hot_cache_total_experts = total_experts;
                    tracing::info!(
                        "hot_cache: {} experts (min={} avg={:.1} max={}) calibrated={}",
                        total_experts,
                        min_slots,
                        avg_slots,
                        max_slots,
                        calibrated
                    );
                } else {
                    tracing::info!(
                        "hot_cache: 0 experts (min=0 avg=0.0 max=0) remaining_vram_bytes={}",
                        remaining
                    );
                }
            }
        }
        model.vram_bytes = model.compute_vram_bytes();
        Ok(model)
    }

    fn compute_vram_bytes(&self) -> usize {
        // `tok_embd_cpu` lives in host memory (zero VRAM); only the small
        // per-batch `ws.tok_embd_dev` staging buffer counts via `ws`.
        let mut total = self.output_hc_fn.bytes()
            + self.output_hc_base.bytes()
            + self.output_hc_scale.bytes()
            + self.output_norm.bytes()
            + self.output_weight.bytes();
        for l in &self.layers {
            total += l.vram_bytes();
        }
        for c in &self.kv_caches {
            total += c.bytes();
        }
        for c in self.indexer_caches.iter().flatten() {
            total += c.lid_cache.bytes() + c.pool_k_cache.bytes();
        }
        total += self.ws.vram_bytes();
        total += self.last_head_hidden_f16.bytes();
        if let Some(rows) = &self.dfly_pool_rows {
            total += rows.bytes();
        }
        for p in self.dfly_saved_pools.iter().flatten() {
            total += p.bytes();
        }
        total
    }

    pub fn config(&self) -> &Hy41Config {
        &self.cfg
    }

    /// Underlying multi-split GGUF set (None for synthetic `from_raw_for_test`).
    pub fn gguf(&self) -> Option<&GgufSet> {
        self.gguf.as_deref()
    }

    pub fn gpu_moe_layers(&self) -> usize {
        self.gpu_moe_layers
    }

    /// Number of hot experts cached per MoE layer (max slots per layer when a
    /// calibrated non-uniform profile is active; 0 in legacy/CPU-only mode).
    pub fn expert_cache_slots_per_layer(&self) -> usize {
        self.hot_cache_slots
    }

    /// `(min_slots, max_slots)` across layers with a hot-expert cache.
    pub fn hot_cache_slot_range(&self) -> (usize, usize) {
        (self.hot_cache_min_slots, self.hot_cache_slots)
    }

    /// Total number of cached hot experts across all MoE layers.
    pub fn hot_cache_total_experts(&self) -> usize {
        self.hot_cache_total_experts
    }

    /// `(hot_hits, total_routed_selections)` for the dynamic hot-expert cache.
    pub fn hot_cache_stats(&self) -> (u64, u64) {
        (self.hot_cache_hits, self.hot_cache_total)
    }

    /// Whether decode/verify-time online hot-expert promotion is frozen.
    pub fn freeze_decode_promotion(&self) -> bool {
        self.freeze_decode_promotion
    }

    /// Enable or disable per-layer SWA CUDA Graph capture/replay.
    pub fn set_use_cuda_graph(&mut self, enabled: bool) {
        self.use_cuda_graph = enabled;
        if let Some(dfly) = self.dfly.as_mut() {
            dfly.set_use_cuda_graph(enabled);
        }
    }

    pub fn cuda_graph_enabled(&self) -> bool {
        self.use_cuda_graph
    }

    /// Enable or disable the DualPipe microbatch-overlapped verification
    /// schedule for `M = 4..=8` speculative batches.
    pub fn set_use_dualpipe(&mut self, enabled: bool) {
        self.use_dualpipe = enabled;
    }

    /// Whether DualPipe verification is enabled.
    pub fn use_dualpipe(&self) -> bool {
        self.use_dualpipe
    }

    /// Set or clear the hot-aware cold-tail expert cap (`None` = Exact).
    pub fn set_moe_cold_cap(&mut self, cap: Option<usize>) {
        self.moe_cold_cap = cap;
    }

    /// Set or clear the hot-aware weight-mass cold pruning target (`None` = Exact).
    pub fn set_moe_cold_mass(&mut self, mass: Option<f32>) {
        self.moe_cold_mass = mass.filter(|&m| m.is_finite() && m > 0.0 && m < 1.0);
    }

    /// Number of captured CUDA Graphs (Layer 0, pre-MoE layers, post-MoE
    /// tails, and final head, across batch sizes/modes) for diagnostics/tests.
    pub fn cuda_graph_captured_count(&self) -> usize {
        let is_cap =
            |g: &Option<CudaGraph>| usize::from(g.as_ref().map(|g| g.is_captured()).unwrap_or(false));
        let layer0: usize = self.layer0_graphs.iter().map(is_cap).sum();
        let layers: usize = self.layer_graphs.iter().flatten().map(is_cap).sum();
        let mid: usize = self
            .mid_graphs
            .iter()
            .flat_map(|v| v.iter())
            .flat_map(|a| a.iter())
            .map(is_cap)
            .sum();
        let post: usize = self
            .post_graphs
            .iter()
            .flat_map(|v| v.iter())
            .flat_map(|a| a.iter())
            .map(is_cap)
            .sum();
        let head: usize = self
            .head_graphs
            .iter()
            .flat_map(|a| a.iter())
            .map(is_cap)
            .sum();
        layer0 + layers + mid + post + head
    }

    /// Number of captured mid-MoE (Shared Expert + optional GPU hot experts)
    /// CUDA Graphs across layers, batch sizes, and modes (diagnostics/tests).
    pub fn mid_graph_captured_count(&self) -> usize {
        let is_cap =
            |g: &Option<CudaGraph>| usize::from(g.as_ref().map(|g| g.is_captured()).unwrap_or(false));
        self.mid_graphs
            .iter()
            .flat_map(|v| v.iter())
            .flat_map(|a| a.iter())
            .map(is_cap)
            .sum()
    }

    /// Number of layers whose `attn_q_a` / `attn_kv_a_mqa` / `attn_gate`
    /// weights are stacked into a single `attn_qkvg` matrix (diagnostics/tests).
    pub fn fused_qkvg_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| l.attn_qkvg.is_some())
            .count()
    }

    /// Export live accumulated routed-expert selection counts as a calibrated
    /// [`HotExpertProfile`]. Both raw token hits (`counts`) and
    /// verify-step-deduplicated hits (`step_counts`) are populated.
    pub fn export_hot_expert_profile(&self) -> HotExpertProfile {
        HotExpertProfile {
            n_layer: self.cfg.n_layer,
            n_expert: self.cfg.n_expert,
            total_tokens: self.profile_total_tokens,
            counts: self.hot_expert_counts.clone(),
            step_counts: self.step_routed_counts.clone(),
        }
    }

    /// Rich per-run hot-cache + speculative-decoding telemetry snapshot.
    pub fn hot_cache_telemetry(&self) -> Hy41HotCacheTelemetry {
        let mut slots: Vec<usize> = Vec::new();
        let mut cache_bytes = 0usize;
        for layer in &self.layers {
            if let Some(hot) = &layer.hot_experts {
                slots.push(hot.n_slots);
                cache_bytes += hot.vram_bytes();
            }
        }
        let slots_total: usize = slots.iter().sum();
        let slots_min = slots.iter().copied().min().unwrap_or(0);
        let slots_max = slots.iter().copied().max().unwrap_or(0);
        let slots_mean = if slots.is_empty() {
            0.0
        } else {
            slots_total as f64 / slots.len() as f64
        };
        Hy41HotCacheTelemetry {
            slots_min,
            slots_mean,
            slots_max,
            slots_total,
            cache_mib: cache_bytes as f64 / (1024.0 * 1024.0),
            prefill_hot_hits: self.prefill_hot_hits,
            prefill_total_routes: self.prefill_total_routes,
            verify_hot_hits: self.verify_hot_hits,
            verify_total_routes: self.verify_total_routes,
            verify_steps: self.verify_steps,
            verify_committed_tokens: self.verify_committed_tokens,
            verify_unique_cold_experts_total: self.verify_unique_cold_experts_total,
            verify_cold_bytes_total: self.verify_cold_bytes_total,
            verify_cpu_moe_ms_total: self.verify_cpu_moe_ms_total,
            dfly_steps: self.dfly_steps,
            dfly_total_drafted: self.dfly_total_drafted,
            dfly_total_accepted: self.dfly_total_accepted,
            lookup_steps: self.lookup_steps,
            lookup_total_drafted: self.lookup_total_drafted,
            lookup_total_accepted: self.lookup_total_accepted,
            promotions_applied: self.promotions_applied,
        }
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    pub fn cpu_moe_bytes(&self) -> usize {
        self.cpu_moe_bytes
    }

    /// Engram row cache `(hits, misses)` counters.
    pub fn engram_cache_stats(&self) -> (u64, u64) {
        self.engram_table
            .as_ref()
            .map(|t| t.cache_stats())
            .unwrap_or((0, 0))
    }

    /// Clear the KV/IndexPool caches and prefix-cache state. Captured
    /// per-layer CUDA Graphs stay valid across resets because they reference
    /// stable device buffers and read positions from `ws.positions`.
    pub fn reset_cache(&mut self) -> Result<()> {
        self.current_pos = 0;
        self.cached_tokens.clear();
        self.rope_delta = 0;
        self.pool_mrope_pos.clear();
        self.prompt_lookup.reset();
        self.spec_rng_seed = None;
        for c in self.indexer_caches.iter_mut().flatten() {
            c.pool_built_count = 0;
        }
        for layer in self.layers.iter_mut() {
            if let Some(hot) = layer.hot_experts.as_mut() {
                hot.state.decay_for_conversation_reset();
            }
        }
        // Reset per-run telemetry counters.
        self.hot_cache_hits = 0;
        self.hot_cache_total = 0;
        self.verify_step_counter = 0;
        self.prefill_hot_hits = 0;
        self.prefill_total_routes = 0;
        self.verify_hot_hits = 0;
        self.verify_total_routes = 0;
        self.verify_steps = 0;
        self.verify_committed_tokens = 0;
        self.verify_unique_cold_experts_total = 0;
        self.verify_cold_bytes_total = 0;
        self.verify_cpu_moe_ms_total = 0.0;
        self.dfly_steps = 0;
        self.dfly_total_drafted = 0;
        self.dfly_total_accepted = 0;
        self.lookup_steps = 0;
        self.lookup_total_drafted = 0;
        self.lookup_total_accepted = 0;
        self.promotions_applied = 0;
        Ok(())
    }

    fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    /// Prefill `tokens` starting from the current sequence position.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let start = self.current_pos;
        self.prefill_from(tokens, start)
    }

    /// Prefix-cache-aware prefill. Returns `(last_token_logits, reused_tokens)`.
    pub fn prefill_with_prefix_cache(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(
            !tokens.is_empty(),
            "prefix-cache prefill requires at least one token"
        );
        ensure!(
            tokens.len() <= self.cfg.max_ctx,
            "prefill length {} exceeds max_ctx {}",
            tokens.len(),
            self.cfg.max_ctx
        );
        let common =
            Self::common_prefix_len(&self.cached_tokens, tokens).min(tokens.len().saturating_sub(1));
        let prev_len = self.cached_tokens.len();
        let min_swa_headroom = (0..self.cfg.n_layer)
            .filter(|&l| self.cfg.is_swa(l))
            .map(|l| {
                self.cache_caps[l]
                    .saturating_sub(self.cfg.swa_window)
                    .saturating_add(1)
            })
            .min()
            .unwrap_or(usize::MAX);
        let reusable = common > 0
            && (prev_len <= common || prev_len.saturating_sub(common) <= min_swa_headroom);
        let reused = if reusable {
            self.cached_tokens.truncate(common);
            self.current_pos = common;
            let kpool = self.cfg.indexer_kpool.max(1);
            let built = common / kpool;
            for c in self.indexer_caches.iter_mut().flatten() {
                c.pool_built_count = c.pool_built_count.min(built);
            }
            common
        } else {
            self.reset_cache()?;
            0
        };
        let logits = self.prefill_from(&tokens[reused..], reused)?;
        Ok((logits, reused))
    }

    fn swa_safe_chunk(&self) -> usize {
        let has_swa = (0..self.cfg.n_layer).any(|l| self.cfg.is_swa(l));
        if !has_swa {
            return self.ubatch_max;
        }
        let min_cap = (0..self.cfg.n_layer)
            .filter(|&l| self.cfg.is_swa(l))
            .map(|l| self.cache_caps[l])
            .min()
            .unwrap_or(self.cfg.swa_window.max(1));
        (min_cap.saturating_sub(self.cfg.swa_window) + 1).max(1)
    }

    fn prefill_from(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        // Text-only prefill always uses scalar 1D RoPE positions.
        self.rope_delta = 0;
        self.pool_mrope_pos.clear();
        let total = tokens.len();
        ensure!(
            start + total <= self.cfg.max_ctx,
            "prefill positions {}..{} exceed max_ctx {}",
            start,
            start + total,
            self.cfg.max_ctx
        );
        // Reconstruct the exact preceding token context.
        if self.cached_tokens.len() >= start {
            self.cached_tokens.truncate(start);
        } else {
            self.cached_tokens.clear();
        }
        let mut offset = 0usize;
        let mut last_logits: Option<Vec<f32>> = None;
        let safe_chunk = self.swa_safe_chunk();

        while offset < total {
            let pos = start + offset;
            let remaining = total - offset;
            let mut chunk = remaining.min(self.ubatch_max).min(safe_chunk);
            chunk = chunk.max(1);
            let chunk_tokens = &tokens[offset..offset + chunk];
            let is_last = offset + chunk == total;
            let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);
            self.forward_chunk(
                chunk_tokens,
                pos,
                prev.as_slice(),
                if is_last {
                    LogitsMode::LastOnly
                } else {
                    LogitsMode::None
                },
            )
                .with_context(|| {
                    format!(
                        "prefill positions {}..{}",
                        pos,
                        pos + chunk
                    )
                })?;
            self.cached_tokens.extend_from_slice(chunk_tokens);
            self.current_pos = pos + chunk;
            if is_last {
                last_logits = Some(self.read_logits()?);
            }
            offset += chunk;
        }
        last_logits.ok_or_else(|| anyhow!("prefill produced no logits"))
    }

    /// Prefill a multimodal prompt (text + image embedding spans) from a clean
    /// cache and return the last-token logits.
    ///
    /// Always clears the KV/IndexPool/prefix cache so text prefix caching can
    /// never confuse image embeddings with text tokens. Sets `rope_delta` for
    /// subsequent decode and populates per-pool M-RoPE positions for IndexPool.
    pub fn prefill_multimodal(&mut self, mm: &MultimodalPrompt) -> Result<Vec<f32>> {
        let total = mm.tokens.len();
        ensure!(total > 0, "multimodal prompt must contain at least one token");
        ensure!(
            mm.tokens.len() == mm.mrope_pos.len(),
            "multimodal prompt tokens.len()={} != mrope_pos.len()={}",
            mm.tokens.len(),
            mm.mrope_pos.len()
        );
        ensure!(
            total <= self.cfg.max_ctx,
            "multimodal prompt length {total} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        let n_embd = self.cfg.n_embd;
        let n_vocab = self.cfg.n_vocab;

        // Validate image spans: in-bounds, non-overlapping, exact embedding size.
        let mut spans: Vec<(usize, usize, &[u16])> = Vec::with_capacity(mm.image_spans.len());
        for (span_idx, (start, len, embd)) in mm.image_spans.iter().enumerate() {
            ensure!(*len > 0, "image span {span_idx} has zero length");
            let expected = len
                .checked_mul(n_embd)
                .ok_or_else(|| anyhow!("image span {span_idx} embedding size overflow"))?;
            ensure!(
                embd.len() == expected,
                "image span {span_idx} embd_f16 len {} != len {len} * n_embd {n_embd} ({expected})",
                embd.len()
            );
            let end = start
                .checked_add(*len)
                .ok_or_else(|| anyhow!("image span {span_idx} range overflow"))?;
            ensure!(
                end <= total,
                "image span {span_idx} range {start}..{end} exceeds token count {total}"
            );
            spans.push((*start, *len, embd.as_slice()));
        }
        spans.sort_by_key(|s| s.0);
        let mut prev_end = 0usize;
        for (i, &(start, len, _)) in spans.iter().enumerate() {
            ensure!(
                start >= prev_end,
                "image span {i} at {start} overlaps previous span ending at {prev_end}"
            );
            prev_end = start + len;
        }
        // Non-image tokens must be valid vocabulary ids.
        let mut span_cursor = 0usize;
        for (i, &token) in mm.tokens.iter().enumerate() {
            while span_cursor < spans.len() && i >= spans[span_cursor].0 + spans[span_cursor].1 {
                span_cursor += 1;
            }
            let in_span =
                span_cursor < spans.len() && i >= spans[span_cursor].0 && i < spans[span_cursor].0 + spans[span_cursor].1;
            if !in_span {
                ensure!(
                    (token as usize) < n_vocab,
                    "token id {token} at index {i} out of range 0..{n_vocab}"
                );
            }
        }

        // Clean cache: multimodal turns never reuse text prefix cache state.
        self.reset_cache()?;
        self.rope_delta = total as i32 - mm.next_rope_pos;
        let kpool = self.cfg.indexer_kpool.max(1);
        self.pool_mrope_pos.clear();
        for idx in (0..total).step_by(kpool) {
            self.pool_mrope_pos.push(mm.mrope_pos[idx]);
        }

        let safe_chunk = self.swa_safe_chunk();
        let mut offset = 0usize;
        let mut last_logits: Option<Vec<f32>> = None;
        while offset < total {
            let chunk = (total - offset)
                .min(self.ubatch_max)
                .min(safe_chunk)
                .max(1);
            let chunk_tokens = &mm.tokens[offset..offset + chunk];
            let chunk_mrope = &mm.mrope_pos[offset..offset + chunk];

            // Build per-chunk embedding overrides for any intersecting image spans.
            let mut overrides: Vec<Option<&[u16]>> = vec![None; chunk];
            for &(start, len, embd) in &spans {
                let end = start + len;
                if end <= offset || start >= offset + chunk {
                    continue;
                }
                let lo = start.max(offset);
                let hi = end.min(offset + chunk);
                for abs in lo..hi {
                    let local = abs - offset;
                    let row_idx = abs - start;
                    overrides[local] =
                        Some(&embd[row_idx * n_embd..(row_idx + 1) * n_embd]);
                }
            }

            let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);
            let is_last = offset + chunk == total;
            let mc = MmChunk {
                pos: chunk_mrope,
                embd_overrides: Some(&overrides),
            };
            self.forward_chunk_impl(
                chunk_tokens,
                offset,
                prev.as_slice(),
                if is_last {
                    LogitsMode::LastOnly
                } else {
                    LogitsMode::None
                },
                Some(&mc),
            )
            .with_context(|| format!("multimodal prefill positions {offset}..{}", offset + chunk))?;
            self.cached_tokens.extend_from_slice(chunk_tokens);
            self.current_pos = offset + chunk;
            if is_last {
                last_logits = Some(self.read_logits()?);
            }
            offset += chunk;
        }
        last_logits.ok_or_else(|| anyhow!("multimodal prefill produced no logits"))
    }

    /// Decode one token at absolute position `pos`, returning full logits.
    pub fn decode_token(&mut self, token: u32, pos: usize) -> Result<Vec<f32>> {
        ensure!(
            pos < self.cfg.max_ctx,
            "decode position {pos} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        if self.cached_tokens.len() >= pos {
            self.cached_tokens.truncate(pos);
        } else {
            self.cached_tokens.clear();
        }
        let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);
        self.forward_chunk(&[token], pos, prev.as_slice(), LogitsMode::LastOnly)
            .with_context(|| format!("decode at position {pos}"))?;
        self.cached_tokens.push(token);
        self.current_pos = pos + 1;
        self.note_decode_step(1);
        self.maybe_adaptive_promote_and_decay()?;
        self.read_logits()
    }

    /// Greedy single-token decode (copies only 4 bytes back from the GPU).
    pub fn decode_token_greedy(&mut self, token: u32, pos: usize) -> Result<u32> {
        ensure!(
            pos < self.cfg.max_ctx,
            "decode position {pos} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        if self.cached_tokens.len() >= pos {
            self.cached_tokens.truncate(pos);
        } else {
            self.cached_tokens.clear();
        }
        let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);
        self.forward_chunk(&[token], pos, prev.as_slice(), LogitsMode::LastOnly)
            .with_context(|| format!("decode at position {pos}"))?;
        argmax_f32(
            &self.ws.logits_f32,
            self.cfg.n_vocab,
            &mut self.ws.argmax_token,
            &self.stream,
        )?;
        let mut bytes = [0u8; 4];
        self.ws
            .argmax_token
            .copy_to_host_on(&mut bytes, self.stream.raw())?;
        self.stream.sync()?;
        self.cached_tokens.push(token);
        self.current_pos = pos + 1;
        self.note_decode_step(1);
        self.maybe_adaptive_promote_and_decay()?;
        Ok(i32::from_ne_bytes(bytes) as u32)
    }

    /// Advance the monotonic decode/verify step counter and telemetry.
    fn note_decode_step(&mut self, committed: u64) {
        self.verify_step_counter = self.verify_step_counter.saturating_add(1);
        self.verify_steps = self.verify_steps.saturating_add(1);
        self.verify_committed_tokens = self
            .verify_committed_tokens
            .saturating_add(committed);
    }

    /// Monotonic verify-step adaptive promotion scheduler: every 4 verify
    /// steps promote the single highest-gain adaptive expert across all
    /// hot-cached layers (core slots are protected, zero extra sync stall);
    /// every 8 verify steps decay the recent-timescale EWMA.
    fn maybe_adaptive_promote_and_decay(&mut self) -> Result<()> {
        let step = self.verify_step_counter;
        if step == 0 {
            return Ok(());
        }
        if step % 8 == 0 {
            for layer in self.layers.iter_mut() {
                if let Some(hot) = layer.hot_experts.as_mut() {
                    hot.state.decay_recent();
                }
            }
        }
        if step % 4 != 0 {
            return Ok(());
        }
        let mut best: Option<(usize, usize, usize, f32)> = None;
        for (l, layer) in self.layers.iter().enumerate() {
            let Some(hot) = layer.hot_experts.as_ref() else {
                continue;
            };
            if let Some((slot, cold_e, gain)) = hot.state.pick_adaptive_promotion() {
                if best.map(|(_, _, _, g)| gain > g).unwrap_or(true) {
                    best = Some((l, slot, cold_e, gain));
                }
            }
        }
        let Some((l, slot, cold_e, _gain)) = best else {
            return Ok(());
        };
        let stream = &self.stream;
        let promote_stage = &mut self.ws.promote_stage;
        let layer = &mut self.layers[l];
        let Some(hot) = layer.hot_experts.as_mut() else {
            return Ok(());
        };
        let cpu = layer
            .cpu_experts
            .as_ref()
            .ok_or_else(|| anyhow!("layer {l}: missing CPU experts"))?;
        hot.upload_expert_pinned(cpu, cold_e, slot, promote_stage, stream)?;
        hot.state.apply_promotion(slot, cold_e);
        self.promotions_applied = self.promotions_applied.saturating_add(1);
        Ok(())
    }

    /// Attach the official DFly2.1 drafter from a `.safetensors` checkpoint
    /// using the Hy4.1-flash defaults.
    pub fn load_dfly21(&mut self, path: &Path) -> Result<()> {
        self.load_dfly21_with_config(path, Dfly21Config::hy41_flash())
    }

    /// Attach a DFly2.1 drafter with an explicit configuration (also used by
    /// synthetic tiny-geometry tests).
    pub fn load_dfly21_with_config(&mut self, path: &Path, dcfg: Dfly21Config) -> Result<()> {
        dcfg.validate_for_target(&self.cfg)
            .context("DFly2.1 config does not match target model")?;
        let drafter = DFly21Drafter::load(path, dcfg.clone(), &self.stream)
            .with_context(|| format!("loading DFly2.1 drafter {}", path.display()))?;
        let mut drafter = drafter;
        drafter.set_use_cuda_graph(self.use_cuda_graph);
        let n_sel = n_sel_pools_for(&self.cfg);
        let n_layers = dcfg.n_layers;
        let mut layer_slot = vec![None; self.cfg.n_layer];
        for (i, &tl) in dcfg.target_kv_layers.iter().enumerate() {
            layer_slot[tl] = Some(i);
        }
        let mut saved = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            saved.push(if n_sel > 0 {
                Some(alloc_dev(n_sel * 4, "DFly selection export")?)
            } else {
                None
            });
        }
        let pool_rows = if n_sel > 0 {
            Some(alloc_dev(
                n_layers * MAX_VERIFY_ROWS * n_sel * 4,
                "DFly pool row export",
            )?)
        } else {
            None
        };
        self.dfly_target_layers = dcfg.target_kv_layers.clone();
        self.dfly_layer_slot = layer_slot;
        self.dfly_saved_pools = saved;
        self.dfly_saved_active = vec![false; n_layers];
        self.dfly_forward_active = vec![false; n_layers];
        self.dfly_pool_rows = pool_rows;
        self.dfly_pool_row_stride = n_sel;
        self.dfly_export_enabled = true;
        // LastOnly head graphs conditionally include the `last_head_hidden_f16`
        // copy; invalidate them so they are recaptured with the drafter active.
        for g in self.head_graphs.iter_mut() {
            g[0] = None;
            g[1] = None;
        }
        self.dfly = Some(drafter);
        self.vram_bytes = self.compute_vram_bytes();
        Ok(())
    }

    /// Whether a DFly2.1 drafter is attached.
    pub fn has_dfly21(&self) -> bool {
        self.dfly.is_some()
    }

    fn fallback_greedy_step(
        &mut self,
        seed_token: u32,
        pos0: usize,
        prev_tokens: &[u32],
    ) -> Result<u32> {
        self.forward_chunk(&[seed_token], pos0, prev_tokens, LogitsMode::LastOnly)?;
        argmax_f32(
            &self.ws.logits_f32,
            self.cfg.n_vocab,
            &mut self.ws.argmax_token,
            &self.stream,
        )?;
        let mut bytes = [0u8; 4];
        self.ws
            .argmax_token
            .copy_to_host_on(&mut bytes, self.stream.raw())?;
        self.stream.sync()?;
        let bonus = i32::from_ne_bytes(bytes) as u32;
        self.cached_tokens.push(seed_token);
        self.current_pos = pos0 + 1;
        Ok(bonus)
    }

    /// One greedy speculative decoding step using the attached DFly2.1 drafter.
    ///
    /// `seed_token` is the already-sampled next token at position `pos0`; the
    /// target's state for position `pos0 - 1` must have been exported by the
    /// previous forward (prefill or speculative/decode step). Drafts up to
    /// `draft_n` tokens, verifies them in one batched target forward, rolls back
    /// the KV/IndexPool/prefix state to the accepted prefix, and returns the
    /// newly emitted tokens (accepted drafts + bonus/corrected token).
    /// Update `t_verify_ema[m]` only on steady-state (non-graph-capture) steps
    /// and maintain gentle monotonicity across `M = 1..=8` so a single noisy
    /// capture spike cannot poison dynamic draft-length selection.
    fn update_verify_ema(&mut self, m: usize, verify_ms: f64, graphs_before: usize) {
        if !(1..=8).contains(&m) || self.cuda_graph_captured_count() != graphs_before {
            return;
        }
        self.t_verify_ema[m] = 0.75 * self.t_verify_ema[m] + 0.25 * verify_ms;
        for k in (m + 1)..=8 {
            if self.t_verify_ema[k] < self.t_verify_ema[k - 1] + 2.0 {
                self.t_verify_ema[k] = self.t_verify_ema[k - 1] + 2.0;
            }
        }
        for k in (1..m).rev() {
            if self.t_verify_ema[k] > self.t_verify_ema[k + 1] - 2.0 {
                self.t_verify_ema[k] = (self.t_verify_ema[k + 1] - 2.0).max(10.0);
            }
        }
    }

    /// M=1 greedy fallback with verify-time EMA + telemetry + scheduler hook.
    fn fallback_greedy_spec_step(
        &mut self,
        seed_token: u32,
        pos0: usize,
        prev_tokens: &[u32],
    ) -> Result<Hy41SpecStepResult> {
        let graphs_before = self.cuda_graph_captured_count();
        let t_fb = std::time::Instant::now();
        let bonus = self.fallback_greedy_step(seed_token, pos0, prev_tokens)?;
        let verify_ms = t_fb.elapsed().as_secs_f64() * 1000.0;
        self.update_verify_ema(1, verify_ms, graphs_before);
        self.note_decode_step(1);
        self.maybe_adaptive_promote_and_decay()?;
        Ok(Hy41SpecStepResult {
            tokens: vec![bonus],
            n_drafted: 0,
            n_accepted: 0,
        })
    }

    /// Propose draft tokens for one speculative step: zero-cost prompt-lookup
    /// n-gram speculation first (when ready), otherwise DFly2.1 drafting with
    /// the dynamic draft-length scheduler. Returns `(drafts, used_lookup)`.
    fn propose_spec_drafts(
        &mut self,
        seed_token: u32,
        pos0: usize,
        draft_n: usize,
        conf_thresh: f32,
    ) -> Result<(Vec<u32>, bool)> {
        let max_batch_drafts = self.ubatch_max.min(MAX_VERIFY_ROWS).saturating_sub(1);
        let pos_room = if pos0 < self.cfg.max_ctx.saturating_sub(1) {
            self.cfg.max_ctx - 1 - pos0
        } else {
            0
        };
        let draft_cap = draft_n.min(max_batch_drafts).min(pos_room);

        // 0. Zero-cost prompt-lookup n-gram speculation (0 ms draft time).
        let mut drafts: Vec<u32> = Vec::new();
        let mut used_lookup = false;
        if self.use_prompt_lookup && draft_cap >= 2 && self.prompt_lookup.is_ready() {
            if let Some((lookup_drafts, _matched_n)) =
                self.prompt_lookup
                    .propose(&self.cached_tokens, seed_token, draft_cap)
            {
                drafts = lookup_drafts;
                used_lookup = true;
            }
        }

        if !used_lookup {
            self.prompt_lookup.tick_cooldown();
            let can_dfly = self.dfly.is_some() && pos0 > 0 && draft_cap > 0;
            if !can_dfly {
                return Ok((Vec::new(), false));
            }

            // 1. Draft with DFly2.1 using target state from position pos0 - 1.
            let prof_on = std::env::var("BAKU2_PROFILE").map(|v| v == "1").unwrap_or(false);
            let early_floor = if conf_thresh <= 0.0 {
                0.0
            } else if self.dfly_dynamic_len {
                0.15
            } else {
                conf_thresh
            };
            let t_dfly = std::time::Instant::now();
            let res = {
                let dfly = self
                    .dfly
                    .as_mut()
                    .ok_or_else(|| anyhow!("no DFly2.1 drafter attached"))?;
                let n_layers = dfly.cfg.n_layers;
                let mut selected: Vec<Option<&DeviceBuf>> = Vec::with_capacity(n_layers);
                for j in 0..n_layers {
                    if self.dfly_saved_active.get(j).copied().unwrap_or(false) {
                        selected.push(self.dfly_saved_pools[j].as_ref());
                    } else {
                        selected.push(None);
                    }
                }
                let kpool = self.cfg.indexer_kpool.max(1);
                let n_sel_pools = n_sel_pools_for(&self.cfg);
                let tok_embd_slice = self.tok_embd_cpu.as_slice()?;
                let ctx = DflyTargetCtx {
                    cublas: &self.cublas,
                    stream: &self.stream,
                    tok_embd: DflyTokenEmbd::Cpu(tok_embd_slice, self.tok_embd_cpu.dtype()),
                    output_weight: &self.output_weight,
                    output_weight_dtype: self.output_weight_dtype,
                    kv_caches: &self.kv_caches,
                    kv_cache_caps: &self.cache_caps,
                    selected_pools: &selected,
                    kpool,
                    n_sel_pools,
                };
                dfly.draft_tokens_with_confs(
                    seed_token,
                    pos0,
                    &self.last_head_hidden_f16,
                    draft_cap,
                    early_floor,
                    &ctx,
                )
                .context("DFly2.1 draft_tokens")?
            };
            let draft_ms = t_dfly.elapsed().as_secs_f64() * 1000.0;
            if prof_on {
                eprintln!(
                    "[PROF DFLY pos={pos0}] drafted={} in {:.2}ms",
                    res.tokens.len(),
                    draft_ms
                );
            }
            self.t_draft_ema = 0.75 * self.t_draft_ema + 0.25 * draft_ms;
            drafts = res.tokens;
            if conf_thresh > 0.0 && self.dfly_dynamic_len && !drafts.is_empty() {
                let m_star =
                    select_optimal_draft_len(&res.confs, self.t_draft_ema, &self.t_verify_ema);
                drafts.truncate(m_star.min(drafts.len()));
            }
            self.dfly_steps = self.dfly_steps.saturating_add(1);
            self.dfly_total_drafted = self
                .dfly_total_drafted
                .saturating_add(drafts.len() as u64);
        }
        Ok((drafts, used_lookup))
    }

    /// Commit the accepted speculative prefix: update acceptance telemetry,
    /// roll back `cached_tokens`/`current_pos`/IndexPool state, export target
    /// state for row `accepted`, and advance the decode-step scheduler.
    fn commit_speculative_prefix(
        &mut self,
        seed_token: u32,
        pos0: usize,
        drafts: &[u32],
        accepted: usize,
        used_lookup: bool,
    ) -> Result<()> {
        let n_drafted = drafts.len();
        if used_lookup {
            self.prompt_lookup.record_outcome(accepted);
            self.lookup_steps = self.lookup_steps.saturating_add(1);
            self.lookup_total_drafted = self
                .lookup_total_drafted
                .saturating_add(n_drafted as u64);
            self.lookup_total_accepted = self
                .lookup_total_accepted
                .saturating_add(accepted as u64);
        } else {
            self.dfly_total_accepted = self
                .dfly_total_accepted
                .saturating_add(accepted as u64);
        }

        // 3. Roll back prefix state to the accepted prefix. `cached_tokens`
        // already holds the untouched prefix before `pos0` (truncated above),
        // so only append the committed seed + accepted drafts.
        let new_pos = pos0 + 1 + accepted;
        self.cached_tokens.push(seed_token);
        self.cached_tokens.extend_from_slice(&drafts[..accepted]);
        self.current_pos = new_pos;
        let kpool = self.cfg.indexer_kpool.max(1);
        let built = new_pos / kpool;
        for c in self.indexer_caches.iter_mut().flatten() {
            c.pool_built_count = c.pool_built_count.min(built);
        }

        // 4. Export target state for row `accepted` (last committed token).
        {
            let stream = &self.stream;
            let n_embd = self.cfg.n_embd;
            copy_d2d(
                &mut self.last_head_hidden_f16,
                0,
                &self.ws.head_normed_batch_f16,
                accepted * n_embd * 2,
                n_embd * 2,
                stream,
            )?;
            let n_sel = self.dfly_pool_row_stride;
            let n_layers = self.dfly_saved_active.len();
            if n_sel > 0 {
                for j in 0..n_layers {
                    let active = self.dfly_forward_active.get(j).copied().unwrap_or(false);
                    self.dfly_saved_active[j] = active;
                    if active {
                        let src = self
                            .dfly_pool_rows
                            .as_ref()
                            .ok_or_else(|| anyhow!("DFly pool row export buffer missing"))?;
                        let dst = self.dfly_saved_pools[j]
                            .as_mut()
                            .ok_or_else(|| anyhow!("DFly selection buffer missing"))?;
                        let src_off = (j * MAX_VERIFY_ROWS + accepted) * n_sel * 4;
                        copy_d2d(dst, 0, src, src_off, n_sel * 4, stream)?;
                    }
                }
            }
        }

        self.note_decode_step((1 + accepted) as u64);
        self.maybe_adaptive_promote_and_decay()?;
        Ok(())
    }

    pub fn decode_speculative_step(
        &mut self,
        seed_token: u32,
        pos0: usize,
        draft_n: usize,
        conf_thresh: f32,
    ) -> Result<Hy41SpecStepResult> {
        ensure!(
            pos0 < self.cfg.max_ctx,
            "decode position {pos0} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        if self.cached_tokens.len() >= pos0 {
            self.cached_tokens.truncate(pos0);
        } else {
            self.cached_tokens.clear();
        }
        let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);

        // Multimodal turns (rope_delta != 0) use shifted M-RoPE decode
        // positions that DFly2.1's 1D-RoPE drafter does not model; fall back
        // to exact M=1 target decoding for these turns.
        if self.rope_delta != 0 {
            return self.fallback_greedy_spec_step(seed_token, pos0, prev.as_slice());
        }

        let (drafts, used_lookup) =
            self.propose_spec_drafts(seed_token, pos0, draft_n, conf_thresh)?;
        if drafts.is_empty() {
            // Low confidence at slot 0 / dynamic length 0: skip verification
            // and fall back to M=1.
            return self.fallback_greedy_spec_step(seed_token, pos0, prev.as_slice());
        }

        // 2. Batched greedy verification over [seed, drafts...].
        let n_drafted = drafts.len();
        let mut batch = Vec::with_capacity(1 + n_drafted);
        batch.push(seed_token);
        batch.extend_from_slice(&drafts);
        let graphs_before = self.cuda_graph_captured_count();
        let t_verify = std::time::Instant::now();
        self.forward_chunk(&batch, pos0, prev.as_slice(), LogitsMode::AllRows)
            .with_context(|| format!("speculative verify at position {pos0}"))?;
        let m = batch.len();
        let mut id_bytes = vec![0u8; m * 4];
        self.ws
            .argmax_batch
            .copy_to_host_on(&mut id_bytes, self.stream.raw())?;
        self.stream.sync()?;
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
        self.update_verify_ema(m, verify_ms, graphs_before);
        let target_ids: Vec<i32> = id_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut accepted = 0usize;
        while accepted < n_drafted && target_ids[accepted] as u32 == drafts[accepted] {
            accepted += 1;
        }
        let bonus = target_ids[accepted] as u32;

        self.commit_speculative_prefix(seed_token, pos0, &drafts, accepted, used_lookup)?;

        let mut tokens = Vec::with_capacity(accepted + 1);
        tokens.extend_from_slice(&drafts[..accepted]);
        tokens.push(bonus);
        Ok(Hy41SpecStepResult {
            tokens,
            n_drafted,
            n_accepted: accepted,
        })
    }

    /// One sampled speculative decoding step (works for both greedy and
    /// `temperature > 0`).
    ///
    /// When `sampler.params().temperature <= 0.0` (or non-finite), delegates
    /// directly to the greedy [`Self::decode_speculative_step`]. Otherwise runs
    /// the same prompt-lookup / DFly2.1 draft proposal stage, verifies the
    /// batch in one target forward pass, builds the exact target distribution
    /// per verify row (GPU top-k fast path for `0 < top_k <= 64`, full-logits
    /// fallback otherwise), and applies exact Dirac-delta Leviathan rejection
    /// sampling against the deterministic draft proposals.
    pub fn decode_speculative_step_sampled(
        &mut self,
        seed_token: u32,
        pos0: usize,
        draft_n: usize,
        conf_thresh: f32,
        sampler: &mut crate::sampler::Sampler,
    ) -> Result<Hy41SpecStepResult> {
        let params = sampler.params().clone();
        if !(params.temperature > 0.0) || !params.temperature.is_finite() {
            return self.decode_speculative_step(seed_token, pos0, draft_n, conf_thresh);
        }
        ensure!(
            pos0 < self.cfg.max_ctx,
            "decode position {pos0} exceeds max_ctx {}",
            self.cfg.max_ctx
        );
        if self.cached_tokens.len() >= pos0 {
            self.cached_tokens.truncate(pos0);
        } else {
            self.cached_tokens.clear();
        }
        let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);

        // Multimodal turns (rope_delta != 0) use shifted M-RoPE decode
        // positions; fall back to exact M=1 target decoding.
        if self.rope_delta != 0 {
            let graphs_before = self.cuda_graph_captured_count();
            let t_fb = std::time::Instant::now();
            self.forward_chunk(&[seed_token], pos0, prev.as_slice(), LogitsMode::LastOnly)
                .with_context(|| format!("sampled M-RoPE fallback at position {pos0}"))?;
            let logits = self.read_logits()?;
            let bonus = sampler.sample(&logits);
            self.cached_tokens.push(seed_token);
            self.current_pos = pos0 + 1;
            let verify_ms = t_fb.elapsed().as_secs_f64() * 1000.0;
            self.update_verify_ema(1, verify_ms, graphs_before);
            self.note_decode_step(1);
            self.maybe_adaptive_promote_and_decay()?;
            return Ok(Hy41SpecStepResult {
                tokens: vec![bonus],
                n_drafted: 0,
                n_accepted: 0,
            });
        }

        let (drafts, used_lookup) =
            self.propose_spec_drafts(seed_token, pos0, draft_n, conf_thresh)?;
        if drafts.is_empty() {
            // M=1 sampled fallback: full logits -> Sampler -> commit seed.
            let graphs_before = self.cuda_graph_captured_count();
            let t_fb = std::time::Instant::now();
            self.forward_chunk(&[seed_token], pos0, prev.as_slice(), LogitsMode::LastOnly)
                .with_context(|| format!("sampled speculative fallback at position {pos0}"))?;
            let logits = self.read_logits()?;
            let bonus = sampler.sample(&logits);
            self.cached_tokens.push(seed_token);
            self.current_pos = pos0 + 1;
            let verify_ms = t_fb.elapsed().as_secs_f64() * 1000.0;
            self.update_verify_ema(1, verify_ms, graphs_before);
            self.note_decode_step(1);
            self.maybe_adaptive_promote_and_decay()?;
            return Ok(Hy41SpecStepResult {
                tokens: vec![bonus],
                n_drafted: 0,
                n_accepted: 0,
            });
        }

        // 2. Batched verification over [seed, drafts...].
        let n_drafted = drafts.len();
        let mut batch = Vec::with_capacity(1 + n_drafted);
        batch.push(seed_token);
        batch.extend_from_slice(&drafts);
        let graphs_before = self.cuda_graph_captured_count();
        let t_verify = std::time::Instant::now();
        self.forward_chunk(&batch, pos0, prev.as_slice(), LogitsMode::AllRows)
            .with_context(|| format!("sampled speculative verify at position {pos0}"))?;
        let m = batch.len();
        let n_vocab = self.cfg.n_vocab;
        let top_k = params.top_k;
        let use_fast_topk = top_k > 0 && top_k <= VERIFY_TOPK_MAX && top_k <= n_vocab;

        if self.spec_rng_seed != Some(params.seed) {
            self.spec_rng = StdRng::seed_from_u64(params.seed ^ 0xD1A5_5EED);
            self.spec_rng_seed = Some(params.seed);
        }

        let (emitted, accepted) = if use_fast_topk {
            let total_topk = m
                .checked_mul(top_k)
                .ok_or_else(|| anyhow!("verify top-k element count overflow"))?;
            let bytes = total_topk
                .checked_mul(4)
                .ok_or_else(|| anyhow!("verify top-k byte count overflow"))?;
            topk_batch_f32(
                &self.ws.verify_logits_f32,
                m,
                n_vocab,
                top_k,
                &mut self.ws.verify_topk_ids,
                &mut self.ws.verify_topk_vals,
                &self.stream,
            )
            .context("Hy4.1 sampled verify top-k")?;
            self.ws.verify_topk_ids_host.copy_from_device_range_on(
                &self.ws.verify_topk_ids,
                0,
                0,
                bytes,
                &self.stream,
            )?;
            self.ws.verify_topk_vals_host.copy_from_device_range_on(
                &self.ws.verify_topk_vals,
                0,
                0,
                bytes,
                &self.stream,
            )?;
            self.stream.sync()?;
            let ids = self.ws.verify_topk_ids_host.as_i32_slice();
            let vals = self.ws.verify_topk_vals_host.as_f32_slice();
            let spec_rng = &mut self.spec_rng;
            sample_verify_step_dirac(
                m,
                n_drafted,
                &drafts,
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
                .ok_or_else(|| anyhow!("verify logits element count overflow"))?;
            if self.verify_logits_host.len() < total {
                self.verify_logits_host.resize(total, 0.0);
            }
            {
                let host_bytes: &mut [u8] =
                    bytemuck::cast_slice_mut(&mut self.verify_logits_host[..total]);
                self.ws
                    .verify_logits_f32
                    .copy_to_host_on(host_bytes, self.stream.raw())?;
            }
            self.stream.sync()?;
            let host_logits = &self.verify_logits_host[..total];
            let spec_rng = &mut self.spec_rng;
            sample_verify_step_dirac(
                m,
                n_drafted,
                &drafts,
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
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
        self.update_verify_ema(m, verify_ms, graphs_before);
        ensure!(
            !emitted.is_empty(),
            "Hy4.1 sampled verification produced no emitted tokens"
        );
        ensure!(
            accepted <= n_drafted,
            "sampled verification accepted {accepted} of {n_drafted} drafts"
        );
        ensure!(
            emitted.len() == accepted + 1,
            "sampled verification emitted {} tokens for {accepted} accepted drafts",
            emitted.len()
        );

        self.commit_speculative_prefix(seed_token, pos0, &drafts, accepted, used_lookup)?;
        Ok(Hy41SpecStepResult {
            tokens: emitted,
            n_drafted,
            n_accepted: accepted,
        })
    }

    fn read_logits(&self) -> Result<Vec<f32>> {
        let n_vocab = self.cfg.n_vocab;
        let mut bytes = vec![0u8; n_vocab * 4];
        self.ws
            .logits_f32
            .copy_to_host_on(&mut bytes, self.stream.raw())?;
        self.stream.sync()?;
        let mut out = Vec::with_capacity(n_vocab);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn upload_tokens_and_positions(&mut self, tokens: &[u32], positions: &[usize]) -> Result<()> {
        let n = tokens.len();
        ensure!(positions.len() == n, "tokens/positions length mismatch");
        ensure!(
            n <= self.ubatch_max,
            "batch of {n} tokens exceeds ubatch {}",
            self.ubatch_max
        );
        {
            let dst = self.ws.token_ids_host.as_i32_mut_slice();
            for (i, &t) in tokens.iter().enumerate() {
                dst[i] = t as i32;
            }
        }
        {
            let dst = self.ws.positions_host.as_i32_mut_slice();
            for (i, &p) in positions.iter().enumerate() {
                dst[i] = p as i32;
            }
        }
        let bytes = n * 4;
        // Only copy the used prefix so decode remains a tiny transfer.
        let ids_host = &self.ws.token_ids_host;
        let pos_host = &self.ws.positions_host;
        let stream = &self.stream;
        ids_host.copy_to_device_range_on(&mut self.ws.token_ids, 0, 0, bytes, stream)?;
        pos_host.copy_to_device_range_on(&mut self.ws.positions, 0, 0, bytes, stream)?;
        Ok(())
    }

    /// Test helper: run a batched `AllRows` verification forward at `pos_start`
    /// and return `(flat logits [n_tokens * n_vocab], argmax token per row)`.
    #[doc(hidden)]
    pub fn verify_batch_logits_for_test(
        &mut self,
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        let n = tokens.len();
        ensure!(
            n > 0 && n <= MAX_VERIFY_ROWS,
            "verify_batch_logits_for_test: invalid batch size {n}"
        );
        ensure!(
            pos_start + n <= self.cfg.max_ctx,
            "verify_batch_logits_for_test: positions exceed max_ctx"
        );
        if self.cached_tokens.len() >= pos_start {
            self.cached_tokens.truncate(pos_start);
        } else {
            self.cached_tokens.clear();
        }
        let prev = PrevTokens::from_cached(&self.cached_tokens, self.cfg.engram_ngram_size);
        self.forward_chunk(tokens, pos_start, prev.as_slice(), LogitsMode::AllRows)?;
        let n_vocab = self.cfg.n_vocab;
        let mut logits_bytes = vec![0u8; n * n_vocab * 4];
        let mut arg_bytes = vec![0u8; n * 4];
        self.ws
            .verify_logits_f32
            .copy_to_host_on(&mut logits_bytes, self.stream.raw())?;
        self.ws
            .argmax_batch
            .copy_to_host_on(&mut arg_bytes, self.stream.raw())?;
        self.stream.sync()?;
        let mut logits = Vec::with_capacity(n * n_vocab);
        for chunk in logits_bytes.chunks_exact(4) {
            logits.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut argmax = Vec::with_capacity(n);
        for chunk in arg_bytes.chunks_exact(4) {
            argmax.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as u32);
        }
        Ok((logits, argmax))
    }

    // -----------------------------------------------------------------------
    // DualPipe verification (`M = 4..=8`): microbatch-overlapped GPU/CPU MoE
    // -----------------------------------------------------------------------

    fn ensure_dualpipe_ws(&mut self) -> Result<()> {
        if self.dualpipe_ws.is_none() {
            let dp = DualPipeWs::new(&self.cfg)
                .context("allocating DualPipe workspace")?;
            self.dualpipe_ws = Some(dp);
        }
        Ok(())
    }

    fn record_routed_expert_ids(&mut self, l: usize, ids: &[i32]) {
        if l >= self.hot_expert_counts.len() {
            return;
        }
        let counts = &mut self.hot_expert_counts[l];
        if counts.is_empty() {
            return;
        }
        for &eid in ids {
            if eid >= 0 {
                let e = eid as usize;
                if e < counts.len() {
                    counts[e] = counts[e].saturating_add(1);
                }
            }
        }
    }

    /// Apply Engram (PLE) to one per-microbatch `x_streams` for token rows
    /// `t0..t1` of `data`.
    #[allow(clippy::too_many_arguments)]
    fn dp_run_engram_slice(
        &mut self,
        x_streams: &mut DeviceBuf,
        layer: usize,
        module: usize,
        data: &EngramModuleData,
        t0: usize,
        t1: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n_cols = cfg.engram_n_cols();
        let head_dim = cfg.engram_head_dim;
        let hc = cfg.hc_mult;
        let n_embd = cfg.n_embd;
        ensure!(n_cols > 0, "Engram config has zero columns");
        ensure!(t1 > t0, "empty Engram slice {t0}..{t1}");
        let n = t1 - t0;
        let r0 = t0 * n_cols * head_dim;
        let r1 = t1 * n_cols * head_dim;
        let v0 = t0 * n_cols;
        let v1 = t1 * n_cols;
        ensure!(
            data.rows_f32.len() >= r1,
            "Engram module {module} rows too short for tokens {t0}..{t1}: {} < {r1}",
            data.rows_f32.len()
        );
        ensure!(
            data.valid_f32.len() >= v1,
            "Engram module {module} valid too short for tokens {t0}..{t1}: {} < {v1}",
            data.valid_f32.len()
        );
        let rows = &data.rows_f32[r0..r1];
        let valid = &data.valid_f32[v0..v1];
        let rows_bytes = rows.len() * 4;
        let valid_bytes = valid.len() * 4;
        ensure!(
            rows_bytes <= self.ws.engram_rows_host.len(),
            "Engram rows buffer overflow ({rows_bytes} > {})",
            self.ws.engram_rows_host.len()
        );
        ensure!(
            valid_bytes <= self.ws.engram_valid_host.len(),
            "Engram valid buffer overflow"
        );
        {
            let dst = self.ws.engram_rows_host.as_f32_mut_slice();
            dst[..rows.len()].copy_from_slice(rows);
        }
        {
            let dst = self.ws.engram_valid_host.as_f32_mut_slice();
            dst[..valid.len()].copy_from_slice(valid);
        }
        let stream = &self.stream;
        {
            let rows_host = &self.ws.engram_rows_host;
            rows_host.copy_to_device_range_on(
                &mut self.ws.engram_rows_f32,
                0,
                0,
                rows_bytes,
                stream,
            )?;
            let valid_host = &self.ws.engram_valid_host;
            valid_host.copy_to_device_range_on(
                &mut self.ws.engram_valid_f32,
                0,
                0,
                valid_bytes,
                stream,
            )?;
        }
        let layer_weights = self.layers[layer]
            .engram
            .as_ref()
            .ok_or_else(|| anyhow!("layer {layer}: missing Engram weights"))?;
        {
            let ws = &mut self.ws;
            hy41_engram_norm_rows(
                &ws.engram_rows_f32,
                &ws.engram_valid_f32,
                &layer_weights.lookup_norm,
                &mut ws.engram_r_f16,
                n,
                n_cols,
                head_dim,
                stream,
            )
            .with_context(|| format!("layer {layer}: engram_norm_rows (mb slice)"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_weights.kv.buf,
                layer_weights.kv.dtype,
                &ws.engram_r_f16,
                &mut ws.engram_kv_f16,
                &mut ws.scratch_f16,
                n,
                (hc + 1) * n_embd,
                n_cols * head_dim,
                stream,
            )
            .with_context(|| format!("layer {layer}: engram_kv (mb slice)"))?;
            hy41_engram_gate_add(
                x_streams,
                &ws.engram_kv_f16,
                &layer_weights.kv_b,
                &layer_weights.gate,
                &layer_weights.pre_gamma,
                &layer_weights.hc_scale,
                &ws.engram_valid_f32,
                n,
                n_embd,
                hc,
                n_cols,
                stream,
            )
            .with_context(|| format!("layer {layer}: engram_gate_add (mb slice)"))?;
        }
        Ok(())
    }

    /// Run attention (MLA + optional DSA IndexPool) and the FFN pre-iHC+norm
    /// for one microbatch. Leaves `ws.cur_f16` holding the FFN-normed input
    /// and saves the FFN post-iHC factors in `dp.post_f32[mb]`.
    /// Returns whether DSA pool selection ran.
    fn dp_attention_and_pre_norm(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
        max_pos: usize,
        sparse_global: bool,
    ) -> Result<bool> {
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let rms_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_magnitude = self.cfg.hc_magnitude;

        // Attention pre-iHC + norm.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            let x = &mut dp.x_streams[mb];
            hy41_ihc_pre_norm(
                x,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                &layer.attn_norm,
                &mut ws.cur_f16,
                &mut ws.post_f32,
                n,
                n_embd,
                hc,
                rms_eps,
                hc_eps,
                hc_magnitude,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: ihc pre-norm (attn)"))?;
        }

        let n_head = self.cfg.head_count(l);
        let is_swa = self.cfg.is_swa(l);
        let rope_theta = self.cfg.rope_theta(l);
        let q_lora_rank = self.cfg.q_lora_rank;
        let kv_lora_rank = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let qk_rope = self.cfg.qk_rope_head_dim;
        let qk_tot = qk_nope + qk_rope;
        let kv_tot = kv_lora_rank + qk_rope;
        let v_head = self.cfg.v_head_dim;
        let cap = self.cache_caps[l];
        let kpool = self.cfg.indexer_kpool.max(1);
        let n_sel_pools = n_sel_pools_for(&self.cfg);

        // MLA query / kv projections.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            let pos = &dp.positions[mb];
            launch_attn_qkvg(
                &self.cublas,
                layer,
                ws,
                n,
                n_embd,
                q_lora_rank,
                kv_tot,
                n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: attn_qkvg"))?;
            rms_norm_f16(
                &ws.q_a_f16,
                Some(&layer.attn_q_a_norm),
                &mut ws.qr_f16,
                n,
                q_lora_rank,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: attn_q_a_norm"))?;
            linear_quant_f16(
                &self.cublas,
                &layer.attn_q_b.buf,
                layer.attn_q_b.dtype,
                &ws.qr_f16,
                &mut ws.q_raw_f16,
                &mut ws.scratch_f16,
                n,
                n_head * qk_tot,
                q_lora_rank,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: attn_q_b"))?;
            hy41_mla_q_absorb_rope(
                &ws.q_raw_f16,
                &layer.attn_k_b.buf,
                layer.attn_k_b.dtype,
                pos,
                &mut ws.q_full_f16,
                n,
                n_head,
                qk_nope,
                qk_rope,
                kv_lora_rank,
                rope_theta,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: mla_q_absorb_rope"))?;
            hy41_mla_kv_norm_rope_write(
                &ws.kv_cmpr_pe_f16,
                &layer.attn_kv_a_norm,
                pos,
                &mut self.kv_caches[l],
                n,
                kv_lora_rank,
                qk_rope,
                rms_eps,
                rope_theta,
                is_swa,
                cap,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: mla_kv_norm_rope_write"))?;
        }

        // Optional DSA IndexPool (same causal pooling rules for each mb).
        let mut has_selection = false;
        if !is_swa && self.cfg.has_indexer(l) {
            let idx_head = self.cfg.indexer_n_head;
            let idx_dim = self.cfg.indexer_head_dim;
            let max_pools = max_pools_for(&self.cfg);
            let layer_indexer = self.layers[l]
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow!("DualPipe layer {l}: missing indexer weights"))?;
            let ws = &mut self.ws;
            let pos = &dp.positions[mb];
            linear_quant_f16(
                &self.cublas,
                &layer_indexer.attn_q_b.buf,
                layer_indexer.attn_q_b.dtype,
                &ws.qr_f16,
                &mut ws.iq_raw_f16,
                &mut ws.scratch_f16,
                n,
                idx_head * idx_dim,
                q_lora_rank,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: indexer attn_q_b"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_indexer.attn_k.buf,
                layer_indexer.attn_k.dtype,
                &ws.cur_f16,
                &mut ws.ik_raw_f16,
                &mut ws.scratch_f16,
                n,
                idx_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: indexer attn_k"))?;
            let cache = self.indexer_caches[l]
                .as_mut()
                .ok_or_else(|| anyhow!("DualPipe layer {l}: missing indexer cache"))?;
            hy41_indexer_prep(
                &ws.iq_raw_f16,
                &ws.ik_raw_f16,
                &layer_indexer.k_norm,
                &layer_indexer.comp_val,
                &layer_indexer.comp_gate,
                pos,
                &mut ws.iq_rot_f32,
                &mut cache.lid_cache,
                n,
                idx_head,
                idx_dim,
                qk_rope,
                rms_eps,
                self.cfg.rope_theta_dsa,
                self.cfg.max_ctx,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: indexer_prep"))?;

            let new_complete = ((max_pos + 1) / kpool).min(max_pools);
            if new_complete > cache.pool_built_count {
                hy41_indexer_build_pools(
                    &cache.lid_cache,
                    &layer_indexer.comp_ape,
                    &layer_indexer.comp_norm,
                    &mut cache.pool_k_cache,
                    cache.pool_built_count,
                    new_complete,
                    kpool,
                    idx_dim,
                    qk_rope,
                    rms_eps,
                    self.cfg.rope_theta_dsa,
                    &self.stream,
                )
                .with_context(|| format!("DualPipe layer {l} mb{mb}: indexer_build_pools"))?;
                cache.pool_built_count = new_complete;
            }
            if sparse_global {
                hy41_f32_linear_f32(
                    &layer_indexer.proj,
                    &ws.cur_f16,
                    &mut ws.idx_weights_f32,
                    n,
                    idx_head,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("DualPipe layer {l} mb{mb}: indexer proj"))?;
                let scratch_rows = ws.scratch_scores_rows.max(1);
                let mut row0 = 0usize;
                while row0 < n {
                    let rows = (n - row0).min(scratch_rows);
                    let sel = &mut dp.selected_pools[mb];
                    hy41_indexer_select_pools(
                        &ws.iq_rot_f32,
                        row0,
                        &cache.pool_k_cache,
                        &ws.idx_weights_f32,
                        row0,
                        pos,
                        row0,
                        sel,
                        row0,
                        &mut ws.scratch_scores_f32,
                        rows,
                        idx_head,
                        idx_dim,
                        kpool,
                        cache.pool_built_count,
                        n_sel_pools,
                        &self.stream,
                    )
                    .with_context(|| format!("DualPipe layer {l} mb{mb}: indexer_select_pools"))?;
                    row0 += rows;
                }
                has_selection = true;
            }
        }

        // MLA attention + V absorb + gate + output + attention post-iHC.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            let pos = &dp.positions[mb];
            let selected = if has_selection {
                Some(&dp.selected_pools[mb])
            } else {
                None
            };
            hy41_mla_attention_f16(
                &ws.q_full_f16,
                &self.kv_caches[l],
                Some(&layer.attn_sinks),
                pos,
                selected,
                &mut ws.attn_latent_f16,
                n,
                n_head,
                kv_lora_rank,
                qk_rope,
                self.cfg.mla_attn_scale(),
                is_swa,
                self.cfg.swa_window,
                cap,
                kpool,
                if has_selection { n_sel_pools } else { 0 },
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: mla_attention"))?;
            hy41_mla_v_absorb(
                &ws.attn_latent_f16,
                &layer.attn_v_b.buf,
                layer.attn_v_b.dtype,
                &mut ws.attn_v_f16,
                n,
                n_head,
                kv_lora_rank,
                v_head,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: mla_v_absorb"))?;
            gate_sigmoid_mul_f16(
                &ws.attn_v_f16,
                &ws.attn_gate_f16,
                &mut ws.gated_f16,
                n * n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: gate_sigmoid_mul"))?;
            linear_quant_f16(
                &self.cublas,
                &layer.attn_output.buf,
                layer.attn_output.dtype,
                &ws.gated_f16,
                &mut ws.attn_out_f16,
                &mut ws.scratch_f16,
                n,
                n_embd,
                n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: attn_output"))?;
            hy41_ihc_post_add(
                &mut dp.x_streams[mb],
                &ws.attn_out_f16,
                &layer.post_attention_norm,
                &ws.post_f32,
                n,
                n_embd,
                hc,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: ihc post-add (attn)"))?;
        }

        // FFN pre-iHC + norm into per-microbatch post state.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_ihc_pre_norm(
                &dp.x_streams[mb],
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                &layer.ffn_norm,
                &mut ws.cur_f16,
                &mut dp.post_f32[mb],
                n,
                n_embd,
                hc,
                rms_eps,
                hc_eps,
                hc_magnitude,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: ihc pre-norm (ffn)"))?;
        }
        Ok(has_selection)
    }

    /// Run one leading dense layer for one microbatch (pure GPU).
    #[allow(clippy::too_many_arguments)]
    fn dp_dense_layer(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
        max_pos: usize,
        sparse_global: bool,
    ) -> Result<bool> {
        let has_sel =
            self.dp_attention_and_pre_norm(dp, l, mb, n, max_pos, sparse_global)?;
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let rms_eps = self.cfg.rms_norm_eps;
        {
            let layer = &self.layers[l];
            let ffn = layer
                .ffn_dense
                .as_ref()
                .ok_or_else(|| anyhow!("DualPipe dense layer {l}: missing dense FFN"))?;
            let ws = &mut self.ws;
            ffn_gate_up_swiglu_quant_f16(
                &self.cublas,
                &ffn.gate.buf,
                ffn.gate.dtype,
                &ffn.up.buf,
                ffn.up.dtype,
                &ws.cur_f16,
                &mut ws.ffn_act_f16,
                Some(&mut ws.ffn_gate_f16),
                Some(&mut ws.ffn_up_f16),
                &mut ws.scratch_f16,
                n,
                self.cfg.n_ff_dense,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DualPipe dense layer {l} mb{mb}: ffn gate/up"))?;
            linear_quant_f16(
                &self.cublas,
                &ffn.down.buf,
                ffn.down.dtype,
                &ws.ffn_act_f16,
                &mut ws.ffn_out_f16,
                &mut ws.scratch_f16,
                n,
                n_embd,
                self.cfg.n_ff_dense,
                &self.stream,
            )
            .with_context(|| format!("DualPipe dense layer {l} mb{mb}: ffn down"))?;
            hy41_ihc_post_add(
                &mut dp.x_streams[mb],
                &ws.ffn_out_f16,
                &layer.post_ffw_norm,
                &dp.post_f32[mb],
                n,
                n_embd,
                hc,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("DualPipe dense layer {l} mb{mb}: ihc post-add (ffn)"))?;
        }
        Ok(has_sel)
    }

    /// Pre-MoE GPU work for one microbatch: attention + FFN pre-norm +
    /// router + routed_down + async D2H staging into the DualPipe workspace.
    #[allow(clippy::too_many_arguments)]
    fn dp_pre_moe(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
        max_pos: usize,
        sparse_global: bool,
    ) -> Result<bool> {
        let has_sel =
            self.dp_attention_and_pre_norm(dp, l, mb, n, max_pos, sparse_global)?;
        let n_embd = self.cfg.n_embd;
        let n_expert = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let weights_norm = self.cfg.expert_weights_norm;
        let weights_scale = self.cfg.expert_weights_scale;
        {
            let moe = self.layers[l]
                .moe
                .as_ref()
                .ok_or_else(|| anyhow!("DualPipe layer {l}: missing MoE weights"))?;
            let ws = &mut self.ws;
            hy41_moe_router(
                &ws.cur_f16,
                &moe.gate_inp,
                moe.exp_probs_b.as_ref(),
                &mut dp.moe_ids[mb],
                &mut dp.moe_weights[mb],
                n,
                n_embd,
                n_expert,
                top_k,
                weights_norm,
                weights_scale,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: moe_router"))?;
            linear_quant_f16(
                &self.cublas,
                &moe.routed_down.buf,
                moe.routed_down.dtype,
                &ws.cur_f16,
                &mut dp.routed_in_f16[mb],
                &mut ws.scratch_f16,
                n,
                n_latent,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: routed_down"))?;
            hy41_cast_f16_to_f32(
                &dp.routed_in_f16[mb],
                &mut ws.routed_in_f32,
                n * n_latent,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: cast routed_in f32"))?;
        }
        let stream = &self.stream;
        dp.routed_in_host[mb].copy_from_device_range_on(
            &self.ws.routed_in_f32,
            0,
            0,
            n * n_latent * 4,
            stream,
        )?;
        dp.moe_ids_host[mb].copy_from_device_range_on(
            &dp.moe_ids[mb],
            0,
            0,
            n * top_k * 4,
            stream,
        )?;
        dp.moe_weights_host[mb].copy_from_device_range_on(
            &dp.moe_weights[mb],
            0,
            0,
            n * top_k * 4,
            stream,
        )?;
        Ok(has_sel)
    }

    /// Partition a synced microbatch into GPU-hot slots and CPU cold experts,
    /// applying optional hot-aware cold-tail pruning.
    fn dp_prepare_mb(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
    ) -> Result<DpPrep> {
        let top_k = self.cfg.n_expert_used;
        let sel_elems = n * top_k;
        let scratch_off = mb * self.ubatch_max.saturating_mul(top_k);
        {
            let ids = dp.moe_ids_host[mb].as_i32_slice();
            self.record_routed_expert_ids(l, &ids[..sel_elems]);
            if l < self.step_routed_counts.len()
                && self.step_routed_counts[l].len() == self.cfg.n_expert
            {
                record_step_dedup_counts(
                    &mut self.step_routed_counts[l],
                    &ids[..sel_elems],
                    n,
                    top_k,
                );
            }
        }
        let (hits_inc, total_inc, unique_cold) = {
            let ids = dp.moe_ids_host[mb].as_i32_slice();
            let slots = dp.moe_slot_ids_host[mb].as_i32_mut_slice();
            let cpu_ids =
                &mut self.ws.cpu_ids_scratch[scratch_off..scratch_off + sel_elems];
            if let Some(hot) = self.layers[l].hot_experts.as_mut() {
                hot.state.partition_step_windowed(
                    &ids[..sel_elems],
                    &mut slots[..sel_elems],
                    cpu_ids,
                    sel_elems,
                )?
            } else {
                cpu_ids.copy_from_slice(&ids[..sel_elems]);
                slots[..sel_elems].fill(-1);
                (0, 0, 0)
            }
        };
        self.hot_cache_hits = self.hot_cache_hits.saturating_add(hits_inc);
        self.hot_cache_total = self.hot_cache_total.saturating_add(total_inc);
        // DualPipe only runs for verify batches (M = 4..=8).
        self.verify_hot_hits = self.verify_hot_hits.saturating_add(hits_inc);
        self.verify_total_routes = self.verify_total_routes.saturating_add(total_inc);
        self.verify_unique_cold_experts_total = self
            .verify_unique_cold_experts_total
            .saturating_add(unique_cold);
        let exp_bytes = self.layers[l]
            .cpu_experts
            .as_ref()
            .map(|c| c.bytes() / self.cfg.n_expert.max(1))
            .unwrap_or(0);
        self.verify_cold_bytes_total = self
            .verify_cold_bytes_total
            .saturating_add(unique_cold.saturating_mul(exp_bytes as u64));

        let cold_pruning = self.moe_cold_cap.is_some() || self.moe_cold_mass.is_some();
        if cold_pruning {
            let slots = dp.moe_slot_ids_host[mb].as_i32_slice();
            let weights = dp.moe_weights_host[mb].as_f32_mut_slice();
            let cpu_ids =
                &mut self.ws.cpu_ids_scratch[scratch_off..scratch_off + sel_elems];
            apply_hot_aware_cold_pruning(
                &slots[..sel_elems],
                cpu_ids,
                &mut weights[..sel_elems],
                n,
                top_k,
                self.moe_cold_cap,
                self.moe_cold_mass,
            );
        }
        let any_gpu = dp.moe_slot_ids_host[mb].as_i32_slice()[..sel_elems]
            .iter()
            .any(|&s| s >= 0);
        let any_cpu = self.ws.cpu_ids_scratch[scratch_off..scratch_off + sel_elems]
            .iter()
            .any(|&c| c >= 0);
        let stream = &self.stream;
        if any_gpu {
            dp.moe_slot_ids_host[mb].copy_to_device_range_on(
                &mut dp.moe_slot_ids[mb],
                0,
                0,
                sel_elems * 4,
                stream,
            )?;
        }
        if cold_pruning {
            dp.moe_weights_host[mb].copy_to_device_range_on(
                &mut dp.moe_weights[mb],
                0,
                0,
                sel_elems * 4,
                stream,
            )?;
        }
        Ok(DpPrep {
            mb,
            any_gpu,
            any_cpu,
        })
    }

    /// Launch Shared Expert (into `dp.shexp_out_f16[mb]`) and GPU hot experts
    /// (into `dp.routed_out_f16[mb]`) for one microbatch.
    fn dp_launch_shexp_hot(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
        prep: &DpPrep,
        n_embd: usize,
    ) -> Result<()> {
        let n_ff_exp = self.cfg.n_ff_exp;
        {
            let moe = self.layers[l]
                .moe
                .as_ref()
                .ok_or_else(|| anyhow!("DualPipe layer {l}: missing MoE weights"))?;
            let ws = &mut self.ws;
            ffn_gate_up_swiglu_quant_f16(
                &self.cublas,
                &moe.gate_shexp.buf,
                moe.gate_shexp.dtype,
                &moe.up_shexp.buf,
                moe.up_shexp.dtype,
                &ws.cur_f16,
                &mut ws.ffn_act_f16,
                Some(&mut ws.ffn_gate_f16),
                Some(&mut ws.ffn_up_f16),
                &mut ws.scratch_f16,
                n,
                n_ff_exp,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: shexp gate/up"))?;
            linear_quant_f16(
                &self.cublas,
                &moe.down_shexp.buf,
                moe.down_shexp.dtype,
                &ws.ffn_act_f16,
                &mut dp.shexp_out_f16[mb],
                &mut ws.scratch_f16,
                n,
                n_embd,
                n_ff_exp,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: shexp down"))?;
        }
        if prep.any_gpu {
            let top_k = self.cfg.n_expert_used;
            let n_latent = self.cfg.n_expert_latent;
            let swiglu_limit = self.cfg.swiglu_limit(l);
            let hot = self.layers[l]
                .hot_experts
                .as_ref()
                .ok_or_else(|| anyhow!("DualPipe layer {l}: missing hot expert cache"))?;
            let ws = &mut self.ws;
            hy41_moe_experts_gpu_cached(
                &dp.routed_in_f16[mb],
                &dp.moe_slot_ids[mb],
                &dp.moe_weights[mb],
                &hot.gate,
                hot.gate_dtype,
                &hot.up,
                hot.up_dtype,
                &hot.down,
                hot.down_dtype,
                &mut dp.routed_out_f16[mb],
                &mut ws.expert_scratch_f32,
                n,
                top_k,
                hot.n_slots,
                n_latent,
                n_ff_exp,
                swiglu_limit,
                &self.stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: moe_experts_gpu_cached"))?;
        }
        Ok(())
    }

    /// Run cold routed experts on the CPU pool for one microbatch.
    fn dp_cpu_moe(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
        prep: &DpPrep,
    ) -> Result<()> {
        if !prep.any_cpu {
            return Ok(());
        }
        let n_expert = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let n_ff_exp = self.cfg.n_ff_exp;
        let swiglu_limit = self.cfg.swiglu_limit(l);
        let routed_elems = n * n_latent;
        let sel_elems = n * top_k;
        let cpu_experts = self.layers[l]
            .cpu_experts
            .as_ref()
            .ok_or_else(|| anyhow!("DualPipe layer {l}: missing CPU experts"))?;
        let gate_slice = cpu_experts.gate.as_slice()?;
        let up_slice = cpu_experts.up.as_slice()?;
        let down_slice = cpu_experts.down.as_slice()?;
        let gate_dtype = cpu_experts.gate.dtype();
        let up_dtype = cpu_experts.up.dtype();
        let down_dtype = cpu_experts.down.dtype();
        let cpu_pool = self
            .cpu_moe_pool
            .as_ref()
            .ok_or_else(|| anyhow!("DualPipe layer {l}: CPU MoE pool not initialized"))?;
        let scratch_off = prep.mb * self.ubatch_max.saturating_mul(top_k);
        let cpu_ids = &self.ws.cpu_ids_scratch[scratch_off..scratch_off + sel_elems];
        let routed_in = dp.routed_in_host[mb].as_f32_slice();
        let weights = dp.moe_weights_host[mb].as_f32_slice();
        let routed_out = dp.routed_out_host[mb].as_f32_mut_slice();
        cpu_pool
            .forward_subset(
                &routed_in[..routed_elems],
                cpu_ids,
                &weights[..sel_elems],
                gate_slice,
                gate_dtype,
                up_slice,
                up_dtype,
                down_slice,
                down_dtype,
                &mut routed_out[..routed_elems],
                n,
                top_k,
                n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: CPU MoE experts (subset)"))?;
        Ok(())
    }

    /// Finish one microbatch's FFN: combine CPU cold + GPU hot outputs, apply
    /// `routed_up`, add the saved Shared Expert output, and iHC post-add.
    #[allow(clippy::too_many_arguments)]
    fn dp_post_moe(
        &mut self,
        dp: &mut DualPipeWs,
        l: usize,
        mb: usize,
        n: usize,
        any_gpu: bool,
        any_cpu: bool,
        n_embd: usize,
    ) -> Result<()> {
        let hc = self.cfg.hc_mult;
        let rms_eps = self.cfg.rms_norm_eps;
        let n_latent = self.cfg.n_expert_latent;
        let routed_elems = n * n_latent;
        let stream = &self.stream;
        if any_cpu {
            dp.routed_out_host[mb].copy_to_device_range_on(
                &mut dp.routed_out_f32[mb],
                0,
                0,
                routed_elems * 4,
                stream,
            )?;
            hy41_merge_routed_f32_to_f16(
                &dp.routed_out_f32[mb],
                &mut dp.routed_out_f16[mb],
                routed_elems,
                any_gpu,
                stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: merge CPU routed_out f16"))?;
        }
        if !any_gpu && !any_cpu {
            dp.routed_out_f16[mb]
                .zero_on(stream.raw())
                .with_context(|| format!("DualPipe layer {l} mb{mb}: zero prerouted_out"))?;
        }
        {
            let moe = self.layers[l]
                .moe
                .as_ref()
                .ok_or_else(|| anyhow!("DualPipe layer {l}: missing MoE weights"))?;
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            linear_quant_f16(
                &self.cublas,
                &moe.routed_up.buf,
                moe.routed_up.dtype,
                &dp.routed_out_f16[mb],
                &mut ws.branch_a_f16,
                &mut ws.scratch_f16,
                n,
                n_embd,
                n_latent,
                stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: routed_up"))?;
            hy41_add_ihc_post_add(
                &mut dp.x_streams[mb],
                &ws.branch_a_f16,
                &dp.shexp_out_f16[mb],
                &layer.post_ffw_norm,
                &dp.post_f32[mb],
                n,
                n_embd,
                hc,
                rms_eps,
                stream,
            )
            .with_context(|| format!("DualPipe layer {l} mb{mb}: add shexp + ihc post-add"))?;
        }
        Ok(())
    }

    /// Rate-limited online LFU-with-decay promotion for DualPipe (runs once per
    /// layer per forward, attached to microbatch 0's post-FFN step).
    fn dp_maybe_promote(&mut self, l: usize, n_tokens_full: usize) -> Result<()> {
        // Decode/verify adaptive promotion is handled globally by the monotonic
        // verify-step scheduler; only bulk prefill chunks promote here.
        let max_promote = if n_tokens_full >= 32 {
            self.layers[l]
                .hot_experts
                .as_ref()
                .map(|h| h.n_slots)
                .unwrap_or(0)
        } else {
            0
        };
        if max_promote == 0 {
            return Ok(());
        }
        let stream = &self.stream;
        let promote_stage = &mut self.ws.promote_stage;
        let layer = &mut self.layers[l];
        let Some(hot) = layer.hot_experts.as_mut() else {
            return Ok(());
        };
        let cpu = layer
            .cpu_experts
            .as_ref()
            .ok_or_else(|| anyhow!("DualPipe layer {l}: missing CPU experts"))?;
        let mut promoted = 0u64;
        for i in 0..max_promote {
            let Some((slot, cold_e)) = hot.state.pick_promotion() else {
                break;
            };
            hot.upload_expert_pinned(cpu, cold_e, slot, promote_stage, stream)?;
            hot.state.apply_promotion(slot, cold_e);
            promoted += 1;
            if i + 1 < max_promote {
                stream.sync()?;
            }
        }
        self.promotions_applied = self.promotions_applied.saturating_add(promoted);
        Ok(())
    }

    /// True DeepSeek DualPipe verification schedule for `M = 4..=8`: hides
    /// GPU attention/router/shared-expert work behind CPU cold-expert MoE
    /// using two token microbatches double-buffered in a tiny workspace.
    fn forward_chunk_dualpipe(
        &mut self,
        tokens: &[u32],
        pos_start: usize,
        prev_tokens: &[u32],
        logits_mode: LogitsMode,
    ) -> Result<()> {
        let n_tokens = tokens.len();
        let m0 = n_tokens / 2;
        let m1 = n_tokens - m0;
        ensure!(m0 > 0 && m1 > 0, "DualPipe requires at least 2 tokens per mb");
        let prof_on = std::env::var("BAKU2_PROFILE").map(|v| v == "1").unwrap_or(false);
        let t_total = std::time::Instant::now();
        let mut t_cpu_moe_us: u128 = 0;
        let mut t_ev_wait_us: u128 = 0;
        let mut t_engram_wait_us: u128 = 0;

        self.profile_total_tokens = self.profile_total_tokens.saturating_add(n_tokens as u64);
        if self.dfly_export_enabled {
            for a in self.dfly_forward_active.iter_mut() {
                *a = false;
            }
        }
        self.ensure_dualpipe_ws()?;
        let mut dp = self
            .dualpipe_ws
            .take()
            .ok_or_else(|| anyhow!("DualPipe workspace missing after allocation"))?;
        let res = self.forward_chunk_dualpipe_inner(
            &mut dp,
            tokens,
            pos_start,
            prev_tokens,
            logits_mode,
            prof_on,
            t_total,
            &mut t_cpu_moe_us,
            &mut t_ev_wait_us,
            &mut t_engram_wait_us,
        );
        self.dualpipe_ws = Some(dp);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_dualpipe_inner(
        &mut self,
        dp: &mut DualPipeWs,
        tokens: &[u32],
        pos_start: usize,
        prev_tokens: &[u32],
        logits_mode: LogitsMode,
        prof_on: bool,
        t_total: std::time::Instant,
        t_cpu_moe_us: &mut u128,
        t_ev_wait_us: &mut u128,
        t_engram_wait_us: &mut u128,
    ) -> Result<()> {
        let n_tokens = tokens.len();
        let m0 = n_tokens / 2;
        let m1 = n_tokens - m0;
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let cfg_n_layer = self.cfg.n_layer;
        let dense_lead = self.cfg.n_layer_dense_lead;
        let sparse_global = pos_start + n_tokens > self.cfg.indexer_top_k;

        let mut pos_stack = [0usize; MAX_VERIFY_ROWS];
        for (i, slot) in pos_stack.iter_mut().enumerate().take(n_tokens) {
            *slot = pos_start + i;
        }
        let positions_slice = &pos_stack[..n_tokens];

        // 1. Start one Engram prefetch for ALL tokens.
        let mut engram_handle: Option<EngramPrefetchHandle> =
            if let Some(table) = self.engram_table.as_ref() {
                Some(table.prefetch_async(tokens, positions_slice, prev_tokens))
            } else {
                None
            };

        // 2. Positions + token embeddings into per-microbatch device buffers.
        {
            let dst = self.ws.positions_host.as_i32_mut_slice();
            for (i, slot) in dst.iter_mut().enumerate().take(n_tokens) {
                *slot = (pos_start + i) as i32;
            }
        }
        let stream = &self.stream;
        self.ws.positions_host.copy_to_device_range_on(
            &mut dp.positions[0],
            0,
            0,
            m0 * 4,
            stream,
        )?;
        self.ws.positions_host.copy_to_device_range_on(
            &mut dp.positions[1],
            0,
            m0 * 4,
            m1 * 4,
            stream,
        )?;
        {
            let tok_dtype = self.tok_embd_cpu.dtype();
            let tok_slice = self.tok_embd_cpu.as_slice()?;
            let n_vocab = self.cfg.n_vocab;
            let need_u16 = n_tokens * n_embd;
            ensure!(
                need_u16 <= self.ws.tok_embd_host.len() / 2,
                "DualPipe tok_embd host staging buffer too small"
            );
            let dst_u16 = pinned_u16_mut_slice(&mut self.ws.tok_embd_host);
            for (t, &token) in tokens.iter().enumerate() {
                let tid = token as usize;
                ensure!(tid < n_vocab, "token id {tid} out of range 0..{n_vocab}");
                dequant_embd_row_to_f16(
                    tok_slice,
                    tok_dtype,
                    tid,
                    n_embd,
                    &mut dst_u16[t * n_embd..(t + 1) * n_embd],
                )
                .with_context(|| format!("DualPipe dequantizing token embedding row {tid}"))?;
            }
        }
        for (mb, (off, m)) in [(0usize, (0usize, m0)), (1usize, (m0, m1))] {
            self.ws.tok_embd_host.copy_to_device_range_on(
                &mut self.ws.tok_embd_dev,
                0,
                off * n_embd * 2,
                m * n_embd * 2,
                stream,
            )?;
            hy41_embd_to_streams_f32(
                &self.ws.tok_embd_dev,
                GgmlType::F16,
                &self.ws.seq_ids_dev,
                &mut dp.x_streams[mb],
                m,
                n_embd,
                hc,
                stream,
            )
            .with_context(|| format!("DualPipe embd_to_streams mb{mb}"))?;
        }

        // Helper for DFly selection export per layer.
        let mut layer_engram: Option<(usize, usize, EngramModuleData)> = None;

        // 3. Leading dense layers (pure GPU, mb0 then mb1).
        for l in 0..dense_lead {
            if let Some(module) = self.cfg.engram_module_index(l) {
                if let Some(handle) = engram_handle.as_mut() {
                    let tw = std::time::Instant::now();
                    let data = handle.wait_module(module).with_context(|| {
                        format!("DualPipe awaiting Engram prefetch module {module} (layer {l})")
                    })?;
                    if prof_on {
                        *t_engram_wait_us += tw.elapsed().as_micros();
                    }
                    self.dp_run_engram_slice(&mut dp.x_streams[0], l, module, &data, 0, m0)?;
                    layer_engram = Some((l, module, data));
                }
            }
            let sel0 = self.dp_dense_layer(
                dp,
                l,
                0,
                m0,
                pos_start + m0 - 1,
                sparse_global,
            )?;
            if let Some((el, module, data)) = layer_engram.take() {
                if el == l {
                    // The pinned Engram host staging buffer is shared between
                    // microbatches; drain mb0's H2D before reusing it.
                    self.stream.sync()?;
                    self.dp_run_engram_slice(&mut dp.x_streams[1], l, module, &data, m0, n_tokens)?;
                }
            }
            let sel1 = self.dp_dense_layer(
                dp,
                l,
                1,
                m1,
                pos_start + n_tokens - 1,
                sparse_global,
            )?;
            self.dfly_export_layer_selection(
                dp,
                l,
                logits_mode,
                sel0 && sel1,
                m0,
                m1,
            )?;
        }

        // 4. Prime the first MoE layer's mb0.
        let l0 = dense_lead;
        if let Some(module) = self.cfg.engram_module_index(l0) {
            if let Some(handle) = engram_handle.as_mut() {
                let tw = std::time::Instant::now();
                let data = handle.wait_module(module).with_context(|| {
                    format!("DualPipe awaiting Engram prefetch module {module} (layer {l0})")
                })?;
                if prof_on {
                    *t_engram_wait_us += tw.elapsed().as_micros();
                }
                self.dp_run_engram_slice(&mut dp.x_streams[0], l0, module, &data, 0, m0)?;
                layer_engram = Some((l0, module, data));
            }
        }
        self.dp_pre_moe(dp, l0, 0, m0, pos_start + m0 - 1, sparse_global)?;
        dp.ev_pre[0].record(&self.stream)?;

        // 5. Steady-state ping-pong loop.
        for l in l0..cfg_n_layer {
            // (A) mb0 partition + GPU shexp/hot launch + mb1 pre_moe,
            //     overlapped with mb0 CPU MoE.
            if prof_on {
                let tw = std::time::Instant::now();
                dp.ev_pre[0].synchronize()?;
                *t_ev_wait_us += tw.elapsed().as_micros();
            } else {
                dp.ev_pre[0].synchronize()?;
            }
            let prep0 = self.dp_prepare_mb(dp, l, 0, m0)?;
            self.dp_launch_shexp_hot(dp, l, 0, m0, &prep0, n_embd)?;
            if let Some((el, module, data)) = layer_engram.take() {
                if el == l {
                    self.dp_run_engram_slice(&mut dp.x_streams[1], l, module, &data, m0, n_tokens)?;
                }
            }
            let sel1 = self.dp_pre_moe(
                dp,
                l,
                1,
                m1,
                pos_start + n_tokens - 1,
                sparse_global,
            )?;
            dp.ev_pre[1].record(&self.stream)?;
            self.dfly_export_layer_selection(dp, l, logits_mode, sel1, m0, m1)?;
            {
                let tc = std::time::Instant::now();
                self.dp_cpu_moe(dp, l, 0, m0, &prep0)?;
                *t_cpu_moe_us += tc.elapsed().as_micros();
            }

            // (B) mb0 post-FFN + promotion + mb1 partition/launch + next layer
            //     mb0 pre_moe, overlapped with mb1 CPU MoE.
            self.dp_post_moe(dp, l, 0, m0, prep0.any_gpu, prep0.any_cpu, n_embd)?;
            self.dp_maybe_promote(l, n_tokens)?;
            if prof_on {
                let tw = std::time::Instant::now();
                dp.ev_pre[1].synchronize()?;
                *t_ev_wait_us += tw.elapsed().as_micros();
            } else {
                dp.ev_pre[1].synchronize()?;
            }
            let prep1 = self.dp_prepare_mb(dp, l, 1, m1)?;
            self.dp_launch_shexp_hot(dp, l, 1, m1, &prep1, n_embd)?;
            if l + 1 < cfg_n_layer {
                let ln = l + 1;
                if let Some(module) = self.cfg.engram_module_index(ln) {
                    if let Some(handle) = engram_handle.as_mut() {
                        let tw = std::time::Instant::now();
                        let data = handle.wait_module(module).with_context(|| {
                            format!(
                                "DualPipe awaiting Engram prefetch module {module} (layer {ln})"
                            )
                        })?;
                        if prof_on {
                            *t_engram_wait_us += tw.elapsed().as_micros();
                        }
                        self.dp_run_engram_slice(
                            &mut dp.x_streams[0],
                            ln,
                            module,
                            &data,
                            0,
                            m0,
                        )?;
                        layer_engram = Some((ln, module, data));
                    }
                }
                self.dp_pre_moe(
                    dp,
                    ln,
                    0,
                    m0,
                    pos_start + m0 - 1,
                    sparse_global,
                )?;
                dp.ev_pre[0].record(&self.stream)?;
            }
            {
                let tc = std::time::Instant::now();
                self.dp_cpu_moe(dp, l, 1, m1, &prep1)?;
                *t_cpu_moe_us += tc.elapsed().as_micros();
            }

            // (C) mb1 post-FFN.
            self.dp_post_moe(dp, l, 1, m1, prep1.any_gpu, prep1.any_cpu, n_embd)?;
        }
        let t_tail = std::time::Instant::now();

        // 6. Final head & logits for all n_tokens rows.
        if logits_mode != LogitsMode::None {
            let rms_eps = self.cfg.rms_norm_eps;
            let hc_eps = self.cfg.hc_eps;
            // Reuse shexp_out_f16 slots as per-mb head-normed staging buffers
            // (their Shared Expert outputs were already consumed by post-FFN).
            {
                let stream = &self.stream;
                hy41_ihc_head_norm(
                    &dp.x_streams[0],
                    0,
                    &self.output_hc_fn,
                    &self.output_hc_scale,
                    &self.output_hc_base,
                    &self.output_norm,
                    &mut dp.shexp_out_f16[0],
                    m0,
                    n_embd,
                    hc,
                    rms_eps,
                    hc_eps,
                    stream,
                )
                .context("DualPipe ihc head norm mb0")?;
                hy41_ihc_head_norm(
                    &dp.x_streams[1],
                    0,
                    &self.output_hc_fn,
                    &self.output_hc_scale,
                    &self.output_hc_base,
                    &self.output_norm,
                    &mut dp.shexp_out_f16[1],
                    m1,
                    n_embd,
                    hc,
                    rms_eps,
                    hc_eps,
                    stream,
                )
                .context("DualPipe ihc head norm mb1")?;
                copy_d2d(
                    &mut self.ws.head_normed_batch_f16,
                    0,
                    &dp.shexp_out_f16[0],
                    0,
                    m0 * n_embd * 2,
                    stream,
                )?;
                copy_d2d(
                    &mut self.ws.head_normed_batch_f16,
                    m0 * n_embd * 2,
                    &dp.shexp_out_f16[1],
                    0,
                    m1 * n_embd * 2,
                    stream,
                )?;
                let n_vocab = self.cfg.n_vocab;
                output_projection(
                    &self.output_weight,
                    self.output_weight_dtype,
                    &self.cublas,
                    &self.ws.head_normed_batch_f16,
                    &mut self.ws.verify_logits_f32,
                    &mut self.ws.scratch_f16,
                    n_tokens,
                    n_vocab,
                    n_embd,
                    stream,
                )
                .context("DualPipe lm_head batch")?;
                argmax_batch_f32(
                    &self.ws.verify_logits_f32,
                    n_tokens,
                    n_vocab,
                    &mut self.ws.argmax_batch,
                    stream,
                )
                .context("DualPipe argmax batch")?;
                if logits_mode == LogitsMode::LastOnly {
                    copy_d2d(
                        &mut self.ws.logits_f32,
                        0,
                        &self.ws.verify_logits_f32,
                        (n_tokens - 1) * n_vocab * 4,
                        n_vocab * 4,
                        stream,
                    )?;
                    if self.dfly_export_enabled {
                        copy_d2d(
                            &mut self.last_head_hidden_f16,
                            0,
                            &self.ws.head_normed_batch_f16,
                            (n_tokens - 1) * n_embd * 2,
                            n_embd * 2,
                            stream,
                        )?;
                    }
                }
            }
        }
        // Note: logits_mode AllRows leaves `head_normed_batch_f16` populated
        // for `decode_speculative_step`'s accepted-row export.

        self.verify_cpu_moe_ms_total += *t_cpu_moe_us as f64 / 1000.0;
        if prof_on {
            self.stream.sync()?;
            let tot_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let cpu_ms = *t_cpu_moe_us as f64 / 1000.0;
            let wait_ms = *t_ev_wait_us as f64 / 1000.0;
            let eng_ms = *t_engram_wait_us as f64 / 1000.0;
            let tail_ms = t_tail.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[PROF DUALPIPE M={n_tokens} ({m0}+{m1}) pos={pos_start}] total={tot_ms:.2}ms | cpu_moe={cpu_ms:.2}ms | ev_wait={wait_ms:.2}ms | engram_wait={eng_ms:.2}ms | tail_gpu={tail_ms:.2}ms"
            );
        }
        Ok(())
    }

    /// Save one layer's per-microbatch DSA selected pools for DFly2.1 export.
    fn dfly_export_layer_selection(
        &mut self,
        dp: &DualPipeWs,
        l: usize,
        logits_mode: LogitsMode,
        has_selection: bool,
        m0: usize,
        m1: usize,
    ) -> Result<()> {
        if !self.dfly_export_enabled || logits_mode == LogitsMode::None {
            return Ok(());
        }
        let Some(j) = self.dfly_layer_slot.get(l).copied().flatten() else {
            return Ok(());
        };
        let n_sel = self.dfly_pool_row_stride;
        if n_sel == 0 {
            return Ok(());
        }
        let stream = &self.stream;
        match logits_mode {
            LogitsMode::LastOnly => {
                if has_selection {
                    let dst = self.dfly_saved_pools[j]
                        .as_mut()
                        .ok_or_else(|| anyhow!("DFly selection export buffer missing"))?;
                    // The last token is row `m1 - 1` of mb1.
                    copy_d2d(
                        dst,
                        0,
                        &dp.selected_pools[1],
                        (m1 - 1) * n_sel * 4,
                        n_sel * 4,
                        stream,
                    )?;
                    self.dfly_saved_active[j] = true;
                } else {
                    self.dfly_saved_active[j] = false;
                }
            }
            LogitsMode::AllRows => {
                if has_selection {
                    let dst = self.dfly_pool_rows.as_mut().ok_or_else(|| {
                        anyhow!("DFly pool row export buffer missing")
                    })?;
                    let dst_off = j * MAX_VERIFY_ROWS * n_sel * 4;
                    copy_d2d(dst, dst_off, &dp.selected_pools[0], 0, m0 * n_sel * 4, stream)?;
                    copy_d2d(
                        dst,
                        dst_off + m0 * n_sel * 4,
                        &dp.selected_pools[1],
                        0,
                        m1 * n_sel * 4,
                        stream,
                    )?;
                    self.dfly_forward_active[j] = true;
                } else {
                    self.dfly_forward_active[j] = false;
                }
            }
            LogitsMode::None => {}
        }
        Ok(())
    }

    /// Record trace event `idx` on the main stream when `BAKU2_GPU_TRACE=1`.
    /// Zero CUDA calls when the profiler is disabled.
    fn trace_record(&mut self, idx: usize) -> Result<()> {
        let stream = &self.stream;
        if let Some(tr) = self.gpu_trace.as_mut() {
            if let Some(ev) = tr.events.get(idx) {
                ev.record(stream)?;
                tr.recorded[idx] = true;
            }
        }
        Ok(())
    }

    /// Record a per-MoE-layer trace event at offset `off` within layer `l`'s
    /// event block.
    fn trace_record_layer(&mut self, l: usize, off: usize) -> Result<()> {
        let dense_lead = self.cfg.n_layer_dense_lead;
        if l < dense_lead {
            return Ok(());
        }
        let idx = TRACE_EV_HEADER + (l - dense_lead) * TRACE_EV_PER_LAYER + off;
        self.trace_record(idx)
    }

    fn trace_add_cpu_moe(&mut self, l: usize, us: u128) {
        let dense_lead = self.cfg.n_layer_dense_lead;
        let us32 = us.min(u32::MAX as u128) as u32;
        if let Some(tr) = self.gpu_trace.as_mut() {
            tr.cpu_moe_us = tr.cpu_moe_us.saturating_add(us32 as u64);
            if l >= dense_lead {
                if let Some(slot) = tr.layer_cpu_us.get_mut(l - dense_lead) {
                    *slot = us32;
                }
            }
        }
    }

    fn trace_add_host_part(&mut self, us: u128) {
        if let Some(tr) = self.gpu_trace.as_mut() {
            tr.host_part_us = tr.host_part_us.saturating_add(us.min(u64::MAX as u128) as u64);
        }
    }

    fn trace_add_host_api(&mut self, us: u128) {
        if let Some(tr) = self.gpu_trace.as_mut() {
            tr.host_api_us = tr.host_api_us.saturating_add(us.min(u64::MAX as u128) as u64);
        }
    }

    /// Read back all recorded timed events after the final stream sync and
    /// print the single-line `GPU_TRACE` breakdown.
    fn report_gpu_trace(&self, n_tokens: usize, pos_start: usize) {
        let Some(tr) = self.gpu_trace.as_ref() else {
            return;
        };
        let elapsed = |a: usize, b: usize| -> f32 {
            if !tr.recorded.get(a).copied().unwrap_or(false)
                || !tr.recorded.get(b).copied().unwrap_or(false)
            {
                return 0.0;
            }
            match (tr.events.get(a), tr.events.get(b)) {
                (Some(ea), Some(eb)) => ea.elapsed_ms(eb).unwrap_or(0.0),
                _ => 0.0,
            }
        };
        let total_ms = elapsed(TRACE_EV_TOTAL_START, TRACE_EV_TOTAL_END);
        let l0_ms = elapsed(TRACE_EV_L0_START, TRACE_EV_L0_END);
        let head_ms = elapsed(TRACE_EV_HEAD_START, TRACE_EV_HEAD_END);
        let dense_lead = self.cfg.n_layer_dense_lead;
        let n_moe = self.cfg.n_layer.saturating_sub(dense_lead);
        let mut pre_ms = 0.0f32;
        let mut mid_ms = 0.0f32;
        let mut post_ms = 0.0f32;
        let mut overrun_ms = 0.0f32;
        for j in 0..n_moe {
            let base = TRACE_EV_HEADER + j * TRACE_EV_PER_LAYER;
            let p = elapsed(base + TRACE_OFF_PRE_START, base + TRACE_OFF_PRE_END);
            let m = elapsed(base + TRACE_OFF_MID_START, base + TRACE_OFF_MID_END);
            let q = elapsed(base + TRACE_OFF_POST_START, base + TRACE_OFF_POST_END);
            pre_ms += p;
            mid_ms += m;
            post_ms += q;
            if m > 0.0 {
                let cpu_ms = tr.layer_cpu_us.get(j).copied().unwrap_or(0) as f32 / 1000.0;
                overrun_ms += (m - cpu_ms).max(0.0);
            }
        }
        let cpu_moe_ms = tr.cpu_moe_us as f32 / 1000.0;
        let host_part_ms = tr.host_part_us as f32 / 1000.0;
        let host_api_ms = tr.host_api_us as f32 / 1000.0;
        eprintln!(
            "[GPU_TRACE M={n_tokens} pos={pos_start}] total={total_ms:.2}ms | L0={l0_ms:.2}ms pre_gpu={pre_ms:.2}ms mid_gpu={mid_ms:.2}ms post_gpu={post_ms:.2}ms head={head_ms:.2}ms | cpu_moe={cpu_moe_ms:.2}ms host_part={host_part_ms:.2}ms host_api={host_api_ms:.2}ms hot_overrun={overrun_ms:.2}ms"
        );
    }

    /// Run the full forward for one micro-batch (`tokens.len() <= ubatch_max`).
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        pos_start: usize,
        prev_tokens: &[u32],
        logits_mode: LogitsMode,
    ) -> Result<()> {
        self.forward_chunk_impl(tokens, pos_start, prev_tokens, logits_mode, None)
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        pos_start: usize,
        prev_tokens: &[u32],
        logits_mode: LogitsMode,
        mm_chunk: Option<&MmChunk<'_>>,
    ) -> Result<()> {
        let n_tokens = tokens.len();
        ensure!(n_tokens > 0, "empty forward batch");
        if logits_mode == LogitsMode::AllRows {
            ensure!(
                n_tokens <= MAX_VERIFY_ROWS,
                "verification batch of {n_tokens} rows exceeds MAX_VERIFY_ROWS {MAX_VERIFY_ROWS}"
            );
        }
        let mrope_active = mm_chunk.is_some() || self.rope_delta != 0;
        if self.use_dualpipe
            && !mrope_active
            && self.hot_mode
            && n_tokens >= 4
            && n_tokens <= MAX_VERIFY_ROWS
            && n_tokens <= self.ubatch_max
            && self.cfg.n_layer > self.cfg.n_layer_dense_lead
        {
            return self.forward_chunk_dualpipe(tokens, pos_start, prev_tokens, logits_mode);
        }
        if self.dfly_export_enabled {
            for a in self.dfly_forward_active.iter_mut() {
                *a = false;
            }
        }
        let prof_on = std::env::var("BAKU2_PROFILE").map(|v| v == "1").unwrap_or(false);
        let trace_env = std::env::var("BAKU2_GPU_TRACE")
            .map(|v| v == "1")
            .unwrap_or(false);
        if trace_env && self.gpu_trace.is_none() {
            let tr = GpuTrace::new(self.cfg.n_layer, self.cfg.n_layer_dense_lead)
                .context("initializing GPU trace events")?;
            self.gpu_trace = Some(tr);
        }
        let trace_on = trace_env && self.gpu_trace.is_some();
        if trace_on {
            if let Some(tr) = self.gpu_trace.as_mut() {
                tr.reset();
            }
            self.trace_record(TRACE_EV_TOTAL_START)?;
        }
        let t_total = std::time::Instant::now();
        let mut t_engram_wait_us: u128 = 0;
        let mut t_gpu_sync_wait_us: u128 = 0;
        let mut t_cpu_moe_us: u128 = 0;
        let mut t_gpu_moe_us: u128 = 0;
        let mut pos_stack = [0usize; 16];
        let mut pos_vec: Vec<usize> = Vec::new();
        let positions: &[usize] = if n_tokens <= pos_stack.len() {
            for (i, slot) in pos_stack.iter_mut().enumerate().take(n_tokens) {
                *slot = pos_start + i;
            }
            &pos_stack[..n_tokens]
        } else {
            pos_vec.extend((0..n_tokens).map(|i| pos_start + i));
            &pos_vec
        };
        self.upload_tokens_and_positions(tokens, positions)?;

        // Interleaved M-RoPE positions: supplied by multimodal prefill chunks,
        // or derived as uniform `[kv_pos - rope_delta; 3]` for post-image decode.
        let rope_sections = [
            self.cfg.rope_sections[0],
            self.cfg.rope_sections[1],
            self.cfg.rope_sections[2],
        ];
        let mut mrope_pos_vec: Vec<[i32; 3]> = Vec::new();
        if let Some(mc) = mm_chunk {
            ensure!(
                mc.pos.len() == n_tokens,
                "M-RoPE position count {} != token count {n_tokens}",
                mc.pos.len()
            );
            mrope_pos_vec.extend_from_slice(mc.pos);
        } else if self.rope_delta != 0 {
            let kpool = self.cfg.indexer_kpool.max(1);
            let max_pools_plus_one = max_pools_for(&self.cfg).saturating_add(1);
            for i in 0..n_tokens {
                let kv_pos = pos_start + i;
                let p = kv_pos as i32 - self.rope_delta;
                if kv_pos % kpool == 0 {
                    let g = kv_pos / kpool;
                    if g < max_pools_plus_one {
                        if g == self.pool_mrope_pos.len() {
                            self.pool_mrope_pos.push([p, p, p]);
                        } else if g < self.pool_mrope_pos.len() {
                            self.pool_mrope_pos[g] = [p, p, p];
                        }
                    }
                }
                mrope_pos_vec.push([p, p, p]);
            }
        }
        if mrope_active {
            ensure!(
                mrope_pos_vec.len() == n_tokens,
                "M-RoPE positions missing for forward chunk"
            );
            {
                let bytes: &[u8] = bytemuck::cast_slice(&mrope_pos_vec);
                self.ws
                    .mrope_pos_dev
                    .copy_from_host_on(bytes, Some(self.stream.raw()))
                    .context("uploading M-RoPE positions")?;
            }
            let max_pools_plus_one = max_pools_for(&self.cfg).saturating_add(1);
            ensure!(
                self.pool_mrope_pos.len() <= max_pools_plus_one,
                "pool_mrope_pos length {} exceeds capacity {max_pools_plus_one}",
                self.pool_mrope_pos.len()
            );
            if !self.pool_mrope_pos.is_empty() {
                let pool_bytes: &[u8] = bytemuck::cast_slice(&self.pool_mrope_pos);
                self.ws
                    .pool_mrope_pos_dev
                    .copy_from_host_on(pool_bytes, Some(self.stream.raw()))
                    .context("uploading pool M-RoPE positions")?;
            }
        }

        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        let max_pos = pos_start + n_tokens - 1;
        let kpool = self.cfg.indexer_kpool.max(1);
        let n_sel_pools = n_sel_pools_for(&self.cfg);
        let n_layer = self.cfg.n_layer;
        self.profile_total_tokens = self.profile_total_tokens.saturating_add(n_tokens as u64);

        // Start Engram NVMe prefetch BEFORE Layer 0.
        let mut engram_handle: Option<EngramPrefetchHandle> =
            if let Some(table) = self.engram_table.as_ref() {
                Some(table.prefetch_async(tokens, positions, prev_tokens))
            } else {
                None
            };

        // 1. Token embedding -> replicated iHC streams (CPU lookup + pinned H2D).
        {
            ensure!(
                n_tokens <= self.ubatch_max,
                "batch of {n_tokens} tokens exceeds ubatch {}",
                self.ubatch_max
            );
            let tok_dtype = self.tok_embd_cpu.dtype();
            let tok_slice = self.tok_embd_cpu.as_slice()?;
            let n_vocab = self.cfg.n_vocab;
            let need_u16 = n_tokens * n_embd;
            ensure!(
                need_u16 <= self.ws.tok_embd_host.len() / 2,
                "tok_embd host staging buffer too small: {} u16 < {need_u16}",
                self.ws.tok_embd_host.len() / 2
            );
            let dst_u16 = pinned_u16_mut_slice(&mut self.ws.tok_embd_host);
            let overrides = mm_chunk.and_then(|mc| mc.embd_overrides);
            for (t, &token) in tokens.iter().enumerate() {
                let dst_row = &mut dst_u16[t * n_embd..(t + 1) * n_embd];
                if let Some(Some(row)) = overrides.and_then(|ov| ov.get(t)) {
                    ensure!(
                        row.len() == n_embd,
                        "image embedding row at chunk index {t} has len {}, expected {n_embd}",
                        row.len()
                    );
                    dst_row.copy_from_slice(row);
                    continue;
                }
                let tid = token as usize;
                ensure!(
                    tid < n_vocab,
                    "token id {tid} out of range 0..{n_vocab}"
                );
                dequant_embd_row_to_f16(tok_slice, tok_dtype, tid, n_embd, dst_row)
                    .with_context(|| format!("dequantizing token embedding row {tid}"))?;
            }
        }
        let t_embed_api = trace_on.then(std::time::Instant::now);
        self.ws.tok_embd_host.copy_to_device_range_on(
            &mut self.ws.tok_embd_dev,
            0,
            0,
            n_tokens * n_embd * 2,
            &self.stream,
        )?;
        hy41_embd_to_streams_f32(
            &self.ws.tok_embd_dev,
            GgmlType::F16,
            &self.ws.seq_ids_dev,
            &mut self.ws.x_streams,
            n_tokens,
            n_embd,
            hc,
            &self.stream,
        )
        .context("embd_to_streams")?;
        if let Some(t) = t_embed_api {
            self.trace_add_host_api(t.elapsed().as_micros());
        }

        // 2. Layer loop.
        let dense_lead = self.cfg.n_layer_dense_lead;
        let dense_regime = max_pos + 1 <= self.cfg.indexer_top_k;
        for l in 0..n_layer {
            let is_swa = self.cfg.is_swa(l);
            let has_indexer = self.cfg.has_indexer(l);
            let do_indexer_prep = !is_swa && has_indexer;
            let engram_module = self.cfg.engram_module_index(l);

            // Layer 0 dense full-layer CUDA Graph (attention + dense FFN +
            // post-iHC) and generalized MoE pre-CPU CUDA Graphs (SWA, DSA in
            // the dense regime, and Engram layers).
            let layer0_graph = l == 0
                && dense_lead > 0
                && self.use_cuda_graph
                && !mrope_active
                && n_tokens <= MAX_VERIFY_ROWS
                && self.layers[0].ffn_dense.is_some()
                && engram_module.is_none()
                && (!do_indexer_prep || dense_regime);
            let graph_layer = self.use_cuda_graph
                && !mrope_active
                && n_tokens <= MAX_VERIFY_ROWS
                && l >= dense_lead
                && self.layers[l].moe.is_some()
                && self.layers[l].gpu_experts.is_none()
                && self.layers[l].cpu_experts.is_some()
                && (!do_indexer_prep || dense_regime);

            // Per-module Engram wait: Module e is awaited right before its
            // Engram layer, keeping later modules prefetching in parallel.
            if let Some(module) = engram_module {
                if let Some(handle) = engram_handle.as_mut() {
                    let tw = std::time::Instant::now();
                    let data = handle.wait_module(module).with_context(|| {
                        format!("awaiting Engram prefetch module {module} (layer {l})")
                    })?;
                    if prof_on {
                        t_engram_wait_us += tw.elapsed().as_micros();
                    }
                    if graph_layer {
                        // H2D upload runs before graph launch; the device-side
                        // Engram kernels are captured inside the layer graph.
                        self.stage_engram_layer(l, module, &data, n_tokens)?;
                    } else {
                        self.run_engram_layer(l, module, &data, n_tokens)?;
                    }
                }
            }

            if trace_on && l == 0 {
                self.trace_record(TRACE_EV_L0_START)?;
            }

            if layer0_graph {
                let slot_idx = n_tokens - 1;
                let already_captured = self.layer0_graphs[slot_idx]
                    .as_ref()
                    .map(|g| g.is_captured())
                    .unwrap_or(false);
                if !already_captured {
                    self.capture_dense_layer_graph(0, n_tokens, n_embd)
                        .with_context(|| {
                            format!("layer 0: capturing dense CUDA graph (M={n_tokens})")
                        })?;
                }
                let launch_start = trace_on.then(std::time::Instant::now);
                self.layer0_graphs[slot_idx]
                    .as_ref()
                    .ok_or_else(|| anyhow!("layer 0: dense CUDA graph missing after capture"))?
                    .launch(&self.stream)
                    .with_context(|| {
                        format!("layer 0: launching dense CUDA graph (M={n_tokens})")
                    })?;
                if let Some(t) = launch_start {
                    self.trace_add_host_api(t.elapsed().as_micros());
                }
                if do_indexer_prep {
                    self.maybe_build_indexer_pools(l, max_pos)?;
                }
                self.dfly_clear_layer_selection(l, logits_mode);
                if trace_on && l == 0 {
                    self.trace_record(TRACE_EV_L0_END)?;
                }
                continue;
            }

            if graph_layer {
                let slot_idx = n_tokens - 1;
                let already_captured = self.layer_graphs[l][slot_idx]
                    .as_ref()
                    .map(|g| g.is_captured())
                    .unwrap_or(false);
                if !already_captured {
                    self.capture_moe_layer_graph(l, n_tokens, n_embd, do_indexer_prep)
                        .with_context(|| {
                            format!("layer {l}: capturing pre-MoE CUDA graph (M={n_tokens})")
                        })?;
                }
                let launch_start = if prof_on || trace_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if trace_on {
                    self.trace_record_layer(l, TRACE_OFF_PRE_START)?;
                }
                self.layer_graphs[l][slot_idx]
                    .as_ref()
                    .ok_or_else(|| anyhow!("layer {l}: CUDA graph missing after capture"))?
                    .launch(&self.stream)
                    .with_context(|| {
                        format!("layer {l}: launching pre-MoE CUDA graph (M={n_tokens})")
                    })?;
                if trace_on {
                    self.trace_record_layer(l, TRACE_OFF_PRE_END)?;
                }
                let launch_us = launch_start
                    .map(|t| t.elapsed().as_micros())
                    .unwrap_or(0);
                if trace_on {
                    self.trace_add_host_api(launch_us);
                }
                if do_indexer_prep {
                    self.maybe_build_indexer_pools(l, max_pos)?;
                }
                self.dfly_clear_layer_selection(l, logits_mode);
                let sync_us =
                    self.stage_moe_inputs_to_host(l, n_tokens, prof_on, true)?;
                t_gpu_sync_wait_us += launch_us + sync_us;
                let cpu_us = if self.layers[l].hot_experts.is_some() {
                    self.finish_moe_hot(l, n_tokens, n_embd, prof_on)?
                } else {
                    self.finish_moe_cpu_only(l, n_tokens, n_embd, prof_on)?
                };
                t_cpu_moe_us += cpu_us;
                if trace_on && l == 0 {
                    self.trace_record(TRACE_EV_L0_END)?;
                }
                continue;
            }

            if trace_on {
                self.trace_record_layer(l, TRACE_OFF_PRE_START)?;
            }
            let t_eager_pre = trace_on.then(std::time::Instant::now);

            // Attention pre-iHC + norm.
            {
                let layer = &self.layers[l];
                let ws = &mut self.ws;
                hy41_ihc_pre_norm(
                    &ws.x_streams,
                    &layer.hc_attn_fn,
                    &layer.hc_attn_scale,
                    &layer.hc_attn_base,
                    &layer.attn_norm,
                    &mut ws.cur_f16,
                    &mut ws.post_f32,
                    n_tokens,
                    n_embd,
                    hc,
                    self.cfg.rms_norm_eps,
                    self.cfg.hc_eps,
                    self.cfg.hc_magnitude,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: ihc pre-norm (attn)"))?;
            }

            let n_head = self.cfg.head_count(l);
            let is_swa = self.cfg.is_swa(l);
            let rope_theta = self.cfg.rope_theta(l);
            let qk_tot = self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim;
            let kv_tot = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
            let rms_eps = self.cfg.rms_norm_eps;

            // MLA query / kv projections.
            {
                let layer = &self.layers[l];
                let ws = &mut self.ws;
                launch_attn_qkvg(
                    &self.cublas,
                    layer,
                    ws,
                    n_tokens,
                    n_embd,
                    self.cfg.q_lora_rank,
                    kv_tot,
                    n_head * self.cfg.v_head_dim,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: attn_qkvg"))?;
                rms_norm_f16(
                    &ws.q_a_f16,
                    Some(&layer.attn_q_a_norm),
                    &mut ws.qr_f16,
                    n_tokens,
                    self.cfg.q_lora_rank,
                    rms_eps,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: attn_q_a_norm"))?;
                linear_quant_f16(
                    &self.cublas,
                    &layer.attn_q_b.buf,
                    layer.attn_q_b.dtype,
                    &ws.qr_f16,
                    &mut ws.q_raw_f16,
                    &mut ws.scratch_f16,
                    n_tokens,
                    n_head * qk_tot,
                    self.cfg.q_lora_rank,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: attn_q_b"))?;
                if mrope_active {
                    hy41_mla_q_absorb_mrope(
                        &ws.q_raw_f16,
                        &layer.attn_k_b.buf,
                        layer.attn_k_b.dtype,
                        &ws.mrope_pos_dev,
                        rope_sections,
                        &mut ws.q_full_f16,
                        n_tokens,
                        n_head,
                        self.cfg.qk_nope_head_dim,
                        self.cfg.qk_rope_head_dim,
                        self.cfg.kv_lora_rank,
                        rope_theta,
                        &self.stream,
                    )
                    .with_context(|| format!("layer {l}: mla_q_absorb_mrope"))?;
                } else {
                    hy41_mla_q_absorb_rope(
                        &ws.q_raw_f16,
                        &layer.attn_k_b.buf,
                        layer.attn_k_b.dtype,
                        &ws.positions,
                        &mut ws.q_full_f16,
                        n_tokens,
                        n_head,
                        self.cfg.qk_nope_head_dim,
                        self.cfg.qk_rope_head_dim,
                        self.cfg.kv_lora_rank,
                        rope_theta,
                        &self.stream,
                    )
                    .with_context(|| format!("layer {l}: mla_q_absorb_rope"))?;
                }
                let cap = self.cache_caps[l];
                if mrope_active {
                    hy41_mla_kv_norm_mrope_write(
                        &ws.kv_cmpr_pe_f16,
                        &layer.attn_kv_a_norm,
                        &ws.positions,
                        &ws.mrope_pos_dev,
                        rope_sections,
                        &mut self.kv_caches[l],
                        n_tokens,
                        self.cfg.kv_lora_rank,
                        self.cfg.qk_rope_head_dim,
                        rms_eps,
                        rope_theta,
                        is_swa,
                        cap,
                        &self.stream,
                    )
                    .with_context(|| format!("layer {l}: mla_kv_norm_mrope_write"))?;
                } else {
                    hy41_mla_kv_norm_rope_write(
                        &ws.kv_cmpr_pe_f16,
                        &layer.attn_kv_a_norm,
                        &ws.positions,
                        &mut self.kv_caches[l],
                        n_tokens,
                        self.cfg.kv_lora_rank,
                        self.cfg.qk_rope_head_dim,
                        rms_eps,
                        rope_theta,
                        is_swa,
                        cap,
                        &self.stream,
                    )
                    .with_context(|| format!("layer {l}: mla_kv_norm_rope_write"))?;
                }
            }

            // Optional DSA IndexPool.
            let mut has_selection = false;
            if !is_swa && self.cfg.has_indexer(l) {
                let sparse_now = max_pos + 1 > self.cfg.indexer_top_k;
                let idx_head = self.cfg.indexer_n_head;
                let idx_dim = self.cfg.indexer_head_dim;
                {
                    let layer_indexer = self.layers[l]
                        .indexer
                        .as_ref()
                        .ok_or_else(|| anyhow!("layer {l}: missing indexer weights"))?;
                    let ws = &mut self.ws;
                    linear_quant_f16(
                        &self.cublas,
                        &layer_indexer.attn_q_b.buf,
                        layer_indexer.attn_q_b.dtype,
                        &ws.qr_f16,
                        &mut ws.iq_raw_f16,
                        &mut ws.scratch_f16,
                        n_tokens,
                        idx_head * idx_dim,
                        self.cfg.q_lora_rank,
                        &self.stream,
                    )
                    .with_context(|| format!("layer {l}: indexer attn_q_b"))?;
                    linear_quant_f16(
                        &self.cublas,
                        &layer_indexer.attn_k.buf,
                        layer_indexer.attn_k.dtype,
                        &ws.cur_f16,
                        &mut ws.ik_raw_f16,
                        &mut ws.scratch_f16,
                        n_tokens,
                        idx_dim,
                        n_embd,
                        &self.stream,
                    )
                    .with_context(|| format!("layer {l}: indexer attn_k"))?;
                    let cache = self.indexer_caches[l]
                        .as_mut()
                        .ok_or_else(|| anyhow!("layer {l}: missing indexer cache"))?;
                    if mrope_active {
                        hy41_indexer_prep_mrope(
                            &ws.iq_raw_f16,
                            &ws.ik_raw_f16,
                            &layer_indexer.k_norm,
                            &layer_indexer.comp_val,
                            &layer_indexer.comp_gate,
                            &ws.positions,
                            &ws.mrope_pos_dev,
                            rope_sections,
                            &mut ws.iq_rot_f32,
                            &mut cache.lid_cache,
                            n_tokens,
                            idx_head,
                            idx_dim,
                            self.cfg.qk_rope_head_dim,
                            rms_eps,
                            self.cfg.rope_theta_dsa,
                            self.cfg.max_ctx,
                            &self.stream,
                        )
                        .with_context(|| format!("layer {l}: indexer_prep_mrope"))?;
                    } else {
                        hy41_indexer_prep(
                            &ws.iq_raw_f16,
                            &ws.ik_raw_f16,
                            &layer_indexer.k_norm,
                            &layer_indexer.comp_val,
                            &layer_indexer.comp_gate,
                            &ws.positions,
                            &mut ws.iq_rot_f32,
                            &mut cache.lid_cache,
                            n_tokens,
                            idx_head,
                            idx_dim,
                            self.cfg.qk_rope_head_dim,
                            rms_eps,
                            self.cfg.rope_theta_dsa,
                            self.cfg.max_ctx,
                            &self.stream,
                        )
                        .with_context(|| format!("layer {l}: indexer_prep"))?;
                    }

                    let new_complete = (max_pos + 1) / kpool;
                    let max_pools = max_pools_for(&self.cfg);
                    let new_complete = new_complete.min(max_pools);
                    if new_complete > cache.pool_built_count {
                        if mrope_active {
                            hy41_indexer_build_pools_mrope(
                                &cache.lid_cache,
                                &layer_indexer.comp_ape,
                                &layer_indexer.comp_norm,
                                &ws.pool_mrope_pos_dev,
                                rope_sections,
                                &mut cache.pool_k_cache,
                                cache.pool_built_count,
                                new_complete,
                                kpool,
                                idx_dim,
                                self.cfg.qk_rope_head_dim,
                                rms_eps,
                                self.cfg.rope_theta_dsa,
                                &self.stream,
                            )
                            .with_context(|| format!("layer {l}: indexer_build_pools_mrope"))?;
                        } else {
                            hy41_indexer_build_pools(
                                &cache.lid_cache,
                                &layer_indexer.comp_ape,
                                &layer_indexer.comp_norm,
                                &mut cache.pool_k_cache,
                                cache.pool_built_count,
                                new_complete,
                                kpool,
                                idx_dim,
                                self.cfg.qk_rope_head_dim,
                                rms_eps,
                                self.cfg.rope_theta_dsa,
                                &self.stream,
                            )
                            .with_context(|| format!("layer {l}: indexer_build_pools"))?;
                        }
                        cache.pool_built_count = new_complete;
                    }
                    if sparse_now && cache.pool_built_count > 0 {
                        hy41_f32_linear_f32(
                            &layer_indexer.proj,
                            &ws.cur_f16,
                            &mut ws.idx_weights_f32,
                            n_tokens,
                            idx_head,
                            n_embd,
                            &self.stream,
                        )
                        .with_context(|| format!("layer {l}: indexer proj"))?;
                        let scratch_rows = ws.scratch_scores_rows.max(1);
                        let mut row0 = 0usize;
                        while row0 < n_tokens {
                            let rows = (n_tokens - row0).min(scratch_rows);
                            hy41_indexer_select_pools(
                                &ws.iq_rot_f32,
                                row0,
                                &cache.pool_k_cache,
                                &ws.idx_weights_f32,
                                row0,
                                &ws.positions,
                                row0,
                                &mut ws.selected_pools,
                                row0,
                                &mut ws.scratch_scores_f32,
                                rows,
                                idx_head,
                                idx_dim,
                                kpool,
                                cache.pool_built_count,
                                n_sel_pools,
                                &self.stream,
                            )
                            .with_context(|| format!("layer {l}: indexer_select_pools"))?;
                            row0 += rows;
                        }
                        has_selection = true;
                    }
                }
            }

            // DFly2.1 selection export for target DSA layers.
            if self.dfly_export_enabled && logits_mode != LogitsMode::None {
                if let Some(j) = self.dfly_layer_slot.get(l).copied().flatten() {
                    if has_selection {
                        let n_sel = self.dfly_pool_row_stride;
                        if n_sel > 0 {
                            let stream = &self.stream;
                            match logits_mode {
                                LogitsMode::LastOnly => {
                                    let src_off = (n_tokens - 1) * n_sel * 4;
                                    let dst = self.dfly_saved_pools[j]
                                        .as_mut()
                                        .ok_or_else(|| anyhow!("DFly selection buffer missing"))?;
                                    copy_d2d(
                                        dst,
                                        0,
                                        &self.ws.selected_pools,
                                        src_off,
                                        n_sel * 4,
                                        stream,
                                    )?;
                                    self.dfly_saved_active[j] = true;
                                }
                                LogitsMode::AllRows => {
                                    let dst = self.dfly_pool_rows.as_mut().ok_or_else(|| {
                                        anyhow!("DFly pool row export buffer missing")
                                    })?;
                                    let dst_off = j * MAX_VERIFY_ROWS * n_sel * 4;
                                    copy_d2d(
                                        dst,
                                        dst_off,
                                        &self.ws.selected_pools,
                                        0,
                                        n_tokens * n_sel * 4,
                                        stream,
                                    )?;
                                    self.dfly_forward_active[j] = true;
                                }
                                LogitsMode::None => {}
                            }
                        }
                    } else {
                        match logits_mode {
                            LogitsMode::LastOnly => self.dfly_saved_active[j] = false,
                            LogitsMode::AllRows => self.dfly_forward_active[j] = false,
                            LogitsMode::None => {}
                        }
                    }
                }
            }

            // MLA attention + V absorb + gate + output.
            {
                let layer = &self.layers[l];
                let ws = &mut self.ws;
                let cap = self.cache_caps[l];
                let selected = if has_selection {
                    Some(&ws.selected_pools)
                } else {
                    None
                };
                hy41_mla_attention_f16(
                    &ws.q_full_f16,
                    &self.kv_caches[l],
                    Some(&layer.attn_sinks),
                    &ws.positions,
                    selected,
                    &mut ws.attn_latent_f16,
                    n_tokens,
                    n_head,
                    self.cfg.kv_lora_rank,
                    self.cfg.qk_rope_head_dim,
                    self.cfg.mla_attn_scale(),
                    is_swa,
                    self.cfg.swa_window,
                    cap,
                    kpool,
                    if has_selection { n_sel_pools } else { 0 },
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: mla_attention"))?;
                hy41_mla_v_absorb(
                    &ws.attn_latent_f16,
                    &layer.attn_v_b.buf,
                    layer.attn_v_b.dtype,
                    &mut ws.attn_v_f16,
                    n_tokens,
                    n_head,
                    self.cfg.kv_lora_rank,
                    self.cfg.v_head_dim,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: mla_v_absorb"))?;
                let gated_elems = n_tokens * n_head * self.cfg.v_head_dim;
                gate_sigmoid_mul_f16(
                    &ws.attn_v_f16,
                    &ws.attn_gate_f16,
                    &mut ws.gated_f16,
                    gated_elems,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: gate_sigmoid_mul"))?;
                linear_quant_f16(
                    &self.cublas,
                    &layer.attn_output.buf,
                    layer.attn_output.dtype,
                    &ws.gated_f16,
                    &mut ws.attn_out_f16,
                    &mut ws.scratch_f16,
                    n_tokens,
                    n_embd,
                    n_head * self.cfg.v_head_dim,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: attn_output"))?;
                hy41_ihc_post_add(
                    &mut ws.x_streams,
                    &ws.attn_out_f16,
                    &layer.post_attention_norm,
                    &ws.post_f32,
                    n_tokens,
                    n_embd,
                    hc,
                    rms_eps,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: ihc post-add (attn)"))?;
            }

            // FFN pre-iHC + norm.
            {
                let layer = &self.layers[l];
                let ws = &mut self.ws;
                hy41_ihc_pre_norm(
                    &ws.x_streams,
                    &layer.hc_ffn_fn,
                    &layer.hc_ffn_scale,
                    &layer.hc_ffn_base,
                    &layer.ffn_norm,
                    &mut ws.cur_f16,
                    &mut ws.post_f32,
                    n_tokens,
                    n_embd,
                    hc,
                    rms_eps,
                    self.cfg.hc_eps,
                    self.cfg.hc_magnitude,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: ihc pre-norm (ffn)"))?;
            }

            if let Some(t) = t_eager_pre {
                self.trace_add_host_api(t.elapsed().as_micros());
            }

            // FFN: dense or LatentMoE.
            if self.layers[l].ffn_dense.is_some() {
                let layer = &self.layers[l];
                let ffn = layer.ffn_dense.as_ref().unwrap();
                let ws = &mut self.ws;
                ffn_gate_up_swiglu_quant_f16(
                    &self.cublas,
                    &ffn.gate.buf,
                    ffn.gate.dtype,
                    &ffn.up.buf,
                    ffn.up.dtype,
                    &ws.cur_f16,
                    &mut ws.ffn_act_f16,
                    Some(&mut ws.ffn_gate_f16),
                    Some(&mut ws.ffn_up_f16),
                    &mut ws.scratch_f16,
                    n_tokens,
                    self.cfg.n_ff_dense,
                    n_embd,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: dense ffn gate/up"))?;
                linear_quant_f16(
                    &self.cublas,
                    &ffn.down.buf,
                    ffn.down.dtype,
                    &ws.ffn_act_f16,
                    &mut ws.ffn_out_f16,
                    &mut ws.scratch_f16,
                    n_tokens,
                    n_embd,
                    self.cfg.n_ff_dense,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: dense ffn down"))?;
                hy41_ihc_post_add(
                    &mut ws.x_streams,
                    &ws.ffn_out_f16,
                    &layer.post_ffw_norm,
                    &ws.post_f32,
                    n_tokens,
                    n_embd,
                    hc,
                    rms_eps,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: ihc post-add (ffn)"))?;
            } else {
                let moe_index = l.saturating_sub(self.cfg.n_layer_dense_lead);
                let on_gpu = moe_index < self.gpu_moe_layers
                    && self.layers[l].gpu_experts.is_some();
                let (sync_us, cpu_us, gmoe_us) = self
                    .run_moe_layer(l, n_tokens, n_embd, on_gpu, prof_on)
                    .with_context(|| format!("layer {l}: LatentMoE"))?;
                t_gpu_sync_wait_us += sync_us;
                t_cpu_moe_us += cpu_us;
                t_gpu_moe_us += gmoe_us;
            }
            if trace_on && l == 0 {
                self.trace_record(TRACE_EV_L0_END)?;
            }
        }

        // 3. Final iHC head norm + output projection.
        if trace_on {
            self.trace_record(TRACE_EV_HEAD_START)?;
        }
        let t_head_api = trace_on.then(std::time::Instant::now);
        self.run_head(n_tokens, logits_mode)?;
        if let Some(t) = t_head_api {
            self.trace_add_host_api(t.elapsed().as_micros());
        }
        if trace_on {
            self.trace_record(TRACE_EV_HEAD_END)?;
            self.trace_record(TRACE_EV_TOTAL_END)?;
        }
        if prof_on || trace_on {
            self.stream.sync()?;
        }
        if trace_on {
            self.report_gpu_trace(n_tokens, pos_start);
        }
        if prof_on {
            let tot_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let eng_ms = t_engram_wait_us as f64 / 1000.0;
            let sync_ms = t_gpu_sync_wait_us as f64 / 1000.0;
            let cpu_ms = t_cpu_moe_us as f64 / 1000.0;
            let gmoe_ms = t_gpu_moe_us as f64 / 1000.0;
            let other_gpu_ms = (tot_ms - eng_ms - sync_ms - cpu_ms - gmoe_ms).max(0.0);
            let n_cpu_l = self
                .layers
                .iter()
                .filter(|ly| ly.cpu_experts.is_some())
                .count();
            let n_gpu_l = self
                .layers
                .iter()
                .filter(|ly| ly.gpu_experts.is_some())
                .count();
            eprintln!(
                "[PROF M={n_tokens} pos={pos_start}] total={tot_ms:.2}ms | cpu_moe({n_cpu_l}L)={cpu_ms:.2}ms | gpu_pre_cpu_sync={sync_ms:.2}ms | gpu_moe({n_gpu_l}L)={gmoe_ms:.2}ms | engram_wait={eng_ms:.2}ms | tail_gpu={other_gpu_ms:.2}ms"
            );
        }
        Ok(())
    }

    /// Stage Engram rows/validity to device memory (host copy + async H2D).
    /// Kept separate from the device-side kernels so CUDA Graph capture only
    /// records the kernels.
    fn stage_engram_layer(
        &mut self,
        layer: usize,
        module: usize,
        data: &EngramModuleData,
        n_tokens: usize,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let n_cols = cfg.engram_n_cols();
        let head_dim = cfg.engram_head_dim;
        ensure!(n_cols > 0, "Engram config has zero columns");
        let rows_need = n_tokens * n_cols * head_dim;
        let valid_need = n_tokens * n_cols;
        ensure!(
            data.rows_f32.len() >= rows_need,
            "Engram module {module} rows too short: {} < {rows_need}",
            data.rows_f32.len()
        );
        ensure!(
            data.valid_f32.len() >= valid_need,
            "Engram module {module} valid too short: {} < {valid_need}",
            data.valid_f32.len()
        );
        let rows = &data.rows_f32[..rows_need];
        let valid = &data.valid_f32[..valid_need];
        let rows_bytes = rows.len() * 4;
        let valid_bytes = valid.len() * 4;
        ensure!(
            rows_bytes <= self.ws.engram_rows_host.len(),
            "Engram rows buffer overflow ({rows_bytes} > {})",
            self.ws.engram_rows_host.len()
        );
        ensure!(
            valid_bytes <= self.ws.engram_valid_host.len(),
            "Engram valid buffer overflow"
        );
        {
            let dst = self.ws.engram_rows_host.as_f32_mut_slice();
            dst[..rows.len()].copy_from_slice(rows);
        }
        {
            let dst = self.ws.engram_valid_host.as_f32_mut_slice();
            dst[..valid.len()].copy_from_slice(valid);
        }
        let stream = &self.stream;
        let rows_host = &self.ws.engram_rows_host;
        rows_host.copy_to_device_range_on(
            &mut self.ws.engram_rows_f32,
            0,
            0,
            rows_bytes,
            stream,
        )?;
        let valid_host = &self.ws.engram_valid_host;
        valid_host.copy_to_device_range_on(
            &mut self.ws.engram_valid_f32,
            0,
            0,
            valid_bytes,
            stream,
        )?;
        let _ = layer;
        Ok(())
    }

    /// Device-side Engram kernels (`norm_rows + linear(kv) + gate_add`).
    /// Capture-safe: no host sync or allocation.
    fn launch_engram_device(&mut self, layer: usize, n_tokens: usize) -> Result<()> {
        let cfg = &self.cfg;
        let n_cols = cfg.engram_n_cols();
        let head_dim = cfg.engram_head_dim;
        let layer_weights = self.layers[layer]
            .engram
            .as_ref()
            .ok_or_else(|| anyhow!("layer {layer}: missing Engram weights"))?;
        let hc = cfg.hc_mult;
        let n_embd = cfg.n_embd;
        let stream = &self.stream;
        {
            let ws = &mut self.ws;
            hy41_engram_norm_rows(
                &ws.engram_rows_f32,
                &ws.engram_valid_f32,
                &layer_weights.lookup_norm,
                &mut ws.engram_r_f16,
                n_tokens,
                n_cols,
                head_dim,
                stream,
            )
            .with_context(|| format!("layer {layer}: engram_norm_rows"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_weights.kv.buf,
                layer_weights.kv.dtype,
                &ws.engram_r_f16,
                &mut ws.engram_kv_f16,
                &mut ws.scratch_f16,
                n_tokens,
                (hc + 1) * n_embd,
                n_cols * head_dim,
                stream,
            )
            .with_context(|| format!("layer {layer}: engram_kv"))?;
            hy41_engram_gate_add(
                &mut ws.x_streams,
                &ws.engram_kv_f16,
                &layer_weights.kv_b,
                &layer_weights.gate,
                &layer_weights.pre_gamma,
                &layer_weights.hc_scale,
                &ws.engram_valid_f32,
                n_tokens,
                n_embd,
                hc,
                n_cols,
                stream,
            )
            .with_context(|| format!("layer {layer}: engram_gate_add"))?;
        }
        Ok(())
    }

    /// Apply Engram (PLE) to `x_streams` for one Engram layer module.
    fn run_engram_layer(
        &mut self,
        layer: usize,
        module: usize,
        data: &EngramModuleData,
        n_tokens: usize,
    ) -> Result<()> {
        self.stage_engram_layer(layer, module, data, n_tokens)?;
        self.launch_engram_device(layer, n_tokens)
    }

    /// Execute the LatentMoE FFN branch for layer `l`.
    /// Returns `(gpu_sync_wait_us, cpu_moe_us, gpu_moe_us)` when `prof_on`.
    fn run_moe_layer(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        on_gpu: bool,
        prof_on: bool,
    ) -> Result<(u128, u128, u128)> {
        let cfg_n_expert = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let n_ff_exp = self.cfg.n_ff_exp;
        let swiglu_limit = self.cfg.swiglu_limit(l);
        let weights_norm = self.cfg.expert_weights_norm;
        let weights_scale = self.cfg.expert_weights_scale;

        // Router.
        {
            let moe = self.layers[l]
                .moe
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing MoE weights"))?;
            let ws = &mut self.ws;
            hy41_moe_router(
                &ws.cur_f16,
                &moe.gate_inp,
                moe.exp_probs_b.as_ref(),
                &mut ws.moe_ids,
                &mut ws.moe_weights,
                n_tokens,
                n_embd,
                cfg_n_expert,
                top_k,
                weights_norm,
                weights_scale,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: moe_router"))?;
            linear_quant_f16(
                &self.cublas,
                &moe.routed_down.buf,
                moe.routed_down.dtype,
                &ws.cur_f16,
                &mut ws.routed_in_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_latent,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: routed_down"))?;
        }

        if self.gpu_trace.is_some() {
            self.trace_record_layer(l, TRACE_OFF_PRE_END)?;
        }

        if on_gpu {
            let tg = if prof_on {
                self.stream.sync()?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            let experts = self.layers[l]
                .gpu_experts
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing GPU experts"))?;
            let moe = self.layers[l].moe.as_ref().unwrap();
            let ws = &mut self.ws;
            hy41_moe_experts_gpu(
                &ws.routed_in_f16,
                &ws.moe_ids,
                &ws.moe_weights,
                &experts.gate.buf,
                experts.gate.dtype,
                &experts.up.buf,
                experts.up.dtype,
                &experts.down.buf,
                experts.down.dtype,
                &mut ws.routed_out_f16,
                &mut ws.expert_scratch_f32,
                n_tokens,
                top_k,
                cfg_n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: moe_experts_gpu"))?;
            linear_quant_f16(
                &self.cublas,
                &moe.routed_up.buf,
                moe.routed_up.dtype,
                &ws.routed_out_f16,
                &mut ws.branch_a_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_embd,
                n_latent,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: routed_up"))?;
            self.launch_shared_expert(l, n_tokens, n_embd)?;
            {
                let layer = &self.layers[l];
                let ws = &mut self.ws;
                hy41_add_ihc_post_add(
                    &mut ws.x_streams,
                    &ws.branch_a_f16,
                    &ws.branch_b_f16,
                    &layer.post_ffw_norm,
                    &ws.post_f32,
                    n_tokens,
                    n_embd,
                    self.cfg.hc_mult,
                    self.cfg.rms_norm_eps,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: add shexp + ihc post-add"))?;
            }
            let gmoe_us = if let Some(t0) = tg {
                self.stream.sync()?;
                t0.elapsed().as_micros()
            } else {
                0
            };
            Ok((0, 0, gmoe_us))
        } else if self.layers[l].hot_experts.is_some() {
            self.run_moe_layer_hot(l, n_tokens, n_embd, prof_on)
        } else {
            let sync_us = self.stage_moe_inputs_to_host(l, n_tokens, prof_on, false)?;
            let cpu_us = self.finish_moe_cpu_only(l, n_tokens, n_embd, prof_on)?;
            Ok((sync_us, cpu_us, 0))
        }
    }

    /// Per-layer Hot-Expert VRAM Cache + concurrent CPU cold-expert MoE step.
    fn run_moe_layer_hot(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        prof_on: bool,
    ) -> Result<(u128, u128, u128)> {
        let sync_us = self.stage_moe_inputs_to_host(l, n_tokens, prof_on, false)?;
        let cpu_us = self.finish_moe_hot(l, n_tokens, n_embd, prof_on)?;
        Ok((sync_us, cpu_us, 0))
    }

    /// Stage routed_in (optionally casting f16->f32) + router selections and
    /// weights to pinned host memory, then sync the main stream.
    fn stage_moe_inputs_to_host(
        &mut self,
        l: usize,
        n_tokens: usize,
        prof_on: bool,
        cast_done: bool,
    ) -> Result<u128> {
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let routed_elems = n_tokens * n_latent;
        let sel_elems = n_tokens * top_k;
        let packed = n_tokens <= MAX_VERIFY_ROWS;
        let (off_ids, off_w, _) = moe_d2h_pack_layout(n_tokens, n_latent, top_k);
        let trace_on = self.gpu_trace.is_some();
        let t_api = trace_on.then(std::time::Instant::now);
        {
            let ws = &mut self.ws;
            if !cast_done {
                hy41_cast_f16_to_f32(
                    &ws.routed_in_f16,
                    &mut ws.routed_in_f32,
                    routed_elems,
                    &self.stream,
                )
                .with_context(|| format!("layer {l}: cast routed_in f32"))?;
            }
            let stream = &self.stream;
            if packed {
                // Graph path (`cast_done == true`): the single contiguous D2H
                // was captured at the tail of the pre-MoE CUDA Graph, so there
                // is nothing to enqueue here beyond the stream sync below.
                if !cast_done {
                    ws.moe_d2h_pack_host.copy_from_device_range_on(
                        &ws.routed_in_f32,
                        0,
                        0,
                        routed_elems * 4,
                        stream,
                    )?;
                    ws.moe_d2h_pack_host.copy_from_device_range_on(
                        &ws.moe_ids,
                        0,
                        off_ids,
                        sel_elems * 4,
                        stream,
                    )?;
                    ws.moe_d2h_pack_host.copy_from_device_range_on(
                        &ws.moe_weights,
                        0,
                        off_w,
                        sel_elems * 4,
                        stream,
                    )?;
                }
            } else {
                ws.routed_in_host.copy_from_device_range_on(
                    &ws.routed_in_f32,
                    0,
                    0,
                    routed_elems * 4,
                    stream,
                )?;
                ws.moe_ids_host
                    .copy_from_device_range_on(&ws.moe_ids, 0, 0, sel_elems * 4, stream)?;
                ws.moe_weights_host
                    .copy_from_device_range_on(&ws.moe_weights, 0, 0, sel_elems * 4, stream)?;
            }
        }
        if let Some(t) = t_api {
            self.trace_add_host_api(t.elapsed().as_micros());
        }
        let ts = std::time::Instant::now();
        self.stream.sync()?;
        Ok(if prof_on { ts.elapsed().as_micros() } else { 0 })
    }

    /// Accumulate raw routed-expert selection counts for profile calibration.
    fn record_routed_expert_counts(&mut self, l: usize, n_tokens: usize) {
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let sel_elems = n_tokens * top_k;
        if l >= self.hot_expert_counts.len() {
            return;
        }
        let counts = &mut self.hot_expert_counts[l];
        if counts.is_empty() {
            return;
        }
        let packed = n_tokens <= MAX_VERIFY_ROWS;
        let (off_ids, _, _) = moe_d2h_pack_layout(n_tokens, n_latent, top_k);
        let ids_word = off_ids / 4;
        let ids: &[i32] = if packed {
            let all = self.ws.moe_d2h_pack_host.as_i32_slice();
            &all[ids_word..ids_word + sel_elems]
        } else {
            &self.ws.moe_ids_host.as_i32_slice()[..sel_elems]
        };
        for &eid in ids {
            if eid >= 0 {
                let e = eid as usize;
                if e < counts.len() {
                    counts[e] = counts[e].saturating_add(1);
                }
            }
        }
        if l < self.step_routed_counts.len() && self.step_routed_counts[l].len() == counts.len() {
            record_step_dedup_counts(&mut self.step_routed_counts[l], ids, n_tokens, top_k);
        }
    }

    /// Hot-expert partition + GPU/CPU expert execution + routed_up + shexp add
    /// (runs after [`Self::stage_moe_inputs_to_host`] has populated pinned host
    /// staging buffers).
    fn finish_moe_hot(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        prof_on: bool,
    ) -> Result<u128> {
        let cfg_n_expert = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let n_ff_exp = self.cfg.n_ff_exp;
        let swiglu_limit = self.cfg.swiglu_limit(l);
        let routed_elems = n_tokens * n_latent;
        let sel_elems = n_tokens * top_k;
        let packed = n_tokens <= MAX_VERIFY_ROWS;
        let (off_ids, off_w, _) = moe_d2h_pack_layout(n_tokens, n_latent, top_k);
        let ids_word = off_ids / 4;
        let w_word = off_w / 4;
        let trace_on = self.gpu_trace.is_some();
        let mid_graph_any_gpu = self.mid_moe_uses_graph(l, n_tokens, true);
        self.record_routed_expert_counts(l, n_tokens);

        let t_part = trace_on.then(std::time::Instant::now);

        // 2. Partition hot (GPU slot) vs cold (CPU expert id) into the
        //    persistent per-workspace scratch buffer (zero per-layer heap
        //    allocation).
        let is_verify = n_tokens <= MAX_VERIFY_ROWS;
        let partition_window = if is_verify { sel_elems } else { 6 * top_k };
        let (hits_inc, total_inc, unique_cold) = {
            let Hy41Workspace {
                moe_d2h_pack_host,
                moe_ids_host,
                moe_slot_ids_host,
                cpu_ids_scratch,
                ..
            } = &mut self.ws;
            let ids: &[i32] = if packed {
                let all = moe_d2h_pack_host.as_i32_slice();
                &all[ids_word..ids_word + sel_elems]
            } else {
                let all = moe_ids_host.as_i32_slice();
                &all[..sel_elems]
            };
            let slots = moe_slot_ids_host.as_i32_mut_slice();
            let cpu_ids = &mut cpu_ids_scratch[..sel_elems];
            cpu_ids.fill(-1);
            let hot = self.layers[l]
                .hot_experts
                .as_mut()
                .ok_or_else(|| anyhow!("layer {l}: missing hot expert cache"))?;
            hot.state.partition_step_windowed(
                ids,
                &mut slots[..sel_elems],
                cpu_ids,
                partition_window,
            )?
        };
        self.hot_cache_hits = self.hot_cache_hits.saturating_add(hits_inc);
        self.hot_cache_total = self.hot_cache_total.saturating_add(total_inc);
        if is_verify {
            self.verify_hot_hits = self.verify_hot_hits.saturating_add(hits_inc);
            self.verify_total_routes = self.verify_total_routes.saturating_add(total_inc);
        } else {
            self.prefill_hot_hits = self.prefill_hot_hits.saturating_add(hits_inc);
            self.prefill_total_routes = self.prefill_total_routes.saturating_add(total_inc);
        }

        // Optional hot-aware cold-tail pruning (by weight mass and/or count cap,
        // with zero-cost batch-union recovery): prune lowest-weight cold experts
        // and rescale survivors to preserve total routed weight.
        let mut effective_unique_cold = unique_cold;
        if self.moe_cold_cap.is_some() || self.moe_cold_mass.is_some() {
            let stream = &self.stream;
            let cold_cap = self.moe_cold_cap;
            let cold_mass = self.moe_cold_mass;
            let Hy41Workspace {
                moe_slot_ids_host,
                moe_d2h_pack_host,
                moe_weights_host,
                moe_weights,
                cpu_ids_scratch,
                ..
            } = &mut self.ws;
            {
                let slots_host = moe_slot_ids_host.as_i32_slice();
                let cpu_ids = &mut cpu_ids_scratch[..sel_elems];
                if packed {
                    let weights_all = moe_d2h_pack_host.as_f32_mut_slice();
                    apply_hot_aware_cold_pruning(
                        &slots_host[..sel_elems],
                        cpu_ids,
                        &mut weights_all[w_word..w_word + sel_elems],
                        n_tokens,
                        top_k,
                        cold_cap,
                        cold_mass,
                    );
                } else {
                    let weights_all = moe_weights_host.as_f32_mut_slice();
                    apply_hot_aware_cold_pruning(
                        &slots_host[..sel_elems],
                        cpu_ids,
                        &mut weights_all[..sel_elems],
                        n_tokens,
                        top_k,
                        cold_cap,
                        cold_mass,
                    );
                }
                if is_verify {
                    // Recount distinct surviving cold experts after pruning.
                    let mut seen = [0u64; 8];
                    let mut pruned_unique = 0u64;
                    for &cid in cpu_ids.iter() {
                        if cid >= 0 {
                            let e = cid as usize;
                            if e < 512 {
                                let bit = 1u64 << (e & 63);
                                if (seen[e >> 6] & bit) == 0 {
                                    seen[e >> 6] |= bit;
                                    pruned_unique += 1;
                                }
                            } else {
                                pruned_unique += 1;
                            }
                        }
                    }
                    effective_unique_cold = pruned_unique;
                }
            }
            // When the mid-MoE CUDA Graph is used (mode 1), its captured H2D
            // uploads the (possibly rescaled) weights from the host pack, so
            // the eager copy is only needed on the non-graph path.
            if !mid_graph_any_gpu {
                if packed {
                    moe_d2h_pack_host.copy_to_device_range_on(
                        moe_weights,
                        0,
                        off_w,
                        sel_elems * 4,
                        stream,
                    )?;
                } else {
                    moe_weights_host.copy_to_device_range_on(
                        moe_weights,
                        0,
                        0,
                        sel_elems * 4,
                        stream,
                    )?;
                }
            }
        }
        if is_verify {
            self.verify_unique_cold_experts_total = self
                .verify_unique_cold_experts_total
                .saturating_add(effective_unique_cold);
            let exp_bytes = self.layers[l]
                .cpu_experts
                .as_ref()
                .map(|c| c.bytes() / cfg_n_expert.max(1))
                .unwrap_or(0);
            self.verify_cold_bytes_total = self
                .verify_cold_bytes_total
                .saturating_add(effective_unique_cold.saturating_mul(exp_bytes as u64));
        }
        let any_gpu = self.ws.moe_slot_ids_host.as_i32_slice()[..sel_elems]
            .iter()
            .any(|&s| s >= 0);
        let any_cpu = self.ws.cpu_ids_scratch[..sel_elems]
            .iter()
            .any(|&c| c >= 0);
        if let Some(t) = t_part {
            self.trace_add_host_part(t.elapsed().as_micros());
        }

        if any_gpu && !mid_graph_any_gpu {
            let t_h2d = trace_on.then(std::time::Instant::now);
            let Hy41Workspace {
                moe_slot_ids_host,
                moe_slot_ids,
                ..
            } = &mut self.ws;
            moe_slot_ids_host.copy_to_device_range_on(
                moe_slot_ids,
                0,
                0,
                sel_elems * 4,
                &self.stream,
            )?;
            if let Some(t) = t_h2d {
                self.trace_add_host_api(t.elapsed().as_micros());
            }
        }

        // 3. Launch shared expert + GPU hot-expert cached forward asynchronously
        //    (a single mid-MoE CUDA graph replay when graphs are enabled).
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_MID_START)?;
        }
        let t_mid = trace_on.then(std::time::Instant::now);
        self.run_mid_moe(l, n_tokens, n_embd, any_gpu)?;
        if let Some(t) = t_mid {
            self.trace_add_host_api(t.elapsed().as_micros());
        }
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_MID_END)?;
        }

        // 4. Run cold experts on the CPU pool concurrently with GPU work.
        let tc = std::time::Instant::now();
        if any_cpu {
            let cpu_experts = self.layers[l]
                .cpu_experts
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing CPU experts"))?;
            let gate_slice = cpu_experts.gate.as_slice()?;
            let up_slice = cpu_experts.up.as_slice()?;
            let down_slice = cpu_experts.down.as_slice()?;
            let gate_dtype = cpu_experts.gate.dtype();
            let up_dtype = cpu_experts.up.dtype();
            let down_dtype = cpu_experts.down.dtype();
            let cpu_pool = self
                .cpu_moe_pool
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: CPU MoE pool not initialized"))?;
            let Hy41Workspace {
                routed_in_host,
                moe_weights_host,
                moe_d2h_pack_host,
                routed_out_host,
                cpu_ids_scratch,
                ..
            } = &mut self.ws;
            let routed_in_all: &[f32] = if packed {
                moe_d2h_pack_host.as_f32_slice()
            } else {
                routed_in_host.as_f32_slice()
            };
            let weights_all: &[f32] = if packed {
                moe_d2h_pack_host.as_f32_slice()
            } else {
                moe_weights_host.as_f32_slice()
            };
            let routed_in_s = &routed_in_all[..routed_elems];
            let weights_s = if packed {
                &weights_all[w_word..w_word + sel_elems]
            } else {
                &weights_all[..sel_elems]
            };
            let out_s = routed_out_host.as_f32_mut_slice();
            let cpu_ids = &cpu_ids_scratch[..sel_elems];
            cpu_pool
                .forward_subset(
                    routed_in_s,
                    cpu_ids,
                    weights_s,
                    gate_slice,
                    gate_dtype,
                    up_slice,
                    up_dtype,
                    down_slice,
                    down_dtype,
                    &mut out_s[..routed_elems],
                    n_tokens,
                    top_k,
                    cfg_n_expert,
                    n_latent,
                    n_ff_exp,
                    swiglu_limit,
                )
                .with_context(|| format!("layer {l}: CPU MoE experts (subset)"))?;
        }
        let cpu_elapsed = tc.elapsed().as_micros();
        if is_verify {
            self.verify_cpu_moe_ms_total += cpu_elapsed as f64 / 1000.0;
        }
        let cpu_us = if prof_on { cpu_elapsed } else { 0 };
        if trace_on {
            self.trace_add_cpu_moe(l, cpu_elapsed);
        }

        // 5. Bring CPU output back to GPU memory (the fused post-MoE graph /
        //    eager tail merges it with the GPU hot-expert output, applies
        //    `routed_up`, adds the Shared Expert, and runs the iHC post-add).
        let post_graph = self.post_moe_uses_graph(l, n_tokens);
        if any_cpu && !post_graph {
            let t_h2d = trace_on.then(std::time::Instant::now);
            let stream = &self.stream;
            let ws = &mut self.ws;
            ws.routed_out_host.copy_to_device_range_on(
                &mut ws.routed_out_f32,
                0,
                0,
                routed_elems * 4,
                stream,
            )?;
            if let Some(t) = t_h2d {
                self.trace_add_host_api(t.elapsed().as_micros());
            }
        }
        if !any_gpu && !any_cpu {
            self.ws
                .routed_out_f16
                .zero_on(self.stream.raw())
                .with_context(|| format!("layer {l}: zero pruned routed_out"))?;
        }
        let post_mode = if any_cpu {
            if any_gpu {
                2
            } else {
                0
            }
        } else {
            1
        };
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_POST_START)?;
        }
        let t_post = trace_on.then(std::time::Instant::now);
        self.run_post_moe(l, n_tokens, n_embd, post_mode)?;
        if let Some(t) = t_post {
            self.trace_add_host_api(t.elapsed().as_micros());
        }
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_POST_END)?;
        }

        // 6. Online promotion after prefill chunks (n_tokens >= 32).
        //    When a calibrated profile is loaded (`has_prior == true`), NEVER
        //    run the legacy `pick_promotion()` bulk loop (which ignored
        //    `core_slots` and evicted 1,000-2,000 calibrated experts during
        //    prefill!). Instead allow at most 2 adaptive-slot promotions per
        //    layer on large prefill chunks (`n_tokens >= 64`) via
        //    `pick_adaptive_promotion()`. Decode/verify adaptive promotion is
        //    handled globally by `maybe_adaptive_promote_and_decay`.
        let has_prior = self.layers[l]
            .hot_experts
            .as_ref()
            .map(|h| h.state.has_prior)
            .unwrap_or(false);
        let max_promote = if has_prior {
            if n_tokens >= 64 {
                2
            } else {
                0
            }
        } else if n_tokens >= 32 {
            self.layers[l]
                .hot_experts
                .as_ref()
                .map(|h| h.n_slots.min(8))
                .unwrap_or(0)
        } else {
            0
        };
        if max_promote > 0 {
            let stream = &self.stream;
            let promote_stage = &mut self.ws.promote_stage;
            let layer = &mut self.layers[l];
            let hot = layer
                .hot_experts
                .as_mut()
                .ok_or_else(|| anyhow!("layer {l}: missing hot expert cache"))?;
            let cpu = layer
                .cpu_experts
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing CPU experts"))?;
            let mut promoted = 0u64;
            for i in 0..max_promote {
                let picked = if has_prior {
                    hot.state
                        .pick_adaptive_promotion()
                        .map(|(slot, cold_e, _)| (slot, cold_e))
                } else {
                    hot.state.pick_promotion()
                };
                let Some((slot, cold_e)) = picked else {
                    break;
                };
                hot.upload_expert_pinned(cpu, cold_e, slot, promote_stage, stream)?;
                hot.state.apply_promotion(slot, cold_e);
                promoted += 1;
                if i + 1 < max_promote {
                    stream.sync()?;
                }
            }
            self.promotions_applied = self.promotions_applied.saturating_add(promoted);
        }

        Ok(cpu_us)
    }

    /// CPU-only MoE path (no hot cache): shared expert + CPU routed experts.
    fn finish_moe_cpu_only(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        prof_on: bool,
    ) -> Result<u128> {
        let cfg_n_expert = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let n_ff_exp = self.cfg.n_ff_exp;
        let swiglu_limit = self.cfg.swiglu_limit(l);
        let routed_elems = n_tokens * n_latent;
        let sel_elems = n_tokens * top_k;
        let packed = n_tokens <= MAX_VERIFY_ROWS;
        let (off_ids, off_w, _) = moe_d2h_pack_layout(n_tokens, n_latent, top_k);
        let ids_word = off_ids / 4;
        let w_word = off_w / 4;
        let trace_on = self.gpu_trace.is_some();
        self.record_routed_expert_counts(l, n_tokens);

        let t_part = trace_on.then(std::time::Instant::now);

        // Optional hot-aware cold-tail pruning (CPU-only MoE has no hot slots,
        // so every expert is treated as cold). Reuses the persistent workspace
        // scratch buffer instead of allocating per layer.
        let use_subset = if self.moe_cold_cap.is_some() || self.moe_cold_mass.is_some() {
            let cold_cap = self.moe_cold_cap;
            let cold_mass = self.moe_cold_mass;
            let Hy41Workspace {
                moe_d2h_pack_host,
                moe_ids_host,
                moe_weights_host,
                cpu_ids_scratch,
                ..
            } = &mut self.ws;
            let dummy_slots = &mut cpu_ids_scratch[..sel_elems];
            dummy_slots.fill(-1);
            if packed {
                let (ids, weights) =
                    pack_ids_weights_mut(moe_d2h_pack_host, off_ids, off_w, sel_elems);
                apply_hot_aware_cold_pruning(
                    dummy_slots,
                    ids,
                    weights,
                    n_tokens,
                    top_k,
                    cold_cap,
                    cold_mass,
                );
            } else {
                let ids = moe_ids_host.as_i32_mut_slice();
                let weights = moe_weights_host.as_f32_mut_slice();
                apply_hot_aware_cold_pruning(
                    dummy_slots,
                    &mut ids[..sel_elems],
                    &mut weights[..sel_elems],
                    n_tokens,
                    top_k,
                    cold_cap,
                    cold_mass,
                );
            }
            true
        } else {
            false
        };
        if let Some(t) = t_part {
            self.trace_add_host_part(t.elapsed().as_micros());
        }

        // 1. Launch the GPU Shared Expert asynchronously on main_stream
        //    (a single mid-MoE CUDA graph replay when graphs are enabled).
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_MID_START)?;
        }
        let t_mid = trace_on.then(std::time::Instant::now);
        self.run_mid_moe(l, n_tokens, n_embd, false)?;
        if let Some(t) = t_mid {
            self.trace_add_host_api(t.elapsed().as_micros());
        }
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_MID_END)?;
        }

        // 2. Concurrently run CPU routed experts on pinned host data.
        let tc = std::time::Instant::now();
        let cpu_experts = self.layers[l]
            .cpu_experts
            .as_ref()
            .ok_or_else(|| anyhow!("layer {l}: missing CPU experts"))?;
        let gate_slice = cpu_experts.gate.as_slice()?;
        let up_slice = cpu_experts.up.as_slice()?;
        let down_slice = cpu_experts.down.as_slice()?;
        let gate_dtype = cpu_experts.gate.dtype();
        let up_dtype = cpu_experts.up.dtype();
        let down_dtype = cpu_experts.down.dtype();
        let cpu_pool = self
            .cpu_moe_pool
            .as_ref()
            .ok_or_else(|| anyhow!("layer {l}: CPU MoE pool not initialized"))?;
        {
            let Hy41Workspace {
                routed_in_host,
                moe_ids_host,
                moe_weights_host,
                moe_d2h_pack_host,
                routed_out_host,
                ..
            } = &mut self.ws;
            let routed_in_all: &[f32] = if packed {
                moe_d2h_pack_host.as_f32_slice()
            } else {
                routed_in_host.as_f32_slice()
            };
            let ids_all: &[i32] = if packed {
                moe_d2h_pack_host.as_i32_slice()
            } else {
                moe_ids_host.as_i32_slice()
            };
            let weights_all: &[f32] = if packed {
                moe_d2h_pack_host.as_f32_slice()
            } else {
                moe_weights_host.as_f32_slice()
            };
            let routed_in_s = &routed_in_all[..routed_elems];
            let ids_s = if packed {
                &ids_all[ids_word..ids_word + sel_elems]
            } else {
                &ids_all[..sel_elems]
            };
            let weights_s = if packed {
                &weights_all[w_word..w_word + sel_elems]
            } else {
                &weights_all[..sel_elems]
            };
            let routed_out_host = routed_out_host.as_f32_mut_slice();
            let call_res = if use_subset {
                cpu_pool.forward_subset(
                    routed_in_s,
                    ids_s,
                    weights_s,
                    gate_slice,
                    gate_dtype,
                    up_slice,
                    up_dtype,
                    down_slice,
                    down_dtype,
                    &mut routed_out_host[..routed_elems],
                    n_tokens,
                    top_k,
                    cfg_n_expert,
                    n_latent,
                    n_ff_exp,
                    swiglu_limit,
                )
            } else {
                cpu_pool.forward(
                    routed_in_s,
                    ids_s,
                    weights_s,
                    gate_slice,
                    gate_dtype,
                    up_slice,
                    up_dtype,
                    down_slice,
                    down_dtype,
                    &mut routed_out_host[..routed_elems],
                    n_tokens,
                    top_k,
                    cfg_n_expert,
                    n_latent,
                    n_ff_exp,
                    swiglu_limit,
                )
            };
            call_res.with_context(|| format!("layer {l}: CPU MoE experts"))?;
        }
        let cpu_elapsed = tc.elapsed().as_micros();
        let cpu_us = if prof_on { cpu_elapsed } else { 0 };
        if trace_on {
            self.trace_add_cpu_moe(l, cpu_elapsed);
        }

        // 3. Hand CPU output back to GPU (H2D on main_stream is ordered after
        // the Shared Expert kernels already queued there) and run the fused
        // post-MoE tail (merge + routed_up + shexp add + iHC post-add).
        let post_graph = self.post_moe_uses_graph(l, n_tokens);
        if !post_graph {
            let t_h2d = trace_on.then(std::time::Instant::now);
            let stream = &self.stream;
            let ws = &mut self.ws;
            ws.routed_out_host.copy_to_device_range_on(
                &mut ws.routed_out_f32,
                0,
                0,
                routed_elems * 4,
                stream,
            )?;
            if let Some(t) = t_h2d {
                self.trace_add_host_api(t.elapsed().as_micros());
            }
        }
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_POST_START)?;
        }
        let t_post = trace_on.then(std::time::Instant::now);
        self.run_post_moe(l, n_tokens, n_embd, 0)?;
        if let Some(t) = t_post {
            self.trace_add_host_api(t.elapsed().as_micros());
        }
        if trace_on {
            self.trace_record_layer(l, TRACE_OFF_POST_END)?;
        }
        Ok(cpu_us)
    }

    /// Launch the eager fused post-MoE tail for layer `l`:
    /// `[merge routed_out (mode 0/2)] + routed_up + add_ihc_post_add`.
    fn launch_post_moe_eager(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        mode: usize,
    ) -> Result<()> {
        let hc = self.cfg.hc_mult;
        let rms_eps = self.cfg.rms_norm_eps;
        let n_latent = self.cfg.n_expert_latent;
        let routed_elems = n_tokens * n_latent;
        let stream = &self.stream;
        if mode == 0 || mode == 2 {
            let ws = &mut self.ws;
            hy41_merge_routed_f32_to_f16(
                &ws.routed_out_f32,
                &mut ws.routed_out_f16,
                routed_elems,
                mode == 2,
                stream,
            )
            .with_context(|| format!("layer {l}: merge routed_out f16"))?;
        }
        let moe = self.layers[l]
            .moe
            .as_ref()
            .ok_or_else(|| anyhow!("layer {l}: missing MoE weights"))?;
        let layer = &self.layers[l];
        let ws = &mut self.ws;
        linear_quant_f16(
            &self.cublas,
            &moe.routed_up.buf,
            moe.routed_up.dtype,
            &ws.routed_out_f16,
            &mut ws.branch_a_f16,
            &mut ws.scratch_f16,
            n_tokens,
            n_embd,
            n_latent,
            stream,
        )
        .with_context(|| format!("layer {l}: routed_up"))?;
        hy41_add_ihc_post_add(
            &mut ws.x_streams,
            &ws.branch_a_f16,
            &ws.branch_b_f16,
            &layer.post_ffw_norm,
            &ws.post_f32,
            n_tokens,
            n_embd,
            hc,
            rms_eps,
            stream,
        )
        .with_context(|| format!("layer {l}: add shexp + ihc post-add"))?;
        Ok(())
    }

    /// Launch the mid-MoE GPU sequence for layer `l`: Shared Expert into
    /// `ws.branch_b_f16` and, when `any_gpu`, the cached GPU hot experts into
    /// `ws.routed_out_f16`. Both read/write fixed workspace/weight pointers, so
    /// the whole sequence is CUDA-Graph safe.
    fn launch_mid_moe_eager(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        any_gpu: bool,
    ) -> Result<()> {
        self.launch_shared_expert(l, n_tokens, n_embd)?;
        if any_gpu {
            let top_k = self.cfg.n_expert_used;
            let n_latent = self.cfg.n_expert_latent;
            let n_ff_exp = self.cfg.n_ff_exp;
            let swiglu_limit = self.cfg.swiglu_limit(l);
            let stream = &self.stream;
            let hot = self.layers[l]
                .hot_experts
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing hot expert cache"))?;
            let ws = &mut self.ws;
            hy41_moe_experts_gpu_cached(
                &ws.routed_in_f16,
                &ws.moe_slot_ids,
                &ws.moe_weights,
                &hot.gate,
                hot.gate_dtype,
                &hot.up,
                hot.up_dtype,
                &hot.down,
                hot.down_dtype,
                &mut ws.routed_out_f16,
                &mut ws.expert_scratch_f32,
                n_tokens,
                top_k,
                hot.n_slots,
                n_latent,
                n_ff_exp,
                swiglu_limit,
                stream,
            )
            .with_context(|| format!("layer {l}: moe_experts_gpu_cached"))?;
        }
        Ok(())
    }

    /// Whether `run_mid_moe` will replay a captured CUDA Graph for
    /// `(layer, n_tokens, any_gpu)` (shared with the caller so eager H2D
    /// copies are skipped when the graph already captured them).
    fn mid_moe_uses_graph(&self, l: usize, n_tokens: usize, any_gpu: bool) -> bool {
        let mode = usize::from(any_gpu);
        self.use_cuda_graph
            && n_tokens >= 1
            && n_tokens <= MAX_VERIFY_ROWS
            && self.layers[l].moe.is_some()
            && (mode == 0 || self.layers[l].hot_experts.is_some())
    }

    /// Whether `run_post_moe` will replay a captured CUDA Graph for
    /// `(layer, n_tokens)`.
    fn post_moe_uses_graph(&self, l: usize, n_tokens: usize) -> bool {
        self.use_cuda_graph && n_tokens <= MAX_VERIFY_ROWS && self.layers[l].moe.is_some()
    }

    /// Capture-safe H2D uploads at the head of the mid-MoE graph: hot slot ids
    /// plus the (possibly cold-cap rescaled) routing weights.
    fn launch_mid_h2d_on_stream(&mut self, n_tokens: usize) -> Result<()> {
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let sel_elems = n_tokens * top_k;
        let (_, off_w, _) = moe_d2h_pack_layout(n_tokens, n_latent, top_k);
        let stream = &self.stream;
        let Hy41Workspace {
            moe_slot_ids_host,
            moe_slot_ids,
            moe_d2h_pack_host,
            moe_weights,
            ..
        } = &mut self.ws;
        moe_slot_ids_host.copy_to_device_range_on(
            moe_slot_ids,
            0,
            0,
            sel_elems * 4,
            stream,
        )?;
        moe_d2h_pack_host.copy_to_device_range_on(
            moe_weights,
            0,
            off_w,
            sel_elems * 4,
            stream,
        )?;
        Ok(())
    }

    /// Capture-safe H2D upload at the head of the post-MoE graph: CPU MoE
    /// output `routed_out_f32` (modes `0 = cpu_only`, `2 = both`).
    fn launch_post_h2d_on_stream(&mut self, n_tokens: usize, mode: usize) -> Result<()> {
        if mode == 0 || mode == 2 {
            let n_latent = self.cfg.n_expert_latent;
            let routed_bytes = n_tokens * n_latent * 4;
            let stream = &self.stream;
            let ws = &mut self.ws;
            ws.routed_out_host.copy_to_device_range_on(
                &mut ws.routed_out_f32,
                0,
                0,
                routed_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    /// Run the mid-MoE GPU sequence (Shared Expert + optional GPU hot experts)
    /// via a captured CUDA Graph when enabled for `n_tokens <= MAX_VERIFY_ROWS`,
    /// otherwise eagerly.
    fn run_mid_moe(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        any_gpu: bool,
    ) -> Result<()> {
        let mode = usize::from(any_gpu);
        if self.mid_moe_uses_graph(l, n_tokens, any_gpu) {
            let slot_idx = n_tokens - 1;
            let already_captured = self.mid_graphs[l][slot_idx][mode]
                .as_ref()
                .map(|g| g.is_captured())
                .unwrap_or(false);
            if !already_captured {
                self.capture_mid_moe_graph(l, n_tokens, n_embd, any_gpu)?;
            }
            self.mid_graphs[l][slot_idx][mode]
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: mid-MoE CUDA graph missing after capture"))?
                .launch(&self.stream)
                .with_context(|| {
                    format!("layer {l}: launching mid-MoE CUDA graph (M={n_tokens}, mode={mode})")
                })?;
        } else {
            self.launch_mid_moe_eager(l, n_tokens, n_embd, any_gpu)?;
        }
        Ok(())
    }

    /// Capture (lazily) one mid-MoE CUDA Graph for `(layer, n_tokens, any_gpu)`.
    /// For `any_gpu` (mode 1) the graph begins with the `moe_slot_ids` and
    /// `moe_weights` pinned H2D uploads so the host enqueues no eager copies.
    fn capture_mid_moe_graph(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        any_gpu: bool,
    ) -> Result<()> {
        ensure!(
            n_tokens >= 1 && n_tokens <= MAX_VERIFY_ROWS,
            "mid-MoE CUDA graph batch size {n_tokens} out of range 1..={MAX_VERIFY_ROWS}"
        );
        let mode = usize::from(any_gpu);
        let slot_idx = n_tokens - 1;
        self.stream
            .sync()
            .context("syncing stream before mid-MoE CUDA graph capture")?;
        let mut graph = self.mid_graphs[l][slot_idx][mode]
            .take()
            .unwrap_or_default();
        graph.begin_capture(&self.stream)?;
        let mut capture_err: Option<anyhow::Error> = None;
        if any_gpu {
            if let Err(err) = self.launch_mid_h2d_on_stream(n_tokens) {
                capture_err = Some(err);
            }
        }
        if capture_err.is_none() {
            if let Err(err) = self.launch_mid_moe_eager(l, n_tokens, n_embd, any_gpu) {
                capture_err = Some(err);
            }
        }
        if let Some(err) = capture_err {
            let _ = graph.end_capture(&self.stream);
            return Err(err).with_context(|| {
                format!("layer {l}: capturing mid-MoE CUDA graph (M={n_tokens}, mode={mode})")
            });
        }
        graph.end_capture(&self.stream)?;
        self.mid_graphs[l][slot_idx][mode] = Some(graph);
        Ok(())
    }

    /// Run the post-MoE tail via a captured CUDA Graph when enabled for
    /// `n_tokens <= MAX_VERIFY_ROWS`, otherwise eagerly.
    fn run_post_moe(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        mode: usize,
    ) -> Result<()> {
        ensure!(mode <= 2, "invalid post-MoE graph mode {mode}");
        if self.post_moe_uses_graph(l, n_tokens) {
            let slot_idx = n_tokens - 1;
            let already_captured = self.post_graphs[l][slot_idx][mode]
                .as_ref()
                .map(|g| g.is_captured())
                .unwrap_or(false);
            if !already_captured {
                self.capture_post_moe_graph(l, n_tokens, n_embd, mode)?;
            }
            self.post_graphs[l][slot_idx][mode]
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: post-MoE CUDA graph missing after capture"))?
                .launch(&self.stream)
                .with_context(|| {
                    format!("layer {l}: launching post-MoE CUDA graph (M={n_tokens}, mode={mode})")
                })?;
        } else {
            self.launch_post_moe_eager(l, n_tokens, n_embd, mode)?;
        }
        Ok(())
    }

    /// Capture (lazily) one post-MoE CUDA Graph for `(layer, n_tokens, mode)`.
    /// For `mode == 0` / `mode == 2` the graph begins with the `routed_out`
    /// pinned H2D upload so the host enqueues no eager copy.
    fn capture_post_moe_graph(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        mode: usize,
    ) -> Result<()> {
        ensure!(
            n_tokens >= 1 && n_tokens <= MAX_VERIFY_ROWS,
            "post-MoE CUDA graph batch size {n_tokens} out of range 1..={MAX_VERIFY_ROWS}"
        );
        let slot_idx = n_tokens - 1;
        self.stream
            .sync()
            .context("syncing stream before post-MoE CUDA graph capture")?;
        let mut graph = self.post_graphs[l][slot_idx][mode]
            .take()
            .unwrap_or_default();
        graph.begin_capture(&self.stream)?;
        let mut capture_err: Option<anyhow::Error> = None;
        if let Err(err) = self.launch_post_h2d_on_stream(n_tokens, mode) {
            capture_err = Some(err);
        }
        if capture_err.is_none() {
            if let Err(err) = self.launch_post_moe_eager(l, n_tokens, n_embd, mode) {
                capture_err = Some(err);
            }
        }
        if let Some(err) = capture_err {
            let _ = graph.end_capture(&self.stream);
            return Err(err).with_context(|| {
                format!("layer {l}: capturing post-MoE CUDA graph (M={n_tokens}, mode={mode})")
            });
        }
        graph.end_capture(&self.stream)?;
        self.post_graphs[l][slot_idx][mode] = Some(graph);
        Ok(())
    }

    /// Capture (lazily) one dense-layer full CUDA Graph for `(layer, n_tokens)`.
    fn capture_dense_layer_graph(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
    ) -> Result<()> {
        ensure!(
            n_tokens >= 1 && n_tokens <= MAX_VERIFY_ROWS,
            "dense CUDA graph batch size {n_tokens} out of range 1..={MAX_VERIFY_ROWS}"
        );
        let slot_idx = n_tokens - 1;
        self.stream
            .sync()
            .context("syncing stream before dense CUDA graph capture")?;
        let mut graph = self.layer0_graphs[slot_idx].take().unwrap_or_default();
        graph.begin_capture(&self.stream)?;
        if let Err(err) = self.launch_dense_layer(l, n_tokens, n_embd) {
            let _ = graph.end_capture(&self.stream);
            return Err(err).with_context(|| {
                format!("layer {l}: capturing dense CUDA graph (M={n_tokens})")
            });
        }
        graph.end_capture(&self.stream)?;
        self.layer0_graphs[slot_idx] = Some(graph);
        Ok(())
    }

    /// Launch a complete dense layer (attention + dense FFN + both iHC
    /// post-adds). Capture-safe: only device kernels + cuBLAS GEMMs.
    fn launch_dense_layer(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
    ) -> Result<()> {
        let hc = self.cfg.hc_mult;
        let rms_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_magnitude = self.cfg.hc_magnitude;
        let n_head = self.cfg.head_count(l);
        let is_swa = self.cfg.is_swa(l);
        let rope_theta = self.cfg.rope_theta(l);
        let q_lora_rank = self.cfg.q_lora_rank;
        let kv_lora_rank = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let qk_rope = self.cfg.qk_rope_head_dim;
        let qk_tot = qk_nope + qk_rope;
        let kv_tot = kv_lora_rank + qk_rope;
        let v_head = self.cfg.v_head_dim;
        let swa_window = self.cfg.swa_window;
        let attn_scale = self.cfg.mla_attn_scale();
        let cap = self.cache_caps[l];
        let kpool = self.cfg.indexer_kpool.max(1);
        let do_indexer_prep = !is_swa && self.cfg.has_indexer(l);
        let idx_head = self.cfg.indexer_n_head;
        let idx_dim = self.cfg.indexer_head_dim;
        let rope_theta_dsa = self.cfg.rope_theta_dsa;
        let max_ctx = self.cfg.max_ctx;

        // Attention pre-iHC + norm.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_ihc_pre_norm(
                &ws.x_streams,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                &layer.attn_norm,
                &mut ws.cur_f16,
                &mut ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                hc_eps,
                hc_magnitude,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc pre-norm (attn)"))?;
        }

        // MLA query / kv / gate projections + attention.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            launch_attn_qkvg(
                &self.cublas,
                layer,
                ws,
                n_tokens,
                n_embd,
                q_lora_rank,
                kv_tot,
                n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_qkvg"))?;
            rms_norm_f16(
                &ws.q_a_f16,
                Some(&layer.attn_q_a_norm),
                &mut ws.qr_f16,
                n_tokens,
                q_lora_rank,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_q_a_norm"))?;
            linear_quant_f16(
                &self.cublas,
                &layer.attn_q_b.buf,
                layer.attn_q_b.dtype,
                &ws.qr_f16,
                &mut ws.q_raw_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_head * qk_tot,
                q_lora_rank,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_q_b"))?;
            hy41_mla_q_absorb_rope(
                &ws.q_raw_f16,
                &layer.attn_k_b.buf,
                layer.attn_k_b.dtype,
                &ws.positions,
                &mut ws.q_full_f16,
                n_tokens,
                n_head,
                qk_nope,
                qk_rope,
                kv_lora_rank,
                rope_theta,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_q_absorb_rope"))?;
            hy41_mla_kv_norm_rope_write(
                &ws.kv_cmpr_pe_f16,
                &layer.attn_kv_a_norm,
                &ws.positions,
                &mut self.kv_caches[l],
                n_tokens,
                kv_lora_rank,
                qk_rope,
                rms_eps,
                rope_theta,
                is_swa,
                cap,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_kv_norm_rope_write"))?;
        }

        if do_indexer_prep {
            let layer_indexer = self.layers[l]
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing indexer weights"))?;
            let ws = &mut self.ws;
            let cache = self.indexer_caches[l]
                .as_mut()
                .ok_or_else(|| anyhow!("layer {l}: missing indexer cache"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_indexer.attn_q_b.buf,
                layer_indexer.attn_q_b.dtype,
                &ws.qr_f16,
                &mut ws.iq_raw_f16,
                &mut ws.scratch_f16,
                n_tokens,
                idx_head * idx_dim,
                q_lora_rank,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer attn_q_b"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_indexer.attn_k.buf,
                layer_indexer.attn_k.dtype,
                &ws.cur_f16,
                &mut ws.ik_raw_f16,
                &mut ws.scratch_f16,
                n_tokens,
                idx_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer attn_k"))?;
            hy41_indexer_prep(
                &ws.iq_raw_f16,
                &ws.ik_raw_f16,
                &layer_indexer.k_norm,
                &layer_indexer.comp_val,
                &layer_indexer.comp_gate,
                &ws.positions,
                &mut ws.iq_rot_f32,
                &mut cache.lid_cache,
                n_tokens,
                idx_head,
                idx_dim,
                qk_rope,
                rms_eps,
                rope_theta_dsa,
                max_ctx,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer_prep"))?;
        }

        // MLA attention + V absorb + gate + output + attention post-iHC.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_mla_attention_f16(
                &ws.q_full_f16,
                &self.kv_caches[l],
                Some(&layer.attn_sinks),
                &ws.positions,
                None,
                &mut ws.attn_latent_f16,
                n_tokens,
                n_head,
                kv_lora_rank,
                qk_rope,
                attn_scale,
                is_swa,
                swa_window,
                cap,
                kpool,
                0,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_attention"))?;
            hy41_mla_v_absorb(
                &ws.attn_latent_f16,
                &layer.attn_v_b.buf,
                layer.attn_v_b.dtype,
                &mut ws.attn_v_f16,
                n_tokens,
                n_head,
                kv_lora_rank,
                v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_v_absorb"))?;
            gate_sigmoid_mul_f16(
                &ws.attn_v_f16,
                &ws.attn_gate_f16,
                &mut ws.gated_f16,
                n_tokens * n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: gate_sigmoid_mul"))?;
            linear_quant_f16(
                &self.cublas,
                &layer.attn_output.buf,
                layer.attn_output.dtype,
                &ws.gated_f16,
                &mut ws.attn_out_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_embd,
                n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_output"))?;
            hy41_ihc_post_add(
                &mut ws.x_streams,
                &ws.attn_out_f16,
                &layer.post_attention_norm,
                &ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc post-add (attn)"))?;
        }

        // FFN pre-iHC + norm.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_ihc_pre_norm(
                &ws.x_streams,
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                &layer.ffn_norm,
                &mut ws.cur_f16,
                &mut ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                hc_eps,
                hc_magnitude,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc pre-norm (ffn)"))?;
        }

        // Dense FFN + post-iHC.
        {
            let layer = &self.layers[l];
            let ffn = layer
                .ffn_dense
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing dense FFN"))?;
            let ws = &mut self.ws;
            ffn_gate_up_swiglu_quant_f16(
                &self.cublas,
                &ffn.gate.buf,
                ffn.gate.dtype,
                &ffn.up.buf,
                ffn.up.dtype,
                &ws.cur_f16,
                &mut ws.ffn_act_f16,
                Some(&mut ws.ffn_gate_f16),
                Some(&mut ws.ffn_up_f16),
                &mut ws.scratch_f16,
                n_tokens,
                self.cfg.n_ff_dense,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: dense ffn gate/up"))?;
            linear_quant_f16(
                &self.cublas,
                &ffn.down.buf,
                ffn.down.dtype,
                &ws.ffn_act_f16,
                &mut ws.ffn_out_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_embd,
                self.cfg.n_ff_dense,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: dense ffn down"))?;
            hy41_ihc_post_add(
                &mut ws.x_streams,
                &ws.ffn_out_f16,
                &layer.post_ffw_norm,
                &ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc post-add (ffn)"))?;
        }
        Ok(())
    }

    /// Capture (lazily) one MoE pre-CPU CUDA Graph for `(layer, n_tokens)`.
    fn capture_moe_layer_graph(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        do_indexer_prep: bool,
    ) -> Result<()> {
        ensure!(
            n_tokens >= 1 && n_tokens <= MAX_VERIFY_ROWS,
            "MoE CUDA graph batch size {n_tokens} out of range 1..={MAX_VERIFY_ROWS}"
        );
        let slot_idx = n_tokens - 1;
        self.stream
            .sync()
            .context("syncing stream before MoE CUDA graph capture")?;
        let mut graph = self.layer_graphs[l][slot_idx].take().unwrap_or_default();
        graph.begin_capture(&self.stream)?;
        if let Err(err) = self.launch_moe_pre_moe(l, n_tokens, n_embd, do_indexer_prep) {
            let _ = graph.end_capture(&self.stream);
            return Err(err).with_context(|| {
                format!("layer {l}: capturing pre-MoE CUDA graph (M={n_tokens})")
            });
        }
        graph.end_capture(&self.stream)?;
        self.layer_graphs[l][slot_idx] = Some(graph);
        Ok(())
    }

    /// Launch the position-independent pre-CPU kernel sequence for one MoE
    /// layer (optional Engram, attention, optional dense-regime indexer prep,
    /// MoE router + routed_down through `cast_f16_to_f32` of `routed_in`).
    /// Capture-safe: only device kernels + cuBLAS GEMMs, no host sync/alloc.
    fn launch_moe_pre_moe(
        &mut self,
        l: usize,
        n_tokens: usize,
        n_embd: usize,
        do_indexer_prep: bool,
    ) -> Result<()> {
        let hc = self.cfg.hc_mult;
        let rms_eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_magnitude = self.cfg.hc_magnitude;
        let n_head = self.cfg.head_count(l);
        let is_swa = self.cfg.is_swa(l);
        let rope_theta = self.cfg.rope_theta(l);
        let q_lora_rank = self.cfg.q_lora_rank;
        let kv_lora_rank = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let qk_rope = self.cfg.qk_rope_head_dim;
        let qk_tot = qk_nope + qk_rope;
        let kv_tot = kv_lora_rank + qk_rope;
        let v_head = self.cfg.v_head_dim;
        let swa_window = self.cfg.swa_window;
        let attn_scale = self.cfg.mla_attn_scale();
        let cap = self.cache_caps[l];
        let kpool = self.cfg.indexer_kpool.max(1);
        let n_expert = self.cfg.n_expert;
        let top_k = self.cfg.n_expert_used;
        let n_latent = self.cfg.n_expert_latent;
        let weights_norm = self.cfg.expert_weights_norm;
        let weights_scale = self.cfg.expert_weights_scale;

        // Non-owning views into the contiguous D2H pack buffer so the router,
        // cast and a single trailing `cudaMemcpyAsync` all operate on one
        // packed allocation. The captured graph nodes keep these raw pointers,
        // and the owning `ws.moe_d2h_pack_dev` outlives every replay.
        let routed_bytes = n_tokens * n_latent * 4;
        let sel_bytes = n_tokens * top_k * 4;
        let (off_ids, off_w, total_pack_bytes) =
            moe_d2h_pack_layout(n_tokens, n_latent, top_k);
        let mut pack_routed_in =
            unsafe { self.ws.moe_d2h_pack_dev.alias_slice(0, routed_bytes)? };
        let mut pack_ids = unsafe { self.ws.moe_d2h_pack_dev.alias_slice(off_ids, sel_bytes)? };
        let mut pack_weights =
            unsafe { self.ws.moe_d2h_pack_dev.alias_slice(off_w, sel_bytes)? };

        // Engram (PLE) device kernels for Engram layers. The host staging +
        // H2D upload runs before graph capture/launch.
        if self.layers[l].engram.is_some() {
            self.launch_engram_device(l, n_tokens)?;
        }

        // Attention pre-iHC + norm.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_ihc_pre_norm(
                &ws.x_streams,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                &layer.attn_norm,
                &mut ws.cur_f16,
                &mut ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                hc_eps,
                hc_magnitude,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc pre-norm (attn)"))?;
        }

        // MLA query / kv / gate projections.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            launch_attn_qkvg(
                &self.cublas,
                layer,
                ws,
                n_tokens,
                n_embd,
                q_lora_rank,
                kv_tot,
                n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_qkvg"))?;
            rms_norm_f16(
                &ws.q_a_f16,
                Some(&layer.attn_q_a_norm),
                &mut ws.qr_f16,
                n_tokens,
                q_lora_rank,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_q_a_norm"))?;
            linear_quant_f16(
                &self.cublas,
                &layer.attn_q_b.buf,
                layer.attn_q_b.dtype,
                &ws.qr_f16,
                &mut ws.q_raw_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_head * qk_tot,
                q_lora_rank,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_q_b"))?;
            hy41_mla_q_absorb_rope(
                &ws.q_raw_f16,
                &layer.attn_k_b.buf,
                layer.attn_k_b.dtype,
                &ws.positions,
                &mut ws.q_full_f16,
                n_tokens,
                n_head,
                qk_nope,
                qk_rope,
                kv_lora_rank,
                rope_theta,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_q_absorb_rope"))?;
            hy41_mla_kv_norm_rope_write(
                &ws.kv_cmpr_pe_f16,
                &layer.attn_kv_a_norm,
                &ws.positions,
                &mut self.kv_caches[l],
                n_tokens,
                kv_lora_rank,
                qk_rope,
                rms_eps,
                rope_theta,
                is_swa,
                cap,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_kv_norm_rope_write"))?;
        }

        // DSA indexer prep (dense regime; pool building happens outside the
        // graph after launch when a kpool boundary was crossed).
        if do_indexer_prep {
            let layer_indexer = self.layers[l]
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing indexer weights"))?;
            let idx_head = self.cfg.indexer_n_head;
            let idx_dim = self.cfg.indexer_head_dim;
            let rope_theta_dsa = self.cfg.rope_theta_dsa;
            let max_ctx = self.cfg.max_ctx;
            let ws = &mut self.ws;
            let cache = self.indexer_caches[l]
                .as_mut()
                .ok_or_else(|| anyhow!("layer {l}: missing indexer cache"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_indexer.attn_q_b.buf,
                layer_indexer.attn_q_b.dtype,
                &ws.qr_f16,
                &mut ws.iq_raw_f16,
                &mut ws.scratch_f16,
                n_tokens,
                idx_head * idx_dim,
                q_lora_rank,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer attn_q_b"))?;
            linear_quant_f16(
                &self.cublas,
                &layer_indexer.attn_k.buf,
                layer_indexer.attn_k.dtype,
                &ws.cur_f16,
                &mut ws.ik_raw_f16,
                &mut ws.scratch_f16,
                n_tokens,
                idx_dim,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer attn_k"))?;
            hy41_indexer_prep(
                &ws.iq_raw_f16,
                &ws.ik_raw_f16,
                &layer_indexer.k_norm,
                &layer_indexer.comp_val,
                &layer_indexer.comp_gate,
                &ws.positions,
                &mut ws.iq_rot_f32,
                &mut cache.lid_cache,
                n_tokens,
                idx_head,
                idx_dim,
                qk_rope,
                rms_eps,
                rope_theta_dsa,
                max_ctx,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer_prep"))?;
        }

        // MLA attention + V absorb + gate + output + attention post-iHC.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_mla_attention_f16(
                &ws.q_full_f16,
                &self.kv_caches[l],
                Some(&layer.attn_sinks),
                &ws.positions,
                None,
                &mut ws.attn_latent_f16,
                n_tokens,
                n_head,
                kv_lora_rank,
                qk_rope,
                attn_scale,
                is_swa,
                swa_window,
                cap,
                kpool,
                0,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_attention"))?;
            hy41_mla_v_absorb(
                &ws.attn_latent_f16,
                &layer.attn_v_b.buf,
                layer.attn_v_b.dtype,
                &mut ws.attn_v_f16,
                n_tokens,
                n_head,
                kv_lora_rank,
                v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: mla_v_absorb"))?;
            gate_sigmoid_mul_f16(
                &ws.attn_v_f16,
                &ws.attn_gate_f16,
                &mut ws.gated_f16,
                n_tokens * n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: gate_sigmoid_mul"))?;
            linear_quant_f16(
                &self.cublas,
                &layer.attn_output.buf,
                layer.attn_output.dtype,
                &ws.gated_f16,
                &mut ws.attn_out_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_embd,
                n_head * v_head,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: attn_output"))?;
            hy41_ihc_post_add(
                &mut ws.x_streams,
                &ws.attn_out_f16,
                &layer.post_attention_norm,
                &ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc post-add (attn)"))?;
        }

        // FFN pre-iHC + norm.
        {
            let layer = &self.layers[l];
            let ws = &mut self.ws;
            hy41_ihc_pre_norm(
                &ws.x_streams,
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                &layer.ffn_norm,
                &mut ws.cur_f16,
                &mut ws.post_f32,
                n_tokens,
                n_embd,
                hc,
                rms_eps,
                hc_eps,
                hc_magnitude,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: ihc pre-norm (ffn)"))?;
        }

        // MoE router + routed_down.
        {
            let layer = &self.layers[l];
            let moe = layer
                .moe
                .as_ref()
                .ok_or_else(|| anyhow!("layer {l}: missing MoE weights"))?;
            let ws = &mut self.ws;
            hy41_moe_router(
                &ws.cur_f16,
                &moe.gate_inp,
                moe.exp_probs_b.as_ref(),
                &mut pack_ids,
                &mut pack_weights,
                n_tokens,
                n_embd,
                n_expert,
                top_k,
                weights_norm,
                weights_scale,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: moe_router"))?;
            linear_quant_f16(
                &self.cublas,
                &moe.routed_down.buf,
                moe.routed_down.dtype,
                &ws.cur_f16,
                &mut ws.routed_in_f16,
                &mut ws.scratch_f16,
                n_tokens,
                n_latent,
                n_embd,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: routed_down"))?;
        }

        // Cast routed_in f16 -> f32 into the pack buffer, then capture ONE
        // contiguous D2H copy of `[routed_in_f32 | moe_ids | moe_weights]`.
        {
            let ws = &mut self.ws;
            hy41_cast_f16_to_f32(
                &ws.routed_in_f16,
                &mut pack_routed_in,
                n_tokens * n_latent,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: cast routed_in f32"))?;
        }
        self.ws
            .moe_d2h_pack_host
            .copy_from_device_range_on(
                &self.ws.moe_d2h_pack_dev,
                0,
                0,
                total_pack_bytes,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: captured MoE D2H pack"))?;
        Ok(())
    }

    /// Build IndexPool keys for any newly completed `kpool` groups after a
    /// dense-regime graph launch (cheap host-side condition; the device kernel
    /// only fires once every `kpool` tokens).
    fn maybe_build_indexer_pools(&mut self, l: usize, max_pos: usize) -> Result<()> {
        let kpool = self.cfg.indexer_kpool.max(1);
        let max_pools = max_pools_for(&self.cfg);
        let new_complete = ((max_pos + 1) / kpool).min(max_pools);
        let idx_dim = self.cfg.indexer_head_dim;
        let qk_rope = self.cfg.qk_rope_head_dim;
        let rms_eps = self.cfg.rms_norm_eps;
        let rope_theta_dsa = self.cfg.rope_theta_dsa;
        let layer_indexer = self.layers[l]
            .indexer
            .as_ref()
            .ok_or_else(|| anyhow!("layer {l}: missing indexer weights"))?;
        let cache = self.indexer_caches[l]
            .as_mut()
            .ok_or_else(|| anyhow!("layer {l}: missing indexer cache"))?;
        if new_complete > cache.pool_built_count {
            hy41_indexer_build_pools(
                &cache.lid_cache,
                &layer_indexer.comp_ape,
                &layer_indexer.comp_norm,
                &mut cache.pool_k_cache,
                cache.pool_built_count,
                new_complete,
                kpool,
                idx_dim,
                qk_rope,
                rms_eps,
                rope_theta_dsa,
                &self.stream,
            )
            .with_context(|| format!("layer {l}: indexer_build_pools"))?;
            cache.pool_built_count = new_complete;
        }
        Ok(())
    }

    /// Clear a layer's DFly2.1 selection export flags for graph-replayed
    /// layers (which always run in the dense regime with no pool selection).
    fn dfly_clear_layer_selection(&mut self, l: usize, logits_mode: LogitsMode) {
        if !self.dfly_export_enabled || logits_mode == LogitsMode::None {
            return;
        }
        let Some(j) = self.dfly_layer_slot.get(l).copied().flatten() else {
            return;
        };
        match logits_mode {
            LogitsMode::LastOnly => self.dfly_saved_active[j] = false,
            LogitsMode::AllRows => self.dfly_forward_active[j] = false,
            LogitsMode::None => {}
        }
    }

    /// Launch the final iHC head norm + `lm_head` projection + argmax eagerly.
    fn launch_head(&mut self, n_tokens: usize, logits_mode: LogitsMode) -> Result<()> {
        let n_embd = self.cfg.n_embd;
        let hc = self.cfg.hc_mult;
        match logits_mode {
            LogitsMode::None => {}
            LogitsMode::LastOnly => {
                let last = n_tokens - 1;
                {
                    let ws = &mut self.ws;
                    hy41_ihc_head_norm(
                        &ws.x_streams,
                        last,
                        &self.output_hc_fn,
                        &self.output_hc_scale,
                        &self.output_hc_base,
                        &self.output_norm,
                        &mut ws.head_normed_f16,
                        1,
                        n_embd,
                        hc,
                        self.cfg.rms_norm_eps,
                        self.cfg.hc_eps,
                        &self.stream,
                    )
                    .context("ihc head norm")?;
                    let n_vocab = self.cfg.n_vocab;
                    output_projection(
                        &self.output_weight,
                        self.output_weight_dtype,
                        &self.cublas,
                        &ws.head_normed_f16,
                        &mut ws.logits_f32,
                        &mut ws.scratch_f16,
                        1,
                        n_vocab,
                        n_embd,
                        &self.stream,
                    )?;
                    argmax_f32(
                        &ws.logits_f32,
                        n_vocab,
                        &mut ws.argmax_token,
                        &self.stream,
                    )
                    .context("argmax")?;
                }
                if self.dfly_export_enabled {
                    copy_d2d(
                        &mut self.last_head_hidden_f16,
                        0,
                        &self.ws.head_normed_f16,
                        0,
                        n_embd * 2,
                        &self.stream,
                    )?;
                }
            }
            LogitsMode::AllRows => {
                let ws = &mut self.ws;
                hy41_ihc_head_norm(
                    &ws.x_streams,
                    0,
                    &self.output_hc_fn,
                    &self.output_hc_scale,
                    &self.output_hc_base,
                    &self.output_norm,
                    &mut ws.head_normed_batch_f16,
                    n_tokens,
                    n_embd,
                    hc,
                    self.cfg.rms_norm_eps,
                    self.cfg.hc_eps,
                    &self.stream,
                )
                .context("ihc head norm (batch)")?;
                let n_vocab = self.cfg.n_vocab;
                output_projection(
                    &self.output_weight,
                    self.output_weight_dtype,
                    &self.cublas,
                    &ws.head_normed_batch_f16,
                    &mut ws.verify_logits_f32,
                    &mut ws.scratch_f16,
                    n_tokens,
                    n_vocab,
                    n_embd,
                    &self.stream,
                )?;
                argmax_batch_f32(
                    &ws.verify_logits_f32,
                    n_tokens,
                    n_vocab,
                    &mut ws.argmax_batch,
                    &self.stream,
                )
                .context("verify argmax batch")?;
            }
        }
        Ok(())
    }

    /// Capture (lazily) one final-head CUDA Graph for `(n_tokens, logits_mode)`.
    fn capture_head_graph(&mut self, n_tokens: usize, logits_mode: LogitsMode) -> Result<()> {
        ensure!(
            n_tokens >= 1 && n_tokens <= MAX_VERIFY_ROWS,
            "head CUDA graph batch size {n_tokens} out of range 1..={MAX_VERIFY_ROWS}"
        );
        let mode = match logits_mode {
            LogitsMode::LastOnly => 0usize,
            LogitsMode::AllRows => 1usize,
            LogitsMode::None => return Ok(()),
        };
        let slot_idx = n_tokens - 1;
        self.stream
            .sync()
            .context("syncing stream before head CUDA graph capture")?;
        let mut graph = self.head_graphs[slot_idx][mode].take().unwrap_or_default();
        graph.begin_capture(&self.stream)?;
        if let Err(err) = self.launch_head(n_tokens, logits_mode) {
            let _ = graph.end_capture(&self.stream);
            return Err(err).with_context(|| {
                format!("capturing head CUDA graph (M={n_tokens}, mode={mode})")
            });
        }
        graph.end_capture(&self.stream)?;
        self.head_graphs[slot_idx][mode] = Some(graph);
        Ok(())
    }

    /// Run the final head via a captured CUDA Graph when enabled for
    /// `n_tokens <= MAX_VERIFY_ROWS`, otherwise eagerly.
    fn run_head(&mut self, n_tokens: usize, logits_mode: LogitsMode) -> Result<()> {
        if logits_mode == LogitsMode::None {
            return Ok(());
        }
        if self.use_cuda_graph && n_tokens <= MAX_VERIFY_ROWS {
            let mode = match logits_mode {
                LogitsMode::LastOnly => 0usize,
                LogitsMode::AllRows => 1usize,
                LogitsMode::None => return Ok(()),
            };
            let slot_idx = n_tokens - 1;
            let already_captured = self.head_graphs[slot_idx][mode]
                .as_ref()
                .map(|g| g.is_captured())
                .unwrap_or(false);
            if !already_captured {
                self.capture_head_graph(n_tokens, logits_mode)?;
            }
            self.head_graphs[slot_idx][mode]
                .as_ref()
                .ok_or_else(|| anyhow!("head CUDA graph missing after capture"))?
                .launch(&self.stream)
                .with_context(|| {
                    format!("launching head CUDA graph (M={n_tokens}, mode={mode})")
                })?;
        } else {
            self.launch_head(n_tokens, logits_mode)?;
        }
        Ok(())
    }

    /// Launch the GPU Shared Expert for layer `l`, writing to `ws.branch_b_f16`.
    fn launch_shared_expert(&mut self, l: usize, n_tokens: usize, n_embd: usize) -> Result<()> {
        let moe = self.layers[l]
            .moe
            .as_ref()
            .ok_or_else(|| anyhow!("layer {l}: missing MoE weights"))?;
        let n_ff_exp = self.cfg.n_ff_exp;
        let ws = &mut self.ws;
        ffn_gate_up_swiglu_quant_f16(
            &self.cublas,
            &moe.gate_shexp.buf,
            moe.gate_shexp.dtype,
            &moe.up_shexp.buf,
            moe.up_shexp.dtype,
            &ws.cur_f16,
            &mut ws.ffn_act_f16,
            Some(&mut ws.ffn_gate_f16),
            Some(&mut ws.ffn_up_f16),
            &mut ws.scratch_f16,
            n_tokens,
            n_ff_exp,
            n_embd,
            &self.stream,
        )
        .with_context(|| format!("layer {l}: shexp gate/up"))?;
        linear_quant_f16(
            &self.cublas,
            &moe.down_shexp.buf,
            moe.down_shexp.dtype,
            &ws.ffn_act_f16,
            &mut ws.branch_b_f16,
            &mut ws.scratch_f16,
            n_tokens,
            n_embd,
            n_ff_exp,
            &self.stream,
        )
        .with_context(|| format!("layer {l}: shexp down"))?;
        Ok(())
    }
}


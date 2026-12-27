//! `baku2_cli` — Muse Glimmer 1.5 30B command-line inference tool.
//!
//! Also provides `--gguf-header-test` to validate GGUF parsing and tokenizer
//! loading without touching the GPU.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;

use std::sync::Arc;

use baku2::chat_template::{
    build_muse_multimodal_prompt, render_muse_glimmer_prompt, ChatMessageInput, PromptOptions,
};
use baku2::dflash2::DFlash2Config;
use baku2::gguf::{GgufFile, GgufSet, MetadataValue};
use baku2::hy41_chat::{
    build_hy41_multimodal_prompt, hy41_image_placeholder, render_hy41_prompt, Hy41PromptOptions,
};
use baku2::hy41_model::{HotExpertProfile, Hy41LoadOptions, Hy41Model, MultimodalPrompt};
use baku2::model::{MuseGlimmerModel, MAX_UBATCH};
use baku2::muse_vision::MuseVisionEncoder;
use baku2::sampler::Sampler;
use baku2::tokenizer::BpeTokenizer;
use baku2::types::{KvDtype, SamplingParams};
use baku2::vision::{Hy41VisionEncoder, VISION_VRAM_RESERVE_BYTES};

#[derive(Parser, Debug)]
#[command(
    name = "baku2_cli",
    version,
    about = "Dedicated Rust + SM86 CUDA inference engine for Muse Glimmer 1.5 30B"
)]
struct Args {
    /// Path to the GGUF model file.
    #[arg(long)]
    model: PathBuf,

    /// Prompt text to prefill.
    #[arg(long, default_value = "Hello")]
    prompt: String,

    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,

    /// Maximum context length.
    #[arg(long, default_value_t = 4096)]
    max_ctx: usize,

    /// Global (NoPE) layer KV cache dtype: f16 or q4_1.
    #[arg(long, default_value = "f16")]
    global_kv: String,

    /// Sampling temperature (<= 0 for greedy).
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,

    /// Nucleus sampling top-p.
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,

    /// Top-k sampling (0 disables).
    #[arg(long, default_value_t = 64)]
    top_k: usize,

    /// RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional DFlash-2 drafter GGUF for native speculative decoding.
    #[arg(long)]
    draft: Option<PathBuf>,

    /// Maximum number of draft tokens proposed per speculative step
    /// (Muse Glimmer DFlash-2 default: 7; Hy4.1 DFly2.1 default: 7).
    #[arg(long)]
    draft_n: Option<usize>,

    /// Minimum softmax probability threshold for DFlash-2 draft truncation (0.0 disables; llama.cpp default: 0.10)
    #[arg(long, default_value_t = 0.10)]
    draft_p_min: f32,

    /// Disable CUDA Graph capture/replay for single-token decode (A/B benchmarking).
    #[arg(long)]
    no_cuda_graph: bool,

    /// Synthesize a deterministic prompt of exactly N tokens (ignoring --prompt) for prefill benchmarking
    #[arg(long, default_value_t = 0)]
    bench_prefill: usize,

    /// Maximum prefill micro-batch (chunk) size (default: 1024 for Muse
    /// Glimmer, 512 for Hy4.1-flash when unspecified).
    #[arg(long)]
    ubatch: Option<usize>,

    /// Parse the GGUF header, load the tokenizer, print a summary, and exit
    /// without touching the GPU. With --draft, also validate the DFlash-2
    /// drafter metadata and print its config/tensor summary.
    #[arg(long)]
    gguf_header_test: bool,

    /// Hy4.1-flash: number of leading routed MoE layers to offload to GPU
    /// (default: auto-fit remaining VRAM).
    #[arg(long)]
    gpu_moe_layers: Option<usize>,

    /// Hy4.1-flash: CPU MoE worker threads (0 = auto).
    #[arg(long, default_value_t = 0)]
    cpu_threads: usize,

    /// Hy4.1-flash: NVMe Engram host LRU row cache size in MiB.
    #[arg(long, default_value_t = 256)]
    engram_cache_mb: usize,

    /// Hy4.1-flash: path to the DFly2.1 drafter safetensors file
    /// (auto-discovers `dfly2.1.safetensors` next to `--model`).
    #[arg(long)]
    dfly: Option<PathBuf>,

    /// Hy4.1-flash: disable DFly2.1 speculative drafting.
    #[arg(long)]
    no_dfly: bool,

    /// Hy4.1-flash: enable the DualPipe microbatch-overlapped verification
    /// schedule for M=4..=8 speculative verification (default: off; single
    /// batch is faster for single-request verification).
    #[arg(long)]
    dualpipe: bool,

    /// Hy4.1-flash: disable DualPipe (compatibility flag; overrides
    /// `--dualpipe` when both are passed).
    #[arg(long)]
    no_dualpipe: bool,

    /// Hy4.1-flash: compress the large selected backbone matrices from Q8_0
    /// to Q4_K_REPACK (opt-in; default keeps Q8_0 for accuracy/DFly2.1
    /// acceptance).
    #[arg(long)]
    compress_backbone_q4k: bool,

    /// Hy4.1-flash: keep the non-expert backbone weights in raw Q8_0
    /// (compatibility flag; the default).
    #[arg(long)]
    keep_backbone_q8: bool,

    /// Hy4.1-flash: opt-in hot-aware cold-tail expert pruning cap per token
    /// (default: none = exact, all experts run).
    #[arg(long)]
    moe_cold_cap: Option<usize>,

    /// Hy4.1-flash: opt-in hot-aware weight-mass cold pruning threshold in
    /// `(0.0, 1.0)` (e.g. `0.85`). Keeps all GPU-hot experts plus highest-weight
    /// CPU cold experts until cumulative router weight reaches this fraction,
    /// with zero-DDR4-cost batch-union recovery.
    #[arg(long)]
    moe_cold_mass: Option<f32>,

    /// Hy4.1-flash: minimum DFly2.1 confidence threshold for draft tokens
    /// (used by `--dfly-policy cum`; 0.0 disables truncation in both modes).
    #[arg(long, default_value_t = 0.55)]
    dfly_conf: f32,

    /// Hy4.1-flash: DFly2.1 draft-length policy: `auto` (empirical
    /// throughput-optimal length via `select_optimal_draft_len`) or `cum`
    /// (legacy cumulative `--dfly-conf` cutoff).
    #[arg(long, default_value = "auto")]
    dfly_policy: String,

    /// Hy4.1-flash: disable zero-cost prompt-lookup n-gram speculation
    /// (default: enabled).
    #[arg(long)]
    no_prompt_lookup: bool,

    /// Hy4.1-flash: hot experts cached per MoE layer (default: auto-fit VRAM).
    #[arg(long)]
    expert_cache_slots: Option<usize>,

    /// Hy4.1-flash: skip the parallel CPU MoE page pre-warm sweep at load.
    #[arg(long)]
    no_prewarm: bool,

    /// Hy4.1-flash: path to a calibrated hot-expert profile JSON
    /// (auto-discovers `hot_experts.json` next to `--model`).
    #[arg(long)]
    hot_experts: Option<PathBuf>,

    /// Hy4.1-flash: disable auto-discovery/use of a hot-expert profile.
    #[arg(long)]
    no_hot_experts: bool,

    /// Hy4.1-flash: keep `output.weight` (`lm_head`) in native BF16 instead of
    /// quantizing to Q8_0 on load (higher quality, ~347 MiB more VRAM).
    #[arg(long)]
    lm_head_bf16: bool,

    /// Hy4.1-flash: calibrate routing frequencies over the built-in ~1536-token
    /// corpus, save the profile JSON to this path, and exit.
    #[arg(long)]
    calibrate_hot_experts: Option<PathBuf>,

    /// Hy4.1-flash: path to the SigLIP2 vision projector (`mmproj`) GGUF.
    /// Required when `--image` is passed.
    #[arg(long)]
    mmproj: Option<PathBuf>,

    /// Hy4.1-flash: maximum merged image tokens per image (default: 2116).
    #[arg(long)]
    image_max_tokens: Option<usize>,

    /// Hy4.1-flash: image file path(s) to attach to the user prompt
    /// (repeatable; requires `--mmproj`).
    #[arg(long = "image")]
    image: Vec<PathBuf>,
}

/// Insert inline image placeholders into the user prompt text. If the prompt
/// contains `<image>` markers they are replaced in order; otherwise the
/// placeholders are prepended.
fn inject_image_placeholders(prompt: &str, n_images: usize) -> String {
    if n_images == 0 {
        return prompt.to_string();
    }
    if prompt.contains("<image>") {
        let mut out = String::new();
        let mut rest = prompt;
        let mut idx = 0usize;
        while let Some(pos) = rest.find("<image>") {
            out.push_str(&rest[..pos]);
            if idx < n_images {
                out.push_str(&hy41_image_placeholder(idx));
                idx += 1;
            }
            rest = &rest[pos + "<image>".len()..];
        }
        out.push_str(rest);
        if idx < n_images {
            let mut prefix = String::new();
            for i in idx..n_images {
                prefix.push_str(&hy41_image_placeholder(i));
            }
            prefix.push_str(&out);
            return prefix;
        }
        out
    } else {
        let mut out = String::new();
        for i in 0..n_images {
            out.push_str(&hy41_image_placeholder(i));
        }
        out.push_str(prompt);
        out
    }
}

const BENCH_PREFILL_TEXT: &str = "Modern large language models rely on efficient transformer inference kernels, quantized matrix multiplication, paged attention caches, speculative decoding drafts, and careful memory bandwidth management to achieve high throughput on GPU hardware. This deterministic technical paragraph is repeated to synthesize a realistic token distribution for prefill benchmarking across long context windows.";

const MUSE_DEFAULT_UBATCH: usize = 1024;
const HY41_DEFAULT_UBATCH: usize = 512;
const CALIBRATION_TOKEN_TARGET: usize = 1536;

/// Parse `--dfly-policy <auto|cum>` into `dfly_dynamic_len`.
fn parse_dfly_policy(s: &str) -> Result<bool> {
    match s {
        "auto" => Ok(true),
        "cum" => Ok(false),
        other => bail!("invalid --dfly-policy `{other}` (expected `auto` or `cum`)"),
    }
}

fn resolve_ubatch(explicit: Option<usize>, is_hy41: bool) -> usize {
    explicit.unwrap_or(if is_hy41 {
        HY41_DEFAULT_UBATCH
    } else {
        MUSE_DEFAULT_UBATCH
    })
}

/// Diverse ~1.5K-token calibration corpus spanning English prose, technical
/// documentation, Rust/Python code, mathematics, and Japanese text.
const HOT_EXPERT_CALIBRATION_CORPUS: &str = r#"
The history of computing is a history of abstraction. Early machines exposed every register and every cycle to the programmer, yet within a few decades operating systems, compilers, and networking protocols had layered clean interfaces over the raw hardware. Each new layer made software easier to write, but also made performance harder to reason about. Modern inference engines sit at the top of that tower: a single generated token may pass through dozens of attention and mixture-of-experts layers, each shaped by quantization, cache locality, and scheduling decisions that originated far below.

Technical documentation for a paged attention cache explains that key and value vectors are stored in fixed-size pages, that sequence positions map to page slots through a small lookup table, and that prefix sharing requires reference counting so that a snapshot can be restored without copying the entire cache. For sliding-window attention, the ring buffer wraps once the position exceeds the configured window. Eviction policies, page faults, and memory fragmentation therefore interact directly with decode latency. A well-designed engine amortizes these costs with continuous batching, graph capture, and careful host-device synchronization.

Rust code for a small cache entry might look like this:

#[derive(Clone, Debug)]
struct CacheEntry {
    tokens: Vec<u32>,
    positions: Vec<usize>,
    bytes: usize,
}

impl CacheEntry {
    fn common_prefix(&self, other: &[u32]) -> usize {
        self.tokens.iter().zip(other).take_while(|(a, b)| a == b).count()
    }

    fn trim_to(&mut self, len: usize) {
        self.tokens.truncate(len);
        self.positions.truncate(len);
    }
}

Python code for the same idea can be compact and expressive:

def moving_average(values, window):
    result = []
    running = 0.0
    for i, value in enumerate(values):
        running += value
        if i >= window:
            running -= values[i - window]
        if i + 1 >= window:
            result.append(running / window)
    return result

Mathematical reasoning often starts from a simple identity. For a probability distribution p over n outcomes, the entropy H(p) = -sum_i p_i log p_i is maximized by the uniform distribution and equals log n. The softmax function sigma(z)_i = exp(z_i) / sum_j exp(z_j) is shift invariant: adding a constant c to every logit changes neither the probabilities nor the cross-entropy loss. In numerical code we subtract the maximum logit before exponentiation to avoid overflow. The chain rule, the divergence theorem, and the Cauchy-Schwarz inequality are equally familiar companions in optimization and analysis.

日本語の文章も重要です。大規模言語モデルは、文章の意味を確率的に学習し、与えられた文脈に続く最も自然な単語列を生成します。GPU のメモリ帯域は推論速度を左右する重要な要素であり、量子化された重みを効率よく読み出すカーネル設計が求められます。キャッシュのヒット率を高めるために、頻繁に利用される専門家を VRAM に配置し、それ以外の専門家を CPU と NVMe から読み込むハイブリッド構成が有効です。日本語のトークン化は英語よりも多くの断片に分割されることが多く、コンテキスト長と生成速度の両方に影響します。

A troubleshooting guide might continue with a checklist: verify that the model metadata matches the runtime, confirm that KV cache capacities cover the requested context length, inspect whether a CUDA graph was captured for the current batch size, and compare eager execution against graph replay on a deterministic prompt. When measuring throughput, always separate prefill from decode and report the number of routed expert selections alongside the hit rate. A warm cache tells only half the story; the first prompt after startup often exercises allocation and page-in paths that steady-state benchmarks never see.

Finally, consider a fragment of C or CUDA that computes a dot product across a warp. Each lane accumulates a subset of products, and a tree reduction combines the partial sums with shuffles. Memory coalescing matters: adjacent threads should read adjacent elements so that a single cache line feeds the whole warp. The same principles appear in matrix multiplication, attention, and mixture-of-experts routing. Whether written in Rust, Python, C++, or assembly, efficient software keeps data close to the compute unit that needs it and avoids unnecessary copies between devices.
"#;

fn discover_hot_experts_path(args: &Args) -> Option<PathBuf> {
    if args.no_hot_experts {
        return None;
    }
    if let Some(p) = &args.hot_experts {
        return Some(p.clone());
    }
    let dir = args
        .model
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let cand = dir.join("hot_experts.json");
    if cand.is_file() {
        return Some(cand);
    }
    None
}

fn load_hot_experts_profile(args: &Args) -> Result<Option<HotExpertProfile>> {
    let Some(path) = discover_hot_experts_path(args) else {
        return Ok(None);
    };
    match HotExpertProfile::load(&path) {
        Ok(profile) => {
            eprintln!(
                "loaded hot-expert profile: {} (total_tokens={}, moe_layers={})",
                path.display(),
                profile.total_tokens,
                profile.counts.iter().filter(|c| !c.is_empty()).count()
            );
            Ok(Some(profile))
        }
        Err(e) => {
            if args.hot_experts.is_some() {
                Err(e).with_context(|| {
                    format!("failed to load hot-expert profile {}", path.display())
                })
            } else {
                eprintln!(
                    "warning: failed to load auto-discovered hot-expert profile {}: {e:#}",
                    path.display()
                );
                Ok(None)
            }
        }
    }
}

fn build_calibration_tokens(tokenizer: &BpeTokenizer, max_ctx: usize) -> Vec<u32> {
    let target = CALIBRATION_TOKEN_TARGET.min(max_ctx.max(1));
    let mut base = tokenizer.encode(HOT_EXPERT_CALIBRATION_CORPUS, false);
    if base.is_empty() {
        base.push(tokenizer.bos_id());
    }
    let mut tokens = Vec::with_capacity(target);
    while tokens.len() < target {
        let take = (target - tokens.len()).min(base.len());
        tokens.extend_from_slice(&base[..take]);
    }
    tokens
}

/// Four short decode-burst topics (technical Q&A, Rust coding, Python/SQL,
/// Japanese prose) used to calibrate verify-step-deduplicated `step_counts`.
const HOT_EXPERT_CALIBRATION_BURSTS: [&str; 4] = [
    "Explain how a paged attention cache works in a large language model. Cover page tables, reference counting for prefix sharing, sliding window wraparound, and why eviction policy affects decode latency. Answer step by step with concrete numbers.",
    "Write a Rust function that merges two sorted slices into a new Vec while preserving stability and avoiding unnecessary allocations. Then show how to use it with iterator adapters and explain the borrow checker rules for returning slices.",
    "Write a Python function to compute a rolling average with a fixed window, then write a SQL query that groups orders by customer and returns the top five customers by total revenue with their average order value.",
    "大規模言語モデルの推論エンジンでは、重みを量子化して GPU のメモリ帯域を有効に使うことが重要です。特に Mixture-of-Experts 層では、よく使われる専門家を VRAM にキャッシュし、残りを CPU と NVMe から読み込む構成が性能を左右します。この仕組みを初心者向けに丁寧に説明してください。",
];

const CALIBRATION_BURST_TOKENS: usize = 48;

fn argmax_f32_vec(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v || (v == best_v && i < best) {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

/// Run `target` short greedy decode bursts, preferring speculative verification
/// (`draft_n = 7`, `conf_thresh = 0.0`) when a DFly2.1 drafter is attached so
/// `step_counts` reflects real decode/verify step frequencies.
fn run_calibration_decode_bursts(
    model: &mut Hy41Model,
    tokenizer: &BpeTokenizer,
    max_ctx: usize,
) -> Result<()> {
    let has_dfly = model.has_dfly21();
    for (idx, text) in HOT_EXPERT_CALIBRATION_BURSTS.iter().enumerate() {
        model
            .reset_cache()
            .with_context(|| format!("reset cache before calibration burst {idx}"))?;
        let mut prompt = tokenizer.encode(text, false);
        if prompt.is_empty() {
            continue;
        }
        let room = max_ctx.saturating_sub(CALIBRATION_BURST_TOKENS + 1);
        if room == 0 {
            continue;
        }
        if prompt.len() > room {
            prompt.truncate(room);
        }
        let logits = model
            .prefill(&prompt)
            .with_context(|| format!("calibration burst {idx} prefill failed"))?;
        let first = argmax_f32_vec(&logits);
        let mut pos = prompt.len();
        let target = CALIBRATION_BURST_TOKENS.min(max_ctx.saturating_sub(pos));
        if target == 0 {
            continue;
        }
        let mut emitted = 0usize;
        if has_dfly {
            let mut anchor = first;
            let mut anchor_emitted = false;
            while emitted < target {
                if !anchor_emitted {
                    emitted += 1;
                    if emitted >= target || pos >= max_ctx {
                        break;
                    }
                }
                let res = model
                    .decode_speculative_step(anchor, pos, 7, 0.0)
                    .with_context(|| format!("calibration burst {idx} spec step failed"))?;
                pos += 1 + res.n_accepted;
                let mut next_anchor = None;
                let mut done = false;
                for &tok in &res.tokens {
                    emitted += 1;
                    next_anchor = Some(tok);
                    if emitted >= target {
                        done = true;
                        break;
                    }
                }
                if done || pos >= max_ctx {
                    break;
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => break,
                }
            }
        } else {
            let mut anchor = first;
            emitted = 1;
            while emitted < target && pos < max_ctx {
                anchor = model
                    .decode_token_greedy(anchor, pos)
                    .with_context(|| format!("calibration burst {idx} decode failed"))?;
                pos += 1;
                emitted += 1;
            }
        }
    }
    Ok(())
}

fn run_hot_expert_calibration(
    model: &mut Hy41Model,
    tokenizer: &BpeTokenizer,
    path: &Path,
    max_ctx: usize,
) -> Result<()> {
    let tokens = build_calibration_tokens(tokenizer, max_ctx);
    eprintln!(
        "calibrating hot-expert profile over {} tokens ({} unique)...",
        tokens.len(),
        {
            let mut uniq = tokens.clone();
            uniq.sort_unstable();
            uniq.dedup();
            uniq.len()
        }
    );
    let t0 = Instant::now();
    model.reset_cache().context("reset cache before calibration")?;
    let _ = model
        .prefill(&tokens)
        .context("calibration prefill failed")?;
    run_calibration_decode_bursts(model, tokenizer, max_ctx)?;
    let profile = model.export_hot_expert_profile();
    profile
        .save(path)
        .context("saving calibrated hot-expert profile")?;
    let moe_layers = profile.counts.iter().filter(|c| !c.is_empty()).count();
    let total_routes: u64 = profile
        .counts
        .iter()
        .flat_map(|c| c.iter())
        .copied()
        .fold(0u64, u64::saturating_add);
    let step_routes: u64 = profile
        .step_counts
        .iter()
        .flat_map(|c| c.iter())
        .copied()
        .fold(0u64, u64::saturating_add);
    eprintln!(
        "saved hot-expert profile to {}: total_tokens={} moe_layers={} total_routes={} step_routes={} in {:.1}s",
        path.display(),
        profile.total_tokens,
        moe_layers,
        total_routes,
        step_routes,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn build_bench_prefill_tokens(tokenizer: &BpeTokenizer, n: usize) -> Vec<u32> {
    if n == 0 {
        return Vec::new();
    }
    let mut tokens = Vec::with_capacity(n);
    tokens.push(tokenizer.bos_id());
    if tokens.len() >= n {
        return tokens;
    }
    let body = tokenizer.encode(BENCH_PREFILL_TEXT, false);
    if body.is_empty() {
        let fallback = tokenizer.bos_id();
        while tokens.len() < n {
            tokens.push(fallback);
        }
        return tokens;
    }
    while tokens.len() < n {
        let take = (n - tokens.len()).min(body.len());
        tokens.extend_from_slice(&body[..take]);
    }
    tokens
}

fn effective_max_ctx_for(args: &Args) -> usize {
    if args.bench_prefill > 0 {
        args.max_ctx.max(
            args.bench_prefill
                .saturating_add(args.max_tokens)
                .saturating_add(16),
        )
    } else {
        args.max_ctx
    }
}

fn parse_global_kv(s: &str) -> Result<KvDtype> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "half" => Ok(KvDtype::F16),
        "q4_1" | "q41" => Ok(KvDtype::Q4_1),
        other => bail!("invalid --global-kv '{other}' (expected 'f16' or 'q4_1')"),
    }
}

fn format_metadata_value(v: &MetadataValue) -> String {
    match v {
        MetadataValue::U8(x) => x.to_string(),
        MetadataValue::I8(x) => x.to_string(),
        MetadataValue::U16(x) => x.to_string(),
        MetadataValue::I16(x) => x.to_string(),
        MetadataValue::U32(x) => x.to_string(),
        MetadataValue::I32(x) => x.to_string(),
        MetadataValue::F32(x) => x.to_string(),
        MetadataValue::Bool(x) => x.to_string(),
        MetadataValue::String(s) => format!("{s:?}"),
        MetadataValue::Array(a) => format!("[array of {} items]", a.len()),
        MetadataValue::U64(x) => x.to_string(),
        MetadataValue::I64(x) => x.to_string(),
        MetadataValue::F64(x) => x.to_string(),
    }
}

fn run_header_test(args: &Args, global_kv: KvDtype) -> Result<()> {
    let gguf = GgufFile::open(&args.model)?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let cfg = gguf.model_config(args.max_ctx, global_kv)?;

    println!("GGUF header test (no GPU access)");
    println!("file: {}", args.model.display());
    println!("gguf_version: {}", gguf.version());
    println!("alignment: {}", gguf.alignment());
    println!("tensor_count: {}", gguf.tensor_count());
    println!("metadata_count: {}", gguf.metadata().len());

    println!("--- configuration ---");
    println!("n_layer: {}", cfg.n_layer);
    println!("n_embd: {}", cfg.n_embd);
    println!("n_ff: {}", cfg.n_ff);
    println!("n_head: {}", cfg.n_head);
    println!("n_head_kv: {}", cfg.n_head_kv);
    println!("head_dim: {}", cfg.head_dim);
    println!("n_vocab: {}", cfg.n_vocab);
    println!("rms_norm_eps: {}", cfg.rms_norm_eps);
    println!("post_norm_eps: {}", cfg.post_norm_eps);
    println!("rope_theta: {}", cfg.rope_theta);
    println!("swa_window: {}", cfg.swa_window);
    let n_swa = cfg.swa_pattern.iter().filter(|&&b| b).count();
    println!("swa_layers: {n_swa}");
    println!("global_layers: {}", cfg.swa_pattern.len().saturating_sub(n_swa));
    println!("logit_scale: {}", cfg.logit_scale);
    println!("final_logit_softcapping: {}", cfg.final_logit_softcapping);
    println!("bos_token_id: {}", cfg.bos_token_id);
    println!("eos_token_id: {}", cfg.eos_token_id);
    println!("eot_token_id: {}", cfg.eot_token_id);
    println!("pad_token_id: {}", cfg.pad_token_id);
    println!("max_ctx: {}", cfg.max_ctx);
    println!("global_kv_dtype: {:?}", cfg.global_kv_dtype);

    println!("--- tokenizer ---");
    println!("vocab_size: {}", tokenizer.vocab_size());
    println!("bos_id: {}", tokenizer.bos_id());
    println!("eos_id: {}", tokenizer.eos_id());
    println!("eot_id: {}", tokenizer.eot_id());
    println!("pad_id: {}", tokenizer.pad_id());

    println!("--- tensor summary ---");
    let mut by_dtype: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_bytes = 0usize;
    for info in gguf.tensors() {
        let key = format!("{:?}", info.dtype);
        let entry = by_dtype.entry(key).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += info.byte_size;
        total_bytes += info.byte_size;
    }
    for (dtype, (count, bytes)) in &by_dtype {
        println!("dtype {dtype}: {count} tensors, {bytes} bytes");
    }
    println!("total_tensor_bytes: {total_bytes}");

    // Show a few representative tensors (first 8 and the output layers).
    let mut shown = 0usize;
    for info in gguf.tensors() {
        if shown < 8 {
            let dims: Vec<String> = info.dims.iter().map(|d| d.to_string()).collect();
            println!(
                "tensor {} dims=[{}] dtype={:?} bytes={}",
                info.name,
                dims.join(", "),
                info.dtype,
                info.byte_size
            );
            shown += 1;
        }
    }
    for name in ["token_embd.weight", "output_norm.weight", "output.weight"] {
        if let Some(info) = gguf.tensor_info(name) {
            let dims: Vec<String> = info.dims.iter().map(|d| d.to_string()).collect();
            println!(
                "tensor {} dims=[{}] dtype={:?} bytes={}",
                info.name,
                dims.join(", "),
                info.dtype,
                info.byte_size
            );
        }
    }

    // Basic metadata dump (scalar values only).
    println!("--- metadata keys ---");
    let mut keys: Vec<&String> = gguf.metadata().keys().collect();
    keys.sort();
    for key in keys {
        let v = &gguf.metadata()[key];
        println!("{key} = {}", format_metadata_value(v));
    }

    // Tokenizer smoke check (pure CPU).
    let ids = tokenizer.encode("Hello", false);
    let decoded = tokenizer.decode(&ids);
    println!("tokenizer_smoke: 'Hello' -> {ids:?} -> {decoded:?}");

    if let Some(draft_path) = &args.draft {
        print_draft_header(draft_path)?;
    }
    Ok(())
}

fn print_draft_header(path: &Path) -> Result<()> {
    let gguf = GgufFile::open(path)
        .with_context(|| format!("failed to open drafter GGUF {}", path.display()))?;
    let cfg = DFlash2Config::from_gguf(&gguf)
        .with_context(|| format!("invalid DFlash-2 drafter metadata in {}", path.display()))?;

    println!("--- DFlash-2 drafter ---");
    println!("draft_file: {}", path.display());
    println!("draft_gguf_version: {}", gguf.version());
    println!("draft_alignment: {}", gguf.alignment());
    println!("draft_tensor_count: {}", gguf.tensor_count());
    println!("draft_metadata_count: {}", gguf.metadata().len());
    println!("draft_n_layer: {}", cfg.n_layer);
    println!("draft_n_embd: {}", cfg.n_embd);
    println!("draft_n_ff: {}", cfg.n_ff);
    println!("draft_n_head: {}", cfg.n_head);
    println!("draft_n_head_kv: {}", cfg.n_head_kv);
    println!("draft_head_dim: {}", cfg.head_dim);
    println!("draft_n_vocab: {}", cfg.n_vocab);
    println!("draft_rms_norm_eps: {}", cfg.rms_norm_eps);
    println!("draft_rope_theta: {}", cfg.rope_theta);
    println!("draft_swa_window: {}", cfg.swa_window);
    println!("draft_block_size: {}", cfg.block_size);
    println!("draft_conv_kernel_size: {}", cfg.conv_kernel_size);
    println!("draft_conv_group_size: {}", cfg.conv_group_size);
    println!("draft_selector_rank: {}", cfg.selector_rank);
    println!("draft_selector_top_k: {}", cfg.selector_top_k);
    println!("draft_target_layers: {:?}", cfg.target_layers);
    println!("draft_mask_token_id: {}", cfg.mask_token_id);
    println!("draft_logit_scale: {}", cfg.logit_scale);
    println!("draft_final_logit_softcapping: {}", cfg.final_logit_softcapping);
    println!("draft_selector_softcap_post: {}", cfg.selector_softcap_post);
    println!("draft_causal: {}", cfg.causal);
    println!("draft_fc_in_dim: {}", cfg.fc_in_dim());
    println!("draft_conv_proj_dim: {}", cfg.conv_proj_dim());
    println!("draft_max_draft_tokens: {}", cfg.max_draft_tokens());

    println!("--- DFlash-2 drafter tensor summary ---");
    let mut by_dtype: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_bytes = 0usize;
    for info in gguf.tensors() {
        let key = format!("{:?}", info.dtype);
        let entry = by_dtype.entry(key).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += info.byte_size;
        total_bytes += info.byte_size;
    }
    for (dtype, (count, bytes)) in &by_dtype {
        println!("draft_dtype {dtype}: {count} tensors, {bytes} bytes");
    }
    println!("draft_total_tensor_bytes: {total_bytes}");

    for name in [
        "fc.weight",
        "enc.output_norm.weight",
        "selector_hidden.weight",
        "selector_predecessor.weight",
        "selector_successor.weight",
        "output_norm.weight",
        "blk.0.attn_conv_base",
        "blk.0.attn_conv_proj.weight",
    ] {
        if let Some(info) = gguf.tensor_info(name) {
            let dims: Vec<String> = info.dims.iter().map(|d| d.to_string()).collect();
            println!(
                "draft_tensor {} dims=[{}] dtype={:?} bytes={}",
                info.name,
                dims.join(", "),
                info.dtype,
                info.byte_size
            );
        }
    }
    Ok(())
}

fn run_generate(args: &Args, global_kv: KvDtype) -> Result<()> {
    let draft_n = args.draft_n.unwrap_or(7);
    let gguf = GgufFile::open(&args.model)?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let effective_max_ctx = effective_max_ctx_for(args);
    if effective_max_ctx == 0 {
        bail!("--max-ctx must be positive");
    }
    if effective_max_ctx != args.max_ctx {
        eprintln!(
            "auto-adjusted max_ctx: {} -> {} for --bench-prefill {} + max_tokens {} + 16",
            args.max_ctx, effective_max_ctx, args.bench_prefill, args.max_tokens
        );
    }
    let cfg = gguf.model_config(effective_max_ctx, global_kv)?;
    let muse_ubatch = resolve_ubatch(args.ubatch, false);
    let load_ubatch = muse_ubatch.clamp(1, MAX_UBATCH).min(effective_max_ctx);

    eprintln!(
        "loading model: {} layers, embd={}, vocab={}, max_ctx={}, global_kv={:?}, ubatch={}",
        cfg.n_layer, cfg.n_embd, cfg.n_vocab, cfg.max_ctx, cfg.global_kv_dtype, load_ubatch
    );
    let mut model =
        MuseGlimmerModel::load_with_ubatch(&gguf, effective_max_ctx, global_kv, muse_ubatch)
            .context("failed to load Muse Glimmer model")?;
    model.reset_cache().context("failed to reset KV cache")?;
    if args.no_cuda_graph {
        model.set_use_cuda_graph(false);
        eprintln!("CUDA Graph decode disabled (--no-cuda-graph)");
    }
    model.set_draft_p_min(args.draft_p_min);
    if let Some(draft_path) = &args.draft {
        let draft_gguf = GgufFile::open(draft_path)
            .with_context(|| format!("failed to open drafter GGUF {}", draft_path.display()))?;
        model
            .load_dflash2(&draft_gguf)
            .with_context(|| format!("failed to load DFlash-2 drafter {}", draft_path.display()))?;
        eprintln!(
            "loaded DFlash-2 drafter: {} (draft_n={}, draft_p_min={})",
            draft_path.display(),
            draft_n,
            args.draft_p_min
        );
    }
    let has_dflash2 = model.has_dflash2();
    if has_dflash2 && args.temperature > 0.0 {
        eprintln!("note: DFlash-2 speculative decoding is only used for greedy decoding (--temperature 0)");
    }

    // Encode/synthesize prompt, leaving room for at least one generated token.
    let mut vision_ms = 0.0f64;
    let mut img_tokens = 0usize;
    let mut image_spans: Vec<(usize, usize, Vec<u16>)> = Vec::new();
    let mut prompt_tokens = if args.bench_prefill > 0 {
        eprintln!(
            "--bench-prefill: synthesizing deterministic {}-token prompt",
            args.bench_prefill
        );
        build_bench_prefill_tokens(&tokenizer, args.bench_prefill)
    } else if !args.image.is_empty() {
        let mmproj_path = args
            .mmproj
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--image requires --mmproj <PATH>"))?;
        let mut vision = MuseVisionEncoder::load(mmproj_path, args.image_max_tokens)
            .with_context(|| {
                format!(
                    "failed to load Muse Glimmer vision projector {}",
                    mmproj_path.display()
                )
            })?;
        let raw_images: Vec<Vec<u8>> = args
            .image
            .iter()
            .map(|p| {
                std::fs::read(p)
                    .with_context(|| format!("failed to read image file '{}'", p.display()))
            })
            .collect::<Result<Vec<_>>>()?;
        let user_text = inject_image_placeholders(&args.prompt, raw_images.len());
        let bos = tokenizer
            .token_str(tokenizer.bos_id())
            .filter(|s| !s.is_empty())
            .unwrap_or("<|begin_of_text|>");
        let rendered = render_muse_glimmer_prompt(
            bos,
            &[ChatMessageInput {
                role: "user".to_string(),
                content: Some(user_text),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }],
            &[],
            &PromptOptions::default(),
        );
        let t_vis = Instant::now();
        let mm = build_muse_multimodal_prompt(&tokenizer, &mut vision, &rendered, &raw_images)
            .context("Muse Glimmer multimodal prompt build failed")?;
        vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;
        img_tokens = mm.image_spans.iter().map(|(_, n, _)| *n).sum();
        eprintln!(
            "encoded {} image(s) -> {} vision tokens in {:.2} ms (mmproj VRAM {:.1} MiB)",
            raw_images.len(),
            img_tokens,
            vision_ms,
            vision.vram_bytes() as f64 / (1024.0 * 1024.0)
        );
        image_spans = mm.image_spans;
        mm.tokens
    } else {
        tokenizer.encode(&args.prompt, true)
    };
    if prompt_tokens.is_empty() {
        prompt_tokens.push(tokenizer.bos_id());
    }
    let available_ctx = effective_max_ctx.saturating_sub(1);
    if prompt_tokens.len() > available_ctx {
        if !image_spans.is_empty() {
            bail!(
                "multimodal prompt ({} tokens) exceeds max_ctx {}",
                prompt_tokens.len(),
                effective_max_ctx
            );
        }
        eprintln!(
            "warning: prompt has {} tokens, truncating to {} to fit max_ctx {}",
            prompt_tokens.len(),
            available_ctx,
            effective_max_ctx
        );
        prompt_tokens.truncate(available_ctx);
    }
    if prompt_tokens.is_empty() {
        bail!("prompt is empty after truncation; increase --max-ctx");
    }

    let max_new = args
        .max_tokens
        .min(effective_max_ctx.saturating_sub(prompt_tokens.len()));
    if max_new == 0 {
        bail!(
            "no room to generate tokens (max_ctx={})",
            effective_max_ctx
        );
    }

    // Prefill.
    let t_prefill = Instant::now();
    let mut logits = if image_spans.is_empty() {
        model.prefill(&prompt_tokens).context("prefill failed")?
    } else {
        let _ = (vision_ms, img_tokens);
        model
            .prefill_multimodal(&prompt_tokens, &image_spans)
            .context("multimodal prefill failed")?
    };
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let prefill_tps = if prefill_secs > 0.0 {
        prompt_tokens.len() as f64 / prefill_secs
    } else {
        0.0
    };

    let params = SamplingParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        seed: args.seed,
    };

    let mut generated: Vec<u32> = Vec::with_capacity(max_new);
    let mut pos = prompt_tokens.len();
    let mut decode_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut spec_steps = 0usize;
    let mut used_drafter = false;
    let t_decode = Instant::now();

    if args.temperature <= 0.0 {
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: args.seed,
        };
        let mut greedy_sampler = Sampler::new(greedy_params);
        let first = greedy_sampler.sample(&logits);
        if has_dflash2 && draft_n > 0 {
            used_drafter = true;
            let mut anchor = first;
            let mut anchor_emitted = false;
            while generated.len() < max_new {
                if anchor == tokenizer.eos_id() || anchor == tokenizer.eot_id() {
                    break;
                }
                if !anchor_emitted {
                    generated.push(anchor);
                    if generated.len() >= max_new || pos >= effective_max_ctx {
                        break;
                    }
                }
                let res = model
                    .decode_speculative_step(anchor, pos, draft_n)
                    .with_context(|| format!("speculative decode failed at position {pos}"))?;
                spec_steps += 1;
                total_drafted += res.n_drafted;
                total_accepted += res.n_accepted;

                // `SpecStepResult::tokens` contains the newly emitted tokens
                // (accepted drafts + bonus/corrected token), excluding anchor.
                let extras = &res.tokens[..];
                pos += 1 + res.n_accepted;

                let mut stopped = false;
                let mut next_anchor = None;
                for &tok in extras {
                    if tok == tokenizer.eos_id() || tok == tokenizer.eot_id() {
                        stopped = true;
                        break;
                    }
                    generated.push(tok);
                    decode_steps += 1;
                    next_anchor = Some(tok);
                    if generated.len() >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => break,
                }
                if pos >= effective_max_ctx {
                    break;
                }
            }
        } else {
            let mut next = first;
            while generated.len() < max_new {
                if next == tokenizer.eos_id() || next == tokenizer.eot_id() {
                    break;
                }
                generated.push(next);
                if generated.len() >= max_new || pos >= effective_max_ctx {
                    break;
                }
                next = model
                    .decode_token_greedy(next, pos)
                    .with_context(|| format!("decode failed at position {pos}"))?;
                pos += 1;
                decode_steps += 1;
            }
        }
    } else {
        let mut sampler = Sampler::new(params);
        while generated.len() < max_new {
            let next = sampler.sample(&logits);
            if next == tokenizer.eos_id() || next == tokenizer.eot_id() {
                break;
            }
            generated.push(next);
            if generated.len() >= max_new || pos >= effective_max_ctx {
                break;
            }
            logits = model
                .decode_token(next, pos)
                .with_context(|| format!("decode failed at position {pos}"))?;
            pos += 1;
            decode_steps += 1;
        }
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decode_tps = if decode_steps > 0 && decode_secs > 0.0 {
        decode_steps as f64 / decode_secs
    } else {
        0.0
    };

    let text = tokenizer.decode(&generated);
    print!("{text}");
    let _ = std::io::stdout().flush();
    println!();

    println!("prompt_tokens: {}", prompt_tokens.len());
    println!("generated_tokens: {}", generated.len());
    println!("prefill tok/s: {prefill_tps:.2}");
    println!("prefill_ms: {:.2}", prefill_secs * 1000.0);
    println!("decode tok/s: {decode_tps:.2}");
    if args.bench_prefill > 0 {
        println!("bench_prefill: {}", args.bench_prefill);
    }
    if used_drafter {
        let acceptance = if total_drafted > 0 {
            total_accepted as f64 / total_drafted as f64 * 100.0
        } else {
            0.0
        };
        let mean_len = if spec_steps > 0 {
            1.0 + total_accepted as f64 / spec_steps as f64
        } else {
            1.0
        };
        println!(
            "draft acceptance: {:.1}% ({}/{}), mean len: {:.2}",
            acceptance, total_accepted, total_drafted, mean_len
        );
    }
    Ok(())
}

fn detect_hy41(path: &Path) -> bool {
    GgufSet::open(path)
        .map(|g| g.architecture() == Some("hy_v4_flash"))
        .unwrap_or(false)
}

fn run_hy41_header_test(args: &Args) -> Result<()> {
    let gguf = GgufSet::open(&args.model)?;
    let tokenizer = BpeTokenizer::from_gguf(gguf.primary())?;
    let cfg = gguf.hy41_config(args.max_ctx)?;

    println!("Hy4.1-flash GGUF header test (no GPU access)");
    println!("file: {}", args.model.display());
    println!("architecture: {}", gguf.architecture().unwrap_or("unknown"));
    println!("shards: {}", gguf.shard_paths().len());
    for (i, p) in gguf.shard_paths().iter().enumerate() {
        println!("shard[{i}]: {}", p.display());
    }
    println!("gguf_version: {}", gguf.primary().version());
    println!("alignment: {}", gguf.primary().alignment());
    println!("tensor_count: {}", gguf.primary().tensor_count());
    println!("metadata_count: {}", gguf.primary().metadata().len());

    println!("--- configuration ---");
    println!("n_layer: {}", cfg.n_layer);
    println!("n_layer_dense_lead: {}", cfg.n_layer_dense_lead);
    println!("n_embd: {}", cfg.n_embd);
    println!("n_ff_dense: {}", cfg.n_ff_dense);
    println!("n_vocab: {}", cfg.n_vocab);
    println!("rms_norm_eps: {}", cfg.rms_norm_eps);
    println!("hc_mult: {}", cfg.hc_mult);
    println!("hc_eps: {}", cfg.hc_eps);
    println!("hc_magnitude: {}", cfg.hc_magnitude);
    println!("n_head: {:?}", cfg.n_head);
    println!("q_lora_rank: {}", cfg.q_lora_rank);
    println!("kv_lora_rank: {}", cfg.kv_lora_rank);
    println!("qk_nope_head_dim: {}", cfg.qk_nope_head_dim);
    println!("qk_rope_head_dim: {}", cfg.qk_rope_head_dim);
    println!("v_head_dim: {}", cfg.v_head_dim);
    println!("rope_theta_dsa: {}", cfg.rope_theta_dsa);
    println!("rope_theta_swa: {}", cfg.rope_theta_swa);
    println!("swa_window: {}", cfg.swa_window);
    let n_swa = cfg.swa_pattern.iter().filter(|&&b| b).count();
    let n_dsa = cfg.indexer_layers.iter().filter(|&&b| b).count();
    println!("swa_layers: {n_swa}");
    println!("dsa_layers: {n_dsa}");
    println!("indexer_head_count: {}", cfg.indexer_n_head);
    println!("indexer_head_dim: {}", cfg.indexer_head_dim);
    println!("indexer_top_k: {}", cfg.indexer_top_k);
    println!("indexer_kpool: {}", cfg.indexer_kpool);
    println!("n_expert: {}", cfg.n_expert);
    println!("n_expert_used: {}", cfg.n_expert_used);
    println!("n_expert_latent: {}", cfg.n_expert_latent);
    println!("n_ff_exp: {}", cfg.n_ff_exp);
    println!("expert_weights_norm: {}", cfg.expert_weights_norm);
    println!("expert_weights_scale: {}", cfg.expert_weights_scale);
    println!("engram_layers: {:?}", cfg.engram_layers);
    println!("engram_ngram_size: {}", cfg.engram_ngram_size);
    println!("engram_heads_per_ngram: {}", cfg.engram_heads_per_ngram);
    println!("engram_head_dim: {}", cfg.engram_head_dim);
    println!("engram_n_cols: {}", cfg.engram_n_cols());
    println!("max_ctx: {}", cfg.max_ctx);

    println!("--- tokenizer ---");
    println!("vocab_size: {}", tokenizer.vocab_size());
    println!("bos_id: {}", tokenizer.bos_id());
    println!("eos_id: {}", tokenizer.eos_id());
    println!("pad_id: {}", tokenizer.pad_id());

    if let Some(info) = gguf.tensor_info("per_layer_token_embd.weight") {
        println!(
            "engram_table: dtype={:?} bytes={}",
            info.dtype, info.byte_size
        );
    }
    let ids = tokenizer.encode("Hello", false);
    let decoded = tokenizer.decode(&ids);
    println!("tokenizer_smoke: 'Hello' -> {ids:?} -> {decoded:?}");
    Ok(())
}

fn discover_dfly_path(args: &Args) -> Option<PathBuf> {
    if args.no_dfly {
        return None;
    }
    if let Some(p) = &args.dfly {
        return Some(p.clone());
    }
    let dir = args
        .model
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    for name in ["dfly2.1.safetensors", "model-00132-of-00132.safetensors"] {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn run_hy41_generate(args: &Args) -> Result<()> {
    if !args.image.is_empty() && args.mmproj.is_none() {
        bail!("--image requires --mmproj <PATH> (Hy4.1-flash SigLIP2 vision projector GGUF)");
    }
    let gguf = Arc::new(GgufSet::open(&args.model)?);
    let tokenizer = BpeTokenizer::from_gguf(gguf.primary())?;
    let effective_max_ctx = effective_max_ctx_for(args);
    if effective_max_ctx == 0 {
        bail!("--max-ctx must be positive");
    }
    if effective_max_ctx != args.max_ctx {
        eprintln!(
            "auto-adjusted max_ctx: {} -> {} for --bench-prefill {} + max_tokens {} + 16",
            args.max_ctx, effective_max_ctx, args.bench_prefill, args.max_tokens
        );
    }
    let cfg = gguf.hy41_config(effective_max_ctx)?;
    let load_ubatch = resolve_ubatch(args.ubatch, true)
        .clamp(1, MAX_UBATCH)
        .min(effective_max_ctx);
    let calibrating = args.calibrate_hot_experts.is_some();
    let dfly_dynamic_len = parse_dfly_policy(&args.dfly_policy)?;
    let dfly_path = if args.no_dfly {
        None
    } else {
        discover_dfly_path(args)
    };
    let hot_profile = if calibrating {
        None
    } else {
        load_hot_experts_profile(args)?
    };
    let opts = Hy41LoadOptions {
        max_ctx: effective_max_ctx,
        ubatch_max: load_ubatch,
        gpu_moe_layers: args.gpu_moe_layers,
        expert_cache_slots: args.expert_cache_slots,
        cpu_threads: args.cpu_threads,
        engram_cache_mb: args.engram_cache_mb,
        reserve_dfly_vram: dfly_path.is_some(),
        no_prewarm: args.no_prewarm,
        use_cuda_graph: !args.no_cuda_graph,
        hot_experts: hot_profile,
        keep_lm_head_bf16: args.lm_head_bf16,
        use_dualpipe: args.dualpipe && !args.no_dualpipe,
        keep_backbone_q8: args.keep_backbone_q8 || !args.compress_backbone_q4k,
        moe_cold_cap: args.moe_cold_cap,
        moe_cold_mass: args.moe_cold_mass,
        use_prompt_lookup: !args.no_prompt_lookup,
        dfly_dynamic_len,
        extra_vram_reserve_bytes: if args.mmproj.is_some() {
            VISION_VRAM_RESERVE_BYTES
        } else {
            0
        },
    };
    eprintln!(
        "loading Hy4.1-flash: {} layers, embd={}, vocab={}, max_ctx={}, ubatch={}",
        cfg.n_layer, cfg.n_embd, cfg.n_vocab, cfg.max_ctx, load_ubatch
    );
    let mut model = Hy41Model::load(gguf, opts).context("failed to load Hy4.1-flash model")?;
    model.reset_cache().context("failed to reset cache")?;
    {
        let tel = model.hot_cache_telemetry();
        eprintln!(
            "hot_slots: min={} mean={:.1} max={} total={} ({:.1} MiB)",
            tel.slots_min, tel.slots_mean, tel.slots_max, tel.slots_total, tel.cache_mib
        );
    }
    if args.no_cuda_graph {
        eprintln!("CUDA Graph decode disabled (--no-cuda-graph)");
    }
    if let Some(path) = &dfly_path {
        match model.load_dfly21(path) {
            Ok(()) => eprintln!(
                "loaded DFly2.1 drafter: {} (draft_n={}, dfly_conf={}, policy={})",
                path.display(),
                args.draft_n.unwrap_or(7),
                args.dfly_conf,
                args.dfly_policy
            ),
            Err(e) => {
                if args.dfly.is_some() {
                    return Err(e).with_context(|| {
                        format!("failed to load DFly2.1 drafter {}", path.display())
                    });
                }
                eprintln!(
                    "warning: failed to load auto-discovered DFly2.1 drafter {}: {e:#}",
                    path.display()
                );
            }
        }
    }
    if let Some(cal_path) = &args.calibrate_hot_experts {
        run_hot_expert_calibration(&mut model, &tokenizer, cal_path, effective_max_ctx)?;
        return Ok(());
    }
    let dfly_draft_n = args.draft_n.unwrap_or(7);
    let use_dfly = model.has_dfly21() && dfly_draft_n > 0;
    if use_dfly && args.temperature > 0.0 {
        eprintln!("DFly2.1 speculative decoding available: greedy + sampled (temperature > 0)");
    }

    let mut vision = if let Some(mmproj) = args.mmproj.as_ref() {
        let enc = Hy41VisionEncoder::load(mmproj, args.image_max_tokens)
            .with_context(|| format!("failed to load vision projector {}", mmproj.display()))?;
        eprintln!(
            "loaded Hy4.1 vision encoder: {} (vram={:.1} MiB, max_tokens={})",
            mmproj.display(),
            enc.vram_bytes() as f64 / (1024.0 * 1024.0),
            enc.max_tokens()
        );
        Some(enc)
    } else {
        None
    };

    let mut mm_prompt: Option<MultimodalPrompt> = None;
    let mut vision_ms = 0.0f64;
    let mut img_tokens = 0usize;
    let mut prompt_tokens = if args.bench_prefill > 0 {
        eprintln!(
            "--bench-prefill: synthesizing deterministic {}-token prompt",
            args.bench_prefill
        );
        build_bench_prefill_tokens(&tokenizer, args.bench_prefill)
    } else {
        let user_text = inject_image_placeholders(&args.prompt, args.image.len());
        let msgs = vec![baku2::chat_template::ChatMessageInput {
            role: "user".to_string(),
            content: Some(user_text),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }];
        let prompt_opts = Hy41PromptOptions {
            add_generation_prompt: true,
            reasoning_effort: "high".to_string(),
            preserved_thinking: None,
        };
        let prompt = render_hy41_prompt(&msgs, &[], &prompt_opts);
        if let Some(vis) = vision.as_mut() {
            let mut raw_images = Vec::with_capacity(args.image.len());
            for path in &args.image {
                let bytes = std::fs::read(path)
                    .with_context(|| format!("reading image {}", path.display()))?;
                raw_images.push(bytes);
            }
            let t_vis = Instant::now();
            let mm = build_hy41_multimodal_prompt(&tokenizer, vis, &prompt, &raw_images)
                .context("building multimodal prompt")?;
            vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;
            img_tokens = mm.image_spans.iter().map(|s| s.1).sum();
            eprintln!(
                "vision: encoded {} image(s) in {:.1} ms ({} image tokens)",
                raw_images.len(),
                vision_ms,
                img_tokens
            );
            let toks = mm.tokens.clone();
            mm_prompt = Some(mm);
            toks
        } else {
            tokenizer.encode(&prompt, false)
        }
    };
    if mm_prompt.is_none() {
        if prompt_tokens.is_empty() {
            prompt_tokens.push(tokenizer.bos_id());
        }
        let available_ctx = effective_max_ctx.saturating_sub(1);
        if prompt_tokens.len() > available_ctx {
            eprintln!(
                "warning: prompt has {} tokens, truncating to {} to fit max_ctx {}",
                prompt_tokens.len(),
                available_ctx,
                effective_max_ctx
            );
            prompt_tokens.truncate(available_ctx);
        }
        if prompt_tokens.is_empty() {
            bail!("prompt is empty after truncation; increase --max-ctx");
        }
    } else if prompt_tokens.len() >= effective_max_ctx {
        bail!(
            "multimodal prompt has {} tokens, exceeding max_ctx {} (increase --max-ctx)",
            prompt_tokens.len(),
            effective_max_ctx
        );
    }
    let max_new = args
        .max_tokens
        .min(effective_max_ctx.saturating_sub(prompt_tokens.len()));
    if max_new == 0 {
        bail!("no room to generate tokens (max_ctx={})", effective_max_ctx);
    }

    let t_prefill = Instant::now();
    let mut logits = if let Some(mm) = mm_prompt.as_ref() {
        model
            .prefill_multimodal(mm)
            .context("multimodal prefill failed")?
    } else {
        model.prefill(&prompt_tokens).context("prefill failed")?
    };
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let prefill_tps = if prefill_secs > 0.0 {
        prompt_tokens.len() as f64 / prefill_secs
    } else {
        0.0
    };

    let params = SamplingParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        seed: args.seed,
    };
    let eos = tokenizer.eos_id();
    let mut generated: Vec<u32> = Vec::with_capacity(max_new);
    let mut pos = prompt_tokens.len();
    let mut decode_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut spec_steps = 0usize;
    let mut used_drafter = false;
    let t_decode = Instant::now();

    if args.temperature <= 0.0 {
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: args.seed,
        };
        let mut greedy_sampler = Sampler::new(greedy_params);
        let first = greedy_sampler.sample(&logits);
        if use_dfly {
            used_drafter = true;
            let mut anchor = first;
            let mut anchor_emitted = false;
            while generated.len() < max_new {
                if anchor == eos {
                    break;
                }
                if !anchor_emitted {
                    generated.push(anchor);
                    if generated.len() >= max_new || pos >= effective_max_ctx {
                        break;
                    }
                }
                let res = model
                    .decode_speculative_step_sampled(
                        anchor,
                        pos,
                        dfly_draft_n,
                        args.dfly_conf,
                        &mut greedy_sampler,
                    )
                    .with_context(|| format!("speculative decode failed at position {pos}"))?;
                spec_steps += 1;
                total_drafted += res.n_drafted;
                total_accepted += res.n_accepted;
                let extras = &res.tokens[..];
                pos += 1 + res.n_accepted;
                let mut stopped = false;
                let mut next_anchor = None;
                for &tok in extras {
                    if tok == eos {
                        stopped = true;
                        break;
                    }
                    generated.push(tok);
                    decode_steps += 1;
                    next_anchor = Some(tok);
                    if generated.len() >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => break,
                }
                if pos >= effective_max_ctx {
                    break;
                }
            }
        } else {
            let mut next = first;
            while generated.len() < max_new {
                if next == eos {
                    break;
                }
                generated.push(next);
                if generated.len() >= max_new || pos >= effective_max_ctx {
                    break;
                }
                next = model
                    .decode_token_greedy(next, pos)
                    .with_context(|| format!("decode failed at position {pos}"))?;
                pos += 1;
                decode_steps += 1;
            }
        }
    } else {
        let mut sampler = Sampler::new(params);
        if use_dfly {
            used_drafter = true;
            let mut anchor = sampler.sample(&logits);
            let mut anchor_emitted = false;
            while generated.len() < max_new {
                if anchor == eos {
                    break;
                }
                if !anchor_emitted {
                    generated.push(anchor);
                    if generated.len() >= max_new || pos >= effective_max_ctx {
                        break;
                    }
                }
                let res = model
                    .decode_speculative_step_sampled(
                        anchor,
                        pos,
                        dfly_draft_n,
                        args.dfly_conf,
                        &mut sampler,
                    )
                    .with_context(|| format!("speculative decode failed at position {pos}"))?;
                spec_steps += 1;
                total_drafted += res.n_drafted;
                total_accepted += res.n_accepted;
                let extras = &res.tokens[..];
                pos += 1 + res.n_accepted;
                let mut stopped = false;
                let mut next_anchor = None;
                for &tok in extras {
                    if tok == eos {
                        stopped = true;
                        break;
                    }
                    generated.push(tok);
                    decode_steps += 1;
                    next_anchor = Some(tok);
                    if generated.len() >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => break,
                }
                if pos >= effective_max_ctx {
                    break;
                }
            }
        } else {
            while generated.len() < max_new {
                let next = sampler.sample(&logits);
                if next == eos {
                    break;
                }
                generated.push(next);
                if generated.len() >= max_new || pos >= effective_max_ctx {
                    break;
                }
                logits = model
                    .decode_token(next, pos)
                    .with_context(|| format!("decode failed at position {pos}"))?;
                pos += 1;
                decode_steps += 1;
            }
        }
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decode_tps = if decode_steps > 0 && decode_secs > 0.0 {
        decode_steps as f64 / decode_secs
    } else {
        0.0
    };

    let text = tokenizer.decode(&generated);
    print!("{text}");
    let _ = std::io::stdout().flush();
    println!();

    let (hits, misses) = model.engram_cache_stats();
    let total = hits + misses;
    let hit_pct = if total > 0 {
        hits as f64 / total as f64 * 100.0
    } else {
        0.0
    };
    let (hot_hits, hot_total) = model.hot_cache_stats();
    let hot_pct = if hot_total > 0 {
        hot_hits as f64 / hot_total as f64 * 100.0
    } else {
        0.0
    };
    println!("prompt_tokens: {}", prompt_tokens.len());
    if !args.image.is_empty() {
        println!("vision_ms: {vision_ms:.2}");
        println!("img_tokens: {img_tokens}");
    }
    println!("generated_tokens: {}", generated.len());
    println!("prefill tok/s: {prefill_tps:.2}");
    println!("prefill_ms: {:.2}", prefill_secs * 1000.0);
    println!("decode tok/s: {decode_tps:.2}");
    {
        let tel = model.hot_cache_telemetry();
        let n_moe_layers = cfg
            .n_layer
            .saturating_sub(cfg.n_layer_dense_lead)
            .max(1) as f64;
        let prefill_hit = if tel.prefill_total_routes > 0 {
            tel.prefill_hot_hits as f64 / tel.prefill_total_routes as f64 * 100.0
        } else {
            0.0
        };
        let verify_hit = if tel.verify_total_routes > 0 {
            tel.verify_hot_hits as f64 / tel.verify_total_routes as f64 * 100.0
        } else {
            0.0
        };
        let unique_cold_per_layer = if tel.verify_steps > 0 {
            tel.verify_unique_cold_experts_total as f64 / tel.verify_steps as f64 / n_moe_layers
        } else {
            0.0
        };
        let cold_gb_per_tok = if tel.verify_committed_tokens > 0 {
            tel.verify_cold_bytes_total as f64 / tel.verify_committed_tokens as f64 / 1e9
        } else {
            0.0
        };
        let eff_ddr4_gbs = if tel.verify_cpu_moe_ms_total > 0.0 {
            tel.verify_cold_bytes_total as f64 / (tel.verify_cpu_moe_ms_total / 1000.0) / 1e9
        } else {
            0.0
        };
        println!(
            "HotCache: prefill_hit={prefill_hit:.1}% verify_hit={verify_hit:.1}% | unique_cold={unique_cold_per_layer:.1}/layer | cold_GB/tok={cold_gb_per_tok:.2} | eff_DDR4={eff_ddr4_gbs:.1} GB/s | promos={}",
            tel.promotions_applied
        );
        let dfly_mean_draft = if tel.dfly_steps > 0 {
            tel.dfly_total_drafted as f64 / tel.dfly_steps as f64
        } else {
            0.0
        };
        let dfly_acc = if tel.dfly_total_drafted > 0 {
            tel.dfly_total_accepted as f64 / tel.dfly_total_drafted as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "Spec: dfly_steps={} (mean_draft={dfly_mean_draft:.2} acc={dfly_acc:.1}%) | lookup_steps={} (drafted={} acc={})",
            tel.dfly_steps,
            tel.lookup_steps,
            tel.lookup_total_drafted,
            tel.lookup_total_accepted
        );
    }
    println!("gpu_moe_layers: {}", model.gpu_moe_layers());
    println!("expert_cache_slots: {}", model.expert_cache_slots_per_layer());
    println!("hot_expert_hit%: {hot_pct:.2}");
    println!("engram cache hit%: {hit_pct:.2}");
    println!("engram_hit%: {hit_pct:.2}");
    if used_drafter {
        let acceptance = if total_drafted > 0 {
            total_accepted as f64 / total_drafted as f64 * 100.0
        } else {
            0.0
        };
        let mean_len = if spec_steps > 0 {
            1.0 + total_accepted as f64 / spec_steps as f64
        } else {
            1.0
        };
        println!(
            "draft acceptance: {:.1}% ({}/{}), mean len: {:.2}",
            acceptance, total_accepted, total_drafted, mean_len
        );
    }
    if args.bench_prefill > 0 {
        println!("bench_prefill: {}", args.bench_prefill);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let global_kv = parse_global_kv(&args.global_kv)?;

    if detect_hy41(&args.model) {
        if args.gguf_header_test {
            run_hy41_header_test(&args)
        } else {
            run_hy41_generate(&args)
        }
    } else if args.gguf_header_test {
        run_header_test(&args, global_kv)
    } else {
        run_generate(&args, global_kv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_kv_parsing() {
        assert_eq!(parse_global_kv("f16").unwrap(), KvDtype::F16);
        assert_eq!(parse_global_kv("F16").unwrap(), KvDtype::F16);
        assert_eq!(parse_global_kv("q4_1").unwrap(), KvDtype::Q4_1);
        assert_eq!(parse_global_kv("Q4_1").unwrap(), KvDtype::Q4_1);
        assert!(parse_global_kv("q8").is_err());
    }

    #[test]
    fn cli_args_parse() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/tmp/model.gguf",
            "--prompt",
            "Hi",
            "--max-tokens",
            "8",
            "--max-ctx",
            "512",
            "--global-kv",
            "q4_1",
            "--temperature",
            "0",
            "--top-p",
            "0.9",
            "--top-k",
            "16",
            "--seed",
            "7",
            "--gguf-header-test",
        ])
        .unwrap();
        assert_eq!(args.model, PathBuf::from("/tmp/model.gguf"));
        assert_eq!(args.prompt, "Hi");
        assert_eq!(args.max_tokens, 8);
        assert_eq!(args.max_ctx, 512);
        assert_eq!(args.global_kv, "q4_1");
        assert_eq!(args.temperature, 0.0);
        assert_eq!(args.top_p, 0.9);
        assert_eq!(args.top_k, 16);
        assert_eq!(args.seed, 7);
        assert!(args.gguf_header_test);
        assert_eq!(args.draft, None);
        assert_eq!(args.draft_n, None);
        assert!((args.draft_p_min - 0.10).abs() < 1e-6);
        assert_eq!(args.bench_prefill, 0);
        assert_eq!(args.ubatch, None);
        assert!(!args.no_cuda_graph);
    }

    #[test]
    fn cli_args_parse_bench_prefill() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/model.gguf",
            "--bench-prefill",
            "8192",
        ])
        .unwrap();
        assert_eq!(args.bench_prefill, 8192);
        assert_eq!(args.max_tokens, 128);
        assert_eq!(effective_max_ctx_for(&args), 8192 + 128 + 16);

        let default_args =
            Args::try_parse_from(["baku2_cli", "--model", "/models/model.gguf"]).unwrap();
        assert_eq!(default_args.bench_prefill, 0);
        assert_eq!(effective_max_ctx_for(&default_args), 4096);
    }

    #[test]
    fn cli_args_parse_ubatch() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/model.gguf",
            "--ubatch",
            "2048",
        ])
        .unwrap();
        assert_eq!(args.ubatch, Some(2048));
        let default_args =
            Args::try_parse_from(["baku2_cli", "--model", "/models/model.gguf"]).unwrap();
        assert_eq!(default_args.ubatch, None);
        assert_eq!(resolve_ubatch(default_args.ubatch, false), 1024);
        assert_eq!(resolve_ubatch(default_args.ubatch, true), 512);
    }

    #[test]
    fn cli_args_parse_hy41_flags() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--gpu-moe-layers",
            "3",
            "--cpu-threads",
            "24",
            "--engram-cache-mb",
            "256",
        ])
        .unwrap();
        assert_eq!(args.gpu_moe_layers, Some(3));
        assert_eq!(args.cpu_threads, 24);
        assert_eq!(args.engram_cache_mb, 256);
        let defaults =
            Args::try_parse_from(["baku2_cli", "--model", "/models/model.gguf"]).unwrap();
        assert_eq!(defaults.gpu_moe_layers, None);
        assert_eq!(defaults.cpu_threads, 0);
        assert_eq!(defaults.engram_cache_mb, 256);
    }

    #[test]
    fn cli_args_parse_hot_expert_flags() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--hot-experts",
            "/models/hot_experts.json",
            "--no-hot-experts",
            "--calibrate-hot-experts",
            "/tmp/calibrated.json",
        ])
        .unwrap();
        assert_eq!(
            args.hot_experts,
            Some(PathBuf::from("/models/hot_experts.json"))
        );
        assert!(args.no_hot_experts);
        assert_eq!(
            args.calibrate_hot_experts,
            Some(PathBuf::from("/tmp/calibrated.json"))
        );
        let defaults =
            Args::try_parse_from(["baku2_cli", "--model", "/models/hy41.gguf"]).unwrap();
        assert_eq!(defaults.hot_experts, None);
        assert!(!defaults.no_hot_experts);
        assert_eq!(defaults.calibrate_hot_experts, None);
    }

    #[test]
    fn cli_args_parse_dfly_flags() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--dfly",
            "/models/dfly2.1.safetensors",
            "--no-dfly",
            "--draft-n",
            "3",
            "--dfly-conf",
            "0.6",
            "--expert-cache-slots",
            "64",
            "--no-prewarm",
        ])
        .unwrap();
        assert_eq!(args.dfly, Some(PathBuf::from("/models/dfly2.1.safetensors")));
        assert!(args.no_dfly);
        assert_eq!(args.draft_n, Some(3));
        assert!((args.dfly_conf - 0.6).abs() < 1e-6);
        assert_eq!(args.expert_cache_slots, Some(64));
        assert!(args.no_prewarm);
        let defaults =
            Args::try_parse_from(["baku2_cli", "--model", "/models/hy41.gguf"]).unwrap();
        assert_eq!(defaults.dfly, None);
        assert!(!defaults.no_dfly);
        assert!((defaults.dfly_conf - 0.55).abs() < 1e-6);
        assert_eq!(defaults.expert_cache_slots, None);
        assert!(!defaults.no_prewarm);
        assert_eq!(defaults.dfly_policy, "auto");
        assert!(!defaults.no_prompt_lookup);
        assert!(parse_dfly_policy(&defaults.dfly_policy).unwrap());

        let policy = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--dfly-policy",
            "cum",
            "--no-prompt-lookup",
        ])
        .unwrap();
        assert_eq!(policy.dfly_policy, "cum");
        assert!(!parse_dfly_policy(&policy.dfly_policy).unwrap());
        assert!(policy.no_prompt_lookup);
        assert!(parse_dfly_policy("bogus").is_err());
    }

    #[test]
    fn cli_args_parse_dualpipe_and_backbone_flags() {
        // New opt-in flags.
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--dualpipe",
            "--compress-backbone-q4k",
            "--moe-cold-cap",
            "3",
        ])
        .unwrap();
        assert!(args.dualpipe);
        assert!(!args.no_dualpipe);
        assert!(args.compress_backbone_q4k);
        assert!(!args.keep_backbone_q8);
        assert_eq!(args.moe_cold_cap, Some(3));

        // Compatibility flags still parse.
        let compat = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--no-dualpipe",
            "--keep-backbone-q8",
        ])
        .unwrap();
        assert!(compat.no_dualpipe);
        assert!(compat.keep_backbone_q8);
        assert!(!compat.dualpipe);
        assert!(!compat.compress_backbone_q4k);

        // Defaults: DualPipe off, backbone kept in Q8_0.
        let defaults =
            Args::try_parse_from(["baku2_cli", "--model", "/models/hy41.gguf"]).unwrap();
        assert!(!defaults.dualpipe);
        assert!(!defaults.no_dualpipe);
        assert!(!defaults.compress_backbone_q4k);
        assert!(!defaults.keep_backbone_q8);
        assert_eq!(defaults.moe_cold_cap, None);
        let use_dualpipe = defaults.dualpipe && !defaults.no_dualpipe;
        let keep_backbone_q8 =
            defaults.keep_backbone_q8 || !defaults.compress_backbone_q4k;
        assert!(!use_dualpipe);
        assert!(keep_backbone_q8);

        // `--no-dualpipe` overrides `--dualpipe`; `--keep-backbone-q8` wins
        // over `--compress-backbone-q4k`.
        let both = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--dualpipe",
            "--no-dualpipe",
            "--compress-backbone-q4k",
            "--keep-backbone-q8",
        ])
        .unwrap();
        assert!(!(both.dualpipe && !both.no_dualpipe));
        assert!(both.keep_backbone_q8 || !both.compress_backbone_q4k);
    }

    #[test]
    fn cli_args_parse_lm_head_bf16_flag() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--lm-head-bf16",
        ])
        .unwrap();
        assert!(args.lm_head_bf16);
        let defaults =
            Args::try_parse_from(["baku2_cli", "--model", "/models/hy41.gguf"]).unwrap();
        assert!(!defaults.lm_head_bf16);
    }

    #[test]
    fn cli_args_parse_draft_flags() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/model.gguf",
            "--draft",
            "/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "--draft-n",
            "11",
            "--draft-p-min",
            "0.05",
            "--no-cuda-graph",
        ])
        .unwrap();
        assert_eq!(args.model, PathBuf::from("/models/model.gguf"));
        assert_eq!(
            args.draft,
            Some(PathBuf::from(
                "/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            ))
        );
        assert_eq!(args.draft_n, Some(11));
        assert!((args.draft_p_min - 0.05).abs() < 1e-6);
        assert!(args.no_cuda_graph);
        assert!(!args.gguf_header_test);
    }

    #[test]
    fn cli_args_parse_vision_flags() {
        let args = Args::try_parse_from([
            "baku2_cli",
            "--model",
            "/models/hy41.gguf",
            "--mmproj",
            "/models/mmproj.gguf",
            "--image-max-tokens",
            "1024",
            "--image",
            "/tmp/a.png",
            "--image",
            "/tmp/b.jpg",
        ])
        .unwrap();
        assert_eq!(args.mmproj, Some(PathBuf::from("/models/mmproj.gguf")));
        assert_eq!(args.image_max_tokens, Some(1024));
        assert_eq!(
            args.image,
            vec![PathBuf::from("/tmp/a.png"), PathBuf::from("/tmp/b.jpg")]
        );

        let defaults =
            Args::try_parse_from(["baku2_cli", "--model", "/models/hy41.gguf"]).unwrap();
        assert!(defaults.mmproj.is_none());
        assert_eq!(defaults.image_max_tokens, None);
        assert!(defaults.image.is_empty());
    }

    #[test]
    fn cli_inject_image_placeholders_prepends_or_replaces_markers() {
        use baku2::hy41_chat::hy41_image_placeholder;
        assert_eq!(inject_image_placeholders("hi", 0), "hi");
        let prepended = inject_image_placeholders("hi", 2);
        assert_eq!(
            prepended,
            format!("{}{}hi", hy41_image_placeholder(0), hy41_image_placeholder(1))
        );
        let replaced = inject_image_placeholders("A<image>B<image>C", 2);
        assert_eq!(
            replaced,
            format!(
                "A{}B{}C",
                hy41_image_placeholder(0),
                hy41_image_placeholder(1)
            )
        );
    }
}

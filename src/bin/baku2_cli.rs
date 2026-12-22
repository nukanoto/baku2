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

use baku2::dflash2::DFlash2Config;
use baku2::gguf::{GgufFile, MetadataValue};
use baku2::model::{MuseGlimmerModel, MAX_UBATCH};
use baku2::sampler::Sampler;
use baku2::tokenizer::BpeTokenizer;
use baku2::types::{KvDtype, SamplingParams};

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

    /// Maximum number of draft tokens proposed per speculative step.
    #[arg(long, default_value_t = 7)]
    draft_n: usize,

    /// Minimum softmax probability threshold for DFlash-2 draft truncation (0.0 disables; llama.cpp default: 0.10)
    #[arg(long, default_value_t = 0.10)]
    draft_p_min: f32,

    /// Disable CUDA Graph capture/replay for single-token decode (A/B benchmarking).
    #[arg(long)]
    no_cuda_graph: bool,

    /// Synthesize a deterministic prompt of exactly N tokens (ignoring --prompt) for prefill benchmarking
    #[arg(long, default_value_t = 0)]
    bench_prefill: usize,

    /// Maximum prefill micro-batch (chunk) size (default: 1024; try 512, 1024, or 2048)
    #[arg(long, default_value_t = 1024)]
    ubatch: usize,

    /// Parse the GGUF header, load the tokenizer, print a summary, and exit
    /// without touching the GPU. With --draft, also validate the DFlash-2
    /// drafter metadata and print its config/tensor summary.
    #[arg(long)]
    gguf_header_test: bool,
}

const BENCH_PREFILL_TEXT: &str = "Modern large language models rely on efficient transformer inference kernels, quantized matrix multiplication, paged attention caches, speculative decoding drafts, and careful memory bandwidth management to achieve high throughput on GPU hardware. This deterministic technical paragraph is repeated to synthesize a realistic token distribution for prefill benchmarking across long context windows.";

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
    let load_ubatch = args.ubatch.clamp(1, MAX_UBATCH).min(effective_max_ctx);

    eprintln!(
        "loading model: {} layers, embd={}, vocab={}, max_ctx={}, global_kv={:?}, ubatch={}",
        cfg.n_layer, cfg.n_embd, cfg.n_vocab, cfg.max_ctx, cfg.global_kv_dtype, load_ubatch
    );
    let mut model =
        MuseGlimmerModel::load_with_ubatch(&gguf, effective_max_ctx, global_kv, args.ubatch)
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
            args.draft_n,
            args.draft_p_min
        );
    }
    let has_dflash2 = model.has_dflash2();
    if has_dflash2 && args.temperature > 0.0 {
        eprintln!("note: DFlash-2 speculative decoding is only used for greedy decoding (--temperature 0)");
    }

    // Encode/synthesize prompt, leaving room for at least one generated token.
    let mut prompt_tokens = if args.bench_prefill > 0 {
        eprintln!(
            "--bench-prefill: synthesizing deterministic {}-token prompt",
            args.bench_prefill
        );
        build_bench_prefill_tokens(&tokenizer, args.bench_prefill)
    } else {
        tokenizer.encode(&args.prompt, true)
    };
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
    let mut logits = model
        .prefill(&prompt_tokens)
        .context("prefill failed")?;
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
        if has_dflash2 && args.draft_n > 0 {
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
                    .decode_speculative_step(anchor, pos, args.draft_n)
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

fn main() -> Result<()> {
    let args = Args::parse();
    let global_kv = parse_global_kv(&args.global_kv)?;

    if args.gguf_header_test {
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
        assert_eq!(args.draft_n, 7);
        assert!((args.draft_p_min - 0.10).abs() < 1e-6);
        assert_eq!(args.bench_prefill, 0);
        assert_eq!(args.ubatch, 1024);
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
        assert_eq!(args.ubatch, 2048);
        let default_args =
            Args::try_parse_from(["baku2_cli", "--model", "/models/model.gguf"]).unwrap();
        assert_eq!(default_args.ubatch, 1024);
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
        assert_eq!(args.draft_n, 11);
        assert!((args.draft_p_min - 0.05).abs() < 1e-6);
        assert!(args.no_cuda_graph);
        assert!(!args.gguf_header_test);
    }
}

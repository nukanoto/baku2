//! `baku2_server` — OpenAI-compatible async HTTP server for Muse Glimmer 1.5 30B.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE and non-streaming JSON)
//! - `POST /v1/responses` (streaming SSE and non-streaming JSON)
//!
//! One dedicated scheduler thread owns the model and interleaves up to
//! `--parallel` active slots (chunked prefill, continuous batching decode and
//! single-slot DFlash-2 speculation), keeping HTTP and SSE handling async.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

use baku2::chat_template::{
    build_muse_multimodal_prompt, render_muse_glimmer_prompt, ChatMessageInput, MuseGlimmerParser,
    ParsedDelta, ParsedToolCall, PromptOptions, ToolCallInput, ToolDefinition,
};
use baku2::gguf::{GgufFile, GgufSet};
use baku2::hy41_chat::{
    build_hy41_multimodal_prompt, hy41_image_placeholder, render_hy41_prompt, Hy41Parser,
    Hy41PromptOptions,
};
use baku2::hy41_model::{HotExpertProfile, Hy41LoadOptions, Hy41Model, MultimodalPrompt};
use baku2::model::{MuseGlimmerModel, SpecStepResult, MAX_UBATCH};
use baku2::muse_vision::{MuseVisionEncoder, DEFAULT_MUSE_IMAGE_MAX_TOKENS};
use baku2::sampler::Sampler;
use baku2::tokenizer::BpeTokenizer;
use baku2::types::{KvDtype, SamplingParams};
use baku2::vision::{
    decode_image_url_to_bytes, Hy41VisionEncoder, DEFAULT_IMAGE_MAX_TOKENS,
    VISION_VRAM_RESERVE_BYTES,
};

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

const DEFAULT_BOS_TOKEN: &str = "<|begin_of_text|>";
const MAX_PARALLEL_SLOTS: usize = 16;

fn parse_parallel(raw: &str) -> std::result::Result<usize, String> {
    let n: usize = raw
        .parse()
        .map_err(|_| format!("invalid --parallel '{raw}' (expected 1..={MAX_PARALLEL_SLOTS})"))?;
    if (1..=MAX_PARALLEL_SLOTS).contains(&n) {
        Ok(n)
    } else {
        Err(format!(
            "--parallel must be in 1..={MAX_PARALLEL_SLOTS}, got {n}"
        ))
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "baku2_server",
    version,
    about = "OpenAI-compatible HTTP server for Muse Glimmer 1.5 30B (Rust + SM86 CUDA)"
)]
struct Args {
    /// Path to the GGUF model file.
    #[arg(long)]
    model: PathBuf,

    /// Bind address.
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Bind port.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Model alias reported by /v1/models.
    #[arg(long, default_value = "muse-glimmer-1.5-30b")]
    alias: String,

    /// Maximum context length.
    #[arg(long, default_value_t = 4096)]
    max_ctx: usize,

    /// Global (NoPE) layer KV cache dtype: f16 or q4_1.
    #[arg(long, default_value = "f16")]
    global_kv: String,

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

    /// Prefill micro-batch size (default: 1024 for Muse Glimmer, 512 for
    /// Hy4.1-flash when unspecified).
    #[arg(long)]
    ubatch: Option<usize>,

    /// Maximum number of concurrently active slots (continuous batching, 1..=16).
    #[arg(long, default_value_t = 4, value_parser = parse_parallel)]
    parallel: usize,

    /// Default max_tokens when a request omits max_tokens/max_completion_tokens.
    #[arg(long, default_value_t = 8192)]
    default_max_tokens: usize,

    /// Default sampling temperature when a request omits temperature.
    #[arg(long, default_value_t = 1.0)]
    default_temperature: f32,

    /// Default reasoning effort: none|low|medium|high|xhigh.
    #[arg(long, default_value = "high")]
    default_reasoning_effort: String,

    /// Host RAM LRU KV snapshot cache budget in MiB for multi-session prefix reuse (0 disables).
    #[arg(long, default_value_t = 16384)]
    cache_ram_mb: usize,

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
    /// `(0.0, 1.0)` (e.g. `0.85`).
    #[arg(long)]
    moe_cold_mass: Option<f32>,

    /// Hy4.1-flash: minimum DFly2.1 confidence threshold for draft tokens
    /// (used by `--dfly-policy cum`; 0.0 disables truncation in both modes).
    #[arg(long, default_value_t = 0.55)]
    dfly_conf: f32,

    /// Hy4.1-flash: DFly2.1 draft-length policy: `auto` (empirical
    /// throughput-optimal length) or `cum` (legacy cumulative `--dfly-conf`
    /// cutoff).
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

    /// Hy4.1-flash: path to the SigLIP2 vision projector (`mmproj`) GGUF.
    /// Enables image inputs on `/v1/chat/completions` and `/v1/responses`.
    #[arg(long)]
    mmproj: Option<PathBuf>,

    /// Hy4.1-flash: maximum merged image tokens per image
    /// (default: 2116).
    #[arg(long)]
    image_max_tokens: Option<usize>,
}

struct AppState {
    /// Submission queue to the dedicated GPU scheduler thread.
    job_tx: mpsc::UnboundedSender<IncomingJob>,
    tokenizer: Arc<BpeTokenizer>,
    vision: Option<Arc<StdMutex<MuseVisionEncoder>>>,
    max_ctx: usize,
    alias: String,
    parallel: usize,
    default_max_tokens: usize,
    default_temperature: f32,
    default_reasoning_effort: String,
}

#[derive(Debug, Deserialize, Default, Clone)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Stop>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    response_format: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    text: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<MessageContent>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<IncomingToolCall>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ImageUrlField {
    Url(String),
    Object { url: String },
}

#[derive(Debug, Deserialize)]
struct ImageSource {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    media_type: Option<String>,
    #[serde(default)]
    data: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ContentPart {
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<ImageUrlField>,
    #[serde(default)]
    source: Option<ImageSource>,
}

fn decode_base64_image_data(data: &str, media_type: &str) -> Result<Vec<u8>, String> {
    let media_type = if media_type.is_empty() {
        "image/png"
    } else {
        media_type
    };
    let url = format!("data:{media_type};base64,{data}");
    decode_image_url_to_bytes(&url).map_err(|e| format!("{e:#}"))
}

fn decode_image_url_field(field: &ImageUrlField) -> Result<Vec<u8>, String> {
    let url = match field {
        ImageUrlField::Url(s) => s.as_str(),
        ImageUrlField::Object { url } => url.as_str(),
    };
    decode_image_url_to_bytes(url).map_err(|e| format!("{e:#}"))
}

fn decode_image_source(src: &ImageSource) -> Result<Vec<u8>, String> {
    if let Some(kind) = src.kind.as_deref() {
        if !kind.eq_ignore_ascii_case("base64") {
            return Err(format!(
                "unsupported image source type '{kind}' (expected 'base64')"
            ));
        }
    }
    let data = src
        .data
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "image source is missing base64 'data'".to_string())?;
    decode_base64_image_data(data, src.media_type.as_deref().unwrap_or(""))
}

fn parse_image_url_value(v: &Value) -> Result<Vec<u8>, String> {
    let url = match v {
        Value::String(s) => s.as_str(),
        Value::Object(o) => o
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| "image_url object is missing 'url'".to_string())?,
        _ => return Err("image_url must be a string or an object with 'url'".to_string()),
    };
    decode_image_url_to_bytes(url).map_err(|e| format!("{e:#}"))
}

fn parse_image_source_value(v: &Value) -> Result<Vec<u8>, String> {
    let o = v
        .as_object()
        .ok_or_else(|| "image source must be an object".to_string())?;
    let kind = o.get("type").and_then(Value::as_str).unwrap_or("base64");
    if !kind.eq_ignore_ascii_case("base64") {
        return Err(format!(
            "unsupported image source type '{kind}' (expected 'base64')"
        ));
    }
    let data = o
        .get("data")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "image source is missing base64 'data'".to_string())?;
    let media_type = o
        .get("media_type")
        .and_then(Value::as_str)
        .unwrap_or("");
    decode_base64_image_data(data, media_type)
}

/// Return `Some(Result<bytes>)` when a Responses-API content part is an image
/// (`input_image` / `image` / `image_url`), supporting string/object
/// `image_url`, Anthropic-style `source`, or flat `data`/`media_type`.
fn image_from_responses_part(part: &Value) -> Option<Result<Vec<u8>, String>> {
    let obj = part.as_object()?;
    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let is_image_type = matches!(ty, "input_image" | "image" | "image_url");
    if !is_image_type && ty != "" {
        return None;
    }
    if let Some(url_val) = obj.get("image_url") {
        return Some(parse_image_url_value(url_val));
    }
    if is_image_type {
        if let Some(src) = obj.get("source") {
            return Some(parse_image_source_value(src));
        }
        if let Some(url_val) = obj.get("url") {
            return Some(parse_image_url_value(url_val));
        }
        if let Some(data_val) = obj.get("data") {
            let media = obj
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("");
            return Some(decode_base64_image_data(
                data_val.as_str().unwrap_or(""),
                media,
            ));
        }
        return Some(Err(format!(
            "unsupported {ty} content part: missing image_url/source"
        )));
    }
    None
}

fn content_parts_into_text_and_images_from(
    parts: Vec<ContentPart>,
    base_idx: usize,
) -> Result<(String, Vec<Vec<u8>>), String> {
    let mut out = String::new();
    let mut images: Vec<Vec<u8>> = Vec::new();
    let mut last_was_text = false;
    for part in parts {
        if let Some(url) = part.image_url.as_ref() {
            let bytes = decode_image_url_field(url)?;
            let idx = base_idx + images.len();
            images.push(bytes);
            out.push_str(&hy41_image_placeholder(idx));
            last_was_text = false;
        } else if let Some(src) = part.source.as_ref() {
            let bytes = decode_image_source(src)?;
            let idx = base_idx + images.len();
            images.push(bytes);
            out.push_str(&hy41_image_placeholder(idx));
            last_was_text = false;
        } else if let Some(text) = part.text {
            if last_was_text && !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&text);
            last_was_text = true;
        } else {
            let _ = part.kind;
        }
    }
    Ok((out, images))
}

impl MessageContent {
    fn into_text_and_images_from(self, base_idx: usize) -> Result<(String, Vec<Vec<u8>>), String> {
        match self {
            MessageContent::Text(s) => Ok((s, Vec::new())),
            MessageContent::Parts(parts) => {
                content_parts_into_text_and_images_from(parts, base_idx)
            }
        }
    }

    #[cfg(test)]
    fn into_text_and_images(self) -> Result<(String, Vec<Vec<u8>>), String> {
        self.into_text_and_images_from(0)
    }

    #[cfg(test)]
    fn into_text(self) -> String {
        self.into_text_and_images()
            .expect("text-only content")
            .0
    }
}

#[derive(Debug, Deserialize)]
struct IncomingToolCall {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<IncomingFunction>,
    // Tolerate flat tool-call objects as well.
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct IncomingFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    fn into_vec(self) -> Vec<String> {
        match self {
            Stop::One(s) => vec![s],
            Stop::Many(v) => v,
        }
    }
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(json!({
            "error": {
                "message": self.message,
                "type": if self.status == StatusCode::BAD_REQUEST {
                    "invalid_request_error"
                } else {
                    "server_error"
                },
            }
        }));
        (self.status, body).into_response()
    }
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_completion_id() -> String {
    let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("chatcmpl-baku2-{t:x}-{n}")
}

fn new_response_id() -> String {
    let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("resp_baku2_{t:x}_{n}")
}

fn new_anthropic_message_id() -> String {
    let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("msg_baku2_{t:x}_{n}")
}

fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Largest safe byte prefix of `content` that does not end in a partial stop
/// sequence prefix (so streaming can withhold the tail until it is resolved).
fn content_safe_end(content: &str, stops: &[String]) -> usize {
    let bytes = content.as_bytes();
    let mut hold = 0usize;
    for stop in stops {
        let sb = stop.as_bytes();
        if sb.is_empty() {
            continue;
        }
        let max_back = sb.len().min(bytes.len());
        for k in (1..=max_back).rev() {
            if bytes[bytes.len() - k..] == sb[..k] {
                let mut end = bytes.len() - k;
                while end > 0 && !content.is_char_boundary(end) {
                    end -= 1;
                }
                hold = hold.max(bytes.len() - end);
                break;
            }
        }
    }
    content.len().saturating_sub(hold)
}

fn normalize_reasoning_effort(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "none" | "low" | "medium" | "high" | "xhigh" => Some(lower),
        _ => None,
    }
}

fn tool_choice_is_none(tool_choice: Option<&Value>) -> bool {
    match tool_choice {
        Some(Value::String(s)) => s.eq_ignore_ascii_case("none"),
        _ => false,
    }
}

fn parse_tool_definitions(
    tools: Option<&Vec<Value>>,
    tool_choice: Option<&Value>,
) -> Vec<ToolDefinition> {
    if tool_choice_is_none(tool_choice) {
        return Vec::new();
    }
    let Some(tools) = tools else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for raw in tools {
        let Some(obj) = raw.as_object() else {
            continue;
        };
        let func_obj = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let Some(name) = func_obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let description = func_obj
            .get("description")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let parameters = func_obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        out.push(ToolDefinition {
            name: name.to_string(),
            description,
            parameters,
        });
    }
    out
}

fn parse_response_format_schema(response_format: Option<&Value>) -> Option<Value> {
    let rf = response_format?;
    let obj = rf.as_object()?;
    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
    if ty == "json_schema" {
        if let Some(js) = obj.get("json_schema").and_then(Value::as_object) {
            if let Some(schema) = js.get("schema") {
                return Some(schema.clone());
            }
            if let Some(schema) = js.get("json_schema") {
                return Some(schema.clone());
            }
        }
        if let Some(schema) = obj.get("schema") {
            return Some(schema.clone());
        }
    } else if let Some(schema) = obj.get("schema") {
        return Some(schema.clone());
    }
    None
}

fn parse_tool_arguments(value: Option<Value>) -> Value {
    match value {
        Some(Value::String(s)) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
        Some(v) => v,
        None => Value::Null,
    }
}

fn incoming_tool_call_to_input(tc: IncomingToolCall) -> Option<ToolCallInput> {
    let IncomingToolCall {
        id,
        function,
        name,
        arguments,
    } = tc;
    let (name, arguments) = match function {
        Some(f) => {
            let IncomingFunction { name, arguments } = f;
            (
                name.unwrap_or_default(),
                parse_tool_arguments(arguments),
            )
        }
        None => (name.unwrap_or_default(), parse_tool_arguments(arguments)),
    };
    if name.is_empty() {
        return None;
    }
    Some(ToolCallInput { id, name, arguments })
}

fn chat_message_to_input(
    msg: ChatMessage,
    base_idx: usize,
) -> Result<(ChatMessageInput, Vec<Vec<u8>>), String> {
    let (content, images) = match msg.content {
        Some(c) => {
            let (text, images) = c.into_text_and_images_from(base_idx)?;
            (Some(text), images)
        }
        None => (None, Vec::new()),
    };
    let tool_calls = msg
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .filter_map(incoming_tool_call_to_input)
        .collect();
    Ok((
        ChatMessageInput {
            role: msg.role,
            content,
            reasoning_content: msg.reasoning_content.or(msg.reasoning),
            name: msg.name,
            tool_call_id: msg.tool_call_id,
            tool_calls,
        },
        images,
    ))
}

fn chat_messages_to_inputs(
    messages: Vec<ChatMessage>,
) -> Result<(Vec<ChatMessageInput>, Vec<Vec<u8>>), String> {
    let mut inputs = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    for msg in messages {
        let base_idx = images.len();
        let (input, imgs) = chat_message_to_input(msg, base_idx)?;
        inputs.push(input);
        images.extend(imgs);
    }
    Ok((inputs, images))
}

const VISION_NOT_LOADED_ERROR: &str = "image inputs require a vision projector: start baku2_server with --mmproj <PATH>";

fn bos_token_string(tokenizer: &BpeTokenizer) -> String {
    let bos = tokenizer.bos_id();
    tokenizer
        .token_str(bos)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_BOS_TOKEN)
        .to_string()
}

/// Drain the longest valid UTF-8 prefix from `pending`, retaining any
/// incomplete trailing multi-byte sequence for the next token.
#[cfg(test)]
fn drain_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        if pending.is_empty() {
            break;
        }
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&pending[..valid]) {
                        out.push_str(s);
                    }
                    pending.drain(..valid);
                    continue;
                }
                match e.error_len() {
                    None => break, // incomplete sequence; wait for more bytes
                    Some(len) => {
                        out.push('\u{FFFD}');
                        let len = len.max(1).min(pending.len());
                        pending.drain(..len);
                    }
                }
            }
        }
    }
    out
}

fn sse_data(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
    })
}

fn build_chunk(
    id: &str,
    model: &str,
    created: u64,
    delta: Value,
    finish_reason: Option<&str>,
) -> String {
    sse_data(&json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }))
}

fn build_usage_chunk(
    id: &str,
    model: &str,
    created: u64,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> String {
    sse_data(&json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage_json(prompt_tokens, completion_tokens, cached_tokens),
    }))
}

fn response_part_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Object(o) => o
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

fn responses_content_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(response_part_text)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Object(o)) => response_part_text(&Value::Object(o.clone())),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// Extract text + inline images from a Responses-API `content` value,
/// inserting [`hy41_image_placeholder`] at each image's exact inline position.
fn responses_content_text_and_images(
    v: Option<&Value>,
    images: &mut Vec<Vec<u8>>,
) -> Result<String, String> {
    match v {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            let mut last_was_text = false;
            for part in parts {
                if let Some(img_res) = image_from_responses_part(part) {
                    let bytes = img_res?;
                    let idx = images.len();
                    images.push(bytes);
                    out.push_str(&hy41_image_placeholder(idx));
                    last_was_text = false;
                } else {
                    let t = response_part_text(part);
                    if !t.is_empty() {
                        if last_was_text && !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(&t);
                        last_was_text = true;
                    }
                }
            }
            Ok(out)
        }
        Some(Value::Object(_)) => {
            let value = v.unwrap();
            if let Some(img_res) = image_from_responses_part(value) {
                let bytes = img_res?;
                let idx = images.len();
                images.push(bytes);
                Ok(hy41_image_placeholder(idx))
            } else {
                Ok(response_part_text(value))
            }
        }
        Some(Value::Null) | None => Ok(String::new()),
        Some(other) => Ok(other.to_string()),
    }
}

fn responses_reasoning_text(obj: &serde_json::Map<String, Value>) -> String {
    for key in ["summary", "content"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            let parts: Vec<String> = arr
                .iter()
                .map(response_part_text)
                .filter(|s| !s.is_empty())
                .collect();
            if !parts.is_empty() {
                return parts.join("\n");
            }
        }
    }
    String::new()
}

fn append_assistant_content(msgs: &mut Vec<ChatMessageInput>, content: String) {
    if let Some(last) = msgs.last_mut() {
        if last.role == "assistant" {
            match &mut last.content {
                Some(existing) => {
                    if !existing.is_empty() && !content.is_empty() {
                        existing.push('\n');
                    }
                    existing.push_str(&content);
                }
                None => last.content = Some(content),
            }
            return;
        }
    }
    msgs.push(ChatMessageInput {
        role: "assistant".to_string(),
        content: Some(content),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    });
}

fn append_assistant_reasoning(msgs: &mut Vec<ChatMessageInput>, reasoning: String) {
    if reasoning.is_empty() {
        return;
    }
    if let Some(last) = msgs.last_mut() {
        if last.role == "assistant" {
            match &mut last.reasoning_content {
                Some(existing) => {
                    if !existing.is_empty() {
                        existing.push('\n');
                    }
                    existing.push_str(&reasoning);
                }
                None => last.reasoning_content = Some(reasoning),
            }
            return;
        }
    }
    msgs.push(ChatMessageInput {
        role: "assistant".to_string(),
        content: None,
        reasoning_content: Some(reasoning),
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    });
}

fn append_assistant_tool_call(msgs: &mut Vec<ChatMessageInput>, tc: ToolCallInput) {
    if let Some(last) = msgs.last_mut() {
        if last.role == "assistant" {
            last.tool_calls.push(tc);
            return;
        }
    }
    msgs.push(ChatMessageInput {
        role: "assistant".to_string(),
        content: None,
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: vec![tc],
    });
}

fn push_responses_item(
    msgs: &mut Vec<ChatMessageInput>,
    item: &Value,
    images: &mut Vec<Vec<u8>>,
) -> Result<(), String> {
    match item {
        Value::String(s) => {
            msgs.push(ChatMessageInput {
                role: "user".to_string(),
                content: Some(s.clone()),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
        }
        Value::Object(obj) => {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            match ty {
                "reasoning" => {
                    append_assistant_reasoning(msgs, responses_reasoning_text(obj));
                }
                "function_call" => {
                    let call_id = obj
                        .get("call_id")
                        .and_then(Value::as_str)
                        .or_else(|| obj.get("id").and_then(Value::as_str))
                        .map(str::to_string)
                        .filter(|s| !s.is_empty());
                    let name = obj
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let arguments = parse_tool_arguments(obj.get("arguments").cloned());
                    append_assistant_tool_call(
                        msgs,
                        ToolCallInput {
                            id: call_id,
                            name,
                            arguments,
                        },
                    );
                }
                "function_call_output" => {
                    let call_id = obj
                        .get("call_id")
                        .and_then(Value::as_str)
                        .or_else(|| obj.get("id").and_then(Value::as_str))
                        .map(str::to_string)
                        .filter(|s| !s.is_empty());
                    let output = responses_content_text_and_images(obj.get("output"), images)?;
                    let name = obj
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    msgs.push(ChatMessageInput {
                        role: "tool".to_string(),
                        content: Some(output),
                        reasoning_content: None,
                        name,
                        tool_call_id: call_id,
                        tool_calls: Vec::new(),
                    });
                }
                "computer_call_output" | "local_shell_call_output" | "custom_tool_call_output" => {
                    let call_id = obj
                        .get("call_id")
                        .and_then(Value::as_str)
                        .or_else(|| obj.get("id").and_then(Value::as_str))
                        .map(str::to_string)
                        .filter(|s| !s.is_empty());
                    let output = match obj.get("output") {
                        Some(Value::Object(out_obj)) if out_obj.contains_key("image_url") => {
                            let bytes = parse_image_url_value(
                                out_obj.get("image_url").expect("image_url present"),
                            )?;
                            let idx = images.len();
                            images.push(bytes);
                            hy41_image_placeholder(idx)
                        }
                        other => responses_content_text_and_images(other, images)?,
                    };
                    let name = obj
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    msgs.push(ChatMessageInput {
                        role: "tool".to_string(),
                        content: Some(output),
                        reasoning_content: None,
                        name,
                        tool_call_id: call_id,
                        tool_calls: Vec::new(),
                    });
                }
                _ => {
                    if obj.contains_key("role")
                        && (ty == "message" || obj.contains_key("content"))
                    {
                        let role = obj
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user")
                            .to_string();
                        let content =
                            responses_content_text_and_images(obj.get("content"), images)?;
                        if role == "assistant" {
                            append_assistant_content(msgs, content);
                        } else {
                            msgs.push(ChatMessageInput {
                                role,
                                content: Some(content),
                                reasoning_content: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: Vec::new(),
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn parse_responses_messages(
    instructions: Option<&str>,
    input: Option<&Value>,
) -> Result<(Vec<ChatMessageInput>, Vec<Vec<u8>>), String> {
    let mut msgs = Vec::new();
    let mut images = Vec::new();
    if let Some(instr) = instructions {
        msgs.push(ChatMessageInput {
            role: "system".to_string(),
            content: Some(instr.to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        });
    }
    match input {
        Some(Value::String(s)) => {
            msgs.push(ChatMessageInput {
                role: "user".to_string(),
                content: Some(s.clone()),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
        }
        Some(Value::Array(items)) => {
            for item in items {
                push_responses_item(&mut msgs, item, &mut images)?;
            }
        }
        Some(v @ Value::Object(_)) => push_responses_item(&mut msgs, v, &mut images)?,
        _ => {}
    }
    Ok((msgs, images))
}

fn parse_responses_text_schema(text: Option<&Value>) -> Option<Value> {
    let format = text?.get("format")?;
    let obj = format.as_object()?;
    if obj.get("type").and_then(Value::as_str) != Some("json_schema") {
        return None;
    }
    let schema = obj.get("schema")?;
    if schema.is_object() {
        Some(schema.clone())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Native Anthropic Messages API (`POST /v1/messages`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    output_config: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Debug)]
struct AnthropicError {
    status: StatusCode,
    message: String,
}

impl AnthropicError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

impl From<ApiError> for AnthropicError {
    fn from(e: ApiError) -> Self {
        Self {
            status: e.status,
            message: e.message,
        }
    }
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        let ty = if self.status.is_client_error() {
            "invalid_request_error"
        } else {
            "api_error"
        };
        let body = Json(json!({
            "type": "error",
            "error": {
                "type": ty,
                "message": self.message,
            }
        }));
        (self.status, body).into_response()
    }
}

fn anthropic_system_text(system: Option<&Value>) -> String {
    match system {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| {
                let obj = b.as_object()?;
                let ty = obj.get("type").and_then(Value::as_str).unwrap_or("text");
                if ty != "text" {
                    return None;
                }
                obj.get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn anthropic_tool_definitions(tools: Option<&Vec<Value>>) -> Vec<ToolDefinition> {
    let Some(tools) = tools else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for raw in tools {
        let Some(obj) = raw.as_object() else {
            continue;
        };
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let parameters = obj
            .get("input_schema")
            .cloned()
            .or_else(|| obj.get("parameters").cloned())
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        out.push(ToolDefinition {
            name: name.to_string(),
            description,
            parameters,
        });
    }
    out
}

/// Append a single Anthropic content block (`text`, `image`, `image_url`) to
/// `out`, inserting [`hy41_image_placeholder`] with the image's global index.
/// Returns whether the block contributed any content.
fn anthropic_block_into_text_and_images(
    block: &Value,
    images: &mut Vec<Vec<u8>>,
    out: &mut String,
    last_was_text: &mut bool,
) -> Result<bool, String> {
    if let Some(img_res) = image_from_responses_part(block) {
        let bytes = img_res?;
        let idx = images.len();
        images.push(bytes);
        out.push_str(&hy41_image_placeholder(idx));
        *last_was_text = false;
        return Ok(true);
    }
    let ty = block
        .as_object()
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if matches!(ty, "" | "text" | "input_text" | "output_text") {
        let text = block
            .as_object()
            .and_then(|o| o.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !text.is_empty() {
            if *last_was_text && !out.is_empty() {
                out.push('\n');
            }
            out.push_str(text);
            *last_was_text = true;
            return Ok(true);
        }
    }
    Ok(false)
}

/// Extract text + inline images from an Anthropic `tool_result.content` value
/// (string or array of text/image blocks), preserving images inline with
/// global placeholder indices.
fn anthropic_tool_result_content(
    content: Option<&Value>,
    images: &mut Vec<Vec<u8>>,
) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(blocks)) => {
            let mut out = String::new();
            let mut last_was_text = false;
            for block in blocks {
                anthropic_block_into_text_and_images(block, images, &mut out, &mut last_was_text)?;
            }
            Ok(out)
        }
        Some(other) => Ok(responses_content_text(Some(other))),
    }
}

/// Resolve the reasoning effort from Anthropic `thinking` / `output_config`.
/// Returns `None` when the server default should be used.
fn anthropic_reasoning_effort(
    thinking: Option<&Value>,
    output_config: Option<&Value>,
) -> Option<String> {
    let thinking_type = thinking
        .and_then(|v| v.get("type"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if thinking_type.eq_ignore_ascii_case("disabled") {
        return Some("none".to_string());
    }
    if let Some(effort) = output_config
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(effort.to_string());
    }
    if thinking_type.eq_ignore_ascii_case("enabled")
        || thinking_type.eq_ignore_ascii_case("adaptive")
    {
        return Some("high".to_string());
    }
    None
}

fn anthropic_messages_to_inputs(
    system: Option<&Value>,
    messages: &[AnthropicMessage],
) -> Result<(Vec<ChatMessageInput>, Vec<Vec<u8>>), String> {
    let mut msgs = Vec::new();
    let mut images: Vec<Vec<u8>> = Vec::new();
    let sys_text = anthropic_system_text(system);
    if !sys_text.is_empty() {
        msgs.push(ChatMessageInput {
            role: "system".to_string(),
            content: Some(sys_text),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        });
    }
    for msg in messages {
        match &msg.content {
            Value::String(s) => {
                msgs.push(ChatMessageInput {
                    role: msg.role.clone(),
                    content: Some(s.clone()),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                });
            }
            Value::Array(blocks) => {
                if msg.role == "assistant" {
                    let mut thinking_parts: Vec<String> = Vec::new();
                    let mut text_parts: Vec<String> = Vec::new();
                    let mut tool_calls: Vec<ToolCallInput> = Vec::new();
                    for block in blocks {
                        let Some(obj) = block.as_object() else {
                            continue;
                        };
                        match obj.get("type").and_then(Value::as_str).unwrap_or("") {
                            "thinking" => {
                                if let Some(t) =
                                    obj.get("thinking").and_then(Value::as_str).filter(|s| !s.is_empty())
                                {
                                    thinking_parts.push(t.to_string());
                                }
                            }
                            "text" => {
                                if let Some(t) =
                                    obj.get("text").and_then(Value::as_str).filter(|s| !s.is_empty())
                                {
                                    text_parts.push(t.to_string());
                                }
                            }
                            "tool_use" => {
                                let id = obj
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .map(ToString::to_string);
                                let name = obj
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let arguments = parse_tool_arguments(
                                    obj.get("input").cloned().or_else(|| Some(json!({}))),
                                );
                                tool_calls.push(ToolCallInput {
                                    id,
                                    name,
                                    arguments,
                                });
                            }
                            _ => {}
                        }
                    }
                    let reasoning_content = if thinking_parts.is_empty() {
                        None
                    } else {
                        Some(thinking_parts.join("\n"))
                    };
                    let content = if text_parts.is_empty() {
                        None
                    } else {
                        Some(text_parts.join("\n"))
                    };
                    msgs.push(ChatMessageInput {
                        role: "assistant".to_string(),
                        content,
                        reasoning_content,
                        name: None,
                        tool_call_id: None,
                        tool_calls,
                    });
                } else {
                    let role = if msg.role.is_empty() {
                        "user".to_string()
                    } else {
                        msg.role.clone()
                    };
                    let mut pending = String::new();
                    let mut pending_any = false;
                    let mut last_was_text = false;
                    for block in blocks {
                        let is_tool_result = block
                            .as_object()
                            .and_then(|o| o.get("type"))
                            .and_then(Value::as_str)
                            == Some("tool_result");
                        if is_tool_result {
                            if pending_any {
                                msgs.push(ChatMessageInput {
                                    role: role.clone(),
                                    content: Some(std::mem::take(&mut pending)),
                                    reasoning_content: None,
                                    name: None,
                                    tool_call_id: None,
                                    tool_calls: Vec::new(),
                                });
                                pending_any = false;
                                last_was_text = false;
                            }
                            let tool_use_id = block
                                .as_object()
                                .and_then(|o| o.get("tool_use_id"))
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToString::to_string);
                            let tool_content = anthropic_tool_result_content(
                                block.as_object().and_then(|o| o.get("content")),
                                &mut images,
                            )?;
                            msgs.push(ChatMessageInput {
                                role: "tool".to_string(),
                                content: Some(tool_content),
                                reasoning_content: None,
                                name: None,
                                tool_call_id: tool_use_id,
                                tool_calls: Vec::new(),
                            });
                        } else if anthropic_block_into_text_and_images(
                            block,
                            &mut images,
                            &mut pending,
                            &mut last_was_text,
                        )? {
                            pending_any = true;
                        }
                    }
                    if pending_any {
                        msgs.push(ChatMessageInput {
                            role,
                            content: Some(pending),
                            reasoning_content: None,
                            name: None,
                            tool_call_id: None,
                            tool_calls: Vec::new(),
                        });
                    }
                }
            }
            _ => {}
        }
    }
    Ok((msgs, images))
}

fn anthropic_content_blocks(result: &GenResult) -> Vec<Value> {
    let mut content = Vec::new();
    if !result.reasoning.is_empty() {
        content.push(json!({
            "type": "thinking",
            "thinking": result.reasoning,
            "signature": "baku2_sig",
        }));
    }
    if !result.content.is_empty() || result.tool_calls.is_empty() {
        content.push(json!({
            "type": "text",
            "text": result.content,
        }));
    }
    for tc in &result.tool_calls {
        let input = if tc.arguments.trim().is_empty() {
            json!({})
        } else {
            match serde_json::from_str::<Value>(&tc.arguments) {
                Ok(v @ Value::Object(_)) => v,
                _ => json!({}),
            }
        };
        content.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input,
        }));
    }
    content
}

fn anthropic_stop_reason(result: &GenResult) -> &'static str {
    if !result.tool_calls.is_empty() {
        "tool_use"
    } else if result.finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn build_anthropic_message(id: &str, model_name: &str, result: &GenResult) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": anthropic_content_blocks(result),
        "stop_reason": anthropic_stop_reason(result),
        "stop_sequence": null,
        "usage": {
            "input_tokens": result.prompt_tokens,
            "output_tokens": result.completion_tokens,
        },
    })
}

fn resolve_anthropic_effort(
    thinking: Option<&Value>,
    output_config: Option<&Value>,
    default_effort: &str,
) -> Result<String, AnthropicError> {
    match anthropic_reasoning_effort(thinking, output_config) {
        Some(raw) => {
            let mapped = if raw.eq_ignore_ascii_case("max") {
                "xhigh".to_string()
            } else {
                raw
            };
            normalize_reasoning_effort(&mapped).ok_or_else(|| {
                AnthropicError::bad_request(format!(
                    "invalid output_config.effort '{mapped}' (expected none|low|medium|high|xhigh|max)"
                ))
            })
        }
        None => Ok(default_effort.to_string()),
    }
}

fn sse_response(rx: mpsc::UnboundedReceiver<String>) -> Response {
    let stream = UnboundedReceiverStream::new(rx)
        .map(|chunk| Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk)));
    let body = Body::from_stream(stream);
    let mut response = Response::new(body);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    response
}

fn responses_usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens},
        "output_tokens": completion_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": prompt_tokens + completion_tokens,
    })
}

fn response_id_suffix(response_id: &str) -> &str {
    response_id.strip_prefix("resp_").unwrap_or(response_id)
}

fn reasoning_item_id(response_id: &str) -> String {
    format!("rs_{}", response_id_suffix(response_id))
}

fn message_item_id(response_id: &str) -> String {
    format!("msg_{}", response_id_suffix(response_id))
}

fn function_call_item_id(response_id: &str, idx: usize) -> String {
    format!("fc_{}_{}", response_id_suffix(response_id), idx)
}

fn build_reasoning_output_item(id: &str, text: &str) -> Value {
    json!({
        "id": id,
        "type": "reasoning",
        "status": "completed",
        "summary": [{"type": "summary_text", "text": text}],
        "content": [{"type": "reasoning_text", "text": text}],
    })
}

fn build_message_output_item(id: &str, text: &str) -> Value {
    json!({
        "id": id,
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

fn build_function_call_output_item(id: &str, tc: &ParsedToolCall) -> Value {
    json!({
        "id": id,
        "type": "function_call",
        "status": "completed",
        "call_id": tc.id,
        "name": tc.name,
        "arguments": tc.arguments,
    })
}

fn build_responses_output_items(response_id: &str, result: &GenResult) -> Vec<Value> {
    let mut output = Vec::new();
    if !result.reasoning.is_empty() {
        output.push(build_reasoning_output_item(
            &reasoning_item_id(response_id),
            &result.reasoning,
        ));
    }
    if !result.content.is_empty() || result.tool_calls.is_empty() {
        output.push(build_message_output_item(
            &message_item_id(response_id),
            &result.content,
        ));
    }
    for (idx, tc) in result.tool_calls.iter().enumerate() {
        output.push(build_function_call_output_item(
            &function_call_item_id(response_id, idx),
            tc,
        ));
    }
    output
}

fn build_responses_object(
    response_id: &str,
    created: u64,
    model_name: &str,
    result: &GenResult,
) -> Value {
    json!({
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model_name,
        "output": build_responses_output_items(response_id, result),
        "usage": responses_usage_json(
            result.prompt_tokens,
            result.completion_tokens,
            result.cached_tokens,
        ),
    })
}

fn build_responses_progress_object(
    response_id: &str,
    created: u64,
    model_name: &str,
) -> Value {
    json!({
        "id": response_id,
        "object": "response",
        "created_at": created,
        "status": "in_progress",
        "model": model_name,
        "output": [],
        "usage": Value::Null,
    })
}

#[derive(Default)]
struct ResponsesStreamState {
    seq: u64,
    next_output_index: usize,
    reasoning: Option<OpenReasoningItem>,
    message: Option<OpenMessageItem>,
    message_ever_opened: bool,
}

struct OpenReasoningItem {
    item_id: String,
    output_index: usize,
    text: String,
}

struct OpenMessageItem {
    item_id: String,
    output_index: usize,
    text: String,
}

#[derive(Clone)]
enum StreamMode {
    ChatCompletions,
    Responses(Arc<StdMutex<ResponsesStreamState>>),
    AnthropicMessages(Arc<StdMutex<AnthropicStreamState>>),
}

#[derive(Default)]
struct AnthropicStreamState {
    next_block_index: usize,
    open_block: Option<AnthropicOpenBlock>,
}

enum AnthropicOpenBlock {
    Thinking { index: usize },
    Text { index: usize },
}

#[derive(Clone)]
struct StreamCtx {
    tx: mpsc::UnboundedSender<String>,
    id: String,
    model_name: String,
    created: u64,
    include_usage: bool,
    prompt_tokens: usize,
    mode: StreamMode,
}

impl StreamCtx {
    fn send_raw(&self, chunk: String) -> bool {
        self.tx.send(chunk).is_ok()
    }

    fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    fn send_chat_delta(&self, delta: Value, finish_reason: Option<&str>) -> bool {
        self.send_raw(build_chunk(
            &self.id,
            &self.model_name,
            self.created,
            delta,
            finish_reason,
        ))
    }

    fn send_anthropic_event(&self, event: &str, payload: Value) -> bool {
        self.send_raw(format!("event: {event}\n{}", sse_data(&payload)))
    }

    fn close_anthropic_block(&self, st: &mut AnthropicStreamState) -> bool {
        let Some(block) = st.open_block.take() else {
            return true;
        };
        match block {
            AnthropicOpenBlock::Thinking { index } => {
                if !self.send_anthropic_event(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "signature_delta", "signature": "baku2_sig"},
                    }),
                ) {
                    return false;
                }
                self.send_anthropic_event(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": index}),
                )
            }
            AnthropicOpenBlock::Text { index } => self.send_anthropic_event(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            ),
        }
    }

    fn send_start(&self) -> bool {
        match &self.mode {
            StreamMode::ChatCompletions => {
                self.send_chat_delta(json!({"role": "assistant"}), None)
            }
            StreamMode::AnthropicMessages(_) => self.send_anthropic_event(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": self.id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": self.model_name,
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": self.prompt_tokens,
                            "output_tokens": 0,
                        },
                    },
                }),
            ),
            StreamMode::Responses(state) => {
                let mut st = state.lock().unwrap();
                let created = build_responses_progress_object(
                    &self.id,
                    self.created,
                    &self.model_name,
                );
                let in_progress = build_responses_progress_object(
                    &self.id,
                    self.created,
                    &self.model_name,
                );
                if !self.send_responses_event(
                    &mut st,
                    "response.created",
                    json!({"response": created}),
                ) {
                    return false;
                }
                self.send_responses_event(
                    &mut st,
                    "response.in_progress",
                    json!({"response": in_progress}),
                )
            }
        }
    }

    fn send_responses_event(
        &self,
        st: &mut ResponsesStreamState,
        event_type: &str,
        mut fields: Value,
    ) -> bool {
        let seq = st.seq;
        st.seq += 1;
        if let Some(obj) = fields.as_object_mut() {
            obj.insert("type".to_string(), json!(event_type));
            obj.insert("sequence_number".to_string(), json!(seq));
        }
        let chunk = format!("event: {event_type}\n{}", sse_data(&fields));
        self.send_raw(chunk)
    }

    fn send_reasoning(&self, delta: &str) -> bool {
        match &self.mode {
            StreamMode::ChatCompletions => {
                self.send_chat_delta(json!({"reasoning_content": delta}), None)
            }
            StreamMode::AnthropicMessages(state) => {
                let mut st = state.lock().unwrap();
                let index = match st.open_block {
                    Some(AnthropicOpenBlock::Thinking { index }) => index,
                    _ => {
                        if !self.close_anthropic_block(&mut st) {
                            return false;
                        }
                        let index = st.next_block_index;
                        st.next_block_index += 1;
                        st.open_block = Some(AnthropicOpenBlock::Thinking { index });
                        if !self.send_anthropic_event(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": index,
                                "content_block": {"type": "thinking", "thinking": ""},
                            }),
                        ) {
                            return false;
                        }
                        index
                    }
                };
                self.send_anthropic_event(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "thinking_delta", "thinking": delta},
                    }),
                )
            }
            StreamMode::Responses(state) => {
                let mut st = state.lock().unwrap();
                if st.reasoning.is_none() {
                    if !self.close_responses_message(&mut st) {
                        return false;
                    }
                    let output_index = st.next_output_index;
                    st.next_output_index += 1;
                    let item_id = reasoning_item_id(&self.id);
                    st.reasoning = Some(OpenReasoningItem {
                        item_id: item_id.clone(),
                        output_index,
                        text: String::new(),
                    });
                    let item = json!({
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    });
                    if !self.send_responses_event(
                        &mut st,
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": item}),
                    ) {
                        return false;
                    }
                    if !self.send_responses_event(
                        &mut st,
                        "response.reasoning_summary_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "summary_index": 0,
                            "part": {"type": "summary_text", "text": ""},
                        }),
                    ) {
                        return false;
                    }
                }
                let (item_id, output_index) = {
                    let r = st.reasoning.as_mut().unwrap();
                    r.text.push_str(delta);
                    (r.item_id.clone(), r.output_index)
                };
                self.send_responses_event(
                    &mut st,
                    "response.reasoning_summary_text.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "delta": delta,
                    }),
                )
            }
        }
    }

    fn open_responses_message(&self, st: &mut ResponsesStreamState) -> bool {
        let output_index = st.next_output_index;
        st.next_output_index += 1;
        let item_id = message_item_id(&self.id);
        st.message = Some(OpenMessageItem {
            item_id: item_id.clone(),
            output_index,
            text: String::new(),
        });
        st.message_ever_opened = true;
        let item = json!({
            "id": item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        });
        if !self.send_responses_event(
            st,
            "response.output_item.added",
            json!({"output_index": output_index, "item": item}),
        ) {
            return false;
        }
        self.send_responses_event(
            st,
            "response.content_part.added",
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            }),
        )
    }

    fn send_content(&self, delta: &str) -> bool {
        match &self.mode {
            StreamMode::ChatCompletions => {
                self.send_chat_delta(json!({"content": delta}), None)
            }
            StreamMode::AnthropicMessages(state) => {
                let mut st = state.lock().unwrap();
                let index = match st.open_block {
                    Some(AnthropicOpenBlock::Text { index }) => index,
                    _ => {
                        if !self.close_anthropic_block(&mut st) {
                            return false;
                        }
                        let index = st.next_block_index;
                        st.next_block_index += 1;
                        st.open_block = Some(AnthropicOpenBlock::Text { index });
                        if !self.send_anthropic_event(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": index,
                                "content_block": {"type": "text", "text": ""},
                            }),
                        ) {
                            return false;
                        }
                        index
                    }
                };
                self.send_anthropic_event(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": delta},
                    }),
                )
            }
            StreamMode::Responses(state) => {
                let mut st = state.lock().unwrap();
                if st.message.is_none() {
                    if !self.close_responses_reasoning(&mut st) {
                        return false;
                    }
                    if !self.open_responses_message(&mut st) {
                        return false;
                    }
                }
                let (item_id, output_index) = {
                    let m = st.message.as_mut().unwrap();
                    m.text.push_str(delta);
                    (m.item_id.clone(), m.output_index)
                };
                self.send_responses_event(
                    &mut st,
                    "response.output_text.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": delta,
                    }),
                )
            }
        }
    }

    fn send_tool_call(&self, idx: usize, tc: &ParsedToolCall) -> bool {
        match &self.mode {
            StreamMode::AnthropicMessages(state) => {
                let mut st = state.lock().unwrap();
                if !self.close_anthropic_block(&mut st) {
                    return false;
                }
                let index = st.next_block_index;
                st.next_block_index += 1;
                if !self.send_anthropic_event(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {},
                        },
                    }),
                ) {
                    return false;
                }
                if !self.send_anthropic_event(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc.arguments,
                        },
                    }),
                ) {
                    return false;
                }
                self.send_anthropic_event(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": index}),
                )
            }
            StreamMode::ChatCompletions => self.send_chat_delta(
                json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    }]
                }),
                None,
            ),
            StreamMode::Responses(state) => {
                let mut st = state.lock().unwrap();
                if !self.close_responses_reasoning(&mut st) {
                    return false;
                }
                if !self.close_responses_message(&mut st) {
                    return false;
                }
                let output_index = st.next_output_index;
                st.next_output_index += 1;
                let item_id = function_call_item_id(&self.id, idx);
                if !self.send_responses_event(
                    &mut st,
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": "",
                        },
                    }),
                ) {
                    return false;
                }
                if !self.send_responses_event(
                    &mut st,
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": tc.arguments,
                    }),
                ) {
                    return false;
                }
                if !self.send_responses_event(
                    &mut st,
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": tc.arguments,
                    }),
                ) {
                    return false;
                }
                let item = build_function_call_output_item(&item_id, tc);
                self.send_responses_event(
                    &mut st,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                )
            }
        }
    }

    fn close_responses_reasoning(&self, st: &mut ResponsesStreamState) -> bool {
        let Some(r) = st.reasoning.take() else {
            return true;
        };
        if !self.send_responses_event(
            st,
            "response.reasoning_summary_text.done",
            json!({
                "item_id": r.item_id,
                "output_index": r.output_index,
                "summary_index": 0,
                "text": r.text,
            }),
        ) {
            return false;
        }
        if !self.send_responses_event(
            st,
            "response.reasoning_summary_part.done",
            json!({
                "item_id": r.item_id,
                "output_index": r.output_index,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": r.text},
            }),
        ) {
            return false;
        }
        let item = build_reasoning_output_item(&r.item_id, &r.text);
        self.send_responses_event(
            st,
            "response.output_item.done",
            json!({"output_index": r.output_index, "item": item}),
        )
    }

    fn close_responses_message(&self, st: &mut ResponsesStreamState) -> bool {
        let Some(m) = st.message.take() else {
            return true;
        };
        if !self.send_responses_event(
            st,
            "response.output_text.done",
            json!({
                "item_id": m.item_id,
                "output_index": m.output_index,
                "content_index": 0,
                "text": m.text,
            }),
        ) {
            return false;
        }
        if !self.send_responses_event(
            st,
            "response.content_part.done",
            json!({
                "item_id": m.item_id,
                "output_index": m.output_index,
                "content_index": 0,
                "part": {
                    "type": "output_text",
                    "text": m.text,
                    "annotations": [],
                },
            }),
        ) {
            return false;
        }
        let item = build_message_output_item(&m.item_id, &m.text);
        self.send_responses_event(
            st,
            "response.output_item.done",
            json!({"output_index": m.output_index, "item": item}),
        )
    }

    fn send_finish(&self, result: &GenResult) -> bool {
        match &self.mode {
            StreamMode::AnthropicMessages(state) => {
                let mut st = state.lock().unwrap();
                if !self.close_anthropic_block(&mut st) {
                    return false;
                }
                let stop_reason = anthropic_stop_reason(result);
                if !self.send_anthropic_event(
                    "message_delta",
                    json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": null,
                        },
                        "usage": {
                            "output_tokens": result.completion_tokens,
                        },
                    }),
                ) {
                    return false;
                }
                self.send_anthropic_event("message_stop", json!({"type": "message_stop"}))
            }
            StreamMode::ChatCompletions => {
                if !self.send_chat_delta(json!({}), Some(result.finish_reason)) {
                    return false;
                }
                if self.include_usage
                    && !self.send_raw(build_usage_chunk(
                        &self.id,
                        &self.model_name,
                        self.created,
                        result.prompt_tokens,
                        result.completion_tokens,
                        result.cached_tokens,
                    ))
                {
                    return false;
                }
                self.send_raw("data: [DONE]\n\n".to_string())
            }
            StreamMode::Responses(state) => {
                let mut st = state.lock().unwrap();
                if !self.close_responses_reasoning(&mut st) {
                    return false;
                }
                if !self.close_responses_message(&mut st) {
                    return false;
                }
                if !st.message_ever_opened
                    && result.content.is_empty()
                    && result.tool_calls.is_empty()
                {
                    if !self.open_responses_message(&mut st) {
                        return false;
                    }
                    if !self.close_responses_message(&mut st) {
                        return false;
                    }
                }
                let response =
                    build_responses_object(&self.id, self.created, &self.model_name, result);
                self.send_responses_event(
                    &mut st,
                    "response.completed",
                    json!({"response": response}),
                )
            }
        }
    }

    fn send_error(&self, message: &str) {
        match &self.mode {
            StreamMode::AnthropicMessages(_) => {
                let _ = self.send_anthropic_event(
                    "error",
                    json!({
                        "type": "error",
                        "error": {"type": "api_error", "message": message},
                    }),
                );
            }
            StreamMode::ChatCompletions => {
                let event = sse_data(&json!({
                    "error": {"message": message, "type": "server_error"}
                }));
                let _ = self.send_raw(event);
                let _ = self.send_raw("data: [DONE]\n\n".to_string());
            }
            StreamMode::Responses(state) => {
                let mut st = state.lock().unwrap();
                let _ = self.send_responses_event(
                    &mut st,
                    "error",
                    json!({
                        "error": {"message": message, "type": "server_error"},
                        "message": message,
                    }),
                );
            }
        }
    }
}

struct GenOptions {
    max_tokens: usize,
    params: SamplingParams,
    stops: Vec<String>,
    tool_defs: Vec<ToolDefinition>,
    extract_reasoning: bool,
    prefilled_to_user: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FinishMode {
    Stop,
    Length,
    StopSequence,
}

struct GenResult {
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    finish_reason: &'static str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
}

struct Processor {
    stream: Option<StreamCtx>,
    stops: Vec<String>,
    reasoning: String,
    content_buf: String,
    tool_calls: Vec<ParsedToolCall>,
    next_tool_index: usize,
    content_sent: usize,
    stop_seq: bool,
    disconnected: bool,
}

impl Processor {
    fn new(stream: Option<StreamCtx>, stops: Vec<String>) -> Self {
        Self {
            stream,
            stops,
            reasoning: String::new(),
            content_buf: String::new(),
            tool_calls: Vec::new(),
            next_tool_index: 0,
            content_sent: 0,
            stop_seq: false,
            disconnected: false,
        }
    }

    /// Returns `false` when generation should stop (stop sequence detected or
    /// client disconnected).
    fn process_delta(&mut self, delta: ParsedDelta) -> bool {
        if self.disconnected {
            return false;
        }
        if !delta.reasoning.is_empty() {
            self.reasoning.push_str(&delta.reasoning);
            if let Some(sc) = &self.stream {
                if !sc.send_reasoning(&delta.reasoning) {
                    self.disconnected = true;
                    return false;
                }
            }
        }
        if !delta.content.is_empty() {
            self.content_buf.push_str(&delta.content);
            if self.stream.is_some() {
                if !self.emit_stream_content_safe() {
                    return false;
                }
            } else if earliest_stop(&self.content_buf, &self.stops).is_some() {
                self.stop_seq = true;
                return false;
            }
        }
        for tc in delta.tool_calls {
            if let Some(sc) = &self.stream {
                let idx = self.next_tool_index;
                self.next_tool_index += 1;
                if !sc.send_tool_call(idx, &tc) {
                    self.disconnected = true;
                    return false;
                }
            }
            self.tool_calls.push(tc);
        }
        true
    }

    fn emit_stream_content_safe(&mut self) -> bool {
        let Some(sc) = self.stream.clone() else {
            return true;
        };
        if self.stops.is_empty() {
            let start = self.content_sent;
            if self.content_buf.len() > start {
                let to_send = self.content_buf[start..].to_string();
                if !sc.send_content(&to_send) {
                    self.disconnected = true;
                    return false;
                }
                self.content_sent = self.content_buf.len();
            }
            return true;
        }
        if let Some(pos) = earliest_stop(&self.content_buf, &self.stops) {
            if pos > self.content_sent {
                let to_send = self.content_buf[self.content_sent..pos].to_string();
                if !sc.send_content(&to_send) {
                    self.disconnected = true;
                    return false;
                }
            }
            self.content_sent = pos;
            self.stop_seq = true;
            return false;
        }
        let safe = content_safe_end(&self.content_buf, &self.stops);
        if safe > self.content_sent {
            let to_send = self.content_buf[self.content_sent..safe].to_string();
            if !sc.send_content(&to_send) {
                self.disconnected = true;
                return false;
            }
            self.content_sent = safe;
        }
        true
    }

    /// Flush any withheld content tail after generation has finished normally.
    fn flush_stream_tail(&mut self) -> bool {
        if self.disconnected || self.stop_seq {
            return !self.disconnected;
        }
        let Some(sc) = self.stream.clone() else {
            return true;
        };
        let start = self.content_sent;
        if self.content_buf.len() > start {
            let to_send = self.content_buf[start..].to_string();
            if !sc.send_content(&to_send) {
                self.disconnected = true;
                return false;
            }
            self.content_sent = self.content_buf.len();
        }
        true
    }

    fn stream_closed(&self) -> bool {
        self.disconnected
            || self
                .stream
                .as_ref()
                .map(|sc| sc.is_closed())
                .unwrap_or(false)
    }

    fn final_content(&self) -> String {
        let mut content = self.content_buf.clone();
        if self.stop_seq {
            if let Some(pos) = earliest_stop(&content, &self.stops) {
                content.truncate(pos);
            }
        }
        content
    }
}

struct GenOutcome {
    result: GenResult,
    disconnected: bool,
}

struct IncomingJob {
    prompt_tokens: Vec<u32>,
    image_spans: Vec<(usize, usize, Vec<u16>)>,
    opts: GenOptions,
    stream: Option<StreamCtx>,
    done_tx: Option<oneshot::Sender<Result<GenOutcome>>>,
    stream_started: bool,
}

struct ActiveJob {
    slot: usize,
    prompt_tokens: Vec<u32>,
    image_spans: Vec<(usize, usize, Vec<u16>)>,
    cached_tokens: usize,
    opts: GenOptions,
    parser: MuseGlimmerParser,
    processor: Processor,
    sampler: Sampler,
    phase: JobPhase,
    generated_count: usize,
    draft_drafted: usize,
    draft_accepted: usize,
    finish_mode: FinishMode,
    t_prefill: Instant,
    prefill_secs: f64,
    t_decode: Option<Instant>,
    done_tx: Option<oneshot::Sender<Result<GenOutcome>>>,
    completed: bool,
    errored: bool,
    error: Option<anyhow::Error>,
}

enum JobPhase {
    Prefilling {
        offset: usize,
        inject_dflash: bool,
    },
    Decoding {
        pending_token: u32,
        pos: usize,
        pending_emitted: bool,
    },
}

fn fail_incoming_with(job: IncomingJob, err: anyhow::Error) {
    let message = format!("{err:#}");
    if let Some(stream) = job.stream {
        tracing::error!("request failed: {message}");
        stream.send_error(&message);
    } else if let Some(done_tx) = job.done_tx {
        let _ = done_tx.send(Err(err));
    } else {
        tracing::error!("request failed: {message}");
    }
}

fn finalize_job(mut job: ActiveJob, model: &mut MuseGlimmerModel) {
    let slot = job.slot;
    let prompt_len = job.prompt_tokens.len();
    let cached_tokens = job.cached_tokens;
    let completion_tokens = job.generated_count;
    let prefill_secs = job.prefill_secs;
    let decode_secs = job
        .t_decode
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or(0.0);
    let prefill_tok_s = if prefill_secs > 0.0 {
        prompt_len as f64 / prefill_secs
    } else {
        0.0
    };
    let decode_tok_s = completion_tokens as f64 / decode_secs.max(1e-9);
    let draft_acc = if job.draft_drafted > 0 {
        job.draft_accepted as f64 / job.draft_drafted as f64
    } else {
        0.0
    };
    let errored = job.errored;

    if errored {
        let err = job
            .error
            .take()
            .unwrap_or_else(|| anyhow!("generation failed"));
        let message = format!("{err:#}");
        tracing::error!(slot, error = %message, "chat completion failed");
        if let Some(stream) = job.processor.stream.as_ref() {
            stream.send_error(&message);
        } else if let Some(done_tx) = job.done_tx.take() {
            let _ = done_tx.send(Err(err));
        }
        tracing::info!(
            slot,
            prompt_tokens = prompt_len,
            cached_tokens,
            completion_tokens,
            prefill_tok_s,
            decode_tok_s,
            draft_acc,
            finish_reason = "error",
            "chat completion finished"
        );
        if let Err(e) = model.release_slot(slot, false) {
            tracing::error!(slot, "release_slot failed: {e:#}");
        }
        return;
    }

    if job.processor.stream_closed() {
        job.processor.disconnected = true;
    }
    if !job.processor.stop_seq && !job.processor.disconnected {
        let tail = job.parser.finish();
        if !job.processor.process_delta(tail) && job.processor.stop_seq {
            job.finish_mode = FinishMode::StopSequence;
        }
    }
    if !job.processor.stop_seq && !job.processor.disconnected {
        let _ = job.processor.flush_stream_tail();
    }

    let has_tool_calls = job.parser.has_tool_calls() || !job.processor.tool_calls.is_empty();
    let finish_reason: &'static str = match job.finish_mode {
        FinishMode::Length => "length",
        FinishMode::StopSequence => "stop",
        FinishMode::Stop => {
            if has_tool_calls {
                "tool_calls"
            } else {
                "stop"
            }
        }
    };
    let disconnected = job.processor.disconnected;
    let content = job.processor.final_content();
    let reasoning = std::mem::take(&mut job.processor.reasoning);
    let tool_calls = std::mem::take(&mut job.processor.tool_calls);
    let outcome = GenOutcome {
        result: GenResult {
            reasoning,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens: prompt_len,
            cached_tokens,
            completion_tokens,
        },
        disconnected,
    };
    if let Some(stream) = job.processor.stream.as_ref() {
        if !outcome.disconnected {
            let _ = stream.send_finish(&outcome.result);
        }
    } else if let Some(done_tx) = job.done_tx.take() {
        let _ = done_tx.send(Ok(outcome));
    }
    tracing::info!(
        slot,
        prompt_tokens = prompt_len,
        cached_tokens,
        completion_tokens,
        prefill_tok_s,
        decode_tok_s,
        draft_acc,
        finish_reason,
        "chat completion finished"
    );
    if let Err(e) = model.release_slot(slot, true) {
        tracing::error!(slot, "release_slot failed: {e:#}");
    }
}

fn finalize_finished_jobs(active: &mut Vec<ActiveJob>, model: &mut MuseGlimmerModel) {
    let mut idx = 0usize;
    while idx < active.len() {
        let should_finalize = active[idx].completed
            || active[idx].errored
            || active[idx].processor.stream_closed();
        if should_finalize {
            let job = active.remove(idx);
            finalize_job(job, model);
        } else {
            idx += 1;
        }
    }
}

/// Emit the pending decoding token if it has not been emitted yet.
/// Returns true when the job is finished/disconnected and must not run GPU work.
fn ensure_pending_emitted(
    job: &mut ActiveJob,
    tokenizer: &BpeTokenizer,
    eos: u32,
    eot: u32,
    max_ctx: usize,
) -> bool {
    let (token, pos, already_emitted) = match &job.phase {
        JobPhase::Decoding {
            pending_token,
            pos,
            pending_emitted,
        } => (*pending_token, *pos, *pending_emitted),
        _ => return false,
    };
    if already_emitted {
        if job.completed || job.errored {
            return true;
        }
        if job.processor.stream_closed() {
            job.processor.disconnected = true;
            job.completed = true;
            return true;
        }
        return false;
    }
    if let JobPhase::Decoding { pending_emitted, .. } = &mut job.phase {
        *pending_emitted = true;
    }
    if job.completed || job.errored {
        return true;
    }
    if job.processor.stream_closed() {
        job.processor.disconnected = true;
        job.completed = true;
        return true;
    }
    if job.generated_count >= job.opts.max_tokens {
        job.finish_mode = FinishMode::Length;
        job.completed = true;
        return true;
    }
    if token == eos || token == eot {
        job.finish_mode = FinishMode::Stop;
        job.completed = true;
        return true;
    }
    job.generated_count += 1;
    let delta = job.parser.push_token(token, tokenizer);
    if !job.processor.process_delta(delta) {
        if job.processor.stop_seq {
            job.finish_mode = FinishMode::StopSequence;
        }
        job.completed = true;
        return true;
    }
    if job.generated_count >= job.opts.max_tokens {
        job.finish_mode = FinishMode::Length;
        job.completed = true;
        return true;
    }
    if pos >= max_ctx {
        job.finish_mode = FinishMode::Length;
        job.completed = true;
        return true;
    }
    false
}

fn apply_speculative_result(
    job: &mut ActiveJob,
    res: SpecStepResult,
    tokenizer: &BpeTokenizer,
    eos: u32,
    eot: u32,
    max_ctx: usize,
) {
    job.draft_drafted += res.n_drafted;
    job.draft_accepted += res.n_accepted;
    let new_pos = match &mut job.phase {
        JobPhase::Decoding { pos, .. } => {
            *pos += 1 + res.n_accepted;
            *pos
        }
        _ => return,
    };
    let mut next_anchor: Option<u32> = None;
    let mut finished = false;
    for tok in res.tokens {
        if job.processor.stream_closed() {
            job.processor.disconnected = true;
            finished = true;
            break;
        }
        if tok == eos || tok == eot {
            job.finish_mode = FinishMode::Stop;
            finished = true;
            break;
        }
        if job.generated_count >= job.opts.max_tokens {
            job.finish_mode = FinishMode::Length;
            finished = true;
            break;
        }
        job.generated_count += 1;
        let delta = job.parser.push_token(tok, tokenizer);
        if !job.processor.process_delta(delta) {
            if job.processor.stop_seq {
                job.finish_mode = FinishMode::StopSequence;
            }
            finished = true;
            break;
        }
        next_anchor = Some(tok);
        if job.generated_count >= job.opts.max_tokens {
            job.finish_mode = FinishMode::Length;
            finished = true;
            break;
        }
    }
    if finished || job.processor.disconnected {
        job.completed = true;
        return;
    }
    match next_anchor {
        Some(tok) => {
            if let JobPhase::Decoding {
                pending_token,
                pending_emitted,
                ..
            } = &mut job.phase
            {
                *pending_token = tok;
                *pending_emitted = true;
            }
            if new_pos >= max_ctx {
                job.finish_mode = FinishMode::Length;
                job.completed = true;
            }
        }
        None => {
            job.finish_mode = FinishMode::Length;
            job.completed = true;
        }
    }
}

/// Run ONE batched decode step across all eligible Decoding jobs (optionally
/// excluding a slot that just transitioned from prefill in this same step).
fn run_batched_decode(
    model: &mut MuseGlimmerModel,
    active: &mut Vec<ActiveJob>,
    tokenizer: &BpeTokenizer,
    eos: u32,
    eot: u32,
    max_ctx: usize,
    exclude_slot: Option<usize>,
) {
    for job in active.iter_mut() {
        if exclude_slot == Some(job.slot) {
            continue;
        }
        if !matches!(&job.phase, JobPhase::Decoding { .. }) {
            continue;
        }
        if job.completed || job.errored {
            continue;
        }
        if job.processor.stream_closed() {
            job.processor.disconnected = true;
            job.completed = true;
            continue;
        }
        if ensure_pending_emitted(job, tokenizer, eos, eot, max_ctx) {
            continue;
        }
        if job.generated_count >= job.opts.max_tokens {
            job.finish_mode = FinishMode::Length;
            job.completed = true;
            continue;
        }
        if let JobPhase::Decoding { pos, .. } = &job.phase {
            if *pos >= max_ctx {
                job.finish_mode = FinishMode::Length;
                job.completed = true;
            }
        }
    }

    let mut selected: Vec<&mut ActiveJob> = active
        .iter_mut()
        .filter_map(|job| {
            let ok = exclude_slot != Some(job.slot)
                && !job.completed
                && !job.errored
                && !job.processor.stream_closed()
                && matches!(
                    &job.phase,
                    JobPhase::Decoding {
                        pending_emitted: true,
                        ..
                    }
                );
            if ok {
                Some(job)
            } else {
                None
            }
        })
        .collect();
    if selected.is_empty() {
        return;
    }

    let mut slot_ids = Vec::with_capacity(selected.len());
    let mut tokens = Vec::with_capacity(selected.len());
    let mut positions = Vec::with_capacity(selected.len());
    for job in selected.iter() {
        if let JobPhase::Decoding {
            pending_token, pos, ..
        } = &job.phase
        {
            slot_ids.push(job.slot);
            tokens.push(*pending_token);
            positions.push(*pos);
        }
    }
    let result = {
        let mut samplers: Vec<&mut Sampler> = Vec::with_capacity(selected.len());
        for job in selected.iter_mut() {
            let job: &mut ActiveJob = job;
            samplers.push(&mut job.sampler);
        }
        model.decode_batch_slots(&slot_ids, &tokens, &positions, &mut samplers)
    };
    let n_selected = selected.len();

    match result {
        Err(e) => {
            if let Some(job) = selected.last_mut() {
                job.errored = true;
                job.error = Some(e.context("decode_batch_slots failed"));
            }
        }
        Ok(next_tokens) => {
            if next_tokens.len() != n_selected {
                if let Some(job) = selected.last_mut() {
                    job.errored = true;
                    job.error = Some(anyhow!(
                        "decode_batch_slots returned {} tokens for {} slots",
                        next_tokens.len(),
                        n_selected
                    ));
                }
                return;
            }
            for (job, next_tok) in selected.into_iter().zip(next_tokens.into_iter()) {
                if let JobPhase::Decoding {
                    pending_token,
                    pos,
                    pending_emitted,
                } = &mut job.phase
                {
                    *pos += 1;
                    *pending_token = next_tok;
                    *pending_emitted = false;
                }
                let _ = ensure_pending_emitted(job, tokenizer, eos, eot, max_ctx);
            }
        }
    }
}

fn run_scheduler(
    mut model: MuseGlimmerModel,
    tokenizer: Arc<BpeTokenizer>,
    max_ctx: usize,
    draft_n: usize,
    parallel: usize,
    mut job_rx: mpsc::UnboundedReceiver<IncomingJob>,
) {
    let eos = tokenizer.eos_id();
    let eot = tokenizer.eot_id();
    let mut pending: VecDeque<IncomingJob> = VecDeque::new();
    let mut active: Vec<ActiveJob> = Vec::new();
    let mut prefill_rr: usize = 0;
    let mut rx_closed = false;

    loop {
        // 1. Receive incoming jobs. Block only when there is no active work.
        if active.is_empty() && pending.is_empty() {
            if rx_closed {
                break;
            }
            match job_rx.blocking_recv() {
                Some(job) => pending.push_back(job),
                None => break,
            }
        } else {
            loop {
                match job_rx.try_recv() {
                    Ok(job) => pending.push_back(job),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        rx_closed = true;
                        break;
                    }
                }
            }
        }
        if rx_closed {
            while let Some(job) = pending.pop_front() {
                fail_incoming_with(job, anyhow!("server shutting down"));
            }
        }

        // 2. Admit pending jobs while active slots are available.
        if !rx_closed {
            while active.len() < parallel {
                let Some(job) = pending.pop_front() else {
                    break;
                };
                let IncomingJob {
                    prompt_tokens,
                    image_spans,
                    opts,
                    stream,
                    done_tx,
                    stream_started,
                } = job;
                let Some(slot) = model.acquire_slot_for_prompt(&prompt_tokens) else {
                    let job = IncomingJob {
                        prompt_tokens,
                        image_spans,
                        opts,
                        stream,
                        done_tx,
                        stream_started,
                    };
                    if active.is_empty() {
                        fail_incoming_with(
                            job,
                            anyhow!("no free KV slot available for request"),
                        );
                        continue;
                    }
                    pending.push_front(job);
                    break;
                };
                let mut stream_started = stream_started;
                if let Some(sc) = stream.as_ref() {
                    if !stream_started {
                        if !sc.send_start() {
                            let _ = model.release_slot(slot, false);
                            continue;
                        }
                        stream_started = true;
                    } else if sc.is_closed() {
                        let _ = model.release_slot(slot, false);
                        continue;
                    }
                }
                let enable_dflash = model.has_dflash2()
                    && draft_n > 0
                    && active.is_empty()
                    && pending.is_empty();
                let has_images = !image_spans.is_empty();
                match model.begin_slot_prefill_multimodal(
                    slot,
                    &prompt_tokens,
                    has_images,
                    enable_dflash,
                ) {
                    Ok(Some(cached)) => {
                        let parser = MuseGlimmerParser::new(
                            &opts.tool_defs,
                            opts.extract_reasoning,
                            opts.prefilled_to_user,
                        );
                        let processor = Processor::new(stream, opts.stops.clone());
                        let sampler = Sampler::new(opts.params.clone());
                        let prompt_len = prompt_tokens.len();
                        tracing::info!(
                            slot,
                            prompt_tokens = prompt_len,
                            cached_tokens = cached,
                            has_images,
                            enable_dflash,
                            "admitted request to slot"
                        );
                        active.push(ActiveJob {
                            slot,
                            prompt_tokens,
                            image_spans,
                            cached_tokens: cached,
                            opts,
                            parser,
                            processor,
                            sampler,
                            phase: JobPhase::Prefilling {
                                offset: cached,
                                inject_dflash: enable_dflash,
                            },
                            generated_count: 0,
                            draft_drafted: 0,
                            draft_accepted: 0,
                            finish_mode: FinishMode::Stop,
                            t_prefill: Instant::now(),
                            prefill_secs: 0.0,
                            t_decode: None,
                            done_tx,
                            completed: false,
                            errored: false,
                            error: None,
                        });
                    }
                    Ok(None) => {
                        let _ = model.release_slot(slot, false);
                        let job = IncomingJob {
                            prompt_tokens,
                            image_spans,
                            opts,
                            stream,
                            done_tx,
                            stream_started,
                        };
                        let err = anyhow!(
                            "KV page pool is full: prompt is too large for available unified KV pages"
                        );
                        if active.is_empty() {
                            fail_incoming_with(job, err);
                        } else {
                            pending.push_front(job);
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = model.release_slot(slot, false);
                        let job = IncomingJob {
                            prompt_tokens,
                            image_spans,
                            opts,
                            stream,
                            done_tx,
                            stream_started,
                        };
                        fail_incoming_with(job, e.context("begin_slot_prefill failed"));
                    }
                }
            }
        }

        if active.is_empty() {
            if rx_closed {
                break;
            }
            if let Some(job) = pending.pop_front() {
                fail_incoming_with(
                    job,
                    anyhow!("unable to admit request: no KV slot or page available"),
                );
            }
            continue;
        }

        // 3. Release disconnected streaming jobs before doing any GPU work.
        finalize_finished_jobs(&mut active, &mut model);
        if active.is_empty() {
            continue;
        }

        // 4. Execute ONE GPU step.
        let fast_spec = active.len() == 1
            && matches!(&active[0].phase, JobPhase::Decoding { .. })
            && pending.is_empty()
            && model.has_dflash2()
            && draft_n > 0;

        if fast_spec {
            let finished = ensure_pending_emitted(
                &mut active[0],
                &tokenizer,
                eos,
                eot,
                max_ctx,
            );
            if !finished
                && !active[0].completed
                && !active[0].errored
                && !active[0].processor.stream_closed()
            {
                let (anchor, pos) = match &active[0].phase {
                    JobPhase::Decoding {
                        pending_token, pos, ..
                    } => (*pending_token, *pos),
                    _ => (0u32, max_ctx),
                };
                if active[0].generated_count >= active[0].opts.max_tokens {
                    active[0].finish_mode = FinishMode::Length;
                    active[0].completed = true;
                } else if pos >= max_ctx {
                    active[0].finish_mode = FinishMode::Length;
                    active[0].completed = true;
                } else if model.slot_can_speculate(active[0].slot, pos) {
                    let slot = active[0].slot;
                    let greedy = !(active[0].opts.params.temperature > 0.0);
                    let spec_res = if greedy {
                        model.decode_speculative_step_slot(slot, anchor, pos, draft_n)
                    } else {
                        let job = &mut active[0];
                        model.decode_speculative_step_sampled_slot(
                            slot,
                            anchor,
                            pos,
                            draft_n,
                            &mut job.sampler,
                        )
                    };
                    match spec_res {
                        Ok(res) => apply_speculative_result(
                            &mut active[0],
                            res,
                            &tokenizer,
                            eos,
                            eot,
                            max_ctx,
                        ),
                        Err(e) => {
                            active[0].errored = true;
                            active[0].error = Some(e.context("speculative decode failed"));
                        }
                    }
                } else {
                    run_batched_decode(
                        &mut model,
                        &mut active,
                        &tokenizer,
                        eos,
                        eot,
                        max_ctx,
                        None,
                    );
                }
            }
        } else {
            // Case 2: one chunk from a round-robin prefilling slot.
            let n_active = active.len();
            let mut chosen_idx: Option<usize> = None;
            for off in 0..n_active {
                let idx = (prefill_rr % n_active + off) % n_active;
                if !active[idx].completed
                    && !active[idx].errored
                    && matches!(&active[idx].phase, JobPhase::Prefilling { .. })
                {
                    chosen_idx = Some(idx);
                    break;
                }
            }
            if let Some(idx) = chosen_idx {
                prefill_rr = (idx + 1) % n_active;
                let slot = active[idx].slot;
                let (offset, inject_dflash) = match &active[idx].phase {
                    JobPhase::Prefilling {
                        offset,
                        inject_dflash,
                    } => (*offset, *inject_dflash),
                    _ => (0usize, false),
                };
                let chunk_result = model.prefill_slot_chunk_multimodal(
                    slot,
                    &active[idx].prompt_tokens,
                    &active[idx].image_spans,
                    offset,
                    inject_dflash,
                );
                let mut just_finished_slot = None;
                match chunk_result {
                    Ok((_new_offset, Some(logits))) => {
                        just_finished_slot = Some(slot);
                        let job = &mut active[idx];
                        job.prefill_secs = job.t_prefill.elapsed().as_secs_f64();
                        job.t_decode = Some(Instant::now());
                        let first = job.sampler.sample(&logits);
                        let prompt_len = job.prompt_tokens.len();
                        job.phase = JobPhase::Decoding {
                            pending_token: first,
                            pos: prompt_len,
                            pending_emitted: false,
                        };
                        let _ = ensure_pending_emitted(
                            job,
                            &tokenizer,
                            eos,
                            eot,
                            max_ctx,
                        );
                    }
                    Ok((new_offset, None)) => {
                        let job = &mut active[idx];
                        if new_offset <= offset {
                            job.errored = true;
                            job.error = Some(anyhow!(
                                "prefill_slot_chunk made no progress at offset {offset}"
                            ));
                        } else if let JobPhase::Prefilling { offset, .. } = &mut job.phase {
                            *offset = new_offset;
                        }
                    }
                    Err(e) => {
                        just_finished_slot = Some(slot);
                        let job = &mut active[idx];
                        job.errored = true;
                        job.error = Some(e.context("prefill_slot_chunk failed"));
                    }
                }
                // Also advance already-decoding jobs one batched step so their
                // streaming clients keep receiving tokens during this prefill.
                run_batched_decode(
                    &mut model,
                    &mut active,
                    &tokenizer,
                    eos,
                    eot,
                    max_ctx,
                    just_finished_slot,
                );
            } else {
                // Case 3: all active jobs are decoding.
                run_batched_decode(
                    &mut model,
                    &mut active,
                    &tokenizer,
                    eos,
                    eot,
                    max_ctx,
                    None,
                );
            }
        }

        // 5. Finish and release completed/disconnected/errored jobs.
        finalize_finished_jobs(&mut active, &mut model);
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.alias,
        "max_ctx": state.max_ctx,
        "parallel": state.parallel,
        "vision": state.vision.is_some(),
    }))
}

async fn prepare_muse_prompt_tokens(
    state: &Arc<AppState>,
    prompt: &str,
    raw_images: Vec<Vec<u8>>,
) -> Result<(Vec<u32>, Vec<(usize, usize, Vec<u16>)>), ApiError> {
    if raw_images.is_empty() {
        let prompt_tokens = state.tokenizer.encode(prompt, false);
        if prompt_tokens.is_empty() {
            return Err(ApiError::bad_request("encoded prompt is empty"));
        }
        if prompt_tokens.len() >= state.max_ctx {
            return Err(ApiError::bad_request(format!(
                "prompt ({} tokens) exceeds maximum context length {}",
                prompt_tokens.len(),
                state.max_ctx
            )));
        }
        return Ok((prompt_tokens, Vec::new()));
    }
    let Some(vision_arc) = state.vision.as_ref().map(Arc::clone) else {
        return Err(ApiError::bad_request(VISION_NOT_LOADED_ERROR));
    };
    let tok = Arc::clone(&state.tokenizer);
    let prompt_owned = prompt.to_string();
    let n_images = raw_images.len();
    let (mm, vision_ms) = tokio::task::spawn_blocking(
        move || -> Result<(baku2::chat_template::MuseMultimodalPrompt, f64)> {
            let mut vision = vision_arc
                .lock()
                .map_err(|_| anyhow!("Muse vision encoder mutex poisoned"))?;
            let t0 = Instant::now();
            let mm = build_muse_multimodal_prompt(&tok, &mut vision, &prompt_owned, &raw_images)?;
            Ok((mm, t0.elapsed().as_secs_f64() * 1000.0))
        },
    )
    .await
    .map_err(|e| ApiError::internal(format!("vision encode task panicked: {e}")))?
    .map_err(|e| ApiError::bad_request(format!("vision encode failed: {e:#}")))?;
    let img_tokens: usize = mm.image_spans.iter().map(|(_, n, _)| *n).sum();
    tracing::info!(
        vision_ms,
        img_tokens,
        n_images,
        prompt_tokens = mm.tokens.len(),
        "Muse Glimmer multimodal prompt encoded"
    );
    if mm.tokens.is_empty() {
        return Err(ApiError::bad_request("encoded prompt is empty"));
    }
    if mm.tokens.len() >= state.max_ctx {
        return Err(ApiError::bad_request(format!(
            "prompt ({} tokens) exceeds maximum context length {}",
            mm.tokens.len(),
            state.max_ctx
        )));
    }
    Ok((mm.tokens, mm.image_spans))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.alias,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "baku2",
        }],
    }))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    if state.max_ctx == 0 {
        return Err(ApiError::internal("server max_ctx is zero"));
    }

    let ChatCompletionRequest {
        model,
        messages,
        stream,
        stream_options,
        max_tokens,
        max_completion_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stop,
        tools,
        tool_choice,
        reasoning_effort,
        response_format,
    } = req;

    let tool_defs = parse_tool_definitions(tools.as_ref(), tool_choice.as_ref());
    let response_format_schema = parse_response_format_schema(response_format.as_ref());
    let effort = match reasoning_effort.as_deref() {
        Some(raw) => normalize_reasoning_effort(raw).ok_or_else(|| {
            ApiError::bad_request(format!(
                "invalid reasoning_effort '{raw}' (expected none|low|medium|high|xhigh)"
            ))
        })?,
        None => state.default_reasoning_effort.clone(),
    };
    let prompt_opts = PromptOptions {
        reasoning_effort: Some(effort.clone()),
        response_format_schema,
        add_generation_prompt: true,
        current_date: None,
    };
    let (chat_msgs, raw_images) =
        chat_messages_to_inputs(messages).map_err(ApiError::bad_request)?;
    let bos = bos_token_string(&state.tokenizer);
    let prompt = render_muse_glimmer_prompt(&bos, &chat_msgs, &tool_defs, &prompt_opts);
    let (prompt_tokens, image_spans) =
        prepare_muse_prompt_tokens(&state, &prompt, raw_images).await?;

    let available = state.max_ctx - prompt_tokens.len();
    let requested_max = max_tokens
        .or(max_completion_tokens)
        .unwrap_or(state.default_max_tokens);
    let max_tokens = requested_max.clamp(1, available);

    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: temperature.unwrap_or(state.default_temperature),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        seed: seed.unwrap_or(default_seed),
    };
    let stops = stop.map(Stop::into_vec).unwrap_or_default();
    let model_name = model.unwrap_or_else(|| state.alias.clone());
    let id = new_completion_id();
    let created = unix_secs();

    let extract_reasoning = true;
    // When reasoning_effort == "none", the rendered prompt is prefilled with
    // `<|start|>assistant to=user<|message|>` so the parser starts in content.
    let prefilled_to_user = effort == "none";
    let gen_opts = GenOptions {
        max_tokens,
        params,
        stops,
        tool_defs,
        extract_reasoning,
        prefilled_to_user,
    };

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let include_usage = stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created,
            include_usage,
            prompt_tokens: prompt_tokens.len(),
            mode: StreamMode::ChatCompletions,
        };
        let job = IncomingJob {
            prompt_tokens,
            image_spans,
            opts: gen_opts,
            stream: Some(stream_ctx),
            done_tx: None,
            stream_started: false,
        };
        state
            .job_tx
            .send(job)
            .map_err(|_| ApiError::internal("scheduler thread is not running"))?;

        let stream = UnboundedReceiverStream::new(rx)
            .map(|chunk| Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk)));
        let body = Body::from_stream(stream);
        let mut response = Response::new(body);
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        Ok(response)
    } else {
        let (done_tx, done_rx) = oneshot::channel();
        let job = IncomingJob {
            prompt_tokens,
            image_spans,
            opts: gen_opts,
            stream: None,
            done_tx: Some(done_tx),
            stream_started: false,
        };
        state
            .job_tx
            .send(job)
            .map_err(|_| ApiError::internal("scheduler thread is not running"))?;
        let outcome = done_rx
            .await
            .map_err(|_| ApiError::internal("scheduler dropped request"))?
            .map_err(|e| ApiError::internal(format!("{e:#}")))?;
        let result = outcome.result;

        let mut message = json!({"role": "assistant"});
        let content_value = if result.content.is_empty() && !result.tool_calls.is_empty() {
            Value::Null
        } else {
            json!(result.content)
        };
        message["content"] = content_value;
        if !result.reasoning.is_empty() {
            message["reasoning_content"] = json!(result.reasoning);
        }
        if !result.tool_calls.is_empty() {
            let tool_calls: Vec<Value> = result
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            message["tool_calls"] = Value::Array(tool_calls);
        }

        let body = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }],
            "usage": usage_json(
                result.prompt_tokens,
                result.completion_tokens,
                result.cached_tokens,
            ),
        });
        Ok(Json(body).into_response())
    }
}

async fn responses_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ResponsesRequest>,
) -> Result<Response, ApiError> {
    if state.max_ctx == 0 {
        return Err(ApiError::internal("server max_ctx is zero"));
    }

    let ResponsesRequest {
        model,
        instructions,
        input,
        tools,
        tool_choice,
        max_output_tokens,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stream,
        reasoning,
        text,
    } = req;

    let (chat_msgs, raw_images) =
        parse_responses_messages(instructions.as_deref(), input.as_ref())
            .map_err(ApiError::bad_request)?;
    if chat_msgs.is_empty() {
        return Err(ApiError::bad_request("input must not be empty"));
    }
    let tool_defs = parse_tool_definitions(tools.as_ref(), tool_choice.as_ref());
    let response_format_schema = parse_responses_text_schema(text.as_ref());
    let req_effort = reasoning
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str);
    let effort = match req_effort {
        Some(raw) => normalize_reasoning_effort(raw).ok_or_else(|| {
            ApiError::bad_request(format!(
                "invalid reasoning.effort '{raw}' (expected none|low|medium|high|xhigh)"
            ))
        })?,
        None => state.default_reasoning_effort.clone(),
    };
    let prompt_opts = PromptOptions {
        reasoning_effort: Some(effort.clone()),
        response_format_schema,
        add_generation_prompt: true,
        current_date: None,
    };
    let bos = bos_token_string(&state.tokenizer);
    let prompt = render_muse_glimmer_prompt(&bos, &chat_msgs, &tool_defs, &prompt_opts);
    let (prompt_tokens, image_spans) =
        prepare_muse_prompt_tokens(&state, &prompt, raw_images).await?;

    let available = state.max_ctx - prompt_tokens.len();
    let requested_max = max_output_tokens
        .or(max_tokens)
        .unwrap_or(state.default_max_tokens);
    let max_tokens = requested_max.clamp(1, available);

    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: temperature.unwrap_or(state.default_temperature),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        seed: seed.unwrap_or(default_seed),
    };
    let model_name = model.unwrap_or_else(|| state.alias.clone());
    let id = new_response_id();
    let created = unix_secs();

    let gen_opts = GenOptions {
        max_tokens,
        params,
        stops: Vec::new(),
        tool_defs,
        extract_reasoning: true,
        prefilled_to_user: effort == "none",
    };

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created,
            include_usage: false,
            prompt_tokens: prompt_tokens.len(),
            mode: StreamMode::Responses(Arc::new(StdMutex::new(
                ResponsesStreamState::default(),
            ))),
        };
        let job = IncomingJob {
            prompt_tokens,
            image_spans,
            opts: gen_opts,
            stream: Some(stream_ctx),
            done_tx: None,
            stream_started: false,
        };
        state
            .job_tx
            .send(job)
            .map_err(|_| ApiError::internal("scheduler thread is not running"))?;

        let stream = UnboundedReceiverStream::new(rx)
            .map(|chunk| Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk)));
        let body = Body::from_stream(stream);
        let mut response = Response::new(body);
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        Ok(response)
    } else {
        let (done_tx, done_rx) = oneshot::channel();
        let job = IncomingJob {
            prompt_tokens,
            image_spans,
            opts: gen_opts,
            stream: None,
            done_tx: Some(done_tx),
            stream_started: false,
        };
        state
            .job_tx
            .send(job)
            .map_err(|_| ApiError::internal("scheduler thread is not running"))?;
        let outcome = done_rx
            .await
            .map_err(|_| ApiError::internal("scheduler dropped request"))?
            .map_err(|e| ApiError::internal(format!("{e:#}")))?;
        let body = build_responses_object(&id, created, &model_name, &outcome.result);
        Ok(Json(body).into_response())
    }
}

async fn anthropic_messages(
    State(state): State<Arc<AppState>>,
    body: Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Result<Response, AnthropicError> {
    let Json(req) = body.map_err(|e| {
        AnthropicError::bad_request(format!("invalid request body: {}", e.body_text()))
    })?;
    if state.max_ctx == 0 {
        return Err(AnthropicError::internal("server max_ctx is zero"));
    }
    let AnthropicMessagesRequest {
        model,
        max_tokens,
        stream,
        temperature,
        top_p,
        top_k,
        stop_sequences,
        system,
        messages,
        tools,
        thinking,
        output_config,
    } = req;
    if messages.is_empty() {
        return Err(AnthropicError::bad_request("messages must not be empty"));
    }
    let (chat_msgs, raw_images) = anthropic_messages_to_inputs(system.as_ref(), &messages)
        .map_err(AnthropicError::bad_request)?;
    let tool_defs = anthropic_tool_definitions(tools.as_ref());
    let effort = resolve_anthropic_effort(
        thinking.as_ref(),
        output_config.as_ref(),
        &state.default_reasoning_effort,
    )?;
    let prompt_opts = PromptOptions {
        reasoning_effort: Some(effort.clone()),
        response_format_schema: None,
        add_generation_prompt: true,
        current_date: None,
    };
    let bos = bos_token_string(&state.tokenizer);
    let prompt = render_muse_glimmer_prompt(&bos, &chat_msgs, &tool_defs, &prompt_opts);
    let (prompt_tokens, image_spans) = prepare_muse_prompt_tokens(&state, &prompt, raw_images)
        .await
        .map_err(AnthropicError::from)?;

    let available = state.max_ctx - prompt_tokens.len();
    let requested_max = max_tokens.unwrap_or(state.default_max_tokens);
    let max_tokens = requested_max.clamp(1, available);
    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: temperature.unwrap_or(state.default_temperature),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        seed: default_seed,
    };
    let model_name = model.unwrap_or_else(|| state.alias.clone());
    let id = new_anthropic_message_id();
    let gen_opts = GenOptions {
        max_tokens,
        params,
        stops: stop_sequences.unwrap_or_default(),
        tool_defs,
        extract_reasoning: true,
        prefilled_to_user: effort == "none",
    };

    if stream.unwrap_or(false) {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created: unix_secs(),
            include_usage: false,
            prompt_tokens: prompt_tokens.len(),
            mode: StreamMode::AnthropicMessages(Arc::new(StdMutex::new(
                AnthropicStreamState::default(),
            ))),
        };
        let job = IncomingJob {
            prompt_tokens,
            image_spans,
            opts: gen_opts,
            stream: Some(stream_ctx),
            done_tx: None,
            stream_started: false,
        };
        state
            .job_tx
            .send(job)
            .map_err(|_| AnthropicError::internal("scheduler thread is not running"))?;
        Ok(sse_response(rx))
    } else {
        let (done_tx, done_rx) = oneshot::channel();
        let job = IncomingJob {
            prompt_tokens,
            image_spans,
            opts: gen_opts,
            stream: None,
            done_tx: Some(done_tx),
            stream_started: false,
        };
        state
            .job_tx
            .send(job)
            .map_err(|_| AnthropicError::internal("scheduler thread is not running"))?;
        let outcome = done_rx
            .await
            .map_err(|_| AnthropicError::internal("scheduler dropped request"))?
            .map_err(|e| AnthropicError::internal(format!("{e:#}")))?;
        let body = build_anthropic_message(&id, &model_name, &outcome.result);
        Ok(Json(body).into_response())
    }
}

// ---------------------------------------------------------------------------
// Hy4.1-flash dedicated single-slot server path
// ---------------------------------------------------------------------------

struct Hy41AppState {
    model: Arc<StdMutex<Hy41Model>>,
    tokenizer: Arc<BpeTokenizer>,
    vision: Option<Arc<StdMutex<Hy41VisionEncoder>>>,
    max_ctx: usize,
    alias: String,
    default_max_tokens: usize,
    default_temperature: f32,
    default_reasoning_effort: String,
    gpu_moe_layers: usize,
    expert_cache_slots: usize,
    vram_bytes: usize,
    cpu_moe_bytes: usize,
    has_dfly: bool,
    draft_n: usize,
    dfly_conf: f32,
}

async fn prepare_hy41_prompt_tokens(
    state: &Arc<Hy41AppState>,
    prompt: &str,
    raw_images: Vec<Vec<u8>>,
) -> Result<(Vec<u32>, Option<MultimodalPrompt>), ApiError> {
    if raw_images.is_empty() {
        let prompt_tokens = state.tokenizer.encode(prompt, false);
        if prompt_tokens.is_empty() {
            return Err(ApiError::bad_request("encoded prompt is empty"));
        }
        if prompt_tokens.len() >= state.max_ctx {
            return Err(ApiError::bad_request(format!(
                "prompt ({} tokens) exceeds maximum context length {}",
                prompt_tokens.len(),
                state.max_ctx
            )));
        }
        return Ok((prompt_tokens, None));
    }
    let vision = state
        .vision
        .as_ref()
        .ok_or_else(|| ApiError::bad_request(VISION_NOT_LOADED_ERROR))?
        .clone();
    let tokenizer = Arc::clone(&state.tokenizer);
    let prompt_owned = prompt.to_string();
    let n_images = raw_images.len();
    let t0 = Instant::now();
    let mm = tokio::task::spawn_blocking(move || -> Result<MultimodalPrompt> {
        let mut v = vision
            .lock()
            .map_err(|_| anyhow!("Hy4.1 vision encoder mutex poisoned"))?;
        build_hy41_multimodal_prompt(&tokenizer, &mut v, &prompt_owned, &raw_images)
    })
    .await
    .map_err(|e| ApiError::internal(format!("vision blocking task failed: {e}")))?
    .map_err(|e| ApiError::bad_request(format!("image processing failed: {e:#}")))?;
    let vision_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let img_tokens: usize = mm.image_spans.iter().map(|s| s.1).sum();
    tracing::info!(
        vision_ms,
        img_tokens,
        n_images,
        prompt_tokens = mm.tokens.len(),
        "Hy4.1 multimodal prompt encoded"
    );
    if mm.tokens.is_empty() {
        return Err(ApiError::bad_request("encoded prompt is empty"));
    }
    if mm.tokens.len() >= state.max_ctx {
        return Err(ApiError::bad_request(format!(
            "prompt ({} tokens) exceeds maximum context length {}",
            mm.tokens.len(),
            state.max_ctx
        )));
    }
    let tokens = mm.tokens.clone();
    Ok((tokens, Some(mm)))
}

#[derive(Clone)]
struct Hy41GenOptions {
    max_tokens: usize,
    params: SamplingParams,
    stops: Vec<String>,
    tool_defs: Vec<ToolDefinition>,
    reasoning_effort: String,
}

fn hy41_parser_push(
    parser: &mut Hy41Parser,
    tokenizer: &BpeTokenizer,
    token: u32,
) -> ParsedDelta {
    let bytes = tokenizer.decode_token_bytes(token);
    let text = tokenizer.token_str(token).unwrap_or("");
    let is_special = tokenizer.is_special_token(token);
    parser.push_token(token, text, &bytes, is_special)
}

fn run_hy41_generation(
    state: &Hy41AppState,
    prompt_tokens: &[u32],
    mm_prompt: Option<&MultimodalPrompt>,
    opts: &Hy41GenOptions,
    stream: Option<StreamCtx>,
) -> Result<GenOutcome> {
    let mut processor = Processor::new(stream.clone(), opts.stops.clone());
    if let Some(sc) = &stream {
        if !sc.send_start() {
            return Ok(GenOutcome {
                result: GenResult {
                    reasoning: String::new(),
                    content: String::new(),
                    tool_calls: Vec::new(),
                    finish_reason: "stop",
                    prompt_tokens: prompt_tokens.len(),
                    cached_tokens: 0,
                    completion_tokens: 0,
                },
                disconnected: true,
            });
        }
    }
    let mut model = match state.model.lock() {
        Ok(m) => m,
        Err(_) => {
            let err = anyhow!("Hy4.1-flash model mutex poisoned");
            if let Some(sc) = &stream {
                sc.send_error(&format!("{err:#}"));
            }
            return Err(err);
        }
    };
    let prefill_res = if let Some(mm) = mm_prompt {
        model.prefill_multimodal(mm).map(|logits| (logits, 0usize))
    } else {
        model.prefill_with_prefix_cache(prompt_tokens)
    };
    let (mut logits, cached) = match prefill_res {
        Ok(v) => v,
        Err(e) => {
            drop(model);
            if let Some(sc) = &stream {
                sc.send_error(&format!("{e:#}"));
            }
            return Err(e);
        }
    };
    let mut parser = Hy41Parser::new(&opts.tool_defs, &opts.reasoning_effort);
    let mut sampler = Sampler::new(opts.params.clone());
    let eos = state.tokenizer.eos_id();
    let mut generated_count = 0usize;
    let mut finish_mode = FinishMode::Stop;
    let mut pos = prompt_tokens.len();
    let max_ctx = state.max_ctx;
    let use_spec = state.has_dfly && state.draft_n > 0;
    let mut spec_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    if use_spec {
        let first = sampler.sample(&logits);
        let mut anchor = first;
        let mut anchor_emitted = false;
        'spec: loop {
            if generated_count >= opts.max_tokens {
                finish_mode = FinishMode::Length;
                break;
            }
            if processor.stream_closed() {
                processor.disconnected = true;
                break;
            }
            if anchor == eos {
                finish_mode = FinishMode::Stop;
                break;
            }
            if !anchor_emitted {
                generated_count += 1;
                let delta = hy41_parser_push(&mut parser, &state.tokenizer, anchor);
                if !processor.process_delta(delta) {
                    if processor.stop_seq {
                        finish_mode = FinishMode::StopSequence;
                    }
                    break;
                }
                if processor.stream_closed() {
                    processor.disconnected = true;
                    break;
                }
                if generated_count >= opts.max_tokens {
                    finish_mode = FinishMode::Length;
                    break;
                }
                if pos >= max_ctx {
                    finish_mode = FinishMode::Length;
                    break;
                }
            }
            let res = match model.decode_speculative_step_sampled(
                anchor,
                pos,
                state.draft_n,
                state.dfly_conf,
                &mut sampler,
            ) {
                Ok(r) => r,
                Err(e) => {
                    drop(model);
                    if let Some(sc) = &stream {
                        sc.send_error(&format!("{e:#}"));
                    }
                    return Err(e);
                }
            };
            spec_steps += 1;
            total_drafted += res.n_drafted;
            total_accepted += res.n_accepted;
            pos += 1 + res.n_accepted;
            let mut stopped = false;
            let mut next_anchor = None;
            for &tok in &res.tokens {
                if tok == eos {
                    finish_mode = FinishMode::Stop;
                    stopped = true;
                    break;
                }
                generated_count += 1;
                let delta = hy41_parser_push(&mut parser, &state.tokenizer, tok);
                if !processor.process_delta(delta) {
                    if processor.stop_seq {
                        finish_mode = FinishMode::StopSequence;
                    }
                    stopped = true;
                    break;
                }
                if processor.stream_closed() {
                    processor.disconnected = true;
                    stopped = true;
                    break;
                }
                next_anchor = Some(tok);
                if generated_count >= opts.max_tokens {
                    finish_mode = FinishMode::Length;
                    stopped = true;
                    break;
                }
                if pos >= max_ctx {
                    finish_mode = FinishMode::Length;
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break 'spec;
            }
            match next_anchor {
                Some(tok) => {
                    anchor = tok;
                    anchor_emitted = true;
                }
                None => break 'spec,
            }
        }
        if spec_steps > 0 {
            let acceptance = if total_drafted > 0 {
                total_accepted as f64 / total_drafted as f64 * 100.0
            } else {
                0.0
            };
            let mean_len = 1.0 + total_accepted as f64 / spec_steps as f64;
            tracing::info!(
                "Hy4.1 draft acceptance: {:.1}% ({}/{}), mean len: {:.2}",
                acceptance,
                total_accepted,
                total_drafted,
                mean_len
            );
        }
    } else {
        loop {
            if generated_count >= opts.max_tokens {
                finish_mode = FinishMode::Length;
                break;
            }
            if processor.stream_closed() {
                processor.disconnected = true;
                break;
            }
            let next = sampler.sample(&logits);
            if next == eos {
                finish_mode = FinishMode::Stop;
                break;
            }
            generated_count += 1;
            let delta = hy41_parser_push(&mut parser, &state.tokenizer, next);
            if !processor.process_delta(delta) {
                if processor.stop_seq {
                    finish_mode = FinishMode::StopSequence;
                }
                break;
            }
            if processor.stream_closed() {
                processor.disconnected = true;
                break;
            }
            if generated_count >= opts.max_tokens {
                finish_mode = FinishMode::Length;
                break;
            }
            if pos >= max_ctx {
                finish_mode = FinishMode::Length;
                break;
            }
            logits = match model.decode_token(next, pos) {
                Ok(l) => l,
                Err(e) => {
                    drop(model);
                    if let Some(sc) = &stream {
                        sc.send_error(&format!("{e:#}"));
                    }
                    return Err(e);
                }
            };
            pos += 1;
        }
    }
    {
        let (hot_hits, hot_total) = model.hot_cache_stats();
        let hot_pct = if hot_total > 0 {
            hot_hits as f64 / hot_total as f64 * 100.0
        } else {
            0.0
        };
        let (eng_hits, eng_misses) = model.engram_cache_stats();
        let eng_total = eng_hits + eng_misses;
        let eng_pct = if eng_total > 0 {
            eng_hits as f64 / eng_total as f64 * 100.0
        } else {
            0.0
        };
        let tel = model.hot_cache_telemetry();
        let n_moe_layers = model
            .config()
            .n_layer
            .saturating_sub(model.config().n_layer_dense_lead)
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
        tracing::info!(
            hot_expert_hit_pct = hot_pct,
            engram_hit_pct = eng_pct,
            prefill_hit_pct = prefill_hit,
            verify_hit_pct = verify_hit,
            unique_cold_per_layer,
            cold_gb_per_tok,
            eff_ddr4_gbs,
            promotions_applied = tel.promotions_applied,
            dfly_steps = tel.dfly_steps,
            lookup_steps = tel.lookup_steps,
            "Hy4.1 hot_expert_hit%: {:.2}%, engram_hit%: {:.2}% | HotCache: prefill_hit={:.1}% verify_hit={:.1}% | unique_cold={:.1}/layer | cold_GB/tok={:.2} | eff_DDR4={:.1} GB/s | promos={} | Spec: dfly_steps={} lookup_steps={}",
            hot_pct,
            eng_pct,
            prefill_hit,
            verify_hit,
            unique_cold_per_layer,
            cold_gb_per_tok,
            eff_ddr4_gbs,
            tel.promotions_applied,
            tel.dfly_steps,
            tel.lookup_steps
        );
    }
    drop(model);

    let disconnected = processor.disconnected;
    if !processor.stop_seq && !disconnected {
        let tail = parser.finish();
        if !processor.process_delta(tail) && processor.stop_seq {
            finish_mode = FinishMode::StopSequence;
        }
    }
    if !processor.stop_seq && !disconnected {
        let _ = processor.flush_stream_tail();
    }
    let has_tool_calls = parser.has_tool_calls() || !processor.tool_calls.is_empty();
    let finish_reason: &'static str = match finish_mode {
        FinishMode::Length => "length",
        FinishMode::StopSequence => "stop",
        FinishMode::Stop => {
            if has_tool_calls {
                "tool_calls"
            } else {
                "stop"
            }
        }
    };
    let content = processor.final_content();
    let reasoning = std::mem::take(&mut processor.reasoning);
    let tool_calls = std::mem::take(&mut processor.tool_calls);
    let result = GenResult {
        reasoning,
        content,
        tool_calls,
        finish_reason,
        prompt_tokens: prompt_tokens.len(),
        cached_tokens: cached,
        completion_tokens: generated_count,
    };
    if let Some(sc) = &processor.stream {
        if !disconnected {
            let _ = sc.send_finish(&result);
        }
    }
    Ok(GenOutcome {
        result,
        disconnected,
    })
}

async fn hy41_health(State(state): State<Arc<Hy41AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.alias,
        "architecture": "hy_v4_flash",
        "max_ctx": state.max_ctx,
        "parallel": 1,
        "gpu_moe_layers": state.gpu_moe_layers,
        "expert_cache_slots": state.expert_cache_slots,
        "has_dfly21": state.has_dfly,
        "vision": state.vision.is_some(),
        "draft_n": state.draft_n,
        "vram_mib": (state.vram_bytes as f64) / (1024.0 * 1024.0),
        "cpu_moe_mib": (state.cpu_moe_bytes as f64) / (1024.0 * 1024.0),
    }))
}

async fn hy41_list_models(State(state): State<Arc<Hy41AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.alias,
            "object": "model",
            "created": unix_secs(),
            "owned_by": "baku2",
        }],
    }))
}

fn hy41_prompt_for_chat(
    msgs: &[ChatMessageInput],
    tool_defs: &[ToolDefinition],
    effort: &str,
) -> String {
    let prompt_opts = Hy41PromptOptions {
        add_generation_prompt: true,
        reasoning_effort: effort.to_string(),
        preserved_thinking: None,
    };
    render_hy41_prompt(msgs, tool_defs, &prompt_opts)
}

async fn hy41_chat_completions(
    State(state): State<Arc<Hy41AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    if state.max_ctx == 0 {
        return Err(ApiError::internal("server max_ctx is zero"));
    }
    let ChatCompletionRequest {
        model,
        messages,
        stream,
        stream_options,
        max_tokens,
        max_completion_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stop,
        tools,
        tool_choice,
        reasoning_effort,
        response_format: _,
    } = req;
    let tool_defs = parse_tool_definitions(tools.as_ref(), tool_choice.as_ref());
    let effort = match reasoning_effort.as_deref() {
        Some(raw) => normalize_reasoning_effort(raw).ok_or_else(|| {
            ApiError::bad_request(format!(
                "invalid reasoning_effort '{raw}' (expected none|low|medium|high|xhigh)"
            ))
        })?,
        None => state.default_reasoning_effort.clone(),
    };
    let (chat_msgs, raw_images) =
        chat_messages_to_inputs(messages).map_err(ApiError::bad_request)?;
    let prompt = hy41_prompt_for_chat(&chat_msgs, &tool_defs, &effort);
    let (prompt_tokens, mm_prompt) =
        prepare_hy41_prompt_tokens(&state, &prompt, raw_images).await?;
    let mm_prompt = mm_prompt.map(Arc::new);
    let available = state.max_ctx - prompt_tokens.len();
    let requested_max = max_tokens
        .or(max_completion_tokens)
        .unwrap_or(state.default_max_tokens);
    let max_tokens = requested_max.clamp(1, available);
    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: temperature.unwrap_or(state.default_temperature),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        seed: seed.unwrap_or(default_seed),
    };
    let stops = stop.map(Stop::into_vec).unwrap_or_default();
    let model_name = model.unwrap_or_else(|| state.alias.clone());
    let id = new_completion_id();
    let created = unix_secs();
    let gen_opts = Hy41GenOptions {
        max_tokens,
        params,
        stops,
        tool_defs,
        reasoning_effort: effort,
    };

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let include_usage = stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created,
            include_usage,
            prompt_tokens: prompt_tokens.len(),
            mode: StreamMode::ChatCompletions,
        };
        let state_clone = Arc::clone(&state);
        let opts_clone = gen_opts.clone();
        let prompt_clone = prompt_tokens.clone();
        let mm_clone = mm_prompt.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = run_hy41_generation(
                &state_clone,
                &prompt_clone,
                mm_clone.as_deref(),
                &opts_clone,
                Some(stream_ctx),
            ) {
                tracing::error!("Hy4.1-flash streaming chat request failed: {e:#}");
            }
        });
        let stream = UnboundedReceiverStream::new(rx)
            .map(|chunk| Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk)));
        let body = Body::from_stream(stream);
        let mut response = Response::new(body);
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        Ok(response)
    } else {
        let state_clone = Arc::clone(&state);
        let outcome = tokio::task::spawn_blocking(move || {
            run_hy41_generation(
                &state_clone,
                &prompt_tokens,
                mm_prompt.as_deref(),
                &gen_opts,
                None,
            )
        })
        .await
        .map_err(|e| ApiError::internal(format!("blocking task failed: {e}")))?
        .map_err(|e| ApiError::internal(format!("{e:#}")))?;
        let result = outcome.result;
        let mut message = json!({"role": "assistant"});
        let content_value = if result.content.is_empty() && !result.tool_calls.is_empty() {
            Value::Null
        } else {
            json!(result.content)
        };
        message["content"] = content_value;
        if !result.reasoning.is_empty() {
            message["reasoning_content"] = json!(result.reasoning);
        }
        if !result.tool_calls.is_empty() {
            let tool_calls: Vec<Value> = result
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            message["tool_calls"] = Value::Array(tool_calls);
        }
        let body = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }],
            "usage": usage_json(
                result.prompt_tokens,
                result.completion_tokens,
                result.cached_tokens,
            ),
        });
        Ok(Json(body).into_response())
    }
}

async fn hy41_responses_handler(
    State(state): State<Arc<Hy41AppState>>,
    Json(req): Json<ResponsesRequest>,
) -> Result<Response, ApiError> {
    if state.max_ctx == 0 {
        return Err(ApiError::internal("server max_ctx is zero"));
    }
    let ResponsesRequest {
        model,
        instructions,
        input,
        tools,
        tool_choice,
        max_output_tokens,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stream,
        reasoning,
        text: _,
    } = req;
    let (chat_msgs, raw_images) =
        parse_responses_messages(instructions.as_deref(), input.as_ref())
            .map_err(ApiError::bad_request)?;
    if chat_msgs.is_empty() {
        return Err(ApiError::bad_request("input must not be empty"));
    }
    let tool_defs = parse_tool_definitions(tools.as_ref(), tool_choice.as_ref());
    let req_effort = reasoning
        .as_ref()
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str);
    let effort = match req_effort {
        Some(raw) => normalize_reasoning_effort(raw).ok_or_else(|| {
            ApiError::bad_request(format!(
                "invalid reasoning.effort '{raw}' (expected none|low|medium|high|xhigh)"
            ))
        })?,
        None => state.default_reasoning_effort.clone(),
    };
    let prompt = hy41_prompt_for_chat(&chat_msgs, &tool_defs, &effort);
    let (prompt_tokens, mm_prompt) =
        prepare_hy41_prompt_tokens(&state, &prompt, raw_images).await?;
    let mm_prompt = mm_prompt.map(Arc::new);
    let available = state.max_ctx - prompt_tokens.len();
    let requested_max = max_output_tokens
        .or(max_tokens)
        .unwrap_or(state.default_max_tokens);
    let max_tokens = requested_max.clamp(1, available);
    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: temperature.unwrap_or(state.default_temperature),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        seed: seed.unwrap_or(default_seed),
    };
    let model_name = model.unwrap_or_else(|| state.alias.clone());
    let id = new_response_id();
    let created = unix_secs();
    let gen_opts = Hy41GenOptions {
        max_tokens,
        params,
        stops: Vec::new(),
        tool_defs,
        reasoning_effort: effort,
    };

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created,
            include_usage: false,
            prompt_tokens: prompt_tokens.len(),
            mode: StreamMode::Responses(Arc::new(StdMutex::new(
                ResponsesStreamState::default(),
            ))),
        };
        let state_clone = Arc::clone(&state);
        let opts_clone = gen_opts.clone();
        let prompt_clone = prompt_tokens.clone();
        let mm_clone = mm_prompt.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = run_hy41_generation(
                &state_clone,
                &prompt_clone,
                mm_clone.as_deref(),
                &opts_clone,
                Some(stream_ctx),
            ) {
                tracing::error!("Hy4.1-flash streaming responses request failed: {e:#}");
            }
        });
        let stream = UnboundedReceiverStream::new(rx)
            .map(|chunk| Ok::<_, std::io::Error>(axum::body::Bytes::from(chunk)));
        let body = Body::from_stream(stream);
        let mut response = Response::new(body);
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        Ok(response)
    } else {
        let state_clone = Arc::clone(&state);
        let outcome = tokio::task::spawn_blocking(move || {
            run_hy41_generation(
                &state_clone,
                &prompt_tokens,
                mm_prompt.as_deref(),
                &gen_opts,
                None,
            )
        })
        .await
        .map_err(|e| ApiError::internal(format!("blocking task failed: {e}")))?
        .map_err(|e| ApiError::internal(format!("{e:#}")))?;
        let body = build_responses_object(&id, created, &model_name, &outcome.result);
        Ok(Json(body).into_response())
    }
}

async fn hy41_anthropic_messages(
    State(state): State<Arc<Hy41AppState>>,
    body: Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Result<Response, AnthropicError> {
    let Json(req) = body.map_err(|e| {
        AnthropicError::bad_request(format!("invalid request body: {}", e.body_text()))
    })?;
    if state.max_ctx == 0 {
        return Err(AnthropicError::internal("server max_ctx is zero"));
    }
    let AnthropicMessagesRequest {
        model,
        max_tokens,
        stream,
        temperature,
        top_p,
        top_k,
        stop_sequences,
        system,
        messages,
        tools,
        thinking,
        output_config,
    } = req;
    if messages.is_empty() {
        return Err(AnthropicError::bad_request("messages must not be empty"));
    }
    let (chat_msgs, raw_images) = anthropic_messages_to_inputs(system.as_ref(), &messages)
        .map_err(AnthropicError::bad_request)?;
    let tool_defs = anthropic_tool_definitions(tools.as_ref());
    let effort = resolve_anthropic_effort(
        thinking.as_ref(),
        output_config.as_ref(),
        &state.default_reasoning_effort,
    )?;
    let prompt = hy41_prompt_for_chat(&chat_msgs, &tool_defs, &effort);
    let (prompt_tokens, mm_prompt) = prepare_hy41_prompt_tokens(&state, &prompt, raw_images)
        .await
        .map_err(AnthropicError::from)?;
    let mm_prompt = mm_prompt.map(Arc::new);
    let available = state.max_ctx - prompt_tokens.len();
    let requested_max = max_tokens.unwrap_or(state.default_max_tokens);
    let max_tokens = requested_max.clamp(1, available);
    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: temperature.unwrap_or(state.default_temperature),
        top_p: top_p.unwrap_or(0.95),
        top_k: top_k.unwrap_or(64),
        seed: default_seed,
    };
    let model_name = model.unwrap_or_else(|| state.alias.clone());
    let id = new_anthropic_message_id();
    let gen_opts = Hy41GenOptions {
        max_tokens,
        params,
        stops: stop_sequences.unwrap_or_default(),
        tool_defs,
        reasoning_effort: effort,
    };

    if stream.unwrap_or(false) {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created: unix_secs(),
            include_usage: false,
            prompt_tokens: prompt_tokens.len(),
            mode: StreamMode::AnthropicMessages(Arc::new(StdMutex::new(
                AnthropicStreamState::default(),
            ))),
        };
        let state_clone = Arc::clone(&state);
        let opts_clone = gen_opts.clone();
        let prompt_clone = prompt_tokens.clone();
        let mm_clone = mm_prompt.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = run_hy41_generation(
                &state_clone,
                &prompt_clone,
                mm_clone.as_deref(),
                &opts_clone,
                Some(stream_ctx),
            ) {
                tracing::error!("Hy4.1-flash streaming anthropic messages request failed: {e:#}");
            }
        });
        Ok(sse_response(rx))
    } else {
        let state_clone = Arc::clone(&state);
        let outcome = tokio::task::spawn_blocking(move || {
            run_hy41_generation(
                &state_clone,
                &prompt_tokens,
                mm_prompt.as_deref(),
                &gen_opts,
                None,
            )
        })
        .await
        .map_err(|e| AnthropicError::internal(format!("blocking task failed: {e}")))?
        .map_err(|e| AnthropicError::internal(format!("{e:#}")))?;
        let body = build_anthropic_message(&id, &model_name, &outcome.result);
        Ok(Json(body).into_response())
    }
}

fn build_hy41_router(state: Arc<Hy41AppState>) -> Router {
    Router::new()
        .route("/health", get(hy41_health))
        .route("/v1/models", get(hy41_list_models))
        .route("/v1/chat/completions", post(hy41_chat_completions))
        .route("/v1/responses", post(hy41_responses_handler))
        .route("/v1/messages", post(hy41_anthropic_messages))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

const MUSE_DEFAULT_UBATCH: usize = 1024;
const HY41_DEFAULT_UBATCH: usize = 512;

fn resolve_ubatch(explicit: Option<usize>, is_hy41: bool) -> usize {
    explicit.unwrap_or(if is_hy41 {
        HY41_DEFAULT_UBATCH
    } else {
        MUSE_DEFAULT_UBATCH
    })
}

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
            tracing::info!(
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
                tracing::warn!(
                    "failed to load auto-discovered hot-expert profile {}: {e:#}",
                    path.display()
                );
                Ok(None)
            }
        }
    }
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
        .unwrap_or_else(|| std::path::Path::new("."));
    for name in ["dfly2.1.safetensors", "model-00132-of-00132.safetensors"] {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

async fn run_hy41_server(args: Args, default_reasoning_effort: String) -> Result<()> {
    let gguf = Arc::new(GgufSet::open(&args.model)?);
    let tokenizer = BpeTokenizer::from_gguf(gguf.primary())?;
    let cfg = gguf.hy41_config(args.max_ctx)?;
    let ubatch = resolve_ubatch(args.ubatch, true)
        .clamp(1, MAX_UBATCH)
        .min(args.max_ctx.max(1));
    tracing::info!(
        "loading Hy4.1-flash model: {} layers, embd={}, vocab={}, max_ctx={}, ubatch={}",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_vocab,
        cfg.max_ctx,
        ubatch
    );
    let dfly_dynamic_len = match args.dfly_policy.as_str() {
        "auto" => true,
        "cum" => false,
        other => {
            anyhow::bail!("invalid --dfly-policy `{other}` (expected `auto` or `cum`)")
        }
    };
    let dfly_path = if args.no_dfly {
        None
    } else {
        discover_dfly_path(&args)
    };
    let hot_profile = load_hot_experts_profile(&args)?;
    let opts = Hy41LoadOptions {
        max_ctx: args.max_ctx,
        ubatch_max: ubatch,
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
    let mut model =
        Hy41Model::load(Arc::clone(&gguf), opts).context("failed to load Hy4.1-flash model")?;
    model.reset_cache().context("failed to reset cache")?;
    {
        let tel = model.hot_cache_telemetry();
        tracing::info!(
            "hot_slots: min={} mean={:.1} max={} total={} ({:.1} MiB)",
            tel.slots_min,
            tel.slots_mean,
            tel.slots_max,
            tel.slots_total,
            tel.cache_mib
        );
    }
    if args.no_cuda_graph {
        tracing::info!("CUDA Graph decode disabled (--no-cuda-graph)");
    }
    if let Some(path) = &dfly_path {
        match model.load_dfly21(path) {
            Ok(()) => tracing::info!(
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
                tracing::warn!(
                    "failed to load auto-discovered DFly2.1 drafter {}: {e:#}",
                    path.display()
                );
            }
        }
    }
    let vision = if let Some(mmproj_path) = args.mmproj.as_ref() {
        let enc = Hy41VisionEncoder::load(mmproj_path, args.image_max_tokens)
            .with_context(|| {
                format!(
                    "failed to load Hy4.1-flash vision projector {}",
                    mmproj_path.display()
                )
            })?;
        let vision_vram_mib = enc.vram_bytes() as f64 / (1024.0 * 1024.0);
        tracing::info!(
            path = %mmproj_path.display(),
            vision_vram_mib,
            max_image_tokens = enc.max_tokens(),
            requested_max_tokens = args.image_max_tokens.unwrap_or(DEFAULT_IMAGE_MAX_TOKENS),
            "loaded Hy4.1-flash vision encoder (mmproj): {:.1} MiB VRAM, max_tokens={}",
            vision_vram_mib,
            enc.max_tokens()
        );
        Some(Arc::new(StdMutex::new(enc)))
    } else {
        None
    };
    let has_vision = vision.is_some();
    let gpu_moe_layers = model.gpu_moe_layers();
    let expert_cache_slots = model.expert_cache_slots_per_layer();
    let has_dfly = model.has_dfly21();
    let dfly_draft_n = args.draft_n.unwrap_or(7);
    if has_dfly && dfly_draft_n > 0 {
        tracing::info!(
            "DFly2.1 speculative decoding available: greedy + sampled (temperature > 0)"
        );
    }
    let vram_bytes = model.vram_bytes();
    let cpu_moe_bytes = model.cpu_moe_bytes();
    drop(gguf);

    let tokenizer = Arc::new(tokenizer);
    let state = Arc::new(Hy41AppState {
        model: Arc::new(StdMutex::new(model)),
        tokenizer,
        vision,
        max_ctx: args.max_ctx,
        alias: args.alias.clone(),
        default_max_tokens: args.default_max_tokens,
        default_temperature: args.default_temperature,
        default_reasoning_effort,
        gpu_moe_layers,
        expert_cache_slots,
        vram_bytes,
        cpu_moe_bytes,
        has_dfly,
        draft_n: dfly_draft_n,
        dfly_conf: args.dfly_conf,
    });
    let app = build_hy41_router(state);
    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    tracing::info!(
        "baku2_server (Hy4.1-flash) listening on http://{addr} (alias={}, gpu_moe_layers={}, expert_cache_slots={}, has_dfly21={}, vision={})",
        args.alias,
        gpu_moe_layers,
        expert_cache_slots,
        has_dfly,
        has_vision
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;
    Ok(())
}

fn parse_global_kv(s: &str) -> Result<KvDtype> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "half" => Ok(KvDtype::F16),
        "q4_1" | "q41" => Ok(KvDtype::Q4_1),
        other => bail!("invalid --global-kv '{other}' (expected 'f16' or 'q4_1')"),
    }
}

fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(anthropic_messages))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::warn!("failed to install SIGTERM handler: {e}");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received; draining connections");
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let global_kv = parse_global_kv(&args.global_kv)?;
    let default_reasoning_effort = normalize_reasoning_effort(&args.default_reasoning_effort)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid --default-reasoning-effort '{}' (expected none|low|medium|high|xhigh)",
                args.default_reasoning_effort
            )
        })?;

    if let Ok(probe) = GgufSet::open(&args.model) {
        if probe.architecture() == Some("hy_v4_flash") {
            drop(probe);
            return run_hy41_server(args, default_reasoning_effort).await;
        }
    }

    let gguf = GgufFile::open(&args.model)?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let cfg = gguf.model_config(args.max_ctx, global_kv)?;
    let muse_ubatch = resolve_ubatch(args.ubatch, false);
    let load_ubatch = muse_ubatch.clamp(1, MAX_UBATCH).min(args.max_ctx.max(1));
    tracing::info!(
        "loading model: {} layers, embd={}, vocab={}, max_ctx={}, global_kv={:?}, ubatch={}, parallel={}",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_vocab,
        cfg.max_ctx,
        cfg.global_kv_dtype,
        load_ubatch,
        args.parallel
    );
    let muse_draft_n = args.draft_n.unwrap_or(7);
    let mut model = MuseGlimmerModel::load_with_options(
        &gguf,
        args.max_ctx,
        global_kv,
        muse_ubatch,
        args.parallel,
    )
    .context("failed to load Muse Glimmer model")?;
    model.reset_cache().context("failed to reset KV cache")?;
    if args.no_cuda_graph {
        model.set_use_cuda_graph(false);
        tracing::info!("CUDA Graph decode disabled (--no-cuda-graph)");
    }
    model.set_draft_p_min(args.draft_p_min);
    model.set_ram_cache_limit_mb(args.cache_ram_mb);
    if args.cache_ram_mb > 0 {
        tracing::info!(
            "host RAM LRU KV prefix cache enabled: {} MiB",
            args.cache_ram_mb
        );
    }
    if let Some(draft_path) = &args.draft {
        let draft_gguf = GgufFile::open(draft_path)
            .with_context(|| format!("failed to open drafter GGUF {}", draft_path.display()))?;
        model
            .load_dflash2(&draft_gguf)
            .with_context(|| format!("failed to load DFlash-2 drafter {}", draft_path.display()))?;
        tracing::info!(
            "loaded DFlash-2 drafter: {} (draft_n={}, draft_p_min={})",
            draft_path.display(),
            muse_draft_n,
            args.draft_p_min
        );
    }
    tracing::info!(
        "DFlash-2 speculative decoding available: {} (greedy + sampled requests with temperature > 0)",
        model.has_dflash2()
    );
    let vision = if let Some(mmproj_path) = args.mmproj.as_ref() {
        let enc = MuseVisionEncoder::load(mmproj_path, args.image_max_tokens)
            .with_context(|| {
                format!(
                    "failed to load Muse Glimmer vision projector {}",
                    mmproj_path.display()
                )
            })?;
        let vision_vram_mib = enc.vram_bytes() as f64 / (1024.0 * 1024.0);
        tracing::info!(
            path = %mmproj_path.display(),
            vision_vram_mib,
            max_image_tokens = enc.max_image_tokens(),
            requested_max_tokens = args.image_max_tokens.unwrap_or(DEFAULT_MUSE_IMAGE_MAX_TOKENS),
            "loaded Muse Glimmer vision encoder (mmproj): {:.1} MiB startup VRAM, max_tokens={}",
            vision_vram_mib,
            enc.max_image_tokens()
        );
        Some(Arc::new(StdMutex::new(enc)))
    } else {
        None
    };
    let has_vision = vision.is_some();
    drop(gguf);

    let tokenizer = Arc::new(tokenizer);
    let (job_tx, job_rx) = mpsc::unbounded_channel::<IncomingJob>();
    let scheduler_tokenizer = Arc::clone(&tokenizer);
    let scheduler_max_ctx = args.max_ctx;
    let scheduler_draft_n = muse_draft_n;
    let scheduler_parallel = args.parallel;
    tracing::info!(
        parallel = scheduler_parallel,
        draft_n = scheduler_draft_n,
        "starting dedicated GPU scheduler thread"
    );
    let scheduler_handle = std::thread::Builder::new()
        .name("baku2-scheduler".into())
        .spawn(move || {
            run_scheduler(
                model,
                scheduler_tokenizer,
                scheduler_max_ctx,
                scheduler_draft_n,
                scheduler_parallel,
                job_rx,
            );
        })
        .context("failed to spawn baku2-scheduler thread")?;

    let state = Arc::new(AppState {
        job_tx,
        tokenizer,
        vision,
        max_ctx: args.max_ctx,
        alias: args.alias.clone(),
        parallel: args.parallel,
        default_max_tokens: args.default_max_tokens,
        default_temperature: args.default_temperature,
        default_reasoning_effort,
    });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    tracing::info!(
        "baku2_server listening on http://{addr} (alias={}, parallel={}, vision={})",
        args.alias,
        args.parallel,
        has_vision
    );
    let serve_result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await;
    // Dropping the router/AppState closed `job_tx`; joining lets the
    // scheduler thread observe channel closure and exit cleanly.
    let _ = scheduler_handle.join();
    serve_result.context("HTTP server error")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chat_request_text_and_parts() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "muse",
            "messages": [
                {"role": "system", "content": "be nice"},
                {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]}
            ],
            "stream": true,
            "max_tokens": 32,
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 16,
            "seed": 7,
            "stop": ["END", "STOP"]
        }))
        .unwrap();
        assert!(req.stream);
        assert_eq!(req.max_tokens, Some(32));
        assert_eq!(req.model.as_deref(), Some("muse"));
        assert_eq!(req.messages.len(), 2);
        let texts: Vec<String> = req
            .messages
            .into_iter()
            .map(|m| m.content.unwrap().into_text())
            .collect();
        assert_eq!(texts, vec!["be nice".to_string(), "hello\nworld".to_string()]);
        assert_eq!(req.stop.unwrap().into_vec(), vec!["END", "STOP"]);
    }

    #[test]
    fn parse_stop_string_and_max_completion_tokens() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 12,
            "stop": "###"
        }))
        .unwrap();
        assert!(!req.stream);
        assert_eq!(req.max_completion_tokens, Some(12));
        assert_eq!(req.stop.unwrap().into_vec(), vec!["###"]);
    }

    #[test]
    fn parse_assistant_null_content_with_tool_calls() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [
                {"role": "system", "content": "be nice"},
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Paris\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "sunny"
                }
            ]
        }))
        .unwrap();
        assert_eq!(req.messages.len(), 4);
        assert!(req.messages[2].content.is_none());
        let (input, images) =
            chat_message_to_input(req.messages.into_iter().nth(2).unwrap(), 0).unwrap();
        assert!(images.is_empty());
        assert_eq!(input.role, "assistant");
        assert!(input.content.is_none());
        assert_eq!(input.tool_calls.len(), 1);
        assert_eq!(input.tool_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(input.tool_calls[0].name, "get_weather");
        assert_eq!(input.tool_calls[0].arguments["city"], "Paris");
    }

    #[test]
    fn parse_tools_stream_options_effort_and_response_format() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true},
            "reasoning_effort": "xhigh",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "web search",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
                    }
                },
                {
                    "name": "flat_tool",
                    "parameters": {"type": "object", "properties": {}}
                }
            ],
            "tool_choice": "auto",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            }
        }))
        .unwrap();
        assert_eq!(req.reasoning_effort.as_deref(), Some("xhigh"));
        assert!(req.stream_options.as_ref().unwrap().include_usage);

        let defs = parse_tool_definitions(req.tools.as_ref(), req.tool_choice.as_ref());
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].name, "search");
        assert_eq!(defs[0].description.as_deref(), Some("web search"));
        assert_eq!(defs[1].name, "flat_tool");

        let schema =
            parse_response_format_schema(req.response_format.as_ref()).unwrap();
        assert_eq!(schema["properties"]["ok"]["type"], "boolean");

        let none_choice = json!("none");
        let defs_none =
            parse_tool_definitions(req.tools.as_ref(), Some(&none_choice));
        assert!(defs_none.is_empty());
    }

    #[test]
    fn drain_utf8_handles_split_multibyte() {
        // "こんにちは" in UTF-8, split across arbitrary token boundaries.
        let text = "こんにちは";
        let bytes = text.as_bytes();
        let mut pending = Vec::new();
        let mut out = String::new();
        for chunk in bytes.chunks(2) {
            pending.extend_from_slice(chunk);
            out.push_str(&drain_utf8(&mut pending));
        }
        out.push_str(&drain_utf8(&mut pending));
        assert_eq!(out, text);
        assert!(pending.is_empty());
    }

    #[test]
    fn drain_utf8_replaces_invalid_bytes() {
        let mut pending = vec![b'a', 0xFF, b'b'];
        let out = drain_utf8(&mut pending);
        assert_eq!(out, "a\u{FFFD}b");
        assert!(pending.is_empty());
    }

    #[test]
    fn stop_detection() {
        let stops = vec!["</stop>".to_string(), "END".to_string()];
        assert_eq!(earliest_stop("hello END world </stop>", &stops), Some(6));
        assert_eq!(earliest_stop("nothing here", &stops), None);
        assert_eq!(earliest_stop("abc", &[]), None);
        // Withhold a potential partial stop sequence while streaming.
        assert_eq!(content_safe_end("hello EN", &stops), "hello ".len());
        assert_eq!(content_safe_end("hello X", &stops), "hello X".len());
    }

    #[test]
    fn reasoning_effort_validation() {
        for e in ["none", "low", "medium", "high", "xhigh", "HIGH"] {
            assert!(normalize_reasoning_effort(e).is_some(), "{e}");
        }
        assert!(normalize_reasoning_effort("minimal").is_none());
    }

    #[test]
    fn chunk_json_shape() {
        let chunk = build_chunk("chatcmpl-x", "muse", 123, json!({"content": "hi"}), None);
        assert!(chunk.starts_with("data: "));
        assert!(chunk.ends_with("\n\n"));
        let payload = chunk.trim_start_matches("data: ").trim();
        let v: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["content"], "hi");
        assert!(v["choices"][0]["finish_reason"].is_null());

        let usage = build_usage_chunk("chatcmpl-x", "muse", 123, 10, 4, 6);
        let uv: Value = serde_json::from_str(usage.trim_start_matches("data: ").trim()).unwrap();
        assert_eq!(uv["choices"], json!([]));
        assert_eq!(uv["usage"]["prompt_tokens"], 10);
        assert_eq!(uv["usage"]["completion_tokens"], 4);
        assert_eq!(uv["usage"]["total_tokens"], 14);
        assert_eq!(uv["usage"]["prompt_tokens_details"]["cached_tokens"], 6);
    }

    #[test]
    fn global_kv_parsing() {
        assert_eq!(parse_global_kv("f16").unwrap(), KvDtype::F16);
        assert_eq!(parse_global_kv("q4_1").unwrap(), KvDtype::Q4_1);
        assert!(parse_global_kv("q8").is_err());
    }

    #[test]
    fn server_args_parse_draft_flags() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/model.gguf",
            "--draft",
            "/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "--draft-n",
            "5",
            "--draft-p-min",
            "0.25",
            "--no-cuda-graph",
            "--global-kv",
            "q4_1",
        ])
        .unwrap();
        assert_eq!(args.model, PathBuf::from("/models/model.gguf"));
        assert_eq!(
            args.draft,
            Some(PathBuf::from(
                "/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            ))
        );
        assert_eq!(args.draft_n, Some(5));
        assert!((args.draft_p_min - 0.25).abs() < 1e-6);
        assert!(args.no_cuda_graph);
        assert_eq!(args.global_kv, "q4_1");
        assert_eq!(args.ubatch, None);
        assert_eq!(resolve_ubatch(args.ubatch, false), 1024);
        assert_eq!(resolve_ubatch(args.ubatch, true), 512);
        assert_eq!(args.parallel, 4);
        assert_eq!(args.default_max_tokens, 8192);
        assert!((args.default_temperature - 1.0).abs() < 1e-6);
        assert_eq!(args.default_reasoning_effort, "high");
    }

    #[test]
    fn server_args_parse_parallel_default_custom_and_validation() {
        let default_args = Args::try_parse_from(["baku2_server", "--model", "/m.gguf"]).unwrap();
        assert_eq!(default_args.parallel, 4);

        let custom = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/m.gguf",
            "--parallel",
            "8",
        ])
        .unwrap();
        assert_eq!(custom.parallel, 8);

        for bad in ["0", "17", "999"] {
            assert!(
                Args::try_parse_from([
                    "baku2_server",
                    "--model",
                    "/m.gguf",
                    "--parallel",
                    bad,
                ])
                .is_err(),
                "--parallel {bad} must be rejected"
            );
        }
    }

    #[test]
    fn server_args_parse_hy41_flags() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--gpu-moe-layers",
            "6",
            "--cpu-threads",
            "30",
            "--engram-cache-mb",
            "128",
        ])
        .unwrap();
        assert_eq!(args.gpu_moe_layers, Some(6));
        assert_eq!(args.cpu_threads, 30);
        assert_eq!(args.engram_cache_mb, 128);
        let defaults =
            Args::try_parse_from(["baku2_server", "--model", "/models/model.gguf"]).unwrap();
        assert_eq!(defaults.gpu_moe_layers, None);
        assert_eq!(defaults.cpu_threads, 0);
        assert_eq!(defaults.engram_cache_mb, 256);
    }

    #[test]
    fn server_args_parse_hot_expert_flags() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--hot-experts",
            "/models/hot_experts.json",
            "--no-hot-experts",
        ])
        .unwrap();
        assert_eq!(
            args.hot_experts,
            Some(PathBuf::from("/models/hot_experts.json"))
        );
        assert!(args.no_hot_experts);
        let defaults =
            Args::try_parse_from(["baku2_server", "--model", "/models/hy41.gguf"]).unwrap();
        assert_eq!(defaults.hot_experts, None);
        assert!(!defaults.no_hot_experts);
    }

    #[test]
    fn server_args_parse_lm_head_bf16_flag() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--lm-head-bf16",
        ])
        .unwrap();
        assert!(args.lm_head_bf16);
        let defaults =
            Args::try_parse_from(["baku2_server", "--model", "/models/hy41.gguf"]).unwrap();
        assert!(!defaults.lm_head_bf16);
    }

    #[test]
    fn server_args_parse_dfly_flags() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--dfly",
            "/models/dfly2.1.safetensors",
            "--no-dfly",
            "--draft-n",
            "4",
            "--dfly-conf",
            "0.55",
            "--expert-cache-slots",
            "70",
            "--no-prewarm",
        ])
        .unwrap();
        assert_eq!(args.dfly, Some(PathBuf::from("/models/dfly2.1.safetensors")));
        assert!(args.no_dfly);
        assert_eq!(args.draft_n, Some(4));
        assert!((args.dfly_conf - 0.55).abs() < 1e-6);
        assert_eq!(args.expert_cache_slots, Some(70));
        assert!(args.no_prewarm);
        let defaults =
            Args::try_parse_from(["baku2_server", "--model", "/models/hy41.gguf"]).unwrap();
        assert_eq!(defaults.dfly, None);
        assert!(!defaults.no_dfly);
        assert!((defaults.dfly_conf - 0.55).abs() < 1e-6);
        assert_eq!(defaults.expert_cache_slots, None);
        assert!(!defaults.no_prewarm);
        assert_eq!(defaults.draft_n, None);
        assert_eq!(defaults.dfly_policy, "auto");
        assert!(!defaults.no_prompt_lookup);

        let policy = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--dfly-policy",
            "cum",
            "--no-prompt-lookup",
        ])
        .unwrap();
        assert_eq!(policy.dfly_policy, "cum");
        assert!(policy.no_prompt_lookup);
    }

    #[test]
    fn server_args_parse_dualpipe_and_backbone_flags() {
        // New opt-in flags.
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--dualpipe",
            "--compress-backbone-q4k",
            "--moe-cold-cap",
            "2",
        ])
        .unwrap();
        assert!(args.dualpipe);
        assert!(!args.no_dualpipe);
        assert!(args.compress_backbone_q4k);
        assert!(!args.keep_backbone_q8);
        assert_eq!(args.moe_cold_cap, Some(2));

        // Compatibility flags still parse.
        let compat = Args::try_parse_from([
            "baku2_server",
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
            Args::try_parse_from(["baku2_server", "--model", "/models/hy41.gguf"]).unwrap();
        assert!(!defaults.dualpipe);
        assert!(!defaults.no_dualpipe);
        assert!(!defaults.compress_backbone_q4k);
        assert!(!defaults.keep_backbone_q8);
        assert_eq!(defaults.moe_cold_cap, None);
        assert!(!(defaults.dualpipe && !defaults.no_dualpipe));
        assert!(defaults.keep_backbone_q8 || !defaults.compress_backbone_q4k);

        // `--no-dualpipe` overrides `--dualpipe`; `--keep-backbone-q8` wins
        // over `--compress-backbone-q4k`.
        let both = Args::try_parse_from([
            "baku2_server",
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
    fn server_args_parse_new_flags() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/model.gguf",
            "--ubatch",
            "512",
            "--default-max-tokens",
            "2048",
            "--default-temperature",
            "0.6",
            "--default-reasoning-effort",
            "low",
        ])
        .unwrap();
        assert_eq!(args.ubatch, Some(512));
        assert_eq!(args.default_max_tokens, 2048);
        assert!((args.default_temperature - 0.6).abs() < 1e-6);
        assert_eq!(
            normalize_reasoning_effort(&args.default_reasoning_effort).as_deref(),
            Some("low")
        );
    }
    #[test]
    fn parse_responses_request_input_string_and_options() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "muse",
            "instructions": "Be concise",
            "input": "hello",
            "tools": [
                {
                    "type": "function",
                    "name": "flat_search",
                    "description": "flat tool",
                    "parameters": {"type": "object", "properties": {}}
                },
                {
                    "type": "function",
                    "function": {
                        "name": "nested_calc",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }
            ],
            "tool_choice": "auto",
            "max_output_tokens": 64,
            "temperature": 0.4,
            "reasoning": {"effort": "medium"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"x": {"type": "string"}}}
                }
            }
        }))
        .unwrap();
        assert_eq!(req.model.as_deref(), Some("muse"));
        assert_eq!(req.max_output_tokens, Some(64));
        assert!((req.temperature.unwrap() - 0.4).abs() < 1e-6);
        assert_eq!(
            req.reasoning
                .as_ref()
                .and_then(|v| v.get("effort"))
                .and_then(Value::as_str),
            Some("medium")
        );
        let (msgs, images) =
            parse_responses_messages(req.instructions.as_deref(), req.input.as_ref()).unwrap();
        assert!(images.is_empty());
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content.as_deref(), Some("Be concise"));
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content.as_deref(), Some("hello"));

        let defs = parse_tool_definitions(req.tools.as_ref(), req.tool_choice.as_ref());
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].name, "flat_search");
        assert_eq!(defs[1].name, "nested_calc");
        let schema = parse_responses_text_schema(req.text.as_ref()).unwrap();
        assert_eq!(schema["properties"]["x"]["type"], "string");
    }

    #[test]
    fn parse_responses_request_input_items() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "instructions": "System rule",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "weather?"}]
                },
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Need weather"}],
                    "content": [{"type": "reasoning_text", "text": "ignored duplicate"}]
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking"}]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "id": "fc_1",
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Paris\"}"
                },
                {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "get_time",
                    "arguments": {}
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "output_text", "text": "sunny"}]
                },
                {
                    "role": "assistant",
                    "content": "plain follow-up"
                }
            ]
        }))
        .unwrap();
        let (msgs, images) =
            parse_responses_messages(req.instructions.as_deref(), req.input.as_ref()).unwrap();
        assert!(images.is_empty());
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content.as_deref(), Some("System rule"));
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content.as_deref(), Some("weather?"));

        let assistant = &msgs[2];
        assert_eq!(assistant.role, "assistant");
        assert_eq!(assistant.reasoning_content.as_deref(), Some("Need weather"));
        assert_eq!(assistant.content.as_deref(), Some("Checking"));
        assert_eq!(assistant.tool_calls.len(), 2);
        assert_eq!(assistant.tool_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(assistant.tool_calls[0].name, "get_weather");
        assert_eq!(assistant.tool_calls[0].arguments["city"], "Paris");
        assert_eq!(assistant.tool_calls[1].id.as_deref(), Some("call_2"));
        assert_eq!(assistant.tool_calls[1].name, "get_time");
        assert_eq!(assistant.tool_calls[1].arguments, json!({}));

        let tool = &msgs[3];
        assert_eq!(tool.role, "tool");
        assert_eq!(tool.tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(tool.content.as_deref(), Some("sunny"));

        assert_eq!(msgs[4].role, "assistant");
        assert_eq!(msgs[4].content.as_deref(), Some("plain follow-up"));
    }

    #[test]
    fn responses_nonstream_json_shape() {
        let result = GenResult {
            reasoning: "think step".to_string(),
            content: "answer".to_string(),
            tool_calls: vec![ParsedToolCall {
                id: "call_1".to_string(),
                name: "lookup".to_string(),
                arguments: "{\"q\":1}".to_string(),
            }],
            finish_reason: "tool_calls",
            prompt_tokens: 10,
            cached_tokens: 4,
            completion_tokens: 7,
        };
        let obj = build_responses_object("resp_baku2_test", 1_797_995_700, "muse", &result);
        assert_eq!(obj["id"], "resp_baku2_test");
        assert_eq!(obj["object"], "response");
        assert_eq!(obj["created_at"], 1_797_995_700);
        assert_eq!(obj["status"], "completed");
        assert_eq!(obj["model"], "muse");
        let output = obj["output"].as_array().unwrap();
        assert_eq!(output.len(), 3);

        assert_eq!(output[0]["type"], "reasoning");
        assert!(output[0]["id"].as_str().unwrap().starts_with("rs_"));
        assert_eq!(output[0]["status"], "completed");
        assert_eq!(output[0]["summary"][0]["type"], "summary_text");
        assert_eq!(output[0]["summary"][0]["text"], "think step");
        assert_eq!(output[0]["content"][0]["type"], "reasoning_text");
        assert_eq!(output[0]["content"][0]["text"], "think step");

        assert_eq!(output[1]["type"], "message");
        assert!(output[1]["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(output[1]["role"], "assistant");
        assert_eq!(output[1]["content"][0]["type"], "output_text");
        assert_eq!(output[1]["content"][0]["text"], "answer");
        assert_eq!(output[1]["content"][0]["annotations"], json!([]));

        assert_eq!(output[2]["type"], "function_call");
        assert!(output[2]["id"].as_str().unwrap().starts_with("fc_"));
        assert_eq!(output[2]["call_id"], "call_1");
        assert_eq!(output[2]["name"], "lookup");
        assert_eq!(output[2]["arguments"], "{\"q\":1}");
        assert_eq!(output[2]["status"], "completed");

        assert_eq!(obj["usage"]["input_tokens"], 10);
        assert_eq!(obj["usage"]["input_tokens_details"]["cached_tokens"], 4);
        assert_eq!(obj["usage"]["output_tokens"], 7);
        assert_eq!(obj["usage"]["output_tokens_details"]["reasoning_tokens"], 0);
        assert_eq!(obj["usage"]["total_tokens"], 17);

        // Empty content with tool calls omits the message item.
        let tool_only = GenResult {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: result.tool_calls.clone(),
            finish_reason: "tool_calls",
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 2,
        };
        let obj2 = build_responses_object("resp_baku2_t2", 10, "muse", &tool_only);
        let out2 = obj2["output"].as_array().unwrap();
        assert_eq!(out2.len(), 1);
        assert_eq!(out2[0]["type"], "function_call");
        assert_eq!(obj2["usage"]["total_tokens"], 5);
    }

    #[test]
    fn parse_mmproj_and_image_max_tokens_args() {
        let args = Args::try_parse_from([
            "baku2_server",
            "--model",
            "/models/hy41.gguf",
            "--mmproj",
            "/models/mmproj.gguf",
            "--image-max-tokens",
            "1024",
        ])
        .unwrap();
        assert_eq!(args.mmproj.as_deref(), Some(Path::new("/models/mmproj.gguf")));
        assert_eq!(args.image_max_tokens, Some(1024));

        let defaults =
            Args::try_parse_from(["baku2_server", "--model", "/models/hy41.gguf"]).unwrap();
        assert!(defaults.mmproj.is_none());
        assert_eq!(defaults.image_max_tokens, None);
    }

    #[test]
    fn parse_openai_image_url_parts_preserves_inline_order() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                    {"type": "text", "text": "please"},
                    {"type": "image_url", "image_url": "data:image/jpeg;base64,d29ybGQ="}
                ]
            }]
        }))
        .unwrap();
        let (msgs, images) = chat_messages_to_inputs(req.messages).unwrap();
        assert_eq!(msgs.len(), 1);
        let expected = format!(
            "Describe{}please{}",
            hy41_image_placeholder(0),
            hy41_image_placeholder(1)
        );
        assert_eq!(msgs[0].content.as_deref(), Some(expected.as_str()));
        assert_eq!(images, vec![b"hello".to_vec(), b"world".to_vec()]);
    }

    #[test]
    fn parse_anthropic_image_source_parts_preserves_inline_order() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "before"},
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "aGVsbG8="
                    }},
                    {"type": "text", "text": "after"}
                ]
            }]
        }))
        .unwrap();
        let (msgs, images) = chat_messages_to_inputs(req.messages).unwrap();
        let expected = format!("before{}after", hy41_image_placeholder(0));
        assert_eq!(msgs[0].content.as_deref(), Some(expected.as_str()));
        assert_eq!(images, vec![b"hello".to_vec()]);
    }

    #[test]
    fn parse_responses_input_image_preserves_inline_order() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Look"},
                    {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
                    {"type": "input_image", "image_url": {"url": "data:image/png;base64,d29ybGQ="}},
                    {"type": "input_text", "text": "done"}
                ]
            }]
        }))
        .unwrap();
        let (msgs, images) =
            parse_responses_messages(req.instructions.as_deref(), req.input.as_ref()).unwrap();
        assert_eq!(msgs.len(), 1);
        let expected = format!(
            "Look{}{}done",
            hy41_image_placeholder(0),
            hy41_image_placeholder(1)
        );
        assert_eq!(msgs[0].content.as_deref(), Some(expected.as_str()));
        assert_eq!(images, vec![b"hello".to_vec(), b"world".to_vec()]);
    }

    #[test]
    fn responses_input_to_messages_preserves_images_in_tool_outputs() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "shot"},
                        {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="}
                    ]
                },
                {
                    "type": "computer_call_output",
                    "call_id": "cu_1",
                    "output": {
                        "type": "computer_screenshot",
                        "image_url": "data:image/png;base64,d29ybGQ="
                    }
                },
                {
                    "type": "local_shell_call_output",
                    "call_id": "sh_1",
                    "output": "ok"
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "ct_1",
                    "output": [{"type": "input_text", "text": "done"}]
                }
            ]
        }))
        .unwrap();
        let (msgs, images) =
            parse_responses_messages(req.instructions.as_deref(), req.input.as_ref()).unwrap();
        assert_eq!(images, vec![b"hello".to_vec(), b"world".to_vec()]);
        assert_eq!(msgs.len(), 4);

        assert_eq!(msgs[0].role, "tool");
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(
            msgs[0].content.as_deref(),
            Some(format!("shot{}", hy41_image_placeholder(0)).as_str())
        );

        assert_eq!(msgs[1].role, "tool");
        assert_eq!(msgs[1].tool_call_id.as_deref(), Some("cu_1"));
        assert_eq!(
            msgs[1].content.as_deref(),
            Some(hy41_image_placeholder(1).as_str())
        );

        assert_eq!(msgs[2].role, "tool");
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("sh_1"));
        assert_eq!(msgs[2].content.as_deref(), Some("ok"));

        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("ct_1"));
        assert_eq!(msgs[3].content.as_deref(), Some("done"));
    }

    #[test]
    fn anthropic_messages_to_inputs_full_conversation_with_images() {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "hy41",
            "max_tokens": 256,
            "system": [
                {"type": "text", "text": "You are helpful."},
                {"type": "text", "text": "Be brief."}
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "before"},
                        {"type": "image", "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "aGVsbG8="
                        }},
                        {"type": "text", "text": "after"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "step 1"},
                        {"type": "thinking", "thinking": "step 2"},
                        {"type": "text", "text": "Let me look"},
                        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "result"},
                                {"type": "image", "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "d29ybGQ="
                                }}
                            ]
                        },
                        {"type": "text", "text": "next"}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": "data:image/png;base64,YmF6"}
                    ]
                }
            ],
            "tools": [
                {
                    "name": "lookup",
                    "description": "look things up",
                    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
                },
                {
                    "name": "other",
                    "parameters": {"type": "object", "properties": {}}
                },
                {"description": "missing name"}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "output_config": {"effort": "low"}
        }))
        .unwrap();

        assert_eq!(req.max_tokens, Some(256));
        assert_eq!(
            anthropic_system_text(req.system.as_ref()),
            "You are helpful.\nBe brief."
        );
        let tool_defs = anthropic_tool_definitions(req.tools.as_ref());
        assert_eq!(tool_defs.len(), 2);
        assert_eq!(tool_defs[0].name, "lookup");
        assert_eq!(tool_defs[0].description.as_deref(), Some("look things up"));
        assert_eq!(tool_defs[0].parameters["properties"]["q"]["type"], "string");
        assert_eq!(tool_defs[1].name, "other");

        let (msgs, images) =
            anthropic_messages_to_inputs(req.system.as_ref(), &req.messages).unwrap();
        assert_eq!(images, vec![b"hello".to_vec(), b"world".to_vec(), b"baz".to_vec()]);
        assert_eq!(msgs.len(), 6);

        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content.as_deref(), Some("You are helpful.\nBe brief."));

        assert_eq!(msgs[1].role, "user");
        assert_eq!(
            msgs[1].content.as_deref(),
            Some(format!("before{}after", hy41_image_placeholder(0)).as_str())
        );

        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("step 1\nstep 2"));
        assert_eq!(msgs[2].content.as_deref(), Some("Let me look"));
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[2].tool_calls[0].id.as_deref(), Some("toolu_1"));
        assert_eq!(msgs[2].tool_calls[0].name, "lookup");
        assert_eq!(msgs[2].tool_calls[0].arguments, json!({"q": "x"}));

        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(
            msgs[3].content.as_deref(),
            Some(format!("result{}", hy41_image_placeholder(1)).as_str())
        );

        assert_eq!(msgs[4].role, "user");
        assert_eq!(msgs[4].content.as_deref(), Some("next"));

        assert_eq!(msgs[5].role, "user");
        assert_eq!(
            msgs[5].content.as_deref(),
            Some(hy41_image_placeholder(2).as_str())
        );

        assert_eq!(
            anthropic_reasoning_effort(req.thinking.as_ref(), req.output_config.as_ref()),
            Some("low".to_string())
        );
    }

    #[test]
    fn anthropic_reasoning_effort_mapping() {
        assert_eq!(
            anthropic_reasoning_effort(Some(&json!({"type": "disabled"})), None),
            Some("none".to_string())
        );
        assert_eq!(
            anthropic_reasoning_effort(Some(&json!({"type": "enabled"})), None),
            Some("high".to_string())
        );
        assert_eq!(
            anthropic_reasoning_effort(Some(&json!({"type": "adaptive"})), None),
            Some("high".to_string())
        );
        assert_eq!(anthropic_reasoning_effort(None, None), None);
        assert_eq!(
            anthropic_reasoning_effort(None, Some(&json!({"effort": "max"}))),
            Some("max".to_string())
        );
        // disabled wins over output_config.effort
        assert_eq!(
            anthropic_reasoning_effort(
                Some(&json!({"type": "disabled"})),
                Some(&json!({"effort": "high"}))
            ),
            Some("none".to_string())
        );
        // "max" maps to xhigh in the server's normalized effort space
        assert_eq!(
            resolve_anthropic_effort(None, Some(&json!({"effort": "max"})), "high").unwrap(),
            "xhigh"
        );
        assert_eq!(
            resolve_anthropic_effort(None, None, "medium").unwrap(),
            "medium"
        );
    }

    #[test]
    fn anthropic_nonstream_message_json_shape() {
        let result = GenResult {
            reasoning: "think".to_string(),
            content: "answer".to_string(),
            tool_calls: vec![ParsedToolCall {
                id: "toolu_1".to_string(),
                name: "lookup".to_string(),
                arguments: "{\"q\":1}".to_string(),
            }],
            finish_reason: "tool_calls",
            prompt_tokens: 10,
            cached_tokens: 4,
            completion_tokens: 7,
        };
        let msg = build_anthropic_message("msg_baku2_1", "hy41", &result);
        assert_eq!(msg["id"], "msg_baku2_1");
        assert_eq!(msg["type"], "message");
        assert_eq!(msg["role"], "assistant");
        assert_eq!(msg["model"], "hy41");
        assert_eq!(msg["stop_reason"], "tool_use");
        assert!(msg["stop_sequence"].is_null());
        assert_eq!(msg["usage"]["input_tokens"], 10);
        assert_eq!(msg["usage"]["output_tokens"], 7);
        let content = msg["content"].as_array().unwrap();
        assert_eq!(content.len(), 3);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "think");
        assert_eq!(content[0]["signature"], "baku2_sig");
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "answer");
        assert_eq!(content[2]["type"], "tool_use");
        assert_eq!(content[2]["id"], "toolu_1");
        assert_eq!(content[2]["name"], "lookup");
        assert_eq!(content[2]["input"], json!({"q": 1}));

        // Empty content with no tool calls still emits an empty text block.
        let empty = GenResult {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: "stop",
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 0,
        };
        let msg2 = build_anthropic_message("msg_baku2_2", "muse", &empty);
        assert_eq!(msg2["stop_reason"], "end_turn");
        let c2 = msg2["content"].as_array().unwrap();
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0]["type"], "text");
        assert_eq!(c2[0]["text"], "");

        let length_limited = GenResult {
            finish_reason: "length",
            ..empty
        };
        assert_eq!(
            build_anthropic_message("msg_baku2_3", "muse", &length_limited)["stop_reason"],
            "max_tokens"
        );
    }

    #[test]
    fn anthropic_sse_event_sequence() {
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let ctx = StreamCtx {
            tx,
            id: "msg_baku2_test".to_string(),
            model_name: "hy41".to_string(),
            created: 1,
            include_usage: false,
            prompt_tokens: 12,
            mode: StreamMode::AnthropicMessages(Arc::new(StdMutex::new(
                AnthropicStreamState::default(),
            ))),
        };
        let tc = ParsedToolCall {
            id: "toolu_1".to_string(),
            name: "lookup".to_string(),
            arguments: "{\"q\":1}".to_string(),
        };
        assert!(ctx.send_start());
        assert!(ctx.send_reasoning("think"));
        assert!(ctx.send_reasoning(" more"));
        assert!(ctx.send_content("hello"));
        assert!(ctx.send_content(" world"));
        assert!(ctx.send_tool_call(0, &tc));
        let result = GenResult {
            reasoning: "think more".to_string(),
            content: "hello world".to_string(),
            tool_calls: vec![tc],
            finish_reason: "tool_calls",
            prompt_tokens: 12,
            cached_tokens: 0,
            completion_tokens: 5,
        };
        assert!(ctx.send_finish(&result));

        let mut events: Vec<(String, Value)> = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            let (ev_line, data_line) = chunk.split_once('\n').expect("event + data lines");
            let event = ev_line
                .strip_prefix("event: ")
                .expect("event line prefix")
                .to_string();
            let data = data_line
                .strip_prefix("data: ")
                .expect("data line prefix")
                .trim();
            events.push((event, serde_json::from_str(data).expect("valid json data")));
        }
        let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );

        // message_start
        assert_eq!(events[0].1["type"], "message_start");
        assert_eq!(events[0].1["message"]["id"], "msg_baku2_test");
        assert_eq!(events[0].1["message"]["type"], "message");
        assert_eq!(events[0].1["message"]["role"], "assistant");
        assert_eq!(events[0].1["message"]["model"], "hy41");
        assert_eq!(events[0].1["message"]["content"], json!([]));
        assert!(events[0].1["message"]["stop_reason"].is_null());
        assert_eq!(events[0].1["message"]["usage"]["input_tokens"], 12);
        assert_eq!(events[0].1["message"]["usage"]["output_tokens"], 0);

        // thinking block
        assert_eq!(events[1].1["type"], "content_block_start");
        assert_eq!(events[1].1["index"], 0);
        assert_eq!(events[1].1["content_block"]["type"], "thinking");
        assert_eq!(events[2].1["delta"]["type"], "thinking_delta");
        assert_eq!(events[2].1["delta"]["thinking"], "think");
        assert_eq!(events[3].1["delta"]["type"], "thinking_delta");
        assert_eq!(events[3].1["delta"]["thinking"], " more");
        assert_eq!(events[4].1["delta"]["type"], "signature_delta");
        assert_eq!(events[4].1["delta"]["signature"], "baku2_sig");
        assert_eq!(events[5].1["type"], "content_block_stop");
        assert_eq!(events[5].1["index"], 0);

        // text block
        assert_eq!(events[6].1["index"], 1);
        assert_eq!(events[6].1["content_block"]["type"], "text");
        assert_eq!(events[7].1["delta"]["type"], "text_delta");
        assert_eq!(events[7].1["delta"]["text"], "hello");
        assert_eq!(events[8].1["delta"]["text"], " world");
        assert_eq!(events[9].1["index"], 1);

        // tool_use block
        assert_eq!(events[10].1["index"], 2);
        assert_eq!(events[10].1["content_block"]["type"], "tool_use");
        assert_eq!(events[10].1["content_block"]["id"], "toolu_1");
        assert_eq!(events[10].1["content_block"]["name"], "lookup");
        assert_eq!(events[10].1["content_block"]["input"], json!({}));
        assert_eq!(events[11].1["delta"]["type"], "input_json_delta");
        assert_eq!(events[11].1["delta"]["partial_json"], "{\"q\":1}");
        assert_eq!(events[12].1["index"], 2);

        // finish
        assert_eq!(events[13].1["type"], "message_delta");
        assert_eq!(events[13].1["delta"]["stop_reason"], "tool_use");
        assert!(events[13].1["delta"]["stop_sequence"].is_null());
        assert_eq!(events[13].1["usage"]["output_tokens"], 5);
        assert_eq!(events[14].1["type"], "message_stop");
    }

    #[tokio::test]
    async fn anthropic_error_json_shape() {
        let resp = AnthropicError::bad_request("bad input").into_response();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["message"], "bad input");

        let resp = AnthropicError::internal("boom").into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "api_error");
        assert_eq!(v["error"]["message"], "boom");
    }
}

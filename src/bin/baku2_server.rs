//! `baku2_server` — OpenAI-compatible async HTTP server for Muse Glimmer 1.5 30B.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE and non-streaming JSON)
//!
//! All GPU work (prefill, decode, speculative verify) runs on Tokio's blocking
//! pool through `tokio::task::spawn_blocking`, so `/health` and `/v1/models`
//! remain responsive even during multi-second prefills.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use baku2::chat_template::{
    render_muse_glimmer_prompt, ChatMessageInput, MuseGlimmerParser, ParsedDelta, ParsedToolCall,
    PromptOptions, ToolCallInput, ToolDefinition,
};
use baku2::gguf::GgufFile;
use baku2::model::MuseGlimmerModel;
use baku2::sampler::Sampler;
use baku2::tokenizer::BpeTokenizer;
use baku2::types::{KvDtype, SamplingParams};

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

const DEFAULT_BOS_TOKEN: &str = "<|begin_of_text|>";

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

    /// Maximum number of draft tokens proposed per speculative step.
    #[arg(long, default_value_t = 7)]
    draft_n: usize,

    /// Minimum softmax probability threshold for DFlash-2 draft truncation (0.0 disables; llama.cpp default: 0.10)
    #[arg(long, default_value_t = 0.10)]
    draft_p_min: f32,

    /// Disable CUDA Graph capture/replay for single-token decode (A/B benchmarking).
    #[arg(long)]
    no_cuda_graph: bool,

    /// Prefill micro-batch size (track 3: 1024 / 2048).
    #[arg(long, default_value_t = 1024)]
    ubatch: usize,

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
}

struct AppState {
    /// All GPU access is serialized behind a std mutex, and locked only inside
    /// `tokio::task::spawn_blocking` closures.
    model: Arc<StdMutex<MuseGlimmerModel>>,
    tokenizer: BpeTokenizer,
    max_ctx: usize,
    alias: String,
    draft_n: usize,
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
struct ContentPart {
    #[serde(default)]
    text: Option<String>,
}

impl MessageContent {
    fn into_text(self) -> String {
        match self {
            MessageContent::Text(s) => s,
            MessageContent::Parts(parts) => parts
                .into_iter()
                .filter_map(|p| p.text)
                .collect::<Vec<_>>()
                .join("\n"),
        }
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

fn chat_message_to_input(msg: ChatMessage) -> ChatMessageInput {
    let content = msg.content.map(MessageContent::into_text);
    let tool_calls = msg
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .filter_map(incoming_tool_call_to_input)
        .collect();
    ChatMessageInput {
        role: msg.role,
        content,
        reasoning_content: msg.reasoning_content.or(msg.reasoning),
        name: msg.name,
        tool_call_id: msg.tool_call_id,
        tool_calls,
    }
}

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

fn push_responses_item(msgs: &mut Vec<ChatMessageInput>, item: &Value) {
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
                    let output = responses_content_text(obj.get("output"));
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
                        let content = responses_content_text(obj.get("content"));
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
}

fn parse_responses_messages(
    instructions: Option<&str>,
    input: Option<&Value>,
) -> Vec<ChatMessageInput> {
    let mut msgs = Vec::new();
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
                push_responses_item(&mut msgs, item);
            }
        }
        Some(v @ Value::Object(_)) => push_responses_item(&mut msgs, v),
        _ => {}
    }
    msgs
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
}

#[derive(Clone)]
struct StreamCtx {
    tx: mpsc::Sender<String>,
    id: String,
    model_name: String,
    created: u64,
    include_usage: bool,
    mode: StreamMode,
}

impl StreamCtx {
    fn send_raw(&self, chunk: String) -> bool {
        self.tx.blocking_send(chunk).is_ok()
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

    fn send_start(&self) -> bool {
        match &self.mode {
            StreamMode::ChatCompletions => {
                self.send_chat_delta(json!({"role": "assistant"}), None)
            }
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

/// Run one full chat completion: prefix-cached prefill, optional DFlash-2
/// greedy/sampled speculative decode, parser accumulation, and streaming emits.
fn generate_inner(
    state: &AppState,
    prompt_tokens: &[u32],
    opts: GenOptions,
    stream: Option<StreamCtx>,
) -> Result<GenOutcome> {
    let model_arc = state.model.clone();
    let mut model = model_arc
        .lock()
        .map_err(|_| anyhow::anyhow!("model lock poisoned"))?;

    let prompt_len = prompt_tokens.len();
    let t_prefill = Instant::now();
    let (mut logits, cached_tokens) = model
        .prefill_with_prefix_cache(prompt_tokens)
        .context("prefill failed")?;
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let t_decode = Instant::now();

    let GenOptions {
        max_tokens,
        params,
        stops,
        tool_defs,
        extract_reasoning,
        prefilled_to_user,
    } = opts;

    let mut parser = MuseGlimmerParser::new(&tool_defs, extract_reasoning, prefilled_to_user);
    let mut processor = Processor::new(stream, stops.clone());
    let mut pos = prompt_len;
    let mut generated_count = 0usize;
    let mut finish_mode = FinishMode::Stop;
    let mut draft_drafted = 0usize;
    let mut draft_accepted = 0usize;

    let eos = state.tokenizer.eos_id();
    let eot = state.tokenizer.eot_id();
    let use_spec = model.has_dflash2() && state.draft_n > 0;
    let greedy = !(params.temperature > 0.0);

    if greedy {
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: params.seed,
        };
        let mut greedy_sampler = Sampler::new(greedy_params);
        let first = greedy_sampler.sample(&logits);

        if use_spec {
            let mut anchor = first;
            let mut anchor_emitted = false;
            'spec: while generated_count < max_tokens {
                if processor.disconnected {
                    break 'spec;
                }
                if anchor == eos || anchor == eot {
                    finish_mode = FinishMode::Stop;
                    break 'spec;
                }
                if !anchor_emitted {
                    generated_count += 1;
                    let delta = parser.push_token(anchor, &state.tokenizer);
                    if !processor.process_delta(delta) {
                        if processor.stop_seq {
                            finish_mode = FinishMode::StopSequence;
                        }
                        break 'spec;
                    }
                    if generated_count >= max_tokens {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                    if pos >= state.max_ctx {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                }

                let res = model
                    .decode_speculative_step(anchor, pos, state.draft_n)
                    .with_context(|| format!("speculative decode failed at position {pos}"))?;
                draft_drafted += res.n_drafted;
                draft_accepted += res.n_accepted;
                pos += 1 + res.n_accepted;

                let mut next_anchor = None;
                for &tok in &res.tokens {
                    if processor.disconnected {
                        break 'spec;
                    }
                    if tok == eos || tok == eot {
                        finish_mode = FinishMode::Stop;
                        break 'spec;
                    }
                    generated_count += 1;
                    let delta = parser.push_token(tok, &state.tokenizer);
                    if !processor.process_delta(delta) {
                        if processor.stop_seq {
                            finish_mode = FinishMode::StopSequence;
                        }
                        break 'spec;
                    }
                    next_anchor = Some(tok);
                    if generated_count >= max_tokens {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                }
                if pos >= state.max_ctx {
                    finish_mode = FinishMode::Length;
                    break 'spec;
                }
            }
        } else {
            let mut next = first;
            while generated_count < max_tokens {
                if processor.disconnected {
                    break;
                }
                if next == eos || next == eot {
                    finish_mode = FinishMode::Stop;
                    break;
                }
                generated_count += 1;
                let delta = parser.push_token(next, &state.tokenizer);
                if !processor.process_delta(delta) {
                    if processor.stop_seq {
                        finish_mode = FinishMode::StopSequence;
                    }
                    break;
                }
                if generated_count >= max_tokens {
                    finish_mode = FinishMode::Length;
                    break;
                }
                if pos >= state.max_ctx {
                    finish_mode = FinishMode::Length;
                    break;
                }
                next = model
                    .decode_token_greedy(next, pos)
                    .with_context(|| format!("decode failed at position {pos}"))?;
                pos += 1;
            }
        }
    } else {
        let mut sampler = Sampler::new(params);
        if use_spec {
            let first = sampler.sample(&logits);
            let mut anchor = first;
            let mut anchor_emitted = false;
            'spec: while generated_count < max_tokens {
                if processor.disconnected {
                    break 'spec;
                }
                if anchor == eos || anchor == eot {
                    finish_mode = FinishMode::Stop;
                    break 'spec;
                }
                if !anchor_emitted {
                    generated_count += 1;
                    let delta = parser.push_token(anchor, &state.tokenizer);
                    if !processor.process_delta(delta) {
                        if processor.stop_seq {
                            finish_mode = FinishMode::StopSequence;
                        }
                        break 'spec;
                    }
                    if generated_count >= max_tokens {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                    if pos >= state.max_ctx {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                }

                let res = model
                    .decode_speculative_step_sampled(anchor, pos, state.draft_n, &mut sampler)
                    .with_context(|| format!("sampled speculative decode failed at position {pos}"))?;
                draft_drafted += res.n_drafted;
                draft_accepted += res.n_accepted;
                pos += 1 + res.n_accepted;

                let mut next_anchor = None;
                for &tok in &res.tokens {
                    if processor.disconnected {
                        break 'spec;
                    }
                    if tok == eos || tok == eot {
                        finish_mode = FinishMode::Stop;
                        break 'spec;
                    }
                    generated_count += 1;
                    let delta = parser.push_token(tok, &state.tokenizer);
                    if !processor.process_delta(delta) {
                        if processor.stop_seq {
                            finish_mode = FinishMode::StopSequence;
                        }
                        break 'spec;
                    }
                    next_anchor = Some(tok);
                    if generated_count >= max_tokens {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => {
                        finish_mode = FinishMode::Length;
                        break 'spec;
                    }
                }
                if pos >= state.max_ctx {
                    finish_mode = FinishMode::Length;
                    break 'spec;
                }
            }
        } else {
            while generated_count < max_tokens {
                if processor.disconnected {
                    break;
                }
                let next = sampler.sample(&logits);
                if next == eos || next == eot {
                    finish_mode = FinishMode::Stop;
                    break;
                }
                generated_count += 1;
                let delta = parser.push_token(next, &state.tokenizer);
                if !processor.process_delta(delta) {
                    if processor.stop_seq {
                        finish_mode = FinishMode::StopSequence;
                    }
                    break;
                }
                if generated_count >= max_tokens {
                    finish_mode = FinishMode::Length;
                    break;
                }
                if pos >= state.max_ctx {
                    finish_mode = FinishMode::Length;
                    break;
                }
                logits = model
                    .decode_token(next, pos)
                    .with_context(|| format!("decode failed at position {pos}"))?;
                pos += 1;
            }
        }
    }

    if !processor.stop_seq && !processor.disconnected {
        let tail = parser.finish();
        if !processor.process_delta(tail) && processor.stop_seq {
            finish_mode = FinishMode::StopSequence;
        }
    }
    if !processor.stop_seq && !processor.disconnected {
        processor.flush_stream_tail();
    }

    let has_tool_calls = parser.has_tool_calls() || !processor.tool_calls.is_empty();
    let finish_reason = match finish_mode {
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

    let decode_secs = t_decode.elapsed().as_secs_f64();
    let prefill_tok_s = prompt_len as f64 / prefill_secs.max(1e-9);
    let decode_tok_s = generated_count as f64 / decode_secs.max(1e-9);
    let draft_acc = if draft_drafted > 0 {
        draft_accepted as f64 / draft_drafted as f64
    } else {
        0.0
    };
    let content = processor.final_content();
    let reasoning = processor.reasoning;
    let tool_calls = processor.tool_calls;

    tracing::info!(
        prompt_tokens = prompt_len,
        cached_tokens = cached_tokens,
        completion_tokens = generated_count,
        prefill_tok_s = prefill_tok_s,
        decode_tok_s = decode_tok_s,
        draft_acc = draft_acc,
        finish_reason = finish_reason,
        "chat completion finished"
    );

    Ok(GenOutcome {
        result: GenResult {
            reasoning,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens: prompt_len,
            cached_tokens,
            completion_tokens: generated_count,
        },
        disconnected: processor.disconnected,
    })
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.alias,
        "max_ctx": state.max_ctx,
    }))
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
    let chat_msgs: Vec<ChatMessageInput> = messages
        .into_iter()
        .map(chat_message_to_input)
        .collect();
    let bos = bos_token_string(&state.tokenizer);
    let prompt = render_muse_glimmer_prompt(&bos, &chat_msgs, &tool_defs, &prompt_opts);
    let prompt_tokens = state.tokenizer.encode(&prompt, false);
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
        let (tx, rx) = mpsc::channel::<String>(64);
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
            mode: StreamMode::ChatCompletions,
        };
        let state2 = state.clone();
        let prompt_tokens2 = prompt_tokens.clone();
        tokio::task::spawn_blocking(move || {
            if !stream_ctx.send_start() {
                return;
            }
            match generate_inner(&state2, &prompt_tokens2, gen_opts, Some(stream_ctx.clone())) {
                Ok(outcome) => {
                    if !outcome.disconnected {
                        stream_ctx.send_finish(&outcome.result);
                    }
                }
                Err(e) => {
                    tracing::error!("streaming generation failed: {e:#}");
                    stream_ctx.send_error(&format!("{e:#}"));
                }
            }
        });

        let stream = ReceiverStream::new(rx)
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
        let blocking = move || -> Result<GenOutcome> {
            generate_inner(&state, &prompt_tokens, gen_opts, None)
        };
        let outcome = tokio::task::spawn_blocking(blocking)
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

    let chat_msgs = parse_responses_messages(instructions.as_deref(), input.as_ref());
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
    let prompt_tokens = state.tokenizer.encode(&prompt, false);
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
        let (tx, rx) = mpsc::channel::<String>(64);
        let stream_ctx = StreamCtx {
            tx,
            id: id.clone(),
            model_name: model_name.clone(),
            created,
            include_usage: false,
            mode: StreamMode::Responses(Arc::new(StdMutex::new(
                ResponsesStreamState::default(),
            ))),
        };
        let state2 = state.clone();
        let prompt_tokens2 = prompt_tokens.clone();
        tokio::task::spawn_blocking(move || {
            if !stream_ctx.send_start() {
                return;
            }
            match generate_inner(&state2, &prompt_tokens2, gen_opts, Some(stream_ctx.clone())) {
                Ok(outcome) => {
                    if !outcome.disconnected {
                        stream_ctx.send_finish(&outcome.result);
                    }
                }
                Err(e) => {
                    tracing::error!("responses streaming generation failed: {e:#}");
                    stream_ctx.send_error(&format!("{e:#}"));
                }
            }
        });

        let stream = ReceiverStream::new(rx)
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
        let blocking = move || -> Result<GenOutcome> {
            generate_inner(&state, &prompt_tokens, gen_opts, None)
        };
        let outcome = tokio::task::spawn_blocking(blocking)
            .await
            .map_err(|e| ApiError::internal(format!("blocking task failed: {e}")))?
            .map_err(|e| ApiError::internal(format!("{e:#}")))?;
        let body = build_responses_object(&id, created, &model_name, &outcome.result);
        Ok(Json(body).into_response())
    }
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

    let gguf = GgufFile::open(&args.model)?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let cfg = gguf.model_config(args.max_ctx, global_kv)?;
    tracing::info!(
        "loading model: {} layers, embd={}, vocab={}, max_ctx={}, global_kv={:?}, ubatch={}",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_vocab,
        cfg.max_ctx,
        cfg.global_kv_dtype,
        args.ubatch
    );
    let mut model = MuseGlimmerModel::load_with_ubatch(&gguf, args.max_ctx, global_kv, args.ubatch)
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
            args.draft_n,
            args.draft_p_min
        );
    }
    tracing::info!(
        "DFlash-2 speculative decoding available: {} (greedy + sampled requests with temperature > 0)",
        model.has_dflash2()
    );
    drop(gguf);

    let state = Arc::new(AppState {
        model: Arc::new(StdMutex::new(model)),
        tokenizer,
        max_ctx: args.max_ctx,
        alias: args.alias.clone(),
        draft_n: args.draft_n,
        default_max_tokens: args.default_max_tokens,
        default_temperature: args.default_temperature,
        default_reasoning_effort,
    });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    tracing::info!("baku2_server listening on http://{addr} (alias={})", args.alias);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;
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
        let input = chat_message_to_input(req.messages.into_iter().nth(2).unwrap());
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
        assert_eq!(args.draft_n, 5);
        assert!((args.draft_p_min - 0.25).abs() < 1e-6);
        assert!(args.no_cuda_graph);
        assert_eq!(args.global_kv, "q4_1");
        assert_eq!(args.ubatch, 1024);
        assert_eq!(args.default_max_tokens, 8192);
        assert!((args.default_temperature - 1.0).abs() < 1e-6);
        assert_eq!(args.default_reasoning_effort, "high");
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
        assert_eq!(args.ubatch, 512);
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
        let msgs = parse_responses_messages(req.instructions.as_deref(), req.input.as_ref());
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
        let msgs = parse_responses_messages(req.instructions.as_deref(), req.input.as_ref());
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

}

//! `baku2_server` — OpenAI-compatible async HTTP server for Muse Glimmer 1.5 30B.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE and non-streaming JSON)

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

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

use baku2::gguf::GgufFile;
use baku2::model::MuseGlimmerModel;
use baku2::sampler::Sampler;
use baku2::tokenizer::BpeTokenizer;
use baku2::types::{KvDtype, SamplingParams};

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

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
}

struct AppState {
    model: tokio::sync::Mutex<MuseGlimmerModel>,
    tokenizer: BpeTokenizer,
    max_ctx: usize,
    alias: String,
    draft_n: usize,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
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
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    content: MessageContent,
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

fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Drain the longest valid UTF-8 prefix from `pending`, retaining any
/// incomplete trailing multi-byte sequence for the next token.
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

fn generated_hits_stop(
    tokenizer: &BpeTokenizer,
    generated: &[u32],
    stops: &[String],
) -> bool {
    if stops.is_empty() {
        return false;
    }
    earliest_stop(&tokenizer.decode(generated), stops).is_some()
}

enum StreamEmit {
    Continue,
    StopSequence,
    Disconnected,
}

/// Decode one token into the SSE stream safely (including split UTF-8),
/// checking stop sequences as soon as each token is emitted.
#[allow(clippy::too_many_arguments)]
async fn stream_emit_token(
    token: u32,
    tokenizer: &BpeTokenizer,
    tx: &mpsc::Sender<String>,
    id: &str,
    model_name: &str,
    created: u64,
    pending_bytes: &mut Vec<u8>,
    accumulated: &mut String,
    emitted_len: &mut usize,
    stops: &[String],
) -> StreamEmit {
    let bytes = tokenizer.decode_token_bytes(token);
    pending_bytes.extend_from_slice(&bytes);
    let delta = drain_utf8(pending_bytes);
    if !delta.is_empty() {
        accumulated.push_str(&delta);
    }

    if let Some(stop_pos) = earliest_stop(accumulated, stops) {
        if stop_pos > *emitted_len {
            let to_send = accumulated[*emitted_len..stop_pos].to_string();
            let chunk = build_chunk(
                id,
                model_name,
                created,
                json!({"content": to_send}),
                None,
            );
            if tx.send(chunk).await.is_err() {
                return StreamEmit::Disconnected;
            }
        }
        accumulated.truncate(stop_pos);
        return StreamEmit::StopSequence;
    }

    if accumulated.len() > *emitted_len {
        let to_send = accumulated[*emitted_len..].to_string();
        let chunk = build_chunk(
            id,
            model_name,
            created,
            json!({"content": to_send}),
            None,
        );
        if tx.send(chunk).await.is_err() {
            return StreamEmit::Disconnected;
        }
        *emitted_len = accumulated.len();
    }
    StreamEmit::Continue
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

    let messages: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content.into_text()))
        .collect();
    let prompt = state.tokenizer.format_chat_prompt(&messages);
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
    let requested_max = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(256);
    let max_tokens = requested_max.clamp(1, available);

    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(64),
        seed: req.seed.unwrap_or(default_seed),
    };
    let stops = req.stop.map(Stop::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| state.alias.clone());
    let id = new_completion_id();
    let created = unix_secs();

    if req.stream {
        let (tx, rx) = mpsc::channel::<String>(64);
        let state2 = state.clone();
        let id2 = id.clone();
        let model_name2 = model_name.clone();
        tokio::spawn(async move {
            stream_generation(
                state2,
                prompt_tokens,
                max_tokens,
                params,
                stops,
                id2,
                model_name2,
                created,
                tx,
            )
            .await;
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
        let result = generate_once(
            &state,
            prompt_tokens.len(),
            &prompt_tokens,
            max_tokens,
            params,
            &stops,
        )
        .await
        .map_err(|e| ApiError::internal(format!("{e:#}")))?;

        let prompt_tok_count = result.prompt_tokens;
        let completion_tok_count = result.completion_tokens;
        let body = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.text,
                },
                "finish_reason": result.finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tok_count,
                "completion_tokens": completion_tok_count,
                "total_tokens": prompt_tok_count + completion_tok_count,
            },
        });
        Ok(Json(body).into_response())
    }
}

struct OnceResult {
    text: String,
    finish_reason: &'static str,
    prompt_tokens: usize,
    completion_tokens: usize,
}

async fn generate_once(
    state: &Arc<AppState>,
    prompt_len: usize,
    prompt_tokens: &[u32],
    max_tokens: usize,
    params: SamplingParams,
    stops: &[String],
) -> Result<OnceResult> {
    let mut model = state.model.lock().await;
    model.reset_cache().context("reset_cache failed")?;
    let mut logits = model.prefill(prompt_tokens).context("prefill failed")?;
    let mut pos = prompt_len;
    let mut generated: Vec<u32> = Vec::new();
    let mut finish_reason: &'static str = "length";
    let eos = state.tokenizer.eos_id();
    let eot = state.tokenizer.eot_id();

    if params.temperature <= 0.0 {
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: params.seed,
        };
        let mut greedy_sampler = Sampler::new(greedy_params);
        let first = greedy_sampler.sample(&logits);

        if model.has_dflash2() && state.draft_n > 0 {
            let mut anchor = first;
            let mut anchor_emitted = false;
            'spec: while generated.len() < max_tokens {
                if anchor == eos || anchor == eot {
                    finish_reason = "stop";
                    break;
                }
                if !anchor_emitted {
                    generated.push(anchor);
                    if generated.len() >= max_tokens {
                        finish_reason = "length";
                        break 'spec;
                    }
                    if generated_hits_stop(&state.tokenizer, &generated, stops) {
                        finish_reason = "stop";
                        break 'spec;
                    }
                    if pos >= state.max_ctx {
                        finish_reason = "length";
                        break 'spec;
                    }
                }

                let res = model
                    .decode_speculative_step(anchor, pos, state.draft_n)
                    .with_context(|| format!("speculative decode failed at position {pos}"))?;
                // `SpecStepResult::tokens` contains the newly emitted tokens
                // (accepted drafts + bonus/corrected token), excluding anchor.
                let extras = &res.tokens[..];
                pos += 1 + res.n_accepted;

                let mut next_anchor = None;
                for &tok in extras {
                    if tok == eos || tok == eot {
                        finish_reason = "stop";
                        break 'spec;
                    }
                    generated.push(tok);
                    next_anchor = Some(tok);
                    if generated.len() >= max_tokens {
                        finish_reason = "length";
                        break 'spec;
                    }
                    if generated_hits_stop(&state.tokenizer, &generated, stops) {
                        finish_reason = "stop";
                        break 'spec;
                    }
                }
                match next_anchor {
                    Some(tok) => {
                        anchor = tok;
                        anchor_emitted = true;
                    }
                    None => {
                        finish_reason = "length";
                        break 'spec;
                    }
                }
                if pos >= state.max_ctx {
                    finish_reason = "length";
                    break 'spec;
                }
            }
        } else {
            let mut next = first;
            while generated.len() < max_tokens {
                if next == eos || next == eot {
                    finish_reason = "stop";
                    break;
                }
                generated.push(next);
                if generated.len() >= max_tokens {
                    finish_reason = "length";
                    break;
                }
                if generated_hits_stop(&state.tokenizer, &generated, stops) {
                    finish_reason = "stop";
                    break;
                }
                if pos >= state.max_ctx {
                    finish_reason = "length";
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
        while generated.len() < max_tokens {
            let next = sampler.sample(&logits);
            if next == eos || next == eot {
                finish_reason = "stop";
                break;
            }
            generated.push(next);
            if generated.len() >= max_tokens {
                finish_reason = "length";
                break;
            }
            if generated_hits_stop(&state.tokenizer, &generated, stops) {
                finish_reason = "stop";
                break;
            }
            if pos >= state.max_ctx {
                finish_reason = "length";
                break;
            }
            logits = model
                .decode_token(next, pos)
                .with_context(|| format!("decode failed at position {pos}"))?;
            pos += 1;
        }
    }

    let mut text = state.tokenizer.decode(&generated);
    if let Some(stop_pos) = earliest_stop(&text, stops) {
        text.truncate(stop_pos);
        finish_reason = "stop";
    }

    Ok(OnceResult {
        text,
        finish_reason,
        prompt_tokens: prompt_len,
        completion_tokens: generated.len(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn stream_generation(
    state: Arc<AppState>,
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    params: SamplingParams,
    stops: Vec<String>,
    id: String,
    model_name: String,
    created: u64,
    tx: mpsc::Sender<String>,
) {
    // Initial role chunk.
    let role_chunk = build_chunk(
        &id,
        &model_name,
        created,
        json!({"role": "assistant", "content": ""}),
        None,
    );
    if tx.send(role_chunk).await.is_err() {
        return;
    }

    let prompt_len = prompt_tokens.len();
    let result: Result<&'static str> = async {
        let mut model = state.model.lock().await;
        model.reset_cache().context("reset_cache failed")?;
        let mut logits = model.prefill(&prompt_tokens).context("prefill failed")?;
        let mut pos = prompt_len;
        let mut generated_count = 0usize;
        let mut finish_reason: &'static str = "length";
        let mut pending_bytes: Vec<u8> = Vec::new();
        let mut accumulated = String::new();
        let mut emitted_len = 0usize;
        let eos = state.tokenizer.eos_id();
        let eot = state.tokenizer.eot_id();

        if params.temperature <= 0.0 {
            let greedy_params = SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: params.seed,
            };
            let mut greedy_sampler = Sampler::new(greedy_params);
            let first = greedy_sampler.sample(&logits);

            if model.has_dflash2() && state.draft_n > 0 {
                let mut anchor = first;
                let mut anchor_emitted = false;
                'spec: while generated_count < max_tokens {
                    if anchor == eos || anchor == eot {
                        finish_reason = "stop";
                        break;
                    }
                    if !anchor_emitted {
                        generated_count += 1;
                        match stream_emit_token(
                            anchor,
                            &state.tokenizer,
                            &tx,
                            &id,
                            &model_name,
                            created,
                            &mut pending_bytes,
                            &mut accumulated,
                            &mut emitted_len,
                            &stops,
                        )
                        .await
                        {
                            StreamEmit::Continue => {}
                            StreamEmit::StopSequence => {
                                finish_reason = "stop";
                                break 'spec;
                            }
                            StreamEmit::Disconnected => return Ok("stop"),
                        }
                        if generated_count >= max_tokens {
                            finish_reason = "length";
                            break 'spec;
                        }
                        if pos >= state.max_ctx {
                            finish_reason = "length";
                            break 'spec;
                        }
                    }

                    let res = model
                        .decode_speculative_step(anchor, pos, state.draft_n)
                        .with_context(|| format!("speculative decode failed at position {pos}"))?;
                    // `SpecStepResult::tokens` contains the newly emitted tokens
                    // (accepted drafts + bonus/corrected token), excluding anchor.
                    let extras = &res.tokens[..];
                    pos += 1 + res.n_accepted;

                    let mut next_anchor = None;
                    for &tok in extras {
                        if tok == eos || tok == eot {
                            finish_reason = "stop";
                            break 'spec;
                        }
                        generated_count += 1;
                        match stream_emit_token(
                            tok,
                            &state.tokenizer,
                            &tx,
                            &id,
                            &model_name,
                            created,
                            &mut pending_bytes,
                            &mut accumulated,
                            &mut emitted_len,
                            &stops,
                        )
                        .await
                        {
                            StreamEmit::Continue => {}
                            StreamEmit::StopSequence => {
                                finish_reason = "stop";
                                break 'spec;
                            }
                            StreamEmit::Disconnected => return Ok("stop"),
                        }
                        next_anchor = Some(tok);
                        if generated_count >= max_tokens {
                            finish_reason = "length";
                            break 'spec;
                        }
                    }
                    match next_anchor {
                        Some(tok) => {
                            anchor = tok;
                            anchor_emitted = true;
                        }
                        None => {
                            finish_reason = "length";
                            break 'spec;
                        }
                    }
                    if pos >= state.max_ctx {
                        finish_reason = "length";
                        break 'spec;
                    }
                }
            } else {
                let mut next = first;
                while generated_count < max_tokens {
                    if next == eos || next == eot {
                        finish_reason = "stop";
                        break;
                    }
                    generated_count += 1;
                    match stream_emit_token(
                        next,
                        &state.tokenizer,
                        &tx,
                        &id,
                        &model_name,
                        created,
                        &mut pending_bytes,
                        &mut accumulated,
                        &mut emitted_len,
                        &stops,
                    )
                    .await
                    {
                        StreamEmit::Continue => {}
                        StreamEmit::StopSequence => {
                            finish_reason = "stop";
                            break;
                        }
                        StreamEmit::Disconnected => return Ok("stop"),
                    }
                    if generated_count >= max_tokens {
                        finish_reason = "length";
                        break;
                    }
                    if pos >= state.max_ctx {
                        finish_reason = "length";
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
            while generated_count < max_tokens {
                let next = sampler.sample(&logits);
                if next == eos || next == eot {
                    finish_reason = "stop";
                    break;
                }
                generated_count += 1;
                match stream_emit_token(
                    next,
                    &state.tokenizer,
                    &tx,
                    &id,
                    &model_name,
                    created,
                    &mut pending_bytes,
                    &mut accumulated,
                    &mut emitted_len,
                    &stops,
                )
                .await
                {
                    StreamEmit::Continue => {}
                    StreamEmit::StopSequence => {
                        finish_reason = "stop";
                        break;
                    }
                    StreamEmit::Disconnected => return Ok("stop"),
                }
                if generated_count >= max_tokens {
                    finish_reason = "length";
                    break;
                }
                if pos >= state.max_ctx {
                    finish_reason = "length";
                    break;
                }
                logits = model
                    .decode_token(next, pos)
                    .with_context(|| format!("decode failed at position {pos}"))?;
                pos += 1;
            }
        }
        Ok(finish_reason)
    }
    .await;

    match result {
        Ok(finish_reason) => {
            let final_chunk = build_chunk(&id, &model_name, created, json!({}), Some(finish_reason));
            let _ = tx.send(final_chunk).await;
        }
        Err(e) => {
            tracing::error!("streaming generation failed: {e:#}");
            let error_event = sse_data(&json!({
                "error": {"message": format!("{e:#}"), "type": "server_error"}
            }));
            let _ = tx.send(error_event).await;
        }
    }
    let _ = tx.send("data: [DONE]\n\n".to_string()).await;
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
        .with_state(state)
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

    let gguf = GgufFile::open(&args.model)?;
    let tokenizer = BpeTokenizer::from_gguf(&gguf)?;
    let cfg = gguf.model_config(args.max_ctx, global_kv)?;
    tracing::info!(
        "loading model: {} layers, embd={}, vocab={}, max_ctx={}, global_kv={:?}",
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_vocab,
        cfg.max_ctx,
        cfg.global_kv_dtype
    );
    let mut model = MuseGlimmerModel::load(&gguf, args.max_ctx, global_kv)
        .context("failed to load Muse Glimmer model")?;
    model.reset_cache().context("failed to reset KV cache")?;
    if args.no_cuda_graph {
        model.set_use_cuda_graph(false);
        tracing::info!("CUDA Graph decode disabled (--no-cuda-graph)");
    }
    model.set_draft_p_min(args.draft_p_min);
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
        "DFlash-2 speculative decoding available: {} (greedy requests with temperature <= 0)",
        model.has_dflash2()
    );
    drop(gguf);

    let state = Arc::new(AppState {
        model: tokio::sync::Mutex::new(model),
        tokenizer,
        max_ctx: args.max_ctx,
        alias: args.alias.clone(),
        draft_n: args.draft_n,
    });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    tracing::info!("baku2_server listening on http://{addr} (alias={})", args.alias);
    axum::serve(listener, app)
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
        let texts: Vec<String> = req.messages.into_iter().map(|m| m.content.into_text()).collect();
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
    }
}

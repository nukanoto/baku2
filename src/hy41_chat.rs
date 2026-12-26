//! Tencent Hy4.1-flash (`hy_v4_flash`) chat template renderer and streaming
//! output parser.
//!
//! Mirrors the model's Jinja `tokenizer.chat_template`:
//! - `<｜hy_start:opensource｜>role<｜hy_middle:opensource｜>...<｜hy_end:opensource｜>`
//! - `<｜reasoning_mode:opensource｜>reasoning_effort:high|no_think`
//! - `<think:opensource>` / `</think:opensource>`
//! - `<tool_calls:opensource>` / `<tool_call:opensource>` with
//!   `<arg_key:opensource>` / `<arg_value:opensource>` pairs
//! - `<tool_response:opensource>...</tool_response:opensource>`
//!
//! Shared types (`ChatMessageInput`, `ToolDefinition`, `ToolCallInput`,
//! `ParsedToolCall`, `ParsedDelta`) are reused from [`crate::chat_template`].

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{ensure, Result};
use serde_json::{Map, Number, Value};

use crate::chat_template::{
    ChatMessageInput, ParsedDelta, ParsedToolCall, ToolCallInput, ToolDefinition,
};
use crate::hy41_model::{MultimodalPrompt, ENGRAM_DEAD_TOKEN};
use crate::tokenizer::BpeTokenizer;
use crate::vision::{EncodedImage, Hy41VisionEncoder};

/// `<｜hy_image▁start:opensource｜>` token id.
pub const HY41_IMAGE_START_ID: u32 = 120118;
/// `<｜hy_image▁end:opensource｜>` token id.
pub const HY41_IMAGE_END_ID: u32 = 120119;
/// Private-use marker prefix inserted into rendered prompts for each image.
pub const HY41_IMAGE_PLACEHOLDER_PREFIX: &str = "\u{E000}BAKU2_IMG_";
/// Private-use marker suffix closing an image placeholder.
pub const HY41_IMAGE_PLACEHOLDER_SUFFIX: &str = "\u{E001}";

/// Build the inline image placeholder string for image index `idx`.
pub fn hy41_image_placeholder(idx: usize) -> String {
    format!("{HY41_IMAGE_PLACEHOLDER_PREFIX}{idx}{HY41_IMAGE_PLACEHOLDER_SUFFIX}")
}

/// Build a [`MultimodalPrompt`] from a rendered Hy4.1 chat prompt containing
/// inline [`hy41_image_placeholder`] markers and the raw image bytes.
///
/// Text segments are tokenized and assigned scalar M-RoPE positions
/// `[rope_pos, rope_pos, rope_pos]`. Each image placeholder is replaced by
/// `HY41_IMAGE_START_ID`, the encoded image token grid (tokens carry
/// [`ENGRAM_DEAD_TOKEN`] and 2D `(t, y, x)` M-RoPE positions), and
/// `HY41_IMAGE_END_ID`.
pub fn build_hy41_multimodal_prompt(
    tokenizer: &BpeTokenizer,
    vision: &mut Hy41VisionEncoder,
    rendered_prompt: &str,
    raw_images: &[Vec<u8>],
) -> Result<MultimodalPrompt> {
    build_hy41_multimodal_prompt_with(tokenizer, rendered_prompt, raw_images.len(), |idx| {
        vision.encode_image_bytes(&raw_images[idx])
    })
}

/// Core multimodal prompt builder parameterized by an image encoder closure
/// (kept separate from [`Hy41VisionEncoder`] so it can be unit-tested on hosts
/// without CUDA).
fn build_hy41_multimodal_prompt_with<F>(
    tokenizer: &BpeTokenizer,
    rendered_prompt: &str,
    n_images: usize,
    mut encode_image: F,
) -> Result<MultimodalPrompt>
where
    F: FnMut(usize) -> Result<EncodedImage>,
{
    let mut tokens: Vec<u32> = Vec::new();
    let mut mrope_pos: Vec<[i32; 3]> = Vec::new();
    let mut image_spans: Vec<(usize, usize, Vec<u16>)> = Vec::new();
    let mut rope_pos: i32 = 0;
    let mut rest = rendered_prompt;

    loop {
        let Some(start) = rest.find(HY41_IMAGE_PLACEHOLDER_PREFIX) else {
            break;
        };
        let prefix_end = start + HY41_IMAGE_PLACEHOLDER_PREFIX.len();
        let after_prefix = &rest[prefix_end..];
        let Some(suffix_rel) = after_prefix.find(HY41_IMAGE_PLACEHOLDER_SUFFIX) else {
            break;
        };
        let digits = &after_prefix[..suffix_rel];
        let Ok(idx) = digits.parse::<usize>() else {
            break;
        };

        let text_seg = &rest[..start];
        if !text_seg.is_empty() {
            for t in tokenizer.encode(text_seg, false) {
                tokens.push(t);
                mrope_pos.push([rope_pos, rope_pos, rope_pos]);
                rope_pos += 1;
            }
        }

        ensure!(
            idx < n_images,
            "image placeholder index {idx} out of range for {n_images} provided image(s)"
        );
        tokens.push(HY41_IMAGE_START_ID);
        mrope_pos.push([rope_pos, rope_pos, rope_pos]);
        rope_pos += 1;

        let enc = encode_image(idx)?;
        let grid_nx = enc.grid_nx;
        let grid_ny = enc.grid_ny;
        ensure!(
            grid_nx > 0 && grid_ny > 0,
            "vision encoder returned empty token grid {grid_nx}x{grid_ny}"
        );
        ensure!(
            enc.n_tokens == grid_nx * grid_ny,
            "vision encoder n_tokens {} != grid_nx {grid_nx} * grid_ny {grid_ny}",
            enc.n_tokens
        );
        let start_idx = tokens.len();
        let n_tokens = enc.n_tokens;
        image_spans.push((start_idx, n_tokens, enc.embd_f16));
        for i in 0..n_tokens {
            tokens.push(ENGRAM_DEAD_TOKEN);
            let y = (i / grid_nx) as i32;
            let x = (i % grid_nx) as i32;
            mrope_pos.push([rope_pos, rope_pos + y, rope_pos + x]);
        }
        rope_pos += grid_nx.max(grid_ny) as i32;

        tokens.push(HY41_IMAGE_END_ID);
        mrope_pos.push([rope_pos, rope_pos, rope_pos]);
        rope_pos += 1;

        let consumed = prefix_end + suffix_rel + HY41_IMAGE_PLACEHOLDER_SUFFIX.len();
        rest = &rest[consumed..];
    }

    if !rest.is_empty() {
        for t in tokenizer.encode(rest, false) {
            tokens.push(t);
            mrope_pos.push([rope_pos, rope_pos, rope_pos]);
            rope_pos += 1;
        }
    }

    Ok(MultimodalPrompt {
        tokens,
        mrope_pos,
        next_rope_pos: rope_pos,
        image_spans,
    })
}

const HY_START: &str = "<｜hy_start:opensource｜>";
const HY_MIDDLE: &str = "<｜hy_middle:opensource｜>";
const HY_END: &str = "<｜hy_end:opensource｜>";
const REASONING_MODE_TOKEN: &str = "<｜reasoning_mode:opensource｜>";

const THINK_BEGIN: &str = "<think:opensource>";
const THINK_END: &str = "</think:opensource>";
const TOOLCALLS_BEGIN: &str = "<tool_calls:opensource>";
const TOOLCALLS_END: &str = "</tool_calls:opensource>";
const TOOLCALL_BEGIN: &str = "<tool_call:opensource>";
const TOOLCALL_END: &str = "</tool_call:opensource>";
const ARGKEY_BEGIN: &str = "<arg_key:opensource>";
const ARGKEY_END: &str = "</arg_key:opensource>";
const ARGVALUE_BEGIN: &str = "<arg_value:opensource>";
const ARGVALUE_END: &str = "</arg_value:opensource>";
const TOOLRESPONSE_BEGIN: &str = "<tool_response:opensource>";
const TOOLRESPONSE_END: &str = "</tool_response:opensource>";

static GLOBAL_HY41_TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Prompt options / effort normalization
// ---------------------------------------------------------------------------

/// Normalize OpenAI/Anthropic/client reasoning effort strings to Hy4.1's two
/// template modes: `"no_think"` or `"high"`.
pub fn normalize_hy41_reasoning_effort(effort: &str) -> &'static str {
    match effort.trim().to_ascii_lowercase().as_str() {
        "no_think" | "none" | "nothink" | "off" | "disabled" => "no_think",
        _ => "high",
    }
}

/// Options for rendering a Hy4.1-flash chat prompt.
#[derive(Debug, Clone)]
pub struct Hy41PromptOptions {
    /// Append the assistant generation header (default: true).
    pub add_generation_prompt: bool,
    /// `"high"` / `"no_think"` (also accepts "none", "low", "medium",
    /// "xhigh" and normalizes them).
    pub reasoning_effort: String,
    /// Whether historical assistant reasoning is preserved. `None` defaults to
    /// `!tools.is_empty()` exactly like the Jinja template.
    pub preserved_thinking: Option<bool>,
}

impl Default for Hy41PromptOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            reasoning_effort: "high".to_string(),
            preserved_thinking: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Prompt rendering
// ---------------------------------------------------------------------------

fn json_string(s: &str) -> String {
    serde_json::to_string(&Value::String(s.to_string()))
        .unwrap_or_else(|_| "\"\"".to_string())
}

fn json_value_string(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_string())
}

/// Mirrors the template's `tool_to_json(tool)` macro: drops `defer_loading`
/// and `strict`, writes `"key": tojson(value)` entries with `, ` separators.
fn tool_to_json(tool: &ToolDefinition) -> String {
    let mut out = String::from("{");
    out.push_str("\"name\": ");
    out.push_str(&json_string(&tool.name));
    if let Some(desc) = &tool.description {
        out.push_str(", \"description\": ");
        out.push_str(&json_string(desc));
    }
    out.push_str(", \"parameters\": ");
    out.push_str(&json_value_string(&tool.parameters));
    out.push('}');
    out
}

fn render_tools_prompt(tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.");
    out.push_str("\n\nYou are provided with function signatures within <tools></tools> XML tags:");
    out.push_str("\n<tools>\n");
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&tool_to_json(tool));
    }
    out.push_str("\n</tools>\n\n");
    out.push_str("For function call returns, you should first print ");
    out.push_str(TOOLCALLS_BEGIN);
    out.push_str("\nFor each function call, you should return object like:\n");
    out.push_str(TOOLCALL_BEGIN);
    out.push_str("{function-name}");
    out.push_str(ARGKEY_BEGIN);
    out.push_str("{arg-key-1}");
    out.push_str(ARGKEY_END);
    out.push_str(ARGVALUE_BEGIN);
    out.push_str("{arg-value-1}");
    out.push_str(ARGVALUE_END);
    out.push_str(ARGKEY_BEGIN);
    out.push_str("{arg-key-2}");
    out.push_str(ARGKEY_END);
    out.push_str(ARGVALUE_BEGIN);
    out.push_str("{arg-value-2}");
    out.push_str(ARGVALUE_END);
    out.push_str("...");
    out.push_str(TOOLCALL_END);
    out.push_str("\nAt the end of function call returns, you should print ");
    out.push_str(TOOLCALLS_END);
    out
}

fn render_content(content: Option<&str>) -> String {
    content.unwrap_or("").to_string()
}

fn parse_arguments_object(value: &Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map.clone(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        },
        _ => Map::new(),
    }
}

fn render_tool_call(tc: &ToolCallInput) -> String {
    let args = parse_arguments_object(&tc.arguments);
    let mut out = String::new();
    out.push_str(TOOLCALL_BEGIN);
    out.push_str(&tc.name);
    for (key, value) in &args {
        out.push_str(ARGKEY_BEGIN);
        out.push_str(key);
        out.push_str(ARGKEY_END);
        out.push_str(ARGVALUE_BEGIN);
        match value {
            Value::String(s) => out.push_str(s),
            other => out.push_str(&json_value_string(other)),
        }
        out.push_str(ARGVALUE_END);
    }
    out.push_str(TOOLCALL_END);
    out
}

fn render_tool_responses(cluster: &[&ChatMessageInput], prev_ids: &[String]) -> String {
    let mut ordered: Vec<&ChatMessageInput> = Vec::with_capacity(cluster.len());
    let mut matched = false;
    if !prev_ids.is_empty() && prev_ids.len() == cluster.len() {
        matched = true;
        for id in prev_ids {
            let mut count = 0usize;
            let mut found: Option<&ChatMessageInput> = None;
            for m in cluster {
                if m.tool_call_id.as_deref() == Some(id.as_str()) {
                    count += 1;
                    found = Some(*m);
                }
            }
            if count == 1 {
                if let Some(m) = found {
                    ordered.push(m);
                }
            } else {
                matched = false;
                break;
            }
        }
    }
    let iter: &[&ChatMessageInput] = if matched { &ordered } else { cluster };
    let mut out = String::new();
    for m in iter {
        out.push_str(TOOLRESPONSE_BEGIN);
        out.push_str(&render_content(m.content.as_deref()));
        out.push_str(TOOLRESPONSE_END);
    }
    out
}

enum NormMsg<'a> {
    Single(&'a ChatMessageInput),
    ToolCluster(Vec<&'a ChatMessageInput>),
}

impl<'a> NormMsg<'a> {
    fn role(&self) -> &str {
        match self {
            NormMsg::Single(m) => m.role.as_str(),
            NormMsg::ToolCluster(_) => "tool",
        }
    }

    fn single(&self) -> &ChatMessageInput {
        match self {
            NormMsg::Single(m) => m,
            NormMsg::ToolCluster(_) => unreachable!("tool cluster is not a single message"),
        }
    }
}

fn merge_tool_responses(messages: &[ChatMessageInput]) -> Vec<NormMsg<'_>> {
    let mut out: Vec<NormMsg<'_>> = Vec::new();
    let mut i = 0usize;
    while i < messages.len() {
        if messages[i].role == "tool" {
            let mut cluster: Vec<&ChatMessageInput> = Vec::new();
            while i < messages.len() && messages[i].role == "tool" {
                cluster.push(&messages[i]);
                i += 1;
            }
            out.push(NormMsg::ToolCluster(cluster));
        } else {
            out.push(NormMsg::Single(&messages[i]));
            i += 1;
        }
    }
    out
}

/// Render a Hy4.1-flash prompt matching the model's Jinja chat template.
pub fn render_hy41_prompt(
    messages: &[ChatMessageInput],
    tools: &[ToolDefinition],
    opts: &Hy41PromptOptions,
) -> String {
    let effort = normalize_hy41_reasoning_effort(&opts.reasoning_effort);
    let preserved_thinking = opts.preserved_thinking.unwrap_or(!tools.is_empty());
    let has_tools = !tools.is_empty();

    let normed = merge_tool_responses(messages);

    let mut last_user_index: i64 = -1;
    for (idx, msg) in normed.iter().enumerate() {
        if msg.role() == "user" {
            last_user_index = idx as i64;
        }
    }
    let has_leading_system = normed
        .first()
        .map(|m| m.role() == "system")
        .unwrap_or(false);

    let mut out = String::new();

    // Synthesize a leading system turn when the conversation has none.
    if !has_leading_system {
        out.push_str(HY_START);
        out.push_str("system");
        out.push_str(HY_MIDDLE);
        if has_tools {
            out.push_str(&render_tools_prompt(tools));
        }
        out.push_str(REASONING_MODE_TOKEN);
        out.push_str("reasoning_effort:");
        out.push_str(effort);
        out.push_str(HY_END);
    }

    let mut prev_tool_call_ids: Vec<String> = Vec::new();
    let mut last_is_assistant = false;
    let n_normed = normed.len();

    for (idx, msg) in normed.iter().enumerate() {
        let is_last = idx + 1 == n_normed;
        match msg.role() {
            "system" => {
                let m = msg.single();
                out.push_str(HY_START);
                out.push_str("system");
                out.push_str(HY_MIDDLE);
                if idx == 0 {
                    if has_tools {
                        out.push_str(&render_tools_prompt(tools));
                    }
                    let content = render_content(m.content.as_deref());
                    if has_tools && !content.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str(&content);
                    out.push_str(REASONING_MODE_TOKEN);
                    out.push_str("reasoning_effort:");
                    out.push_str(effort);
                } else {
                    out.push_str(&render_content(m.content.as_deref()));
                }
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            "user" => {
                let m = msg.single();
                out.push_str(HY_START);
                out.push_str("user");
                out.push_str(HY_MIDDLE);
                out.push_str(&render_content(m.content.as_deref()));
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            "assistant" => {
                let m = msg.single();
                let content_body = render_content(m.content.as_deref());
                let reasoning_text = m
                    .reasoning_content
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("");
                let include_reasoning = effort != "no_think"
                    && (preserved_thinking || (idx as i64) > last_user_index)
                    && !reasoning_text.is_empty();
                let content = if include_reasoning {
                    let mut c = String::new();
                    c.push_str(THINK_BEGIN);
                    c.push_str(reasoning_text);
                    c.push_str(THINK_END);
                    c.push_str(&content_body);
                    c
                } else {
                    let mut c = String::new();
                    c.push_str(THINK_BEGIN);
                    c.push_str(THINK_END);
                    c.push_str(&content_body);
                    c
                };

                out.push_str(HY_START);
                out.push_str("assistant");
                out.push_str(HY_MIDDLE);

                if !m.tool_calls.is_empty() {
                    let mut ids: Vec<String> = Vec::with_capacity(m.tool_calls.len());
                    let mut complete = true;
                    for tc in &m.tool_calls {
                        match tc.id.as_deref().filter(|s| !s.is_empty()) {
                            Some(id) => ids.push(id.to_string()),
                            None => {
                                complete = false;
                                break;
                            }
                        }
                    }
                    prev_tool_call_ids = if complete { ids } else { Vec::new() };
                    out.push_str(&content);
                    out.push_str(TOOLCALLS_BEGIN);
                    for tc in &m.tool_calls {
                        out.push_str(&render_tool_call(tc));
                    }
                    out.push_str(TOOLCALLS_END);
                } else {
                    out.push_str(&content);
                    prev_tool_call_ids.clear();
                }
                // raw_last_assistant / fallback_strategy are not exposed; the
                // assistant turn is always closed.
                out.push_str(HY_END);
                if is_last {
                    last_is_assistant = true;
                }
            }
            "tool" => {
                out.push_str(HY_START);
                out.push_str("tool");
                out.push_str(HY_MIDDLE);
                if let NormMsg::ToolCluster(cluster) = msg {
                    out.push_str(&render_tool_responses(cluster, &prev_tool_call_ids));
                }
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
            other_role => {
                let m = msg.single();
                out.push_str(HY_START);
                out.push_str(other_role);
                out.push_str(HY_MIDDLE);
                out.push_str(&render_content(m.content.as_deref()));
                out.push_str(HY_END);
                prev_tool_call_ids.clear();
            }
        }
    }

    if opts.add_generation_prompt && !last_is_assistant {
        out.push_str(HY_START);
        out.push_str("assistant");
        out.push_str(HY_MIDDLE);
        if effort == "no_think" {
            out.push_str(THINK_BEGIN);
            out.push_str(THINK_END);
        } else {
            out.push_str(THINK_BEGIN);
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Streaming output parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PState {
    Thinking,
    Content,
    ToolBlock,
}

#[derive(Debug, Clone)]
pub struct Hy41Parser {
    tools: Vec<ToolDefinition>,
    state: PState,
    pending: Vec<u8>,
    tool_buf: Vec<u8>,
    saw_tool_call: bool,
    finished: bool,
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn find_earliest_marker(buf: &[u8], markers: &[&[u8]]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (idx, marker) in markers.iter().enumerate() {
        if let Some(pos) = find_subslice(buf, marker) {
            if best.map_or(true, |(bp, _)| pos < bp) {
                best = Some((pos, idx));
            }
        }
    }
    best
}

fn partial_marker_hold(buf: &[u8], markers: &[&[u8]]) -> usize {
    let max_len = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    if max_len <= 1 {
        return 0;
    }
    let max_k = std::cmp::min(buf.len(), max_len - 1);
    for k in (1..=max_k).rev() {
        let suffix = &buf[buf.len() - k..];
        if markers.iter().any(|m| m.len() > k && &m[..k] == suffix) {
            return k;
        }
    }
    0
}

/// Emit a complete UTF-8 prefix of `buf[..limit]` into `out`, retaining any
/// trailing incomplete multi-byte sequence in `buf` for the next token. Only
/// drain up to `limit` bytes; marker-hold bytes at the end are preserved.
fn flush_streaming_prefix(buf: &mut Vec<u8>, mut limit: usize, out: &mut String) {
    while limit > 0 {
        let (valid, bad) = match std::str::from_utf8(&buf[..limit]) {
            Ok(s) => {
                out.push_str(s);
                buf.drain(..limit);
                return;
            }
            Err(e) => (e.valid_up_to(), e.error_len()),
        };
        if valid > 0 {
            if let Ok(s) = std::str::from_utf8(&buf[..valid]) {
                out.push_str(s);
            }
            buf.drain(..valid);
            limit -= valid;
        }
        match bad {
            None => return,
            Some(bad_len) => {
                if bad_len > limit {
                    return;
                }
                out.push('\u{FFFD}');
                buf.drain(..bad_len);
                limit -= bad_len;
            }
        }
    }
}

fn flush_all_lossy(buf: &mut Vec<u8>, out: &mut String) {
    if !buf.is_empty() {
        out.push_str(&String::from_utf8_lossy(buf));
        buf.clear();
    }
}

fn emit_non_whitespace(bytes: &[u8], out: &mut String) {
    let s = String::from_utf8_lossy(bytes);
    if s.chars().any(|c| !c.is_whitespace()) {
        out.push_str(&s);
    }
}

fn json_escape(s: &str) -> String {
    serde_json::to_string(&Value::String(s.to_string()))
        .unwrap_or_else(|_| "\"\"".to_string())
}

fn param_schema_type<'a>(
    tools: &'a [ToolDefinition],
    tool_name: &str,
    param: &str,
) -> Option<&'a str> {
    let def = tools.iter().find(|t| t.name == tool_name)?;
    let schema = def.parameters.get("properties")?.get(param)?;
    match schema.get("type")? {
        Value::String(s) => Some(s.as_str()),
        Value::Array(types) => types
            .iter()
            .filter_map(|v| v.as_str())
            .find(|s| *s != "null"),
        _ => None,
    }
}

fn parse_typed_parameter(
    raw: &str,
    tool_name: &str,
    param: &str,
    tools: &[ToolDefinition],
) -> String {
    let ty = param_schema_type(tools, tool_name, param);
    let trimmed = raw.trim();
    match ty {
        Some("string") | None => json_escape(raw),
        Some("boolean") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Bool(_)) => {
                serde_json::to_string(&v).unwrap_or_else(|_| "false".to_string())
            }
            _ if trimmed.eq_ignore_ascii_case("true") => "true".to_string(),
            _ if trimmed.eq_ignore_ascii_case("false") => "false".to_string(),
            _ => json_escape(raw),
        },
        Some("integer") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Number(_)) if v.as_i64().is_some() || v.as_u64().is_some() => {
                serde_json::to_string(&v).unwrap_or_else(|_| "0".to_string())
            }
            _ => match trimmed.parse::<i64>() {
                Ok(n) => serde_json::to_string(&Value::Number(Number::from(n)))
                    .unwrap_or_else(|_| "0".to_string()),
                Err(_) => json_escape(raw),
            },
        },
        Some("number") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Number(_)) => {
                serde_json::to_string(&v).unwrap_or_else(|_| "0".to_string())
            }
            _ => match trimmed.parse::<f64>() {
                Ok(n) => Number::from_f64(n)
                    .map(|num| {
                        serde_json::to_string(&Value::Number(num))
                            .unwrap_or_else(|_| "0".to_string())
                    })
                    .unwrap_or_else(|| json_escape(raw)),
                Err(_) => json_escape(raw),
            },
        },
        Some("array") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Array(_)) => {
                serde_json::to_string(&v).unwrap_or_else(|_| "[]".to_string())
            }
            _ => json_escape(raw),
        },
        Some("object") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Object(_)) => {
                serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_string())
            }
            _ => json_escape(raw),
        },
        Some(_) => match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| json_escape(raw)),
            Err(_) => json_escape(raw),
        },
    }
}

/// Parse the body of one `<tool_call:opensource>...</tool_call:opensource>`
/// element into `(name, arguments_json_object)`, reconstructing JSON types
/// from the matching [`ToolDefinition`] parameter schema.
fn parse_hy41_tool_call_body(
    body: &str,
    tools: &[ToolDefinition],
) -> Option<(String, String)> {
    let first_arg_idx = match body.find(ARGKEY_BEGIN) {
        Some(idx) => Some(idx),
        None => body.find(ARGVALUE_BEGIN),
    };
    let (name_part, args_start) = match first_arg_idx {
        Some(idx) => (&body[..idx], idx),
        None => (body, body.len()),
    };
    let name = name_part.trim();
    if name.is_empty() {
        return None;
    }

    let mut params: Vec<(String, String)> = Vec::new();
    let mut cursor = args_start;
    while cursor < body.len() {
        let rest = &body[cursor..];
        let Some(rel_key_begin) = rest.find(ARGKEY_BEGIN) else {
            break;
        };
        let key_content_start = cursor + rel_key_begin + ARGKEY_BEGIN.len();
        let after_key_start = &body[key_content_start..];
        let key_end = match after_key_start.find(ARGKEY_END) {
            Some(rel) => key_content_start + rel,
            None => after_key_start
                .find(ARGVALUE_BEGIN)
                .map(|rel| key_content_start + rel)
                .unwrap_or(body.len()),
        };
        let key = body[key_content_start..key_end].trim().to_string();
        let after_key_tag = if body[key_end..].starts_with(ARGKEY_END) {
            key_end + ARGKEY_END.len()
        } else {
            key_end
        };
        let tail_after_key = &body[after_key_tag..];
        let next_key_rel = tail_after_key.find(ARGKEY_BEGIN);
        let next_val_begin_rel = tail_after_key.find(ARGVALUE_BEGIN);
        let next_val_end_rel = tail_after_key.find(ARGVALUE_END);
        let val_content_start = match (next_val_begin_rel, next_val_end_rel, next_key_rel) {
            (Some(vb), _, nk) if nk.map_or(true, |k| vb < k) => {
                after_key_tag + vb + ARGVALUE_BEGIN.len()
            }
            // Tolerate omitted `<arg_value:opensource>` when `</arg_value:opensource>`
            // still closes the value right after `</arg_key:opensource>`.
            (_, Some(ve), nk) if nk.map_or(true, |k| ve < k) => after_key_tag,
            _ => break,
        };
        let after_val = &body[val_content_start..];
        let (raw_val, next_cursor) = match after_val.find(ARGVALUE_END) {
            Some(rel_end) => {
                let end = val_content_start + rel_end;
                (&body[val_content_start..end], end + ARGVALUE_END.len())
            }
            None => {
                let end = after_val
                    .find(ARGKEY_BEGIN)
                    .map(|p| val_content_start + p)
                    .unwrap_or(body.len());
                (&body[val_content_start..end], end)
            }
        };
        if !key.is_empty() {
            let typed = parse_typed_parameter(raw_val, name, &key, tools);
            if let Some(existing) = params.iter_mut().find(|(k, _)| *k == key) {
                existing.1 = typed;
            } else {
                params.push((key, typed));
            }
        }
        if next_cursor <= key_content_start {
            break;
        }
        cursor = next_cursor;
    }

    let mut args = String::from("{");
    for (i, (k, v)) in params.iter().enumerate() {
        if i > 0 {
            args.push(',');
        }
        args.push_str(&json_escape(k));
        args.push(':');
        args.push_str(v);
    }
    args.push('}');
    Some((name.to_string(), args))
}

impl Hy41Parser {
    /// Create a parser for a freshly generated assistant turn. When
    /// `reasoning_effort` normalizes to something other than `"no_think"`, the
    /// prompt ends with `<think:opensource>` so the parser starts in Thinking.
    pub fn new(tools: &[ToolDefinition], reasoning_effort: &str) -> Self {
        let effort = normalize_hy41_reasoning_effort(reasoning_effort);
        Self {
            tools: tools.to_vec(),
            state: if effort == "no_think" {
                PState::Content
            } else {
                PState::Thinking
            },
            pending: Vec::new(),
            tool_buf: Vec::new(),
            saw_tool_call: false,
            finished: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.saw_tool_call
    }

    pub fn push_token(
        &mut self,
        token_id: u32,
        text: &str,
        bytes: &[u8],
        is_special: bool,
    ) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if self.finished {
            return delta;
        }
        let _ = token_id;
        let chunk: &[u8] = if !bytes.is_empty() {
            bytes
        } else {
            text.as_bytes()
        };
        if chunk.is_empty() {
            return delta;
        }
        // Ignore standard structural/control special tokens such as
        // <｜hy_start:opensource｜>/<｜hy_end:opensource｜>, while never
        // discarding non-control text even if flagged special.
        if is_special {
            let control_like = text.is_empty()
                || text.starts_with("<｜")
                || text.starts_with("<|");
            if control_like {
                return delta;
            }
        }

        match self.state {
            PState::Thinking | PState::Content => {
                self.pending.extend_from_slice(chunk);
                self.scan_text(&mut delta);
            }
            PState::ToolBlock => {
                self.tool_buf.extend_from_slice(chunk);
                self.scan_tool_block(&mut delta);
            }
        }
        delta
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if self.finished {
            return delta;
        }
        match self.state {
            PState::Thinking => flush_all_lossy(&mut self.pending, &mut delta.reasoning),
            PState::Content => flush_all_lossy(&mut self.pending, &mut delta.content),
            PState::ToolBlock => {
                if !self.pending.is_empty() {
                    let rest = std::mem::take(&mut self.pending);
                    self.tool_buf.extend_from_slice(&rest);
                }
                let buf = std::mem::take(&mut self.tool_buf);
                self.process_tool_prefix(&buf, &mut delta);
                // Anything left in pending (should be empty) is emitted too.
                flush_all_lossy(&mut self.pending, &mut delta.content);
            }
        }
        self.finished = true;
        delta
    }

    fn parse_and_emit_call(&mut self, body: &str, delta: &mut ParsedDelta) {
        if let Some((name, arguments)) = parse_hy41_tool_call_body(body, &self.tools) {
            let global_id = GLOBAL_HY41_TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
            delta.tool_calls.push(ParsedToolCall {
                id: format!("call_hy41_{global_id}"),
                name,
                arguments,
            });
            self.saw_tool_call = true;
        } else if !body.trim().is_empty() {
            // Never silently drop unrecognized tool-call text.
            delta.content.push_str(body);
        }
    }

    fn scan_text(&mut self, delta: &mut ParsedDelta) {
        let markers: [&[u8]; 4] = [
            THINK_BEGIN.as_bytes(),
            THINK_END.as_bytes(),
            TOOLCALLS_BEGIN.as_bytes(),
            TOOLCALL_BEGIN.as_bytes(),
        ];
        loop {
            if self.pending.is_empty() {
                return;
            }
            if let Some((pos, marker_idx)) = find_earliest_marker(&self.pending, &markers) {
                if pos > 0 {
                    let prefix = String::from_utf8_lossy(&self.pending[..pos]).into_owned();
                    match self.state {
                        PState::Thinking => delta.reasoning.push_str(&prefix),
                        _ => delta.content.push_str(&prefix),
                    }
                }
                let marker_len = markers[marker_idx].len();
                self.pending.drain(..pos + marker_len);
                match marker_idx {
                    0 => {
                        self.state = PState::Thinking;
                    }
                    1 => {
                        self.state = PState::Content;
                    }
                    2 => {
                        self.state = PState::ToolBlock;
                        self.tool_buf.clear();
                        let rest = std::mem::take(&mut self.pending);
                        self.tool_buf.extend_from_slice(&rest);
                        self.scan_tool_block(delta);
                        return;
                    }
                    _ => {
                        self.state = PState::ToolBlock;
                        self.tool_buf.clear();
                        self.tool_buf.extend_from_slice(TOOLCALL_BEGIN.as_bytes());
                        let rest = std::mem::take(&mut self.pending);
                        self.tool_buf.extend_from_slice(&rest);
                        self.scan_tool_block(delta);
                        return;
                    }
                }
                // Continue scanning the remaining bytes after the marker.
            } else {
                let hold = partial_marker_hold(&self.pending, &markers);
                let safe_end = self.pending.len() - hold;
                match self.state {
                    PState::Thinking => {
                        flush_streaming_prefix(&mut self.pending, safe_end, &mut delta.reasoning)
                    }
                    _ => flush_streaming_prefix(&mut self.pending, safe_end, &mut delta.content),
                }
                return;
            }
        }
    }

    fn scan_tool_block(&mut self, delta: &mut ParsedDelta) {
        loop {
            if let Some(pos) = find_subslice(&self.tool_buf, TOOLCALLS_END.as_bytes()) {
                let prefix = self.tool_buf[..pos].to_vec();
                self.process_tool_prefix(&prefix, delta);
                self.tool_buf.drain(..pos + TOOLCALLS_END.len());
                self.state = PState::Content;
                let remainder = std::mem::take(&mut self.tool_buf);
                self.pending.extend_from_slice(&remainder);
                self.scan_text(delta);
                return;
            }

            let Some(begin_pos) = find_subslice(&self.tool_buf, TOOLCALL_BEGIN.as_bytes())
            else {
                // If the model omitted `<tool_call:opensource>` inside
                // `<tool_calls:opensource>` but emitted `</tool_call:opensource>`,
                // recover the tool call instead of leaking raw XML as content.
                if let Some(end_pos) = find_subslice(&self.tool_buf, TOOLCALL_END.as_bytes()) {
                    let body = String::from_utf8_lossy(&self.tool_buf[..end_pos]).into_owned();
                    if self.looks_like_bare_tool_call(&body) {
                        self.parse_and_emit_call(&body, delta);
                    } else {
                        emit_non_whitespace(&self.tool_buf[..end_pos], &mut delta.content);
                    }
                    self.tool_buf.drain(..end_pos + TOOLCALL_END.len());
                    continue;
                }
                // Keep buffering inside `<tool_calls:opensource>` until
                // `<tool_call:opensource>`, `</tool_call:opensource>`,
                // `</tool_calls:opensource>`, or `finish()`.
                return;
            };

            let body_start = begin_pos + TOOLCALL_BEGIN.len();
            let Some(rel_end) =
                find_subslice(&self.tool_buf[body_start..], TOOLCALL_END.as_bytes())
            else {
                if begin_pos > 0 {
                    emit_non_whitespace(&self.tool_buf[..begin_pos], &mut delta.content);
                    self.tool_buf.drain(..begin_pos);
                }
                return;
            };
            if begin_pos > 0 {
                emit_non_whitespace(&self.tool_buf[..begin_pos], &mut delta.content);
            }
            let end_pos = body_start + rel_end;
            let body = String::from_utf8_lossy(&self.tool_buf[body_start..end_pos]).into_owned();
            self.parse_and_emit_call(&body, delta);
            self.tool_buf.drain(..end_pos + TOOLCALL_END.len());
        }
    }

    fn looks_like_bare_tool_call(&self, text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        if trimmed.contains(ARGKEY_BEGIN) || trimmed.contains(ARGVALUE_BEGIN) {
            return true;
        }
        self.tools.iter().any(|t| t.name == trimmed)
    }

    fn process_tool_prefix(&mut self, mut bytes: &[u8], delta: &mut ParsedDelta) {
        loop {
            if bytes.is_empty() {
                break;
            }
            let Some(begin_pos) = find_subslice(bytes, TOOLCALL_BEGIN.as_bytes()) else {
                // Recover bare tool call(s) when `<tool_call:opensource>` was omitted.
                if let Some(end_pos) = find_subslice(bytes, TOOLCALL_END.as_bytes()) {
                    let body = String::from_utf8_lossy(&bytes[..end_pos]).into_owned();
                    if self.looks_like_bare_tool_call(&body) {
                        self.parse_and_emit_call(&body, delta);
                    } else {
                        emit_non_whitespace(&bytes[..end_pos], &mut delta.content);
                    }
                    bytes = &bytes[end_pos + TOOLCALL_END.len()..];
                    continue;
                }
                let body = String::from_utf8_lossy(bytes).into_owned();
                if self.looks_like_bare_tool_call(&body) {
                    self.parse_and_emit_call(&body, delta);
                } else {
                    emit_non_whitespace(bytes, &mut delta.content);
                }
                break;
            };
            if begin_pos > 0 {
                emit_non_whitespace(&bytes[..begin_pos], &mut delta.content);
            }
            let body_start = begin_pos + TOOLCALL_BEGIN.len();
            if let Some(rel_end) =
                find_subslice(&bytes[body_start..], TOOLCALL_END.as_bytes())
            {
                let body = &bytes[body_start..body_start + rel_end];
                let body_str = String::from_utf8_lossy(body).into_owned();
                self.parse_and_emit_call(&body_str, delta);
                bytes = &bytes[body_start + rel_end + TOOLCALL_END.len()..];
            } else {
                let body = &bytes[body_start..];
                let body_str = String::from_utf8_lossy(body).into_owned();
                self.parse_and_emit_call(&body_str, delta);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sys(content: &str) -> ChatMessageInput {
        ChatMessageInput {
            role: "system".to_string(),
            content: Some(content.to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    fn user(content: &str) -> ChatMessageInput {
        ChatMessageInput {
            role: "user".to_string(),
            content: Some(content.to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    fn assistant(content: &str, reasoning: Option<&str>) -> ChatMessageInput {
        ChatMessageInput {
            role: "assistant".to_string(),
            content: Some(content.to_string()),
            reasoning_content: reasoning.map(|s| s.to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    fn tool_msg(id: &str, content: &str) -> ChatMessageInput {
        ChatMessageInput {
            role: "tool".to_string(),
            content: Some(content.to_string()),
            reasoning_content: None,
            name: Some("get_weather".to_string()),
            tool_call_id: Some(id.to_string()),
            tool_calls: Vec::new(),
        }
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get weather".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "score": {"type": "number"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "options": {"type": "object"}
                }
            }),
        }
    }

    #[test]
    fn render_simple_no_tools_exact() {
        let msgs = vec![user("Hi")];
        let tools: Vec<ToolDefinition> = Vec::new();
        let opts = Hy41PromptOptions::default();
        let p = render_hy41_prompt(&msgs, &tools, &opts);
        let expected = concat!(
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>",
            "<｜reasoning_mode:opensource｜>reasoning_effort:high",
            "<｜hy_end:opensource｜>",
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi",
            "<｜hy_end:opensource｜>",
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
            "<think:opensource>"
        );
        assert_eq!(p, expected);
    }

    #[test]
    fn render_leading_system_with_tools_and_generation_prompt() {
        let msgs = vec![sys("You are helpful."), user("Weather in Tokyo?")];
        let tools = vec![weather_tool()];
        let opts = Hy41PromptOptions {
            add_generation_prompt: true,
            reasoning_effort: "medium".to_string(), // normalized to high
            preserved_thinking: None,
        };
        let p = render_hy41_prompt(&msgs, &tools, &opts);
        assert!(p.starts_with(concat!(
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>",
            "# Tools\n\nYou may call one or more functions to assist with the user query."
        )));
        assert!(p.contains("<tools>\n{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": "));
        assert!(p.contains("\n</tools>\n\n"));
        assert!(p.contains("For function call returns, you should first print <tool_calls:opensource>"));
        assert!(p.contains("<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource>"));
        assert!(p.contains("\nAt the end of function call returns, you should print </tool_calls:opensource>"));
        assert!(p.contains("\n\nYou are helpful.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜>"));
        assert!(p.contains("<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Weather in Tokyo?<｜hy_end:opensource｜>"));
        assert!(p.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"));
        // The tools prompt appears only once (leading system), not synthesized.
        assert_eq!(p.matches("<tools>\n").count(), 1);
    }

    #[test]
    fn render_no_leading_system_with_tools_and_no_think() {
        let msgs = vec![user("Hi")];
        let tools = vec![weather_tool()];
        let opts = Hy41PromptOptions {
            add_generation_prompt: true,
            reasoning_effort: "none".to_string(),
            preserved_thinking: None,
        };
        let p = render_hy41_prompt(&msgs, &tools, &opts);
        let prefix_end = p.find("<｜hy_end:opensource｜>").unwrap();
        let head = &p[..prefix_end];
        assert!(head.starts_with("<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools"));
        assert!(head.ends_with("<｜reasoning_mode:opensource｜>reasoning_effort:no_think"));
        assert!(p.ends_with(concat!(
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi<｜hy_end:opensource｜>",
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
            "<think:opensource></think:opensource>"
        )));
    }

    #[test]
    fn render_assistant_reasoning_tool_calls_and_clustered_responses_order() {
        let mut a = assistant("Let me check.", Some("Think step"));
        a.tool_calls = vec![
            ToolCallInput {
                id: Some("c1".to_string()),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo", "days": 3, "metric": true}),
            },
            ToolCallInput {
                id: Some("c2".to_string()),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris"}),
            },
        ];
        let msgs = vec![
            user("Weather?"),
            a,
            // Deliberately reversed tool responses; template reorders by call id.
            tool_msg("c2", "Paris rainy"),
            tool_msg("c1", "Tokyo sunny"),
            user("Thanks"),
        ];
        let tools = vec![weather_tool()];
        let opts = Hy41PromptOptions::default();
        let p = render_hy41_prompt(&msgs, &tools, &opts);
        assert!(p.contains(concat!(
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
            "<think:opensource>Think step</think:opensource>Let me check.",
            "<tool_calls:opensource>",
            "<tool_call:opensource>get_weather",
            "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource>",
            "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>",
            "<arg_key:opensource>metric</arg_key:opensource><arg_value:opensource>true</arg_value:opensource>",
            "</tool_call:opensource>",
            "<tool_call:opensource>get_weather",
            "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>",
            "</tool_call:opensource>",
            "</tool_calls:opensource><｜hy_end:opensource｜>"
        )));
        let tool_turn = concat!(
            "<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>",
            "<tool_response:opensource>Tokyo sunny</tool_response:opensource>",
            "<tool_response:opensource>Paris rainy</tool_response:opensource>",
            "<｜hy_end:opensource｜>"
        );
        assert!(p.contains(tool_turn), "prompt was: {p}");
        // Reordering did not happen when call ids are incomplete.
        let mut a_no_ids = assistant("Checking", None);
        a_no_ids.tool_calls = vec![
            ToolCallInput {
                id: None,
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            },
            ToolCallInput {
                id: None,
                name: "get_weather".to_string(),
                arguments: json!({"city": "Paris"}),
            },
        ];
        let msgs2 = vec![
            user("Weather?"),
            a_no_ids,
            tool_msg("c1", "first"),
            tool_msg("c2", "second"),
        ];
        let p2 = render_hy41_prompt(&msgs2, &tools, &Hy41PromptOptions::default());
        assert!(p2.contains(concat!(
            "<tool_response:opensource>first</tool_response:opensource>",
            "<tool_response:opensource>second</tool_response:opensource>"
        )));
    }

    #[test]
    fn render_no_think_and_preserved_thinking_and_no_gen() {
        let mut a = assistant("Answer", Some("Hidden reasoning"));
        a.tool_calls = vec![ToolCallInput {
            id: Some("c1".to_string()),
            name: "get_weather".to_string(),
            arguments: json!({"city": "Tokyo"}),
        }];
        let msgs = vec![user("Q"), a.clone(), tool_msg("c1", "ok")];
        let tools = vec![weather_tool()];

        // History always gets empty think tags under no_think.
        let opts = Hy41PromptOptions {
            add_generation_prompt: true,
            reasoning_effort: "no_think".to_string(),
            preserved_thinking: Some(true),
        };
        let p = render_hy41_prompt(&msgs, &tools, &opts);
        assert!(p.contains("<think:opensource></think:opensource>Answer<tool_calls:opensource>"));
        assert!(!p.contains("Hidden reasoning"));

        // Tool responses count as after-last-user, so reasoning is included
        // even with preserved_thinking=false.
        let opts2 = Hy41PromptOptions {
            add_generation_prompt: true,
            reasoning_effort: "high".to_string(),
            preserved_thinking: Some(false),
        };
        let msgs_after_user = vec![
            user("Q"),
            tool_msg("c1", "early"),
            assistant("Final", Some("After user reasoning")),
        ];
        let p2 = render_hy41_prompt(&msgs_after_user, &tools, &opts2);
        assert!(p2.contains("<think:opensource>After user reasoning</think:opensource>Final"));

        // preserved_thinking=true keeps earlier reasoning even before last user.
        let opts3 = Hy41PromptOptions {
            add_generation_prompt: false,
            reasoning_effort: "high".to_string(),
            preserved_thinking: Some(true),
        };
        let msgs3 = vec![
            user("Q1"),
            assistant("A1", Some("Reason1")),
            user("Q2"),
        ];
        let p3 = render_hy41_prompt(&msgs3, &[], &opts3);
        assert!(p3.contains("<think:opensource>Reason1</think:opensource>A1"));
        assert!(!p3.ends_with("<think:opensource>"));
    }

    #[test]
    fn parser_streams_reasoning_content_and_typed_tool_calls() {
        let tools = vec![weather_tool()];
        let mut parser = Hy41Parser::new(&tools, "high");

        // Starts in Thinking: regular tokens stream as reasoning.
        let d = parser.push_token(1, "Let me think", b"Let me think", false);
        assert_eq!(d.reasoning, "Let me think");
        assert_eq!(d.content, "");
        assert!(d.tool_calls.is_empty());

        // Marker split across token boundaries must not leak into reasoning.
        let d = parser.push_token(2, "</thi", b"</thi", false);
        assert_eq!(d.reasoning, "");
        assert_eq!(d.content, "");
        let d = parser.push_token(3, "nk:opensource>Hello ", b"nk:opensource>Hello ", false);
        assert_eq!(d.reasoning, "");
        assert_eq!(d.content, "Hello ");

        // Tool call block split arbitrarily across tokens.
        let chunks: Vec<&[u8]> = vec![
            b"<tool_calls:opensource>",
            b"<tool_call:opensource>get_weather",
            b"<arg_key:opensource>city</arg_key:opensource>",
            b"<arg_value:opensource>Tokyo</arg_value:opensource>",
            b"<arg_key:opensource>days</arg_key:opensource>",
            b"<arg_value:opensource> 5 </arg_value:opensource>",
            b"<arg_key:opensource>metric</arg_key:opensource>",
            b"<arg_value:opensource>true</arg_value:opensource>",
            b"<arg_key:opensource>score</arg_key:opensource>",
            b"<arg_value:opensource>3.5</arg_value:opensource>",
            b"<arg_key:opensource>tags</arg_key:opensource>",
            b"<arg_value:opensource>[\"a\", \"b\"]</arg_value:opensource>",
            b"<arg_key:opensource>options</arg_key:opensource>",
            b"<arg_value:opensource>{\"x\": 1}</arg_value:opensource>",
            b"</tool_call:opensource>",
            b"</tool_calls:opensource>",
            b"After tool block",
        ];
        let mut tool_calls = Vec::new();
        let mut content = String::from("Hello ");
        for (i, chunk) in chunks.iter().enumerate() {
            let d = parser.push_token(10 + i as u32, "", chunk, false);
            content.push_str(&d.content);
            tool_calls.extend(d.tool_calls);
        }
        assert_eq!(content, "Hello After tool block");
        assert_eq!(tool_calls.len(), 1);
        let call = &tool_calls[0];
        assert!(call.id.starts_with("call_hy41_"));
        assert_eq!(call.name, "get_weather");
        let args: Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(args["city"], json!("Tokyo"));
        assert_eq!(args["days"], json!(5));
        assert_eq!(args["metric"], json!(true));
        assert_eq!(args["score"], json!(3.5));
        assert_eq!(args["tags"], json!(["a", "b"]));
        assert_eq!(args["options"], json!({"x": 1}));
        assert!(parser.has_tool_calls());

        let tail = parser.finish();
        assert_eq!(tail.content, "");
        assert_eq!(tail.reasoning, "");
    }

    #[test]
    fn parser_no_think_starts_in_content_and_handles_think_blocks() {
        let tools: Vec<ToolDefinition> = Vec::new();
        for effort in ["no_think", "none"] {
            let mut parser = Hy41Parser::new(&tools, effort);
            let d = parser.push_token(0, "plain", b"plain", false);
            assert_eq!(d.content, "plain");
            assert_eq!(d.reasoning, "");
            let d = parser.push_token(1, "<think:opensource>hmm</think:opensource>ans", b"<think:opensource>hmm</think:opensource>ans", false);
            assert_eq!(d.reasoning, "hmm");
            assert_eq!(d.content, "ans");
            assert!(!parser.has_tool_calls());
        }
        // "medium" and "xhigh" normalize to high -> Thinking.
        for effort in ["high", "medium", "xhigh", "low"] {
            let mut parser = Hy41Parser::new(&tools, effort);
            let d = parser.push_token(0, "think first", b"think first", false);
            assert_eq!(d.reasoning, "think first");
            assert_eq!(d.content, "");
        }
    }

    #[test]
    fn parser_incremental_utf8_is_lossless() {
        let tools: Vec<ToolDefinition> = Vec::new();
        let mut parser = Hy41Parser::new(&tools, "no_think");
        let text = "こんにちは😀世界 — UTF8 streaming test";
        let bytes = text.as_bytes();
        let mut out = String::new();
        for b in bytes {
            let d = parser.push_token(0, "", &[*b], false);
            out.push_str(&d.content);
            out.push_str(&d.reasoning);
        }
        assert_eq!(out, text);
        // Also byte-by-byte in Thinking mode with markers.
        let mut parser2 = Hy41Parser::new(&tools, "high");
        let stream = "思考中</think:opensource>回答😀<think:opensource>reason2</think:opensource>end".as_bytes();
        let mut reasoning = String::new();
        let mut content = String::new();
        for b in stream {
            let d = parser2.push_token(0, "", &[*b], false);
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        assert_eq!(reasoning, "思考中reason2");
        assert_eq!(content, "回答😀end");
    }

    #[test]
    fn parser_never_drops_text_and_multiple_calls_and_finish_flush() {
        let tools = vec![weather_tool()];
        // Non-marker '<' text is flushed once it is known not to be a marker.
        let mut parser = Hy41Parser::new(&tools, "high");
        let mut reasoning = String::new();
        for chunk in ["<thin", "g is fine"] {
            let d = parser.push_token(0, chunk, chunk.as_bytes(), false);
            reasoning.push_str(&d.reasoning);
        }
        assert_eq!(reasoning, "<thing is fine");
        let d = parser.push_token(1, "<think", b"<think", false);
        assert_eq!(d.reasoning, "");
        let tail = parser.finish();
        assert_eq!(tail.reasoning, "<think");

        // Multiple tool calls, both without wrapper and inside block; unique ids.
        let mut parser = Hy41Parser::new(&tools, "no_think");
        let body = concat!(
            "<tool_call:opensource>get_weather",
            "<arg_key:opensource>city</arg_key:opensource>",
            "<arg_value:opensource>Paris</arg_value:opensource>",
            "</tool_call:opensource>",
            "<tool_calls:opensource>",
            "<tool_call:opensource>get_weather",
            "<arg_key:opensource>city</arg_key:opensource>",
            "<arg_value:opensource>Rome</arg_value:opensource>",
            "</tool_call:opensource>",
            "<tool_call:opensource>get_weather",
            "<arg_key:opensource>city</arg_key:opensource>",
            "<arg_value:opensource>Oslo</arg_value:opensource>",
            "</tool_call:opensource>",
            "</tool_calls:opensource>"
        );
        let d = parser.push_token(0, body, body.as_bytes(), false);
        assert_eq!(d.tool_calls.len(), 3);
        let a0: Value = serde_json::from_str(&d.tool_calls[0].arguments).unwrap();
        let a1: Value = serde_json::from_str(&d.tool_calls[1].arguments).unwrap();
        let a2: Value = serde_json::from_str(&d.tool_calls[2].arguments).unwrap();
        assert_eq!(a0["city"], json!("Paris"));
        assert_eq!(a1["city"], json!("Rome"));
        assert_eq!(a2["city"], json!("Oslo"));
        let mut ids: Vec<&str> = d.tool_calls.iter().map(|c| c.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 3);
        assert!(d.tool_calls.iter().all(|c| c.id.starts_with("call_hy41_")));
        assert!(parser.has_tool_calls());

        // Unterminated tool call is parsed/emitted on finish, not dropped.
        let mut parser = Hy41Parser::new(&tools, "no_think");
        let part = "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Berlin</arg_value:opensource>";
        let _ = parser.push_token(0, part, part.as_bytes(), false);
        let tail = parser.finish();
        assert_eq!(tail.tool_calls.len(), 1);
        let a: Value = serde_json::from_str(&tail.tool_calls[0].arguments).unwrap();
        assert_eq!(a["city"], json!("Berlin"));

        // Content after `</tool_calls>` is still streamed.
        let mut parser = Hy41Parser::new(&tools, "no_think");
        let x = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Lima</arg_value:opensource></tool_call:opensource></tool_calls:opensource>tail";
        let d = parser.push_token(0, x, x.as_bytes(), false);
        assert_eq!(d.content, "tail");
        assert_eq!(d.tool_calls.len(), 1);
    }

    #[test]
    fn parser_ignores_control_special_tokens_and_matches_hy_end_behavior() {
        let tools = vec![weather_tool()];
        let mut parser = Hy41Parser::new(&tools, "high");
        let d = parser.push_token(0, "<｜hy_end:opensource｜>", "<｜hy_end:opensource｜>".as_bytes(), true);
        assert_eq!(d.reasoning, "");
        assert_eq!(d.content, "");
        let d = parser.push_token(1, "still reasoning", b"still reasoning", false);
        assert_eq!(d.reasoning, "still reasoning");
        assert_eq!(d.content, "");
    }

    fn multimodal_test_tokenizer() -> BpeTokenizer {
        // All 256 GPT-2 byte tokens in byte order (token id == raw byte value),
        // matching the byte encoder used by `BpeTokenizer`.
        let mut printable: Vec<u8> = Vec::with_capacity(256);
        printable.extend(b'!'..=b'~');
        printable.extend(0xA1..=0xAC);
        printable.extend(0xAE..=0xFF);
        let mut tokens = Vec::with_capacity(258);
        let mut next_char = 256u32;
        for b in 0..=255u8 {
            let ch = if printable.contains(&b) {
                char::from_u32(b as u32).unwrap()
            } else {
                let c = char::from_u32(next_char).unwrap();
                next_char += 1;
                c
            };
            tokens.push(ch.to_string());
        }
        let bos = tokens.len() as u32;
        tokens.push("<|begin_of_text|>".to_string());
        let eos = tokens.len() as u32;
        tokens.push("<|end_of_text|>".to_string());
        BpeTokenizer::from_vocab_for_test(tokens, Vec::new(), bos, eos)
    }

    fn synthetic_encoded_image(
        grid_nx: usize,
        grid_ny: usize,
        out_dim: usize,
        fill: u16,
    ) -> EncodedImage {
        let n_tokens = grid_nx * grid_ny;
        EncodedImage {
            nx: grid_nx * 32,
            ny: grid_ny * 32,
            grid_nx,
            grid_ny,
            n_tokens,
            out_dim,
            embd_f16: vec![fill; n_tokens * out_dim],
        }
    }

    #[test]
    fn multimodal_prompt_layout_and_mrope_math() {
        let tok = multimodal_test_tokenizer();
        let rendered = format!(
            "A{}B{}C",
            hy41_image_placeholder(0),
            hy41_image_placeholder(1)
        );
        let mut calls = Vec::new();
        let mm = build_hy41_multimodal_prompt_with(&tok, &rendered, 2, |idx| {
            calls.push(idx);
            Ok(match idx {
                0 => synthetic_encoded_image(3, 2, 4, 0x3C00),
                1 => synthetic_encoded_image(2, 2, 4, 0x4000),
                other => panic!("unexpected image index {other}"),
            })
        })
        .expect("build multimodal prompt");
        assert_eq!(calls, vec![0, 1]);

        // Exact token layout: A, <img_start>, 6 dead image tokens, <img_end>,
        // B, <img_start>, 4 dead image tokens, <img_end>, C.
        let mut expected_tokens = vec![b'A' as u32, HY41_IMAGE_START_ID];
        expected_tokens.extend(std::iter::repeat(ENGRAM_DEAD_TOKEN).take(6));
        expected_tokens.push(HY41_IMAGE_END_ID);
        expected_tokens.push(b'B' as u32);
        expected_tokens.push(HY41_IMAGE_START_ID);
        expected_tokens.extend(std::iter::repeat(ENGRAM_DEAD_TOKEN).take(4));
        expected_tokens.push(HY41_IMAGE_END_ID);
        expected_tokens.push(b'C' as u32);
        assert_eq!(mm.tokens, expected_tokens);
        assert_eq!(mm.mrope_pos.len(), mm.tokens.len());

        // Exact M-RoPE (t, y, x) layout and next_rope_pos = rope_pos0 + max(grid_nx, grid_ny).
        let mut expected_pos = vec![[0, 0, 0], [1, 1, 1]];
        for i in 0..6i32 {
            expected_pos.push([2, 2 + i / 3, 2 + i % 3]);
        }
        expected_pos.push([5, 5, 5]); // end of image 0
        expected_pos.push([6, 6, 6]); // B
        expected_pos.push([7, 7, 7]); // start of image 1
        for i in 0..4i32 {
            expected_pos.push([8, 8 + i / 2, 8 + i % 2]);
        }
        expected_pos.push([10, 10, 10]); // end of image 1
        expected_pos.push([11, 11, 11]); // C
        assert_eq!(mm.mrope_pos, expected_pos);
        assert_eq!(mm.next_rope_pos, 12);

        // Image spans point at the dead-token ranges and carry exact embd rows.
        assert_eq!(mm.image_spans.len(), 2);
        assert_eq!(mm.image_spans[0].0, 2);
        assert_eq!(mm.image_spans[0].1, 6);
        assert_eq!(mm.image_spans[0].2.len(), 6 * 4);
        assert!(mm.image_spans[0].2.iter().all(|&b| b == 0x3C00));
        assert_eq!(mm.image_spans[1].0, 11);
        assert_eq!(mm.image_spans[1].1, 4);
        assert_eq!(mm.image_spans[1].2.len(), 4 * 4);
        assert!(mm.image_spans[1].2.iter().all(|&b| b == 0x4000));
        for &(start, len, _) in &mm.image_spans {
            for t in &mm.tokens[start..start + len] {
                assert_eq!(*t, ENGRAM_DEAD_TOKEN);
            }
        }
    }

    #[test]
    fn multimodal_prompt_rejects_out_of_range_image_index() {
        let tok = multimodal_test_tokenizer();
        let rendered = format!("X{}", hy41_image_placeholder(1));
        let err = build_hy41_multimodal_prompt_with(&tok, &rendered, 1, |_| {
            Ok(synthetic_encoded_image(2, 2, 4, 0x3C00))
        })
        .expect_err("index 1 with only 1 image must fail");
        assert!(
            format!("{err:#}").contains("out of range"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn multimodal_prompt_without_placeholders_is_pure_text() {
        let tok = multimodal_test_tokenizer();
        let mm = build_hy41_multimodal_prompt_with(&tok, "hi", 0, |_| {
            panic!("no image should be encoded")
        })
        .expect("pure text");
        assert_eq!(mm.tokens, vec![b'h' as u32, b'i' as u32]);
        assert_eq!(mm.mrope_pos, vec![[0, 0, 0], [1, 1, 1]]);
        assert_eq!(mm.next_rope_pos, 2);
        assert!(mm.image_spans.is_empty());
    }

    #[test]
    fn parser_recovers_omitted_toolcall_begin_and_argvalue_begin() {
        let tools = vec![ToolDefinition {
            name: "mcp__cua_repl__js".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "title": {"type": "string"}
                }
            }),
        }];
        let mut parser = Hy41Parser::new(&tools, "no_think");
        let stream = "<tool_calls:opensource>mcp__cua_repl__js<arg_key:opensource>code</arg_key:opensource>await cua.getState();</arg_value:opensource><arg_key:opensource>title</arg_key:opensource>画面とアプリの一覧を確認する</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in stream.chars() {
            let s = ch.to_string();
            let d = parser.push_token(0, &s, s.as_bytes(), false);
            content.push_str(&d.content);
            calls.extend(d.tool_calls);
        }
        let tail = parser.finish();
        content.push_str(&tail.content);
        calls.extend(tail.tool_calls);

        assert!(content.is_empty(), "unexpected raw content leaked: {content:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "mcp__cua_repl__js");
        let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["code"], "await cua.getState();");
        assert_eq!(parsed["title"], "画面とアプリの一覧を確認する");
    }
}

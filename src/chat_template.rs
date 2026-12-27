//! Muse Glimmer 1.5 ATEM chat template and streaming output parser.
//!
//! Matches the GGUF `tokenizer.chat_template`: system prompt metadata,
//! neutralization of control sequences, ATEM tool definitions and calls,
//! reasoning/commentary/user channels, plus an incremental token parser for
//! streaming reasoning, content and tool calls.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

use crate::hy41_chat::{HY41_IMAGE_PLACEHOLDER_PREFIX, HY41_IMAGE_PLACEHOLDER_SUFFIX};
use crate::muse_vision::MuseVisionEncoder;
use crate::tokenizer::BpeTokenizer;
use crate::vision::EncodedImage;

/// `<|image_start|>` token id in Muse Glimmer 1.5.
pub const MUSE_IMAGE_START_ID: u32 = 200080;
/// `<|image_end|>` token id in Muse Glimmer 1.5.
pub const MUSE_IMAGE_END_ID: u32 = 200081;
/// `<|patch|>` placeholder token id in Muse Glimmer 1.5.
pub const MUSE_IMAGE_PATCH_ID: u32 = 200092;

/// Tokenized Muse Glimmer multimodal prompt with encoded image embedding spans.
#[derive(Debug, Clone)]
pub struct MuseMultimodalPrompt {
    /// Full token sequence (`<|image_start|>`, placeholder patch tokens,
    /// `<|image_end|>` spliced inline with text tokens).
    pub tokens: Vec<u32>,
    /// Image embedding spans: `(start_token_idx, n_tokens, embd_f16)`.
    /// Each span covers `tokens[start..start + n_tokens]` and carries
    /// `n_tokens * projection_dim` row-major IEEE FP16 values.
    pub image_spans: Vec<(usize, usize, Vec<u16>)>,
}

/// Build a [`MuseMultimodalPrompt`] from a rendered Muse Glimmer prompt
/// containing inline [`crate::hy41_chat::hy41_image_placeholder`] markers.
pub fn build_muse_multimodal_prompt(
    tokenizer: &BpeTokenizer,
    vision: &mut MuseVisionEncoder,
    rendered_prompt: &str,
    raw_images: &[Vec<u8>],
) -> Result<MuseMultimodalPrompt> {
    build_muse_multimodal_prompt_with(tokenizer, rendered_prompt, raw_images.len(), |idx| {
        vision.encode_image_bytes(&raw_images[idx])
    })
}

fn build_muse_multimodal_prompt_with<F>(
    tokenizer: &BpeTokenizer,
    rendered_prompt: &str,
    n_images: usize,
    mut encode_image: F,
) -> Result<MuseMultimodalPrompt>
where
    F: FnMut(usize) -> Result<EncodedImage>,
{
    let img_start = tokenizer
        .special_token_id("<|image_start|>")
        .unwrap_or(MUSE_IMAGE_START_ID);
    let img_end = tokenizer
        .special_token_id("<|image_end|>")
        .unwrap_or(MUSE_IMAGE_END_ID);
    let patch_tok = tokenizer
        .special_token_id("<|patch|>")
        .unwrap_or_else(|| {
            if tokenizer.vocab_size() > MUSE_IMAGE_PATCH_ID as usize {
                MUSE_IMAGE_PATCH_ID
            } else {
                0
            }
        });

    let mut tokens: Vec<u32> = Vec::new();
    let mut image_spans: Vec<(usize, usize, Vec<u16>)> = Vec::new();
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
            tokens.extend(tokenizer.encode(text_seg, false));
        }

        ensure!(
            idx < n_images,
            "image placeholder index {idx} out of range for {n_images} provided image(s)"
        );
        tokens.push(img_start);
        let enc = encode_image(idx)?;
        ensure!(enc.n_tokens > 0, "Muse vision encoder returned 0 image tokens");
        ensure!(
            enc.embd_f16.len() == enc.n_tokens * enc.out_dim,
            "Muse vision embedding length mismatch: {} != {} * {}",
            enc.embd_f16.len(),
            enc.n_tokens,
            enc.out_dim
        );
        let span_start = tokens.len();
        tokens.extend(std::iter::repeat(patch_tok).take(enc.n_tokens));
        image_spans.push((span_start, enc.n_tokens, enc.embd_f16));
        tokens.push(img_end);

        let consumed = prefix_end + suffix_rel + HY41_IMAGE_PLACEHOLDER_SUFFIX.len();
        rest = &rest[consumed..];
    }

    if !rest.is_empty() {
        tokens.extend(tokenizer.encode(rest, false));
    }

    Ok(MuseMultimodalPrompt {
        tokens,
        image_spans,
    })
}

static GLOBAL_TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallInput {
    #[serde(default)]
    pub id: Option<String>,
    pub name: String,
    /// JSON object or JSON-encoded string of arguments.
    pub arguments: Value,
}

#[derive(Debug, Clone)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub tool_calls: Vec<ToolCallInput>,
}

#[derive(Debug, Clone)]
pub struct ToolDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct PromptOptions {
    /// "none" | "low" | "medium" | "high" | "xhigh" (default: "high").
    /// If "none", prompt ends with "<|start|>assistant to=user<|message|>" to skip reasoning.
    pub reasoning_effort: Option<String>,
    /// Optional JSON schema from OpenAI `response_format: { type: "json_schema", json_schema: { schema } }`.
    pub response_format_schema: Option<Value>,
    /// Whether to append generation prompt (default: true).
    pub add_generation_prompt: bool,
    /// Optional YYYY-MM-DD override (defaults to current UTC date via pure std SystemTime).
    pub current_date: Option<String>,
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            response_format_schema: None,
            add_generation_prompt: true,
            current_date: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// JSON-serialized object string for OpenAI `function.arguments`.
    pub arguments: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedDelta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Neutralize structural control sequences in caller-supplied text.
fn esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// Neutralize control sequences and collapse CR/LF for single-line headers.
fn esc_header(value: &str) -> String {
    esc(value).replace('\r', " ").replace('\n', " ")
}

/// Header escape plus XML attribute entity escaping.
fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn xml_unescape_attr(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = String::with_capacity(value.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(end_rel) = value[i..].find(';') {
                let entity = &value[i + 1..i + end_rel];
                let decoded = match entity {
                    "amp" => Some('&'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    _ if entity.starts_with('#') => entity[1..]
                        .parse::<u32>()
                        .ok()
                        .and_then(char::from_u32),
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += end_rel + 1;
                    continue;
                }
            }
        }
        let ch = value[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn reasoning_strength(effort: Option<&str>) -> u32 {
    let normalized = effort.unwrap_or("high").to_ascii_lowercase();
    match normalized.as_str() {
        "none" => 8,
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        _ => 256,
    }
}

fn is_reasoning_none(effort: Option<&str>) -> bool {
    effort
        .map(|e| e.eq_ignore_ascii_case("none"))
        .unwrap_or(false)
}

/// Current UTC date as `YYYY-MM-DD` using std SystemTime + Howard Hinnant's
/// civil-from-days algorithm.
fn current_utc_date() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!("{:04}-{:02}-{:02}", y, m, d)
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    // Howard Hinnant's algorithm, days relative to 1970-01-01.
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

fn render_content(content: Option<&str>) -> String {
    esc(content.unwrap_or(""))
}

fn render_parameter_value(value: &Value) -> String {
    match value {
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        Value::String(s) => esc(s),
        Value::Number(n) => esc(&n.to_string()),
        Value::Array(_) | Value::Object(_) => {
            esc(&serde_json::to_string(value).unwrap_or_else(|_| "null".to_string()))
        }
    }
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

fn render_atem(tc: &ToolCallInput) -> String {
    let args = parse_arguments_object(&tc.arguments);
    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(&tc.name));
    out.push_str("\">\n");
    for (key, value) in &args {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(key));
        out.push_str("\">");
        out.push_str(&render_parameter_value(value));
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn render_tool_defs(tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    out.push_str(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    );
    out.push_str(
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
    );
    out.push_str(
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
    );
    out.push_str(
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
    );
    out.push_str("Here are the functions available in JSONSchema format:\n");
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}");
    out.push_str("\n// Function schemas");
    for tool in tools {
        let desc = tool.description.as_deref().unwrap_or("");
        let params = match &tool.parameters {
            Value::Null => empty_parameters_schema(),
            Value::Object(map) if map.is_empty() => empty_parameters_schema(),
            Value::Object(map) => {
                if map.contains_key("additionalProperties") {
                    serde_json::to_string(&tool.parameters)
                        .unwrap_or_else(|_| "{}".to_string())
                } else {
                    let mut raw = serde_json::to_string(&tool.parameters)
                        .unwrap_or_else(|_| "{}".to_string());
                    if raw.ends_with('}') {
                        raw.pop();
                    } else {
                        raw = "{".to_string();
                    }
                    raw.push_str(", \"additionalProperties\": false}");
                    raw
                }
            }
            _ => serde_json::to_string(&tool.parameters)
                .unwrap_or_else(|_| "{}".to_string()),
        };
        out.push_str("\n{\"name\": ");
        out.push_str(&esc(&json_string(&tool.name)));
        out.push_str(", \"description\": ");
        out.push_str(&esc(&json_string(desc)));
        out.push_str(", \"parameters\": ");
        out.push_str(&esc(&params));
        out.push('}');
    }
    out.push_str("\n\n");
    out.push_str(
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
    );
    out.push_str(
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
    );
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str(
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
    );
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str(
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
    );
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn empty_parameters_schema() -> String {
    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
}

fn render_valid_recipients(tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if !tools.is_empty() {
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n");
    out.push_str("# Valid recipients: \"self\", \"commentary\", ");
    if let Some(first) = tools.first() {
        let placeholder = format!("[func_name] (e.g., {})", first.name);
        out.push('"');
        out.push_str(&esc_header(&placeholder));
        out.push_str("\", ");
    }
    out.push_str("\"user\".");
    out
}

/// Render a Muse Glimmer 1.5 prompt matching the GGUF ATEM chat template.
pub fn render_muse_glimmer_prompt(
    bos_token: &str,
    messages: &[ChatMessageInput],
    tools: &[ToolDefinition],
    opts: &PromptOptions,
) -> String {
    let mut out = String::new();
    out.push_str(bos_token);

    let first_is_system = messages
        .first()
        .map(|m| m.role == "system" || m.role == "developer")
        .unwrap_or(false);
    let mut instructions = String::new();
    if first_is_system {
        instructions = render_content(messages[0].content.as_deref());
        instructions = instructions
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
    }
    let rest: &[ChatMessageInput] = if first_is_system {
        &messages[1..]
    } else {
        messages
    };

    let date = opts
        .current_date
        .clone()
        .filter(|d| !d.trim().is_empty())
        .unwrap_or_else(current_utc_date);

    let mut sys_parts: Vec<String> = Vec::new();
    sys_parts.push(
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
    );
    sys_parts.push("Knowledge cutoff: 2026-02-28.".to_string());
    sys_parts.push(format!("Current date: {}.", date));
    if !instructions.is_empty() {
        sys_parts.push(instructions.clone());
    }
    if !tools.is_empty() {
        sys_parts.push(render_tool_defs(tools));
    }
    if let Some(schema) = &opts.response_format_schema {
        let schema_json = serde_json::to_string(schema).unwrap_or_else(|_| "null".to_string());
        sys_parts.push(format!(
            "In your final response to the user's latest message the output must adhere to the following json schema: {}",
            esc(&schema_json)
        ));
    }
    if !instructions.to_ascii_lowercase().contains("reasoning strength:") {
        sys_parts.push(format!(
            "Reasoning strength: {}.",
            reasoning_strength(opts.reasoning_effort.as_deref())
        ));
    }
    sys_parts.push(render_valid_recipients(tools));

    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, msg) in rest.iter().enumerate() {
        let role = msg.role.as_str();
        let next_same_role = rest
            .get(idx + 1)
            .map(|next| next.role == msg.role)
            .unwrap_or(false);
        let end_token = if next_same_role { "<|eom|>" } else { "<|eot|>" };

        if role == "system" || role == "developer" {
            out.push_str("<|start|>");
            out.push_str(role);
            out.push_str("<|message|>");
            out.push_str(&render_content(msg.content.as_deref()));
            out.push_str("<|eot|>");
        } else if role == "user" {
            out.push_str("<|start|>user<|message|>");
            out.push_str(&render_content(msg.content.as_deref()));
            out.push_str("<|eot|>");
        } else if role == "tool" {
            let mut tname = msg.name.clone().filter(|s| !s.is_empty());
            if tname.is_none() {
                if let Some(tcid) = msg.tool_call_id.as_deref().filter(|s| !s.is_empty()) {
                    let prior_count = idx + usize::from(first_is_system);
                    for m in messages.iter().take(prior_count) {
                        for tc in &m.tool_calls {
                            if tc.id.as_deref() == Some(tcid) && !tc.name.is_empty() {
                                tname = Some(tc.name.clone());
                            }
                        }
                    }
                    if tname.is_none() {
                        tname = Some(tcid.to_string());
                    }
                }
            }
            let tname = tname.unwrap_or_else(|| "tool".to_string());
            out.push_str("<|start|>tool ");
            out.push_str(&esc_header(&tname));
            out.push_str("<|message|><tool_output name=\"");
            out.push_str(&esc_attr(&tname));
            out.push_str("\">\n");
            out.push_str(&render_content(msg.content.as_deref()));
            out.push_str("\n</tool_output><|eot|>");
        } else if role == "assistant" {
            let reasoning = msg
                .reasoning_content
                .as_deref()
                .filter(|s| !s.is_empty());
            if let Some(reasoning) = reasoning {
                out.push_str("<|start|>assistant to=self<|message|>");
                out.push_str(&esc(reasoning));
                out.push_str("<|eom|>");
            }
            let body = render_content(msg.content.as_deref());
            if !msg.tool_calls.is_empty() {
                if !body.is_empty() {
                    out.push_str("<|start|>assistant to=commentary<|message|>");
                    out.push_str(&body);
                    out.push_str("<|eom|>");
                }
                let last_idx = msg.tool_calls.len() - 1;
                for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                    out.push_str("<|start|>assistant to=");
                    out.push_str(&esc_header(&tc.name));
                    out.push_str("<|message|>");
                    out.push_str(&render_atem(tc));
                    out.push_str(if tc_idx == last_idx {
                        end_token
                    } else {
                        "<|eom|>"
                    });
                }
            } else if !body.is_empty() || reasoning.is_none() {
                out.push_str("<|start|>assistant to=user<|message|>");
                out.push_str(&body);
                out.push_str("<|eot|>");
            }
        }
    }

    if opts.add_generation_prompt {
        if is_reasoning_none(opts.reasoning_effort.as_deref()) {
            out.push_str("<|start|>assistant to=user<|message|>");
        } else {
            out.push_str("<|start|>assistant");
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Streaming output parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    ExpectStart,
    ExpectHeader,
    BodyReasoning,
    BodyContent,
    BodyToolCall,
}

pub struct MuseGlimmerParser {
    tools: Vec<ToolDefinition>,
    extract_reasoning: bool,
    state: ParserState,
    header_buf: Vec<u8>,
    reasoning_buf: Vec<u8>,
    content_buf: Vec<u8>,
    tool_buf: Vec<u8>,
    tool_fallback: String,
    next_call_id: u64,
    saw_tool_call: bool,
    finished: bool,
}

const ATEM_CALLS_MARKER: &[u8] = b"<atem:function_calls>";

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn drain_utf8(buf: &mut Vec<u8>, out: &mut String) {
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(err) => {
                let valid = err.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&buf[..valid]) {
                        out.push_str(s);
                    }
                }
                match err.error_len() {
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        buf.drain(..valid + bad);
                    }
                    None => {
                        if valid > 0 {
                            buf.drain(..valid);
                        }
                        break;
                    }
                }
            }
        }
    }
}

fn parse_recipient(header: &str) -> String {
    let mut h = header.trim();
    if let Some(rest) = h.strip_prefix("assistant") {
        if rest.is_empty() || rest.starts_with(char::is_whitespace) {
            h = rest.trim_start();
        }
    }
    // Accept `to=name`, `to = name`, and line-wrapped headers.
    let bytes = h.as_bytes();
    let mut i = 0usize;
    while i + 2 <= bytes.len() {
        if bytes[i].eq_ignore_ascii_case(&b't') && bytes[i + 1].eq_ignore_ascii_case(&b'o') {
            let before_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            if before_ok {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'=' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    return h[j..].trim().to_string();
                }
            }
        }
        i += 1;
    }
    String::new()
}

fn is_attr_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b':' || b == b'.'
}

/// Extract an attribute value from an opening tag, accepting double or
/// single quotes and optional whitespace around `=`.
fn extract_tag_attr(tag: &str, attr: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let needle = attr.as_bytes();
    if needle.is_empty() || bytes.len() < needle.len() {
        return None;
    }
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        let matches = bytes[i..i + needle.len()]
            .iter()
            .zip(needle.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b));
        let before_ok = i == 0 || !is_attr_char(bytes[i - 1]);
        let after = i + needle.len();
        let after_ok = after < bytes.len() && !is_attr_char(bytes[after]);
        if matches && before_ok && after_ok {
            let mut j = after;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() {
                    let quote = bytes[j];
                    if quote == b'"' || quote == b'\'' {
                        j += 1;
                        let start = j;
                        while j < bytes.len() && bytes[j] != quote {
                            j += 1;
                        }
                        if j <= bytes.len() {
                            return Some(tag[start..j].to_string());
                        }
                    } else {
                        let start = j;
                        while j < bytes.len()
                            && !bytes[j].is_ascii_whitespace()
                            && bytes[j] != b'>'
                        {
                            j += 1;
                        }
                        if j > start {
                            return Some(tag[start..j].to_string());
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() {
        return Some(0);
    }
    if hb.len() < nb.len() {
        return None;
    }
    hb.windows(nb.len()).position(|w| {
        w.iter()
            .zip(nb.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

fn find_earliest_ci(haystack: &str, first: &str, second: &str) -> Option<(usize, usize)> {
    let a = find_ci(haystack, first).map(|p| (p, first.len()));
    let b = find_ci(haystack, second).map(|p| (p, second.len()));
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn strip_code_fence(body: &str) -> &str {
    let t = body.trim();
    if let Some(start) = t.find("```") {
        let after_open = &t[start + 3..];
        let after_line = match after_open.find('\n') {
            Some(i) => &after_open[i + 1..],
            None => after_open,
        };
        let inner = match after_line.rfind("```") {
            Some(end) => &after_line[..end],
            None => after_line,
        };
        inner.trim()
    } else {
        t
    }
}

fn parse_json_tool_call(body: &str, fallback_name: &str) -> Option<(String, String)> {
    if fallback_name.is_empty() {
        return None;
    }
    let candidate = strip_code_fence(body);
    let value: Value = serde_json::from_str(candidate).ok()?;
    let obj = match value {
        Value::Object(map) => map,
        _ => return None,
    };
    if fallback_name == "tool" {
        if let (Some(Value::String(name)), Some(arguments)) =
            (obj.get("name"), obj.get("arguments"))
        {
            if !name.is_empty() {
                let args = match arguments {
                    Value::String(s) => match serde_json::from_str::<Value>(s) {
                        Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| s.clone()),
                        Err(_) => s.clone(),
                    },
                    other => serde_json::to_string(other)
                        .unwrap_or_else(|_| "{}".to_string()),
                };
                return Some((name.clone(), args));
            }
        }
    }
    let args = serde_json::to_string(&Value::Object(obj))
        .unwrap_or_else(|_| "{}".to_string());
    Some((fallback_name.to_string(), args))
}

fn param_schema_type<'a>(tools: &'a [ToolDefinition], tool_name: &str, param: &str) -> Option<&'a str> {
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

fn parse_typed_parameter(raw: &str, tool_name: &str, param: &str, tools: &[ToolDefinition]) -> String {
    let ty = param_schema_type(tools, tool_name, param);
    let trimmed = raw.trim();
    match ty {
        Some("string") | None => json_string(raw),
        Some("boolean") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Bool(_)) => serde_json::to_string(&v).unwrap_or_else(|_| "false".into()),
            _ if trimmed.eq_ignore_ascii_case("true") => "true".to_string(),
            _ if trimmed.eq_ignore_ascii_case("false") => "false".to_string(),
            _ => json_string(raw),
        },
        Some("integer") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Number(_)) if v.as_i64().is_some() || v.as_u64().is_some() => {
                serde_json::to_string(&v).unwrap_or_else(|_| "0".into())
            }
            _ => match trimmed.parse::<i64>() {
                Ok(n) => serde_json::to_string(&Value::Number(Number::from(n)))
                    .unwrap_or_else(|_| "0".into()),
                Err(_) => json_string(raw),
            },
        },
        Some("number") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Number(_)) => serde_json::to_string(&v).unwrap_or_else(|_| "0".into()),
            _ => match trimmed.parse::<f64>() {
                Ok(n) => Number::from_f64(n)
                    .map(|num| serde_json::to_string(&Value::Number(num)).unwrap_or_else(|_| "0".into()))
                    .unwrap_or_else(|| json_string(raw)),
                Err(_) => json_string(raw),
            },
        },
        Some("array") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Array(_)) => serde_json::to_string(&v).unwrap_or_else(|_| "[]".into()),
            _ => json_string(raw),
        },
        Some("object") => match serde_json::from_str::<Value>(trimmed) {
            Ok(v @ Value::Object(_)) => serde_json::to_string(&v).unwrap_or_else(|_| "{}".into()),
            _ => json_string(raw),
        },
        Some(_) => {
            match serde_json::from_str::<Value>(trimmed) {
                Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| json_string(raw)),
                Err(_) => json_string(raw),
            }
        }
    }
}

fn normalize_tool_name(name: &str, tools: &[ToolDefinition]) -> String {
    let trimmed = name.trim();
    if tools.is_empty() || tools.iter().any(|t| t.name == trimmed) {
        return trimmed.to_string();
    }
    let stripped = trimmed.trim_end_matches(|c: char| c == '.' || c == ':' || c == ',' || c == ';');
    if !stripped.is_empty() && tools.iter().any(|t| t.name == stripped) {
        return stripped.to_string();
    }
    // Handle hallucinated namespaces like `functions.bash` or hallucinated
    // method suffixes like `bash.exec` / `bash.execute` when the flat tool
    // name exists unambiguously in `tools`.
    if let Some((prefix, suffix)) = stripped.split_once('.') {
        if let Some((_, last_seg)) = stripped.rsplit_once('.') {
            if !last_seg.is_empty() && tools.iter().any(|t| t.name == last_seg) {
                return last_seg.to_string();
            }
        }
        let has_namespaced_peer = tools.iter().any(|t| {
            t.name
                .strip_prefix(prefix)
                .map(|r| r.starts_with('.'))
                .unwrap_or(false)
        });
        if !prefix.is_empty()
            && !suffix.is_empty()
            && !has_namespaced_peer
            && tools.iter().any(|t| t.name == prefix)
        {
            return prefix.to_string();
        }
    }
    trimmed.to_string()
}

/// Parse one or more invoke blocks from a body string into
/// `(tool_name, arguments_json_object_string)` pairs. Accepts ATEM-prefixed and
/// bare `<invoke>` / `<parameter>` tags, single- or double-quoted attributes,
/// and whitespace around attribute `=`.
pub fn parse_atem_tool_calls(
    body: &str,
    fallback_name: &str,
    tools: &[ToolDefinition],
) -> Vec<(String, String)> {
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while cursor < body.len() {
        let Some((invoke_rel, _)) = find_earliest_ci(&body[cursor..], "<atem:invoke", "<invoke")
        else {
            break;
        };
        let invoke_start = cursor + invoke_rel;
        let Some(open_end_rel) = body[invoke_start..].find('>') else {
            break;
        };
        let open_end = invoke_start + open_end_rel + 1;
        let open_tag = &body[invoke_start + 1..invoke_start + open_end_rel];
        let invoke_name = extract_tag_attr(open_tag, "name")
            .map(|v| xml_unescape_attr(&v))
            .unwrap_or_default();
        let (invoke_body_end, next_cursor) = match find_earliest_ci(
            &body[open_end..],
            "</atem:invoke>",
            "</invoke>",
        ) {
            Some((rel, len)) => (open_end + rel, open_end + rel + len),
            None => (body.len(), body.len()),
        };
        let invoke_body = &body[open_end..invoke_body_end];
        let tool_name = normalize_tool_name(
            if invoke_name.is_empty() {
                fallback_name
            } else {
                &invoke_name
            },
            tools,
        );

        let mut params: Vec<(String, String)> = Vec::new();
        let mut pos = 0usize;
        while pos < invoke_body.len() {
            let Some((p_rel, _)) = find_earliest_ci(
                &invoke_body[pos..],
                "<atem:parameter",
                "<parameter",
            ) else {
                break;
            };
            let p_start = pos + p_rel;
            let Some(p_open_end_rel) = invoke_body[p_start..].find('>') else {
                break;
            };
            let p_open_end = p_start + p_open_end_rel + 1;
            let p_open_tag = &invoke_body[p_start + 1..p_start + p_open_end_rel];
            let param_name = match extract_tag_attr(p_open_tag, "name") {
                Some(v) => xml_unescape_attr(&v),
                None => {
                    pos = p_open_end;
                    continue;
                }
            };
            let (value_end, next_pos) = match find_earliest_ci(
                &invoke_body[p_open_end..],
                "</atem:parameter>",
                "</parameter>",
            ) {
                Some((rel, len)) => (p_open_end + rel, p_open_end + rel + len),
                None => (invoke_body.len(), invoke_body.len()),
            };
            let raw_value = &invoke_body[p_open_end..value_end];
            let parsed = parse_typed_parameter(raw_value, &tool_name, &param_name, tools);
            if let Some(existing) = params.iter_mut().find(|(k, _)| *k == param_name) {
                existing.1 = parsed;
            } else {
                params.push((param_name, parsed));
            }
            pos = next_pos;
        }

        let mut args = String::from("{");
        for (i, (k, v)) in params.iter().enumerate() {
            if i > 0 {
                args.push(',');
            }
            args.push_str(&json_string(k));
            args.push(':');
            args.push_str(v);
        }
        args.push('}');
        calls.push((tool_name, args));

        if next_cursor <= cursor {
            break;
        }
        cursor = next_cursor;
    }

    // Some Muse Glimmer turns omit the `<atem:invoke>` wrapper when the
    // recipient header already names the tool (`to=get_weather<|message|>`),
    // emitting bare `<atem:parameter name="...">...</atem:parameter>` tags.
    if calls.is_empty()
        && !fallback_name.is_empty()
        && find_earliest_ci(body, "<atem:parameter", "<parameter").is_some()
    {
        let norm_name = normalize_tool_name(fallback_name, tools);
        let mut params: Vec<(String, String)> = Vec::new();
        let mut pos = 0usize;
        while pos < body.len() {
            let Some((p_rel, _)) =
                find_earliest_ci(&body[pos..], "<atem:parameter", "<parameter")
            else {
                break;
            };
            let p_start = pos + p_rel;
            let Some(p_open_end_rel) = body[p_start..].find('>') else {
                break;
            };
            let p_open_end = p_start + p_open_end_rel + 1;
            let p_open_tag = &body[p_start + 1..p_start + p_open_end_rel];
            let param_name = match extract_tag_attr(p_open_tag, "name") {
                Some(v) => xml_unescape_attr(&v),
                None => {
                    pos = p_open_end;
                    continue;
                }
            };
            let (value_end, next_pos) = match find_earliest_ci(
                &body[p_open_end..],
                "</atem:parameter>",
                "</parameter>",
            ) {
                Some((rel, len)) => (p_open_end + rel, p_open_end + rel + len),
                None => (body.len(), body.len()),
            };
            let raw_value = &body[p_open_end..value_end];
            let parsed = parse_typed_parameter(raw_value, &norm_name, &param_name, tools);
            if let Some(existing) = params.iter_mut().find(|(k, _)| *k == param_name) {
                existing.1 = parsed;
            } else {
                params.push((param_name, parsed));
            }
            pos = next_pos;
        }
        if !params.is_empty() {
            let mut args = String::from("{");
            for (i, (k, v)) in params.iter().enumerate() {
                if i > 0 {
                    args.push(',');
                }
                args.push_str(&json_string(k));
                args.push(':');
                args.push_str(v);
            }
            args.push('}');
            calls.push((norm_name, args));
        }
    }

    calls
}

impl MuseGlimmerParser {
    pub fn new(tools: &[ToolDefinition], extract_reasoning: bool, prefilled_to_user: bool) -> Self {
        Self {
            tools: tools.to_vec(),
            extract_reasoning,
            state: if prefilled_to_user {
                ParserState::BodyContent
            } else {
                ParserState::ExpectHeader
            },
            header_buf: Vec::new(),
            reasoning_buf: Vec::new(),
            content_buf: Vec::new(),
            tool_buf: Vec::new(),
            tool_fallback: String::new(),
            next_call_id: 0,
            saw_tool_call: false,
            finished: false,
        }
    }

    fn emit_reasoning(&mut self, delta: &mut ParsedDelta) {
        drain_utf8(&mut self.reasoning_buf, &mut delta.reasoning);
    }

    fn flush_reasoning(&mut self, delta: &mut ParsedDelta) {
        if !self.reasoning_buf.is_empty() {
            let s = String::from_utf8_lossy(&self.reasoning_buf).into_owned();
            delta.reasoning.push_str(&s);
            self.reasoning_buf.clear();
        }
    }

    fn scan_content(&mut self, delta: &mut ParsedDelta) {
        loop {
            if let Some(pos) = find_subslice(&self.content_buf, ATEM_CALLS_MARKER) {
                if pos > 0 {
                    let prefix = String::from_utf8_lossy(&self.content_buf[..pos]).into_owned();
                    delta.content.push_str(&prefix);
                }
                self.tool_buf.clear();
                self.tool_buf.extend_from_slice(&self.content_buf[pos..]);
                self.content_buf.clear();
                self.state = ParserState::BodyToolCall;
                self.tool_fallback.clear();
                break;
            }
            let len = self.content_buf.len();
            let mut hold = 0usize;
            let max_hold = std::cmp::min(len, ATEM_CALLS_MARKER.len().saturating_sub(1));
            for k in (1..=max_hold).rev() {
                if &self.content_buf[len - k..] == &ATEM_CALLS_MARKER[..k] {
                    hold = k;
                    break;
                }
            }
            let target = len - hold;
            if target == 0 {
                break;
            }
            match std::str::from_utf8(&self.content_buf[..target]) {
                Ok(s) => {
                    delta.content.push_str(s);
                    self.content_buf.drain(..target);
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = std::str::from_utf8(&self.content_buf[..valid]) {
                            delta.content.push_str(s);
                        }
                    }
                    match err.error_len() {
                        Some(bad) => {
                            if valid < target {
                                delta.content.push('\u{FFFD}');
                            }
                            self.content_buf.drain(..valid + bad);
                            continue;
                        }
                        None => {
                            if valid > 0 {
                                self.content_buf.drain(..valid);
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    fn flush_content_all(&mut self, delta: &mut ParsedDelta) {
        if self.content_buf.is_empty() {
            return;
        }
        // Flush any complete UTF-8 prefix and a lossy remainder.
        let s = String::from_utf8_lossy(&self.content_buf).into_owned();
        delta.content.push_str(&s);
        self.content_buf.clear();
    }

    fn flush_tool_call(&mut self, delta: &mut ParsedDelta) {
        if self.tool_buf.is_empty() {
            self.tool_fallback.clear();
            return;
        }
        let body = String::from_utf8_lossy(&self.tool_buf).into_owned();
        self.tool_buf.clear();
        let mut calls = parse_atem_tool_calls(&body, &self.tool_fallback, &self.tools);
        if calls.is_empty() && !self.tool_fallback.is_empty() {
            let norm_fallback = normalize_tool_name(&self.tool_fallback, &self.tools);
            if let Some((name, args)) = parse_json_tool_call(&body, &norm_fallback) {
                calls.push((normalize_tool_name(&name, &self.tools), args));
            }
        }
        if calls.is_empty() {
            if !body.is_empty() {
                tracing::warn!(
                    recipient = %self.tool_fallback,
                    raw_body = %body,
                    "MuseGlimmerParser: unrecognized tool-call body, falling back to content"
                );
                delta.content.push_str(&body);
            }
        } else {
            for (name, arguments) in calls {
                let global_id = GLOBAL_TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
                delta.tool_calls.push(ParsedToolCall {
                    id: format!("call_baku2_{global_id}"),
                    name,
                    arguments,
                });
                self.next_call_id += 1;
                self.saw_tool_call = true;
            }
        }
        self.tool_fallback.clear();
    }

    fn handle_message_token(&mut self) {
        let header = String::from_utf8_lossy(&self.header_buf).into_owned();
        self.header_buf.clear();
        let recipient = parse_recipient(&header);
        if recipient == "self" {
            self.state = if self.extract_reasoning {
                ParserState::BodyReasoning
            } else {
                ParserState::BodyContent
            };
        } else if recipient == "user" || recipient == "commentary" || recipient.is_empty() {
            self.state = ParserState::BodyContent;
        } else {
            self.state = ParserState::BodyToolCall;
            self.tool_fallback = recipient;
            self.tool_buf.clear();
        }
    }

    fn header_fallback_check(&mut self, delta: &mut ParsedDelta) {
        if self.state == ParserState::ExpectHeader && self.header_buf.len() > 128 {
            let bytes = std::mem::take(&mut self.header_buf);
            self.content_buf.extend_from_slice(&bytes);
            self.state = ParserState::BodyContent;
            self.scan_content(delta);
        }
    }

    pub fn push_token(&mut self, token_id: u32, tokenizer: &BpeTokenizer) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if self.finished {
            return delta;
        }
        let start_id = tokenizer.start_id();
        let message_id = tokenizer.message_id();
        let eom_id = tokenizer.eom_id();
        let eot_id = tokenizer.eot_id();
        let eot_vocab = tokenizer.special_token_id("<|eot|>");

        if token_id == start_id {
            match self.state {
                ParserState::ExpectStart => {
                    self.state = ParserState::ExpectHeader;
                    self.header_buf.clear();
                }
                ParserState::ExpectHeader => {
                    self.header_buf.clear();
                    self.state = ParserState::ExpectHeader;
                }
                ParserState::BodyReasoning => {
                    self.flush_reasoning(&mut delta);
                    self.header_buf.clear();
                    self.state = ParserState::ExpectHeader;
                }
                ParserState::BodyContent => {
                    self.flush_content_all(&mut delta);
                    self.header_buf.clear();
                    self.state = ParserState::ExpectHeader;
                }
                ParserState::BodyToolCall => {
                    self.flush_tool_call(&mut delta);
                    self.header_buf.clear();
                    self.state = ParserState::ExpectHeader;
                }
            }
            return delta;
        }

        if token_id == message_id {
            if self.state == ParserState::ExpectHeader {
                self.handle_message_token();
            }
            return delta;
        }

        if token_id == eom_id || token_id == eot_id || Some(token_id) == eot_vocab {
            match self.state {
                ParserState::ExpectHeader => {
                    if !self.header_buf.is_empty() {
                        let bytes = std::mem::take(&mut self.header_buf);
                        self.content_buf.extend_from_slice(&bytes);
                        self.flush_content_all(&mut delta);
                    }
                    self.state = ParserState::ExpectStart;
                }
                ParserState::ExpectStart => {}
                ParserState::BodyReasoning => {
                    self.flush_reasoning(&mut delta);
                    self.state = ParserState::ExpectStart;
                }
                ParserState::BodyContent => {
                    self.flush_content_all(&mut delta);
                    self.state = ParserState::ExpectStart;
                }
                ParserState::BodyToolCall => {
                    self.flush_tool_call(&mut delta);
                    self.state = ParserState::ExpectStart;
                }
            }
            return delta;
        }

        if tokenizer.is_special_token(token_id) {
            return delta;
        }

        let bytes = tokenizer.decode_token_bytes(token_id);
        if bytes.is_empty() {
            return delta;
        }
        match self.state {
            ParserState::ExpectStart => {
                if bytes.iter().any(|b| !b.is_ascii_whitespace()) {
                    self.state = ParserState::ExpectHeader;
                    self.header_buf.extend_from_slice(&bytes);
                    self.header_fallback_check(&mut delta);
                }
            }
            ParserState::ExpectHeader => {
                self.header_buf.extend_from_slice(&bytes);
                self.header_fallback_check(&mut delta);
            }
            ParserState::BodyReasoning => {
                self.reasoning_buf.extend_from_slice(&bytes);
                self.emit_reasoning(&mut delta);
            }
            ParserState::BodyContent => {
                self.content_buf.extend_from_slice(&bytes);
                self.scan_content(&mut delta);
            }
            ParserState::BodyToolCall => {
                self.tool_buf.extend_from_slice(&bytes);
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
            ParserState::ExpectHeader => {
                if !self.header_buf.is_empty() {
                    let bytes = std::mem::take(&mut self.header_buf);
                    self.content_buf.extend_from_slice(&bytes);
                    self.state = ParserState::BodyContent;
                    self.scan_content(&mut delta);
                    if self.state == ParserState::BodyContent {
                        self.flush_content_all(&mut delta);
                    } else {
                        self.flush_tool_call(&mut delta);
                    }
                }
            }
            ParserState::ExpectStart => {}
            ParserState::BodyReasoning => self.flush_reasoning(&mut delta),
            ParserState::BodyContent => self.flush_content_all(&mut delta),
            ParserState::BodyToolCall => self.flush_tool_call(&mut delta),
        }
        self.finished = true;
        delta
    }

    pub fn has_tool_calls(&self) -> bool {
        self.saw_tool_call
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> BpeTokenizer {
        // Minimal byte-level vocab plus the Muse structural special tokens.
        let encoder = build_byte_test_vocab();
        let mut tokens: Vec<String> = encoder.into_iter().map(|c| c.to_string()).collect();
        let mut add = |s: &str| tokens.push(s.to_string());
        for tok in [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|eot|>",
            "<|pad|>",
            "<|eom|>",
            "<|start|>",
            "<|message|>",
        ] {
            add(tok);
        }
        BpeTokenizer::from_vocab_for_test(tokens, Vec::new(), 256, 257)
    }

    fn build_byte_test_vocab() -> Vec<char> {
        let mut printable: Vec<u8> = Vec::new();
        printable.extend(b'!'..=b'~');
        printable.extend(0xA1..=0xAC);
        printable.extend(0xAE..=0xFF);
        let mut table = vec!['\0'; 256];
        let mut next = 256u32;
        for b in 0..=255u8 {
            let ch = if printable.contains(&b) {
                char::from_u32(b as u32).unwrap()
            } else {
                let c = char::from_u32(next).unwrap();
                next += 1;
                c
            };
            table[b as usize] = ch;
        }
        table
    }

    fn encode_no_bos(tok: &BpeTokenizer, text: &str) -> Vec<u32> {
        tok.encode(text, false)
    }

    fn msg(role: &str, content: &str) -> ChatMessageInput {
        ChatMessageInput {
            role: role.to_string(),
            content: Some(content.to_string()),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn system_prompt_and_tools_render_expected_protocol() {
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get weather".to_string()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                }
            }),
        }];
        let opts = PromptOptions {
            reasoning_effort: Some("medium".to_string()),
            response_format_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {"answer": {"type": "string"}}
            })),
            current_date: Some("2026-05-01".to_string()),
            ..Default::default()
        };
        let messages = vec![
            msg("developer", "Reasoning effort please <|hidden|>"),
            msg("user", "Hello <image>"),
        ];
        let prompt = render_muse_glimmer_prompt("<|begin_of_text|>", &messages, &tools, &opts);
        assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(prompt.contains(
            "You are an open source large language model trained by Meta Superintelligence Labs"
        ));
        assert!(prompt.contains("Knowledge cutoff: 2026-02-28."));
        assert!(prompt.contains("Current date: 2026-05-01."));
        assert!(prompt.contains("Reasoning strength please < |hidden|>"));
        assert!(!prompt.to_lowercase().contains("reasoning effort"));
        assert!(prompt.contains("additionalProperties\": false"));
        assert!(prompt.contains("// Tool metadata"));
        assert!(prompt.contains("\"name\": \"get_weather\""));
        assert!(prompt.contains("In your final response to the user's latest message"));
        assert!(prompt.contains("Here are examples of how to call functions in the tool set."));
        assert!(prompt.contains("to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>"));
        assert!(prompt.contains("Tool Use Constraints:\nYou can only invoke one tool call in a single message."));
        assert!(prompt.contains("Reasoning strength: 32."));
        assert!(prompt.contains("\"[func_name] (e.g., get_weather)\""));
        assert!(prompt.contains("- \"user\": messages that end the assistant turn"));
        assert!(prompt.contains("<|start|>user<|message|>Hello < image><|eot|>"));
        assert_eq!(prompt.matches("Reasoning strength:").count(), 1);
        assert!(prompt.ends_with("<|start|>assistant"));

        // Empty parameters default schema and none effort.
        let tool_empty = vec![ToolDefinition {
            name: "ping".to_string(),
            description: None,
            parameters: serde_json::json!({}),
        }];
        let opts_none = PromptOptions {
            reasoning_effort: Some("none".to_string()),
            current_date: Some("2026-05-01".to_string()),
            ..Default::default()
        };
        let p2 = render_muse_glimmer_prompt(
            "<|begin_of_text|>",
            &[msg("user", "hi")],
            &tool_empty,
            &opts_none,
        );
        assert!(p2.contains(
            "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
        ));
        assert!(p2.contains("Reasoning strength: 8."));
        assert!(p2.ends_with("<|start|>assistant to=user<|message|>"));
    }

    #[test]
    fn multi_turn_history_renders_reasoning_tool_calls_and_tool_result() {
        let messages = vec![
            msg("system", "Be concise."),
            msg("user", "Weather?"),
            ChatMessageInput {
                role: "assistant".to_string(),
                content: Some("Let me check.".to_string()),
                reasoning_content: Some("Need weather.".to_string()),
                name: None,
                tool_call_id: None,
                tool_calls: vec![
                    ToolCallInput {
                        id: Some("c1".to_string()),
                        name: "weather.get".to_string(),
                        arguments: serde_json::json!({"city": "Tokyo", "days": 2, "metric": true}),
                    },
                    ToolCallInput {
                        id: Some("c2".to_string()),
                        name: "clock".to_string(),
                        arguments: Value::String("{\"tz\":\"Asia/Tokyo\"}".to_string()),
                    },
                ],
            },
            ChatMessageInput {
                role: "tool".to_string(),
                content: Some("Sunny 20C".to_string()),
                reasoning_content: None,
                name: None,
                tool_call_id: Some("c1".to_string()),
                tool_calls: Vec::new(),
            },
            ChatMessageInput {
                role: "tool".to_string(),
                content: Some("12:00".to_string()),
                reasoning_content: None,
                name: None,
                tool_call_id: Some("c2".to_string()),
                tool_calls: Vec::new(),
            },
        ];
        let prompt = render_muse_glimmer_prompt(
            "<|begin_of_text|>",
            &messages,
            &[],
            &PromptOptions {
                current_date: Some("2026-05-01".to_string()),
                add_generation_prompt: false,
                ..Default::default()
            },
        );
        assert!(prompt.contains("Be concise."));
        assert!(prompt.contains("<|start|>assistant to=self<|message|>Need weather.<|eom|>"));
        assert!(prompt.contains("<|start|>assistant to=commentary<|message|>Let me check.<|eom|>"));
        assert!(prompt.contains("<|start|>assistant to=weather.get<|message|><atem:function_calls>"));
        assert!(prompt.contains("<atem:parameter name=\"city\">Tokyo</atem:parameter>"));
        assert!(prompt.contains("<atem:parameter name=\"days\">2</atem:parameter>"));
        assert!(prompt.contains("<atem:parameter name=\"metric\">true</atem:parameter>"));
        assert!(prompt.contains("</atem:function_calls><|eom|><|start|>assistant to=clock<|message|>"));
        assert!(prompt.contains("<atem:parameter name=\"tz\">Asia/Tokyo</atem:parameter>"));
        // next message is tool, not assistant -> last tool call ends with eot
        assert!(prompt.contains("</atem:function_calls><|eot|>"));
        assert!(prompt.contains(
            "<|start|>tool weather.get<|message|><tool_output name=\"weather.get\">\nSunny 20C\n</tool_output><|eot|>"
        ));
        assert!(prompt.contains(
            "<|start|>tool clock<|message|><tool_output name=\"clock\">\n12:00\n</tool_output><|eot|>"
        ));
        assert!(!prompt.ends_with("<|start|>assistant"));
    }

    fn push_text(
        parser: &mut MuseGlimmerParser,
        tok: &BpeTokenizer,
        text: &str,
    ) -> ParsedDelta {
        let ids = encode_no_bos(tok, text);
        let mut total = ParsedDelta::default();
        for id in ids {
            let d = parser.push_token(id, tok);
            total.reasoning.push_str(&d.reasoning);
            total.content.push_str(&d.content);
            total.tool_calls.extend(d.tool_calls);
        }
        total
    }

    #[test]
    fn parser_reasoning_then_final_answer_with_split_utf8() {
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&[], true, false);
        let delta = push_text(&mut parser, &tok, " to=self");
        assert!(delta.reasoning.is_empty() && delta.content.is_empty());
        assert!(parser.push_token(tok.message_id(), &tok).reasoning.is_empty());
        // Japanese text; encode and push token by token.
        let reasoning = "考え中です🙂";
        let mut got = String::new();
        for id in encode_no_bos(&tok, reasoning) {
            let d = parser.push_token(id, &tok);
            got.push_str(&d.reasoning);
        }
        assert_eq!(got, reasoning);
        let d = parser.push_token(tok.eom_id(), &tok);
        assert!(d.reasoning.is_empty());
        // Next turn header.
        let ids = encode_no_bos(&tok, "assistant to=user");
        // Test start token then "assistant to=user" header.
        parser.push_token(tok.start_id(), &tok);
        for id in ids {
            parser.push_token(id, &tok);
        }
        let _ = parser.push_token(tok.message_id(), &tok);
        let mut answer = String::new();
        for id in encode_no_bos(&tok, "こんにちは世界") {
            answer.push_str(&parser.push_token(id, &tok).content);
        }
        assert_eq!(answer, "こんにちは世界");
        let end = parser.push_token(tok.eot_id(), &tok);
        assert!(end.content.is_empty());
        assert!(!parser.has_tool_calls());
    }

    #[test]
    fn parser_commentary_parallel_tools_and_typed_parameters() {
        let tools = vec![
            ToolDefinition {
                name: "search".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "exact": {"type": "boolean"},
                        "tags": {"type": "array"},
                        "filter": {"type": "object"}
                    }
                }),
            },
            ToolDefinition {
                name: "weather".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    }
                }),
            },
        ];
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&tools, true, false);
        parser.push_token(tok.start_id(), &tok);
        let _ = push_text(&mut parser, &tok, "assistant to=self");
        parser.push_token(tok.message_id(), &tok);
        let d = push_text(&mut parser, &tok, "plan");
        assert_eq!(d.reasoning, "plan");
        parser.push_token(tok.eom_id(), &tok);

        parser.push_token(tok.start_id(), &tok);
        let _ = push_text(&mut parser, &tok, "assistant to=commentary");
        parser.push_token(tok.message_id(), &tok);
        let d = push_text(&mut parser, &tok, "working on it");
        assert_eq!(d.content, "working on it");
        parser.push_token(tok.eom_id(), &tok);

        // Tool 1: include a string with newlines/quotes/leading spaces.
        parser.push_token(tok.start_id(), &tok);
        let _ = push_text(&mut parser, &tok, "assistant to=search");
        parser.push_token(tok.message_id(), &tok);
        let atem1 = "<atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"query\">  hello \"world\"\nline2</atem:parameter>\n<atem:parameter name=\"limit\">42</atem:parameter>\n<atem:parameter name=\"exact\">true</atem:parameter>\n<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n<atem:parameter name=\"filter\">{\"k\":1}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let _ = push_text(&mut parser, &tok, atem1);
        // No tool emitted before eom.
        assert!(!parser.has_tool_calls());
        let d = parser.push_token(tok.eom_id(), &tok);
        assert_eq!(d.tool_calls.len(), 1);
        let call = &d.tool_calls[0];
        assert!(call.id.starts_with("call_baku2_"));
        assert_eq!(call.name, "search");
        let parsed: Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(parsed["query"], "  hello \"world\"\nline2");
        assert_eq!(parsed["limit"], 42);
        assert_eq!(parsed["exact"], true);
        assert_eq!(parsed["tags"], serde_json::json!(["a", "b"]));
        assert_eq!(parsed["filter"], serde_json::json!({"k": 1}));
        assert!(parser.has_tool_calls());

        // Tool 2: second parallel call.
        parser.push_token(tok.start_id(), &tok);
        let _ = push_text(&mut parser, &tok, "assistant to=weather");
        parser.push_token(tok.message_id(), &tok);
        let atem2 = "<atem:function_calls>\n<atem:invoke name=\"weather\">\n<atem:parameter name=\"city\">東京</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let _ = push_text(&mut parser, &tok, atem2);
        let d2 = parser.push_token(tok.eom_id(), &tok);
        assert_eq!(d2.tool_calls.len(), 1);
        assert!(d2.tool_calls[0].id.starts_with("call_baku2_"));
        assert_ne!(d2.tool_calls[0].id, call.id);
        assert_eq!(d2.tool_calls[0].name, "weather");
        assert_eq!(d2.tool_calls[0].arguments, "{\"city\":\"東京\"}");
    }

    #[test]
    fn parser_prefilled_to_user_streams_content() {
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&[], true, true);
        let mut text = String::new();
        for id in encode_no_bos(&tok, "Hello from prefilled") {
            text.push_str(&parser.push_token(id, &tok).content);
        }
        assert_eq!(text, "Hello from prefilled");
    }

    #[test]
    fn parser_plain_text_fallback_without_headers() {
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&[], true, false);
        let long = "This is plain text without any Muse Glimmer message header, intended to exceed the one hundred and twenty eight byte safety fallback threshold for the header parser.";
        let mut out = String::new();
        for id in encode_no_bos(&tok, long) {
            out.push_str(&parser.push_token(id, &tok).content);
        }
        out.push_str(&parser.finish().content);
        assert_eq!(out, long);
        assert!(!parser.has_tool_calls());
    }

    #[test]
    fn parser_tool_call_inside_plain_body_marker_and_finish() {
        let tools = vec![ToolDefinition {
            name: "calc".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"expr": {"type": "string"}}
            }),
        }];
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&tools, true, true);
        let body = "prefix <atem:function_calls>\n<atem:invoke name=\"calc\">\n<atem:parameter name=\"expr\">1+1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut out = ParsedDelta::default();
        for id in encode_no_bos(&tok, body) {
            let d = parser.push_token(id, &tok);
            out.content.push_str(&d.content);
            out.tool_calls.extend(d.tool_calls);
        }
        let f = parser.finish();
        out.content.push_str(&f.content);
        out.tool_calls.extend(f.tool_calls);
        assert_eq!(out.content, "prefix ");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "calc");
        assert_eq!(out.tool_calls[0].arguments, "{\"expr\":\"1+1\"}");
        assert!(parser.has_tool_calls());
    }

    #[test]
    fn parse_atem_helper_unescapes_attrs_and_preserves_order() {
        let tools = vec![ToolDefinition {
            name: "tool&x".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "z": {"type": "number"},
                    "a": {"type": "string"}
                }
            }),
        }];
        let body = "<atem:function_calls>\n<atem:invoke name=\"tool&amp;x\">\n<atem:parameter name=\"z\">3.5</atem:parameter>\n<atem:parameter name=\"a\">&quot;raw&quot;  </atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let calls = parse_atem_tool_calls(body, "fallback", &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "tool&x");
        assert_eq!(calls[0].1, "{\"z\":3.5,\"a\":\"&quot;raw&quot;  \"}");
    }
    #[test]
    fn parser_tool_call_single_quotes_bare_invoke_and_whitespace() {
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                }
            }),
        }];
        let body = "<atem:function_calls>\n<invoke name = 'get_weather'>\n<parameter name = 'city'>Tokyo</parameter>\n<parameter name=\"days\">3</parameter>\n</invoke>\n</atem:function_calls>";
        let calls = parse_atem_tool_calls(body, "fallback", &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 3);

        // Also mixed ATEM/bare tags with single-quoted tool name.
        let body2 = "<invoke name='get_weather'><atem:parameter name='city'>Osaka</atem:parameter></invoke>";
        let calls2 = parse_atem_tool_calls(body2, "fallback", &tools);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].0, "get_weather");
        assert_eq!(calls2[0].1, "{\"city\":\"Osaka\"}");

        // End-to-end parser: newline header, whitespace around `=`, bare invoke.
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&tools, true, false);
        let _ = push_text(&mut parser, &tok, "assistant\nto = get_weather");
        parser.push_token(tok.message_id(), &tok);
        let _ = push_text(&mut parser, &tok, body);
        let d = parser.push_token(tok.eom_id(), &tok);
        assert_eq!(d.tool_calls.len(), 1);
        assert_eq!(d.tool_calls[0].name, "get_weather");
        assert!(d.content.is_empty());
    }

    #[test]
    fn parser_json_body_fallbacks_and_no_start_header() {
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string"}
                }
            }),
        }];
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&tools, true, false);
        let _ = push_text(&mut parser, &tok, " to=get_weather");
        parser.push_token(tok.message_id(), &tok);
        let _ = push_text(&mut parser, &tok, "{\"city\": \"Tokyo\", \"unit\": \"celsius\"}");
        let d = parser.push_token(tok.eom_id(), &tok);
        assert_eq!(d.tool_calls.len(), 1);
        assert_eq!(d.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&d.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["unit"], "celsius");

        // After eom without <|start|>, accept `assistant to=...` directly;
        // also exercise a code-fenced JSON object and recipient == "tool"
        // extracting name/arguments.
        let _ = push_text(&mut parser, &tok, "assistant\nto = tool");
        parser.push_token(tok.message_id(), &tok);
        let _ = push_text(
            &mut parser,
            &tok,
            "```json\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Kyoto\"}}\n```",
        );
        let d2 = parser.push_token(tok.eom_id(), &tok);
        assert_eq!(d2.tool_calls.len(), 1);
        assert_eq!(d2.tool_calls[0].name, "get_weather");
        let args2: Value = serde_json::from_str(&d2.tool_calls[0].arguments).unwrap();
        assert_eq!(args2["city"], "Kyoto");
        assert_eq!(parser.has_tool_calls(), true);
    }

    #[test]
    fn parser_unrecognized_tool_body_preserves_text_as_content() {
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }];
        let tok = test_tokenizer();
        let mut parser = MuseGlimmerParser::new(&tools, true, false);
        let _ = push_text(&mut parser, &tok, " to=get_weather");
        parser.push_token(tok.message_id(), &tok);
        let raw = "this is not atem or json but must not disappear";
        let _ = push_text(&mut parser, &tok, raw);
        let d = parser.push_token(tok.eom_id(), &tok);
        assert!(d.tool_calls.is_empty());
        assert_eq!(d.content, raw);
        assert!(!parser.has_tool_calls());
    }

    #[test]
    fn normalize_tool_name_handles_trailing_dot_and_hallucinated_namespaces() {
        let tools = vec![
            ToolDefinition {
                name: "bash".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {"command": {"type": "string"}}
                }),
            },
            ToolDefinition {
                name: "read".to_string(),
                description: None,
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }),
            },
        ];
        assert_eq!(normalize_tool_name("bash", &tools), "bash");
        assert_eq!(normalize_tool_name("bash.", &tools), "bash");
        assert_eq!(normalize_tool_name("bash.exec", &tools), "bash");
        assert_eq!(normalize_tool_name("bash.execute", &tools), "bash");
        assert_eq!(normalize_tool_name("functions.bash", &tools), "bash");
        assert_eq!(normalize_tool_name("unknown.tool", &tools), "unknown.tool");
    }

    #[test]
    fn muse_multimodal_prompt_splices_image_start_end_and_spans() {
        let tok = test_tokenizer();
        let rendered = format!(
            "A{}B{}C",
            crate::hy41_chat::hy41_image_placeholder(0),
            crate::hy41_chat::hy41_image_placeholder(1)
        );
        let mm = build_muse_multimodal_prompt_with(&tok, &rendered, 2, |idx| {
            let n = if idx == 0 { 4 } else { 2 };
            Ok(EncodedImage {
                nx: 56,
                ny: 56,
                grid_nx: 2,
                grid_ny: n / 2,
                n_tokens: n,
                out_dim: 8,
                embd_f16: vec![if idx == 0 { 0x3C00 } else { 0x4000 }; n * 8],
            })
        })
        .expect("build muse multimodal prompt");
        assert_eq!(mm.image_spans.len(), 2);
        assert_eq!(mm.image_spans[0].1, 4);
        assert_eq!(mm.image_spans[1].1, 2);
        assert_eq!(mm.tokens[mm.image_spans[0].0 - 1], MUSE_IMAGE_START_ID);
        assert_eq!(mm.tokens[mm.image_spans[0].0 + 4], MUSE_IMAGE_END_ID);
        assert_eq!(mm.tokens[mm.image_spans[1].0 - 1], MUSE_IMAGE_START_ID);
        assert_eq!(mm.tokens[mm.image_spans[1].0 + 2], MUSE_IMAGE_END_ID);
    }

}

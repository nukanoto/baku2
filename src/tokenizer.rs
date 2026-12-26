//! GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
//!
//! Supports Muse Glimmer / Llama-4 style special tokens, pre-tokenization
//! (GPT-2 regex approximation without external dependencies), merge-based BPE
//! encoding, byte-level decoding, and chat prompt formatting.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use anyhow::{Context, Result};

use crate::gguf::{GgufFile, MetadataValue};

const DEFAULT_BOS: u32 = 200000;
const DEFAULT_EOS: u32 = 200001;
const DEFAULT_EOT: u32 = 200008;
const DEFAULT_PAD: u32 = 200018;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizer {
    /// OpenAI `o200k_base` / Meta Llama-4 (`tokenizer.ggml.pre = "llama4"`).
    Llama4O200k,
    /// Legacy GPT-2 pre-tokenizer (`tokenizer.ggml.pre = "gpt2"`).
    Gpt2,
    /// Tencent Hy4.1-flash / DeepSeek-3 style 3-stage split
    /// (`tokenizer.ggml.pre = "hy_v4"`, `"hunyuan-dense"`, `"joyai-llm"`):
    /// `num3` -> `cjk_run` -> `deepseek3`.
    HyV4,
}

fn pre_tokenizer_from_name(name: Option<&str>) -> PreTokenizer {
    match name.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("gpt2") | Some("gpt-2") => PreTokenizer::Gpt2,
        Some("hy_v4") | Some("hunyuan-dense") | Some("joyai-llm") => PreTokenizer::HyV4,
        _ => PreTokenizer::Llama4O200k,
    }
}

/// Byte-level BPE tokenizer for Muse Glimmer 1.5.
pub struct BpeTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pre_tokenizer: PreTokenizer,
    bos_id: u32,
    eos_id: u32,
    eot_id: u32,
    pad_id: u32,
    /// Token ids that are special/control tokens (skipped when decoding).
    special_ids: HashSet<u32>,
    /// Token ids marked `GGML_TOKEN_TYPE_USER_DEFINED` (type 4, e.g. Hy4.1's
    /// `<think:opensource>` / `<tool_call:opensource>` / `<arg_key:opensource>`):
    /// matched atomically before BPE during `encode`, and emitted verbatim as
    /// UTF-8 bytes during `decode`.
    user_defined_ids: HashSet<u32>,
    /// Special / user-defined token strings indexed by their first character, longest first.
    special_by_first: HashMap<char, Vec<(String, u32)>>,
    /// Memoized tokenization of pre-tokenized pieces.
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl BpeTokenizer {
    /// Load the tokenizer from GGUF metadata (`tokenizer.ggml.*`).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = string_array(gguf, "tokenizer.ggml.tokens")
            .context("missing or invalid tokenizer.ggml.tokens")?;
        if tokens.is_empty() {
            anyhow::bail!("tokenizer.ggml.tokens is empty");
        }
        let merges = match gguf.get_meta("tokenizer.ggml.merges") {
            Some(MetadataValue::Array(_)) => string_array(gguf, "tokenizer.ggml.merges")?,
            Some(_) => anyhow::bail!("tokenizer.ggml.merges is not an array"),
            None => Vec::new(),
        };
        let token_types: Option<Vec<u32>> = gguf
            .get_meta("tokenizer.ggml.token_type")
            .and_then(MetadataValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_u64().map(|n| n as u32).unwrap_or(0))
                    .collect()
            });

        let bos = meta_u32(gguf, &["tokenizer.ggml.bos_token_id", "muse-glimmer.bos_token_id"])
            .unwrap_or(DEFAULT_BOS);
        let eos = meta_u32(gguf, &["tokenizer.ggml.eos_token_id", "muse-glimmer.eos_token_id"])
            .unwrap_or(DEFAULT_EOS);
        let eot = meta_u32(gguf, &["tokenizer.ggml.eot_token_id", "muse-glimmer.eot_token_id"])
            .unwrap_or(DEFAULT_EOT);
        let pad = meta_u32(gguf, &["tokenizer.ggml.pad_token_id", "muse-glimmer.pad_token_id"])
            .unwrap_or(DEFAULT_PAD);

        let pre_tokenizer = pre_tokenizer_from_name(
            gguf.get_meta("tokenizer.ggml.pre")
                .and_then(MetadataValue::as_str),
        );

        Ok(Self::build(
            tokens,
            merges,
            bos,
            eos,
            eot,
            pad,
            token_types,
            pre_tokenizer,
        ))
    }

    /// Construct a tokenizer directly from vocab/merge lists (used by tests).
    pub fn from_vocab_for_test(
        tokens: Vec<String>,
        merges: Vec<String>,
        bos: u32,
        eos: u32,
    ) -> Self {
        Self::build(
            tokens,
            merges,
            bos,
            eos,
            DEFAULT_EOT,
            DEFAULT_PAD,
            None,
            PreTokenizer::Llama4O200k,
        )
    }

    /// Construct a tokenizer with an explicit `tokenizer.ggml.pre` name (tests).
    #[cfg(test)]
    pub fn from_vocab_for_test_with_pre(
        tokens: Vec<String>,
        merges: Vec<String>,
        bos: u32,
        eos: u32,
        pre: &str,
    ) -> Self {
        Self::build(
            tokens,
            merges,
            bos,
            eos,
            DEFAULT_EOT,
            DEFAULT_PAD,
            None,
            pre_tokenizer_from_name(Some(pre)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        tokens: Vec<String>,
        merges: Vec<String>,
        bos_id: u32,
        eos_id: u32,
        eot_id: u32,
        pad_id: u32,
        token_types: Option<Vec<u32>>,
        pre_tokenizer: PreTokenizer,
    ) -> Self {
        let byte_encoder = build_byte_encoder();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(ch, b as u8);
        }

        let mut token_to_id: HashMap<String, u32> =
            HashMap::with_capacity(tokens.len().saturating_mul(2));
        for (idx, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(idx as u32);
        }

        let mut merge_map: HashMap<(String, String), u32> =
            HashMap::with_capacity(merges.len().saturating_mul(2));
        for (rank, line) in merges.iter().enumerate() {
            let mut parts = line.split_whitespace();
            if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                merge_map
                    .entry((a.to_string(), b.to_string()))
                    .or_insert(rank as u32);
            }
        }

        // Identify special/control tokens (GGML types 2/3) and user-defined
        // atomic tokens (GGML type 4, such as Hy4.1's `<think:opensource>` and
        // `<tool_call:opensource>` markers).
        let mut special_ids: HashSet<u32> = HashSet::new();
        let mut user_defined_ids: HashSet<u32> = HashSet::new();
        special_ids.insert(bos_id);
        special_ids.insert(eos_id);
        special_ids.insert(eot_id);
        special_ids.insert(pad_id);

        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            let tt = token_types.as_ref().and_then(|v| v.get(idx)).copied().unwrap_or(0);
            let is_control = tt == 2 || tt == 3;
            let is_user_defined = tt == 4;
            let looks_special = is_angle_special(tok);
            if is_control || looks_special {
                special_ids.insert(id);
            } else if is_user_defined {
                user_defined_ids.insert(id);
            }
        }

        // Collect special & user-defined token strings for atomic pre-BPE
        // scanning, with canonical fallbacks for the four primary special ids
        // when they are absent from the vocab.
        let mut special_entries: HashMap<String, u32> = HashMap::new();
        for &id in special_ids.iter().chain(user_defined_ids.iter()) {
            if let Some(Some(s)) = tokens.get(id as usize).map(|s| {
                if s.is_empty() {
                    None
                } else {
                    Some(s.clone())
                }
            }) {
                special_entries.entry(s).or_insert(id);
            }
        }
        for (id, canonical) in [
            (bos_id, "<|begin_of_text|>"),
            (eos_id, "<|end_of_text|>"),
            (eot_id, "<|eot_id|>"),
            (pad_id, "<|pad|>"),
        ] {
            let has_vocab_str = tokens
                .get(id as usize)
                .map(|s| !s.is_empty())
                .unwrap_or(false);
            if !has_vocab_str {
                special_entries.entry(canonical.to_string()).or_insert(id);
            }
        }

        let mut special_by_first: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        for (s, id) in special_entries {
            if let Some(ch) = s.chars().next() {
                special_by_first.entry(ch).or_default().push((s, id));
            }
        }
        for list in special_by_first.values_mut() {
            list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }

        Self {
            vocab: tokens,
            token_to_id,
            merges: merge_map,
            byte_encoder,
            byte_decoder,
            pre_tokenizer,
            bos_id,
            eos_id,
            eot_id,
            pad_id,
            special_ids,
            user_defined_ids,
            special_by_first,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Encode text into token ids. Special token literals are matched first.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_id);
        }
        let mut pos = 0usize;
        let mut seg_start = 0usize;
        while pos < text.len() {
            if let Some((id, consumed)) = self.match_special(text, pos) {
                if seg_start < pos {
                    self.encode_ordinary(&text[seg_start..pos], &mut out);
                }
                out.push(id);
                pos += consumed;
                seg_start = pos;
                continue;
            }
            let ch = text[pos..].chars().next().unwrap();
            pos += ch.len_utf8();
        }
        if seg_start < text.len() {
            self.encode_ordinary(&text[seg_start..], &mut out);
        }
        out
    }

    fn match_special(&self, text: &str, pos: usize) -> Option<(u32, usize)> {
        let rest = &text[pos..];
        let first = rest.chars().next()?;
        let list = self.special_by_first.get(&first)?;
        for (tok, id) in list {
            if rest.starts_with(tok.as_str()) {
                return Some((*id, tok.len()));
            }
        }
        None
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let pieces = match self.pre_tokenizer {
            PreTokenizer::Llama4O200k => pretokenize_o200k(text),
            PreTokenizer::Gpt2 => pretokenize_gpt2(text),
            PreTokenizer::HyV4 => pretokenize_hy_v4(text),
        };
        for piece in pieces {
            let ids = self.encode_piece(piece);
            out.extend_from_slice(&ids);
        }
    }

    fn encode_piece(&self, piece: &str) -> Vec<u32> {
        if let Ok(cache) = self.cache.lock() {
            if let Some(ids) = cache.get(piece) {
                return ids.clone();
            }
        }
        // Map raw bytes to GPT-2 unicode characters.
        let mapped: String = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize])
            .collect();
        let ids = self.bpe(&mapped);
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(piece.to_string(), ids.clone());
        }
        ids
    }

    fn bpe(&self, mapped: &str) -> Vec<u32> {
        let mut symbols: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        while symbols.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self
                    .merges
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if best.map_or(true, |(best_rank, _)| rank < best_rank) {
                        best = Some((rank, i));
                    }
                }
            }
            match best {
                Some((_, idx)) => {
                    let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                    symbols[idx] = merged;
                    symbols.remove(idx + 1);
                }
                None => break,
            }
        }

        let mut ids = Vec::with_capacity(symbols.len());
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                ids.push(id);
            } else {
                // Fallback: split an unknown merged symbol back into single chars.
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        ids.push(id);
                    }
                }
            }
        }
        ids
    }

    fn token_bytes_into(&self, token: u32, out: &mut Vec<u8>) {
        if self.special_ids.contains(&token) {
            return;
        }
        let Some(s) = self.vocab.get(token as usize) else {
            return;
        };
        if self.user_defined_ids.contains(&token) {
            out.extend_from_slice(s.as_bytes());
            return;
        }
        for ch in s.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    /// Decode a token sequence into text (special tokens are skipped).
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &tok in tokens {
            self.token_bytes_into(tok, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token into its text fragment (empty for special tokens).
    pub fn decode_token(&self, token: u32) -> String {
        let bytes = self.decode_token_bytes(token);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Raw byte-level representation of a single token (for incremental UTF-8
    /// streaming across tokens). Returns empty bytes for special tokens.
    pub fn decode_token_bytes(&self, token: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.token_bytes_into(token, &mut bytes);
        bytes
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }
    pub fn eot_id(&self) -> u32 {
        self.eot_id
    }
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Look up a special token's id by its literal vocabulary string.
    pub fn special_token_id(&self, token_str: &str) -> Option<u32> {
        self.token_to_id.get(token_str).copied()
    }

    /// End-of-message token id (`<|eom|>`), defaulting to Muse Glimmer's 200007.
    pub fn eom_id(&self) -> u32 {
        self.special_token_id("<|eom|>").unwrap_or(200007)
    }

    /// Start-of-message token id (`<|start|>`), defaulting to 200022.
    pub fn start_id(&self) -> u32 {
        self.special_token_id("<|start|>").unwrap_or(200022)
    }

    /// Header/message separator token id (`<|message|>`), defaulting to 200023.
    pub fn message_id(&self) -> u32 {
        self.special_token_id("<|message|>").unwrap_or(200023)
    }

    /// Whether the token id is a special/control token.
    pub fn is_special_token(&self, token: u32) -> bool {
        self.special_ids.contains(&token)
    }

    /// Raw vocabulary string for a token id, if present.
    pub fn token_str(&self, token: u32) -> Option<&str> {
        self.vocab.get(token as usize).map(|s| s.as_str())
    }

    fn special_string(&self, id: u32, default: &str) -> String {
        match self.vocab.get(id as usize) {
            Some(s) if !s.is_empty() => s.clone(),
            _ => default.to_string(),
        }
    }

    /// Format a chat conversation using the Muse Glimmer 1.5
    /// special-token template (`<|start|>{role}<|message|>{content}<|eot|>`),
    /// ending with `<|start|>assistant`.
    ///
    /// The returned string begins with the BOS token literal, so callers should
    /// encode it with `add_bos = false`.
    pub fn format_chat_prompt(&self, messages: &[(String, String)]) -> String {
        let bos = self.special_string(self.bos_id, "<|begin_of_text|>");
        let eot = self.special_string(self.eot_id, "<|eot|>");
        let mut out = String::new();
        out.push_str(&bos);
        for (role, content) in messages {
            out.push_str("<|start|>");
            out.push_str(role);
            out.push_str("<|message|>");
            out.push_str(content);
            out.push_str(&eot);
        }
        out.push_str("<|start|>assistant");
        out
    }
}

fn is_angle_special(tok: &str) -> bool {
    tok.len() >= 4
        && ((tok.starts_with("<|") && tok.ends_with("|>"))
            || (tok.starts_with("<｜") && tok.ends_with("｜>")))
}

fn string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    let arr = gguf
        .get_meta(key)
        .and_then(MetadataValue::as_array)
        .ok_or_else(|| anyhow::anyhow!("metadata key '{key}' is missing or not an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        match v {
            MetadataValue::String(s) => out.push(s.clone()),
            _ => anyhow::bail!("metadata key '{key}' contains a non-string element"),
        }
    }
    Ok(out)
}

fn meta_u32(gguf: &GgufFile, keys: &[&str]) -> Option<u32> {
    keys.iter()
        .filter_map(|k| gguf.get_meta(k))
        .find_map(MetadataValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

/// GPT-2 reversible byte-to-unicode table.
fn build_byte_encoder() -> [char; 256] {
    let mut printable: Vec<u8> = Vec::with_capacity(256);
    printable.extend(b'!'..=b'~');
    printable.extend(0xA1..=0xAC);
    printable.extend(0xAE..=0xFF);

    let mut table = ['\0'; 256];
    let mut next_char = 256u32;
    for b in 0..=255u8 {
        let ch = if printable.contains(&b) {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_char).unwrap();
            next_char += 1;
            c
        };
        table[b as usize] = ch;
    }
    table
}

fn take_while_from(text: &str, start: usize, pred: impl Fn(char) -> bool) -> usize {
    let mut n = 0;
    for ch in text[start..].chars() {
        if pred(ch) {
            n += ch.len_utf8();
        } else {
            break;
        }
    }
    n
}

fn match_contraction_ci(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    if b.len() >= 3 {
        let a1 = b[1].to_ascii_lowercase();
        let a2 = b[2].to_ascii_lowercase();
        if (a1 == b'r' && a2 == b'e')
            || (a1 == b'v' && a2 == b'e')
            || (a1 == b'l' && a2 == b'l')
        {
            return Some(3);
        }
    }
    match b[1].to_ascii_lowercase() {
        b's' | b't' | b'm' | b'd' => Some(2),
        _ => None,
    }
}

/// Unicode combining marks (`\p{M}`) for common scripts (Latin, Japanese
/// combining dakuten/handakuten, variation selectors, etc.).
fn is_unicode_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x302A..=0x302F
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xE0100..=0xE01EF
    )
}

#[inline]
fn is_o200k_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_unicode_mark(c)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` — letters and marks excluding lowercase (`Ll`).
#[inline]
fn is_o200k_upper(c: char) -> bool {
    is_o200k_letter_or_mark(c) && !c.is_lowercase()
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` — letters and marks excluding uppercase (`Lu`).
#[inline]
fn is_o200k_lower(c: char) -> bool {
    is_o200k_letter_or_mark(c) && !c.is_uppercase()
}

/// `[^\r\n\p{L}\p{N}]`
#[inline]
fn is_o200k_prefix(c: char) -> bool {
    c != '\r' && c != '\n' && !c.is_alphabetic() && !c.is_numeric()
}

/// `[^\s\p{L}\p{N}]`
#[inline]
fn is_o200k_punct(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

/// Exact OpenAI `o200k_base` / Meta Llama-4 (`tokenizer.ggml.pre = "llama4"`)
/// pre-tokenizer regex:
/// 1. `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
/// 2. `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
/// 3. `\p{N}{1,3}`
/// 4. ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
/// 5. `\s*[\r\n]+`
/// 6. `\s+(?!\S)`
/// 7. `\s+`
fn pretokenize_o200k(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    let len = text.len();

    while pos < len {
        let rest = &text[pos..];
        let first_ch = rest.chars().next().unwrap();

        // Optional single prefix char `[^\r\n\p{L}\p{N}]?` for branches 1 & 2.
        let word_start = if is_o200k_prefix(first_ch) {
            pos + first_ch.len_utf8()
        } else {
            pos
        };

        // Branch 1: `[^\r\n\p{L}\p{N}]? U* L+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?`
        if word_start < len {
            let u_len = take_while_from(text, word_start, is_o200k_upper);
            let u_end = word_start + u_len;
            let l_after_u = take_while_from(text, u_end, is_o200k_lower);
            let b1_end = if l_after_u > 0 {
                Some(u_end + l_after_u)
            } else if u_len > 0 {
                // Backtrack greedy `U*` to the rightmost char in `word_start..u_end`
                // that satisfies `L` (e.g. caseless CJK `Lo` characters).
                let mut cur = u_end;
                let mut found = None;
                for ch in text[word_start..u_end].chars().rev() {
                    if is_o200k_lower(ch) {
                        found = Some(cur);
                        break;
                    }
                    cur -= ch.len_utf8();
                }
                found
            } else {
                None
            };
            if let Some(mut end) = b1_end {
                if let Some(c_len) = match_contraction_ci(&text[end..]) {
                    end += c_len;
                }
                pieces.push(&text[pos..end]);
                pos = end;
                continue;
            }

            // Branch 2: `[^\r\n\p{L}\p{N}]? U+ L* (?i:'s|'t|'re|'ve|'m|'ll|'d)?`
            if u_len > 0 {
                let mut end = u_end + take_while_from(text, u_end, is_o200k_lower);
                if let Some(c_len) = match_contraction_ci(&text[end..]) {
                    end += c_len;
                }
                pieces.push(&text[pos..end]);
                pos = end;
                continue;
            }
        }

        // Branch 3: `\p{N}{1,3}`
        if first_ch.is_numeric() {
            let mut end = pos;
            let mut count = 0usize;
            for ch in rest.chars() {
                if ch.is_numeric() && count < 3 {
                    end += ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            pieces.push(&text[pos..end]);
            pos = end;
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        {
            let p_start = if first_ch == ' ' { pos + 1 } else { pos };
            let p_len = take_while_from(text, p_start, is_o200k_punct);
            if p_len > 0 {
                let mut end = p_start + p_len;
                end += take_while_from(text, end, |c| c == '\r' || c == '\n' || c == '/');
                pieces.push(&text[pos..end]);
                pos = end;
                continue;
            }
        }

        // Branches 5, 6, 7: whitespace runs (`\s*[\r\n]+`, `\s+(?!\S)`, `\s+`).
        let ws_len = take_while_from(text, pos, char::is_whitespace);
        if ws_len > 0 {
            let ws_end = pos + ws_len;
            // Branch 5: `\s*[\r\n]+` — match up through the last `\r` or `\n` in this ws run.
            if let Some(rel_nl) = text[pos..ws_end].rfind(|c| c == '\r' || c == '\n') {
                let nl_ch = text[pos + rel_nl..ws_end].chars().next().unwrap();
                let end = pos + rel_nl + nl_ch.len_utf8();
                pieces.push(&text[pos..end]);
                pos = end;
                continue;
            }
            // Branch 6: `\s+(?!\S)`
            if ws_end == len {
                pieces.push(&text[pos..ws_end]);
                pos = ws_end;
                continue;
            }
            let last_ch = text[pos..ws_end].chars().last().unwrap();
            let split = ws_end - last_ch.len_utf8();
            if split > pos {
                pieces.push(&text[pos..split]);
                pos = split;
                continue;
            }
            // Branch 7: `\s+` (single whitespace char before non-whitespace)
            pieces.push(&text[pos..ws_end]);
            pos = ws_end;
            continue;
        }

        // Fallback: consume one char to guarantee progress.
        let end = pos + first_ch.len_utf8();
        pieces.push(&text[pos..end]);
        pos = end;
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    for c in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        if s.starts_with(c) {
            return Some(c.len());
        }
    }
    None
}

/// Approximation of the legacy GPT-2 pre-tokenizer regex:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    let len = text.len();
    while pos < len {
        let rest = &text[pos..];

        if let Some(n) = match_contraction(rest) {
            pieces.push(&text[pos..pos + n]);
            pos += n;
            continue;
        }

        let has_opt_space = rest.starts_with(' ');
        let after_space = if has_opt_space { &rest[1..] } else { rest };
        if let Some(ch) = after_space.chars().next() {
            let start = if has_opt_space { pos + 1 } else { pos };
            if ch.is_alphabetic() {
                let n = take_while_from(text, start, |c| c.is_alphabetic());
                pieces.push(&text[pos..start + n]);
                pos = start + n;
                continue;
            }
            if ch.is_numeric() {
                let n = take_while_from(text, start, |c| c.is_numeric());
                pieces.push(&text[pos..start + n]);
                pos = start + n;
                continue;
            }
            if !ch.is_whitespace() {
                let n = take_while_from(text, start, |c| {
                    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
                });
                pieces.push(&text[pos..start + n]);
                pos = start + n;
                continue;
            }
        }

        // Whitespace run: `\s+(?!\S)` followed by `\s+`.
        let run_len = take_while_from(text, pos, char::is_whitespace);
        if run_len == 0 {
            // Should not happen, but consume one char to guarantee progress.
            let ch = rest.chars().next().unwrap();
            pieces.push(&text[pos..pos + ch.len_utf8()]);
            pos += ch.len_utf8();
            continue;
        }
        let run_end = pos + run_len;
        if run_end == len {
            pieces.push(&text[pos..run_end]);
            pos = run_end;
        } else if run_len > 1 {
            // Leave the final whitespace char to attach to the next token.
            let last_ch = text[pos..run_end].chars().last().unwrap();
            let split = run_end - last_ch.len_utf8();
            pieces.push(&text[pos..split]);
            pos = split;
        } else {
            pieces.push(&text[pos..run_end]);
            pos = run_end;
        }
    }
    pieces
}

/// Hy4.1-flash / DeepSeek-3 pre-tokenizer (`tokenizer.ggml.pre = "hy_v4"`,
/// `"hunyuan-dense"`, `"joyai-llm"`).
///
/// Exact mirror of llama.cpp's 3-stage `llama_vocab_regex_split` pipeline:
/// 1. `\p{N}{1,3}` (`num3`, digit runs grouped in chunks of 3 from the left,
///    other text kept as gap pieces)
/// 2. `[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+` (`cjk_run`,
///    runs of CJK ideographs / Hiragana / Katakana)
/// 3. `deepseek3`:
///    - `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+`
///    - `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`
///    - ` ?[\p{P}\p{S}]+[\r\n]*`
///    - `\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_hy_v4(text: &str) -> Vec<&str> {
    let mut stage1 = Vec::new();
    split_num3(text, &mut stage1);
    let mut stage2 = Vec::new();
    for piece in stage1 {
        split_cjk_run(piece, &mut stage2);
    }
    let mut stage3 = Vec::new();
    for piece in stage2 {
        split_deepseek3(piece, &mut stage3);
    }
    stage3
}

/// Stage 1: split digit runs into 1-3 digit chunks from the left, keeping all
/// other text (gaps) as separate pieces.
fn split_num3<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let len = text.len();
    let mut pos = 0usize;
    let mut gap_start = 0usize;
    while pos < len {
        let ch = text[pos..].chars().next().unwrap();
        if ch.is_numeric() {
            if gap_start < pos {
                out.push(&text[gap_start..pos]);
            }
            let mut run_end = pos;
            for c in text[pos..].chars() {
                if c.is_numeric() {
                    run_end += c.len_utf8();
                } else {
                    break;
                }
            }
            let mut chunk_start = pos;
            while chunk_start < run_end {
                let mut chunk_end = chunk_start;
                for _ in 0..3 {
                    let Some(c) = text[chunk_end..run_end].chars().next() else {
                        break;
                    };
                    chunk_end += c.len_utf8();
                }
                out.push(&text[chunk_start..chunk_end]);
                chunk_start = chunk_end;
            }
            pos = run_end;
            gap_start = run_end;
        } else {
            pos += ch.len_utf8();
        }
    }
    if gap_start < len {
        out.push(&text[gap_start..len]);
    }
}

/// Hiragana / Katakana / CJK unified ideographs range used by `cjk_run`
/// (`一-龥぀-ゟ゠-ヿ` in llama-vocab.cpp).
#[inline]
fn is_hy_cjk(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FA5).contains(&u)
        || (0x3040..=0x309F).contains(&u)
        || (0x30A0..=0x30FF).contains(&u)
}

/// Stage 2: split runs of CJK/Kana characters into whole pieces.
fn split_cjk_run<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let len = text.len();
    let mut pos = 0usize;
    let mut gap_start = 0usize;
    while pos < len {
        let ch = text[pos..].chars().next().unwrap();
        if is_hy_cjk(ch) {
            if gap_start < pos {
                out.push(&text[gap_start..pos]);
            }
            let mut run_end = pos;
            for c in text[pos..].chars() {
                if is_hy_cjk(c) {
                    run_end += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[pos..run_end]);
            pos = run_end;
            gap_start = run_end;
        } else {
            pos += ch.len_utf8();
        }
    }
    if gap_start < len {
        out.push(&text[gap_start..len]);
    }
}

#[inline]
fn is_hy_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

#[inline]
fn is_hy_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_hy_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_unicode_mark(c)
}

/// Approximation of `\p{P}\p{S}` (Unicode punctuation or symbol).
#[inline]
fn is_hy_punct_or_symbol(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_punctuation()
    } else {
        !c.is_alphanumeric()
            && !c.is_whitespace()
            && !is_unicode_mark(c)
            && !c.is_control()
    }
}

/// Try to match the leftmost alternative of `deepseek3` at byte offset `pos`.
fn match_deepseek3_at(text: &str, pos: usize) -> Option<usize> {
    let rest = &text[pos..];
    let first = rest.chars().next()?;
    let first_len = first.len_utf8();

    // 1. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    if first.is_ascii_punctuation() {
        let after = pos + 1;
        let n = take_while_from(text, after, |c| c.is_ascii_alphabetic());
        if n > 0 {
            return Some(after + n);
        }
    }

    // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    // Greedy optional prefix first, then backtrack to no-prefix.
    if !is_hy_crlf(first) && !is_hy_letter(first) && !is_hy_punct_or_symbol(first) {
        let after = pos + first_len;
        let n = take_while_from(text, after, is_hy_letter_or_mark);
        if n > 0 {
            return Some(after + n);
        }
    }
    if is_hy_letter_or_mark(first) {
        let n = take_while_from(text, pos, is_hy_letter_or_mark);
        if n > 0 {
            return Some(pos + n);
        }
    }

    // 3. ?[\p{P}\p{S}]+[\r\n]*
    if first == ' ' {
        let after = pos + 1;
        let n = take_while_from(text, after, is_hy_punct_or_symbol);
        if n > 0 {
            let end = after + n;
            let nl = take_while_from(text, end, is_hy_crlf);
            return Some(end + nl);
        }
    }
    if is_hy_punct_or_symbol(first) {
        let n = take_while_from(text, pos, is_hy_punct_or_symbol);
        let end = pos + n;
        let nl = take_while_from(text, end, is_hy_crlf);
        return Some(end + nl);
    }

    // 4. \s*[\r\n]+ | \s+(?!\S) | \s+
    if first.is_whitespace() {
        let n = take_while_from(text, pos, char::is_whitespace);
        let ws_end = pos + n;
        // \s*[\r\n]+ : up through the last CR/LF in this whitespace run.
        if let Some(rel_nl) = text[pos..ws_end].rfind(is_hy_crlf) {
            let nl_ch = text[pos + rel_nl..ws_end].chars().next().unwrap();
            return Some(pos + rel_nl + nl_ch.len_utf8());
        }
        // \s+(?!\S)
        if ws_end == text.len() {
            return Some(ws_end);
        }
        let last_ch = text[pos..ws_end].chars().last().unwrap();
        let split = ws_end - last_ch.len_utf8();
        if split > pos {
            return Some(split);
        }
        // \s+
        return Some(ws_end);
    }

    None
}

/// Stage 3: split each piece according to the `deepseek3` alternation.
fn split_deepseek3<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let len = text.len();
    let mut pos = 0usize;
    let mut gap_start = 0usize;
    while pos < len {
        if let Some(end) = match_deepseek3_at(text, pos) {
            if gap_start < pos {
                out.push(&text[gap_start..pos]);
            }
            out.push(&text[pos..end]);
            pos = end;
            gap_start = end;
        } else {
            let ch = text[pos..].chars().next().unwrap();
            pos += ch.len_utf8();
        }
    }
    if gap_start < len {
        out.push(&text[gap_start..len]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_tokens() -> Vec<String> {
        let encoder = build_byte_encoder();
        encoder.iter().map(|c| c.to_string()).collect()
    }

    /// Tiny GPT-2-like tokenizer with all 256 byte tokens, a few merges for
    /// "hello"/"hell", and two special tokens.
    fn test_tokenizer() -> (BpeTokenizer, HashMap<String, u32>) {
        let mut tokens = byte_tokens();
        let mut ids = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            ids.insert(t.clone(), i as u32);
        }
        let merges = vec![
            "h e".to_string(),
            "l l".to_string(),
            "he ll".to_string(),
            "hell o".to_string(),
        ];
        for extra in ["he", "ll", "hell", "hello"] {
            ids.insert(extra.to_string(), tokens.len() as u32);
            tokens.push(extra.to_string());
        }
        let bos = tokens.len() as u32;
        tokens.push("<|begin_of_text|>".to_string());
        ids.insert("<|begin_of_text|>".to_string(), bos);
        let eos = tokens.len() as u32;
        tokens.push("<|end_of_text|>".to_string());
        ids.insert("<|end_of_text|>".to_string(), eos);

        let tok = BpeTokenizer::from_vocab_for_test(tokens, merges, bos, eos);
        (tok, ids)
    }

    #[test]
    fn gpt2_byte_encoder_is_bijective() {
        let enc = build_byte_encoder();
        let unique: HashSet<char> = enc.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(enc[b'a' as usize], 'a');
        assert_eq!(enc[b' ' as usize], '\u{0120}');
        assert_eq!(enc[0], '\u{0100}');
    }

    #[test]
    fn roundtrip_ascii_and_merges() {
        let (tok, ids) = test_tokenizer();
        assert_eq!(tok.encode("hello", false), vec![ids["hello"]]);
        assert_eq!(tok.encode("hell", false), vec![ids["hell"]]);
        assert_eq!(tok.decode(&[ids["hello"]]), "hello");

        let text = "hello there, world! 123";
        let encoded = tok.encode(text, false);
        assert_eq!(tok.decode(&encoded), text);

        // A space attaches to the following word piece.
        let encoded = tok.encode("hello world", false);
        assert_eq!(encoded[0], ids["hello"]);
        assert_eq!(tok.decode(&encoded), "hello world");

        // Contractions split at the apostrophe.
        let encoded = tok.encode("it's fine", false);
        assert_eq!(tok.decode(&encoded), "it's fine");
    }

    #[test]
    fn roundtrip_utf8_japanese() {
        let (tok, _ids) = test_tokenizer();
        let text = "こんにちは世界！Muse Glimmer 1.5 は日本語を話します。";
        let encoded = tok.encode(text, false);
        assert!(!encoded.is_empty());
        // Multi-byte characters span several byte-level tokens.
        assert!(encoded.len() > text.chars().count());
        assert_eq!(tok.decode(&encoded), text);

        let mixed = "hello こんにちは hello";
        let encoded = tok.encode(mixed, false);
        assert_eq!(tok.decode(&encoded), mixed);
    }

    #[test]
    fn add_bos_and_special_tokens() {
        let (tok, ids) = test_tokenizer();
        let bos = tok.bos_id();
        let eos = tok.eos_id();
        assert_eq!(bos, ids["<|begin_of_text|>"]);
        assert_eq!(eos, ids["<|end_of_text|>"]);

        let encoded = tok.encode("hi", true);
        assert_eq!(encoded[0], bos);
        assert_eq!(tok.decode(&encoded), "hi");

        let encoded = tok.encode("<|begin_of_text|>hi<|end_of_text|>", false);
        assert_eq!(encoded[0], bos);
        assert_eq!(*encoded.last().unwrap(), eos);
        assert_eq!(tok.decode(&encoded), "hi");
        assert_eq!(tok.decode_token(bos), "");
        assert_eq!(tok.decode_token(eos), "");
        assert!(tok.is_special_token(bos));

        // Special tokens in the middle break ordinary text chunks.
        let encoded = tok.encode("hello<|end_of_text|>hello", false);
        assert_eq!(encoded, vec![ids["hello"], eos, ids["hello"]]);
    }

    #[test]
    fn decode_token_single() {
        let (tok, ids) = test_tokenizer();
        assert_eq!(tok.decode_token(ids["hello"]), "hello");
        let h = ids["h"];
        assert_eq!(tok.decode_token(h), "h");
        let space = ids[&'\u{0120}'.to_string()];
        assert_eq!(tok.decode_token(space), " ");
    }

    #[test]
    fn vocab_size_and_ids() {
        let (tok, ids) = test_tokenizer();
        assert_eq!(tok.vocab_size(), ids.len());
        assert_eq!(tok.bos_id(), ids["<|begin_of_text|>"]);
        assert_eq!(tok.eos_id(), ids["<|end_of_text|>"]);
        assert_eq!(tok.eot_id(), DEFAULT_EOT);
    }

    #[test]
    fn format_chat_prompt_structure() {
        let (tok, _ids) = test_tokenizer();
        let messages = vec![
            ("system".to_string(), "You are helpful.".to_string()),
            ("user".to_string(), "Hi".to_string()),
        ];
        let prompt = tok.format_chat_prompt(&messages);
        assert!(prompt.starts_with("<|begin_of_text|>"));
        assert!(prompt.contains("<|start|>system<|message|>You are helpful."));
        assert!(prompt.contains("<|eot|>"));
        assert!(prompt.contains("<|start|>user<|message|>Hi"));
        assert!(prompt.ends_with("<|start|>assistant"));
    }

    #[test]
    fn pretokenize_pieces() {
        assert_eq!(pretokenize_gpt2("hello world"), vec!["hello", " world"]);
        assert_eq!(pretokenize_gpt2("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pretokenize_gpt2("a   "), vec!["a", "   "]);
        assert_eq!(pretokenize_gpt2("it's"), vec!["it", "'s"]);
        assert_eq!(pretokenize_gpt2("123,456!"), vec!["123", ",", "456", "!"]);
    }

    #[test]
    fn pretokenize_llama4_o200k_atem_and_code() {
        assert_eq!(
            pretokenize_o200k("<atem:function_calls>\n<atem:invoke name=\"bash\">\n"),
            vec![
                "<atem",
                ":function",
                "_calls",
                ">\n",
                "<atem",
                ":invoke",
                " name",
                "=\"",
                "bash",
                "\">\n",
            ]
        );
        assert_eq!(
            pretokenize_o200k("</atem:invoke>\n</atem:function_calls>"),
            vec!["</", "atem", ":invoke", ">\n", "</", "atem", ":function", "_calls", ">"]
        );
        assert_eq!(
            pretokenize_o200k("camelCase HTMLParser it's DON'T 1234567"),
            vec!["camel", "Case", " HTMLParser", " it's", " DON'T", " ", "123", "456", "7"]
        );
        assert_eq!(
            pretokenize_o200k("mcp__exa__web_search_exa"),
            vec!["mcp", "__", "exa", "__", "web", "_search", "_exa"]
        );
        assert_eq!(
            pretokenize_o200k("日本語テスト1234\n\n  hello"),
            vec!["日本語テスト", "123", "4", "\n\n", " ", " hello"]
        );
    }

    #[test]
    fn pretokenize_hy_v4_three_stage_split() {
        // ASCII punctuation + letters.
        assert_eq!(
            pretokenize_hy_v4("@example.com"),
            vec!["@example", ".com"]
        );
        assert_eq!(pretokenize_hy_v4("foo_bar"), vec!["foo", "_bar"]);
        assert_eq!(pretokenize_hy_v4("<tag>"), vec!["<tag", ">"]);
        assert_eq!(
            pretokenize_hy_v4("hello, world!"),
            vec!["hello", ",", " world", "!"]
        );

        // Digit runs are split into groups of up to 3 from the left.
        assert_eq!(pretokenize_hy_v4("1234"), vec!["123", "4"]);
        assert_eq!(
            pretokenize_hy_v4("foo12345bar"),
            vec!["foo", "123", "45", "bar"]
        );
        assert_eq!(pretokenize_hy_v4("a1b"), vec!["a", "1", "b"]);

        // CJK ideographs, Hiragana, Katakana runs, and fullwidth punctuation.
        assert_eq!(
            pretokenize_hy_v4("こんにちは世界！テスト"),
            vec!["こんにちは世界", "！", "テスト"]
        );
        assert_eq!(pretokenize_hy_v4("hello世界"), vec!["hello", "世界"]);
        assert_eq!(
            pretokenize_hy_v4("日本語テスト1234\n\n  hello"),
            vec!["日本語テスト", "123", "4", "\n\n", " ", " hello"]
        );

        // Whitespace/newline rules.
        assert_eq!(
            pretokenize_hy_v4("hello   world"),
            vec!["hello", "  ", " world"]
        );
        assert_eq!(pretokenize_hy_v4("a\n\nb"), vec!["a", "\n\n", "b"]);
        assert_eq!(pretokenize_hy_v4("a \n b"), vec!["a", " \n", " b"]);

        // Multi-byte characters must not be split mid-UTF-8.
        let joined: String = pretokenize_hy_v4("こんにちは😀abc123").concat();
        assert_eq!(joined, "こんにちは😀abc123");
    }

    fn hy_v4_test_tokenizer() -> (BpeTokenizer, u32) {
        let mut tokens = byte_tokens();
        let special = "<｜hy_start:opensource｜>".to_string();
        let special_id = tokens.len() as u32;
        tokens.push(special);
        let bos = tokens.len() as u32;
        tokens.push("<|begin_of_text|>".to_string());
        let eos = tokens.len() as u32;
        tokens.push("<|end_of_text|>".to_string());
        let tok = BpeTokenizer::from_vocab_for_test_with_pre(
            tokens,
            Vec::new(),
            bos,
            eos,
            "hy_v4",
        );
        (tok, special_id)
    }

    #[test]
    fn hy_v4_roundtrip_and_special_token_and_no_bos() {
        let (tok, special_id) = hy_v4_test_tokenizer();

        // add_bos_token = false: encode(text, false) must not prepend BOS.
        let pieces = pretokenize_hy_v4("hello世界1234");
        assert_eq!(pieces, vec!["hello", "世界", "123", "4"]);
        let encoded = tok.encode("hello世界1234", false);
        assert!(!encoded.is_empty());
        assert_ne!(encoded[0], tok.bos_id());
        assert_eq!(tok.decode(&encoded), "hello世界1234");

        let with_bos = tok.encode("hello世界1234", true);
        assert_eq!(with_bos[0], tok.bos_id());
        assert_eq!(tok.decode(&with_bos), "hello世界1234");

        for text in [
            "hello, world! 1234567",
            "foo_bar@example.com",
            "こんにちは世界！テスト 123",
            "line1\nline2\n\n  indented",
            "emoji 😀 test",
        ] {
            let enc = tok.encode(text, false);
            assert_eq!(tok.decode(&enc), text, "roundtrip failed for {text:?}");
        }

        // Hy4.1 special token literal is matched as one id and skipped on decode.
        let text = "<｜hy_start:opensource｜>hello";
        let encoded = tok.encode(text, false);
        assert_eq!(encoded[0], special_id);
        assert_eq!(tok.decode(&encoded), "hello");
        assert!(tok.is_special_token(special_id));
    }

    #[test]
    fn user_defined_type4_tokens_encode_atomically_and_decode_verbatim() {
        let mut tokens = byte_tokens();
        let mut types = vec![1u32; tokens.len()];
        let think_id = tokens.len() as u32;
        tokens.push("<think:opensource>".to_string());
        types.push(4);
        let tc_begin_id = tokens.len() as u32;
        tokens.push("<tool_call:opensource>".to_string());
        types.push(4);
        let argk_id = tokens.len() as u32;
        tokens.push("<arg_key:opensource>".to_string());
        types.push(4);
        let argv_id = tokens.len() as u32;
        tokens.push("<arg_value:opensource>".to_string());
        types.push(4);
        let bos = tokens.len() as u32;
        tokens.push("<｜hy_start:opensource｜>".to_string());
        types.push(3);
        let eos = tokens.len() as u32;
        tokens.push("<｜hy_end:opensource｜>".to_string());
        types.push(3);

        let tok = BpeTokenizer::build(
            tokens,
            Vec::new(),
            bos,
            eos,
            eos,
            eos,
            Some(types),
            PreTokenizer::HyV4,
        );

        let s = "<｜hy_start:opensource｜><think:opensource>hi<tool_call:opensource>fn<arg_key:opensource>k<arg_value:opensource>v";
        let ids = tok.encode(s, false);
        assert_eq!(ids[0], bos);
        assert_eq!(ids[1], think_id);
        assert!(ids.contains(&tc_begin_id));
        assert!(ids.contains(&argk_id));
        assert!(ids.contains(&argv_id));
        assert!(!tok.is_special_token(think_id));
        assert!(!tok.is_special_token(tc_begin_id));
        assert_eq!(tok.decode_token(think_id), "<think:opensource>");
        assert_eq!(tok.decode_token(tc_begin_id), "<tool_call:opensource>");
        assert_eq!(
            tok.decode(&ids),
            "<think:opensource>hi<tool_call:opensource>fn<arg_key:opensource>k<arg_value:opensource>v"
        );
    }
}

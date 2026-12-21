//! Zero-copy GGUF v2/v3 loader backed by `memmap2`.
//!
//! Parses the GGUF header, metadata key/value store, tensor directory, and
//! exposes zero-copy slices into the memory-mapped file for tensor data.
//! Also maps `muse-glimmer.*` / `tokenizer.ggml.*` metadata onto [`ModelConfig`].

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;

use crate::types::{GgmlType, KvDtype, ModelConfig};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

// GGUF metadata value type ids.
const VT_UINT8: u32 = 0;
const VT_INT8: u32 = 1;
const VT_UINT16: u32 = 2;
const VT_INT16: u32 = 3;
const VT_UINT32: u32 = 4;
const VT_INT32: u32 = 5;
const VT_FLOAT32: u32 = 6;
const VT_BOOL: u32 = 7;
const VT_STRING: u32 = 8;
const VT_ARRAY: u32 = 9;
const VT_UINT64: u32 = 10;
const VT_INT64: u32 = 11;
const VT_FLOAT64: u32 = 12;

/// A decoded GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    /// Interpret the value as an unsigned integer when possible.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetadataValue::U8(v) => Some(*v as u64),
            MetadataValue::U16(v) => Some(*v as u64),
            MetadataValue::U32(v) => Some(*v as u64),
            MetadataValue::U64(v) => Some(*v),
            MetadataValue::I8(v) if *v >= 0 => Some(*v as u64),
            MetadataValue::I16(v) if *v >= 0 => Some(*v as u64),
            MetadataValue::I32(v) if *v >= 0 => Some(*v as u64),
            MetadataValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// Interpret the value as a signed integer when possible.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            MetadataValue::I8(v) => Some(*v as i64),
            MetadataValue::I16(v) => Some(*v as i64),
            MetadataValue::I32(v) => Some(*v as i64),
            MetadataValue::I64(v) => Some(*v),
            MetadataValue::U8(v) => Some(*v as i64),
            MetadataValue::U16(v) => Some(*v as i64),
            MetadataValue::U32(v) => Some(*v as i64),
            MetadataValue::U64(v) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Interpret the value as a 64-bit float when possible.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetadataValue::F32(v) => Some(*v as f64),
            MetadataValue::F64(v) => Some(*v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    /// Interpret the value as a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetadataValue::Bool(v) => Some(*v),
            _ => self.as_u64().map(|v| v != 0),
        }
    }

    /// Borrow the value as a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Borrow the value as an array slice.
    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            MetadataValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

/// Directory entry for a single tensor in the GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF dimensions, `ne0` first (innermost dimension).
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Offset of tensor data relative to the aligned data section start.
    pub offset: u64,
    /// Total byte size of the tensor data.
    pub byte_size: usize,
}

impl TensorInfo {
    /// Total number of elements.
    pub fn numel(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| {
            acc.saturating_mul(usize::try_from(d).unwrap_or(usize::MAX))
        })
    }
}

/// Memory-mapped GGUF file with parsed header, metadata and tensor index.
pub struct GgufFile {
    mmap: Mmap,
    version: u32,
    alignment: usize,
    data_offset: usize,
    metadata: HashMap<String, MetadataValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Open and parse a GGUF v2/v3 file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
        // SAFETY: memory mapping a read-only file handle. The mapping stays valid
        // for the lifetime of `GgufFile`; external truncation is UB, as with any mmap.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap GGUF file {}", path.display()))?;
        Self::from_mmap(mmap).with_context(|| format!("failed to parse GGUF file {}", path.display()))
    }

    fn from_mmap(mmap: Mmap) -> Result<Self> {
        let len = mmap.len();
        if len < 4 + 4 + 8 + 8 {
            bail!("file too small for GGUF header ({len} bytes)");
        }
        let mut cur = Cursor::new(&mmap);

        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            bail!("invalid GGUF magic (expected 'GGUF')");
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            bail!("unsupported GGUF version {version} (expected 2 or 3)");
        }
        let tensor_count = cur.read_u64()?;
        let kv_count = cur.read_u64()?;
        let tensor_count_usize = usize::try_from(tensor_count)
            .context("tensor_count does not fit in usize")?;
        let kv_count_usize = usize::try_from(kv_count)
            .context("metadata_kv_count does not fit in usize")?;
        // Sanity cap: every KV needs at least ~9 bytes, every tensor info ~24.
        if kv_count_usize > len {
            bail!("metadata_kv_count ({kv_count}) exceeds file size ({len})");
        }
        if tensor_count_usize > len {
            bail!("tensor_count ({tensor_count}) exceeds file size ({len})");
        }

        let mut metadata = HashMap::with_capacity(kv_count_usize);
        for _ in 0..kv_count_usize {
            let key = cur.read_string()?;
            let value = cur.read_metadata_value(0)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count_usize.min(1 << 20));
        let mut tensor_index = HashMap::with_capacity(tensor_count_usize.min(1 << 20));
        for i in 0..tensor_count_usize {
            let name = cur.read_string().with_context(|| format!("tensor info {i}"))?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims > 8 {
                bail!("tensor '{name}' has unreasonable n_dims={n_dims}");
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let raw_type = cur.read_u32()?;
            let dtype = GgmlType::from_u32(raw_type)
                .ok_or_else(|| anyhow!("tensor '{name}' has unsupported ggml type {raw_type}"))?;
            let offset = cur.read_u64()?;

            let numel = dims.iter().try_fold(1usize, |acc, &d| {
                let d = usize::try_from(d)
                    .map_err(|_| anyhow!("tensor '{name}' dimension {d} does not fit in usize"))?;
                acc.checked_mul(d)
                    .ok_or_else(|| anyhow!("tensor '{name}' element count overflow"))
            })?;
            let block_size = dtype.block_size();
            if numel % block_size != 0 {
                bail!(
                    "tensor '{name}' has {numel} elements not divisible by block_size {block_size} for {dtype:?}"
                );
            }
            let n_blocks = numel / block_size;
            let byte_size = n_blocks
                .checked_mul(dtype.block_bytes())
                .ok_or_else(|| anyhow!("tensor '{name}' byte size overflow"))?;

            let info = TensorInfo {
                name: name.clone(),
                dims,
                dtype,
                offset,
                byte_size,
            };
            if tensor_index.insert(name.clone(), tensors.len()).is_some() {
                bail!("duplicate tensor name '{name}'");
            }
            tensors.push(info);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetadataValue::as_u64)
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment > (1 << 30) {
            bail!("general.alignment {alignment} is unreasonably large");
        }

        let cursor_pos = cur.pos();
        let data_offset = align_up(cursor_pos, alignment)
            .ok_or_else(|| anyhow!("data offset overflow"))?;
        if !tensors.is_empty() && data_offset > len {
            bail!("aligned data offset {data_offset} exceeds file size {len}");
        }
        for t in &tensors {
            let start = usize::try_from(t.offset)
                .ok()
                .and_then(|o| data_offset.checked_add(o))
                .ok_or_else(|| anyhow!("tensor '{}' offset overflow", t.name))?;
            let end = start
                .checked_add(t.byte_size)
                .ok_or_else(|| anyhow!("tensor '{}' end offset overflow", t.name))?;
            if end > len {
                bail!(
                    "tensor '{}' data range {start}..{end} exceeds file size {len}",
                    t.name
                );
            }
        }

        Ok(Self {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    /// GGUF format version (2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Alignment used for the tensor data section.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Absolute file offset where the tensor data section begins.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// All metadata key/value pairs.
    pub fn metadata(&self) -> &HashMap<String, MetadataValue> {
        &self.metadata
    }

    /// Look up a single metadata value by key.
    pub fn get_meta(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    /// Look up a tensor directory entry by name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index
            .get(name)
            .and_then(|&idx| self.tensors.get(idx))
    }

    /// Borrow zero-copy bytes for a tensor directly from the mmap.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| anyhow!("tensor '{name}' not found in GGUF"))?;
        let start = usize::try_from(info.offset)
            .ok()
            .and_then(|o| self.data_offset.checked_add(o))
            .ok_or_else(|| anyhow!("tensor '{name}' offset overflow"))?;
        let end = start
            .checked_add(info.byte_size)
            .ok_or_else(|| anyhow!("tensor '{name}' end offset overflow"))?;
        if end > self.mmap.len() {
            bail!(
                "tensor '{name}' data range {start}..{end} exceeds mmap length {}",
                self.mmap.len()
            );
        }
        Ok(&self.mmap[start..end])
    }

    /// Number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Iterate over all tensor names in file order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    /// Iterate over all tensor directory entries in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    fn meta_u64(&self, keys: &[&str]) -> Option<u64> {
        keys.iter()
            .filter_map(|k| self.metadata.get(*k))
            .find_map(MetadataValue::as_u64)
    }

    fn meta_f64(&self, keys: &[&str]) -> Option<f64> {
        keys.iter()
            .filter_map(|k| self.metadata.get(*k))
            .find_map(MetadataValue::as_f64)
    }

    /// Build a [`ModelConfig`] from GGUF metadata (`muse-glimmer.*` and
    /// `tokenizer.ggml.*`), falling back to [`ModelConfig::muse_glimmer_1_5_30b`].
    pub fn model_config(&self, max_ctx: usize, global_kv_dtype: KvDtype) -> Result<ModelConfig> {
        let defaults = ModelConfig::muse_glimmer_1_5_30b(max_ctx, global_kv_dtype);
        let mut cfg = defaults.clone();

        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.block_count",
            "muse-glimmer.n_layer",
            "llama.block_count",
        ]) {
            cfg.n_layer = usize::try_from(v).context("invalid n_layer")?;
            if cfg.n_layer == 0 {
                bail!("n_layer must be positive");
            }
        }
        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.embedding_length",
            "muse-glimmer.n_embd",
            "llama.embedding_length",
        ]) {
            cfg.n_embd = usize::try_from(v).context("invalid n_embd")?;
        }
        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.feed_forward_length",
            "muse-glimmer.n_ff",
            "llama.feed_forward_length",
        ]) {
            cfg.n_ff = usize::try_from(v).context("invalid n_ff")?;
        }
        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.attention.head_count",
            "muse-glimmer.n_head",
            "llama.attention.head_count",
        ]) {
            cfg.n_head = usize::try_from(v).context("invalid n_head")?;
        }
        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.attention.head_count_kv",
            "muse-glimmer.n_head_kv",
            "llama.attention.head_count_kv",
        ]) {
            cfg.n_head_kv = usize::try_from(v).context("invalid n_head_kv")?;
        }
        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.attention.key_length",
            "muse-glimmer.head_dim",
            "llama.attention.key_length",
            "llama.attention.value_length",
        ]) {
            cfg.head_dim = usize::try_from(v).context("invalid head_dim")?;
        } else if cfg.n_embd != defaults.n_embd && cfg.n_head > 0 && cfg.n_embd % cfg.n_head == 0
        {
            cfg.head_dim = cfg.n_embd / cfg.n_head;
        }
        if cfg.n_head == 0 || cfg.head_dim == 0 {
            bail!("invalid attention geometry: n_head={} head_dim={}", cfg.n_head, cfg.head_dim);
        }

        // Vocabulary size: prefer tokenizer token array length, then metadata.
        if let Some(tokens) = self
            .get_meta("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
        {
            cfg.n_vocab = tokens.len();
        } else if let Some(v) = self.meta_u64(&[
            "muse-glimmer.vocab_size",
            "muse-glimmer.n_vocab",
            "llama.vocab_size",
        ]) {
            cfg.n_vocab = usize::try_from(v).context("invalid n_vocab")?;
        }

        if let Some(v) = self.meta_f64(&[
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            "muse-glimmer.rms_norm_eps",
            "llama.attention.layer_norm_rms_epsilon",
        ]) {
            cfg.rms_norm_eps = v as f32;
        }
        if let Some(v) = self.meta_f64(&[
            "muse-glimmer.attention.post_norm_eps",
            "muse-glimmer.attention.post_norm_epsilon",
            "muse-glimmer.post_norm_eps",
        ]) {
            cfg.post_norm_eps = v as f32;
        }
        if let Some(v) = self.meta_f64(&[
            "muse-glimmer.rope.freq_base",
            "muse-glimmer.rope_theta",
            "llama.rope.freq_base",
        ]) {
            cfg.rope_theta = v as f32;
        }
        if let Some(v) = self.meta_u64(&[
            "muse-glimmer.attention.sliding_window",
            "muse-glimmer.sliding_window",
            "llama.attention.sliding_window",
        ]) {
            cfg.swa_window = usize::try_from(v).context("invalid sliding_window")?;
        }
        if let Some(v) = self.meta_f64(&[
            "muse-glimmer.logit_scale",
            "muse-glimmer.attention.logit_scale",
            "muse-glimmer.output.logit_scale",
        ]) {
            cfg.logit_scale = v as f32;
        }
        if let Some(v) = self.meta_f64(&[
            "muse-glimmer.final_logit_softcapping",
            "muse-glimmer.logit_softcapping",
            "muse-glimmer.output.logit_softcapping",
        ]) {
            cfg.final_logit_softcapping = v as f32;
        }

        // SWA pattern: explicit array if provided, else repeating 3:1 (SWA, SWA, SWA, Global).
        let n_layer = cfg.n_layer;
        cfg.swa_pattern = (0..n_layer).map(|i| i % 4 != 3).collect();
        if let Some(arr) = self
            .get_meta("muse-glimmer.attention.swa_pattern")
            .or_else(|| self.get_meta("muse-glimmer.swa_pattern"))
            .and_then(MetadataValue::as_array)
        {
            for (i, layer) in cfg.swa_pattern.iter_mut().enumerate() {
                if let Some(v) = arr.get(i) {
                    if let Some(b) = v.as_bool() {
                        *layer = b;
                    }
                }
            }
            // Any trailing pattern entries beyond n_layer are ignored.
        }

        // Special token ids (tokenizer.ggml.* and muse-glimmer.* aliases).
        if let Some(v) = self.meta_u64(&[
            "tokenizer.ggml.bos_token_id",
            "muse-glimmer.bos_token_id",
        ]) {
            cfg.bos_token_id = u32::try_from(v).context("invalid bos_token_id")?;
        }
        if let Some(v) = self.meta_u64(&[
            "tokenizer.ggml.eos_token_id",
            "muse-glimmer.eos_token_id",
        ]) {
            cfg.eos_token_id = u32::try_from(v).context("invalid eos_token_id")?;
        }
        if let Some(v) = self.meta_u64(&[
            "tokenizer.ggml.eot_token_id",
            "muse-glimmer.eot_token_id",
        ]) {
            cfg.eot_token_id = u32::try_from(v).context("invalid eot_token_id")?;
        }
        if let Some(v) = self.meta_u64(&[
            "tokenizer.ggml.pad_token_id",
            "muse-glimmer.pad_token_id",
        ]) {
            cfg.pad_token_id = u32::try_from(v).context("invalid pad_token_id")?;
        }

        cfg.max_ctx = max_ctx;
        cfg.global_kv_dtype = global_kv_dtype;
        Ok(cfg)
    }
}

fn align_up(pos: usize, alignment: usize) -> Option<usize> {
    let rem = pos % alignment;
    if rem == 0 {
        Some(pos)
    } else {
        pos.checked_add(alignment - rem)
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("cursor overflow reading {n} bytes"))?;
        if end > self.data.len() {
            bail!(
                "unexpected EOF at offset {} (wanted {n} bytes, {} remaining)",
                self.pos,
                self.remaining()
            );
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let bytes = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_array::<1>()?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        let len = usize::try_from(len).context("string length does not fit in usize")?;
        if len > self.remaining() {
            bail!(
                "string length {len} exceeds remaining file bytes {}",
                self.remaining()
            );
        }
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).context("invalid UTF-8 string in GGUF")
    }

    fn read_metadata_value(&mut self, depth: usize) -> Result<MetadataValue> {
        if depth > 8 {
            bail!("metadata array nesting too deep");
        }
        let vtype = self.read_u32()?;
        match vtype {
            VT_UINT8 => Ok(MetadataValue::U8(self.read_u8()?)),
            VT_INT8 => Ok(MetadataValue::I8(self.read_i8()?)),
            VT_UINT16 => Ok(MetadataValue::U16(self.read_u16()?)),
            VT_INT16 => Ok(MetadataValue::I16(self.read_i16()?)),
            VT_UINT32 => Ok(MetadataValue::U32(self.read_u32()?)),
            VT_INT32 => Ok(MetadataValue::I32(self.read_i32()?)),
            VT_FLOAT32 => Ok(MetadataValue::F32(self.read_f32()?)),
            VT_BOOL => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            VT_STRING => Ok(MetadataValue::String(self.read_string()?)),
            VT_ARRAY => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()?;
                let len_usize = usize::try_from(len).context("array length overflow")?;
                // Each element consumes at least 1 byte (even empty strings need 8 bytes),
                // so reject lengths that cannot possibly fit in the remaining data.
                if len_usize > self.remaining() {
                    bail!(
                        "metadata array length {len} exceeds remaining file bytes {}",
                        self.remaining()
                    );
                }
                let mut out = Vec::with_capacity(len_usize.min(4096));
                for _ in 0..len_usize {
                    out.push(self.read_typed_value(elem_type, depth + 1)?);
                }
                Ok(MetadataValue::Array(out))
            }
            VT_UINT64 => Ok(MetadataValue::U64(self.read_u64()?)),
            VT_INT64 => Ok(MetadataValue::I64(self.read_i64()?)),
            VT_FLOAT64 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => bail!("unknown metadata value type {other}"),
        }
    }

    fn read_typed_value(&mut self, vtype: u32, depth: usize) -> Result<MetadataValue> {
        if depth > 8 {
            bail!("metadata array nesting too deep");
        }
        match vtype {
            VT_UINT8 => Ok(MetadataValue::U8(self.read_u8()?)),
            VT_INT8 => Ok(MetadataValue::I8(self.read_i8()?)),
            VT_UINT16 => Ok(MetadataValue::U16(self.read_u16()?)),
            VT_INT16 => Ok(MetadataValue::I16(self.read_i16()?)),
            VT_UINT32 => Ok(MetadataValue::U32(self.read_u32()?)),
            VT_INT32 => Ok(MetadataValue::I32(self.read_i32()?)),
            VT_FLOAT32 => Ok(MetadataValue::F32(self.read_f32()?)),
            VT_BOOL => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            VT_STRING => Ok(MetadataValue::String(self.read_string()?)),
            VT_ARRAY => bail!("nested metadata arrays are not supported"),
            VT_UINT64 => Ok(MetadataValue::U64(self.read_u64()?)),
            VT_INT64 => Ok(MetadataValue::I64(self.read_i64()?)),
            VT_FLOAT64 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => bail!("unknown array element type {other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct GgufBuilder {
        kvs: Vec<(String, MetadataValue)>,
        tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
        alignment: usize,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
                alignment: 32,
            }
        }

        fn kv(mut self, key: &str, value: MetadataValue) -> Self {
            self.kvs.push((key.to_string(), value));
            self
        }

        fn tensor(mut self, name: &str, dims: &[u64], dtype: GgmlType, data: Vec<u8>) -> Self {
            self.tensors.push((name.to_string(), dims.to_vec(), dtype, data));
            self
        }

        fn alignment(mut self, a: usize) -> Self {
            self.alignment = a;
            self
        }

        fn build(&self) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            write_u32(&mut buf, 3);
            write_u64(&mut buf, self.tensors.len() as u64);
            let has_alignment = self.kvs.iter().any(|(k, _)| k == "general.alignment");
            write_u64(
                &mut buf,
                (self.kvs.len() + if has_alignment { 0 } else { 1 }) as u64,
            );
            for (k, v) in &self.kvs {
                write_string(&mut buf, k);
                write_metadata_value(&mut buf, v);
            }
            if !has_alignment {
                write_string(&mut buf, "general.alignment");
                write_u32(&mut buf, VT_UINT32);
                write_u32(&mut buf, self.alignment as u32);
            }

            // Tensor infos with aligned offsets.
            let mut offset = 0usize;
            let mut entries = Vec::new();
            for (name, dims, dtype, data) in &self.tensors {
                write_string(&mut buf, name);
                write_u32(&mut buf, dims.len() as u32);
                for &d in dims {
                    write_u64(&mut buf, d);
                }
                write_u32(&mut buf, *dtype as u32);
                write_u64(&mut buf, offset as u64);
                entries.push(data.clone());
                let align = self.alignment;
                offset = (offset + data.len() + align - 1) / align * align;
            }
            // Data section padding.
            let rem = buf.len() % self.alignment;
            if rem != 0 {
                buf.resize(buf.len() + (self.alignment - rem), 0);
            }
            // Tensor data with per-tensor alignment padding.
            for data in entries {
                buf.extend_from_slice(&data);
                let rem = data.len() % self.alignment;
                if rem != 0 {
                    let pad = self.alignment - rem;
                    buf.resize(buf.len() + pad, 0xAA);
                }
            }
            buf
        }
    }

    fn write_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_string(buf: &mut Vec<u8>, s: &str) {
        write_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn write_metadata_value(buf: &mut Vec<u8>, v: &MetadataValue) {
        match v {
            MetadataValue::U8(x) => {
                write_u32(buf, VT_UINT8);
                buf.push(*x);
            }
            MetadataValue::I8(x) => {
                write_u32(buf, VT_INT8);
                buf.push(*x as u8);
            }
            MetadataValue::U16(x) => {
                write_u32(buf, VT_UINT16);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::I16(x) => {
                write_u32(buf, VT_INT16);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::U32(x) => {
                write_u32(buf, VT_UINT32);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::I32(x) => {
                write_u32(buf, VT_INT32);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::F32(x) => {
                write_u32(buf, VT_FLOAT32);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::Bool(x) => {
                write_u32(buf, VT_BOOL);
                buf.push(if *x { 1 } else { 0 });
            }
            MetadataValue::String(s) => {
                write_u32(buf, VT_STRING);
                write_string(buf, s);
            }
            MetadataValue::Array(items) => {
                let elem_type = match items.first() {
                    Some(MetadataValue::U8(_)) | None => VT_UINT8,
                    Some(MetadataValue::I8(_)) => VT_INT8,
                    Some(MetadataValue::U16(_)) => VT_UINT16,
                    Some(MetadataValue::I16(_)) => VT_INT16,
                    Some(MetadataValue::U32(_)) => VT_UINT32,
                    Some(MetadataValue::I32(_)) => VT_INT32,
                    Some(MetadataValue::F32(_)) => VT_FLOAT32,
                    Some(MetadataValue::Bool(_)) => VT_BOOL,
                    Some(MetadataValue::String(_)) => VT_STRING,
                    Some(MetadataValue::U64(_)) => VT_UINT64,
                    Some(MetadataValue::I64(_)) => VT_INT64,
                    Some(MetadataValue::F64(_)) => VT_FLOAT64,
                    Some(MetadataValue::Array(_)) => VT_ARRAY,
                };
                write_u32(buf, VT_ARRAY);
                write_u32(buf, elem_type);
                write_u64(buf, items.len() as u64);
                for item in items {
                    // Array elements are encoded as raw payloads (no type prefix).
                    match item {
                        MetadataValue::U8(x) => buf.push(*x),
                        MetadataValue::I8(x) => buf.push(*x as u8),
                        MetadataValue::U16(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::I16(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::U32(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::I32(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::F32(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::Bool(x) => buf.push(if *x { 1 } else { 0 }),
                        MetadataValue::String(s) => write_string(buf, s),
                        MetadataValue::U64(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::I64(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::F64(x) => buf.extend_from_slice(&x.to_le_bytes()),
                        MetadataValue::Array(_) => {
                            let mut inner = Vec::new();
                            write_metadata_value(&mut inner, item);
                            buf.extend_from_slice(&inner);
                        }
                    }
                }
            }
            MetadataValue::U64(x) => {
                write_u32(buf, VT_UINT64);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::I64(x) => {
                write_u32(buf, VT_INT64);
                buf.extend_from_slice(&x.to_le_bytes());
            }
            MetadataValue::F64(x) => {
                write_u32(buf, VT_FLOAT64);
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }

    fn mmap_from_bytes(bytes: &[u8]) -> GgufFile {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "baku2_gguf_test_{}_{}.gguf",
            std::process::id(),
            id
        ));
        std::fs::write(&path, bytes).unwrap();
        let file = GgufFile::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        file
    }

    #[test]
    fn parse_v3_with_metadata_and_tensors() {
        let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // Q8_0 needs 32 elements per block; 34 bytes per block.
        let q8_data = vec![0x11u8; 34];
        let bytes = GgufBuilder::new()
            .kv("general.architecture", MetadataValue::String("muse-glimmer".into()))
            .kv("general.name", MetadataValue::String("tiny test".into()))
            .kv("muse-glimmer.block_count", MetadataValue::U32(4))
            .kv("muse-glimmer.embedding_length", MetadataValue::U32(32))
            .kv("muse-glimmer.feed_forward_length", MetadataValue::U32(64))
            .kv("muse-glimmer.attention.head_count", MetadataValue::U32(4))
            .kv("muse-glimmer.attention.head_count_kv", MetadataValue::U32(1))
            .kv("muse-glimmer.attention.key_length", MetadataValue::U32(8))
            .kv("muse-glimmer.attention.layer_norm_rms_epsilon", MetadataValue::F32(1e-5))
            .kv("muse-glimmer.attention.post_norm_eps", MetadataValue::F32(1e-8))
            .kv("muse-glimmer.rope.freq_base", MetadataValue::F32(500000.0))
            .kv("muse-glimmer.attention.sliding_window", MetadataValue::U32(2048))
            .kv("muse-glimmer.logit_scale", MetadataValue::F32(0.19611613))
            .kv("muse-glimmer.final_logit_softcapping", MetadataValue::F32(20.0))
            .kv(
                "tokenizer.ggml.tokens",
                MetadataValue::Array(vec![
                    MetadataValue::String("a".into()),
                    MetadataValue::String("b".into()),
                    MetadataValue::String("c".into()),
                ]),
            )
            .kv("tokenizer.ggml.bos_token_id", MetadataValue::U32(1))
            .kv("tokenizer.ggml.eos_token_id", MetadataValue::U32(2))
            .kv("tokenizer.ggml.eot_token_id", MetadataValue::U32(3))
            .kv("tokenizer.ggml.pad_token_id", MetadataValue::U32(0))
            .kv("test.flag", MetadataValue::Bool(true))
            .kv("test.i64", MetadataValue::I64(-7))
            .kv("test.f64", MetadataValue::F64(2.5))
            .kv("test.u64", MetadataValue::U64(123456789012))
            .tensor("weight", &[4], GgmlType::F32, f32_data.clone())
            .tensor("q8", &[32, 1], GgmlType::Q8_0, q8_data.clone())
            .alignment(32)
            .build();

        let gguf = mmap_from_bytes(&bytes);
        assert_eq!(gguf.version(), 3);
        assert_eq!(gguf.alignment(), 32);
        assert_eq!(gguf.tensor_count(), 2);
        let names: Vec<&str> = gguf.tensor_names().collect();
        assert_eq!(names, vec!["weight", "q8"]);

        assert_eq!(
            gguf.get_meta("general.architecture").and_then(MetadataValue::as_str),
            Some("muse-glimmer")
        );
        assert_eq!(gguf.get_meta("test.flag"), Some(&MetadataValue::Bool(true)));
        assert_eq!(gguf.get_meta("test.i64"), Some(&MetadataValue::I64(-7)));
        assert_eq!(gguf.get_meta("test.u64"), Some(&MetadataValue::U64(123456789012)));
        assert_eq!(gguf.get_meta("test.f64"), Some(&MetadataValue::F64(2.5)));
        assert!(gguf.get_meta("missing").is_none());

        let info = gguf.tensor_info("weight").unwrap();
        assert_eq!(info.dims, vec![4]);
        assert_eq!(info.dtype, GgmlType::F32);
        assert_eq!(info.byte_size, 16);
        let data = gguf.tensor_bytes("weight").unwrap();
        assert_eq!(data, f32_data.as_slice());

        let q8_info = gguf.tensor_info("q8").unwrap();
        assert_eq!(q8_info.dtype, GgmlType::Q8_0);
        assert_eq!(q8_info.byte_size, 34);
        assert_eq!(gguf.tensor_bytes("q8").unwrap(), q8_data.as_slice());
        assert!(gguf.tensor_bytes("nope").is_err());

        let cfg = gguf.model_config(512, KvDtype::Q4_1).unwrap();
        assert_eq!(cfg.n_layer, 4);
        assert_eq!(cfg.n_embd, 32);
        assert_eq!(cfg.n_ff, 64);
        assert_eq!(cfg.n_head, 4);
        assert_eq!(cfg.n_head_kv, 1);
        assert_eq!(cfg.head_dim, 8);
        assert_eq!(cfg.n_vocab, 3);
        assert_eq!(cfg.rms_norm_eps, 1e-5);
        assert_eq!(cfg.post_norm_eps, 1e-8);
        assert_eq!(cfg.rope_theta, 500000.0);
        assert_eq!(cfg.swa_window, 2048);
        assert_eq!(cfg.swa_pattern, vec![true, true, true, false]);
        assert_eq!(cfg.bos_token_id, 1);
        assert_eq!(cfg.eos_token_id, 2);
        assert_eq!(cfg.eot_token_id, 3);
        assert_eq!(cfg.pad_token_id, 0);
        assert_eq!(cfg.max_ctx, 512);
        assert_eq!(cfg.global_kv_dtype, KvDtype::Q4_1);
    }

    #[test]
    fn model_config_falls_back_to_defaults() {
        let bytes = GgufBuilder::new().build();
        let gguf = mmap_from_bytes(&bytes);
        assert_eq!(gguf.tensor_count(), 0);
        let cfg = gguf.model_config(4096, KvDtype::F16).unwrap();
        let def = ModelConfig::muse_glimmer_1_5_30b(4096, KvDtype::F16);
        assert_eq!(cfg.n_layer, def.n_layer);
        assert_eq!(cfg.n_embd, def.n_embd);
        assert_eq!(cfg.n_ff, def.n_ff);
        assert_eq!(cfg.n_head, def.n_head);
        assert_eq!(cfg.n_head_kv, def.n_head_kv);
        assert_eq!(cfg.head_dim, def.head_dim);
        assert_eq!(cfg.n_vocab, def.n_vocab);
        assert_eq!(cfg.swa_pattern, def.swa_pattern);
        assert_eq!(cfg.bos_token_id, 200000);
        assert_eq!(cfg.eos_token_id, 200001);
        assert_eq!(cfg.eot_token_id, 200008);
        assert_eq!(cfg.pad_token_id, 200018);
    }

    #[test]
    fn parse_v2_and_custom_alignment() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        write_u32(&mut bytes, 2);
        write_u64(&mut bytes, 1);
        write_u64(&mut bytes, 2);
        write_string(&mut bytes, "general.alignment");
        write_u32(&mut bytes, VT_UINT32);
        write_u32(&mut bytes, 64);
        write_string(&mut bytes, "general.architecture");
        write_u32(&mut bytes, VT_STRING);
        write_string(&mut bytes, "muse-glimmer");
        write_string(&mut bytes, "t");
        write_u32(&mut bytes, 1);
        write_u64(&mut bytes, 8);
        write_u32(&mut bytes, GgmlType::F32 as u32);
        write_u64(&mut bytes, 0);
        while bytes.len() % 64 != 0 {
            bytes.push(0);
        }
        let data_start = bytes.len();
        for i in 0..8 {
            bytes.extend_from_slice(&(i as f32).to_le_bytes());
        }
        let gguf = mmap_from_bytes(&bytes);
        assert_eq!(gguf.version(), 2);
        assert_eq!(gguf.alignment(), 64);
        assert_eq!(gguf.data_offset(), data_start);
        let data = gguf.tensor_bytes("t").unwrap();
        assert_eq!(data.len(), 32);
        assert_eq!(f32::from_le_bytes(data[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(data[28..32].try_into().unwrap()), 7.0);
    }

    #[test]
    fn rejects_bad_files() {
        let path = std::env::temp_dir().join(format!(
            "baku2_gguf_bad_{}_{}.gguf",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, b"not a gguf file at all").unwrap();
        assert!(GgufFile::open(&path).is_err());
        std::fs::write(&path, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(GgufFile::open(&path).is_err());
        // Unsupported version.
        let mut bad_version = Vec::new();
        bad_version.extend_from_slice(b"GGUF");
        write_u32(&mut bad_version, 1);
        write_u64(&mut bad_version, 0);
        write_u64(&mut bad_version, 0);
        std::fs::write(&path, &bad_version).unwrap();
        assert!(GgufFile::open(&path).is_err());
        // Tensor data out of bounds.
        let mut oob = Vec::new();
        oob.extend_from_slice(b"GGUF");
        write_u32(&mut oob, 3);
        write_u64(&mut oob, 1);
        write_u64(&mut oob, 1);
        write_string(&mut oob, "general.alignment");
        write_u32(&mut oob, VT_UINT32);
        write_u32(&mut oob, 32);
        write_string(&mut oob, "t");
        write_u32(&mut oob, 1);
        write_u64(&mut oob, 4);
        write_u32(&mut oob, GgmlType::F32 as u32);
        write_u64(&mut oob, 0);
        while oob.len() % 32 != 0 {
            oob.push(0);
        }
        oob.extend_from_slice(&[0u8; 4]); // only half a tensor
        std::fs::write(&path, &oob).unwrap();
        assert!(GgufFile::open(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn string_and_bool_arrays() {
        let bytes = GgufBuilder::new()
            .kv(
                "tokenizer.ggml.merges",
                MetadataValue::Array(vec![
                    MetadataValue::String("a b".into()),
                    MetadataValue::String("ab c".into()),
                ]),
            )
            .kv(
                "muse-glimmer.attention.swa_pattern",
                MetadataValue::Array(vec![
                    MetadataValue::Bool(true),
                    MetadataValue::Bool(false),
                    MetadataValue::Bool(true),
                    MetadataValue::Bool(true),
                ]),
            )
            .kv("test.ints", MetadataValue::Array(vec![
                MetadataValue::U32(1),
                MetadataValue::U32(2),
                MetadataValue::U32(3),
            ]))
            .build();
        let gguf = mmap_from_bytes(&bytes);
        let merges = gguf.get_meta("tokenizer.ggml.merges").and_then(MetadataValue::as_array).unwrap();
        assert_eq!(merges.len(), 2);
        assert_eq!(merges[0].as_str(), Some("a b"));
        let ints = gguf.get_meta("test.ints").and_then(MetadataValue::as_array).unwrap();
        assert_eq!(ints.len(), 3);
        assert_eq!(ints[2].as_u64(), Some(3));
        let cfg = gguf.model_config(4096, KvDtype::F16).unwrap();
        assert_eq!(cfg.swa_pattern[0], true);
        assert_eq!(cfg.swa_pattern[1], false);
        assert_eq!(cfg.swa_pattern[2], true);
        assert_eq!(cfg.swa_pattern[3], true);
        // Entries beyond the explicit 4-element pattern use the default 3:1 repeat.
        assert_eq!(cfg.swa_pattern[4], true);
        assert_eq!(cfg.swa_pattern[7], false);
    }
}

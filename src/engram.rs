//! Hy4.1-flash Engram (PLE) table reader backed by NVMe direct `pread`,
//! periodic `posix_fadvise(FADV_DONTNEED)`, a fixed-memory 64-shard
//! direct-mapped hot row cache, and a persistent 16-thread NVMe I/O pool that
//! fetches Engram modules in order and signals each module ready as soon as
//! its rows land.
//!
//! The table (`per_layer_token_embd.weight`) lives in its own split GGUF shard
//! (35.64 GB for Hy4.1-flash Q4_K_M) and is NEVER mmapped: rows are fetched on
//! demand with `FileExt::read_at` so the OS page cache is not polluted by
//! multi-gigabyte random accesses and CPU MoE weights stay resident.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread;

use anyhow::{anyhow, bail, Context, Result};

use crate::types::{GgmlType, Hy41Config};

/// GGML IQ4_NL non-linear dequantization lookup table (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantize a GGML `IQ4_NL` row (`n_elems / 32` blocks of 18 bytes each:
/// `half d; uint8_t qs[16]`) into float32 values.
pub fn dequant_iq4_nl_row(src: &[u8], dst: &mut [f32]) -> Result<()> {
    if dst.len() % 32 != 0 {
        bail!(
            "IQ4_NL dequant destination length {} is not a multiple of 32",
            dst.len()
        );
    }
    let nblocks = dst.len() / 32;
    let need = nblocks * 18;
    if src.len() < need {
        bail!("IQ4_NL source too small: {} bytes < {} bytes", src.len(), need);
    }
    for b in 0..nblocks {
        let off = b * 18;
        let bits = u16::from_le_bytes([src[off], src[off + 1]]);
        let d = half::f16::from_bits(bits).to_f32();
        let qs = &src[off + 2..off + 18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let lo = (qs[j] & 0x0F) as usize;
            let hi = (qs[j] >> 4) as usize;
            out[j] = d * KVALUES_IQ4NL[lo] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[hi] as f32;
        }
    }
    Ok(())
}

/// Batch of Engram lookup results for all configured Engram modules.
///
/// Layout:
/// - `rows_f32[e]`: flattened `[n_tokens, n_cols, engram_head_dim]` for module
///   index `e` (i.e. `rows_f32[e][(t * n_cols + col) * head_dim + d]`). These
///   are the raw dequantized (not yet RMS-normed or `lookup_norm`-scaled) rows.
/// - `valid_f32[e]`: flattened `[n_tokens, n_cols]` with `1.0` unless the
///   token's mapped id is dead (`-1` / out-of-range), in which case `0.0`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngramBatch {
    pub rows_f32: Vec<Vec<f32>>,
    pub valid_f32: Vec<Vec<f32>>,
}

/// Per-module Engram lookup result (see [`EngramBatch`] for layout).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngramModuleData {
    pub rows_f32: Vec<f32>,
    pub valid_f32: Vec<f32>,
}

/// Handle to an in-flight asynchronous Engram prefetch batch.
pub struct EngramPrefetchHandle {
    n_modules: usize,
    rx: mpsc::Receiver<(usize, Result<EngramModuleData, String>)>,
    slots: Vec<Option<Result<EngramModuleData, String>>>,
    immediate_err: Option<String>,
}

impl EngramPrefetchHandle {
    fn new(
        n_modules: usize,
        rx: mpsc::Receiver<(usize, Result<EngramModuleData, String>)>,
    ) -> Self {
        Self {
            n_modules,
            rx,
            slots: (0..n_modules).map(|_| None).collect(),
            immediate_err: None,
        }
    }

    fn failed(n_modules: usize, msg: String) -> Self {
        let (_tx, rx) = mpsc::channel();
        Self {
            n_modules,
            rx,
            slots: (0..n_modules).map(|_| None).collect(),
            immediate_err: Some(msg),
        }
    }

    /// Block until a specific Engram module's rows are ready and return them.
    ///
    /// `wait_module(0)` returns as soon as Module 0 finishes while Modules
    /// `1..n_modules` continue prefetching in the background on the persistent
    /// I/O pool. Modules may be awaited in any order; each result is consumed
    /// once.
    pub fn wait_module(&mut self, module: usize) -> Result<EngramModuleData> {
        if module >= self.n_modules {
            bail!(
                "Engram module index {} out of range (n_modules={})",
                module,
                self.n_modules
            );
        }
        if let Some(e) = &self.immediate_err {
            bail!("{e}");
        }
        if let Some(res) = self.slots[module].take() {
            return res.map_err(|e| anyhow!(e));
        }
        loop {
            match self.rx.recv() {
                Ok((idx, res)) => {
                    if idx == module {
                        return res.map_err(|e| anyhow!(e));
                    }
                    if idx < self.slots.len() {
                        self.slots[idx] = Some(res);
                    }
                }
                Err(_) => bail!(
                    "Engram prefetch worker terminated before module {} completed",
                    module
                ),
            }
        }
    }

    /// Block until the background worker finishes all modules and return the
    /// complete batch.
    pub fn wait(mut self) -> Result<EngramBatch> {
        if let Some(e) = &self.immediate_err {
            bail!("{e}");
        }
        let mut rows_f32 = Vec::with_capacity(self.n_modules);
        let mut valid_f32 = Vec::with_capacity(self.n_modules);
        for m in 0..self.n_modules {
            let data = self.wait_module(m)?;
            rows_f32.push(data.rows_f32);
            valid_f32.push(data.valid_f32);
        }
        Ok(EngramBatch {
            rows_f32,
            valid_f32,
        })
    }
}

enum Source {
    File { file: File, base_offset: u64 },
    Raw(Vec<u8>),
}

const CACHE_SHARDS: usize = 64;

/// One direct-mapped cache shard (indexed by `row_id & 63`).
struct DirectCache {
    /// Stored tag is `row_id + 1`; 0 means empty slot.
    tags: Vec<u64>,
    data: Vec<u8>,
    mask: usize,
}

impl DirectCache {
    fn new(budget_bytes: usize, row_bytes: usize) -> Self {
        let slot_bytes = row_bytes.saturating_add(8).max(1);
        let target_slots = (budget_bytes / slot_bytes).max(1);
        // Largest power of two <= target_slots for cheap direct-mapped indexing.
        let slots = if target_slots.is_power_of_two() {
            target_slots
        } else {
            1usize << (usize::BITS - 1 - target_slots.leading_zeros())
        };
        Self {
            tags: vec![0u64; slots],
            data: vec![0u8; slots.saturating_mul(row_bytes)],
            mask: slots - 1,
        }
    }

    #[inline]
    fn slot_of(&self, row_id: u64) -> usize {
        let h = row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h = h ^ (h >> 32);
        (h as usize) & self.mask
    }
}

/// 64 independent mutex-protected cache shards so 16 parallel I/O threads
/// never contend on a single cache lock. Total byte budget is preserved by
/// dividing `cache_mb` across the shards.
struct ShardedCache {
    shards: Vec<Mutex<DirectCache>>,
    row_bytes: usize,
}

impl ShardedCache {
    fn new(budget_bytes: usize, row_bytes: usize) -> Self {
        let per_shard_budget = (budget_bytes / CACHE_SHARDS).max(1);
        let shards = (0..CACHE_SHARDS)
            .map(|_| Mutex::new(DirectCache::new(per_shard_budget, row_bytes)))
            .collect();
        Self { shards, row_bytes }
    }

    #[inline]
    fn shard_index(row_id: u64) -> usize {
        (row_id as usize) & (CACHE_SHARDS - 1)
    }

    /// If `row_id` is cached, copy its raw bytes into `dst` and return true.
    fn copy_if_hit(&self, row_id: u64, dst: &mut [u8]) -> Result<bool> {
        let shard = &self.shards[Self::shard_index(row_id)];
        let cache = shard
            .lock()
            .map_err(|_| anyhow!("Engram cache shard mutex poisoned"))?;
        let slot = cache.slot_of(row_id);
        if cache.tags[slot] == row_id + 1 {
            let off = slot * self.row_bytes;
            dst.copy_from_slice(&cache.data[off..off + self.row_bytes]);
            return Ok(true);
        }
        Ok(false)
    }

    /// Insert raw row bytes for `row_id` into its shard (evicting on conflict).
    fn insert(&self, row_id: u64, src: &[u8]) -> Result<()> {
        let shard = &self.shards[Self::shard_index(row_id)];
        let mut cache = shard
            .lock()
            .map_err(|_| anyhow!("Engram cache shard mutex poisoned"))?;
        let slot = cache.slot_of(row_id);
        let off = slot * self.row_bytes;
        cache.tags[slot] = row_id + 1;
        cache.data[off..off + self.row_bytes].copy_from_slice(src);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct MissItem {
    row_id: u64,
    dst_idx: usize,
}

/// Wrapper allowing a raw pointer into the module output buffer to be shared
/// with I/O worker threads. Each `dst_idx` is written by exactly one task, and
/// the backing `Vec<f32>` outlives the I/O batch (the coordinator waits for all
/// tasks before dropping/moving it).
struct SendRowsPtr(*mut f32);
unsafe impl Send for SendRowsPtr {}
unsafe impl Sync for SendRowsPtr {}

struct IoBatch {
    misses: Vec<MissItem>,
    dst_rows: SendRowsPtr,
    next: AtomicUsize,
    done: Mutex<usize>,
    done_cv: Condvar,
    error: Mutex<Option<String>>,
}

impl IoBatch {
    fn new(misses: Vec<MissItem>, dst_rows: *mut f32) -> Self {
        Self {
            misses,
            dst_rows: SendRowsPtr(dst_rows),
            next: AtomicUsize::new(0),
            done: Mutex::new(0),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        }
    }

    fn record_error(&self, msg: String) {
        let mut err = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if err.is_none() {
            *err = Some(msg);
        }
    }

    fn take_error(&self) -> Option<String> {
        self.error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    fn finish_one(&self, total: usize) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *done += 1;
        if *done >= total {
            self.done_cv.notify_all();
        }
    }

    fn wait_done(&self) {
        let total = self.misses.len();
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while *done < total {
            done = self
                .done_cv
                .wait(done)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct IoPoolShared {
    state: Mutex<IoPoolState>,
    cv: Condvar,
}

struct IoPoolState {
    generation: u64,
    current: Option<Arc<IoBatch>>,
    shutdown: bool,
}

struct IoPool {
    shared: Arc<IoPoolShared>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl IoPool {
    fn new(n_threads: usize, inner: Weak<EngramInner>, row_bytes: usize) -> Result<Self> {
        let shared = Arc::new(IoPoolShared {
            state: Mutex::new(IoPoolState {
                generation: 0,
                current: None,
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads);
        for i in 0..n_threads {
            let shared_w = shared.clone();
            let inner_w = inner.clone();
            let spawned = thread::Builder::new()
                .name(format!("baku2-engram-io-{i}"))
                .spawn(move || io_worker_loop(shared_w, inner_w, row_bytes));
            match spawned {
                Ok(h) => workers.push(h),
                Err(e) => {
                    {
                        let mut st = shared
                            .state
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        st.shutdown = true;
                        shared.cv.notify_all();
                    }
                    for h in workers {
                        let _ = h.join();
                    }
                    return Err(e).context("failed to spawn Engram I/O worker thread");
                }
            }
        }
        Ok(Self { shared, workers })
    }

    /// Dispatch all misses of one module across the persistent I/O pool and
    /// block until every miss has completed.
    fn run(&self, batch: Arc<IoBatch>) {
        if batch.misses.is_empty() {
            return;
        }
        {
            let mut st = self
                .shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.current = Some(batch.clone());
            self.shared.cv.notify_all();
        }
        batch.wait_done();
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        {
            let mut st = self
                .shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.generation = st.generation.wrapping_add(1);
            st.current = None;
            self.shared.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn io_worker_loop(shared: Arc<IoPoolShared>, weak_inner: Weak<EngramInner>, row_bytes: usize) {
    let mut seen: u64 = 0;
    let mut scratch = vec![0u8; row_bytes];
    loop {
        let batch = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.shutdown {
                    return;
                }
                if st.generation != seen {
                    seen = st.generation;
                    if let Some(b) = st.current.clone() {
                        break b;
                    }
                }
                st = shared.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        let n = batch.misses.len();
        loop {
            let idx = batch.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let item = batch.misses[idx];
            match weak_inner.upgrade() {
                Some(inner) => {
                    if let Err(e) = inner.fetch_miss_to_output(
                        item.row_id,
                        &mut scratch,
                        batch.dst_rows.0,
                        item.dst_idx,
                    ) {
                        batch.record_error(format!("{e:#}"));
                    }
                }
                None => batch.record_error("Engram table dropped during prefetch".to_string()),
            }
            batch.finish_one(n);
        }
    }
}

struct EngramInner {
    n_modules: usize,
    n_gram: usize,
    heads_per_ngram: usize,
    n_cols: usize,
    head_dim: usize,
    row_bytes: usize,
    total_rows: u64,
    dtype: GgmlType,
    mult: Vec<u64>,
    primes: Vec<u32>,
    offs: Vec<u32>,
    pad: i64,
    token_map: Vec<i32>,
    source: Source,
    cache: ShardedCache,
    io_pool: OnceLock<IoPool>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl EngramInner {
    #[inline]
    fn cid(&self, token: u32) -> i64 {
        match self.token_map.get(token as usize) {
            Some(&v) => v as i64,
            None => -1,
        }
    }

    fn read_row_raw_from_source(&self, row_id: u64, scratch: &mut [u8]) -> Result<()> {
        if row_id >= self.total_rows {
            bail!(
                "Engram row id {} out of range (table has {} rows)",
                row_id,
                self.total_rows
            );
        }
        let row_bytes = self.row_bytes;
        let miss_num = self.misses.fetch_add(1, Ordering::Relaxed) + 1;
        match &self.source {
            Source::File { file, base_offset } => {
                let rel = row_id
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| anyhow!("Engram row byte offset overflow"))?;
                let abs = base_offset
                    .checked_add(rel)
                    .ok_or_else(|| anyhow!("Engram absolute file offset overflow"))?;
                read_exact_at_file(file, scratch, abs)
                    .with_context(|| format!("Engram NVMe pread failed at file offset {abs}"))?;
            }
            Source::Raw(data) => {
                let start = usize::try_from(row_id)
                    .ok()
                    .and_then(|r| r.checked_mul(row_bytes))
                    .ok_or_else(|| anyhow!("Engram row offset overflow"))?;
                let end = start
                    .checked_add(row_bytes)
                    .ok_or_else(|| anyhow!("Engram row end overflow"))?;
                if end > data.len() {
                    bail!(
                        "Engram raw table too small for row {} (need {} bytes, have {})",
                        row_id,
                        end,
                        data.len()
                    );
                }
                scratch.copy_from_slice(&data[start..end]);
            }
        }

        // Keep OS page cache near zero for the huge NVMe table: periodically
        // drop clean page-cache pages with POSIX_FADV_DONTNEED on Linux.
        #[cfg(target_os = "linux")]
        {
            if miss_num % 512 == 0 {
                if let Source::File { file, .. } = &self.source {
                    use std::os::unix::io::AsRawFd;
                    linux_fadvise::dontneed(file.as_raw_fd());
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = miss_num;
        Ok(())
    }

    /// Synchronous cache lookup + fill path (used by `fetch_sync`).
    fn get_row_raw(&self, row_id: u64, scratch: &mut [u8]) -> Result<()> {
        if row_id >= self.total_rows {
            bail!(
                "Engram row id {} out of range (table has {} rows)",
                row_id,
                self.total_rows
            );
        }
        if self.cache.copy_if_hit(row_id, scratch)? {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        self.read_row_raw_from_source(row_id, scratch)?;
        self.cache.insert(row_id, scratch)?;
        Ok(())
    }

    /// Parallel miss path: NVMe pread + cache insert + dequant directly into
    /// the module output buffer at `dst_idx`.
    fn fetch_miss_to_output(
        &self,
        row_id: u64,
        scratch: &mut [u8],
        dst_base: *mut f32,
        dst_idx: usize,
    ) -> Result<()> {
        if row_id >= self.total_rows {
            bail!(
                "Engram row id {} out of range (table has {} rows)",
                row_id,
                self.total_rows
            );
        }
        self.read_row_raw_from_source(row_id, scratch)?;
        self.cache.insert(row_id, scratch)?;
        let dst_start = dst_idx
            .checked_mul(self.head_dim)
            .ok_or_else(|| anyhow!("Engram destination index overflow"))?;
        // Safety: `dst_base` points into the module's `rows_f32` Vec which
        // stays alive until `IoBatch::wait_done()` returns, and every task has
        // a unique `dst_idx` so the target slice is disjoint.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(dst_base.add(dst_start), self.head_dim)
        };
        self.dequant_row_into(scratch, dst)
    }

    #[inline]
    fn dequant_row_into(&self, raw: &[u8], out: &mut [f32]) -> Result<()> {
        match self.dtype {
            GgmlType::Iq4Nl => dequant_iq4_nl_row(raw, out),
            GgmlType::F16 => {
                for (i, v) in out.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                    *v = half::f16::from_bits(bits).to_f32();
                }
                Ok(())
            }
            GgmlType::Bf16 => {
                for (i, v) in out.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32;
                    *v = f32::from_bits(bits << 16);
                }
                Ok(())
            }
            GgmlType::F32 => {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = f32::from_le_bytes([
                        raw[4 * i],
                        raw[4 * i + 1],
                        raw[4 * i + 2],
                        raw[4 * i + 3],
                    ]);
                }
                Ok(())
            }
            other => bail!("unsupported Engram dtype {other:?}"),
        }
    }

    /// Hash every `(module, token, col)` into its table row id and record
    /// per-token validity. Returns `(row_ids, token_valid)` where `row_ids` is
    /// laid out module-major as `[(e * n_tokens + i) * n_cols + col]`.
    fn compute_plan(
        &self,
        tokens: &[u32],
        positions: &[usize],
        prev_tokens: &[u32],
    ) -> Result<(Vec<u64>, Vec<f32>)> {
        if tokens.len() != positions.len() {
            bail!(
                "Engram fetch: tokens.len()={} != positions.len()={}",
                tokens.len(),
                positions.len()
            );
        }
        let n_tokens = tokens.len();
        let n_modules = self.n_modules;
        let n_cols = self.n_cols;
        let mut row_ids = vec![0u64; n_modules * n_tokens * n_cols];
        let mut token_valid = vec![0.0f32; n_tokens];
        if n_tokens == 0 || n_modules == 0 {
            return Ok((row_ids, token_valid));
        }

        let mut cols_buf = vec![0u64; n_cols];
        let mut toks = vec![0u64; self.n_gram];
        let pad = self.pad;

        for i in 0..n_tokens {
            let pos = positions[i];
            let c0 = self.cid(tokens[i]);
            let dead = c0 < 0;
            toks[0] = (if dead { pad } else { c0 }) as u64;
            for s in 1..self.n_gram {
                let cs: i64 = if pos < s {
                    -1
                } else {
                    let prev_tok: Option<u32> = if i >= s {
                        Some(tokens[i - s])
                    } else {
                        let back = s - i;
                        prev_tokens
                            .len()
                            .checked_sub(back)
                            .and_then(|idx| prev_tokens.get(idx).copied())
                    };
                    match prev_tok {
                        Some(t) => self.cid(t),
                        None => -1,
                    }
                };
                toks[s] = (if cs < 0 { pad } else { cs }) as u64;
            }
            token_valid[i] = if dead { 0.0f32 } else { 1.0f32 };

            for e in 0..n_modules {
                let mult_base = e * self.n_gram;
                let primes_base = e * n_cols;
                let mut rolling = toks[0].wrapping_mul(self.mult[mult_base]);
                for o in 1..self.n_gram {
                    rolling ^= toks[o].wrapping_mul(self.mult[mult_base + o]);
                    for h in 0..self.heads_per_ngram {
                        let col = (o - 1) * self.heads_per_ngram + h;
                        let cidx = primes_base + col;
                        let prime = self.primes[cidx] as u64;
                        let off = self.offs[cidx] as u64;
                        cols_buf[col] = (rolling % prime) + off;
                    }
                }
                let base = (e * n_tokens + i) * n_cols;
                row_ids[base..base + n_cols].copy_from_slice(&cols_buf);
            }
        }
        Ok((row_ids, token_valid))
    }

    fn fetch_sync_impl(
        &self,
        tokens: &[u32],
        positions: &[usize],
        prev_tokens: &[u32],
    ) -> Result<EngramBatch> {
        let (row_ids, token_valid) = self.compute_plan(tokens, positions, prev_tokens)?;
        let n_tokens = tokens.len();
        let n_modules = self.n_modules;
        let n_cols = self.n_cols;
        let head_dim = self.head_dim;
        let mut rows_f32 = Vec::with_capacity(n_modules);
        let mut valid_f32 = Vec::with_capacity(n_modules);
        let mut scratch = vec![0u8; self.row_bytes];

        for e in 0..n_modules {
            let mut rows = vec![0.0f32; n_tokens * n_cols * head_dim];
            let mut valid = vec![0.0f32; n_tokens * n_cols];
            for i in 0..n_tokens {
                let vbase = i * n_cols;
                valid[vbase..vbase + n_cols].fill(token_valid[i]);
                for col in 0..n_cols {
                    let row_id = row_ids[(e * n_tokens + i) * n_cols + col];
                    self.get_row_raw(row_id, &mut scratch)?;
                    let dst_start = (i * n_cols + col) * head_dim;
                    self.dequant_row_into(
                        &scratch,
                        &mut rows[dst_start..dst_start + head_dim],
                    )?;
                }
            }
            rows_f32.push(rows);
            valid_f32.push(valid);
        }
        Ok(EngramBatch {
            rows_f32,
            valid_f32,
        })
    }
}

#[cfg(unix)]
fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(target_os = "linux")]
mod linux_fadvise {
    use std::os::unix::io::RawFd;

    extern "C" {
        fn posix_fadvise(fd: RawFd, offset: i64, len: i64, advice: i32) -> i32;
    }

    const POSIX_FADV_RANDOM: i32 = 1;
    const POSIX_FADV_DONTNEED: i32 = 4;

    pub fn random(fd: RawFd) {
        // Disable kernel readahead for tiny 54-byte random row reads.
        unsafe {
            let _ = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
    }

    pub fn dontneed(fd: RawFd) {
        // len == 0 means "until end of file".
        unsafe {
            let _ = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
}

struct EngramJob {
    n_tokens: usize,
    /// Module-major `[(e * n_tokens + i) * n_cols + col]` row ids.
    row_ids: Vec<u64>,
    token_valid: Vec<f32>,
    resp: mpsc::Sender<(usize, Result<EngramModuleData, String>)>,
}

fn run_module_for_job(
    inner: &EngramInner,
    job: &EngramJob,
    module: usize,
    scratch: &mut [u8],
) -> Result<EngramModuleData> {
    let n_tokens = job.n_tokens;
    let n_cols = inner.n_cols;
    let head_dim = inner.head_dim;
    let mut rows = vec![0.0f32; n_tokens * n_cols * head_dim];
    let mut valid = vec![0.0f32; n_tokens * n_cols];
    let mut misses: Vec<MissItem> = Vec::new();

    for i in 0..n_tokens {
        let vbase = i * n_cols;
        valid[vbase..vbase + n_cols].fill(job.token_valid[i]);
        for col in 0..n_cols {
            let dst_idx = i * n_cols + col;
            let row_id = job.row_ids[(module * n_tokens + i) * n_cols + col];
            if inner.cache.copy_if_hit(row_id, scratch)? {
                inner.hits.fetch_add(1, Ordering::Relaxed);
                let dst_start = dst_idx * head_dim;
                inner.dequant_row_into(scratch, &mut rows[dst_start..dst_start + head_dim])?;
            } else {
                misses.push(MissItem { row_id, dst_idx });
            }
        }
    }

    // Within each module, fetch misses in sorted row-id order for sequential
    // NVMe block locality, distributed across all persistent I/O threads.
    misses.sort_unstable_by_key(|m| m.row_id);
    if !misses.is_empty() {
        let pool = inner
            .io_pool
            .get()
            .ok_or_else(|| anyhow!("Engram I/O pool not initialized"))?;
        let batch = Arc::new(IoBatch::new(misses, rows.as_mut_ptr()));
        pool.run(batch.clone());
        if let Some(err) = batch.take_error() {
            bail!("{err}");
        }
    }

    Ok(EngramModuleData {
        rows_f32: rows,
        valid_f32: valid,
    })
}

/// Thread-safe handle to the Hy4.1-flash Engram table. Cloning shares the
/// backing file, 64-shard cache, and the persistent background prefetch
/// coordinator + I/O pool.
#[derive(Clone)]
pub struct EngramTable {
    inner: Arc<EngramInner>,
    job_tx: mpsc::Sender<EngramJob>,
}

impl EngramTable {
    /// Open the Engram table shard at `byte_offset` (absolute file offset of
    /// tensor data; see [`crate::gguf::GgufSet::tensor_file_location`]).
    pub fn open(
        cfg: &Hy41Config,
        file_path: &Path,
        byte_offset: u64,
        dtype: GgmlType,
        cache_mb: usize,
    ) -> Result<Self> {
        let file = File::open(file_path)
            .with_context(|| format!("failed to open Engram table file {}", file_path.display()))?;
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            linux_fadvise::random(file.as_raw_fd());
        }
        let source = Source::File { file, base_offset: byte_offset };
        let cache_bytes = cache_mb.saturating_mul(1024 * 1024);
        Self::build(cfg, source, dtype, Some(cache_bytes))
    }

    /// Build an in-memory Engram table from raw row bytes (tests / small
    /// synthetic models). Cache size is auto-sized to the raw data.
    pub fn from_raw_for_test(cfg: &Hy41Config, data: Vec<u8>, dtype: GgmlType) -> Result<Self> {
        Self::build(cfg, Source::Raw(data), dtype, None)
    }

    fn build(
        cfg: &Hy41Config,
        source: Source,
        dtype: GgmlType,
        cache_bytes: Option<usize>,
    ) -> Result<Self> {
        let head_dim = cfg.engram_head_dim;
        if head_dim == 0 {
            bail!("Engram head_dim must be positive");
        }
        match dtype {
            GgmlType::Iq4Nl | GgmlType::F16 | GgmlType::Bf16 | GgmlType::F32 => {}
            other => bail!("Engram table unsupported dtype {other:?}"),
        }
        let block_size = dtype.block_size();
        if head_dim % block_size != 0 {
            bail!(
                "Engram head_dim {head_dim} is not divisible by block_size {block_size} for {dtype:?}"
            );
        }
        let row_bytes = (head_dim / block_size) * dtype.block_bytes();

        let n_modules = cfg.engram_layers.len();
        let n_gram = cfg.engram_ngram_size;
        let heads_per_ngram = cfg.engram_heads_per_ngram;
        let n_cols = cfg.engram_n_cols();
        let mut mult = cfg.engram_multipliers.clone();
        let mut primes = cfg.engram_head_vocab_sizes.clone();
        let offs = cfg.engram_head_offsets.clone();
        let mut pad: i64 = 0;
        if n_modules > 0 {
            if n_gram < 2 {
                bail!("Engram ngram_size must be >= 2 (got {n_gram})");
            }
            if heads_per_ngram == 0 || n_cols == 0 {
                bail!("Engram heads_per_ngram must be positive");
            }
            if mult.len() < n_modules * n_gram {
                bail!(
                    "Engram layer_multipliers too short: {} < {}",
                    mult.len(),
                    n_modules * n_gram
                );
            }
            if primes.len() < n_modules * n_cols {
                bail!(
                    "Engram head_vocab_sizes too short: {} < {}",
                    primes.len(),
                    n_modules * n_cols
                );
            }
            if offs.len() < n_modules * n_cols {
                bail!(
                    "Engram head_offsets too short: {} < {}",
                    offs.len(),
                    n_modules * n_cols
                );
            }
            mult.truncate(n_modules * n_gram);
            primes.truncate(n_modules * n_cols);
            for (idx, &p) in primes.iter().enumerate() {
                if p == 0 {
                    bail!("Engram prime (bucket count) is zero at column {idx}");
                }
            }
            let pad_id = cfg.engram_pad_token_id as usize;
            let Some(&pad_val) = cfg.engram_token_map.get(pad_id) else {
                bail!(
                    "Engram pad_token_id {pad_id} out of range for token_map len {}",
                    cfg.engram_token_map.len()
                );
            };
            pad = pad_val as i64;
        }

        let total_rows: u64 = match &source {
            Source::Raw(data) => {
                let rows = data.len() / row_bytes;
                if rows == 0 {
                    bail!(
                        "Engram raw data too small: {} bytes < one row of {} bytes",
                        data.len(),
                        row_bytes
                    );
                }
                rows as u64
            }
            Source::File { file, base_offset } => {
                let file_len = file
                    .metadata()
                    .context("failed to stat Engram table file")?
                    .len();
                if *base_offset > file_len {
                    bail!(
                        "Engram byte_offset {base_offset} exceeds file length {file_len}"
                    );
                }
                (file_len - *base_offset) / (row_bytes as u64)
            }
        };
        if n_modules > 0 {
            let mut needed_rows: u64 = 0;
            for i in 0..n_modules * n_cols {
                let end = (offs[i] as u64)
                    .checked_add(primes[i] as u64)
                    .ok_or_else(|| anyhow!("Engram bucket range overflow"))?;
                needed_rows = needed_rows.max(end);
            }
            if needed_rows > total_rows {
                bail!(
                    "Engram table backing has {total_rows} rows but metadata references up to {needed_rows} rows"
                );
            }
        }

        let budget = cache_bytes.unwrap_or_else(|| {
            let from_raw = match &source {
                Source::Raw(d) => d.len().saturating_mul(2),
                Source::File { .. } => 0,
            };
            row_bytes
                .saturating_mul(64)
                .max(from_raw)
                .min(16 * 1024 * 1024)
        });
        let cache = ShardedCache::new(budget, row_bytes);

        let inner = Arc::new(EngramInner {
            n_modules,
            n_gram,
            heads_per_ngram,
            n_cols,
            head_dim,
            row_bytes,
            total_rows,
            dtype,
            mult,
            primes,
            offs,
            pad,
            token_map: cfg.engram_token_map.clone(),
            source,
            cache,
            io_pool: OnceLock::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        });

        let avail = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let n_io_threads = match &inner.source {
            Source::File { .. } => avail.min(16),
            Source::Raw(_) => avail.min(2),
        };
        let pool = IoPool::new(n_io_threads, Arc::downgrade(&inner), row_bytes)?;
        inner
            .io_pool
            .set(pool)
            .map_err(|_| anyhow!("Engram I/O pool already initialized"))?;

        let (job_tx, job_rx) = mpsc::channel::<EngramJob>();
        let weak: Weak<EngramInner> = Arc::downgrade(&inner);
        thread::Builder::new()
            .name("baku2-engram-prefetch".to_string())
            .spawn(move || engram_worker_loop(weak, job_rx))
            .context("failed to spawn Engram prefetch worker thread")?;

        Ok(Self { inner, job_tx })
    }

    /// Queue an asynchronous prefetch for tokens at `positions`, where
    /// `prev_tokens` holds preceding context tokens (used for n-gram hashes
    /// that reach before the start of `tokens`).
    ///
    /// All row ids are hashed immediately on the caller thread; cache hits are
    /// resolved per module in order and misses are fetched on a persistent
    /// 16-thread NVMe pool. Use [`EngramPrefetchHandle::wait_module`] to await
    /// modules individually.
    pub fn prefetch_async(
        &self,
        tokens: &[u32],
        positions: &[usize],
        prev_tokens: &[u32],
    ) -> EngramPrefetchHandle {
        let n_modules = self.inner.n_modules;
        let (resp_tx, resp_rx) = mpsc::channel();
        let (row_ids, token_valid) =
            match self.inner.compute_plan(tokens, positions, prev_tokens) {
                Ok(plan) => plan,
                Err(e) => {
                    return EngramPrefetchHandle::failed(n_modules, format!("{e:#}"));
                }
            };
        let job = EngramJob {
            n_tokens: tokens.len(),
            row_ids,
            token_valid,
            resp: resp_tx,
        };
        if self.job_tx.send(job).is_err() {
            return EngramPrefetchHandle::failed(
                n_modules,
                "Engram prefetch worker is not running".to_string(),
            );
        }
        EngramPrefetchHandle::new(n_modules, resp_rx)
    }

    /// Synchronous fetch (runs on the calling thread, still shares the cache).
    pub fn fetch_sync(
        &self,
        tokens: &[u32],
        positions: &[usize],
        prev_tokens: &[u32],
    ) -> Result<EngramBatch> {
        self.inner.fetch_sync_impl(tokens, positions, prev_tokens)
    }

    /// Cumulative `(cache_hits, cache_misses)`.
    pub fn cache_stats(&self) -> (u64, u64) {
        (
            self.inner.hits.load(Ordering::Relaxed),
            self.inner.misses.load(Ordering::Relaxed),
        )
    }
}

fn engram_worker_loop(weak: Weak<EngramInner>, job_rx: mpsc::Receiver<EngramJob>) {
    while let Ok(job) = job_rx.recv() {
        let Some(inner) = weak.upgrade() else {
            break;
        };
        let mut scratch = vec![0u8; inner.row_bytes];
        for e in 0..inner.n_modules {
            let result = run_module_for_job(&inner, &job, e, &mut scratch);
            match result {
                Ok(data) => {
                    if job.resp.send((e, Ok(data))).is_err() {
                        // Handle was dropped: detach remaining modules cleanly.
                        break;
                    }
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    for m in e..inner.n_modules {
                        let _ = job.resp.send((m, Err(msg.clone())));
                    }
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cfg() -> Hy41Config {
        // Minimal Hy41Config for Engram tests (values only Engram fields matter).
        Hy41Config {
            n_layer: 1,
            n_layer_dense_lead: 1,
            n_embd: 8,
            n_ff_dense: 8,
            n_vocab: 16,
            rms_norm_eps: 1e-5,
            hc_mult: 1,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            n_head: vec![1],
            q_lora_rank: 4,
            kv_lora_rank: 4,
            qk_nope_head_dim: 8,
            qk_rope_head_dim: 0,
            v_head_dim: 8,
            rope_theta_dsa: 1e7,
            rope_theta_swa: 1e4,
            rope_sections: [12, 10, 10, 0],
            swa_window: 16,
            swa_pattern: vec![false],
            indexer_layers: vec![false],
            indexer_n_head: 1,
            indexer_head_dim: 8,
            indexer_top_k: 2,
            indexer_kpool: 1,
            indexer_kpool_select_tail: false,
            n_expert: 1,
            n_expert_used: 1,
            n_expert_latent: 8,
            n_ff_exp: 8,
            n_expert_shared: 0,
            expert_weights_norm: false,
            expert_weights_scale: 1.0,
            swiglu_clamp_exp: vec![0.0],
            engram_layers: vec![0],
            engram_ngram_size: 3,
            engram_heads_per_ngram: 1,
            engram_head_dim: 96,
            engram_multipliers: vec![3, 5, 7],
            engram_head_offsets: vec![0, 10],
            engram_head_vocab_sizes: vec![97, 89],
            engram_pad_token_id: 0,
            // id mapping: token 0 -> 10, 1 -> 20, 2 -> 30, 3 -> -1 (dead),
            // 4 -> 50, 5 -> 60
            engram_token_map: vec![10, 20, 30, -1, 50, 60],
            bos_token_id: 0,
            eos_token_id: 0,
            pad_token_id: 0,
            max_ctx: 128,
        }
    }

    fn expected_rows(
        cfg: &Hy41Config,
        tokens: &[u32],
        positions: &[usize],
        prev_tokens: &[u32],
    ) -> Vec<(Vec<u32>, Vec<f32>)> {
        let n_gram = cfg.engram_ngram_size;
        let n_cols = cfg.engram_n_cols();
        let pad = cfg.engram_token_map[cfg.engram_pad_token_id as usize] as i64;
        let cid = |t: u32| -> i64 {
            cfg.engram_token_map
                .get(t as usize)
                .map(|&v| v as i64)
                .unwrap_or(-1)
        };
        let mut out = Vec::new();
        for i in 0..tokens.len() {
            let mut toks = vec![0u64; n_gram];
            let c0 = cid(tokens[i]);
            let dead = c0 < 0;
            toks[0] = if dead { pad } else { c0 } as u64;
            for s in 1..n_gram {
                let cs = if positions[i] < s {
                    -1
                } else if i >= s {
                    cid(tokens[i - s])
                } else {
                    let back = s - i;
                    match prev_tokens.len().checked_sub(back).and_then(|k| prev_tokens.get(k)) {
                        Some(&t) => cid(t),
                        None => -1,
                    }
                };
                toks[s] = if cs < 0 { pad } else { cs } as u64;
            }
            let mut rolling = toks[0].wrapping_mul(cfg.engram_multipliers[0]);
            let mut ids = vec![0u32; n_cols];
            let heads = cfg.engram_heads_per_ngram;
            for o in 1..n_gram {
                rolling ^= toks[o].wrapping_mul(cfg.engram_multipliers[o]);
                for h in 0..heads {
                    let col = (o - 1) * heads + h;
                    ids[col] = (rolling % cfg.engram_head_vocab_sizes[col] as u64) as u32
                        + cfg.engram_head_offsets[col];
                }
            }
            let valid = if dead { vec![0.0f32; n_cols] } else { vec![1.0f32; n_cols] };
            out.push((ids, valid));
        }
        out
    }

    /// F32 table where every element of row `r` equals `(r + 1) as f32`.
    fn f32_table(cfg: &Hy41Config, n_rows: usize) -> Vec<u8> {
        let mut data = vec![0u8; n_rows * cfg.engram_head_dim * 4];
        for r in 0..n_rows {
            let v = (r + 1) as f32;
            for d in 0..cfg.engram_head_dim {
                let off = (r * cfg.engram_head_dim + d) * 4;
                data[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        data
    }

    #[test]
    fn iq4_nl_dequant_matches_ggml_layout() {
        let d = half::f16::from_f32(0.5);
        let bits = d.to_bits().to_le_bytes();
        // 16 bytes of packed low/high nibbles.
        let nibbles: [u8; 16] = [
            0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE,
            0x0F, 0x1E, 0x2D, 0x3C, 0x4B, 0x5A, 0x69, 0x78,
        ];
        let mut src = Vec::new();
        src.extend_from_slice(&bits);
        src.extend_from_slice(&nibbles);
        let mut dst = vec![0.0f32; 32];
        dequant_iq4_nl_row(&src, &mut dst).unwrap();
        let scale = 0.5f32;
        for j in 0..16 {
            let lo = (nibbles[j] & 0x0F) as usize;
            let hi = (nibbles[j] >> 4) as usize;
            assert_eq!(dst[j], scale * KVALUES_IQ4NL[lo] as f32);
            assert_eq!(dst[j + 16], scale * KVALUES_IQ4NL[hi] as f32);
        }
        assert!(dequant_iq4_nl_row(&src[..17], &mut dst).is_err());
        assert!(dequant_iq4_nl_row(&src, &mut [0.0f32; 30]).is_err());
    }

    #[test]
    fn rolling_hash_matches_reference_with_padding_and_dead_tokens() {
        let cfg = base_cfg();
        let n_rows = 100;
        let data = f32_table(&cfg, n_rows);
        let table = EngramTable::from_raw_for_test(&cfg, data, GgmlType::F32).unwrap();

        let cases: Vec<(Vec<u32>, Vec<usize>, Vec<u32>)> = vec![
            // pos=0: both history n-grams are padded with pad token id
            (vec![0], vec![0], vec![]),
            // pos=1: s=1 uses prev_tokens, s=2 is padded
            (vec![0], vec![1], vec![1]),
            // pos=1 with no previous token available -> both padded
            (vec![0], vec![1], vec![]),
            // pos>=2 with a two-token previous context
            (vec![2], vec![2], vec![0, 1]),
            // dead token (mapped id -1): valid = 0, hash uses pad for toks[0]
            (vec![3], vec![2], vec![0, 1]),
            // out-of-range token id -> dead
            (vec![99], vec![2], vec![4, 5]),
            // multi-token batch: history within tokens + prev_tokens fallback
            (vec![1, 2], vec![2, 3], vec![3, 4]),
            (vec![0, 1, 2], vec![10, 11, 12], vec![2, 3]),
        ];

        for (tokens, positions, prev) in cases {
            let got = table.fetch_sync(&tokens, &positions, &prev).unwrap();
            assert_eq!(got.rows_f32.len(), 1);
            assert_eq!(got.valid_f32.len(), 1);
            let expected = expected_rows(&cfg, &tokens, &positions, &prev);
            let n_cols = cfg.engram_n_cols();
            let head_dim = cfg.engram_head_dim;
            assert_eq!(got.valid_f32[0].len(), tokens.len() * n_cols);
            for (i, (row_ids, valid)) in expected.iter().enumerate() {
                for col in 0..n_cols {
                    assert_eq!(
                        got.valid_f32[0][i * n_cols + col],
                        valid[col],
                        "valid mismatch token {i} col {col} tokens={tokens:?}"
                    );
                    let row_id = row_ids[col] as usize;
                    let base = (i * n_cols + col) * head_dim;
                    let expect_val = (row_id + 1) as f32;
                    for d in 0..head_dim {
                        assert_eq!(
                            got.rows_f32[0][base + d], expect_val,
                            "row value mismatch token {i} col {col} dim {d} (row {row_id})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn prefetch_async_equals_sync_and_cache_hits() {
        let cfg = base_cfg();
        let data = f32_table(&cfg, 100);
        let table = EngramTable::from_raw_for_test(&cfg, data, GgmlType::F32).unwrap();
        let tokens = vec![0u32, 1, 2, 3];
        let positions = vec![0usize, 1, 2, 3];
        let prev = vec![4u32, 5];

        // Cache starts empty: all (token, col) lookups are cache accesses.
        let sync1 = table.fetch_sync(&tokens, &positions, &prev).unwrap();
        let (hits0, misses0) = table.cache_stats();
        // 4 tokens * 2 n_cols = 8 row lookups; repeated row ids may hit.
        assert_eq!(hits0 + misses0, 8);

        // Same batch again should be served from the hot cache.
        let sync2 = table.fetch_sync(&tokens, &positions, &prev).unwrap();
        assert_eq!(sync1, sync2);
        let (hits1, misses1) = table.cache_stats();
        assert!(hits1 >= hits0 + 8, "expected cache hits, got hits={hits1} misses={misses1}");
        assert_eq!(misses1, misses0, "second fetch should not miss");

        // Async prefetch must produce identical batches to sync fetch.
        let async_batch = table
            .prefetch_async(&tokens, &positions, &prev)
            .wait()
            .unwrap();
        assert_eq!(async_batch, sync1);

        // A second async request also matches and exercises worker reuse.
        let async_batch2 = table
            .prefetch_async(&[2, 3], &[5, 6], &[0, 1, 4])
            .wait()
            .unwrap();
        let sync3 = table.fetch_sync(&[2, 3], &[5, 6], &[0, 1, 4]).unwrap();
        assert_eq!(async_batch2, sync3);

        // Invalid positions length propagates an error through wait().
        let err = table.prefetch_async(&[0, 1], &[0], &[]).wait();
        assert!(err.is_err());
        assert!(table.fetch_sync(&[0, 1], &[0], &[]).is_err());
    }

    #[test]
    fn wait_module_matches_sync_in_any_order_and_detaches_on_drop() {
        let mut cfg = base_cfg();
        cfg.engram_layers = vec![0, 1, 2, 3];
        cfg.engram_multipliers = vec![3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];
        cfg.engram_head_offsets = vec![0, 10, 0, 10, 0, 10, 0, 10];
        cfg.engram_head_vocab_sizes = vec![97, 89, 96, 88, 95, 87, 94, 86];
        let n_rows = 100;
        let data = f32_table(&cfg, n_rows);
        let table = EngramTable::from_raw_for_test(&cfg, data, GgmlType::F32).unwrap();

        let tokens = vec![1u32, 2, 3, 4, 5];
        let positions = vec![3usize, 4, 5, 6, 7];
        let prev = vec![0u32, 1, 2];
        let sync = table.fetch_sync(&tokens, &positions, &prev).unwrap();

        // Out-of-order per-module waits return bit-identical data to sync.
        let mut handle = table.prefetch_async(&tokens, &positions, &prev);
        for &m in &[2usize, 0, 3, 1] {
            let md = handle.wait_module(m).unwrap();
            assert_eq!(md.rows_f32, sync.rows_f32[m]);
            assert_eq!(md.valid_f32, sync.valid_f32[m]);
        }
        assert!(handle.wait_module(4).is_err());

        // wait() still returns the complete batch identically.
        let full = table
            .prefetch_async(&tokens, &positions, &prev)
            .wait()
            .unwrap();
        assert_eq!(full, sync);

        // Dropping a handle early must detach cleanly and leave the worker
        // usable for subsequent requests.
        {
            let h = table.prefetch_async(&tokens, &positions, &prev);
            drop(h);
        }
        let after = table
            .prefetch_async(&tokens, &positions, &prev)
            .wait()
            .unwrap();
        assert_eq!(after, sync);

        // Per-module error propagation (invalid positions length).
        let mut bad = table.prefetch_async(&[1, 2], &[0], &[]);
        assert!(bad.wait_module(0).is_err());
        assert!(table.prefetch_async(&[1, 2], &[0], &[]).wait().is_err());
    }

    #[test]
    fn iq4_nl_table_fetch_matches_direct_dequant() {
        let mut cfg = base_cfg();
        cfg.engram_ngram_size = 2;
        cfg.engram_heads_per_ngram = 2;
        cfg.engram_multipliers = vec![11, 13];
        cfg.engram_head_offsets = vec![0, 0];
        cfg.engram_head_vocab_sizes = vec![16, 16];
        // 16 rows of 96 IQ4_NL elements = 3 blocks * 18 bytes = 54 bytes.
        let row_bytes = 54usize;
        let mut data = vec![0u8; 16 * row_bytes];
        let mut state: u32 = 0x1234_5678;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for r in 0..16 {
            for b in 0..3 {
                let off = r * row_bytes + b * 18;
                let d = half::f16::from_f32(0.01 * (1 + (r % 7)) as f32).to_bits();
                data[off..off + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    data[off + 2 + j] = (next() & 0xFF) as u8;
                }
            }
        }
        let table = EngramTable::from_raw_for_test(&cfg, data.clone(), GgmlType::Iq4Nl).unwrap();
        let tokens = vec![0u32, 3];
        let positions = vec![0usize, 2];
        let prev = vec![1u32, 2];
        let batch = table.fetch_sync(&tokens, &positions, &prev).unwrap();
        let expected = expected_rows(&cfg, &tokens, &positions, &prev);
        for (i, (ids, _valid)) in expected.iter().enumerate() {
            for (col, &row_id) in ids.iter().enumerate() {
                let mut deq = vec![0.0f32; cfg.engram_head_dim];
                dequant_iq4_nl_row(
                    &data[row_id as usize * row_bytes..(row_id as usize + 1) * row_bytes],
                    &mut deq,
                )
                .unwrap();
                let base = (i * cfg.engram_n_cols() + col) * cfg.engram_head_dim;
                assert_eq!(
                    &batch.rows_f32[0][base..base + cfg.engram_head_dim],
                    deq.as_slice()
                );
            }
        }
    }
}

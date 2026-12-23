//! Hybrid KV cache manager for Muse Glimmer 1.5.
//!
//! * SWA layers (`swa_pattern[il] == true`, i.e. `il % 4 != 3`) use FP16 ring
//!   buffers of shape `[swa_window, n_head_kv, head_dim]` for both K and V.
//! * Global layers (`swa_pattern[il] == false`, i.e. `il % 4 == 3`) use either
//!   FP16 `[max_ctx, n_head_kv, head_dim]` or Q4_1
//!   `[max_ctx, n_head_kv, head_dim / 32 * 20]` byte buffers for K and V.
//!
//! Multi-slot mode (`new_paged`) stores each SWA ring per slot and shares ONE
//! unified physical page pool across slots for Global layers.

use anyhow::{bail, ensure, Result};

use crate::cuda_ffi::{CudaStream, DeviceBuf};
use crate::types::{KvDtype, ModelConfig};

/// Default token page size for multi-slot unified Global KV paging.
pub const KV_PAGE_SIZE: usize = 256;

/// Choose a page size that matches the context length class (large contexts
/// use 256-token pages; tiny test models use 16- or 1-token pages).
pub fn default_kv_page_size(max_ctx: usize) -> usize {
    if max_ctx >= 256 {
        256
    } else if max_ctx >= 16 {
        16
    } else {
        1
    }
}

/// Host-RAM snapshot of the active target KV cache prefix.
#[derive(Debug, Clone)]
pub struct HybridKvSnapshot {
    /// Number of sequence positions captured.
    pub pos: usize,
    /// Per-layer K bytes (active prefix of the layer cache, offset 0).
    pub k_layers: Vec<Vec<u8>>,
    /// Per-layer V bytes (active prefix of the layer cache, offset 0).
    pub v_layers: Vec<Vec<u8>>,
}

impl HybridKvSnapshot {
    /// Total host bytes held by this snapshot (K + V across all layers).
    pub fn byte_size(&self) -> usize {
        self.k_layers
            .iter()
            .chain(self.v_layers.iter())
            .map(|v| v.len())
            .sum()
    }
}

/// KV cache storage for a single transformer layer.
pub struct LayerKvCache {
    /// True for sliding-window attention layers (ring buffer, FP16).
    pub is_swa: bool,
    /// Number of key/value heads (GQA).
    pub n_head_kv: usize,
    /// Per-head feature dimension.
    pub head_dim: usize,
    /// Number of token slots: `swa_window` for SWA layers, `max_ctx` for
    /// Global layers.
    pub capacity: usize,
    /// Dtype of the Global cache. SWA layers always store FP16.
    pub dtype: KvDtype,
    /// FP16 K cache (SWA ring or FP16 Global).
    pub k_f16: Option<DeviceBuf>,
    /// FP16 V cache (SWA ring or FP16 Global).
    pub v_f16: Option<DeviceBuf>,
    /// Q4_1 K cache (Q4_1 Global only).
    pub k_q4_1: Option<DeviceBuf>,
    /// Q4_1 V cache (Q4_1 Global only).
    pub v_q4_1: Option<DeviceBuf>,
}

impl LayerKvCache {
    fn new_swa_slots(cfg: &ModelConfig, swa_headroom: usize, n_slots: usize) -> Result<Self> {
        // Extra ring headroom allows full multi-token prefill chunks (up to
        // the configured micro-batch size) past `swa_window` without
        // overwriting keys still needed by earlier queries in the same chunk.
        let swa = cfg.swa_window.max(1);
        let extra = swa_headroom.min(cfg.max_ctx);
        let capacity = if cfg.max_ctx > swa {
            swa.saturating_add(extra).min(cfg.max_ctx)
        } else {
            cfg.max_ctx.max(swa)
        };
        let bytes = n_slots
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(cfg.n_head_kv))
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("SWA KV cache size overflow"))?;
        Ok(Self {
            is_swa: true,
            n_head_kv: cfg.n_head_kv,
            head_dim: cfg.head_dim,
            capacity,
            dtype: KvDtype::F16,
            k_f16: Some(DeviceBuf::alloc(bytes)?),
            v_f16: Some(DeviceBuf::alloc(bytes)?),
            k_q4_1: None,
            v_q4_1: None,
        })
    }

    fn new_global_rows(cfg: &ModelConfig, capacity: usize) -> Result<Self> {
        if capacity == 0 {
            bail!("capacity must be > 0 for Global KV cache");
        }
        match cfg.global_kv_dtype {
            KvDtype::F16 => {
                let bytes = capacity
                    .checked_mul(cfg.n_head_kv)
                    .and_then(|v| v.checked_mul(cfg.head_dim))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| anyhow::anyhow!("Global FP16 KV cache size overflow"))?;
                Ok(Self {
                    is_swa: false,
                    n_head_kv: cfg.n_head_kv,
                    head_dim: cfg.head_dim,
                    capacity,
                    dtype: KvDtype::F16,
                    k_f16: Some(DeviceBuf::alloc(bytes)?),
                    v_f16: Some(DeviceBuf::alloc(bytes)?),
                    k_q4_1: None,
                    v_q4_1: None,
                })
            }
            KvDtype::Q4_1 => {
                if cfg.head_dim % 32 != 0 {
                    bail!(
                        "Q4_1 Global KV cache requires head_dim divisible by 32, got {}",
                        cfg.head_dim
                    );
                }
                let bytes = capacity
                    .checked_mul(cfg.n_head_kv)
                    .and_then(|v| v.checked_mul(cfg.head_dim / 32))
                    .and_then(|v| v.checked_mul(20))
                    .ok_or_else(|| anyhow::anyhow!("Global Q4_1 KV cache size overflow"))?;
                Ok(Self {
                    is_swa: false,
                    n_head_kv: cfg.n_head_kv,
                    head_dim: cfg.head_dim,
                    capacity,
                    dtype: KvDtype::Q4_1,
                    k_f16: None,
                    v_f16: None,
                    k_q4_1: Some(DeviceBuf::alloc(bytes)?),
                    v_q4_1: Some(DeviceBuf::alloc(bytes)?),
                })
            }
        }
    }

    /// Whether this layer's cache is stored as Q4_1.
    pub fn is_q4_1(&self) -> bool {
        self.k_q4_1.is_some()
    }

    /// Bytes per token position for one of K or V in this layer.
    pub fn row_bytes(&self) -> usize {
        match self.dtype {
            KvDtype::F16 => self
                .n_head_kv
                .saturating_mul(self.head_dim)
                .saturating_mul(2),
            KvDtype::Q4_1 => self
                .n_head_kv
                .saturating_mul(self.head_dim / 32)
                .saturating_mul(20),
        }
    }

    /// Allocated bytes for this layer's K and V buffers.
    pub fn vram_bytes(&self) -> usize {
        let mut total = 0usize;
        for buf in [
            self.k_f16.as_ref(),
            self.v_f16.as_ref(),
            self.k_q4_1.as_ref(),
            self.v_q4_1.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            total += buf.bytes();
        }
        total
    }

    /// Zero all KV buffers on `stream`. Because a zeroed K/V cache contains
    /// zeros and masks out positions beyond the current sequence, positions
    /// are tracked separately by the model.
    pub fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        if let Some(buf) = self.k_f16.as_mut() {
            buf.zero_on(stream.raw())?;
        }
        if let Some(buf) = self.v_f16.as_mut() {
            buf.zero_on(stream.raw())?;
        }
        if let Some(buf) = self.k_q4_1.as_mut() {
            buf.zero_on(stream.raw())?;
        }
        if let Some(buf) = self.v_q4_1.as_mut() {
            buf.zero_on(stream.raw())?;
        }
        Ok(())
    }
}

/// All `n_layer` per-layer KV caches for the hybrid 3:1 SWA/Global pattern.
pub struct HybridKvCache {
    layers: Vec<LayerKvCache>,
    max_ctx: usize,
    paged: bool,
    n_slots: usize,
    page_size: usize,
    n_phys_pages: usize,
    max_pages_per_slot: usize,
    free_pages: Vec<i32>,
    slot_pages: Vec<Vec<i32>>,
    host_page_tables: Vec<i32>,
    dev_page_tables: DeviceBuf,
    page_tables_dirty: bool,
}

impl HybridKvCache {
    /// Backwards-compatible constructor: uses `1024.min(max_ctx)` tokens of
    /// SWA ring headroom.
    pub fn new(cfg: &ModelConfig) -> Result<Self> {
        let headroom = 1024usize.min(cfg.max_ctx);
        Self::new_with_headroom(cfg, headroom)
    }

    /// Construct all layer caches using an explicit SWA ring headroom (the
    /// configured prefill micro-batch size). SWA capacity is
    /// `(swa_window + headroom).min(max_ctx)` when `max_ctx > swa_window`.
    pub fn new_with_headroom(cfg: &ModelConfig, swa_headroom: usize) -> Result<Self> {
        if cfg.max_ctx == 0 {
            bail!("max_ctx must be > 0 for Global KV cache");
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let is_swa = if il < cfg.swa_pattern.len() {
                cfg.swa_pattern[il]
            } else {
                il % 4 != 3
            };
            let layer = if is_swa {
                LayerKvCache::new_swa_slots(cfg, swa_headroom, 1)?
            } else {
                LayerKvCache::new_global_rows(cfg, cfg.max_ctx)?
            };
            layers.push(layer);
        }
        Ok(Self {
            layers,
            max_ctx: cfg.max_ctx,
            paged: false,
            n_slots: 1,
            page_size: 0,
            n_phys_pages: 0,
            max_pages_per_slot: 0,
            free_pages: Vec::new(),
            slot_pages: vec![Vec::new()],
            host_page_tables: Vec::new(),
            dev_page_tables: DeviceBuf::alloc(0)?,
            page_tables_dirty: false,
        })
    }

    /// Multi-slot unified paged constructor. SWA rings are replicated per
    /// slot while Global layers share one paged physical KV pool of
    /// `ceil(max_ctx / page_size)` pages.
    pub fn new_paged(
        cfg: &ModelConfig,
        swa_headroom: usize,
        n_slots: usize,
        page_size: usize,
    ) -> Result<Self> {
        ensure!(n_slots >= 1, "n_slots must be >= 1, got {n_slots}");
        ensure!(page_size >= 1, "page_size must be >= 1, got {page_size}");
        ensure!(cfg.max_ctx > 0, "max_ctx must be > 0 for paged KV cache");
        let n_phys_pages = cfg.max_ctx.div_ceil(page_size);
        let max_pages_per_slot = n_phys_pages;
        let pool_rows = n_phys_pages
            .checked_mul(page_size)
            .ok_or_else(|| anyhow::anyhow!("paged Global KV pool size overflow"))?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let is_swa = if il < cfg.swa_pattern.len() {
                cfg.swa_pattern[il]
            } else {
                il % 4 != 3
            };
            let layer = if is_swa {
                LayerKvCache::new_swa_slots(cfg, swa_headroom, n_slots)?
            } else {
                LayerKvCache::new_global_rows(cfg, pool_rows)?
            };
            layers.push(layer);
        }
        let free_pages: Vec<i32> = (0..n_phys_pages as i32).rev().collect();
        let slot_pages = vec![Vec::new(); n_slots];
        let table_entries = n_slots
            .checked_mul(max_pages_per_slot)
            .ok_or_else(|| anyhow::anyhow!("page table size overflow"))?;
        let host_page_tables = vec![-1i32; table_entries];
        let dev_page_tables = DeviceBuf::alloc(
            table_entries
                .checked_mul(4)
                .ok_or_else(|| anyhow::anyhow!("page table byte size overflow"))?,
        )?;
        Ok(Self {
            layers,
            max_ctx: cfg.max_ctx,
            paged: true,
            n_slots,
            page_size,
            n_phys_pages,
            max_pages_per_slot,
            free_pages,
            slot_pages,
            host_page_tables,
            dev_page_tables,
            page_tables_dirty: true,
        })
    }

    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    pub fn is_paged(&self) -> bool {
        self.paged || self.n_slots > 1
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn n_phys_pages(&self) -> usize {
        self.n_phys_pages
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn max_pages_per_slot(&self) -> usize {
        self.max_pages_per_slot
    }

    pub fn dev_page_tables(&self) -> &DeviceBuf {
        &self.dev_page_tables
    }

    pub fn slot_page_count(&self, slot: usize) -> usize {
        self.slot_pages.get(slot).map(|p| p.len()).unwrap_or(0)
    }

    /// Ensure `slot` owns at least `required_tokens.div_ceil(page_size)`
    /// Global pages. Returns `Ok(false)` and rolls back cleanly when the
    /// shared pool lacks enough free pages.
    pub fn ensure_slot_pages(&mut self, slot: usize, required_tokens: usize) -> Result<bool> {
        ensure!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
        if !self.paged {
            return Ok(required_tokens <= self.max_ctx);
        }
        let need_pages = required_tokens.div_ceil(self.page_size);
        if need_pages > self.max_pages_per_slot {
            return Ok(false);
        }
        let have = self.slot_pages[slot].len();
        if need_pages <= have {
            return Ok(true);
        }
        let need = need_pages - have;
        if self.free_pages.len() < need {
            return Ok(false);
        }
        let mut added = Vec::with_capacity(need);
        for _ in 0..need {
            let p = self.free_pages.pop().unwrap();
            added.push(p);
        }
        let table_base = slot * self.max_pages_per_slot;
        for (i, &phys) in added.iter().enumerate() {
            let lp = have + i;
            self.slot_pages[slot].push(phys);
            self.host_page_tables[table_base + lp] = phys;
        }
        self.page_tables_dirty = true;
        Ok(true)
    }

    /// Release pages beyond `keep_tokens.div_ceil(page_size)` for `slot`.
    pub fn truncate_slot_pages(&mut self, slot: usize, keep_tokens: usize) {
        if !self.paged {
            return;
        }
        if slot >= self.n_slots {
            return;
        }
        let keep_pages = if self.page_size > 0 {
            keep_tokens.div_ceil(self.page_size)
        } else {
            0
        };
        let have = self.slot_pages[slot].len();
        if keep_pages >= have {
            return;
        }
        let removed: Vec<i32> = self.slot_pages[slot].drain(keep_pages..).collect();
        let table_base = slot * self.max_pages_per_slot;
        for (i, _) in removed.iter().enumerate() {
            self.host_page_tables[table_base + keep_pages + i] = -1;
        }
        for &p in &removed {
            self.free_pages.push(p);
        }
        if !removed.is_empty() {
            self.page_tables_dirty = true;
        }
    }

    /// Free all Global pages belonging to `slot`.
    pub fn free_slot(&mut self, slot: usize) {
        self.truncate_slot_pages(slot, 0);
    }

    /// Upload the host page table to device if it changed.
    pub fn sync_page_tables(&mut self, stream: &CudaStream) -> Result<()> {
        if !self.paged || !self.page_tables_dirty {
            return Ok(());
        }
        self.dev_page_tables.copy_from_host_on(
            bytemuck::cast_slice(&self.host_page_tables),
            stream.raw(),
        )?;
        self.page_tables_dirty = false;
        Ok(())
    }

    /// Reset a single slot: frees its Global pages and clears its page table
    /// entries. Physical pages need not be zeroed because causal masking and
    /// write-before-read guarantee stale values are never observed.
    pub fn reset_slot(&mut self, slot: usize, stream: &CudaStream) -> Result<()> {
        ensure!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
        if !self.paged {
            return self.reset(stream);
        }
        self.free_slot(slot);
        self.sync_page_tables(stream)?;
        Ok(())
    }

    /// Zero every layer's cache buffers on `stream` and reset the page
    /// allocator state.
    pub fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        for layer in self.layers.iter_mut() {
            layer.reset(stream)?;
        }
        if self.paged {
            self.free_pages = (0..self.n_phys_pages as i32).rev().collect();
            for pages in self.slot_pages.iter_mut() {
                pages.clear();
            }
            self.host_page_tables.fill(-1);
            self.page_tables_dirty = true;
        }
        Ok(())
    }

    /// Total allocated VRAM for all KV caches (including paged Global pool and
    /// page-table buffer).
    pub fn vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.vram_bytes()).sum::<usize>()
            + self.dev_page_tables.bytes()
    }

    /// Snapshot one slot's active prefix (`active_pos` tokens) to host RAM.
    /// SWA copies the per-slot ring slice; paged Global gathers mapped
    /// physical pages into contiguous logical order.
    pub fn snapshot_slot(
        &self,
        slot: usize,
        active_pos: usize,
        stream: &CudaStream,
    ) -> Result<HybridKvSnapshot> {
        ensure!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
        let mut k_layers = Vec::with_capacity(self.layers.len());
        let mut v_layers = Vec::with_capacity(self.layers.len());
        for (il, layer) in self.layers.iter().enumerate() {
            let row_bytes = layer.row_bytes();
            let (k_buf, v_buf) = match layer.dtype {
                KvDtype::F16 => (layer.k_f16.as_ref(), layer.v_f16.as_ref()),
                KvDtype::Q4_1 => (layer.k_q4_1.as_ref(), layer.v_q4_1.as_ref()),
            };
            let k_buf = k_buf.ok_or_else(|| anyhow::anyhow!("missing K cache layer {il}"))?;
            let v_buf = v_buf.ok_or_else(|| anyhow::anyhow!("missing V cache layer {il}"))?;

            if layer.is_swa {
                let slots = active_pos.min(layer.capacity);
                let bytes = slots
                    .checked_mul(row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("SWA snapshot size overflow at layer {il}"))?;
                let dev_off = slot
                    .checked_mul(layer.capacity)
                    .and_then(|v| v.checked_mul(row_bytes))
                    .ok_or_else(|| anyhow::anyhow!("SWA slot offset overflow at layer {il}"))?;
                ensure!(
                    dev_off + bytes <= k_buf.bytes() && dev_off + bytes <= v_buf.bytes(),
                    "layer {il}: SWA snapshot {bytes} bytes at {dev_off} exceeds cache buffer"
                );
                let mut k_host = vec![0u8; bytes];
                let mut v_host = vec![0u8; bytes];
                if bytes > 0 {
                    k_buf.copy_to_host_at_on(dev_off, &mut k_host, stream.raw())?;
                    v_buf.copy_to_host_at_on(dev_off, &mut v_host, stream.raw())?;
                }
                k_layers.push(k_host);
                v_layers.push(v_host);
            } else if self.paged {
                let tokens = active_pos.min(self.max_ctx);
                let bytes = tokens
                    .checked_mul(row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("paged snapshot size overflow at layer {il}"))?;
                let mut k_host = vec![0u8; bytes];
                let mut v_host = vec![0u8; bytes];
                let mut remaining = tokens;
                let mut lp = 0usize;
                while remaining > 0 {
                    let chunk_tokens = remaining.min(self.page_size);
                    let chunk_bytes = chunk_tokens
                        .checked_mul(row_bytes)
                        .ok_or_else(|| anyhow::anyhow!("page chunk size overflow at layer {il}"))?;
                    let phys = *self.slot_pages[slot].get(lp).ok_or_else(|| {
                        anyhow::anyhow!(
                            "layer {il}: slot {slot} missing logical page {lp} (pos={active_pos})"
                        )
                    })?;
                    ensure!(
                        phys >= 0 && (phys as usize) < self.n_phys_pages,
                        "layer {il}: invalid physical page {phys} for slot {slot}"
                    );
                    let dev_off = (phys as usize)
                        .checked_mul(self.page_size)
                        .and_then(|v| v.checked_mul(row_bytes))
                        .ok_or_else(|| anyhow::anyhow!("physical page offset overflow at layer {il}"))?;
                    let host_off = lp
                        .checked_mul(self.page_size)
                        .and_then(|v| v.checked_mul(row_bytes))
                        .ok_or_else(|| anyhow::anyhow!("host page offset overflow at layer {il}"))?;
                    k_buf.copy_to_host_at_on(
                        dev_off,
                        &mut k_host[host_off..host_off + chunk_bytes],
                        stream.raw(),
                    )?;
                    v_buf.copy_to_host_at_on(
                        dev_off,
                        &mut v_host[host_off..host_off + chunk_bytes],
                        stream.raw(),
                    )?;
                    remaining -= chunk_tokens;
                    lp += 1;
                }
                k_layers.push(k_host);
                v_layers.push(v_host);
            } else {
                ensure!(slot == 0, "non-paged snapshot only supports slot 0");
                let slots = active_pos.min(layer.capacity);
                let bytes = slots
                    .checked_mul(row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("KV snapshot size overflow at layer {il}"))?;
                ensure!(
                    bytes <= k_buf.bytes() && bytes <= v_buf.bytes(),
                    "layer {il}: snapshot prefix {bytes} bytes exceeds cache buffer"
                );
                let mut k_host = vec![0u8; bytes];
                let mut v_host = vec![0u8; bytes];
                if bytes > 0 {
                    k_buf.copy_to_host_on(&mut k_host, stream.raw())?;
                    v_buf.copy_to_host_on(&mut v_host, stream.raw())?;
                }
                k_layers.push(k_host);
                v_layers.push(v_host);
            }
        }
        stream.sync()?;
        Ok(HybridKvSnapshot {
            pos: active_pos,
            k_layers,
            v_layers,
        })
    }

    /// Snapshot slot 0's active prefix (backwards-compatible entry point).
    pub fn snapshot_active(
        &self,
        active_pos: usize,
        stream: &CudaStream,
    ) -> Result<HybridKvSnapshot> {
        self.snapshot_slot(0, active_pos, stream)
    }

    /// Restore `snap` into `slot`. Returns `Ok(false)` if the shared Global
    /// page pool cannot supply enough pages for `snap.pos`.
    pub fn restore_slot_snapshot(
        &mut self,
        slot: usize,
        snap: &HybridKvSnapshot,
        stream: &CudaStream,
    ) -> Result<bool> {
        ensure!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
        ensure!(
            snap.k_layers.len() == self.layers.len() && snap.v_layers.len() == self.layers.len(),
            "KV snapshot layer count mismatch: expected {}, got K={} V={}",
            self.layers.len(),
            snap.k_layers.len(),
            snap.v_layers.len()
        );
        let target_pos = snap.pos.min(self.max_ctx);
        for (il, layer) in self.layers.iter().enumerate() {
            let row_bytes = layer.row_bytes();
            let expected = if layer.is_swa {
                snap.pos
                    .min(layer.capacity)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("SWA restore size overflow at layer {il}"))?
            } else if self.paged {
                target_pos
                    .checked_mul(row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("paged restore size overflow at layer {il}"))?
            } else {
                snap.pos
                    .min(layer.capacity)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("KV restore size overflow at layer {il}"))?
            };
            ensure!(
                snap.k_layers[il].len() == expected && snap.v_layers[il].len() == expected,
                "layer {il}: snapshot bytes K={} V={} do not match expected {expected}",
                snap.k_layers[il].len(),
                snap.v_layers[il].len()
            );
        }

        if self.paged {
            let needed_tokens = target_pos;
            if !self.ensure_slot_pages(slot, needed_tokens)? {
                return Ok(false);
            }
            self.truncate_slot_pages(slot, needed_tokens);
        } else {
            ensure!(slot == 0, "non-paged restore only supports slot 0");
        }

        for (il, layer) in self.layers.iter_mut().enumerate() {
            let row_bytes = layer.row_bytes();
            let k_bytes = &snap.k_layers[il];
            let v_bytes = &snap.v_layers[il];
            let (k_buf, v_buf) = match layer.dtype {
                KvDtype::F16 => (layer.k_f16.as_mut(), layer.v_f16.as_mut()),
                KvDtype::Q4_1 => (layer.k_q4_1.as_mut(), layer.v_q4_1.as_mut()),
            };
            let k_buf = k_buf.ok_or_else(|| anyhow::anyhow!("missing K cache layer {il}"))?;
            let v_buf = v_buf.ok_or_else(|| anyhow::anyhow!("missing V cache layer {il}"))?;
            if layer.is_swa {
                let dev_off = slot
                    .checked_mul(layer.capacity)
                    .and_then(|v| v.checked_mul(row_bytes))
                    .ok_or_else(|| anyhow::anyhow!("SWA slot offset overflow at layer {il}"))?;
                ensure!(
                    k_bytes.len() <= layer.capacity.saturating_mul(row_bytes),
                    "layer {il}: SWA restore bytes {} exceed capacity",
                    k_bytes.len()
                );
                k_buf.copy_from_host_at_on(dev_off, k_bytes, stream.raw())?;
                v_buf.copy_from_host_at_on(dev_off, v_bytes, stream.raw())?;
            } else if self.paged {
                let mut remaining = target_pos;
                let mut lp = 0usize;
                while remaining > 0 {
                    let chunk_tokens = remaining.min(self.page_size);
                    let chunk_bytes = chunk_tokens * row_bytes;
                    let phys = self.slot_pages[slot][lp] as usize;
                    let dev_off = phys * self.page_size * row_bytes;
                    let host_off = lp * self.page_size * row_bytes;
                    k_buf.copy_from_host_at_on(
                        dev_off,
                        &k_bytes[host_off..host_off + chunk_bytes],
                        stream.raw(),
                    )?;
                    v_buf.copy_from_host_at_on(
                        dev_off,
                        &v_bytes[host_off..host_off + chunk_bytes],
                        stream.raw(),
                    )?;
                    remaining -= chunk_tokens;
                    lp += 1;
                }
            } else {
                k_buf.copy_from_host_at_on(0, k_bytes, stream.raw())?;
                v_buf.copy_from_host_at_on(0, v_bytes, stream.raw())?;
            }
        }
        self.sync_page_tables(stream)?;
        stream.sync()?;
        Ok(true)
    }

    /// Restore a snapshot into slot 0 (backwards-compatible entry point).
    pub fn restore_snapshot(
        &mut self,
        snap: &HybridKvSnapshot,
        stream: &CudaStream,
    ) -> Result<()> {
        let ok = self.restore_slot_snapshot(0, snap, stream)?;
        if !ok {
            bail!("restore_snapshot: not enough free KV pages");
        }
        Ok(())
    }

    pub fn layer(&self, il: usize) -> &LayerKvCache {
        &self.layers[il]
    }

    pub fn layer_mut(&mut self, il: usize) -> &mut LayerKvCache {
        &mut self.layers[il]
    }

    /// Borrow a layer cache mutably together with the immutable device page
    /// table in one split borrow (used by paged forward kernels).
    pub fn layer_mut_and_page_tables(&mut self, il: usize) -> (&mut LayerKvCache, &DeviceBuf) {
        (&mut self.layers[il], &self.dev_page_tables)
    }

    /// Borrow a layer cache immutably together with the device page table.
    pub fn layer_and_page_tables(&self, il: usize) -> (&LayerKvCache, &DeviceBuf) {
        (&self.layers[il], &self.dev_page_tables)
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

//! Hybrid KV cache manager for Muse Glimmer 1.5.
//!
//! * SWA layers (`swa_pattern[il] == true`, i.e. `il % 4 != 3`) use FP16 ring
//!   buffers of shape `[swa_window, n_head_kv, head_dim]` for both K and V.
//! * Global layers (`swa_pattern[il] == false`, i.e. `il % 4 == 3`) use either
//!   FP16 `[max_ctx, n_head_kv, head_dim]` or Q4_1
//!   `[max_ctx, n_head_kv, head_dim / 32 * 20]` byte buffers for K and V.

use anyhow::{bail, ensure, Result};

use crate::cuda_ffi::{DeviceBuf, CudaStream};
use crate::types::{KvDtype, ModelConfig};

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
    fn new_swa(cfg: &ModelConfig, swa_headroom: usize) -> Result<Self> {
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
        let bytes = capacity
            .checked_mul(cfg.n_head_kv)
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

    fn new_global(cfg: &ModelConfig) -> Result<Self> {
        if cfg.max_ctx == 0 {
            bail!("max_ctx must be > 0 for Global KV cache");
        }
        let capacity = cfg.max_ctx;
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
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let is_swa = if il < cfg.swa_pattern.len() {
                cfg.swa_pattern[il]
            } else {
                il % 4 != 3
            };
            let layer = if is_swa {
                LayerKvCache::new_swa(cfg, swa_headroom)?
            } else {
                LayerKvCache::new_global(cfg)?
            };
            layers.push(layer);
        }
        Ok(Self { layers })
    }

    /// Zero every layer's cache buffers on `stream`.
    pub fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        for layer in self.layers.iter_mut() {
            layer.reset(stream)?;
        }
        Ok(())
    }

    /// Total allocated VRAM for all KV caches.
    pub fn vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.vram_bytes()).sum()
    }

    /// Snapshot each layer's active prefix (`min(active_pos, capacity)` slots)
    /// from device to host RAM. Synchronizes `stream` before returning.
    pub fn snapshot_active(
        &self,
        active_pos: usize,
        stream: &CudaStream,
    ) -> Result<HybridKvSnapshot> {
        let mut k_layers = Vec::with_capacity(self.layers.len());
        let mut v_layers = Vec::with_capacity(self.layers.len());
        for (il, layer) in self.layers.iter().enumerate() {
            let slots = active_pos.min(layer.capacity);
            let bytes = slots
                .checked_mul(layer.row_bytes())
                .ok_or_else(|| anyhow::anyhow!("KV snapshot size overflow at layer {il}"))?;
            let (k_buf, v_buf) = match layer.dtype {
                KvDtype::F16 => (layer.k_f16.as_ref(), layer.v_f16.as_ref()),
                KvDtype::Q4_1 => (layer.k_q4_1.as_ref(), layer.v_q4_1.as_ref()),
            };
            let k_buf = k_buf.ok_or_else(|| anyhow::anyhow!("missing K cache layer {il}"))?;
            let v_buf = v_buf.ok_or_else(|| anyhow::anyhow!("missing V cache layer {il}"))?;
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
        stream.sync()?;
        Ok(HybridKvSnapshot {
            pos: active_pos,
            k_layers,
            v_layers,
        })
    }

    /// Restore a host-RAM snapshot back to device offset 0 for every layer and
    /// synchronize `stream`.
    pub fn restore_snapshot(
        &mut self,
        snap: &HybridKvSnapshot,
        stream: &CudaStream,
    ) -> Result<()> {
        ensure!(
            snap.k_layers.len() == self.layers.len() && snap.v_layers.len() == self.layers.len(),
            "KV snapshot layer count mismatch: expected {}, got K={} V={}",
            self.layers.len(),
            snap.k_layers.len(),
            snap.v_layers.len()
        );
        for (il, layer) in self.layers.iter_mut().enumerate() {
            let expected = snap.pos.min(layer.capacity).checked_mul(layer.row_bytes())
                .ok_or_else(|| anyhow::anyhow!("KV restore size overflow at layer {il}"))?;
            let k_bytes = &snap.k_layers[il];
            let v_bytes = &snap.v_layers[il];
            ensure!(
                k_bytes.len() == expected && v_bytes.len() == expected,
                "layer {il}: snapshot bytes K={} V={} do not match expected {expected}",
                k_bytes.len(),
                v_bytes.len()
            );
            let (k_buf, v_buf) = match layer.dtype {
                KvDtype::F16 => (layer.k_f16.as_mut(), layer.v_f16.as_mut()),
                KvDtype::Q4_1 => (layer.k_q4_1.as_mut(), layer.v_q4_1.as_mut()),
            };
            let k_buf = k_buf.ok_or_else(|| anyhow::anyhow!("missing K cache layer {il}"))?;
            let v_buf = v_buf.ok_or_else(|| anyhow::anyhow!("missing V cache layer {il}"))?;
            k_buf.copy_from_host_at_on(0, k_bytes, stream.raw())?;
            v_buf.copy_from_host_at_on(0, v_bytes, stream.raw())?;
        }
        stream.sync()?;
        Ok(())
    }

    pub fn layer(&self, il: usize) -> &LayerKvCache {
        &self.layers[il]
    }

    pub fn layer_mut(&mut self, il: usize) -> &mut LayerKvCache {
        &mut self.layers[il]
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

//! Hy4.1-flash Multimodal Vision (SigLIP2) image preprocessing and encoder.
//!
//! Mirrors llama.cpp's `tools/mtmd/models/hy-v4.cpp`,
//! `tools/mtmd/mtmd-image.cpp` (`mtmd_image_preprocessor_dyn_size` with
//! `round_half_even`) and `tools/mtmd/mtmd-subcontext.cpp`
//! (`PROJECTOR_TYPE_HY_V4_FLASH`) exactly:
//!
//! 1. Decode image bytes to RGB8.
//! 2. `smart_resize` to a multiple of `patch_size * spatial_merge` clamped to
//!    `[image_min_pixels, image_max_pixels]` (Python half-even rounding).
//! 3. Bicubic (`CatmullRom`) resize and patch extraction normalized with
//!    `(pixel / 255 - mean) / std`.
//! 4. Bilinearly interpolate the learned position embedding on the CPU
//!    (kept in host RAM, zero VRAM).
//! 5. 27-layer ViT (LayerNorm, bidirectional attention, tanh-GELU FFN),
//!    `mm.pre_norm` RMSNorm, 2x2 spatial merge conv (`mm.0`), exact-erf GELU,
//!    1x1 projection conv (`mm.2`) and per-row newline token append.
//!
//! All matrix weights are converted from their GGUF dtype (F32 / F16 / BF16 /
//! Q8_0) to FP16 on the CPU (in parallel) and uploaded to the GPU; norms,
//! biases and `v.image_newline` stay FP32 on the GPU.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use half::f16;

use crate::cuda_ffi::{self, CudaStream, DeviceBuf};
use crate::gguf::{GgufFile, MetadataValue};
use crate::types::GgmlType;

/// Default maximum number of merged image tokens (`46 * 46`), matching
/// llama.cpp's `hparams.set_default_max_tokens(46*46)` for Hy4.1-flash.
pub const DEFAULT_IMAGE_MAX_TOKENS: usize = 2116;

/// VRAM budget reserved for the vision encoder weights and scratch buffers.
pub const VISION_VRAM_RESERVE_BYTES: usize = 1200 * 1024 * 1024;

/// Vision encoder configuration parsed from `mmproj` GGUF `clip.vision.*`
/// metadata.
#[derive(Debug, Clone)]
pub struct Hy41VisionConfig {
    /// Hidden size of the ViT (default 1152).
    pub n_embd: usize,
    /// FFN intermediate size (default 4304).
    pub n_ff: usize,
    /// Number of transformer blocks (default 27).
    pub n_layer: usize,
    /// Number of attention heads (default 16).
    pub n_head: usize,
    /// Per-head dimension (default `n_embd / n_head` = 72).
    pub head_dim: usize,
    /// Patch size in pixels (default 16).
    pub patch_size: usize,
    /// Spatial merge factor (default 2; the CUDA merge kernel is 2x2 only).
    pub spatial_merge: usize,
    /// Output embedding dimension fed to the language model (default 3072).
    pub projection_dim: usize,
    /// LayerNorm epsilon for the ViT and `mm.pre_norm` RMSNorm (default 1e-5).
    pub layer_norm_eps: f32,
    /// Per-channel normalization mean (default `[0.5; 3]`).
    pub image_mean: [f32; 3],
    /// Per-channel normalization std (default `[0.5; 3]`).
    pub image_std: [f32; 3],
    /// Minimum resized pixel area (default 4096 = 4 tokens).
    pub image_min_pixels: usize,
    /// Maximum resized pixel area (default 4194304 = 4096 tokens).
    pub image_max_pixels: usize,
}

/// Encoded image embeddings ready to be spliced into the language model
/// input.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Resized image width in pixels (a multiple of `patch_size * spatial_merge`).
    pub nx: usize,
    /// Resized image height in pixels (a multiple of `patch_size * spatial_merge`).
    pub ny: usize,
    /// M-RoPE token grid width (`ow + 1`, including per-row newline token).
    pub grid_nx: usize,
    /// M-RoPE token grid height (`oh`).
    pub grid_ny: usize,
    /// Number of output embedding rows: `grid_nx * grid_ny = (ow + 1) * oh`.
    pub n_tokens: usize,
    /// Embedding width per row (`projection_dim`).
    pub out_dim: usize,
    /// Row-major IEEE FP16 embedding bits `[n_tokens, out_dim]`.
    pub embd_f16: Vec<u16>,
}

// ---------------------------------------------------------------------------
// Data-URL decoding
// ---------------------------------------------------------------------------

/// Decode a `data:image/...;base64,<payload>` URL into raw image bytes.
///
/// Whitespace/newlines inside the payload are ignored. Remote `http://` /
/// `https://` URLs and malformed base64 are rejected with a clear error.
pub fn decode_image_url_to_bytes(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        bail!("remote image URLs are not supported; pass a base64 data URL instead");
    }
    if !lower.starts_with("data:") {
        bail!("image URL must be a base64 data URL (data:image/...;base64,...)");
    }
    let rest = &trimmed[5..];
    let comma = rest
        .find(',')
        .ok_or_else(|| anyhow!("malformed data URL: missing ',' separator"))?;
    let header = &rest[..comma];
    let payload = &rest[comma + 1..];
    let header_lower = header.to_ascii_lowercase();
    if !header_lower.starts_with("image/") {
        bail!("data URL is not an image (expected 'data:image/...'): '{header}'");
    }
    if !header_lower.contains(";base64") {
        bail!("data URL must specify base64 encoding: '{header}'");
    }

    let cleaned: String = payload
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if cleaned.is_empty() {
        bail!("data URL base64 payload is empty");
    }
    let engine = base64::engine::general_purpose::STANDARD;
    match engine.decode(&cleaned) {
        Ok(bytes) => Ok(bytes),
        Err(first_err) => {
            // Tolerate missing padding by retrying without trailing '='.
            let unpadded = cleaned.trim_end_matches('=');
            let no_pad = base64::engine::general_purpose::STANDARD_NO_PAD;
            no_pad.decode(unpadded).map_err(|_| {
                anyhow!("invalid base64 image payload: {first_err}")
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Image size calculation (llama.cpp calc_size_preserved_ratio, round_half_even)
// ---------------------------------------------------------------------------

/// Round to nearest integer with ties-to-even (Python `round()` /
/// `std::nearbyint`).
fn round_half_even(x: f32) -> i64 {
    let f = x.floor();
    let frac = x - f;
    let fi = f as i64;
    if frac > 0.5 {
        fi + 1
    } else if frac < 0.5 {
        fi
    } else if fi % 2 == 0 {
        fi
    } else {
        fi + 1
    }
}

/// Compute the resized `(width, height)` for an image, preserving aspect ratio
/// and aligning to `patch_size * merge`, clamped to `[min_pixels, max_pixels]`.
///
/// Matches llama.cpp's `img_tool::calc_size_preserved_ratio` for
/// `PROJECTOR_TYPE_HY_V4_FLASH` (`round_half_even = true`), including the
/// `limit_long_edge` correction for very thin images.
pub fn calc_hy41_image_size(
    orig_w: usize,
    orig_h: usize,
    patch_size: usize,
    merge: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let factor = patch_size.saturating_mul(merge).max(1) as i64;
    let width = orig_w.max(1);
    let height = orig_h.max(1);
    let wf = width as f32;
    let hf = height as f32;
    let ff = factor as f32;

    let round_by_factor = |x: f32| -> i64 { round_half_even(x / ff) * factor };
    let ceil_by_factor = |x: f32| -> i64 { (x / ff).ceil() as i64 * factor };
    let floor_by_factor = |x: f32| -> i64 { (x / ff).floor() as i64 * factor };

    let mut w_bar = round_by_factor(wf).max(factor);
    let mut h_bar = round_by_factor(hf).max(factor);

    let max_px = max_pixels as i64;
    let min_px = min_pixels as i64;
    if max_px > 0 && h_bar.saturating_mul(w_bar) > max_px {
        let beta = ((hf * wf) / max_pixels as f32).sqrt();
        h_bar = floor_by_factor(hf / beta).max(factor);
        w_bar = floor_by_factor(wf / beta).max(factor);
    } else if min_px > 0 && h_bar.saturating_mul(w_bar) < min_px {
        let beta = (min_pixels as f32 / (hf * wf)).sqrt();
        h_bar = ceil_by_factor(hf * beta);
        w_bar = ceil_by_factor(wf * beta);
    }

    if max_px > 0 && h_bar.saturating_mul(w_bar) > max_px {
        // limit_long_edge: the short edge is at least `factor`, so a very thin
        // image can still exceed max_pixels; cut the long edge.
        if w_bar > h_bar {
            w_bar = (max_px / h_bar / factor * factor).max(factor);
        } else {
            h_bar = (max_px / w_bar / factor * factor).max(factor);
        }
    }

    (w_bar.max(1) as usize, h_bar.max(1) as usize)
}

// ---------------------------------------------------------------------------
// Position embedding interpolation (CPU)
// ---------------------------------------------------------------------------

/// Bilinearly interpolate the learned `[n_grid, n_grid, n_embd]` FP32 position
/// embedding to `[out_h, out_w, n_embd]` FP16, matching llama.cpp's
/// `hunyuanvl_pos_embd` resampling (`sx = (out_w + 0.1) / n_grid`).
///
/// Output is row-major IEEE FP16 bits in `[(y * out_w + x) * n_embd + c]`
/// order.
pub fn interpolate_pos_embd_f32(
    src: &[f32],
    n_grid: usize,
    n_embd: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<u16> {
    let needed = n_grid
        .checked_mul(n_grid)
        .and_then(|v| v.checked_mul(n_embd))
        .expect("position embedding size overflow");
    assert!(
        src.len() >= needed,
        "interpolate_pos_embd_f32: src has {} elements, need {needed} ({n_grid}x{n_grid}x{n_embd})",
        src.len()
    );
    let mut dst = vec![0u16; out_h * out_w * n_embd];
    if out_h == 0 || out_w == 0 || n_embd == 0 {
        return dst;
    }

    let sx = (out_w as f32 + 0.1) / n_grid as f32;
    let sy = (out_h as f32 + 0.1) / n_grid as f32;
    let max_idx = n_grid as i64 - 1;

    for y in 0..out_h {
        let fy = (y as f32 + 0.5) / sy - 0.5;
        let fy_floor = fy.floor() as i64;
        let y0 = fy_floor.clamp(0, max_idx) as usize;
        let y1 = (fy_floor + 1).clamp(0, max_idx) as usize;
        let wy1 = (fy - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - wy1;
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) / sx - 0.5;
            let fx_floor = fx.floor() as i64;
            let x0 = fx_floor.clamp(0, max_idx) as usize;
            let x1 = (fx_floor + 1).clamp(0, max_idx) as usize;
            let wx1 = (fx - x0 as f32).clamp(0.0, 1.0);
            let wx0 = 1.0 - wx1;

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;

            let s00 = ((y0 * n_grid + x0) * n_embd) as usize;
            let s01 = ((y0 * n_grid + x1) * n_embd) as usize;
            let s10 = ((y1 * n_grid + x0) * n_embd) as usize;
            let s11 = ((y1 * n_grid + x1) * n_embd) as usize;
            let d = (y * out_w + x) * n_embd;
            for c in 0..n_embd {
                let v = w00 * src[s00 + c]
                    + w01 * src[s01 + c]
                    + w10 * src[s10 + c]
                    + w11 * src[s11 + c];
                dst[d + c] = f16::from_f32(v).to_bits();
            }
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Patch extraction (CPU)
// ---------------------------------------------------------------------------

/// Extract normalized patches from an RGB8 image as FP16 bits.
///
/// Each patch `(py, px)` is flattened into `[c in 0..3][ky in 0..ps][kx in 0..ps]`
/// with `(pixel / 255.0 - mean[c]) / std[c]`, matching ggml `conv_2d` weight
/// layout `[KW, KH, IC, OC]`.
pub fn extract_patches_f16(
    rgb: &[u8],
    width: usize,
    height: usize,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<u16> {
    assert!(patch_size > 0, "patch_size must be positive");
    assert!(
        width % patch_size == 0 && height % patch_size == 0,
        "image {width}x{height} is not a multiple of patch_size {patch_size}"
    );
    let needed = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(3))
        .expect("image size overflow");
    assert!(
        rgb.len() >= needed,
        "extract_patches_f16: rgb has {} bytes, need {needed} ({width}x{height}x3)",
        rgb.len()
    );

    let n_px = width / patch_size;
    let n_py = height / patch_size;
    let patch_area = patch_size * patch_size;
    let patch_dim = 3 * patch_area;
    let mut out = vec![0u16; n_px * n_py * patch_dim];
    let inv255 = 1.0f32 / 255.0f32;
    let norm = |v: u8, c: usize| -> u16 {
        let f = (v as f32 * inv255 - mean[c]) / std[c];
        f16::from_f32(f).to_bits()
    };

    for py in 0..n_py {
        for px in 0..n_px {
            let base = (py * n_px + px) * patch_dim;
            for c in 0..3 {
                let cbase = base + c * patch_area;
                for ky in 0..patch_size {
                    let y = py * patch_size + ky;
                    for kx in 0..patch_size {
                        let x = px * patch_size + kx;
                        let v = rgb[(y * width + x) * 3 + c];
                        out[cbase + ky * patch_size + kx] = norm(v, c);
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GGUF metadata / tensor helpers
// ---------------------------------------------------------------------------

fn meta_usize(md: &HashMap<String, MetadataValue>, key: &str) -> Option<usize> {
    md.get(key)
        .and_then(MetadataValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn meta_f32(md: &HashMap<String, MetadataValue>, key: &str) -> Option<f32> {
    md.get(key).and_then(MetadataValue::as_f64).map(|v| v as f32)
}

fn meta_f32_arr3(
    md: &HashMap<String, MetadataValue>,
    key: &str,
    default: [f32; 3],
) -> [f32; 3] {
    let Some(arr) = md.get(key).and_then(MetadataValue::as_array) else {
        return default;
    };
    let mut out = default;
    for (i, v) in arr.iter().take(3).enumerate() {
        if let Some(x) = v.as_f64() {
            out[i] = x as f32;
        }
    }
    out
}

fn parse_vision_config(md: &HashMap<String, MetadataValue>) -> Result<Hy41VisionConfig> {
    let n_embd = meta_usize(md, "clip.vision.embedding_length").unwrap_or(1152);
    let n_ff = meta_usize(md, "clip.vision.feed_forward_length").unwrap_or(4304);
    let n_layer = meta_usize(md, "clip.vision.block_count").unwrap_or(27);
    let n_head = meta_usize(md, "clip.vision.attention.head_count").unwrap_or(16);
    let head_dim = meta_usize(md, "clip.vision.attention.head_dim")
        .unwrap_or_else(|| if n_head > 0 { n_embd / n_head } else { 0 });
    let patch_size = meta_usize(md, "clip.vision.patch_size").unwrap_or(16);
    let spatial_merge = meta_usize(md, "clip.vision.spatial_merge_size").unwrap_or(2);
    let projection_dim = meta_usize(md, "clip.vision.projection_dim").unwrap_or(3072);
    let layer_norm_eps =
        meta_f32(md, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5);
    let image_mean = meta_f32_arr3(md, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
    let image_std = meta_f32_arr3(md, "clip.vision.image_std", [0.5, 0.5, 0.5]);
    let image_min_pixels = meta_usize(md, "clip.vision.image_min_pixels").unwrap_or(4096);
    let image_max_pixels =
        meta_usize(md, "clip.vision.image_max_pixels").unwrap_or(4_194_304);

    ensure!(n_embd > 0, "clip.vision.embedding_length must be positive");
    ensure!(n_ff > 0, "clip.vision.feed_forward_length must be positive");
    ensure!(n_layer > 0, "clip.vision.block_count must be positive");
    ensure!(n_head > 0, "clip.vision.attention.head_count must be positive");
    ensure!(head_dim > 0, "clip.vision.attention.head_dim must be positive");
    ensure!(
        head_dim <= 128,
        "vision attention head_dim {head_dim} exceeds the CUDA kernel limit of 128"
    );
    ensure!(patch_size > 0, "clip.vision.patch_size must be positive");
    ensure!(
        spatial_merge == 2,
        "unsupported spatial_merge_size {spatial_merge} (only 2 is supported)"
    );
    ensure!(projection_dim > 0, "clip.vision.projection_dim must be positive");
    for c in 0..3 {
        ensure!(
            image_std[c] != 0.0,
            "clip.vision.image_std[{c}] must be non-zero"
        );
    }

    Ok(Hy41VisionConfig {
        n_embd,
        n_ff,
        n_layer,
        n_head,
        head_dim,
        patch_size,
        spatial_merge,
        projection_dim,
        layer_norm_eps,
        image_mean,
        image_std,
        image_min_pixels,
        image_max_pixels,
    })
}

/// Convert raw GGUF tensor bytes (F32 / F16 / BF16 / Q8_0) to FP16 bits.
fn convert_to_f16(bytes: &[u8], dtype: GgmlType, n_elems: usize, name: &str) -> Result<Vec<u16>> {
    if n_elems % dtype.block_size() != 0 {
        bail!(
            "tensor '{name}': {n_elems} elements not divisible by {:?} block size {}",
            dtype,
            dtype.block_size()
        );
    }
    let expected = dtype.tensor_bytes(n_elems);
    ensure!(
        bytes.len() == expected,
        "tensor '{name}': byte size mismatch ({} != {expected} for {n_elems} {dtype:?} elements)",
        bytes.len()
    );
    let mut out = vec![0u16; n_elems];
    match dtype {
        GgmlType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let v = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                *dst = f16::from_f32(v).to_bits();
            }
        }
        GgmlType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            }
        }
        GgmlType::Bf16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                let v = f32::from_bits((bits as u32) << 16);
                *dst = f16::from_f32(v).to_bits();
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let base = b * 34;
                let d = f16::from_bits(u16::from_le_bytes([bytes[base], bytes[base + 1]])).to_f32();
                for j in 0..32 {
                    let q = bytes[base + 2 + j] as i8;
                    let v = d * q as f32;
                    out[b * 32 + j] = f16::from_f32(v).to_bits();
                }
            }
        }
        other => bail!("tensor '{name}': unsupported vision weight dtype {other:?}"),
    }
    Ok(out)
}

/// Convert raw GGUF tensor bytes (F32 / F16 / BF16 / Q8_0) to FP32.
fn convert_to_f32(bytes: &[u8], dtype: GgmlType, n_elems: usize, name: &str) -> Result<Vec<f32>> {
    if n_elems % dtype.block_size() != 0 {
        bail!(
            "tensor '{name}': {n_elems} elements not divisible by {:?} block size {}",
            dtype,
            dtype.block_size()
        );
    }
    let expected = dtype.tensor_bytes(n_elems);
    ensure!(
        bytes.len() == expected,
        "tensor '{name}': byte size mismatch ({} != {expected} for {n_elems} {dtype:?} elements)",
        bytes.len()
    );
    let mut out = vec![0.0f32; n_elems];
    match dtype {
        GgmlType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                *dst = f16::from_bits(bits).to_f32();
            }
        }
        GgmlType::Bf16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                *dst = f32::from_bits((bits as u32) << 16);
            }
        }
        GgmlType::Q8_0 => {
            let n_blocks = n_elems / 32;
            for b in 0..n_blocks {
                let base = b * 34;
                let d = f16::from_bits(u16::from_le_bytes([bytes[base], bytes[base + 1]])).to_f32();
                for j in 0..32 {
                    let q = bytes[base + 2 + j] as i8;
                    out[b * 32 + j] = d * q as f32;
                }
            }
        }
        other => bail!("tensor '{name}': unsupported vision weight dtype {other:?}"),
    }
    Ok(out)
}

struct MatrixSpec {
    name: String,
    rows: usize,
    cols: usize,
}

fn convert_matrix_f16(gguf: &GgufFile, spec: &MatrixSpec) -> Result<Vec<u16>> {
    let info = gguf
        .tensor_info(&spec.name)
        .ok_or_else(|| anyhow!("vision GGUF missing tensor '{}'", spec.name))?;
    let numel = info.numel();
    let want = spec.rows.saturating_mul(spec.cols);
    ensure!(
        numel == want,
        "tensor '{}': element count {numel} != expected {}x{} ({want})",
        spec.name,
        spec.rows,
        spec.cols
    );
    let bytes = gguf.tensor_bytes(&spec.name)?;
    convert_to_f16(bytes, info.dtype, numel, &spec.name)
}

/// Convert a batch of GGUF matrices to FP16 on the CPU in parallel and upload
/// them to the GPU.
fn load_matrices_f16(gguf: &GgufFile, specs: &[MatrixSpec]) -> Result<Vec<DeviceBuf>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let mut out: Vec<Option<DeviceBuf>> = (0..specs.len()).map(|_| None).collect();
    for chunk_start in (0..specs.len()).step_by(n_threads) {
        let chunk_end = (chunk_start + n_threads).min(specs.len());
        let chunk = &specs[chunk_start..chunk_end];
        let results: Vec<Result<Vec<u16>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|spec| scope.spawn(move || convert_matrix_f16(gguf, spec)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("vision weight conversion thread panicked"))
                .collect()
        });
        for (i, res) in results.into_iter().enumerate() {
            let f16 = res?;
            let buf = DeviceBuf::from_slice(bytemuck::cast_slice(&f16))
                .with_context(|| format!("uploading vision tensor '{}'", specs[chunk_start + i].name))?;
            out[chunk_start + i] = Some(buf);
        }
    }
    Ok(out.into_iter().map(|b| b.unwrap()).collect())
}

fn load_vector_f32(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<DeviceBuf> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| anyhow!("vision GGUF missing tensor '{name}'"))?;
    let numel = info.numel();
    ensure!(
        numel == expected_len,
        "tensor '{name}': element count {numel} != expected {expected_len}"
    );
    let bytes = gguf.tensor_bytes(name)?;
    let v = convert_to_f32(bytes, info.dtype, numel, name)?;
    DeviceBuf::from_slice(bytemuck::cast_slice(&v))
        .with_context(|| format!("uploading vision tensor '{name}'"))
}

fn load_optional_vector_f32(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Option<DeviceBuf>> {
    if gguf.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_vector_f32(gguf, name, expected_len)?))
}

// ---------------------------------------------------------------------------
// Encoder weights + workspace
// ---------------------------------------------------------------------------

struct VisionLayerWeights {
    ln1_w: Option<DeviceBuf>,
    ln1_b: Option<DeviceBuf>,
    ln2_w: Option<DeviceBuf>,
    ln2_b: Option<DeviceBuf>,
    q_w: DeviceBuf,
    k_w: DeviceBuf,
    v_w: DeviceBuf,
    o_w: DeviceBuf,
    q_b: Option<DeviceBuf>,
    k_b: Option<DeviceBuf>,
    v_b: Option<DeviceBuf>,
    o_b: Option<DeviceBuf>,
    ff_up_w: DeviceBuf,
    ff_down_w: DeviceBuf,
    ff_up_b: Option<DeviceBuf>,
    ff_down_b: Option<DeviceBuf>,
}

impl VisionLayerWeights {
    fn bytes(&self) -> usize {
        let opt = |b: &Option<DeviceBuf>| b.as_ref().map_or(0, |x| x.bytes());
        self.q_w.bytes()
            + self.k_w.bytes()
            + self.v_w.bytes()
            + self.o_w.bytes()
            + self.ff_up_w.bytes()
            + self.ff_down_w.bytes()
            + opt(&self.ln1_w)
            + opt(&self.ln1_b)
            + opt(&self.ln2_w)
            + opt(&self.ln2_b)
            + opt(&self.q_b)
            + opt(&self.k_b)
            + opt(&self.v_b)
            + opt(&self.o_b)
            + opt(&self.ff_up_b)
            + opt(&self.ff_down_b)
    }
}

/// Reusable GPU scratch buffers for `encode_image_bytes`, grown on demand and
/// freed on drop.
struct VisionWorkspace {
    patches: Option<DeviceBuf>,
    pos: Option<DeviceBuf>,
    hidden: Option<DeviceBuf>,
    norm: Option<DeviceBuf>,
    proj: Option<DeviceBuf>,
    q: Option<DeviceBuf>,
    k: Option<DeviceBuf>,
    v: Option<DeviceBuf>,
    attn: Option<DeviceBuf>,
    up: Option<DeviceBuf>,
    merged: Option<DeviceBuf>,
    mm0: Option<DeviceBuf>,
    mm2: Option<DeviceBuf>,
    out: Option<DeviceBuf>,
}

fn ensure_buf(slot: &mut Option<DeviceBuf>, bytes: usize) -> Result<()> {
    let need_realloc = match slot {
        Some(b) => b.bytes() < bytes,
        None => true,
    };
    if need_realloc {
        *slot = Some(DeviceBuf::alloc(bytes.max(1))?);
    }
    Ok(())
}

impl VisionWorkspace {
    fn new() -> Self {
        Self {
            patches: None,
            pos: None,
            hidden: None,
            norm: None,
            proj: None,
            q: None,
            k: None,
            v: None,
            attn: None,
            up: None,
            merged: None,
            mm0: None,
            mm2: None,
            out: None,
        }
    }

    fn bytes(&self) -> usize {
        let slots = [
            &self.patches,
            &self.pos,
            &self.hidden,
            &self.norm,
            &self.proj,
            &self.q,
            &self.k,
            &self.v,
            &self.attn,
            &self.up,
            &self.merged,
            &self.mm0,
            &self.mm2,
            &self.out,
        ];
        slots
            .iter()
            .map(|s| s.as_ref().map_or(0, |b| b.bytes()))
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        n_patches: usize,
        n_embd: usize,
        n_ff: usize,
        mm_hidden: usize,
        patch_dim: usize,
        n_merged: usize,
        n_tokens: usize,
        proj_dim: usize,
    ) -> Result<()> {
        let tok_embd = n_patches * n_embd * 2;
        let tok_ff = n_patches * n_ff * 2;
        ensure_buf(&mut self.patches, n_patches * patch_dim * 2)?;
        ensure_buf(&mut self.pos, tok_embd)?;
        ensure_buf(&mut self.hidden, tok_embd)?;
        ensure_buf(&mut self.norm, tok_embd)?;
        ensure_buf(&mut self.proj, tok_embd)?;
        ensure_buf(&mut self.q, tok_embd)?;
        ensure_buf(&mut self.k, tok_embd)?;
        ensure_buf(&mut self.v, tok_embd)?;
        ensure_buf(&mut self.attn, tok_embd)?;
        ensure_buf(&mut self.up, tok_ff)?;
        ensure_buf(&mut self.merged, n_merged * n_embd * 4 * 2)?;
        ensure_buf(&mut self.mm0, n_merged * mm_hidden * 2)?;
        ensure_buf(&mut self.mm2, n_merged * proj_dim * 2)?;
        ensure_buf(&mut self.out, n_tokens * proj_dim * 2)?;
        Ok(())
    }
}

/// Hy4.1-flash SigLIP2 vision encoder backed by the SM86 CUDA kernels.
pub struct Hy41VisionEncoder {
    config: Hy41VisionConfig,
    /// Learned position embedding `[n_grid * n_grid, n_embd]` kept in host RAM.
    position_embd: Vec<f32>,
    n_grid: usize,
    max_tokens: usize,
    /// Projector MLP intermediate width (`mm.0.bias` length, 4608 on Hy4.1-flash).
    mm_hidden: usize,
    /// Shared FP32 ones/zeros used when a LayerNorm weight/bias is absent.
    ln_ones: DeviceBuf,
    ln_zeros: DeviceBuf,
    patch_embd_w: DeviceBuf,
    patch_embd_b: Option<DeviceBuf>,
    pre_ln_w: Option<DeviceBuf>,
    pre_ln_b: Option<DeviceBuf>,
    post_ln_w: Option<DeviceBuf>,
    post_ln_b: Option<DeviceBuf>,
    layers: Vec<VisionLayerWeights>,
    mm_pre_norm_w: DeviceBuf,
    mm_0_w: DeviceBuf,
    mm_0_b: DeviceBuf,
    mm_2_w: DeviceBuf,
    mm_2_b: DeviceBuf,
    image_newline: DeviceBuf,
    workspace: VisionWorkspace,
    weight_bytes: usize,
}

impl Hy41VisionEncoder {
    /// Load a Hy4.1-flash `mmproj` GGUF file and upload its vision weights to
    /// the GPU.
    ///
    /// `max_tokens` optionally caps the merged image token budget (default
    /// [`DEFAULT_IMAGE_MAX_TOKENS`]) by lowering `image_max_pixels` to
    /// `max_tokens * patch_size^2 * spatial_merge^2`.
    pub fn load(path: &Path, max_tokens: Option<usize>) -> Result<Self> {
        let gguf = GgufFile::open(path)
            .with_context(|| format!("opening vision mmproj {}", path.display()))?;
        let md = gguf.metadata();
        let mut config = parse_vision_config(md)?;
        let patch_area = config.patch_size
            * config.patch_size
            * config.spatial_merge
            * config.spatial_merge;
        let effective_max_tokens = max_tokens.unwrap_or(DEFAULT_IMAGE_MAX_TOKENS);
        ensure!(effective_max_tokens > 0, "max_tokens must be positive");
        config.image_max_pixels = config
            .image_max_pixels
            .min(effective_max_tokens.saturating_mul(patch_area));

        let n_embd = config.n_embd;
        let n_ff = config.n_ff;
        let n_layer = config.n_layer;
        let q_dim = config.n_head * config.head_dim;
        let patch_dim = 3 * config.patch_size * config.patch_size;

        // Position embedding: 2D F32 [n_embd, n_pos] with n_pos = n_grid^2.
        let pos_name = "v.position_embd.weight";
        let pos_info = gguf
            .tensor_info(pos_name)
            .ok_or_else(|| anyhow!("vision GGUF missing tensor '{pos_name}'"))?;
        ensure!(
            pos_info.dtype == GgmlType::F32,
            "tensor '{pos_name}' must be F32, got {:?}",
            pos_info.dtype
        );
        let pos_numel = pos_info.numel();
        ensure!(
            pos_numel > 0 && pos_numel % n_embd == 0,
            "tensor '{pos_name}': element count {pos_numel} is not a multiple of n_embd {n_embd}"
        );
        let n_pos = pos_numel / n_embd;
        let n_grid = (n_pos as f64).sqrt().round() as usize;
        ensure!(
            n_grid * n_grid == n_pos,
            "tensor '{pos_name}': n_pos {n_pos} is not a perfect square"
        );
        let pos_bytes = gguf.tensor_bytes(pos_name)?;
        let mut position_embd = vec![0.0f32; pos_numel];
        for (i, v) in position_embd.iter_mut().enumerate() {
            *v = f32::from_le_bytes(pos_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }

        // Shared FP32 ones/zeros for optional LayerNorm affine parameters.
        let ones = vec![1.0f32; n_embd];
        let zeros = vec![0.0f32; n_embd];
        let ln_ones = DeviceBuf::from_slice(bytemuck::cast_slice(&ones))
            .context("uploading vision LayerNorm ones")?;
        let ln_zeros = DeviceBuf::from_slice(bytemuck::cast_slice(&zeros))
            .context("uploading vision LayerNorm zeros")?;

        // Patch embedding.
        let mut patch_bufs = load_matrices_f16(
            &gguf,
            &[MatrixSpec {
                name: "v.patch_embd.weight".into(),
                rows: n_embd,
                cols: patch_dim,
            }],
        )?;
        let patch_embd_w = patch_bufs.pop().unwrap();
        let patch_embd_b = load_optional_vector_f32(&gguf, "v.patch_embd.bias", n_embd)?;

        // Optional pre/post LayerNorms.
        let pre_ln_w = load_optional_vector_f32(&gguf, "v.pre_ln.weight", n_embd)?;
        let pre_ln_b = load_optional_vector_f32(&gguf, "v.pre_ln.bias", n_embd)?;
        let post_ln_w = load_optional_vector_f32(&gguf, "v.post_ln.weight", n_embd)?;
        let post_ln_b = load_optional_vector_f32(&gguf, "v.post_ln.bias", n_embd)?;

        // Transformer blocks.
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let specs = [
                MatrixSpec {
                    name: format!("v.blk.{l}.attn_q.weight"),
                    rows: q_dim,
                    cols: n_embd,
                },
                MatrixSpec {
                    name: format!("v.blk.{l}.attn_k.weight"),
                    rows: q_dim,
                    cols: n_embd,
                },
                MatrixSpec {
                    name: format!("v.blk.{l}.attn_v.weight"),
                    rows: q_dim,
                    cols: n_embd,
                },
                MatrixSpec {
                    name: format!("v.blk.{l}.attn_out.weight"),
                    rows: n_embd,
                    cols: q_dim,
                },
                MatrixSpec {
                    name: format!("v.blk.{l}.ffn_up.weight"),
                    rows: n_ff,
                    cols: n_embd,
                },
                MatrixSpec {
                    name: format!("v.blk.{l}.ffn_down.weight"),
                    rows: n_embd,
                    cols: n_ff,
                },
            ];
            let mut bufs = load_matrices_f16(&gguf, &specs)?;
            let ff_down_w = bufs.pop().unwrap();
            let ff_up_w = bufs.pop().unwrap();
            let o_w = bufs.pop().unwrap();
            let v_w = bufs.pop().unwrap();
            let k_w = bufs.pop().unwrap();
            let q_w = bufs.pop().unwrap();
            let layer = VisionLayerWeights {
                ln1_w: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.ln1.weight"), n_embd)?,
                ln1_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.ln1.bias"), n_embd)?,
                ln2_w: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.ln2.weight"), n_embd)?,
                ln2_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.ln2.bias"), n_embd)?,
                q_w,
                k_w,
                v_w,
                o_w,
                q_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.attn_q.bias"), q_dim)?,
                k_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.attn_k.bias"), q_dim)?,
                v_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.attn_v.bias"), q_dim)?,
                o_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.attn_out.bias"), n_embd)?,
                ff_up_w,
                ff_down_w,
                ff_up_b: load_optional_vector_f32(&gguf, &format!("v.blk.{l}.ffn_up.bias"), n_ff)?,
                ff_down_b: load_optional_vector_f32(
                    &gguf,
                    &format!("v.blk.{l}.ffn_down.bias"),
                    n_embd,
                )?,
            };
            layers.push(layer);
        }

        // Projector (Hy4.1-flash uses mm_hidden = 4608 = n_embd * merge^2, distinct from ViT n_ff = 4304).
        let mm_pre_norm_w = load_vector_f32(&gguf, "mm.pre_norm.weight", n_embd)?;
        let mm_hidden = gguf
            .tensor_info("mm.0.bias")
            .ok_or_else(|| anyhow!("vision GGUF missing tensor 'mm.0.bias'"))?
            .numel();
        ensure!(mm_hidden > 0, "vision tensor 'mm.0.bias' is empty");
        let mut proj_bufs = load_matrices_f16(
            &gguf,
            &[
                MatrixSpec {
                    name: "mm.0.weight".into(),
                    rows: mm_hidden,
                    cols: n_embd * config.spatial_merge * config.spatial_merge,
                },
                MatrixSpec {
                    name: "mm.2.weight".into(),
                    rows: config.projection_dim,
                    cols: mm_hidden,
                },
            ],
        )?;
        let mm_2_w = proj_bufs.pop().unwrap();
        let mm_0_w = proj_bufs.pop().unwrap();
        let mm_0_b = load_vector_f32(&gguf, "mm.0.bias", mm_hidden)?;
        let mm_2_b = load_vector_f32(&gguf, "mm.2.bias", config.projection_dim)?;
        let image_newline = load_vector_f32(&gguf, "v.image_newline", config.projection_dim)?;

        let mut weight_bytes = ln_ones.bytes()
            + ln_zeros.bytes()
            + patch_embd_w.bytes()
            + patch_embd_b.as_ref().map_or(0, |b| b.bytes())
            + pre_ln_w.as_ref().map_or(0, |b| b.bytes())
            + pre_ln_b.as_ref().map_or(0, |b| b.bytes())
            + post_ln_w.as_ref().map_or(0, |b| b.bytes())
            + post_ln_b.as_ref().map_or(0, |b| b.bytes())
            + mm_pre_norm_w.bytes()
            + mm_0_w.bytes()
            + mm_0_b.bytes()
            + mm_2_w.bytes()
            + mm_2_b.bytes()
            + image_newline.bytes();
        for layer in &layers {
            weight_bytes += layer.bytes();
        }

        Ok(Self {
            config,
            position_embd,
            n_grid,
            max_tokens: effective_max_tokens,
            mm_hidden,
            ln_ones,
            ln_zeros,
            patch_embd_w,
            patch_embd_b,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm_pre_norm_w,
            mm_0_w,
            mm_0_b,
            mm_2_w,
            mm_2_b,
            image_newline,
            workspace: VisionWorkspace::new(),
            weight_bytes,
        })
    }

    /// Parsed vision configuration.
    pub fn config(&self) -> &Hy41VisionConfig {
        &self.config
    }

    /// Total VRAM currently held by the encoder (weights + scratch buffers).
    pub fn vram_bytes(&self) -> usize {
        self.weight_bytes + self.workspace.bytes()
    }

    /// Maximum merged image tokens configured for this encoder.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Encode encoded image file bytes (PNG/JPEG/WebP/GIF/BMP) into FP16
    /// embeddings matching llama.cpp's Hy4.1-flash vision graph.
    pub fn encode_image_bytes(&mut self, img_bytes: &[u8]) -> Result<EncodedImage> {
        let dynamic = image::load_from_memory(img_bytes)
            .context("decoding image bytes (PNG/JPEG/WebP/GIF/BMP)")?;
        let rgb = dynamic.to_rgb8();
        let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);
        ensure!(
            orig_w > 0 && orig_h > 0,
            "decoded image has empty dimensions {orig_w}x{orig_h}"
        );

        let Self {
            config,
            n_grid,
            mm_hidden,
            position_embd,
            ln_ones,
            ln_zeros,
            patch_embd_w,
            patch_embd_b,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm_pre_norm_w,
            mm_0_w,
            mm_0_b,
            mm_2_w,
            mm_2_b,
            image_newline,
            workspace: ws,
            ..
        } = self;

        let patch_size = config.patch_size;
        let merge = config.spatial_merge;
        let n_embd = config.n_embd;
        let n_ff = config.n_ff;
        let proj_dim = config.projection_dim;
        let eps = config.layer_norm_eps;

        // 1. smart_resize (round_half_even) + bicubic CatmullRom resize.
        let (w_bar, h_bar) = calc_hy41_image_size(
            orig_w,
            orig_h,
            patch_size,
            merge,
            config.image_min_pixels,
            config.image_max_pixels,
        );
        ensure!(
            w_bar % (patch_size * merge) == 0 && h_bar % (patch_size * merge) == 0,
            "internal error: resized size {w_bar}x{h_bar} is not aligned to {}",
            patch_size * merge
        );
        let resized_raw: Vec<u8>;
        let (rgb_bytes, width, height): (&[u8], usize, usize) = if w_bar == orig_w && h_bar == orig_h {
            (rgb.as_raw().as_slice(), orig_w, orig_h)
        } else {
            let resized = image::imageops::resize(
                &rgb,
                w_bar as u32,
                h_bar as u32,
                image::imageops::FilterType::CatmullRom,
            );
            resized_raw = resized.into_raw();
            (resized_raw.as_slice(), w_bar, h_bar)
        };

        let pw = width / patch_size;
        let ph = height / patch_size;
        ensure!(
            pw % merge == 0 && ph % merge == 0,
            "internal error: patch grid {pw}x{ph} is not divisible by merge {merge}"
        );
        let ow = pw / merge;
        let oh = ph / merge;
        let n_patches = pw * ph;
        let n_merged = ow * oh;
        let n_tokens = (ow + 1) * oh;
        let patch_dim = 3 * patch_size * patch_size;
        let head_dim = config.head_dim;
        let n_head = config.n_head;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        // 2. CPU preprocessing: patches + interpolated position embedding.
        let patches_f16 = extract_patches_f16(
            rgb_bytes,
            width,
            height,
            patch_size,
            config.image_mean,
            config.image_std,
        );
        let pos_f16 = interpolate_pos_embd_f32(position_embd, *n_grid, n_embd, ph, pw);

        // 3. Grow workspace and upload inputs.
        let mm_hidden = *mm_hidden;
        ws.prepare(
            n_patches,
            n_embd,
            n_ff,
            mm_hidden,
            patch_dim,
            n_merged,
            n_tokens,
            proj_dim,
        )?;
        let stream = CudaStream::new().context("creating vision CUDA stream")?;
        ws.patches
            .as_mut()
            .unwrap()
            .copy_from_host_on(bytemuck::cast_slice(&patches_f16), Some(stream.raw()))?;
        ws.pos
            .as_mut()
            .unwrap()
            .copy_from_host_on(bytemuck::cast_slice(&pos_f16), Some(stream.raw()))?;
        stream.sync()?;
        drop(patches_f16);
        drop(pos_f16);

        // 4. Patch embedding + position embedding.
        cuda_ffi::vision_gemm_f16(
            ws.patches.as_ref().unwrap(),
            patch_embd_w,
            patch_embd_b.as_ref(),
            ws.hidden.as_mut().unwrap(),
            n_patches,
            n_embd,
            patch_dim,
            false,
            &stream,
        )?;
        cuda_ffi::vision_add_f16(
            ws.hidden.as_mut().unwrap(),
            ws.pos.as_ref().unwrap(),
            n_patches * n_embd,
            &stream,
        )?;

        // 5. Optional pre-LayerNorm.
        if let Some(w) = pre_ln_w.as_ref() {
            let b = pre_ln_b.as_ref().unwrap_or(ln_zeros);
            cuda_ffi::vision_layernorm_f16(
                ws.hidden.as_ref().unwrap(),
                w,
                b,
                ws.norm.as_mut().unwrap(),
                n_patches,
                n_embd,
                eps,
                &stream,
            )?;
            std::mem::swap(&mut ws.hidden, &mut ws.norm);
        }

        // 6. Transformer blocks.
        let tok_embd_elems = n_patches * n_embd;
        for layer in layers.iter() {
            // LayerNorm 1 -> attention.
            let ln1_w = layer.ln1_w.as_ref().unwrap_or(ln_ones);
            let ln1_b = layer.ln1_b.as_ref().unwrap_or(ln_zeros);
            cuda_ffi::vision_layernorm_f16(
                ws.hidden.as_ref().unwrap(),
                ln1_w,
                ln1_b,
                ws.norm.as_mut().unwrap(),
                n_patches,
                n_embd,
                eps,
                &stream,
            )?;
            cuda_ffi::vision_gemm_f16(
                ws.norm.as_ref().unwrap(),
                &layer.q_w,
                layer.q_b.as_ref(),
                ws.q.as_mut().unwrap(),
                n_patches,
                n_head * head_dim,
                n_embd,
                false,
                &stream,
            )?;
            cuda_ffi::vision_gemm_f16(
                ws.norm.as_ref().unwrap(),
                &layer.k_w,
                layer.k_b.as_ref(),
                ws.k.as_mut().unwrap(),
                n_patches,
                n_head * head_dim,
                n_embd,
                false,
                &stream,
            )?;
            cuda_ffi::vision_gemm_f16(
                ws.norm.as_ref().unwrap(),
                &layer.v_w,
                layer.v_b.as_ref(),
                ws.v.as_mut().unwrap(),
                n_patches,
                n_head * head_dim,
                n_embd,
                false,
                &stream,
            )?;
            cuda_ffi::vision_attn_f16(
                ws.q.as_ref().unwrap(),
                ws.k.as_ref().unwrap(),
                ws.v.as_ref().unwrap(),
                ws.attn.as_mut().unwrap(),
                n_patches,
                n_head,
                head_dim,
                attn_scale,
                &stream,
            )?;
            cuda_ffi::vision_gemm_f16(
                ws.attn.as_ref().unwrap(),
                &layer.o_w,
                layer.o_b.as_ref(),
                ws.proj.as_mut().unwrap(),
                n_patches,
                n_embd,
                n_head * head_dim,
                false,
                &stream,
            )?;
            cuda_ffi::vision_add_f16(
                ws.hidden.as_mut().unwrap(),
                ws.proj.as_ref().unwrap(),
                tok_embd_elems,
                &stream,
            )?;

            // LayerNorm 2 -> FFN (tanh GELU).
            let ln2_w = layer.ln2_w.as_ref().unwrap_or(ln_ones);
            let ln2_b = layer.ln2_b.as_ref().unwrap_or(ln_zeros);
            cuda_ffi::vision_layernorm_f16(
                ws.hidden.as_ref().unwrap(),
                ln2_w,
                ln2_b,
                ws.norm.as_mut().unwrap(),
                n_patches,
                n_embd,
                eps,
                &stream,
            )?;
            cuda_ffi::vision_gemm_f16(
                ws.norm.as_ref().unwrap(),
                &layer.ff_up_w,
                layer.ff_up_b.as_ref(),
                ws.up.as_mut().unwrap(),
                n_patches,
                n_ff,
                n_embd,
                false,
                &stream,
            )?;
            cuda_ffi::vision_gelu_f16(ws.up.as_mut().unwrap(), n_patches * n_ff, false, &stream)?;
            cuda_ffi::vision_gemm_f16(
                ws.up.as_ref().unwrap(),
                &layer.ff_down_w,
                layer.ff_down_b.as_ref(),
                ws.proj.as_mut().unwrap(),
                n_patches,
                n_embd,
                n_ff,
                false,
                &stream,
            )?;
            cuda_ffi::vision_add_f16(
                ws.hidden.as_mut().unwrap(),
                ws.proj.as_ref().unwrap(),
                tok_embd_elems,
                &stream,
            )?;
        }

        // 7. Optional post-LayerNorm, then `mm.pre_norm` RMSNorm.
        if let Some(w) = post_ln_w.as_ref() {
            let b = post_ln_b.as_ref().unwrap_or(ln_zeros);
            cuda_ffi::vision_layernorm_f16(
                ws.hidden.as_ref().unwrap(),
                w,
                b,
                ws.norm.as_mut().unwrap(),
                n_patches,
                n_embd,
                eps,
                &stream,
            )?;
            std::mem::swap(&mut ws.hidden, &mut ws.norm);
        }
        cuda_ffi::vision_rmsnorm_f16(
            ws.hidden.as_ref().unwrap(),
            mm_pre_norm_w,
            ws.norm.as_mut().unwrap(),
            n_patches,
            n_embd,
            eps,
            &stream,
        )?;
        std::mem::swap(&mut ws.hidden, &mut ws.norm);

        // 8. 2x2 spatial merge -> mm.0 conv + exact-erf GELU -> mm.2 conv.
        cuda_ffi::vision_spatial_merge_2x2_f16(
            ws.hidden.as_ref().unwrap(),
            ws.merged.as_mut().unwrap(),
            ph,
            pw,
            n_embd,
            &stream,
        )?;
        cuda_ffi::vision_gemm_f16(
            ws.merged.as_ref().unwrap(),
            mm_0_w,
            Some(mm_0_b),
            ws.mm0.as_mut().unwrap(),
            n_merged,
            mm_hidden,
            n_embd * merge * merge,
            false,
            &stream,
        )?;
        cuda_ffi::vision_gelu_f16(ws.mm0.as_mut().unwrap(), n_merged * mm_hidden, true, &stream)?;
        cuda_ffi::vision_gemm_f16(
            ws.mm0.as_ref().unwrap(),
            mm_2_w,
            Some(mm_2_b),
            ws.mm2.as_mut().unwrap(),
            n_merged,
            proj_dim,
            mm_hidden,
            false,
            &stream,
        )?;

        // 9. Append per-row newline token and copy embeddings back to host.
        cuda_ffi::vision_append_newline_f16(
            ws.mm2.as_ref().unwrap(),
            image_newline,
            ws.out.as_mut().unwrap(),
            oh,
            ow,
            proj_dim,
            &stream,
        )?;
        stream.sync()?;

        let mut embd_f16 = vec![0u16; n_tokens * proj_dim];
        {
            let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut embd_f16);
            ws.out
                .as_ref()
                .unwrap()
                .copy_to_host_on(dst_bytes, Some(stream.raw()))?;
        }
        stream.sync()?;

        Ok(EncodedImage {
            nx: width,
            ny: height,
            grid_nx: ow + 1,
            grid_ny: oh,
            n_tokens,
            out_dim: proj_dim,
            embd_f16,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_to_f32(bits: u16) -> f32 {
        f16::from_bits(bits).to_f32()
    }

    #[test]
    fn calc_size_aligned_and_round_half_even() {
        // Exact multiple of 32 stays unchanged.
        assert_eq!(calc_hy41_image_size(1472, 1472, 16, 2, 4096, 4_194_304), (1472, 1472));
        // 100 / 32 = 3.125 -> 3 -> 96.
        assert_eq!(calc_hy41_image_size(100, 100, 16, 2, 4096, 4_194_304), (96, 96));
        // 80 / 32 = 2.5 -> half-even rounds to 2 -> 64 (round-half-up would give 96).
        assert_eq!(calc_hy41_image_size(80, 80, 16, 2, 4096, 4_194_304), (64, 64));
        // 2000/32 = 62.5 -> 62 -> 1984; 1000/32 = 31.25 -> 31 -> 992.
        assert_eq!(
            calc_hy41_image_size(2000, 1000, 16, 2, 4096, 4_194_304),
            (1984, 992)
        );
        // Tiny image is upscaled to reach min_pixels = 4096 (64x64).
        assert_eq!(calc_hy41_image_size(10, 10, 16, 2, 4096, 4_194_304), (64, 64));
        // Large image is downscaled to fit max_pixels = 2048x2048.
        assert_eq!(
            calc_hy41_image_size(4000, 4000, 16, 2, 4096, 4_194_304),
            (2048, 2048)
        );
        // Very thin image: short edge clamped to factor, long edge cut to fit max_pixels.
        let (w, h) = calc_hy41_image_size(200_000, 10, 16, 2, 4096, 4_194_304);
        assert_eq!(h, 32);
        assert!(w * h <= 4_194_304);
        assert_eq!(w, 131_072);
    }

    #[test]
    fn interpolate_pos_embd_matches_reference_formula() {
        // Constant embedding stays constant at every output position.
        let src = vec![7.0f32; 4 * 4 * 3];
        let out = interpolate_pos_embd_f32(&src, 4, 3, 5, 6);
        assert_eq!(out.len(), 5 * 6 * 3);
        for &bits in &out {
            assert!((f16_to_f32(bits) - 7.0).abs() < 1e-2);
        }

        // Hand-computed 2x2 grid with n_embd = 1.
        // src[y * 2 + x] = [0, 10, 20, 30], sx = sy = (2 + 0.1) / 2 = 1.05.
        let src = vec![0.0f32, 10.0, 20.0, 30.0];
        let out = interpolate_pos_embd_f32(&src, 2, 1, 2, 2);
        let got: Vec<f32> = out.into_iter().map(f16_to_f32).collect();
        let expected = [0.0f32, 9.285714, 18.571428, 27.857143];
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 0.05, "got {g}, expected {e}");
        }

        // Multi-channel layout: [(y * out_w + x) * n_embd + c].
        // n_grid = 1 -> every output equals the single source position.
        let src = vec![1.0f32, -2.0, 3.5];
        let out = interpolate_pos_embd_f32(&src, 1, 3, 2, 2);
        assert_eq!(out.len(), 2 * 2 * 3);
        for row in out.chunks_exact(3) {
            assert!((f16_to_f32(row[0]) - 1.0).abs() < 1e-3);
            assert!((f16_to_f32(row[1]) + 2.0).abs() < 1e-3);
            assert!((f16_to_f32(row[2]) - 3.5).abs() < 1e-3);
        }
    }

    #[test]
    fn extract_patches_layout_and_normalization() {
        // 4x4 image, patch 2x2 -> 4 patches; mean 0.5, std 0.5 -> (v/255 - 0.5)/0.5.
        let mut rgb = vec![0u8; 4 * 4 * 3];
        for y in 0..4usize {
            for x in 0..4usize {
                for c in 0..3usize {
                    rgb[(y * 4 + x) * 3 + c] = (y * 40 + x * 10 + c * 3) as u8;
                }
            }
        }
        let out = extract_patches_f16(&rgb, 4, 4, 2, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
        assert_eq!(out.len(), 4 * 3 * 2 * 2);

        // Patch (py=1, px=0) is patch index 2 (row-major); c=1, ky=0, kx=1 -> pixel (1, 2).
        let v = rgb[(2 * 4 + 1) * 3 + 1] as f32;
        let expected = (v / 255.0 - 0.5) / 0.5;
        let idx = 2 * 12 + 1 * 4 + 0 * 2 + 1;
        assert!((f16_to_f32(out[idx]) - expected).abs() < 1e-2);

        // Patch (py=0, px=1) is patch index 1; c=2, ky=1, kx=0 -> pixel (x=2, y=1).
        let v2 = rgb[(1 * 4 + 2) * 3 + 2] as f32;
        let expected2 = (v2 / 255.0 - 0.5) / 0.5;
        let idx2 = 1 * 12 + 2 * 4 + 1 * 2 + 0;
        assert!((f16_to_f32(out[idx2]) - expected2).abs() < 1e-2);
    }

    #[test]
    fn decode_data_url() {
        let url = "data:image/png;base64,aGVs\nbG8=";
        assert_eq!(decode_image_url_to_bytes(url).unwrap(), b"hello");

        let url_ws = "  data:image/jpeg;base64, aGVs\tbG8=  ";
        assert_eq!(decode_image_url_to_bytes(url_ws).unwrap(), b"hello");

        assert!(decode_image_url_to_bytes("https://example.com/a.png").is_err());
        assert!(decode_image_url_to_bytes("http://example.com/a.png").is_err());
        assert!(decode_image_url_to_bytes("data:image/png;base64,!!!notbase64!!!").is_err());
        assert!(decode_image_url_to_bytes("data:text/plain;base64,aGVsbG8=").is_err());
        assert!(decode_image_url_to_bytes("data:image/png,aGVsbG8=").is_err());
        assert!(decode_image_url_to_bytes("not a url").is_err());
    }
}

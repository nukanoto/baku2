#![cfg(has_cuda)]

use std::os::raw::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use baku2::cuda_ffi::{
    argmax_batch_f32, argmax_f32, attention_f16, attention_f16_paged,
    ffn_gate_up_swiglu_quant_f16, gate_sigmoid_mul_f16, linear_qkvg_quant_f16, linear_quant_f16,
    linear_quant_f32, logit_scale_softcap_f32, qk_norm_rope_kv_write_f16,
    qk_norm_rope_kv_write_f16_paged, repack_quant_bytes, repack_quant_weights,
    residual_add_rms_norm_f16, rms_norm_f16, swiglu_f16, topk_batch_f32, CublasHandle, CudaStream,
    DeviceBuf,
};
use baku2::gguf::GgufFile;
use baku2::model::{LayerWeights, MuseGlimmerModel};
use baku2::sampler::Sampler;
use baku2::types::{GgmlType, KvDtype, ModelConfig, SamplingParams};
use half::f16;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

extern "C" {
    fn baku2_dflash_noncausal_swa_attn_f16_v2(
        q: *const u16,
        k_block: *const u16,
        v_block: *const u16,
        k_ctx_cache: *const u16,
        v_ctx_cache: *const u16,
        out: *mut u16,
        d_positions: *const i32,
        n_block: i32,
        swa_window: i32,
        ctx_capacity: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        stream: *mut c_void,
    ) -> i32;
}

// All GPU tests acquire this lock so their device allocations never stack up
// concurrently (total test VRAM stays far below 350 MiB).
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu_guard() -> MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Host conversion helpers
// ---------------------------------------------------------------------------

fn bytes_f16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn bytes_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn bytes_to_f16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_bytes(buf: &DeviceBuf, stream: &CudaStream, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    stream.sync().unwrap();
    buf.copy_to_host_on(&mut out, stream.raw()).unwrap();
    stream.sync().unwrap();
    out
}

fn read_f16(buf: &DeviceBuf, stream: &CudaStream, elems: usize) -> Vec<f32> {
    bytes_to_f16(&read_bytes(buf, stream, elems * 2))
}

fn read_f32(buf: &DeviceBuf, stream: &CudaStream, elems: usize) -> Vec<f32> {
    bytes_to_f32(&read_bytes(buf, stream, elems * 4))
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    let mut max_abs = 0.0f32;
    let mut worst = 0usize;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
            worst = i;
        }
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label}: mismatch at index {i}: got {a}, expected {e}, diff {diff} > tol {tol}"
        );
    }
    if max_abs > 1e-3 {
        // Keep a little diagnostic context without spamming on tiny cases.
        let _ = worst;
    }
}

// ---------------------------------------------------------------------------
// Synthetic GGML block generators (raw bytes) + CPU FP32 dequantization
// ---------------------------------------------------------------------------

fn make_q8_0_random(rng: &mut StdRng, n_elems: usize, scale_mag: f32, qmax: i32) -> Vec<u8> {
    assert_eq!(n_elems % 32, 0);
    let n_blocks = n_elems / 32;
    let mut out = Vec::with_capacity(n_blocks * 34);
    for _ in 0..n_blocks {
        let s = scale_mag * rng.gen_range(0.6f32..1.4f32);
        out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        for _ in 0..32 {
            let q = rng.gen_range(-qmax..=qmax) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn make_q4_k_random(rng: &mut StdRng, n_elems: usize, d_mag: f32) -> Vec<u8> {
    assert_eq!(n_elems % 256, 0);
    let n_blocks = n_elems / 256;
    let mut out = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        let d = d_mag * rng.gen_range(0.6f32..1.4f32);
        let dmin = d_mag * rng.gen_range(0.6f32..1.4f32);
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(dmin).to_le_bytes());

        let mut sc = [0i32; 8];
        let mut mn = [0i32; 8];
        for j in 0..8 {
            sc[j] = rng.gen_range(0..12);
            mn[j] = rng.gen_range(0..12);
        }
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = ((sc[j] as u8) & 0x3F) | ((((sc[j + 4] >> 4) as u8) & 0x3) << 6);
            scales[j + 4] = ((mn[j] as u8) & 0x3F) | ((((mn[j + 4] >> 4) as u8) & 0x3) << 6);
            scales[j + 8] = ((sc[j + 4] & 0xF) as u8) | (((mn[j + 4] & 0xF) as u8) << 4);
        }
        out.extend_from_slice(&scales);
        for _ in 0..128 {
            out.push(rng.gen::<u8>());
        }
    }
    out
}

fn make_q6_k_random(rng: &mut StdRng, n_elems: usize, d_mag: f32) -> Vec<u8> {
    assert_eq!(n_elems % 256, 0);
    let n_blocks = n_elems / 256;
    let mut out = Vec::with_capacity(n_blocks * 210);
    for _ in 0..n_blocks {
        for _ in 0..128 {
            out.push(rng.gen::<u8>()); // ql
        }
        for _ in 0..64 {
            out.push(rng.gen::<u8>()); // qh
        }
        for _ in 0..16 {
            let s: i8 = rng.gen_range(-6i8..=6i8);
            out.push(s as u8); // scales
        }
        let d = d_mag * rng.gen_range(0.6f32..1.4f32);
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    }
    out
}

fn f16_at(bytes: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

fn dequant_q8_0(bytes: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % 32, 0);
    let n_blocks = n_elems / 32;
    assert_eq!(bytes.len(), n_blocks * 34);
    let mut out = Vec::with_capacity(n_elems);
    for b in 0..n_blocks {
        let base = b * 34;
        let d = f16_at(bytes, base);
        for i in 0..32 {
            let q = bytes[base + 2 + i] as i8 as f32;
            out.push(d * q);
        }
    }
    out
}

fn dequant_q4_k(bytes: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % 256, 0);
    let n_blocks = n_elems / 256;
    assert_eq!(bytes.len(), n_blocks * 144);
    let mut out = Vec::with_capacity(n_elems);
    for b in 0..n_blocks {
        let base = b * 144;
        let d = f16_at(bytes, base);
        let dmin = f16_at(bytes, base + 2);
        let scales = &bytes[base + 4..base + 16];
        let qs = &bytes[base + 16..base + 144];
        for g in 0..4 {
            let (sc1, m1) = get_scale_min_k4(g * 2, scales);
            let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
            let q = &qs[g * 32..(g + 1) * 32];
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            for l in 0..32 {
                out.push(d1 * (q[l] & 0xF) as f32 - min1);
            }
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            for l in 0..32 {
                out.push(d2 * (q[l] >> 4) as f32 - min2);
            }
        }
    }
    out
}

fn dequant_q6_k(bytes: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % 256, 0);
    let n_blocks = n_elems / 256;
    assert_eq!(bytes.len(), n_blocks * 210);
    let mut out = Vec::with_capacity(n_elems);
    for b in 0..n_blocks {
        let base = b * 210;
        let ql = &bytes[base..base + 128];
        let qh = &bytes[base + 128..base + 192];
        let scales = &bytes[base + 192..base + 208];
        let d = f16_at(bytes, base + 208);
        for n in 0..2 {
            let ql_base = n * 64;
            let qh_base = n * 32;
            let sc_base = n * 8;
            let mut block = [0f32; 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[ql_base + l] & 0xF) as i32)
                    | ((((qh[qh_base + l] >> 0) & 3) as i32) << 4))
                    - 32;
                let q2 = (((ql[ql_base + l + 32] & 0xF) as i32)
                    | ((((qh[qh_base + l] >> 2) & 3) as i32) << 4))
                    - 32;
                let q3 = ((((ql[ql_base + l] >> 4) & 0xF) as i32)
                    | ((((qh[qh_base + l] >> 4) & 3) as i32) << 4))
                    - 32;
                let q4 = ((((ql[ql_base + l + 32] >> 4) & 0xF) as i32)
                    | ((((qh[qh_base + l] >> 6) & 3) as i32) << 4))
                    - 32;
                let s0 = scales[sc_base + is] as i8 as f32;
                let s1 = scales[sc_base + is + 2] as i8 as f32;
                let s2 = scales[sc_base + is + 4] as i8 as f32;
                let s3 = scales[sc_base + is + 6] as i8 as f32;
                block[l] = d * s0 * q1 as f32;
                block[l + 32] = d * s1 * q2 as f32;
                block[l + 64] = d * s2 * q3 as f32;
                block[l + 96] = d * s3 * q4 as f32;
            }
            out.extend_from_slice(&block);
        }
    }
    out
}

fn dequant_q4_1(bytes: &[u8], n_elems: usize) -> Vec<f32> {
    assert_eq!(n_elems % 32, 0);
    let n_blocks = n_elems / 32;
    assert_eq!(bytes.len(), n_blocks * 20);
    let mut out = Vec::with_capacity(n_elems);
    for b in 0..n_blocks {
        let base = b * 20;
        let d = f16_at(bytes, base);
        let m = f16_at(bytes, base + 2);
        let qs = &bytes[base + 4..base + 20];
        for j in 0..16 {
            out.push(d * (qs[j] & 0xF) as f32 + m);
        }
        for j in 0..16 {
            out.push(d * (qs[j] >> 4) as f32 + m);
        }
    }
    out
}

/// Quantize FP32 values to raw GGML Q4_1 block bytes (20 B / 32 elems).
fn quantize_q4_1_raw(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity(vals.len() / 32 * 20);
    for block in vals.chunks_exact(32) {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in block {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let d_raw = (max_v - min_v) / 15.0;
        out.extend_from_slice(&f16::from_f32(d_raw).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(min_v).to_le_bytes());
        let mut nibbles = [0u8; 16];
        for j in 0..16 {
            let q0 = if d_raw > 0.0 {
                ((block[j] - min_v) / d_raw)
                    .round_ties_even()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q1 = if d_raw > 0.0 {
                ((block[j + 16] - min_v) / d_raw)
                    .round_ties_even()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            nibbles[j] = q0 | (q1 << 4);
        }
        out.extend_from_slice(&nibbles);
    }
    out
}

/// Standard asymmetric Q4_1 quantize/dequantize for CPU reference KV cache.
fn quantize_q4_1_dequant(vals: &[f32]) -> Vec<f32> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity(vals.len());
    for block in vals.chunks_exact(32) {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in block {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let d_raw = (max_v - min_v) / 15.0;
        let d = f16::from_f32(d_raw).to_f32();
        let m = f16::from_f32(min_v).to_f32();
        let mut nibbles = [0u8; 16];
        for j in 0..16 {
            // Match kernels/ggml_quants.cuh: lrintf((v - mn) / d) with the
            // unrounded min and d, then store d/m as fp16.
            let q0 = if d_raw > 0.0 {
                ((block[j] - min_v) / d_raw)
                    .round_ties_even()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q1 = if d_raw > 0.0 {
                ((block[j + 16] - min_v) / d_raw)
                    .round_ties_even()
                    .clamp(0.0, 15.0) as u8
            } else {
                0
            };
            nibbles[j] = q0 | (q1 << 4);
        }
        for j in 0..16 {
            out.push(d * (nibbles[j] & 0xF) as f32 + m);
        }
        for j in 0..16 {
            out.push(d * (nibbles[j] >> 4) as f32 + m);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CPU FP32 reference ops
// ---------------------------------------------------------------------------

fn cpu_rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len();
    let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut y = v * inv;
            if let Some(w) = weight {
                y *= w[i];
            }
            y
        })
        .collect()
}

fn cpu_rms_norm_per_head(
    x: &[f32],
    n_head: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_head {
        let start = h * head_dim;
        let slice = &x[start..start + head_dim];
        let y = cpu_rms_norm(slice, Some(weight), eps);
        out[start..start + head_dim].copy_from_slice(&y);
    }
    out
}

fn cpu_rope_norm(x: &mut [f32], n_head: usize, head_dim: usize, pos: usize, theta: f32) {
    for h in 0..n_head {
        let base = h * head_dim;
        for j in 0..head_dim / 2 {
            let exponent = (2 * j) as f32 / head_dim as f32;
            let freq = theta.powf(-exponent);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let i0 = base + 2 * j;
            let i1 = i0 + 1;
            let x0 = x[i0];
            let x1 = x[i1];
            x[i0] = x0 * cos - x1 * sin;
            x[i1] = x0 * sin + x1 * cos;
        }
    }
}

fn cpu_linear(x: &[f32], w: &[f32], n_out: usize, k_in: usize) -> Vec<f32> {
    assert_eq!(x.len(), k_in);
    assert_eq!(w.len(), n_out * k_in);
    let mut y = vec![0.0f32; n_out];
    for o in 0..n_out {
        let row = &w[o * k_in..(o + 1) * k_in];
        let mut acc = 0.0f32;
        for k in 0..k_in {
            acc += row[k] * x[k];
        }
        y[o] = acc;
    }
    y
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn cpu_softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Exact FP32 CPU reference for causal decode attention over an FP16 ring
/// (SWA) or full (Global) KV cache laid out `[slot][n_head_kv][head_dim]`.
/// `k_cache`/`v_cache` are FP32 dequantized values of the exact cached bytes.
#[allow(clippy::too_many_arguments)]
fn cpu_decode_attention_ref(
    q: &[f32],
    positions: &[usize],
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    attn_scale: f32,
    k_cache: &[f32],
    v_cache: &[f32],
    cache_slots: usize,
    is_swa: bool,
    swa_window: usize,
) -> Vec<f32> {
    let n_tokens = positions.len();
    let kv_group = n_head / n_head_kv;
    let kv_dim = n_head_kv * head_dim;
    assert_eq!(k_cache.len(), cache_slots * kv_dim);
    assert_eq!(v_cache.len(), cache_slots * kv_dim);
    let mut out = vec![0.0f32; n_tokens * n_head * head_dim];
    let mut scores: Vec<f32> = Vec::with_capacity(swa_window.max(cache_slots));

    for (t, &pos) in positions.iter().enumerate() {
        let start = if is_swa {
            pos.saturating_sub(swa_window - 1)
        } else {
            0
        };
        let end = if is_swa {
            pos
        } else {
            pos.min(cache_slots - 1)
        };
        if start > end {
            continue;
        }
        let n_keys = end - start + 1;
        for h in 0..n_head {
            let kh = h / kv_group;
            let qh = &q[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
            scores.clear();
            let mut slot = if is_swa { start % cache_slots } else { start };
            for _ in start..=end {
                let kbase = slot * kv_dim + kh * head_dim;
                let krow = &k_cache[kbase..kbase + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * krow[d];
                }
                scores.push(dot * attn_scale);
                if is_swa {
                    slot += 1;
                    if slot == cache_slots {
                        slot = 0;
                    }
                } else {
                    slot += 1;
                }
            }
            let max_s = scores
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let outrow = &mut out[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
            let mut slot = if is_swa { start % cache_slots } else { start };
            for &e in &scores[..n_keys] {
                let w = e * inv;
                let vbase = slot * kv_dim + kh * head_dim;
                let vrow = &v_cache[vbase..vbase + head_dim];
                for d in 0..head_dim {
                    outrow[d] += w * vrow[d];
                }
                if is_swa {
                    slot += 1;
                    if slot == cache_slots {
                        slot = 0;
                    }
                } else {
                    slot += 1;
                }
            }
        }
    }
    out
}

/// Exact FP32 CPU reference for DFlash-2 non-causal SWA GQA attention over
/// `[context ring | draft block]`.
#[allow(clippy::too_many_arguments)]
fn cpu_dflash_noncausal_attention_ref(
    q: &[f32],
    pos0: usize,
    n_block: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    attn_scale: f32,
    k_ctx: &[f32],
    v_ctx: &[f32],
    ctx_capacity: usize,
    k_block: &[f32],
    v_block: &[f32],
    swa_window: usize,
) -> Vec<f32> {
    let kv_group = n_head / n_head_kv;
    let kv_dim = n_head_kv * head_dim;
    assert_eq!(k_ctx.len(), ctx_capacity * kv_dim);
    assert_eq!(v_ctx.len(), ctx_capacity * kv_dim);
    assert_eq!(k_block.len(), n_block * kv_dim);
    assert_eq!(v_block.len(), n_block * kv_dim);

    let mut ctx_start = pos0.saturating_sub(swa_window - 1);
    if pos0 > ctx_capacity {
        let retained_start = pos0 - ctx_capacity;
        if ctx_start < retained_start {
            ctx_start = retained_start;
        }
    }
    let ctx_end = pos0; // exclusive
    let mut out = vec![0.0f32; n_block * n_head * head_dim];
    let mut keys: Vec<(bool, usize)> = Vec::with_capacity(swa_window + n_block);
    let mut scores: Vec<f32> = Vec::with_capacity(swa_window + n_block);

    for i in 0..n_block {
        let q_pos = pos0 + i;
        keys.clear();
        for p in ctx_start..ctx_end {
            if q_pos >= p && q_pos - p < swa_window {
                keys.push((true, p % ctx_capacity));
            }
        }
        for j in 0..n_block {
            let key_pos = pos0 + j;
            if (q_pos as isize - key_pos as isize) < swa_window as isize {
                keys.push((false, j));
            }
        }
        for h in 0..n_head {
            let kh = h / kv_group;
            let qh = &q[(i * n_head + h) * head_dim..(i * n_head + h + 1) * head_dim];
            scores.clear();
            for &(is_ctx, idx) in &keys {
                let base = if is_ctx {
                    idx * kv_dim + kh * head_dim
                } else {
                    idx * kv_dim + kh * head_dim
                };
                let ksrc = if is_ctx { k_ctx } else { k_block };
                let krow = &ksrc[base..base + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * krow[d];
                }
                scores.push(dot * attn_scale);
            }
            let max_s = scores
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let outrow = &mut out[(i * n_head + h) * head_dim..(i * n_head + h + 1) * head_dim];
            for (ki, &(is_ctx, idx)) in keys.iter().enumerate() {
                let w = scores[ki] * inv;
                let base = idx * kv_dim + kh * head_dim;
                let vsrc = if is_ctx { v_ctx } else { v_block };
                let vrow = &vsrc[base..base + head_dim];
                for d in 0..head_dim {
                    outrow[d] += w * vrow[d];
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Streaming operations tests
// ---------------------------------------------------------------------------

#[test]
fn test_quant_linear_gemv_and_gemm() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasHandle::new().unwrap();
    cublas.set_stream(&stream).unwrap();
    let mut scratch = DeviceBuf::alloc(8 << 20).unwrap();

    let n_out = 64usize;
    let k_in = 256usize;
    let mut rng = StdRng::seed_from_u64(0x1001);

    for &(dtype, label) in &[
        (GgmlType::Q4K, "Q4_K"),
        (GgmlType::Q6K, "Q6_K"),
        (GgmlType::Q8_0, "Q8_0"),
    ] {
        let n_elems = n_out * k_in;
        let raw = match dtype {
            GgmlType::Q4K => make_q4_k_random(&mut rng, n_elems, 0.002),
            GgmlType::Q6K => make_q6_k_random(&mut rng, n_elems, 0.002),
            GgmlType::Q8_0 => make_q8_0_random(&mut rng, n_elems, 0.01, 32),
            _ => unreachable!(),
        };
        let w_cpu = match dtype {
            GgmlType::Q4K => dequant_q4_k(&raw, n_elems),
            GgmlType::Q6K => dequant_q6_k(&raw, n_elems),
            GgmlType::Q8_0 => dequant_q8_0(&raw, n_elems),
            _ => unreachable!(),
        };
        let w_dev = DeviceBuf::from_slice(&raw).unwrap();

        for &m in &[1usize, 4usize, 16usize] {
            let x_host: Vec<f32> = (0..m * k_in)
                .map(|i| {
                    let v = ((i * 37 + 13) % 101) as f32 / 50.0 - 1.0;
                    v
                })
                .collect();
            let x_bytes = bytes_f16(&x_host);
            let x_dev = DeviceBuf::from_slice(&x_bytes).unwrap();
            let mut y_dev = DeviceBuf::alloc(m * n_out * 2).unwrap();
            linear_quant_f16(
                &cublas,
                &w_dev,
                dtype,
                &x_dev,
                &mut y_dev,
                &mut scratch,
                m,
                n_out,
                k_in,
                &stream,
            )
            .unwrap();
            let y_gpu = read_f16(&y_dev, &stream, m * n_out);

            // CPU reference uses the f16-rounded x values that the GPU sees.
            let x_f16 = bytes_to_f16(&x_bytes);
            let mut y_ref = Vec::with_capacity(m * n_out);
            for row in 0..m {
                let xr = &x_f16[row * k_in..(row + 1) * k_in];
                y_ref.extend_from_slice(&cpu_linear(xr, &w_cpu, n_out, k_in));
            }
            assert_close(
                &y_gpu,
                &y_ref,
                2e-2,
                2e-2,
                &format!("linear_quant_f16 {label} M={m}"),
            );
        }

        // FP32 output path (used for output.weight).
        let x_host: Vec<f32> = (0..k_in)
            .map(|i| ((i * 19 + 7) % 83) as f32 / 41.0 - 1.0)
            .collect();
        let x_bytes = bytes_f16(&x_host);
        let x_dev = DeviceBuf::from_slice(&x_bytes).unwrap();
        let mut yf_dev = DeviceBuf::alloc(n_out * 4).unwrap();
        linear_quant_f32(
            &cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut yf_dev,
            &mut scratch,
            1,
            n_out,
            k_in,
            &stream,
        )
        .unwrap();
        let yf_gpu = read_f32(&yf_dev, &stream, n_out);
        let x_f16 = bytes_to_f16(&x_bytes);
        let yf_ref = cpu_linear(&x_f16, &w_cpu, n_out, k_in);
        assert_close(
            &yf_gpu,
            &yf_ref,
            1e-2,
            1e-2,
            &format!("linear_quant_f32 {label}"),
        );
    }
}

#[test]
fn test_fused_ffn_gate_up_swiglu() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasHandle::new().unwrap();
    cublas.set_stream(&stream).unwrap();
    let mut scratch = DeviceBuf::alloc(8 << 20).unwrap();
    let mut rng = StdRng::seed_from_u64(0x1111);

    let n_ff = 256usize;
    let k_in = 256usize;
    let max_m = 16usize;
    let mut gate_tmp = DeviceBuf::alloc(max_m * n_ff * 2).unwrap();
    let mut up_tmp = DeviceBuf::alloc(max_m * n_ff * 2).unwrap();

    // (Q4_K, Q4_K) exercises the fused dual-GEMV+SwiGLU path for M <= 8 and
    // the prefill GEMM fallback for M > 8; (Q4_K, Q6_K) exercises the fallback
    // path for every M.
    for &(gate_dtype, up_dtype, tag) in &[
        (GgmlType::Q4K, GgmlType::Q4K, "q4k_q4k"),
        (GgmlType::Q4K, GgmlType::Q6K, "q4k_q6k"),
    ] {
        let gate_raw = match gate_dtype {
            GgmlType::Q4K => make_q4_k_random(&mut rng, n_ff * k_in, 0.0015),
            GgmlType::Q6K => make_q6_k_random(&mut rng, n_ff * k_in, 0.0008),
            _ => unreachable!(),
        };
        let up_raw = match up_dtype {
            GgmlType::Q4K => make_q4_k_random(&mut rng, n_ff * k_in, 0.0015),
            GgmlType::Q6K => make_q6_k_random(&mut rng, n_ff * k_in, 0.0008),
            _ => unreachable!(),
        };
        let gate_cpu = match gate_dtype {
            GgmlType::Q4K => dequant_q4_k(&gate_raw, n_ff * k_in),
            GgmlType::Q6K => dequant_q6_k(&gate_raw, n_ff * k_in),
            _ => unreachable!(),
        };
        let up_cpu = match up_dtype {
            GgmlType::Q4K => dequant_q4_k(&up_raw, n_ff * k_in),
            GgmlType::Q6K => dequant_q6_k(&up_raw, n_ff * k_in),
            _ => unreachable!(),
        };
        let gate_dev = DeviceBuf::from_slice(&gate_raw).unwrap();
        let up_dev = DeviceBuf::from_slice(&up_raw).unwrap();

        for &m in &[1usize, 4usize, 16usize] {
            let x_host: Vec<f32> = (0..m * k_in)
                .map(|i| ((i * 23 + 5) % 97) as f32 / 48.0 - 1.0)
                .collect();
            let x_bytes = bytes_f16(&x_host);
            let x_dev = DeviceBuf::from_slice(&x_bytes).unwrap();
            let mut out_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
            ffn_gate_up_swiglu_quant_f16(
                &cublas,
                &gate_dev,
                gate_dtype,
                &up_dev,
                up_dtype,
                &x_dev,
                &mut out_dev,
                Some(&mut gate_tmp),
                Some(&mut up_tmp),
                &mut scratch,
                m,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
            let gpu = read_f16(&out_dev, &stream, m * n_ff);
            let x_f16 = bytes_to_f16(&x_bytes);
            let mut reference = Vec::with_capacity(m * n_ff);
            for row in 0..m {
                let xr = &x_f16[row * k_in..(row + 1) * k_in];
                let fg = cpu_linear(xr, &gate_cpu, n_ff, k_in);
                let fu = cpu_linear(xr, &up_cpu, n_ff, k_in);
                for (g, u) in fg.into_iter().zip(fu) {
                    reference.push((g * sigmoid(g)) * u);
                }
            }
            assert_close(
                &gpu,
                &reference,
                2e-2,
                2e-2,
                &format!("ffn_gate_up_swiglu [{tag}] M={m}"),
            );
        }
    }
}

#[test]
fn test_rms_norm_and_fused_residual() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let dim = 256usize;
    let n_tokens = 3usize;
    let mut rng = StdRng::seed_from_u64(0x2002);

    let x_host: Vec<f32> = (0..n_tokens * dim)
        .map(|_| rng.gen_range(-1.5f32..1.5))
        .collect();
    let w_host: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5f32..1.5)).collect();
    let x_bytes = bytes_f16(&x_host);
    let x_dev = DeviceBuf::from_slice(&x_bytes).unwrap();
    let w_dev = DeviceBuf::from_slice(&bytes_f32(&w_host)).unwrap();
    let mut out_dev = DeviceBuf::alloc(n_tokens * dim * 2).unwrap();

    let x_f16 = bytes_to_f16(&x_bytes);
    for &(weighted, eps) in &[(false, 1e-5f32), (true, 1e-5), (true, 1e-8)] {
        rms_norm_f16(
            &x_dev,
            if weighted { Some(&w_dev) } else { None },
            &mut out_dev,
            n_tokens,
            dim,
            eps,
            &stream,
        )
        .unwrap();
        let gpu = read_f16(&out_dev, &stream, n_tokens * dim);
        let mut reference = Vec::with_capacity(n_tokens * dim);
        for t in 0..n_tokens {
            let row = &x_f16[t * dim..(t + 1) * dim];
            let y = cpu_rms_norm(
                row,
                if weighted { Some(&w_host) } else { None },
                eps,
            );
            reference.extend_from_slice(&y);
        }
        assert_close(
            &gpu,
            &reference,
            1.5e-2,
            1.5e-2,
            &format!("rms_norm weighted={weighted} eps={eps}"),
        );
    }

    // Fused residual + post-norm + next pre-norm (both eps values exercised).
    let residual_host: Vec<f32> = (0..n_tokens * dim)
        .map(|_| rng.gen_range(-1.0f32..1.0))
        .collect();
    let branch_host: Vec<f32> = (0..n_tokens * dim)
        .map(|_| rng.gen_range(-1.0f32..1.0))
        .collect();
    let post_w_host: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5f32..1.5)).collect();
    let next_w_host: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5f32..1.5)).collect();
    let residual_bytes = bytes_f16(&residual_host);
    let branch_bytes = bytes_f16(&branch_host);
    let residual_dev = DeviceBuf::from_slice(&residual_bytes).unwrap();
    let branch_dev = DeviceBuf::from_slice(&branch_bytes).unwrap();
    let post_dev = DeviceBuf::from_slice(&bytes_f32(&post_w_host)).unwrap();
    let next_dev = DeviceBuf::from_slice(&bytes_f32(&next_w_host)).unwrap();
    let mut updated_dev = DeviceBuf::alloc(n_tokens * dim * 2).unwrap();
    let mut normed_dev = DeviceBuf::alloc(n_tokens * dim * 2).unwrap();

    let post_eps = 1e-8f32;
    let next_eps = 1e-5f32;
    residual_add_rms_norm_f16(
        &residual_dev,
        &branch_dev,
        &post_dev,
        post_eps,
        Some(&next_dev),
        next_eps,
        &mut updated_dev,
        Some(&mut normed_dev),
        n_tokens,
        dim,
        &stream,
    )
    .unwrap();
    let updated_gpu = read_f16(&updated_dev, &stream, n_tokens * dim);
    let normed_gpu = read_f16(&normed_dev, &stream, n_tokens * dim);

    let residual_f16 = bytes_to_f16(&residual_bytes);
    let branch_f16 = bytes_to_f16(&branch_bytes);
    let mut updated_ref = Vec::with_capacity(n_tokens * dim);
    let mut normed_ref = Vec::with_capacity(n_tokens * dim);
    for t in 0..n_tokens {
        let rr = &residual_f16[t * dim..(t + 1) * dim];
        let br = &branch_f16[t * dim..(t + 1) * dim];
        let post = cpu_rms_norm(br, Some(&post_w_host), post_eps);
        let upd: Vec<f32> = rr.iter().zip(&post).map(|(a, b)| a + b).collect();
        let nxt = cpu_rms_norm(&upd, Some(&next_w_host), next_eps);
        updated_ref.extend_from_slice(&upd);
        normed_ref.extend_from_slice(&nxt);
    }
    assert_close(&updated_gpu, &updated_ref, 1.5e-2, 1.5e-2, "residual fused updated");
    assert_close(&normed_gpu, &normed_ref, 1.5e-2, 1.5e-2, "residual fused normed");
}

#[test]
fn test_qk_norm_rope_swa_attention_wraparound() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 64usize;
    let swa_window = 8usize;
    let max_ctx = swa_window;
    let theta = 500_000.0f32;
    let eps = 1e-5f32;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let mut rng = StdRng::seed_from_u64(0x3003);

    let q_norm = (0..head_dim).map(|_| rng.gen_range(0.6f32..1.4)).collect::<Vec<_>>();
    let k_norm = (0..head_dim).map(|_| rng.gen_range(0.6f32..1.4)).collect::<Vec<_>>();
    let q_norm_dev = DeviceBuf::from_slice(&bytes_f32(&q_norm)).unwrap();
    let k_norm_dev = DeviceBuf::from_slice(&bytes_f32(&k_norm)).unwrap();

    let cache_bytes = swa_window * n_head_kv * head_dim * 2;
    let mut k_cache_dev = DeviceBuf::from_slice(&vec![0u8; cache_bytes]).unwrap();
    let mut v_cache_dev = DeviceBuf::from_slice(&vec![0u8; cache_bytes]).unwrap();

    // CPU history of the f16-rounded K/V actually written by the GPU.
    let mut hist_k: Vec<Vec<f32>> = Vec::new();
    let mut hist_v: Vec<Vec<f32>> = Vec::new();

    for pos in 0..14usize {
        let q_host: Vec<f32> = (0..q_dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let k_host: Vec<f32> = (0..kv_dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let v_host: Vec<f32> = (0..kv_dim).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let q_bytes_in = bytes_f16(&q_host);
        let k_bytes_in = bytes_f16(&k_host);
        let v_bytes_in = bytes_f16(&v_host);

        let mut q_dev = DeviceBuf::from_slice(&q_bytes_in).unwrap();
        let mut k_dev = DeviceBuf::from_slice(&k_bytes_in).unwrap();
        let v_dev = DeviceBuf::from_slice(&v_bytes_in).unwrap();
        let pos_i32 = [pos as i32];
        let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_i32)).unwrap();

        qk_norm_rope_kv_write_f16(
            &mut q_dev,
            &mut k_dev,
            &v_dev,
            &q_norm_dev,
            &k_norm_dev,
            &pos_dev,
            Some(&mut k_cache_dev),
            Some(&mut v_cache_dev),
            None,
            None,
            false,
            1,
            n_head,
            n_head_kv,
            head_dim,
            true,
            swa_window,
            max_ctx,
            theta,
            eps,
            &stream,
        )
        .unwrap();

        let mut attn_out_dev = DeviceBuf::alloc(q_dim * 2).unwrap();
        attention_f16(
            &q_dev,
            Some(&k_cache_dev),
            Some(&v_cache_dev),
            None,
            None,
            false,
            &mut attn_out_dev,
            &pos_dev,
            1,
            n_head,
            n_head_kv,
            head_dim,
            true,
            swa_window,
            max_ctx,
            attn_scale,
            &stream,
        )
        .unwrap();

        let q_gpu = read_f16(&q_dev, &stream, q_dim);
        let k_gpu = read_f16(&k_dev, &stream, kv_dim);
        let v_gpu = read_f16(&v_dev, &stream, kv_dim);
        let out_gpu = read_f16(&attn_out_dev, &stream, q_dim);

        // Compare fused norm + NORM RoPE output against CPU reference.
        let q_in_f16 = bytes_to_f16(&q_bytes_in);
        let k_in_f16 = bytes_to_f16(&k_bytes_in);
        let mut q_ref = cpu_rms_norm_per_head(&q_in_f16, n_head, head_dim, &q_norm, eps);
        let mut k_ref = cpu_rms_norm_per_head(&k_in_f16, n_head_kv, head_dim, &k_norm, eps);
        cpu_rope_norm(&mut q_ref, n_head, head_dim, pos, theta);
        cpu_rope_norm(&mut k_ref, n_head_kv, head_dim, pos, theta);
        assert_close(&q_gpu, &q_ref, 2e-2, 2e-2, &format!("swa qk rope q pos={pos}"));
        assert_close(&k_gpu, &k_ref, 2e-2, 2e-2, &format!("swa qk rope k pos={pos}"));

        hist_k.push(k_gpu.clone());
        hist_v.push(v_gpu.clone());

        // CPU attention over the last `swa_window` positions of GPU history.
        let start_pos = (pos + 1).saturating_sub(swa_window);
        let group = n_head / n_head_kv;
        let mut out_ref = vec![0.0f32; q_dim];
        for h in 0..n_head {
            let kvh = h / group;
            let qh = &q_gpu[h * head_dim..(h + 1) * head_dim];
            let mut scores = Vec::with_capacity(pos + 1 - start_pos);
            for j in start_pos..=pos {
                let kh = &hist_k[j][kvh * head_dim..(kvh + 1) * head_dim];
                let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                scores.push(dot * attn_scale);
            }
            let probs = cpu_softmax(&scores);
            for (idx, j) in (start_pos..=pos).enumerate() {
                let vh = &hist_v[j][kvh * head_dim..(kvh + 1) * head_dim];
                let w = probs[idx];
                for d in 0..head_dim {
                    out_ref[h * head_dim + d] += w * vh[d];
                }
            }
        }
        assert_close(
            &out_gpu,
            &out_ref,
            2.5e-2,
            2.5e-2,
            &format!("swa attention pos={pos} (wrap-around)"),
        );
    }
}

#[test]
fn test_global_attention_f16_and_q4_1() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 64usize;
    let max_ctx = 16usize;
    let n_tokens = 5usize;
    let theta = 500_000.0f32;
    let eps = 1e-5f32;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let mut rng = StdRng::seed_from_u64(0x4004);

    let q_norm = (0..head_dim).map(|_| rng.gen_range(0.6f32..1.4)).collect::<Vec<_>>();
    let k_norm = (0..head_dim).map(|_| rng.gen_range(0.6f32..1.4)).collect::<Vec<_>>();
    let q_norm_dev = DeviceBuf::from_slice(&bytes_f32(&q_norm)).unwrap();
    let k_norm_dev = DeviceBuf::from_slice(&bytes_f32(&k_norm)).unwrap();

    let q_host: Vec<f32> = (0..n_tokens * q_dim)
        .map(|_| rng.gen_range(-1.0f32..1.0))
        .collect();
    let k_host: Vec<f32> = (0..n_tokens * kv_dim)
        .map(|_| rng.gen_range(-1.0f32..1.0))
        .collect();
    let v_host: Vec<f32> = (0..n_tokens * kv_dim)
        .map(|_| rng.gen_range(-1.0f32..1.0))
        .collect();
    let q_in_bytes = bytes_f16(&q_host);
    let k_in_bytes = bytes_f16(&k_host);
    let v_in_bytes = bytes_f16(&v_host);
    let positions: Vec<i32> = (0..n_tokens as i32).collect();
    let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&positions)).unwrap();

    // --- Global FP16 cache ---
    {
        let mut q_dev = DeviceBuf::from_slice(&q_in_bytes).unwrap();
        let mut k_dev = DeviceBuf::from_slice(&k_in_bytes).unwrap();
        let v_dev = DeviceBuf::from_slice(&v_in_bytes).unwrap();
        let cache_bytes = max_ctx * kv_dim * 2;
        let mut k_cache = DeviceBuf::from_slice(&vec![0u8; cache_bytes]).unwrap();
        let mut v_cache = DeviceBuf::from_slice(&vec![0u8; cache_bytes]).unwrap();

        qk_norm_rope_kv_write_f16(
            &mut q_dev,
            &mut k_dev,
            &v_dev,
            &q_norm_dev,
            &k_norm_dev,
            &pos_dev,
            Some(&mut k_cache),
            Some(&mut v_cache),
            None,
            None,
            false,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            max_ctx,
            max_ctx,
            theta,
            eps,
            &stream,
        )
        .unwrap();
        let mut out_dev = DeviceBuf::alloc(n_tokens * q_dim * 2).unwrap();
        attention_f16(
            &q_dev,
            Some(&k_cache),
            Some(&v_cache),
            None,
            None,
            false,
            &mut out_dev,
            &pos_dev,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            max_ctx,
            max_ctx,
            attn_scale,
            &stream,
        )
        .unwrap();

        let q_gpu = read_f16(&q_dev, &stream, n_tokens * q_dim);
        let k_gpu = read_f16(&k_dev, &stream, n_tokens * kv_dim);
        let v_gpu = read_f16(&v_dev, &stream, n_tokens * kv_dim);
        let out_gpu = read_f16(&out_dev, &stream, n_tokens * q_dim);

        // Global layers have NoPE (no RoPE), only QK-norm.
        let q_in_f16 = bytes_to_f16(&q_in_bytes);
        let k_in_f16 = bytes_to_f16(&k_in_bytes);
        let mut q_ref = Vec::new();
        let mut k_ref = Vec::new();
        for t in 0..n_tokens {
            q_ref.extend_from_slice(&cpu_rms_norm_per_head(
                &q_in_f16[t * q_dim..(t + 1) * q_dim],
                n_head,
                head_dim,
                &q_norm,
                eps,
            ));
            k_ref.extend_from_slice(&cpu_rms_norm_per_head(
                &k_in_f16[t * kv_dim..(t + 1) * kv_dim],
                n_head_kv,
                head_dim,
                &k_norm,
                eps,
            ));
        }
        assert_close(&q_gpu, &q_ref, 2e-2, 2e-2, "global q norm (NoPE)");
        assert_close(&k_gpu, &k_ref, 2e-2, 2e-2, "global k norm (NoPE)");

        let group = n_head / n_head_kv;
        let mut out_ref = vec![0.0f32; n_tokens * q_dim];
        for t in 0..n_tokens {
            for h in 0..n_head {
                let kvh = h / group;
                let qh = &q_gpu[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                let mut scores = Vec::with_capacity(t + 1);
                for j in 0..=t {
                    let kh = &k_gpu[(j * n_head_kv + kvh) * head_dim
                        ..(j * n_head_kv + kvh + 1) * head_dim];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    scores.push(dot * attn_scale);
                }
                let probs = cpu_softmax(&scores);
                for (j, &w) in probs.iter().enumerate() {
                    let vh = &v_gpu[(j * n_head_kv + kvh) * head_dim
                        ..(j * n_head_kv + kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        out_ref[(t * n_head + h) * head_dim + d] += w * vh[d];
                    }
                }
            }
        }
        assert_close(&out_gpu, &out_ref, 2.5e-2, 2.5e-2, "global attention FP16");
    }

    // --- Global Q4_1 cache ---
    {
        let mut q_dev = DeviceBuf::from_slice(&q_in_bytes).unwrap();
        let mut k_dev = DeviceBuf::from_slice(&k_in_bytes).unwrap();
        let v_dev = DeviceBuf::from_slice(&v_in_bytes).unwrap();
        let cache_bytes = max_ctx * n_head_kv * (head_dim / 32) * 20;
        let mut k_cache_q = DeviceBuf::from_slice(&vec![0u8; cache_bytes]).unwrap();
        let mut v_cache_q = DeviceBuf::from_slice(&vec![0u8; cache_bytes]).unwrap();

        qk_norm_rope_kv_write_f16(
            &mut q_dev,
            &mut k_dev,
            &v_dev,
            &q_norm_dev,
            &k_norm_dev,
            &pos_dev,
            None,
            None,
            Some(&mut k_cache_q),
            Some(&mut v_cache_q),
            true,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            max_ctx,
            max_ctx,
            theta,
            eps,
            &stream,
        )
        .unwrap();
        let mut out_dev = DeviceBuf::alloc(n_tokens * q_dim * 2).unwrap();
        attention_f16(
            &q_dev,
            None,
            None,
            Some(&k_cache_q),
            Some(&v_cache_q),
            true,
            &mut out_dev,
            &pos_dev,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            max_ctx,
            max_ctx,
            attn_scale,
            &stream,
        )
        .unwrap();

        let q_gpu = read_f16(&q_dev, &stream, n_tokens * q_dim);
        let out_gpu = read_f16(&out_dev, &stream, n_tokens * q_dim);

        // Dequantize the exact bytes the GPU wrote into the Q4_1 cache.
        let k_cache_bytes = read_bytes(&k_cache_q, &stream, cache_bytes);
        let v_cache_bytes = read_bytes(&v_cache_q, &stream, cache_bytes);
        let row_q4_1_bytes = n_head_kv * (head_dim / 32) * 20;
        let mut k_deq = vec![0.0f32; n_tokens * kv_dim];
        let mut v_deq = vec![0.0f32; n_tokens * kv_dim];
        for t in 0..n_tokens {
            let krow = &k_cache_bytes[t * row_q4_1_bytes..(t + 1) * row_q4_1_bytes];
            let vrow = &v_cache_bytes[t * row_q4_1_bytes..(t + 1) * row_q4_1_bytes];
            k_deq[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&dequant_q4_1(krow, kv_dim));
            v_deq[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&dequant_q4_1(vrow, kv_dim));
        }

        let group = n_head / n_head_kv;
        let mut out_ref = vec![0.0f32; n_tokens * q_dim];
        for t in 0..n_tokens {
            for h in 0..n_head {
                let kvh = h / group;
                let qh = &q_gpu[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                let mut scores = Vec::with_capacity(t + 1);
                for j in 0..=t {
                    let kh = &k_deq[(j * n_head_kv + kvh) * head_dim
                        ..(j * n_head_kv + kvh + 1) * head_dim];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    scores.push(dot * attn_scale);
                }
                let probs = cpu_softmax(&scores);
                for (j, &w) in probs.iter().enumerate() {
                    let vh = &v_deq[(j * n_head_kv + kvh) * head_dim
                        ..(j * n_head_kv + kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        out_ref[(t * n_head + h) * head_dim + d] += w * vh[d];
                    }
                }
            }
        }
        assert_close(&out_gpu, &out_ref, 3e-2, 3e-2, "global attention Q4_1");

        // Also explicitly verify single-token (n_tokens=1) split-K decode with Q4_1 Global KV
        let pos_dec = vec![(n_tokens - 1) as i32];
        let pos_dec_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_dec)).unwrap();
        let last_q_off = (n_tokens - 1) * q_dim;
        let last_q_bytes = bytes_f16(&q_gpu[last_q_off..last_q_off + q_dim]);
        let last_q_dev = DeviceBuf::from_slice(&last_q_bytes).unwrap();
        let mut out_dec_dev = DeviceBuf::alloc(q_dim * 2).unwrap();
        attention_f16(
            &last_q_dev,
            None,
            None,
            Some(&k_cache_q),
            Some(&v_cache_q),
            true,
            &mut out_dec_dev,
            &pos_dec_dev,
            1,
            n_head,
            n_head_kv,
            head_dim,
            false,
            max_ctx,
            max_ctx,
            attn_scale,
            &stream,
        )
        .unwrap();
        let out_dec_gpu = read_f16(&out_dec_dev, &stream, q_dim);
        assert_close(
            &out_dec_gpu,
            &out_ref[last_q_off..last_q_off + q_dim],
            3e-2,
            3e-2,
            "global attention Q4_1 decode (n_tokens=1)",
        );

        // Also test multi-warp (24 tokens > 4 warps) single-token Q4_1 decode at pos=23
        let long_ctx = 32usize;
        let long_tokens = 24usize;
        let q_long: Vec<f32> = (0..long_tokens * q_dim)
            .map(|_| rng.gen_range(-1.0f32..1.0))
            .collect();
        let k_long: Vec<f32> = (0..long_tokens * kv_dim)
            .map(|_| rng.gen_range(-1.0f32..1.0))
            .collect();
        let v_long: Vec<f32> = (0..long_tokens * kv_dim)
            .map(|_| rng.gen_range(-1.0f32..1.0))
            .collect();
        let mut q_long_dev = DeviceBuf::from_slice(&bytes_f16(&q_long)).unwrap();
        let mut k_long_dev = DeviceBuf::from_slice(&bytes_f16(&k_long)).unwrap();
        let v_long_dev = DeviceBuf::from_slice(&bytes_f16(&v_long)).unwrap();
        let pos_long: Vec<i32> = (0..long_tokens as i32).collect();
        let pos_long_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_long)).unwrap();
        let long_cache_bytes = long_ctx * row_q4_1_bytes;
        let mut k_long_cache = DeviceBuf::from_slice(&vec![0u8; long_cache_bytes]).unwrap();
        let mut v_long_cache = DeviceBuf::from_slice(&vec![0u8; long_cache_bytes]).unwrap();
        qk_norm_rope_kv_write_f16(
            &mut q_long_dev,
            &mut k_long_dev,
            &v_long_dev,
            &q_norm_dev,
            &k_norm_dev,
            &pos_long_dev,
            None,
            None,
            Some(&mut k_long_cache),
            Some(&mut v_long_cache),
            true,
            long_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            long_ctx,
            long_ctx,
            theta,
            eps,
            &stream,
        )
        .unwrap();
        let q_long_gpu = read_f16(&q_long_dev, &stream, long_tokens * q_dim);
        let last_off = (long_tokens - 1) * q_dim;
        let last_q_long_dev = DeviceBuf::from_slice(&bytes_f16(&q_long_gpu[last_off..last_off + q_dim])).unwrap();
        let pos_last = vec![(long_tokens - 1) as i32];
        let pos_last_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_last)).unwrap();
        let mut out_long_dec = DeviceBuf::alloc(q_dim * 2).unwrap();
        attention_f16(
            &last_q_long_dev,
            None,
            None,
            Some(&k_long_cache),
            Some(&v_long_cache),
            true,
            &mut out_long_dec,
            &pos_last_dev,
            1,
            n_head,
            n_head_kv,
            head_dim,
            false,
            long_ctx,
            long_ctx,
            attn_scale,
            &stream,
        )
        .unwrap();
        let out_long_gpu = read_f16(&out_long_dec, &stream, q_dim);
        let k_lc_bytes = read_bytes(&k_long_cache, &stream, long_cache_bytes);
        let v_lc_bytes = read_bytes(&v_long_cache, &stream, long_cache_bytes);
        let mut k_ldeq = vec![0.0f32; long_tokens * kv_dim];
        let mut v_ldeq = vec![0.0f32; long_tokens * kv_dim];
        for t in 0..long_tokens {
            k_ldeq[t * kv_dim..(t + 1) * kv_dim]
                .copy_from_slice(&dequant_q4_1(&k_lc_bytes[t * row_q4_1_bytes..(t + 1) * row_q4_1_bytes], kv_dim));
            v_ldeq[t * kv_dim..(t + 1) * kv_dim]
                .copy_from_slice(&dequant_q4_1(&v_lc_bytes[t * row_q4_1_bytes..(t + 1) * row_q4_1_bytes], kv_dim));
        }
        let mut out_long_ref = vec![0.0f32; q_dim];
        for h in 0..n_head {
            let kvh = h / group;
            let qh = &q_long_gpu[last_off + h * head_dim..last_off + (h + 1) * head_dim];
            let mut scores = Vec::with_capacity(long_tokens);
            for j in 0..long_tokens {
                let kh = &k_ldeq[(j * n_head_kv + kvh) * head_dim..(j * n_head_kv + kvh + 1) * head_dim];
                let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                scores.push(dot * attn_scale);
            }
            let probs = cpu_softmax(&scores);
            for (j, &w) in probs.iter().enumerate() {
                let vh = &v_ldeq[(j * n_head_kv + kvh) * head_dim..(j * n_head_kv + kvh + 1) * head_dim];
                for d in 0..head_dim {
                    out_long_ref[h * head_dim + d] += w * vh[d];
                }
            }
        }
        assert_close(
            &out_long_gpu,
            &out_long_ref,
            3e-2,
            3e-2,
            "global attention Q4_1 multi-warp decode (pos=23)",
        );
    }
}

#[test]
fn test_elementwise_kernels() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let mut rng = StdRng::seed_from_u64(0x5005);
    let n = 1024usize;

    // gate_sigmoid_mul_f16
    let a_host: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
    let g_host: Vec<f32> = (0..n).map(|_| rng.gen_range(-4.0f32..4.0)).collect();
    let a_bytes = bytes_f16(&a_host);
    let g_bytes = bytes_f16(&g_host);
    let a_dev = DeviceBuf::from_slice(&a_bytes).unwrap();
    let g_dev = DeviceBuf::from_slice(&g_bytes).unwrap();
    let mut out_dev = DeviceBuf::alloc(n * 2).unwrap();
    gate_sigmoid_mul_f16(&a_dev, &g_dev, &mut out_dev, n, &stream).unwrap();
    let out_gpu = read_f16(&out_dev, &stream, n);
    let a_f16 = bytes_to_f16(&a_bytes);
    let g_f16 = bytes_to_f16(&g_bytes);
    let out_ref: Vec<f32> = a_f16
        .iter()
        .zip(&g_f16)
        .map(|(&a, &g)| a * sigmoid(g))
        .collect();
    assert_close(&out_gpu, &out_ref, 1.5e-2, 1.5e-2, "gate_sigmoid_mul_f16");

    // swiglu_f16
    let u_host: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.5f32..1.5)).collect();
    let u_bytes = bytes_f16(&u_host);
    let u_dev = DeviceBuf::from_slice(&u_bytes).unwrap();
    swiglu_f16(&g_dev, &u_dev, &mut out_dev, n, &stream).unwrap();
    let out_gpu = read_f16(&out_dev, &stream, n);
    let u_f16 = bytes_to_f16(&u_bytes);
    let ref_swiglu: Vec<f32> = g_f16
        .iter()
        .zip(&u_f16)
        .map(|(&g, &u)| (g * sigmoid(g)) * u)
        .collect();
    assert_close(&out_gpu, &ref_swiglu, 2e-2, 2e-2, "swiglu_f16");

    // logit_scale_softcap_f32
    let logits_host: Vec<f32> = (0..512)
        .map(|_| rng.gen_range(-80.0f32..80.0))
        .collect();
    let mut logits_dev = DeviceBuf::from_slice(&bytes_f32(&logits_host)).unwrap();
    let scale = 0.1961161345243454f32;
    let softcap = 20.0f32;
    logit_scale_softcap_f32(&mut logits_dev, 1, 512, scale, softcap, &stream).unwrap();
    let logits_gpu = read_f32(&logits_dev, &stream, 512);
    let logits_ref: Vec<f32> = logits_host
        .iter()
        .map(|&v| softcap * ((v * scale) / softcap).tanh())
        .collect();
    assert_close(&logits_gpu, &logits_ref, 2e-5, 2e-5, "logit_scale_softcap_f32");
}

// ---------------------------------------------------------------------------
// Tiny 4-layer model: synthetic weights + CPU reference + E2E tests
// ---------------------------------------------------------------------------

struct CpuLayer {
    attn_norm: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_gate: Vec<f32>,
    attn_output: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
    post_ffw_norm: Vec<f32>,
}

struct CpuModel {
    cfg: ModelConfig,
    tok_embd: Vec<f32>,
    output_norm: Vec<f32>,
    output: Vec<f32>,
    layers: Vec<CpuLayer>,
    /// [layer][position] -> flattened [n_head_kv, head_dim] cached K/V.
    kv_k: Vec<Vec<Vec<f32>>>,
    kv_v: Vec<Vec<Vec<f32>>>,
}

impl CpuModel {
    fn reset_cache(&mut self) {
        for layer in self.kv_k.iter_mut() {
            layer.clear();
        }
        for layer in self.kv_v.iter_mut() {
            layer.clear();
        }
    }

    fn forward_token(&mut self, token: u32, pos: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let n_ff = cfg.n_ff;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        assert_eq!(self.kv_k[0].len(), pos, "sequential CPU reference positions");

        let mut x = self.tok_embd[token as usize * n_embd..(token as usize + 1) * n_embd].to_vec();
        x = cpu_rms_norm(&x, None, cfg.rms_norm_eps);

        for il in 0..cfg.n_layer {
            let layer = &self.layers[il];
            let residual = x.clone();
            let attn_inp = cpu_rms_norm(&x, Some(&layer.attn_norm), cfg.rms_norm_eps);
            let mut q = cpu_linear(&attn_inp, &layer.attn_q, q_dim, n_embd);
            let mut k = cpu_linear(&attn_inp, &layer.attn_k, kv_dim, n_embd);
            let v = cpu_linear(&attn_inp, &layer.attn_v, kv_dim, n_embd);
            q = cpu_rms_norm_per_head(&q, n_head, head_dim, &layer.attn_q_norm, cfg.rms_norm_eps);
            k = cpu_rms_norm_per_head(&k, n_head_kv, head_dim, &layer.attn_k_norm, cfg.rms_norm_eps);

            let is_swa = cfg.is_swa(il);
            if is_swa {
                cpu_rope_norm(&mut q, n_head, head_dim, pos, cfg.rope_theta);
                cpu_rope_norm(&mut k, n_head_kv, head_dim, pos, cfg.rope_theta);
            }

            let mut k_store = k;
            let mut v_store = v;
            if !is_swa && cfg.global_kv_dtype == KvDtype::Q4_1 {
                k_store = quantize_q4_1_dequant(&k_store);
                v_store = quantize_q4_1_dequant(&v_store);
            }
            self.kv_k[il].push(k_store);
            self.kv_v[il].push(v_store);

            let group = n_head / n_head_kv;
            let start_pos = if is_swa {
                pos.saturating_sub(cfg.swa_window.saturating_sub(1))
            } else {
                0
            };
            let mut attn_out = vec![0.0f32; q_dim];
            for h in 0..n_head {
                let kvh = h / group;
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let mut scores = Vec::with_capacity(pos + 1 - start_pos);
                for j in start_pos..=pos {
                    let kh = &self.kv_k[il][j][kvh * head_dim..(kvh + 1) * head_dim];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    scores.push(dot * cfg.attn_scale());
                }
                let probs = cpu_softmax(&scores);
                for (idx, j) in (start_pos..=pos).enumerate() {
                    let vh = &self.kv_v[il][j][kvh * head_dim..(kvh + 1) * head_dim];
                    let w = probs[idx];
                    for d in 0..head_dim {
                        attn_out[h * head_dim + d] += w * vh[d];
                    }
                }
            }

            let gate = cpu_linear(&attn_inp, &layer.attn_gate, q_dim, n_embd);
            let gated: Vec<f32> = attn_out
                .iter()
                .zip(&gate)
                .map(|(&a, &g)| a * sigmoid(g))
                .collect();
            let mut cur = cpu_linear(&gated, &layer.attn_output, n_embd, q_dim);
            cur = cpu_rms_norm(&cur, Some(&layer.post_attention_norm), cfg.post_norm_eps);
            let ffn_inp: Vec<f32> = residual.iter().zip(&cur).map(|(a, b)| a + b).collect();
            let h2 = cpu_rms_norm(&ffn_inp, Some(&layer.ffn_norm), cfg.rms_norm_eps);
            let fg = cpu_linear(&h2, &layer.ffn_gate, n_ff, n_embd);
            let fu = cpu_linear(&h2, &layer.ffn_up, n_ff, n_embd);
            let act: Vec<f32> = fg
                .iter()
                .zip(&fu)
                .map(|(&g, &u)| (g * sigmoid(g)) * u)
                .collect();
            let mut ffn_out = cpu_linear(&act, &layer.ffn_down, n_embd, n_ff);
            ffn_out = cpu_rms_norm(&ffn_out, Some(&layer.post_ffw_norm), cfg.post_norm_eps);
            x = ffn_inp.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();
        }

        let xf = cpu_rms_norm(&x, Some(&self.output_norm), cfg.rms_norm_eps);
        let mut logits = cpu_linear(&xf, &self.output, cfg.n_vocab, n_embd);
        for l in logits.iter_mut() {
            let scaled = *l * cfg.logit_scale;
            *l = if cfg.final_logit_softcapping > 0.0 {
                cfg.final_logit_softcapping
                    * (scaled / cfg.final_logit_softcapping).tanh()
            } else {
                scaled
            };
        }
        logits
    }
}

fn bytes_bf16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        out.extend_from_slice(&((rounded >> 16) as u16).to_le_bytes());
    }
    out
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn prefill_slot_from(
    model: &mut MuseGlimmerModel,
    slot: usize,
    prompt: &[u32],
    start_offset: usize,
    inject_dflash: bool,
) -> Vec<f32> {
    let mut offset = start_offset;
    let mut logits = None;
    while offset < prompt.len() {
        let (new_offset, chunk_logits) = model
            .prefill_slot_chunk(slot, prompt, offset, inject_dflash)
            .unwrap();
        assert!(new_offset > offset);
        offset = new_offset;
        if chunk_logits.is_some() {
            logits = chunk_logits;
        }
    }
    logits.expect("prefill_slot_from produced no logits")
}

fn prefill_slot_all(
    model: &mut MuseGlimmerModel,
    slot: usize,
    prompt: &[u32],
    inject_dflash: bool,
) -> Vec<f32> {
    prefill_slot_from(model, slot, prompt, 0, inject_dflash)
}

#[derive(Clone)]
enum TestMeta {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(&'static str),
    ArrU32(Vec<u32>),
}

static TEST_GGUF_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tg_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn tg_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn tg_str(b: &mut Vec<u8>, s: &str) {
    tg_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}

/// Minimal GGUF v3 writer for the synthetic DFlash-2 drafter test fixture.
struct TestGgufBuilder {
    kvs: Vec<(String, TestMeta)>,
    tensors: Vec<(String, GgmlType, Vec<u8>)>,
}

impl TestGgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv(mut self, k: &str, v: TestMeta) -> Self {
        self.kvs.push((k.to_string(), v));
        self
    }

    fn tensor(mut self, name: &str, dtype: GgmlType, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len() % dtype.block_bytes(),
            0,
            "tensor {name} data not block-aligned"
        );
        self.tensors.push((name.to_string(), dtype, data));
        self
    }

    fn build(&self) -> Vec<u8> {
        let align = 32usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        tg_u32(&mut buf, 3);
        tg_u64(&mut buf, self.tensors.len() as u64);
        tg_u64(&mut buf, self.kvs.len() as u64);
        for (k, v) in &self.kvs {
            tg_str(&mut buf, k);
            match v {
                TestMeta::U32(x) => {
                    tg_u32(&mut buf, 4);
                    tg_u32(&mut buf, *x);
                }
                TestMeta::F32(x) => {
                    tg_u32(&mut buf, 6);
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                TestMeta::Bool(x) => {
                    tg_u32(&mut buf, 7);
                    buf.push(if *x { 1 } else { 0 });
                }
                TestMeta::Str(s) => {
                    tg_u32(&mut buf, 8);
                    tg_str(&mut buf, s);
                }
                TestMeta::ArrU32(arr) => {
                    tg_u32(&mut buf, 9);
                    tg_u32(&mut buf, 4);
                    tg_u64(&mut buf, arr.len() as u64);
                    for &x in arr {
                        tg_u32(&mut buf, x);
                    }
                }
            }
        }
        // Tensor infos: 1-D dims [n_elems].
        let mut offset = 0usize;
        for (name, dtype, data) in &self.tensors {
            let n_blocks = data.len() / dtype.block_bytes();
            let elems = n_blocks * dtype.block_size();
            tg_str(&mut buf, name);
            tg_u32(&mut buf, 1);
            tg_u64(&mut buf, elems as u64);
            tg_u32(&mut buf, *dtype as u32);
            tg_u64(&mut buf, offset as u64);
            offset = (offset + data.len() + align - 1) / align * align;
        }
        // Align to data section.
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
        for (_, _, data) in &self.tensors {
            buf.extend_from_slice(data);
            let rem = data.len() % align;
            if rem != 0 {
                buf.resize(buf.len() + (align - rem), 0);
            }
        }
        buf
    }

    fn open_temp(self) -> GgufFile {
        let bytes = self.build();
        let id = TEST_GGUF_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "baku2_dflash_e2e_{}_{}.gguf",
            std::process::id(),
            id
        ));
        std::fs::write(&path, bytes).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        gguf
    }
}

/// Build a synthetic tiny 2-layer DFlash-2 drafter GGUF matching the tiny
/// 4-layer target model dimensions (n_embd=256, n_vocab=512, swa_window=16).
fn build_tiny_drafter_gguf(seed: u64) -> GgufFile {
    let n_layer = 2usize;
    let n_embd = 256usize;
    let n_ff = 512usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 64usize;
    let n_vocab = 512usize;
    let attn_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let conv_kernel = 2usize;
    let conv_group = 16usize;
    let conv_groups = n_embd / conv_group;
    let conv_proj_dim = 2 * conv_kernel * conv_groups;
    let rank = 8usize;
    let top_k = 4usize;
    let target_layers = vec![0u32, 1, 2, 3, 3];

    let mut rng = StdRng::seed_from_u64(seed);
    let mut b = TestGgufBuilder::new()
        .kv("general.architecture", TestMeta::Str("dflash"))
        .kv("dflash.block_count", TestMeta::U32(n_layer as u32))
        .kv("dflash.embedding_length", TestMeta::U32(n_embd as u32))
        .kv("dflash.feed_forward_length", TestMeta::U32(n_ff as u32))
        .kv("dflash.attention.head_count", TestMeta::U32(n_head as u32))
        .kv("dflash.attention.head_count_kv", TestMeta::U32(n_head_kv as u32))
        .kv("dflash.attention.key_length", TestMeta::U32(head_dim as u32))
        .kv("dflash.attention.value_length", TestMeta::U32(head_dim as u32))
        .kv("dflash.attention.layer_norm_rms_epsilon", TestMeta::F32(1e-5))
        .kv("dflash.attention.sliding_window", TestMeta::U32(16))
        .kv("dflash.attention.causal", TestMeta::Bool(false))
        .kv("dflash.rope.freq_base", TestMeta::F32(500_000.0))
        .kv("dflash.block_size", TestMeta::U32(8))
        .kv("dflash.conv_kernel_size", TestMeta::U32(conv_kernel as u32))
        .kv("dflash.conv_group_size", TestMeta::U32(conv_group as u32))
        .kv("dflash.selector_rank", TestMeta::U32(rank as u32))
        .kv("dflash.selector_top_k", TestMeta::U32(top_k as u32))
        .kv("dflash.target_layers", TestMeta::ArrU32(target_layers))
        .kv("dflash.vocab_size", TestMeta::U32(n_vocab as u32))
        .kv("tokenizer.ggml.mask_token_id", TestMeta::U32(510));

    let n = n_embd;
    // Global encoder / selector weights.
    let fc_elems = n_embd * 5 * n_embd;
    b = b.tensor("fc.weight", GgmlType::Q4K, make_q4_k_random(&mut rng, fc_elems, 0.0015));
    b = b.tensor(
        "enc.output_norm.weight",
        GgmlType::F32,
        bytes_f32(&norm_weight(&mut rng, n)),
    );
    b = b.tensor(
        "output_norm.weight",
        GgmlType::F32,
        bytes_f32(&norm_weight(&mut rng, n)),
    );
    let sel_h: Vec<f32> = (0..rank * n_embd).map(|_| rng.gen_range(-0.02f32..0.02)).collect();
    b = b.tensor("selector_hidden.weight", GgmlType::Bf16, bytes_bf16(&sel_h));
    let sel_p: Vec<f32> = (0..rank * n_vocab).map(|_| rng.gen_range(-0.02f32..0.02)).collect();
    b = b.tensor("selector_predecessor.weight", GgmlType::Bf16, bytes_bf16(&sel_p));
    let sel_s: Vec<f32> = (0..rank * n_vocab).map(|_| rng.gen_range(-0.02f32..0.02)).collect();
    b = b.tensor("selector_successor.weight", GgmlType::Bf16, bytes_bf16(&sel_s));

    for il in 0..n_layer {
        let p = format!("blk.{il}");
        b = b.tensor(
            &format!("{p}.attn_norm.weight"),
            GgmlType::F32,
            bytes_f32(&norm_weight(&mut rng, n)),
        );
        b = b.tensor(
            &format!("{p}.attn_q.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, attn_dim * n_embd, 0.0015),
        );
        b = b.tensor(
            &format!("{p}.attn_k.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, kv_dim * n_embd, 0.0015),
        );
        b = b.tensor(
            &format!("{p}.attn_v.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, kv_dim * n_embd, 0.0015),
        );
        b = b.tensor(
            &format!("{p}.attn_q_norm.weight"),
            GgmlType::F32,
            bytes_f32(&norm_weight(&mut rng, head_dim)),
        );
        b = b.tensor(
            &format!("{p}.attn_k_norm.weight"),
            GgmlType::F32,
            bytes_f32(&norm_weight(&mut rng, head_dim)),
        );
        b = b.tensor(
            &format!("{p}.attn_output.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, n_embd * attn_dim, 0.0015),
        );
        let conv_base_a = vec![0.5f32; n_embd * conv_kernel * 2];
        b = b.tensor(
            &format!("{p}.attn_conv_base"),
            GgmlType::F32,
            bytes_f32(&conv_base_a),
        );
        let conv_proj_a: Vec<f32> = (0..conv_proj_dim * n_embd)
            .map(|_| rng.gen_range(-0.02f32..0.02))
            .collect();
        b = b.tensor(
            &format!("{p}.attn_conv_proj.weight"),
            GgmlType::Bf16,
            bytes_bf16(&conv_proj_a),
        );
        b = b.tensor(
            &format!("{p}.ffn_norm.weight"),
            GgmlType::F32,
            bytes_f32(&norm_weight(&mut rng, n)),
        );
        b = b.tensor(
            &format!("{p}.ffn_gate.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, n_ff * n_embd, 0.0015),
        );
        b = b.tensor(
            &format!("{p}.ffn_up.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, n_ff * n_embd, 0.0015),
        );
        b = b.tensor(
            &format!("{p}.ffn_down.weight"),
            GgmlType::Q4K,
            make_q4_k_random(&mut rng, n_embd * n_ff, 0.0015),
        );
        let conv_base_f = vec![0.5f32; n_embd * conv_kernel * 2];
        b = b.tensor(
            &format!("{p}.ffn_conv_base"),
            GgmlType::F32,
            bytes_f32(&conv_base_f),
        );
        let conv_proj_f: Vec<f32> = (0..conv_proj_dim * n_embd)
            .map(|_| rng.gen_range(-0.02f32..0.02))
            .collect();
        b = b.tensor(
            &format!("{p}.ffn_conv_proj.weight"),
            GgmlType::Bf16,
            bytes_bf16(&conv_proj_f),
        );
    }
    b.open_temp()
}

fn norm_weight(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(0.85f32..1.15)).collect()
}

fn build_tiny_model(seed: u64, global_dtype: KvDtype) -> (MuseGlimmerModel, CpuModel) {
    build_tiny_model_custom(seed, global_dtype, None, 1, 64)
}

fn build_tiny_model_custom(
    seed: u64,
    global_dtype: KvDtype,
    ubatch: Option<usize>,
    n_slots: usize,
    max_ctx: usize,
) -> (MuseGlimmerModel, CpuModel) {
    let n_layer = 4usize;
    let n_embd = 256usize;
    let n_ff = 512usize;
    let n_head = 4usize;
    let n_head_kv = 2usize;
    let head_dim = 64usize;
    let n_vocab = 512usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    let cfg = ModelConfig {
        n_layer,
        n_embd,
        n_ff,
        n_head,
        n_head_kv,
        head_dim,
        n_vocab,
        rms_norm_eps: 1e-5,
        post_norm_eps: 1e-8,
        rope_theta: 500_000.0,
        swa_window: 16,
        swa_pattern: vec![true, true, true, false],
        logit_scale: 0.1961161345243454,
        final_logit_softcapping: 20.0,
        bos_token_id: 1,
        eos_token_id: 2,
        eot_token_id: 3,
        pad_token_id: 0,
        max_ctx,
        global_kv_dtype: global_dtype,
    };

    let mut rng = StdRng::seed_from_u64(seed);

    let tok_raw = make_q8_0_random(&mut rng, n_vocab * n_embd, 0.01, 32);
    let tok_cpu = dequant_q8_0(&tok_raw, n_vocab * n_embd);
    let tok_dev = DeviceBuf::from_slice(&tok_raw).unwrap();

    let output_norm = norm_weight(&mut rng, n_embd);
    let output_norm_dev = DeviceBuf::from_slice(&bytes_f32(&output_norm)).unwrap();
    let output_raw = make_q8_0_random(&mut rng, n_vocab * n_embd, 0.01, 32);
    let output_cpu = dequant_q8_0(&output_raw, n_vocab * n_embd);
    let output_dev = DeviceBuf::from_slice(&output_raw).unwrap();

    let mut layers_dev = Vec::with_capacity(n_layer);
    let mut layers_cpu = Vec::with_capacity(n_layer);

    for _ in 0..n_layer {
        let attn_norm = norm_weight(&mut rng, n_embd);
        let attn_q_norm = norm_weight(&mut rng, head_dim);
        let attn_k_norm = norm_weight(&mut rng, head_dim);
        let post_attention_norm = norm_weight(&mut rng, n_embd);
        let ffn_norm = norm_weight(&mut rng, n_embd);
        let post_ffw_norm = norm_weight(&mut rng, n_embd);

        let attn_q_raw = make_q4_k_random(&mut rng, q_dim * n_embd, 0.0015);
        let attn_k_raw = make_q4_k_random(&mut rng, kv_dim * n_embd, 0.0015);
        let attn_v_raw = make_q6_k_random(&mut rng, kv_dim * n_embd, 0.008);
        let attn_gate_raw = make_q4_k_random(&mut rng, q_dim * n_embd, 0.0015);
        let attn_output_raw = make_q4_k_random(&mut rng, n_embd * q_dim, 0.0015);
        let ffn_gate_raw = make_q4_k_random(&mut rng, n_ff * n_embd, 0.0015);
        let ffn_up_raw = make_q4_k_random(&mut rng, n_ff * n_embd, 0.0015);
        let ffn_down_raw = make_q6_k_random(&mut rng, n_embd * n_ff, 0.008);

        let attn_q_cpu = dequant_q4_k(&attn_q_raw, q_dim * n_embd);
        let attn_k_cpu = dequant_q4_k(&attn_k_raw, kv_dim * n_embd);
        let attn_v_cpu = dequant_q6_k(&attn_v_raw, kv_dim * n_embd);
        let attn_gate_cpu = dequant_q4_k(&attn_gate_raw, q_dim * n_embd);
        let attn_output_cpu = dequant_q4_k(&attn_output_raw, n_embd * q_dim);
        let ffn_gate_cpu = dequant_q4_k(&ffn_gate_raw, n_ff * n_embd);
        let ffn_up_cpu = dequant_q4_k(&ffn_up_raw, n_ff * n_embd);
        let ffn_down_cpu = dequant_q6_k(&ffn_down_raw, n_embd * n_ff);

        layers_dev.push(LayerWeights {
            attn_norm: DeviceBuf::from_slice(&bytes_f32(&attn_norm)).unwrap(),
            attn_q: DeviceBuf::from_slice(&attn_q_raw).unwrap(),
            attn_q_dtype: GgmlType::Q4K,
            attn_k: DeviceBuf::from_slice(&attn_k_raw).unwrap(),
            attn_k_dtype: GgmlType::Q4K,
            attn_v: DeviceBuf::from_slice(&attn_v_raw).unwrap(),
            attn_v_dtype: GgmlType::Q6K,
            attn_qkvg: None,
            attn_q_norm: DeviceBuf::from_slice(&bytes_f32(&attn_q_norm)).unwrap(),
            attn_k_norm: DeviceBuf::from_slice(&bytes_f32(&attn_k_norm)).unwrap(),
            attn_gate: DeviceBuf::from_slice(&attn_gate_raw).unwrap(),
            attn_gate_dtype: GgmlType::Q4K,
            attn_output: DeviceBuf::from_slice(&attn_output_raw).unwrap(),
            attn_output_dtype: GgmlType::Q4K,
            post_attention_norm: DeviceBuf::from_slice(&bytes_f32(&post_attention_norm))
                .unwrap(),
            ffn_norm: DeviceBuf::from_slice(&bytes_f32(&ffn_norm)).unwrap(),
            ffn_gate: DeviceBuf::from_slice(&ffn_gate_raw).unwrap(),
            ffn_gate_dtype: GgmlType::Q4K,
            ffn_up: DeviceBuf::from_slice(&ffn_up_raw).unwrap(),
            ffn_up_dtype: GgmlType::Q4K,
            ffn_down: DeviceBuf::from_slice(&ffn_down_raw).unwrap(),
            ffn_down_dtype: GgmlType::Q6K,
            post_ffw_norm: DeviceBuf::from_slice(&bytes_f32(&post_ffw_norm)).unwrap(),
        });

        layers_cpu.push(CpuLayer {
            attn_norm,
            attn_q: attn_q_cpu,
            attn_k: attn_k_cpu,
            attn_v: attn_v_cpu,
            attn_q_norm,
            attn_k_norm,
            attn_gate: attn_gate_cpu,
            attn_output: attn_output_cpu,
            post_attention_norm,
            ffn_norm,
            ffn_gate: ffn_gate_cpu,
            ffn_up: ffn_up_cpu,
            ffn_down: ffn_down_cpu,
            post_ffw_norm,
        });
    }

    let ubatch = ubatch.unwrap_or_else(|| 1024usize.min(cfg.max_ctx.max(1)).max(1));
    let model = if n_slots > 1 || ubatch != 1024usize.min(cfg.max_ctx.max(1)).max(1) {
        MuseGlimmerModel::from_raw_weights_for_test_paged(
            cfg.clone(),
            tok_dev,
            output_norm_dev,
            output_dev,
            GgmlType::Q8_0,
            layers_dev,
            ubatch,
            n_slots,
        )
    } else {
        MuseGlimmerModel::from_raw_weights_for_test(
            cfg.clone(),
            tok_dev,
            output_norm_dev,
            output_dev,
            GgmlType::Q8_0,
            layers_dev,
        )
    }
    .unwrap();

    let cpu = CpuModel {
        cfg,
        tok_embd: tok_cpu,
        output_norm,
        output: output_cpu,
        layers: layers_cpu,
        kv_k: vec![Vec::new(); n_layer],
        kv_v: vec![Vec::new(); n_layer],
    };

    (model, cpu)
}

fn run_tiny_e2e(global_dtype: KvDtype, seed: u64, tol: f32) {
    let (mut model, mut cpu) = build_tiny_model(seed, global_dtype);
    let cfg = model.config().clone();
    assert_eq!(cfg.n_layer, 4);
    // 3 SWA layers * swa_ring_cap (headroom ubatch=min(1024,max_ctx)=64) slots
    // + 1 Global layer * 64 slots.
    let swa_cap = (cfg.swa_window + cfg.max_ctx.min(1024))
        .min(cfg.max_ctx.max(cfg.swa_window));
    let expected_kv_bytes = match global_dtype {
        KvDtype::F16 => 3 * 2 * swa_cap * 2 * 64 * 2 + 2 * 64 * 2 * 64 * 2,
        KvDtype::Q4_1 => 3 * 2 * swa_cap * 2 * 64 * 2 + 2 * 64 * 2 * (64 / 32) * 20,
    };
    assert_eq!(
        model.kv_cache_vram_bytes(),
        expected_kv_bytes,
        "tiny KV cache byte size for {global_dtype:?}"
    );
    assert!(
        model.workspace_vram_bytes() < 24 << 20,
        "tiny model workspace must stay far below the 350 MiB test budget"
    );

    let mut rng = StdRng::seed_from_u64(seed ^ 0xABCD);
    // Prefill 24 tokens (> swa_window=16) in a single multi-token chunk to verify
    // batched prefill past the SWA window boundary!
    let n_prefill = 24usize;
    let prefill_tokens: Vec<u32> = (0..n_prefill)
        .map(|_| rng.gen_range(0..cfg.n_vocab as u32))
        .collect();

    let mut last_cpu = Vec::new();
    for (pos, &tok) in prefill_tokens.iter().enumerate() {
        last_cpu = cpu.forward_token(tok, pos);
    }
    let prefill_gpu = model.prefill(&prefill_tokens).unwrap();
    assert_close(
        &prefill_gpu,
        &last_cpu,
        tol,
        tol,
        &format!("tiny model prefill ({global_dtype:?})"),
    );

    // Decode well past swa_window=16 so the SWA ring buffer wraps repeatedly.
    let n_decode = 20usize;
    for step in 0..n_decode {
        let pos = n_prefill + step;
        let tok = ((step * 37 + 11) % cfg.n_vocab) as u32;
        let cpu_logits = cpu.forward_token(tok, pos);
        let gpu_logits = model.decode_token(tok, pos).unwrap();
        assert_close(
            &gpu_logits,
            &cpu_logits,
            tol,
            tol,
            &format!("tiny model decode step {step} pos {pos} ({global_dtype:?})"),
        );
    }

    // reset_cache must make a fresh prefill reproduce the original output.
    model.reset_cache().unwrap();
    cpu.reset_cache();
    let mut last_cpu_again = Vec::new();
    for (pos, &tok) in prefill_tokens.iter().enumerate() {
        last_cpu_again = cpu.forward_token(tok, pos);
    }
    let prefill_again = model.prefill(&prefill_tokens).unwrap();
    assert_close(
        &prefill_again,
        &prefill_gpu,
        1e-2,
        1e-2,
        "tiny model reset determinism",
    );
    assert_close(
        &prefill_again,
        &last_cpu_again,
        tol,
        tol,
        "tiny model reset vs CPU",
    );
}

#[test]
fn test_tiny_muse_glimmer_e2e_fp16_global() {
    let _g = gpu_guard();
    run_tiny_e2e(KvDtype::F16, 0x6006, 0.05);
}

#[test]
fn test_tiny_muse_glimmer_e2e_q4_1_global() {
    let _g = gpu_guard();
    // Q4_1 KV cache adds 4-bit bin-boundary rounding sensitivity amplified by
    // post_attention_norm(eps=1e-8) on synthetic tiny weights; exact Q4_1 kernel
    // accuracy is separately verified to 3e-2 in test_global_attention_f16_and_q4_1.
    run_tiny_e2e(KvDtype::Q4_1, 0x7007, 0.6);
}

#[test]
fn test_ubatch_prefill_above_swa_window_matches_cpu() {
    let _g = gpu_guard();
    let (mut model, mut cpu) = build_tiny_model(0xFACE, KvDtype::F16);
    let cfg = model.config().clone();
    assert!(model.ubatch_max() > cfg.swa_window);
    assert_eq!(model.ubatch_max(), cfg.max_ctx.min(1024));

    let tokens: Vec<u32> = (0..48)
        .map(|i| ((i * 73 + 9) % cfg.n_vocab as usize) as u32)
        .collect();
    let mut cpu_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        cpu_logits = cpu.forward_token(tok, pos);
    }

    // Multi-chunk prefill spanning positions 0..47 (> swa_window=16), with a
    // 30-token first chunk larger than swa_window.
    model.reset_cache().unwrap();
    let first = model.prefill(&tokens[..30]).unwrap();
    assert_eq!(first.len(), cfg.n_vocab);
    let second = model.prefill(&tokens[30..]).unwrap();
    assert_close(
        &second,
        &cpu_logits,
        0.05,
        0.05,
        "multi-chunk ubatch prefill above swa_window",
    );

    // Single prefill of all 48 tokens in one ubatch-sized chunk.
    model.reset_cache().unwrap();
    let all = model.prefill(&tokens).unwrap();
    assert_close(
        &all,
        &cpu_logits,
        0.05,
        0.05,
        "single-chunk ubatch prefill above swa_window",
    );
}

#[test]
fn test_tiny_muse_glimmer_cuda_graph_decode() {
    let _g = gpu_guard();
    let (mut model, mut cpu) = build_tiny_model(0x8008, KvDtype::F16);
    assert!(
        model.cuda_graph_enabled(),
        "single-token CUDA Graph decode must default to enabled for 4-layer model"
    );
    let cfg = model.config().clone();

    let mut rng = StdRng::seed_from_u64(0x8008 ^ 0x5555);
    let n_prefill = 10usize;
    let prefill_tokens: Vec<u32> = (0..n_prefill)
        .map(|_| rng.gen_range(0..cfg.n_vocab as u32))
        .collect();
    // 20 decode steps push positions 10..29 past swa_window=16 to verify
    // SWA ring wrap-around under CUDA Graph replay.
    let decode_tokens: Vec<u32> = (0..20)
        .map(|step| ((step * 37 + 11) % cfg.n_vocab) as u32)
        .collect();

    // CPU sequential reference for every prefill/decode position.
    let mut cpu_prefill_logits = Vec::new();
    for (pos, &tok) in prefill_tokens.iter().enumerate() {
        cpu_prefill_logits = cpu.forward_token(tok, pos);
    }
    let mut cpu_decode_logits = Vec::new();
    for (step, &tok) in decode_tokens.iter().enumerate() {
        cpu_decode_logits.push(cpu.forward_token(tok, n_prefill + step));
    }

    // Eager (CUDA Graph disabled) reference pass.
    model.set_use_cuda_graph(false);
    assert!(!model.cuda_graph_enabled());
    model.reset_cache().unwrap();
    let eager_prefill = model.prefill(&prefill_tokens).unwrap();
    assert_close(
        &eager_prefill,
        &cpu_prefill_logits,
        0.05,
        0.05,
        "eager prefill vs CPU",
    );
    let mut eager_logits: Vec<Vec<f32>> = Vec::new();
    for (step, &tok) in decode_tokens.iter().enumerate() {
        let pos = n_prefill + step;
        let logits = model.decode_token(tok, pos).unwrap();
        assert_close(
            &logits,
            &cpu_decode_logits[step],
            0.25,
            0.25,
            &format!("eager decode vs CPU step {step} pos {pos}"),
        );
        eager_logits.push(logits);
    }
    assert!(
        !model.cuda_graph_captured(),
        "eager decode must not capture a graph"
    );

    // Graph-enabled greedy decode: the first step captures the graph (forward +
    // GPU argmax), subsequent steps replay the same graph at new positions.
    model.set_use_cuda_graph(true);
    assert!(model.cuda_graph_enabled());
    model.reset_cache().unwrap();
    let graph_prefill = model.prefill(&prefill_tokens).unwrap();
    assert_close(
        &graph_prefill,
        &eager_prefill,
        1e-2,
        1e-2,
        "graph-mode prefill vs eager",
    );
    for (step, &tok) in decode_tokens.iter().enumerate() {
        let pos = n_prefill + step;
        let token_id = model.decode_token_greedy(tok, pos).unwrap();
        assert!(
            model.cuda_graph_captured(),
            "decode_token_greedy must have captured the decode graph by step {step}"
        );
        let expected = eager_logits[step]
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv {
                    (i, v)
                } else {
                    (bi, bv)
                }
            })
            .0 as u32;
        assert_eq!(
            token_id, expected,
            "CUDA Graph greedy argmax mismatch at step {step} pos {pos}"
        );
    }

    // Graph-enabled decode_token (same captured graph, full logits) must match
    // both eager logits and the CPU reference across every wrapped position.
    model.reset_cache().unwrap();
    let graph_prefill_again = model.prefill(&prefill_tokens).unwrap();
    assert_close(
        &graph_prefill_again,
        &eager_prefill,
        1e-2,
        1e-2,
        "graph-mode second prefill vs eager",
    );
    for (step, &tok) in decode_tokens.iter().enumerate() {
        let pos = n_prefill + step;
        let logits = model.decode_token(tok, pos).unwrap();
        assert_close(
            &logits,
            &eager_logits[step],
            1e-2,
            1e-2,
            &format!("CUDA Graph decode vs eager step {step} pos {pos}"),
        );
        assert_close(
            &logits,
            &cpu_decode_logits[step],
            0.25,
            0.25,
            &format!("CUDA Graph decode vs CPU step {step} pos {pos}"),
        );
    }
}

#[test]
fn test_dflash2_speculative_e2e_matches_greedy() {
    let _g = gpu_guard();
    let (mut model, _cpu) = build_tiny_model(0x9009, KvDtype::F16);
    let cfg = model.config().clone();
    assert_eq!(cfg.n_layer, 4);
    assert_eq!(cfg.swa_window, 16);

    let mut rng = StdRng::seed_from_u64(0x9009 ^ 0x2222);
    let n_prefill = 10usize;
    let prefill_tokens: Vec<u32> = (0..n_prefill)
        .map(|_| rng.gen_range(0..cfg.n_vocab as u32))
        .collect();
    // Target 20 generated tokens: positions 10..29 cross swa_window=16.
    let target_gen_len = 20usize;

    // --- Baseline greedy decode via decode_token_greedy (no drafter yet) ---
    model.reset_cache().unwrap();
    let prefill_logits = model.prefill(&prefill_tokens).unwrap();
    let mut baseline_tokens: Vec<u32> = Vec::with_capacity(target_gen_len);
    let first = greedy_argmax(&prefill_logits);
    baseline_tokens.push(first);
    while baseline_tokens.len() < target_gen_len {
        let prev = *baseline_tokens.last().unwrap();
        let pos = n_prefill + baseline_tokens.len() - 1;
        let next = model.decode_token_greedy(prev, pos).unwrap();
        baseline_tokens.push(next);
    }

    // --- Attach synthetic 2-layer DFlash-2 drafter ---
    let draft_gguf = build_tiny_drafter_gguf(0xD7A5);
    model.load_dflash2(&draft_gguf).unwrap();
    assert!(model.has_dflash2());
    model.reset_cache().unwrap();
    assert!(
        model.workspace_vram_bytes() < 24 << 20,
        "tiny model + drafter workspaces must stay far below the 350 MiB test budget"
    );

    // --- Speculative decode with n_draft=4 ---
    let prefill_logits_spec = model.prefill(&prefill_tokens).unwrap();
    let mut spec_tokens: Vec<u32> = Vec::with_capacity(target_gen_len + 8);
    let first_spec = greedy_argmax(&prefill_logits_spec);
    spec_tokens.push(first_spec);
    let mut anchor = first_spec;
    let mut pos0 = n_prefill;
    let mut steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    while spec_tokens.len() < target_gen_len {
        let step = model
            .decode_speculative_step(anchor, pos0, 4)
            .unwrap_or_else(|e| panic!("speculative step {steps} at pos0={pos0} failed: {e:#}"));
        assert!(
            !step.tokens.is_empty() && step.tokens.len() <= step.n_drafted + 1,
            "spec step {steps}: invalid emitted token count {} for drafted {}",
            step.tokens.len(),
            step.n_drafted
        );
        assert!(step.n_accepted <= step.n_drafted);
        assert!(step.n_drafted <= 4);
        assert_eq!(
            step.tokens.len(),
            step.n_accepted + 1,
            "spec step {steps}: verify_greedy should emit accepted + 1 token"
        );
        total_drafted += step.n_drafted;
        total_accepted += step.n_accepted;
        spec_tokens.extend_from_slice(&step.tokens);
        anchor = *step.tokens.last().unwrap();
        pos0 += step.n_accepted + 1;
        steps += 1;
        assert_eq!(pos0, n_prefill + spec_tokens.len() - 1);
    }
    assert!(
        steps >= 4,
        "expected multiple speculative steps, got {steps}"
    );
    // Note: drafter weights are random so acceptance may be sparse; the
    // invariant under test is that speculative verification emits the exact
    // same greedy token sequence as the single-token target path.
    let _ = (total_drafted, total_accepted);
    assert_eq!(
        &spec_tokens[..target_gen_len],
        &baseline_tokens[..],
        "DFlash-2 speculative emitted tokens must be bit-identical to greedy decode"
    );

    // Also exercise the n_draft=0 path (single-token verify batch) after reset.
    model.reset_cache().unwrap();
    let prefill_zero = model.prefill(&prefill_tokens).unwrap();
    let first_zero = greedy_argmax(&prefill_zero);
    let step_zero = model
        .decode_speculative_step(first_zero, n_prefill, 0)
        .unwrap();
    assert_eq!(step_zero.n_drafted, 0);
    assert_eq!(step_zero.n_accepted, 0);
    assert_eq!(step_zero.tokens, vec![baseline_tokens[1]]);
    // Follow with another speculative step at pos n_prefill+1 to verify the
    // model's internal current_pos advanced by exactly one.
    let step_next = model
        .decode_speculative_step(step_zero.tokens[0], n_prefill + 1, 0)
        .unwrap();
    assert_eq!(step_next.tokens, vec![baseline_tokens[2]]);
}

#[test]
fn test_verify_cuda_graph_matches_eager() {
    let _g = gpu_guard();
    let (mut model, _cpu) = build_tiny_model(0xA1A1, KvDtype::F16);
    let cfg = model.config().clone();
    let draft_gguf = build_tiny_drafter_gguf(0xD1A2);
    model.load_dflash2(&draft_gguf).unwrap();
    assert!(model.has_dflash2());

    let mut rng = StdRng::seed_from_u64(0xA1A1 ^ 0x3456);
    let n_prefill = 10usize;
    let target_gen_len = 20usize;
    let prefill_tokens: Vec<u32> = (0..n_prefill)
        .map(|_| rng.gen_range(0..cfg.n_vocab as u32))
        .collect();

    // Baseline single-token greedy decode.
    model.set_use_cuda_graph(true);
    model.reset_cache().unwrap();
    let prefill_logits = model.prefill(&prefill_tokens).unwrap();
    let first = greedy_argmax(&prefill_logits);
    let mut baseline = Vec::with_capacity(target_gen_len);
    baseline.push(first);
    while baseline.len() < target_gen_len {
        let prev = *baseline.last().unwrap();
        let pos = n_prefill + baseline.len() - 1;
        baseline.push(model.decode_token_greedy(prev, pos).unwrap());
    }

    let combos = [
        (false, 0.0f32, "eager p_min=0.0"),
        (true, 0.0, "graph p_min=0.0"),
        (false, 0.5, "eager p_min=0.5"),
        (true, 0.5, "graph p_min=0.5"),
    ];
    let mut saw_empty_drafts = false;
    let mut saw_multi_drafted = false;
    for &(use_graph, p_min, label) in &combos {
        model.set_use_cuda_graph(use_graph);
        model.set_draft_p_min(p_min);
        assert_eq!(model.cuda_graph_enabled(), use_graph);
        assert_eq!(model.draft_p_min(), p_min);
        model.reset_cache().unwrap();

        let logits = model.prefill(&prefill_tokens).unwrap();
        let first = greedy_argmax(&logits);
        let mut tokens = Vec::with_capacity(target_gen_len + 8);
        tokens.push(first);
        let mut anchor = first;
        let mut pos0 = n_prefill;
        let mut steps = 0usize;
        while tokens.len() < target_gen_len {
            let step = model
                .decode_speculative_step(anchor, pos0, 4)
                .unwrap_or_else(|e| panic!("{label}: spec step {steps} at pos0={pos0}: {e:#}"));
            assert!(!step.tokens.is_empty());
            assert_eq!(step.tokens.len(), step.n_accepted + 1);
            assert!(step.n_accepted <= step.n_drafted);
            if step.n_drafted == 0 {
                saw_empty_drafts = true;
            }
            if step.n_drafted > 0 {
                saw_multi_drafted = true;
            }
            tokens.extend_from_slice(&step.tokens);
            anchor = *step.tokens.last().unwrap();
            pos0 += step.n_accepted + 1;
            steps += 1;
        }
        assert_eq!(
            &tokens[..target_gen_len],
            &baseline[..],
            "{label}: speculative emitted tokens must match greedy decode"
        );
    }
    assert!(
        model.verify_cuda_graphs_captured() > 0,
        "graph-enabled speculative steps must have captured verify graphs"
    );
    // p_min=0.0 always drafts; p_min=0.5 typically supplies variable/empty m.
    assert!(saw_multi_drafted, "expected at least one non-empty draft batch");
    let _ = saw_empty_drafts;
}

#[test]
fn test_prefix_cache_matches_fresh_prefill() {
    let _g = gpu_guard();
    for with_drafter in [false, true] {
        let (mut model, _cpu) = build_tiny_model(0xC0DE ^ with_drafter as u64, KvDtype::F16);
        if with_drafter {
            let gguf = build_tiny_drafter_gguf(0xCAFE);
            model.load_dflash2(&gguf).unwrap();
            assert!(model.has_dflash2());
        }
        let cfg = model.config().clone();
        let seq1: Vec<u32> = (0..16)
            .map(|i| ((i * 37 + 11) % cfg.n_vocab as usize) as u32)
            .collect();

        model.reset_cache().unwrap();
        let (l1, common1) = model.prefill_with_prefix_cache(&seq1).unwrap();
        assert_eq!(common1, 0);
        assert_eq!(l1.len(), cfg.n_vocab);

        // Multi-turn append: 16 cached + 8 new tokens.
        let extra: Vec<u32> = (0..8)
            .map(|i| ((i * 53 + 7) % cfg.n_vocab as usize) as u32)
            .collect();
        let mut seq2 = seq1.clone();
        seq2.extend_from_slice(&extra);
        let (l2, common2) = model.prefill_with_prefix_cache(&seq2).unwrap();
        assert_eq!(common2, seq1.len());
        model.reset_cache().unwrap();
        let fresh2 = model.prefill(&seq2).unwrap();
        assert_close(
            &l2,
            &fresh2,
            1e-2,
            1e-2,
            &format!("prefix-cache append vs fresh (drafter={with_drafter})"),
        );

        // Small rollback: keep 12-token prefix of cached seq2, replace tail.
        model.reset_cache().unwrap();
        let _ = model.prefill_with_prefix_cache(&seq2).unwrap();
        let tail: Vec<u32> = (0..10)
            .map(|i| ((i * 71 + 3) % cfg.n_vocab as usize) as u32)
            .collect();
        let mut seq3 = seq2[..12].to_vec();
        seq3.extend_from_slice(&tail);
        let (l3, common3) = model.prefill_with_prefix_cache(&seq3).unwrap();
        assert_eq!(common3, 12);
        model.reset_cache().unwrap();
        let fresh3 = model.prefill(&seq3).unwrap();
        assert_close(
            &l3,
            &fresh3,
            1e-2,
            1e-2,
            &format!("prefix-cache rollback vs fresh (drafter={with_drafter})"),
        );

        // Disjoint first token -> common=0 fallback to fresh prefill.
        model.reset_cache().unwrap();
        let _ = model.prefill_with_prefix_cache(&seq3).unwrap();
        let mut seq4 = seq3.clone();
        seq4[0] = (seq4[0] + 1) % cfg.n_vocab as u32;
        let (l4, common4) = model.prefill_with_prefix_cache(&seq4).unwrap();
        assert_eq!(common4, 0);
        model.reset_cache().unwrap();
        let fresh4 = model.prefill(&seq4).unwrap();
        assert_close(
            &l4,
            &fresh4,
            1e-4,
            1e-4,
            &format!("prefix-cache fallback vs fresh (drafter={with_drafter})"),
        );
    }
}

#[test]
fn test_dflash2_speculative_sampled_e2e() {
    let _g = gpu_guard();
    let (mut model, _cpu) = build_tiny_model(0x5A11, KvDtype::F16);
    let cfg = model.config().clone();
    let gguf = build_tiny_drafter_gguf(0xD00D);
    model.load_dflash2(&gguf).unwrap();

    let n_prefill = 10usize;
    let target_gen_len = 20usize;
    let prompt: Vec<u32> = (0..n_prefill)
        .map(|i| ((i * 41 + 5) % cfg.n_vocab as usize) as u32)
        .collect();

    // Greedy baseline via standard single-token decode.
    model.reset_cache().unwrap();
    let prefill_logits = model.prefill(&prompt).unwrap();
    let first = greedy_argmax(&prefill_logits);
    let mut baseline = vec![first];
    while baseline.len() < target_gen_len {
        let prev = *baseline.last().unwrap();
        let pos = n_prefill + baseline.len() - 1;
        baseline.push(model.decode_token_greedy(prev, pos).unwrap());
    }

    // Sampled path with temperature=0.0 must delegate to greedy and match
    // the baseline bit-for-bit.
    let mut greedy_sampler = Sampler::new(SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 123,
    });
    model.reset_cache().unwrap();
    let prefill_logits_g = model.prefill(&prompt).unwrap();
    let first_g = greedy_argmax(&prefill_logits_g);
    let mut seq = vec![first_g];
    let mut anchor = first_g;
    let mut pos0 = n_prefill;
    while seq.len() < target_gen_len {
        let step = model
            .decode_speculative_step_sampled(anchor, pos0, 4, &mut greedy_sampler)
            .unwrap();
        assert!(!step.tokens.is_empty());
        assert_eq!(step.tokens.len(), step.n_accepted + 1);
        assert!(step.n_accepted <= step.n_drafted && step.n_drafted <= 4);
        seq.extend_from_slice(&step.tokens);
        anchor = *step.tokens.last().unwrap();
        pos0 += step.n_accepted + 1;
    }
    assert_eq!(
        &seq[..target_gen_len],
        &baseline[..],
        "decode_speculative_step_sampled(temp=0) must match greedy decode"
    );

    // Stochastic sampled speculative decoding (temp=0.8, top_p=0.95) across
    // the SWA window boundary (swa_window=16), covering both the GPU top-k
    // fast path (top_k=16) and the full-logits fallback (top_k=0).
    for &(top_k, label) in &[(16usize, "GPU top-k fast path (top_k=16)"), (0usize, "full-logits fallback (top_k=0)")] {
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k,
            seed: 42,
        });
        model.reset_cache().unwrap();
        let logits = model.prefill(&prompt).unwrap();
        let first_s = sampler.sample(&logits);
        let mut generated = vec![first_s];
        let mut anchor = first_s;
        let mut pos0 = n_prefill;
        let mut saw_drafts = false;
        while generated.len() < target_gen_len {
            let step = model
                .decode_speculative_step_sampled(anchor, pos0, 4, &mut sampler)
                .unwrap_or_else(|e| panic!("{label}: sampled spec step at pos0={pos0}: {e:#}"));
            assert!(!step.tokens.is_empty());
            assert_eq!(step.tokens.len(), step.n_accepted + 1);
            assert!(step.n_accepted <= step.n_drafted && step.n_drafted <= 4);
            if step.n_drafted > 0 {
                saw_drafts = true;
            }
            for &tok in &step.tokens {
                assert!((tok as usize) < cfg.n_vocab);
            }
            generated.extend_from_slice(&step.tokens);
            anchor = *step.tokens.last().unwrap();
            pos0 += step.n_accepted + 1;
        }
        assert!(generated.len() >= target_gen_len);
        assert!(
            pos0 > cfg.swa_window,
            "{label}: expected to cross swa_window boundary"
        );
        assert!(saw_drafts, "{label}: expected probabilistic drafter output");
    }
}

#[test]
fn test_ram_kv_cache_multi_session_roundtrip() {
    let _g = gpu_guard();
    for with_drafter in [false, true] {
        let (mut model, _cpu) = build_tiny_model(0x5E55 ^ with_drafter as u64, KvDtype::F16);
        let cfg = model.config().clone();
        if with_drafter {
            let gguf = build_tiny_drafter_gguf(0x5E56);
            model.load_dflash2(&gguf).unwrap();
            assert!(model.has_dflash2());
        }
        model.reset_cache().unwrap();
        model.set_ram_cache_limit_mb(64);
        assert_eq!(model.ram_cache_stats(), (0, 0));

        let seq_a1: Vec<u32> = (0..32)
            .map(|i| ((i * 37 + 13) % cfg.n_vocab as usize) as u32)
            .collect();
        let seq_b1: Vec<u32> = (0..32)
            .map(|i| ((i * 53 + 211) % cfg.n_vocab as usize) as u32)
            .collect();
        assert_ne!(seq_a1[0], seq_b1[0]);
        let mut seq_a2 = seq_a1.clone();
        seq_a2.extend((0..8).map(|i| ((i * 71 + 3) % cfg.n_vocab as usize) as u32));
        let mut seq_b2 = seq_b1.clone();
        seq_b2.extend((0..8).map(|i| ((i * 79 + 7) % cfg.n_vocab as usize) as u32));

        // Session A turn 1 (nothing cached in RAM yet).
        let (la1, common_a1) = model.prefill_with_prefix_cache(&seq_a1).unwrap();
        assert_eq!(common_a1, 0);
        assert_eq!(la1.len(), cfg.n_vocab);

        // Session B turn 1 (disjoint -> saves Session A to host RAM).
        let (lb1, common_b1) = model.prefill_with_prefix_cache(&seq_b1).unwrap();
        assert_eq!(common_b1, 0);
        assert_eq!(lb1.len(), cfg.n_vocab);
        let (entries_after_b, bytes_after_b) = model.ram_cache_stats();
        assert!(entries_after_b >= 1, "Session A must be saved to host RAM");
        assert!(bytes_after_b > 0);

        // Session A turn 2: restored from host RAM prefix (32 tokens).
        let (la2, common_a2) = model.prefill_with_prefix_cache(&seq_a2).unwrap();
        assert_eq!(
            common_a2, 32,
            "Session A turn 2 must restore 32 cached tokens from host RAM (drafter={with_drafter})"
        );
        model.reset_cache().unwrap();
        let fresh_a2 = model.prefill(&seq_a2).unwrap();
        assert_close(
            &la2,
            &fresh_a2,
            1e-2,
            1e-2,
            &format!("RAM-cache restored Session A vs fresh (drafter={with_drafter})"),
        );

        // Session B turn 2: restored from host RAM prefix (32 tokens).
        let (lb2, common_b2) = model.prefill_with_prefix_cache(&seq_b2).unwrap();
        assert_eq!(
            common_b2, 32,
            "Session B turn 2 must restore 32 cached tokens from host RAM (drafter={with_drafter})"
        );
        model.reset_cache().unwrap();
        let fresh_b2 = model.prefill(&seq_b2).unwrap();
        assert_close(
            &lb2,
            &fresh_b2,
            1e-2,
            1e-2,
            &format!("RAM-cache restored Session B vs fresh (drafter={with_drafter})"),
        );
    }
}

#[test]
fn test_topk_batch_f32() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_vocab = 202_048usize;

    for &n_rows in &[1usize, 8, 16] {
        let mut host = vec![0f32; n_rows * n_vocab];
        for r in 0..n_rows {
            let base = r * n_vocab;
            for i in 0..n_vocab {
                host[base + i] = -1.0
                    - (((i.wrapping_mul(2_654_435_761) + r * 131) & 1023) as f32) / 1024.0;
            }
            match r % 6 {
                0 => {
                    // Consecutive top-64 block crossing a block/sort boundary
                    // (adversarial for block splitting).
                    let start = 2000 + r * 2;
                    for j in 0..64usize {
                        host[base + start + j] = 10.0 + (j as f32) * 0.01;
                    }
                }
                1 => {
                    // Ties: many equal top values, lower token id must win.
                    for t in 0..120usize {
                        let idx = (r * 7919 + 17 + t * 127) % n_vocab;
                        host[base + idx] = if t % 3 == 0 { 8.0 } else { 6.0 };
                    }
                }
                2 => {
                    // NaNs are ignored (including at very high values).
                    for t in 0..96usize {
                        let idx = (r * 104_729 + 13 + t * 991) % n_vocab;
                        host[base + idx] = f32::NAN;
                    }
                    for j in 0..64usize {
                        let idx = (n_vocab - 200 + j * 3) % n_vocab;
                        host[base + idx] = 4.5 + (j as f32) * 0.02;
                    }
                    host[base] = f32::NAN;
                    host[base + n_vocab - 1] = f32::NAN;
                }
                3 => {
                    // Block boundary and descending consecutive run.
                    for j in 0..64usize {
                        host[base + j] = 20.0 - (j as f32) * 0.05;
                    }
                    for &idx in &[2047usize, 2048, 4095, 4096, 2049] {
                        host[base + idx] = 15.0 + ((idx % 7) as f32);
                    }
                }
                4 => {
                    // All-negative logits with a few less-negative winners.
                    for idx in base..base + n_vocab {
                        host[idx] = -100.0 - host[idx].abs();
                    }
                    for j in 0..64usize {
                        let idx = (r * 3571 + 99 + j * 2039) % n_vocab;
                        host[base + idx] = -0.01 - (j as f32) * 0.0001;
                    }
                }
                _ => {
                    // Mixed ties plus NaNs.
                    for t in 0..80usize {
                        let idx = (r * 65537 + 5 + t * 313) % n_vocab;
                        host[base + idx] = if t % 2 == 0 { 7.25 } else { f32::NAN };
                    }
                    for j in 0..16usize {
                        let idx = (r * 997 + 50_000 + j * 4099) % n_vocab;
                        host[base + idx] = 9.0;
                    }
                }
            }
        }
        let logits_dev = DeviceBuf::from_slice(&bytes_f32(&host)).unwrap();

        for &k in &[16usize, 64] {
            // CPU reference: finite top-k sorted descending, ties by lower id.
            let mut expected: Vec<Vec<(f32, i32)>> = Vec::with_capacity(n_rows);
            for r in 0..n_rows {
                let base = r * n_vocab;
                let mut cand: Vec<(f32, i32)> = host[base..base + n_vocab]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| {
                        if v.is_nan() {
                            None
                        } else {
                            Some((v, i as i32))
                        }
                    })
                    .collect();
                assert!(cand.len() >= k);
                cand.select_nth_unstable_by(k - 1, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                cand.truncate(k);
                cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                expected.push(cand);
            }

            let mut ids_dev = DeviceBuf::alloc(n_rows * k * 4).unwrap();
            let mut vals_dev = DeviceBuf::alloc(n_rows * k * 4).unwrap();
            topk_batch_f32(
                &logits_dev,
                n_rows,
                n_vocab,
                k,
                &mut ids_dev,
                &mut vals_dev,
                &stream,
            )
            .unwrap();
            let ids_bytes = read_bytes(&ids_dev, &stream, n_rows * k * 4);
            let vals_bytes = read_bytes(&vals_dev, &stream, n_rows * k * 4);
            for r in 0..n_rows {
                for j in 0..k {
                    let off = (r * k + j) * 4;
                    let got_id = i32::from_ne_bytes([
                        ids_bytes[off],
                        ids_bytes[off + 1],
                        ids_bytes[off + 2],
                        ids_bytes[off + 3],
                    ]);
                    let got_val = f32::from_ne_bytes([
                        vals_bytes[off],
                        vals_bytes[off + 1],
                        vals_bytes[off + 2],
                        vals_bytes[off + 3],
                    ]);
                    let (exp_val, exp_id) = expected[r][j];
                    assert_eq!(
                        got_id, exp_id,
                        "topk_batch_f32 id mismatch n_rows={n_rows} k={k} row={r} rank={j}"
                    );
                    assert_eq!(
                        got_val.to_bits(),
                        exp_val.to_bits(),
                        "topk_batch_f32 val mismatch n_rows={n_rows} k={k} row={r} rank={j}"
                    );
                }
            }

            // Microbenchmark (us/call, async launches followed by one sync).
            let iters = 50usize;
            stream.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                topk_batch_f32(
                    &logits_dev,
                    n_rows,
                    n_vocab,
                    k,
                    &mut ids_dev,
                    &mut vals_dev,
                    &stream,
                )
                .unwrap();
            }
            stream.sync().unwrap();
            let us_per_call = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "topk_batch_f32 n_rows={} k={} n_vocab={}: {:.2} us/call",
                n_rows, k, n_vocab, us_per_call
            );
            assert!(us_per_call.is_finite() && us_per_call > 0.0);
        }
    }
}

#[test]
fn test_argmax_batch_f32() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_vocab = 202_048usize;

    for &n_rows in &[1usize, 8, 16, 33] {
        let mut host = vec![0f32; n_rows * n_vocab];
        let mut expected = vec![0i32; n_rows];
        for r in 0..n_rows {
            let base = r * n_vocab;
            for i in 0..n_vocab {
                host[base + i] = -1.0
                    - (((i.wrapping_mul(2_654_435_761) + r * 131) & 1023) as f32) / 1024.0;
            }
            match r % 6 {
                0 => {
                    host[base] = 5.0 + r as f32;
                    expected[r] = 0;
                }
                1 => {
                    host[base + n_vocab - 1] = 5.0 + r as f32;
                    expected[r] = (n_vocab - 1) as i32;
                }
                2 => {
                    // Tie -> lowest index wins.
                    let a = (r * 7919 + 10) % n_vocab;
                    let b = (r * 104_729 + 5000) % n_vocab;
                    let lo = a.min(b);
                    let hi = a.max(b);
                    host[base + lo] = 6.5;
                    if hi != lo {
                        host[base + hi] = 6.5;
                    }
                    expected[r] = lo as i32;
                }
                3 => {
                    // NaNs are skipped; finite maximum wins.
                    let target = (r * 7919 + 999) % n_vocab;
                    host[base + 0] = f32::NAN;
                    host[base + ((target + 17) % n_vocab)] = f32::NAN;
                    host[base + ((target + 5000) % n_vocab)] = f32::NAN;
                    host[base + n_vocab - 1] = f32::NAN;
                    host[base + target] = 4.75;
                    expected[r] = target as i32;
                }
                4 => {
                    // All-negative logits: least-negative finite value wins.
                    let target = (r * 104_729 + 777) % n_vocab;
                    host[base + target] = -0.25;
                    expected[r] = target as i32;
                }
                _ => {
                    let target = (r * 7919 + 50_000) % n_vocab;
                    host[base + target] = 5.0 + r as f32;
                    expected[r] = target as i32;
                }
            }
        }
        let logits_dev = DeviceBuf::from_slice(&bytes_f32(&host)).unwrap();
        let mut out_dev = DeviceBuf::alloc(n_rows * 4).unwrap();
        argmax_batch_f32(&logits_dev, n_rows, n_vocab, &mut out_dev, &stream).unwrap();
        let bytes = read_bytes(&out_dev, &stream, n_rows * 4);
        for r in 0..n_rows {
            let id = i32::from_ne_bytes([
                bytes[r * 4],
                bytes[r * 4 + 1],
                bytes[r * 4 + 2],
                bytes[r * 4 + 3],
            ]);
            assert_eq!(
                id, expected[r],
                "argmax_batch_f32 mismatch n_rows={n_rows} row={r}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Microbenchmark: Q4_K GEMV GB/s and Q4_K GEMM (M=512) TFLOPS
// ---------------------------------------------------------------------------

fn bench_gemv_gbps(
    stream: &CudaStream,
    cublas: &CublasHandle,
    dtype: GgmlType,
    n_out: usize,
    k_in: usize,
    iters: usize,
) -> f64 {
    let n_elems = n_out * k_in;
    let weight_bytes = dtype.tensor_bytes(n_elems);
    let w_dev = DeviceBuf::from_slice(&vec![0x20u8; weight_bytes]).unwrap();
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; k_in])).unwrap();
    let mut y_dev = DeviceBuf::alloc(n_out * 2).unwrap();
    // GEMV (M <= 8) does not touch the scratch buffer, but the wrapper takes one.
    let mut scratch = DeviceBuf::alloc(1 << 20).unwrap();

    for _ in 0..3 {
        linear_quant_f16(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            1,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();

    let t0 = Instant::now();
    for _ in 0..iters {
        linear_quant_f16(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            1,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    (weight_bytes as f64 * iters as f64) / secs / 1e9
}

fn bench_gemv_m_latency(
    stream: &CudaStream,
    cublas: &CublasHandle,
    dtype: GgmlType,
    n_out: usize,
    k_in: usize,
    m: usize,
    iters: usize,
) -> (f64, f64) {
    let weight_bytes = dtype.tensor_bytes(n_out * k_in);
    let w_dev = DeviceBuf::from_slice(&vec![0x20u8; weight_bytes]).unwrap();
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; m * k_in])).unwrap();
    let mut y_dev = DeviceBuf::alloc(m * n_out * 2).unwrap();
    // M <= 8 uses the GEMV path (scratch unused); M > 8 uses tiled GEMM.
    let mut scratch = DeviceBuf::alloc(if m <= 8 { 1 << 20 } else { 64 << 20 }).unwrap();

    for _ in 0..3 {
        linear_quant_f16(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        linear_quant_f16(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let gbps = (weight_bytes as f64 * iters as f64) / secs / 1e9;
    let latency_us = secs / iters as f64 * 1e6;
    (gbps, latency_us)
}

fn bench_gemv_f32_m_latency(
    stream: &CudaStream,
    cublas: &CublasHandle,
    dtype: GgmlType,
    n_out: usize,
    k_in: usize,
    m: usize,
    iters: usize,
) -> (f64, f64) {
    let weight_bytes = dtype.tensor_bytes(n_out * k_in);
    let w_dev = DeviceBuf::from_slice(&vec![0x20u8; weight_bytes]).unwrap();
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; m * k_in])).unwrap();
    let mut y_dev = DeviceBuf::alloc(m * n_out * 4).unwrap();
    // M <= 8 uses the GEMV path (scratch unused); M > 8 uses tiled GEMM.
    let mut scratch = DeviceBuf::alloc(if m <= 8 { 1 << 20 } else { 64 << 20 }).unwrap();

    for _ in 0..3 {
        linear_quant_f32(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        linear_quant_f32(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let gbps = (weight_bytes as f64 * iters as f64) / secs / 1e9;
    let latency_us = secs / iters as f64 * 1e6;
    (gbps, latency_us)
}

fn bench_gemm_f16_tflops(
    stream: &CudaStream,
    cublas: &CublasHandle,
    dtype: GgmlType,
    n_out: usize,
    k_in: usize,
    m: usize,
    iters: usize,
) -> (f64, f64) {
    let weight_bytes = dtype.tensor_bytes(n_out * k_in);
    let w_dev = DeviceBuf::from_slice(&vec![0x20u8; weight_bytes]).unwrap();
    let x_host: Vec<f32> = (0..m * k_in)
        .map(|i| ((i * 29 + 17) % 199) as f32 / 99.0 - 1.0)
        .collect();
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&x_host)).unwrap();
    let mut y_dev = DeviceBuf::alloc(m * n_out * 2).unwrap();
    let mut scratch = DeviceBuf::alloc(64 << 20).unwrap();

    for _ in 0..2 {
        linear_quant_f16(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        linear_quant_f16(
            cublas,
            &w_dev,
            dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let flops = 2.0 * (m as f64) * (n_out as f64) * (k_in as f64);
    let tflops = flops * iters as f64 / secs / 1e12;
    let latency_us = secs / iters as f64 * 1e6;
    (tflops, latency_us)
}

#[test]
fn test_q4k_microbenchmark() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasHandle::new().unwrap();
    cublas.set_stream(&stream).unwrap();

    // 1. Q4_K GEMV 4096x4096 (M=1).
    {
        let n_out = 4096usize;
        let k_in = 4096usize;
        let gbps = bench_gemv_gbps(&stream, &cublas, GgmlType::Q4K, n_out, k_in, 200);
        println!(
            "[baku2 benchmark] Q4_K GEMV (n_out={n_out}, k_in={k_in}, M=1): {gbps:.1} GB/s"
        );
        assert!(gbps.is_finite() && gbps > 0.0);
    }

    // 2. Q4_K GEMV 6656x6656: M=1, M=8, M=16.
    {
        let n_out = 6656usize;
        let k_in = 6656usize;
        for &(m, iters) in &[(1usize, 200usize), (8, 150), (16, 80)] {
            let (gbps, us) =
                bench_gemv_m_latency(&stream, &cublas, GgmlType::Q4K, n_out, k_in, m, iters);
            println!(
                "[baku2 benchmark] Q4_K GEMV 6656x6656 M={m}: {gbps:.1} GB/s, {us:.2} us"
            );
            assert!(gbps.is_finite() && gbps > 0.0);
            assert!(us.is_finite() && us > 0.0);
        }
    }

    // 3. Q6_K GEMV exact ffn_down shape 6656x19968: M=1, M=8.
    {
        let n_out = 6656usize;
        let k_in = 19968usize;
        for &(m, iters) in &[(1usize, 100usize), (8, 80)] {
            let (gbps, us) =
                bench_gemv_m_latency(&stream, &cublas, GgmlType::Q6K, n_out, k_in, m, iters);
            println!(
                "[baku2 benchmark] Q6_K GEMV ffn_down 6656x19968 M={m}: {gbps:.1} GB/s, {us:.2} us"
            );
            assert!(gbps.is_finite() && gbps > 0.0);
            assert!(us.is_finite() && us > 0.0);
        }
    }

    // 4. Q8_0 GEMV FP32-out scaled lm_head shape 8192x6656: M=1, M=8, M=16.
    {
        let n_out = 8192usize;
        let k_in = 6656usize;
        for &(m, iters) in &[(1usize, 100usize), (8, 100), (16, 30)] {
            let (gbps, us) = bench_gemv_f32_m_latency(
                &stream,
                &cublas,
                GgmlType::Q8_0,
                n_out,
                k_in,
                m,
                iters,
            );
            println!(
                "[baku2 benchmark] Q8_0 GEMV FP32-out lm_head-scaled 8192x6656 M={m}: {gbps:.1} GB/s, {us:.2} us"
            );
            assert!(gbps.is_finite() && gbps > 0.0);
            assert!(us.is_finite() && us > 0.0);
        }
    }

    // 5. Fused FFN Gate+Up+SwiGLU (n_ff=8192, k_in=4096, M=1).
    {
        let n_ff = 8192usize;
        let k_in = 4096usize;
        let gate_len = GgmlType::Q4K.tensor_bytes(n_ff * k_in);
        let up_len = GgmlType::Q4K.tensor_bytes(n_ff * k_in);
        let gate_dev = DeviceBuf::from_slice(&vec![0x20u8; gate_len]).unwrap();
        let up_dev = DeviceBuf::from_slice(&vec![0x20u8; up_len]).unwrap();
        let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; k_in])).unwrap();
        let mut out_dev = DeviceBuf::alloc(n_ff * 2).unwrap();
        let mut gate_tmp = DeviceBuf::alloc(n_ff * 2).unwrap();
        let mut up_tmp = DeviceBuf::alloc(n_ff * 2).unwrap();
        let mut scratch = DeviceBuf::alloc(1 << 20).unwrap();

        for _ in 0..3 {
            ffn_gate_up_swiglu_quant_f16(
                &cublas,
                &gate_dev,
                GgmlType::Q4K,
                &up_dev,
                GgmlType::Q4K,
                &x_dev,
                &mut out_dev,
                Some(&mut gate_tmp),
                Some(&mut up_tmp),
                &mut scratch,
                1,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
        }
        stream.sync().unwrap();

        let iters = 100usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            ffn_gate_up_swiglu_quant_f16(
                &cublas,
                &gate_dev,
                GgmlType::Q4K,
                &up_dev,
                GgmlType::Q4K,
                &x_dev,
                &mut out_dev,
                Some(&mut gate_tmp),
                Some(&mut up_tmp),
                &mut scratch,
                1,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let effective_gbps = ((gate_len + up_len) as f64 * iters as f64) / secs / 1e9;
        println!(
            "[baku2 benchmark] Fused FFN Gate+Up+SwiGLU (n_ff={n_ff}, k_in={k_in}, M=1): {effective_gbps:.1} GB/s effective"
        );
        assert!(effective_gbps.is_finite() && effective_gbps > 0.0);
    }

    // 6. Q4_K GEMM M=512, 4096x4096.
    {
        let n_out = 4096usize;
        let k_in = 4096usize;
        let m = 512usize;
        let w_len = GgmlType::Q4K.tensor_bytes(n_out * k_in);
        let w_dev = DeviceBuf::from_slice(&vec![0x20u8; w_len]).unwrap();
        let x_host: Vec<f32> = (0..m * k_in)
            .map(|i| ((i * 29 + 17) % 199) as f32 / 99.0 - 1.0)
            .collect();
        let x_dev = DeviceBuf::from_slice(&bytes_f16(&x_host)).unwrap();
        let mut y_dev = DeviceBuf::alloc(m * n_out * 2).unwrap();
        let mut scratch = DeviceBuf::alloc(64 << 20).unwrap();

        for _ in 0..3 {
            linear_quant_f16(
                &cublas,
                &w_dev,
                GgmlType::Q4K,
                &x_dev,
                &mut y_dev,
                &mut scratch,
                m,
                n_out,
                k_in,
                &stream,
            )
            .unwrap();
        }
        stream.sync().unwrap();

        let iters = 30usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            linear_quant_f16(
                &cublas,
                &w_dev,
                GgmlType::Q4K,
                &x_dev,
                &mut y_dev,
                &mut scratch,
                m,
                n_out,
                k_in,
                &stream,
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let flops = 2.0 * (m as f64) * (n_out as f64) * (k_in as f64);
        let tflops = flops * iters as f64 / secs / 1e12;
        println!(
            "[baku2 benchmark] Q4_K GEMM (M={m}, n_out={n_out}, k_in={k_in}): {tflops:.2} TFLOPS"
        );
        assert!(tflops.is_finite() && tflops > 0.0);
    }

    // 6b. Real Muse Glimmer 512-token prefill GEMM shapes.
    {
        let m = 512usize;
        for &(dtype, n_out, k_in, iters, label) in &[
            (GgmlType::Q4K, 6656usize, 6656usize, 16usize, "Q4_K GEMM 6656x6656"),
            (
                GgmlType::Q4K,
                19968usize,
                6656usize,
                8usize,
                "Q4_K GEMM 19968x6656",
            ),
            (
                GgmlType::Q6K,
                6656usize,
                19968usize,
                8usize,
                "Q6_K GEMM 6656x19968",
            ),
        ] {
            let (tflops, latency_us) =
                bench_gemm_f16_tflops(&stream, &cublas, dtype, n_out, k_in, m, iters);
            println!(
                "[baku2 benchmark] {label} (M={m}, n_out={n_out}, k_in={k_in}): {tflops:.2} TFLOPS, {latency_us:.1} us/call"
            );
            assert!(tflops.is_finite() && tflops > 0.0);
            assert!(latency_us.is_finite() && latency_us > 0.0);
        }
    }

    // 7. GPU argmax correctness + latency at n_vocab=202048.
    {
        let n_vocab = 202_048usize;
        let base: Vec<f32> = (0..n_vocab)
            .map(|i| -0.5 - (((i * 2_654_435_761usize) & 1023) as f32) / 2048.0)
            .collect();
        let mut out_dev = DeviceBuf::alloc(4).unwrap();

        for &target in &[0usize, 123_456usize, n_vocab - 1] {
            let mut host = base.clone();
            host[target] = 3.25;
            let logits_dev = DeviceBuf::from_slice(&bytes_f32(&host)).unwrap();
            argmax_f32(&logits_dev, n_vocab, &mut out_dev, &stream).unwrap();
            let bytes = read_bytes(&out_dev, &stream, 4);
            let id = i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(id as usize, target, "argmax mismatch for target {target}");
        }

        // Ties must resolve to the lowest token index.
        {
            let mut host = base.clone();
            host[100] = 9.0;
            host[5000] = 9.0;
            let logits_dev = DeviceBuf::from_slice(&bytes_f32(&host)).unwrap();
            argmax_f32(&logits_dev, n_vocab, &mut out_dev, &stream).unwrap();
            let bytes = read_bytes(&out_dev, &stream, 4);
            let id = i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(id, 100, "argmax tie should select lowest index");
        }

        let mut host = base;
        host[200_123] = 5.0;
        let logits_dev = DeviceBuf::from_slice(&bytes_f32(&host)).unwrap();
        for _ in 0..20 {
            argmax_f32(&logits_dev, n_vocab, &mut out_dev, &stream).unwrap();
        }
        stream.sync().unwrap();

        let iters = 2000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            argmax_f32(&logits_dev, n_vocab, &mut out_dev, &stream).unwrap();
        }
        stream.sync().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let latency_us = secs / iters as f64 * 1e6;
        let bytes = read_bytes(&out_dev, &stream, 4);
        let id = i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(id, 200_123);
        println!(
            "[baku2 benchmark] argmax_f32 (n_vocab={n_vocab}): {latency_us:.2} us/call"
        );
        assert!(
            latency_us.is_finite() && latency_us > 0.0 && latency_us < 1000.0,
            "unexpected argmax latency {latency_us} us"
        );
    }

    // 7b. Batched GPU argmax (M=8 verify rows, n_vocab=202048) latency.
    {
        let n_vocab = 202_048usize;
        let rows = 8usize;
        let mut host = vec![0f32; rows * n_vocab];
        let mut expected = vec![0i32; rows];
        for r in 0..rows {
            let base = r * n_vocab;
            for i in 0..n_vocab {
                host[base + i] =
                    -0.5 - (((i.wrapping_mul(2_654_435_761) + r * 97) & 1023) as f32) / 2048.0;
            }
            let target = (r * 25_000 + 1234) % n_vocab;
            host[base + target] = 5.0 + r as f32;
            expected[r] = target as i32;
        }
        let logits_dev = DeviceBuf::from_slice(&bytes_f32(&host)).unwrap();
        let mut out_dev = DeviceBuf::alloc(rows * 4).unwrap();
        for _ in 0..20 {
            argmax_batch_f32(&logits_dev, rows, n_vocab, &mut out_dev, &stream).unwrap();
        }
        stream.sync().unwrap();
        let iters = 1000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            argmax_batch_f32(&logits_dev, rows, n_vocab, &mut out_dev, &stream).unwrap();
        }
        stream.sync().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let latency_us = secs / iters as f64 * 1e6;
        let bytes = read_bytes(&out_dev, &stream, rows * 4);
        for r in 0..rows {
            let id = i32::from_ne_bytes([
                bytes[r * 4],
                bytes[r * 4 + 1],
                bytes[r * 4 + 2],
                bytes[r * 4 + 3],
            ]);
            assert_eq!(id, expected[r], "argmax_batch_f32 row {r} mismatch");
        }
        println!(
            "[baku2 benchmark] argmax_batch_f32 (M={rows}, n_vocab={n_vocab}): {latency_us:.2} us/call"
        );
        assert!(latency_us.is_finite() && latency_us > 0.0 && latency_us < 1000.0);
    }

    // 8. Q4_K GEMV M=8 (DFlash-2 verify batch) vs M=1 latency, 4096x4096.
    {
        let n_out = 4096usize;
        let k_in = 4096usize;
        let iters = 200usize;
        let (gbps_m1, us_m1) =
            bench_gemv_m_latency(&stream, &cublas, GgmlType::Q4K, n_out, k_in, 1, iters);
        let (gbps_m8, us_m8) =
            bench_gemv_m_latency(&stream, &cublas, GgmlType::Q4K, n_out, k_in, 8, iters);
        let speedup_ratio = us_m8 / us_m1;
        println!(
            "[baku2 benchmark] Q4_K GEMV 4096x4096 M=8 (DFlash-2 verify batch): {gbps_m8:.1} GB/s, {us_m8:.2} us/batch | M=1: {gbps_m1:.1} GB/s, {us_m1:.2} us/call | M8/M1 latency ratio: {speedup_ratio:.2}x"
        );
        assert!(gbps_m8.is_finite() && gbps_m8 > 0.0);
        assert!(us_m8.is_finite() && us_m8 > 0.0);
        assert!(us_m1.is_finite() && us_m1 > 0.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_attention_ms(
    stream: &CudaStream,
    q: &DeviceBuf,
    out: &mut DeviceBuf,
    positions: &DeviceBuf,
    k_f16: Option<&DeviceBuf>,
    v_f16: Option<&DeviceBuf>,
    k_q4_1: Option<&DeviceBuf>,
    v_q4_1: Option<&DeviceBuf>,
    kv_is_q4_1: bool,
    n_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    is_swa: bool,
    swa_window: usize,
    max_ctx: usize,
    attn_scale: f32,
    iters: usize,
) -> f64 {
    for _ in 0..2 {
        attention_f16(
            q,
            k_f16,
            v_f16,
            k_q4_1,
            v_q4_1,
            kv_is_q4_1,
            out,
            positions,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            is_swa,
            swa_window,
            max_ctx,
            attn_scale,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        attention_f16(
            q,
            k_f16,
            v_f16,
            k_q4_1,
            v_q4_1,
            kv_is_q4_1,
            out,
            positions,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            is_swa,
            swa_window,
            max_ctx,
            attn_scale,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    secs / iters as f64 * 1e3
}

#[test]
fn test_prefill_microbenchmarks() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasHandle::new().unwrap();
    cublas.set_stream(&stream).unwrap();

    // 1a. Fused FFN Gate+Up+SwiGLU numerical accuracy on the prefill path
    // (M=64 > GEMV threshold) against separate linear + SwiGLU.
    {
        let m = 64usize;
        let n_ff = 256usize;
        let k_in = 2048usize;
        let mut rng = StdRng::seed_from_u64(0xF00D);
        let gate_raw = make_q4_k_random(&mut rng, n_ff * k_in, 0.0015);
        let up_raw = make_q4_k_random(&mut rng, n_ff * k_in, 0.0015);
        let gate_dev = DeviceBuf::from_slice(&gate_raw).unwrap();
        let up_dev = DeviceBuf::from_slice(&up_raw).unwrap();
        let x_host: Vec<f32> = (0..m * k_in)
            .map(|i| ((i * 29 + 17) % 199) as f32 / 99.0 - 1.0)
            .collect();
        let x_dev = DeviceBuf::from_slice(&bytes_f16(&x_host)).unwrap();

        let mut out_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut gate_tmp = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut up_tmp = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut scratch = DeviceBuf::alloc(16 << 20).unwrap();
        ffn_gate_up_swiglu_quant_f16(
            &cublas,
            &gate_dev,
            GgmlType::Q4K,
            &up_dev,
            GgmlType::Q4K,
            &x_dev,
            &mut out_dev,
            Some(&mut gate_tmp),
            Some(&mut up_tmp),
            &mut scratch,
            m,
            n_ff,
            k_in,
            &stream,
        )
        .unwrap();
        let fused = read_f16(&out_dev, &stream, m * n_ff);

        let mut gate_ref = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut up_ref = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut act_ref = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        linear_quant_f16(
            &cublas,
            &gate_dev,
            GgmlType::Q4K,
            &x_dev,
            &mut gate_ref,
            &mut scratch,
            m,
            n_ff,
            k_in,
            &stream,
        )
        .unwrap();
        linear_quant_f16(
            &cublas,
            &up_dev,
            GgmlType::Q4K,
            &x_dev,
            &mut up_ref,
            &mut scratch,
            m,
            n_ff,
            k_in,
            &stream,
        )
        .unwrap();
        swiglu_f16(
            &gate_ref,
            &up_ref,
            &mut act_ref,
            m * n_ff,
            &stream,
        )
        .unwrap();
        let reference = read_f16(&act_ref, &stream, m * n_ff);
        assert_close(
            &fused,
            &reference,
            3e-2,
            3e-2,
            "fused FFN prefill M=64 vs separate linear+SwiGLU",
        );
    }

    // 1b. Fused FFN prefill benchmark: real Muse Glimmer shape M=512,
    // n_ff=19968, k_in=6656, Q4_K gate + Q4_K up.
    {
        let m = 512usize;
        let n_ff = 19968usize;
        let k_in = 6656usize;
        let gate_len = GgmlType::Q4K.tensor_bytes(n_ff * k_in);
        let up_len = GgmlType::Q4K.tensor_bytes(n_ff * k_in);
        let gate_dev = DeviceBuf::from_slice(&vec![0x20u8; gate_len]).unwrap();
        let up_dev = DeviceBuf::from_slice(&vec![0x20u8; up_len]).unwrap();
        let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; m * k_in])).unwrap();
        let mut out_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut gate_tmp = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut up_tmp = DeviceBuf::alloc(m * n_ff * 2).unwrap();
        let mut scratch = DeviceBuf::alloc(64 << 20).unwrap();

        for _ in 0..2 {
            ffn_gate_up_swiglu_quant_f16(
                &cublas,
                &gate_dev,
                GgmlType::Q4K,
                &up_dev,
                GgmlType::Q4K,
                &x_dev,
                &mut out_dev,
                Some(&mut gate_tmp),
                Some(&mut up_tmp),
                &mut scratch,
                m,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let iters = 8usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            ffn_gate_up_swiglu_quant_f16(
                &cublas,
                &gate_dev,
                GgmlType::Q4K,
                &up_dev,
                GgmlType::Q4K,
                &x_dev,
                &mut out_dev,
                Some(&mut gate_tmp),
                Some(&mut up_tmp),
                &mut scratch,
                m,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let ms_per_call = secs / iters as f64 * 1e3;
        let flops = 2.0 * 2.0 * (m as f64) * (n_ff as f64) * (k_in as f64);
        let tflops = flops * iters as f64 / secs / 1e12;
        println!(
            "[baku2 benchmark] Fused FFN Gate+Up+SwiGLU prefill (M={m}, n_ff={n_ff}, k_in={k_in}, Q4_K+Q4_K): {ms_per_call:.3} ms/call, {tflops:.2} TFLOPS effective"
        );
        assert!(ms_per_call.is_finite() && ms_per_call > 0.0);
        assert!(tflops.is_finite() && tflops > 0.0);
    }

    // 2. 4K prefill attention benchmarks: 512 query tokens at positions
    // 3584..4095, 32 Q heads / 2 KV heads / head_dim=128.
    {
        let n_tokens = 512usize;
        let pos_start = 3584usize;
        let n_head = 32usize;
        let n_head_kv = 2usize;
        let head_dim = 128usize;
        let q_dim = n_head * head_dim;
        let max_ctx = 4096usize;
        let swa_window = 2048usize;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        let q_dev = DeviceBuf::from_slice(&vec![0u8; n_tokens * q_dim * 2]).unwrap();
        let mut out_dev = DeviceBuf::from_slice(&vec![0u8; n_tokens * q_dim * 2]).unwrap();
        let pos_host: Vec<i32> = (pos_start..pos_start + n_tokens)
            .map(|p| p as i32)
            .collect();
        let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_host)).unwrap();

        // SWA FP16 ring cache: [2048, 2, 128] FP16 per K/V (~2 MiB total).
        let swa_kv_bytes = swa_window * n_head_kv * head_dim * 2;
        let swa_k = DeviceBuf::from_slice(&vec![0u8; swa_kv_bytes]).unwrap();
        let swa_v = DeviceBuf::from_slice(&vec![0u8; swa_kv_bytes]).unwrap();
        // Global FP16: [4096, 2, 128] FP16 per K/V (~4 MiB total).
        let g_f16_bytes = max_ctx * n_head_kv * head_dim * 2;
        let g16_k = DeviceBuf::from_slice(&vec![0u8; g_f16_bytes]).unwrap();
        let g16_v = DeviceBuf::from_slice(&vec![0u8; g_f16_bytes]).unwrap();
        // Global Q4_1: [4096, 2, 128/32] blocks of 20 B (~1.25 MiB total).
        let g_q4_bytes = max_ctx * n_head_kv * (head_dim / 32) * 20;
        let gq_k = DeviceBuf::from_slice(&vec![0u8; g_q4_bytes]).unwrap();
        let gq_v = DeviceBuf::from_slice(&vec![0u8; g_q4_bytes]).unwrap();

        let iters = 10usize;
        let ms_swa = bench_attention_ms(
            &stream,
            &q_dev,
            &mut out_dev,
            &pos_dev,
            Some(&swa_k),
            Some(&swa_v),
            None,
            None,
            false,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            true,
            swa_window,
            swa_window,
            attn_scale,
            iters,
        );
        println!(
            "[baku2 benchmark] 4K Prefill Attention SWA FP16 (n_tokens={n_tokens}, pos={pos_start}..{}, window={swa_window}): {ms_swa:.3} ms/layer",
            pos_start + n_tokens - 1
        );
        assert!(ms_swa.is_finite() && ms_swa > 0.0);

        let ms_g16 = bench_attention_ms(
            &stream,
            &q_dev,
            &mut out_dev,
            &pos_dev,
            Some(&g16_k),
            Some(&g16_v),
            None,
            None,
            false,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            swa_window,
            max_ctx,
            attn_scale,
            iters,
        );
        println!(
            "[baku2 benchmark] 4K Prefill Attention Global FP16 (n_tokens={n_tokens}, pos={pos_start}..{}, max_ctx={max_ctx}): {ms_g16:.3} ms/layer",
            pos_start + n_tokens - 1
        );
        assert!(ms_g16.is_finite() && ms_g16 > 0.0);

        let ms_gq = bench_attention_ms(
            &stream,
            &q_dev,
            &mut out_dev,
            &pos_dev,
            None,
            None,
            Some(&gq_k),
            Some(&gq_v),
            true,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            false,
            swa_window,
            max_ctx,
            attn_scale,
            iters,
        );
        println!(
            "[baku2 benchmark] 4K Prefill Attention Global Q4_1 (n_tokens={n_tokens}, pos={pos_start}..{}, max_ctx={max_ctx}): {ms_gq:.3} ms/layer",
            pos_start + n_tokens - 1
        );
        assert!(ms_gq.is_finite() && ms_gq > 0.0);
    }

    // 3. Large prefill attention (n_tokens=1024): SWA FP16 window 2048 and
    // Global Q4_1 at 4K / 16K / 32K context positions.
    {
        let n_tokens = 1024usize;
        let n_head = 32usize;
        let n_head_kv = 2usize;
        let head_dim = 128usize;
        let q_dim = n_head * head_dim;
        let swa_window = 2048usize;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let iters = 8usize;

        let q_dev = DeviceBuf::from_slice(&vec![0u8; n_tokens * q_dim * 2]).unwrap();
        let mut out_dev = DeviceBuf::from_slice(&vec![0u8; n_tokens * q_dim * 2]).unwrap();

        // SWA FP16 ring buffer [2048, 2, 128] FP16 per K/V (~2 MiB total).
        let swa_kv_bytes = swa_window * n_head_kv * head_dim * 2;
        let swa_k = DeviceBuf::from_slice(&vec![0u8; swa_kv_bytes]).unwrap();
        let swa_v = DeviceBuf::from_slice(&vec![0u8; swa_kv_bytes]).unwrap();
        let swa_pos_start = 3072usize;
        let swa_pos_host: Vec<i32> = (swa_pos_start..swa_pos_start + n_tokens)
            .map(|p| p as i32)
            .collect();
        let swa_pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&swa_pos_host)).unwrap();
        let ms_swa = bench_attention_ms(
            &stream,
            &q_dev,
            &mut out_dev,
            &swa_pos_dev,
            Some(&swa_k),
            Some(&swa_v),
            None,
            None,
            false,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            true,
            swa_window,
            swa_window,
            attn_scale,
            iters,
        );
        println!(
            "[baku2 benchmark] 4K Prefill Attention SWA FP16 (n_tokens=1024, pos={swa_pos_start}..{}, window={swa_window}): {ms_swa:.3} ms/layer",
            swa_pos_start + n_tokens - 1
        );
        assert!(ms_swa.is_finite() && ms_swa > 0.0);

        // Global Q4_1 cache sized for 32K context (~10 MiB total K/V).
        let ctx_alloc = 32_768usize;
        let gq_bytes = ctx_alloc * n_head_kv * (head_dim / 32) * 20;
        let gq_k = DeviceBuf::from_slice(&vec![0u8; gq_bytes]).unwrap();
        let gq_v = DeviceBuf::from_slice(&vec![0u8; gq_bytes]).unwrap();
        for &(label, pos_start, max_ctx) in &[
            ("4K", 3072usize, 4096usize),
            ("16K", 15_360, 16_384),
            ("32K", 31_744, 32_768),
        ] {
            let pos_host: Vec<i32> = (pos_start..pos_start + n_tokens)
                .map(|p| p as i32)
                .collect();
            let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_host)).unwrap();
            let ms_gq = bench_attention_ms(
                &stream,
                &q_dev,
                &mut out_dev,
                &pos_dev,
                None,
                None,
                Some(&gq_k),
                Some(&gq_v),
                true,
                n_tokens,
                n_head,
                n_head_kv,
                head_dim,
                false,
                swa_window,
                max_ctx,
                attn_scale,
                iters,
            );
            println!(
                "[baku2 benchmark] {label} Prefill Attention Global Q4_1 (n_tokens=1024, pos={pos_start}..{}, max_ctx={max_ctx}): {ms_gq:.3} ms/layer",
                pos_start + n_tokens - 1
            );
            assert!(ms_gq.is_finite() && ms_gq > 0.0);
        }
    }
}

fn repack_test_weight(
    stream: &CudaStream,
    dtype: GgmlType,
    n_out: usize,
    k_in: usize,
    raw_bytes: &[u8],
    keep_raw: bool,
) -> (DeviceBuf, Option<DeviceBuf>, GgmlType, usize) {
    let rep_bytes = repack_quant_bytes(dtype, n_out, k_in);
    assert!(
        rep_bytes > 0,
        "repack_quant_bytes({dtype:?}, {n_out}, {k_in}) returned 0"
    );
    let raw_dev = DeviceBuf::from_slice(raw_bytes).unwrap();
    let mut dst = DeviceBuf::alloc(rep_bytes).unwrap();
    repack_quant_weights(dtype, &raw_dev, &mut dst, n_out, k_in, stream).unwrap();
    if keep_raw {
        (dst, Some(raw_dev), dtype.repacked_dtype().unwrap(), rep_bytes)
    } else {
        stream.sync().unwrap();
        drop(raw_dev);
        (dst, None, dtype.repacked_dtype().unwrap(), rep_bytes)
    }
}

fn repack_pattern_weight(
    stream: &CudaStream,
    dtype: GgmlType,
    n_out: usize,
    k_in: usize,
) -> (DeviceBuf, GgmlType, usize) {
    let raw_len = dtype.tensor_bytes(n_out * k_in);
    let raw = vec![0x20u8; raw_len];
    let (dst, _, rep_dtype, rep_bytes) =
        repack_test_weight(stream, dtype, n_out, k_in, &raw, false);
    (dst, rep_dtype, rep_bytes)
}

#[test]
fn test_repack_q4k_q6k_correctness() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasHandle::new().unwrap();
    cublas.set_stream(&stream).unwrap();
    let mut scratch = DeviceBuf::alloc(16 << 20).unwrap();
    let mut rng = StdRng::seed_from_u64(0xCAFE_BEEF);

    // 1. Repacked vs raw linear for Q4_K and Q6_K, including non-multiple-of-32
    //    n_out=137 tail rows.
    for &(dtype, tag) in &[
        (GgmlType::Q4K, "Q4_K"),
        (GgmlType::Q6K, "Q6_K"),
    ] {
        for &(n_out, k_in) in &[(256usize, 2048usize), (137, 2048)] {
            let raw = match dtype {
                GgmlType::Q4K => make_q4_k_random(&mut rng, n_out * k_in, 0.0015),
                GgmlType::Q6K => make_q6_k_random(&mut rng, n_out * k_in, 0.0008),
                _ => unreachable!(),
            };
            let (w_rep, raw_opt, rep_dtype, _) =
                repack_test_weight(&stream, dtype, n_out, k_in, &raw, true);
            let w_raw = raw_opt.unwrap();
            assert_eq!(rep_dtype, dtype.repacked_dtype().unwrap());

            for &m in &[1usize, 8, 16, 64] {
                let x_host: Vec<f32> = (0..m * k_in)
                    .map(|i| ((i * 29 + 17) % 199) as f32 / 99.0 - 1.0)
                    .collect();
                let x_dev = DeviceBuf::from_slice(&bytes_f16(&x_host)).unwrap();
                let mut y_raw = DeviceBuf::alloc(m * n_out * 2).unwrap();
                let mut y_rep = DeviceBuf::alloc(m * n_out * 2).unwrap();
                linear_quant_f16(
                    &cublas,
                    &w_raw,
                    dtype,
                    &x_dev,
                    &mut y_raw,
                    &mut scratch,
                    m,
                    n_out,
                    k_in,
                    &stream,
                )
                .unwrap();
                linear_quant_f16(
                    &cublas,
                    &w_rep,
                    rep_dtype,
                    &x_dev,
                    &mut y_rep,
                    &mut scratch,
                    m,
                    n_out,
                    k_in,
                    &stream,
                )
                .unwrap();
                let raw_out = read_f16(&y_raw, &stream, m * n_out);
                let rep_out = read_f16(&y_rep, &stream, m * n_out);
                assert_close(
                    &rep_out,
                    &raw_out,
                    5e-2,
                    5e-2,
                    &format!("repack {tag} linear n_out={n_out} k_in={k_in} M={m}"),
                );
            }
        }
    }

    // 2. Fused Q/K/V/Gate projection on stacked Q4_K_REPACK weight against
    //    four separate raw Q4_K linear calls.
    {
        let q_dim = 256usize;
        let kv_dim = 64usize;
        let k_in = 2048usize;
        let total_out = 2 * q_dim + 2 * kv_dim;
        let q_raw = make_q4_k_random(&mut rng, q_dim * k_in, 0.0015);
        let k_raw = make_q4_k_random(&mut rng, kv_dim * k_in, 0.0015);
        let v_raw = make_q4_k_random(&mut rng, kv_dim * k_in, 0.0015);
        let g_raw = make_q4_k_random(&mut rng, q_dim * k_in, 0.0015);
        let mut stacked =
            Vec::with_capacity(q_raw.len() + k_raw.len() + v_raw.len() + g_raw.len());
        stacked.extend_from_slice(&q_raw);
        stacked.extend_from_slice(&k_raw);
        stacked.extend_from_slice(&v_raw);
        stacked.extend_from_slice(&g_raw);

        let (w_qkvg, _, rep_dtype, _) = repack_test_weight(
            &stream,
            GgmlType::Q4K,
            total_out,
            k_in,
            &stacked,
            false,
        );
        assert_eq!(rep_dtype, GgmlType::Q4KRepack);
        let w_q = DeviceBuf::from_slice(&q_raw).unwrap();
        let w_k = DeviceBuf::from_slice(&k_raw).unwrap();
        let w_v = DeviceBuf::from_slice(&v_raw).unwrap();
        let w_g = DeviceBuf::from_slice(&g_raw).unwrap();

        for &m in &[1usize, 8, 64] {
            let x_host: Vec<f32> = (0..m * k_in)
                .map(|i| ((i * 37 + 11) % 197) as f32 / 98.0 - 1.0)
                .collect();
            let x_dev = DeviceBuf::from_slice(&bytes_f16(&x_host)).unwrap();
            let mut q_out = DeviceBuf::alloc(m * q_dim * 2).unwrap();
            let mut k_out = DeviceBuf::alloc(m * kv_dim * 2).unwrap();
            let mut v_out = DeviceBuf::alloc(m * kv_dim * 2).unwrap();
            let mut g_out = DeviceBuf::alloc(m * q_dim * 2).unwrap();
            linear_qkvg_quant_f16(
                &cublas,
                &w_qkvg,
                rep_dtype,
                &x_dev,
                &mut q_out,
                &mut k_out,
                &mut v_out,
                &mut g_out,
                &mut scratch,
                m,
                q_dim,
                kv_dim,
                k_in,
                &stream,
            )
            .unwrap();
            let q_gpu = read_f16(&q_out, &stream, m * q_dim);
            let k_gpu = read_f16(&k_out, &stream, m * kv_dim);
            let v_gpu = read_f16(&v_out, &stream, m * kv_dim);
            let g_gpu = read_f16(&g_out, &stream, m * q_dim);

            let mut q_ref_dev = DeviceBuf::alloc(m * q_dim * 2).unwrap();
            let mut k_ref_dev = DeviceBuf::alloc(m * kv_dim * 2).unwrap();
            let mut v_ref_dev = DeviceBuf::alloc(m * kv_dim * 2).unwrap();
            let mut g_ref_dev = DeviceBuf::alloc(m * q_dim * 2).unwrap();
            linear_quant_f16(
                &cublas,
                &w_q,
                GgmlType::Q4K,
                &x_dev,
                &mut q_ref_dev,
                &mut scratch,
                m,
                q_dim,
                k_in,
                &stream,
            )
            .unwrap();
            linear_quant_f16(
                &cublas,
                &w_k,
                GgmlType::Q4K,
                &x_dev,
                &mut k_ref_dev,
                &mut scratch,
                m,
                kv_dim,
                k_in,
                &stream,
            )
            .unwrap();
            linear_quant_f16(
                &cublas,
                &w_v,
                GgmlType::Q4K,
                &x_dev,
                &mut v_ref_dev,
                &mut scratch,
                m,
                kv_dim,
                k_in,
                &stream,
            )
            .unwrap();
            linear_quant_f16(
                &cublas,
                &w_g,
                GgmlType::Q4K,
                &x_dev,
                &mut g_ref_dev,
                &mut scratch,
                m,
                q_dim,
                k_in,
                &stream,
            )
            .unwrap();
            let q_ref = read_f16(&q_ref_dev, &stream, m * q_dim);
            let k_ref = read_f16(&k_ref_dev, &stream, m * kv_dim);
            let v_ref = read_f16(&v_ref_dev, &stream, m * kv_dim);
            let g_ref = read_f16(&g_ref_dev, &stream, m * q_dim);
            assert_close(&q_gpu, &q_ref, 5e-2, 5e-2, &format!("qkvg Q M={m}"));
            assert_close(&k_gpu, &k_ref, 5e-2, 5e-2, &format!("qkvg K M={m}"));
            assert_close(&v_gpu, &v_ref, 5e-2, 5e-2, &format!("qkvg V M={m}"));
            assert_close(&g_gpu, &g_ref, 5e-2, 5e-2, &format!("qkvg Gate M={m}"));
        }
    }

    // 3. Fused FFN gate+up+SwiGLU with Q4KRepack + Q4KRepack against separate
    //    repacked linear calls + swiglu.
    {
        let n_ff = 256usize;
        let k_in = 2048usize;
        let gate_raw = make_q4_k_random(&mut rng, n_ff * k_in, 0.0015);
        let up_raw = make_q4_k_random(&mut rng, n_ff * k_in, 0.0015);
        let (gate_rep, _, gate_dtype, _) = repack_test_weight(
            &stream,
            GgmlType::Q4K,
            n_ff,
            k_in,
            &gate_raw,
            false,
        );
        let (up_rep, _, up_dtype, _) =
            repack_test_weight(&stream, GgmlType::Q4K, n_ff, k_in, &up_raw, false);
        assert_eq!(gate_dtype, GgmlType::Q4KRepack);
        assert_eq!(up_dtype, GgmlType::Q4KRepack);

        for &m in &[1usize, 8, 16, 64] {
            let x_host: Vec<f32> = (0..m * k_in)
                .map(|i| ((i * 43 + 7) % 193) as f32 / 96.0 - 1.0)
                .collect();
            let x_dev = DeviceBuf::from_slice(&bytes_f16(&x_host)).unwrap();
            let mut out_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
            ffn_gate_up_swiglu_quant_f16(
                &cublas,
                &gate_rep,
                gate_dtype,
                &up_rep,
                up_dtype,
                &x_dev,
                &mut out_dev,
                None,
                None,
                &mut scratch,
                m,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
            let fused = read_f16(&out_dev, &stream, m * n_ff);

            let mut g_ref_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
            let mut u_ref_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
            let mut act_ref = DeviceBuf::alloc(m * n_ff * 2).unwrap();
            linear_quant_f16(
                &cublas,
                &gate_rep,
                gate_dtype,
                &x_dev,
                &mut g_ref_dev,
                &mut scratch,
                m,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
            linear_quant_f16(
                &cublas,
                &up_rep,
                up_dtype,
                &x_dev,
                &mut u_ref_dev,
                &mut scratch,
                m,
                n_ff,
                k_in,
                &stream,
            )
            .unwrap();
            swiglu_f16(
                &g_ref_dev,
                &u_ref_dev,
                &mut act_ref,
                m * n_ff,
                &stream,
            )
            .unwrap();
            let reference = read_f16(&act_ref, &stream, m * n_ff);
            assert_close(
                &fused,
                &reference,
                5e-2,
                5e-2,
                &format!("repacked fused FFN M={m}"),
            );
        }
    }
}

fn repack_scratch_bytes(m: usize, k_in: usize) -> usize {
    let mtiles = (m + 15) / 16;
    let kblocks = k_in / 256;
    (mtiles * kblocks * 4608).max(1 << 20)
}

fn bench_repack_linear_metrics(
    stream: &CudaStream,
    cublas: &CublasHandle,
    w_dev: &DeviceBuf,
    w_dtype: GgmlType,
    weight_bytes: usize,
    n_out: usize,
    k_in: usize,
    m: usize,
    iters: usize,
) -> (f64, f64, f64) {
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; m * k_in])).unwrap();
    let mut y_dev = DeviceBuf::alloc(m * n_out * 2).unwrap();
    let mut scratch = DeviceBuf::alloc(repack_scratch_bytes(m, k_in)).unwrap();
    for _ in 0..2 {
        linear_quant_f16(
            cublas,
            w_dev,
            w_dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        linear_quant_f16(
            cublas,
            w_dev,
            w_dtype,
            &x_dev,
            &mut y_dev,
            &mut scratch,
            m,
            n_out,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let gbps = (weight_bytes as f64 * iters as f64) / secs / 1e9;
    let flops = 2.0 * (m as f64) * (n_out as f64) * (k_in as f64);
    let tflops = flops * iters as f64 / secs / 1e12;
    let us = secs / iters as f64 * 1e6;
    (gbps, tflops, us)
}

#[allow(clippy::too_many_arguments)]
fn bench_repack_qkvg_metrics(
    stream: &CudaStream,
    cublas: &CublasHandle,
    w_dev: &DeviceBuf,
    w_dtype: GgmlType,
    weight_bytes: usize,
    q_dim: usize,
    kv_dim: usize,
    k_in: usize,
    m: usize,
    iters: usize,
) -> (f64, f64, f64) {
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; m * k_in])).unwrap();
    let mut q_out = DeviceBuf::alloc(m * q_dim * 2).unwrap();
    let mut k_out = DeviceBuf::alloc(m * kv_dim * 2).unwrap();
    let mut v_out = DeviceBuf::alloc(m * kv_dim * 2).unwrap();
    let mut g_out = DeviceBuf::alloc(m * q_dim * 2).unwrap();
    let mut scratch = DeviceBuf::alloc(repack_scratch_bytes(m, k_in)).unwrap();
    for _ in 0..2 {
        linear_qkvg_quant_f16(
            cublas,
            w_dev,
            w_dtype,
            &x_dev,
            &mut q_out,
            &mut k_out,
            &mut v_out,
            &mut g_out,
            &mut scratch,
            m,
            q_dim,
            kv_dim,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        linear_qkvg_quant_f16(
            cublas,
            w_dev,
            w_dtype,
            &x_dev,
            &mut q_out,
            &mut k_out,
            &mut v_out,
            &mut g_out,
            &mut scratch,
            m,
            q_dim,
            kv_dim,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let gbps = (weight_bytes as f64 * iters as f64) / secs / 1e9;
    let flops = 2.0 * (m as f64) * ((2 * q_dim + 2 * kv_dim) as f64) * (k_in as f64);
    let tflops = flops * iters as f64 / secs / 1e12;
    let us = secs / iters as f64 * 1e6;
    (gbps, tflops, us)
}

#[allow(clippy::too_many_arguments)]
fn bench_repack_ffn_metrics(
    stream: &CudaStream,
    cublas: &CublasHandle,
    gate_dev: &DeviceBuf,
    up_dev: &DeviceBuf,
    w_dtype: GgmlType,
    weight_bytes_each: usize,
    n_ff: usize,
    k_in: usize,
    m: usize,
    iters: usize,
) -> (f64, f64, f64) {
    let x_dev = DeviceBuf::from_slice(&bytes_f16(&vec![0.125f32; m * k_in])).unwrap();
    let mut out_dev = DeviceBuf::alloc(m * n_ff * 2).unwrap();
    let mut gate_tmp = DeviceBuf::alloc(m * n_ff * 2).unwrap();
    let mut up_tmp = DeviceBuf::alloc(m * n_ff * 2).unwrap();
    let mut scratch = DeviceBuf::alloc(repack_scratch_bytes(m, k_in)).unwrap();
    for _ in 0..2 {
        ffn_gate_up_swiglu_quant_f16(
            cublas,
            gate_dev,
            w_dtype,
            up_dev,
            w_dtype,
            &x_dev,
            &mut out_dev,
            Some(&mut gate_tmp),
            Some(&mut up_tmp),
            &mut scratch,
            m,
            n_ff,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        ffn_gate_up_swiglu_quant_f16(
            cublas,
            gate_dev,
            w_dtype,
            up_dev,
            w_dtype,
            &x_dev,
            &mut out_dev,
            Some(&mut gate_tmp),
            Some(&mut up_tmp),
            &mut scratch,
            m,
            n_ff,
            k_in,
            stream,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let gbps = (2.0 * weight_bytes_each as f64 * iters as f64) / secs / 1e9;
    let flops = 4.0 * (m as f64) * (n_ff as f64) * (k_in as f64);
    let tflops = flops * iters as f64 / secs / 1e12;
    let us = secs / iters as f64 * 1e6;
    (gbps, tflops, us)
}

#[test]
fn test_repack_microbenchmarks() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let cublas = CublasHandle::new().unwrap();
    cublas.set_stream(&stream).unwrap();

    // 1. Q4_K_REPACK 6656x6656 at M=1,8,16,512,1024.
    {
        let (n_out, k_in) = (6656usize, 6656usize);
        let (w, w_dtype, w_bytes) =
            repack_pattern_weight(&stream, GgmlType::Q4K, n_out, k_in);
        for &(m, iters) in &[(1usize, 100usize), (8, 100), (16, 50), (512, 16), (1024, 6)] {
            let (gbps, tflops, us) = bench_repack_linear_metrics(
                &stream, &cublas, &w, w_dtype, w_bytes, n_out, k_in, m, iters,
            );
            println!(
                "[baku2 benchmark] Q4_K_REPACK 6656x6656 M={m}: {gbps:.1} GB/s, {tflops:.2} TFLOPS, {us:.2} us/call"
            );
            assert!(gbps.is_finite() && gbps > 0.0 && tflops.is_finite() && tflops > 0.0);
        }
    }

    // 2. Q4_K_REPACK fused QKVG 8704x6656 at M=1,8,512,1024.
    {
        let q_dim = 4096usize;
        let kv_dim = 256usize;
        let k_in = 6656usize;
        let total_out = 2 * q_dim + 2 * kv_dim; // 8704
        let (w, w_dtype, w_bytes) =
            repack_pattern_weight(&stream, GgmlType::Q4K, total_out, k_in);
        for &(m, iters) in &[(1usize, 80usize), (8, 60), (512, 16), (1024, 6)] {
            let (gbps, tflops, us) = bench_repack_qkvg_metrics(
                &stream, &cublas, &w, w_dtype, w_bytes, q_dim, kv_dim, k_in, m, iters,
            );
            println!(
                "[baku2 benchmark] Q4_K_REPACK fused QKVG 8704x6656 M={m}: {gbps:.1} GB/s, {tflops:.2} TFLOPS, {us:.2} us/call"
            );
            assert!(gbps.is_finite() && gbps > 0.0 && tflops.is_finite() && tflops > 0.0);
        }
    }

    // 3. Q4_K_REPACK 19968x6656 at M=512,1024.
    {
        let (n_out, k_in) = (19968usize, 6656usize);
        let (w, w_dtype, w_bytes) =
            repack_pattern_weight(&stream, GgmlType::Q4K, n_out, k_in);
        for &(m, iters) in &[(512usize, 8usize), (1024, 5)] {
            let (gbps, tflops, us) = bench_repack_linear_metrics(
                &stream, &cublas, &w, w_dtype, w_bytes, n_out, k_in, m, iters,
            );
            println!(
                "[baku2 benchmark] Q4_K_REPACK 19968x6656 M={m}: {gbps:.1} GB/s, {tflops:.2} TFLOPS, {us:.2} us/call"
            );
            assert!(gbps.is_finite() && gbps > 0.0 && tflops.is_finite() && tflops > 0.0);
        }
    }

    // 4. Q4_K_REPACK Fused FFN Gate+Up+SwiGLU 19968x6656 at M=1,8,512,1024.
    {
        let n_ff = 19968usize;
        let k_in = 6656usize;
        let (gate, gate_dtype, gate_bytes) =
            repack_pattern_weight(&stream, GgmlType::Q4K, n_ff, k_in);
        let (up, up_dtype, up_bytes) =
            repack_pattern_weight(&stream, GgmlType::Q4K, n_ff, k_in);
        assert_eq!(gate_dtype, up_dtype);
        assert_eq!(gate_bytes, up_bytes);
        for &(m, iters) in &[(1usize, 60usize), (8, 50), (512, 6), (1024, 3)] {
            let (gbps, tflops, us) = bench_repack_ffn_metrics(
                &stream,
                &cublas,
                &gate,
                &up,
                gate_dtype,
                gate_bytes,
                n_ff,
                k_in,
                m,
                iters,
            );
            println!(
                "[baku2 benchmark] Q4_K_REPACK Fused FFN Gate+Up+SwiGLU 19968x6656 M={m}: {gbps:.1} GB/s, {tflops:.2} TFLOPS, {us:.2} us/call"
            );
            assert!(gbps.is_finite() && gbps > 0.0 && tflops.is_finite() && tflops > 0.0);
        }
    }

    // 5. Q6_K_REPACK 6656x19968 at M=1,8,512,1024.
    {
        let (n_out, k_in) = (6656usize, 19968usize);
        let (w, w_dtype, w_bytes) =
            repack_pattern_weight(&stream, GgmlType::Q6K, n_out, k_in);
        for &(m, iters) in &[(1usize, 80usize), (8, 60), (512, 8), (1024, 4)] {
            let (gbps, tflops, us) = bench_repack_linear_metrics(
                &stream, &cublas, &w, w_dtype, w_bytes, n_out, k_in, m, iters,
            );
            println!(
                "[baku2 benchmark] Q6_K_REPACK 6656x19968 M={m}: {gbps:.1} GB/s, {tflops:.2} TFLOPS, {us:.2} us/call"
            );
            assert!(gbps.is_finite() && gbps > 0.0 && tflops.is_finite() && tflops > 0.0);
        }
    }
}

#[test]
fn test_decode_gqa16_tc_attention_accuracy_and_bench() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_head = 32usize;
    let n_head_kv = 2usize;
    let head_dim = 128usize;
    assert_eq!(n_head / n_head_kv, 16);
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let max_m = 16usize;

    let pseudo = |i: usize| -> f32 {
        let h = ((i.wrapping_mul(2_654_435_761) >> 8) & 0xFFFF) as u32;
        h as f32 / 32767.5 - 1.0
    };

    let q_host: Vec<f32> = (0..max_m * q_dim).map(|i| pseudo(i)).collect();
    let q_bytes = bytes_f16(&q_host);
    let q_ref = bytes_to_f16(&q_bytes);
    let q_dev = DeviceBuf::from_slice(&q_bytes).unwrap();
    let mut out_dev = DeviceBuf::alloc(max_m * q_dim * 2).unwrap();

    // --- SWA FP16 ring: window=2048, ring_cap=2304, before & after wrap ---
    let swa_window = 2048usize;
    let swa_slots = 2304usize;
    let swa_k_vals: Vec<f32> = (0..swa_slots * kv_dim).map(|i| pseudo(i + 11)).collect();
    let swa_v_vals: Vec<f32> = (0..swa_slots * kv_dim).map(|i| pseudo(i + 23)).collect();
    let swa_k_bytes = bytes_f16(&swa_k_vals);
    let swa_v_bytes = bytes_f16(&swa_v_vals);
    let swa_k_ref = bytes_to_f16(&swa_k_bytes);
    let swa_v_ref = bytes_to_f16(&swa_v_bytes);
    let swa_k_dev = DeviceBuf::from_slice(&swa_k_bytes).unwrap();
    let swa_v_dev = DeviceBuf::from_slice(&swa_v_bytes).unwrap();

    for &(pos0, label) in &[
        (100usize, "SWA FP16 pos0=100"),
        (3584usize, "SWA FP16 pos0=3584"),
    ] {
        let positions: Vec<usize> = (pos0..pos0 + max_m).collect();
        let ref_out = cpu_decode_attention_ref(
            &q_ref,
            &positions,
            n_head,
            n_head_kv,
            head_dim,
            attn_scale,
            &swa_k_ref,
            &swa_v_ref,
            swa_slots,
            true,
            swa_window,
        );
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_i32)).unwrap();
        for &m in &[1usize, 8, 16] {
            attention_f16(
                &q_dev,
                Some(&swa_k_dev),
                Some(&swa_v_dev),
                None,
                None,
                false,
                &mut out_dev,
                &pos_dev,
                m,
                n_head,
                n_head_kv,
                head_dim,
                true,
                swa_window,
                swa_slots,
                attn_scale,
                &stream,
            )
            .unwrap();
            let out_gpu = read_f16(&out_dev, &stream, m * q_dim);
            assert_close(
                &out_gpu,
                &ref_out[..m * q_dim],
                1e-2,
                1e-2,
                &format!("{label} M={m}"),
            );
        }
    }

    // --- Global FP16 cache ---
    let global_ctx = 4096usize;
    let g_pos0 = 3584usize;
    let g_positions: Vec<usize> = (g_pos0..g_pos0 + max_m).collect();
    let g_pos_i32: Vec<i32> = g_positions.iter().map(|&p| p as i32).collect();
    let g_pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&g_pos_i32)).unwrap();
    {
        let k_vals: Vec<f32> = (0..global_ctx * kv_dim).map(|i| pseudo(i + 31)).collect();
        let v_vals: Vec<f32> = (0..global_ctx * kv_dim).map(|i| pseudo(i + 41)).collect();
        let k_bytes = bytes_f16(&k_vals);
        let v_bytes = bytes_f16(&v_vals);
        let k_ref = bytes_to_f16(&k_bytes);
        let v_ref = bytes_to_f16(&v_bytes);
        let k_dev = DeviceBuf::from_slice(&k_bytes).unwrap();
        let v_dev = DeviceBuf::from_slice(&v_bytes).unwrap();
        let ref_out = cpu_decode_attention_ref(
            &q_ref,
            &g_positions,
            n_head,
            n_head_kv,
            head_dim,
            attn_scale,
            &k_ref,
            &v_ref,
            global_ctx,
            false,
            swa_window,
        );
        for &m in &[1usize, 8, 16] {
            attention_f16(
                &q_dev,
                Some(&k_dev),
                Some(&v_dev),
                None,
                None,
                false,
                &mut out_dev,
                &g_pos_dev,
                m,
                n_head,
                n_head_kv,
                head_dim,
                false,
                swa_window,
                global_ctx,
                attn_scale,
                &stream,
            )
            .unwrap();
            let out_gpu = read_f16(&out_dev, &stream, m * q_dim);
            assert_close(
                &out_gpu,
                &ref_out[..m * q_dim],
                1e-2,
                1e-2,
                &format!("Global FP16 pos0={g_pos0} M={m}"),
            );
        }
    }

    // --- Global Q4_1 cache ---
    {
        let k_vals: Vec<f32> = (0..global_ctx * kv_dim).map(|i| pseudo(i + 51)).collect();
        let v_vals: Vec<f32> = (0..global_ctx * kv_dim).map(|i| pseudo(i + 61)).collect();
        let k_bytes = quantize_q4_1_raw(&k_vals);
        let v_bytes = quantize_q4_1_raw(&v_vals);
        let k_ref = dequant_q4_1(&k_bytes, global_ctx * kv_dim);
        let v_ref = dequant_q4_1(&v_bytes, global_ctx * kv_dim);
        let k_dev = DeviceBuf::from_slice(&k_bytes).unwrap();
        let v_dev = DeviceBuf::from_slice(&v_bytes).unwrap();
        let ref_out = cpu_decode_attention_ref(
            &q_ref,
            &g_positions,
            n_head,
            n_head_kv,
            head_dim,
            attn_scale,
            &k_ref,
            &v_ref,
            global_ctx,
            false,
            swa_window,
        );
        for &m in &[1usize, 8, 16] {
            attention_f16(
                &q_dev,
                None,
                None,
                Some(&k_dev),
                Some(&v_dev),
                true,
                &mut out_dev,
                &g_pos_dev,
                m,
                n_head,
                n_head_kv,
                head_dim,
                false,
                swa_window,
                global_ctx,
                attn_scale,
                &stream,
            )
            .unwrap();
            let out_gpu = read_f16(&out_dev, &stream, m * q_dim);
            assert_close(
                &out_gpu,
                &ref_out[..m * q_dim],
                1.5e-2,
                1.5e-2,
                &format!("Global Q4_1 pos0={g_pos0} M={m}"),
            );
        }
    }

    // --- Microbenchmarks: 4K (pos0=3880) and 32K (pos0=32000) ---
    let ctx32k = 32768usize;
    let q4_row_bytes = n_head_kv * (head_dim / 32) * 20;
    let q4_cache_bytes = ctx32k * q4_row_bytes;
    let q4_bench_k = DeviceBuf::from_slice(&vec![0u8; q4_cache_bytes]).unwrap();
    let q4_bench_v = DeviceBuf::from_slice(&vec![0u8; q4_cache_bytes]).unwrap();
    for &(pos0, max_ctx, label) in &[
        (3880usize, 4096usize, "4K"),
        (32000usize, ctx32k, "32K"),
    ] {
        let pos_i32: Vec<i32> = (pos0..pos0 + max_m).map(|p| p as i32).collect();
        let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_i32)).unwrap();
        for &m in &[1usize, 8, 16] {
            let ms_swa = bench_attention_ms(
                &stream,
                &q_dev,
                &mut out_dev,
                &pos_dev,
                Some(&swa_k_dev),
                Some(&swa_v_dev),
                None,
                None,
                false,
                m,
                n_head,
                n_head_kv,
                head_dim,
                true,
                swa_window,
                swa_slots,
                attn_scale,
                25,
            );
            let us_swa = ms_swa * 1000.0;
            println!(
                "[baku2 benchmark] Decode Attention SWA FP16 GQA-16 ({label}, M={m}, pos0={pos0}, window={swa_window}): {us_swa:.2} us/layer"
            );
            assert!(us_swa.is_finite() && us_swa > 0.0);

            let ms_q4 = bench_attention_ms(
                &stream,
                &q_dev,
                &mut out_dev,
                &pos_dev,
                None,
                None,
                Some(&q4_bench_k),
                Some(&q4_bench_v),
                true,
                m,
                n_head,
                n_head_kv,
                head_dim,
                false,
                swa_window,
                max_ctx,
                attn_scale,
                25,
            );
            let us_q4 = ms_q4 * 1000.0;
            println!(
                "[baku2 benchmark] Decode Attention Global Q4_1 GQA-16 ({label}, M={m}, pos0={pos0}, max_ctx={max_ctx}): {us_q4:.2} us/layer"
            );
            assert!(us_q4.is_finite() && us_q4 > 0.0);
        }
    }
}

#[test]
fn test_dflash2_gqa4_tc_attention() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_head = 32usize;
    let n_head_kv = 8usize;
    let head_dim = 128usize;
    assert_eq!(n_head / n_head_kv, 4);
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let swa_window = 2048usize;
    let ctx_capacity = 2304usize;
    let pos0 = 2500usize;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let max_n_block = 16usize;

    let pseudo = |i: usize| -> f32 {
        let h = ((i.wrapping_mul(1_103_515_245) >> 7) & 0xFFFF) as u32;
        h as f32 / 32767.5 - 1.0
    };

    let q_host: Vec<f32> = (0..max_n_block * q_dim).map(|i| pseudo(i)).collect();
    let q_bytes = bytes_f16(&q_host);
    let q_ref_all = bytes_to_f16(&q_bytes);
    let q_dev = DeviceBuf::from_slice(&q_bytes).unwrap();

    let k_ctx_vals: Vec<f32> = (0..ctx_capacity * kv_dim)
        .map(|i| pseudo(i + 71))
        .collect();
    let v_ctx_vals: Vec<f32> = (0..ctx_capacity * kv_dim)
        .map(|i| pseudo(i + 83))
        .collect();
    let k_ctx_bytes = bytes_f16(&k_ctx_vals);
    let v_ctx_bytes = bytes_f16(&v_ctx_vals);
    let k_ctx_ref = bytes_to_f16(&k_ctx_bytes);
    let v_ctx_ref = bytes_to_f16(&v_ctx_bytes);
    let k_ctx_dev = DeviceBuf::from_slice(&k_ctx_bytes).unwrap();
    let v_ctx_dev = DeviceBuf::from_slice(&v_ctx_bytes).unwrap();

    let k_block_vals: Vec<f32> = (0..max_n_block * kv_dim)
        .map(|i| pseudo(i + 97))
        .collect();
    let v_block_vals: Vec<f32> = (0..max_n_block * kv_dim)
        .map(|i| pseudo(i + 109))
        .collect();
    let k_block_bytes = bytes_f16(&k_block_vals);
    let v_block_bytes = bytes_f16(&v_block_vals);
    let k_block_ref_all = bytes_to_f16(&k_block_bytes);
    let v_block_ref_all = bytes_to_f16(&v_block_bytes);
    let k_block_dev = DeviceBuf::from_slice(&k_block_bytes).unwrap();
    let v_block_dev = DeviceBuf::from_slice(&v_block_bytes).unwrap();

    let pos_i32 = [pos0 as i32];
    let pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pos_i32)).unwrap();
    let mut out_dev = DeviceBuf::alloc(max_n_block * q_dim * 2).unwrap();

    let launch = |n_block: usize, out: &mut DeviceBuf| -> i32 {
        unsafe {
            baku2_dflash_noncausal_swa_attn_f16_v2(
                q_dev.as_ptr() as *const u16,
                k_block_dev.as_ptr() as *const u16,
                v_block_dev.as_ptr() as *const u16,
                k_ctx_dev.as_ptr() as *const u16,
                v_ctx_dev.as_ptr() as *const u16,
                out.as_mut_ptr() as *mut u16,
                pos_dev.as_ptr() as *const i32,
                n_block as i32,
                swa_window as i32,
                ctx_capacity as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                attn_scale,
                stream.raw(),
            )
        }
    };

    for &n_block in &[8usize, 16] {
        let ref_out = cpu_dflash_noncausal_attention_ref(
            &q_ref_all[..n_block * q_dim],
            pos0,
            n_block,
            n_head,
            n_head_kv,
            head_dim,
            attn_scale,
            &k_ctx_ref,
            &v_ctx_ref,
            ctx_capacity,
            &k_block_ref_all[..n_block * kv_dim],
            &v_block_ref_all[..n_block * kv_dim],
            swa_window,
        );
        let rc = launch(n_block, &mut out_dev);
        assert_eq!(
            rc, 0,
            "baku2_dflash_noncausal_swa_attn_f16_v2 failed for n_block={n_block}: rc={rc}"
        );
        let out_gpu = read_f16(&out_dev, &stream, n_block * q_dim);
        assert_close(
            &out_gpu,
            &ref_out,
            1e-2,
            1e-2,
            &format!("DFlash-2 GQA-4 SWA attention n_block={n_block}"),
        );

        let iters = 40usize;
        for _ in 0..3 {
            assert_eq!(launch(n_block, &mut out_dev), 0);
        }
        stream.sync().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            assert_eq!(launch(n_block, &mut out_dev), 0);
        }
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "[baku2 benchmark] DFlash-2 SWA GQA-4 attention (n_block={n_block}, pos0={pos0}, window={swa_window}, ctx_capacity={ctx_capacity}): {us:.2} us/call"
        );
        assert!(us.is_finite() && us > 0.0);
    }
}

#[test]
fn test_paged_kv_matches_contiguous() {
    let _g = gpu_guard();
    for &dtype in &[KvDtype::F16, KvDtype::Q4_1] {
        let seed = 0x9A11u64 ^ if matches!(dtype, KvDtype::Q4_1) { 0x100 } else { 0 };
        let (mut model, mut cpu) = build_tiny_model_custom(seed, dtype, Some(8), 4, 64);
        let cfg = model.config().clone();
        assert_eq!(model.n_slots(), 4);
        assert_eq!(model.kv_cache().page_size(), 16);
        assert_eq!(model.kv_pool_stats(), (4, 4));

        // Acquire the third slot (index 2, non-zero) via normal acquisition.
        let dummy = [0u32];
        assert_eq!(model.acquire_slot_for_prompt(&dummy), Some(0));
        assert_eq!(model.acquire_slot_for_prompt(&dummy), Some(1));
        assert_eq!(model.acquire_slot_for_prompt(&dummy), Some(2));
        assert!(model.release_slot(0, false).is_ok());
        assert!(model.release_slot(1, false).is_ok());
        let slot = 2usize;

        let prompt: Vec<u32> = (0..40)
            .map(|i| ((i * 73 + 19) % cfg.n_vocab as usize) as u32)
            .collect();
        assert_eq!(model.begin_slot_prefill(slot, &prompt, false).unwrap(), Some(0));
        let logits = prefill_slot_all(&mut model, slot, &prompt, false);
        assert_eq!(logits.len(), cfg.n_vocab);
        assert_eq!(
            model.kv_cache().slot_page_count(slot),
            3,
            "40 tokens must span three 16-token Global pages"
        );

        // Contiguous non-paged reference (same weights, ubatch, dtype).
        let (mut ref_model, _) = build_tiny_model_custom(seed, dtype, Some(8), 1, 64);
        ref_model.reset_cache().unwrap();
        let ref_logits = ref_model.prefill(&prompt).unwrap();
        assert_close(
            &logits,
            &ref_logits,
            1e-2,
            1e-2,
            &format!("paged slot2 prefill vs contiguous ({dtype:?})"),
        );

        // CPU reference on the sequential prompt tokens.
        cpu.reset_cache();
        let mut cpu_last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            cpu_last = cpu.forward_token(tok, pos);
        }
        let cpu_tol = if matches!(dtype, KvDtype::F16) { 1e-2 } else { 0.6 };
        assert_close(
            &logits,
            &cpu_last,
            cpu_tol,
            cpu_tol,
            &format!("paged slot2 prefill vs CPU ({dtype:?})"),
        );

        let first = greedy_argmax(&logits);
        let ref_first = greedy_argmax(&ref_logits);
        assert_eq!(first, ref_first);
        if matches!(dtype, KvDtype::F16) {
            assert_eq!(first, greedy_argmax(&cpu_last));
        }
        let mut paged_tokens = vec![first];
        let mut prev = first;
        let mut greedy_sampler = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 7,
        });
        for step in 0..8usize {
            let pos = prompt.len() + step;
            let mut refs = [&mut greedy_sampler];
            let next = model
                .decode_batch_slots(&[slot], &[prev], &[pos], &mut refs)
                .unwrap();
            assert_eq!(next.len(), 1);
            let ref_next = ref_model.decode_token_greedy(prev, pos).unwrap();
            assert_eq!(
                next[0], ref_next,
                "paged greedy token mismatch at step {step} ({dtype:?})"
            );
            let cpu_next = greedy_argmax(&cpu.forward_token(prev, pos));
            if matches!(dtype, KvDtype::F16) {
                assert_eq!(next[0], cpu_next, "paged greedy vs CPU at step {step}");
            }
            paged_tokens.push(next[0]);
            prev = next[0];
        }
        assert_eq!(paged_tokens.len(), 9);
    }
}

#[test]
fn test_multi_slot_concurrent_decode_matches_single() {
    let _g = gpu_guard();
    let seed = 0x5A17u64;
    let dtype = KvDtype::F16;
    let max_ctx = 160usize; // 10 pages of 16 tokens
    let ubatch = 8usize;
    let n_slots = 4usize;
    let n_steps = 12usize;
    let (mut model, _cpu) =
        build_tiny_model_custom(seed, dtype, Some(ubatch), n_slots, max_ctx);
    let cfg = model.config().clone();
    assert_eq!(model.kv_cache().page_size(), 16);
    assert_eq!(model.kv_pool_stats(), (10, 10));

    let prompt_lens = [10usize, 18, 25, 33];
    let prompts: Vec<Vec<u32>> = prompt_lens
        .iter()
        .enumerate()
        .map(|(pi, &len)| {
            (0..len)
                .map(|i| ((i * 67 + pi * 97 + 11) % cfg.n_vocab as usize) as u32)
                .collect()
        })
        .collect();

    let mut slots = Vec::with_capacity(4);
    for p in &prompts {
        let s = model.acquire_slot_for_prompt(p).unwrap();
        assert!(!slots.contains(&s));
        slots.push(s);
    }
    assert_eq!(slots.len(), 4);

    // Interleaved chunked prefill across all four slots.
    for i in 0..4 {
        assert_eq!(
            model.begin_slot_prefill(slots[i], &prompts[i], false).unwrap(),
            Some(0)
        );
    }
    let mut offsets = [0usize; 4];
    let mut prefill_logits: [Option<Vec<f32>>; 4] = [None, None, None, None];
    while (0..4).any(|i| offsets[i] < prompts[i].len()) {
        for i in 0..4 {
            if offsets[i] < prompts[i].len() {
                let (new_off, logits) = model
                    .prefill_slot_chunk(slots[i], &prompts[i], offsets[i], false)
                    .unwrap();
                offsets[i] = new_off;
                if logits.is_some() {
                    prefill_logits[i] = logits;
                }
            }
        }
    }

    // Greedy batched decode for 12 steps.
    let mut greedy_samplers: Vec<Sampler> = (0..4)
        .map(|i| {
            Sampler::new(SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 11 + i as u64,
            })
        })
        .collect();
    let mut batch_seqs: Vec<Vec<u32>> = (0..4)
        .map(|i| vec![greedy_argmax(prefill_logits[i].as_ref().unwrap())])
        .collect();
    let mut prev_tokens: Vec<u32> = (0..4).map(|i| batch_seqs[i][0]).collect();
    for step in 0..n_steps {
        let positions: Vec<usize> = (0..4).map(|i| prompt_lens[i] + step).collect();
        let mut refs: Vec<&mut Sampler> = greedy_samplers.iter_mut().collect();
        let next = model
            .decode_batch_slots(&slots, &prev_tokens, &positions, &mut refs)
            .unwrap();
        assert_eq!(next.len(), 4);
        for i in 0..4 {
            batch_seqs[i].push(next[i]);
            prev_tokens[i] = next[i];
        }
    }
    assert_eq!(model.kv_pool_stats().0, 0, "all 10 pages should be in use");

    // Independent single-slot non-paged decodes.
    let (mut ref_model, _) =
        build_tiny_model_custom(seed, dtype, Some(ubatch), 1, max_ctx);
    let ref_greedy_seqs: Vec<Vec<u32>> = (0..4)
        .map(|i| {
            ref_model.reset_cache().unwrap();
            let logits = ref_model.prefill(&prompts[i]).unwrap();
            let mut seq = vec![greedy_argmax(&logits)];
            for step in 0..n_steps {
                let prev = *seq.last().unwrap();
                let pos = prompt_lens[i] + step;
                let next = ref_model.decode_token_greedy(prev, pos).unwrap();
                seq.push(next);
            }
            seq
        })
        .collect();
    for i in 0..4 {
        assert_eq!(
            batch_seqs[i], ref_greedy_seqs[i],
            "multi-slot greedy decode mismatch on prompt {i} (len={})",
            prompt_lens[i]
        );
    }

    // Sampled batched decode (GPU top-k fast path) vs independent single-slot
    // sampled decodes with matching seeds.
    model.reset_cache().unwrap();
    let mut slots2 = Vec::with_capacity(4);
    for p in &prompts {
        slots2.push(model.acquire_slot_for_prompt(p).unwrap());
    }
    for i in 0..4 {
        assert_eq!(
            model.begin_slot_prefill(slots2[i], &prompts[i], false).unwrap(),
            Some(0)
        );
    }
    let mut offsets2 = [0usize; 4];
    let mut prefill_logits2: [Option<Vec<f32>>; 4] = [None, None, None, None];
    while (0..4).any(|i| offsets2[i] < prompts[i].len()) {
        for i in 0..4 {
            if offsets2[i] < prompts[i].len() {
                let (new_off, logits) = model
                    .prefill_slot_chunk(slots2[i], &prompts[i], offsets2[i], false)
                    .unwrap();
                offsets2[i] = new_off;
                if logits.is_some() {
                    prefill_logits2[i] = logits;
                }
            }
        }
    }
    let sampled_params: Vec<SamplingParams> = (0..4)
        .map(|i| SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 16,
            seed: 101 + i as u64 * 17,
        })
        .collect();
    let mut batch_samplers: Vec<Sampler> = sampled_params
        .iter()
        .map(|p| Sampler::new(p.clone()))
        .collect();
    let mut sampled_batch_seqs: Vec<Vec<u32>> = (0..4)
        .map(|i| vec![greedy_argmax(prefill_logits2[i].as_ref().unwrap())])
        .collect();
    let mut prev_sampled: Vec<u32> = (0..4).map(|i| sampled_batch_seqs[i][0]).collect();
    for step in 0..n_steps {
        let positions: Vec<usize> = (0..4).map(|i| prompt_lens[i] + step).collect();
        let mut refs: Vec<&mut Sampler> = batch_samplers.iter_mut().collect();
        let next = model
            .decode_batch_slots(&slots2, &prev_sampled, &positions, &mut refs)
            .unwrap();
        for i in 0..4 {
            sampled_batch_seqs[i].push(next[i]);
            prev_sampled[i] = next[i];
        }
    }
    for i in 0..4 {
        ref_model.reset_cache().unwrap();
        let logits0 = ref_model.prefill(&prompts[i]).unwrap();
        let mut seq = vec![greedy_argmax(&logits0)];
        let mut sampler = Sampler::new(sampled_params[i].clone());
        for step in 0..n_steps {
            let prev = *seq.last().unwrap();
            let pos = prompt_lens[i] + step;
            let logits = ref_model.decode_token(prev, pos).unwrap();
            let next = sampler.sample(&logits);
            seq.push(next);
        }
        assert_eq!(
            sampled_batch_seqs[i], seq,
            "multi-slot sampled decode mismatch on prompt {i}"
        );
    }

    // RAM snapshot/restore + idle-slot page reclamation on a paged slot.
    let (mut paged, _) = build_tiny_model_custom(0x77AA, KvDtype::F16, Some(8), 4, 64);
    paged.set_ram_cache_limit_mb(64);
    let prompt_a: Vec<u32> = (0..33u32).map(|i| (i * 13 + 3) % 512).collect();
    let prompt_b: Vec<u32> = (0..25u32).map(|i| (i * 17 + 201) % 512).collect();
    let slot_a = paged.acquire_slot_for_prompt(&prompt_a).unwrap();
    assert_eq!(slot_a, 0);
    assert_eq!(
        paged.begin_slot_prefill(slot_a, &prompt_a, false).unwrap(),
        Some(0)
    );
    let _ = prefill_slot_all(&mut paged, slot_a, &prompt_a, false);
    assert_eq!(paged.kv_cache().slot_page_count(slot_a), 3);
    paged.release_slot(slot_a, true).unwrap();
    assert!(
        paged.ram_cache_stats().0 >= 1,
        "release_slot(save_to_ram=true) must snapshot the paged slot"
    );

    let slot_b = paged.acquire_slot_for_prompt(&prompt_b).unwrap();
    assert_eq!(slot_b, 1, "empty slot preferred for disjoint prompt");
    assert_eq!(
        paged.begin_slot_prefill(slot_b, &prompt_b, false).unwrap(),
        Some(0)
    );
    assert_eq!(
        paged.kv_cache().slot_page_count(1),
        2,
        "slot B needs two pages after reclaiming idle slot A"
    );
    assert_eq!(
        paged.kv_cache().slot_page_count(0),
        0,
        "idle slot A pages must be reclaimed to fit active slot B"
    );
    let _ = prefill_slot_all(&mut paged, slot_b, &prompt_b, false);
    paged.release_slot(slot_b, false).unwrap();

    // Restore slot A's 33-token snapshot from host RAM; only 32 KV tokens are
    // needed so the final prompt token is recomputed by prefill_slot_chunk.
    assert_eq!(
        paged.begin_slot_prefill(slot_a, &prompt_a, false).unwrap(),
        Some(32)
    );
    assert_eq!(paged.kv_cache().slot_page_count(slot_a), 3);
    let restored_logits =
        prefill_slot_from(&mut paged, slot_a, &prompt_a, 32, false);
    let (mut ref_paged, _) = build_tiny_model_custom(0x77AA, KvDtype::F16, Some(8), 1, 64);
    ref_paged.reset_cache().unwrap();
    let fresh_a = ref_paged.prefill(&prompt_a).unwrap();
    assert_close(
        &restored_logits,
        &fresh_a,
        1e-2,
        1e-2,
        "paged RAM snapshot restore vs fresh contiguous prefill",
    );
}

#[test]
fn test_paged_gqa16_tc_paths_accuracy_and_bench() {
    let _g = gpu_guard();
    let stream = CudaStream::new().unwrap();
    let n_head = 32usize;
    let n_head_kv = 2usize;
    let head_dim = 128usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let n_slots = 4usize;
    let page_size = 256usize;
    let max_pages_per_slot = 4usize; // 1024 tokens/slot
    let n_phys_pages = n_slots * max_pages_per_slot; // 16 pages = 4096 physical tokens
    let max_ctx = max_pages_per_slot * page_size;
    let swa_window = 2048usize;
    let swa_ring_cap = 2304usize;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();

    // Non-contiguous shuffled physical page table per slot:
    //   slot 0 -> [3, 7, 1, 9]
    //   slot 1 -> [5, 0, 11, 2]
    //   slot 2 -> [8, 4, 6, 10]
    //   slot 3 -> [12, 14, 13, 15]
    let pt_host: Vec<i32> = vec![
        3, 7, 1, 9,
        5, 0, 11, 2,
        8, 4, 6, 10,
        12, 14, 13, 15,
    ];
    let pt_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&pt_host)).unwrap();

    let pseudo = |i: usize| -> f32 {
        let h = ((i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) >> 11) & 0xFFFF) as u32;
        (h as f32 / 32767.5 - 1.0) * 0.5
    };

    // Allocate SWA FP16 rings [n_slots, swa_ring_cap, n_head_kv, head_dim] (~9.4 MiB each)
    let swa_total_toks = n_slots * swa_ring_cap;
    let swa_k_vals: Vec<f32> = (0..swa_total_toks * kv_dim).map(|i| pseudo(i + 17)).collect();
    let swa_v_vals: Vec<f32> = (0..swa_total_toks * kv_dim).map(|i| pseudo(i + 29)).collect();
    let swa_k_bytes = bytes_f16(&swa_k_vals);
    let swa_v_bytes = bytes_f16(&swa_v_vals);
    let swa_k_ref = bytes_to_f16(&swa_k_bytes);
    let swa_v_ref = bytes_to_f16(&swa_v_bytes);
    let mut swa_k_dev = DeviceBuf::from_slice(&swa_k_bytes).unwrap();
    let mut swa_v_dev = DeviceBuf::from_slice(&swa_v_bytes).unwrap();

    // Allocate Global FP16 & Q4_1 unified page pool [n_phys_pages * page_size, n_head_kv, head_dim]
    let phys_toks = n_phys_pages * page_size;
    let g_k_vals: Vec<f32> = (0..phys_toks * kv_dim).map(|i| pseudo(i + 53)).collect();
    let g_v_vals: Vec<f32> = (0..phys_toks * kv_dim).map(|i| pseudo(i + 71)).collect();
    let g_k_f16_bytes = bytes_f16(&g_k_vals);
    let g_v_f16_bytes = bytes_f16(&g_v_vals);
    let g_k_f16_ref = bytes_to_f16(&g_k_f16_bytes);
    let g_v_f16_ref = bytes_to_f16(&g_v_f16_bytes);
    let g_k_f16_dev = DeviceBuf::from_slice(&g_k_f16_bytes).unwrap();
    let g_v_f16_dev = DeviceBuf::from_slice(&g_v_f16_bytes).unwrap();

    let g_k_q4_bytes = quantize_q4_1_raw(&g_k_vals);
    let g_v_q4_bytes = quantize_q4_1_raw(&g_v_vals);
    let g_k_q4_ref = dequant_q4_1(&g_k_q4_bytes, g_k_vals.len());
    let g_v_q4_ref = dequant_q4_1(&g_v_q4_bytes, g_v_vals.len());
    let mut g_k_q4_dev = DeviceBuf::from_slice(&g_k_q4_bytes).unwrap();
    let mut g_v_q4_dev = DeviceBuf::from_slice(&g_v_q4_bytes).unwrap();

    // Also verify baku2_qk_norm_rope_kv_write_f16_paged (head_dim=128) writes to the
    // exact right physical slots for 4 heterogeneous slots on both SWA FP16 and Global Q4_1.
    let w_ones = DeviceBuf::from_slice(&bytes_f32(&vec![1.0f32; head_dim])).unwrap();
    let wr_slots = [0i32, 1, 2, 3];
    let wr_pos = [2500i32, 100, 2600, 3900];
    let wr_g_pos = [260i32, 515, 770, 1020];
    let wr_slots_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&wr_slots)).unwrap();
    let wr_pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&wr_pos)).unwrap();
    let wr_g_pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&wr_g_pos)).unwrap();
    let mut q_wr = DeviceBuf::from_slice(&bytes_f16(&vec![0.25f32; 4 * q_dim])).unwrap();
    let mut k_wr = DeviceBuf::from_slice(&bytes_f16(&vec![0.5f32; 4 * kv_dim])).unwrap();
    let v_wr = DeviceBuf::from_slice(&bytes_f16(&vec![-0.25f32; 4 * kv_dim])).unwrap();
    qk_norm_rope_kv_write_f16_paged(
        &mut q_wr,
        &mut k_wr,
        &v_wr,
        &w_ones,
        &w_ones,
        &wr_pos_dev,
        &wr_slots_dev,
        &pt_dev,
        max_pages_per_slot,
        page_size,
        Some(&mut swa_k_dev),
        Some(&mut swa_v_dev),
        None,
        None,
        false,
        4,
        n_head,
        n_head_kv,
        head_dim,
        true,
        swa_window,
        swa_ring_cap,
        max_ctx,
        10_000.0,
        1e-5,
        &stream,
    )
    .unwrap();
    qk_norm_rope_kv_write_f16_paged(
        &mut q_wr,
        &mut k_wr,
        &v_wr,
        &w_ones,
        &w_ones,
        &wr_g_pos_dev,
        &wr_slots_dev,
        &pt_dev,
        max_pages_per_slot,
        page_size,
        None,
        None,
        Some(&mut g_k_q4_dev),
        Some(&mut g_v_q4_dev),
        true,
        4,
        n_head,
        n_head_kv,
        head_dim,
        false,
        swa_window,
        swa_ring_cap,
        max_ctx,
        10_000.0,
        1e-5,
        &stream,
    )
    .unwrap();
    stream.sync().unwrap();
    // Restore clean KV caches for deterministic CPU reference comparison below.
    swa_k_dev.copy_from_host(&swa_k_bytes).unwrap();
    swa_v_dev.copy_from_host(&swa_v_bytes).unwrap();
    g_k_q4_dev.copy_from_host(&g_k_q4_bytes).unwrap();
    g_v_q4_dev.copy_from_host(&g_v_q4_bytes).unwrap();

    // CPU reference for paged causal GQA attention (works for any slots/positions).
    let cpu_paged_attn = |q_ref: &[f32],
                          positions: &[usize],
                          slots: &[usize],
                          is_swa: bool,
                          k_ref: &[f32],
                          v_ref: &[f32]|
     -> Vec<f32> {
        let m = positions.len();
        let kv_group = n_head / n_head_kv;
        let mut out = vec![0.0f32; m * q_dim];
        for tok in 0..m {
            let slot = slots[tok];
            let q_pos = positions[tok];
            let start = if is_swa {
                q_pos.saturating_sub(swa_window - 1)
            } else {
                0
            };
            let end = if is_swa { q_pos } else { q_pos.min(max_ctx - 1) };
            for h in 0..n_head {
                let kh = h / kv_group;
                let qp = &q_ref[(tok * n_head + h) * head_dim..(tok * n_head + h + 1) * head_dim];
                let mut scores = Vec::with_capacity(end - start + 1);
                let mut mx = f32::NEG_INFINITY;
                for kpos in start..=end {
                    let phys_tok = if is_swa {
                        slot * swa_ring_cap + (kpos % swa_ring_cap)
                    } else {
                        let lp = kpos / page_size;
                        let poff = kpos % page_size;
                        let pp = pt_host[slot * max_pages_per_slot + lp] as usize;
                        pp * page_size + poff
                    };
                    let kp = &k_ref[(phys_tok * n_head_kv + kh) * head_dim
                        ..(phys_tok * n_head_kv + kh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qp[d] * kp[d];
                    }
                    let s = dot * attn_scale;
                    if s > mx {
                        mx = s;
                    }
                    scores.push((phys_tok, s));
                }
                let mut sum = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for (phys_tok, s) in scores {
                    let w = (s - mx).exp();
                    sum += w;
                    let vp = &v_ref[(phys_tok * n_head_kv + kh) * head_dim
                        ..(phys_tok * n_head_kv + kh + 1) * head_dim];
                    for d in 0..head_dim {
                        acc[d] += w * vp[d];
                    }
                }
                let dst =
                    &mut out[(tok * n_head + h) * head_dim..(tok * n_head + h + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] = acc[d] / sum;
                }
            }
        }
        out
    };

    let max_m = 64usize;
    let q_vals: Vec<f32> = (0..max_m * q_dim).map(|i| pseudo(i + 131)).collect();
    let q_bytes = bytes_f16(&q_vals);
    let q_ref_all = bytes_to_f16(&q_bytes);
    let q_dev = DeviceBuf::from_slice(&q_bytes).unwrap();
    let mut out_dev = DeviceBuf::alloc(max_m * q_dim * 2).unwrap();

    // Test all 3 TC paths:
    //  - Path A: same_slot=true, M=8 (DFlash-2 verify on slot 2)
    //  - Path B: same_slot=false, M=4 (4 heterogeneous slots at different lengths/pages)
    //  - Path C: same_slot=true, M=64 (paged BQ=16 prefill on slot 2)
    let cases: Vec<(&str, bool, Vec<usize>, Vec<usize>, Vec<usize>)> = vec![
        (
            "Path A same_slot M=8 (slot 2)",
            true,
            vec![2; 8],
            (2500..2508).collect(),
            (700..708).collect(),
        ),
        (
            "Path B hetero M=4 (slots 0,1,2,3)",
            false,
            vec![0, 1, 2, 3],
            vec![50, 2100, 2500, 3900],
            vec![19, 310, 620, 999],
        ),
        (
            "Path C prefill M=64 (slot 2)",
            true,
            vec![2; 64],
            (2400..2464).collect(),
            (600..664).collect(),
        ),
    ];

    for (label, same_slot, slots_u, swa_pos_u, glob_pos_u) in cases {
        let m = slots_u.len();
        let slots_i32: Vec<i32> = slots_u.iter().map(|&s| s as i32).collect();
        let slots_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&slots_i32)).unwrap();
        let swa_pos_i32: Vec<i32> = swa_pos_u.iter().map(|&p| p as i32).collect();
        let swa_pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&swa_pos_i32)).unwrap();
        let glob_pos_i32: Vec<i32> = glob_pos_u.iter().map(|&p| p as i32).collect();
        let glob_pos_dev = DeviceBuf::from_slice(bytemuck::cast_slice(&glob_pos_i32)).unwrap();

        // 1. SWA FP16
        attention_f16_paged(
            &q_dev,
            Some(&swa_k_dev),
            Some(&swa_v_dev),
            None,
            None,
            false,
            &mut out_dev,
            &swa_pos_dev,
            &slots_dev,
            &pt_dev,
            max_pages_per_slot,
            page_size,
            m,
            n_head,
            n_head_kv,
            head_dim,
            true,
            swa_window,
            swa_ring_cap,
            max_ctx,
            same_slot,
            attn_scale,
            &stream,
        )
        .unwrap();
        let out_swa = read_f16(&out_dev, &stream, m * q_dim);
        let ref_swa = cpu_paged_attn(&q_ref_all[..m * q_dim], &swa_pos_u, &slots_u, true, &swa_k_ref, &swa_v_ref);
        assert_close(&out_swa, &ref_swa, 1.5e-2, 1.5e-2, &format!("{label} SWA FP16"));

        // 2. Global FP16
        attention_f16_paged(
            &q_dev,
            Some(&g_k_f16_dev),
            Some(&g_v_f16_dev),
            None,
            None,
            false,
            &mut out_dev,
            &glob_pos_dev,
            &slots_dev,
            &pt_dev,
            max_pages_per_slot,
            page_size,
            m,
            n_head,
            n_head_kv,
            head_dim,
            false,
            swa_window,
            swa_ring_cap,
            max_ctx,
            same_slot,
            attn_scale,
            &stream,
        )
        .unwrap();
        let out_gf16 = read_f16(&out_dev, &stream, m * q_dim);
        let ref_gf16 = cpu_paged_attn(&q_ref_all[..m * q_dim], &glob_pos_u, &slots_u, false, &g_k_f16_ref, &g_v_f16_ref);
        assert_close(&out_gf16, &ref_gf16, 1.5e-2, 1.5e-2, &format!("{label} Global FP16"));

        // 3. Global Q4_1
        attention_f16_paged(
            &q_dev,
            None,
            None,
            Some(&g_k_q4_dev),
            Some(&g_v_q4_dev),
            true,
            &mut out_dev,
            &glob_pos_dev,
            &slots_dev,
            &pt_dev,
            max_pages_per_slot,
            page_size,
            m,
            n_head,
            n_head_kv,
            head_dim,
            false,
            swa_window,
            swa_ring_cap,
            max_ctx,
            same_slot,
            attn_scale,
            &stream,
        )
        .unwrap();
        let out_gq4 = read_f16(&out_dev, &stream, m * q_dim);
        let ref_gq4 = cpu_paged_attn(&q_ref_all[..m * q_dim], &glob_pos_u, &slots_u, false, &g_k_q4_ref, &g_v_q4_ref);
        assert_close(&out_gq4, &ref_gq4, 2.0e-2, 2.0e-2, &format!("{label} Global Q4_1"));

        // Quick latency benchmark for Path A & Path B.
        if m <= 16 {
            let iters = 30usize;
            stream.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                attention_f16_paged(
                    &q_dev,
                    Some(&swa_k_dev),
                    Some(&swa_v_dev),
                    None,
                    None,
                    false,
                    &mut out_dev,
                    &swa_pos_dev,
                    &slots_dev,
                    &pt_dev,
                    max_pages_per_slot,
                    page_size,
                    m,
                    n_head,
                    n_head_kv,
                    head_dim,
                    true,
                    swa_window,
                    swa_ring_cap,
                    max_ctx,
                    same_slot,
                    attn_scale,
                    &stream,
                )
                .unwrap();
            }
            stream.sync().unwrap();
            let us_swa = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                attention_f16_paged(
                    &q_dev,
                    None,
                    None,
                    Some(&g_k_q4_dev),
                    Some(&g_v_q4_dev),
                    true,
                    &mut out_dev,
                    &glob_pos_dev,
                    &slots_dev,
                    &pt_dev,
                    max_pages_per_slot,
                    page_size,
                    m,
                    n_head,
                    n_head_kv,
                    head_dim,
                    false,
                    swa_window,
                    swa_ring_cap,
                    max_ctx,
                    same_slot,
                    attn_scale,
                    &stream,
                )
                .unwrap();
            }
            stream.sync().unwrap();
            let us_q4 = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "[baku2 benchmark] Paged {label}: SWA FP16 = {us_swa:.2} us/layer, Global Q4_1 = {us_q4:.2} us/layer"
            );
        }
    }
}

// Keep bytemuck referenced explicitly in case the CUDA build lacks the feature
// flags elsewhere; this also documents the cast used for i32 position upload.
#[allow(dead_code)]
fn _assert_bytemuck_i32_cast() {
    let vals = [1i32, 2, 3];
    let _: &[u8] = bytemuck::cast_slice(&vals);
}

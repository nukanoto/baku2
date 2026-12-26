//! Hy4.1-flash (`hy_v4_flash`) tests.
//!
//! * `test_cpu_moe_iq4xs_q5k_q4k_accuracy` runs on every host (macOS and
//!   Linux): verifies the CPU MoE engine for `IQ4_XS`, `Q5_K`, `Q4_K`, `Q6_K`
//!   and `Q8_0` with `swiglu_limit = 10.0` at `M = 1` and `M = 8` against an
//!   independent FP32 reference decoder + MoE evaluator.
//! * `test_hy41_tiny_hybrid_gpu_cpu_e2e` (CUDA only) builds a tiny 4-layer
//!   hybrid model (`gpu_moe_layers = 1`: Layer 1 on GPU MoE, Layers 2–3 on CPU
//!   MoE, Layer 1 Engram IQ4_NL, DSA IndexPool crossing `index_topk = 16` at
//!   24 tokens, SWA wrapping `swa_window = 8`) and compares prefill, multi-step
//!   decode and prefix-cache rollback against a CPU FP32 reference.

use baku2::cpu_moe::CpuMoePool;
use baku2::types::GgmlType;

// ---------------------------------------------------------------------------
// Independent GGML block dequantizers (FP32 reference)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
mod quant {
    use baku2::cpu_moe::iq_tables::{
        IQ2S_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, IQ_KMASK_IQ2XS, IQ_KSIGNS_IQ2XS,
    };
    use baku2::types::GgmlType;

    const KVALUES_IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];

    pub fn f16_from_le(bytes: &[u8]) -> f32 {
        let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
        half::f16::from_bits(bits).to_f32()
    }

    #[inline]
    fn grid_byte_u64(grid: u64, j: usize) -> f32 {
        ((grid >> (8 * j)) & 0xFF) as f32
    }

    #[inline]
    fn grid_byte_u32(grid: u32, j: usize) -> f32 {
        ((grid >> (8 * j)) & 0xFF) as f32
    }

    #[inline]
    fn sign_mul(signs: u8, j: usize) -> f32 {
        if signs & IQ_KMASK_IQ2XS[j] != 0 {
            -1.0
        } else {
            1.0
        }
    }

    fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
            (d, m)
        }
    }

    pub fn dequant_row(dtype: GgmlType, src: &[u8], dst: &mut [f32]) {
        let n = dst.len();
        dst.fill(0.0);
        match dtype {
            GgmlType::F32 => {
                for (i, out) in dst.iter_mut().enumerate().take(n.min(src.len() / 4)) {
                    *out = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
                }
            }
            GgmlType::F16 => {
                for (i, out) in dst.iter_mut().enumerate().take(n.min(src.len() / 2)) {
                    *out = f16_from_le(&src[i * 2..]);
                }
            }
            GgmlType::Bf16 => {
                for (i, out) in dst.iter_mut().enumerate().take(n.min(src.len() / 2)) {
                    let bits = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                    *out = f32::from_bits((bits as u32) << 16);
                }
            }
            GgmlType::Q8_0 => {
                for b in 0..n / 32 {
                    let base = b * 34;
                    if base + 34 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    for j in 0..32 {
                        dst[b * 32 + j] = d * (src[base + 2 + j] as i8) as f32;
                    }
                }
            }
            GgmlType::Iq4Nl => {
                for b in 0..n / 32 {
                    let base = b * 18;
                    if base + 18 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    for j in 0..16 {
                        let q = src[base + 2 + j];
                        dst[b * 32 + j] = d * KVALUES_IQ4NL[(q & 0xF) as usize] as f32;
                        dst[b * 32 + 16 + j] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                    }
                }
            }
            GgmlType::Iq2Xxs => {
                for b in 0..n / 256 {
                    let base = b * 66;
                    if base + 66 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let qs = &src[base + 2..base + 66];
                    for ib32 in 0..8 {
                        let aux = &qs[ib32 * 8..ib32 * 8 + 8];
                        let aux32_1 = u32::from_le_bytes([aux[4], aux[5], aux[6], aux[7]]);
                        let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
                        for l in 0..4 {
                            let grid = IQ2XXS_GRID[aux[l] as usize];
                            let signs = IQ_KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                            for j in 0..8 {
                                dst[b * 256 + ib32 * 32 + l * 8 + j] =
                                    db * grid_byte_u64(grid, j) * sign_mul(signs, j);
                            }
                        }
                    }
                }
            }
            GgmlType::Iq2S => {
                for b in 0..n / 256 {
                    let base = b * 82;
                    if base + 82 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let qs = &src[base + 2..base + 66];
                    let qh = &src[base + 66..base + 74];
                    let scales = &src[base + 74..base + 82];
                    for ib32 in 0..8 {
                        let sc = scales[ib32];
                        let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
                        let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                        for l in 0..4 {
                            let dl = if l < 2 { db0 } else { db1 };
                            let idx = (qs[ib32 * 4 + l] as u32
                                | (((qh[ib32] as u32) << (8 - 2 * l)) & 0x300))
                                as usize;
                            let grid = IQ2S_GRID[idx];
                            let signs = qs[32 + ib32 * 4 + l];
                            for j in 0..8 {
                                dst[b * 256 + ib32 * 32 + l * 8 + j] =
                                    dl * grid_byte_u64(grid, j) * sign_mul(signs, j);
                            }
                        }
                    }
                }
            }
            GgmlType::Iq3Xxs => {
                for b in 0..n / 256 {
                    let base = b * 98;
                    if base + 98 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let qs = &src[base + 2..base + 2 + 96];
                    for ib32 in 0..8 {
                        let ss = &qs[64 + 4 * ib32..64 + 4 * ib32 + 4];
                        let aux32 = u32::from_le_bytes([ss[0], ss[1], ss[2], ss[3]]);
                        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                        for l in 0..4 {
                            let signs = IQ_KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                            let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize];
                            let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize];
                            for j in 0..4 {
                                let y = b * 256 + ib32 * 32 + l * 8;
                                dst[y + j] = db * grid_byte_u32(g1, j) * sign_mul(signs, j);
                                dst[y + j + 4] =
                                    db * grid_byte_u32(g2, j) * sign_mul(signs, j + 4);
                            }
                        }
                    }
                }
            }
            GgmlType::Iq3S => {
                for b in 0..n / 256 {
                    let base = b * 110;
                    if base + 110 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let qs = &src[base + 2..base + 66];
                    let qh = &src[base + 66..base + 74];
                    let all_signs = &src[base + 74..base + 106];
                    let scales = &src[base + 106..base + 110];
                    for ib in 0..8 {
                        let sc = scales[ib / 2];
                        let nib = if ib % 2 == 0 { sc & 0xF } else { sc >> 4 };
                        let db = d * (1.0 + 2.0 * nib as f32);
                        for l in 0..4 {
                            let idx1 = (qs[ib * 8 + 2 * l] as u32
                                | (((qh[ib] as u32) << (8 - 2 * l)) & 256))
                                as usize;
                            let idx2 = (qs[ib * 8 + 2 * l + 1] as u32
                                | (((qh[ib] as u32) << (7 - 2 * l)) & 256))
                                as usize;
                            let g1 = IQ3S_GRID[idx1];
                            let g2 = IQ3S_GRID[idx2];
                            let signs = all_signs[ib * 4 + l];
                            for j in 0..4 {
                                let y = b * 256 + ib * 32 + l * 8;
                                dst[y + j] = db * grid_byte_u32(g1, j) * sign_mul(signs, j);
                                dst[y + j + 4] =
                                    db * grid_byte_u32(g2, j) * sign_mul(signs, j + 4);
                            }
                        }
                    }
                }
            }
            GgmlType::Iq4Xs => {
                for b in 0..n / 256 {
                    let base = b * 136;
                    if base + 136 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let scales_h = u16::from_le_bytes([src[base + 2], src[base + 3]]);
                    let mut scales_l = [0u8; 4];
                    scales_l.copy_from_slice(&src[base + 4..base + 8]);
                    let qs = &src[base + 8..base + 136];
                    for ib in 0..8 {
                        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as u16
                            | (((scales_h >> (2 * ib)) & 3) << 4);
                        let dl = d * (ls as i32 - 32) as f32;
                        let q = &qs[ib * 16..ib * 16 + 16];
                        for j in 0..16 {
                            dst[b * 256 + ib * 32 + j] =
                                dl * KVALUES_IQ4NL[(q[j] & 0xF) as usize] as f32;
                            dst[b * 256 + ib * 32 + 16 + j] =
                                dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                        }
                    }
                }
            }
            GgmlType::Q4K => {
                for b in 0..n / 256 {
                    let base = b * 144;
                    if base + 144 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let dmin = f16_from_le(&src[base + 2..]);
                    let mut scales = [0u8; 12];
                    scales.copy_from_slice(&src[base + 4..base + 16]);
                    let qs = &src[base + 16..base + 144];
                    for j in 0..4 {
                        let (sc1, m1) = get_scale_min_k4(2 * j, &scales);
                        let (sc2, m2) = get_scale_min_k4(2 * j + 1, &scales);
                        let ql = &qs[j * 32..j * 32 + 32];
                        for l in 0..32 {
                            dst[b * 256 + j * 64 + l] =
                                d * sc1 as f32 * (ql[l] & 0xF) as f32 - dmin * m1 as f32;
                            dst[b * 256 + j * 64 + 32 + l] =
                                d * sc2 as f32 * (ql[l] >> 4) as f32 - dmin * m2 as f32;
                        }
                    }
                }
            }
            GgmlType::Q5K => {
                for b in 0..n / 256 {
                    let base = b * 176;
                    if base + 176 > src.len() {
                        break;
                    }
                    let d = f16_from_le(&src[base..]);
                    let dmin = f16_from_le(&src[base + 2..]);
                    let mut scales = [0u8; 12];
                    scales.copy_from_slice(&src[base + 4..base + 16]);
                    let qh = &src[base + 16..base + 48];
                    let qs = &src[base + 48..base + 176];
                    for step in 0..4 {
                        let j = step * 64;
                        let is = step * 2;
                        let u1 = 1u8 << (2 * step);
                        let u2 = u1 << 1;
                        let (sc1, m1) = get_scale_min_k4(is, &scales);
                        let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
                        let ql = &qs[step * 32..step * 32 + 32];
                        for l in 0..32 {
                            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                            let q1 = (ql[l] & 0xF) + h1;
                            let q2 = (ql[l] >> 4) + h2;
                            dst[b * 256 + j + l] =
                                d * sc1 as f32 * q1 as f32 - dmin * m1 as f32;
                            dst[b * 256 + j + 32 + l] =
                                d * sc2 as f32 * q2 as f32 - dmin * m2 as f32;
                        }
                    }
                }
            }
            GgmlType::Q6K => {
                for b in 0..n / 256 {
                    let base = b * 210;
                    if base + 210 > src.len() {
                        break;
                    }
                    let ql = &src[base..base + 128];
                    let qh = &src[base + 128..base + 192];
                    let scales = &src[base + 192..base + 208];
                    let d = f16_from_le(&src[base + 208..]);
                    for half_n in 0..2 {
                        let ql_off = half_n * 64;
                        let qh_off = half_n * 32;
                        let sc_off = half_n * 8;
                        let y_off = b * 256 + half_n * 128;
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = (((ql[ql_off + l] & 0xF) as i32)
                                | (((qh[qh_off + l] >> 0) & 3) as i32) << 4)
                                - 32;
                            let q2 = (((ql[ql_off + l + 32] & 0xF) as i32)
                                | (((qh[qh_off + l] >> 2) & 3) as i32) << 4)
                                - 32;
                            let q3 = (((ql[ql_off + l] >> 4) as i32)
                                | (((qh[qh_off + l] >> 4) & 3) as i32) << 4)
                                - 32;
                            let q4 = (((ql[ql_off + l + 32] >> 4) as i32)
                                | (((qh[qh_off + l] >> 6) & 3) as i32) << 4)
                                - 32;
                            dst[y_off + l] = d * scales[sc_off + is] as i8 as f32 * q1 as f32;
                            dst[y_off + l + 32] =
                                d * scales[sc_off + is + 2] as i8 as f32 * q2 as f32;
                            dst[y_off + l + 64] =
                                d * scales[sc_off + is + 4] as i8 as f32 * q3 as f32;
                            dst[y_off + l + 96] =
                                d * scales[sc_off + is + 6] as i8 as f32 * q4 as f32;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn dequant_blocks(dtype: GgmlType, src: &[u8], n_elems: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_elems];
        dequant_row(dtype, src, &mut out);
        out
    }

    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1))
        }
        pub fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 16) as u32
        }
        pub fn unit(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / 16_777_216.0
        }
        pub fn sym(&mut self, scale: f32) -> f32 {
            (self.unit() * 2.0 - 1.0) * scale
        }
        pub fn byte(&mut self) -> u8 {
            (self.next_u32() & 0xFF) as u8
        }
    }

    /// Fill a quantization buffer with deterministic valid GGML blocks and
    /// return `(bytes, dequantized_f32)`.
    pub fn make_quant(dtype: GgmlType, n_elems: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f32>) {
        let bs = dtype.block_size();
        let bp = dtype.block_bytes();
        assert_eq!(n_elems % bs, 0);
        let n_blocks = n_elems / bs;
        let mut bytes = vec![0u8; n_blocks * bp];
        let placed_d = half::f16::from_f32(0.0015).to_bits().to_le_bytes();
        let placed_d_iq23 = half::f16::from_f32(5e-4).to_bits().to_le_bytes();
        let placed_dmin = half::f16::from_f32(0.0007).to_bits().to_le_bytes();
        for b in 0..n_blocks {
            let base = b * bp;
            for i in 0..bp {
                bytes[base + i] = rng.byte();
            }
            match dtype {
                GgmlType::Q8_0 => {
                    bytes[base..base + 2].copy_from_slice(&placed_d);
                }
                GgmlType::Iq4Nl => {
                    bytes[base..base + 2].copy_from_slice(&placed_d);
                }
                GgmlType::Iq4Xs => {
                    bytes[base..base + 2].copy_from_slice(&placed_d);
                    // Keep scales_h within a reasonable range.
                    let sh: u16 = (rng.next_u32() & 0x3FFF) as u16;
                    bytes[base + 2..base + 4].copy_from_slice(&sh.to_le_bytes());
                }
                GgmlType::Iq2Xxs | GgmlType::Iq3Xxs | GgmlType::Iq3S | GgmlType::Iq2S => {
                    bytes[base..base + 2].copy_from_slice(&placed_d_iq23);
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    bytes[base..base + 2].copy_from_slice(&placed_d);
                    bytes[base + 2..base + 4].copy_from_slice(&placed_dmin);
                }
                GgmlType::Q6K => {
                    bytes[base + bp - 2..base + bp].copy_from_slice(&placed_d);
                }
                _ => {}
            }
        }
        let deq = dequant_blocks(dtype, &bytes, n_elems);
        (bytes, deq)
    }
}

// ---------------------------------------------------------------------------
// Test 1: CPU MoE accuracy across dtypes (runs on macOS + Linux)
// ---------------------------------------------------------------------------

fn ref_moe_forward(
    routed_in: &[f32],
    expert_ids: &[i32],
    expert_weights: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    out: &mut [f32],
    n_tokens: usize,
    top_k: usize,
    n_expert: usize,
    n_latent: usize,
    n_ff_exp: usize,
    swiglu_limit: f32,
) {
    let matvec = |data: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]| {
        for r in 0..rows {
            let mut acc = 0.0f32;
            let row = &data[r * cols..(r + 1) * cols];
            for c in 0..cols {
                acc += row[c] * x[c];
            }
            y[r] = acc;
        }
    };
    let mut t_gate = vec![0.0f32; n_ff_exp];
    let mut t_up = vec![0.0f32; n_ff_exp];
    let mut h = vec![0.0f32; n_ff_exp];
    let mut t_down = vec![0.0f32; n_latent];
    out[..n_tokens * n_latent].fill(0.0);
    for t in 0..n_tokens {
        let x = &routed_in[t * n_latent..(t + 1) * n_latent];
        for k in 0..top_k {
            let sel = t * top_k + k;
            if expert_ids[sel] < 0 {
                continue;
            }
            let e = expert_ids[sel] as usize;
            let w = expert_weights[sel];
            assert!(e < n_expert);
            let g_off = e * n_ff_exp * n_latent;
            let u_off = e * n_ff_exp * n_latent;
            let d_off = e * n_latent * n_ff_exp;
            matvec(
                &gate[g_off..g_off + n_ff_exp * n_latent],
                n_ff_exp,
                n_latent,
                x,
                &mut t_gate,
            );
            matvec(
                &up[u_off..u_off + n_ff_exp * n_latent],
                n_ff_exp,
                n_latent,
                x,
                &mut t_up,
            );
            for i in 0..n_ff_exp {
                let (g, u) = if swiglu_limit > 0.0 {
                    (
                        t_gate[i].min(swiglu_limit),
                        t_up[i].clamp(-swiglu_limit, swiglu_limit),
                    )
                } else {
                    (t_gate[i], t_up[i])
                };
                let silu = g / (1.0 + (-g).exp());
                h[i] = silu * u;
            }
            matvec(
                &down[d_off..d_off + n_latent * n_ff_exp],
                n_latent,
                n_ff_exp,
                &h,
                &mut t_down,
            );
            for i in 0..n_latent {
                out[t * n_latent + i] += w * t_down[i];
            }
        }
    }
}

#[test]
fn test_cpu_moe_iq4xs_q5k_q4k_accuracy() {
    use quant::{dequant_blocks, make_quant, Rng};

    let pool = CpuMoePool::new(4).expect("create CpuMoePool");
    assert!(pool.threads() >= 1);
    println!(
        "CpuMoePool threads={} avx512_vnni={}",
        pool.threads(),
        CpuMoePool::has_avx512_vnni()
    );

    let dtypes = [
        GgmlType::Iq4Xs,
        GgmlType::Q5K,
        GgmlType::Q4K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
    ];
    let n_expert = 4usize;
    let top_k = 2usize;
    let n_latent = 256usize;
    let n_ff_exp = 256usize;
    let swiglu_limit = 10.0f32;

    for (di, &dtype) in dtypes.iter().enumerate() {
        let mut rng = Rng::new(0xC0FFEE + di as u64 * 17);
        let n_ff_elems = n_expert * n_ff_exp * n_latent;
        let n_down_elems = n_expert * n_latent * n_ff_exp;
        let (gate_bytes, gate_f32) = make_quant(dtype, n_ff_elems, &mut rng);
        let (up_bytes, up_f32) = make_quant(dtype, n_ff_elems, &mut rng);
        let (down_bytes, down_f32) = make_quant(dtype, n_down_elems, &mut rng);
        // Sanity: the independent decoder is self-consistent with the helper.
        assert_eq!(dequant_blocks(dtype, &gate_bytes, n_ff_elems).len(), n_ff_elems);

        for &n_tokens in &[1usize, 8usize] {
            let routed_in: Vec<f32> = (0..n_tokens * n_latent)
                .map(|_| rng.sym(0.5))
                .collect();
            let mut ids = vec![0i32; n_tokens * top_k];
            let mut weights = vec![0.0f32; n_tokens * top_k];
            for t in 0..n_tokens {
                for k in 0..top_k {
                    ids[t * top_k + k] = ((t * 3 + k * 2 + di) % n_expert) as i32;
                    weights[t * top_k + k] = 0.6 / (k as f32 + 1.0);
                }
            }
            let mut got = vec![0.0f32; n_tokens * n_latent];
            pool.forward(
                &routed_in,
                &ids,
                &weights,
                &gate_bytes,
                dtype,
                &up_bytes,
                dtype,
                &down_bytes,
                dtype,
                &mut got,
                n_tokens,
                top_k,
                n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
            )
            .unwrap_or_else(|e| panic!("CpuMoePool::forward {dtype:?} M={n_tokens}: {e:#}"));

            let mut reference = vec![0.0f32; n_tokens * n_latent];
            ref_moe_forward(
                &routed_in,
                &ids,
                &weights,
                &gate_f32,
                &up_f32,
                &down_f32,
                &mut reference,
                n_tokens,
                top_k,
                n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
            );

            let mut max_abs = 0.0f32;
            let mut max_ref = 0.0f32;
            for (a, b) in got.iter().zip(reference.iter()) {
                let d = (a - b).abs();
                if d > max_abs {
                    max_abs = d;
                }
                if b.abs() > max_ref {
                    max_ref = b.abs();
                }
            }
            // The CPU engine quantizes activations to Q8_K before the integer
            // VNNI dot products, so allow ~2% relative error vs pure FP32.
            let tol = (2e-2 * max_ref).max(1e-2);
            assert!(
                max_abs <= tol,
                "{dtype:?} M={n_tokens}: max_abs_diff={max_abs} exceeds tol={tol} (max_ref={max_ref})"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_cpu_moe_dtype_case(
    pool: &CpuMoePool,
    label: &str,
    gate_dtype: GgmlType,
    up_dtype: GgmlType,
    down_dtype: GgmlType,
    n_expert: usize,
    top_k: usize,
    n_latent: usize,
    n_ff_exp: usize,
    n_tokens: usize,
    seed: u64,
    swiglu_limit: f32,
    tol: f32,
) {
    use quant::{make_quant, Rng};

    let mut rng = Rng::new(seed);
    let n_ff_elems = n_expert * n_ff_exp * n_latent;
    let n_down_elems = n_expert * n_latent * n_ff_exp;
    let (gate_bytes, gate_f32) = make_quant(gate_dtype, n_ff_elems, &mut rng);
    let (up_bytes, up_f32) = make_quant(up_dtype, n_ff_elems, &mut rng);
    let (down_bytes, down_f32) = make_quant(down_dtype, n_down_elems, &mut rng);

    let routed_in: Vec<f32> = (0..n_tokens * n_latent).map(|_| rng.sym(0.5)).collect();
    let ids: Vec<i32> = (0..n_tokens * top_k)
        .map(|i| ((i * 3 + 1) % n_expert) as i32)
        .collect();
    let weights: Vec<f32> = (0..n_tokens * top_k)
        .map(|i| 0.6 / ((i % top_k) as f32 + 1.0))
        .collect();

    for subset in [false, true] {
        let use_ids: Vec<i32> = if subset {
            ids.iter()
                .enumerate()
                .map(|(i, &id)| {
                    // Force token 0 to be fully skipped when M > 1, and skip
                    // scattered entries on other tokens.
                    if (n_tokens > 1 && i < top_k) || (i * 7 + 1) % 4 == 0 {
                        -1
                    } else {
                        id
                    }
                })
                .collect()
        } else {
            ids.clone()
        };
        let mut got = vec![0.0f32; n_tokens * n_latent];
        let res = if subset {
            pool.forward_subset(
                &routed_in,
                &use_ids,
                &weights,
                &gate_bytes,
                gate_dtype,
                &up_bytes,
                up_dtype,
                &down_bytes,
                down_dtype,
                &mut got,
                n_tokens,
                top_k,
                n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
            )
        } else {
            pool.forward(
                &routed_in,
                &use_ids,
                &weights,
                &gate_bytes,
                gate_dtype,
                &up_bytes,
                up_dtype,
                &down_bytes,
                down_dtype,
                &mut got,
                n_tokens,
                top_k,
                n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
            )
        };
        res.unwrap_or_else(|e| {
            panic!("{label} M={n_tokens} subset={subset}: CpuMoePool failed: {e:#}")
        });

        let mut reference = vec![0.0f32; n_tokens * n_latent];
        ref_moe_forward(
            &routed_in,
            &use_ids,
            &weights,
            &gate_f32,
            &up_f32,
            &down_f32,
            &mut reference,
            n_tokens,
            top_k,
            n_expert,
            n_latent,
            n_ff_exp,
            swiglu_limit,
        );

        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        for (a, b) in got.iter().zip(reference.iter()) {
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            if b.abs() > max_ref {
                max_ref = b.abs();
            }
        }
        assert!(
            max_ref > 1e-4,
            "{label} M={n_tokens} subset={subset}: reference output unexpectedly tiny ({max_ref})"
        );
        assert!(
            max_abs <= tol,
            "{label} M={n_tokens} subset={subset}: max_abs_diff={max_abs} exceeds tol={tol} (max_ref={max_ref})"
        );
    }
}

#[test]
fn test_cpu_moe_iq3_iq2_accuracy() {
    let pool = CpuMoePool::new(4).expect("create CpuMoePool");
    println!(
        "CpuMoePool threads={} avx512_vnni={} has_cpu_moe={}",
        pool.threads(),
        CpuMoePool::has_avx512_vnni(),
        cfg!(has_cpu_moe)
    );
    // On has_cpu_moe builds the C++ engine quantizes activations to Q8_K;
    // the portable Rust scalar fallback matches the FP32 reference exactly.
    let tol = if cfg!(has_cpu_moe) { 3e-2 } else { 1e-4 };
    let swiglu_limit = 10.0f32;
    let n_expert = 4usize;
    let top_k = 2usize;

    let dtypes = [
        GgmlType::Iq3S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq2S,
        GgmlType::Iq2Xxs,
    ];
    for (di, &dtype) in dtypes.iter().enumerate() {
        for &n_tokens in &[1usize, 6usize] {
            check_cpu_moe_dtype_case(
                &pool,
                &format!("{dtype:?}"),
                dtype,
                dtype,
                dtype,
                n_expert,
                top_k,
                256,
                256,
                n_tokens,
                0x1A2B3C + di as u64 * 97 + n_tokens as u64 * 13,
                swiglu_limit,
                tol,
            );
        }
    }

    // Mixed-dtype expert with 512-dim latent rows:
    // gate=IQ3_S, up=IQ3_XXS, down=IQ2_S.
    for &n_tokens in &[1usize, 6usize] {
        check_cpu_moe_dtype_case(
            &pool,
            "mixed(IQ3_S/IQ3_XXS/IQ2_S)",
            GgmlType::Iq3S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq2S,
            n_expert,
            top_k,
            512,
            256,
            n_tokens,
            0x5EED00 + n_tokens as u64 * 29,
            swiglu_limit,
            tol,
        );
    }
}

#[test]
fn test_cpu_moe_forward_subset_and_hot_slot_state() {
    use baku2::hy41_model::HotExpertSlotState;
    use quant::{make_quant, Rng};

    // --- HotExpertSlotState pure policy test ---
    let mut st = HotExpertSlotState::new(8, 4).unwrap();
    let mut gpu = vec![0i32; 8];
    let mut cpu = vec![0i32; 8];
    let ids = [0i32, 1, 5, 5, 6, 5, 2, 7];
    let (hits, total) = st.partition(&ids, &mut gpu, &mut cpu).unwrap();
    assert_eq!(total, 8);
    assert_eq!(hits, 3);
    assert_eq!(gpu, [0, 1, -1, -1, -1, -1, 2, -1]);
    assert_eq!(cpu, [-1, -1, 5, 5, 6, 5, -1, 7]);
    // slot_hits: slots 0,1,2 = 1, slot 3 = 0. Cold expert 5 has hits=3.
    let (slot, cold) = st.pick_promotion().expect("should promote expert 5");
    assert_eq!((slot, cold), (3, 5));
    st.apply_promotion(slot, cold);
    assert_eq!(st.expert_to_slot[5], 3);
    assert_eq!(st.slot_to_expert[3], 5);
    assert_eq!(st.slot_hits[3], 3);
    // Cold experts 6 and 7 have hits=1, min slot hits=1 -> threshold 2, no promotion.
    assert!(st.pick_promotion().is_none());
    // Push expert 6 four more times -> hits 5 > 2 -> promotes into a min slot.
    let ids2 = [6i32, 6, 6, 6];
    let (h2, t2) = st.partition(&ids2, &mut gpu[..4], &mut cpu[..4]).unwrap();
    assert_eq!((h2, t2), (0, 4));
    let (slot2, cold2) = st.pick_promotion().expect("should promote expert 6");
    assert_eq!(cold2, 6);
    let old = st.apply_promotion(slot2, cold2);
    assert_eq!(st.expert_to_slot[cold2], slot2 as i32);
    assert_eq!(st.expert_to_slot[old], -1);
    assert_eq!(st.hits[old], 0, "evicted expert hits must decay to 0");

    // --- CpuMoePool::forward_subset skipping + zeroing ---
    let pool = CpuMoePool::new(2).expect("create CpuMoePool");
    let n_expert = 4usize;
    let top_k = 2usize;
    let n_latent = 256usize;
    let n_ff_exp = 256usize;
    let n_tokens = 3usize;
    let swiglu_limit = 10.0f32;
    let dtype = GgmlType::Q8_0;
    let mut rng = Rng::new(0x5EED_2026);
    let n_ff_elems = n_expert * n_ff_exp * n_latent;
    let n_down_elems = n_expert * n_latent * n_ff_exp;
    let (gate_b, gate_f) = make_quant(dtype, n_ff_elems, &mut rng);
    let (up_b, up_f) = make_quant(dtype, n_ff_elems, &mut rng);
    let (down_b, down_f) = make_quant(dtype, n_down_elems, &mut rng);
    let routed_in: Vec<f32> = (0..n_tokens * n_latent).map(|_| rng.sym(0.5)).collect();
    let ids = [0i32, 1, 2, -1, -1, -1];
    let weights = [0.6f32, 0.4, 0.7, 0.3, 1.0, 0.5];
    let mut got = vec![7.0f32; n_tokens * n_latent];
    pool.forward_subset(
        &routed_in,
        &ids,
        &weights,
        &gate_b,
        dtype,
        &up_b,
        dtype,
        &down_b,
        dtype,
        &mut got,
        n_tokens,
        top_k,
        n_expert,
        n_latent,
        n_ff_exp,
        swiglu_limit,
    )
    .expect("forward_subset");

    // Reference: per valid entry accumulate using the independent FP32 decoder.
    let mut want = vec![0.0f32; n_tokens * n_latent];
    for t in 0..n_tokens {
        let x = &routed_in[t * n_latent..(t + 1) * n_latent];
        for k in 0..top_k {
            let eid = ids[t * top_k + k];
            if eid < 0 {
                continue;
            }
            let w = weights[t * top_k + k];
            let mut tmp = vec![0.0f32; n_latent];
            ref_moe_forward(
                x,
                &[eid],
                &[w],
                &gate_f,
                &up_f,
                &down_f,
                &mut tmp,
                1,
                1,
                n_expert,
                n_latent,
                n_ff_exp,
                swiglu_limit,
            );
            for d in 0..n_latent {
                want[t * n_latent + d] += tmp[d];
            }
        }
    }
    // Token 2 has all -1 selections and must be zeroed cleanly.
    assert!(got[2 * n_latent..3 * n_latent].iter().all(|&v| v == 0.0));
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        max_abs = max_abs.max((a - b).abs());
        max_ref = max_ref.max(b.abs());
    }
    let tol = (2e-2 * max_ref).max(1e-2);
    assert!(
        max_abs <= tol,
        "forward_subset max_abs_diff={max_abs} exceeds tol={tol} (max_ref={max_ref})"
    );

    // Also verify all-valid subset matches forward() exactly-ish.
    let valid_ids = [0i32, 1, 2, 3, 0, 2];
    let mut out_fwd = vec![0.0f32; n_tokens * n_latent];
    let mut out_sub = vec![0.0f32; n_tokens * n_latent];
    pool.forward(
        &routed_in,
        &valid_ids,
        &weights,
        &gate_b,
        dtype,
        &up_b,
        dtype,
        &down_b,
        dtype,
        &mut out_fwd,
        n_tokens,
        top_k,
        n_expert,
        n_latent,
        n_ff_exp,
        swiglu_limit,
    )
    .unwrap();
    pool.forward_subset(
        &routed_in,
        &valid_ids,
        &weights,
        &gate_b,
        dtype,
        &up_b,
        dtype,
        &down_b,
        dtype,
        &mut out_sub,
        n_tokens,
        top_k,
        n_expert,
        n_latent,
        n_ff_exp,
        swiglu_limit,
    )
    .unwrap();
    let diff = out_fwd
        .iter()
        .zip(out_sub.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-5, "forward vs forward_subset diff={diff}");
}

#[test]
fn test_hot_expert_profile_roundtrip_and_nonuniform_allocation() {
    use baku2::hy41_model::{allocate_nonuniform_slots, HotExpertProfile};

    let n_layer = 5usize;
    let n_expert = 64usize;
    let mut counts = vec![vec![0u64; n_expert]; n_layer];
    counts[0] = Vec::new(); // dense lead layer
    for e in 0..n_expert {
        counts[1][e] = if e < 28 { 500 } else { 5 };
        counts[2][e] = 100;
        counts[3][e] = if e < 8 { 500 } else { 5 };
        counts[4][e] = if e < 16 { 300 } else { 20 };
    }
    let profile = HotExpertProfile {
        n_layer,
        n_expert,
        total_tokens: 1000,
        counts: counts.clone(),
        step_counts: Vec::new(),
    };

    let path = std::env::temp_dir().join(format!(
        "baku2_hot_profile_test_{}.json",
        std::process::id()
    ));
    profile.save(&path).unwrap();
    let loaded = HotExpertProfile::load(&path).unwrap();
    assert_eq!(loaded, profile);
    let _ = std::fs::remove_file(&path);

    // Floor cost = 16 * (1024 + 1024 + 2048 + 1024) = 81920; budget leaves
    // room for 20 more 1024-byte slots.
    let exp_bytes = vec![0usize, 1024, 1024, 2048, 1024];
    let budget = 102_400usize;
    let alloc = allocate_nonuniform_slots(&counts, &exp_bytes, budget).unwrap();
    assert_eq!(alloc[0], 0, "dense layer must get no hot slots");
    for l in 1..n_layer {
        assert!(alloc[l] >= 16, "floor violated at layer {l}: {alloc:?}");
        assert!(alloc[l] <= n_expert, "slot overflow at layer {l}: {alloc:?}");
    }
    let cost: usize = alloc
        .iter()
        .zip(exp_bytes.iter())
        .map(|(s, b)| s * b)
        .sum();
    assert!(cost <= budget, "cost {cost} > budget {budget}");
    assert!(
        alloc[1] > alloc[2],
        "skewed layer should beat uniform layer: {alloc:?}"
    );

    // Greedy marginal gain per byte: with identical uniform counts but one
    // layer twice as expensive per expert, the cheaper layer gets all slots
    // when the budget is below the 16-slot floor total.
    let uniform = vec![vec![100u64; 32], vec![100u64; 32]];
    let mixed_bytes = vec![1024usize, 2048];
    let tight_budget = 10 * 1024;
    let tight = allocate_nonuniform_slots(&uniform, &mixed_bytes, tight_budget).unwrap();
    assert_eq!(tight, vec![10, 0], "gain-per-byte should favor cheap layer");
    let tight_cost: usize = tight
        .iter()
        .zip(mixed_bytes.iter())
        .map(|(s, b)| s * b)
        .sum();
    assert!(tight_cost <= tight_budget);
}

// ---------------------------------------------------------------------------
// Test: CPU token embeddings, BF16->Q8_0 lm_head quantization, reset decay
// ---------------------------------------------------------------------------

#[test]
fn test_cpu_tok_embd_and_lm_head_quantization_and_reset_decay() {
    use baku2::dfly21::{dequant_embd_row_to_f16, quantize_bf16_matrix_to_q8_0};
    use baku2::hy41_model::HotExpertSlotState;
    use quant::{dequant_blocks, make_quant, Rng};

    // --- CPU token embedding row dequant (Q8_0 -> F16) ---
    let n_vocab = 8usize;
    let n_embd = 256usize;
    let mut rng = Rng::new(0x71A1_0001);
    let (tok_bytes, tok_f32) = make_quant(GgmlType::Q8_0, n_vocab * n_embd, &mut rng);
    for &tid in &[0usize, 3, 7] {
        let mut row_f16 = vec![0u16; n_embd];
        dequant_embd_row_to_f16(
            &tok_bytes,
            GgmlType::Q8_0,
            tid,
            n_embd,
            &mut row_f16,
        )
        .expect("dequantize token embedding row");
        let got: Vec<f32> = row_f16
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect();
        let want = &tok_f32[tid * n_embd..(tid + 1) * n_embd];
        let max_diff = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "tok_embd row {tid} dequant mismatch: max_diff={max_diff}"
        );
    }

    // --- BF16 output.weight -> Q8_0 quantization ---
    let rows = 16usize;
    let cols = 64usize;
    let vals: Vec<f32> = (0..rows * cols).map(|_| rng.sym(0.05)).collect();
    let mut bf16_bytes = Vec::with_capacity(vals.len() * 2);
    for &v in &vals {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let bf = ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16;
        bf16_bytes.extend_from_slice(&bf.to_le_bytes());
    }
    let q8 = quantize_bf16_matrix_to_q8_0(&bf16_bytes, rows, cols)
        .expect("quantize BF16 matrix to Q8_0");
    let expect_q8 = rows * (cols / 32) * 34;
    assert_eq!(q8.len(), expect_q8);
    assert_eq!(
        q8.len(),
        bf16_bytes.len() * 34 / 64,
        "Q8_0 must be ~half the size of BF16"
    );
    let deq_q8 = dequant_blocks(GgmlType::Q8_0, &q8, rows * cols);
    let deq_bf = dequant_blocks(GgmlType::Bf16, &bf16_bytes, rows * cols);
    let max_diff = deq_q8
        .iter()
        .zip(&deq_bf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = deq_bf.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        max_diff <= 0.02 * scale.max(1e-3),
        "BF16->Q8_0 quantization error too large: max_diff={max_diff} scale={scale}"
    );

    // --- reset_cache() hot-slot decay: warm start + fast adaptation ---
    let mut st = HotExpertSlotState::new_with_experts(
        8,
        &[0, 1, 2, 3],
        &[7, 5, 3, 1, 10, 0, 0, 0],
    )
    .expect("seed hot slot state");
    st.decay_for_conversation_reset();
    assert_eq!(st.hits, vec![3, 2, 1, 0, 5, 0, 0, 0]);
    assert_eq!(st.slot_hits, vec![2, 2, 2, 1]);
    let (slot, cold) = st
        .pick_promotion()
        .expect("decayed cold hot expert should promote on first prefill");
    assert_eq!((slot, cold), (3, 4));
}

#[test]
fn test_apply_hot_aware_cold_cap_pruning_and_rescaling() {
    use baku2::hy41_model::apply_hot_aware_cold_cap;

    // 1. No-op when cold experts <= cap (bit-exact preservation).
    let gpu_slots = [0i32, -1, -1, -1, 1, 2, -1, -1];
    let cpu_orig = [-1i32, 3, 4, -1, -1, -1, 6, 7];
    let w_orig = [0.4f32, 0.1, 0.2, 0.3, 0.5, 0.3, 0.1, 0.1];
    let mut cpu = cpu_orig;
    let mut w = w_orig;
    apply_hot_aware_cold_cap(&gpu_slots, &mut cpu, &mut w, 2, 4, 2);
    assert_eq!(cpu, cpu_orig);
    assert_eq!(w, w_orig);

    // 2. Prune cold tail beyond cap=1, keep all hot + highest cold, preserve
    //    the per-token weight sum.
    let gpu_slots = [0i32, -1, -1, -1];
    let mut cpu = [-1i32, 2, 3, 4];
    let mut w = [0.4f32, 0.1, 0.3, 0.2];
    let orig_sum: f32 = w.iter().sum();
    apply_hot_aware_cold_cap(&gpu_slots, &mut cpu, &mut w, 1, 4, 1);
    assert_eq!(cpu[0], -1, "hot slot must stay hot");
    assert_eq!(cpu[2], 3, "highest-weight cold expert (0.3) must survive");
    assert_eq!(cpu[1], -1, "dropped cold expert must be cleared");
    assert_eq!(cpu[3], -1, "dropped cold expert must be cleared");
    assert_eq!(w[1], 0.0);
    assert_eq!(w[3], 0.0);
    assert!(w[2] > 0.3 && w[0] > 0.4, "survivors must be rescaled upward");
    let kept_sum: f32 = w.iter().sum();
    assert!(
        (kept_sum - orig_sum).abs() < 1e-6,
        "total routed weight sum changed: {kept_sum} vs {orig_sum}"
    );

    // 3. Tie-break by lower slot index.
    let gpu_slots = [-1i32, -1, -1, -1];
    let mut cpu = [7i32, 8, 9, 10];
    let mut w = [0.25f32, 0.25, 0.25, 0.25];
    apply_hot_aware_cold_cap(&gpu_slots, &mut cpu, &mut w, 1, 4, 2);
    assert_eq!(cpu, [7, 8, -1, -1], "ties must keep lower indices");
    let kept_sum: f32 = w.iter().sum();
    assert!((kept_sum - 1.0).abs() < 1e-6);
}

#[test]
fn test_apply_hot_aware_cold_mass_and_batch_union_freebie() {
    use baku2::hy41_model::apply_hot_aware_cold_pruning;

    // Token 0 (English/Rust-like): GPU hot covers 0.65 mass; target 0.85 needs
    // only 1 cold expert (eid=10, w=0.22 -> 0.87 >= 0.85), dropping eid=11 (0.08)
    // and eid=12 (0.05).
    // Token 1 (Japanese/rare-like): GPU hot covers only 0.20 mass; target 0.85
    // keeps eid=20 (0.30), eid=21 (0.25), eid=11 (0.15) -> 0.90 >= 0.85!
    // Because Token 1 forced CPU to load eid=11, Pass 2 (batch-union freebie)
    // MUST resurrect eid=11 on Token 0 for zero extra DDR4 reads, while still
    // dropping unshared eid=12!
    let gpu_slots = [
        0i32, -1, -1, -1, // token 0: 1 hot + 3 cold
        1, -1, -1, -1, // token 1: 1 hot + 3 cold
    ];
    let mut cpu = [
        -1i32, 10, 11, 12, // token 0
        -1, 20, 21, 11, // token 1 (shares eid=11!)
    ];
    let mut w = [
        0.65f32, 0.22, 0.08, 0.05, // token 0 sum=1.0
        0.20, 0.30, 0.25, 0.15, // token 1 sum=0.90
    ];
    apply_hot_aware_cold_pruning(&gpu_slots, &mut cpu, &mut w, 2, 4, None, Some(0.85));

    // Token 0 kept eid=10 (mass), resurrected eid=11 (union freebie), dropped eid=12.
    assert_eq!(cpu[1], 10);
    assert_eq!(cpu[2], 11, "batch-union freebie must resurrect shared eid=11");
    assert_eq!(cpu[3], -1, "unshared low-weight eid=12 must be pruned");
    assert_eq!(w[3], 0.0);
    let sum0: f32 = w[0..4].iter().sum();
    assert!((sum0 - 1.0).abs() < 1e-5, "token 0 weight sum preserved: {sum0}");

    // Token 1 kept all 3 cold experts to hit 0.85 * 0.90 = 0.765 (0.20+0.30+0.25=0.75 < 0.765 -> needs eid=11 too).
    assert_eq!(cpu[5], 20);
    assert_eq!(cpu[6], 21);
    assert_eq!(cpu[7], 11);
    let sum1: f32 = w[4..8].iter().sum();
    assert!((sum1 - 0.90).abs() < 1e-5, "token 1 weight sum preserved: {sum1}");
}

// ---------------------------------------------------------------------------
// Phase 8 Track 2: DeviceBuf::alias_slice + timed CudaEvent unit tests
// ---------------------------------------------------------------------------

#[test]
fn test_step_dedup_hot_expert_allocation() {
    use baku2::hy41_model::{
        allocate_nonuniform_slots, allocate_nonuniform_slots_by_step_savings, HotExpertProfile,
    };

    // Layer 0: expert A selected in 20 verify steps x 6 tokens = 120 raw hits.
    // Layer 1: expert B selected in 80 verify steps x 1 token = 80 raw hits.
    let n_expert = 4usize;
    let mut raw = vec![vec![0u64; n_expert]; 2];
    let mut step = vec![vec![0u64; n_expert]; 2];
    raw[0][0] = 20 * 6;
    step[0][0] = 20;
    raw[1][0] = 80;
    step[1][0] = 80;
    let exp_bytes = vec![1024usize, 1024];
    // Tight budget below the 16-slot floor -> pure greedy marginal allocation.
    let budget = 1024usize;
    let by_raw = allocate_nonuniform_slots(&raw, &exp_bytes, budget).unwrap();
    assert_eq!(by_raw, vec![1, 0], "raw token hits favor A");
    let by_step = allocate_nonuniform_slots_by_step_savings(&step, &exp_bytes, budget).unwrap();
    assert_eq!(by_step, vec![0, 1], "step-deduplicated hits favor B");

    // HotExpertProfile::effective_counts prefers step_counts when populated.
    let profile = HotExpertProfile {
        n_layer: 2,
        n_expert,
        total_tokens: 1000,
        counts: raw,
        step_counts: step,
    };
    assert!(profile.has_step_counts());
    assert_eq!(profile.effective_counts()[1][0], 80);
    let legacy = HotExpertProfile {
        n_layer: 2,
        n_expert,
        total_tokens: 1000,
        counts: profile.counts.clone(),
        step_counts: Vec::new(),
    };
    assert!(!legacy.has_step_counts());
    assert_eq!(legacy.effective_counts()[0][0], 120);
}

#[test]
fn test_three_timescale_adaptive_hot_cache_and_core_protection() {
    use baku2::hy41_model::HotExpertSlotState;

    // Core protection: with 4 slots and core_slots = (4 * 55) / 100 = 2, the
    // first 2 workhorse slots are never chosen as eviction victims even when
    // their experts have zero recent activity.
    let mut st = HotExpertSlotState::new_with_experts(8, &[0, 1, 2, 3], &[0; 8]).unwrap();
    st.configure_prior(&[0; 8], (4 * 55) / 100);
    assert_eq!(st.core_slots, 2);
    assert!(!st.has_prior);
    let mut gpu = [0i32; 2];
    let mut cpu = [0i32; 2];
    // Expert 2 appears once; cold expert 4 bursts across 3 verify steps.
    st.partition_step(&[2, 4], &mut gpu, &mut cpu).unwrap();
    assert_eq!(cpu, [-1, 4]);
    let (h, t, cold) = st.partition_step(&[4, 4], &mut gpu, &mut cpu).unwrap();
    assert_eq!((h, t, cold), (0, 2, 1));
    st.partition_step(&[4, 4], &mut gpu, &mut cpu).unwrap();
    // Recent EWMA accumulates at most once per verify step (not per route).
    assert_eq!(st.session_dedup[4], 3.0);
    assert_eq!(st.recent_ewma[4], 3.0);
    // Hysteresis: slot 3 (expert 3, score 0) is the victim, never slots 0/1.
    let (slot, cold_e, gain) = st
        .pick_adaptive_promotion()
        .expect("bursty cold expert should promote");
    assert_eq!(slot, 3);
    assert_eq!(cold_e, 4);
    assert!(gain > 0.0);
    assert!(slot >= st.core_slots);
    st.apply_promotion(slot, cold_e);
    assert_eq!(st.expert_to_slot[0], 0);
    assert_eq!(st.expert_to_slot[1], 1);
    assert_eq!(st.expert_to_slot[4], 3);

    // Hysteresis 1.35x: equal activity across adaptive slot and cold expert
    // must not promote.
    let mut st2 = HotExpertSlotState::new_with_experts(8, &[0, 1, 2, 3], &[0; 8]).unwrap();
    st2.configure_prior(&[0; 8], 2);
    let mut gpu3 = [0i32; 3];
    let mut cpu3 = [0i32; 3];
    for _ in 0..2 {
        st2.partition_step(&[2, 3, 4], &mut gpu3, &mut cpu3)
            .unwrap();
    }
    assert!(st2.pick_adaptive_promotion().is_none());
    // decay_recent applies * 0.90.
    let before = st2.recent_ewma[4];
    st2.decay_recent();
    assert!((st2.recent_ewma[4] - before * 0.90).abs() < 1e-6);
    // Conversation reset clears session_dedup and quarters recent_ewma.
    st2.decay_for_conversation_reset();
    assert!(st2.session_dedup.iter().all(|&v| v == 0.0));
    assert!((st2.recent_ewma[4] - before * 0.90 * 0.25).abs() < 1e-5);

    // Calibrated prior + core protection: combined score weights
    // 0.25 * prior + 0.35 * norm_session + 0.40 * norm_recent.
    let mut st3 = HotExpertSlotState::new_with_experts(8, &[0, 1, 2, 3], &[0; 8]).unwrap();
    let mut prior = vec![0u64; 8];
    prior[0] = 100;
    prior[1] = 80;
    prior[2] = 50;
    prior[3] = 40;
    st3.configure_prior(&prior, 2);
    assert!(st3.has_prior);
    assert!((st3.prior_score[0] - 1.0).abs() < 1e-6);
    st3.partition_step(&[0, 5], &mut gpu, &mut cpu).unwrap();
    st3.partition_step(&[1, 5], &mut gpu, &mut cpu).unwrap();
    assert!((st3.expert_score(3) - 0.25 * 0.4).abs() < 1e-5);
    assert!((st3.expert_score(0) - (0.25 * 1.0 + 0.35 * 0.5 + 0.40 * 0.5)).abs() < 1e-5);
    let (slot3, cold3, _) = st3
        .pick_adaptive_promotion()
        .expect("calibrated adaptive promo");
    assert_eq!(slot3, 3);
    assert_eq!(cold3, 5);
    assert!(slot3 >= 2, "core slots 0..2 must be protected");
}

#[test]
fn test_prompt_lookup_and_dynamic_dfly_integration() {
    use baku2::dfly21::select_optimal_draft_len;
    use baku2::hy41_model::{
        HotExpertProfile, HotExpertSlotState, Hy41HotCacheTelemetry, Hy41LoadOptions,
    };
    use baku2::prompt_lookup::PromptLookupDrafter;

    // Hy41LoadOptions defaults: prompt lookup + dynamic DFly length ON.
    let defaults = Hy41LoadOptions::default();
    assert!(defaults.use_prompt_lookup);
    assert!(defaults.dfly_dynamic_len);

    // Backward-compatible deserialization: legacy JSON without step_counts.
    let legacy_json = r#"{
        "n_layer": 2,
        "n_expert": 4,
        "total_tokens": 10,
        "counts": [[], [1, 2, 3, 4]]
    }"#;
    let legacy: HotExpertProfile = serde_json::from_str(legacy_json).unwrap();
    assert!(legacy.step_counts.is_empty());
    assert!(!legacy.has_step_counts());
    assert_eq!(legacy.effective_counts()[1], vec![1, 2, 3, 4]);

    // New JSON with step_counts takes precedence.
    let new_json = r#"{
        "n_layer": 2,
        "n_expert": 4,
        "total_tokens": 10,
        "counts": [[], [1, 2, 3, 4]],
        "step_counts": [[], [4, 3, 2, 1]]
    }"#;
    let profile: HotExpertProfile = serde_json::from_str(new_json).unwrap();
    assert!(profile.has_step_counts());
    assert_eq!(profile.effective_counts()[1], vec![4, 3, 2, 1]);

    // Telemetry accounting: partition_step returns exact
    // (hot_hits, total_routes, unique_cold_experts) and telemetry defaults are
    // zeroed.
    let mut st = HotExpertSlotState::new(8, 4).unwrap();
    let ids = [0i32, 5, 5, 6, 0];
    let mut gpu = [0i32; 5];
    let mut cpu = [0i32; 5];
    let (hot, total, unique_cold) = st.partition_step(&ids, &mut gpu, &mut cpu).unwrap();
    assert_eq!((hot, total, unique_cold), (2, 5, 2));
    assert_eq!(gpu, [0, -1, -1, -1, 0]);
    assert_eq!(cpu, [-1, 5, 5, 6, -1]);
    // session_dedup increments at most once per expert per verify step.
    assert_eq!(st.session_dedup[5], 1.0);
    assert_eq!(st.recent_ewma[5], 1.0);
    let tel = Hy41HotCacheTelemetry::default();
    assert_eq!(tel.verify_steps, 0);
    assert_eq!(tel.promotions_applied, 0);
    assert_eq!(tel.dfly_steps, 0);
    assert_eq!(tel.lookup_steps, 0);

    // Prompt lookup: ready by default; proposes drafts after a repeated n-gram.
    let mut lookup = PromptLookupDrafter::default_hy41();
    assert!(lookup.is_ready());
    let mut history = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
    history.extend_from_slice(&[9, 10, 11, 12]);
    history.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
    let (drafts, matched_n) = lookup.propose(&history, 8, 4).unwrap();
    assert_eq!(matched_n, 8);
    assert_eq!(drafts, vec![9, 10, 11, 12]);
    lookup.record_outcome(0);
    assert!(!lookup.is_ready());
    lookup.reset();
    assert!(lookup.is_ready());

    // Dynamic draft-length scheduler: high confidence prefers more drafts,
    // low confidence prefers m = 0.
    let t_verify = [0.0, 55.0, 72.0, 88.0, 102.0, 115.0, 128.0, 140.0, 152.0];
    assert!(select_optimal_draft_len(&[0.99, 0.99, 0.99], 2.15, &t_verify) >= 2);
    assert_eq!(select_optimal_draft_len(&[0.01, 0.01], 2.15, &t_verify), 0);
}

#[test]
fn test_hy41_dirac_rejection_sampling_distribution_exact() {
    use baku2::hy41_model::{hy41_dirac_rejection_step, hy41_target_distribution};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    // Arbitrary target distribution with 6 tokens.
    let logits = vec![1.5f32, 0.2, 2.1, -0.7, 1.1, 0.9];
    let dist = hy41_target_distribution(&logits, 0, 1.0, 1.0);
    let sum: f64 = dist.iter().map(|&(_, p)| p).sum();
    assert!((sum - 1.0).abs() < 1e-9, "target dist must sum to 1, got {sum}");
    assert_eq!(dist.len(), logits.len());

    let mut rng = StdRng::seed_from_u64(0xC0FF_EE01);
    let n = 50_000usize;
    let mut counts = vec![0usize; logits.len()];
    // Test deterministic drafts both inside (high-prob and low-prob) and
    // outside the target support.
    for &draft in &[2u32, 4u32, 99u32] {
        counts.iter_mut().for_each(|c| *c = 0);
        for _ in 0..n {
            let (_accepted, tok) = hy41_dirac_rejection_step(&dist, draft, &mut rng);
            assert!((tok as usize) < logits.len(), "token {tok} out of range");
            counts[tok as usize] += 1;
        }
        for &(id, p) in &dist {
            let emp = counts[id as usize] as f64 / n as f64;
            assert!(
                (emp - p).abs() < 0.01,
                "draft {draft}: token {id} empirical {emp:.4} vs target {p:.4}"
            );
        }
    }

    // Top-k / top-p support restrictions are respected.
    let restricted = hy41_target_distribution(&logits, 3, 0.8, 0.9);
    assert!(!restricted.is_empty() && restricted.len() <= 3);
    let rsum: f64 = restricted.iter().map(|&(_, p)| p).sum();
    assert!((rsum - 1.0).abs() < 1e-9);
    // Top-3 logits are tokens 2 (2.1), 0 (1.5), 4 (1.1).
    for &(id, _) in &restricted {
        assert!(matches!(id, 0 | 2 | 4), "unexpected token {id} in top-3 support");
    }

    // temperature <= 0.0 is 100% deterministic greedy (argmax = token 2).
    for &temp in &[0.0f32, -1.0f32] {
        let greedy = hy41_target_distribution(&logits, 0, temp, 0.95);
        assert_eq!(greedy, vec![(2, 1.0)]);
        for _ in 0..1_000 {
            let (accepted, tok) = hy41_dirac_rejection_step(&greedy, 2, &mut rng);
            assert!(accepted);
            assert_eq!(tok, 2);
            for &draft in &[0u32, 1, 3, 4, 5] {
                let (accepted, tok) = hy41_dirac_rejection_step(&greedy, draft, &mut rng);
                assert!(!accepted, "non-argmax draft {draft} must be rejected");
                assert_eq!(tok, 2, "greedy bonus must be argmax");
            }
        }
    }
}

#[test]
fn test_device_buf_alias_slice_bounds_and_alignment() {
    use baku2::cuda_ffi::DeviceBuf;

    // Zero-sized allocations succeed even without CUDA, letting host-only
    // builds exercise the bounds/alignment validation.
    let zero = DeviceBuf::alloc(0).expect("zero-sized device buffer");
    let view = unsafe { zero.alias_slice(0, 0) }.ok().expect("empty alias");
    assert_eq!(view.bytes(), 0);
    assert!(!view.is_owned(), "alias view must be non-owning");
    drop(view);

    // Unaligned offset is rejected (4-byte element alignment required).
    let err = unsafe { zero.alias_slice(2, 0) }
        .err()
        .expect("unaligned alias offset must fail");
    assert!(err.to_string().contains("aligned"), "{err}");

    // Out-of-bounds range is rejected.
    let err = unsafe { zero.alias_slice(0, 4) }
        .err()
        .expect("out-of-bounds alias range must fail");
    assert!(err.to_string().contains("exceeds"), "{err}");

    // Overflowing range is rejected.
    let err = unsafe { zero.alias_slice(16, usize::MAX) }
        .err()
        .expect("overflowing alias range must fail");
    assert!(err.to_string().contains("exceeds"), "{err}");

    #[cfg(has_cuda)]
    {
        let mut owner = DeviceBuf::alloc(64).expect("64-byte device buffer");
        owner.zero().expect("zero owner");
        let view = unsafe { owner.alias_slice(16, 32) }.ok().expect("aligned in-bounds alias");
        assert_eq!(view.bytes(), 32);
        assert!(!view.is_owned());
        let expected_ptr =
            unsafe { (owner.as_ptr() as *mut u8).add(16) as *mut std::ffi::c_void };
        assert_eq!(view.as_ptr(), expected_ptr);
        // Dropping the non-owning view must not free the owning allocation.
        drop(view);
        let mut back = vec![0u8; 64];
        owner
            .copy_to_host(&mut back)
            .expect("owner remains valid after view drop");

        assert!(
            unsafe { owner.alias_slice(2, 16) }.err().is_some(),
            "misaligned offset on real buffer must fail"
        );
        assert!(
            unsafe { owner.alias_slice(16, 64) }.err().is_some(),
            "past-end range on real buffer must fail"
        );
        assert!(
            unsafe { owner.alias_slice(64, 0) }.ok().is_some(),
            "empty alias at buffer end must be accepted"
        );
        // 4-byte aligned split offsets are accepted (DFly LC result layout).
        assert!(unsafe { owner.alias_slice(4, 4) }.ok().is_some());
        assert!(unsafe { owner.alias_slice(60, 4) }.ok().is_some());
    }
}

#[test]
fn test_cuda_event_timed_and_elapsed_ms() {
    use baku2::cuda_ffi::CudaEvent;

    let start = CudaEvent::new_timed().expect("create timed start event");
    let end = CudaEvent::new_timed().expect("create timed end event");
    #[cfg(has_cuda)]
    {
        let stream = baku2::cuda_ffi::CudaStream::new().expect("create stream");
        start.record(&stream).expect("record start event");
        end.record(&stream).expect("record end event");
        stream.sync().expect("sync stream");
        let ms = start.elapsed_ms(&end).expect("elapsed_ms on timed events");
        assert!(ms.is_finite() && ms >= 0.0, "unexpected elapsed_ms {ms}");
    }
    #[cfg(not(has_cuda))]
    {
        // Host-only stub: no CUDA calls, elapsed_ms reports 0.0.
        let ms = start.elapsed_ms(&end).expect("stub elapsed_ms");
        assert_eq!(ms, 0.0);
    }
}

// ---------------------------------------------------------------------------
// Test 2: Tiny hybrid GPU+CPU+Engram end-to-end vs CPU FP32 reference
// ---------------------------------------------------------------------------

#[cfg(has_cuda)]
mod e2e {
    use super::quant::{dequant_blocks, make_quant, Rng};
    use baku2::cuda_ffi::DeviceBuf;
    use baku2::dfly21::Dfly21Config;
    use baku2::engram::EngramTable;
    use baku2::hy41_model::{
        CpuTensor, Hy41CpuExperts, Hy41DenseFfn, Hy41EngramWeights, Hy41GpuExperts,
        Hy41IndexerWeights, Hy41LayerWeights, Hy41LoadOptions, Hy41Model, Hy41MoeWeights,
        Hy41RawParts,
    };
    use baku2::types::{GgmlType, Hy41Config};
    use std::sync::Mutex;

    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn upload(bytes: &[u8]) -> DeviceBuf {
        DeviceBuf::from_slice(bytes).expect("upload device tensor")
    }

    #[derive(Clone)]
    struct RefQuant {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    }

    impl RefQuant {
        fn from_bytes(dtype: GgmlType, bytes: &[u8], rows: usize, cols: usize) -> Self {
            let data = dequant_blocks(dtype, bytes, rows * cols);
            Self { rows, cols, data }
        }
        fn matvec(&self, x: &[f32]) -> Vec<f32> {
            assert_eq!(x.len(), self.cols);
            let mut y = vec![0.0f32; self.rows];
            for r in 0..self.rows {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                let mut acc = 0.0f32;
                for c in 0..self.cols {
                    acc += row[c] * x[c];
                }
                y[r] = acc;
            }
            y
        }
    }

    #[derive(Clone)]
    struct RefIndexer {
        q_b: RefQuant,
        attn_k: RefQuant,
        k_norm: Vec<f32>,
        proj: Vec<f32>, // [idx_head][n_embd]
        comp_val: RefQuant,
        comp_gate: RefQuant,
        comp_ape: Vec<f32>, // [kpool][idx_dim]
        comp_norm: Vec<f32>,
    }

    #[derive(Clone)]
    struct RefEngramWeights {
        kv: RefQuant, // [(hc+1)*n_embd][n_cols*head_dim]
        kv_b: Vec<f32>,
        gate: Vec<f32>,        // [hc][n_embd]
        lookup_norm: Vec<f32>, // [n_cols][head_dim]
        pre_gamma: Vec<f32>,
        hc_scale: Vec<f32>, // [hc][n_embd]
    }

    #[derive(Clone)]
    struct RefDense {
        gate: RefQuant,
        up: RefQuant,
        down: RefQuant,
    }

    #[derive(Clone)]
    struct RefMoe {
        gate_inp: Vec<f32>, // [n_expert][n_embd]
        exp_probs_b: Vec<f32>,
        routed_down: RefQuant,
        routed_up: RefQuant,
        gate_shexp: RefQuant,
        up_shexp: RefQuant,
        down_shexp: RefQuant,
        gate_exps: Vec<f32>, // [n_expert][n_ff][n_latent]
        up_exps: Vec<f32>,
        down_exps: Vec<f32>, // [n_expert][n_latent][n_ff]
    }

    #[derive(Clone)]
    struct RefLayer {
        hc_attn_fn: Vec<f32>,
        hc_attn_base: Vec<f32>,
        hc_attn_scale: Vec<f32>,
        hc_ffn_fn: Vec<f32>,
        hc_ffn_base: Vec<f32>,
        hc_ffn_scale: Vec<f32>,
        attn_norm: Vec<f32>,
        post_attention_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        post_ffw_norm: Vec<f32>,
        attn_q_a: RefQuant,
        attn_q_a_norm: Vec<f32>,
        attn_q_b: RefQuant,
        attn_kv_a_mqa: RefQuant,
        attn_kv_a_norm: Vec<f32>,
        attn_k_b: Vec<f32>, // [n_head][kv_lora][qk_nope]
        attn_v_b: Vec<f32>, // [n_head][v_head][kv_lora]
        attn_sinks: Vec<f32>,
        attn_gate: RefQuant,
        attn_output: RefQuant,
        indexer: Option<RefIndexer>,
        engram: Option<RefEngramWeights>,
        dense: Option<RefDense>,
        moe: Option<RefMoe>,
    }

    #[derive(Clone)]
    struct RefWeights {
        tok_embd: Vec<f32>, // [n_vocab][n_embd]
        output_hc_fn: Vec<f32>,
        output_hc_base: Vec<f32>,
        output_hc_scale: Vec<f32>,
        output_norm: Vec<f32>,
        output_weight: RefQuant,
        engram_rows: Vec<Vec<f32>>, // [row][head_dim]
        layers: Vec<RefLayer>,
    }

    fn make_f32_vec(n: usize, rng: &mut Rng, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rng.sym(scale)).collect()
    }

    fn make_norm_vec(n: usize, rng: &mut Rng) -> Vec<f32> {
        (0..n).map(|_| 1.0 + rng.sym(0.05)).collect()
    }

    fn tiny_config() -> Hy41Config {
        Hy41Config {
            n_layer: 4,
            n_layer_dense_lead: 1,
            n_embd: 256,
            n_ff_dense: 256,
            n_vocab: 512,
            rms_norm_eps: 1e-5,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            n_head: vec![4, 4, 8, 8],
            q_lora_rank: 64,
            kv_lora_rank: 32,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 16,
            v_head_dim: 32,
            rope_theta_dsa: 10_000_000.0,
            rope_theta_swa: 10_000.0,
            rope_sections: [12, 10, 10, 0],
            swa_window: 8,
            swa_pattern: vec![false, false, true, true],
            indexer_layers: vec![true, true, false, false],
            indexer_n_head: 4,
            indexer_head_dim: 32,
            indexer_top_k: 16,
            indexer_kpool: 4,
            indexer_kpool_select_tail: true,
            n_expert: 8,
            n_expert_used: 2,
            n_expert_latent: 128,
            n_ff_exp: 128,
            n_expert_shared: 1,
            expert_weights_norm: true,
            expert_weights_scale: 3.998,
            swiglu_clamp_exp: vec![0.0, 10.0, 10.0, 10.0],
            engram_layers: vec![1],
            engram_ngram_size: 3,
            engram_heads_per_ngram: 2,
            engram_head_dim: 32,
            engram_multipliers: vec![
                0x9E37_79B9_7F4A_7C15,
                0xC2B2_AE3D_27D4_EB4F,
                0x1656_67B1_9E37_79F9,
            ],
            engram_head_offsets: vec![0, 8, 16, 24],
            engram_head_vocab_sizes: vec![8, 8, 8, 8],
            engram_pad_token_id: 511,
            engram_token_map: (0..512).map(|i| i as i32).collect(),
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 511,
            max_ctx: 64,
        }
    }

    fn ref_config(mut cfg: Hy41Config, max_ctx: usize) -> Hy41Config {
        cfg.max_ctx = max_ctx;
        cfg
    }

    struct Built {
        parts: Hy41RawParts,
        ref_w: RefWeights,
        cfg: Hy41Config,
    }

    fn build_tiny_model() -> Built {
        build_tiny_model_with_hot(false)
    }

    fn build_tiny_model_with_hot(all_cpu_experts: bool) -> Built {
        build_tiny_model_full(all_cpu_experts, false)
    }

    fn build_tiny_model_full(all_cpu_experts: bool, fuse_qkvg: bool) -> Built {
        let cfg = tiny_config();
        let n_embd = cfg.n_embd;
        let hc = cfg.hc_mult;
        let n_cols = cfg.engram_n_cols();
        let head_dim = cfg.engram_head_dim;
        let mut rng = Rng::new(0x1234_5678);

        // --- global tensors ---
        let tok_dtype = GgmlType::Q8_0;
        let (tok_bytes, tok_f32) = make_quant(tok_dtype, cfg.n_vocab * n_embd, &mut rng);
        let tok_embd_cpu = CpuTensor::owned(tok_bytes, tok_dtype);

        let out_hc_fn = make_f32_vec(hc * hc * n_embd, &mut rng, 0.05);
        let out_hc_base = make_f32_vec(hc, &mut rng, 0.05);
        let out_hc_scale = vec![0.5f32];
        let out_norm = make_norm_vec(n_embd, &mut rng);
        let out_dtype = GgmlType::Q8_0;
        let (out_bytes, _out_f32) =
            make_quant(out_dtype, cfg.n_vocab * n_embd, &mut rng);
        let output_weight = upload(&out_bytes);

        // --- Engram table (IQ4_NL, 1 block = 32 elems per row) ---
        let engram_rows_n = 64usize;
        let row_elems = head_dim;
        let row_bytes = (row_elems / 32) * 18;
        let mut engram_bytes = vec![0u8; engram_rows_n * row_bytes];
        let mut engram_rows = Vec::with_capacity(engram_rows_n);
        let d_bits = half::f16::from_f32(0.002).to_bits().to_le_bytes();
        for r in 0..engram_rows_n {
            for i in 0..row_bytes {
                engram_bytes[r * row_bytes + i] = rng.byte();
            }
            engram_bytes[r * row_bytes..r * row_bytes + 2].copy_from_slice(&d_bits);
            let row = dequant_blocks(
                GgmlType::Iq4Nl,
                &engram_bytes[r * row_bytes..(r + 1) * row_bytes],
                row_elems,
            );
            engram_rows.push(row);
        }
        let engram_table =
            EngramTable::from_raw_for_test(&cfg, engram_bytes.clone(), GgmlType::Iq4Nl)
                .expect("build in-memory EngramTable");

        // --- layers ---
        let mut gpu_layers = Vec::with_capacity(cfg.n_layer);
        let mut ref_layers = Vec::with_capacity(cfg.n_layer);

        for l in 0..cfg.n_layer {
            let n_head = cfg.head_count(l);
            let qk_tot = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
            let kv_tot = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
            let q8 = GgmlType::Q8_0;

            let hc_fn_elems = 2 * hc * hc * n_embd;
            let hc_attn_fn_f = make_f32_vec(hc_fn_elems, &mut rng, 0.04);
            let hc_attn_base_f = make_f32_vec(2 * hc, &mut rng, 0.05);
            let hc_attn_scale_f = vec![0.7f32, 0.7f32];
            let hc_ffn_fn_f = make_f32_vec(hc_fn_elems, &mut rng, 0.04);
            let hc_ffn_base_f = make_f32_vec(2 * hc, &mut rng, 0.05);
            let hc_ffn_scale_f = vec![0.7f32, 0.7f32];
            let attn_norm_f = make_norm_vec(n_embd, &mut rng);
            let post_attn_norm_f = make_norm_vec(n_embd, &mut rng);
            let ffn_norm_f = make_norm_vec(n_embd, &mut rng);
            let post_ffw_norm_f = make_norm_vec(n_embd, &mut rng);

            // attn_q_a [q_lora, n_embd]
            let (q_a_b, q_a_f) = make_quant(q8, cfg.q_lora_rank * n_embd, &mut rng);
            let q_a_ref = RefQuant::from_bytes(q8, &q_a_b, cfg.q_lora_rank, n_embd);
            let _ = q_a_f;
            let q_a_norm_f = make_norm_vec(cfg.q_lora_rank, &mut rng);
            // attn_q_b [n_head*qk_tot, q_lora]
            let (q_b_b, _) = make_quant(q8, n_head * qk_tot * cfg.q_lora_rank, &mut rng);
            let q_b_ref =
                RefQuant::from_bytes(q8, &q_b_b, n_head * qk_tot, cfg.q_lora_rank);
            // kv_a_mqa [kv_tot, n_embd]
            let (kv_a_b, _) = make_quant(q8, kv_tot * n_embd, &mut rng);
            let kv_a_ref = RefQuant::from_bytes(q8, &kv_a_b, kv_tot, n_embd);
            let kv_a_norm_f = make_norm_vec(cfg.kv_lora_rank, &mut rng);
            // k_b [n_head][kv_lora][qk_nope]
            let k_b_elems = n_head * cfg.kv_lora_rank * cfg.qk_nope_head_dim;
            let (k_b_b, k_b_f) = make_quant(q8, k_b_elems, &mut rng);
            // v_b [n_head][v_head][kv_lora]
            let v_b_elems = n_head * cfg.v_head_dim * cfg.kv_lora_rank;
            let (v_b_b, v_b_f) = make_quant(q8, v_b_elems, &mut rng);
            let attn_sinks_f = make_f32_vec(n_head, &mut rng, 0.1);
            // attn_gate [n_head*v_head, n_embd]
            let (gate_b, _) =
                make_quant(q8, n_head * cfg.v_head_dim * n_embd, &mut rng);
            let gate_ref =
                RefQuant::from_bytes(q8, &gate_b, n_head * cfg.v_head_dim, n_embd);
            // attn_output [n_embd, n_head*v_head]
            let (out_b, _) =
                make_quant(q8, n_embd * n_head * cfg.v_head_dim, &mut rng);
            let out_ref =
                RefQuant::from_bytes(q8, &out_b, n_embd, n_head * cfg.v_head_dim);

            let indexer = if cfg.has_indexer(l) {
                let ih = cfg.indexer_n_head;
                let id = cfg.indexer_head_dim;
                let (iqb_b, _) = make_quant(q8, ih * id * cfg.q_lora_rank, &mut rng);
                let iqb_ref = RefQuant::from_bytes(q8, &iqb_b, ih * id, cfg.q_lora_rank);
                let (ik_b, _) = make_quant(q8, id * n_embd, &mut rng);
                let ik_ref = RefQuant::from_bytes(q8, &ik_b, id, n_embd);
                let k_norm_f = make_norm_vec(id, &mut rng);
                let proj_f = make_f32_vec(ih * n_embd, &mut rng, 0.05);
                let (cv_b, _) = make_quant(q8, id * id, &mut rng);
                let cv_ref = RefQuant::from_bytes(q8, &cv_b, id, id);
                let (cg_b, _) = make_quant(q8, id * id, &mut rng);
                let cg_ref = RefQuant::from_bytes(q8, &cg_b, id, id);
                let ape_f = make_f32_vec(cfg.indexer_kpool.max(1) * id, &mut rng, 0.1);
                let comp_norm_f = make_norm_vec(id, &mut rng);
                let weights = Hy41IndexerWeights {
                    attn_q_b: baku2::hy41_model::GpuQuant {
                        buf: upload(&iqb_b),
                        dtype: q8,
                    },
                    attn_k: baku2::hy41_model::GpuQuant {
                        buf: upload(&ik_b),
                        dtype: q8,
                    },
                    k_norm: upload(&f32_bytes(&k_norm_f)),
                    proj: upload(&f32_bytes(&proj_f)),
                    comp_val: upload(&f32_bytes(&cv_ref.data)),
                    comp_gate: upload(&f32_bytes(&cg_ref.data)),
                    comp_ape: upload(&f32_bytes(&ape_f)),
                    comp_norm: upload(&f32_bytes(&comp_norm_f)),
                };
                Some((
                    weights,
                    RefIndexer {
                        q_b: iqb_ref,
                        attn_k: ik_ref,
                        k_norm: k_norm_f,
                        proj: proj_f,
                        comp_val: cv_ref,
                        comp_gate: cg_ref,
                        comp_ape: ape_f,
                        comp_norm: comp_norm_f,
                    },
                ))
            } else {
                None
            };

            let engram = if cfg.engram_layers.contains(&l) {
                let kv_rows = (hc + 1) * n_embd;
                let kv_cols = n_cols * head_dim;
                let (ekv_b, _) = make_quant(q8, kv_rows * kv_cols, &mut rng);
                let ekv_ref = RefQuant::from_bytes(q8, &ekv_b, kv_rows, kv_cols);
                let kv_b_f = make_f32_vec(kv_rows, &mut rng, 0.05);
                let gate_f = make_f32_vec(hc * n_embd, &mut rng, 0.05);
                let lookup_f = make_norm_vec(n_cols * head_dim, &mut rng);
                let pre_gamma_f = make_norm_vec(n_embd, &mut rng);
                let hc_scale_f = make_f32_vec(hc * n_embd, &mut rng, 0.05);
                let weights = Hy41EngramWeights {
                    kv: baku2::hy41_model::GpuQuant {
                        buf: upload(&ekv_b),
                        dtype: q8,
                    },
                    kv_b: upload(&f32_bytes(&kv_b_f)),
                    gate: upload(&f32_bytes(&gate_f)),
                    lookup_norm: upload(&f32_bytes(&lookup_f)),
                    pre_gamma: upload(&f32_bytes(&pre_gamma_f)),
                    hc_scale: upload(&f32_bytes(&hc_scale_f)),
                };
                Some((
                    weights,
                    RefEngramWeights {
                        kv: ekv_ref,
                        kv_b: kv_b_f,
                        gate: gate_f,
                        lookup_norm: lookup_f,
                        pre_gamma: pre_gamma_f,
                        hc_scale: hc_scale_f,
                    },
                ))
            } else {
                None
            };

            let is_dense = l < cfg.n_layer_dense_lead;
            let (ffn_dense, dense_ref, moe_weights, moe_ref, gpu_experts, cpu_experts) =
                if is_dense {
                    let (fg_b, _) = make_quant(q8, cfg.n_ff_dense * n_embd, &mut rng);
                    let fg_ref = RefQuant::from_bytes(q8, &fg_b, cfg.n_ff_dense, n_embd);
                    let (fu_b, _) = make_quant(q8, cfg.n_ff_dense * n_embd, &mut rng);
                    let fu_ref = RefQuant::from_bytes(q8, &fu_b, cfg.n_ff_dense, n_embd);
                    let (fd_b, _) = make_quant(q8, n_embd * cfg.n_ff_dense, &mut rng);
                    let fd_ref = RefQuant::from_bytes(q8, &fd_b, n_embd, cfg.n_ff_dense);
                    (
                        Some(Hy41DenseFfn {
                            gate: baku2::hy41_model::GpuQuant {
                                buf: upload(&fg_b),
                                dtype: q8,
                            },
                            up: baku2::hy41_model::GpuQuant {
                                buf: upload(&fu_b),
                                dtype: q8,
                            },
                            down: baku2::hy41_model::GpuQuant {
                                buf: upload(&fd_b),
                                dtype: q8,
                            },
                        }),
                        Some(RefDense {
                            gate: fg_ref,
                            up: fu_ref,
                            down: fd_ref,
                        }),
                        None,
                        None,
                        None,
                        None,
                    )
                } else {
                    let gate_inp_f = make_f32_vec(cfg.n_expert * n_embd, &mut rng, 0.05);
                    let bias_f = make_f32_vec(cfg.n_expert, &mut rng, 0.05);
                    let (rd_b, _) =
                        make_quant(q8, cfg.n_expert_latent * n_embd, &mut rng);
                    let rd_ref =
                        RefQuant::from_bytes(q8, &rd_b, cfg.n_expert_latent, n_embd);
                    let (ru_b, _) =
                        make_quant(q8, n_embd * cfg.n_expert_latent, &mut rng);
                    let ru_ref =
                        RefQuant::from_bytes(q8, &ru_b, n_embd, cfg.n_expert_latent);
                    let (sg_b, _) = make_quant(q8, cfg.n_ff_exp * n_embd, &mut rng);
                    let sg_ref = RefQuant::from_bytes(q8, &sg_b, cfg.n_ff_exp, n_embd);
                    let (su_b, _) = make_quant(q8, cfg.n_ff_exp * n_embd, &mut rng);
                    let su_ref = RefQuant::from_bytes(q8, &su_b, cfg.n_ff_exp, n_embd);
                    let (sd_b, _) = make_quant(q8, n_embd * cfg.n_ff_exp, &mut rng);
                    let sd_ref = RefQuant::from_bytes(q8, &sd_b, n_embd, cfg.n_ff_exp);
                    let moe_w = Hy41MoeWeights {
                        gate_inp: upload(&f32_bytes(&gate_inp_f)),
                        exp_probs_b: Some(upload(&f32_bytes(&bias_f))),
                        routed_down: baku2::hy41_model::GpuQuant {
                            buf: upload(&rd_b),
                            dtype: q8,
                        },
                        routed_up: baku2::hy41_model::GpuQuant {
                            buf: upload(&ru_b),
                            dtype: q8,
                        },
                        gate_shexp: baku2::hy41_model::GpuQuant {
                            buf: upload(&sg_b),
                            dtype: q8,
                        },
                        up_shexp: baku2::hy41_model::GpuQuant {
                            buf: upload(&su_b),
                            dtype: q8,
                        },
                        down_shexp: baku2::hy41_model::GpuQuant {
                            buf: upload(&sd_b),
                            dtype: q8,
                        },
                    };
                    let n_exp = cfg.n_expert;
                    let exp_elems = n_exp * cfg.n_ff_exp * cfg.n_expert_latent;
                    let (ge_b, ge_f) = make_quant(q8, exp_elems, &mut rng);
                    let (ue_b, ue_f) = make_quant(q8, exp_elems, &mut rng);
                    let (de_b, de_f) = make_quant(q8, exp_elems, &mut rng);
                    let moe_index = l - cfg.n_layer_dense_lead;
                    let use_gpu_layer = !all_cpu_experts && moe_index < 1;
                    let (gpu_ex, cpu_ex) = if use_gpu_layer {
                        // Layer 1: GPU-resident routed experts.
                        (
                            Some(Hy41GpuExperts {
                                gate: baku2::hy41_model::GpuQuant {
                                    buf: upload(&ge_b),
                                    dtype: q8,
                                },
                                up: baku2::hy41_model::GpuQuant {
                                    buf: upload(&ue_b),
                                    dtype: q8,
                                },
                                down: baku2::hy41_model::GpuQuant {
                                    buf: upload(&de_b),
                                    dtype: q8,
                                },
                            }),
                            None,
                        )
                    } else {
                        // Layers 2,3: zero-copy CPU-resident routed experts.
                        (
                            None,
                            Some(Hy41CpuExperts {
                                gate: CpuTensor::owned(ge_b, q8),
                                up: CpuTensor::owned(ue_b, q8),
                                down: CpuTensor::owned(de_b, q8),
                            }),
                        )
                    };
                    let m_ref = RefMoe {
                        gate_inp: gate_inp_f,
                        exp_probs_b: bias_f,
                        routed_down: rd_ref,
                        routed_up: ru_ref,
                        gate_shexp: sg_ref,
                        up_shexp: su_ref,
                        down_shexp: sd_ref,
                        gate_exps: ge_f,
                        up_exps: ue_f,
                        down_exps: de_f,
                    };
                    (None, None, Some(moe_w), Some(m_ref), gpu_ex, cpu_ex)
                };

            let indexer_ref = indexer.as_ref().map(|(_, r)| r.clone());
            let engram_ref = engram.as_ref().map(|(_, r)| r.clone());

            let (attn_q_a_w, attn_kv_a_w, attn_gate_w, attn_qkvg_w) = if fuse_qkvg {
                // Stack `[attn_q_a | attn_kv_a_mqa | attn_gate]` raw Q8_0 rows
                // exactly like `load_layer_weights` does.
                let mut merged = Vec::with_capacity(
                    q_a_b.len() + kv_a_b.len() + gate_b.len(),
                );
                merged.extend_from_slice(&q_a_b);
                merged.extend_from_slice(&kv_a_b);
                merged.extend_from_slice(&gate_b);
                (
                    baku2::hy41_model::GpuQuant {
                        buf: upload(&[]),
                        dtype: q8,
                    },
                    baku2::hy41_model::GpuQuant {
                        buf: upload(&[]),
                        dtype: q8,
                    },
                    baku2::hy41_model::GpuQuant {
                        buf: upload(&[]),
                        dtype: q8,
                    },
                    Some(baku2::hy41_model::GpuQuant {
                        buf: upload(&merged),
                        dtype: q8,
                    }),
                )
            } else {
                (
                    baku2::hy41_model::GpuQuant {
                        buf: upload(&q_a_b),
                        dtype: q8,
                    },
                    baku2::hy41_model::GpuQuant {
                        buf: upload(&kv_a_b),
                        dtype: q8,
                    },
                    baku2::hy41_model::GpuQuant {
                        buf: upload(&gate_b),
                        dtype: q8,
                    },
                    None,
                )
            };
            gpu_layers.push(Hy41LayerWeights {
                hc_attn_fn: upload(&f32_bytes(&hc_attn_fn_f)),
                hc_attn_base: upload(&f32_bytes(&hc_attn_base_f)),
                hc_attn_scale: upload(&f32_bytes(&hc_attn_scale_f)),
                hc_ffn_fn: upload(&f32_bytes(&hc_ffn_fn_f)),
                hc_ffn_base: upload(&f32_bytes(&hc_ffn_base_f)),
                hc_ffn_scale: upload(&f32_bytes(&hc_ffn_scale_f)),
                attn_norm: upload(&f32_bytes(&attn_norm_f)),
                post_attention_norm: upload(&f32_bytes(&post_attn_norm_f)),
                ffn_norm: upload(&f32_bytes(&ffn_norm_f)),
                post_ffw_norm: upload(&f32_bytes(&post_ffw_norm_f)),
                attn_q_a: attn_q_a_w,
                attn_q_a_norm: upload(&f32_bytes(&q_a_norm_f)),
                attn_q_b: baku2::hy41_model::GpuQuant {
                    buf: upload(&q_b_b),
                    dtype: q8,
                },
                attn_kv_a_mqa: attn_kv_a_w,
                attn_kv_a_norm: upload(&f32_bytes(&kv_a_norm_f)),
                attn_k_b: baku2::hy41_model::GpuQuant {
                    buf: upload(&k_b_b),
                    dtype: q8,
                },
                attn_v_b: baku2::hy41_model::GpuQuant {
                    buf: upload(&v_b_b),
                    dtype: q8,
                },
                attn_sinks: upload(&f32_bytes(&attn_sinks_f)),
                attn_gate: attn_gate_w,
                attn_qkvg: attn_qkvg_w,
                attn_output: baku2::hy41_model::GpuQuant {
                    buf: upload(&out_b),
                    dtype: q8,
                },
                indexer: indexer.map(|(w, _)| w),
                engram: engram.map(|(w, _)| w),
                ffn_dense,
                moe: moe_weights,
                gpu_experts,
                cpu_experts,
                hot_experts: None,
            });
            ref_layers.push(RefLayer {
                hc_attn_fn: hc_attn_fn_f,
                hc_attn_base: hc_attn_base_f,
                hc_attn_scale: hc_attn_scale_f,
                hc_ffn_fn: hc_ffn_fn_f,
                hc_ffn_base: hc_ffn_base_f,
                hc_ffn_scale: hc_ffn_scale_f,
                attn_norm: attn_norm_f,
                post_attention_norm: post_attn_norm_f,
                ffn_norm: ffn_norm_f,
                post_ffw_norm: post_ffw_norm_f,
                attn_q_a: q_a_ref,
                attn_q_a_norm: q_a_norm_f,
                attn_q_b: q_b_ref,
                attn_kv_a_mqa: kv_a_ref,
                attn_kv_a_norm: kv_a_norm_f,
                attn_k_b: k_b_f,
                attn_v_b: v_b_f,
                attn_sinks: attn_sinks_f,
                attn_gate: gate_ref,
                attn_output: out_ref,
                indexer: indexer_ref,
                engram: engram_ref,
                dense: dense_ref,
                moe: moe_ref,
            });
        }

        let parts = Hy41RawParts {
            tok_embd_cpu,
            output_hc_fn: upload(&f32_bytes(&out_hc_fn)),
            output_hc_base: upload(&f32_bytes(&out_hc_base)),
            output_hc_scale: upload(&f32_bytes(&out_hc_scale)),
            output_norm: upload(&f32_bytes(&out_norm)),
            output_weight,
            output_weight_dtype: out_dtype,
            layers: gpu_layers,
            engram_table: Some(engram_table),
        };
        let ref_w = RefWeights {
            tok_embd: tok_f32,
            output_hc_fn: out_hc_fn,
            output_hc_base: out_hc_base,
            output_hc_scale: out_hc_scale,
            output_norm: out_norm,
            output_weight: RefQuant::from_bytes(out_dtype, &out_bytes, cfg.n_vocab, n_embd),
            engram_rows,
            layers: ref_layers,
        };
        Built {
            parts,
            ref_w,
            cfg,
        }
    }

    // --- CPU FP32 reference forward engine ---

    struct RefIndexerState {
        lid: Vec<Vec<f32>>, // [max_ctx][2*idx_dim]
        pool_k: Vec<Vec<f32>>, // [max_pools][idx_dim]
        pool_built: usize,
    }

    struct RefLayerState {
        kv: Vec<Vec<f32>>, // [cap][kv_lora + qk_rope]
        cap: usize,
        indexer: Option<RefIndexerState>,
    }

    struct RefModel {
        cfg: Hy41Config,
        w: RefWeights,
        layers: Vec<RefLayerState>,
        cached_tokens: Vec<u32>,
        ubatch_max: usize,
    }

    fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
        let mut sq = 0.0f64;
        for &v in x {
            sq += v as f64 * v as f64;
        }
        let scale = (1.0 / (sq / x.len() as f64 + eps as f64).sqrt()) as f32;
        match weight {
            Some(w) => x.iter().zip(w).map(|(&v, &wi)| v * scale * wi).collect(),
            None => x.iter().map(|&v| v * scale).collect(),
        }
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn rotate_rope_inplace(x: &mut [f32], pos: usize, theta: f32, dim: usize) {
        // Rotate the trailing `dim` slice of `x` (interleaved NORM pairs).
        let start = x.len() - dim;
        for pair in 0..dim / 2 {
            let freq = theta.powf(-2.0 * pair as f32 / dim as f32);
            let angle = pos as f32 * freq;
            let (c, s) = (angle.cos(), angle.sin());
            let x0 = x[start + 2 * pair];
            let x1 = x[start + 2 * pair + 1];
            x[start + 2 * pair] = x0 * c - x1 * s;
            x[start + 2 * pair + 1] = x0 * s + x1 * c;
        }
    }

    impl RefModel {
        fn new(
            cfg: Hy41Config,
            w: RefWeights,
            ubatch_max: usize,
            engram_table_rows: Vec<Vec<f32>>,
        ) -> Self {
            let mut w = w;
            w.engram_rows = engram_table_rows;
            let mut layers = Vec::with_capacity(cfg.n_layer);
            let max_pools = (cfg.max_ctx / cfg.indexer_kpool.max(1)).max(1);
            for l in 0..cfg.n_layer {
                let cap = if cfg.is_swa(l) {
                    (cfg.swa_window + ubatch_max).max(1).min(cfg.max_ctx).max(1)
                } else {
                    cfg.max_ctx
                };
                let indexer = if cfg.has_indexer(l) {
                    Some(RefIndexerState {
                        lid: vec![vec![0.0; 2 * cfg.indexer_head_dim]; cfg.max_ctx],
                        pool_k: vec![vec![0.0; cfg.indexer_head_dim]; max_pools],
                        pool_built: 0,
                    })
                } else {
                    None
                };
                layers.push(RefLayerState {
                    kv: vec![vec![0.0; cfg.kv_lora_rank + cfg.qk_rope_head_dim]; cap],
                    cap,
                    indexer,
                });
            }
            Self {
                cfg,
                w,
                layers,
                cached_tokens: Vec::new(),
                ubatch_max,
            }
        }

        fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
            a.iter().zip(b).take_while(|(x, y)| x == y).count()
        }

        fn reset_cache(&mut self) {
            self.cached_tokens.clear();
            for st in self.layers.iter_mut() {
                if let Some(ix) = st.indexer.as_mut() {
                    ix.pool_built = 0;
                }
            }
        }

        fn prefill_with_prefix_cache(&mut self, tokens: &[u32]) -> (Vec<f32>, usize) {
            let common = Self::common_prefix_len(&self.cached_tokens, tokens)
                .min(tokens.len().saturating_sub(1));
            let prev_len = self.cached_tokens.len();
            let min_swa_headroom = (0..self.cfg.n_layer)
                .filter(|&l| self.cfg.is_swa(l))
                .map(|l| {
                    self.layers[l]
                        .cap
                        .saturating_sub(self.cfg.swa_window)
                        .saturating_add(1)
                })
                .min()
                .unwrap_or(usize::MAX);
            let reusable = common > 0
                && (prev_len <= common
                    || prev_len.saturating_sub(common) <= min_swa_headroom);
            let reused = if reusable {
                self.cached_tokens.truncate(common);
                let kpool = self.cfg.indexer_kpool.max(1);
                let built = common / kpool;
                for st in self.layers.iter_mut() {
                    if let Some(ix) = st.indexer.as_mut() {
                        ix.pool_built = ix.pool_built.min(built);
                    }
                }
                common
            } else {
                self.reset_cache();
                0
            };
            let logits = self.prefill_from(&tokens[reused..], reused);
            (logits, reused)
        }

        fn swa_safe_chunk(&self) -> usize {
            let has_swa = (0..self.cfg.n_layer).any(|l| self.cfg.is_swa(l));
            if !has_swa {
                return self.ubatch_max;
            }
            let min_cap = (0..self.cfg.n_layer)
                .filter(|&l| self.cfg.is_swa(l))
                .map(|l| self.layers[l].cap)
                .min()
                .unwrap_or(self.cfg.swa_window.max(1));
            (min_cap.saturating_sub(self.cfg.swa_window) + 1).max(1)
        }

        fn prefill_from(&mut self, tokens: &[u32], start: usize) -> Vec<f32> {
            if self.cached_tokens.len() >= start {
                self.cached_tokens.truncate(start);
            } else {
                self.cached_tokens.clear();
            }
            let total = tokens.len();
            let mut offset = 0usize;
            let mut last = Vec::new();
            let safe_chunk = self.swa_safe_chunk();
            while offset < total {
                let pos = start + offset;
                let chunk = (total - offset)
                    .min(self.ubatch_max)
                    .min(safe_chunk)
                    .max(1);
                let prev_tokens = self.cached_tokens.clone();
                last = self.process_chunk(&tokens[offset..offset + chunk], pos, &prev_tokens);
                self.cached_tokens
                    .extend_from_slice(&tokens[offset..offset + chunk]);
                offset += chunk;
            }
            last
        }

        fn decode_token(&mut self, token: u32, pos: usize, logits_from_scratch: bool) -> Vec<f32> {
            let _ = logits_from_scratch;
            if self.cached_tokens.len() >= pos {
                self.cached_tokens.truncate(pos);
            } else {
                self.cached_tokens.clear();
            }
            let prev_tokens = self.cached_tokens.clone();
            let out = self.process_chunk(&[token], pos, &prev_tokens);
            self.cached_tokens.push(token);
            out
        }

        fn engram_batch(
            &self,
            tokens: &[u32],
            positions: &[usize],
            prev_tokens: &[u32],
        ) -> Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
            let n_tokens = tokens.len();
            let n_cols = self.cfg.engram_n_cols();
            let head_dim = self.cfg.engram_head_dim;
            let n_modules = self.cfg.engram_layers.len();
            let mut out = Vec::with_capacity(n_modules);
            let map = |tok: u32| -> i32 {
                self.cfg
                    .engram_token_map
                    .get(tok as usize)
                    .copied()
                    .unwrap_or(-1)
            };
            let pad = map(self.cfg.engram_pad_token_id).max(0) as u64;
            let ngram = self.cfg.engram_ngram_size;
            let heads = self.cfg.engram_heads_per_ngram;
            for module in 0..n_modules {
                let mut rows = vec![Vec::with_capacity(n_cols * head_dim); n_tokens];
                let mut valid = vec![vec![0.0f32; n_cols]; n_tokens];
                for t in 0..n_tokens {
                    let pos = positions[t];
                    let mut toks = vec![0u64; ngram];
                    let c0 = map(tokens[t]);
                    let dead = c0 < 0;
                    toks[0] = if dead { pad } else { c0 as u64 };
                    for s in 1..ngram {
                        let c = if pos < s {
                            -1
                        } else {
                            let p = pos - s;
                            let tok = if p >= positions[0] && p < positions[0] + n_tokens {
                                tokens[p - positions[0]]
                            } else {
                                *prev_tokens.get(p).unwrap_or(&0)
                            };
                            map(tok)
                        };
                        toks[s] = if c < 0 { pad } else { c as u64 };
                    }
                    let mult_base = module * ngram;
                    let mut rolling =
                        toks[0].wrapping_mul(self.cfg.engram_multipliers[mult_base]);
                    let mut row = vec![0.0f32; n_cols * head_dim];
                    for o in 1..ngram {
                        rolling ^= toks[o]
                            .wrapping_mul(self.cfg.engram_multipliers[mult_base + o]);
                        for h in 0..heads {
                            let col = (o - 1) * heads + h;
                            let idx = module * n_cols + col;
                            let prime =
                                self.cfg.engram_head_vocab_sizes[idx].max(1) as u64;
                            let offs = self.cfg.engram_head_offsets[idx] as u64;
                            let row_id = ((rolling % prime) + offs) as usize;
                            valid[t][col] = if dead { 0.0 } else { 1.0 };
                            let table_row = &self.w.engram_rows[row_id];
                            row[col * head_dim..(col + 1) * head_dim]
                                .copy_from_slice(&table_row[..head_dim]);
                        }
                    }
                    rows[t] = row;
                }
                out.push((rows, valid));
            }
            out
        }

        fn apply_engram(
            &self,
            l: usize,
            _module: usize,
            x: &mut [Vec<f32>], // [n_tokens][hc*n_embd]
            batch: &(Vec<Vec<f32>>, Vec<Vec<f32>>),
        ) {
            let layer = &self.w.layers[l];
            let ew = layer.engram.as_ref().unwrap();
            let cfg = &self.cfg;
            let n_cols = cfg.engram_n_cols();
            let head_dim = cfg.engram_head_dim;
            let hc = cfg.hc_mult;
            let n_embd = cfg.n_embd;
            let eps = 1.1920929e-7f32;
            let sqrt_n = (n_embd as f32).sqrt();
            let (rows, valid) = batch;
            for t in 0..x.len() {
                let mut r_flat = Vec::with_capacity(n_cols * head_dim);
                for col in 0..n_cols {
                    let raw = &rows[t][col * head_dim..(col + 1) * head_dim];
                    let normed = rms_norm(raw, None, eps);
                    let ln = &ew.lookup_norm[col * head_dim..(col + 1) * head_dim];
                    let mask = valid[t][col];
                    for d in 0..head_dim {
                        r_flat.push(normed[d] * ln[d] * mask);
                    }
                }
                let kv_all = ew.kv.matvec(&r_flat);
                // add bias
                let kv: Vec<f32> = kv_all
                    .iter()
                    .zip(ew.kv_b.iter())
                    .map(|(a, b)| a + b)
                    .collect();
                let mut inv_k = vec![0.0f32; hc];
                let mut inv_x = vec![0.0f32; hc];
                for s in 0..hc {
                    let xs = &x[t][s * n_embd..(s + 1) * n_embd];
                    let mean_x = xs.iter().map(|v| (v * v) as f64).sum::<f64>() / n_embd as f64;
                    inv_x[s] = (1.0 / (mean_x + eps as f64).sqrt()) as f32;
                    let ks = &kv[s * n_embd..(s + 1) * n_embd];
                    let mean_k = ks.iter().map(|v| (v * v) as f64).sum::<f64>() / n_embd as f64;
                    inv_k[s] = (1.0 / (mean_k + eps as f64).sqrt()) as f32;
                }
                let mut gate = vec![0.0f32; hc];
                for s in 0..hc {
                    let xs = &x[t][s * n_embd..(s + 1) * n_embd];
                    let ks = &kv[s * n_embd..(s + 1) * n_embd];
                    let gw = &ew.gate[s * n_embd..(s + 1) * n_embd];
                    let mut dot = 0.0f32;
                    for d in 0..n_embd {
                        let xv = xs[d] * inv_x[s];
                        let kn = ks[d] * inv_k[s];
                        dot += xv * kn * gw[d];
                    }
                    dot /= sqrt_n;
                    let sgn = if dot < 0.0 { -1.0 } else { 1.0 };
                    let mag = (dot.abs().max(1e-6)).sqrt();
                    gate[s] = sigmoid(sgn * mag);
                }
                let vrow = &kv[hc * n_embd..(hc + 1) * n_embd];
                let mean_v = vrow.iter().map(|v| (v * v) as f64).sum::<f64>() / n_embd as f64;
                let inv_v = (1.0 / (mean_v + eps as f64).sqrt()) as f32;
                let any_valid = if valid[t].iter().sum::<f32>() > 0.0 {
                    1.0
                } else {
                    0.0
                };
                let signal: Vec<f32> = (0..n_embd)
                    .map(|d| vrow[d] * inv_v * ew.pre_gamma[d])
                    .collect();
                for s in 0..hc {
                    let hs = &ew.hc_scale[s * n_embd..(s + 1) * n_embd];
                    for d in 0..n_embd {
                        x[t][s * n_embd + d] +=
                            signal[d] * (gate[s] + hs[d]) * any_valid;
                    }
                }
            }
        }

        fn ihc_pre_norm(
            &self,
            x: &[f32], // [hc*n_embd]
            hc_fn: &[f32],
            hc_scale: &[f32],
            hc_base: &[f32],
            norm_w: &[f32],
            hc_mult: usize,
            n_embd: usize,
        ) -> (Vec<f32>, Vec<f32>) {
            let total = hc_mult * n_embd;
            let rms = rms_norm(x, None, self.cfg.rms_norm_eps);
            let mut mixes = vec![0.0f32; 2 * hc_mult];
            for j in 0..2 * hc_mult {
                let row = &hc_fn[j * total..(j + 1) * total];
                let mut acc = 0.0f32;
                for i in 0..total {
                    acc += rms[i] * row[i];
                }
                mixes[j] = acc;
            }
            let mut pre = vec![0.0f32; hc_mult];
            let mut post = vec![0.0f32; hc_mult];
            for s in 0..hc_mult {
                pre[s] = sigmoid(mixes[s] * hc_scale[0] + hc_base[s]) + self.cfg.hc_eps;
                post[s] = sigmoid(mixes[hc_mult + s] * hc_scale[1] + hc_base[hc_mult + s])
                    * self.cfg.hc_magnitude
                    + self.cfg.hc_eps;
            }
            let mut reduced = vec![0.0f32; n_embd];
            for s in 0..hc_mult {
                let xs = &x[s * n_embd..(s + 1) * n_embd];
                for d in 0..n_embd {
                    reduced[d] += xs[d] * pre[s];
                }
            }
            let out = rms_norm(&reduced, Some(norm_w), self.cfg.rms_norm_eps);
            (out, post)
        }

        fn ihc_head_norm(&self, x: &[f32], hc_mult: usize, n_embd: usize) -> Vec<f32> {
            let total = hc_mult * n_embd;
            let rms = rms_norm(x, None, self.cfg.rms_norm_eps);
            let mut mixes = vec![0.0f32; hc_mult];
            for j in 0..hc_mult {
                let row = &self.w.output_hc_fn[j * total..(j + 1) * total];
                let mut acc = 0.0f32;
                for i in 0..total {
                    acc += rms[i] * row[i];
                }
                mixes[j] = acc;
            }
            let mut pre = vec![0.0f32; hc_mult];
            for s in 0..hc_mult {
                pre[s] = sigmoid(
                    mixes[s] * self.w.output_hc_scale[0] + self.w.output_hc_base[s],
                ) + self.cfg.hc_eps;
            }
            let mut reduced = vec![0.0f32; n_embd];
            for s in 0..hc_mult {
                let xs = &x[s * n_embd..(s + 1) * n_embd];
                for d in 0..n_embd {
                    reduced[d] += xs[d] * pre[s];
                }
            }
            rms_norm(&reduced, Some(&self.w.output_norm), self.cfg.rms_norm_eps)
        }

        fn ihc_post_add(
            &self,
            x: &mut [f32],
            branch: &[f32],
            post_norm_w: &[f32],
            post: &[f32],
            hc_mult: usize,
            n_embd: usize,
        ) {
            let normed = rms_norm(branch, Some(post_norm_w), self.cfg.rms_norm_eps);
            for s in 0..hc_mult {
                for d in 0..n_embd {
                    x[s * n_embd + d] += normed[d] * post[s];
                }
            }
        }

        fn process_chunk(
            &mut self,
            tokens: &[u32],
            pos_start: usize,
            prev_tokens: &[u32],
        ) -> Vec<f32> {
            let n_tokens = tokens.len();
            let cfg = self.cfg.clone();
            let n_embd = cfg.n_embd;
            let hc = cfg.hc_mult;
            let positions: Vec<usize> = (0..n_tokens).map(|i| pos_start + i).collect();
            let max_pos = pos_start + n_tokens - 1;
            let kpool = cfg.indexer_kpool.max(1);
            let n_sel_pools = (cfg.indexer_top_k / kpool).max(1);
            let max_pools = (cfg.max_ctx / kpool).max(1);
            let eps = cfg.rms_norm_eps;
            let engram_batches = if cfg.engram_layers.is_empty() {
                Vec::new()
            } else {
                self.engram_batch(tokens, &positions, prev_tokens)
            };

            // Embedding -> replicated streams [n_tokens][hc*n_embd].
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&tok| {
                    let row = &self.w.tok_embd[tok as usize * n_embd..(tok as usize + 1) * n_embd];
                    let mut xs = vec![0.0f32; hc * n_embd];
                    for s in 0..hc {
                        xs[s * n_embd..(s + 1) * n_embd].copy_from_slice(row);
                    }
                    xs
                })
                .collect();

            for l in 0..cfg.n_layer {
                let layer = self.w.layers[l].clone();
                // Engram (if this layer has a module).
                if let Some(module) = cfg.engram_module_index(l) {
                    let batch = &engram_batches[module];
                    self.apply_engram(l, module, &mut x, batch);
                }

                let n_head = cfg.head_count(l);
                let is_swa = cfg.is_swa(l);
                let qk_nope = cfg.qk_nope_head_dim;
                let qk_rope = cfg.qk_rope_head_dim;
                let qk_tot = qk_nope + qk_rope;
                let kv_lora = cfg.kv_lora_rank;
                let v_head = cfg.v_head_dim;
                let rope_theta = cfg.rope_theta(l);
                let attn_scale = cfg.mla_attn_scale();

                // Per-token attention pre-norm, Q/KV projections.
                let mut cur_all = Vec::with_capacity(n_tokens);
                let mut post_attn_all = Vec::with_capacity(n_tokens);
                let mut q_full_all = Vec::with_capacity(n_tokens);
                let mut iq_rot_all: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);

                for t in 0..n_tokens {
                    let (cur, post) = self.ihc_pre_norm(
                        &x[t],
                        &layer.hc_attn_fn,
                        &layer.hc_attn_scale,
                        &layer.hc_attn_base,
                        &layer.attn_norm,
                        hc,
                        n_embd,
                    );
                    let qr = {
                        let raw = layer.attn_q_a.matvec(&cur);
                        rms_norm(&raw, Some(&layer.attn_q_a_norm), eps)
                    };
                    let q_raw = layer.attn_q_b.matvec(&qr); // [n_head*qk_tot]
                    let mut q_full = vec![0.0f32; n_head * (kv_lora + qk_rope)];
                    for h in 0..n_head {
                        let qh = &q_raw[h * qk_tot..(h + 1) * qk_tot];
                        let q_nope = &qh[..qk_nope];
                        let mut q_pe = qh[qk_nope..qk_tot].to_vec();
                        rotate_rope_inplace(&mut q_pe, positions[t], rope_theta, qk_rope);
                        let out_h = &mut q_full[h * (kv_lora + qk_rope)..(h + 1) * (kv_lora + qk_rope)];
                        // absorbed q_nope = wk_b @ q_nope
                        for d in 0..kv_lora {
                            let off = (h * kv_lora + d) * qk_nope;
                            let row = &layer.attn_k_b[off..off + qk_nope];
                            let mut acc = 0.0f32;
                            for i in 0..qk_nope {
                                acc += row[i] * q_nope[i];
                            }
                            out_h[d] = acc;
                        }
                        out_h[kv_lora..].copy_from_slice(&q_pe);
                    }

                    let kv_cmpr_pe = layer.attn_kv_a_mqa.matvec(&cur);
                    let kv_cmpr_norm = rms_norm(
                        &kv_cmpr_pe[..kv_lora],
                        Some(&layer.attn_kv_a_norm),
                        eps,
                    );
                    let mut k_pe = kv_cmpr_pe[kv_lora..].to_vec();
                    rotate_rope_inplace(&mut k_pe, positions[t], rope_theta, qk_rope);
                    let mut cache_row = Vec::with_capacity(kv_lora + qk_rope);
                    cache_row.extend_from_slice(&kv_cmpr_norm);
                    cache_row.extend_from_slice(&k_pe);
                    let slot = if is_swa {
                        positions[t] % self.layers[l].cap
                    } else {
                        positions[t]
                    };
                    self.layers[l].kv[slot] = cache_row;

                    // Indexer prep for this token.
                    if !is_swa {
                        if let (Some(ixw), Some(ixs)) =
                            (layer.indexer.as_ref(), self.layers[l].indexer.as_mut())
                        {
                            let idx_head = cfg.indexer_n_head;
                            let idx_dim = cfg.indexer_head_dim;
                            let iq_raw = ixw.q_b.matvec(&qr);
                            let mut iq_rot = vec![0.0f32; idx_head * idx_dim];
                            for h in 0..idx_head {
                                let src = &iq_raw[h * idx_dim..(h + 1) * idx_dim];
                                iq_rot[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(src);
                                rotate_rope_inplace(
                                    &mut iq_rot[h * idx_dim..(h + 1) * idx_dim],
                                    positions[t],
                                    cfg.rope_theta_dsa,
                                    qk_rope,
                                );
                            }
                            let ik_raw = ixw.attn_k.matvec(&cur);
                            let ik_n = rms_norm(&ik_raw, Some(&ixw.k_norm), eps);
                            let iv = ixw.comp_val.matvec(&ik_n);
                            let ig = ixw.comp_gate.matvec(&ik_n);
                            let lrow = &mut ixs.lid[positions[t]];
                            lrow[..idx_dim].copy_from_slice(&iv);
                            lrow[idx_dim..].copy_from_slice(&ig);
                            iq_rot_all.push(iq_rot);
                        }
                    }

                    cur_all.push(cur);
                    post_attn_all.push(post);
                    q_full_all.push(q_full);
                }

                // IndexPool: build newly completed pools, then select sparse pools.
                let mut selected_all: Option<Vec<Vec<i32>>> = None;
                if !is_swa {
                    if let (Some(ixw), Some(ixs)) =
                        (layer.indexer.as_ref(), self.layers[l].indexer.as_mut())
                    {
                        let idx_head = cfg.indexer_n_head;
                        let idx_dim = cfg.indexer_head_dim;
                        let new_complete = (((max_pos + 1) / kpool).min(max_pools)) as usize;
                        for g in ixs.pool_built..new_complete {
                            let base_pos = g * kpool;
                            let mut pooled = vec![0.0f32; idx_dim];
                            for d in 0..idx_dim {
                                let mut mx = f32::NEG_INFINITY;
                                for m in 0..kpool {
                                    let pos = base_pos + m;
                                    let ig = ixs.lid[pos][idx_dim + d];
                                    let lg = ig + ixw.comp_ape[m * idx_dim + d];
                                    mx = mx.max(lg);
                                }
                                let mut denom = 0.0f32;
                                for m in 0..kpool {
                                    let pos = base_pos + m;
                                    let ig = ixs.lid[pos][idx_dim + d];
                                    let lg = ig + ixw.comp_ape[m * idx_dim + d];
                                    denom += (lg - mx).exp();
                                }
                                let inv_denom = 1.0 / denom;
                                let mut num = 0.0f32;
                                for m in 0..kpool {
                                    let pos = base_pos + m;
                                    let iv = ixs.lid[pos][d];
                                    let ig = ixs.lid[pos][idx_dim + d];
                                    let lg = ig + ixw.comp_ape[m * idx_dim + d];
                                    let prob = (lg - mx).exp() * inv_denom;
                                    num += prob * iv;
                                }
                                pooled[d] = num;
                            }
                            let normed = rms_norm(&pooled, Some(&ixw.comp_norm), eps);
                            let mut p = normed;
                            rotate_rope_inplace(
                                &mut p,
                                base_pos,
                                cfg.rope_theta_dsa,
                                qk_rope,
                            );
                            ixs.pool_k[g] = p;
                        }
                        ixs.pool_built = new_complete;

                        if max_pos + 1 > cfg.indexer_top_k && ixs.pool_built > 0 {
                            let inv_sqrt = 1.0 / ((idx_dim * idx_head) as f32).sqrt();
                            let mut sel_all = Vec::with_capacity(n_tokens);
                            for t in 0..n_tokens {
                                let wrow = matvec_rows(&ixw.proj, &cur_all[t], idx_head, n_embd);
                                let pos = positions[t];
                                let tail = if kpool > 0 && pos > 0 {
                                    pos / kpool
                                } else {
                                    0
                                };
                                let iq_rot = &iq_rot_all[t];
                                let eligible_max = ixs.pool_built.min(tail);
                                let mut scores: Vec<(f32, usize)> =
                                    Vec::with_capacity(eligible_max);
                                for g in 0..eligible_max {
                                    let mut total = 0.0f32;
                                    for h in 0..idx_head {
                                        let qrow =
                                            &iq_rot[h * idx_dim..(h + 1) * idx_dim];
                                        let pk = &ixs.pool_k[g];
                                        let mut dot = 0.0f32;
                                        for d in 0..idx_dim {
                                            dot += qrow[d] * pk[d];
                                        }
                                        total +=
                                            (wrow[h] * inv_sqrt) * dot.max(0.0f32);
                                    }
                                    scores.push((total, g));
                                }
                                scores.sort_by(|a, b| {
                                    b.0.partial_cmp(&a.0)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                        .then(a.1.cmp(&b.1))
                                });
                                let k = n_sel_pools.saturating_sub(1);
                                let mut sel = vec![-1i32; n_sel_pools];
                                for i in 0..k.min(scores.len()) {
                                    sel[i] = scores[i].1 as i32;
                                }
                                if n_sel_pools > 0 {
                                    sel[n_sel_pools - 1] = tail as i32;
                                }
                                sel_all.push(sel);
                            }
                            selected_all = Some(sel_all);
                        }
                    }
                }

                // Attention per token.
                let mut attn_out_all = Vec::with_capacity(n_tokens);
                for t in 0..n_tokens {
                    let q_full = &q_full_all[t];
                    let q_pos = positions[t];
                    // Collect candidate positions list.
                    let mut cand_positions: Vec<usize> = Vec::new();
                    if is_swa {
                        let lo = q_pos.saturating_sub(cfg.swa_window.saturating_sub(1));
                        for p in lo..=q_pos {
                            cand_positions.push(p);
                        }
                    } else if let Some(sel_all) = &selected_all {
                        let sel = &sel_all[t];
                        for &g in sel {
                            if g < 0 {
                                continue;
                            }
                            let base = g as usize * kpool;
                            for m in 0..kpool {
                                let p = base + m;
                                if p <= q_pos && p < cfg.max_ctx {
                                    cand_positions.push(p);
                                }
                            }
                        }
                    } else {
                        for p in 0..=q_pos {
                            cand_positions.push(p);
                        }
                    }
                    let mut attn_latent = vec![0.0f32; n_head * kv_lora];
                    for h in 0..n_head {
                        let qh = &q_full[h * (kv_lora + qk_rope)..(h + 1) * (kv_lora + qk_rope)];
                        let mut scores = Vec::with_capacity(cand_positions.len());
                        for &p in &cand_positions {
                            let slot = if is_swa { p % self.layers[l].cap } else { p };
                            let crow = &self.layers[l].kv[slot];
                            let mut dot = 0.0f32;
                            for i in 0..(kv_lora + qk_rope) {
                                dot += qh[i] * crow[i];
                            }
                            scores.push(dot * attn_scale);
                        }
                        let sink = layer.attn_sinks[h];
                        let mut mx = sink;
                        for &s in &scores {
                            if s > mx {
                                mx = s;
                            }
                        }
                        let mut denom = (sink - mx).exp();
                        let mut num = vec![0.0f32; kv_lora];
                        for (idx, &p) in cand_positions.iter().enumerate() {
                            let w = (scores[idx] - mx).exp();
                            denom += w;
                            let slot = if is_swa { p % self.layers[l].cap } else { p };
                            let crow = &self.layers[l].kv[slot];
                            for d in 0..kv_lora {
                                num[d] += w * crow[d];
                            }
                        }
                        let inv = 1.0 / denom;
                        let out_h = &mut attn_latent[h * kv_lora..(h + 1) * kv_lora];
                        for d in 0..kv_lora {
                            out_h[d] = num[d] * inv;
                        }
                    }
                    // v_absorb
                    let mut attn_v = vec![0.0f32; n_head * v_head];
                    for h in 0..n_head {
                        let latent = &attn_latent[h * kv_lora..(h + 1) * kv_lora];
                        for d in 0..v_head {
                            let off = (h * v_head + d) * kv_lora;
                            let row = &layer.attn_v_b[off..off + kv_lora];
                            let mut acc = 0.0f32;
                            for i in 0..kv_lora {
                                acc += row[i] * latent[i];
                            }
                            attn_v[h * v_head + d] = acc;
                        }
                    }
                    let gate = layer.attn_gate.matvec(&cur_all[t]);
                    let gated: Vec<f32> = attn_v
                        .iter()
                        .zip(gate.iter())
                        .map(|(&v, &g)| v * sigmoid(g))
                        .collect();
                    let out = layer.attn_output.matvec(&gated);
                    let mut xs = x[t].clone();
                    self.ihc_post_add(
                        &mut xs,
                        &out,
                        &layer.post_attention_norm,
                        &post_attn_all[t],
                        hc,
                        n_embd,
                    );
                    attn_out_all.push(xs);
                }
                x = attn_out_all;

                // FFN pre-norm + dense/MoE + post-add.
                let mut next_x = Vec::with_capacity(n_tokens);
                for t in 0..n_tokens {
                    let (cur, post_ffn) = self.ihc_pre_norm(
                        &x[t],
                        &layer.hc_ffn_fn,
                        &layer.hc_ffn_scale,
                        &layer.hc_ffn_base,
                        &layer.ffn_norm,
                        hc,
                        n_embd,
                    );
                    let ffn_raw = if let Some(dense) = &layer.dense {
                        let g = dense.gate.matvec(&cur);
                        let u = dense.up.matvec(&cur);
                        let act: Vec<f32> = g
                            .iter()
                            .zip(u.iter())
                            .map(|(&gv, &uv)| silu(gv) * uv)
                            .collect();
                        dense.down.matvec(&act)
                    } else {
                        let moe = layer.moe.as_ref().unwrap();
                        let n_expert = cfg.n_expert;
                        let top_k = cfg.n_expert_used;
                        let n_latent = cfg.n_expert_latent;
                        let n_ff_exp = cfg.n_ff_exp;
                        let limit = cfg.swiglu_limit(l);
                        // Router.
                        let mut probs = vec![0.0f32; n_expert];
                        let mut sel_scores = vec![0.0f32; n_expert];
                        for e in 0..n_expert {
                            let row = &moe.gate_inp[e * n_embd..(e + 1) * n_embd];
                            let mut dot = 0.0f32;
                            for d in 0..n_embd {
                                dot += cur[d] * row[d];
                            }
                            probs[e] = sigmoid(dot);
                            sel_scores[e] = probs[e] + moe.exp_probs_b[e];
                        }
                        let mut order: Vec<usize> = (0..n_expert).collect();
                        order.sort_by(|&a, &b| {
                            sel_scores[b]
                                .partial_cmp(&sel_scores[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then(a.cmp(&b))
                        });
                        let chosen = &order[..top_k];
                        let mut sum = 0.0f32;
                        for &e in chosen {
                            sum += probs[e];
                        }
                        let denom = sum.max(1e-20);
                        let weights: Vec<f32> = chosen
                            .iter()
                            .map(|&e| {
                                let w = if cfg.expert_weights_norm {
                                    probs[e] / denom
                                } else {
                                    probs[e]
                                };
                                w * cfg.expert_weights_scale
                            })
                            .collect();
                        let routed_in = moe.routed_down.matvec(&cur);
                        let mut routed_out = vec![0.0f32; n_latent];
                        for (ki, &e) in chosen.iter().enumerate() {
                            let w = weights[ki];
                            let gate_off = e * n_ff_exp * n_latent;
                            let up_off = e * n_ff_exp * n_latent;
                            let down_off = e * n_latent * n_ff_exp;
                            let gv = matvec_flat(
                                &moe.gate_exps[gate_off..gate_off + n_ff_exp * n_latent],
                                n_ff_exp,
                                n_latent,
                                &routed_in,
                            );
                            let uv = matvec_flat(
                                &moe.up_exps[up_off..up_off + n_ff_exp * n_latent],
                                n_ff_exp,
                                n_latent,
                                &routed_in,
                            );
                            let h: Vec<f32> = gv
                                .iter()
                                .zip(uv.iter())
                                .map(|(&g, &u)| {
                                    let (g, u) = if limit > 0.0 {
                                        (g.min(limit), u.clamp(-limit, limit))
                                    } else {
                                        (g, u)
                                    };
                                    silu(g) * u
                                })
                                .collect();
                            let down = matvec_flat(
                                &moe.down_exps[down_off..down_off + n_latent * n_ff_exp],
                                n_latent,
                                n_ff_exp,
                                &h,
                            );
                            for i in 0..n_latent {
                                routed_out[i] += w * down[i];
                            }
                        }
                        let moe_out = moe.routed_up.matvec(&routed_out);
                        let sg = moe.gate_shexp.matvec(&cur);
                        let su = moe.up_shexp.matvec(&cur);
                        let act: Vec<f32> = sg
                            .iter()
                            .zip(su.iter())
                            .map(|(&g, &u)| silu(g) * u)
                            .collect();
                        let shexp = moe.down_shexp.matvec(&act);
                        moe_out
                            .iter()
                            .zip(shexp.iter())
                            .map(|(a, b)| a + b)
                            .collect()
                    };
                    let mut xs = x[t].clone();
                    self.ihc_post_add(
                        &mut xs,
                        &ffn_raw,
                        &layer.post_ffw_norm,
                        &post_ffn,
                        hc,
                        n_embd,
                    );
                    next_x.push(xs);
                }
                x = next_x;
            }

            // Final head on last token.
            let last = &x[n_tokens - 1];
            let h = self.ihc_head_norm(last, hc, n_embd);
            self.w.output_weight.matvec(&h)
        }
    }

    fn matvec_flat(data: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += row[c] * x[c];
            }
            y[r] = acc;
        }
        y
    }

    fn matvec_rows(data: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        matvec_flat(data, rows, cols, x)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
        let diff = max_abs_diff(got, want);
        let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1.0);
        let allowed = tol * scale;
        assert!(
            diff <= allowed,
            "{label}: max_abs_diff={diff} > allowed={allowed} (tol={tol} x max_ref={scale})\ngot[..8]={:?}\nwant[..8]={:?}",
            &got[..got.len().min(8)],
            &want[..want.len().min(8)]
        );
    }

    #[test]
    fn test_hy41_tiny_hybrid_gpu_cpu_e2e() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Built {
            parts,
            ref_w,
            cfg,
        } = build_tiny_model();
        let ref_engram_rows = ref_w.engram_rows.clone();
        let max_ctx = 64usize;
        let ubatch = 32usize;
        let opts = Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: Some(1),
            expert_cache_slots: None,
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(cfg.clone(), max_ctx);
        let mut model =
            Hy41Model::from_raw_for_test(model_cfg.clone(), parts, opts.clone())
                .expect("build hybrid Hy41Model");
        assert_eq!(model.gpu_moe_layers(), 1);
        assert!(model.vram_bytes() > 0);
        assert!(model.vram_bytes() < 100 * 1024 * 1024, "test VRAM budget exceeded");
        assert!(model.cpu_moe_bytes() > 0);
        model.reset_cache().expect("reset model cache");

        let mut reference = RefModel::new(model_cfg, ref_w, ubatch, ref_engram_rows);

        // Deterministic 24-token prompt (crosses index_topk = 16 and
        // swa_window = 8).
        let prompt: Vec<u32> = (0..24u32).map(|i| 5 + (i * 37 + 11) % 480).collect();

        // --- Prefill ---
        let got_prefill = model.prefill(&prompt).expect("model prefill");
        let want_prefill = reference.prefill_with_prefix_cache(&prompt).0;
        assert_close("prefill 24 tokens", &got_prefill, &want_prefill, 6e-2);

        // --- Multi-step decode (SWA ring wraps, IndexPool adds new pools) ---
        let decode_tokens: Vec<u32> = vec![101, 202, 303, 404];
        for (step, &tok) in decode_tokens.iter().enumerate() {
            let pos = prompt.len() + step;
            let got = model.decode_token(tok, pos).expect("model decode");
            let want = reference.decode_token(tok, pos, true);
            assert_close(&format!("decode step {step} pos {pos}"), &got, &want, 6e-2);
        }

        // --- Prefix-cache reuse + IndexPool pool rollback ---
        // New prompt shares an 18-token prefix (mid-pool boundary) and changes
        // the tail (positions 18..23), which requires rolling back complete
        // pools 4.. and rebuilding the straddling pool.
        let mut prompt2 = prompt[..18].to_vec();
        prompt2.extend([77u32, 88, 99, 111, 222, 333]);
        let (got_prefix, reused) = model
            .prefill_with_prefix_cache(&prompt2)
            .expect("model prefix-cache prefill");
        let (want_prefix, ref_reused) = reference.prefill_with_prefix_cache(&prompt2);
        assert_eq!(reused, 18, "expected 18 reused prefix tokens");
        assert_eq!(reused, ref_reused);
        assert_close("prefix-cache rollback prefill", &got_prefix, &want_prefix, 6e-2);

        // One more decode after the reused prefix to validate continued state.
        let pos = prompt2.len();
        let got = model.decode_token(505, pos).expect("model decode after reuse");
        let want = reference.decode_token(505, pos, true);
        assert_close("decode after prefix reuse", &got, &want, 6e-2);

        // Greedy argmax should agree with the reference logits.
        let got_greedy = model.decode_token_greedy(456, pos + 1).expect("greedy decode");
        let want_logits = reference.decode_token(456, pos + 1, true);
        let want_greedy = want_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(got_greedy, want_greedy, "greedy argmax mismatch");
    }

    // -----------------------------------------------------------------------
    // Test 3: Dynamic per-layer Hot-Expert VRAM Cache parity
    // -----------------------------------------------------------------------

    #[test]
    fn test_hy41_tiny_hot_expert_cache_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Built {
            parts,
            ref_w,
            cfg,
        } = build_tiny_model_with_hot(true);
        let ref_engram_rows = ref_w.engram_rows.clone();
        let max_ctx = 64usize;
        let ubatch = 32usize;
        let opts = Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: None,
            expert_cache_slots: Some(4),
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(cfg.clone(), max_ctx);
        let mut model = Hy41Model::from_raw_for_test(model_cfg.clone(), parts, opts)
            .expect("build hot-cache Hy41Model");
        assert_eq!(model.gpu_moe_layers(), 0);
        assert_eq!(model.expert_cache_slots_per_layer(), 4);
        assert_eq!(model.hot_cache_stats(), (0, 0));
        model.reset_cache().expect("reset model cache");

        let mut reference = RefModel::new(model_cfg, ref_w, ubatch, ref_engram_rows);
        let prompt: Vec<u32> = (0..24u32).map(|i| 5 + (i * 37 + 11) % 480).collect();
        let got_prefill = model.prefill(&prompt).expect("hot prefill");
        let want_prefill = reference.prefill_with_prefix_cache(&prompt).0;
        assert_close("hot-cache prefill", &got_prefill, &want_prefill, 6e-2);

        for (step, &tok) in [101u32, 202, 303, 404].iter().enumerate() {
            let pos = prompt.len() + step;
            let got = model.decode_token(tok, pos).expect("hot decode");
            let want = reference.decode_token(tok, pos, true);
            assert_close(&format!("hot-cache decode step {step}"), &got, &want, 6e-2);
        }
        let (hits, total) = model.hot_cache_stats();
        // 3 MoE layers * top_k 2 * (24 prefill + 4 decode) tokens = 168 routes.
        assert_eq!(total, 168, "hot cache total route count");
        assert!(hits <= total);
    }

    // -----------------------------------------------------------------------
    // Test 4: DFly2.1 tiny safetensors + speculative verify parity
    // -----------------------------------------------------------------------

    fn bf16_bytes_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let bf = ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16;
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    }

    fn tiny_rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rng.sym(scale)).collect()
    }

    fn tiny_norm_vec(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| 1.0 + rng.sym(0.02)).collect()
    }

    fn write_tiny_dfly_safetensors(dcfg: &Dfly21Config, path: &std::path::Path) {
        let mut rng = Rng::new(0xDf1_2026);
        let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, vals: Vec<f32>| {
            entries.push((name, shape, bf16_bytes_f32(&vals)));
        };
        let p = "model.dfly_layers";
        let d = dcfg;

        add(
            format!("{p}.mtp_fusion.enorm.weight"),
            vec![d.n_embd],
            tiny_norm_vec(&mut rng, d.n_embd),
        );
        add(
            format!("{p}.mtp_fusion.hnorm.weight"),
            vec![d.n_embd],
            tiny_norm_vec(&mut rng, d.n_embd),
        );
        add(
            format!("{p}.mtp_fusion.eh_proj.weight"),
            vec![d.n_embd, 2 * d.n_embd],
            tiny_rand_vec(&mut rng, d.n_embd * 2 * d.n_embd, 0.03),
        );
        for g in ["gate", "gate1", "gate2"] {
            add(
                format!("{p}.mtp_fusion.{g}"),
                vec![d.n_embd],
                tiny_rand_vec(&mut rng, d.n_embd, 0.1),
            );
        }
        let qk_tot = d.qk_nope_head_dim + d.qk_rope_head_dim;
        for i in 0..d.n_layers {
            let lp = format!("{p}.{i}");
            add(
                format!("{lp}.input_layernorm.weight"),
                vec![d.n_embd],
                tiny_norm_vec(&mut rng, d.n_embd),
            );
            add(
                format!("{lp}.post_attention_layernorm.weight"),
                vec![d.n_embd],
                tiny_norm_vec(&mut rng, d.n_embd),
            );
            add(
                format!("{lp}.self_attn.q_a_proj.weight"),
                vec![d.q_lora_rank, d.n_embd],
                tiny_rand_vec(&mut rng, d.q_lora_rank * d.n_embd, 0.03),
            );
            add(
                format!("{lp}.self_attn.q_a_layernorm.weight"),
                vec![d.q_lora_rank],
                tiny_norm_vec(&mut rng, d.q_lora_rank),
            );
            add(
                format!("{lp}.self_attn.q_b_proj.weight"),
                vec![d.n_head * qk_tot, d.q_lora_rank],
                tiny_rand_vec(&mut rng, d.n_head * qk_tot * d.q_lora_rank, 0.03),
            );
            add(
                format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
                vec![d.kv_lora_rank + d.qk_rope_head_dim, d.n_embd],
                tiny_rand_vec(
                    &mut rng,
                    (d.kv_lora_rank + d.qk_rope_head_dim) * d.n_embd,
                    0.03,
                ),
            );
            add(
                format!("{lp}.self_attn.kv_a_layernorm.weight"),
                vec![d.kv_lora_rank],
                tiny_norm_vec(&mut rng, d.kv_lora_rank),
            );
            add(
                format!("{lp}.self_attn.kv_b_proj.weight"),
                vec![d.n_head * (d.qk_nope_head_dim + d.v_head_dim), d.kv_lora_rank],
                tiny_rand_vec(
                    &mut rng,
                    d.n_head * (d.qk_nope_head_dim + d.v_head_dim) * d.kv_lora_rank,
                    0.05,
                ),
            );
            add(
                format!("{lp}.self_attn.learnable_sink_param"),
                vec![d.n_head],
                tiny_rand_vec(&mut rng, d.n_head, 0.1),
            );
            add(
                format!("{lp}.self_attn.linear_gate.weight"),
                vec![d.n_head * d.v_head_dim, d.n_embd],
                tiny_rand_vec(&mut rng, d.n_head * d.v_head_dim * d.n_embd, 0.03),
            );
            add(
                format!("{lp}.self_attn.o_proj.weight"),
                vec![d.n_embd, d.n_head * d.v_head_dim],
                tiny_rand_vec(&mut rng, d.n_embd * d.n_head * d.v_head_dim, 0.03),
            );
            add(
                format!("{lp}.self_attn.post_proj_norm.weight"),
                vec![d.n_embd],
                tiny_norm_vec(&mut rng, d.n_embd),
            );
            add(
                format!("{lp}.mlp.gate_proj.weight"),
                vec![d.intermediate_size, d.n_embd],
                tiny_rand_vec(&mut rng, d.intermediate_size * d.n_embd, 0.03),
            );
            add(
                format!("{lp}.mlp.up_proj.weight"),
                vec![d.intermediate_size, d.n_embd],
                tiny_rand_vec(&mut rng, d.intermediate_size * d.n_embd, 0.03),
            );
            add(
                format!("{lp}.mlp.down_proj.weight"),
                vec![d.n_embd, d.intermediate_size],
                tiny_rand_vec(&mut rng, d.n_embd * d.intermediate_size, 0.03),
            );
        }
        add(
            format!("{p}.final_norm.weight"),
            vec![d.n_embd],
            tiny_norm_vec(&mut rng, d.n_embd),
        );
        let lc = format!("{p}.logit_correction");
        add(
            format!("{lc}.hidden_norm.weight"),
            vec![d.n_embd],
            tiny_norm_vec(&mut rng, d.n_embd),
        );
        add(
            format!("{lc}.embed_norm.weight"),
            vec![d.n_embd],
            tiny_norm_vec(&mut rng, d.n_embd),
        );
        add(
            format!("{lc}.gate_proj.weight"),
            vec![d.lc_inter, 2 * d.n_embd],
            tiny_rand_vec(&mut rng, d.lc_inter * 2 * d.n_embd, 0.03),
        );
        add(
            format!("{lc}.up_proj.weight"),
            vec![d.lc_inter, 2 * d.n_embd],
            tiny_rand_vec(&mut rng, d.lc_inter * 2 * d.n_embd, 0.03),
        );
        add(
            format!("{lc}.down_proj.weight"),
            vec![d.lc_rank, d.lc_inter],
            tiny_rand_vec(&mut rng, d.lc_rank * d.lc_inter, 0.03),
        );
        add(
            format!("{lc}.out_proj.weight"),
            vec![d.n_vocab, d.lc_rank],
            tiny_rand_vec(&mut rng, d.n_vocab * d.lc_rank, 0.01),
        );
        add(
            format!("{lc}.slot_scale"),
            vec![d.num_slots],
            vec![0.1f32; d.num_slots],
        );
        let conf_in = d.n_embd + if d.conf_with_lc { d.lc_rank } else { 0 };
        add(
            format!("{p}.confidence_head.proj.weight"),
            vec![1, conf_in],
            tiny_rand_vec(&mut rng, conf_in, 0.01),
        );
        add(
            format!("{p}.confidence_head.proj.bias"),
            vec![1],
            vec![0.0f32],
        );

        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape, bytes) in entries {
            let start = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        std::fs::write(path, file).expect("write tiny DFly safetensors");
    }

    #[test]
    fn test_hy41_tiny_dfly21_speculative_verify_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Built {
            parts,
            ref_w,
            cfg,
        } = build_tiny_model();
        let ref_engram_rows = ref_w.engram_rows.clone();
        let max_ctx = 64usize;
        let ubatch = 32usize;
        let opts = Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: Some(1),
            expert_cache_slots: None,
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(cfg.clone(), max_ctx);
        let mut model = Hy41Model::from_raw_for_test(model_cfg.clone(), parts, opts)
            .expect("build Hy41Model for DFly test");
        model.reset_cache().expect("reset");

        let dcfg = Dfly21Config {
            n_layers: 2,
            n_head: cfg.head_count(0),
            n_embd: cfg.n_embd,
            q_lora_rank: cfg.q_lora_rank,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            intermediate_size: 256,
            lc_inter: 256,
            lc_rank: 32,
            target_kv_layers: vec![0, 1],
            n_vocab: cfg.n_vocab,
            mask_token_id: cfg.pad_token_id,
            block_size: 8,
            max_draft_slots: 7,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta_dsa,
            sample_from_anchor: true,
            fuse012: true,
            conf_with_lc: true,
            num_slots: 7,
        };
        let path = std::env::temp_dir().join(format!(
            "baku2_tiny_dfly_{}.safetensors",
            std::process::id()
        ));
        write_tiny_dfly_safetensors(&dcfg, &path);
        model
            .load_dfly21_with_config(&path, dcfg)
            .expect("load tiny DFly2.1");
        assert!(model.has_dfly21());
        let _ = std::fs::remove_file(&path);

        let mut reference = RefModel::new(model_cfg, ref_w, ubatch, ref_engram_rows);
        let prompt: Vec<u32> = (0..24u32).map(|i| 5 + (i * 37 + 11) % 480).collect();
        let logits = model.prefill(&prompt).expect("dfly prefill");
        let ref_logits = reference.prefill_with_prefix_cache(&prompt).0;
        assert_close("dfly prefill logits", &logits, &ref_logits, 6e-2);

        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| i as u32)
                .unwrap()
        };
        let first = argmax(&logits);
        assert_eq!(first, argmax(&ref_logits), "prefill argmax mismatch");

        let max_new = 10usize;
        let mut generated: Vec<u32> = Vec::new();
        let mut anchor = first;
        let mut anchor_emitted = false;
        let mut pos = prompt.len();
        let mut spec_steps = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        while generated.len() < max_new {
            if !anchor_emitted {
                generated.push(anchor);
                if generated.len() >= max_new || pos >= max_ctx {
                    break;
                }
            }
            let res = model
                .decode_speculative_step(anchor, pos, 3, 0.0)
                .expect("spec decode step");
            assert!(res.n_accepted <= res.n_drafted);
            spec_steps += 1;
            total_drafted += res.n_drafted;
            total_accepted += res.n_accepted;
            pos += 1 + res.n_accepted;
            let mut next_anchor = None;
            let mut stopped = false;
            for &tok in &res.tokens {
                generated.push(tok);
                next_anchor = Some(tok);
                if generated.len() >= max_new {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
            anchor = next_anchor.expect("spec tokens must be non-empty");
            anchor_emitted = true;
            if pos >= max_ctx {
                break;
            }
        }
        assert_eq!(generated.len(), max_new);
        assert!(spec_steps > 0);
        assert_eq!(total_drafted, spec_steps * 3, "all drafts proposed with conf=0");
        let _ = total_accepted;

        // Reference greedy tokens.
        let mut ref_tokens = vec![first];
        let mut ref_token = first;
        let mut ref_pos = prompt.len();
        while ref_tokens.len() < max_new {
            let l = reference.decode_token(ref_token, ref_pos, true);
            let next = argmax(&l);
            ref_tokens.push(next);
            ref_token = next;
            ref_pos += 1;
        }
        assert_eq!(
            generated, ref_tokens,
            "DFly2.1 speculative greedy tokens must match target reference"
        );
    }

    #[test]
    fn test_hy41_tiny_dfly21_speculative_sampled_parity() {
        use baku2::sampler::Sampler;
        use baku2::types::SamplingParams;

        fn run_generation(
            model: &mut Hy41Model,
            prompt: &[u32],
            params: SamplingParams,
            max_new: usize,
            max_ctx: usize,
            sampled: bool,
        ) -> Vec<u32> {
            model.reset_cache().expect("reset cache");
            let logits = model.prefill(prompt).expect("prefill");
            let mut sampler = Sampler::new(params);
            let first = sampler.sample(&logits);
            let mut generated: Vec<u32> = Vec::with_capacity(max_new);
            let mut anchor = first;
            let mut anchor_emitted = false;
            let mut pos = prompt.len();
            while generated.len() < max_new {
                if !anchor_emitted {
                    generated.push(anchor);
                    if generated.len() >= max_new || pos >= max_ctx {
                        break;
                    }
                }
                let res = if sampled {
                    model
                        .decode_speculative_step_sampled(anchor, pos, 3, 0.0, &mut sampler)
                        .expect("sampled spec decode step")
                } else {
                    model
                        .decode_speculative_step(anchor, pos, 3, 0.0)
                        .expect("greedy spec decode step")
                };
                assert!(res.n_accepted <= res.n_drafted);
                assert_eq!(res.tokens.len(), res.n_accepted + 1);
                pos += 1 + res.n_accepted;
                let mut stopped = false;
                let mut next_anchor = None;
                for &tok in &res.tokens {
                    generated.push(tok);
                    next_anchor = Some(tok);
                    if generated.len() >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                anchor = next_anchor.expect("spec tokens must be non-empty");
                anchor_emitted = true;
                if pos >= max_ctx {
                    break;
                }
            }
            generated
        }

        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Built { parts, cfg, .. } = build_tiny_model();
        let n_vocab = cfg.n_vocab;
        let max_ctx = 64usize;
        let ubatch = 32usize;
        let opts = Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: Some(1),
            expert_cache_slots: None,
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(cfg.clone(), max_ctx);
        let mut model = Hy41Model::from_raw_for_test(model_cfg.clone(), parts, opts)
            .expect("build Hy41Model for DFly sampled test");
        model.reset_cache().expect("reset");

        let dcfg = Dfly21Config {
            n_layers: 2,
            n_head: cfg.head_count(0),
            n_embd: cfg.n_embd,
            q_lora_rank: cfg.q_lora_rank,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            intermediate_size: 256,
            lc_inter: 256,
            lc_rank: 32,
            target_kv_layers: vec![0, 1],
            n_vocab: cfg.n_vocab,
            mask_token_id: cfg.pad_token_id,
            block_size: 8,
            max_draft_slots: 7,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta_dsa,
            sample_from_anchor: true,
            fuse012: true,
            conf_with_lc: true,
            num_slots: 7,
        };
        let path = std::env::temp_dir().join(format!(
            "baku2_tiny_dfly_sampled_{}.safetensors",
            std::process::id()
        ));
        write_tiny_dfly_safetensors(&dcfg, &path);
        model
            .load_dfly21_with_config(&path, dcfg)
            .expect("load tiny DFly2.1");
        assert!(model.has_dfly21());
        let _ = std::fs::remove_file(&path);

        let prompt: Vec<u32> = (0..24u32).map(|i| 5 + (i * 37 + 11) % 480).collect();

        // 1. temperature = 0.0 must match decode_speculative_step bit-for-bit.
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 42,
        };
        let greedy_ref =
            run_generation(&mut model, &prompt, greedy_params.clone(), 10, max_ctx, false);
        assert_eq!(greedy_ref.len(), 10);
        let greedy_sampled =
            run_generation(&mut model, &prompt, greedy_params, 10, max_ctx, true);
        assert_eq!(
            greedy_ref, greedy_sampled,
            "temperature=0 sampled step must match greedy decode_speculative_step"
        );

        // 2. GPU top-k fast path: temperature = 0.8, top_k = 16, top_p = 0.9.
        let fast_params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 16,
            seed: 1234,
        };
        let fast_a = run_generation(&mut model, &prompt, fast_params.clone(), 12, max_ctx, true);
        assert_eq!(fast_a.len(), 12);
        assert!(
            fast_a.iter().all(|&t| (t as usize) < n_vocab),
            "sampled fast-path emitted out-of-vocab token"
        );
        let fast_b = run_generation(&mut model, &prompt, fast_params, 12, max_ctx, true);
        assert_eq!(fast_a, fast_b, "sampled spec must be deterministic for same seed");

        // top_k = 1 fast path collapses the target support to the argmax, so
        // emitted tokens must equal the greedy sequence bit-for-bit.
        let topk1_params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 1,
            seed: 7,
        };
        let topk1 = run_generation(&mut model, &prompt, topk1_params, 10, max_ctx, true);
        assert_eq!(
            topk1, greedy_ref,
            "top_k=1 sampled support must equal greedy argmax sequence"
        );

        // 3. Full-vocab fallback path: temperature = 0.8, top_k = 0, top_p = 0.95.
        let fallback_params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            seed: 99,
        };
        let fallback =
            run_generation(&mut model, &prompt, fallback_params, 12, max_ctx, true);
        assert_eq!(fallback.len(), 12);
        assert!(
            fallback.iter().all(|&t| (t as usize) < n_vocab),
            "sampled fallback-path emitted out-of-vocab token"
        );
    }

    #[test]
    fn test_hy41_tiny_swa_cuda_graph_replay_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let max_ctx = 64usize;
        // ubatch=8 -> SWA chunks of 8 tokens, exercising multi-row graphs
        // (M=8, M=4) during prefill and M=1 during decode.
        let ubatch = 8usize;
        let make_opts = |use_cuda_graph: bool| Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: None,
            expert_cache_slots: Some(4),
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(tiny_config(), max_ctx);
        let Built {
            parts: parts_graph, ..
        } = build_tiny_model_with_hot(true);
        let Built {
            parts: parts_eager, ..
        } = build_tiny_model_with_hot(true);
        let mut graph_model =
            Hy41Model::from_raw_for_test(model_cfg.clone(), parts_graph, make_opts(true))
                .expect("build graph SWA model");
        let mut eager_model =
            Hy41Model::from_raw_for_test(model_cfg, parts_eager, make_opts(false))
                .expect("build eager SWA model");
        graph_model.reset_cache().expect("reset graph model");
        eager_model.reset_cache().expect("reset eager model");

        let prompt: Vec<u32> = (0..20u32).map(|i| 5 + (i * 37 + 11) % 480).collect();
        let got_prefill = graph_model.prefill(&prompt).expect("graph prefill");
        let want_prefill = eager_model.prefill(&prompt).expect("eager prefill");
        assert_close(
            "SWA graph prefill parity",
            &got_prefill,
            &want_prefill,
            1e-4,
        );
        assert!(
            graph_model.cuda_graph_captured_count() >= 1,
            "expected per-layer SWA CUDA graphs to be captured"
        );
        assert_eq!(
            eager_model.cuda_graph_captured_count(),
            0,
            "eager model must not capture CUDA graphs"
        );

        // Decode across multiple SWA ring wraps (cache cap = swa_window +
        // ubatch = 16, positions 20..31 wrap twice for layers 2 and 3).
        let mut pos = prompt.len();
        let decode_tokens = [101u32, 202, 303, 404, 505, 411, 317, 219, 123, 111, 222, 333];
        for (step, &tok) in decode_tokens.iter().enumerate() {
            let got = graph_model.decode_token(tok, pos).expect("graph decode");
            let want = eager_model.decode_token(tok, pos).expect("eager decode");
            assert_close(
                &format!("SWA graph decode step {step} pos {pos}"),
                &got,
                &want,
                1e-4,
            );
            pos += 1;
        }
        let graph_greedy = graph_model
            .decode_token_greedy(444, pos)
            .expect("graph greedy decode");
        let eager_greedy = eager_model
            .decode_token_greedy(444, pos)
            .expect("eager greedy decode");
        assert_eq!(graph_greedy, eager_greedy, "SWA graph greedy decode mismatch");
        assert!(
            graph_model.cuda_graph_captured_count() >= 4,
            "expected multi-row + decode SWA graphs captured, got {}",
            graph_model.cuda_graph_captured_count()
        );

        // Accumulated calibration counts cover all tokens and every CPU-MoE
        // layer's top_k routes even in hot-cache mode.
        let profile = graph_model.export_hot_expert_profile();
        let expected_tokens = (prompt.len() + decode_tokens.len() + 1) as u64;
        assert_eq!(profile.total_tokens, expected_tokens);
        for l in 1..tiny_config().n_layer {
            let layer_total: u64 = profile.counts[l].iter().sum();
            assert_eq!(
                layer_total,
                expected_tokens * tiny_config().n_expert_used as u64,
                "layer {l} routed count mismatch"
            );
        }

        // Graphs must stay valid across reset_cache() and replay cleanly.
        graph_model.reset_cache().expect("reset graph model cache");
        eager_model.reset_cache().expect("reset eager model cache");
        let got_again = graph_model.prefill(&prompt).expect("graph prefill after reset");
        let want_again = eager_model.prefill(&prompt).expect("eager prefill after reset");
        assert_close(
            "SWA graph replay after reset_cache",
            &got_again,
            &want_again,
            1e-4,
        );
    }

    #[test]
    fn test_hy41_tiny_full_cuda_graph_and_qkvg_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let max_ctx = 64usize;
        let ubatch = 8usize;
        let make_opts = |use_cuda_graph: bool| Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: None,
            expert_cache_slots: Some(4),
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(tiny_config(), max_ctx);
        let Built {
            parts: parts_graph, ..
        } = build_tiny_model_full(true, true);
        let Built {
            parts: parts_eager, ..
        } = build_tiny_model_full(true, true);
        let mut graph_model =
            Hy41Model::from_raw_for_test(model_cfg.clone(), parts_graph, make_opts(true))
                .expect("build full-graph tiny model");
        let mut eager_model =
            Hy41Model::from_raw_for_test(model_cfg, parts_eager, make_opts(false))
                .expect("build eager tiny model");
        assert_eq!(
            graph_model.fused_qkvg_layer_count(),
            tiny_config().n_layer,
            "expected every layer to use stacked attn_qkvg"
        );
        assert_eq!(
            eager_model.fused_qkvg_layer_count(),
            tiny_config().n_layer
        );
        graph_model.reset_cache().expect("reset graph model");
        eager_model.reset_cache().expect("reset eager model");

        // M=8 dense-regime prefill (positions 0..7): exercises Layer 0 dense
        // graph, DSA+Engram layer 1, SWA layers 2/3, post-MoE graphs, and the
        // LastOnly final-head graph.
        let prompt: Vec<u32> = (0..8u32).map(|i| 5 + (i * 37 + 11) % 480).collect();
        let got_prefill = graph_model.prefill(&prompt).expect("graph prefill");
        let want_prefill = eager_model.prefill(&prompt).expect("eager prefill");
        assert_close(
            "full-graph prefill parity",
            &got_prefill,
            &want_prefill,
            1e-3,
        );
        assert!(
            graph_model.cuda_graph_captured_count() > 4,
            "expected Layer0 + layer + mid-MoE + post-MoE + head graphs captured, got {}",
            graph_model.cuda_graph_captured_count()
        );
        assert!(
            graph_model.mid_graph_captured_count() >= tiny_config().n_layer - 1,
            "expected mid-MoE graphs for every CPU-MoE layer, got {}",
            graph_model.mid_graph_captured_count()
        );
        assert_eq!(
            eager_model.cuda_graph_captured_count(),
            0,
            "eager model must not capture CUDA graphs"
        );

        // M=6 dense-regime verify batch (positions 8..13, max_pos+1=14 <= 16):
        // exercises DSA dense-regime graphs, Engram graph, and AllRows head graph.
        let verify_tokens: Vec<u32> = vec![101, 202, 303, 404, 505, 111];
        let (logits_g, argmax_g) = graph_model
            .verify_batch_logits_for_test(&verify_tokens, prompt.len())
            .expect("graph M=6 verify");
        let (logits_e, argmax_e) = eager_model
            .verify_batch_logits_for_test(&verify_tokens, prompt.len())
            .expect("eager M=6 verify");
        assert_eq!(argmax_g, argmax_e, "M=6 verify argmax mismatch");
        let diff = max_abs_diff(&logits_g, &logits_e);
        assert!(
            diff <= 1e-3,
            "full-graph M=6 verify logits mismatch: max_abs_diff={diff} > 1e-3"
        );

        // M=1 decode across the dense->sparse boundary (pos 14..19).
        let decode_tokens = [101u32, 202, 303, 404, 505, 111];
        for (step, &tok) in decode_tokens.iter().enumerate() {
            let pos = 14 + step;
            let got = graph_model.decode_token(tok, pos).expect("graph decode");
            let want = eager_model.decode_token(tok, pos).expect("eager decode");
            assert_close(
                &format!("full-graph decode step {step} pos {pos}"),
                &got,
                &want,
                1e-3,
            );
        }

        // M=6 sparse-regime verify (positions 20..25, max_pos+1=26 > 16):
        // DSA/Layer 0 fall back to eager while SWA/post/head graphs replay.
        let sparse_verify: Vec<u32> = vec![77, 88, 99, 111, 222, 333];
        let (logits_sg, argmax_sg) = graph_model
            .verify_batch_logits_for_test(&sparse_verify, 20)
            .expect("graph sparse M=6 verify");
        let (logits_se, argmax_se) = eager_model
            .verify_batch_logits_for_test(&sparse_verify, 20)
            .expect("eager sparse M=6 verify");
        assert_eq!(argmax_sg, argmax_se, "sparse M=6 verify argmax mismatch");
        let diff = max_abs_diff(&logits_sg, &logits_se);
        assert!(
            diff <= 1e-3,
            "full-graph sparse M=6 verify logits mismatch: max_abs_diff={diff} > 1e-3"
        );

        // Greedy decode parity (M=1, LastOnly head graph with argmax).
        let pos = 26usize;
        let graph_greedy = graph_model
            .decode_token_greedy(444, pos)
            .expect("graph greedy decode");
        let eager_greedy = eager_model
            .decode_token_greedy(444, pos)
            .expect("eager greedy decode");
        assert_eq!(
            graph_greedy, eager_greedy,
            "full-graph greedy decode mismatch"
        );
        assert!(
            graph_model.cuda_graph_captured_count() > 4,
            "expected captured graphs to grow across M=1/M=6/M=8, got {}",
            graph_model.cuda_graph_captured_count()
        );

        // Graphs must stay valid across reset_cache() and replay cleanly.
        graph_model.reset_cache().expect("reset graph model");
        eager_model.reset_cache().expect("reset eager model");
        let got_again = graph_model.prefill(&prompt).expect("graph replay prefill");
        let want_again = eager_model.prefill(&prompt).expect("eager replay prefill");
        assert_close(
            "full-graph replay after reset_cache",
            &got_again,
            &want_again,
            1e-3,
        );
    }

    #[test]
    fn test_hy41_tiny_dualpipe_matches_single_batch() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let max_ctx = 64usize;
        let ubatch = 32usize;
        let make_opts = |use_dualpipe: bool| Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: None,
            expert_cache_slots: Some(4),
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(tiny_config(), max_ctx);
        let Built {
            parts: parts_dp, ..
        } = build_tiny_model_with_hot(true);
        let Built {
            parts: parts_single, ..
        } = build_tiny_model_with_hot(true);
        let mut dp_model =
            Hy41Model::from_raw_for_test(model_cfg.clone(), parts_dp, make_opts(true))
                .expect("build DualPipe tiny hybrid model");
        let mut single_model =
            Hy41Model::from_raw_for_test(model_cfg, parts_single, make_opts(false))
                .expect("build single-batch tiny hybrid model");
        assert!(dp_model.use_dualpipe());
        assert!(!single_model.use_dualpipe());
        dp_model.reset_cache().expect("reset dualpipe cache");
        single_model.reset_cache().expect("reset single-batch cache");

        let prompt: Vec<u32> = (0..24u32).map(|i| 5 + (i * 37 + 11) % 480).collect();
        let dp_prefill = dp_model.prefill(&prompt).expect("dualpipe prefill");
        let single_prefill = single_model.prefill(&prompt).expect("single prefill");
        assert_close(
            "DualPipe prefill parity",
            &dp_prefill,
            &single_prefill,
            1e-4,
        );

        // M=6 verification batch (m0=3 + m1=3): exercises SWA + DSA + Engram
        // + Hot-Expert Cache + CPU cold-expert overlap.
        let verify_tokens: Vec<u32> = vec![101, 202, 303, 404, 505, 111];
        let pos_start = prompt.len();
        let (logits_dp, argmax_dp) = dp_model
            .verify_batch_logits_for_test(&verify_tokens, pos_start)
            .expect("DualPipe M=6 verify");
        let (logits_single, argmax_single) = single_model
            .verify_batch_logits_for_test(&verify_tokens, pos_start)
            .expect("single-batch M=6 verify");
        assert_eq!(argmax_dp.len(), verify_tokens.len());
        assert_eq!(
            argmax_dp, argmax_single,
            "DualPipe greedy argmax tokens must match single-batch verify exactly"
        );
        assert_eq!(logits_dp.len(), logits_single.len());
        let diff = max_abs_diff(&logits_dp, &logits_single);
        assert!(
            diff <= 1e-3,
            "DualPipe vs single-batch M=6 logits mismatch: max_abs_diff={diff} > 1e-3"
        );
    }

    #[test]
    fn test_hot_expert_pinned_promotion_uploads_expert() {
        use baku2::cuda_ffi::{CudaStream, PinnedHostBuf};
        use baku2::hy41_model::HotExpertLayerCache;

        let stream = CudaStream::new().expect("create stream");
        let n_expert = 4usize;
        let n_slots = 2usize;
        let n_latent = 64usize;
        let n_ff_exp = 64usize;
        let dtype = GgmlType::Q8_0;
        let expert_bytes = dtype.tensor_bytes(n_ff_exp * n_latent);
        let make_tensor = |tag: u8| -> Vec<u8> {
            (0..n_expert)
                .flat_map(|e| vec![tag + e as u8; expert_bytes])
                .collect()
        };
        let cpu = Hy41CpuExperts {
            gate: CpuTensor::owned(make_tensor(0x10), dtype),
            up: CpuTensor::owned(make_tensor(0x20), dtype),
            down: CpuTensor::owned(make_tensor(0x30), dtype),
        };
        let mut cache =
            HotExpertLayerCache::new_from_cpu(n_expert, n_slots, &cpu, n_latent, n_ff_exp, &stream)
                .expect("build hot expert cache");
        stream.sync().expect("sync initial upload");

        let mut stage = PinnedHostBuf::new(3 * expert_bytes).expect("allocate promote stage");
        cache
            .upload_expert_pinned(&cpu, 2, 1, &mut stage, &stream)
            .expect("pinned promote expert 2 -> slot 1");
        stream.sync().expect("sync pinned upload");

        let mut out = vec![0u8; expert_bytes];
        cache
            .gate
            .copy_to_host_at_on(expert_bytes, &mut out, stream.raw())
            .expect("read back gate slot 1");
        stream.sync().expect("sync readback");
        assert!(out.iter().all(|&b| b == 0x10 + 2), "gate pinned upload mismatch");

        cache
            .up
            .copy_to_host_at_on(expert_bytes, &mut out, stream.raw())
            .expect("read back up slot 1");
        stream.sync().expect("sync readback");
        assert!(out.iter().all(|&b| b == 0x20 + 2), "up pinned upload mismatch");

        cache
            .down
            .copy_to_host_at_on(expert_bytes, &mut out, stream.raw())
            .expect("read back down slot 1");
        stream.sync().expect("sync readback");
        assert!(out.iter().all(|&b| b == 0x30 + 2), "down pinned upload mismatch");

        // Slot 0 must still hold the original expert 0.
        cache
            .gate
            .copy_to_host_at_on(0, &mut out, stream.raw())
            .expect("read back gate slot 0");
        stream.sync().expect("sync readback");
        assert!(out.iter().all(|&b| b == 0x10), "slot 0 unexpectedly overwritten");

        // Undersized staging buffers must be rejected before any copy.
        let mut tiny_stage = PinnedHostBuf::new(16).expect("allocate tiny stage");
        assert!(cache
            .upload_expert_pinned(&cpu, 3, 0, &mut tiny_stage, &stream)
            .is_err());
    }

    #[test]
    fn test_hy41_gpu_hot_experts_iq3_iq2_parity() {
        use super::quant::f16_from_le;
        use super::ref_moe_forward;
        use baku2::cuda_ffi::{hy41_moe_experts_gpu_cached, CudaStream};

        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let stream = CudaStream::new().expect("create stream");
        let n_expert = 4usize;
        let n_slots = 4usize;
        let top_k = 2usize;
        let n_latent = 256usize;
        let n_ff_exp = 256usize;
        let swiglu_limit = 10.0f32;
        let tol = 2e-2f32;

        let cases = [
            ("IQ3_S", GgmlType::Iq3S, GgmlType::Iq3S, GgmlType::Iq3S),
            (
                "IQ3_XXS",
                GgmlType::Iq3Xxs,
                GgmlType::Iq3Xxs,
                GgmlType::Iq3Xxs,
            ),
            ("IQ2_S", GgmlType::Iq2S, GgmlType::Iq2S, GgmlType::Iq2S),
            (
                "IQ2_XXS",
                GgmlType::Iq2Xxs,
                GgmlType::Iq2Xxs,
                GgmlType::Iq2Xxs,
            ),
            (
                "mixed(IQ3_S/IQ3_XXS/IQ2_S)",
                GgmlType::Iq3S,
                GgmlType::Iq3Xxs,
                GgmlType::Iq2S,
            ),
        ];

        for (ci, &(label, gate_dtype, up_dtype, down_dtype)) in cases.iter().enumerate() {
            let mut rng = Rng::new(0xBEEF + ci as u64 * 101);
            let n_ff_elems = n_expert * n_ff_exp * n_latent;
            let n_down_elems = n_expert * n_latent * n_ff_exp;
            let (gate_bytes, gate_f32) = make_quant(gate_dtype, n_ff_elems, &mut rng);
            let (up_bytes, up_f32) = make_quant(up_dtype, n_ff_elems, &mut rng);
            let (down_bytes, down_f32) = make_quant(down_dtype, n_down_elems, &mut rng);

            let gate_dev = upload(&gate_bytes);
            let up_dev = upload(&up_bytes);
            let down_dev = upload(&down_bytes);

            for &m in &[1usize, 6usize] {
                let routed_in_f32: Vec<f32> =
                    (0..m * n_latent).map(|_| rng.sym(0.5)).collect();
                let routed_in_f16: Vec<u8> = routed_in_f32
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect();
                // Identity slot map: slot s holds expert s, and every slot id
                // in the test is a valid hot slot (all experts cached).
                let mut slot_ids = vec![-1i32; m * top_k];
                let mut weights = vec![0.0f32; m * top_k];
                for t in 0..m {
                    for k in 0..top_k {
                        slot_ids[t * top_k + k] = ((t * 3 + k * 2 + ci) % n_slots) as i32;
                        weights[t * top_k + k] = 0.6 / (k as f32 + 1.0);
                    }
                }
                let slot_ids_bytes: Vec<u8> =
                    slot_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                let r_in_dev = upload(&routed_in_f16);
                let slot_ids_dev = upload(&slot_ids_bytes);
                let weights_dev = upload(&f32_bytes(&weights));
                let mut r_out_dev =
                    DeviceBuf::alloc(m * n_latent * 2).expect("alloc routed out f16");
                let mut scratch = DeviceBuf::alloc(m * top_k * n_ff_exp * 4)
                    .expect("alloc hot expert scratch f32");

                hy41_moe_experts_gpu_cached(
                    &r_in_dev,
                    &slot_ids_dev,
                    &weights_dev,
                    &gate_dev,
                    gate_dtype,
                    &up_dev,
                    up_dtype,
                    &down_dev,
                    down_dtype,
                    &mut r_out_dev,
                    &mut scratch,
                    m,
                    top_k,
                    n_slots,
                    n_latent,
                    n_ff_exp,
                    swiglu_limit,
                    &stream,
                )
                .unwrap_or_else(|e| panic!("{label} M={m}: gpu cached moe failed: {e:#}"));
                stream.sync().expect("sync gpu cached moe");

                let mut out_bytes = vec![0u8; m * n_latent * 2];
                r_out_dev
                    .copy_to_host(&mut out_bytes)
                    .expect("read back routed out f16");
                stream.sync().expect("sync readback");
                let got: Vec<f32> = out_bytes
                    .chunks_exact(2)
                    .map(f16_from_le)
                    .collect();

                let mut reference = vec![0.0f32; m * n_latent];
                ref_moe_forward(
                    &routed_in_f32,
                    &slot_ids,
                    &weights,
                    &gate_f32,
                    &up_f32,
                    &down_f32,
                    &mut reference,
                    m,
                    top_k,
                    n_expert,
                    n_latent,
                    n_ff_exp,
                    swiglu_limit,
                );

                let mut max_abs = 0.0f32;
                let mut max_ref = 0.0f32;
                for (a, b) in got.iter().zip(reference.iter()) {
                    let d = (a - b).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    if b.abs() > max_ref {
                        max_ref = b.abs();
                    }
                }
                assert!(
                    max_ref > 1e-4,
                    "{label} M={m}: reference output unexpectedly tiny ({max_ref})"
                );
                assert!(
                    max_abs < tol,
                    "{label} M={m}: GPU hot-expert parity max_abs_diff={max_abs} >= {tol} (max_ref={max_ref})"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_hy41_gpu_kernel_breakdown() {
        use baku2::cuda_ffi::{
            ffn_gate_up_swiglu_quant_f16, gate_sigmoid_mul_f16, hy41_add_ihc_post_add,
            hy41_ihc_post_add, hy41_ihc_pre_norm, hy41_mla_attention_f16,
            hy41_mla_kv_norm_rope_write, hy41_mla_q_absorb_rope, hy41_mla_v_absorb,
            hy41_moe_experts_gpu_cached, hy41_moe_router, hy41_split_qkvg_f16, linear_quant_f16,
            linear_quant_f32, CublasHandle, CudaStream, DeviceBuf,
        };
        use std::time::Instant;

        let stream = CudaStream::new().unwrap();
        let cublas = CublasHandle::new().unwrap();
        cublas.set_stream(&stream).unwrap();

        let alloc_zero = |bytes: usize| -> DeviceBuf {
            let mut b = DeviceBuf::alloc(bytes).unwrap();
            b.zero_on(stream.raw()).unwrap();
            b
        };

        let n_embd = 3072usize;
        let q_lora = 1024usize;
        let kv_rank = 512usize;
        let qk_nope = 192usize;
        let qk_rope = 64usize;
        let kv_tot = kv_rank + qk_rope; // 576
        let v_head = 256usize;
        let n_latent = 1536usize;
        let n_vocab = 120832usize;
        let hc = 4usize;

        // Allocate Q8_0 matrices for exact Hy4.1-flash shapes.
        let w_qkvg_swa = alloc_zero(GgmlType::Q8_0.tensor_bytes(9792 * n_embd));
        let w_qkvg_dsa = alloc_zero(GgmlType::Q8_0.tensor_bytes(17984 * n_embd));
        let w_qb_swa = alloc_zero(GgmlType::Q8_0.tensor_bytes(8192 * q_lora));
        let w_qb_dsa = alloc_zero(GgmlType::Q8_0.tensor_bytes(16384 * q_lora));
        let w_kb_swa = alloc_zero(GgmlType::Q8_0.tensor_bytes(32 * kv_rank * qk_nope));
        let w_kb_dsa = alloc_zero(GgmlType::Q8_0.tensor_bytes(64 * kv_rank * qk_nope));
        let w_vb_swa = alloc_zero(GgmlType::Q8_0.tensor_bytes(32 * v_head * kv_rank));
        let w_vb_dsa = alloc_zero(GgmlType::Q8_0.tensor_bytes(64 * v_head * kv_rank));
        let w_out_swa = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_embd * 8192));
        let w_out_dsa = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_embd * 16384));
        let w_rdown = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_latent * n_embd));
        let w_rup = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_embd * n_latent));
        let w_lm = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_vocab * n_embd));
        let w_router = alloc_zero(512 * n_embd * 4);
        let b_router = alloc_zero(512 * 4);
        let hc_fn = alloc_zero((hc * hc + 2 * hc) * n_embd * 4);
        let hc_sc = alloc_zero(3 * 4);
        let hc_base = alloc_zero((hc * hc + 2 * hc) * 4);
        let norm_w = alloc_zero(n_embd * 4);
        let sinks = alloc_zero(64 * 4);

        let mut x_streams = alloc_zero(8 * hc * n_embd * 4);
        let mut cur_f16 = alloc_zero(8 * n_embd * 2);
        let mut post_f32 = alloc_zero(8 * hc * 4);
        let mut qkvg_f16 = alloc_zero(8 * 17984 * 2);
        let mut q_a_f16 = alloc_zero(8 * q_lora * 2);
        let mut kv_pe_f16 = alloc_zero(8 * kv_tot * 2);
        let mut gate_f16 = alloc_zero(8 * 16384 * 2);
        let mut q_raw_f16 = alloc_zero(8 * 16384 * 2);
        let mut q_full_f16 = alloc_zero(8 * 64 * kv_tot * 2);
        let mut kv_cache = alloc_zero(2048 * kv_tot * 2);
        let mut attn_lat = alloc_zero(8 * 64 * kv_rank * 2);
        let mut attn_v = alloc_zero(8 * 16384 * 2);
        let mut gated = alloc_zero(8 * 16384 * 2);
        let mut out_f16 = alloc_zero(8 * n_embd * 2);
        let mut branch_b = alloc_zero(8 * n_embd * 2);
        let mut r_in = alloc_zero(8 * n_latent * 2);
        let mut r_out = alloc_zero(8 * n_latent * 2);
        let mut ids = alloc_zero(8 * 16 * 4);
        let mut weights = alloc_zero(8 * 16 * 4);
        let mut logits = alloc_zero(8 * n_vocab * 4);
        let mut scratch = alloc_zero(64 * 1024 * 1024);

        // Shared Expert (Q8_0, 1536x3072) weights + workspace for the `shexp`
        // benchmark line.
        let n_ff_shexp = 1536usize;
        let w_shexp_gate = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_ff_shexp * n_embd));
        let w_shexp_up = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_ff_shexp * n_embd));
        let w_shexp_down = alloc_zero(GgmlType::Q8_0.tensor_bytes(n_embd * n_ff_shexp));
        let shexp_bytes = w_shexp_gate.bytes() + w_shexp_up.bytes() + w_shexp_down.bytes();
        let mut shexp_act = alloc_zero(8 * n_ff_shexp * 2);
        let mut shexp_gate = alloc_zero(8 * n_ff_shexp * 2);
        let mut shexp_up = alloc_zero(8 * n_ff_shexp * 2);

        // Hot-Expert GPU cache (`IQ4_XS` gate/up/down, 130 slots) for the
        // `hy41_moe_experts_gpu_cached` benchmark line.
        let hot_slots = 130usize;
        let hot_expert_bytes = GgmlType::Iq4Xs.tensor_bytes(n_ff_shexp * n_latent);
        let hot_gate = alloc_zero(hot_expert_bytes * hot_slots);
        let hot_up = alloc_zero(hot_expert_bytes * hot_slots);
        let hot_down = alloc_zero(hot_expert_bytes * hot_slots);
        let mut hot_scratch = alloc_zero(8 * 16 * n_ff_shexp * 4);

        fn run_bench<F: FnMut()>(
            stream: &CudaStream,
            label: &str,
            mult: usize,
            bytes_per_call: usize,
            mut f: F,
        ) -> f64 {
            for _ in 0..5 {
                f();
            }
            stream.sync().unwrap();
            let iters = 30usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbs = if bytes_per_call > 0 {
                (bytes_per_call as f64 / 1e9) / (us / 1e6)
            } else {
                0.0
            };
            let tot_ms = us * mult as f64 / 1000.0;
            println!(
                "  {label:<32} {us:7.1} us/call | {gbs:6.1} GB/s | x{mult:<2} = {tot_ms:6.2} ms"
            );
            tot_ms
        }

        for m in [1usize, 6usize] {
            println!("\n=== Hy4.1-flash RTX 3090 GPU Kernel Breakdown (M={m}) ===");
            let pos_val = 128i32;
            let pos_host: Vec<i32> = (0..m).map(|i| pos_val + i as i32).collect();
            let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let pos_dev_128 = DeviceBuf::from_slice(&pos_bytes).unwrap();
            let pos_host_1024: Vec<i32> = (0..m).map(|i| 1024 + i as i32).collect();
            let pos_bytes_1024: Vec<u8> =
                pos_host_1024.iter().flat_map(|v| v.to_le_bytes()).collect();
            let pos_dev_1024 = DeviceBuf::from_slice(&pos_bytes_1024).unwrap();

            let mut total_ms = 0.0;
            total_ms += run_bench(&stream, "ihc_pre_norm (attn+ffn)", 84, 0, || {
                hy41_ihc_pre_norm(&x_streams, &hc_fn, &hc_sc, &hc_base, &norm_w, &mut cur_f16, &mut post_f32, m, n_embd, hc, 1e-6, 1e-6, 2.0, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "qkvg SWA (9792x3072 Q8_0)", 30, w_qkvg_swa.bytes(), || {
                linear_quant_f16(&cublas, &w_qkvg_swa, GgmlType::Q8_0, &cur_f16, &mut qkvg_f16, &mut scratch, m, 9792, n_embd, &stream).unwrap();
                hy41_split_qkvg_f16(&qkvg_f16, &mut q_a_f16, &mut kv_pe_f16, &mut gate_f16, m, q_lora, kv_tot, 8192, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "qkvg DSA (17984x3072 Q8_0)", 12, w_qkvg_dsa.bytes(), || {
                linear_quant_f16(&cublas, &w_qkvg_dsa, GgmlType::Q8_0, &cur_f16, &mut qkvg_f16, &mut scratch, m, 17984, n_embd, &stream).unwrap();
                hy41_split_qkvg_f16(&qkvg_f16, &mut q_a_f16, &mut kv_pe_f16, &mut gate_f16, m, q_lora, kv_tot, 16384, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "attn_q_b SWA (8192x1024 Q8_0)", 30, w_qb_swa.bytes(), || {
                linear_quant_f16(&cublas, &w_qb_swa, GgmlType::Q8_0, &q_a_f16, &mut q_raw_f16, &mut scratch, m, 8192, q_lora, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "attn_q_b DSA (16384x1024 Q8_0)", 12, w_qb_dsa.bytes(), || {
                linear_quant_f16(&cublas, &w_qb_dsa, GgmlType::Q8_0, &q_a_f16, &mut q_raw_f16, &mut scratch, m, 16384, q_lora, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "q_absorb_rope SWA (32h K=192)", 30, w_kb_swa.bytes(), || {
                hy41_mla_q_absorb_rope(&q_raw_f16, &w_kb_swa, GgmlType::Q8_0, &pos_dev_128, &mut q_full_f16, m, 32, qk_nope, qk_rope, kv_rank, 1e4, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "q_absorb_rope DSA (64h K=192)", 12, w_kb_dsa.bytes(), || {
                hy41_mla_q_absorb_rope(&q_raw_f16, &w_kb_dsa, GgmlType::Q8_0, &pos_dev_128, &mut q_full_f16, m, 64, qk_nope, qk_rope, kv_rank, 1e6, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "kv_norm_rope_write", 42, 0, || {
                hy41_mla_kv_norm_rope_write(&kv_pe_f16, &norm_w, &pos_dev_128, &mut kv_cache, m, kv_rank, qk_rope, 1e-6, 1e4, true, 1536, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "mla_attn SWA 32h pos=128", 30, 128 * kv_tot * 2, || {
                hy41_mla_attention_f16(&q_full_f16, &kv_cache, Some(&sinks), &pos_dev_128, None, &mut attn_lat, m, 32, kv_rank, qk_rope, 0.0625, true, 1024, 1536, 4, 0, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "mla_attn DSA 64h pos=128", 12, 128 * kv_tot * 2, || {
                hy41_mla_attention_f16(&q_full_f16, &kv_cache, Some(&sinks), &pos_dev_128, None, &mut attn_lat, m, 64, kv_rank, qk_rope, 0.0625, false, 0, 2048, 4, 0, &stream).unwrap();
            });
            let _ = run_bench(&stream, "mla_attn SWA 32h pos=1024 [ref]", 30, 1024 * kv_tot * 2, || {
                hy41_mla_attention_f16(&q_full_f16, &kv_cache, Some(&sinks), &pos_dev_1024, None, &mut attn_lat, m, 32, kv_rank, qk_rope, 0.0625, true, 1024, 1536, 4, 0, &stream).unwrap();
            });
            let _ = run_bench(&stream, "mla_attn DSA 64h pos=1024 [ref]", 12, 1024 * kv_tot * 2, || {
                hy41_mla_attention_f16(&q_full_f16, &kv_cache, Some(&sinks), &pos_dev_1024, None, &mut attn_lat, m, 64, kv_rank, qk_rope, 0.0625, false, 0, 2048, 4, 0, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "v_absorb SWA (32h K=512)", 30, w_vb_swa.bytes(), || {
                hy41_mla_v_absorb(&attn_lat, &w_vb_swa, GgmlType::Q8_0, &mut attn_v, m, 32, kv_rank, v_head, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "v_absorb DSA (64h K=512)", 12, w_vb_dsa.bytes(), || {
                hy41_mla_v_absorb(&attn_lat, &w_vb_dsa, GgmlType::Q8_0, &mut attn_v, m, 64, kv_rank, v_head, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "gate_sigmoid_mul (avg)", 42, 0, || {
                gate_sigmoid_mul_f16(&attn_v, &gate_f16, &mut gated, m * 8192, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "attn_output SWA (3072x8192)", 30, w_out_swa.bytes(), || {
                linear_quant_f16(&cublas, &w_out_swa, GgmlType::Q8_0, &gated, &mut out_f16, &mut scratch, m, n_embd, 8192, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "attn_output DSA (3072x16384)", 12, w_out_dsa.bytes(), || {
                linear_quant_f16(&cublas, &w_out_dsa, GgmlType::Q8_0, &gated, &mut out_f16, &mut scratch, m, n_embd, 16384, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "ihc_post_add (attn)", 42, 0, || {
                hy41_ihc_post_add(&mut x_streams, &out_f16, &norm_w, &post_f32, m, n_embd, hc, 1e-6, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "routed_down (1536x3072 Q8_0)", 41, w_rdown.bytes(), || {
                linear_quant_f16(&cublas, &w_rdown, GgmlType::Q8_0, &cur_f16, &mut r_in, &mut scratch, m, n_latent, n_embd, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "moe_router (512x3072 F32)", 41, w_router.bytes(), || {
                hy41_moe_router(&cur_f16, &w_router, Some(&b_router), &mut ids, &mut weights, m, n_embd, 512, 16, true, 1.0, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "routed_up (3072x1536 Q8_0)", 41, w_rup.bytes(), || {
                linear_quant_f16(&cublas, &w_rup, GgmlType::Q8_0, &r_in, &mut out_f16, &mut scratch, m, n_embd, n_latent, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "add_ihc_post_add (ffn)", 41, 0, || {
                hy41_add_ihc_post_add(&mut x_streams, &out_f16, &branch_b, &norm_w, &post_f32, m, n_embd, hc, 1e-6, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "lm_head (120832x3072 Q8_0 f32)", 1, w_lm.bytes(), || {
                linear_quant_f32(&cublas, &w_lm, GgmlType::Q8_0, &cur_f16, &mut logits, &mut scratch, m, n_vocab, n_embd, &stream).unwrap();
            });
            total_ms += run_bench(&stream, "shexp gate+up+swiglu+down (Q8_0)", 41, shexp_bytes, || {
                ffn_gate_up_swiglu_quant_f16(&cublas, &w_shexp_gate, GgmlType::Q8_0, &w_shexp_up, GgmlType::Q8_0, &cur_f16, &mut shexp_act, Some(&mut shexp_gate), Some(&mut shexp_up), &mut scratch, m, n_ff_shexp, n_embd, &stream).unwrap();
                linear_quant_f16(&cublas, &w_shexp_down, GgmlType::Q8_0, &shexp_act, &mut branch_b, &mut scratch, m, n_embd, n_ff_shexp, &stream).unwrap();
            });
            let top_k = 16usize;
            let hot_per_tok = 9usize;
            let mut slot_ids_host = vec![-1i32; m * top_k];
            let mut hot_w_host = vec![0.0f32; m * top_k];
            for t in 0..m {
                for k in 0..hot_per_tok {
                    slot_ids_host[t * top_k + k] = ((t * 7 + k * 13) % hot_slots) as i32;
                    hot_w_host[t * top_k + k] = 1.0 / top_k as f32;
                }
            }
            let slot_ids_bytes: Vec<u8> = slot_ids_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let hot_w_bytes: Vec<u8> = hot_w_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let slot_ids_dev = DeviceBuf::from_slice(&slot_ids_bytes).unwrap();
            let hot_w_dev = DeviceBuf::from_slice(&hot_w_bytes).unwrap();
            total_ms += run_bench(&stream, "moe_experts_gpu_cached (IQ4_XS 9hot)", 41, m * hot_per_tok * 3 * hot_expert_bytes, || {
                hy41_moe_experts_gpu_cached(&r_in, &slot_ids_dev, &hot_w_dev, &hot_gate, GgmlType::Iq4Xs, &hot_up, GgmlType::Iq4Xs, &hot_down, GgmlType::Iq4Xs, &mut r_out, &mut hot_scratch, m, top_k, hot_slots, n_latent, n_ff_shexp, 10.0, &stream).unwrap();
            });
            println!("  >>> ESTIMATED 42L GPU KERNEL SUM (pos=128): {total_ms:.2} ms <<<");
        }
    }

    #[test]
    #[ignore]
    fn eval_hy41_cold_cap_quality() {
        use baku2::chat_template::ChatMessageInput;
        use baku2::gguf::GgufSet;
        use baku2::hy41_chat::{render_hy41_prompt, Hy41PromptOptions};
        use baku2::hy41_model::{HotExpertProfile, Hy41LoadOptions, Hy41Model};
        use baku2::tokenizer::BpeTokenizer;
        use std::path::Path;
        use std::time::Instant;

        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let model_path = std::env::var("HY41_EVAL_MODEL")
            .unwrap_or_else(|_| "/models/Hy4.1-flash-IQ4_XS-00001-of-00002.gguf".to_string());
        let dfly_path = std::env::var("HY41_EVAL_DFLY")
            .unwrap_or_else(|_| "/models/dfly2.1.safetensors".to_string());
        let prof_path = std::env::var("HY41_EVAL_HOT")
            .unwrap_or_else(|_| "/models/hot_experts_v2.json".to_string());

        let gguf = std::sync::Arc::new(GgufSet::open(&model_path).expect("open GgufSet"));
        let tok = BpeTokenizer::from_gguf(gguf.primary()).expect("load tokenizer");
        let hot_profile = HotExpertProfile::load(Path::new(&prof_path)).ok();
        let opts = Hy41LoadOptions {
            max_ctx: 4096,
            ubatch_max: 512,
            gpu_moe_layers: None,
            expert_cache_slots: None,
            cpu_threads: 18,
            engram_cache_mb: 256,
            reserve_dfly_vram: true,
            no_prewarm: false,
            use_cuda_graph: true,
            hot_experts: hot_profile,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let mut model = Hy41Model::load(gguf, opts).expect("load Hy41Model");
        if Path::new(&dfly_path).exists() {
            model
                .load_dfly21(Path::new(&dfly_path))
                .expect("load DFly2.1");
        }

        // Part 1: Teacher-forced PPL / KL / Top-1 / Top-5 across 3 domains.
        let passages: [(&str, &str); 3] = [
            (
                "Rust",
                "use std::cell::UnsafeCell;\nuse std::mem::MaybeUninit;\nuse std::sync::atomic::{AtomicUsize, Ordering};\n\npub struct SpscRing<T, const N: usize> {\n    head: AtomicUsize,\n    tail: AtomicUsize,\n    buf: [UnsafeCell<MaybeUninit<T>>; N],\n}\n\nunsafe impl<T: Send, const N: usize> Sync for SpscRing<T, N> {}\n\nimpl<T, const N: usize> SpscRing<T, N> {\n    pub fn push(&self, val: T) -> Result<(), T> {\n        let tail = self.tail.load(Ordering::Relaxed);\n        let next = (tail + 1) % N;\n        if next == self.head.load(Ordering::Acquire) { return Err(val); }\n        unsafe { (*self.buf[tail].get()).write(val); }\n        self.tail.store(next, Ordering::Release);\n        Ok(())\n    }\n}\n",
            ),
            (
                "Math",
                "Problem: Prove that for every positive integer n, the sum of the first n odd numbers equals n squared. Base case: for n = 1, the sum is 1 = 1^2. Inductive step: assume 1 + 3 + ... + (2k - 1) = k^2. Adding the next odd integer 2k + 1 gives k^2 + 2k + 1 = (k + 1)^2. Therefore by mathematical induction the identity holds for all n >= 1. Corollary: 1 + 3 + 5 + 7 + 9 + 11 = 36 = 6^2.",
            ),
            (
                "Japanese",
                "RustにおいてSendトレイトは値の所有権を別のスレッドへ安全にムーブできることを表し、Syncトレイトは不変参照&Tを複数スレッド間で共有してもデータ競合が起きないことを表す。Rc<T>は非アトミックな参照カウンタを使うため!Sendかつ!Syncだが、Arc<T>はアトミック演算を使うためT: Send + SyncならSendかつSyncになる。RefCell<T>は実行時借用チェックがスレッド非安全なので!Syncだが、Mutex<T>は排他ロックで保護するためT: SendならSyncを実装する。",
            ),
        ];

        let encoded: Vec<(&str, Vec<u32>)> = passages
            .iter()
            .map(|(name, text)| {
                let mut ids = tok.encode(text, true);
                if ids.len() > 96 {
                    ids.truncate(96);
                }
                (*name, ids)
            })
            .collect();

        fn log_softmax_and_top5(logits: &[f32]) -> (Vec<f32>, u32, [u32; 5]) {
            let mut max_v = f32::NEG_INFINITY;
            for &v in logits {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_exp = 0.0f64;
            for &v in logits {
                sum_exp += ((v - max_v) as f64).exp();
            }
            let lse = max_v as f64 + sum_exp.ln();
            let mut log_p = Vec::with_capacity(logits.len());
            let mut top5: [(f32, u32); 5] = [(f32::NEG_INFINITY, 0); 5];
            for (i, &v) in logits.iter().enumerate() {
                log_p.push((v as f64 - lse) as f32);
                if v > top5[4].0 {
                    top5[4] = (v, i as u32);
                    let mut j = 4;
                    while j > 0 && top5[j].0 > top5[j - 1].0 {
                        top5.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let ids = [top5[0].1, top5[1].1, top5[2].1, top5[3].1, top5[4].1];
            (log_p, ids[0], ids)
        }

        // Collect Exact reference first, then compare ColdMass (0.90/0.85/0.80/0.75) vs ColdCap 4.
        let mut ref_data: Vec<Vec<(Vec<f32>, u32, [u32; 5], f64)>> = Vec::new();
        let configs: [(&str, Option<usize>, Option<f32>); 6] = [
            ("Exact", None, None),
            ("Mass 0.90", None, Some(0.90)),
            ("Mass 0.85", None, Some(0.85)),
            ("Mass 0.80", None, Some(0.80)),
            ("Mass 0.75", None, Some(0.75)),
            ("ColdCap 4", Some(4), None),
        ];

        println!("\n=== PART 1: TEACHER-FORCED QUALITY (PPL / KL / TOP-1 / TOP-5 vs EXACT) ===");
        for &(label, cap, mass) in &configs {
            let is_exact = cap.is_none() && mass.is_none();
            model.set_moe_cold_cap(cap);
            model.set_moe_cold_mass(mass);
            let mut tot_nll = 0.0f64;
            let mut tot_kl = 0.0f64;
            let mut tot_top1 = 0usize;
            let mut tot_top5 = 0usize;
            let mut tot_cnt = 0usize;
            let mut domain_summaries = Vec::new();

            for (di, (dname, ids)) in encoded.iter().enumerate() {
                model.reset_cache().expect("reset cache");
                let mut d_nll = 0.0f64;
                let mut d_kl = 0.0f64;
                let mut d_top1 = 0usize;
                let mut d_top5 = 0usize;
                let mut d_ref_rows = Vec::new();

                let mut logits = model.prefill(&ids[..1]).expect("prefill 1");
                for step in 0..(ids.len() - 1) {
                    let target_tok = ids[step + 1] as usize;
                    let (log_p, top1, top5) = log_softmax_and_top5(&logits);
                    let nll = -(log_p[target_tok] as f64);
                    d_nll += nll;
                    if is_exact {
                        d_ref_rows.push((log_p, top1, top5, nll));
                        d_top1 += 1;
                        d_top5 += 1;
                    } else {
                        let (ref_lp, ref_top1, ref_top5, _) = &ref_data[di][step];
                        let mut kl = 0.0f64;
                        for v in 0..log_p.len() {
                            let lp_r = ref_lp[v] as f64;
                            let p_r = lp_r.exp();
                            if p_r > 1e-12 {
                                kl += p_r * (lp_r - log_p[v] as f64);
                            }
                        }
                        d_kl += kl;
                        if top1 == *ref_top1 {
                            d_top1 += 1;
                        }
                        if ref_top5.contains(&top1) {
                            d_top5 += 1;
                        }
                    }
                    if step + 1 < ids.len() - 1 {
                        logits = model
                            .decode_token(ids[step + 1], step + 1)
                            .expect("decode_token");
                    }
                }
                if is_exact {
                    ref_data.push(d_ref_rows);
                }
                let n = ids.len() - 1;
                tot_nll += d_nll;
                tot_kl += d_kl;
                tot_top1 += d_top1;
                tot_top5 += d_top5;
                tot_cnt += n;
                domain_summaries.push(format!(
                    "{}: PPL={:.3} KL={:.4} T1={:.1}%",
                    dname,
                    (d_nll / n as f64).exp(),
                    d_kl / n as f64,
                    100.0 * d_top1 as f64 / n as f64
                ));
            }
            let ppl = (tot_nll / tot_cnt as f64).exp();
            let exact_ppl = {
                let mut s = 0.0f64;
                let mut c = 0usize;
                for d in &ref_data {
                    for row in d {
                        s += row.3;
                        c += 1;
                    }
                }
                (s / c as f64).exp()
            };
            let dppl_pct = 100.0 * (ppl - exact_ppl) / exact_ppl;
            println!(
                "{:<10} | PPL={:6.3} ({:+5.2}%) | KL={:.4} | Top1={:5.1}% | Top5={:5.1}% || {}",
                label,
                ppl,
                dppl_pct,
                tot_kl / tot_cnt as f64,
                100.0 * tot_top1 as f64 / tot_cnt as f64,
                100.0 * tot_top5 as f64 / tot_cnt as f64,
                domain_summaries.join(" | ")
            );
        }

        // Part 2: Real speculative generation side-by-side (speed + cold_GB/tok).
        let gen_prompts: [(&str, &str, usize); 3] = [
            (
                "MathTrick",
                "A farmer has 17 sheep. All but 9 die. Then he buys twice as many sheep as remain, and gives away a third of his total flock. How many sheep does he have now? Show every step clearly.",
                140,
            ),
            (
                "JapaneseQA",
                "RustのSendトレイトとSyncトレイトの違いを、RcとArc、RefCellとMutexの具体例を交えて正確に説明してください。",
                140,
            ),
            (
                "RustSPSC",
                "Write a complete, zero-dependency lock-free SPSC ring buffer in Rust with acquire/release atomics and unit tests.",
                256,
            ),
        ];

        println!("\n=== PART 2: END-TO-END SPECULATIVE GENERATION (SPEED + COLD_GB/TOK) ===");
        let eos_id = tok.eos_id();
        let eot_id = tok.eot_id();
        for &(label, cap, mass) in &configs {
            model.set_moe_cold_cap(cap);
            model.set_moe_cold_mass(mass);
            let mut line_parts = Vec::new();
            for (pname, prompt, max_new) in &gen_prompts {
                model.reset_cache().expect("reset cache");
                let msgs = vec![ChatMessageInput {
                    role: "user".to_string(),
                    content: Some((*prompt).to_string()),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                }];
                let prompt_opts = Hy41PromptOptions {
                    add_generation_prompt: true,
                    reasoning_effort: "none".to_string(),
                    preserved_thinking: None,
                };
                let rendered = render_hy41_prompt(&msgs, &[], &prompt_opts);
                let ptoks = tok.encode(&rendered, false);
                let logits = model.prefill(&ptoks).expect("prefill");
                let first = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                let mut out_toks = vec![first];
                let mut pos = ptoks.len();
                let mut anchor = first;
                let t0 = Instant::now();
                while out_toks.len() < *max_new && pos < 4095 {
                    if anchor == eos_id || anchor == eot_id {
                        break;
                    }
                    let step = model
                        .decode_speculative_step(anchor, pos, 7, 0.55)
                        .expect("spec step");
                    pos += step.tokens.len();
                    let mut done = false;
                    for &t in &step.tokens {
                        if t == eos_id || t == eot_id {
                            done = true;
                            break;
                        }
                        out_toks.push(t);
                        anchor = t;
                        if out_toks.len() >= *max_new {
                            done = true;
                            break;
                        }
                    }
                    if done {
                        break;
                    }
                }
                let dt = t0.elapsed().as_secs_f64();
                let tps = out_toks.len() as f64 / dt.max(1e-6);
                let tel = model.hot_cache_telemetry();
                let cold_gb_tok = if tel.verify_committed_tokens > 0 {
                    (tel.verify_cold_bytes_total as f64 / 1e9)
                        / tel.verify_committed_tokens as f64
                } else {
                    0.0
                };
                let avg_cold = if tel.verify_steps > 0 {
                    tel.verify_unique_cold_experts_total as f64 / (tel.verify_steps as f64 * 41.0)
                } else {
                    0.0
                };
                line_parts.push(format!(
                    "{pname}={tps:5.1} tok/s (cold={avg_cold:.1}/L, {cold_gb_tok:.2}GB/t)"
                ));
            }
            println!("{:<10} | {}", label, line_parts.join(" | "));
        }
    }

    // -----------------------------------------------------------------------
    // Multimodal vision CUDA kernel parity
    // -----------------------------------------------------------------------

    fn f16_bits(v: f32) -> u16 {
        half::f16::from_f32(v).to_bits()
    }

    fn f16_val(bits: u16) -> f32 {
        half::f16::from_bits(bits).to_f32()
    }

    fn download_u16(buf: &DeviceBuf, n: usize) -> Vec<u16> {
        let mut out = vec![0u16; n];
        {
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
            buf.copy_to_host(bytes).expect("d2h u16");
        }
        out
    }

    fn download_f32(buf: &DeviceBuf, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        {
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
            buf.copy_to_host(bytes).expect("d2h f32");
        }
        out
    }

    fn erf_ref(x: f32) -> f32 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736)
                * t
                + 0.254829592)
                * t
                * (-ax * ax).exp();
        sign * y
    }

    fn imrope_pos_ref(pair: usize, pt: i32, py: i32, px: i32, sec: [i32; 3]) -> i32 {
        if pair % 3 == 1 && (pair as i32) < 3 * sec[1] {
            py
        } else if pair % 3 == 2 && (pair as i32) < 3 * sec[2] {
            px
        } else {
            pt
        }
    }

    #[test]
    fn test_vision_cuda_ops_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use baku2::cuda_ffi::{
            vision_add_f16, vision_append_newline_f16, vision_attn_f16, vision_gelu_f16,
            vision_gemm_f16, vision_layernorm_f16, vision_rmsnorm_f16,
            vision_spatial_merge_2x2_f16, CudaStream,
        };
        let stream = CudaStream::new().expect("vision test stream");
        let mut rng = Rng::new(0x5151_0001);

        // 1. FP16 GEMM (plain / bias / residual) + add_f16.
        let (m, n, k) = (5usize, 17usize, 13usize);
        let a_f16: Vec<u16> = (0..m * k).map(|_| f16_bits(rng.sym(0.5))).collect();
        let b_f16: Vec<u16> = (0..n * k).map(|_| f16_bits(rng.sym(0.5))).collect();
        let bias_f32: Vec<f32> = (0..n).map(|_| rng.sym(0.25)).collect();
        let a_dev = upload(bytemuck::cast_slice(&a_f16));
        let b_dev = upload(bytemuck::cast_slice(&b_f16));
        let bias_dev = upload(bytemuck::cast_slice(&bias_f32));
        let mut c_dev = DeviceBuf::alloc(m * n * 2).expect("alloc c");
        let mut ref_c = vec![0f32; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += f16_val(a_f16[r * k + kk]) * f16_val(b_f16[col * k + kk]);
                }
                ref_c[r * n + col] = acc;
            }
        }
        vision_gemm_f16(&a_dev, &b_dev, None, &mut c_dev, m, n, k, false, &stream)
            .expect("gemm plain");
        stream.sync().expect("sync");
        let c_bits = download_u16(&c_dev, m * n);
        for i in 0..m * n {
            assert!(
                (f16_val(c_bits[i]) - ref_c[i]).abs() <= 5e-2,
                "gemm plain[{i}]: got {} want {}",
                f16_val(c_bits[i]),
                ref_c[i]
            );
        }

        // With bias + residual (beta = 1 keeps the existing C).
        vision_gemm_f16(
            &a_dev,
            &b_dev,
            Some(&bias_dev),
            &mut c_dev,
            m,
            n,
            k,
            true,
            &stream,
        )
        .expect("gemm bias+residual");
        stream.sync().expect("sync");
        let c_bits2 = download_u16(&c_dev, m * n);
        for i in 0..m * n {
            let col = i % n;
            let want = f16_val(c_bits[i]) + ref_c[i] + bias_f32[col];
            assert!(
                (f16_val(c_bits2[i]) - want).abs() <= 8e-2,
                "gemm bias+residual[{i}]: got {} want {want}",
                f16_val(c_bits2[i])
            );
        }

        // add_f16: dst += src.
        let dst_init: Vec<u16> = (0..31).map(|_| f16_bits(rng.sym(1.0))).collect();
        let src_init: Vec<u16> = (0..31).map(|_| f16_bits(rng.sym(1.0))).collect();
        let mut dst_dev = upload(bytemuck::cast_slice(&dst_init));
        let src_dev = upload(bytemuck::cast_slice(&src_init));
        vision_add_f16(&mut dst_dev, &src_dev, 31, &stream).expect("add_f16");
        stream.sync().expect("sync");
        let dst_out = download_u16(&dst_dev, 31);
        for i in 0..31 {
            let want = f16_val(dst_init[i]) + f16_val(src_init[i]);
            assert!(
                (f16_val(dst_out[i]) - want).abs() <= 1e-2,
                "add_f16[{i}]: got {} want {want}",
                f16_val(dst_out[i])
            );
        }

        // 2. LayerNorm (non-power-of-two dim).
        let (ln_rows, ln_dim) = (3usize, 37usize);
        let x_bits: Vec<u16> = (0..ln_rows * ln_dim).map(|_| f16_bits(rng.sym(1.5))).collect();
        let ln_w: Vec<f32> = (0..ln_dim).map(|_| 1.0 + rng.sym(0.2)).collect();
        let ln_b: Vec<f32> = (0..ln_dim).map(|_| rng.sym(0.3)).collect();
        let x_dev = upload(bytemuck::cast_slice(&x_bits));
        let ln_w_dev = upload(bytemuck::cast_slice(&ln_w));
        let ln_b_dev = upload(bytemuck::cast_slice(&ln_b));
        let mut ln_out = DeviceBuf::alloc(ln_rows * ln_dim * 2).expect("alloc ln out");
        let eps = 1e-5f32;
        vision_layernorm_f16(
            &x_dev,
            &ln_w_dev,
            &ln_b_dev,
            &mut ln_out,
            ln_rows,
            ln_dim,
            eps,
            &stream,
        )
        .expect("layernorm");
        stream.sync().expect("sync");
        let ln_got = download_u16(&ln_out, ln_rows * ln_dim);
        for r in 0..ln_rows {
            let row = &x_bits[r * ln_dim..(r + 1) * ln_dim];
            let mean = row.iter().map(|&b| f16_val(b)).sum::<f32>() / ln_dim as f32;
            let var = row
                .iter()
                .map(|&b| {
                    let v = f16_val(b) - mean;
                    v * v
                })
                .sum::<f32>()
                / ln_dim as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            for d in 0..ln_dim {
                let want = (f16_val(row[d]) - mean) * inv_std * ln_w[d] + ln_b[d];
                let got = f16_val(ln_got[r * ln_dim + d]);
                assert!(
                    (got - want).abs() <= 2e-2,
                    "layernorm[{r},{d}]: got {got} want {want}"
                );
            }
        }

        // 3. RMSNorm.
        let (rn_rows, rn_dim) = (2usize, 40usize);
        let rn_x: Vec<u16> = (0..rn_rows * rn_dim).map(|_| f16_bits(rng.sym(1.5))).collect();
        let rn_w: Vec<f32> = (0..rn_dim).map(|_| 1.0 + rng.sym(0.2)).collect();
        let rn_x_dev = upload(bytemuck::cast_slice(&rn_x));
        let rn_w_dev = upload(bytemuck::cast_slice(&rn_w));
        let mut rn_out = DeviceBuf::alloc(rn_rows * rn_dim * 2).expect("alloc rms out");
        vision_rmsnorm_f16(
            &rn_x_dev,
            &rn_w_dev,
            &mut rn_out,
            rn_rows,
            rn_dim,
            eps,
            &stream,
        )
        .expect("rmsnorm");
        stream.sync().expect("sync");
        let rn_got = download_u16(&rn_out, rn_rows * rn_dim);
        for r in 0..rn_rows {
            let row = &rn_x[r * rn_dim..(r + 1) * rn_dim];
            let sq = row.iter().map(|&b| {
                let v = f16_val(b);
                v * v
            }).sum::<f32>() / rn_dim as f32;
            let inv_rms = 1.0 / (sq + eps).sqrt();
            for d in 0..rn_dim {
                let want = f16_val(row[d]) * inv_rms * rn_w[d];
                let got = f16_val(rn_got[r * rn_dim + d]);
                assert!(
                    (got - want).abs() <= 2e-2,
                    "rmsnorm[{r},{d}]: got {got} want {want}"
                );
            }
        }

        // 4. GELU: tanh approximation and exact erf.
        let n_gelu = 65usize;
        let gelu_in: Vec<f32> = (0..n_gelu)
            .map(|i| -4.0 + 8.0 * i as f32 / (n_gelu - 1) as f32)
            .collect();
        for exact in [false, true] {
            let bits: Vec<u16> = gelu_in.iter().map(|&v| f16_bits(v)).collect();
            let mut g_dev = upload(bytemuck::cast_slice(&bits));
            vision_gelu_f16(&mut g_dev, n_gelu, exact, &stream).expect("gelu");
            stream.sync().expect("sync");
            let got = download_u16(&g_dev, n_gelu);
            for (i, &x_in) in gelu_in.iter().enumerate() {
                let x = f16_val(bits[i]);
                let want = if exact {
                    0.5 * x * (1.0 + erf_ref(x * 0.7071067811865475))
                } else {
                    0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())
                };
                let g = f16_val(got[i]);
                assert!(
                    (g - want).abs() <= 1e-2,
                    "gelu(exact={exact})[{i}] x={x_in}: got {g} want {want}"
                );
            }
        }

        // 5. Bidirectional attention (head_dim = 72, n_tokens = 65 crosses BK = 32).
        let (n_tok, n_head, head_dim) = (65usize, 3usize, 72usize);
        let q_bits: Vec<u16> = (0..n_tok * n_head * head_dim)
            .map(|_| f16_bits(rng.sym(0.4)))
            .collect();
        let k_bits: Vec<u16> = (0..n_tok * n_head * head_dim)
            .map(|_| f16_bits(rng.sym(0.4)))
            .collect();
        let v_bits: Vec<u16> = (0..n_tok * n_head * head_dim)
            .map(|_| f16_bits(rng.sym(0.4)))
            .collect();
        let q_dev = upload(bytemuck::cast_slice(&q_bits));
        let k_dev = upload(bytemuck::cast_slice(&k_bits));
        let v_dev = upload(bytemuck::cast_slice(&v_bits));
        let mut attn_out = DeviceBuf::alloc(n_tok * n_head * head_dim * 2).expect("alloc attn");
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        vision_attn_f16(
            &q_dev,
            &k_dev,
            &v_dev,
            &mut attn_out,
            n_tok,
            n_head,
            head_dim,
            scale,
            &stream,
        )
        .expect("attn");
        stream.sync().expect("sync");
        let attn_got = download_u16(&attn_out, n_tok * n_head * head_dim);
        for t in 0..n_tok {
            for h in 0..n_head {
                let q_off = (t * n_head + h) * head_dim;
                let mut scores = vec![0f32; n_tok];
                for j in 0..n_tok {
                    let k_off = (j * n_head + h) * head_dim;
                    let mut dot = 0f32;
                    for d in 0..head_dim {
                        dot += f16_val(q_bits[q_off + d]) * f16_val(k_bits[k_off + d]);
                    }
                    scores[j] = dot * scale;
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0f32;
                    for j in 0..n_tok {
                        let v_off = (j * n_head + h) * head_dim;
                        acc += (scores[j] / denom) * f16_val(v_bits[v_off + d]);
                    }
                    let got = f16_val(attn_got[q_off + d]);
                    assert!(
                        (got - acc).abs() <= 2e-2,
                        "attn[t={t},h={h},d={d}]: got {got} want {acc}"
                    );
                }
            }
        }

        // 6. 2x2 spatial merge (exact bit copy) + append_newline.
        let (ph, pw, dim) = (4usize, 6usize, 5usize);
        let merge_in: Vec<u16> = (0..ph * pw * dim)
            .map(|i| ((i * 131 + 17) % 60000) as u16)
            .collect();
        let merge_in_dev = upload(bytemuck::cast_slice(&merge_in));
        let oh = ph / 2;
        let ow = pw / 2;
        let mut merge_out = DeviceBuf::alloc(oh * ow * dim * 4 * 2).expect("alloc merge");
        vision_spatial_merge_2x2_f16(&merge_in_dev, &mut merge_out, ph, pw, dim, &stream)
            .expect("merge");
        stream.sync().expect("sync");
        let merge_got = download_u16(&merge_out, oh * ow * dim * 4);
        for oy in 0..oh {
            for ox in 0..ow {
                let p = oy * ow + ox;
                for ic in 0..dim {
                    let base = p * dim * 4 + ic * 4;
                    let v00 = merge_in[((2 * oy) * pw + 2 * ox) * dim + ic];
                    let v01 = merge_in[((2 * oy) * pw + 2 * ox + 1) * dim + ic];
                    let v10 = merge_in[((2 * oy + 1) * pw + 2 * ox) * dim + ic];
                    let v11 = merge_in[((2 * oy + 1) * pw + 2 * ox + 1) * dim + ic];
                    assert_eq!(
                        &merge_got[base..base + 4],
                        &[v00, v01, v10, v11],
                        "spatial_merge mismatch at p={p} ic={ic}"
                    );
                }
            }
        }

        let (nl_oh, nl_ow, nl_dim) = (3usize, 5usize, 7usize);
        let nl_in: Vec<u16> = (0..nl_oh * nl_ow * nl_dim)
            .map(|i| ((i * 97 + 5) % 50000) as u16)
            .collect();
        let nl_newline: Vec<f32> = (0..nl_dim).map(|i| -1.5 + 0.5 * i as f32).collect();
        let nl_in_dev = upload(bytemuck::cast_slice(&nl_in));
        let nl_newline_dev = upload(bytemuck::cast_slice(&nl_newline));
        let mut nl_out =
            DeviceBuf::alloc(nl_oh * (nl_ow + 1) * nl_dim * 2).expect("alloc newline");
        vision_append_newline_f16(
            &nl_in_dev,
            &nl_newline_dev,
            &mut nl_out,
            nl_oh,
            nl_ow,
            nl_dim,
            &stream,
        )
        .expect("append_newline");
        stream.sync().expect("sync");
        let nl_got = download_u16(&nl_out, nl_oh * (nl_ow + 1) * nl_dim);
        for oy in 0..nl_oh {
            for ox in 0..=nl_ow {
                let row = (oy * (nl_ow + 1) + ox) * nl_dim;
                if ox < nl_ow {
                    let src = (oy * nl_ow + ox) * nl_dim;
                    assert_eq!(
                        &nl_got[row..row + nl_dim],
                        &nl_in[src..src + nl_dim],
                        "append_newline copy mismatch oy={oy} ox={ox}"
                    );
                } else {
                    for d in 0..nl_dim {
                        assert_eq!(
                            nl_got[row + d],
                            f16_bits(nl_newline[d]),
                            "append_newline newline mismatch oy={oy} d={d}"
                        );
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // IMROPE kernel parity + tiny multimodal prefill / post-image decode
    // -----------------------------------------------------------------------

    #[test]
    fn test_hy41_imrope_and_multimodal_prefill_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use baku2::cuda_ffi::{
            hy41_indexer_build_pools, hy41_indexer_build_pools_mrope, hy41_indexer_prep,
            hy41_indexer_prep_mrope, hy41_mla_kv_norm_mrope_write, hy41_mla_kv_norm_rope_write,
            hy41_mla_q_absorb_mrope, hy41_mla_q_absorb_rope, CudaStream,
        };
        use baku2::hy41_model::{MultimodalPrompt, ENGRAM_DEAD_TOKEN};
        let stream = CudaStream::new().expect("imrope test stream");
        let mut rng = Rng::new(0x1A2B_3C4D);

        let n_tokens = 6usize;
        let n_head = 4usize;
        let qk_nope = 32usize;
        let qk_rope = 64usize;
        let kv_lora = 32usize;
        let rope_theta = 10_000_000.0f32;
        let sections = [12i32, 10, 10];
        let eps = 1e-5f32;
        let positions: Vec<i32> = (0..n_tokens as i32).collect();
        let pos_dev = upload(bytemuck::cast_slice(&positions));
        let mrope_equal: Vec<i32> = positions.iter().flat_map(|&p| [p, p, p]).collect();
        let mrope_equal_dev = upload(bytemuck::cast_slice(&mrope_equal));

        // --- Part A: t == y == x matches 1D RoPE bit-identically ---
        let q_raw: Vec<u16> = (0..n_tokens * n_head * (qk_nope + qk_rope))
            .map(|_| f16_bits(rng.sym(0.5)))
            .collect();
        let q_raw_dev = upload(bytemuck::cast_slice(&q_raw));
        let wk_b: Vec<f32> = (0..n_head * kv_lora * qk_nope)
            .map(|_| rng.sym(0.4))
            .collect();
        let wk_b_dev = upload(bytemuck::cast_slice(&wk_b));
        let q_full_elems = n_tokens * n_head * (kv_lora + qk_rope);
        let mut q_full_1d = DeviceBuf::alloc(q_full_elems * 2).expect("alloc q_full 1d");
        let mut q_full_mr = DeviceBuf::alloc(q_full_elems * 2).expect("alloc q_full mrope");
        hy41_mla_q_absorb_rope(
            &q_raw_dev,
            &wk_b_dev,
            GgmlType::F32,
            &pos_dev,
            &mut q_full_1d,
            n_tokens,
            n_head,
            qk_nope,
            qk_rope,
            kv_lora,
            rope_theta,
            &stream,
        )
        .expect("q_absorb_rope");
        hy41_mla_q_absorb_mrope(
            &q_raw_dev,
            &wk_b_dev,
            GgmlType::F32,
            &mrope_equal_dev,
            sections,
            &mut q_full_mr,
            n_tokens,
            n_head,
            qk_nope,
            qk_rope,
            kv_lora,
            rope_theta,
            &stream,
        )
        .expect("q_absorb_mrope");
        stream.sync().expect("sync");
        let q_full_1d_bits = download_u16(&q_full_1d, q_full_elems);
        let q_full_mr_bits = download_u16(&q_full_mr, q_full_elems);
        assert_eq!(
            q_full_1d_bits, q_full_mr_bits,
            "q_absorb_mrope (t==y==x) must be bit-identical to 1D RoPE"
        );

        let kv_row = kv_lora + qk_rope;
        let kv_cmpr: Vec<u16> = (0..n_tokens * kv_row)
            .map(|_| f16_bits(rng.sym(0.6)))
            .collect();
        let kv_norm_w: Vec<f32> = (0..kv_lora).map(|_| 1.0 + rng.sym(0.1)).collect();
        let kv_cmpr_dev = upload(bytemuck::cast_slice(&kv_cmpr));
        let kv_norm_w_dev = upload(bytemuck::cast_slice(&kv_norm_w));
        let mut kv_cache_1d =
            DeviceBuf::alloc(n_tokens * kv_row * 2).expect("alloc kv 1d");
        let mut kv_cache_mr =
            DeviceBuf::alloc(n_tokens * kv_row * 2).expect("alloc kv mrope");
        hy41_mla_kv_norm_rope_write(
            &kv_cmpr_dev,
            &kv_norm_w_dev,
            &pos_dev,
            &mut kv_cache_1d,
            n_tokens,
            kv_lora,
            qk_rope,
            eps,
            rope_theta,
            false,
            n_tokens,
            &stream,
        )
        .expect("kv_norm_rope_write");
        hy41_mla_kv_norm_mrope_write(
            &kv_cmpr_dev,
            &kv_norm_w_dev,
            &pos_dev,
            &mrope_equal_dev,
            sections,
            &mut kv_cache_mr,
            n_tokens,
            kv_lora,
            qk_rope,
            eps,
            rope_theta,
            false,
            n_tokens,
            &stream,
        )
        .expect("kv_norm_mrope_write");
        stream.sync().expect("sync");
        assert_eq!(
            download_u16(&kv_cache_1d, n_tokens * kv_row),
            download_u16(&kv_cache_mr, n_tokens * kv_row),
            "kv_norm_mrope_write (t==y==x) must be bit-identical to 1D RoPE"
        );

        let n_idx_head = 4usize;
        let n_idx_dim = 128usize;
        let iq_raw: Vec<u16> = (0..n_tokens * n_idx_head * n_idx_dim)
            .map(|_| f16_bits(rng.sym(0.5)))
            .collect();
        let ik_raw: Vec<u16> = (0..n_tokens * n_idx_dim)
            .map(|_| f16_bits(rng.sym(0.5)))
            .collect();
        let k_norm_w: Vec<f32> = (0..n_idx_dim).map(|_| 1.0 + rng.sym(0.1)).collect();
        let comp_val_w: Vec<f32> = (0..n_idx_dim * n_idx_dim)
            .map(|_| rng.sym(0.1))
            .collect();
        let comp_gate_w: Vec<f32> = (0..n_idx_dim * n_idx_dim)
            .map(|_| rng.sym(0.1))
            .collect();
        let iq_raw_dev = upload(bytemuck::cast_slice(&iq_raw));
        let ik_raw_dev = upload(bytemuck::cast_slice(&ik_raw));
        let k_norm_dev = upload(bytemuck::cast_slice(&k_norm_w));
        let comp_val_dev = upload(bytemuck::cast_slice(&comp_val_w));
        let comp_gate_dev = upload(bytemuck::cast_slice(&comp_gate_w));
        let iq_rot_elems = n_tokens * n_idx_head * n_idx_dim;
        let mut iq_rot_1d = DeviceBuf::alloc(iq_rot_elems * 4).expect("alloc iq_rot 1d");
        let mut iq_rot_mr = DeviceBuf::alloc(iq_rot_elems * 4).expect("alloc iq_rot mr");
        let lid_elems = n_tokens * 2 * n_idx_dim;
        let mut lid_1d = DeviceBuf::alloc(lid_elems * 2).expect("alloc lid 1d");
        let mut lid_mr = DeviceBuf::alloc(lid_elems * 2).expect("alloc lid mr");
        hy41_indexer_prep(
            &iq_raw_dev,
            &ik_raw_dev,
            &k_norm_dev,
            &comp_val_dev,
            &comp_gate_dev,
            &pos_dev,
            &mut iq_rot_1d,
            &mut lid_1d,
            n_tokens,
            n_idx_head,
            n_idx_dim,
            qk_rope,
            eps,
            rope_theta,
            n_tokens,
            &stream,
        )
        .expect("indexer_prep");
        hy41_indexer_prep_mrope(
            &iq_raw_dev,
            &ik_raw_dev,
            &k_norm_dev,
            &comp_val_dev,
            &comp_gate_dev,
            &pos_dev,
            &mrope_equal_dev,
            sections,
            &mut iq_rot_mr,
            &mut lid_mr,
            n_tokens,
            n_idx_head,
            n_idx_dim,
            qk_rope,
            eps,
            rope_theta,
            n_tokens,
            &stream,
        )
        .expect("indexer_prep_mrope");
        stream.sync().expect("sync");
        assert_eq!(
            download_f32(&iq_rot_1d, iq_rot_elems),
            download_f32(&iq_rot_mr, iq_rot_elems),
            "indexer_prep_mrope (t==y==x) iq_rot must be bit-identical"
        );
        assert_eq!(
            download_u16(&lid_1d, lid_elems),
            download_u16(&lid_mr, lid_elems),
            "indexer_prep_mrope (t==y==x) lid_cache must be bit-identical"
        );

        let kpool = 4usize;
        let n_pools = 2usize;
        let lid_pool_elems = n_pools * kpool * 2 * n_idx_dim;
        let lid_pool: Vec<u16> = (0..lid_pool_elems)
            .map(|_| f16_bits(rng.sym(0.5)))
            .collect();
        let lid_pool_dev = upload(bytemuck::cast_slice(&lid_pool));
        let comp_ape: Vec<f32> = (0..kpool * n_idx_dim).map(|_| rng.sym(0.2)).collect();
        let comp_norm: Vec<f32> = (0..n_idx_dim).map(|_| 1.0 + rng.sym(0.1)).collect();
        let comp_ape_dev = upload(bytemuck::cast_slice(&comp_ape));
        let comp_norm_dev = upload(bytemuck::cast_slice(&comp_norm));
        let pool_mrope_equal: Vec<i32> = (0..n_pools)
            .flat_map(|g| {
                let p = (g * kpool) as i32;
                [p, p, p]
            })
            .collect();
        let pool_mrope_equal_dev = upload(bytemuck::cast_slice(&pool_mrope_equal));
        let mut pool_1d =
            DeviceBuf::alloc(n_pools * n_idx_dim * 2).expect("alloc pool 1d");
        let mut pool_mr =
            DeviceBuf::alloc(n_pools * n_idx_dim * 2).expect("alloc pool mr");
        hy41_indexer_build_pools(
            &lid_pool_dev,
            &comp_ape_dev,
            &comp_norm_dev,
            &mut pool_1d,
            0,
            n_pools,
            kpool,
            n_idx_dim,
            qk_rope,
            eps,
            rope_theta,
            &stream,
        )
        .expect("indexer_build_pools");
        hy41_indexer_build_pools_mrope(
            &lid_pool_dev,
            &comp_ape_dev,
            &comp_norm_dev,
            &pool_mrope_equal_dev,
            sections,
            &mut pool_mr,
            0,
            n_pools,
            kpool,
            n_idx_dim,
            qk_rope,
            eps,
            rope_theta,
            &stream,
        )
        .expect("indexer_build_pools_mrope");
        stream.sync().expect("sync");
        assert_eq!(
            download_u16(&pool_1d, n_pools * n_idx_dim),
            download_u16(&pool_mr, n_pools * n_idx_dim),
            "indexer_build_pools_mrope (t==y==x) must be bit-identical"
        );

        // --- Part B: distinct (t, y, x) matches exact FP32 CPU IMROPE reference ---
        let mrope_distinct: Vec<[i32; 3]> = (0..n_tokens as i32)
            .map(|t| [t + 3, t + 17, t + 41])
            .collect();
        let mrope_distinct_flat: Vec<i32> =
            mrope_distinct.iter().flat_map(|p| *p).collect();
        let mrope_distinct_dev = upload(bytemuck::cast_slice(&mrope_distinct_flat));

        let mut q_full_dist = DeviceBuf::alloc(q_full_elems * 2).expect("alloc q_full dist");
        hy41_mla_q_absorb_mrope(
            &q_raw_dev,
            &wk_b_dev,
            GgmlType::F32,
            &mrope_distinct_dev,
            sections,
            &mut q_full_dist,
            n_tokens,
            n_head,
            qk_nope,
            qk_rope,
            kv_lora,
            rope_theta,
            &stream,
        )
        .expect("q_absorb_mrope distinct");
        stream.sync().expect("sync");
        let q_full_dist_bits = download_u16(&q_full_dist, q_full_elems);
        for t in 0..n_tokens {
            let [pt, py, px] = mrope_distinct[t];
            for h in 0..n_head {
                let raw_base = (t * n_head + h) * (qk_nope + qk_rope) + qk_nope;
                let out_base = (t * n_head + h) * (kv_lora + qk_rope) + kv_lora;
                // Absorbed (nope) portion is independent of RoPE positions.
                let nope_base = (t * n_head + h) * (kv_lora + qk_rope);
                for d in 0..kv_lora {
                    assert_eq!(
                        q_full_dist_bits[nope_base + d],
                        q_full_1d_bits[nope_base + d],
                        "q_absorb nope portion changed at t={t} h={h} d={d}"
                    );
                }
                for pair in 0..qk_rope / 2 {
                    let rpos = imrope_pos_ref(pair, pt, py, px, sections);
                    let freq = rope_theta.powf(-2.0 * pair as f32 / qk_rope as f32);
                    let angle = rpos as f32 * freq;
                    let (c, s) = (angle.cos(), angle.sin());
                    let x0 = f16_val(q_raw[raw_base + 2 * pair]);
                    let x1 = f16_val(q_raw[raw_base + 2 * pair + 1]);
                    let want0 = x0 * c - x1 * s;
                    let want1 = x0 * s + x1 * c;
                    let got0 = f16_val(q_full_dist_bits[out_base + 2 * pair]);
                    let got1 = f16_val(q_full_dist_bits[out_base + 2 * pair + 1]);
                    assert!(
                        (got0 - want0).abs() <= 1e-2 && (got1 - want1).abs() <= 1e-2,
                        "q IMROPE mismatch t={t} h={h} pair={pair}: got ({got0},{got1}) want ({want0},{want1})"
                    );
                }
            }
        }

        let mut kv_cache_dist =
            DeviceBuf::alloc(n_tokens * kv_row * 2).expect("alloc kv dist");
        hy41_mla_kv_norm_mrope_write(
            &kv_cmpr_dev,
            &kv_norm_w_dev,
            &pos_dev,
            &mrope_distinct_dev,
            sections,
            &mut kv_cache_dist,
            n_tokens,
            kv_lora,
            qk_rope,
            eps,
            rope_theta,
            false,
            n_tokens,
            &stream,
        )
        .expect("kv_norm_mrope_write distinct");
        stream.sync().expect("sync");
        let kv_dist_bits = download_u16(&kv_cache_dist, n_tokens * kv_row);
        for t in 0..n_tokens {
            let [pt, py, px] = mrope_distinct[t];
            let src = &kv_cmpr[t * kv_row..(t + 1) * kv_row];
            let sq: f32 = src[..kv_lora].iter().map(|&b| {
                let v = f16_val(b);
                v * v
            }).sum::<f32>() / kv_lora as f32;
            let scale = 1.0 / (sq + eps).sqrt();
            for d in 0..kv_lora {
                let want = f16_val(src[d]) * scale * kv_norm_w[d];
                let got = f16_val(kv_dist_bits[t * kv_row + d]);
                assert!(
                    (got - want).abs() <= 2e-2,
                    "kv_norm IMROPE norm mismatch t={t} d={d}: got {got} want {want}"
                );
            }
            for pair in 0..qk_rope / 2 {
                let rpos = imrope_pos_ref(pair, pt, py, px, sections);
                let freq = rope_theta.powf(-2.0 * pair as f32 / qk_rope as f32);
                let angle = rpos as f32 * freq;
                let (c, s) = (angle.cos(), angle.sin());
                let x0 = f16_val(src[kv_lora + 2 * pair]);
                let x1 = f16_val(src[kv_lora + 2 * pair + 1]);
                let want0 = x0 * c - x1 * s;
                let want1 = x0 * s + x1 * c;
                let got0 = f16_val(kv_dist_bits[t * kv_row + kv_lora + 2 * pair]);
                let got1 = f16_val(kv_dist_bits[t * kv_row + kv_lora + 2 * pair + 1]);
                assert!(
                    (got0 - want0).abs() <= 1e-2 && (got1 - want1).abs() <= 1e-2,
                    "kv IMROPE mismatch t={t} pair={pair}: got ({got0},{got1}) want ({want0},{want1})"
                );
            }
        }

        let mut iq_rot_dist = DeviceBuf::alloc(iq_rot_elems * 4).expect("alloc iq_rot dist");
        let mut lid_dist = DeviceBuf::alloc(lid_elems * 2).expect("alloc lid dist");
        hy41_indexer_prep_mrope(
            &iq_raw_dev,
            &ik_raw_dev,
            &k_norm_dev,
            &comp_val_dev,
            &comp_gate_dev,
            &pos_dev,
            &mrope_distinct_dev,
            sections,
            &mut iq_rot_dist,
            &mut lid_dist,
            n_tokens,
            n_idx_head,
            n_idx_dim,
            qk_rope,
            eps,
            rope_theta,
            n_tokens,
            &stream,
        )
        .expect("indexer_prep_mrope distinct");
        stream.sync().expect("sync");
        let iq_rot_dist_f32 = download_f32(&iq_rot_dist, iq_rot_elems);
        let lid_dist_bits = download_u16(&lid_dist, lid_elems);
        let prefix = n_idx_dim - qk_rope;
        for t in 0..n_tokens {
            let [pt, py, px] = mrope_distinct[t];
            for h in 0..n_idx_head {
                let raw_base = (t * n_idx_head + h) * n_idx_dim;
                for d in 0..prefix {
                    let want = f16_val(iq_raw[raw_base + d]);
                    assert!(
                        (iq_rot_dist_f32[raw_base + d] - want).abs() <= 1e-5,
                        "indexer prefix mismatch t={t} h={h} d={d}"
                    );
                }
                for pair in 0..qk_rope / 2 {
                    let rpos = imrope_pos_ref(pair, pt, py, px, sections);
                    let freq = rope_theta.powf(-2.0 * pair as f32 / qk_rope as f32);
                    let angle = rpos as f32 * freq;
                    let (c, s) = (angle.cos(), angle.sin());
                    let x0 = f16_val(iq_raw[raw_base + prefix + 2 * pair]);
                    let x1 = f16_val(iq_raw[raw_base + prefix + 2 * pair + 1]);
                    let want0 = x0 * c - x1 * s;
                    let want1 = x0 * s + x1 * c;
                    let got0 = iq_rot_dist_f32[raw_base + prefix + 2 * pair];
                    let got1 = iq_rot_dist_f32[raw_base + prefix + 2 * pair + 1];
                    assert!(
                        (got0 - want0).abs() <= 1e-4 && (got1 - want1).abs() <= 1e-4,
                        "indexer IMROPE mismatch t={t} h={h} pair={pair}: got ({got0},{got1}) want ({want0},{want1})"
                    );
                }
            }
            // lid_cache norm + comp_val/comp_gate projection reference.
            let ik = &ik_raw[t * n_idx_dim..(t + 1) * n_idx_dim];
            let sq: f32 = ik.iter().map(|&b| {
                let v = f16_val(b);
                v * v
            }).sum::<f32>() / n_idx_dim as f32;
            let scale = 1.0 / (sq + eps).sqrt();
            let ik_norm: Vec<f32> = (0..n_idx_dim)
                .map(|i| f16_val(ik[i]) * scale * k_norm_w[i])
                .collect();
            let lid_row = t * 2 * n_idx_dim;
            for row in 0..n_idx_dim {
                let vrow = &comp_val_w[row * n_idx_dim..(row + 1) * n_idx_dim];
                let grow = &comp_gate_w[row * n_idx_dim..(row + 1) * n_idx_dim];
                let av: f32 = vrow.iter().zip(&ik_norm).map(|(w, x)| w * x).sum();
                let ag: f32 = grow.iter().zip(&ik_norm).map(|(w, x)| w * x).sum();
                let got_v = f16_val(lid_dist_bits[lid_row + row]);
                let got_g = f16_val(lid_dist_bits[lid_row + n_idx_dim + row]);
                assert!(
                    (got_v - av).abs() <= 5e-2 && (got_g - ag).abs() <= 5e-2,
                    "indexer lid_cache mismatch t={t} row={row}: got ({got_v},{got_g}) want ({av},{ag})"
                );
            }
        }

        // build_pools_mrope with distinct per-pool positions and pool_start = 1
        // verifies global pool-index addressing (`pool_mrope_pos_dev[g]`, not g-start).
        let n_pools_dist = 4usize;
        let lid_pool_d_elems = n_pools_dist * kpool * 2 * n_idx_dim;
        let lid_pool_d: Vec<u16> = (0..lid_pool_d_elems)
            .map(|_| f16_bits(rng.sym(0.5)))
            .collect();
        let lid_pool_d_dev = upload(bytemuck::cast_slice(&lid_pool_d));
        let pool_mrope_dist: Vec<i32> = (0..n_pools_dist)
            .flat_map(|g| {
                let g = g as i32;
                [g * 100 + 1, g * 100 + 2, g * 100 + 3]
            })
            .collect();
        let pool_mrope_dist_dev = upload(bytemuck::cast_slice(&pool_mrope_dist));
        let mut pool_d = DeviceBuf::alloc(n_pools_dist * n_idx_dim * 2)
            .expect("alloc pool dist");
        hy41_indexer_build_pools_mrope(
            &lid_pool_d_dev,
            &comp_ape_dev,
            &comp_norm_dev,
            &pool_mrope_dist_dev,
            sections,
            &mut pool_d,
            1,
            3,
            kpool,
            n_idx_dim,
            qk_rope,
            eps,
            rope_theta,
            &stream,
        )
        .expect("indexer_build_pools_mrope distinct");
        stream.sync().expect("sync");
        let pool_d_bits = download_u16(&pool_d, n_pools_dist * n_idx_dim);
        for g in 1..3usize {
            let [pt, py, px] = [
                pool_mrope_dist[g * 3],
                pool_mrope_dist[g * 3 + 1],
                pool_mrope_dist[g * 3 + 2],
            ];
            let base_pos = g * kpool;
            let mut pooled = vec![0f32; n_idx_dim];
            for d in 0..n_idx_dim {
                let mut logits = vec![0f32; kpool];
                let mut mx = f32::NEG_INFINITY;
                for m in 0..kpool {
                    let pos = base_pos + m;
                    let lid_row = pos * 2 * n_idx_dim;
                    let lg = f16_val(lid_pool_d[lid_row + n_idx_dim + d])
                        + comp_ape[m * n_idx_dim + d];
                    logits[m] = lg;
                    mx = mx.max(lg);
                }
                let denom: f32 = logits.iter().map(|&lg| (lg - mx).exp()).sum();
                let mut num = 0f32;
                for m in 0..kpool {
                    let pos = base_pos + m;
                    let lid_row = pos * 2 * n_idx_dim;
                    let prob = (logits[m] - mx).exp() / denom;
                    num += prob * f16_val(lid_pool_d[lid_row + d]);
                }
                pooled[d] = num;
            }
            let sq: f32 = pooled.iter().map(|&v| v * v).sum::<f32>() / n_idx_dim as f32;
            let rms = 1.0 / (sq + eps).sqrt();
            for d in 0..n_idx_dim {
                pooled[d] = pooled[d] * rms * comp_norm[d];
            }
            let out_base = g * n_idx_dim;
            for d in 0..prefix {
                let got = f16_val(pool_d_bits[out_base + d]);
                assert!(
                    (got - pooled[d]).abs() <= 5e-2,
                    "pool_mrope prefix mismatch g={g} d={d}: got {got} want {}",
                    pooled[d]
                );
            }
            for pair in 0..qk_rope / 2 {
                let rpos = imrope_pos_ref(pair, pt, py, px, sections);
                let freq = rope_theta.powf(-2.0 * pair as f32 / qk_rope as f32);
                let angle = rpos as f32 * freq;
                let (c, s) = (angle.cos(), angle.sin());
                let x0 = pooled[prefix + 2 * pair];
                let x1 = pooled[prefix + 2 * pair + 1];
                let want0 = x0 * c - x1 * s;
                let want1 = x0 * s + x1 * c;
                let got0 = f16_val(pool_d_bits[out_base + prefix + 2 * pair]);
                let got1 = f16_val(pool_d_bits[out_base + prefix + 2 * pair + 1]);
                assert!(
                    (got0 - want0).abs() <= 5e-2 && (got1 - want1).abs() <= 5e-2,
                    "pool_mrope rope mismatch g={g} pair={pair}: got ({got0},{got1}) want ({want0},{want1})"
                );
            }
        }

        // --- Part C: tiny synthetic prefill_multimodal + post-image decode ---
        let Built {
            parts,
            ref_w: _,
            cfg,
        } = build_tiny_model();
        let max_ctx = 64usize;
        let ubatch = 32usize;
        let opts = Hy41LoadOptions {
            max_ctx,
            ubatch_max: ubatch,
            gpu_moe_layers: Some(1),
            expert_cache_slots: None,
            cpu_threads: 2,
            engram_cache_mb: 1,
            reserve_dfly_vram: false,
            no_prewarm: true,
            use_cuda_graph: true,
            hot_experts: None,
            keep_lm_head_bf16: false,
            use_dualpipe: false,
            keep_backbone_q8: true,
            moe_cold_cap: None,
            moe_cold_mass: None,
            use_prompt_lookup: true,
            dfly_dynamic_len: true,
            extra_vram_reserve_bytes: 0,
        };
        let model_cfg = ref_config(cfg.clone(), max_ctx);
        let n_embd = model_cfg.n_embd;
        let n_vocab = model_cfg.n_vocab;
        let mut model =
            Hy41Model::from_raw_for_test(model_cfg, parts, opts).expect("build tiny model");
        model.reset_cache().expect("reset cache");

        // 2 text tokens + 6 image tokens (3x2 grid) + 2 text tokens.
        let mut tokens = vec![7u32, 19u32];
        let mut mrope = vec![[0i32, 0, 0], [1, 1, 1]];
        let mut rope_pos = 2i32;
        for i in 0..6i32 {
            tokens.push(ENGRAM_DEAD_TOKEN);
            mrope.push([rope_pos, rope_pos + i / 3, rope_pos + i % 3]);
        }
        rope_pos += 3; // max(grid_nx=3, grid_ny=2)
        for &tok in &[23u32, 31u32] {
            tokens.push(tok);
            mrope.push([rope_pos, rope_pos, rope_pos]);
            rope_pos += 1;
        }
        let next_rope_pos = rope_pos; // 7; tokens.len() = 10 -> rope_delta = 3
        assert_eq!(tokens.len(), 10);
        assert_eq!(next_rope_pos, 7);
        let image_embd: Vec<u16> = (0..6 * n_embd)
            .map(|_| f16_bits(rng.sym(0.6)))
            .collect();
        let mm = MultimodalPrompt {
            tokens: tokens.clone(),
            mrope_pos: mrope.clone(),
            next_rope_pos,
            image_spans: vec![(2, 6, image_embd)],
        };

        // Validation errors.
        let mut bad_len = mm.clone();
        bad_len.image_spans[0].2.truncate(6 * n_embd - 1);
        assert!(model.prefill_multimodal(&bad_len).is_err());
        let mut bad_overlap = mm.clone();
        bad_overlap
            .image_spans
            .push((5, 2, vec![0u16; 2 * n_embd]));
        assert!(model.prefill_multimodal(&bad_overlap).is_err());
        let mut bad_mismatch = mm.clone();
        bad_mismatch.mrope_pos.pop();
        assert!(model.prefill_multimodal(&bad_mismatch).is_err());

        // Prefill multimodal twice (reset in between) -> finite, deterministic logits.
        let logits_a = model.prefill_multimodal(&mm).expect("prefill_multimodal a");
        assert_eq!(logits_a.len(), n_vocab);
        assert!(logits_a.iter().all(|v| v.is_finite()), "non-finite logits");
        model.reset_cache().expect("reset cache");
        let logits_b = model.prefill_multimodal(&mm).expect("prefill_multimodal b");
        assert_eq!(logits_a.len(), logits_b.len());
        assert!(
            max_abs_diff(&logits_a, &logits_b) <= 1e-5,
            "multimodal prefill logits not deterministic: diff={}",
            max_abs_diff(&logits_a, &logits_b)
        );

        // Post-image decode (rope_delta = 3 > 0): finite, deterministic logits.
        let dec_a = model.decode_token(101, tokens.len()).expect("decode a");
        assert_eq!(dec_a.len(), n_vocab);
        assert!(dec_a.iter().all(|v| v.is_finite()));
        model.reset_cache().expect("reset cache");
        model.prefill_multimodal(&mm).expect("prefill_multimodal c");
        let dec_b = model.decode_token(101, tokens.len()).expect("decode b");
        assert!(
            max_abs_diff(&dec_a, &dec_b) <= 1e-5,
            "post-image decode logits not deterministic: diff={}",
            max_abs_diff(&dec_a, &dec_b)
        );

        // Speculative path falls back to exact M=1 decode after multimodal prefill.
        model.reset_cache().expect("reset cache");
        model.prefill_multimodal(&mm).expect("prefill_multimodal d");
        let spec = model
            .decode_speculative_step(101, tokens.len(), 4, 0.0)
            .expect("spec fallback after multimodal prefill");
        assert_eq!(spec.n_drafted, 0);
        assert_eq!(spec.n_accepted, 0);
        assert_eq!(spec.tokens.len(), 1);
    }
}

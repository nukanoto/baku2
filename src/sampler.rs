//! CPU sampler supporting greedy argmax, temperature scaling, top-k and top-p
//! (nucleus) sampling with a deterministic seeded RNG.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::types::SamplingParams;

/// Stateful sampler (holds the seeded RNG stream).
pub struct Sampler {
    params: SamplingParams,
    rng: StdRng,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let rng = StdRng::seed_from_u64(params.seed);
        Self { params, rng }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Sample a token id from raw logits.
    ///
    /// - `temperature <= 0.0` (or non-finite): greedy argmax.
    /// - Otherwise: temperature-scaled softmax restricted to top-k then top-p.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let temperature = self.params.temperature;
        if !(temperature > 0.0) || !temperature.is_finite() {
            return argmax(logits);
        }

        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if v.is_nan() {
                    None
                } else {
                    Some((i as u32, v))
                }
            })
            .collect();
        if candidates.is_empty() {
            return argmax(logits);
        }

        // Descending by logit value (total order handles infinities; ties
        // break by ascending token id to preserve deterministic behavior).
        let top_k = self.params.top_k;
        if top_k > 0 && top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            candidates.truncate(top_k);
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else {
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        // Top-k truncation handled above.

        // Temperature-scaled softmax over the retained candidates.
        let max_logit = candidates[0].1;
        let inv_temp = 1.0f64 / temperature as f64;
        let mut probs: Vec<f64> = candidates
            .iter()
            .map(|&(_, v)| {
                let diff = (v as f64 - max_logit as f64) * inv_temp;
                if diff.is_finite() {
                    diff.exp()
                } else {
                    0.0
                }
            })
            .collect();
        let total: f64 = probs.iter().sum();
        if !(total > 0.0) || !total.is_finite() {
            return candidates[0].0;
        }
        for p in &mut probs {
            *p /= total;
        }

        // Top-p (nucleus) truncation: keep the smallest prefix whose cumulative
        // probability reaches top_p (always at least one token).
        let top_p = self.params.top_p;
        let keep = if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f64;
            let mut keep = 0usize;
            for &p in &probs {
                cum += p;
                keep += 1;
                if cum >= top_p as f64 {
                    break;
                }
            }
            keep.max(1)
        } else if top_p <= 0.0 {
            1
        } else {
            probs.len()
        };
        probs.truncate(keep);
        candidates.truncate(keep);

        let kept_total: f64 = probs.iter().sum();
        if !(kept_total > 0.0) || !kept_total.is_finite() {
            return candidates[0].0;
        }

        let r: f64 = self.rng.gen::<f64>() * kept_total;
        let mut acc = 0.0f64;
        for (i, &(token, _)) in candidates.iter().enumerate() {
            acc += probs[i];
            if r < acc {
                return token;
            }
        }
        candidates[candidates.len() - 1].0
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut found = false;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if !found || v > best_val {
            best_val = v;
            best_idx = i;
            found = true;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32, top_p: f32, top_k: usize, seed: u64) -> SamplingParams {
        SamplingParams {
            temperature,
            top_p,
            top_k,
            seed,
        }
    }

    #[test]
    fn greedy_argmax() {
        let logits = vec![-2.0, 0.5, 3.25, 1.0, 3.0];
        let mut s = Sampler::new(params(0.0, 1.0, 0, 1));
        for _ in 0..10 {
            assert_eq!(s.sample(&logits), 2);
        }
        // Negative temperature also means greedy.
        let mut s = Sampler::new(params(-1.0, 0.95, 64, 1));
        assert_eq!(s.sample(&logits), 2);
        // NaN logits are ignored.
        let mut s = Sampler::new(params(0.0, 1.0, 0, 1));
        assert_eq!(s.sample(&[f32::NAN, -1.0, f32::NAN]), 1);
        // Empty input is handled gracefully.
        assert_eq!(s.sample(&[]), 0);
    }

    #[test]
    fn top_k_restricts_support() {
        // Token 2 dominates, tokens 0 and 1 are close behind; top_k=2 only
        // permits tokens 2 and 1, never token 0.
        let logits = vec![5.0, 5.1, 10.0];
        let mut s = Sampler::new(params(1.0, 1.0, 2, 7));
        for _ in 0..500 {
            let t = s.sample(&logits);
            assert!(t == 1 || t == 2, "sampled forbidden token {t}");
        }
        // top_k=1 always returns the argmax even with temperature > 0.
        let mut s = Sampler::new(params(2.0, 1.0, 1, 9));
        for _ in 0..50 {
            assert_eq!(s.sample(&logits), 2);
        }
    }

    #[test]
    fn top_p_nucleus() {
        // Top token has probability ~0.9999 with low temperature; nucleus with
        // tiny top_p must pick it every time.
        let logits = vec![10.0, 0.0, 0.0];
        let mut s = Sampler::new(params(0.1, 0.001, 0, 123));
        for _ in 0..200 {
            assert_eq!(s.sample(&logits), 0);
        }
        // With two equal tokens and top_p=1, both appear eventually.
        let logits = vec![1.0, 1.0];
        let mut s = Sampler::new(params(1.0, 1.0, 0, 42));
        let mut seen = [false; 2];
        for _ in 0..200 {
            seen[s.sample(&logits) as usize] = true;
        }
        assert!(seen[0] && seen[1]);
        // top_p <= 0 collapses to greedy.
        let mut s = Sampler::new(params(1.0, 0.0, 0, 5));
        let logits = vec![0.1, 0.9, 0.2];
        for _ in 0..20 {
            assert_eq!(s.sample(&logits), 1);
        }
    }

    #[test]
    fn deterministic_for_same_seed() {
        let logits = vec![1.0, 2.0, 0.5, 1.5, 0.25, 3.0];
        let p = params(0.8, 0.9, 5, 2024);
        let mut a = Sampler::new(p.clone());
        let mut b = Sampler::new(p);
        let seq_a: Vec<u32> = (0..64).map(|_| a.sample(&logits)).collect();
        let seq_b: Vec<u32> = (0..64).map(|_| b.sample(&logits)).collect();
        assert_eq!(seq_a, seq_b);

        let mut c = Sampler::new(params(0.8, 0.9, 5, 2025));
        let seq_c: Vec<u32> = (0..64).map(|_| c.sample(&logits)).collect();
        assert_ne!(seq_a, seq_c);
    }

    #[test]
    fn sampling_stays_within_valid_range() {
        let logits = vec![0.1; 10];
        let mut s = Sampler::new(params(1.0, 0.5, 4, 77));
        for _ in 0..100 {
            assert!(s.sample(&logits) < 10);
        }
    }
}

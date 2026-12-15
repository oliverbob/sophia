//! The sampling pipeline: penalties → temperature → top-k → top-p → sample.

use std::collections::HashMap;

use crate::rng::SplitMix64;

/// Sampling configuration (SPEC §3).
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// 0 = greedy (argmax); otherwise softmax scaling.
    pub temperature: f32,
    /// Nucleus mass to keep (0, 1].
    pub top_p: f32,
    /// Keep at most k candidates (0 = disabled).
    pub top_k: u32,
    /// Flat subtraction per token that has appeared at least once.
    pub presence_penalty: f32,
    /// Subtraction scaled by token count.
    pub frequency_penalty: f32,
    /// Multiplicative penalty (llama.cpp style): positive logits divided by
    /// it, negative logits multiplied. 1.0 = disabled.
    pub repeat_penalty: f32,
    /// RNG seed.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleError {
    EmptyLogits,
    NoValidCandidate,
}

impl std::fmt::Display for SampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SampleError::EmptyLogits => write!(f, "empty logits"),
            SampleError::NoValidCandidate => write!(f, "no valid candidate after filtering"),
        }
    }
}

impl std::error::Error for SampleError {}

/// Stateful sampler: tracks generated tokens for penalties and stop checks.
pub struct Sampler {
    cfg: SamplerConfig,
    rng: SplitMix64,
    counts: HashMap<u32, u32>,
    generated: Vec<u32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = cfg.seed;
        Self {
            cfg,
            rng: SplitMix64::new(seed),
            counts: HashMap::new(),
            generated: Vec::new(),
        }
    }

    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    /// Record a produced token (penalty counts + history).
    pub fn record(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
        self.generated.push(token);
    }

    /// One sampling step. Applies the SPEC §3 order of operations.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, SampleError> {
        if logits.is_empty() {
            return Err(SampleError::EmptyLogits);
        }
        let n = logits.len();

        // 1) repeat penalty (multiplicative, llama.cpp style).
        let mut work = vec![0.0f32; n];
        for (i, v) in logits.iter().enumerate() {
            let count = self.counts.get(&(i as u32)).copied().unwrap_or(0);
            if count > 0 && self.cfg.repeat_penalty != 1.0 {
                work[i] = if *v > 0.0 {
                    v / self.cfg.repeat_penalty
                } else {
                    v * self.cfg.repeat_penalty
                };
            } else {
                work[i] = *v;
            }
        }

        // 2) presence + frequency penalties.
        if self.cfg.presence_penalty != 0.0 || self.cfg.frequency_penalty != 0.0 {
            for (i, v) in work.iter_mut().enumerate() {
                let count = self.counts.get(&(i as u32)).copied().unwrap_or(0);
                if count > 0 {
                    if self.cfg.presence_penalty != 0.0 {
                        *v -= self.cfg.presence_penalty;
                    }
                    if self.cfg.frequency_penalty != 0.0 {
                        *v -= self.cfg.frequency_penalty * count as f32;
                    }
                }
            }
        }

        // 3) greedy path.
        if self.cfg.temperature <= 0.0 {
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, v) in work.iter().enumerate() {
                if v.is_nan() {
                    continue;
                }
                if *v > best_val {
                    best_val = *v;
                    best = i;
                }
            }
            if best_val == f32::NEG_INFINITY {
                return Err(SampleError::NoValidCandidate);
            }
            return Ok(best as u32);
        }

        // temperature scaling.
        for v in work.iter_mut() {
            if !v.is_nan() {
                *v /= self.cfg.temperature;
            } else {
                *v = f32::NEG_INFINITY;
            }
        }

        // 4) top-k.
        if self.cfg.top_k > 0 && (self.cfg.top_k as usize) < n {
            // Find the k-th largest value; everything below it is dropped.
            let mut vals: Vec<f32> = work.to_vec();
            vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let threshold = vals[self.cfg.top_k as usize - 1];
            for v in work.iter_mut() {
                if *v < threshold {
                    *v = f32::NEG_INFINITY;
                }
            }
        }

        // 5) top-p (nucleus): softmax, keep the smallest set with mass >= p.
        let mut probs: Vec<(usize, f32)> = work
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, v)| (i, *v))
            .collect();
        if probs.is_empty() {
            return Err(SampleError::NoValidCandidate);
        }
        let max = probs.iter().map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (_, v) in probs.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for (_, v) in probs.iter_mut() {
            *v /= sum;
        }
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut cumulative = 0.0f32;
        let mut cutoff = probs.len();
        for (idx, (_, p)) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= self.cfg.top_p {
                cutoff = idx + 1;
                break;
            }
        }
        let nucleus = &probs[..cutoff.max(1)];
        let nucleus_sum: f32 = nucleus.iter().map(|(_, p)| *p).sum();

        // 6) sample from the nucleus.
        let r = self.rng.next_f32() * nucleus_sum;
        let mut acc = 0.0f32;
        for (idx_token, p) in nucleus {
            acc += p;
            if r <= acc {
                return Ok(*idx_token as u32);
            }
        }
        // Floating-point fallback: last nucleus member.
        Ok(nucleus.last().map(|(t, _)| *t as u32).unwrap_or(0))
    }
}

/// Stop-sequence checker over token ids.
#[derive(Debug, Clone, Default)]
pub struct StopChecker {
    stops: Vec<Vec<u32>>,
}

impl StopChecker {
    pub fn new(stops: Vec<Vec<u32>>) -> Self {
        Self { stops }
    }

    /// True when `generated` ends with any stop sequence.
    pub fn stopped(&self, generated: &[u32]) -> bool {
        self.stops.iter().any(|stop| {
            stop.len() <= generated.len()
                && generated[generated.len() - stop.len()..] == stop[..]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(temperature: f32) -> SamplerConfig {
        SamplerConfig {
            temperature,
            ..Default::default()
        }
    }

    #[test]
    fn greedy_is_argmax() {
        let mut s = Sampler::new(cfg(0.0));
        assert_eq!(s.sample(&[1.0, 5.0, 2.0]).unwrap(), 1);
        assert_eq!(s.sample(&[-1.0, -5.0, -2.0]).unwrap(), 0);
    }

    #[test]
    fn deterministic_given_seed() {
        let logits = [0.3, 2.2, -1.1, 0.9, 4.0];
        let mut a = Sampler::new(cfg(0.8));
        let mut b = Sampler::new(cfg(0.8));
        for _ in 0..50 {
            assert_eq!(a.sample(&logits).unwrap(), b.sample(&logits).unwrap());
        }
    }

    #[test]
    fn top_k_one_is_argmax() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            ..Default::default()
        });
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.1, 9.0, 0.2]).unwrap(), 1);
        }
    }

    #[test]
    fn temperature_matches_known_distribution() {
        // logits [0, ln 3]: softmax -> [0.25, 0.75].
        let mut s = Sampler::new(cfg(1.0));
        let mut counts = [0; 2];
        let trials = 20_000;
        for _ in 0..trials {
            counts[s.sample(&[0.0, 3.0f32.ln()]).unwrap() as usize] += 1;
        }
        let p0 = counts[0] as f32 / trials as f32;
        assert!((p0 - 0.25).abs() < 0.02, "p0 = {p0}");
    }

    #[test]
    fn repeat_penalty_suppresses_seen_tokens() {
        // Without penalty, token 1 wins; with a strong repeat penalty and
        // token 1 already generated, token 2 should win.
        let logits = [0.5, 3.0, 0.4];
        let mut s = Sampler::new(cfg(0.0));
        s.record(1);
        let _ = s.sample(&logits); // just to have history
        let mut p = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 100.0,
            ..Default::default()
        });
        p.record(1);
        // token 1 logit 3.0 / 100 = 0.03 < 0.5 and 0.4
        assert_eq!(p.sample(&logits).unwrap(), 0);
    }

    #[test]
    fn frequency_penalty_scales_with_count() {
        let logits = [0.0, 1.0];
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            frequency_penalty: 2.0,
            ..Default::default()
        });
        s.record(1);
        s.record(1); // count = 2 -> logit 1.0 - 4.0 = -1.0 < 0.0
        assert_eq!(s.sample(&logits).unwrap(), 0);
    }

    #[test]
    fn stop_checker_matches_suffix() {
        let sc = StopChecker::new(vec![vec![7, 8], vec![9]]);
        assert!(!sc.stopped(&[1, 2, 3]));
        assert!(sc.stopped(&[1, 2, 7, 8]));
        assert!(sc.stopped(&[4, 9]));
        assert!(!sc.stopped(&[7])); // partial, not yet
    }

    #[test]
    fn empty_logits_errors() {
        let mut s = Sampler::new(cfg(1.0));
        assert!(matches!(s.sample(&[]), Err(SampleError::EmptyLogits)));
    }
}
//! The decode loop: a `ModelRunner` trait abstracts the forward pass
//! (KV cache lives inside the implementation); this module owns sampling,
//! stopping, and streaming.

use engine_sampling::{Sampler, SamplerConfig, StopChecker};

use crate::types::FinishReason;

/// Abstract forward pass. Implementations own their KV cache and return
/// logits for the last position after consuming `new_tokens`.
pub trait ModelRunner {
    /// Consume `new_tokens` (incremental decode), return next-position logits.
    fn forward(&mut self, new_tokens: &[u32]) -> Result<Vec<f32>, ModelError>;
    /// Reset caches/state for a fresh request.
    fn reset(&mut self);
}

#[derive(Debug, Clone)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model error: {}", self.0)
    }
}

impl std::error::Error for ModelError {}

/// Result of one generation.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub tokens: Vec<u32>,
    pub finish_reason: FinishReason,
}

/// Generate from a prompt token sequence.
pub fn generate_with_prompt(
    runner: &mut dyn ModelRunner,
    prompt: &[u32],
    sampler_cfg: &SamplerConfig,
    stop: &StopChecker,
    max_tokens: usize,
    mut on_token: Option<&mut dyn FnMut(u32)>,
) -> Result<GenerationOutput, ModelError> {
    runner.reset();
    if prompt.is_empty() {
        return Err(ModelError("empty prompt".into()));
    }
    let mut logits = runner.forward(prompt)?;
    let mut sampler = Sampler::new(sampler_cfg.clone());
    let mut tokens: Vec<u32> = Vec::new();

    for _ in 0..max_tokens {
        let token = sampler
            .sample(&logits)
            .map_err(|e| ModelError(format!("sampling failed: {e}")))?;
        tokens.push(token);
        sampler.record(token);
        if let Some(cb) = on_token.as_deref_mut() {
            cb(token);
        }
        if stop.stopped(&tokens) {
            return Ok(GenerationOutput {
                tokens,
                finish_reason: FinishReason::Stop,
            });
        }
        logits = runner.forward(&[token])?;
    }
    Ok(GenerationOutput {
        tokens,
        finish_reason: FinishReason::Length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock runner: logits always favor token `(step % vocab)` — a
    /// deterministic, recognizable sequence.
    struct MockRunner {
        vocab: u32,
        step: usize,
    }

    impl ModelRunner for MockRunner {
        fn forward(&mut self, _new_tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
            let mut logits = vec![0.0f32; self.vocab as usize];
            let target = self.step % (self.vocab as usize);
            logits[target] = 10.0;
            self.step += 1;
            Ok(logits)
        }
        fn reset(&mut self) {
            self.step = 0;
        }
    }

    #[test]
    fn generates_expected_sequence_and_hits_length() {
        let mut runner = MockRunner { vocab: 5, step: 0 };
        let out = generate_with_prompt(
            &mut runner,
            &[1, 2, 3],
            &SamplerConfig { temperature: 0.0, ..Default::default() },
            &StopChecker::default(),
            7,
            None,
        )
        .unwrap();
        assert_eq!(out.tokens, vec![0, 1, 2, 3, 4, 0, 1]);
        assert_eq!(out.finish_reason, FinishReason::Length);
    }

    #[test]
    fn stop_sequence_halts() {
        let mut runner = MockRunner { vocab: 5, step: 0 };
        // Sequence 0,1,2,... — stop when [2,3] appears.
        let out = generate_with_prompt(
            &mut runner,
            &[9],
            &SamplerConfig { temperature: 0.0, ..Default::default() },
            &StopChecker::new(vec![vec![2, 3]]),
            100,
            None,
        )
        .unwrap();
        assert_eq!(out.tokens, vec![0, 1, 2, 3]);
        assert_eq!(out.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn streaming_callback_sees_every_token() {
        let mut runner = MockRunner { vocab: 4, step: 0 };
        let mut seen = Vec::new();
        let out = generate_with_prompt(
            &mut runner,
            &[0],
            &SamplerConfig { temperature: 0.0, ..Default::default() },
            &StopChecker::default(),
            5,
            Some(&mut |t| seen.push(t)),
        )
        .unwrap();
        assert_eq!(seen, out.tokens);
        assert_eq!(seen.len(), 5);
    }

    #[test]
    fn empty_prompt_errors() {
        let mut runner = MockRunner { vocab: 4, step: 0 };
        assert!(generate_with_prompt(
            &mut runner,
            &[],
            &SamplerConfig::default(),
            &StopChecker::default(),
            5,
            None,
        )
        .is_err());
    }
}
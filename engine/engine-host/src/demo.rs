//! Demo backend: a deterministic placeholder `ModelRunner` so the full
//! serving path (HTTP → tokens → decode loop → SSE/JSON) is exercisable
//! before the real Qwen4 weights load (see engine/QUANT_NOTES.md).
//!
//! It cycles a fixed message over an identity byte vocabulary (token `i`
//! is byte `i`), so detokenized output is real, recognizable text. The
//! prompt does not influence output — this is plumbing, not a model.

use engine_api::generate::{ModelError, ModelRunner};

pub const DEMO_MESSAGE: &[u8] = b"seppia-rs demo backend: response OK\n";

pub struct DemoBackend {
    pos: usize,
}

impl DemoBackend {
    pub fn new() -> Self {
        Self { pos: 0 }
    }
}

impl Default for DemoBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelRunner for DemoBackend {
    fn forward(&mut self, _new_tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        let mut logits = vec![0.0f32; 256];
        let next = DEMO_MESSAGE[self.pos % DEMO_MESSAGE.len()];
        logits[next as usize] = 10.0;
        self.pos += 1;
        Ok(logits)
    }

    fn reset(&mut self) {
        self.pos = 0;
    }
}

/// Identity detokenizer: token id → byte → UTF-8 (lossy).
pub fn demo_detokenize(tokens: &[u32]) -> String {
    let bytes: Vec<u8> = tokens.iter().map(|&t| (t % 256) as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_produces_message_cycle() {
        let mut backend = DemoBackend::new();
        let mut tokens = Vec::new();
        // No prefill: start the cycle at position 0.
        for _ in 0..DEMO_MESSAGE.len() {
            let logits = backend.forward(&[]).unwrap();
            let mut best = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for (i, v) in logits.iter().enumerate() {
                if *v > best {
                    best = *v;
                    best_idx = i;
                }
            }
            tokens.push(best_idx as u32);
        }
        let text = demo_detokenize(&tokens);
        assert_eq!(text, String::from_utf8_lossy(DEMO_MESSAGE));
    }

    #[test]
    fn reset_restarts_cycle() {
        let mut backend = DemoBackend::new();
        let _ = backend.forward(&[0]);
        let _ = backend.forward(&[]);
        backend.reset();
        let logits = backend.forward(&[]).unwrap();
        // After reset, first message byte wins again.
        assert!(logits[DEMO_MESSAGE[0] as usize] > 0.0);
    }
}

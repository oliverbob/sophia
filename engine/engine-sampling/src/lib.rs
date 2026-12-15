//! Sampling pipeline (SPEC §3): the exact order of operations is
//! logits → repeat_penalty → presence/frequency → temperature → top_k →
//! top_p → sample. Deterministic given a seed.

pub mod rng;
pub mod sampler;

pub use rng::SplitMix64;
pub use sampler::{SampleError, Sampler, SamplerConfig, StopChecker};
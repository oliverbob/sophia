//! GPU-resident Qwen4 runner.
//!
//! Owns model weights in VRAM and executes the forward pass on the device
//! via the `engine-kernels` CUDA entry points (wrapped by `engine-ffi`).
//! Blocks land incrementally, each validated against the CPU reference in
//! `engine-forward` before the next is wired in.

pub mod runner;

pub use runner::{GpuModel, GpuRunner};
//! OpenAI-compatible API types (SPEC §1–§3).

pub mod generate;
pub mod sse;
pub mod types;

pub use types::{
    ChatCompletion, ChatCompletionChunk, ChatCompletionRequest, ChatMessage, CompletionChoice,
    ChunkChoice, ChunkDelta, FinishReason, ResponseMessage, Usage,
};
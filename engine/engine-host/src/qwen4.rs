//! Qwen4 backend: loads GGUF model and implements ModelRunner.

use std::path::{Path, PathBuf};

use engine_api::generate::{ModelError, ModelRunner};
use engine_forward::qwen4::model::Qwen4Model;

pub struct Qwen4Backend {
    model: Qwen4Model,
}

impl Qwen4Backend {
    pub fn open(path: &str) -> Result<Self, ModelError> {
        let model_path = PathBuf::from(path);
        if !model_path.exists() {
            return Err(ModelError(format!("model path does not exist: {}", model_path.display())));
        }
        
        // Collect all .gguf files in the directory, sorted by name.
        let mut gguf_paths: Vec<PathBuf> = std::fs::read_dir(&model_path)
            .map_err(|e| ModelError(format!("failed to read model directory: {}", e)))?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("gguf"))
            .collect();
        
        gguf_paths.sort();
        
        if gguf_paths.is_empty() {
            return Err(ModelError(format!("no .gguf files found in {}", model_path.display())));
        }
        
        let path_refs: Vec<&Path> = gguf_paths.iter().map(|p| p.as_path()).collect();
        let model = Qwen4Model::open(&path_refs, None)
            .map_err(|e| ModelError(format!("failed to load model: {}", e)))?;
        
        Ok(Self { model })
    }
}

impl ModelRunner for Qwen4Backend {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            // Decode mode: return logits for next token.
            // But decode_step requires a token argument, so we can't call it with empty tokens.
            // This case shouldn't happen in normal usage.
            Err(ModelError(format!("empty token list in decode mode")))
        } else {
            // Prefill mode: process tokens and return logits.
            self.model
                .prefill(tokens)
                .map_err(|e| ModelError(e.to_string()))
        }
    }
    
    fn reset(&mut self) {
        // For now, we don't have a way to reset the model state.
        // In a full implementation, we'd need to reset KV caches and layer states.
        // This is a placeholder.
    }
}
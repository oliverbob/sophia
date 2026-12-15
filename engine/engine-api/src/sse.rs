//! SSE framing per SPEC §2: `data: <json>\n\n` events, terminated by
//! `data: [DONE]\n\n`.

use crate::types::ChatCompletionChunk;

/// One SSE event: `data: <json>\n\n`.
pub fn format_chunk(chunk: &ChatCompletionChunk) -> String {
    match serde_json::to_string(chunk) {
        Ok(json) => format!("data: {json}\n\n"),
        Err(_) => "data: {\"error\":\"serialization failed\"}\n\n".to_string(),
    }
}

/// The terminal event.
pub fn format_done() -> String {
    "data: [DONE]\n\n".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChunkChoice, ChunkDelta};

    #[test]
    fn chunk_event_shape() {
        let chunk = ChatCompletionChunk {
            id: "x".into(),
            object: "chat.completion.chunk".into(),
            created: None,
            model: None,
            choices: vec![ChunkChoice {
                index: 0,
                delta: Some(ChunkDelta {
                    role: None,
                    content: Some("a".into()),
                }),
                text: None,
                finish_reason: None,
            }],
            usage: None,
        };
        let s = format_chunk(&chunk);
        assert!(s.starts_with("data: "));
        assert!(s.ends_with("\n\n"));
        assert!(s.contains("\"content\":\"a\""));
    }

    #[test]
    fn done_event() {
        assert_eq!(format_done(), "data: [DONE]\n\n");
    }
}

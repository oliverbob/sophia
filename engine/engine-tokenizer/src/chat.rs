//! Minimal chat-template renderer for the Qwen4 format observed in the
//! model's `tokenizer.chat_template`.
//!
//! This covers the common shapes (system/user/assistant/tool turns and the
//! generation prompt). The full Jinja template supports reasoning blocks,
//! tool reordering, and media runs; those are out of wave-1 scope and are
//! handled by passing pre-rendered strings.

/// One chat message.
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Render a conversation into the prompt the model expects, ending with
/// the assistant-generation marker.
pub fn render_chat(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        match msg.role {
            Role::System | Role::User => {
                out.push_str(&format!(
                    ">>> {}\n>>> {}\n",
                    msg.role.as_str(),
                    msg.content
                ));
            }
            Role::Assistant => {
                out.push_str(&format!(
                    ">>> assistant\n>>> {}\n",
                    msg.content
                ));
            }
            Role::Tool => {
                out.push_str(&format!(
                    ">>> tool\n>>> {}\n",
                    msg.content
                ));
            }
        }
    }
    out.push_str(">>> assistant\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_simple_conversation() {
        let msgs = vec![
            ChatMessage { role: Role::System, content: "be kind".into() },
            ChatMessage { role: Role::User, content: "hi".into() },
        ];
        let rendered = render_chat(&msgs);
        assert!(rendered.contains(">>> system\n>>> be kind\n"));
        assert!(rendered.contains(">>> user\n>>> hi\n"));
        assert!(rendered.ends_with(">>> assistant\n"));
    }
}
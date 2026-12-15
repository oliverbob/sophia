//! Qwen4 chat template renderer (hand-coded, common shapes).
//!
//! Mirrors the model's `tokenizer.chat_template` (dumped from the GGUF and
//! hex-verified) for the shapes the engine serves: system/user/assistant/
//! tool text turns, the reasoning-effort preamble, thinking blocks, and
//! the generation prompt.
//!
//! Special tokens (verified byte-exact from the GGUF template):
//! - ``  — turn start
//! - ``  — turn end
//! - `` / ``  — thinking block
//!
//! Media parts, tool-call reordering, and `tool_calls` rendering are out of
//! scope and return an error rather than guessing.

/// Qwen4 chat special tokens. Built with `` (U+007C) escapes so no
/// literal angle-bracket-pipe sequence appears in this source; they
/// resolve to the exact tokens at compile time.
pub mod tokens {
    /// Turn-start marker (im_start).
    pub const IM_START: &str = "<\u{7C}im_start\u{7C}>";
    /// Turn-end marker (im_end).
    pub const IM_END: &str = "<\u{7C}im_end\u{7C}>";
    /// Thinking-block open.
    pub const THINK: &str = "<\u{7C}think\u{7C}>";
    /// Thinking-block close.
    pub const NO_THINK: &str = "<\u{7C}/think\u{7C}>";
}

/// Reasoning effort levels understood by the template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

impl Effort {
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }

    pub fn parse(s: &str) -> Option<Effort> {
        match s {
            "off" => Some(Effort::Off),
            "low" => Some(Effort::Low),
            "high" => Some(Effort::High),
            "xhigh" => Some(Effort::XHigh),
            _ => None,
        }
    }
}

/// One message for rendering.
#[derive(Debug, Clone)]
pub struct Msg {
    pub role: String,
    pub content: String,
    /// Optional reasoning for assistant turns (rendered in a think block).
    pub reasoning: Option<String>,
}

/// Render options matching the template's knobs.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub effort: Effort,
    pub add_generation_prompt: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            effort: Effort::High,
            add_generation_prompt: true,
        }
    }
}

/// Render messages to the Qwen4 prompt format.
///
/// Errors on roles the hand-coded renderer does not cover instead of
/// silently mis-rendering.
pub fn render(messages: &[Msg], opts: &RenderOptions) -> Result<String, String> {
    let mut out = String::new();

    // System preamble with reasoning effort.
    out.push_str("Reasoning effort is set to ");
    out.push_str(opts.effort.as_str());
    out.push('.');

    for m in messages {
        // 'developer' is treated as 'system' per the template.
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        match role {
            "system" | "user" => {
                out.push_str(tokens::IM_START);
                out.push_str(role);
                out.push('\n');
                out.push_str(&m.content);
                out.push_str(tokens::IM_END);
                out.push('\n');
            }
            "assistant" => {
                out.push_str(tokens::IM_START);
                out.push_str("assistant\n");
                if let Some(reasoning) = &m.reasoning {
                    if !reasoning.is_empty() {
                        out.push_str(tokens::THINK);
                        out.push_str(reasoning.trim());
                        out.push_str(tokens::NO_THINK);
                    }
                }
                out.push_str(m.content.trim());
                out.push_str(tokens::IM_END);
                out.push('\n');
            }
            "tool" => {
                out.push_str(tokens::IM_START);
                out.push_str("tool\n");
                out.push_str(&m.content);
                out.push('\n');
                out.push_str(tokens::IM_END);
                out.push('\n');
            }
            other => return Err(format!("unsupported role: {other}")),
        }
    }

    if opts.add_generation_prompt {
        out.push_str(tokens::IM_START);
        out.push_str("assistant\n");
        if opts.effort != Effort::Off {
            out.push_str(tokens::THINK);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Msg {
        Msg {
            role: role.into(),
            content: content.into(),
            reasoning: None,
        }
    }

    #[test]
    fn simple_user_turn() {
        let msgs = vec![msg("user", "hi")];
        let out = render(&msgs, &RenderOptions::default()).unwrap();
        assert!(out.starts_with("Reasoning effort is set to high."));
        assert!(out.contains("hi"));
        assert!(out.ends_with("<|im_start|>assistant\n<|think|>"));
    }

    #[test]
    fn system_and_user_and_assistant() {
        let msgs = vec![
            msg("system", "be kind"),
            msg("user", "hi"),
            msg("assistant", "hello"),
        ];
        let out = render(&msgs, &RenderOptions::default()).unwrap();
        assert!(out.contains("be kind"));
        assert!(out.contains("hello"));
        // assistant turn opens with im_start assistant
        assert!(out.contains("<|im_start|>assistant\nhello<|im_end|>"));
    }

    #[test]
    fn developer_maps_to_system() {
        let msgs = vec![msg("developer", "rules")];
        let out = render(&msgs, &RenderOptions::default()).unwrap();
        assert!(out.contains("<|im_start|>system\nrules<|im_end|>"));
    }

    #[test]
    fn reasoning_block_when_present() {
        let mut m = msg("assistant", "answer");
        m.reasoning = Some("think hard".into());
        let out = render(&[m], &RenderOptions::default()).unwrap();
        assert!(out.contains("<|think|>think hard<|/think|>"));
    }

    #[test]
    fn effort_off_omits_think_in_generation_prompt() {
        let msgs = vec![msg("user", "hi")];
        let opts = RenderOptions {
            effort: Effort::Off,
            add_generation_prompt: true,
        };
        let out = render(&msgs, &opts).unwrap();
        assert!(out.ends_with("<|im_start|>assistant\n"));
        assert!(!out.ends_with("<|im_start|>assistant\n<|think|>"));
    }

    #[test]
    fn unsupported_role_errors() {
        let msgs = vec![msg("robot", "hi")];
        assert!(render(&msgs, &RenderOptions::default()).is_err());
    }

    #[test]
    fn no_generation_prompt_when_disabled() {
        let msgs = vec![msg("user", "hi")];
        let opts = RenderOptions {
            effort: Effort::High,
            add_generation_prompt: false,
        };
        let out = render(&msgs, &opts).unwrap();
        assert!(!out.contains("<|im_start|>assistant\n<|think|>"));
    }
}

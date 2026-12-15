pub mod anthropic;
pub mod gemini;
pub mod openai_chat;
pub mod openai_responses;

use crate::credential::ProviderCredential;
use crate::error::LlmProviderError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::provider::{ClientOptions, LlmProvider};
use crate::types::{ContentBlock, Message, Role};
use std::sync::Arc;

/// Constructs the concrete `LlmProvider` for any validated `ProviderProfile` and optional
/// `ProviderCredential`, failing closed on incompatible credential kinds.
pub fn create_provider(
    profile: ProviderProfile,
    credential: Option<ProviderCredential>,
    options: ClientOptions,
) -> Result<Arc<dyn LlmProvider>, LlmProviderError> {
    match profile.kind() {
        ProviderKind::Openai => Ok(Arc::new(openai_responses::OpenAiResponsesProvider::new(
            profile, credential, options,
        )?)),
        ProviderKind::OpenaiCompatible => Ok(Arc::new(
            openai_chat::OpenAiChatProvider::new_compatible(profile, credential, options)?,
        )),
        ProviderKind::Openrouter => Ok(Arc::new(openai_chat::OpenAiChatProvider::new_openrouter(
            profile, credential, options,
        )?)),
        ProviderKind::Gemini => Ok(Arc::new(gemini::GeminiProvider::new(
            profile, credential, options,
        )?)),
        ProviderKind::Anthropic => Ok(Arc::new(anthropic::AnthropicProvider::new(
            profile, credential, options,
        )?)),
    }
}

/// Extracts at most one text-only `Role::System` message (`spec/v0.1.md` §7).
pub(crate) fn extract_single_system_text(
    messages: &[Message],
) -> Result<Option<String>, LlmProviderError> {
    let mut found: Option<String> = None;
    for msg in messages {
        if msg.role != Role::System {
            continue;
        }
        if found.is_some() {
            return Err(LlmProviderError::internal(
                "at most one system message is allowed",
            ));
        }
        let mut buf = String::new();
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => buf.push_str(text),
                ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {
                    return Err(LlmProviderError::internal(
                        "system message may contain only text content blocks",
                    ));
                }
            }
        }
        found = Some(buf);
    }
    Ok(found)
}

/// Percent-encodes a single URL path segment per RFC 3986 unreserved characters so
/// caller-controlled model/deployment names cannot inject path traversal or query delimiters.
pub(crate) fn encode_path_segment(segment: &str) -> String {
    if segment == "." {
        return "%2E".to_string();
    }
    if segment == ".." {
        return "%2E%2E".to_string();
    }
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// Classifies OpenAI-family `{ error: { code, type, message } }` error bodies.
pub(crate) fn parse_openai_error(
    status: u16,
    body: &[u8],
    model: &str,
) -> Result<LlmProviderError, String> {
    let raw = String::from_utf8_lossy(body);
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Err(raw.into_owned());
    };
    let err_obj = val.get("error").and_then(serde_json::Value::as_object);
    let code = err_obj
        .and_then(|o| o.get("code"))
        .and_then(serde_json::Value::as_str);
    let ty = err_obj
        .and_then(|o| o.get("type"))
        .and_then(serde_json::Value::as_str);
    let message = err_obj
        .and_then(|o| o.get("message"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(&raw);

    if status == 400 {
        let lower = message.to_ascii_lowercase();
        let is_overflow = code == Some("context_length_exceeded")
            || ty == Some("exceed_context_size_error")
            || (code.is_none()
                && ty.is_none()
                && (lower.contains("exceeds the available context size")
                    || lower.contains("maximum context length")
                    || lower.contains("context window")
                    || lower.contains("n_ctx")));
        if is_overflow {
            return Ok(LlmProviderError::ContextExceeded {
                model: model.to_string(),
                limit_tokens: None,
                requested_tokens: None,
            });
        }
    }

    let formatted = match code {
        Some(c) if !c.is_empty() => format!("{c}: {message}"),
        _ => message.to_string(),
    };
    Err(formatted)
}

#[cfg(test)]
mod tests {
    use super::encode_path_segment;

    #[test]
    fn encode_path_segment_handles_dot_segments_and_reserved_bytes() {
        assert_eq!(encode_path_segment("."), "%2E");
        assert_eq!(encode_path_segment(".."), "%2E%2E");
        assert_eq!(encode_path_segment("gemini-3.8-flash"), "gemini-3.8-flash");
        assert_eq!(encode_path_segment("gpt-6.2-sol"), "gpt-6.2-sol");
        assert_eq!(encode_path_segment("../secret?x=1"), "..%2Fsecret%3Fx%3D1");
    }
}

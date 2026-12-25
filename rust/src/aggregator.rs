use crate::error::AggregatorError;
use crate::profile::ProviderKind;
use crate::types::{
    Citation, ContentBlock, FinishReason, LlmResponse, StreamingChunk, TokenUsage, UpstreamRoute,
};
use serde_json::Value;

#[derive(Debug)]
struct ToolUseInFlight {
    id: String,
    name: String,
    toolset: Option<String>,
    namespace: Option<String>,
    args: String,
    signature: Option<String>,
}

/// Normative `StreamAggregator` state machine (`spec/v0.3.md` §4.2).
#[derive(Debug, Default)]
pub struct StreamAggregator {
    content: Vec<ContentBlock>,
    text_buf: Option<String>,
    text_phase_buf: Option<String>,
    text_signature_buf: Option<String>,
    citations_buf: Vec<Citation>,
    thinking_buf: Option<String>,
    thinking_signature_buf: Option<String>,
    thinking_encrypted_buf: Option<String>,
    thinking_provider_buf: Option<ProviderKind>,
    tool_use_buf: Option<ToolUseInFlight>,
    finish_reason: Option<FinishReason>,
    usage: Option<TokenUsage>,
    service_tier: Option<String>,
    model_id: Option<String>,
    upstream_route: Option<UpstreamRoute>,
    saw_tool_use: bool,
}

impl StreamAggregator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: StreamingChunk) -> Result<(), AggregatorError> {
        match chunk {
            StreamingChunk::TextDelta { text, phase } => {
                self.flush_thinking();
                if self.text_signature_buf.is_some() || phase != self.text_phase_buf {
                    self.flush_text();
                    self.text_phase_buf = phase;
                }
                self.text_buf
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            StreamingChunk::TextSignature { signature } => {
                self.flush_thinking();
                self.text_signature_buf
                    .get_or_insert_with(String::new)
                    .push_str(&signature);
            }
            StreamingChunk::TextStop => self.flush_text(),
            StreamingChunk::Citation { citation } => self.push_citation(citation),
            StreamingChunk::ThinkingDelta { text } => {
                self.flush_text();
                if self.thinking_signature_buf.is_some() || self.thinking_encrypted_buf.is_some() {
                    self.flush_thinking();
                }
                self.thinking_buf
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            StreamingChunk::ThinkingSignature {
                provider,
                signature,
            } => {
                self.flush_text();
                self.thinking_provider_buf = Some(provider);
                self.thinking_signature_buf
                    .get_or_insert_with(String::new)
                    .push_str(&signature);
            }
            StreamingChunk::ThinkingEncrypted {
                provider,
                encrypted,
            } => {
                self.flush_text();
                self.thinking_provider_buf = Some(provider);
                self.thinking_encrypted_buf
                    .get_or_insert_with(String::new)
                    .push_str(&encrypted);
            }
            StreamingChunk::ThinkingStop => self.flush_thinking(),
            StreamingChunk::RedactedThinking { data } => {
                self.flush_text();
                self.flush_thinking();
                self.content.push(ContentBlock::RedactedThinking { data });
            }
            StreamingChunk::ProviderTool { provider, data } => {
                self.flush_text();
                self.flush_thinking();
                self.content
                    .push(ContentBlock::ProviderTool { provider, data });
            }
            StreamingChunk::ToolUseStart {
                id,
                name,
                toolset,
                namespace,
            } => {
                self.flush_text();
                self.flush_thinking();
                if self.tool_use_buf.is_some() {
                    return Err(AggregatorError::OverlappingToolUseStart);
                }
                self.tool_use_buf = Some(ToolUseInFlight {
                    id,
                    name,
                    toolset,
                    namespace,
                    args: String::new(),
                    signature: None,
                });
            }
            StreamingChunk::ToolUseDelta { partial_args } => {
                let Some(in_flight) = self.tool_use_buf.as_mut() else {
                    return Err(AggregatorError::UnstartedToolUseDelta);
                };
                in_flight.args.push_str(&partial_args);
            }
            StreamingChunk::ToolUseSignature { signature } => {
                let Some(in_flight) = self.tool_use_buf.as_mut() else {
                    return Err(AggregatorError::UnstartedToolUseSignature);
                };
                in_flight
                    .signature
                    .get_or_insert_with(String::new)
                    .push_str(&signature);
            }
            StreamingChunk::ToolUseStop => {
                let Some(in_flight) = self.tool_use_buf.take() else {
                    return Err(AggregatorError::UnstartedToolUseStop);
                };
                let input = if in_flight.args.is_empty() {
                    serde_json::Map::new()
                } else {
                    let parsed: Value = serde_json::from_str(&in_flight.args)
                        .map_err(|e| AggregatorError::InvalidToolArgs(e.to_string()))?;
                    match parsed {
                        Value::Object(map) => map,
                        // A tool without arguments (spec §4.2).
                        Value::Null => serde_json::Map::new(),
                        Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
                            return Err(AggregatorError::InvalidToolArgs(
                                "tool input must be a JSON object".into(),
                            ));
                        }
                    }
                };
                self.content.push(ContentBlock::ToolUse {
                    id: in_flight.id,
                    name: in_flight.name,
                    input,
                    toolset: in_flight.toolset,
                    signature: in_flight.signature,
                    namespace: in_flight.namespace,
                });
                self.saw_tool_use = true;
            }
            StreamingChunk::MessageDelta {
                finish_reason,
                usage,
                service_tier,
            } => {
                if let Some(fr) = finish_reason {
                    self.finish_reason = Some(fr);
                }
                if let Some(u) = usage {
                    self.usage = Some(u);
                }
                if let Some(tier) = service_tier {
                    self.service_tier = Some(tier);
                }
            }
            StreamingChunk::ModelId { model } => {
                self.model_id = Some(model);
            }
            StreamingChunk::UpstreamRoute { route } => {
                self.upstream_route = Some(route);
            }
        }
        Ok(())
    }

    pub fn finalize(mut self) -> Result<LlmResponse, AggregatorError> {
        self.flush_text();
        self.flush_thinking();

        let mut finish_reason = self
            .finish_reason
            .ok_or(AggregatorError::MissingFinishReason)?;

        if self.tool_use_buf.is_some() {
            match finish_reason {
                FinishReason::MaxTokens
                | FinishReason::StopSequence
                | FinishReason::MalformedOutput
                | FinishReason::Filtered { .. } => {
                    self.tool_use_buf = None;
                }
                FinishReason::EndTurn | FinishReason::ToolUse | FinishReason::Paused => {
                    return Err(AggregatorError::UnterminatedToolUse);
                }
            }
        }

        if self.saw_tool_use && matches!(finish_reason, FinishReason::EndTurn) {
            finish_reason = FinishReason::ToolUse;
        }

        Ok(LlmResponse {
            content: self.content,
            finish_reason,
            usage: self.usage,
            model_id: self.model_id.unwrap_or_default(),
            service_tier: self.service_tier,
            upstream_route: self.upstream_route,
        })
    }

    fn flush_text(&mut self) {
        let phase = self.text_phase_buf.take();
        let signature = self.text_signature_buf.take();
        let text = self.text_buf.take().unwrap_or_default();
        if !text.is_empty() || signature.is_some() {
            let citations = std::mem::take(&mut self.citations_buf);
            self.content.push(ContentBlock::Text {
                text,
                citations,
                phase,
                signature,
            });
        }
    }

    /// A citation belongs to the open text block, or else to the last one in `content`.
    fn push_citation(&mut self, citation: Citation) {
        if self.text_buf.as_ref().is_some_and(|text| !text.is_empty()) {
            self.citations_buf.push(citation);
        } else {
            push_to_last_text(&mut self.content, citation);
        }
    }

    fn flush_thinking(&mut self) {
        let text = self.thinking_buf.take().unwrap_or_default();
        let signature = self.thinking_signature_buf.take();
        let encrypted = self.thinking_encrypted_buf.take();
        let provider = self.thinking_provider_buf.take();
        if !text.is_empty() || signature.is_some() || encrypted.is_some() {
            self.content.push(ContentBlock::Thinking {
                text,
                signature,
                encrypted,
                provider,
            });
        }
    }
}

/// Adds `citation` to the last text block; without one it is dropped (spec §4.2).
pub(crate) fn push_to_last_text(content: &mut [ContentBlock], citation: Citation) {
    for block in content.iter_mut().rev() {
        match block {
            ContentBlock::Text { citations, .. } => {
                citations.push(citation);
                return;
            }
            ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {}
        }
    }
}

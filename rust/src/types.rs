use crate::error::LlmProviderError;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// Refuses every key but `kind` on a unit variant of an internally tagged enum: the enum's
/// `deny_unknown_fields` does not reach its unit variants (spec §1.5).
pub(crate) fn no_fields<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NoFields {}
    NoFields::deserialize(deserializer).map(|_| ())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: vec![ContentBlock::text(text)],
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::text(text)],
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: vec![ContentBlock::text(text)],
        }
    }

    pub fn tool_result(tool_use_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::tool_result(tool_use_id, output)],
        }
    }

    pub fn tool_error(tool_use_id: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::tool_error(tool_use_id, error)],
        }
    }

    pub fn tool_results(blocks: Vec<ContentBlock>) -> Result<Self, LlmProviderError> {
        if blocks.is_empty() {
            return Err(LlmProviderError::configuration(
                "tool_results requires at least one ToolResult block",
            ));
        }
        for block in &blocks {
            match block {
                ContentBlock::ToolResult { .. } => {}
                ContentBlock::Text { .. }
                | ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {
                    return Err(LlmProviderError::configuration(
                        "tool_results accepts only ToolResult blocks",
                    ));
                }
            }
        }
        Ok(Self {
            role: Role::User,
            content: blocks,
        })
    }
}

/// Where the bytes of an image or a document come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MediaSource {
    /// The bytes in standard base64 with padding (RFC 4648 §4), and their IANA media type.
    Base64 { media_type: String, data: String },
    /// A public address the provider fetches; the library never fetches it.
    Url { url: String },
}

impl MediaSource {
    pub fn base64(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Base64 {
            media_type: media_type.into(),
            data: data.into(),
        }
    }

    pub fn url(url: impl Into<String>) -> Self {
        Self::Url { url: url.into() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContentBlock {
    Text {
        text: String,
    },
    /// An image for the model to read, in a `user` message.
    Image {
        source: MediaSource,
    },
    /// A PDF for the model to read, in a `user` message.
    Document {
        source: MediaSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Map<String, Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    ToolResult {
        tool_use_id: String,
        output: String,
        is_error: bool,
    },
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn image(source: MediaSource) -> Self {
        Self::Image { source }
    }

    pub fn document(source: MediaSource) -> Self {
        Self::Document {
            source,
            filename: None,
        }
    }

    pub fn document_with_filename(source: MediaSource, filename: impl Into<String>) -> Self {
        Self::Document {
            source,
            filename: Some(filename.into()),
        }
    }

    pub fn tool_result(tool_use_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            output: output.into(),
            is_error: false,
        }
    }

    pub fn tool_error(tool_use_id: impl Into<String>, error: impl Into<String>) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            output: error.into(),
            is_error: true,
        }
    }
}

/// Borrowed view of a [`ContentBlock::ToolUse`] block returned by [`LlmResponse::tool_uses`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolUseRef<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub input: &'a Map<String, Value>,
    pub signature: Option<&'a str>,
}

impl From<ToolUseRef<'_>> for String {
    fn from(call: ToolUseRef<'_>) -> Self {
        call.id.to_owned()
    }
}

impl From<&ToolUseRef<'_>> for String {
    fn from(call: &ToolUseRef<'_>) -> Self {
        call.id.to_owned()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToolChoice {
    #[serde(deserialize_with = "no_fields")]
    Auto,
    #[serde(deserialize_with = "no_fields")]
    None,
    #[serde(deserialize_with = "no_fields")]
    Required,
    Tool {
        name: String,
    },
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResponseFormat {
    #[default]
    #[serde(deserialize_with = "no_fields")]
    Auto,
    JsonSchema {
        name: String,
        schema: Value,
    },
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: u32,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default)]
    pub response_format: ResponseFormat,
    #[serde(default)]
    pub sampling: Sampling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningEffort>,
    /// Ask the provider to cache the prompt (`spec/v0.1.md` §7); omitted from the JSON form when `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prompt_caching: bool,
}

impl LlmRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>, max_tokens: u32) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens,
            tools: Vec::new(),
            tool_choice: None,
            response_format: ResponseFormat::Auto,
            sampling: Sampling::default(),
            reasoning: None,
            prompt_caching: false,
        }
    }

    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    pub fn with_response_format(mut self, response_format: ResponseFormat) -> Self {
        self.response_format = response_format;
        self
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn with_reasoning(mut self, reasoning: ReasoningEffort) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.prompt_caching = enabled;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SafetyCategory {
    #[serde(deserialize_with = "no_fields")]
    Safety,
    #[serde(deserialize_with = "no_fields")]
    Recitation,
    #[serde(deserialize_with = "no_fields")]
    Blocklist,
    #[serde(deserialize_with = "no_fields")]
    ProhibitedContent,
    #[serde(deserialize_with = "no_fields")]
    SensitivePii,
    #[serde(deserialize_with = "no_fields")]
    MalformedToolCall,
    #[serde(deserialize_with = "no_fields")]
    Cyber,
    #[serde(deserialize_with = "no_fields")]
    Bio,
    #[serde(deserialize_with = "no_fields")]
    FrontierLlm,
    #[serde(deserialize_with = "no_fields")]
    GeneralHarms,
    Other {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FinishReason {
    #[serde(deserialize_with = "no_fields")]
    EndTurn,
    #[serde(deserialize_with = "no_fields")]
    MaxTokens,
    #[serde(deserialize_with = "no_fields")]
    StopSequence,
    #[serde(deserialize_with = "no_fields")]
    ToolUse,
    Filtered {
        reason: SafetyCategory,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamRoute {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settled_cost_usd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_receipt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmResponse {
    pub content: Vec<ContentBlock>,
    pub finish_reason: FinishReason,
    pub usage: TokenUsage,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_route: Option<UpstreamRoute>,
}

impl LlmResponse {
    /// Concatenates all [`ContentBlock::Text`] blocks in wire order (`""` if none).
    pub fn text(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            match block {
                ContentBlock::Text { text } => out.push_str(text),
                ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {}
            }
        }
        out
    }

    /// Concatenates all [`ContentBlock::Thinking`] text blocks in wire order (`""` if none;
    /// excludes [`ContentBlock::RedactedThinking`]).
    pub fn thinking(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            match block {
                ContentBlock::Thinking { text, .. } => out.push_str(text),
                ContentBlock::Text { .. }
                | ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::RedactedThinking { .. } => {}
            }
        }
        out
    }

    /// Returns all [`ContentBlock::ToolUse`] blocks in wire order.
    pub fn tool_uses(&self) -> Vec<ToolUseRef<'_>> {
        let mut out = Vec::new();
        for block in &self.content {
            match block {
                ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    signature,
                } => out.push(ToolUseRef {
                    id: id.as_str(),
                    name: name.as_str(),
                    input,
                    signature: signature.as_deref(),
                }),
                ContentBlock::Text { .. }
                | ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {}
            }
        }
        out
    }

    /// Wraps `self.content` verbatim as an assistant [`Message`], preserving `Thinking`,
    /// `RedactedThinking`, and `ToolUse.signature` for multi-turn replay.
    pub fn to_assistant_message(&self) -> Message {
        Message {
            role: Role::Assistant,
            content: self.content.clone(),
        }
    }

    /// Parses [`Self::text`] strictly as JSON (no markdown-fence stripping), failing closed
    /// with [`LlmProviderError::Parse`] on empty or malformed JSON.
    pub fn parse_json(&self) -> Result<Value, LlmProviderError> {
        let text = self.text();
        serde_json::from_str::<Value>(&text)
            .map_err(|e| LlmProviderError::parse(format!("response text is not valid JSON: {e}")))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCapability {
    BasicCompletion,
    Streaming,
    ToolUse,
    StructuredOutputs,
    MultiTurnReasoning,
    PromptCaching,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub provider: String,
    pub id: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    pub context_window: u64,
    pub max_output: u64,
    pub capabilities: BTreeSet<ProviderCapability>,
    #[serde(default)]
    pub supported_reasoning: Vec<ReasoningEffort>,
}

/// One model as its provider publishes it in the model list (`spec/v0.1.md` §2.5).
///
/// `None` means the provider does not publish the fact, never that the model lacks it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInfo {
    pub id: String,
    pub display_name: Option<String>,
    pub context_window: Option<u64>,
    pub max_output: Option<u64>,
    /// Kinds of data the model takes: `text`, `image`, `audio`, `video`, `document`, or the
    /// provider's own name for anything else.
    pub input_modalities: Option<Vec<String>>,
    /// Kinds of data the model gives, named as in `input_modalities`.
    pub output_modalities: Option<Vec<String>>,
    /// Published levels that `LlmRequest.reasoning` can set on this model.
    pub reasoning_efforts: Option<Vec<ReasoningEffort>>,
    pub tool_use: Option<bool>,
    pub structured_outputs: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StreamingChunk {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        text: String,
    },
    ThinkingSignature {
        signature: String,
    },
    ThinkingEncrypted {
        encrypted: String,
    },
    RedactedThinking {
        data: String,
    },
    ToolUseStart {
        id: String,
        name: String,
    },
    ToolUseDelta {
        partial_args: String,
    },
    ToolUseSignature {
        signature: String,
    },
    #[serde(deserialize_with = "no_fields")]
    ToolUseStop,
    MessageDelta {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        finish_reason: Option<FinishReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<TokenUsage>,
    },
    ModelId {
        model: String,
    },
    UpstreamRoute {
        route: UpstreamRoute,
    },
}

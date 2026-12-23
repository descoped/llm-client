use crate::aggregator::StreamAggregator;
use crate::credential::ProviderAuthMode;
use crate::decision::{DecisionCapabilities, DecisionRequest, DecisionResponse};
use crate::error::LlmProviderError;
use crate::limiter::Limiter;
use crate::observer::LlmObserver;
use crate::profile::ProviderKind;
use crate::retry::{RateLimitRetry, RetryPolicy};
use crate::tls::ClientIdentity;
use crate::trace_context::TraceContextSource;
use crate::types::{
    ChatCapability, CodeExecution, ComputerEnvironment, ContentBlock, EmbeddingRequest,
    EmbeddingResponse, FileFilter, FileSearch, ImageRequest, ImageResponse, LlmRequest,
    LlmResponse, MAX_COUNT, MAX_INTEGER, Mcp, MediaSource, Message, ModelInfo, ProviderTool,
    ReasoningEffort, ResponseFormat, Role, SpeechChunk, SpeechRequest, SpeechResponse,
    StreamingChunk, ToolChoice, TranscriptionRequest, TranscriptionResponse, UserLocation,
};
use futures_core::Stream;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::StreamExt;
use tokio_util::sync::CancellationToken;

pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<StreamingChunk, LlmProviderError>> + Send>>;

/// The chunks of [`SpeechGenerator::generate_speech_stream`].
pub type SpeechStream = Pin<Box<dyn Stream<Item = Result<SpeechChunk, LlmProviderError>> + Send>>;

pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_UNARY_DEADLINE: Duration = Duration::from_secs(600);
pub const DEFAULT_AWAITING_RESPONSE: Duration = Duration::from_secs(600);
pub const DEFAULT_STREAM_IDLE: Duration = Duration::from_secs(600);
pub const MAX_MODEL_LIST_PAGES: usize = 20;

#[derive(Debug, Clone)]
pub struct ClientOptions {
    pub connect_timeout: Duration,
    pub unary_deadline: Duration,
    pub awaiting_response: Duration,
    pub stream_idle: Duration,
    /// Decides whether a failed attempt is retried (`spec/v0.3.md` §6.2); `RateLimitRetry` by default.
    pub retry_policy: Arc<dyn RetryPolicy>,
    /// Admits each attempt (§6.2.5); `None` means no admission step and no overhead.
    pub limiter: Option<Arc<dyn Limiter>>,
    pub chat_capabilities_override: Option<BTreeSet<ChatCapability>>,
    pub openrouter_referer: Option<String>,
    pub openrouter_title: Option<String>,
    pub openrouter_provider_preferences: Option<Value>,
    /// Receives attempt and call events (`spec/v0.3.md` §6.5); `None` reports nothing.
    pub observer: Option<Arc<dyn LlmObserver>>,
    /// PEM certificates that replace the platform's roots (`spec/v0.3.md` §6.6).
    pub trust_anchors_pem: Option<String>,
    /// Presented to a server that asks for a client certificate (§6.6).
    pub client_identity: Option<ClientIdentity>,
    /// Gives each attempt its `traceparent` and `tracestate` (§6.7); `None` sends neither.
    pub trace_context: Option<Arc<dyn TraceContextSource>>,
}

impl ClientOptions {
    /// Refuses unusable options before any provider or network exists (spec §6.1): the four timeouts
    /// must be positive, referer and title must be non-blank single-line printable ASCII.
    pub fn validate(&self) -> Result<(), LlmProviderError> {
        for (name, value) in [
            ("connect_timeout", self.connect_timeout),
            ("unary_deadline", self.unary_deadline),
            ("awaiting_response", self.awaiting_response),
            ("stream_idle", self.stream_idle),
        ] {
            if value.is_zero() {
                return Err(LlmProviderError::configuration(format!(
                    "ClientOptions.{name} must be positive"
                )));
            }
        }
        for (name, value) in [
            ("openrouter_referer", &self.openrouter_referer),
            ("openrouter_title", &self.openrouter_title),
        ] {
            if let Some(v) = value
                // A header value has no space at either end (RFC 9110 §5.5).
                && (v.is_empty() || v.starts_with(' ') || v.ends_with(' ') || v.bytes().any(|b| !(0x20..0x7f).contains(&b)))
            {
                return Err(LlmProviderError::configuration(format!(
                    "ClientOptions.{name} must be non-blank single-line printable ASCII with no space at either end"
                )));
            }
        }
        check_json_depth(
            "ClientOptions.openrouter_provider_preferences",
            &self.openrouter_provider_preferences,
        )?;
        Ok(())
    }
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            unary_deadline: DEFAULT_UNARY_DEADLINE,
            awaiting_response: DEFAULT_AWAITING_RESPONSE,
            stream_idle: DEFAULT_STREAM_IDLE,
            retry_policy: Arc::new(RateLimitRetry::default()),
            limiter: None,
            chat_capabilities_override: None,
            openrouter_referer: None,
            openrouter_title: None,
            openrouter_provider_preferences: None,
            observer: None,
            trust_anchors_pem: None,
            client_identity: None,
            trace_context: None,
        }
    }
}

/// The connection to one provider instance: its profile, its credential and the egress (`spec/v0.3.md` §2.5).
///
/// Apart from [`Provider::list_models`] it makes no call of its own. Each kind of call goes through a call
/// interface it gives out, which shares its credential, limiter, retry policy, timeouts and observer; `None`
/// means the provider does not offer that kind of call. The secret is wiped when the provider and everything
/// it gave out have been dropped.
#[async_trait::async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &str;
    fn kind(&self) -> ProviderKind;
    fn auth_mode(&self) -> ProviderAuthMode;

    /// Live model discovery (`spec/v0.3.md` §7.1).
    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError>;

    /// The provider's chat (`spec/v0.3.md` §2.5); `None` when it has none.
    fn chat(&self) -> Option<Arc<dyn Chat>> {
        None
    }

    /// The provider's embeddings (`spec/v0.3.md` §7.2); `None` when it has none.
    fn embedder(&self) -> Option<Arc<dyn Embedder>> {
        None
    }

    /// The provider's image generation and editing (`spec/v0.3.md` §7.4); `None` when it has none.
    fn image_generator(&self) -> Option<Arc<dyn ImageGenerator>> {
        None
    }

    /// The provider's speech to text (`spec/v0.3.md` §7.3); `None` when it has none.
    fn transcriber(&self) -> Option<Arc<dyn Transcriber>> {
        None
    }

    /// The provider's text to speech (`spec/v0.3.md` §7.5); `None` when it has none.
    fn speech_generator(&self) -> Option<Arc<dyn SpeechGenerator>> {
        None
    }

    /// The provider's decisions (`spec/v0.3.md` §7.6): given out by `system_one`, `openrouter` and `openai`; `None`
    /// when it has none.
    fn decider(&self) -> Option<Arc<dyn Decider>> {
        None
    }
}

/// Sends a conversation and returns the model's answer, with the provider's credential, limiter, retry
/// policy and observer (`spec/v0.3.md` §2.5). [`Provider::chat`] gives it out.
#[async_trait::async_trait]
pub trait Chat: Send + Sync {
    /// What the adapter can send, the same for every model.
    fn capabilities(&self) -> BTreeSet<ChatCapability>;

    /// The smallest `max_tokens` a request may ask for.
    fn min_output_tokens(&self) -> u32 {
        1
    }

    async fn dispatch(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmProviderError>;

    async fn dispatch_stream(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
    ) -> Result<ChunkStream, LlmProviderError> {
        let _ = (request, cancel);
        Err(LlmProviderError::CapabilityUnsupported {
            capability: ChatCapability::Streaming,
        })
    }
}

/// Turns texts into vectors, with the provider's credential, limiter, retry policy and observer
/// (`spec/v0.3.md` §7.2). [`Provider::embedder`] gives it out.
#[async_trait::async_trait]
pub trait Embedder: Send + Sync {
    /// One vector per text, in the order of `request.inputs`.
    async fn embed(
        &self,
        request: EmbeddingRequest,
        cancel: &CancellationToken,
    ) -> Result<EmbeddingResponse, LlmProviderError>;
}

/// Makes images from a text, or from a text and other images, with the provider's credential, limiter, retry
/// policy and observer (`spec/v0.3.md` §7.4). [`Provider::image_generator`] gives it out.
#[async_trait::async_trait]
pub trait ImageGenerator: Send + Sync {
    async fn generate_image(
        &self,
        request: ImageRequest,
        cancel: &CancellationToken,
    ) -> Result<ImageResponse, LlmProviderError>;
}

/// Reads a text aloud, with the provider's credential, limiter, retry policy and observer (`spec/v0.3.md` §7.5).
/// [`Provider::speech_generator`] gives it out.
#[async_trait::async_trait]
pub trait SpeechGenerator: Send + Sync {
    async fn generate_speech(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechResponse, LlmProviderError>;

    /// Gives the same audio as it is made. Dropping the stream ends the call.
    async fn generate_speech_stream(
        &self,
        request: SpeechRequest,
        cancel: &CancellationToken,
    ) -> Result<SpeechStream, LlmProviderError>;
}

/// Answers typed questions about one state with probabilities, with the provider's credential, limiter, retry
/// policy and observer (`spec/v0.3.md` §7.6). [`Provider::decider`] gives it out.
#[async_trait::async_trait]
pub trait Decider: Send + Sync {
    /// What the provider's wire can send, the same for every model.
    fn capabilities(&self) -> DecisionCapabilities;

    /// Asks every question of `request` about its state in one call, and gives one answer per question in the
    /// order asked.
    async fn decide(
        &self,
        request: DecisionRequest,
        cancel: &CancellationToken,
    ) -> Result<DecisionResponse, LlmProviderError>;
}

/// Turns a recording into text, with the provider's credential, limiter, retry policy and observer
/// (`spec/v0.3.md` §7.3). [`Provider::transcriber`] gives it out.
#[async_trait::async_trait]
pub trait Transcriber: Send + Sync {
    async fn transcribe(
        &self,
        request: TranscriptionRequest,
        cancel: &CancellationToken,
    ) -> Result<TranscriptionResponse, LlmProviderError>;
}

/// `image/` and a subtype name (RFC 6838 §4.2).
pub(crate) fn is_image_type(media_type: &str) -> bool {
    media_type.strip_prefix("image/").is_some_and(|subtype| {
        !subtype.is_empty()
            && subtype
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"!#$&-^_.+".contains(&b))
    })
}

/// Refuses an image's data whose media type is not an image type (`spec/v0.3.md` §2.5, step 8): the rule every
/// image keeps, in a chat and in the state of a decision.
pub(crate) fn check_image_source(source: &MediaSource) -> Result<(), LlmProviderError> {
    match source {
        MediaSource::Base64 { media_type, .. } if !is_image_type(media_type) => {
            Err(LlmProviderError::configuration(
                "an image must have an image media type, such as image/png",
            ))
        }
        MediaSource::Base64 { .. } | MediaSource::Url { .. } => Ok(()),
    }
}

/// Pre-flight step 4 (`spec/v0.3.md` §2.5): every tool has a name of its own, and each kind of
/// provider tool is given once.
fn check_tool_definitions(request: &LlmRequest) -> Result<(), LlmProviderError> {
    let mut seen_tools = HashSet::with_capacity(request.tools.len());
    for tool in &request.tools {
        if tool.name.trim().is_empty() {
            return Err(LlmProviderError::configuration(
                "tool name must not be empty",
            ));
        }
        if !seen_tools.insert(tool.name.as_str()) {
            return Err(LlmProviderError::configuration(format!(
                "duplicate tool name '{}'",
                tool.name
            )));
        }
    }
    let mut seen_kinds = BTreeSet::new();
    for tool in &request.provider_tools {
        if !seen_kinds.insert(tool.capability()) {
            return Err(LlmProviderError::configuration(
                "each kind of provider tool may be given once",
            ));
        }
    }
    Ok(())
}

/// Pre-flight step 3 (`spec/v0.3.md` §2.5): no integer is above the largest every language can hold.
fn check_counts(request: &LlmRequest) -> Result<(), LlmProviderError> {
    let mut counts = vec![
        ("max_tokens", Some(request.max_tokens)),
        ("sampling.top_k", request.sampling.top_k),
    ];
    for tool in &request.provider_tools {
        match tool {
            ProviderTool::WebSearch(search) => counts.push(("max_uses", search.max_uses)),
            ProviderTool::WebFetch(fetch) => counts.extend([
                ("max_uses", fetch.max_uses),
                ("max_content_tokens", fetch.max_content_tokens),
            ]),
            ProviderTool::FileSearch(search) => counts.push(("max_results", search.max_results)),
            ProviderTool::CodeExecution(_) | ProviderTool::Mcp(_) | ProviderTool::ToolSearch(_) => {
            }
        }
    }
    match counts
        .into_iter()
        .find(|(_, n)| n.is_some_and(|n| n > MAX_COUNT))
    {
        Some((field, _)) => Err(LlmProviderError::configuration(format!(
            "request {field} must not be above {MAX_COUNT}"
        ))),
        None => check_citations(request),
    }
}

/// The page and the offsets of every citation, for [`check_counts`].
fn check_citations(request: &LlmRequest) -> Result<(), LlmProviderError> {
    let above = |n: Option<u64>| n.is_some_and(|n| n > MAX_INTEGER);
    for block in request.messages.iter().flat_map(|message| &message.content) {
        let ContentBlock::Text { citations, .. } = block else {
            continue;
        };
        if citations
            .iter()
            .any(|c| above(c.page) || above(c.start) || above(c.end))
        {
            return Err(LlmProviderError::configuration(format!(
                "the page, start and end of a citation must not be above {MAX_INTEGER}"
            )));
        }
    }
    Ok(())
}

/// Pre-flight step 6 (`spec/v0.3.md` §2.5): the sampling values are finite, and each goes only to a
/// provider kind that has it.
fn check_sampling(kind: ProviderKind, request: &LlmRequest) -> Result<(), LlmProviderError> {
    for (field, value) in [
        ("temperature", request.sampling.temperature),
        ("top_p", request.sampling.top_p),
    ] {
        if value.is_some_and(|v| !v.is_finite()) {
            return Err(LlmProviderError::configuration(format!(
                "sampling.{field} must be a finite number"
            )));
        }
    }
    match kind {
        ProviderKind::Openai => {
            if request.sampling.top_k.is_some() {
                return Err(LlmProviderError::configuration(
                    "sampling.top_k is not supported by OpenAI",
                ));
            }
        }
        ProviderKind::Anthropic => {
            if request.sampling != crate::Sampling::default() {
                return Err(LlmProviderError::configuration(
                    "Anthropic's API has no temperature, top_p or top_k",
                ));
            }
        }
        ProviderKind::OpenaiCompatible
        | ProviderKind::Openrouter
        | ProviderKind::Gemini
        | ProviderKind::SystemOne => {}
    }
    Ok(())
}

/// Normative pre-flight guards executed before any outbound HTTP call (`spec/v0.3.md` §2.5), for a request to
/// `chat`, which a provider of `kind` with a credential of `auth_mode` gave out.
pub fn preflight_check(
    chat: &dyn Chat,
    kind: ProviderKind,
    auth_mode: ProviderAuthMode,
    request: &LlmRequest,
    streaming: bool,
    cancel: &CancellationToken,
) -> Result<(), LlmProviderError> {
    if cancel.is_cancelled() {
        return Err(LlmProviderError::Cancelled);
    }
    if kind == ProviderKind::SystemOne {
        return Err(LlmProviderError::configuration(
            "a system_one provider has no chat",
        ));
    }
    if request.model.trim().is_empty() {
        return Err(LlmProviderError::configuration(
            "request.model must not be empty",
        ));
    }
    let min_out = chat.min_output_tokens();
    if request.max_tokens < min_out {
        return Err(LlmProviderError::configuration(format!(
            "request.max_tokens ({}) is below min_output_tokens ({min_out})",
            request.max_tokens
        )));
    }
    check_counts(request)?;
    check_request_depth(request)?;
    check_tool_definitions(request)?;
    let caps = chat.capabilities();
    let needed = [
        (!request.tools.is_empty(), ChatCapability::ToolUse),
        (
            matches!(request.response_format, ResponseFormat::JsonSchema { .. }),
            ChatCapability::StructuredOutputs,
        ),
        (streaming, ChatCapability::Streaming),
        (request.prompt_caching, ChatCapability::PromptCaching),
    ];
    if let Some((_, capability)) = needed
        .into_iter()
        .find(|(used, capability)| *used && !caps.contains(capability))
    {
        return Err(LlmProviderError::CapabilityUnsupported { capability });
    }
    for tool in &request.provider_tools {
        let capability = tool.capability();
        if !caps.contains(&capability) || !has_wire_form(kind, auth_mode, tool) {
            return Err(LlmProviderError::CapabilityUnsupported { capability });
        }
    }
    if request.computer_use.is_some()
        && !(caps.contains(&ChatCapability::ComputerUse) && has_computer_use(kind))
    {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ChatCapability::ComputerUse,
        });
    }
    if opening_system_messages(&request.messages) > 1
        && !caps.contains(&ChatCapability::MultipleOpeningSystemMessages)
    {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ChatCapability::MultipleOpeningSystemMessages,
        });
    }
    if has_later_system_message(&request.messages)
        && !(caps.contains(&ChatCapability::LaterSystemMessage) && takes_later_system_message(kind))
    {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ChatCapability::LaterSystemMessage,
        });
    }
    check_sampling(kind, request)?;
    match kind {
        ProviderKind::Gemini => {
            if request.reasoning == Some(ReasoningEffort::None) {
                return Err(LlmProviderError::configuration(
                    "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off",
                ));
            }
        }
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Openrouter
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => {}
    }
    check_reasoning_blocks(request)?;
    if request.messages.is_empty() {
        return Err(LlmProviderError::configuration(
            "request.messages must not be empty",
        ));
    }
    for message in &request.messages {
        for block in &message.content {
            check_role(message.role, block)?;
            check_media(kind, auth_mode, message.role, block)?;
        }
    }
    for tool in &request.provider_tools {
        check_provider_tool(kind, auth_mode, request, tool)?;
    }
    check_deferred(request)?;
    if kind == ProviderKind::Gemini && request.tools.iter().any(|tool| tool.strict == Some(true)) {
        return Err(LlmProviderError::configuration(
            "gemini has no strict tools: leave ToolDefinition.strict unset",
        ));
    }
    check_computer_use(kind, request)?;
    check_result_data(kind, request)
}

/// Whether an object or an array among `values`, each at depth 1, is nested deeper than `max`. It does not recurse.
pub(crate) fn depth_exceeds<'a>(values: impl IntoIterator<Item = &'a Value>, max: usize) -> bool {
    let mut stack: Vec<_> = values.into_iter().map(|value| (value, 1_usize)).collect();
    while let Some((value, depth)) = stack.pop() {
        let children: Box<dyn Iterator<Item = &Value>> = match value {
            Value::Object(map) => Box::new(map.values()),
            Value::Array(items) => Box::new(items.iter()),
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => continue,
        };
        if depth > max {
            return true;
        }
        stack.extend(children.map(|child| (child, depth + 1)));
    }
    false
}

/// How deep the JSON of a request can be nested. A body is written recursively, and a stack that overflows ends the
/// whole process. This depth fits a thread of 2 MiB, the stack of a tokio worker, in a debug build too.
const MAX_JSON_DEPTH: usize = 500;

/// Refuses `values`, which `what` names, when they are nested too deeply to be written.
pub(crate) fn check_json_depth<'a>(
    what: &str,
    values: impl IntoIterator<Item = &'a Value>,
) -> Result<(), LlmProviderError> {
    if depth_exceeds(values, MAX_JSON_DEPTH) {
        return Err(LlmProviderError::configuration(format!(
            "{what} is nested too deeply: more than {MAX_JSON_DEPTH} levels"
        )));
    }
    Ok(())
}

/// Refuses JSON anywhere in `request` that is nested too deeply to be written.
pub(crate) fn check_request_depth(request: &LlmRequest) -> Result<(), LlmProviderError> {
    check_json_depth(
        "request.provider_options",
        request.provider_options.values(),
    )?;
    check_json_depth(
        "request.tools",
        request.tools.iter().map(|tool| &tool.input_schema),
    )?;
    if let ResponseFormat::JsonSchema { schema, .. } = &request.response_format {
        check_json_depth("request.response_format", [schema])?;
    }
    for block in request.messages.iter().flat_map(|message| &message.content) {
        match block {
            ContentBlock::ToolUse { input, .. } => {
                check_json_depth("request.messages", input.values())?
            }
            ContentBlock::ToolResult { data, .. } => {
                check_json_depth("request.messages", data.iter().flat_map(Map::values))?;
            }
            ContentBlock::ProviderTool { data, .. } => {
                check_json_depth("request.messages", data.values())?;
            }
            ContentBlock::Text { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Document { .. } => {}
        }
    }
    for tool in &request.provider_tools {
        if let ProviderTool::FileSearch(FileSearch {
            filter: Some(FileFilter::Object(filter)),
            ..
        }) = tool
        {
            check_json_depth("request.provider_tools", filter.values())?;
        }
    }
    Ok(())
}

/// Refuses a signed or encrypted `thinking` block that does not say who can read it (§2.5, step 7).
fn check_reasoning_blocks(request: &LlmRequest) -> Result<(), LlmProviderError> {
    let held = |value: &Option<String>| value.as_deref().is_some_and(|v| !v.is_empty());
    for block in request.messages.iter().flat_map(|m| &m.content) {
        if let ContentBlock::Thinking {
            signature,
            encrypted,
            provider: None,
            ..
        } = block
            && (held(signature) || held(encrypted))
        {
            return Err(LlmProviderError::configuration(
                "a thinking block with a signature or encrypted value needs its provider",
            ));
        }
    }
    Ok(())
}

/// How many `system` messages stand before the first `user` or `assistant` message (`spec/v0.3.md` §2.4).
fn opening_system_messages(messages: &[Message]) -> usize {
    messages
        .iter()
        .take_while(|message| message.role == Role::System)
        .count()
}

/// Whether a `system` message stands after the first `user` or `assistant` message (`spec/v0.3.md` §2.4).
fn has_later_system_message(messages: &[Message]) -> bool {
    messages
        .iter()
        .skip_while(|message| message.role == Role::System)
        .any(|message| message.role == Role::System)
}

/// Whether the provider's wire has a form for a later `system` message, whatever the caller's capabilities say.
fn takes_later_system_message(kind: ProviderKind) -> bool {
    match kind {
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Openrouter
        | ProviderKind::Anthropic => true,
        // Gemini's `contents` has only the roles `user` and `model`.
        ProviderKind::Gemini | ProviderKind::SystemOne => false,
    }
}

/// Whether the provider's wire has a form for computer use, whatever the caller's capabilities say.
fn has_computer_use(kind: ProviderKind) -> bool {
    match kind {
        ProviderKind::Openai | ProviderKind::Gemini | ProviderKind::Anthropic => true,
        ProviderKind::OpenaiCompatible | ProviderKind::Openrouter | ProviderKind::SystemOne => {
            false
        }
    }
}

/// Refuses computer use this provider cannot be sent (§2.5, step 11).
fn check_computer_use(kind: ProviderKind, request: &LlmRequest) -> Result<(), LlmProviderError> {
    let Some(computer_use) = &request.computer_use else {
        return Ok(());
    };
    let refused = match kind {
        ProviderKind::Anthropic if computer_use.environment == ComputerEnvironment::Mobile => {
            Some("Anthropic's computer use has a desktop and a browser, no mobile")
        }
        ProviderKind::Openai if !computer_use.excluded_actions.is_empty() => {
            Some("OpenAI's computer use takes no excluded_actions")
        }
        ProviderKind::Gemini if request.tool_choice == Some(ToolChoice::None) => {
            Some("Gemini uses the computer even when tool_choice is none; leave computer_use out")
        }
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Openrouter
        | ProviderKind::Gemini
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => None,
    };
    refused.map_or(Ok(()), |message| {
        Err(LlmProviderError::configuration(message))
    })
}

/// Refuses a tool result whose own form this provider cannot be sent (§2.5, step 11).
fn check_result_data(kind: ProviderKind, request: &LlmRequest) -> Result<(), LlmProviderError> {
    let toolsets = toolsets_by_id(&request.messages);
    for block in request.messages.iter().flat_map(|m| &m.content) {
        let ContentBlock::ToolResult {
            tool_use_id,
            output,
            is_error,
            media,
            data,
        } = block
        else {
            continue;
        };
        let refused = match kind {
            ProviderKind::OpenaiCompatible | ProviderKind::Openrouter if data.is_some() => {
                Some("this provider has no place for the data of a tool result")
            }
            ProviderKind::Anthropic if data.is_some() && *is_error => {
                Some("Anthropic takes only text in an error result")
            }
            ProviderKind::Openai
                if toolsets.get(tool_use_id.as_str()) == Some(&OPENAI_COMPUTER_CALL) =>
            {
                let screenshot = matches!(media.as_slice(), [ContentBlock::Image { .. }]);
                (!screenshot || !output.is_empty() || *is_error).then_some(
                    "the result of an OpenAI computer call is one image, with no text and no error",
                )
            }
            ProviderKind::Openai
            | ProviderKind::OpenaiCompatible
            | ProviderKind::Openrouter
            | ProviderKind::Gemini
            | ProviderKind::Anthropic
            | ProviderKind::SystemOne => None,
        };
        if let Some(message) = refused {
            return Err(LlmProviderError::configuration(message));
        }
    }
    Ok(())
}

/// The `toolset` of [`ContentBlock::ToolUse`] for a `computer_call` of OpenAI.
pub(crate) const OPENAI_COMPUTER_CALL: &str = "computer_call";

/// The toolset of each earlier call that has one, by the call's id.
pub(crate) fn toolsets_by_id(messages: &[Message]) -> HashMap<&str, &str> {
    let mut toolsets = HashMap::new();
    for block in messages.iter().flat_map(|m| &m.content) {
        if let ContentBlock::ToolUse {
            id,
            toolset: Some(toolset),
            ..
        } = block
        {
            toolsets.insert(id.as_str(), toolset.as_str());
        }
    }
    toolsets
}

/// Refuses a deferred tool or MCP server without a tool search to load it (§2.5, step 9).
fn check_deferred(request: &LlmRequest) -> Result<(), LlmProviderError> {
    let deferred_tool = request
        .tools
        .iter()
        .any(|tool| tool.defer_loading == Some(true));
    let mut deferred_server = false;
    let mut searched = false;
    for tool in &request.provider_tools {
        match tool {
            ProviderTool::Mcp(mcp) => {
                deferred_server |= mcp
                    .servers
                    .iter()
                    .any(|server| server.defer_loading == Some(true));
            }
            ProviderTool::ToolSearch(_) => searched = true,
            ProviderTool::WebSearch(_)
            | ProviderTool::WebFetch(_)
            | ProviderTool::CodeExecution(_)
            | ProviderTool::FileSearch(_) => {}
        }
    }
    if (deferred_tool || deferred_server) && !searched {
        return Err(LlmProviderError::configuration(
            "a tool or MCP server with defer_loading needs a tool_search provider tool to load it",
        ));
    }
    Ok(())
}

/// Whether the provider's wire has a form for the tool (§7), whatever the caller's capabilities say.
fn has_wire_form(kind: ProviderKind, auth_mode: ProviderAuthMode, tool: &ProviderTool) -> bool {
    match tool {
        ProviderTool::WebSearch(_) => match kind {
            ProviderKind::Openai
            | ProviderKind::Gemini
            | ProviderKind::Anthropic
            | ProviderKind::Openrouter => true,
            ProviderKind::OpenaiCompatible | ProviderKind::SystemOne => false,
        },
        ProviderTool::WebFetch(_) => match kind {
            ProviderKind::Gemini | ProviderKind::Anthropic | ProviderKind::Openrouter => true,
            ProviderKind::Openai | ProviderKind::OpenaiCompatible | ProviderKind::SystemOne => {
                false
            }
        },
        ProviderTool::CodeExecution(_) => match kind {
            ProviderKind::Openai | ProviderKind::Gemini | ProviderKind::Anthropic => true,
            ProviderKind::Openrouter | ProviderKind::OpenaiCompatible | ProviderKind::SystemOne => {
                false
            }
        },
        ProviderTool::FileSearch(_) => match kind {
            ProviderKind::Openai | ProviderKind::Gemini => true,
            ProviderKind::Anthropic
            | ProviderKind::Openrouter
            | ProviderKind::OpenaiCompatible
            | ProviderKind::SystemOne => false,
        },
        ProviderTool::Mcp(_) => match kind {
            // Vertex AI has no MCP servers in `generateContent`.
            ProviderKind::Gemini => auth_mode != ProviderAuthMode::GcpAdc,
            ProviderKind::Openai | ProviderKind::Anthropic => true,
            ProviderKind::Openrouter | ProviderKind::OpenaiCompatible | ProviderKind::SystemOne => {
                false
            }
        },
        ProviderTool::ToolSearch(_) => match kind {
            ProviderKind::Openai | ProviderKind::Anthropic => true,
            ProviderKind::Gemini
            | ProviderKind::Openrouter
            | ProviderKind::OpenaiCompatible
            | ProviderKind::SystemOne => false,
        },
    }
}

/// Refuses a provider tool whose options this provider cannot be sent (§2.5, step 9).
fn check_provider_tool(
    kind: ProviderKind,
    auth_mode: ProviderAuthMode,
    request: &LlmRequest,
    tool: &ProviderTool,
) -> Result<(), LlmProviderError> {
    if kind == ProviderKind::Gemini && request.tool_choice == Some(ToolChoice::None) {
        return Err(LlmProviderError::configuration(
            "Gemini uses a provider tool even when tool_choice is none; leave the tool out",
        ));
    }
    let (max_uses, allowed, blocked, location, max_content_tokens) = match tool {
        ProviderTool::WebSearch(s) => (
            s.max_uses,
            &s.allowed_domains,
            &s.blocked_domains,
            s.user_location.as_ref(),
            None,
        ),
        ProviderTool::WebFetch(f) => (
            f.max_uses,
            &f.allowed_domains,
            &f.blocked_domains,
            None,
            f.max_content_tokens,
        ),
        ProviderTool::CodeExecution(code) => return check_code_execution(kind, code),
        ProviderTool::FileSearch(search) => return check_file_search(kind, search),
        ProviderTool::Mcp(mcp) => return check_mcp(kind, mcp),
        ProviderTool::ToolSearch(_) => return Ok(()),
    };
    if allowed.is_some() && blocked.is_some() {
        return Err(LlmProviderError::configuration(
            "a provider tool takes allowed_domains or blocked_domains, not both",
        ));
    }
    if [allowed, blocked]
        .into_iter()
        .any(|list| list.as_ref().is_some_and(Vec::is_empty))
    {
        return Err(LlmProviderError::configuration(
            "a provider tool's domain list must not be empty",
        ));
    }
    if location == Some(&UserLocation::default()) {
        return Err(LlmProviderError::configuration(
            "user_location needs at least one field",
        ));
    }
    if matches!(tool, ProviderTool::WebSearch(search) if search.time_range.is_some())
        && (kind != ProviderKind::Gemini || auth_mode == ProviderAuthMode::GcpAdc)
    {
        return Err(LlmProviderError::configuration(
            "only the Gemini API's web search takes a time_range",
        ));
    }
    match kind {
        ProviderKind::Gemini => {
            if max_uses.is_some()
                || allowed.is_some()
                || blocked.is_some()
                || location.is_some()
                || max_content_tokens.is_some()
            {
                return Err(LlmProviderError::configuration(
                    "Gemini's web search takes only a time_range, and its web fetch no option",
                ));
            }
        }
        ProviderKind::Openai => {
            if max_uses.is_some() && request.provider_tools.len() > 1 {
                return Err(LlmProviderError::configuration(
                    "OpenAI counts the calls of all its tools together; leave max_uses out beside another provider tool",
                ));
            }
        }
        ProviderKind::OpenaiCompatible
        | ProviderKind::Openrouter
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => {}
    }
    Ok(())
}

fn check_code_execution(kind: ProviderKind, code: &CodeExecution) -> Result<(), LlmProviderError> {
    match &code.container {
        Some(id) if id.is_empty() => Err(LlmProviderError::configuration(
            "code_execution.container must not be empty",
        )),
        Some(_) if kind == ProviderKind::Gemini => Err(LlmProviderError::configuration(
            "Gemini's code execution takes no container",
        )),
        Some(_) | None => Ok(()),
    }
}

fn check_file_search(kind: ProviderKind, search: &FileSearch) -> Result<(), LlmProviderError> {
    if search.stores.is_empty() || search.stores.iter().any(String::is_empty) {
        return Err(LlmProviderError::configuration(
            "file_search needs at least one store, and none may be empty",
        ));
    }
    match (kind, &search.filter) {
        (ProviderKind::Openai, Some(FileFilter::Expression(_))) => Err(
            LlmProviderError::configuration("OpenAI's file_search.filter is a JSON object"),
        ),
        (ProviderKind::Gemini, Some(FileFilter::Object(_))) => Err(
            LlmProviderError::configuration("Gemini's file_search.filter is a string"),
        ),
        (
            ProviderKind::Openai
            | ProviderKind::Gemini
            | ProviderKind::Anthropic
            | ProviderKind::Openrouter
            | ProviderKind::OpenaiCompatible
            | ProviderKind::SystemOne,
            Some(FileFilter::Expression(_) | FileFilter::Object(_)) | None,
        ) => Ok(()),
    }
}

fn check_mcp(kind: ProviderKind, mcp: &Mcp) -> Result<(), LlmProviderError> {
    if mcp.servers.is_empty() {
        return Err(LlmProviderError::configuration(
            "mcp needs at least one server",
        ));
    }
    let mut names = HashSet::new();
    for server in &mcp.servers {
        if server.name.trim().is_empty() {
            return Err(LlmProviderError::configuration(
                "an MCP server's name must not be empty",
            ));
        }
        if !names.insert(server.name.as_str()) {
            return Err(LlmProviderError::configuration(format!(
                "two MCP servers are named '{}'",
                server.name
            )));
        }
        if !is_https_url(&server.url) {
            return Err(LlmProviderError::configuration(format!(
                "MCP server '{}' needs an https:// URL with a host",
                server.name
            )));
        }
        if let Some(tools) = &server.allowed_tools {
            let mut seen = HashSet::new();
            if tools.is_empty() || tools.iter().any(|t| t.is_empty() || !seen.insert(t)) {
                return Err(LlmProviderError::configuration(format!(
                    "allowed_tools of MCP server '{}' must name each tool once, and at least one",
                    server.name
                )));
            }
            if kind == ProviderKind::Gemini {
                return Err(LlmProviderError::configuration(
                    "Gemini has no field for an MCP server's allowed tools",
                ));
            }
        }
        if let Some(credential) = &server.authorization
            && credential.auth_mode() != ProviderAuthMode::OauthBearer
        {
            return Err(LlmProviderError::configuration(format!(
                "the authorization of MCP server '{}' must be an oauth_bearer credential",
                server.name
            )));
        }
    }
    Ok(())
}

/// `https://` (the scheme in any case) and a non-empty authority, which ends at the first `/`,
/// `?` or `#`, with no whitespace or control character anywhere (§2.5, step 9).
fn is_https_url(url: &str) -> bool {
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let Some((scheme, rest)) = url.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    scheme.eq_ignore_ascii_case("https") && !authority.is_empty()
}

/// Refuses a block in a message of the wrong role (§2.5, step 8). What a `system` message holds is checked when
/// the request is built, and an image or a document by [`check_media`].
fn check_role(role: Role, block: &ContentBlock) -> Result<(), LlmProviderError> {
    let belongs = match block {
        ContentBlock::Text { .. } | ContentBlock::Image { .. } | ContentBlock::Document { .. } => {
            true
        }
        ContentBlock::ToolResult { .. } => role != Role::Assistant,
        ContentBlock::ToolUse { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => role != Role::User,
    };
    if belongs {
        Ok(())
    } else {
        Err(LlmProviderError::configuration(match role {
            Role::Assistant => "a tool_result block belongs in a user message",
            Role::User | Role::System => {
                "tool_use, thinking, redacted_thinking and provider_tool blocks belong in assistant messages"
            }
        }))
    }
}

/// Refuses an image or a document that no provider of this kind can be sent (§2.5, step 8).
fn check_media(
    kind: ProviderKind,
    auth_mode: ProviderAuthMode,
    role: Role,
    block: &ContentBlock,
) -> Result<(), LlmProviderError> {
    let (source, document) = match block {
        ContentBlock::Image { source } => (source, false),
        ContentBlock::Document { source, .. } => (source, true),
        ContentBlock::ToolResult {
            media, is_error, ..
        } => {
            for item in media {
                check_result_media(kind, item, *is_error)?;
                check_media(kind, auth_mode, role, item)?;
            }
            return Ok(());
        }
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => return Ok(()),
    };
    if role != Role::User {
        return Err(LlmProviderError::configuration(
            "image and document blocks belong in user messages",
        ));
    }
    match source {
        MediaSource::Base64 { media_type, .. } if document => {
            if media_type != "application/pdf" {
                return Err(LlmProviderError::configuration(
                    "a document must have the media type application/pdf",
                ));
            }
        }
        MediaSource::Base64 { .. } => check_image_source(source)?,
        MediaSource::Url { .. } => {
            if document && kind == ProviderKind::OpenaiCompatible {
                return Err(LlmProviderError::configuration(
                    "Chat Completions takes a PDF only as base64 data, not by URL",
                ));
            }
            if !document && auth_mode == ProviderAuthMode::GcpAdc {
                return Err(LlmProviderError::configuration(
                    "Agent Platform needs the media type of an image by URL; send the image as base64 data",
                ));
            }
        }
    }
    Ok(())
}

/// Refuses media that a tool result cannot carry to a provider of this kind (§2.5, step 8).
fn check_result_media(
    kind: ProviderKind,
    block: &ContentBlock,
    is_error: bool,
) -> Result<(), LlmProviderError> {
    let document = match block {
        ContentBlock::Image { .. } => false,
        ContentBlock::Document { .. } => true,
        ContentBlock::Text { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ProviderTool { .. } => {
            return Err(LlmProviderError::configuration(
                "the media of a tool result holds only image and document blocks",
            ));
        }
    };
    let refused = match kind {
        ProviderKind::OpenaiCompatible => Some(
            "Chat Completions takes only text in a tool result; send the file in a user message",
        ),
        ProviderKind::Openrouter if document => Some(
            "not every provider behind OpenRouter reads a document in a tool result; send it in a user message",
        ),
        ProviderKind::Anthropic if is_error => Some("Anthropic takes only text in an error result"),
        ProviderKind::Openai
        | ProviderKind::Openrouter
        | ProviderKind::Gemini
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => None,
    };
    refused.map_or(Ok(()), |message| {
        Err(LlmProviderError::configuration(message))
    })
}

/// Drains a [`ChunkStream`] through the normative [`StreamAggregator`] and returns the final
/// [`LlmResponse`], invoking `on_chunk` only for chunks that pushed cleanly (`spec/v0.3.md` §4.3).
///
/// The stream is always dropped on return or error. Callers without a live callback pass `|_| {}`.
pub async fn collect_stream<F>(
    mut stream: ChunkStream,
    mut on_chunk: F,
) -> Result<LlmResponse, LlmProviderError>
where
    F: FnMut(&StreamingChunk) + Send,
{
    let mut agg = StreamAggregator::new();
    while let Some(item) = stream.next().await {
        let chunk = item?;
        agg.push(chunk.clone())
            .map_err(|e| LlmProviderError::parse(e.to_string()))?;
        on_chunk(&chunk);
    }
    drop(stream);
    agg.finalize()
        .map_err(|e| LlmProviderError::parse(e.to_string()))
}

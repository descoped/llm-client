use crate::aggregator::StreamAggregator;
use crate::credential::ProviderAuthMode;
use crate::error::LlmProviderError;
use crate::observer::LlmObserver;
use crate::profile::ProviderKind;
use crate::schema::validate_dialect;
use crate::types::{
    LlmRequest, LlmResponse, ModelInfo, ProviderCapability, ReasoningEffort, ResponseFormat,
    StreamingChunk,
};
use futures_core::Stream;
use serde_json::Value;
use std::collections::{BTreeSet, HashSet};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::StreamExt;
use tokio_util::sync::CancellationToken;

pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<StreamingChunk, LlmProviderError>> + Send>>;

pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_UNARY_DEADLINE: Duration = Duration::from_secs(120);
pub const DEFAULT_AWAITING_RESPONSE: Duration = Duration::from_secs(600);
pub const DEFAULT_STREAM_IDLE: Duration = Duration::from_secs(600);
pub const DEFAULT_RETRY_BACKOFF_BASE: Duration = Duration::from_millis(500);
pub const DEFAULT_RETRY_BACKOFF_CEILING: Duration = Duration::from_secs(8);
pub const DEFAULT_MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
pub const MAX_RATE_LIMIT_RETRIES: usize = 6;
pub const MAX_MODEL_LIST_PAGES: usize = 20;

#[derive(Debug, Clone)]
pub struct ClientOptions {
    pub connect_timeout: Duration,
    pub unary_deadline: Duration,
    pub awaiting_response: Duration,
    pub stream_idle: Duration,
    pub retry_backoff_base: Duration,
    pub retry_backoff_ceiling: Duration,
    pub max_retry_after: Duration,
    pub max_rate_limit_retries: usize,
    pub capabilities_override: Option<BTreeSet<ProviderCapability>>,
    pub openrouter_referer: Option<String>,
    pub openrouter_title: Option<String>,
    pub openrouter_provider_preferences: Option<Value>,
    /// Receives attempt and call events (`spec/v0.1.md` §6.5); `None` reports nothing.
    pub observer: Option<Arc<dyn LlmObserver>>,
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
                && (v.trim().is_empty() || v.bytes().any(|b| !(0x20..0x7f).contains(&b)))
            {
                return Err(LlmProviderError::configuration(format!(
                    "ClientOptions.{name} must be non-blank single-line printable ASCII"
                )));
            }
        }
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
            retry_backoff_base: DEFAULT_RETRY_BACKOFF_BASE,
            retry_backoff_ceiling: DEFAULT_RETRY_BACKOFF_CEILING,
            max_retry_after: DEFAULT_MAX_RETRY_AFTER,
            max_rate_limit_retries: MAX_RATE_LIMIT_RETRIES,
            capabilities_override: None,
            openrouter_referer: None,
            openrouter_title: None,
            openrouter_provider_preferences: None,
            observer: None,
        }
    }
}

#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    fn kind(&self) -> ProviderKind;
    fn auth_mode(&self) -> ProviderAuthMode;
    fn capabilities(&self) -> BTreeSet<ProviderCapability>;

    fn capabilities_for(&self, _model: &str) -> BTreeSet<ProviderCapability> {
        self.capabilities()
    }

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
            capability: ProviderCapability::Streaming,
        })
    }

    async fn list_models(
        &self,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, LlmProviderError>;
}

/// Normative pre-flight guards executed before any outbound HTTP call (`spec/v0.1.md` §2.5).
pub fn preflight_check(
    provider: &dyn LlmProvider,
    request: &LlmRequest,
    streaming: bool,
    cancel: &CancellationToken,
) -> Result<(), LlmProviderError> {
    if cancel.is_cancelled() {
        return Err(LlmProviderError::Cancelled);
    }
    if request.model.trim().is_empty() {
        return Err(LlmProviderError::configuration(
            "request.model must not be empty",
        ));
    }
    let min_out = provider.min_output_tokens();
    if request.max_tokens < min_out {
        return Err(LlmProviderError::configuration(format!(
            "request.max_tokens ({}) is below min_output_tokens ({min_out}) for provider '{}'",
            request.max_tokens,
            provider.name()
        )));
    }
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
    let caps = provider.capabilities_for(&request.model);
    if !request.tools.is_empty() && !caps.contains(&ProviderCapability::ToolUse) {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ProviderCapability::ToolUse,
        });
    }
    if let ResponseFormat::JsonSchema { .. } = &request.response_format
        && !caps.contains(&ProviderCapability::StructuredOutputs)
    {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ProviderCapability::StructuredOutputs,
        });
    }
    if streaming && !caps.contains(&ProviderCapability::Streaming) {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ProviderCapability::Streaming,
        });
    }
    if request.prompt_caching && !caps.contains(&ProviderCapability::PromptCaching) {
        return Err(LlmProviderError::CapabilityUnsupported {
            capability: ProviderCapability::PromptCaching,
        });
    }
    if let ResponseFormat::JsonSchema { schema, .. } = &request.response_format {
        validate_dialect(schema).map_err(|v| {
            LlmProviderError::configuration(format!(
                "response_format schema violation at '{}': {}",
                v.path, v.reason
            ))
        })?;
    }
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
    match provider.kind() {
        ProviderKind::Openai | ProviderKind::OpenaiCompatible | ProviderKind::Openrouter => {
            if request.sampling.top_k.is_some() {
                return Err(LlmProviderError::configuration(
                    "sampling.top_k is not supported by OpenAI-family providers",
                ));
            }
        }
        ProviderKind::Gemini | ProviderKind::Anthropic => {}
    }
    match provider.kind() {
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
        | ProviderKind::Anthropic => {}
    }
    Ok(())
}

/// Drains a [`ChunkStream`] through the normative [`StreamAggregator`] and returns the final
/// [`LlmResponse`], invoking `on_chunk` only for chunks that pushed cleanly (`spec/v0.1.md` §4.3).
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

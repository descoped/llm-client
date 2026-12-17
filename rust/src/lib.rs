pub mod adapters;
pub mod aggregator;
pub mod cassette;
pub mod credential;
pub(crate) mod egress;
pub mod error;
pub mod observer;
pub mod profile;
pub mod provider;
pub mod routing;
pub mod schema;
pub mod sse;
pub mod types;

pub use adapters::{
    anthropic, anthropic_with, azure_openai, azure_openai_with, create_provider, gemini,
    gemini_vertex, gemini_vertex_with, gemini_with, openai, openai_compatible,
    openai_compatible_with, openai_with, openrouter, openrouter_with,
};
pub use aggregator::StreamAggregator;
pub use cassette::{
    CassetteEntry, LlmCassette, RecordingProvider, ReplayProvider, jcs_canonicalize, request_digest,
};
pub use credential::{ProviderAuthMode, ProviderCredential};
pub use egress::{
    MAX_ERROR_BODY_BYTES, MAX_RESPONSE_BODY_BYTES, capture_safe_headers, exponential_backoff,
    parse_retry_after,
};
pub use error::{
    AggregatorError, CoercionError, LlmProviderError, ModelRouteError, ProfileError,
    UpstreamTimeoutPhase,
};
pub use observer::{
    AttemptEndEvent, CallEndEvent, CallOutcome, LlmObserver, Operation, RetrySource, RetryWait,
};
pub use profile::{ProviderKind, ProviderProfile, ProviderProfileParams};
pub use provider::{
    ChunkStream, ClientOptions, LlmProvider, MAX_MODEL_LIST_PAGES, collect_stream, preflight_check,
};
pub use routing::{
    CatalogReconciliation, ResolvedModelRoute, reconcile_catalog, refuse_ambiguous_routes,
    resolve_model_route,
};
pub use schema::{
    DialectViolation, coerce_via_tool_use, extract_coerced_response, is_strict_conformant,
    validate_dialect,
};
pub use sse::{MAX_SSE_EVENT_BYTES, MAX_SSE_LINE_BYTES, SseEvent, SseParseError, SseParser};
pub use tokio_util::sync::CancellationToken;
pub use types::{
    ContentBlock, FinishReason, LlmRequest, LlmResponse, Message, ModelInfo, ModelSpec,
    ProviderCapability, ReasoningEffort, ResponseFormat, Role, SafetyCategory, Sampling,
    StreamingChunk, TokenUsage, ToolChoice, ToolDefinition, ToolUseRef, UpstreamRoute,
};

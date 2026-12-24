#[macro_use]
mod names;
#[macro_use]
mod object_form;

pub mod adapters;
pub mod aggregator;
pub mod cassette;
pub mod credential;
pub mod decision;
pub(crate) mod egress;
pub mod error;
pub mod limiter;
pub mod observer;
pub mod profile;
pub mod provider;
pub(crate) mod punycode;
mod redact;
pub mod retry;
pub mod routing;
pub mod schema;
pub mod sse;
pub mod tls;
pub mod trace_context;
pub mod types;

pub use adapters::{
    anthropic, anthropic_with, azure_openai, azure_openai_with, body_delay_hint, create_provider,
    gemini, gemini_vertex, gemini_vertex_with, gemini_with, openai, openai_compatible,
    openai_compatible_with, openai_with, openrouter, openrouter_with, rate_limit_reason,
    system_one, system_one_with,
};
pub use aggregator::StreamAggregator;
pub use cassette::{
    CassetteEntry, LlmCassette, RecordingProvider, ReplayProvider, jcs_canonicalize, request_digest,
};
pub use credential::{ProviderAuthMode, ProviderCredential};
pub use decision::{
    Answer, ChoiceOption, ChoiceProbability, DecisionCapabilities, DecisionRequest,
    DecisionResponse, DecisionState, DecisionUsage, MAX_CHOICE_OPTIONS, MAX_QUESTION_ID_LEN,
    MAX_SCORE_LEVELS, MAX_STATE_DEPTH, Question, QuestionType, StatePart, check_decision_request,
    parse_decision,
};
pub use egress::{capture_safe_headers, parse_delay_hint};
pub use error::{
    AggregatorError, CoercionError, LlmProviderError, ModelRouteError, ProfileError,
    RateLimitReason, UpstreamTimeoutPhase,
};
pub use limiter::{
    Admission, AimdCore, AimdKey, AimdLimiter, AimdParams, AimdSnapshot, AttemptOutcome, CallInfo,
    Limiter, Permit, Refusal, Step,
};
pub use observer::{AttemptEndEvent, CallEndEvent, CallOutcome, LlmObserver, Operation, RetryWait};
pub use profile::{ProviderKind, ProviderProfile, ProviderProfileParams, ReasoningField};
pub use provider::{
    Chat, ChunkStream, ClientOptions, Decider, Embedder, ImageGenerator, MAX_MODEL_LIST_PAGES,
    Provider, SpeechGenerator, SpeechStream, Transcriber, collect_stream, preflight_check,
};
pub use retry::{
    NoRetry, RandomSource, RateLimitRetry, ResilientRetry, RetryBudgetParams, RetryContext,
    RetryDecision, RetryParams, RetryPolicy, RetrySource, default_random,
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
pub use tls::ClientIdentity;
pub use tokio_util::sync::CancellationToken;
pub use trace_context::{TraceContext, TraceContextSource};
pub use types::{
    ChatCapability, Citation, CodeExecution, ComputerEnvironment, ComputerUse, ContentBlock,
    EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, FileFilter, FileSearch, FinishReason,
    GeneratedImage, ImageBackground, ImageFormat, ImageRequest, ImageResponse, ImageSize,
    ImageUsage, LlmRequest, LlmResponse, Mcp, McpServer, MediaSource, Message, ModelInfo,
    ModelSpec, ProviderTool, ReasoningEffort, ResponseFormat, Role, SafetyCategory, Sampling,
    SpeechChunk, SpeechFormat, SpeechRequest, SpeechResponse, SpeechUsage, StreamingChunk,
    TimeRange, TokenUsage, ToolChoice, ToolDefinition, ToolSearch, ToolUseRef, TranscriptSegment,
    TranscriptWord, TranscriptionRequest, TranscriptionResponse, TranscriptionUsage, UpstreamRoute,
    UserLocation, WebFetch, WebSearch,
};

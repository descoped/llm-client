use crate::profile::ProviderKind;
use crate::types::{ChatCapability, SafetyCategory};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamTimeoutPhase {
    RequestDeadline,
    AwaitingResponse,
    StreamIdle,
}

closed_names!(UpstreamTimeoutPhase, "timeout phase", {
    RequestDeadline => "request_deadline",
    AwaitingResponse => "awaiting_response",
    StreamIdle => "stream_idle",
});

/// Why a call ended as `rate_limited` (`spec/v0.3.md` §2.6, §6.2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateLimitReason {
    /// The vendor's rate limit answered `429`; retrying later can succeed.
    Rate,
    /// The answer says the account's credit, spend or billing limit is reached; retrying cannot
    /// succeed until the account changes.
    Quota,
    /// The caller's `Limiter` refused to admit the attempt.
    Limiter,
}

closed_names!(RateLimitReason, "rate limit reason", {
    Rate => "rate",
    Quota => "quota",
    Limiter => "limiter",
});

#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LlmProviderError {
    #[error("request cancelled")]
    #[serde(deserialize_with = "crate::types::no_fields")]
    Cancelled,
    #[error("configuration error: {message}")]
    Configuration { message: String },
    #[error("capability unsupported: {capability:?}")]
    CapabilityUnsupported { capability: ChatCapability },
    #[error("context window exceeded for model {model}")]
    ContextExceeded { model: String },
    #[error("request filtered: {reason:?}")]
    Filtered { reason: SafetyCategory },
    #[error("rate limited ({}){}", reason.as_str(), after_colon(message.as_deref()))]
    RateLimited {
        reason: RateLimitReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        retry_after_seconds: Option<u64>,
        /// The provider's own error text, as a `status` error has it. `None` for `limiter` and when the
        /// provider sent none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    #[error("transient upstream error{}: {detail}", in_parentheses(*status))]
    Transient {
        /// The HTTP status; `None` for an error inside a `2xx` answer or stream that states none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<u16>,
        detail: String,
    },
    #[error("upstream timeout during {}", phase.as_str())]
    UpstreamTimeout { phase: UpstreamTimeoutPhase },
    #[error("{}: {message}", status_text(*status))]
    Status {
        /// The HTTP status; `None` for an error inside a `2xx` answer or stream that states none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<u16>,
        message: String,
    },
    #[error("parse error: {detail}")]
    Parse { detail: String },
    #[error("HTTP transport error: {detail}")]
    Http { detail: String },
    #[error("internal invariant error: {detail}")]
    Internal { detail: String },
}

fn in_parentheses(status: Option<u16>) -> String {
    status.map_or_else(String::new, |status| format!(" ({status})"))
}

fn status_text(status: Option<u16>) -> String {
    status.map_or_else(
        || "upstream error".to_owned(),
        |status| format!("unexpected HTTP status {status}"),
    )
}

fn after_colon(message: Option<&str>) -> String {
    message.map_or_else(String::new, |message| format!(": {message}"))
}

impl LlmProviderError {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::Configuration { .. } => "configuration",
            Self::CapabilityUnsupported { .. } => "capability_unsupported",
            Self::ContextExceeded { .. } => "context_exceeded",
            Self::Filtered { .. } => "filtered",
            Self::RateLimited { .. } => "rate_limited",
            Self::Transient { .. } => "transient",
            Self::UpstreamTimeout { .. } => "upstream_timeout",
            Self::Status { .. } => "status",
            Self::Parse { .. } => "parse",
            Self::Http { .. } => "http",
            Self::Internal { .. } => "internal",
        }
    }

    pub fn configuration(message: impl Into<String>) -> Self {
        Self::Configuration {
            message: message.into(),
        }
    }

    pub fn parse(detail: impl Into<String>) -> Self {
        Self::Parse {
            detail: detail.into(),
        }
    }

    pub fn http(detail: impl Into<String>) -> Self {
        Self::Http {
            detail: detail.into(),
        }
    }

    pub fn internal(detail: impl Into<String>) -> Self {
        Self::Internal {
            detail: detail.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProfileError {
    #[error("unknown profile field '{field}'")]
    UnknownField { field: String },
    #[error("invalid profile id: {detail}")]
    InvalidId { detail: String },
    #[error("profile '{profile_id}' requires base_url")]
    MissingBaseUrl { profile_id: String },
    #[error("invalid base_url: {detail}")]
    InvalidBaseUrl { detail: String },
    #[error("insecure non-loopback http base_url: {url}")]
    InsecureBaseUrl { url: String },
    #[error("invalid Azure configuration: {detail}")]
    InvalidAzureConfig { detail: String },
    #[error("field '{field}' is not honoured for provider kind {provider_kind:?}")]
    FieldNotHonoured {
        field: String,
        provider_kind: ProviderKind,
    },
}

impl ProfileError {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::UnknownField { .. } => "unknown_field",
            Self::InvalidId { .. } => "invalid_id",
            Self::MissingBaseUrl { .. } => "missing_base_url",
            Self::InvalidBaseUrl { .. } => "invalid_base_url",
            Self::InsecureBaseUrl { .. } => "insecure_base_url",
            Self::InvalidAzureConfig { .. } => "invalid_azure_config",
            Self::FieldNotHonoured { .. } => "field_not_honoured",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ModelRouteError {
    #[error("model '{model}' not found in catalog")]
    NotInCatalog { model: String },
    #[error("no configured provider for model '{model}' (providers: {providers:?})")]
    NoConfiguredProvider {
        model: String,
        providers: Vec<String>,
    },
    #[error("ambiguous provider route for model '{model}' (profiles: {profiles:?})")]
    AmbiguousProvider {
        model: String,
        profiles: Vec<String>,
    },
}

impl ModelRouteError {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::NotInCatalog { .. } => "not_in_catalog",
            Self::NoConfiguredProvider { .. } => "no_configured_provider",
            Self::AmbiguousProvider { .. } => "ambiguous_provider",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AggregatorError {
    #[error("overlapping tool_use_start while previous tool_use is still open")]
    OverlappingToolUseStart,
    #[error("tool_use_delta arrived without an open tool_use")]
    UnstartedToolUseDelta,
    #[error("tool_use_signature arrived without an open tool_use")]
    UnstartedToolUseSignature,
    #[error("tool_use_stop arrived without an open tool_use")]
    UnstartedToolUseStop,
    #[error("invalid tool arguments JSON: {0}")]
    InvalidToolArgs(String),
    #[error("stream finalized without a finish_reason")]
    MissingFinishReason,
    #[error("stream finalized with an unterminated tool_use block")]
    UnterminatedToolUse,
}

impl AggregatorError {
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::OverlappingToolUseStart => "overlapping_tool_use_start",
            Self::UnstartedToolUseDelta => "unstarted_tool_use_delta",
            Self::UnstartedToolUseSignature => "unstarted_tool_use_signature",
            Self::UnstartedToolUseStop => "unstarted_tool_use_stop",
            Self::InvalidToolArgs(_) => "invalid_tool_args",
            Self::MissingFinishReason => "missing_finish_reason",
            Self::UnterminatedToolUse => "unterminated_tool_use",
        }
    }
}

impl From<AggregatorError> for LlmProviderError {
    fn from(err: AggregatorError) -> Self {
        LlmProviderError::Parse {
            detail: err.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoercionError {
    #[error("response contained no tool_use block")]
    NoToolUseBlock,
    #[error("expected tool '{expected}', found '{found}'")]
    ToolNameMismatch { expected: String, found: String },
    #[error("the provider says that the output is malformed")]
    MalformedOutput,
}

//! Errors as the vendors state them (`spec/v0.3.md` §7): the errors of OpenAI's dialect, and the error object of
//! any kind after a `2xx` head.

use crate::egress::{ErrorResponse, classify_generic_status, rate_limited};
use crate::error::{LlmProviderError, RateLimitReason};
use crate::profile::ProviderKind;
use crate::types::SafetyCategory;
use serde_json::{Map, Value, json};

/// The text of an error object that has no message.
const NO_ERROR_MESSAGE: &str = "upstream stream error";

/// Refuses an answer, a page of a list or an event of a stream whose top-level `error` is an object: the
/// call fails with the error that object is, by the operation's own `classify`.
pub(crate) fn upstream_error(
    kind: ProviderKind,
    error: Option<&Value>,
    classify: impl Fn(&ErrorResponse<'_>) -> LlmProviderError,
) -> Result<(), LlmProviderError> {
    match error.and_then(Value::as_object) {
        Some(error) => Err(error_after_head(kind, error, classify)),
        None => Ok(()),
    }
}

/// The error of an error object after a `2xx` head: that of an answer with this body and the status the
/// object gives, without a delay hint.
pub(crate) fn error_after_head(
    kind: ProviderKind,
    error: &Map<String, Value>,
    classify: impl Fn(&ErrorResponse<'_>) -> LlmProviderError,
) -> LlmProviderError {
    let mut error = error.clone();
    let has_message = error.get("message").is_some_and(Value::is_string);
    if !has_message {
        error.insert("message".into(), json!(NO_ERROR_MESSAGE));
    }
    // Any other number counts as absent.
    let stated = error
        .get("code")
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .filter(|code| (400..=599).contains(code));
    let (status, known) = match stated.map_or_else(|| named_status(kind, &error), StatusOf::Known) {
        StatusOf::Known(status) => (status, true),
        StatusOf::ReadAs(status) => (status, false),
    };
    let classified = classify(&ErrorResponse {
        status,
        body: json!({ "error": error }).to_string().as_bytes(),
        retry_after: None,
        kind,
        after_head: true,
    });
    match classified {
        // The provider sent no text.
        LlmProviderError::RateLimited {
            reason,
            retry_after_seconds,
            ..
        } if !has_message => LlmProviderError::RateLimited {
            reason,
            retry_after_seconds,
            message: None,
        },
        // The provider stated no status (spec §2.6).
        LlmProviderError::Status { message, .. } if !known => LlmProviderError::Status {
            status: None,
            message,
        },
        LlmProviderError::Transient { detail, .. } if !known => LlmProviderError::Transient {
            status: None,
            detail,
        },
        err => err,
    }
}

/// The status of an error object after a `2xx` head.
enum StatusOf {
    /// The one the object states, or the provider documents for the name in it.
    Known(u16),
    /// None: the object is read by the rules for this one.
    ReadAs(u16),
}

/// The status that the `code` or the `type` of an error object names (spec §7).
fn named_status(kind: ProviderKind, error: &Map<String, Value>) -> StatusOf {
    let (code, ty) = (named(error, "code"), named(error, "type"));
    match kind {
        ProviderKind::Openai | ProviderKind::OpenaiCompatible | ProviderKind::Openrouter => {
            let message = error.get("message").and_then(Value::as_str);
            if is_openai_context_overflow(code, ty, message.unwrap_or_default()) {
                StatusOf::ReadAs(400)
            } else if matches!(
                code,
                Some("rate_limit_exceeded" | "slow_down" | "flex_unavailable")
            ) || ty == Some("rate_limit_error")
            {
                StatusOf::Known(429)
            } else if code == Some("server_is_overloaded")
                || ty == Some("service_unavailable_error")
            {
                StatusOf::Known(503)
            } else if matches!(code, Some("overloaded" | "server_error"))
                || matches!(ty, Some("overloaded_error" | "server_error" | "api_error"))
            {
                StatusOf::ReadAs(500)
            } else {
                StatusOf::ReadAs(400)
            }
        }
        ProviderKind::Anthropic => match ty {
            Some("authentication_error") => StatusOf::Known(401),
            Some("billing_error") => StatusOf::Known(402),
            Some("permission_error") => StatusOf::Known(403),
            Some("not_found_error") => StatusOf::Known(404),
            Some("conflict_error") => StatusOf::Known(409),
            Some("request_too_large") => StatusOf::Known(413),
            Some("rate_limit_error") => StatusOf::Known(429),
            Some("overloaded_error") => StatusOf::Known(529),
            Some("api_error") => StatusOf::Known(500),
            // Anthropic sends it with several statuses.
            Some("timeout_error") => StatusOf::ReadAs(504),
            _ => StatusOf::ReadAs(400),
        },
        ProviderKind::Gemini | ProviderKind::SystemOne => StatusOf::ReadAs(400),
    }
}

/// A field that names something: an empty string counts as absent.
fn named<'a>(error: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    error
        .get(key)
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
}

/// Whether an OpenAI-family `error.code` says the account's credit, spend or billing limit is reached
/// (spec §6.2.4).
pub(crate) fn is_openai_quota_code(code: &str) -> bool {
    matches!(
        code,
        "insufficient_quota"
            | "billing_not_active"
            | "credit_balance_exhausted"
            | "project_spend_limit_exceeded"
            | "organization_spend_limit_exceeded"
            | "api_key_spend_limit_exceeded"
            | "organization_usage_limit_exceeded"
    )
}

/// Whether an `error.code` of OpenAI's dialect says that the content policy refused the prompt.
fn is_refused_prompt_code(code: &str) -> bool {
    matches!(
        code,
        "moderation_blocked"
            | "content_policy_violation"
            | "image_content_policy_violation"
            | "contentFilter"
            | "content_filter"
    )
}

/// The spec's context-overflow rule of OpenAI's dialect, for an error body and a stream's error event.
/// `BadRequestError` is vLLM's type for every `400`, `invalid_request_error` older llama.cpp's, so there the
/// message decides.
fn is_openai_context_overflow(code: Option<&str>, ty: Option<&str>, message: &str) -> bool {
    const PHRASES: [&str; 6] = [
        "exceeds the available context size",
        "maximum context length",
        "maximum model length",
        "longer than the model's context length",
        "context window",
        "n_ctx",
    ];
    let lower = message.to_ascii_lowercase();
    code == Some("context_length_exceeded")
        || ty == Some("exceed_context_size_error")
        || (code.is_none()
            && matches!(ty, None | Some("BadRequestError" | "invalid_request_error"))
            && PHRASES.iter().any(|phrase| lower.contains(phrase)))
}

/// The error of an answer in OpenAI's dialect, on every kind and in every operation of it.
pub(crate) fn openai_dialect_error(resp: &ErrorResponse<'_>, model: &str) -> LlmProviderError {
    let with_provider = match resp.kind {
        ProviderKind::Openrouter => with_provider_message(resp.body),
        ProviderKind::Openai
        | ProviderKind::OpenaiCompatible
        | ProviderKind::Gemini
        | ProviderKind::Anthropic
        | ProviderKind::SystemOne => None,
    };
    let body = with_provider.as_deref().unwrap_or(resp.body);
    let raw = String::from_utf8_lossy(body);
    // A body that is not a JSON object has no error message to match (spec §7).
    let Ok(Value::Object(answer)) = serde_json::from_str(&raw) else {
        return classify_generic_status(resp, raw.into_owned());
    };
    let nothing = Map::new();
    let error = answer
        .get("error")
        .and_then(Value::as_object)
        .unwrap_or(&nothing);
    let (code, ty) = (named(error, "code"), named(error, "type"));
    let message = error.get("message").and_then(Value::as_str).unwrap_or(&raw);
    let text = match code {
        Some(code) => format!("{code}: {message}"),
        None => message.to_owned(),
    };
    if resp.kind == ProviderKind::Openrouter
        && let Some(err) = openrouter_error(resp, error, model, &text)
    {
        return err;
    }
    if resp.status == 400 && is_openai_context_overflow(code, ty, message) {
        return LlmProviderError::ContextExceeded {
            model: model.to_owned(),
        };
    }
    // Not for a refused redirect, whose body says nothing about the call.
    if resp.status >= 400
        && let Some(code) = code
    {
        if is_refused_prompt_code(code) {
            return LlmProviderError::Filtered {
                reason: SafetyCategory::Safety,
            };
        }
        if resp.kind != ProviderKind::Openrouter && is_openai_quota_code(code) {
            return rate_limited(resp, RateLimitReason::Quota, text);
        }
    }
    match classify_generic_status(resp, text) {
        // Without a code the text of an error after a `2xx` head names the type (spec §2.6).
        LlmProviderError::Transient { status, detail } if resp.after_head && code.is_none() => {
            LlmProviderError::Transient {
                status,
                detail: ty.map_or_else(|| detail.clone(), |ty| format!("{ty}: {detail}")),
            }
        }
        err => err,
    }
}

/// What only `OpenRouter` says, in the `metadata` of its error object; `text` is the error's text.
fn openrouter_error(
    resp: &ErrorResponse<'_>,
    error: &Map<String, Value>,
    model: &str,
    text: &str,
) -> Option<LlmProviderError> {
    let metadata = |key: &str| error.get("metadata").and_then(|m| m.get(key));
    let error_type = metadata("error_type").and_then(Value::as_str);
    if error_type == Some("context_length_exceeded") {
        return Some(LlmProviderError::ContextExceeded {
            model: model.to_owned(),
        });
    }
    match resp.status {
        // The account's other calls hold its budget for now: the credit is not spent (spec §6.2.4).
        402 if metadata("limit_source").and_then(Value::as_str)
            == Some("openrouter_in_flight_budget") =>
        {
            Some(rate_limited(resp, RateLimitReason::Rate, text.to_owned()))
        }
        403 if metadata("reasons").is_some_and(|v| !v.is_null())
            || matches!(error_type, Some("content_policy_violation" | "refusal")) =>
        {
            Some(LlmProviderError::Filtered {
                reason: SafetyCategory::Safety,
            })
        }
        _ => None,
    }
}

/// The error body with the provider's own message after `OpenRouter`'s (spec §7, Provider errors), or `None`
/// when it states none.
pub(crate) fn with_provider_message(body: &[u8]) -> Option<Vec<u8>> {
    let mut val: Value = serde_json::from_slice(body).ok()?;
    let err = val.get_mut("error")?;
    let raw = err.pointer("/metadata/raw")?.as_str()?;
    let payload: Option<Value> = serde_json::from_str(raw).ok();
    let text = payload
        .as_ref()
        .and_then(|p| {
            p.pointer("/error/message")
                .and_then(Value::as_str)
                .or_else(|| p.get("message").and_then(Value::as_str))
        })
        .unwrap_or(raw);
    let message = err.get("message")?.as_str()?;
    err["message"] = json!(format!("{message}: {text}"));
    Some(val.to_string().into_bytes())
}

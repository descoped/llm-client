"""Errors as the vendors state them (`spec/v0.3.md` §7): the errors of OpenAI's dialect, and the
error object of any kind after a ``2xx`` head."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, assert_never

from descoped_llm_client.adapters._common import (
    classify_generic_status,
    is_openai_quota_code,
    non_empty_str,
)
from descoped_llm_client.egress import ErrorResponse, ceil_seconds
from descoped_llm_client.error import (
    LlmProviderError,
    RateLimitedErrorDetail,
    RateLimitReason,
    StatusErrorDetail,
    TransientErrorDetail,
)
from descoped_llm_client.types import ProviderKind, SafetyCategorySafety, _loads_strict_json

#: The text of an error object that has no message.
_NO_ERROR_MESSAGE = "upstream stream error"


def refuse_upstream_error(
    kind: ProviderKind, error: object, classify: Callable[[ErrorResponse], LlmProviderError]
) -> None:
    """Refuses an answer, a page of a list or an event of a stream whose top-level ``error`` is an
    object: the call fails with the error that object is, by the operation's own ``classify``."""
    if isinstance(error, dict):
        raise error_after_head(kind, error, classify)


def error_after_head(
    kind: ProviderKind,
    error: Mapping[str, Any],
    classify: Callable[[ErrorResponse], LlmProviderError],
) -> LlmProviderError:
    """The error of an error object after a ``2xx`` head: that of an answer with this body and the
    status the object gives, without a delay hint."""
    stated = dict(error)
    has_message = isinstance(stated.get("message"), str)
    if not has_message:
        stated["message"] = _NO_ERROR_MESSAGE
    code = stated.get("code")
    # Any other number counts as absent.
    if type(code) is int and 400 <= code <= 599:
        status, known = code, True
    else:
        status, known = _named_status(kind, stated)
    try:
        body = json.dumps({"error": stated}).encode()
    except RecursionError:
        return LlmProviderError.parse("the error of the answer is nested too deeply")
    classified = classify(ErrorResponse(status, body, None, kind, after_head=True))
    detail = classified.detail
    if not has_message and isinstance(detail, RateLimitedErrorDetail):
        # The provider sent no text.
        return LlmProviderError.rate_limited(detail.reason)
    if not known and isinstance(detail, StatusErrorDetail | TransientErrorDetail):
        # The provider stated no status (spec §2.6).
        return LlmProviderError(replace(detail, status=None))
    return classified


def _named_status(kind: ProviderKind, error: Mapping[str, Any]) -> tuple[int, bool]:
    """The status that the ``code`` or the ``type`` of an error object names, and True; or the one
    by whose rules the object is read, and False (spec §7)."""
    code, error_type = non_empty_str(error.get("code")), non_empty_str(error.get("type"))
    match kind:
        case ProviderKind.OPENAI | ProviderKind.OPENAI_COMPATIBLE | ProviderKind.OPENROUTER:
            if _is_context_overflow(code, error_type, error["message"]):
                return 400, False
            if code in _OPENAI_RATE_CODES or error_type == "rate_limit_error":
                return 429, True
            if code == "server_is_overloaded" or error_type == "service_unavailable_error":
                return 503, True
            return 500 if _is_server_failure(code, error_type) else 400, False
        case ProviderKind.ANTHROPIC:
            if error_type == "timeout_error":
                # Anthropic sends it with several statuses.
                return 504, False
            status = _ANTHROPIC_STATUSES.get(error_type or "")
            return (400, False) if status is None else (status, True)
        case ProviderKind.GEMINI | ProviderKind.SYSTEM_ONE:
            return 400, False
        case _:
            assert_never(kind)


#: The codes that OpenAI documents for a 429 of the request rate or of the capacity.
_OPENAI_RATE_CODES = ("rate_limit_exceeded", "slow_down", "flex_unavailable")

#: The HTTP status that Anthropic documents for an error type, but for ``invalid_request_error``,
#: which it uses for several.
_ANTHROPIC_STATUSES: Mapping[str, int] = {
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "overloaded_error": 529,
    "api_error": 500,
}


def _is_server_failure(code: str | None, error_type: str | None) -> bool:
    """Whether an error object of OpenAI's dialect names a failure of the server that has no
    documented status (spec §7)."""
    return code in ("overloaded", "server_error") or error_type in (
        "overloaded_error",
        "server_error",
        "api_error",
    )


#: The ``error.code`` values of OpenAI's dialect that say the content policy refused the prompt.
_REFUSED_PROMPT_CODES = frozenset(
    {
        "moderation_blocked",
        "content_policy_violation",
        "image_content_policy_violation",
        "contentFilter",
        "content_filter",
    }
)

#: What the servers of OpenAI's dialect say when the input does not fit and no code says it.
_OVERFLOW_PHRASES = (
    "exceeds the available context size",
    "maximum context length",
    "maximum model length",
    "longer than the model's context length",
    "context window",
    "n_ctx",
)


def _is_context_overflow(code: str | None, error_type: str | None, message: str) -> bool:
    """The spec's context-overflow rule of OpenAI's dialect, for an error body and a stream's error
    event. ``BadRequestError`` is vLLM's type for every ``400``, ``invalid_request_error`` older
    llama.cpp's, so there the message decides."""
    if code == "context_length_exceeded" or error_type == "exceed_context_size_error":
        return True
    if code is not None or error_type not in (None, "BadRequestError", "invalid_request_error"):
        return False
    lower = message.lower()
    return any(phrase in lower for phrase in _OVERFLOW_PHRASES)


def _json_object(raw: str | bytes) -> dict[str, Any] | None:
    """A JSON object, or None for any other text."""
    try:
        val = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        return None
    return val if isinstance(val, dict) else None


def openai_dialect_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    """The error of an answer in OpenAI's dialect, on every kind and in every operation of it."""
    raw = resp.body.decode("utf-8", errors="replace")
    answer = _json_object(raw)
    if answer is None:
        # A body that is not a JSON object has no error message to match (spec §7).
        return classify_generic_status(resp, raw)
    stated = answer.get("error")
    error: Mapping[str, Any] = stated if isinstance(stated, dict) else {}
    is_openrouter = resp.kind is ProviderKind.OPENROUTER
    if is_openrouter:
        error = with_provider_message(error)
    code, error_type = non_empty_str(error.get("code")), non_empty_str(error.get("type"))
    stated_message = error.get("message")
    message = stated_message if isinstance(stated_message, str) else raw
    text = f"{code}: {message}" if code else message
    own = _openrouter_error(resp, error, model, text) if is_openrouter else None
    if own is not None:
        return own
    if resp.status == 400 and _is_context_overflow(code, error_type, message):
        return LlmProviderError.context_exceeded(model=model)
    named = _error_of_code(resp, code, text)
    if named is not None:
        return named
    err = classify_generic_status(resp, text)
    if resp.after_head and code is None and error_type and err.kind == "transient":
        # Without a code the text of an error after a 2xx head names the type (spec §2.6).
        return LlmProviderError.transient(status=resp.status, detail=f"{error_type}: {message}")
    return err


def _error_of_code(resp: ErrorResponse, code: str | None, text: str) -> LlmProviderError | None:
    """The error whose ``code`` alone says what it is: a refused prompt, or a spent quota."""
    if resp.status < 400:
        # A refused redirect, whose body says nothing about the call.
        return None
    if code in _REFUSED_PROMPT_CODES:
        return LlmProviderError.filtered(SafetyCategorySafety())
    if resp.kind is not ProviderKind.OPENROUTER and is_openai_quota_code(code):
        return LlmProviderError.rate_limited(RateLimitReason.QUOTA, _delay_hint(resp), text)
    return None


def _delay_hint(resp: ErrorResponse) -> int | None:
    return None if resp.retry_after_ms is None else ceil_seconds(resp.retry_after_ms)


def _openrouter_error(
    resp: ErrorResponse, error: Mapping[str, Any], model: str, text: str
) -> LlmProviderError | None:
    """What only OpenRouter says, in the ``metadata`` of its error object; ``text`` is the error's
    text."""
    stated = error.get("metadata")
    metadata: Mapping[str, Any] = stated if isinstance(stated, dict) else {}
    error_type = metadata.get("error_type")
    if error_type == "context_length_exceeded":
        return LlmProviderError.context_exceeded(model=model)
    if resp.status == 402 and metadata.get("limit_source") == "openrouter_in_flight_budget":
        # The account's other calls hold its budget for now: the credit is not spent (spec §6.2.4).
        return LlmProviderError.rate_limited(RateLimitReason.RATE, _delay_hint(resp), text)
    if resp.status == 403 and (
        metadata.get("reasons") is not None or error_type in ("content_policy_violation", "refusal")
    ):
        return LlmProviderError.filtered(SafetyCategorySafety())
    return None


def with_provider_message(error: Mapping[str, Any]) -> Mapping[str, Any]:
    """OpenRouter's error with the provider's own message after its own (spec §7, Provider errors),
    or as it came."""
    message = error.get("message")
    metadata = error.get("metadata")
    raw = metadata.get("raw") if isinstance(metadata, dict) else None
    if not isinstance(message, str) or not isinstance(raw, str):
        return error
    payload = _json_object(raw) or {}
    inner = payload.get("error")
    nested = inner.get("message") if isinstance(inner, dict) else None
    text = next((t for t in (nested, payload.get("message")) if isinstance(t, str)), raw)
    return {**error, "message": f"{message}: {text}"}


def openrouter_error_message(body: bytes) -> str:
    """The message of an OpenRouter error body: ``error.message`` with the provider's text after
    it, or the body's own text when it has no ``error.message`` string."""
    raw = body.decode("utf-8", errors="replace")
    error = (_json_object(raw) or {}).get("error")
    message = with_provider_message(error).get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else raw

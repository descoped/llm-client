---
title: Errors
description: >-
  The closed LlmProviderError vocabulary, related validation error sets, retriability and error hygiene rules.
order: 17
section: Reliability and security
---

# Errors

Every provider call reports failure through a closed `LlmProviderError` sum type with twelve variants. Matching on the
closed error kind separates caller mistakes, vendor refusals, transient upstream conditions, and cancellation without
parsing message text.

## Provider error variants

All six languages expose the same twelve `LlmProviderError` kinds and fields. `upstream_timeout` carries a closed
`UpstreamTimeoutPhase` value (`request_deadline`, `awaiting_response`, or `stream_idle`).

| Kind | Fields | Category | Retryable | When it occurs |
| --- | --- | --- | --- | --- |
| `cancelled` | *(none)* | Cancellation | No | Caller cancelled via the native cancel mechanism; see [Cancellation](cancellation.md) |
| `configuration` | `message` | Caller bug | No | Invalid credential, incompatible auth, closed provider, or failed [preflight](../glossary.md#preflight) |
| `capability_unsupported` | `capability` | Caller bug | No | Request requires `tool_use`, `structured_outputs`, `streaming`, `prompt_caching`, a [provider tool](provider-tools.md) or [computer use](computer-use.md), and the provider does not advertise it or cannot send it |
| `context_exceeded` | `model`, optional `limit_tokens`, optional `requested_tokens` | Deterministic refusal | No | Input exceeds the model context window, or a text to [embed](embeddings.md) is too long |
| `filtered` | `reason` (`SafetyCategory`) | Deterministic refusal | No | Vendor refused the request on safety or policy grounds |
| `rate_limited` | `reason` (`RateLimitReason`), optional `retry_after_seconds` | Vendor transient | `rate` and `limiter` after waiting; `quota` no | HTTP `429` the retry policy did not retry, a rate limit inside a stream, or a limiter refusal |
| `transient` | `status`, `detail` | Vendor transient | Yes | Vendor returned `5xx`, mid-stream overload or server error, or OpenRouter `408` |
| `upstream_timeout` | `phase` (`UpstreamTimeoutPhase`) | Network/vendor transient | Yes | Exceeded `request_deadline`, `awaiting_response`, or `stream_idle` |
| `status` | `status`, `message` | Caller or vendor | No | Other non-2xx HTTP status (such as `400`, `401`, `403`, `404`, or refused `3xx` redirect) |
| `parse` | `detail` | Wire/parse failure | No | Malformed JSON, SSE `line_too_long` or `event_too_large`, aggregator error, oversized body, incomplete [embeddings](embeddings.md#request-and-response), a [transcript](transcription.md#you-get-what-you-asked-for) without what was asked for, an [image](images.md#refusals-and-answers-without-an-image) answer without an image, or strict `parse_json` failure |
| `http` | `detail` | Network transport | Caller decides | Transport failure such as DNS failure, TLS error, or connection reset |
| `internal` | `detail` | Caller/invariant | No | Invariant violation such as unknown `tool_use_id`, multiple `system` messages, or cassette miss |

A `2xx` Chat Completions body (`openai_compatible`, `openrouter`) that holds an `error` object instead of a
completion is never returned as a response: it gets the kind the same error would get in a stream chunk. OpenRouter
sends such a body when the upstream provider fails after the headers went out; its `error.code` goes through
OpenRouter's mapping, so `502` is `transient` and `402` is `configuration`. When the provider fails after part of the
answer, OpenRouter puts the error on the choice beside the partial text: `dispatch` then fails with that error too. To
keep the partial text, use a stream.

When the provider behind OpenRouter refuses a request, OpenRouter's message is only `Provider returned error`. The
provider's own text follows it in the error: `Provider returned error: tool_choice: type "tool" and "any" are not
supported for this model.`

`rate_limited.reason` is a closed `RateLimitReason`: `rate` (the vendor's rate limit; trying later can succeed),
`quota` (the account's credit, spend or billing limit is reached; trying later does not help), or `limiter` (the
caller's limiter refused to admit the attempt). `retry_after_seconds` is the attempt's delay hint rounded up to whole
seconds, or a limiter's remaining pause.

The egress retries a failed attempt only when the retry policy says so, and only before any `2xx` response head. The
default `RateLimitRetry` retries `rate_limited` with reason `rate`; `ResilientRetry` also retries `transient` and
`http`. No shipped policy retries `upstream_timeout`, and `cancelled`, `3xx` and preflight refusals never reach the
policy; see [Retries and timeouts](retries-and-timeouts.md).

## Related error sets

Local validation and parsing helpers return their own closed error types. Several map directly into `LlmProviderError`
when invoked inside a provider call.

| Type | Variants or fields | Owning area |
| --- | --- | --- |
| `ProfileError` | 7 (`unknown_field`, `invalid_id`, `missing_base_url`, `invalid_base_url`, `insecure_base_url`, `invalid_azure_config`, `field_not_honoured`) | Profile validation; see [Providers and endpoints](providers.md) |
| `ModelRouteError` | 3 (`not_in_catalog`, `no_configured_provider`, `ambiguous_provider`) | Catalog routing; see [Models and routing](models-and-routing.md) |
| `AggregatorError` | 7 (`overlapping_tool_use_start`, `unstarted_tool_use_delta`, `unstarted_tool_use_signature`, `unstarted_tool_use_stop`, `invalid_tool_args`, `missing_finish_reason`, `unterminated_tool_use`) | Stream folding (maps to `parse`); see [Streaming](streaming.md) |
| `CoercionError` | 2 (`no_tool_use_block`, `tool_name_mismatch`) | Tool-coercion extraction; see [Structured output](structured-output.md) |
| `SseParseError` | 2 (`line_too_long` over 32 MiB, `event_too_large` over 32 MiB of one event's data) | Bounded SSE framing (maps to `parse`); see [Streaming](streaming.md) |
| `DialectViolation` | `path`, `reason` | Strict schema validation (maps to `configuration` in preflight); see [Structured output](structured-output.md) |

## Error hygiene

Error values never contain secret bytes from credentials or rejected headers; see [Secrets](secrets.md). Validation
errors never echo a credential, a malformed `base_url` or one with `user:password@`, or an invalid profile identifier.
`insecure_base_url` names the refused URL, and `unknown_field` the unknown field.

`http` transport errors strip the request URL so endpoint paths and `list_models` page tokens do not enter logs. In
Python, `httpx.LocalProtocolError` maps to a fixed message so rejected header values cannot escape from the HTTP parser.

Diagnostic `detail` wording on vendor error events (such as an Anthropic `overloaded_error` mapped to `transient` with
`status` `529`) is not pinned identically across languages. Match on the closed error `kind` and typed fields instead of
parsing message strings.

## Exhaustive matching across languages

[Rust](rust.md) uses `enum` `match`, [TypeScript](typescript.md) pairs discriminated unions with `assertNever`,
[Python](python.md) pairs `TypeAlias` unions with `typing.assert_never`, [Java and Kotlin](java.md) use
`sealed interface` switches and exhaustive `when` over `record` variants, and [Go](go.md) exposes closed
`LlmProviderErrorKind` constants with `AllLlmProviderErrorKinds()`. See [Names across languages](names.md) for the
error and exception class names.

## Example

This Python script triggers three local `LlmProviderError` variants with zero network calls and matches exhaustively on
`LlmProviderErrorDetail` using `assert_never`.

```python
import asyncio
from collections.abc import Awaitable, Callable
from typing import assert_never

import descoped_llm_client as llm


def classify(detail: llm.LlmProviderErrorDetail) -> str:
    match detail:
        case llm.CancelledErrorDetail():
            return "cancelled (do not retry)"
        case llm.ConfigurationErrorDetail(message=msg):
            return f"caller bug: {msg}"
        case llm.CapabilityUnsupportedErrorDetail(capability=cap):
            return f"missing capability: {cap.value}"
        case llm.ContextExceededErrorDetail(model=model):
            return f"context exceeded for {model}"
        case llm.FilteredErrorDetail(reason=reason):
            return f"safety filtered: {reason.kind}"
        case llm.RateLimitedErrorDetail(reason=reason, retry_after_seconds=secs):
            return f"rate limited ({reason.value}), retry after {secs}s"
        case llm.TransientErrorDetail(status=status):
            return f"retryable vendor status {status}"
        case llm.UpstreamTimeoutErrorDetail(phase=phase):
            return f"retryable timeout in {phase.value}"
        case llm.StatusErrorDetail(status=status):
            return f"non-retryable HTTP {status}"
        case llm.ParseErrorDetail(detail=msg):
            return f"parse failure: {msg}"
        case llm.HttpErrorDetail(detail=msg):
            return f"transport failure: {msg}"
        case llm.InternalErrorDetail(detail=msg):
            return f"invariant error: {msg}"
        case _:
            assert_never(detail)


async def main() -> None:
    opts = llm.ClientOptions(
        capabilities_override=frozenset({llm.ProviderCapability.BASIC_COMPLETION})
    )
    req = llm.LlmRequest(model="gpt-6-luna", messages=[llm.Message.user("Hi")], max_tokens=64)
    small = llm.LlmRequest(model="gpt-6-luna", messages=[llm.Message.user("Hi")], max_tokens=8)
    cancelled = llm.CancellationToken()
    cancelled.cancel()

    async with llm.openai("sk-local-example", options=opts) as provider:
        calls: list[tuple[str, Callable[[], Awaitable[object]]]] = [
            ("cancelled", lambda: provider.dispatch(req, cancel=cancelled)),
            ("max_tokens", lambda: provider.dispatch(small)),
            ("streaming", lambda: provider.dispatch_stream(req)),
        ]
        for label, call in calls:
            try:
                await call()
            except llm.LlmProviderError as err:
                print(f"{label}: kind={err.kind} -> {classify(err.detail)}")


asyncio.run(main())
```

Observed output from `uv --directory python run python`:

```text
cancelled: kind=cancelled -> cancelled (do not retry)
max_tokens: kind=configuration -> caller bug: request.max_tokens (8) is below min_output_tokens (16) for provider 'openai'
streaming: kind=capability_unsupported -> missing capability: streaming
```

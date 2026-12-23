---
title: Errors
description: Closed LlmProviderError variants, auxiliary validation error types, retryability, and error hygiene.
order: 17
section: Reliability and security
---

# Errors

Every provider call reports failure through a closed `LlmProviderError` sum type. Matching on the
closed error kind separates caller mistakes, vendor refusals, transient upstream conditions, and cancellation without
parsing message text.

## Provider error variants

All five languages expose the same `LlmProviderError` kinds and fields. `upstream_timeout` carries a closed
`UpstreamTimeoutPhase` value (`request_deadline`, `awaiting_response`, or `stream_idle`).

| Kind | Fields | Category | Retryable | When it occurs |
| --- | --- | --- | --- | --- |
| `cancelled` | *(none)* | Cancellation | No | Caller cancelled via the native cancel mechanism; see [Cancellation](cancellation.md) |
| `configuration` | `message` | Caller bug | No | Invalid credential, incompatible auth, closed provider, failed [preflight](../glossary.md#preflight), or a conversation the provider cannot take, such as one with no messages, a block in a message of the wrong role, or an unknown `tool_use_id` on Gemini |
| `capability_unsupported` | `capability` | Caller bug | No | Request requires `tool_use`, `structured_outputs`, `streaming`, `prompt_caching`, a [provider tool](provider-tools.md), [computer use](computer-use.md) or a later [`system` message](requests.md#system-messages), and the provider does not advertise it or cannot send it |
| `context_exceeded` | `model` | Deterministic refusal | No | Input exceeds the model context window, an [embedding](embeddings.md) input exceeds the token limit, or a [decision](decisions.md#errors) state does not fit the model |
| `filtered` | `reason` (`SafetyCategory`) | Deterministic refusal | No | Vendor refused the request on safety or policy grounds, such as a prompt that OpenAI's or Azure's content policy blocks |
| `rate_limited` | `reason` (`RateLimitReason`), optional `retry_after_seconds`, optional `message` | Vendor transient | `rate` and `limiter` after waiting; `quota` no | HTTP `429` not retried by policy, spent credit (HTTP `402`, or a quota code of the vendor), a rate limit after a `2xx` head, or limiter refusal |
| `transient` | optional `status`, `detail` | Vendor transient | Yes | Vendor returned `5xx` or `408`, or an overload or server error after a `2xx` head |
| `upstream_timeout` | `phase` (`UpstreamTimeoutPhase`) | Network/vendor transient | Yes | Exceeded `request_deadline`, `awaiting_response`, or `stream_idle` |
| `status` | optional `status`, `message` | Caller or vendor | No | Other non-2xx HTTP status (such as `400`, `401`, `403`, `404`, or refused `3xx` redirect), or an error after a `2xx` head that names no other kind |
| `parse` | `detail` | Wire/parse failure | No | Malformed JSON, SSE `line_too_long` or `event_too_large`, aggregator error, oversized body, incomplete [embeddings](embeddings.md#request-and-response), [strict transcription output validation](transcription.md#strict-output-validation) failure, [empty image response](images.md#policy-refusals-and-empty-responses), a [decision answer](decisions.md#errors) that breaks a rule, an [output block that cannot be kept whole](provider-tools.md#blocks-of-an-unknown-type), or strict `parse_json` failure |
| `http` | `detail` | Network transport | Caller decides | Transport failure such as DNS failure, TLS error, or connection reset |
| `internal` | `detail` | Caller/invariant | No | Invariant violation such as an invalid decision of a custom `RetryPolicy`, or a cassette miss |

An `error` object after a `2xx` head, in a JSON body, a page of `list_models` or an event of a stream, gives the same
typed error as an HTTP error with that object as its body. This holds for every provider and every operation. The
`status` is the object's `code` when that is an integer from `400` to `599`, or else the one the provider documents for
its `code` or `type`, such as `529` for Anthropic's `overloaded_error`. When the provider states neither, `status` is
absent and the printed error has no number: `upstream error: <message>` or `transient upstream error: <detail>`. An HTTP
error always has its `status`. An error after a `2xx` head has no delay hint and is never retried.

A `2xx` body with neither an error nor an answer is `parse`, and so is an answer that is not finished: one from
Anthropic without a `stop_reason`, from Gemini without a `finishReason` (a transcript, an image or speech too), or from
OpenAI Responses with a `status` such as `queued` or `in_progress`. When an upstream failure occurs mid-generation,
OpenRouter attaches the error to the choice alongside partial text, and `dispatch` fails with that error; use streaming
to receive partial output.

HTTP `402` is `rate_limited` with reason `quota` on every provider. The exception is an OpenRouter `402` that says the
account's running calls fill its in-flight budget: its reason is `rate`. Anthropic can also report spent credit as a
`400` that says so only in its message; that is `status`, because llm-client does not match message text for it.

When an upstream provider behind OpenRouter rejects a request, OpenRouter's generic `Provider returned error` message is
enriched with the upstream detail: `Provider returned error: tool_choice: type "tool" and "any" are not supported for
this model.`

`rate_limited.reason` uses the closed `RateLimitReason` enum: `rate` (transient vendor rate limit; retryable after
delay), `quota` (account credit, spend, or billing limit exhausted; non-retryable), or `limiter` (rejected by the
caller's limiter). `retry_after_seconds` holds the delay hint rounded up to whole seconds, or the limiter's remaining
pause. `message` holds the provider's own error text for `rate` and `quota`, in the form of the `message` of a `status`
error, such as `insufficient_quota: You exceeded your current quota.` It is absent for `limiter` and when the provider
sent no text. In Java it is `providerMessage()`, because `message()` gives the whole diagnostic of an error. The text is
part of what the error prints; the [observer](observer.md) does not receive it.

Egress retries failed attempts only when permitted by the retry policy and only before a `2xx` response head arrives.
The default `RateLimitRetry` retries `rate_limited` (`rate`); `ResilientRetry` also retries `transient` and `http`. No
built-in policy retries `upstream_timeout`; `cancelled`, `3xx`, and preflight failures never reach the policy. See
[Retries and timeouts](retries-and-timeouts.md).

## Related error sets

Local validation and parsing helpers return their own closed error types. Several map directly into `LlmProviderError`
when invoked inside a provider call.

| Type | Variants or fields | Owning area |
| --- | --- | --- |
| `ProfileError` | 7 (`unknown_field`, `invalid_id`, `missing_base_url`, `invalid_base_url`, `insecure_base_url`, `invalid_azure_config`, `field_not_honoured`) | Profile validation; see [Providers and endpoints](providers.md) |
| `ModelRouteError` | 3 (`not_in_catalog`, `no_configured_provider`, `ambiguous_provider`) | Catalog routing; see [Models and routing](models-and-routing.md) |
| `AggregatorError` | 7 (`overlapping_tool_use_start`, `unstarted_tool_use_delta`, `unstarted_tool_use_signature`, `unstarted_tool_use_stop`, `invalid_tool_args`, `missing_finish_reason`, `unterminated_tool_use`) | Stream folding (maps to `parse`); see [Streaming](streaming.md) |
| `CoercionError` | 3 (`no_tool_use_block`, `tool_name_mismatch`, `malformed_output`) | Tool-coercion extraction; see [Structured output](structured-output.md) |
| `SseParseError` | 2 (`line_too_long` over 32 MiB, `event_too_large` over 32 MiB per event) | Bounded SSE framing (maps to `parse`); see [Streaming](streaming.md) |
| `DialectViolation` | `path`, `reason` | What `validate_dialect` finds in a schema; see [Structured output](structured-output.md) |

## Error hygiene

Error values never expose credential bytes or rejected header values; see [Secrets](secrets.md). Validation errors omit
credentials, malformed or userinfo-bearing `base_url` values, and invalid profile IDs. `insecure_base_url` includes the
rejected URL, and `unknown_field` names the unexpected key.

A server can repeat the key it was sent in its own error text, as some gateways do. Every exact occurrence of a
credential the call sent, an MCP server's token included, is replaced with its redacted form, such as
`<redacted:api_key>`. A placeholder key that is an ordinary word, such as `ollama` for a local server, is replaced too
wherever that word stands in the error; leave the key out when the server needs none.

`http` transport errors strip request URLs so endpoint paths and `list_models` pagination cursors do not leak into logs.
In Python, `httpx.LocalProtocolError` maps to a fixed message so rejected header values cannot escape the HTTP parser.

Diagnostic `detail` text on vendor error events (for example, Anthropic `overloaded_error` mapped to `transient` with
status `529`) is not normalized verbatim across languages. Match on the closed error `kind` and typed fields rather than
message text.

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
    opts = llm.ClientOptions(chat_capabilities_override=frozenset())
    req = llm.LlmRequest(model="gpt-6-luna", messages=[llm.Message.user("Hi")], max_tokens=64)
    small = llm.LlmRequest(model="gpt-6-luna", messages=[llm.Message.user("Hi")], max_tokens=8)
    cancelled = llm.CancellationToken()
    cancelled.cancel()

    async with llm.openai("sk-local-example", options=opts) as provider:
        chat = provider.chat()
        assert chat is not None
        calls: list[tuple[str, Callable[[], Awaitable[object]]]] = [
            ("cancelled", lambda: chat.dispatch(req, cancel=cancelled)),
            ("max_tokens", lambda: chat.dispatch(small)),
            ("streaming", lambda: chat.dispatch_stream(req)),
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
max_tokens: kind=configuration -> caller bug: request.max_tokens (8) is below min_output_tokens (16)
streaming: kind=capability_unsupported -> missing capability: streaming
```

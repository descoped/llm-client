---
title: Retries and timeouts
description: Egress timeouts, retry policies, attempt lifecycle, delay hints, redirects, and response body limits.
order: 18
section: Reliability and security
---

# Retries and timeouts

Every provider shares an [egress](../glossary.md#egress) transport layer configured through `ClientOptions`. It enforces
timeouts on every phase of a call, runs each attempt through a retry policy and an optional limiter, rejects HTTP
redirects, and caps buffered response bodies. Invalid options fail closed with `LlmProviderError` (`configuration`)
before any network call.

## ClientOptions

| Option | Default | Validation | Purpose |
| --- | --- | --- | --- |
| `connect_timeout` | `30 s` | Finite, `> 0` | Connection timeout, one limit for the TCP connect, the tunnel of a proxy and the TLS handshake together (`request_deadline` on unary, `awaiting_response` on streaming) |
| `unary_deadline` | `600 s` | Finite, `> 0` | Total unary deadline across admission, connect, retries, send, and body read (`request_deadline`) |
| `awaiting_response` | `600 s` | Finite, `> 0` | Streaming header timeout per attempt and non-`2xx` stream error body timeout (`awaiting_response`) |
| `stream_idle` | `600 s` | Finite, `> 0` | Streaming idle timeout between non-empty chunks of raw wire bytes (`stream_idle`) |
| `retry_policy` | `RateLimitRetry` | Implements `decide` | Decides whether and when to retry a failed attempt |
| `limiter` | None | Implements `acquire` | Admits each attempt before dispatch; see [Limiters](limiters.md) |
| `openrouter_referer` | None | Non-blank printable ASCII | `HTTP-Referer` attribution header sent on OpenRouter requests |
| `openrouter_title` | None | Non-blank printable ASCII | `X-Title` attribution header sent on OpenRouter requests |
| `openrouter_provider_preferences` | None | JSON value | Forwarded as the `provider` body field on OpenRouter requests |
| `chat_capabilities_override` | None | `ChatCapability` set | Replaces the capabilities the provider's `Chat` advertises before preflight; an empty set advertises none; see [Requests](requests.md) |
| `observer` | None | `LlmObserver` | Receives per-attempt and per-call events through provider factories; see [Observer](observer.md) |
| `trust_anchors_pem` | None | PEM certificates | Replaces the default trust anchors (CA certificates); see [Certificates of one provider](providers.md#certificates-of-one-provider) |
| `client_identity` | None | `ClientIdentity` | Client certificate chain and private key for mutual TLS (mTLS); see [Certificates of one provider](providers.md#certificates-of-one-provider) |
| `trace_context` | None | Callback | Supplies the W3C `traceparent` and `tracestate` headers of each HTTP attempt; see [Trace context propagation](observer.md#trace-context-propagation) |

`openrouter_referer` and `openrouter_title` require single-line printable ASCII (`0x20..0x7E`) without leading or
trailing spaces. Built-in retry policies and limiters validate their parameters at construction and fail with
`configuration`; see [Names across languages](names.md#retry-policy-and-limiter).

Two runtimes cap extreme durations. Java rejects `Duration` values exceeding `Duration.ofNanos(Long.MAX_VALUE)` (~292
years) with `configuration` because egress tracks elapsed time in signed 64-bit nanoseconds. TypeScript clamps timers
above `2^31 - 1` ms (~24.8 days) to prevent Node.js 32-bit timer overflow. In Go, a zero duration selects the default;
negative durations are rejected.

### Timeouts for interactive use

The defaults accommodate reasoning models that run for minutes. For interactive use, lower all four timeouts and the
retry limits, because a call can wait up to `max_retry_after` before each retry:

```python
from descoped_llm_client import ClientOptions, RateLimitRetry

interactive = ClientOptions(
    connect_timeout=5.0,
    unary_deadline=60.0,
    awaiting_response=30.0,
    stream_idle=30.0,
    retry_policy=RateLimitRetry(max_retries=2, max_retry_after=10.0),
)
```

`unary_deadline` bounds the whole call, including retries, and does not apply to streams. A stream delivers output
incrementally and has no total deadline while bytes keep arriving, so use streaming for long responses. `ClientOptions`
apply to the whole provider; create a second provider for batch workloads that need longer limits.

## Attempt lifecycle

Every `dispatch`, `dispatch_stream`, `embed`, `transcribe`, `generate_image`, `generate_speech`,
`generate_speech_stream`, `decide`, and `list_models` page runs through a single attempt loop. The retry policy and
limiter each own a distinct responsibility and operate strictly on typed errors and delay hints, never raw vendor wire
formats.

```mermaid
flowchart TD
    admit["Limiter admits the attempt (if configured)"] -->|"Rejected"| rejected["Return rate_limited (reason limiter)"]
    admit -->|"Admitted"| build["Build the request: URL, headers, encoded body"]
    build -->|"Fails"| bfail["Release the permit, return the construction error"]
    build -->|"Built"| send["Send HTTP attempt"]
    send --> classify["Classify: typed error and delay hint"]
    classify --> release["Release the permit with the outcome"]
    release --> kind{"Failed before 2xx response headers, and eligible for retry?"}
    kind -->|"No"| ret["Return response or error"]
    kind -->|"Yes"| decide{"RetryPolicy.decide"}
    decide -->|"stop"| ret
    decide -->|"retry"| sleep["Cancellable sleep for delay_ms"]
    sleep -->|"Cancelled"| canc["Return cancelled"]
    sleep -->|"Unary deadline expires"| tout["Return upstream_timeout"]
    sleep -->|"Elapsed"| admit
```

- **Retry eligibility.** The policy runs only on attempts that fail before `2xx` response headers arrive:
  non-`2xx`/non-`3xx` HTTP statuses, `http` transport errors, and `upstream_timeout`. It never runs on `cancelled`,
  `3xx` redirects (rejected as `status`), preflight failures, or failures after `2xx` response headers. Once those
  headers arrive, no request is re-sent and no stream chunk is duplicated. A request that ended in a `5xx` or a
  connection reset may still have executed and been billed upstream.
- **Post-admission request construction.** Each attempt builds its request URL, credential headers, and encoded body
  after limiter admission. If the credential of an MCP server is closed while the attempt is queued, or the input
  contains invalid Unicode, construction fails with `configuration`, nothing is transmitted, and the permit is released
  with that error. A limiter rejection ends the call before construction.
  [Closing the provider](providers.md#closing-a-provider) ends a limiter wait or a retry delay immediately with
  `configuration`.
- **Exactly-once permit release.** Unary attempts release their permit when parsing completes or fails; streams release
  when the stream terminates or fails (early closure releases as `cancelled` with the `2xx` status). Every code path,
  including cancellation, releases the permit exactly once.
- **Deadlines.** `unary_deadline` bounds an entire `dispatch`, `embed`, `transcribe`, `generate_image`,
  `generate_speech`, or `decide` call and each `list_models` page, including admission and retry sleeps; expiry returns
  `upstream_timeout` (`request_deadline`). Stream admission is bounded by limiter queue wait and cancellation;
  `awaiting_response` starts when the HTTP request is sent.
- **Per-page loops for `list_models`.** Each pagination page runs its own attempt loop, resetting attempt counts per
  page while tracking total elapsed time from call start.
- **Cancellation.** Retry sleeps and limiter waits abort immediately as `cancelled`; see
  [Cancellation](cancellation.md).

## Retry policies

A retry policy implements `decide(RetryContext)`, returning either `stop` or `retry` with a delay and delay source.
`RetryContext` provides the operation, profile ID, provider kind, model (absent for `list_models`), 1-based attempt
number, elapsed milliseconds since call start, typed attempt error, and uncapped delay hint in milliseconds. Returning
`stop` surfaces the attempt's error to the caller.

| Policy | Retries | Parameters (defaults) |
| --- | --- | --- |
| `RateLimitRetry` (default) | `rate_limited` (`rate`) | `max_retries` (`6`), `backoff_base` (`0.5 s`), `backoff_ceiling` (`8 s`), `max_retry_after` (`60 s`), `random` |
| `ResilientRetry` | `rate_limited` (`rate`), `transient` (`5xx`, `408`), `http` | Same as `RateLimitRetry`, plus `max_elapsed` (`120 s`), `budget_capacity` (`500`), `budget_retry_cost` (`5`), `budget_success_credit` (`1`) |
| `NoRetry` | None | None |

An error response with the header `x-should-retry: false` ends the call with that attempt's error, without invoking the
policy. OpenAI and Anthropic send this header when the same request must not be re-sent.

Both retrying policies evaluate decisions in this order:

1. Stop on non-retryable error kinds. `rate_limited` with reason `quota` or `limiter` is never retried, nor is
   `upstream_timeout` (timeout budgets are caller-controlled).
2. Stop when the failed attempt number exceeds `max_retries`. `6` allows up to `7` total attempts; `0` allows one
   attempt and returns `429` immediately without sleeping.
3. Stop if the delay hint exceeds `max_retry_after`, returning immediately so the caller can inspect
   `retry_after_seconds`. Otherwise, use the hint directly with source `retry_after`. Without a hint, compute
   equal-jitter exponential backoff with source `backoff`:
   `cap = min(backoff_base * 2^(attempt - 1), backoff_ceiling)` and `delay = floor(cap / 2 + r * cap / 2)` ms, where
   `r` is sampled from `random` in `[0, 1)`. Default caps are `0.5 s`, `1 s`, `2 s`, `4 s`, `8 s`, and `8 s`, yielding
   delays in the upper half of each cap.
4. `ResilientRetry` stops if `elapsed + delay` would exceed `max_elapsed`.
5. `ResilientRetry` deducts `budget_retry_cost` tokens for each `transient` or `http` retry and stops when the
   remaining budget is below `budget_retry_cost`.

`ResilientRetry` is opt-in because retrying a `5xx`, overload, or connection reset can duplicate an already-executed,
billed generation. Enable it only where duplicate execution is acceptable.

**Retry budget.** `ResilientRetry` maintains a shared token bucket across all calls and providers referencing the same
policy instance. Initial balance is `budget_capacity`. Each `transient` or `http` retry deducts `budget_retry_cost`;
each attempt that receives `2xx` response headers credits `budget_success_credit`, up to `budget_capacity`. Retrying
`429` (`rate`) consumes no tokens because the vendor paces retries. With defaults, the budget sustains indefinite
retries up to a ~16.7% failure rate (one in six attempts) and absorbs 100 retries during a full outage before failing
fast until successes refill it. The budget refills only on success, never by elapsed time. Set `budget_retry_cost = 0`
to disable the budget. All three budget parameters must be non-negative integers.

`random` defaults to the runtime's standard PRNG and is injectable for deterministic tests; values outside `[0, 1)` or
`NaN` are treated as `r = 0`. Durations must be non-negative, `backoff_ceiling >= backoff_base`, and `max_retries` a
non-negative integer.

**Custom retry policies.** Implement `decide`, and optionally `on_success` for stateful policies; `on_success` receives
`CallInfo` (operation, profile ID, provider kind, model) each time an attempt receives `2xx` response headers, and
defaults to a no-op. Both methods must be synchronous, non-blocking, and concurrency-safe. Exceptions from `on_success`
are ignored, and exceptions from `decide` evaluate as `stop` (returning the attempt's error). Returning an invalid
decision (missing value, wrong type such as a promise or coroutine from an `async` `decide`, invalid source outside
`retry_after` or `backoff`, or negative, non-integer, or non-finite millisecond delay) fails the call with `internal`.

## Delay hints and 429 classification

Adapters extract both values from vendor error responses:

- **Delay hint.** On any non-`2xx` response, `retry-after-ms` (unsigned integer milliseconds) takes precedence over
  `Retry-After` (unsigned delta-seconds or RFC 9110 HTTP-date, with past dates clamped to `0`). Values are trimmed of
  ASCII spaces and tabs; negative, fractional, non-ASCII, or unparseable values produce no hint. For Gemini `429`
  (`rate`) without headers, the hint comes from `google.rpc.RetryInfo.retryDelay` (`"39s"`, `"39.844676573s"`), rounded
  up to whole milliseconds. For OpenRouter per-minute limits without headers (free models or new accounts), the hint is
  the delta until the body's reset timestamp, capped at one minute; past timestamps produce no hint.
- **`402` classification.** `quota` on every provider, except an OpenRouter `402` whose `error.metadata.limit_source` is
  `openrouter_in_flight_budget`. That one is `rate`, because the account's in-flight requests reserve the budget only
  until their cost settles.
- **`429` classification.** Classified as `quota` when the error body reports an exhausted credit, spend, or billing
  limit; otherwise `rate`. Mapped codes: `openai` and `openai_compatible` (`error.code` in `insufficient_quota`,
  `billing_not_active`, `credit_balance_exhausted`, `project_spend_limit_exceeded`, `organization_spend_limit_exceeded`,
  `api_key_spend_limit_exceeded`, `organization_usage_limit_exceeded`, which also map to `quota` on every other error
  status); `anthropic` (`error.details.error_code` equal to `enforced_spend_limit_reached`); `gemini`
  (`google.rpc.QuotaFailure` violation with `quotaId` containing `PerDay` or `quotaValue` equal to `"0"`, ignoring body
  `retryDelay` since Google emits `1s` on exhausted daily quotas). `openrouter` and `system_one` always classify `429`
  as `rate`. Free-form error messages do not affect the classification.
- **Rate limits after `2xx` response headers.** Rate limits and exhausted credit reported in a `2xx` body or stream map
  to `rate_limited` with no delay hint and are never retried; `reason` uses the same vendor error codes.

`rate_limited` exposes `reason`, `retry_after_seconds` (the delay hint rounded up to whole seconds) and `message` (the
provider's error text); see [Errors](errors.md).

## Limiters

An optional limiter gates each attempt prior to transmission and receives its outcome. No limiter is configured by
default. Retry policies decide whether to retry; limiters decide when an attempt may proceed. The built-in
`AimdLimiter` reduces concurrency only on `429` (`rate`), leaving `5xx` and shared-capacity overload retries to the
retry policy. To delegate retry timing exclusively to a custom limiter, pair it with `NoRetry`. See
[Limiters](limiters.md) for `AimdLimiter`, `AimdCore`, and custom implementations.

## Redirects and body limits

- **No redirects.** Automatic redirects are disabled across all HTTP clients. Any `3xx` response fails closed as
  `status` so credentials never cross origins or downgrade to `http://`.
- **Direct loopback egress.** Plain `http://` requests (permitted only on exact loopback `base_url` hosts) bypass
  proxies (`HTTP_PROXY`, `ALL_PROXY`, or Java's default `ProxySelector`). `https://` requests follow standard platform
  proxy settings; see [Proxies and certificates](providers.md#proxies-and-certificates).
- **Unary response body cap.** Successful `dispatch`, `transcribe`, `decide`, and `list_models` responses buffer at
  most `32 MiB` (`33_554_432` bytes). `embed`, `generate_image`, and `generate_speech` buffer at most `256 MiB` to
  accommodate vectors, images, and audio. Oversized bodies fail closed as `parse` without reading the remainder.
- **Error body cap.** Non-`2xx` unary and streaming error bodies read at most `1 MiB` (`1_048_576` bytes) and truncate
  silently without raising a size error. Non-`2xx` streaming error reads are also bounded by the remaining
  `awaiting_response` time. A truncated or stalled error body does not mask the HTTP status; the error is classified
  from the status, the headers, and the bytes received.
- **No content encoding.** Every request sends `Accept-Encoding: identity`, and response bodies are never decompressed.
  The body limits and `stream_idle` therefore apply to raw wire bytes. A `2xx` response with another `Content-Encoding`
  fails closed as `parse` before its body is read. An error response with one is classified by its status and headers.
- **No cookies.** `Set-Cookie` headers are ignored, and no request sends a `Cookie` header.

## Example

This Python example configures `ResilientRetry` and logs each attempt and final call outcome.

```python
import asyncio
import os

from descoped_llm_client import (
    AttemptEndEvent, CallEndEvent, ClientOptions, LlmRequest, Message, ResilientRetry, openai,
)


class RetryLogger:
    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        retry = "" if event.retry is None else (
            f" retry_delay_ms={event.retry.delay_ms} source={event.retry.source.value}"
        )
        print(f"attempt={event.attempt} status={event.http_status}{retry}")

    def on_call_end(self, event: CallEndEvent) -> None:
        print(f"call outcome={event.outcome.value} attempts={event.attempts}")


async def main() -> None:
    options = ClientOptions(
        unary_deadline=30.0,
        retry_policy=ResilientRetry(max_retries=3, backoff_base=0.25, max_elapsed=20.0),
        observer=RetryLogger(),
    )
    request = LlmRequest(model="gpt-6.2-sol", messages=[Message.user("Ping")], max_tokens=32)
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
        options=options,
    ) as provider:
        chat = provider.chat()
        assert chat is not None
        response = await chat.dispatch(request)
        print(f"text={response.text}")


asyncio.run(main())
```

Observed output against `tck/server` with scenario `wire/openai-responses/resilient-retries-503-with-retry-after`
(`503` with `Retry-After: 0`, then `200`):

```text
attempt=1 status=503 retry_delay_ms=0 source=retry_after
attempt=2 status=200
call outcome=ok attempts=2
text=Pong
```

## Next

- [Limiters](limiters.md) covers per-key admission control and attempt outcomes.
- [Errors](errors.md) maps `upstream_timeout`, `rate_limited`, `status`, and `parse` variants.
- [Cancellation](cancellation.md) covers cancellation checkpoints during HTTP calls, retry delays, and streams.
- [Observer](observer.md) documents `AttemptEndEvent`, `CallEndEvent`, and `RetryWait`.
- [Names across languages](names.md) lists every `ClientOptions` field, policy and limiter name across all six
  languages.

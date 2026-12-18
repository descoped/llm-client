---
title: Retries and timeouts
description: >-
  Configure the four egress timeouts, the retry policy, the limiter, redirect refusal and response body limits.
order: 12
section: Reliability and security
---

# Retries and timeouts

Every provider shares an [egress](../glossary.md#egress) transport layer configured through `ClientOptions`. It
enforces four timeouts, runs each attempt through a retry policy and an optional limiter, refuses HTTP redirects, and
caps buffered response bodies. Invalid options fail closed with `LlmProviderError` (`configuration`) before any
network call.

## ClientOptions

| Option | Default | Validation | Purpose |
| --- | --- | --- | --- |
| `connect_timeout` | `30 s` | Finite, `> 0` | TCP connect timeout (`request_deadline` on unary, `awaiting_response` on streaming) |
| `unary_deadline` | `120 s` | Finite, `> 0` | Total unary deadline across admission, connect, retries, send, and body read (`request_deadline`) |
| `awaiting_response` | `600 s` | Finite, `> 0` | Streaming header timeout per attempt and non-`2xx` stream error body timeout (`awaiting_response`) |
| `stream_idle` | `600 s` | Finite, `> 0` | Streaming inter-byte silence timeout measured on non-empty raw wire bytes (`stream_idle`) |
| `retry_policy` | `RateLimitRetry` | Implements `decide` | Decides whether a failed attempt is tried again and after how long |
| `limiter` | None | Implements `acquire` | Admits each attempt; none means every attempt is sent at once |
| `openrouter_referer` | None | Non-blank printable ASCII | `HTTP-Referer` attribution header sent on OpenRouter requests |
| `openrouter_title` | None | Non-blank printable ASCII | `X-Title` attribution header sent on OpenRouter requests |
| `openrouter_provider_preferences` | None | JSON value | Forwarded as the `provider` body field on OpenRouter requests |
| `capabilities_override` | None | Capability set | Replaces advertised provider capabilities before preflight; see [Requests](requests.md) |
| `observer` | None | `LlmObserver` | Receives per-attempt and per-call events through provider factories; see [Observer](observer.md) |

`openrouter_referer` and `openrouter_title` accept only single-line printable ASCII (`0x20..0x7E`). The shipped retry
policies and limiter check their own parameters when they are built and fail with `configuration`; each language's
spelling is in [Names across languages](names.md#retry-policy-and-limiter).

Two runtimes bound a very long timeout. Java refuses a `Duration` above `Duration.ofNanos(Long.MAX_VALUE)` (about 292
years) with `configuration`, because the egress counts time in `long` nanoseconds. TypeScript arms a timer longer than
`2^31 - 1` ms (about 24.8 days) at that length, because Node.js would otherwise fire it after 1 ms.

## The attempt loop

Every `dispatch`, `dispatch_stream` and `list_models` page request runs through one attempt loop. The retry policy and
the limiter each do one job in it, and neither sees a vendor's wire format: the adapter has already turned the answer
into a typed error and a delay hint.

```mermaid
flowchart TD
    admit["Limiter admits the attempt (when one is set)"] -->|"Refused"| refused["Return rate_limited (reason limiter)"]
    admit -->|"Admitted"| send["Send HTTP attempt"]
    send --> classify["Classify: typed error and delay hint"]
    classify --> release["Release the permit with the outcome"]
    release --> kind{"Failed before a 2xx head, and retryable in kind?"}
    kind -->|"No"| ret["Return response or error"]
    kind -->|"Yes"| decide{"RetryPolicy.decide"}
    decide -->|"stop"| ret
    decide -->|"retry"| sleep["Cancellable sleep for delay_ms"]
    sleep -->|"Cancelled"| canc["Return cancelled"]
    sleep -->|"Unary deadline hit"| tout["Return upstream_timeout"]
    sleep -->|"Elapsed"| admit
```

- **Retryable in kind.** The policy is asked only about an attempt that failed before any `2xx` response head arrived:
  a non-`2xx`, non-`3xx` status, a transport error (`http`), or an `upstream_timeout`. It is never asked about
  `cancelled`, a `3xx` (refused as `status`), a preflight refusal (no attempt was made), or anything after a `2xx`
  head. Once a vendor has accepted a request, nothing is sent twice and no stream chunk is repeated.
- **One release per permit.** A unary attempt releases its permit when its response is parsed or fails. A stream
  releases it when the stream ends or fails, and a stream closed early is released as `cancelled` with its `2xx`
  status. Every path releases exactly once, cancellation included.
- **Deadlines.** `unary_deadline` bounds a whole `dispatch` call and each `list_models` page, admissions and retry
  waits included; a wait it cuts short returns `upstream_timeout` (`request_deadline`). A stream's admission is bounded
  by the limiter's own queue wait and by cancellation, and `awaiting_response` starts when the request is sent.
- **`list_models` pages.** Each page has its own loop, so the retry budget and the attempt number restart per page,
  while the elapsed time runs from the start of the call.
- **Cancellation.** The retry sleep and the limiter's wait both end at once as `cancelled`; see
  [Cancellation](cancellation.md).

## Retry policies

A policy has one method, `decide`, which receives a `RetryContext` and returns `stop` or `retry` with a delay and its
source. The context holds the operation, the profile id, the provider kind, the model (absent for `list_models`), the
1-based number of the attempt that failed, the milliseconds elapsed since the call started, the attempt's error, and
its delay hint in milliseconds, uncapped. When the policy stops, the call returns that error.

| Policy | Retries | Parameters (defaults) |
| --- | --- | --- |
| `RateLimitRetry` (the default) | `rate_limited` with reason `rate` | `max_retries` (`6`), `backoff_base` (`0.5 s`), `backoff_ceiling` (`8 s`), `max_retry_after` (`60 s`), `random` |
| `ResilientRetry` | `rate_limited` with reason `rate`, `transient`, and `http` | the same, plus `max_elapsed` (`120 s`) |
| `NoRetry` | nothing | none |

Both retrying policies decide the same way, in order:

1. An error they do not retry stops. A `429` with reason `quota` or `limiter` is never retried, and neither is
   `upstream_timeout`: its length is the caller's choice.
2. When the failed attempt's number is above `max_retries`, the policy stops. `6` allows up to `7` attempts; `0`
   allows one, and a `429` returns at once without sleeping.
3. With a delay hint, the delay is the hint capped at `max_retry_after`, source `retry_after`. Without one it is
   equal-jitter exponential backoff, source `backoff`: `cap = min(backoff_base * 2^(attempt - 1), backoff_ceiling)`
   and `delay = floor(cap / 2 + r * cap / 2)` ms, with `r` drawn from `random` in `[0, 1)`. With the defaults the caps
   are `0.5 s`, `1 s`, `2 s`, `4 s`, `8 s` and `8 s`, and each wait falls in the upper half of its cap.
4. `ResilientRetry` also stops when the elapsed time plus the delay would pass `max_elapsed`.

`random` defaults to the language's ordinary random generator and is a parameter so that tests can fix it. Durations
must be non-negative, `backoff_ceiling` at least `backoff_base`, and `max_retries` a non-negative integer.

**Writing your own policy.** Implement `decide`. It is synchronous, must not block, and is called concurrently from
many calls. If it throws, the decision counts as `stop` and the call returns the attempt's own error. A `retry` whose
delay is negative, fractional or not finite ends the call with `internal`.

## Delay hint and 429 reason

The adapter reads both from the attempt's response.

- **Delay hint.** On any non-`2xx` response, `retry-after-ms` (an unsigned integer of milliseconds) wins over
  `Retry-After` (unsigned delta-seconds, or an RFC 9110 HTTP-date where a past date is `0`). Values are trimmed of
  ASCII space and tab; a negative, decimal, non-ASCII or unparseable value is no hint.
- **Reason of a `429`.** `quota` when the error body says the account's credit, spend or billing limit is reached,
  else `rate`. For `openai` and `openai_compatible` that is `error.code` `insufficient_quota`,
  `credit_balance_exhausted`, `project_spend_limit_exceeded` or `organization_spend_limit_exceeded`; for `anthropic`,
  `error.details.error_code` `enforced_spend_limit_reached`. `gemini` and `openrouter` always give `rate`.
- **Mid-stream rate limit.** A rate limit a vendor reports inside a stream after its `2xx` head is `rate_limited` with
  reason `rate` and no hint, and is never retried.

`rate_limited` carries the reason and `retry_after_seconds`, the hint rounded up to whole seconds; see
[Errors](errors.md).

## Limiters

A limiter's `acquire` receives a `CallInfo` (operation, profile id, provider kind, model) and returns a `Permit` or
an error. It may wait, must end at once as `cancelled` when the call is cancelled, and may refuse with `rate_limited`
reason `limiter`, which ends the call without asking the policy. The egress hands each permit an `AttemptOutcome`:
the HTTP status, the error, the delay hint, the [safe headers](secrets.md#safe-headers-transport-errors-and-redirects)
and the token usage. One limiter can be passed to several providers to share its state, so an implementation must be
safe for concurrent use. An `LlmProviderError` from `acquire` ends the call as it is; any other throw or panic ends it
as `internal`, and one from `release` is ignored. The time an attempt spent in `acquire` is reported as `queued_ms` on
its [observer](observer.md) event.

**`AimdLimiter`** keeps an additive-increase, multiplicative-decrease concurrency limit per key: the profile id and
the model (`provider_model`, the default; `list_models` uses the profile id), or the profile id alone (`provider`).

| Parameter | Default | Rule |
| --- | --- | --- |
| `initial_limit` | `4` | Between `min_limit` and `max_limit` |
| `min_limit` | `1` | At least `1` |
| `max_limit` | `64` | At least `min_limit` |
| `decrease_factor` | `0.7` | In `(0, 1)`; cuts the limit on a busy answer without a delay hint |
| `hinted_decrease_factor` | `0.5` | In `(0, 1)`; cuts the limit on a busy answer with a delay hint |
| `max_pause` | `60 s` | Caps the pause a delay hint sets |
| `max_queue_wait` | `60 s` | The longest an attempt waits for admission |

- **Admission.** An attempt goes ahead when its key is not paused and fewer than `floor(limit)` attempts are in
  flight; others wait in arrival order. An attempt that would wait past `max_queue_wait` is refused with
  `rate_limited` reason `limiter`, at once when the pause already outlasts it, with the remaining pause in
  `retry_after_seconds`.
- **Good answer** (a `2xx` head and no error): when the key has counted `floor(limit)` of them, the limit grows by one,
  up to `max_limit`.
- **Busy answer** (`rate_limited` reason `rate`, or `transient`): the limit is cut once per overload, so a burst of
  answers to one overload cuts it once, down to `min_limit`. A delay hint also pauses the key for the hint, capped at
  `max_pause`.
- **Any other outcome** (reason `quota`, other errors, a stream closed early) only frees the place.

**`AimdCore`** is the same rules as a pure state machine on a clock you pass in milliseconds: `try_acquire`
(admitted, queued or refused), `release`, `advance`, `withdraw` for a waiting attempt that gave up, and `snapshot` of
a key. `AimdLimiter` drives it with the runtime's clock and timers. Use `AimdCore` to drive the rules another way,
synchronously or shared across processes.

**Writing your own limiter.** Implement `acquire` and a permit with `release`. `safe_headers` carry `retry-after`,
`retry-after-ms`, `x-ratelimit-*` and `anthropic-ratelimit-*` (remaining requests and tokens, reset times), and `usage`
carries the tokens an answer used, so a limiter can keep a budget of requests or tokens per key or per host. When the
limiter alone decides when to try again, pair it with `NoRetry`: every call then makes one attempt, and a `429`
returns `rate_limited` at once with its reason and `retry_after_seconds`.

## Redirects and body limits

- **No redirects.** HTTP clients disable automatic redirects. Any `3xx` response fails closed immediately as `status`
  so credentials never forward across origins or downgrade to plain `http://`.
- **No proxy for loopback.** A plain `http://` request, which only a loopback `base_url` allows, is sent direct and
  never through a proxy (`HTTP_PROXY`, `ALL_PROXY`, or a Java default `ProxySelector`). `https://` requests keep the
  HTTP stack's usual proxy handling.
- **Unary response cap.** Successful `dispatch` and `list_models` bodies buffer at most `32 MiB` (`33_554_432` bytes).
  Larger bodies fail closed as `parse` without buffering the remainder.
- **Error body cap.** Non-`2xx` bodies for unary and streaming calls read at most `1 MiB` (`1_048_576` bytes) and
  truncate without raising a size error. Non-`2xx` streaming error reads are also bounded by `awaiting_response`.
- **Raw-byte streaming.** Streaming calls send `Accept-Encoding: identity` so `stream_idle` measures raw wire bytes and
  resets on SSE keep-alive comments such as `: keepalive`. Any `2xx` streaming response with another `Content-Encoding`
  fails closed as `parse`; see [Streaming](streaming.md).

## Example

This script retries with `ResilientRetry`, admits each attempt through an `AimdLimiter`, and logs every attempt.

```python
import asyncio
import os

from descoped_llm_client import (
    AimdLimiter, AttemptEndEvent, CallEndEvent, ClientOptions, LlmRequest, Message, ResilientRetry,
    openai,
)


class RetryLogger:
    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        retry = "" if event.retry is None else (
            f" retry_delay_ms={event.retry.delay_ms} source={event.retry.source.value}"
        )
        print(f"attempt={event.attempt} status={event.http_status} queued_ms={event.queued_ms}{retry}")

    def on_call_end(self, event: CallEndEvent) -> None:
        print(f"call outcome={event.outcome.value} attempts={event.attempts}")


async def main() -> None:
    options = ClientOptions(
        unary_deadline=30.0,
        retry_policy=ResilientRetry(max_retries=3, backoff_base=0.25, max_elapsed=20.0),
        limiter=AimdLimiter(),
        observer=RetryLogger(),
    )
    request = LlmRequest(model="gpt-6.2-sol", messages=[Message.user("Ping")], max_tokens=32)
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
        options=options,
    ) as provider:
        response = await provider.dispatch(request)
        print(f"text={response.text}")


asyncio.run(main())
```

Running it against the local loopback test server (`tck/server`) with scenario
`wire/openai-responses/resilient-retries-503-with-retry-after` (`503` with `Retry-After: 0`, then `200`) prints this
output.

```text
attempt=1 status=503 queued_ms=0 retry_delay_ms=0 source=retry_after
attempt=2 status=200 queued_ms=0
call outcome=ok attempts=2
text=Pong
```

## Next

- [Errors](errors.md) maps `upstream_timeout`, `rate_limited`, `status`, and `parse` variants.
- [Cancellation](cancellation.md) explains cancel-biased races during HTTP calls, sleeps, and streams.
- [Observer](observer.md) documents `AttemptEndEvent`, `CallEndEvent`, and `RetryWait`.
- [Names across languages](names.md) lists every `ClientOptions` field, policy and limiter name across all six
  languages.

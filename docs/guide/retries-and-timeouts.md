---
title: Retries and timeouts
description: >-
  Configure the egress timeouts and the retry policy, and see how attempts are retried, redirects refused and
  response bodies capped.
order: 18
section: Reliability and security
---

# Retries and timeouts

Every provider shares an [egress](../glossary.md#egress) transport layer configured through `ClientOptions`. It enforces
timeouts on every phase of a call, runs each attempt through a retry policy and an optional limiter, refuses HTTP
redirects, and caps buffered response bodies. Invalid options fail closed with `LlmProviderError` (`configuration`)
before any network call.

## ClientOptions

| Option | Default | Validation | Purpose |
| --- | --- | --- | --- |
| `connect_timeout` | `30 s` | Finite, `> 0` | TCP connect timeout (`request_deadline` on unary, `awaiting_response` on streaming) |
| `unary_deadline` | `600 s` | Finite, `> 0` | Total unary deadline across admission, connect, retries, send, and body read (`request_deadline`) |
| `awaiting_response` | `600 s` | Finite, `> 0` | Streaming header timeout per attempt and non-`2xx` stream error body timeout (`awaiting_response`) |
| `stream_idle` | `600 s` | Finite, `> 0` | Streaming inter-byte silence timeout measured on non-empty raw wire bytes (`stream_idle`) |
| `retry_policy` | `RateLimitRetry` | Implements `decide` | Decides whether a failed attempt is tried again and after how long |
| `limiter` | None | Implements `acquire` | Admits each attempt; see [Limiters](limiters.md) |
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
`2^31 - 1` ms (about 24.8 days) at that length, because Node.js would otherwise fire it after 1 ms. In Go a zero
timeout selects the default, and only a negative one is refused.

## The attempt loop

Every `dispatch`, `dispatch_stream`, `embed`, `transcribe`, `generate_image`, `generate_speech`,
`generate_speech_stream` and `list_models` page request runs through one attempt loop. The retry policy and the limiter
each do one job in it, and neither sees a vendor's wire format: the adapter has already turned the answer into a typed
error and a delay hint.

```mermaid
flowchart TD
    admit["Limiter admits the attempt (when one is set)"] -->|"Refused"| refused["Return rate_limited (reason limiter)"]
    admit -->|"Admitted"| build["Build the request: URL, headers, encoded body"]
    build -->|"Fails"| bfail["Release the permit, return the build's error"]
    build -->|"Built"| send["Send HTTP attempt"]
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
  head. Once a vendor has answered `2xx`, nothing is sent twice and no stream chunk is repeated. A request ended by
  a `5xx` or a connection reset may already have run at the vendor, and been billed; a policy that retries it sends
  it again.
- **Built after admission.** Every operation builds its request inside the attempt, after the limiter admits it: the
  URL, the headers with the credential, and the body encoded to bytes. A provider or MCP credential closed while the
  attempt waited, or text that is not well-formed Unicode, fails there as `configuration`; nothing is sent and the
  permit is released with that error. A limiter that refuses the attempt answers first.
- **One release per permit.** A unary attempt releases its permit when its response is parsed or fails. A stream
  releases it when the stream ends or fails, and a stream closed early is released as `cancelled` with its `2xx`
  status. Every path releases exactly once, cancellation included.
- **Deadlines.** `unary_deadline` bounds a whole `dispatch`, `embed`, `transcribe`, `generate_image` or
  `generate_speech` call and each `list_models` page, admissions and retry waits included; a wait it cuts short returns
  `upstream_timeout` (`request_deadline`). A stream's admission is bounded by the limiter's own queue wait and by
  cancellation, and `awaiting_response` starts when the request is sent.
- **`list_models` pages.** Each page has its own loop, so the retry budget and the attempt number restart per page,
  while the elapsed time runs from the start of the call.
- **Cancellation.** The retry sleep and the limiter's wait both end at once as `cancelled`; see
  [Cancellation](cancellation.md).

## Retry policies

A policy has one required method, `decide`, which receives a `RetryContext` and returns `stop` or `retry` with a delay
and its source. The context holds the operation, the profile id, the provider kind, the model (absent for
`list_models`), the 1-based number of the attempt that failed, the milliseconds elapsed since the call started, the
attempt's error, and its delay hint in milliseconds, uncapped. When the policy stops, the call returns that error.

| Policy | Retries | Parameters (defaults) |
| --- | --- | --- |
| `RateLimitRetry` (the default) | `rate_limited` with reason `rate` | `max_retries` (`6`), `backoff_base` (`0.5 s`), `backoff_ceiling` (`8 s`), `max_retry_after` (`60 s`), `random` |
| `ResilientRetry` | `rate_limited` with reason `rate`, `transient`, and `http` | the same, plus `max_elapsed` (`120 s`), `budget_capacity` (`500`), `budget_retry_cost` (`5`), `budget_success_credit` (`1`) |
| `NoRetry` | nothing | none |

Both retrying policies decide the same way, in order:

1. An error they do not retry stops. A `429` with reason `quota` or `limiter` is never retried, and neither is
   `upstream_timeout`: its length is the caller's choice.
2. When the failed attempt's number is above `max_retries`, the policy stops. `6` allows up to `7` attempts; `0`
   allows one, and a `429` returns at once without sleeping.
3. A delay hint longer than `max_retry_after` stops: the vendor has said that an earlier attempt fails, so the call
   returns at once and `retry_after_seconds` tells you how long to wait. Any other hint is the delay, source
   `retry_after`. Without a hint it is equal-jitter exponential backoff, source `backoff`:
   `cap = min(backoff_base * 2^(attempt - 1), backoff_ceiling)` and
   `delay = floor(cap / 2 + r * cap / 2)` ms, with `r` drawn from `random` in `[0, 1)`. With the defaults the caps
   are `0.5 s`, `1 s`, `2 s`, `4 s`, `8 s` and `8 s`, and each wait falls in the upper half of its cap.
4. `ResilientRetry` also stops when the elapsed time plus the delay would pass `max_elapsed`.
5. `ResilientRetry` pays each retry of `transient` or `http` from its retry budget, and stops when the budget holds
   fewer than `budget_retry_cost` tokens.

`ResilientRetry` is opt-in because it sends again a request that a `5xx`, an overload answer or a connection reset
ended, and the vendor may already have run that one, and billed it. Choose it where a repeated generation is
acceptable.

**The retry budget.** `ResilientRetry` holds a count of tokens, shared by every call that uses the same policy
instance, on every provider you pass it to. It starts at `budget_capacity`. A retry of `transient` or `http` takes
`budget_retry_cost` tokens; every attempt that gets a `2xx` head adds `budget_success_credit`, up to the capacity. A
retry of a `429` rate limit takes nothing, since the vendor paces it. With the defaults the budget holds steady while
at most one attempt in six fails, so a vendor that answers a few percent of requests with `503` is retried
indefinitely; in an outage the 500 tokens pay for 100 retries, after which `transient` and `http` failures return at
once, until successes refill the budget. It never refills with time. `budget_retry_cost = 0` turns it off. The three
are non-negative integers.

`random` defaults to the language's ordinary random generator and is a parameter so that tests can fix it. A value
outside `[0, 1)`, or not a number, is taken as `r = 0`. Durations must be non-negative, `backoff_ceiling` at least
`backoff_base`, and `max_retries` a non-negative integer.

**Writing your own policy.** Implement `decide`, and `on_success` when the policy keeps state across calls: it
receives the call's `CallInfo` (operation, profile id, provider kind, model) once for each attempt that gets a `2xx`
head, and does nothing by default. Both are synchronous, must not block, and are called concurrently from many calls;
an exception from `on_success` is ignored. If `decide` throws, the decision counts as `stop` and the call returns the
attempt's own error. A decision that is neither `stop` nor a valid `retry` ends the call with `internal`: no decision at
all, a value of another type (an `async` `decide` returns a promise or coroutine, not a decision), or a `retry` whose
source is not `retry_after` or `backoff`, or whose delay is negative, not whole milliseconds or not finite.

## Delay hint and 429 reason

The adapter reads both from the attempt's response.

- **Delay hint.** On any non-`2xx` response, `retry-after-ms` (an unsigned integer of milliseconds) wins over
  `Retry-After` (unsigned delta-seconds, or an RFC 9110 HTTP-date where a past date is `0`). Values are trimmed of
  ASCII space and tab; a negative, decimal, non-ASCII or unparseable value is no hint. A Gemini `429` rate limit
  without such a header takes its hint from the body: the `retryDelay` of its `google.rpc.RetryInfo` detail (`"39s"`,
  `"39.844676573s"`), rounded up to whole milliseconds. OpenRouter's per-minute limits, on free models
  and on new accounts, have no such header either: the hint is the time until the reset the error body states, at most a
  minute away. A reset your clock has already passed is no hint.
- **Reason of a `429`.** `quota` when the error body says the account's credit, spend or billing limit is reached,
  else `rate`. For `openai` and `openai_compatible` that is `error.code` `insufficient_quota`,
  `credit_balance_exhausted`, `project_spend_limit_exceeded`, `organization_spend_limit_exceeded`,
  `api_key_spend_limit_exceeded` or `organization_usage_limit_exceeded`; for `anthropic`,
  `error.details.error_code` `enforced_spend_limit_reached`; for `gemini`, a `google.rpc.QuotaFailure` detail with a
  violation whose `quotaId` contains `PerDay` (the daily quota) or whose `quotaValue` is `"0"` (no quota for the model
  on your tier). A Gemini quota takes no hint from its body: Google states `1s` on a spent daily quota, which no
  short wait cures. `openrouter` always gives `rate`. The message text is never matched.
- **Mid-stream rate limit.** A rate limit a vendor reports inside a stream after its `2xx` head is `rate_limited` with
  no hint and is never retried. Its reason is read from the error in the event, by the same codes as from a body.

`rate_limited` carries the reason and `retry_after_seconds`, the hint rounded up to whole seconds; see
[Errors](errors.md).

## Limiters

A limiter admits each attempt before it is sent and is told how it ended, so it can hold attempts back while a vendor is
busy. None is set by default. The policy decides whether an attempt is tried again; the limiter decides when an attempt
may go. The shipped `AimdLimiter` lowers its limit only on a `429` rate limit: a `5xx` or overload answer reports the
vendor's shared capacity, which your concurrency does not change, and retrying those is the policy's job. When your own
limiter alone decides when to try again, pair it with `NoRetry`. The shipped `AimdLimiter`, the `AimdCore` rules behind
it, and how to write your own are in [Limiters](limiters.md).

## Redirects and body limits

- **No redirects.** HTTP clients disable automatic redirects. Any `3xx` response fails closed immediately as `status`
  so credentials never forward across origins or downgrade to plain `http://`.
- **No proxy for loopback.** A plain `http://` request, which only a loopback `base_url` allows, is sent direct and
  never through a proxy (`HTTP_PROXY`, `ALL_PROXY`, or a Java default `ProxySelector`). `https://` requests keep the
  HTTP stack's usual proxy handling; see
  [Proxies and certificates](providers.md#proxies-and-certificates).
- **Unary response cap.** Successful `dispatch`, `transcribe` and `list_models` bodies buffer at most `32 MiB`
  (`33_554_432` bytes), and those of `embed`, `generate_image` and `generate_speech` `256 MiB`, because vectors, images
  and audio are large.
  Larger bodies fail closed as `parse` without buffering the remainder.
- **Error body cap.** Non-`2xx` bodies for unary and streaming calls read at most `1 MiB` (`1_048_576` bytes) and
  truncate without raising a size error. Non-`2xx` streaming error reads are also bounded by `awaiting_response`.
- **Raw-byte streaming.** Streaming calls send `Accept-Encoding: identity` so `stream_idle` measures raw wire bytes and
  resets on SSE keep-alive comments such as `: keepalive`. Any `2xx` streaming response with another `Content-Encoding`
  fails closed as `parse`; see [Streaming](streaming.md).

## Example

This script retries with `ResilientRetry` and logs every attempt and the call.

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
        response = await provider.dispatch(request)
        print(f"text={response.text}")


asyncio.run(main())
```

Running it against the local loopback test server (`tck/server`) with scenario
`wire/openai-responses/resilient-retries-503-with-retry-after` (`503` with `Retry-After: 0`, then `200`) prints this
output.

```text
attempt=1 status=503 retry_delay_ms=0 source=retry_after
attempt=2 status=200
call outcome=ok attempts=2
text=Pong
```

## Next

- [Limiters](limiters.md) admits attempts per key and reads each attempt's outcome.
- [Errors](errors.md) maps `upstream_timeout`, `rate_limited`, `status`, and `parse` variants.
- [Cancellation](cancellation.md) explains cancel-biased races during HTTP calls, sleeps, and streams.
- [Observer](observer.md) documents `AttemptEndEvent`, `CallEndEvent`, and `RetryWait`.
- [Names across languages](names.md) lists every `ClientOptions` field, policy and limiter name across all six
  languages.

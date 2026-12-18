---
title: Retries and timeouts
description: Configure the four egress timeouts, bounded 429 retries, redirect refusal and response body limits.
order: 12
section: Reliability and security
---

# Retries and timeouts

Every provider shares an [egress](../glossary.md#egress) transport layer configured through `ClientOptions`. It
enforces four timeouts, retries only HTTP `429`, refuses HTTP redirects, and caps buffered response bodies. Invalid
options fail closed with `LlmProviderError` (`configuration`) before any network call.

## ClientOptions

| Option | Default | Validation | Purpose |
| --- | --- | --- | --- |
| `connect_timeout` | `30 s` | Finite, `> 0` | TCP connect timeout (`request_deadline` on unary, `awaiting_response` on streaming) |
| `unary_deadline` | `120 s` | Finite, `> 0` | Total unary deadline across connect, retries, send, and body read (`request_deadline`) |
| `awaiting_response` | `600 s` | Finite, `> 0` | Streaming header timeout per attempt and non-`2xx` stream error body timeout (`awaiting_response`) |
| `stream_idle` | `600 s` | Finite, `> 0` | Streaming inter-byte silence timeout measured on non-empty raw wire bytes (`stream_idle`) |
| `max_rate_limit_retries` | `6` | Integer `>= 0` | Maximum `429` retries (`6` retries equals up to `7` total attempts) |
| `retry_backoff_base` | `0.5 s` | Finite, `>= 0` | Initial exponential backoff delay when `Retry-After` is absent or unparseable |
| `retry_backoff_ceiling` | `8 s` | Finite, `>= 0` | Maximum exponential backoff delay |
| `max_retry_after` | `60 s` | Finite, `>= 0` | Upper cap applied to any parsed `Retry-After` delay |
| `openrouter_referer` | None | Non-blank printable ASCII | `HTTP-Referer` attribution header sent on OpenRouter requests |
| `openrouter_title` | None | Non-blank printable ASCII | `X-Title` attribution header sent on OpenRouter requests |
| `openrouter_provider_preferences` | None | JSON value | Forwarded as the `provider` body field on OpenRouter requests |
| `capabilities_override` | None | Capability set | Replaces advertised provider capabilities before preflight; see [Requests](requests.md) |
| `observer` | None | `LlmObserver` | Receives per-attempt and per-call events through provider factories; see [Observer](observer.md) |

`openrouter_referer` and `openrouter_title` accept only single-line printable ASCII (`0x20..0x7E`). In Go, zero values
select defaults, so `ClientOptions` adds `RetryBackoffBaseSet` and `MaxRateLimitRetriesSet` to distinguish an explicit
zero from an unset field; see [Go](go.md) and [Names across languages](names.md).

Two runtimes bound a very long timeout. Java refuses a `Duration` above `Duration.ofNanos(Long.MAX_VALUE)` (about 292
years) with `configuration`, because the egress counts time in `long` nanoseconds. TypeScript arms a timer longer than
`2^31 - 1` ms (about 24.8 days) at that length, because Node.js would otherwise fire it after 1 ms.

## Bounded 429 retries

Every `dispatch`, `dispatch_stream`, and `list_models` call runs through the same `429`-only retry loop. HTTP `5xx`,
other `4xx`, timeouts, transport errors, and cancellation are never retried automatically; see [Errors](errors.md).

```mermaid
flowchart TD
    send["Send HTTP attempt"] --> check{"HTTP 429 and retries left?"}
    check -->|"No"| ret["Return response or error"]
    check -->|"Yes"| ra{"Valid Retry-After?"}
    ra -->|"Yes"| ra_wait["Delta seconds or HTTP-date (capped at max_retry_after)"]
    ra -->|"No"| exp_wait["min(base * 2^attempt, ceiling)"]
    ra_wait --> sleep["Cancellable sleep"]
    exp_wait --> sleep
    sleep -->|"Cancelled"| canc["Return cancelled"]
    sleep -->|"Unary deadline hit"| tout["Return upstream_timeout"]
    sleep -->|"Elapsed"| send
```

- **Retry budget.** With the default `max_rate_limit_retries` of `6`, egress makes up to `7` total attempts. When the
  final `429` exhausts the budget, egress returns `rate_limited` immediately without sleeping and includes the parsed
  integer `retry_after_seconds` when present.
- **Delay selection.** `Retry-After` accepts unsigned integer delta seconds (trimmed of ASCII space and tab) or an
  RFC 9110 HTTP-date (past dates yield `0 s`), capped at `max_retry_after`. When `Retry-After` is absent or invalid,
  egress computes zero-jitter exponential backoff (`0.5 s`, `1 s`, `2 s`, `4 s`, `8 s`, `8 s` with defaults).
- **Release and cancellation.** Egress closes each `429` response before sleeping, bounds unary sleeps by
  `unary_deadline`, and aborts any sleep immediately as `cancelled` on cancellation (see
  [Cancellation](cancellation.md)).

## Pacing calls with your own limiter

llm-client keeps no rate limiter of its own and does not pace calls before they start. An application that shares
limits across calls, keys or processes plugs its own limiter in at three points:

1. **One attempt per call.** Set `max_rate_limit_retries` to `0` (each language's spelling is in
   [Names across languages](names.md#egress-options-and-observer)). Every call then makes exactly one HTTP attempt,
   and a `429` returns `rate_limited` at once with `retry_after_seconds` from `Retry-After`, so the limiter decides
   when to try again.
2. **Gate before the call.** Take a place in the limiter before `dispatch`, `dispatch_stream` or `list_models`, and
   give it back when the call returns or the stream is closed.
3. **Read every answer.** The [observer](observer.md)'s `on_attempt_end` carries each attempt's `http_status` and its
   `safe_headers`: `retry-after`, `anthropic-ratelimit-*` and `x-ratelimit-*` (remaining requests and tokens, reset
   times). `on_call_end` carries the call's token `usage` for a token budget.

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

This script configures `ClientOptions` with explicit timeout and retry limits and attaches an observer to show a `429`
retry honouring `Retry-After`.

```python
import asyncio
import os

from descoped_llm_client import (
    AttemptEndEvent, CallEndEvent, ClientOptions, LlmRequest, Message, openai,
)


class RetryLogger:
    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        if event.retry is not None:
            print(
                f"attempt={event.attempt} status={event.http_status} "
                f"retry_delay_ms={event.retry.delay_ms} source={event.retry.source.value}"
            )
        else:
            print(f"attempt={event.attempt} status={event.http_status}")

    def on_call_end(self, event: CallEndEvent) -> None:
        print(f"call outcome={event.outcome.value} attempts={event.attempts}")


async def main() -> None:
    options = ClientOptions(
        connect_timeout=10.0,
        unary_deadline=30.0,
        max_rate_limit_retries=4,
        retry_backoff_base=0.5,
        retry_backoff_ceiling=8.0,
        max_retry_after=60.0,
        observer=RetryLogger(),
    )
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Ping")],
        max_tokens=32,
    )
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
        options=options,
    ) as provider:
        response = await provider.dispatch(request)
        print(f"text={response.text}")


asyncio.run(main())
```

Running this script against the local loopback test server (`tck/server`) using scenario
`wire/openai-responses/retry-429-then-ok` (`429` with `Retry-After: 0`, then `200`) produces this output.

```text
attempt=1 status=429 retry_delay_ms=0 source=retry_after
attempt=2 status=200
call outcome=ok attempts=2
text=Pong
```

## Next

- [Errors](errors.md) maps `upstream_timeout`, `rate_limited`, `status`, and `parse` variants.
- [Cancellation](cancellation.md) explains cancel-biased races during HTTP calls, sleeps, and streams.
- [Observer](observer.md) documents `AttemptEndEvent`, `CallEndEvent`, and `RetryWait`.
- [Names across languages](names.md) lists every `ClientOptions` field name across all six languages.

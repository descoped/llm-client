---
title: Observer
description: >-
  Attach ClientOptions.observer to inspect every HTTP attempt and finished call without built-in logging, and send your
  trace context with each request.
order: 23
section: Testing and observability
---

# Observer

`LlmObserver` is an optional hook on `ClientOptions` that reports every HTTP attempt and every completed provider call.
The client has no global observer, no telemetry environment variables, and no built-in logger. Callers build metrics,
traces, and logs on top of these events.

An observer defines two synchronous methods (`on_attempt_end` and `on_call_end`) and attaches through `create_provider`
or any direct vendor factory. Passing `ClientOptions.observer` straight to a concrete adapter constructor fails closed
with `LlmProviderError.configuration` instead of ignoring the hook. A provider created without an observer is not
wrapped and adds no overhead.

Observation covers `dispatch`, `dispatch_stream`, `embed`, `transcribe`, `generate_image`, `generate_speech`,
`generate_speech_stream`, `decide` and `list_models`. `ReplayProvider` makes no network requests and does not invoke an
observer. See [Names across languages](names.md) for method and field names in Rust, TypeScript, Java, and Go, and
[Glossary](../glossary.md#observer) for the term definition.

## Event order

For each call, the client delivers every `AttemptEndEvent` in order before delivering a single `CallEndEvent`. Resource
teardown of HTTP responses and streams runs before, and independently of, the observer.

```mermaid
sequenceDiagram
    participant Caller
    participant Client
    participant Vendor
    participant Observer
    Caller->>Client: dispatch(request)
    Client->>Vendor: Attempt 1 (HTTP POST)
    Vendor-->>Client: 429 (Retry-After: 0)
    Client->>Observer: on_attempt_end(attempt=1, status=429, retry=retry_after)
    Client->>Vendor: Attempt 2 (HTTP POST)
    Vendor-->>Client: 200 OK
    Client->>Observer: on_attempt_end(attempt=2, status=200)
    Client->>Observer: on_call_end(outcome=ok, attempts=2)
    Client-->>Caller: LlmResponse
```

## Attempt events

`on_attempt_end` receives an `AttemptEndEvent` after each HTTP attempt finishes. A streaming attempt ends when response
headers arrive, and each `list_models` page request counts as its own attempt.

| Field | Type | Meaning |
| --- | --- | --- |
| `call_id` | integer | Per-provider call counter starting at `1`; links attempts to `CallEndEvent` |
| `operation` | `Operation` | `dispatch`, `dispatch_stream`, `embed`, `transcribe`, `generate_image`, `generate_speech`, `generate_speech_stream`, `decide`, or `list_models` |
| `provider` | string | Profile `id` |
| `provider_kind` | `ProviderKind` | Wire protocol |
| `model` | string or absent | Requested model ID; omitted for `list_models` |
| `attempt` | integer | Attempt counter within the call, starting at `1` |
| `http_status` | integer or absent | HTTP status code; omitted when no response head arrived |
| `duration_ms` | integer | Milliseconds from sending the request to receiving response headers or failing |
| `safe_headers` | map of strings | Allowlisted response headers (see [Secrets](secrets.md)); empty when no response arrived |
| `retry` | `RetryWait` or absent | Present when the retry policy decided to retry this attempt |
| `queued_ms` | integer or absent | Milliseconds the attempt waited in the [limiter](limiters.md)'s `acquire`; present only when a limiter is set |

`RetryWait` carries `delay_ms` (the wait before the next attempt) and `source` (`RetrySource`): `retry_after` when the
delay came from the response's `retry-after-ms` or `Retry-After` hint, or `backoff` when the policy computed it. Every
retry decision sets it, regardless of error kind, including custom retry policies. See
[Retries and timeouts](retries-and-timeouts.md) for the policies and the limiter.

## Call events

`on_call_end` receives one `CallEndEvent` when a call completes, fails, or closes early. A call ended by native task
cancellation (a dropped future in Rust, a cancelled task in Python, or an interrupted thread in Java) emits an attempt
event without `http_status` for the in-flight request, followed by a call event with outcome `error` and `error_kind`
`cancelled`. Finish reasons stay on `LlmResponse`. Token usage is repeated here so an observer can report cost and cache
hits without inspecting the response.

| Field | Type | Meaning |
| --- | --- | --- |
| `call_id` | integer | Matches `call_id` on every `AttemptEndEvent` for the call |
| `operation` | `Operation` | `dispatch`, `dispatch_stream`, `embed`, `transcribe`, `generate_image`, `generate_speech`, `generate_speech_stream`, `decide`, or `list_models` |
| `provider` | string | Profile `id` |
| `provider_kind` | `ProviderKind` | Wire protocol (`openai`, `openai_compatible`, `gemini`, `anthropic`, `openrouter`, or `system_one`) |
| `model` | string or absent | Requested model ID; omitted for `list_models` |
| `outcome` | `CallOutcome` | `ok`, `error`, or `abandoned` (the caller ended a stream early) |
| `duration_ms` | integer | Milliseconds across the full call, including retry waits and streaming body time |
| `attempts` | integer | HTTP attempts made; `0` when refused before any network call |
| `usage` | `TokenUsage` or absent | The latest counts the provider stated in the call's `2xx` answer, for every outcome (see [Usage of a call that did not finish](#usage-of-a-call-that-did-not-finish)); each count is absent when the provider did not state it, and `usage` is absent when it stated none, and on `list_models`. Has `input_tokens` only on `embed` |
| `audio_seconds` | `float` or absent | Transcribed audio duration in seconds on `ok` `transcribe` calls, when reported by the provider |
| `ttft_ms` | integer or absent | Streaming only; milliseconds to first `text_delta`, `thinking_delta`, `tool_use_start`, `redacted_thinking`, or `provider_tool`, or to the first `audio` chunk of `generate_speech_stream` |
| `error_kind` | string or absent | Closed `LlmProviderError` kind when `outcome` is `error` |
| `timeout_phase` | string or absent | `request_deadline`, `awaiting_response`, or `stream_idle` when `error_kind` is `upstream_timeout` |

The synthetic `model_id` chunk emitted at stream start does not count as output for `ttft_ms`.

Closing an unfinished [stream](streaming.md) reports `abandoned`, and so does dropping it in Rust. In the other
languages a stream that is garbage-collected without a close reports no `CallEndEvent`.

### Usage of a call that did not finish

A provider can bill an answer that fails, is cancelled, or is closed early. `usage` therefore has the counts the
provider stated before the call ended, with the outcomes `error` and `abandoned` too. The error the caller gets does not
carry them. Nothing is estimated:

- A `2xx` body that ends the call with an error, such as one cut off at the token limit in `decide`, gives the counts
  that are in it. A body that is not JSON gives none, and neither does an answer without a `2xx` status.
- A stream that is cancelled or closed early gives the counts stated up to the last chunk the caller read. A stream that
  fails gives all counts stated before the failure and in the event that failed.
- When a call makes several attempts, only the last one can have a `2xx` answer. `usage` is from that attempt, never a
  sum.

The counts of a stream that did not reach its end can be lower than those the provider bills. Anthropic states the input
tokens in its first event and all output tokens only in its last one. A provider that states usage only at the end has
stated none before it, and `usage` is then absent.

## Privacy and fault containment

Observer events carry numbers, enums, identifiers, and allowlisted headers (see [Secrets](secrets.md)). Events never
contain request or response bodies, URLs, credentials, model output, or headers outside that allowlist.

Callbacks run inline on the caller's task or thread and must not block. Share an observer across concurrent calls only
when it is safe for concurrent access.

Callbacks inherit the caller's execution context so events attach to the active trace span or request ID:
`AsyncLocalStorage` in TypeScript, `contextvars` in Python, thread-locals in Java, and thread-locals active while
polling the call's future in Rust. Go passes the call's `context.Context` to both methods.

Any exception, panic, or rejected promise is swallowed so it never changes the call outcome, masks an error, or leaks a
stream. Python catches `Exception` so `asyncio.CancelledError` still propagates, and Java rethrows
`VirtualMachineError`.

## OpenTelemetry

Each language ships an optional OpenTelemetry observer package that emits spans and metrics using the OpenTelemetry
semantic conventions for generative AI. Your application configures the exporter and backend; sharing one observer
across all providers instruments the entire process. See [`otel/`](../../otel/README.md) for the packages, emitted
attributes, setup instructions, and a Grafana dashboard.

## Joining the caller's trace

An observer reports what the client did. To let the server's own spans join your trace, set
`ClientOptions.trace_context`: a callback that returns a `TraceContext` with the
[W3C](https://www.w3.org/TR/trace-context/) `traceparent` and an optional `tracestate`, or nothing. The client sends
them as headers. A gateway of your own can read them, and so does the
[Claude API](https://platform.claude.com/docs/en/manage-claude/opentelemetry/api).

This example gives the active OpenTelemetry span:

```python
from opentelemetry import trace

from descoped_llm_client import ClientOptions, TraceContext


def active_span() -> TraceContext | None:
    span = trace.get_current_span().get_span_context()
    if not span.is_valid:
        return None
    return TraceContext(
        traceparent=f"00-{span.trace_id:032x}-{span.span_id:016x}-{span.trace_flags:02x}",
        tracestate=span.trace_state.to_header() or None,
    )


options = ClientOptions(trace_context=active_span)
```

- The callback runs once for each HTTP attempt, retries and pages of `list_models` included, in the caller's task or
  thread, where the active span is visible. In Go it takes the `context.Context` of the call. It must not block.
- A value that is not valid W3C Trace Context is left out, and a callback that fails changes nothing: the request goes
  out without the headers.
- The option belongs to one provider and is off by default, because the server then sees your trace ids.
- Leave it unset when an HTTP instrumentation of your process already adds the headers.

## Example

This Python script attaches an observer that counts attempts and logs each event as JSON via `to_json()`.

```python
import asyncio
import json
import os

from descoped_llm_client import (
    AttemptEndEvent, CallEndEvent, ClientOptions, LlmRequest, Message, openai,
)


class JsonObserver:
    def __init__(self) -> None:
        self.attempts = 0

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.attempts += 1
        print(json.dumps({"event": "attempt_end", **event.to_json()}))

    def on_call_end(self, event: CallEndEvent) -> None:
        print(json.dumps({"event": "call_end", **event.to_json()}))


async def main() -> None:
    observer = JsonObserver()
    request = LlmRequest(model="gpt-6.2-sol", messages=[Message.user("Ping")], max_tokens=32)

    async with openai(
        os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        options=ClientOptions(observer=observer),
    ) as provider:
        chat = provider.chat()
        assert chat is not None
        response = await chat.dispatch(request)

    print(f"reply={response.text} observed_attempts={observer.attempts}")


asyncio.run(main())
```

In this run against the local loopback test server (`tck/server`), attempt 1 returns `429` with `retry-after: 1`,
`retry-after-ms: 250`, `x-ratelimit-remaining-requests: 0`, and `set-cookie`. Attempt 2 returns `200` with
`x-request-id: req_demo_2` and `set-cookie`. The default policy waits the `250` ms of `retry-after-ms`, which wins over
`Retry-After`. The observer strips `set-cookie` from both events and prints this output (`duration_ms` varies).

```text
{"event": "attempt_end", "call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "attempt": 1, "duration_ms": 12, "safe_headers": {"retry-after": "1", "retry-after-ms": "250", "x-ratelimit-remaining-requests": "0"}, "model": "gpt-6.2-sol", "http_status": 429, "retry": {"delay_ms": 250, "source": "retry_after"}}
{"event": "attempt_end", "call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "attempt": 2, "duration_ms": 4, "safe_headers": {"x-request-id": "req_demo_2"}, "model": "gpt-6.2-sol", "http_status": 200}
{"event": "call_end", "call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "outcome": "ok", "duration_ms": 269, "attempts": 2, "model": "gpt-6.2-sol", "usage": {"input_tokens": 3, "output_tokens": 2}}
reply=Pong observed_attempts=2
```

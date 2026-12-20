---
title: Cancellation
description: Cancel requests, streams and retry waits in each language so every abort surfaces as cancelled.
order: 20
section: Reliability and security
---

# Cancellation

Every network operation (`dispatch`, `dispatch_stream`, `embed`, `transcribe`, `generate_image`, `generate_speech`,
`generate_speech_stream`, and `list_models`) accepts a cooperative cancellation handle. Each implementation uses its
ecosystem's native cancellation primitive and maps cooperative aborts to `LlmProviderError.cancelled`.

## Primitives across languages

See [Names across languages](names.md) for full type and method signatures across all five implementations.

| Language | Primitive | Optional or required | Native runtime notes |
| --- | --- | --- | --- |
| Rust | `&CancellationToken` (`tokio_util::sync::CancellationToken`, re-exported at crate root) | Required on every call | Biased `tokio::select!` ensures cancellation wins same-poll ties and stops draining buffered stream chunks. |
| TypeScript | `AbortSignal` (from `AbortController`) | Optional (`signal?: AbortSignal`) | Aborting destroys the in-flight HTTP request and throws `LlmClientError` with `error.kind === "cancelled"`. |
| Python | Thread-safe `CancellationToken` (backed by `asyncio.Event`) | Optional (`cancel: CancellationToken \| None = None`) | `CancellationToken.cancel()` is safe from any thread and raises `LlmProviderError` (`kind == "cancelled"`). Native `asyncio` cancellation aborts I/O cleanly and re-raises `asyncio.CancelledError`. |
| Java | `CancellationToken` (`create()` / `none()`) | Optional via default overloads (`dispatch(request)`, `dispatchStream(request)`, `listModels()`) passing `none()` | Also honours thread interrupts (`Thread.currentThread().isInterrupted()`) and restores the interrupt flag on `InterruptedException`. Calling `cancel()` on `none()` throws `UnsupportedOperationException`. |
| Go | `context.Context` | Required (`nil` falls back to `context.Background()`) | Any done caller context (`context.Canceled` or `context.DeadlineExceeded`) returns `*LlmProviderError` with `Kind == ErrKindCancelled`. Internal `ClientOptions` and transport timeouts return `ErrKindUpstreamTimeout`. |

## Lifecycle rules

All five implementations enforce the same cancellation checkpoints across unary calls, streaming calls, and model
listings.

- **Checked first on entry.** Each of these calls checks cancellation before the closed-provider check, before preflight
  validation, and before any network call. A pre-cancelled call sends zero HTTP requests, and
  `ReplayProvider` checks cancellation before reading a cassette entry.
- **Wakes immediately during retry waits and admission.** When a call is sleeping for a retry delay or waiting in the
  limiter's `acquire`, cancelling ends the wait immediately without sending the next attempt. See
  [Retries and timeouts](retries-and-timeouts.md).
- **Checked during active reads and streams.** Egress checks cancellation while awaiting response headers, while
  reading unary or error bodies, before each SSE read, and before yielding every `StreamingChunk`. Cancelling a stream
  closes the underlying HTTP response promptly without draining stale buffered chunks. See [Streaming](streaming.md).
- **Wins ties against transport errors and timeouts.** If the caller's handle is already cancelled when a transport
  error, read error, or timeout completes, the call reports `cancelled` instead of `http` or `upstream_timeout`.
- **Uniform error surface.** Cooperative cancellation always surfaces as `LlmProviderError.cancelled` (see
  [Errors](errors.md)). The sole exception is native Python `asyncio.CancelledError`, which is re-raised verbatim so
  `asyncio.timeout`, `asyncio.wait_for`, and `asyncio.TaskGroup` follow Python 3.11+ structured concurrency rules.

## Cancelling a request in Python

The example below creates one pre-cancelled `CancellationToken` and one token cancelled after 80 ms while a request is
in flight. Both calls fail with `LlmProviderError` carrying `kind == "cancelled"`.

```python
import asyncio
import os

from descoped_llm_client import (
    CancellationToken,
    LlmProviderError,
    LlmRequest,
    Message,
    openai,
)


async def main() -> None:
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Cancel me")],
        max_tokens=32,
    )

    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
    ) as provider:
        pre = CancellationToken()
        pre.cancel()
        try:
            await provider.dispatch(request, cancel=pre)
        except LlmProviderError as exc:
            print(f"pre-cancelled: kind={exc.kind} detail={exc.detail}")

        in_flight = CancellationToken()

        async def abort_soon() -> None:
            await asyncio.sleep(0.08)
            in_flight.cancel()

        canceller = asyncio.create_task(abort_soon())
        try:
            await provider.dispatch(request, cancel=in_flight)
        except LlmProviderError as exc:
            print(f"in-flight: kind={exc.kind} detail={exc.detail}")
        finally:
            await canceller


asyncio.run(main())
```

Running this script against the local loopback test server (`tck/server`, scenario
`wire/openai-responses/err-cancel-in-flight`, which delays response headers by 1500 ms) prints the following output.

```text
pre-cancelled: kind=cancelled detail=CancelledErrorDetail(kind='cancelled')
in-flight: kind=cancelled detail=CancelledErrorDetail(kind='cancelled')
```

The first call returns immediately with zero outbound HTTP requests. The second call aborts the open HTTP request at
80 ms instead of waiting for the delayed response.

## Language guides

Language-specific cancellation idioms appear in [Rust](rust.md), [TypeScript](typescript.md), [Python](python.md),
[Java and Kotlin](java.md), and [Go](go.md).

---
title: Streaming
description: >-
  Stream a response chunk by chunk with dispatch_stream and fold it into the same LlmResponse dispatch returns.
order: 11
section: Core
---

# Streaming

`dispatch_stream` sends an `LlmRequest` and yields typed `StreamingChunk` values as the vendor emits SSE events.
`collect_stream` feeds each chunk into `StreamAggregator`, passes accepted chunks to `on_chunk`, and returns the final
`LlmResponse`. The aggregated `LlmResponse` matches what `dispatch` returns for the same turn, including normalized
finish reasons, so response-handling code stays identical across unary and streaming calls.

```python
import asyncio
import os

from descoped_llm_client import (
    LlmRequest,
    Message,
    StreamingChunk,
    TextDeltaChunk,
    collect_stream,
    openai_compatible,
)


async def main() -> None:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Say hello.")],
        max_tokens=64,
    )

    def on_chunk(chunk: StreamingChunk) -> None:
        if isinstance(chunk, TextDeltaChunk):
            print(chunk.text, end="", flush=True)

    async with openai_compatible(
        os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"]
    ) as provider:
        stream = await provider.dispatch_stream(request)
        response = await collect_stream(stream, on_chunk)

    print()
    print(response.text)
    print(response.finish_reason)
    print(response.usage)


asyncio.run(main())
```

Running this script against the local loopback test server (`tck/server`), which streams `Hel`, `lo`, a finish reason,
and token usage, produces this output.

```text
Hello
Hello
FinishReasonEndTurn(kind='end_turn')
TokenUsage(input_tokens=10, output_tokens=2, cached_tokens=0, web_search_requests=None)
```

The first line is printed live by `on_chunk` as text deltas arrive. The next three lines come from the returned
`LlmResponse` (see [Responses](responses.md)).

## How chunks become a response

```mermaid
flowchart LR
    sse["SSE events"] --> adapter["Adapter"]
    adapter -->|"StreamingChunk"| push["StreamAggregator.push"]
    push -->|"chunk accepted"| cb["on_chunk"]
    push -->|"end of stream"| fin["finalize"]
    fin --> resp["LlmResponse"]
```

Each vendor adapter maps wire SSE frames into a closed set of fifteen `StreamingChunk` kinds. See
[Names across languages](names.md) for the exact type and method names in Rust, TypeScript, Java, and Go.

| Chunk kind | Python class | Fields and meaning |
| --- | --- | --- |
| `text_delta` | `TextDeltaChunk` | `text`; answer text fragment |
| `text_stop` | `TextStopChunk` | Closes the open text block; sent only when another one follows directly |
| `citation` | `CitationChunk` | `citation`; a [source](provider-tools.md#sources) of the open text block, or of the last one when none is open |
| `provider_tool` | `ProviderToolChunk` | `provider`, `data`; a whole [`provider_tool` block](provider-tools.md#what-the-provider-did) |
| `thinking_delta` | `ThinkingDeltaChunk` | `text`; reasoning text fragment |
| `thinking_signature` | `ThinkingSignatureChunk` | `signature`; opaque signature fragment for the open thinking block |
| `thinking_encrypted` | `ThinkingEncryptedChunk` | `encrypted`; encrypted reasoning fragment for the open thinking block |
| `redacted_thinking` | `RedactedThinkingChunk` | `data`; opaque reasoning block withheld by the vendor |
| `tool_use_start` | `ToolUseStartChunk` | `id`, `name`, optional `toolset`; opens a tool call |
| `tool_use_delta` | `ToolUseDeltaChunk` | `partial_args`; JSON argument fragment for the open tool call |
| `tool_use_signature` | `ToolUseSignatureChunk` | `signature`; opaque signature fragment for the open tool call |
| `tool_use_stop` | `ToolUseStopChunk` | Closes the open tool call and parses its arguments as a JSON object |
| `message_delta` | `MessageDeltaChunk` | Optional `finish_reason` and `usage` updates |
| `model_id` | `ModelIdChunk` | `model`; seeded before wire bytes and updated if the vendor sends one |
| `upstream_route` | `UpstreamRouteChunk` | `route` (`settled_cost_usd`, `provider_receipt`); set by routing aggregators |

## Aggregation rules

`StreamAggregator` (defined in the [glossary](../glossary.md#aggregator)) enforces identical folding rules in all six
languages.

- **Validate before callback.** `collect_stream` calls `agg.push(chunk)` first and invokes `on_chunk` only when the
  push succeeds.
- **Tool calls complete at stop.** A tool call accumulates `partial_args` until `tool_use_stop`, where empty arguments
  or a JSON `null` become `{}` and any others must parse as a JSON object.
- **Truncated tool calls.** If a tool call is still open at `finalize`, it is dropped when `finish_reason` is
  `max_tokens`, `stop_sequence` or `filtered`, and rejected otherwise.
- **Finish reason parity.** When at least one tool call completes and `finish_reason` is `end_turn`, `finalize`
  normalizes `finish_reason` to `tool_use` to match `dispatch`.
- **Aggregator errors.** All seven `AggregatorError` variants (`overlapping_tool_use_start`, `unstarted_tool_use_delta`,
  `unstarted_tool_use_signature`, `unstarted_tool_use_stop`, `invalid_tool_args`, `missing_finish_reason`, and
  `unterminated_tool_use`) surface from `collect_stream` as `LlmProviderError` with kind `parse`.

## Transport, timers, and closing

Preflight checks the `streaming` capability before any network call and fails with `capability_unsupported` when absent.
`ReplayProvider` always refuses `dispatch_stream` with `capability_unsupported` because cassettes record unary responses
only.

Streaming egress sends `Accept-Encoding: identity` and refuses any `2xx` streaming response carrying a non-`identity`
`Content-Encoding` header as `parse`. `SseParser` caps each line at `MAX_SSE_LINE_BYTES` (32 MiB, excluding the line
ending) and raises `parse` on longer lines, also while a line is still being read. It caps one event's data (its `data:`
lines joined with `\n`) at `MAX_SSE_EVENT_BYTES` (32 MiB, the unary body cap) and raises `parse` at the `data:` line
that passes it, so a server that never sends a blank line cannot grow one event without limit.

`awaiting_response` (default `600 s`) bounds waiting for response headers, and `stream_idle` (default `600 s`) bounds
inter-byte silence. Any non-empty raw wire byte chunk resets `stream_idle`, including SSE comments such as
`: keepalive`. Both timers live on `ClientOptions`; see [Retries and timeouts](retries-and-timeouts.md) and
[Errors](errors.md).

When a vendor ends a stream with an error event, the chunks before it are delivered first, then the error. Cancelling a
stream drops the chunks not yet delivered.

`collect_stream` always closes the stream in a `finally` block, including when `on_chunk` or the aggregator raises. In
Python, `dispatch_stream` returns a `ChunkStream` (annotated as `AsyncIterator[StreamingChunk]` on `LlmProvider`) with
`aclose()` and `async with`. When iterating manually and stopping early, close the stream explicitly so an attached
[observer](observer.md) records the call as `abandoned`.

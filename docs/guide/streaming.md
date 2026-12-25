---
title: Streaming
description: Stream typed SSE chunks with dispatch_stream and fold them into LlmResponse via StreamAggregator.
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
        chat = provider.chat()
        assert chat is not None
        stream = await chat.dispatch_stream(request)
        response = await collect_stream(stream, on_chunk)

    print()
    print(response.text)
    print(response.finish_reason)
    print(response.usage)


asyncio.run(main())
```

Observed output against `tck/server` streaming `Hel`, `lo`, a finish reason, and token usage:

```text
Hello
Hello
FinishReasonEndTurn(kind='end_turn')
TokenUsage(input_tokens=10, output_tokens=2, cached_tokens=None, cache_write_tokens=None, web_search_requests=None, vendor={})
```

`on_chunk` prints the first line as text deltas arrive; the remaining lines print the finalized `LlmResponse` (see
[Responses](responses.md)).

## Stream aggregation

```mermaid
flowchart LR
    sse["SSE events"] --> adapter["Adapter"]
    adapter -->|"StreamingChunk"| push["StreamAggregator.push"]
    push -->|"chunk accepted"| cb["on_chunk"]
    push -->|"end of stream"| fin["finalize"]
    fin --> resp["LlmResponse"]
```

Each vendor adapter maps wire SSE frames into a closed set of `StreamingChunk` kinds. See
[Names across languages](names.md) for the exact type and method names in Rust, TypeScript, Java, and Go.

| Chunk kind | Python class | Fields and meaning |
| --- | --- | --- |
| `text_delta` | `TextDeltaChunk` | `text`, optional [`phase`](responses.md#commentary-and-final-answer); output text fragment |
| `text_signature` | `TextSignatureChunk` | `signature`; opaque signature of the open text block, which it closes (Gemini) |
| `text_stop` | `TextStopChunk` | Closes the open text block; emitted only when another text block follows directly |
| `thinking_stop` | `ThinkingStopChunk` | Closes the open reasoning block; emitted only when another reasoning block follows directly |
| `citation` | `CitationChunk` | `citation`; [citation source](provider-tools.md#citations-and-sources) attached to the open text block, or to the last text block when none is open |
| `provider_tool` | `ProviderToolChunk` | `provider`, `data`; complete [`provider_tool` block](provider-tools.md#provider-tool-blocks-and-replay) |
| `thinking_delta` | `ThinkingDeltaChunk` | `text`; reasoning text fragment |
| `thinking_signature` | `ThinkingSignatureChunk` | `provider`, `signature`; opaque signature fragment for the open thinking block |
| `thinking_encrypted` | `ThinkingEncryptedChunk` | `provider`, `encrypted`; encrypted reasoning fragment for the open thinking block |
| `redacted_thinking` | `RedactedThinkingChunk` | `data`; opaque reasoning block redacted by the vendor |
| `tool_use_start` | `ToolUseStartChunk` | `id`, `name`, optional `toolset`, optional `namespace`; opens a tool call |
| `tool_use_delta` | `ToolUseDeltaChunk` | `partial_args`; JSON argument fragment for the open tool call |
| `tool_use_signature` | `ToolUseSignatureChunk` | `signature`; opaque signature fragment for the open tool call |
| `tool_use_stop` | `ToolUseStopChunk` | Closes the open tool call and parses its arguments as a JSON object |
| `message_delta` | `MessageDeltaChunk` | Optional `finish_reason`, `usage` and `service_tier` updates |
| `model_id` | `ModelIdChunk` | `model`; the requested model as the first chunk, updated when the vendor reports the served model |
| `upstream_route` | `UpstreamRouteChunk` | `route` (`settled_cost_usd`, `provider_receipt`); set by routing aggregators |

## Aggregation rules

`StreamAggregator` (defined in the [glossary](../glossary.md#aggregator)) applies identical aggregation rules in all six
languages.

- **Validation before callback.** `collect_stream` calls `agg.push(chunk)` first and invokes `on_chunk` only when the
  push succeeds.
- **Tool call completion.** A tool call accumulates `partial_args` until `tool_use_stop`, where empty arguments or JSON
  `null` normalize to `{}` and all other inputs must parse as a JSON object.
- **Truncated tool calls.** A tool call still open at `finalize` is dropped when `finish_reason` is `max_tokens`,
  `stop_sequence`, `malformed_output` or `filtered`. With any other finish reason, `finalize` fails with
  `unterminated_tool_use`.
- **Finish reason parity.** When at least one tool call completes and `finish_reason` is `end_turn`, `finalize`
  normalizes `finish_reason` to `tool_use` to match `dispatch`. A `message_delta` chunk carries the finish reason before
  this normalization, and Gemini reports `STOP` even after a tool call. Decide whether to execute tools from the
  `finish_reason` of the response, not of a chunk.
- **Aggregator errors.** The `AggregatorError` variants (`overlapping_tool_use_start`, `unstarted_tool_use_delta`,
  `unstarted_tool_use_signature`, `unstarted_tool_use_stop`, `invalid_tool_args`, `missing_finish_reason`, and
  `unterminated_tool_use`) surface from `collect_stream` as `LlmProviderError` with kind `parse`.

## Transport, timers, and closing

Preflight checks the `streaming` capability before any network call and fails with `capability_unsupported` when it is
absent. `ReplayProvider` always rejects `dispatch_stream` with `capability_unsupported` because cassettes record unary
responses only.

Like every request, a streaming request sends `Accept-Encoding: identity`, and a `2xx` response with another
`Content-Encoding` fails with `parse`. `SseParser` caps each line at `MAX_SSE_LINE_BYTES` (32 MiB, excluding line
endings) and fails with `parse` immediately when exceeded mid-line. It also caps each event's combined `data:` payload
(joined with `\n`) at `MAX_SSE_EVENT_BYTES` (32 MiB, matching the unary body cap), failing with `parse` on the
overflowing `data:` line so missing blank lines cannot cause unbounded growth.

`awaiting_response` (default `600 s`) limits the wait for response headers, and `stream_idle` (default `600 s`) limits
the interval between raw wire bytes. Any non-empty chunk of wire bytes resets `stream_idle`, including SSE keepalive
comments such as `: keepalive`. Both timers are configured on `ClientOptions`; see
[Retries and timeouts](retries-and-timeouts.md) and [Errors](errors.md).

When a vendor terminates a stream with an error event, preceding chunks are delivered before the error surfaces.
Cancelling a stream discards undelivered chunks.

`collect_stream` closes the stream in a `finally` block even when `on_chunk` or the aggregator raises. In Python,
`dispatch_stream` returns a `ChunkStream` (typed as `AsyncIterator[StreamingChunk]` on `Chat`) supporting `aclose()` and
`async with`. When iterating manually and stopping early, close the stream explicitly so any attached
[observer](observer.md) records the outcome as `abandoned`, with the
[token counts reported so far](observer.md#token-usage-of-failed-and-abandoned-calls).

Closing a stream while another task, thread or goroutine is blocked in a read fails that read with `cancelled`. A read
started after the close returns end of stream.

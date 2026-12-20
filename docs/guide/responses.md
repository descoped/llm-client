---
title: Responses
description: Read LlmResponse content blocks, projections, token usage accounting, finish reasons and routing receipts.
order: 5
section: Core
---

# Responses

Every unary `dispatch` call and every finalized [Streaming](streaming.md) call returns the same `LlmResponse` type.
Responses normalize vendor wire payloads into ordered content blocks, a closed finish reason, token counts, a served
model ID, and optional routing metadata.

## Response fields

| Field | Type | Meaning |
| --- | --- | --- |
| `content` | `ContentBlock[]` | Ordered output blocks (`text`, `thinking`, `redacted_thinking`, `tool_use`, `provider_tool`); see [Requests](requests.md) |
| `finish_reason` | `FinishReason` | Closed stop reason explaining why generation ended |
| `usage` | `TokenUsage` | Normalized `input_tokens`, `output_tokens` and `cached_tokens`, and `web_search_requests` when the provider reports it |
| `model_id` | `string` | Wire-reported model identifier, falling back to the requested `model` when absent |
| `upstream_route` | `UpstreamRoute?` | Routing receipt and settled cost when reported by an aggregator (`openrouter`) |

## Projections

Projection helpers extract common views from `content` without losing the underlying blocks. Language-specific property,
method, and free-function names are listed in [Names across languages](names.md#responses-and-projections).

| Projection | Behaviour |
| --- | --- |
| `text` | Concatenates all `text` blocks in wire order (`""` when none exist) |
| `thinking` | Concatenates all `thinking` blocks' text in wire order (`""` when none exist; excludes `redacted_thinking`) |
| `tool_uses` | Returns all `tool_use` blocks in wire order; see [Tool use](tool-use.md) |
| `container_id` | Returns the id of the container the provider ran code in, absent when no block names one; see [Provider tools](provider-tools.md#code-execution) |
| `to_assistant_message()` | Wraps `content` verbatim in an assistant `Message` for multi-turn replay |
| `parse_json()` | Parses `text` strictly as JSON without stripping markdown fences; see [Structured output](structured-output.md) |

Use `to_assistant_message()` when appending an assistant turn to conversation history. Vendors such as Anthropic,
Gemini, and OpenAI Responses require opaque tokens (`thinking.signature`, `thinking.encrypted`, `tool_use.signature`,
and `redacted_thinking.data`) to round-trip unaltered; reconstructing a message from `text` drops them. See
[Reasoning](reasoning.md).

## Finish reasons and safety categories

`finish_reason` uses a closed `FinishReason` union (see [Finish reason](../glossary.md#finish-reason)). A reply
that ended with `end_turn` and holds a `tool_use` block becomes `tool_use`: the streaming aggregator does this for every
kind, and `dispatch` for all but `anthropic`, which reports `tool_use` itself.

| Variant | Meaning |
| --- | --- |
| `end_turn` | Model finished naturally with no tool calls |
| `max_tokens` | Output was cut off at `max_tokens` (`length`, `MAX_TOKENS`, or OpenAI `incomplete` with `max_output_tokens`), at the limit of one request (Gemini `CONTINUATION`) or at the end of the context window (Anthropic `model_context_window_exceeded`) |
| `stop_sequence` | Output matched a stop sequence (Anthropic `stop_sequence`) |
| `tool_use` | Model emitted one or more tool calls |
| `paused` | Provider stopped in the middle of its own tool calls (Anthropic `pause_turn`); see [Provider tools](provider-tools.md#a-paused-answer) |
| `filtered` | Output was blocked or refused; carries `reason: SafetyCategory` |

When an OpenAI Responses reply is `incomplete`, a tool call it cut short is dropped and the text is kept, in `dispatch`
and in streaming alike; `content_filter` gives `filtered` with `safety`. An `openai` stream sends a tool call's chunks
while its arguments arrive and leaves a call cut short open, so the aggregator drops it under `max_tokens` or
`filtered`.

When OpenAI Responses or Chat Completions emits a `refusal` block, the adapter keeps the refusal text in `content` and
sets `finish_reason` to `filtered` with `safety`. When Gemini returns `promptFeedback.blockReason` with no candidates,
`content` is empty and `finish_reason` carries the mapped `SafetyCategory`.

`SafetyCategory` is the closed vocabulary shared by `FinishReason.filtered` and `LlmProviderError.filtered`.

| Category | Wire source |
| --- | --- |
| `safety` | OpenAI `content_filter` or `refusal`, Gemini `SAFETY`, Anthropic `refusal` whose `stop_details.category` is `null` or missing, OpenRouter `403` moderation |
| `recitation` | Gemini `RECITATION` |
| `blocklist` | Gemini `BLOCKLIST` |
| `prohibited_content` | Gemini `PROHIBITED_CONTENT` |
| `sensitive_pii` | Gemini `SPII` |
| `malformed_tool_call` | Gemini `MALFORMED_FUNCTION_CALL` |
| `cyber` | Anthropic `stop_details.category = "cyber"` |
| `bio` | Anthropic `stop_details.category = "bio"` |
| `frontier_llm` | Anthropic `stop_details.category = "frontier_llm"` |
| `general_harms` | Anthropic `stop_details.category = "general_harms"` |
| `other` | Unrecognized vendor stop, filter or refusal category preserved verbatim in `reason` |

## Token usage accounting

`TokenUsage` reports `input_tokens`, `output_tokens`, and `cached_tokens` as non-negative integers, defaulting to `0`
when unreported. A count that is negative, fractional, written with a fraction or an exponent (`12.0`, `1e2`) or above
`2^53 - 1` counts as unreported; a summed count above `2^53 - 1` is `2^53 - 1`. `cached_tokens` is the prompt-cache
subset already counted inside `input_tokens`, never added on top.

| Dialect | `input_tokens` | `output_tokens` | `cached_tokens` |
| --- | --- | --- | --- |
| OpenAI Responses (`openai`) | `usage.input_tokens` | `usage.output_tokens` (already includes `reasoning_tokens`; never added again) | `usage.input_tokens_details.cached_tokens` |
| OpenAI Chat (`openai_compatible`, Azure, `openrouter`) | `usage.prompt_tokens` | `usage.completion_tokens` (already includes reasoning tokens; never added again) | `usage.prompt_tokens_details.cached_tokens` |
| Gemini (`gemini`, Vertex AI) | `promptTokenCount + toolUsePromptTokenCount` | `candidatesTokenCount + thoughtsTokenCount` | `usageMetadata.cachedContentTokenCount` |
| Anthropic (`anthropic`) | `input_tokens + cache_creation_input_tokens + cache_read_input_tokens` | `usage.output_tokens` | `usage.cache_read_input_tokens` |

## Routing metadata

`upstream_route` is populated only by routing aggregators such as OpenRouter and is absent on direct vendor adapters.
Its `settled_cost_usd` field holds `usage.cost` as a decimal string: a string cost as sent, and a number as the shortest
decimal that reads back as the same double, in plain notation (`0.0000002`, never `2e-7`, and no trailing zeros), so
every language gives the same string. A number cost that is not a finite double fails with `parse`. `provider_receipt`
holds the upstream response `id`. The served model ID always lives on `LlmResponse.model_id`.

## Example

This Python script replays a multi-block response through `ReplayProvider` and reads its fields and projections.

```python
import asyncio
from descoped_llm_client import (
    CassetteEntry, FinishReasonToolUse, LlmCassette, LlmRequest, LlmResponse,
    Message, ProviderCapability, ProviderKind, RedactedThinkingBlock,
    ReplayProvider, TextBlock, ThinkingBlock, TokenUsage, ToolUseBlock,
    UpstreamRoute, request_digest,
)

async def main() -> None:
    request = LlmRequest(model="claude-sonnet-4-6", messages=[Message.user("Check weather in Oslo.")], max_tokens=256)
    recorded = LlmResponse(
        content=(
            ThinkingBlock(text="Need current conditions for Oslo.", signature="sig_abc123"),
            RedactedThinkingBlock(data="opaque_redacted_payload"),
            TextBlock(text="Checking the Oslo forecast."),
            ToolUseBlock(id="call_1", name="get_weather", input={"city": "Oslo"}),
        ),
        finish_reason=FinishReasonToolUse(),
        usage=TokenUsage(input_tokens=120, output_tokens=45, cached_tokens=80),
        model_id="claude-sonnet-4-6",
        upstream_route=UpstreamRoute(settled_cost_usd="0.00042", provider_receipt="gen-2026-01"),
    )
    cassette = LlmCassette(
        scenario="weather-check",
        capabilities=frozenset({ProviderCapability.BASIC_COMPLETION, ProviderCapability.TOOL_USE}),
        entries=(CassetteEntry(request_digest=request_digest(request), response=recorded),),
    )
    async with ReplayProvider.from_cassette(ProviderKind.OPENROUTER, cassette) as provider:
        response = await provider.dispatch(request)
    assistant_msg = response.to_assistant_message()
    print(f"model={response.model_id} finish={response.finish_reason.kind}")
    print(f"text={response.text!r}")
    print(f"thinking={response.thinking!r}")
    print(f"tool_uses={[(t.id, t.name, t.input) for t in response.tool_uses]}")
    print(f"usage={response.usage}")
    print(f"route={response.upstream_route}")
    print(f"replay_blocks={[b.kind for b in assistant_msg.content]}")

asyncio.run(main())
```

Observed output from `uv --directory python run python`.

```text
model=claude-sonnet-4-6 finish=tool_use
text='Checking the Oslo forecast.'
thinking='Need current conditions for Oslo.'
tool_uses=[('call_1', 'get_weather', {'city': 'Oslo'})]
usage=TokenUsage(input_tokens=120, output_tokens=45, cached_tokens=80, web_search_requests=None)
route=UpstreamRoute(settled_cost_usd='0.00042', provider_receipt='gen-2026-01')
replay_blocks=['thinking', 'redacted_thinking', 'text', 'tool_use']
```

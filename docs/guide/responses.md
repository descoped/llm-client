---
title: Responses
description: LlmResponse fields, projections, finish reasons, safety categories, token usage, and routing receipts.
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
| `usage` | `TokenUsage?` | Normalized [token counts](#token-usage-accounting), absent when the provider reports none |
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
| `container_id` | ID of the provider code-execution container when present on a block; see [Provider tools](provider-tools.md#code-execution) |
| `to_assistant_message()` | Wraps `content` verbatim in an assistant `Message` for multi-turn replay |
| `parse_json()` | Parses the text of the final answer strictly as JSON without stripping markdown fences; see [Structured output](structured-output.md) |

Use `to_assistant_message()` when appending an assistant turn to conversation history. Vendors such as Anthropic,
Gemini, and OpenAI Responses require opaque tokens (`thinking.signature`, `thinking.encrypted`, `tool_use.signature`,
`text.signature` and `redacted_thinking.data`) to round-trip unaltered; reconstructing a message from `text` drops them.
See [Reasoning](reasoning.md).

### Commentary and final answer

An OpenAI model can write remarks on the way to its answer, for example between two web searches. A `text` block has
the `phase` OpenAI gives it: `commentary` for a remark, `final_answer` for the answer. It is absent when the provider
gives none, and only OpenAI does. A stream has the same `phase` on each `text_delta`, so an application can show
remarks apart from the answer.

`text` has both. `to_assistant_message()` keeps the `phase`, which OpenAI asks to have back: a model that does not get
it can take a remark for its answer and stop early.

## Finish reasons and safety categories

`finish_reason` is a closed `FinishReason` union (see [Finish reason](../glossary.md#finish-reason)). A response ending
in `end_turn` that contains a `tool_use` block normalizes to `tool_use`, in `dispatch` and on a stream.

| Variant | Meaning |
| --- | --- |
| `end_turn` | Model finished naturally with no tool calls |
| `max_tokens` | Generation stopped at `max_tokens` (`length`, `MAX_TOKENS`, or OpenAI `incomplete` with `max_output_tokens`), per-request continuation limit (Gemini `CONTINUATION`), or context window limit (Anthropic `model_context_window_exceeded`) |
| `stop_sequence` | Output matched a stop sequence (Anthropic `stop_sequence`) |
| `tool_use` | Model emitted one or more tool calls |
| `paused` | Provider paused mid-turn during provider-executed tool calls (Anthropic `pause_turn`); see [Paused turns](provider-tools.md#paused-turns) |
| `malformed_output` | Vendor reports that the output broke the requested schema or tool-call format (Anthropic `schema_enforcement_failed`; Gemini `MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, or `MALFORMED_RESPONSE`); see [Malformed output](#malformed-output) |
| `filtered` | Output was blocked or refused; carries `reason: SafetyCategory` |

When an OpenAI Responses reply is `incomplete`, truncated tool calls are dropped while retaining emitted text in both
`dispatch` and streaming; `content_filter` maps to `filtered` (`safety`). Because an `openai` stream emits tool-call
chunks as arguments arrive, a truncated tool call remains open and is dropped by the aggregator under `max_tokens` or
`filtered`.

When OpenAI Responses or Chat Completions emits a `refusal` block, the adapter preserves the refusal text in `content`
and sets `finish_reason` to `filtered` (`safety`); text and tool calls that come with the refusal are kept. When Gemini
returns `promptFeedback.blockReason` with no candidates, `content` is empty and `finish_reason` carries the mapped
`SafetyCategory`.

`SafetyCategory` is the closed vocabulary shared by `FinishReason.filtered` and `LlmProviderError.filtered`.

| Category | Wire source |
| --- | --- |
| `safety` | OpenAI `content_filter` or `refusal`, Gemini `SAFETY`, Anthropic `refusal` whose `stop_details.category` is `null` or missing, OpenRouter `403` moderation, or the error codes `moderation_blocked`, `content_policy_violation`, `image_content_policy_violation`, `contentFilter` and `content_filter` of OpenAI and Azure |
| `recitation` | Gemini `RECITATION` |
| `blocklist` | Gemini `BLOCKLIST` |
| `prohibited_content` | Gemini `PROHIBITED_CONTENT` |
| `sensitive_pii` | Gemini `SPII` |
| `cyber` | Anthropic `stop_details.category = "cyber"` |
| `bio` | Anthropic `stop_details.category = "bio"` |
| `frontier_llm` | Anthropic `stop_details.category = "frontier_llm"` |
| `general_harms` | Anthropic `stop_details.category = "general_harms"` |
| `other` | Unrecognized vendor stop, filter or refusal category preserved verbatim in `reason` |

### Malformed output

A `malformed_output` response keeps its `content` and `usage` for logging and token accounting. Discard the rest: do not
run its tool calls or append it to the conversation, because text and tool inputs can be truncated or break the schema.
A tool call in it never changes the finish reason to `tool_use`. `parse_json()` fails with `parse` and
`extract_coerced_response` with `malformed_output`, even when the content is valid JSON. llm-client does not retry the
request; sending it again can succeed.

## Token usage accounting

`TokenUsage` has `input_tokens`, `output_tokens`, `cached_tokens` and `web_search_requests` as non-negative integers.
Each one is absent when the provider does not report it, so a `0` is a `0` the provider sent. `usage` as a whole is
absent when no count is reported. A sum in the table adds the counts that are reported. A missing `cached_tokens` does
not mean that nothing was cached: some servers report it only when they are configured to.

Values that are negative, non-integer, formatted with fractional or exponent notation (`12.0`, `1e2`), or greater than
`2^53 - 1` are treated as unreported; summed counts saturate at `2^53 - 1`. `cached_tokens` is a subset of
`input_tokens`, never additive.

| Dialect | `input_tokens` | `output_tokens` | `cached_tokens` |
| --- | --- | --- | --- |
| OpenAI Responses (`openai`) | `usage.input_tokens` | `usage.output_tokens` (already includes `reasoning_tokens`; never added again) | `usage.input_tokens_details.cached_tokens` |
| OpenAI Chat (`openai_compatible`, Azure, `openrouter`) | `usage.prompt_tokens` | `usage.completion_tokens` (already includes reasoning tokens; never added again) | `usage.prompt_tokens_details.cached_tokens` |
| Gemini (`gemini`, Vertex AI) | `promptTokenCount + toolUsePromptTokenCount` | `candidatesTokenCount + thoughtsTokenCount` | `usageMetadata.cachedContentTokenCount` |
| Anthropic (`anthropic`) | `input_tokens + cache_creation_input_tokens + cache_read_input_tokens` | `usage.output_tokens` | `usage.cache_read_input_tokens` |

## Routing metadata

`upstream_route` is populated only by routing aggregators such as OpenRouter and is absent on direct vendor adapters.
`settled_cost_usd` stores `usage.cost` as a canonical decimal string: string inputs are preserved verbatim, and numeric
inputs serialize as the shortest plain-notation decimal that round-trips to the same IEEE 754 double (`0.0000002`, never
`2e-7`, no trailing zeros) for cross-language parity. Non-finite numeric costs fail with `parse`. `provider_receipt`
stores the upstream response `id`, while the served model identifier always lives on `LlmResponse.model_id`.

## JSON form

Every request, response, stream chunk, `ModelSpec` and `ModelInfo` has one JSON form, the same in every language. A
value written by one language is read by the others, for example from a queue or a database. An integer is from 0 to
2^53 − 1, and a count of a request to 2147483647; a reader refuses any other with `configuration`. See
[names](names.md#json-form) for the writer and the reader in each language.

```python
import json

from descoped_llm_client import FinishReasonEndTurn, LlmResponse, TextBlock, TokenUsage

response = LlmResponse(
    content=(TextBlock(text="Oslo"),),
    finish_reason=FinishReasonEndTurn(),
    usage=TokenUsage(input_tokens=12, output_tokens=3),
    model_id="gpt-6-luna",
)
text = json.dumps(response.to_dict())
print(text)
print(LlmResponse.from_dict(json.loads(text)) == response)
```

```text
{"content": [{"kind": "text", "text": "Oslo"}], "finish_reason": {"kind": "end_turn"}, "model_id": "gpt-6-luna", "usage": {"input_tokens": 12, "output_tokens": 3}}
True
```

- An absent optional field is left out. A number of an embedding is written with the fewest digits that read back as the
  same 32-bit value, and image and audio bytes are base64 with padding.
- A reader refuses an unknown key, a missing required field and a value of another type with `configuration`, and takes
  `null` in an optional field as absent.
- An [error](errors.md) is written, and not read. A credential is neither, and the `authorization` of an MCP server is
  left out of a request, so set it again on a request that was read.

## Example

This Python script replays a multi-block response through `ReplayProvider` and reads its fields and projections.

```python
import asyncio
from descoped_llm_client import (
    CassetteEntry, FinishReasonToolUse, LlmCassette, LlmRequest, LlmResponse,
    Message, ChatCapability, ProviderKind, RedactedThinkingBlock,
    ReplayProvider, TextBlock, ThinkingBlock, TokenUsage, ToolUseBlock,
    UpstreamRoute, request_digest,
)

async def main() -> None:
    request = LlmRequest(model="claude-sonnet-4-6", messages=[Message.user("Check weather in Oslo.")], max_tokens=256)
    recorded = LlmResponse(
        content=(
            ThinkingBlock(
                text="Need current conditions for Oslo.",
                signature="sig_abc123",
                provider=ProviderKind.ANTHROPIC,
            ),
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
        capabilities=frozenset({ChatCapability.TOOL_USE}),
        entries=(CassetteEntry(request_digest=request_digest(request), response=recorded),),
    )
    async with ReplayProvider.from_cassette(ProviderKind.OPENROUTER, cassette) as provider:
        response = await provider.chat().dispatch(request)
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

---
title: Responses
description: LlmResponse fields, projections, finish reasons, safety categories, token usage, and routing receipts.
order: 5
section: Core
---

# Responses

Unary `dispatch` returns an `LlmResponse`, and aggregating a [stream](streaming.md) produces the same type. It
normalizes vendor wire payloads into ordered content blocks, a closed finish reason, token counts, a served model ID,
and optional routing metadata.

## Response fields

| Field | Type | Meaning |
| --- | --- | --- |
| `content` | `ContentBlock[]` | Ordered output blocks (`text`, `thinking`, `redacted_thinking`, `tool_use`, `provider_tool`); see [Requests](requests.md) |
| `finish_reason` | `FinishReason` | Stop reason, normalized to a closed set |
| `usage` | `TokenUsage?` | Normalized [token counts](#token-usage-accounting), absent when the provider reports none |
| `model_id` | `string` | Wire-reported model identifier, falling back to the requested `model` when absent |
| `service_tier` | `string?` | [Service tier](#service-tier) that served the call, in the provider's own word |
| `upstream_route` | `UpstreamRoute?` | Routing receipt and settled cost when reported by a routing aggregator (`openrouter`) |

## Projections

Projection helpers extract common views from `content` without losing the underlying blocks. Language-specific property,
method, and free-function names are listed in [Names across languages](names.md#responses-and-projections).

| Projection | Behaviour |
| --- | --- |
| `text` | Concatenates all `text` blocks in wire order (`""` when none exist) |
| `thinking` | Concatenates all `thinking` blocks' text in wire order (`""` when none exist; excludes `redacted_thinking`) |
| `tool_uses` | Returns all `tool_use` blocks in wire order; see [Tool use](tool-use.md) |
| `container_id` | ID of the provider's code-execution container when a block reports one; see [Provider tools](provider-tools.md#code-execution) |
| `to_assistant_message()` | Wraps `content` verbatim in an assistant `Message` for multi-turn replay |
| `parse_json()` | Parses the text of the final answer strictly as JSON without stripping markdown fences; see [Structured output](structured-output.md) |

Use `to_assistant_message()` when appending an assistant turn to conversation history. Anthropic, Gemini, and OpenAI
Responses issue opaque tokens (`thinking.signature`, `thinking.encrypted`, `tool_use.signature`, `text.signature` and
`redacted_thinking.data`) that must round-trip unaltered; reconstructing a message from `text` drops them. See
[Reasoning](reasoning.md).

### Commentary and final answer

An OpenAI model can emit commentary before its final answer, for example between two web searches. The `phase` field of
a `text` block carries OpenAI's classification: `commentary` or `final_answer`. It is absent when the provider reports
none, and only OpenAI reports it. In a stream, each `text_delta` carries the same `phase`, so an application can render
commentary separately from the final answer.

`text` includes both phases. `to_assistant_message()` preserves `phase`, which OpenAI requests on replay: without it, a
model can treat commentary as its final answer and stop early.

## Finish reasons and safety categories

`finish_reason` is a closed `FinishReason` union (see [Finish reason](../glossary.md#finish-reason)). In both `dispatch`
and streaming, `end_turn` normalizes to `tool_use` when the response contains a `tool_use` block.

| Variant | Meaning |
| --- | --- |
| `end_turn` | Model finished naturally with no tool calls |
| `max_tokens` | Generation stopped at `max_tokens` (`length`, `MAX_TOKENS`, or OpenAI `incomplete` with `max_output_tokens`), per-request continuation limit (Gemini `CONTINUATION`), or context window limit (Anthropic `model_context_window_exceeded`) |
| `stop_sequence` | Output matched a stop sequence (Anthropic `stop_sequence`) |
| `tool_use` | Model emitted one or more tool calls |
| `paused` | Provider paused mid-turn during provider-executed tool calls (Anthropic `pause_turn`); see [Paused turns](provider-tools.md#paused-turns) |
| `malformed_output` | Vendor reports that the output violates the requested schema or tool-call format (Anthropic `schema_enforcement_failed`; Gemini `MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`, or `MALFORMED_RESPONSE`); see [Malformed output](#malformed-output) |
| `filtered` | Prompt or output was blocked, or the model returned a refusal; carries `reason: SafetyCategory` |

When an OpenAI Responses response has the status `incomplete`, `dispatch` and streaming both drop truncated tool calls
and retain the emitted text; `content_filter` maps to `filtered` (`safety`). An `openai` stream emits tool-call chunks
as arguments arrive, so a truncated tool call remains open. The aggregator drops it when the finish reason is
`max_tokens` or `filtered`.

When OpenAI Responses or Chat Completions emits a `refusal`, the adapter preserves the refusal text in `content` and
sets `finish_reason` to `filtered` (`safety`). Other text and tool calls in the same response are retained. When Gemini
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

A `malformed_output` response retains its `content` and `usage` for logging and token accounting. Do not execute its
tool calls or append it to the conversation: text and tool inputs can be truncated or violate the schema. A tool call in
it never normalizes the finish reason to `tool_use`.

`parse_json()` fails with `parse` and `extract_coerced_response` with `malformed_output`, even when the content is valid
JSON. llm-client does not retry the request; a caller can resend it, and the new attempt can succeed.

## Token usage accounting

`TokenUsage` has `input_tokens`, `output_tokens`, `cached_tokens`, `cache_write_tokens` and `web_search_requests` as
non-negative integers, and the rest of the provider's usage in [`vendor`](#provider-specific-usage-fields). An
unreported count is absent, so `0` is always a reported zero. `usage` itself is absent when the provider reports no
count. Sums in the table add only the reported counts. An absent `cached_tokens` does not imply that nothing was cached:
some servers report it only when configured to.

Values that are negative, non-integer, formatted with fractional or exponent notation (`12.0`, `1e2`), or greater than
`2^53 - 1` are treated as unreported; summed counts saturate at `2^53 - 1`.

On every provider, `input_tokens` includes the tokens read from the prompt cache (`cached_tokens`) and the tokens
written to it (`cache_write_tokens`). The two do not overlap. The input tokens billed at the base rate are therefore
`input_tokens - cached_tokens - cache_write_tokens`.

| Wire API | `input_tokens` | `output_tokens` | `cached_tokens` |
| --- | --- | --- | --- |
| OpenAI Responses (`openai`) | `usage.input_tokens` | `usage.output_tokens` (already includes `reasoning_tokens`; never added again) | `usage.input_tokens_details.cached_tokens` |
| OpenAI Chat (`openai_compatible`, Azure, `openrouter`) | `usage.prompt_tokens` | `usage.completion_tokens` (already includes reasoning tokens; never added again) | `usage.prompt_tokens_details.cached_tokens` |
| Gemini (`gemini`, Vertex AI) | `promptTokenCount + toolUsePromptTokenCount` | `candidatesTokenCount + thoughtsTokenCount` | `usageMetadata.cachedContentTokenCount` |
| Anthropic (`anthropic`) | `input_tokens + cache_creation_input_tokens + cache_read_input_tokens` | `usage.output_tokens` | `usage.cache_read_input_tokens` |

`cache_write_tokens` comes from these fields:

| Wire API | `cache_write_tokens` |
| --- | --- |
| OpenAI Responses (`openai`) | `usage.input_tokens_details.cache_write_tokens` |
| OpenAI Chat (`openai_compatible`, Azure, `openrouter`) | `usage.prompt_tokens_details.cache_write_tokens` |
| Gemini (`gemini`, Vertex AI) | Always absent: Gemini does not report cache writes |
| Anthropic (`anthropic`) | `usage.cache_creation_input_tokens` |

### Provider-specific usage fields

`usage.vendor` is a JSON object with the fields of the provider's usage object that no count and no `service_tier` is
read from. Names and values are the provider's own, a `null` included. It is empty when nothing is left. Which fields
are present depends on the provider and the model:

| Wire API | Examples of `vendor` fields |
| --- | --- |
| OpenAI Responses (`openai`) | `total_tokens`, `output_tokens_details.reasoning_tokens`, `input_tokens_details.cache_write_tokens_details` (cache writes by lifetime) |
| OpenAI Chat (`openai_compatible`, Azure, `openrouter`) | `total_tokens`, `completion_tokens_details`; on `openrouter` also `cost` and `cost_details` |
| Gemini (`gemini`, Vertex AI) | `thoughtsTokenCount`, `toolUsePromptTokenCount`, `promptTokensDetails` |
| Anthropic (`anthropic`) | `inference_geo` (region), `speed`, `cache_creation` (cache writes with a lifetime of 5 minutes and of 1 hour) |

## Service tier

`service_tier` is the tier that the provider reports for the call, such as `default`, `flex`, `priority` or `standard`.
Providers bill tiers at different rates. The value is not normalized, and it is absent when the provider reports none.
It can differ from the tier that the request asks for through [provider options](requests.md#provider-options).

## Routing metadata

`upstream_route` is populated only by routing aggregators such as OpenRouter and is absent on direct vendor adapters.
`settled_cost_usd` stores `usage.cost` as a canonical decimal string: string inputs are preserved verbatim, and numeric
inputs serialize as the shortest plain-notation decimal that round-trips to the same IEEE 754 double (`0.0000002`, never
`2e-7`, no trailing zeros) for cross-language parity. Non-finite numeric costs fail with `parse`. `provider_receipt`
stores the upstream response `id`, while the served model identifier always lives on `LlmResponse.model_id`.

## JSON form

Every request, response, stream chunk, `ModelSpec` and `ModelInfo` has one JSON form, identical in every language. A
value serialized in one language can be deserialized in any other, for example from a queue or a database. Integers
range from 0 to `2^53 - 1`, and request counts such as `max_tokens` from 0 to 2147483647. Deserialization rejects any
other value with `configuration`. See [names](names.md#json-form) for the serialization and deserialization functions in
each language.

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

- Absent optional fields are omitted. Embedding values are serialized with the fewest digits that round-trip to the same
  32-bit float, and image and audio bytes as padded base64.
- Deserialization rejects an unknown key, a missing required field and a value of the wrong type with `configuration`.
  It treats `null` in an optional field as absent.
- An [error](errors.md) is serialized but never deserialized. A credential is neither. The `authorization` of an MCP
  server is omitted from a serialized request, so set it again after deserialization.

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
usage=TokenUsage(input_tokens=120, output_tokens=45, cached_tokens=80, cache_write_tokens=None, web_search_requests=None, vendor={})
route=UpstreamRoute(settled_cost_usd='0.00042', provider_receipt='gen-2026-01')
replay_blocks=['thinking', 'redacted_thinking', 'text', 'tool_use']
```

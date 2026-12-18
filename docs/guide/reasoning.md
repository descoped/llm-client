---
title: Reasoning
description: Set reasoning effort across dialects and preserve thinking blocks, signatures and redacted reasoning verbatim.
order: 7
section: Core
---

# Reasoning

`LlmRequest.reasoning` accepts a closed `ReasoningEffort` enum (`none`, `minimal`, `low`, `medium`, or `high`). Leaving
`reasoning` unset omits all reasoning fields from the wire payload so the vendor applies its own default. For exact type
and accessor names in each language, see [Names across languages](names.md).

## Wire mapping by dialect

Each adapter translates `ReasoningEffort` into the fields its wire protocol expects. See [Providers](providers.md) for
how each provider kind maps to an endpoint.

| Provider kind | `none` | `minimal` | `low` | `medium` | `high` |
| --- | --- | --- | --- | --- | --- |
| `openai` (Responses) | `reasoning: {"effort": "none"}` | `reasoning: {"effort": "minimal"}` | `reasoning: {"effort": "low"}` | `reasoning: {"effort": "medium"}` | `reasoning: {"effort": "high"}` |
| `openai_compatible` (Chat Completions, Azure) | `reasoning_effort: "none"` | `reasoning_effort: "minimal"` | `reasoning_effort: "low"` | `reasoning_effort: "medium"` | `reasoning_effort: "high"` |
| `openrouter` | `reasoning: {"effort": "none"}` | `reasoning: {"effort": "minimal"}` | `reasoning: {"effort": "low"}` | `reasoning: {"effort": "medium"}` | `reasoning: {"effort": "high"}` |
| `gemini` (`generationConfig.thinkingConfig`) | refused before the network (`configuration`) | `includeThoughts: true`, `thinkingLevel: "MINIMAL"` | `includeThoughts: true`, `thinkingLevel: "LOW"` | `includeThoughts: true`, `thinkingLevel: "MEDIUM"` | `includeThoughts: true`, `thinkingLevel: "HIGH"` |
| `anthropic` | `thinking: {"type": "disabled"}` | `thinking: {"type": "adaptive"}`, `output_config.effort: "low"` | `thinking: {"type": "adaptive"}`, `output_config.effort: "low"` | `thinking: {"type": "adaptive"}`, `output_config.effort: "medium"` | `thinking: {"type": "adaptive"}`, `output_config.effort: "high"` |

Gemini has no thinking level that turns thinking off, so `none` fails as `configuration` before any call; leave
`reasoning` unset for the model's default, or use `minimal`. Anthropic has no effort level below `low`, so `minimal`
maps to `low`. When `response_format` is `json_schema`, Anthropic merges `effort` and `format` into one `output_config`
object and never sends `budget_tokens`.

The Chat Completions adapter (`openai_compatible` and `openrouter`) sends the effort parameter on requests, and it does
not read vendor-specific `reasoning` or `reasoning_content` fields from responses. Whether a given model accepts
reasoning parameters is decided by the vendor. An unsupported model returns HTTP `400`, which surfaces as a `status`
error without retries.

Hosted vendor reasoning mappings are verified by the repository's loopback wire scenarios and vendor documentation
rather than live hosted runs.

## Thinking blocks in responses

Responses represent reasoning output with two `ContentBlock` variants alongside `text` and `tool_use` blocks. See
[Responses](responses.md) for the full `LlmResponse` layout.

- `thinking` carries `text` plus optional opaque `signature` and `encrypted` strings. Anthropic populates `signature`,
  Gemini populates `signature` from `thoughtSignature`, and OpenAI Responses populates `encrypted` from
  `encrypted_content`. `text` can be empty when a vendor returns only a signature or encrypted payload.
- `redacted_thinking` carries an opaque `data` string emitted by Anthropic when safety filters redact a thinking block.

`response.thinking` concatenates all `thinking` block `text` fields in wire order and excludes `redacted_thinking`.
`response.text` concatenates only `text` blocks. On Gemini, a `tool_use` block can also carry an opaque `signature`
field (`thoughtSignature`); see [Tool use](tool-use.md).

## Multi-turn replay

Always pass `response.to_assistant_message()` back in `messages` when continuing a conversation. Rebuilding a turn with
`Message.assistant(response.text)` drops `thinking`, `redacted_thinking`, and every
[reasoning signature](../glossary.md#reasoning-signature).

- **Anthropic** replays signed `thinking` and `redacted_thinking` blocks verbatim. It refuses to replay a `thinking`
  block whose `signature` is missing or empty with a `configuration` error before any network call.
- **Gemini** replays `thinking` blocks with their `thoughtSignature` and echoes `tool_use.signature` on `functionCall`
  parts. It omits `redacted_thinking`.
- **OpenAI Responses** replays `thinking` blocks that have non-empty `text` or an `encrypted` payload as
  `type: "reasoning"` input items with `summary` and optional `encrypted_content`. It omits `redacted_thinking`.
- **OpenAI-compatible and OpenRouter** omit `thinking` and `redacted_thinking` blocks on replay because Chat Completions
  has no standard structured thinking replay field.

## Example

The Python example below sends `ReasoningEffort.MEDIUM` to Anthropic, reads `thinking` and `text`, and replays the first
assistant turn verbatim with `to_assistant_message()`.

```python
import asyncio
import os

from descoped_llm_client import LlmRequest, Message, ReasoningEffort, anthropic


async def main() -> None:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    messages = [Message.user("Which prime follows 17?")]

    async with anthropic(api_key, base_url=base_url) as provider:
        turn1 = await provider.dispatch(
            LlmRequest(
                model="claude-opus-4-8",
                messages=messages,
                max_tokens=1024,
                reasoning=ReasoningEffort.MEDIUM,
            )
        )
        print(f"thinking: {turn1.thinking}")
        print(f"answer:   {turn1.text}")

        messages.extend([turn1.to_assistant_message(), Message.user("And the next one?")])
        turn2 = await provider.dispatch(
            LlmRequest(
                model="claude-opus-4-8",
                messages=messages,
                max_tokens=1024,
                reasoning=ReasoningEffort.MEDIUM,
            )
        )
        print(f"follow-up: {turn2.text}")


asyncio.run(main())
```

This output was recorded against the local loopback test server (`tck/server`) with `ANTHROPIC_API_KEY=test-key` and
`ANTHROPIC_BASE_URL` set to the session URL.

```text
thinking: Check 18 (even), then 19 (prime).
answer:   19
follow-up: 23
```

## Next

- [Responses](responses.md) covers `ContentBlock`, `FinishReason`, and `TokenUsage`.
- [Tool use](tool-use.md) covers multi-turn tool loops and `tool_use.signature` preservation.
- [Providers](providers.md) lists all five provider kinds and their endpoints.
- [Glossary](../glossary.md#reasoning-signature) defines reasoning signatures and related terms.

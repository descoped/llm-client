---
title: Reasoning
description: Set reasoning effort across dialects and preserve thinking blocks, signatures and redacted reasoning verbatim.
order: 9
section: Core
---

# Reasoning

`LlmRequest.reasoning` accepts a closed `ReasoningEffort` enum: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and
`max`. Leaving `reasoning` unset omits all reasoning fields from the wire payload so the vendor applies its own default.
For exact type and accessor names in each language, see [Names across languages](names.md).

## Wire mapping by dialect

Each adapter translates `ReasoningEffort` into the fields its wire protocol expects. See [Providers](providers.md) for
how each provider kind maps to an endpoint.

| Provider kind | Field | `none` | `minimal` to `max` |
| --- | --- | --- | --- |
| `openai` (Responses) | `reasoning.effort` | `"none"` | the level as it is |
| `openai_compatible` (Chat Completions, Azure) | `reasoning_effort` | `"none"` | the level as it is |
| `openrouter` | `reasoning.effort` | `"none"` | the level as it is |
| `gemini` | `generationConfig.thinkingConfig` | refused before the network (`configuration`) | `includeThoughts: true` and `thinkingLevel` in capitals (`"MINIMAL"` to `"MAX"`) |
| `anthropic` | `thinking` and `output_config.effort` | `thinking: {"type": "disabled"}` | `thinking: {"type": "adaptive"}` and the level as `effort`; `minimal` is sent as `"low"` |

Gemini has no thinking level that turns thinking off, so `none` fails as `configuration` before any call; leave
`reasoning` unset for the model's default, or use `minimal`. Anthropic has no effort level below `low`, so `minimal`
maps to `low`. When `response_format` is `json_schema`, Anthropic merges `effort` and `format` into one `output_config`
object and never sends `budget_tokens`.

Which levels a model accepts is decided by the vendor: many models have no `xhigh` or `max`, and some cannot turn
reasoning off. A level the model does not accept returns HTTP `400`, which surfaces as a `status` error without retries.

## Thinking blocks in responses

Responses represent reasoning output with `ContentBlock` variants of their own, alongside `text` and `tool_use`
blocks. See [Responses](responses.md) for the full `LlmResponse` layout.

- `thinking` carries `text` plus optional opaque `signature` and `encrypted` strings. Anthropic populates `signature`,
  Gemini populates `signature` from `thoughtSignature`, OpenAI Responses populates `encrypted` from `encrypted_content`,
  and OpenRouter populates `encrypted` from `reasoning_details`. OpenAI-compatible servers return `text` only, from
  `reasoning_content` or `reasoning`. `text` can be empty when a block holds only a signature or encrypted payload.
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
- **OpenRouter** replays the `encrypted` payload as `reasoning_details`, unmodified and in order, or plain thinking text
  as `reasoning` when there is no payload. The payload comes last in the response, often as a `thinking` block
  with empty `text`.
- **OpenAI-compatible** servers get plain thinking text back only when the profile sets `reasoning_field`, because they
  differ in the message field they take and some refuse one they do not know. DeepSeek, Moonshot and Z.ai take
  `reasoning_content`, and DeepSeek requires it in a conversation with tools. Cerebras takes `reasoning`. The direct
  factory has no parameter for it: build the profile and pass it to `create_provider`.

OpenRouter and OpenAI-compatible requests omit `redacted_thinking` and any `thinking` block that carries another
vendor's `signature` or `encrypted` payload.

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
- [Providers](providers.md) lists the provider kinds and their endpoints.
- [Glossary](../glossary.md#reasoning-signature) defines reasoning signatures and related terms.

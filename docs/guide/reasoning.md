---
title: Reasoning
description: >-
  Set reasoning effort on every provider kind and preserve thinking blocks, signatures and redacted reasoning verbatim.
order: 9
section: Core
---

# Reasoning

`LlmRequest.reasoning` accepts a closed `ReasoningEffort` enum: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and
`max`. Leaving `reasoning` unset omits all reasoning fields from the wire payload so the vendor applies its own default.
For exact type and accessor names in each language, see [Names across languages](names.md).

## Wire mapping by provider kind

Each adapter translates `ReasoningEffort` into the fields its wire protocol expects. See [Providers](providers.md) for
how each provider kind maps to an endpoint.

| Provider kind | Field | `none` | `minimal` to `max` |
| --- | --- | --- | --- |
| `openai` (Responses) | `reasoning.effort` | `"none"` | verbatim effort string |
| `openai_compatible` (Chat Completions, Azure) | `reasoning_effort` | `"none"` | verbatim effort string |
| `openrouter` | `reasoning.effort` | `"none"` | verbatim effort string |
| `gemini` | `generationConfig.thinkingConfig` | rejected during preflight (`configuration`) | `includeThoughts: true` and uppercase `thinkingLevel` (`"MINIMAL"` to `"MAX"`) |
| `anthropic` | `thinking` and `output_config.effort` | `thinking: {"type": "disabled"}` | `thinking: {"type": "adaptive"}` and `output_config.effort`; `minimal` maps to `"low"` |

Gemini has no thinking level that disables reasoning, so `none` fails preflight with `configuration`; leave `reasoning`
unset for the model default or use `minimal`. Anthropic has no effort level below `low`, so `minimal` maps to `low`.
When `response_format` is `json_schema`, Anthropic merges `effort` and `format` into a single `output_config` object and
never sends `budget_tokens`.

Supported effort levels vary by model: many models reject `xhigh` or `max`, and some cannot disable reasoning.
Unsupported levels return HTTP `400`, surfacing as a non-retried `status` error.

OpenRouter also accepts a reasoning token limit instead of an effort level. Set it with
[`provider_options`](requests.md#provider-options), as `{"reasoning": {"max_tokens": 2000}}`, and leave `reasoning`
unset: OpenRouter returns HTTP `400` for a request that sets both.

## Reasoning tokens and `max_tokens`

`max_tokens` limits reasoning and visible output together: vendors count reasoning tokens as output tokens, even when
the response omits the reasoning. A limit sized only for the visible output can be exhausted during reasoning. The
response then has the finish reason `max_tokens` and little or no text, and the tokens are billed.

- For reasoning models, set `max_tokens` well above the expected length of the visible output. OpenAI recommends at
  least 25,000 tokens while you determine what a task needs. The limit is an upper bound; only generated tokens are
  billed.
- Check `finish_reason` before reading the text. JSON truncated at the limit does not parse.
- A model can reason when `reasoning` is unset, because the vendor default applies. To reduce reasoning tokens, lower
  the effort, or use `none` where the model supports it.
- `usage.output_tokens` includes reasoning tokens, so it reports the total counted toward `max_tokens`.

## Thinking blocks in responses

Reasoning output is represented by dedicated `ContentBlock` variants alongside `text` and `tool_use` blocks. See
[Responses](responses.md) for the full `LlmResponse` layout.

- `thinking` carries `text`, optional opaque `signature` and `encrypted` strings, and `provider`. `provider` is the
  provider kind that issued the `signature` or `encrypted` payload, and is set whenever either is present. Anthropic
  populates `signature`, Gemini populates `signature` from `thoughtSignature`, OpenAI Responses populates `encrypted`
  from `encrypted_content`, and OpenRouter populates `encrypted` from `reasoning_details`. OpenAI-compatible servers
  return `text` only, from `reasoning_content` or `reasoning`. On `openai`, `text` is OpenAI's reasoning summary, or the
  full reasoning text from a server that returns it. `text` can be empty when a block holds only a signature or
  encrypted payload.
- `redacted_thinking` carries an opaque `data` string emitted by Anthropic when safety filters redact a thinking block.

Later Claude models return `thinking` blocks with empty `text` unless the request enables summarized thinking. Enable it
with [`provider_options`](requests.md#provider-options): `{"thinking": {"display": "summarized"}}` when `reasoning` is
set, or `{"thinking": {"type": "adaptive", "display": "summarized"}}` when it is unset. A Claude model without adaptive
thinking returns HTTP `400` for the second form. When Claude responds without thinking, the response has no `thinking`
block.

`response.thinking` concatenates all `thinking` block `text` fields in wire order and excludes `redacted_thinking`.
`response.text` concatenates only `text` blocks. On Gemini, a `tool_use` block and a `text` block can also carry an
opaque `signature` (`thoughtSignature`). A `text` block that carries only a `signature` has empty `text`.

## Multi-turn replay

Always append `response.to_assistant_message()` to `messages` when continuing a conversation. Rebuilding a turn with
`Message.assistant(response.text)` drops `thinking`, `redacted_thinking`, and every
[reasoning signature](../glossary.md#reasoning-signature).

- **Anthropic** replays signed `thinking` and `redacted_thinking` blocks verbatim. It omits a `thinking` block without a
  `signature`, which the Messages API rejects.
- **Gemini** replays `thinking` blocks with their `thoughtSignature` and echoes the `signature` of `tool_use` and `text`
  blocks on their parts. It omits `redacted_thinking`.
- **OpenAI Responses** replays `thinking` blocks that have non-empty `text` or an `encrypted` payload as
  `type: "reasoning"` input items with `summary` and optional `encrypted_content`. It omits `redacted_thinking`.
- **OpenRouter** replays the `encrypted` payload verbatim as `reasoning_details` in order, or plain thinking text as
  `reasoning` when no encrypted payload is present. The encrypted payload arrives last in the response, often in a
  `thinking` block with empty `text`.
- **OpenAI-compatible** servers receive plain thinking text on replay only when the profile sets `reasoning_field`,
  because vendors use incompatible field names and some reject unknown fields. DeepSeek, Moonshot, and Z.ai expect
  `reasoning_content` (required by DeepSeek in multi-turn tool loops); Cerebras expects `reasoning`; Mistral expects
  `content`, which serializes the reasoning as a `thinking` part of the message's `content` list. Direct factories omit
  this parameter; construct a `ProviderProfile` and pass it to `create_provider`.
- **Thinking parts in `content`:** OpenAI-compatible servers and OpenRouter can return reasoning as a `thinking` part of
  a `content` list, as [Mistral](https://docs.mistral.ai/capabilities/reasoning) does. The adapter maps it to a
  `thinking` block. An assistant message with a `thinking` block whose `signature` was issued by that provider kind, or
  with one of its `provider_tool` blocks, is replayed as a list of parts in block order, including unsigned reasoning.
  In every other message to an OpenAI-compatible server, `reasoning_field` determines whether unsigned reasoning is
  sent.

OpenRouter and OpenAI-compatible requests omit `redacted_thinking`.

A `thinking` block with a `signature` or an `encrypted` payload and no `provider` fails preflight with `configuration`,
because its issuer is unknown. This affects only blocks constructed manually or deserialized from JSON without the
field.

## Continue with another provider

A conversation can switch providers at any turn: send the same `messages` to the other provider's chat. Each adapter
serializes the blocks its vendor can process and omits the rest:

| Block in the conversation history | Sent to a provider of another kind |
|---|---|
| `text` | The text, without Gemini's `signature` |
| `thinking` with a `signature` or `encrypted` payload | Omitted |
| `thinking` with only `text` | The text as reasoning; omitted on `anthropic`, and on `openai_compatible` without a `reasoning_field` |
| `redacted_thinking` and `provider_tool` | Omitted |
| `tool_use` and `tool_result` | The tool call and its result |

Two vendors restrict tool calls that another provider issued, and the adapters apply their rules:

- **Gemini** requires a signature on the first tool call of each response. When the call has none, the adapter sends the
  placeholder signature that Google documents for calls from another model.
- **Anthropic** accepts only ASCII letters, digits, `_` and `-` in a tool call id. The adapter replaces every other
  character with `_`, in the call and in its result. The ids in `messages` are unchanged.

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
        chat = provider.chat()
        assert chat is not None
        turn1 = await chat.dispatch(
            LlmRequest(
                model="claude-opus-4-8",
                messages=messages,
                max_tokens=16000,
                reasoning=ReasoningEffort.MEDIUM,
            )
        )
        print(f"thinking: {turn1.thinking}")
        print(f"answer:   {turn1.text}")

        messages.extend([turn1.to_assistant_message(), Message.user("And the next one?")])
        turn2 = await chat.dispatch(
            LlmRequest(
                model="claude-opus-4-8",
                messages=messages,
                max_tokens=16000,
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

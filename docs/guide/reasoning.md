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

OpenRouter also takes a limit in tokens in place of an effort level. Send it with
[`provider_options`](requests.md#provider-options), as `{"reasoning": {"max_tokens": 2000}}`, and leave `reasoning`
unset: OpenRouter answers `400` to a request that has both.

## Reasoning is paid from `max_tokens`

`max_tokens` limits reasoning and answer together: the vendors count reasoning tokens as output, also when the response
does not show them. A limit sized for the answer alone can be used up while the model still reasons. The response then
ends with the finish reason `max_tokens` and holds little or no text, and the tokens are billed.

- Set `max_tokens` well above the length of the answer when the model reasons. OpenAI advises at least 25,000 tokens
  while you find out what a task needs. The limit is a ceiling, and only generated tokens are billed.
- Check `finish_reason` before you read the answer. JSON cut off at the limit does not parse.
- A model can reason when `reasoning` is unset, because the vendor's default applies. Lower the effort, or use `none`
  where the model takes it, to spend less.
- `usage.output_tokens` includes the reasoning, so it shows what a call used of its limit.

## Thinking blocks in responses

Reasoning output is represented by dedicated `ContentBlock` variants alongside `text` and `tool_use` blocks. See
[Responses](responses.md) for the full `LlmResponse` layout.

- `thinking` carries `text`, optional opaque `signature` and `encrypted` strings, and `provider`, the provider kind
  that can read them, which is there whenever one of them is. Anthropic populates `signature`, Gemini populates
  `signature` from `thoughtSignature`, OpenAI Responses populates `encrypted` from `encrypted_content`, and OpenRouter
  populates `encrypted` from `reasoning_details`. OpenAI-compatible servers return `text` only, from `reasoning_content`
  or `reasoning`. On `openai`, `text` is OpenAI's summary of the reasoning, or the reasoning itself from a server that
  sends it. `text` can be empty when a block holds only a signature or encrypted payload.
- `redacted_thinking` carries an opaque `data` string emitted by Anthropic when safety filters redact a thinking block.

Later Claude models leave the `text` of a `thinking` block empty unless the request asks for it. Ask with
[`provider_options`](requests.md#provider-options): `{"thinking": {"display": "summarized"}}` when `reasoning` is set,
or `{"thinking": {"type": "adaptive", "display": "summarized"}}` when it is unset. A Claude model without
adaptive thinking answers the second form with a `400`. There is no `thinking` block when Claude answers without
thinking.

`response.thinking` concatenates all `thinking` block `text` fields in wire order and excludes `redacted_thinking`.
`response.text` concatenates only `text` blocks. On Gemini, a `tool_use` block and a `text` block can also carry an
opaque `signature` (`thoughtSignature`). A `text` block that has only a `signature` has empty `text`.

## Multi-turn replay

Always pass `response.to_assistant_message()` back in `messages` when continuing a conversation. Rebuilding a turn with
`Message.assistant(response.text)` drops `thinking`, `redacted_thinking`, and every
[reasoning signature](../glossary.md#reasoning-signature).

- **Anthropic** replays signed `thinking` and `redacted_thinking` blocks verbatim. It omits a `thinking` block without a
  `signature`, which the Messages API refuses.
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
  `content`, which sends the thinking as a part of the message's `content`. Direct factories omit this parameter;
  construct a `ProviderProfile` and pass it to `create_provider`.
- **Thinking parts in `content`**, on OpenAI-compatible servers and OpenRouter: a server can send reasoning as a
  `thinking` part of a `content` list, as [Mistral](https://docs.mistral.ai/capabilities/reasoning) does. It becomes a
  `thinking` block. A message with a block whose `signature` came from that provider kind, or with one of its
  `provider_tool` blocks, goes back as a list of parts in the order of its blocks, reasoning without a signature
  included. In every other message, `reasoning_field` decides whether reasoning without a signature is sent.

OpenRouter and OpenAI-compatible requests omit `redacted_thinking`.

A `thinking` block with a `signature` or an `encrypted` payload and no `provider` fails preflight with `configuration`,
because nothing says who can read it. This happens only to a block built by hand or read from JSON without the field.

## Continue with another provider

A conversation can change provider at any turn: send the same `messages` to the other provider's chat. Each adapter
sends what its vendor can read and omits the rest:

| Part of the earlier answer | What the other provider is sent |
|---|---|
| `text` | The text, without Gemini's `signature` |
| `thinking` with a `signature` or `encrypted` payload | Nothing |
| `thinking` with only `text` | The text as reasoning; nothing on `anthropic`, and nothing on `openai_compatible` without a `reasoning_field` |
| `redacted_thinking` and `provider_tool` | Nothing |
| `tool_use` and `tool_result` | The call and its result |

Two vendors have rules for the calls of another provider, and the adapters follow them:

- **Gemini** requires a signature on the first call of each answer. When it has none, the adapter sends the value Google
  documents for calls from another model.
- **Anthropic** takes only ASCII letters, digits, `_` and `-` in the id of a call. The adapter sends every other
  character as `_`, in the call and in its result. The `messages` keep the original id.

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

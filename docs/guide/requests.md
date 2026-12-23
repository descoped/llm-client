---
title: Requests
description: LlmRequest fields, message content blocks, multimodal inputs, provider options, and preflight validation.
order: 4
section: Core
---

# Requests

Every completion call passes an `LlmRequest` to `dispatch` or `dispatch_stream`. Callers always supply `model` and
`max_tokens` so no adapter invents a model identifier or an output budget. See [Names across languages](names.md) for
constructors in each language.

## Request fields

| Field | Required | Default | Purpose |
|---|---|---|---|
| `model` | Yes | None | Target model identifier sent to the adapter |
| `messages` | Yes | None | Ordered conversation turns (`Message` list) |
| `max_tokens` | Yes | None | Output token limit, [reasoning included](reasoning.md#reasoning-is-paid-from-max_tokens); must meet `min_output_tokens()` and, like every count in a request, not exceed 2147483647 |
| `tools` | No | Empty | Available `ToolDefinition` items; see [Tool use](tool-use.md) |
| `tool_choice` | No | Absent | `ToolChoice` (`auto`, `none`, `required`, or `tool`); see [Tool use](tool-use.md) |
| `response_format` | No | `auto` | `ResponseFormat` (`auto` or `json_schema`); see [Structured output](structured-output.md) |
| `sampling` | No | Empty `Sampling` | Optional `temperature`, `top_p`, and `top_k` controls |
| `reasoning` | No | Absent | Optional `ReasoningEffort` level; see [Reasoning](reasoning.md) |
| `prompt_caching` | No | `false` | Enables prompt caching: `anthropic` emits top-level `cache_control`; `openai` and `gemini` cache qualifying prefixes automatically; `openai_compatible` and `openrouter` reject it |
| `provider_tools` | No | Empty | Provider-executed `ProviderTool` items (`web_search`, `web_fetch`, `code_execution`, `file_search`, `mcp`, `tool_search`); see [Provider tools](provider-tools.md) |
| `computer_use` | No | Absent | Provider-native screen-interaction `ComputerUse` tool; see [Computer use](computer-use.md) |
| `provider_options` | No | Empty | Vendor-specific request parameters not modeled as first-class fields; see [Provider options](#provider-options) |

Each provider declares a `min_output_tokens()` floor. It is `16` for `openai` (Responses API) and `1` for
`openai_compatible`, `gemini`, `anthropic`, and `openrouter`.

## Messages and content blocks

Each `Message` pairs one closed `Role` (`system`, `user`, or `assistant`) with an ordered list of closed `ContentBlock`
values.

| Block kind | Fields | Typical use |
|---|---|---|
| `text` | `text`, optional `citations`, optional [`phase`](responses.md#commentary-and-final-answer), optional `signature` | Plain text in `system`, `user`, or `assistant` turns |
| `image` | `source` | Image input in `user` turns or tool results; see [Images and PDFs](#images-and-pdfs) |
| `document` | `source`, optional `filename` | PDF document input in `user` turns or tool results; see [Images and PDFs](#images-and-pdfs) |
| `tool_use` | `id`, `name`, `input`, optional `toolset`, optional `signature` | Model tool call in `assistant` turns; see [Tool use](tool-use.md) |
| `tool_result` | `tool_use_id`, `output`, `is_error`, optional `media`, optional `data` | Tool execution reply in `user` turns; see [Tool use](tool-use.md) |
| `thinking` | `text`, optional `signature`, optional `encrypted`, `provider` when one of them is set | Model reasoning in `assistant` turns; see [Reasoning](reasoning.md) |
| `redacted_thinking` | `data` | Opaque vendor reasoning token in `assistant` turns; see [Reasoning](reasoning.md) |
| `provider_tool` | `provider`, `data` | Provider-executed tool output, or a block of a type llm-client does not know, in `assistant` turns; see [Provider tools](provider-tools.md#provider-tool-blocks-and-replay) |

`Message` provides constructor helpers for common turns: `system`, `user`, `assistant`, `tool_result`, `tool_error`, and
`tool_results`. Preflight refuses an empty `messages` and a block in a message of the wrong role with `configuration`:
`tool_result` belongs in `user` turns, and `tool_use`, `thinking`, `redacted_thinking` and `provider_tool` in
`assistant` turns. `tool_results` groups parallel `tool_result` blocks into one `user` turn and fails with
`configuration` if given an empty list or any other block kind. To replay an assistant turn with all blocks and opaque
signatures intact, use `to_assistant_message` as described in [Responses](responses.md).

### System messages

An opening `system` message stands before the first `user` or `assistant` message and holds from the start. There can be
several, such as fixed rules and then what is known about the user: each is sent on its own, in their order. A later one
stands after it and holds from its place on, such as "from now on, answer in Norwegian". llm-client never moves a later
message: it sends it in its place, or refuses the request with `capability_unsupported` when the chat does not advertise
`later_system_message`.

| Provider kind | Opening `system` message | Later `system` message |
|---|---|---|
| `openai` | The first is sent as `instructions`, the others as `system` messages at the start of `input` | Sent in its place in `input` |
| `anthropic` | One is sent as the text of `system`, several as a list with one text block for each | Sent in its place in `messages` |
| `gemini` | Sent as `systemInstruction`, one part for each | Refused with `capability_unsupported`: `contents` has only the roles `user` and `model` |
| `openai_compatible`, `openrouter` | Sent in their places in `messages` | Sent in its place in `messages` |

- A `system` message holds only `text` blocks. Any other block fails with `configuration` before HTTP send.
- End each opening message with a whole sentence: a model can read the texts as one, with nothing between them. Do not
  let two of them contradict each other, because their order does not decide which one the model follows.
- Anthropic takes a later message only on
  [some models](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages), and only right
  after a `user` turn, such as the one with the tool results, or after a paused answer. The next message, if there is
  one, must be an `assistant` turn. llm-client does not check this: Anthropic's `400` comes back as `status`.
- On `openrouter`, a later message can reach the model as an opening one. llm-client sends it in its place, and
  OpenRouter then writes the request for the provider that runs the model.
- `multiple_opening_system_messages` and `later_system_message` describe the provider's API, not each model. An
  advertised capability therefore does not promise that the model takes the message.
- On a local server the model's chat template decides. Some take only one opening message: they refuse a second one, or
  leave it out without an error. Leave the capability out of `chat_capabilities_override` for such a model, and the
  request is refused with `capability_unsupported` before HTTP send. The override replaces the whole set, so name every
  capability that stays.
- For a request that works with every model, use one opening `system` message and no later one.

Ask the chat before sending a later message:

```python
import asyncio

from descoped_llm_client import ChatCapability, gemini, openai


async def main() -> None:
    for connect in (openai, gemini):
        async with connect("sk-local-example") as provider:
            chat = provider.chat()
            assert chat is not None
            takes_later = ChatCapability.LATER_SYSTEM_MESSAGE in chat.capabilities()
            print(f"{provider.kind().value}: {takes_later}")


asyncio.run(main())
```

Observed output from `uv --directory python run python`:

```text
openai: True
gemini: False
```

## Images and PDFs

Place `image` or `document` blocks in a `user` message alongside prompt text. Each block accepts one of two
`MediaSource` variants:

| `MediaSource` kind | Fields | Use |
|---|---|---|
| `base64` | `media_type`, `data` | Standard padded base64 payload with explicit `media_type` (e.g., `image/png` or `application/pdf`) |
| `url` | `url` | Public URL fetched directly by the vendor; `llm-client` never dereferences the URL |

This Python example sends a local PDF file:

```python
import asyncio
import base64
import os
from pathlib import Path

from descoped_llm_client import (
    Base64Source,
    DocumentBlock,
    LlmRequest,
    Message,
    Role,
    TextBlock,
    anthropic,
)


async def main() -> None:
    data = base64.b64encode(Path("report.pdf").read_bytes()).decode("ascii")
    request = LlmRequest(
        model="claude-haiku-5-5",
        messages=[
            Message(
                role=Role.USER,
                content=[
                    DocumentBlock(
                        source=Base64Source(media_type="application/pdf", data=data),
                        filename="report.pdf",
                    ),
                    TextBlock(text="What does this document say? Answer in one sentence."),
                ],
            )
        ],
        max_tokens=256,
    )
    async with anthropic(os.environ["ANTHROPIC_API_KEY"]) as provider:
        chat = provider.chat()
        assert chat is not None
        reply = await chat.dispatch(request)
        print(reply.text)


asyncio.run(main())
```

All provider kinds accept both block types from both sources, with two preflight exceptions (rejected with
`configuration`):

- `openai_compatible` accepts PDFs only as `base64`, because Chat Completions has no URL document field.
- `gemini` with `gcp_adc` credentials accepts images only as `base64`, because Vertex AI requires an explicit media
  type for URL references.

Tools can also return images or PDFs; see [Multimodal tool results](tool-use.md#multimodal-tool-results).

Preflight also rejects media blocks outside `user` messages and `media_type` values incompatible with the block kind.
Accepted image formats, byte sizes, and page limits are vendor-enforced and surface as standard [errors](errors.md).
Where published, `input_modalities` in [live model discovery](models-and-routing.md#live-model-discovery) indicates
vision support. On `openrouter`, PDFs also work with text-only models because OpenRouter extracts text before inference
and bills for extraction.

`anthropic` passes `filename` to the model as the document title. OpenAI requires a filename for `base64` PDFs, so
`openai` and `openai_compatible` default to `document.pdf` when omitted. `gemini` ignores `filename`.

Tokens consumed by images and PDFs are included in `input_tokens`.

## Sampling parameters

`Sampling` provides optional `temperature`, `top_p`, and `top_k` fields. Preflight rejects `NaN` or infinite values with
`configuration` (Java's `Sampling` validates at construction), and a field the provider's API does not have:

- `anthropic` has none of the three. Claude samples with its own defaults.
- `openai` has no `top_k`.

A server behind `openai_compatible` that has no `top_k`, such as Azure OpenAI, answers with its own error.

## Provider options

Pass vendor-specific or local-server parameters not modeled on `LlmRequest` (such as `min_p`, `grammar`, or
`service_tier`) via `provider_options`, a JSON object keyed by vendor wire names. `EmbeddingRequest`,
`TranscriptionRequest`, `ImageRequest`, `SpeechRequest`, and `DecisionRequest` support `provider_options` with identical
rules.

```python
import asyncio

from descoped_llm_client import LlmProviderError, LlmRequest, Message, openai_compatible


async def ask(options: dict) -> None:
    async with openai_compatible("http://127.0.0.1:8080") as provider:
        request = LlmRequest(
            model="gemma-4-e2b",
            messages=[Message.user("Is Oslo the capital of Norway?")],
            max_tokens=2048,
            provider_options=options,
        )
        chat = provider.chat()
        assert chat is not None
        try:
            print((await chat.dispatch(request)).text)
        except LlmProviderError as err:
            print(err)


thinking_off = {"chat_template_kwargs": {"enable_thinking": False}}
asyncio.run(ask({"grammar": 'root ::= "yes" | "no"', **thinking_off}))
asyncio.run(ask({"max_tokens": 9}))
```

Observed output against `llama-server`:

```text
yes
configuration: request.provider_options holds max_tokens, which the request already sets
```

`provider_options` is strictly additive and cannot overwrite typed request fields:

- Keys absent from the serialized request body are added. When both the request body and `provider_options` contain a
  JSON object at the same key, keys are merged recursively under the same non-overwrite rule (e.g.,
  `{"text": {"verbosity": "low"}}` merges alongside `openai`'s JSON schema inside `text`).
- Colliding keys and the reserved `stream` key fail preflight with `configuration` before any network call.
- Multipart file uploads send each key as a form field, expanding list values into one form part per element (use exact
  vendor field names such as `include[]`).
- For Gemini embeddings, `provider_options` is applied to each input text in the batch.
- Because `provider_options` is opaque to `llm-client`,
  [preflight capability checks](#preflight-checks-and-capabilities) inspect only first-class request fields. Prefer
  first-class fields whenever available.

`llm-client` does not validate `provider_options` schemas. Vendors reject unknown keys (typically as `status`) or
silently ignore them. Because vendor-specific keys reduce request portability, attach `provider_options` at provider
selection time.

## Preflight checks and capabilities

Before any HTTP request is sent, every chat executes local guards in a fixed order. Cancellation runs first,
followed by the closed-provider check in TypeScript, Python, Java, and Go (Rust enforces lifetime via `Drop`).
`preflight_check` then validates request fields, capabilities, `sampling`, `reasoning`, `image` and
`document` blocks, `provider_tools` options, and `computer_use`. Finally, the adapter merges `provider_options` into the
request body and rejects key collisions.

```mermaid
flowchart LR
    C["Cancel token"] --> CL["Provider open"]
    CL --> M["Non-blank model"]
    M --> MT["max_tokens >= min"]
    MT --> TN["Non-empty unique tool names; each provider tool once"]
    TN --> CAP["Every capability the request needs is advertised"]
    CAP --> TK["Finite temperature/top_p; only sampling fields the API has"]
    TK --> RN["No reasoning none on Gemini"]
    RN --> MD["Images and PDFs the provider can be sent"]
    MD --> PT["Provider tool options the provider can be sent"]
    PT --> CU["Computer use and results the provider can be sent"]
    CU --> PO["Provider options add to the body"]
    PO --> HTTP["Attempt loop: admit, encode body, send HTTP"]
```

A cancelled token returns `cancelled`, an unadvertised capability returns `capability_unsupported`, and all other
preflight failures return `configuration`. See [Preflight](../glossary.md#preflight) and [Errors](errors.md).

`ClientOptions.chat_capabilities_override` replaces the `ChatCapability` set a provider's chat advertises, to gate
features (`tool_use`, `structured_outputs`, `streaming`, `prompt_caching`, `multiple_opening_system_messages`,
`later_system_message`) before network calls; an empty set is a chat that advertises nothing. A plain completion needs
no capability. `capabilities()` reflects wire-adapter support across all models; per-model metadata is available via
[live model discovery](models-and-routing.md#live-model-discovery). Every adapter's chat advertises `streaming`,
`tool_use`, `structured_outputs`, and `multiple_opening_system_messages`; `prompt_caching` is advertised by `anthropic`,
`gemini`, and `openai` (Responses); `computer_use` is advertised by `anthropic`, `openai`, and `gemini`;
`later_system_message` is advertised by every adapter but `gemini`; provider tools are advertised per adapter as listed
in [Provider tools](provider-tools.md).

Prompt caching modifies the wire payload only on `anthropic`; overriding `prompt_caching` on other adapters admits the
request without adding wire fields. Provider tools, computer use and a later `system` message lacking wire support on an
adapter remain rejected regardless of capability overrides.

## Example

This Python example validates a request with `preflight_check` and demonstrates two local preflight refusals on
`openai` with zero network calls.

```python
import asyncio

from descoped_llm_client import (
    LlmProviderError,
    LlmRequest,
    Message,
    Sampling,
    openai,
    preflight_check,
)


async def main() -> None:
    valid = LlmRequest(
        model="gpt-6-luna",
        messages=[
            Message.system("Answer in one sentence."),
            Message.user("What does preflight validation check?"),
        ],
        max_tokens=128,
        sampling=Sampling(temperature=0.2, top_p=0.9),
    )
    with_top_k = LlmRequest(
        model="gpt-6-luna",
        messages=valid.messages,
        max_tokens=128,
        sampling=Sampling(temperature=0.2, top_k=40),
    )
    below_min = LlmRequest(model="gpt-6-luna", messages=valid.messages, max_tokens=8)

    async with openai("sk-local-example") as provider:
        chat = provider.chat()
        assert chat is not None
        preflight_check(chat, provider.kind(), provider.auth_mode(), valid, streaming=False)
        print(f"valid passed (min_output_tokens={chat.min_output_tokens()})")

        for label, req in [("top_k", with_top_k), ("max_tokens", below_min)]:
            try:
                await chat.dispatch(req)
            except LlmProviderError as err:
                print(f"{label}: {err}")


asyncio.run(main())
```

Observed output from `uv --directory python run python`:

```text
valid passed (min_output_tokens=16)
top_k: configuration error: sampling.top_k is not supported by OpenAI
max_tokens: configuration error: request.max_tokens (8) is below min_output_tokens (16)
```

## Next

- [Responses](responses.md) covers `LlmResponse`, `FinishReason`, `TokenUsage`, and `to_assistant_message`.
- [Tool use](tool-use.md), [Structured output](structured-output.md), and [Reasoning](reasoning.md) cover optional
  request fields in detail.
- [Errors](errors.md) lists all closed `LlmProviderError` variants and retryability rules.

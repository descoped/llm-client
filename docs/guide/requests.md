---
title: Requests
description: LlmRequest fields, message content blocks, multimodal inputs, provider options, and preflight validation.
order: 4
section: Core
---

# Requests

Every completion call passes an `LlmRequest` to `dispatch` or `dispatch_stream`. Callers always supply `model` and
`max_tokens`; adapters have no default for either. See [Names across languages](names.md) for constructors in each
language.

## Request fields

| Field | Required | Default | Purpose |
|---|---|---|---|
| `model` | Yes | None | Target model identifier sent to the adapter |
| `messages` | Yes | None | Ordered conversation turns (`Message` list) |
| `max_tokens` | Yes | None | Output token limit, [including reasoning tokens](reasoning.md#reasoning-tokens-and-max_tokens); must be at least `min_output_tokens()` and, like every count in a request, at most 2147483647 |
| `tools` | No | Empty | Available `ToolDefinition` items; see [Tool use](tool-use.md) |
| `tool_choice` | No | Absent | `ToolChoice` (`auto`, `none`, `required`, or `tool`); see [Tool use](tool-use.md) |
| `response_format` | No | `auto` | `ResponseFormat` (`auto` or `json_schema`); see [Structured output](structured-output.md) |
| `sampling` | No | Empty `Sampling` | Optional `temperature`, `top_p`, and `top_k` controls |
| `reasoning` | No | Absent | Optional `ReasoningEffort` level; see [Reasoning](reasoning.md) |
| `prompt_caching` | No | `false` | Enables prompt caching: `anthropic` emits top-level `cache_control`; `openai` and `gemini` cache qualifying prefixes automatically; `openai_compatible` and `openrouter` reject it |
| `provider_tools` | No | Empty | Provider-executed `ProviderTool` items (`web_search`, `web_fetch`, `code_execution`, `file_search`, `mcp`, `tool_search`); see [Provider tools](provider-tools.md) |
| `computer_use` | No | Absent | Provider-native screen-interaction `ComputerUse` tool; see [Computer use](computer-use.md) |
| `provider_options` | No | Empty | Vendor-specific request parameters without a first-class field; see [Provider options](#provider-options) |

`Chat.min_output_tokens()` returns the lower bound for `max_tokens`. It is `16` for `openai` (Responses API) and `1` for
`openai_compatible`, `gemini`, `anthropic`, and `openrouter`.

## Messages and content blocks

Each `Message` pairs one closed `Role` (`system`, `user`, or `assistant`) with an ordered list of closed `ContentBlock`
values.

| Block kind | Fields | Typical use |
|---|---|---|
| `text` | `text`, optional `citations`, optional [`phase`](responses.md#commentary-and-final-answer), optional `signature` | Plain text in `system`, `user`, or `assistant` turns |
| `image` | `source` | Image input in `user` turns or tool results; see [Images and PDFs](#images-and-pdfs) |
| `document` | `source`, optional `filename` | PDF document input in `user` turns or tool results; see [Images and PDFs](#images-and-pdfs) |
| `tool_use` | `id`, `name`, `input`, optional `toolset`, optional `signature`, optional `namespace` | Model tool call in `assistant` turns; see [Tool use](tool-use.md) |
| `tool_result` | `tool_use_id`, `output`, `is_error`, optional `media`, optional `data` | Tool execution result in `user` turns; see [Tool use](tool-use.md) |
| `thinking` | `text`, optional `signature`, optional `encrypted`, `provider` (required when either is set) | Model reasoning in `assistant` turns; see [Reasoning](reasoning.md) |
| `redacted_thinking` | `data` | Opaque vendor reasoning token in `assistant` turns; see [Reasoning](reasoning.md) |
| `provider_tool` | `provider`, `data` | Provider-executed tool output, or a content block of an unrecognized type, in `assistant` turns; see [Provider tools](provider-tools.md#provider-tool-blocks-and-replay) |

`Message` provides constructor helpers for common turns: `system`, `user`, `assistant`, `tool_result`, `tool_error`, and
`tool_results`. `tool_results` groups parallel `tool_result` blocks into one `user` turn and fails with `configuration`
if given an empty list or any other block kind. To replay an assistant turn with all blocks and opaque signatures
intact, use `to_assistant_message` as described in [Responses](responses.md).

Preflight fails with `configuration` when `messages` is empty or a block is in a message with the wrong role.
`tool_result` is valid only in `user` turns; `tool_use`, `thinking`, `redacted_thinking` and `provider_tool` are valid
only in `assistant` turns.

### System messages

An opening `system` message precedes the first `user` or `assistant` message and applies to the whole conversation. A
request can have several, such as fixed rules followed by context about the user. Each is serialized separately, in
order.

A later `system` message follows the first `user` or `assistant` message and applies from its position onward, such as
"from now on, answer in Norwegian". llm-client never reorders it: the adapter sends it at its original position in the
conversation. When the chat does not advertise `later_system_message`, preflight rejects the request with
`capability_unsupported`.

| Provider kind | Opening `system` message | Later `system` message |
|---|---|---|
| `openai` | The first as `instructions`, each further one as a `system` message at the start of `input` | At its original position in `input` |
| `anthropic` | One as the `system` string, several as a `system` list with one text block per message | At its original position in `messages` |
| `gemini` | As `systemInstruction`, with one part per message | Rejected with `capability_unsupported`: `contents` supports only the roles `user` and `model` |
| `openai_compatible`, `openrouter` | At their original positions in `messages` | At its original position in `messages` |

- A `system` message accepts only `text` blocks. Any other block fails with `configuration` before the HTTP request is
  sent.
- End each opening message with a complete sentence: a model can receive the texts concatenated without a separator.
  Avoid contradictions between opening messages, because their order does not determine which one the model follows.
- Anthropic supports a later message only on
  [some models](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages), and only
  directly after a `user` turn, such as one with tool results, or after a paused turn (`pause_turn`). The next message,
  if any, must be an `assistant` turn. llm-client does not validate these rules: Anthropic's HTTP `400` surfaces as
  `status`.
- On `openrouter`, a later message can reach the model as an opening one. llm-client sends it at its original position,
  and OpenRouter then converts the request for the provider that runs the model.
- `multiple_opening_system_messages` and `later_system_message` describe the provider's API, not each model. An
  advertised capability does not guarantee that the model supports the message.
- On a local server, the model's chat template determines support. Some templates support a single opening message: they
  reject a second one, or drop it without an error. For such a model, omit `multiple_opening_system_messages` from
  `chat_capabilities_override`, and preflight rejects the request with `capability_unsupported`. The override replaces
  the whole set, so list every capability to retain.
- For compatibility with every model, use one opening `system` message and no later one.

Check the chat's capabilities before sending a later message:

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
vision support. `openrouter` also supports PDFs on text-only models: OpenRouter extracts the text before inference and
bills for the extraction.

`anthropic` passes `filename` to the model as the document title. OpenAI requires a filename for `base64` PDFs, so
`openai` and `openai_compatible` send `document.pdf` when `filename` is omitted. `gemini` ignores `filename`.

Tokens consumed by images and PDFs are included in `input_tokens`.

## Sampling parameters

`Sampling` provides optional `temperature`, `top_p`, and `top_k` fields. Preflight rejects `NaN` and infinite values
with `configuration` (Java's `Sampling` validates at construction). It also rejects a field that the provider's API does
not support:

- `anthropic` supports none of the three. Claude applies its own sampling defaults.
- `openai` does not support `top_k`.

An `openai_compatible` server without `top_k` support, such as Azure OpenAI, returns its own error.

## Provider options

Pass vendor-specific or local-server parameters that `LlmRequest` does not model (such as `min_p`, `grammar`, or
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
configuration error: request.provider_options holds max_tokens, which the request already sets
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

`llm-client` does not validate `provider_options` keys or values. Vendors reject unknown keys (typically as `status`) or
silently ignore them. Vendor-specific keys reduce request portability, so set `provider_options` where the application
selects the provider.

## Preflight checks and capabilities

Before any HTTP request is sent, every chat runs local checks in a fixed order. The cancellation check runs first,
followed by the closed-provider check in TypeScript, Python, Java, and Go (Rust has no explicit close).
`preflight_check` then validates request fields, capabilities, `sampling`, `reasoning`, `image` and `document` blocks,
`provider_tools` options, and `computer_use`. Finally, the adapter merges `provider_options` into the request body and
rejects key collisions.

```mermaid
flowchart LR
    C["Cancellation token"] --> CL["Provider not closed"]
    CL --> M["Non-blank model"]
    M --> MT["max_tokens >= min_output_tokens"]
    MT --> TN["Unique, non-blank tool names; one entry per provider tool kind"]
    TN --> CAP["Required capabilities advertised"]
    CAP --> TK["Finite temperature and top_p; supported sampling fields"]
    TK --> RN["Supported reasoning; provider set on opaque thinking blocks"]
    RN --> MD["Valid block roles; supported images and PDFs"]
    MD --> PT["Supported provider tool options and strict tools"]
    PT --> CU["Supported computer use options and results"]
    CU --> PO["provider_options merged without key collisions"]
    PO --> HTTP["Attempt loop: acquire permit, encode body, send HTTP request"]
```

A cancelled token returns `cancelled`, an unadvertised capability returns `capability_unsupported`, and all other
preflight failures return `configuration`. See [Preflight](../glossary.md#preflight) and [Errors](errors.md).

`ClientOptions.chat_capabilities_override` replaces the `ChatCapability` set a provider's chat advertises, to gate
features (`tool_use`, `structured_outputs`, `streaming`, `prompt_caching`, `multiple_opening_system_messages`,
`later_system_message`) before network calls; an empty set advertises no capability. A plain completion requires none.
`capabilities()` reflects wire-adapter support across all models; per-model metadata is available via [live model
discovery](models-and-routing.md#live-model-discovery). Every adapter's chat advertises `streaming`, `tool_use`,
`structured_outputs`, and `multiple_opening_system_messages`; `prompt_caching` is advertised by `anthropic`, `gemini`,
and `openai` (Responses); `computer_use` is advertised by `anthropic`, `openai`, and `gemini`; `later_system_message` is
advertised by every adapter but `gemini`; provider tools are advertised per adapter as listed in [Provider
tools](provider-tools.md).

Prompt caching modifies the wire payload only on `anthropic`; overriding `prompt_caching` on other adapters admits the
request without adding wire fields. Provider tools, computer use and a later `system` message lacking wire support on an
adapter remain rejected regardless of capability overrides.

## Example

This Python example validates a request with `preflight_check` and triggers two preflight rejections on `openai`,
without a network call.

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

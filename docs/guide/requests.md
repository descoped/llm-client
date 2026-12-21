---
title: Requests
description: Build LlmRequest values, messages, content blocks, sampling parameters and understand preflight checks.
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
| `max_tokens` | Yes | None | Output token limit; must meet `min_output_tokens()` |
| `tools` | No | Empty | Available `ToolDefinition` items; see [Tool use](tool-use.md) |
| `tool_choice` | No | Absent | `ToolChoice` (`auto`, `none`, `required`, or `tool`); see [Tool use](tool-use.md) |
| `response_format` | No | `auto` | `ResponseFormat` (`auto` or `json_schema`); see [Structured output](structured-output.md) |
| `sampling` | No | Empty `Sampling` | Optional `temperature`, `top_p`, and `top_k` controls |
| `reasoning` | No | Absent | Optional `ReasoningEffort` level; see [Reasoning](reasoning.md) |
| `prompt_caching` | No | `false` | Ask the provider to cache the prompt: `anthropic` sends its top-level `cache_control` marker, `openai` and `gemini` cache a long enough prefix on their own, and `openai_compatible` and `openrouter` refuse it |
| `provider_tools` | No | Empty | `ProviderTool` items the provider runs itself (`web_search`, `web_fetch`, `code_execution`, `file_search`, `mcp`, `tool_search`); see [Provider tools](provider-tools.md) |
| `computer_use` | No | Absent | `ComputerUse`: gives the model the provider's own actions on a screen; see [Computer use](computer-use.md) |
| `provider_options` | No | Empty | Settings of the provider that the request has no field for; see [Provider options](#provider-options) |

Each provider declares a `min_output_tokens()` floor. It is `16` for `openai` (Responses API) and `1` for
`openai_compatible`, `gemini`, `anthropic`, and `openrouter`.

## Messages and content blocks

Each `Message` pairs one closed `Role` (`system`, `user`, or `assistant`) with an ordered list of closed `ContentBlock`
values.

| Block kind | Fields | Typical use |
|---|---|---|
| `text` | `text`, optional `citations` | Plain text in `system`, `user`, or `assistant` turns |
| `image` | `source` | An image for the model to read, in `user` turns or a tool result; see [Images and PDFs](#images-and-pdfs) |
| `document` | `source`, optional `filename` | A PDF for the model to read, in `user` turns or a tool result; see [Images and PDFs](#images-and-pdfs) |
| `tool_use` | `id`, `name`, `input`, optional `toolset`, optional `signature` | Model tool call in `assistant` turns; see [Tool use](tool-use.md) |
| `tool_result` | `tool_use_id`, `output`, `is_error`, optional `media`, optional `data` | Tool execution reply in `user` turns; see [Tool use](tool-use.md) |
| `thinking` | `text`, optional `signature`, optional `encrypted` | Model reasoning in `assistant` turns; see [Reasoning](reasoning.md) |
| `redacted_thinking` | `data` | Opaque vendor reasoning token in `assistant` turns; see [Reasoning](reasoning.md) |
| `provider_tool` | `provider`, `data` | What a provider did with its own tool, in `assistant` turns; see [Provider tools](provider-tools.md) |

`Message` provides constructor helpers for common turns: `system`, `user`, `assistant`, `tool_result`, `tool_error`,
and `tool_results`. `tool_results` groups parallel `tool_result` blocks into one `user` turn and fails with
`configuration` if given an empty list or any other block kind. To replay an assistant turn with all blocks and opaque
signatures intact, use `to_assistant_message` as described in [Responses](responses.md).

`openai`, `gemini`, and `anthropic` lift the `system` message into a top-level wire field. They fail with `internal`
before HTTP send if a request has multiple `system` messages or non-`text` blocks inside one. `openai_compatible` and
`openrouter` forward `system` messages inline and refuse non-`text` blocks, so use at most one text-only `system`
message for portability.

## Images and PDFs

An `image` or `document` block sits in a `user` message beside the text that asks about it. Its `source` is one of two
kinds:

| `MediaSource` kind | Fields | Use |
|---|---|---|
| `base64` | `media_type`, `data` | The bytes themselves, in standard base64 with padding. `media_type` is an image type such as `image/png`, or `application/pdf` for a document |
| `url` | `url` | A public address. The provider fetches it; llm-client never does |

This Python example asks about a PDF on disk:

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
        reply = await provider.dispatch(request)
        print(reply.text)


asyncio.run(main())
```

Every provider kind takes both blocks from both sources, with two exceptions that preflight refuses with
`configuration`:

- `openai_compatible` takes a PDF only as `base64`, because Chat Completions has no field for its address.
- `gemini` with `gcp_adc` credentials takes an image only as `base64`, because Google requires the type of a file sent
  by URL there.

A tool can also give an image or a PDF; see [Images and PDFs from a tool](tool-use.md#images-and-pdfs-from-a-tool).

Preflight also refuses a media block outside a `user` message and a `media_type` that does not fit the block. Which
image types, file sizes and page counts are accepted is the provider's decision, and its refusal arrives as an ordinary
[error](errors.md). Where the platform publishes it, `input_modalities` in the
[model list](models-and-routing.md#live-model-discovery) tells which models read images. On `openrouter`, a PDF also
works with a text-only model: OpenRouter extracts the text first, and bills for that.

`anthropic` shows the `filename` to the model as the document's title. OpenAI requires a name for a PDF sent as
`base64`, so `openai` and `openai_compatible` send `document.pdf` when you give none. `gemini` is sent no name.

The tokens of an image or a PDF are part of `input_tokens`.

## Sampling parameters

`Sampling` carries three optional fields: `temperature`, `top_p`, and `top_k`. `temperature` and `top_p` map natively on
every provider kind; preflight refuses a NaN or infinite value with `configuration` (Java's `Sampling` refuses it when
it is built). `top_k` is supported on `gemini` and `anthropic`, and preflight refuses `top_k` with `configuration` on
`openai`, `openai_compatible`, and `openrouter`.

## Provider options

Providers and local servers have settings that llm-client has no field for, such as `min_p`, `grammar` or
`service_tier`. Pass them in `provider_options`, a JSON object with the provider's own names. `EmbeddingRequest`,
`TranscriptionRequest` and `ImageRequest` have the same field with the same rules.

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
        try:
            print((await provider.dispatch(request)).text)
        except LlmProviderError as err:
            print(f"{err.detail.kind}: {err.detail.message}")


thinking_off = {"chat_template_kwargs": {"enable_thinking": False}}
asyncio.run(ask({"grammar": 'root ::= "yes" | "no"', **thinking_off}))
asyncio.run(ask({"max_tokens": 9}))
```

With `llama-server`:

```text
yes
configuration: request.provider_options holds max_tokens, which the request already sets
```

An option adds to the request and never changes it, so a field you set elsewhere always means what it says:

- A key that the request body does not have is added. Where both hold an object, the same rule applies inside it:
  `{"text": {"verbosity": "low"}}` goes beside the JSON schema that `openai` takes in `text`.
- Any other key that the body already has is refused, and so is `stream`. Both are `configuration`, before the network.
- A call that uploads a file sends each key as a part of the form, and a list as one part per element. Use the part's
  full name, such as `include[]`.
- For Gemini embeddings the options go to every text of the call.
- llm-client does not know what an option means, so a [capability](#preflight-checks-and-capabilities) is checked
  only for the request's own fields. Use the field where there is one.

llm-client does not check the settings. A provider refuses one it does not know, mostly as `status`, or ignores it
without a sign. A setting that belongs to one provider makes the request fit only that one, so set it where you choose
the provider.

## Preflight checks and capabilities

Before any HTTP request leaves the client, every provider runs local guards in a fixed order. Cancellation is checked
first, followed by the closed-provider check in TypeScript, Python, Java, and Go (Rust enforces ownership via `Drop`).
`preflight_check` then validates the request fields, capabilities, schema dialect, `sampling`, `reasoning`,
`image` and `document` blocks, the options of `provider_tools`, and `computer_use`. Last, the adapter adds
`provider_options` to the body and refuses a key that is already there.

```mermaid
flowchart LR
    C["Cancel token"] --> CL["Provider open"]
    CL --> M["Non-blank model"]
    M --> MT["max_tokens >= min"]
    MT --> TN["Non-empty unique tool names; each provider tool once"]
    TN --> CAP["Capabilities: tool_use, structured_outputs, streaming, prompt_caching, provider tools, computer_use"]
    CAP --> SD["Schema dialect (json_schema)"]
    SD --> TK["Finite temperature/top_p; no top_k on OpenAI family"]
    TK --> RN["No reasoning none on Gemini"]
    RN --> MD["Images and PDFs the provider can be sent"]
    MD --> PT["Provider tool options the provider can be sent"]
    PT --> CU["Computer use and results the provider can be sent"]
    CU --> PO["Provider options add to the body"]
    PO --> HTTP["Attempt loop: admit, encode body, send HTTP"]
```

A cancelled token returns `cancelled`, a missing advertised capability returns `capability_unsupported`, and every
other preflight failure returns `configuration`. See [Preflight](../glossary.md#preflight) and [Errors](errors.md).

`ClientOptions.capabilities_override` replaces a provider's advertised `ProviderCapability` set so callers can gate
features such as `tool_use`, `structured_outputs`, `streaming`, or `prompt_caching` before any network call.
`capabilities()` is what the adapter can send, the same for every model; what a provider publishes about one model is in
its [model list](models-and-routing.md#live-model-discovery). Every adapter advertises `basic_completion`, `streaming`,
`tool_use`, `structured_outputs`, and `multi_turn_reasoning`; `prompt_caching` is advertised on `anthropic`, `gemini`,
and `openai` (Responses), and the kinds of provider tools where [Provider tools](provider-tools.md) lists them.
`computer_use` is advertised on `anthropic`, `openai` and `gemini`. Prompt caching changes the wire only on `anthropic`:
advertising `prompt_caching` on another kind lets the request through and sends nothing extra. A provider tool or
computer use the kind's wire has no form for stays refused, whatever is advertised.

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
        preflight_check(provider, valid, streaming=False)
        print(f"valid passed (min_output_tokens={provider.min_output_tokens()})")

        for label, req in [("top_k", with_top_k), ("max_tokens", below_min)]:
            try:
                await provider.dispatch(req)
            except LlmProviderError as err:
                print(f"{label}: kind={err.detail.kind} message={err.detail.message}")


asyncio.run(main())
```

Observed output from `uv --directory python run python`:

```text
valid passed (min_output_tokens=16)
top_k: kind=configuration message=sampling.top_k is not supported by OpenAI-family providers
max_tokens: kind=configuration message=request.max_tokens (8) is below min_output_tokens (16) for provider 'openai'
```

## Next

- [Responses](responses.md) covers `LlmResponse`, `FinishReason`, `TokenUsage`, and `to_assistant_message`.
- [Tool use](tool-use.md), [Structured output](structured-output.md), and [Reasoning](reasoning.md) cover optional
  request fields in detail.
- [Errors](errors.md) lists all closed `LlmProviderError` variants and retryability rules.

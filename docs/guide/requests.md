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

Each provider declares a `min_output_tokens()` floor. It is `16` for `openai` (Responses API) and `1` for
`openai_compatible`, `gemini`, `anthropic`, and `openrouter`.

## Messages and content blocks

Each `Message` pairs one closed `Role` (`system`, `user`, or `assistant`) with an ordered list of closed `ContentBlock`
values.

| Block kind | Fields | Typical use |
|---|---|---|
| `text` | `text` | Plain text in `system`, `user`, or `assistant` turns |
| `tool_use` | `id`, `name`, `input`, optional `signature` | Model tool call in `assistant` turns; see [Tool use](tool-use.md) |
| `tool_result` | `tool_use_id`, `output`, `is_error` | Tool execution reply in `user` turns; see [Tool use](tool-use.md) |
| `thinking` | `text`, optional `signature`, optional `encrypted` | Model reasoning in `assistant` turns; see [Reasoning](reasoning.md) |
| `redacted_thinking` | `data` | Opaque vendor reasoning token in `assistant` turns; see [Reasoning](reasoning.md) |

`Message` provides constructor helpers for common turns: `system`, `user`, `assistant`, `tool_result`, `tool_error`,
and `tool_results`. `tool_results` groups parallel `tool_result` blocks into one `user` turn and fails with
`configuration` if given an empty list or any other block kind. To replay an assistant turn with all blocks and opaque
signatures intact, use `to_assistant_message` as described in [Responses](responses.md).

`openai`, `gemini`, and `anthropic` lift the `system` message into a top-level wire field. They fail with `internal`
before HTTP send if a request has multiple `system` messages or non-`text` blocks inside one. `openai_compatible` and
`openrouter` forward `system` messages inline and refuse non-`text` blocks, so use at most one text-only `system`
message for portability.

## Sampling parameters

`Sampling` carries three optional fields: `temperature`, `top_p`, and `top_k`. `temperature` and `top_p` map natively on
every provider kind; preflight refuses a NaN or infinite value with `configuration` (Java's `Sampling` refuses it when
it is built). `top_k` is supported on `gemini` and `anthropic`, and preflight refuses `top_k` with `configuration` on
`openai`, `openai_compatible`, and `openrouter`.

## Preflight checks and capabilities

Before any HTTP request leaves the client, every provider runs local guards in a fixed order. Cancellation is checked
first, followed by the closed-provider check in TypeScript, Python, Java, and Go (Rust enforces ownership via `Drop`).
`preflight_check` then validates the request fields, capabilities, schema dialect, `sampling` and `reasoning`.

```mermaid
flowchart LR
    C["Cancel token"] --> CL["Provider open"]
    CL --> M["Non-blank model"]
    M --> MT["max_tokens >= min"]
    MT --> TN["Non-empty unique tool names"]
    TN --> CAP["Capabilities: tool_use, structured_outputs, streaming, prompt_caching"]
    CAP --> SD["Schema dialect (json_schema)"]
    SD --> TK["Finite temperature/top_p; no top_k on OpenAI family"]
    TK --> RN["No reasoning none on Gemini"]
    RN --> HTTP["Encode body & send HTTP"]
```

A cancelled token returns `cancelled`, a missing advertised capability returns `capability_unsupported`, and every
other preflight failure returns `configuration`. See [Preflight](../glossary.md#preflight) and [Errors](errors.md).

`ClientOptions.capabilities_override` replaces a provider's advertised `ProviderCapability` set so callers can gate
features such as `tool_use`, `structured_outputs`, `streaming`, or `prompt_caching` before any network call.
`capabilities()` is what the adapter can send, the same for every model; what a provider publishes about one model is in
its [model list](models-and-routing.md#live-model-discovery). Every adapter advertises `basic_completion`, `streaming`,
`tool_use`, `structured_outputs`, and `multi_turn_reasoning`; `prompt_caching` is advertised on `anthropic`, `gemini`,
and `openai` (Responses). The flag changes the wire only on `anthropic`: advertising `prompt_caching` on another kind
lets the request through and sends nothing extra.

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

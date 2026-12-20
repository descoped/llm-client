---
title: Tool use
description: Declare tools, control tool selection, execute multi-turn tool loops and replay signatures verbatim.
order: 6
section: Core
---

# Tool use

llm-client models function calling with one typed contract across all five wire adapters. Requests carry declared tool
schemas and an optional selection policy, while responses expose typed tool-use blocks for your application loop. For
request fields and language-specific type names, see [Requests](requests.md) and [Names across languages](names.md).

## Declare tools and tool choice

Each entry in `LlmRequest.tools` is a `ToolDefinition` with `name`, `description`, and a JSON Schema object in
`input_schema`. Set `LlmRequest.tool_choice` to a closed `ToolChoice` variant to control how the model selects tools.

| Variant | Effect |
| --- | --- |
| `auto` | Lets the model reply with text, tool calls, or both. |
| `none` | Forbids tool calls for this turn. |
| `required` | Requires at least one tool call from `tools`. |
| `tool { name }` | Requires a call to the named tool. A model that calls tools in parallel may call others in the same reply. |

Some models refuse `required` and `tool` with a `400`, which surfaces as `status`. For those, keep `auto`, ask for the
tool in the prompt, and check `tool_uses`. When the goal is JSON in a fixed shape, use
[structured output](structured-output.md).

Preflight checks `tools` locally before any HTTP call. Empty or whitespace-only tool names (whitespace is the Unicode
`White_Space` property, so U+00A0 and U+3000 count and U+FEFF does not) and duplicate tool names fail with
`configuration`, and a non-empty `tools` list without the `tool_use` capability fails with `capability_unsupported`.
Preflight does not check whether a `tool_choice` name exists in `tools`, so unknown tool names are validated upstream by
the vendor.

## Run a multi-turn tool loop

llm-client owns the wire boundary and leaves tool execution to your code. Inspect `response.tool_uses` after each turn,
run the requested functions, and send the assistant turn back together with your tool outputs. See
[Responses](responses.md) for response projections and `finish_reason` variants.

```mermaid
sequenceDiagram
    participant Caller
    participant Provider as llm-client / Vendor
    Caller->>Provider: LlmRequest(messages, tools, tool_choice)
    Provider-->>Caller: LlmResponse(tool_use blocks, finish=tool_use)
    Note over Caller: Execute local tools
    Caller->>Provider: messages + response.to_assistant_message() + Message.tool_results([...])
    Provider-->>Caller: LlmResponse(text, finish=end_turn)
```

Use `Message.tool_result(tool_use_id, output)` for a single successful output and
`Message.tool_error(tool_use_id, error)` to report a tool failure (`is_error = true`). Use
`Message.tool_results(blocks)` to send parallel tool outputs in one `user` message. Passing an empty list or any
non-`tool_result` block to `Message.tool_results` fails with `configuration`.

## Images and PDFs from a tool

A tool that takes a screenshot or reads a file can give the model the picture itself. Put the `image` and `document`
blocks in the result's `media`; `output` is the text beside them and can be empty:

```python
screenshot = ImageBlock(source=Base64Source(media_type="image/png", data=png_base64))
result = ToolResultBlock(tool_use_id=call.id, output="", is_error=False, media=(screenshot,))
messages.append(Message.tool_results([result]))
```

Rust has `ContentBlock::tool_result_with_media(id, output, media)`, TypeScript the fourth argument of
`toolResultBlock`, Java `ContentBlock.toolResult(id, output, media)` and Go the field `Media` of `ToolResultBlock`.

| Provider kind | `image` | `document` |
|---|---|---|
| `openai`, `gemini` | yes | yes |
| `anthropic` | yes, when `is_error` is `false` | yes, when `is_error` is `false` |
| `openrouter` | yes | refused |
| `openai_compatible` | refused | refused |

Preflight refuses the rest with `configuration`, because the API would refuse it or, worse, accept the file without
showing it to the model. Send such a file in a `user` message after the results. Google offers files
in a tool result for its Gemini 3 models; what another model does with one is Google's decision.

A result can also carry `data`, a JSON object with a provider's own fields, which [computer use](computer-use.md) needs.
`openai`, `gemini` and `anthropic` take it; `openai_compatible` and `openrouter` refuse it.

## Wire and replay guarantees

- **Verbatim signature replay.** `response.to_assistant_message()` wraps `response.content` unchanged with role
  `assistant`. It preserves `thinking` signatures and encrypted blobs, `redacted_thinking` data, and `tool_use`
  signatures across turns. See [Reasoning](reasoning.md) and [Reasoning signature](../glossary.md#reasoning-signature).
- **Strict tools.** `ToolDefinition.strict` says whether the provider must hold the arguments to the schema. A value you
  set is sent as it is on `openai`, `openai_compatible`, `openrouter` and `anthropic`, and a provider that cannot apply
  it to the schema answers with a `400`. `gemini` has no such field and refuses `true` with `configuration` before the
  network. Left unset, the OpenAI-family adapters set it from `is_strict_conformant(tool.input_schema)`, and `anthropic`
  sends nothing. Some hosts behind OpenRouter refuse a request that mixes strict and other tools; set `strict` to
  `false` on all of them there.
- **Deferred tools.** `ToolDefinition.defer_loading: true` keeps a tool out of the model's context until the provider's
  tool search finds it, which needs a `tool_search` provider tool in the same request; see
  [Provider tools](provider-tools.md#tool-search). A call to such a tool on `openai` has a `namespace`, which
  `to_assistant_message()` keeps for the next turn.
- **Gemini minted IDs and tool-name lookup.** When Gemini omits `functionCall.id`, the adapter mints
  `gemini:<name>:<uuid>` locally so results correlate, then strips minted IDs on replay, also when the tool name
  contains a colon (`ns:get_weather`). It recovers each
  `functionResponse.name` from prior `tool_use` blocks and fails with `internal` if a `tool_use_id` is unknown.
- **Truncated tool calls and finish reasons.** A tool call cut off by `max_tokens`, or by a content filter on
  the OpenAI-family kinds, is dropped, and the response keeps that finish reason. A stream drops an unfinished call
  under `stop_sequence` and `filtered` on every kind. On `anthropic`, `dispatch` cannot tell a cut-off call from one
  completed exactly at `max_tokens`, so it drops both. Calls that were complete before the cut are
  kept, so check `finish_reason` before running the tools: a later call may be missing. Unterminated streaming tool
  calls under any other finish reason fail aggregation with `parse`; see [Streaming](streaming.md). Completed tool calls
  normalize `end_turn` to `tool_use`.

## Complete Python example

The example below runs a two-turn weather lookup against `openai`. Set `OPENAI_BASE_URL` to a loopback session URL to
run against the repository's local test server (`tck/server`).

```python
import asyncio
import os

from descoped_llm_client import (
    LlmRequest,
    Message,
    ToolChoiceAuto,
    ToolDefinition,
    ToolResultBlock,
    openai,
)

WEATHER_TOOL = ToolDefinition(
    name="get_weather",
    description="Return current weather for a city.",
    input_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["city"],
        "properties": {"city": {"type": "string"}},
    },
)


def run_tool(name: str, args: dict[str, object]) -> str:
    if name == "get_weather":
        return f"{args['city']}: 14 C, clear"
    raise ValueError(f"unknown tool: {name}")


async def main() -> None:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL")
    messages: list[Message] = [Message.user("What is the weather in Oslo?")]

    async with openai(api_key, base_url=base_url) as provider:
        while True:
            request = LlmRequest(
                model="gpt-6-luna",
                messages=messages,
                max_tokens=128,
                tools=[WEATHER_TOOL],
                tool_choice=ToolChoiceAuto(),
            )
            response = await provider.dispatch(request)
            if not response.tool_uses:
                print(response.text)
                print(f"finish={response.finish_reason.kind}")
                return

            messages.append(response.to_assistant_message())
            results = []
            for call in response.tool_uses:
                print(f"tool_call={call.name} id={call.id} input={call.input}")
                output = run_tool(call.name, call.input)
                results.append(
                    ToolResultBlock(tool_use_id=call.id, output=output, is_error=False)
                )
            messages.append(Message.tool_results(results))


asyncio.run(main())
```

This output was recorded against `tck/server` with `OPENAI_API_KEY=test-key` and `OPENAI_BASE_URL` set to the session
URL.

```text
tool_call=get_weather id=call_oslo_1 input={'city': 'Oslo'}
Oslo is currently 14 C and clear.
finish=end_turn
```

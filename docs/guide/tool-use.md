---
title: Tool use
description: Declare tools, control tool selection, execute multi-turn tool loops and replay signatures verbatim.
order: 6
section: Core
---

# Tool use

llm-client models function calling with one typed contract across every wire adapter. Requests carry declared tool
schemas and an optional `tool_choice`, and responses expose typed `tool_use` blocks for the application's tool loop. For
request fields and language-specific type names, see [Requests](requests.md) and [Names across languages](names.md).

## Declare tools and tool choice

Each entry in `LlmRequest.tools` is a `ToolDefinition` with `name`, `description`, and a JSON Schema object in
`input_schema`. Set `LlmRequest.tool_choice` to a closed `ToolChoice` variant to control how the model selects tools.

| Variant | Effect |
| --- | --- |
| `auto` | Allows text, tool calls, or both. |
| `none` | Forbids tool calls for this turn. |
| `required` | Requires at least one tool call from `tools`. |
| `tool { name }` | Requires a call to the named tool. A model with parallel tool calls can also call other tools in the same response. |

Some models reject `required` and `tool` with HTTP `400`, which surfaces as `status`. For those models, use `auto`,
instruct the model in the prompt, and inspect `tool_uses`. For schema-constrained JSON output, use
[structured output](structured-output.md).

Preflight checks `tools` locally before any HTTP call. Empty or whitespace-only tool names (whitespace is the Unicode
`White_Space` property, so U+00A0 and U+3000 count and U+FEFF does not) and duplicate tool names fail with
`configuration`, and a non-empty `tools` list without the `tool_use` capability fails with `capability_unsupported`.
Preflight does not check whether a `tool_choice` name exists in `tools`; the vendor validates it.

## Run a multi-turn tool loop

llm-client owns the wire boundary; the application executes the tools. Inspect `response.tool_uses` after each turn, run
the requested functions, and append the assistant turn and the tool results to `messages`. See [Responses](responses.md)
for response projections and `finish_reason` variants.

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

Use `Message.tool_result(tool_use_id, output)` for a single successful result and
`Message.tool_error(tool_use_id, error)` to report a tool failure (`is_error = true`). Use
`Message.tool_results(blocks)` to send parallel tool results in one `user` message. Passing an empty list or any
non-`tool_result` block to `Message.tool_results` fails with `configuration`.

## Multimodal tool results

Tools that capture screenshots or read files can return `image` and `document` blocks directly in
`ToolResultBlock.media`. The `output` text field accompanies those blocks and may be empty:

```python
screenshot = ImageBlock(source=Base64Source(media_type="image/png", data=png_base64))
result = ToolResultBlock(tool_use_id=call.id, output="", is_error=False, media=(screenshot,))
messages.append(Message.tool_results([result]))
```

Use `ContentBlock::tool_result_with_media(id, output, media)` in Rust, the fourth argument of `toolResultBlock` in
TypeScript, `ContentBlock.toolResult(id, output, media)` in Java, and the `Media` field of `ToolResultBlock` in Go.

| Provider kind | `image` | `document` |
|---|---|---|
| `openai`, `gemini` | yes | yes |
| `anthropic` | yes, when `is_error` is `false` | yes, when `is_error` is `false` |
| `openrouter` | yes | rejected |
| `openai_compatible` | rejected | rejected |

Preflight rejects unsupported combinations with `configuration` before any network call, because some upstream APIs
silently ignore tool-result media. For unsupported providers, send the file in a subsequent `user` message. Google
supports tool-result files on Gemini 3 models; behaviour on other Gemini models is vendor-defined.

Tool results can also carry `data`, a provider-specific JSON object required by [computer use](computer-use.md).
`openai`, `gemini`, and `anthropic` accept `data`; `openai_compatible` and `openrouter` reject it with `configuration`.

## Wire and replay guarantees

- **Verbatim signature replay.** `response.to_assistant_message()` wraps `response.content` unchanged with role
  `assistant`. It preserves `thinking` signatures and encrypted payloads, `redacted_thinking` data, and `tool_use` and
  `text` signatures across turns. See [Reasoning](reasoning.md) and
  [Reasoning signature](../glossary.md#reasoning-signature).
- **Strict tools.** `ToolDefinition.strict` controls strict schema adherence for tool arguments. Explicit values pass
  through verbatim on `openai`, `openai_compatible`, `openrouter`, and `anthropic`; an upstream rejection (HTTP `400`)
  surfaces as `status`. `gemini` has no strictness flag and rejects `strict: true` with `configuration` during
  preflight. When omitted, OpenAI-family adapters derive it from `is_strict_conformant(tool.input_schema)`, while
  `anthropic` omits the field. Some upstream hosts behind OpenRouter reject requests mixing strict and non-strict tools;
  set `strict` to `false` across all tools for those hosts.
- **Deferred tools.** `ToolDefinition.defer_loading: true` excludes a tool from the model's context until the provider's
  `tool_search` tool in the same request loads it; see [Provider tools](provider-tools.md#tool-search). On `openai`,
  calls to deferred tools carry a `namespace` field that `to_assistant_message()` preserves for replay.
- **Tool calls without an id.** Every `tool_use` block has an `id` for result correlation, in both `dispatch` and
  streaming. When the server omits it, as llama.cpp does, the adapter generates `chat-call:<uuid>` on Chat Completions
  and `openai-call:<uuid>` on Responses.
- **Gemini ids and tool-name lookup.** When Gemini omits `functionCall.id`, the adapter generates `gemini:<name>:<uuid>`
  for result correlation and strips generated ids on replay, including when the tool name contains a colon
  (`ns:get_weather`). It recovers each `functionResponse.name` from prior `tool_use` blocks and fails with
  `configuration` if a `tool_use_id` is unknown.
- **Truncated tool calls and finish reasons.** A tool call truncated by `max_tokens` (or by a content filter on
  OpenAI-family adapters) is dropped, and the finish reason is preserved. Streaming responses drop incomplete calls
  under `stop_sequence`, `malformed_output`, and `filtered` on every adapter. On `anthropic`, unary `dispatch` cannot
  distinguish a truncated call from one completed at the exact `max_tokens` boundary, so both are dropped.
- **Execution after truncation.** Earlier complete calls remain in `response.tool_uses`. Inspect `finish_reason` before
  executing them because later calls can be missing, and execute none of them under
  [`malformed_output`](responses.md#malformed-output).
- **Unterminated calls and normalization.** An unterminated streaming tool call under any other finish reason fails
  aggregation with `parse` (see [Streaming](streaming.md)). Completed tool calls normalize `end_turn` to `tool_use`.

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
        chat = provider.chat()
        assert chat is not None
        while True:
            request = LlmRequest(
                model="gpt-6-luna",
                messages=messages,
                max_tokens=128,
                tools=[WEATHER_TOOL],
                tool_choice=ToolChoiceAuto(),
            )
            response = await chat.dispatch(request)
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

---
title: Computer use
description: Drive browser, mobile, or desktop sessions by returning screenshots for model-requested UI actions.
order: 8
section: Core
---

# Computer use

Supported providers expose built-in screen interaction actions (click, type, scroll, screenshot) trained into the model.
Setting `LlmRequest.computer_use` causes the model to emit UI actions as `tool_use` blocks without user-declared
`ToolDefinition` entries. Your application executes each action in a browser or host environment and returns a
screenshot in the [multi-turn tool loop](tool-use.md#run-a-multi-turn-tool-loop); llm-client performs no local
automation.

| `ComputerUse` field | Meaning |
|---|---|
| `environment` | Target environment: `browser`, `mobile`, or `desktop` |
| `excluded_actions` | Optional. Provider-specific action names disallowed for this request |

| Provider kind | Environments | `excluded_actions` |
|---|---|---|
| `anthropic` | `browser`, `desktop` | yes |
| `gemini` | `browser`, `mobile`, `desktop` | yes |
| `openai` | `browser`, `mobile`, `desktop` (no wire field for `environment`; same action set) | rejected |

`openrouter` and `openai_compatible` reject computer use with `capability_unsupported` during preflight. Unsupported
environments, `excluded_actions` on `openai`, and combining `computer_use` with `tool_choice: none` on `gemini` (Gemini
ignores `none` for these actions) fail preflight with `configuration`. Models without computer-use support return HTTP
`400` (`status`).

## Example

This Python example returns `screen.png` as the result of every model action. Production code executes the action first
(for example via browser automation) and captures a new screenshot.

```python
import asyncio
import base64
import os
from pathlib import Path

from descoped_llm_client import (
    Base64Source,
    ComputerEnvironment,
    ComputerUse,
    ImageBlock,
    LlmRequest,
    Message,
    ToolResultBlock,
    ToolUseBlock,
    openai,
)


def perform(call: ToolUseBlock) -> ImageBlock:
    """Execute the actions in a browser here, then return a new screenshot."""
    print(f"{call.name}: {call.input}")
    png = base64.b64encode(Path("screen.png").read_bytes()).decode()
    return ImageBlock(source=Base64Source(media_type="image/png", data=png))


async def main() -> None:
    messages = [Message.user("Take a screenshot and name the color of the button.")]
    async with openai(os.environ["OPENAI_API_KEY"]) as provider:
        chat = provider.chat()
        assert chat is not None
        for _ in range(10):
            request = LlmRequest(
                model="gpt-6-luna",
                messages=messages,
                max_tokens=2048,
                computer_use=ComputerUse(environment=ComputerEnvironment.BROWSER),
            )
            reply = await chat.dispatch(request)
            if not reply.tool_uses:
                print(reply.text)
                return
            messages.append(reply.to_assistant_message())
            messages.append(
                Message.tool_results(
                    [
                        ToolResultBlock(
                            tool_use_id=call.id,
                            output="",
                            is_error=False,
                            media=(perform(call),),
                        )
                        for call in reply.tool_uses
                    ]
                )
            )


asyncio.run(main())
```

Observed output with an image of a single green button:

```text
computer: {'actions': [{'type': 'screenshot'}]}
The button is green.
```

Always bound the iteration count (as `range(10)` does above), because the model decides when to terminate.

## Model actions

Each action arrives as a `tool_use` block carrying the provider's verbatim name and arguments. Action schemas and
coordinate spaces are vendor-specific, so executor code targets a specific provider.

| Provider kind | `name` and `input` | `toolset` | Coordinates |
|---|---|---|---|
| `openai` | Always `computer`; `input.actions` is an ordered list to execute sequentially | `computer_call` | Screenshot pixels |
| `anthropic` | Single action per block, such as `left_click` | `browser` or `computer` | Screenshot pixels |
| `gemini` | Single action per block, such as `click` | absent | Normalized `0`–`1000` along width and height |

Use `toolset` to distinguish computer-use calls from user-defined `tools` in the same request; on `gemini`, dispatch by
action name. See the provider action references for
[OpenAI](https://developers.openai.com/api/docs/guides/tools-computer-use),
[Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool), and
[Google](https://ai.google.dev/gemini-api/docs/computer-use). Opt-in Anthropic actions that default to disabled (such as
`javascript_exec`) remain disabled.

OpenAI's `actions` list may be empty; return a current screenshot as with any other call.

## Action results

Return a `tool_result` block with the updated screenshot in `media`. Provider-specific metadata goes in `data` as a JSON
object:

| Provider kind | Accepted payload | Example `data` |
|---|---|---|
| `openai` | Exactly one image, empty `output`, and `is_error = false` | `{"acknowledged_safety_checks": [...]}` |
| `anthropic` | Text, images, and one structured content block in `data` | `{"type": "browser_state", "tabs": [...]}` |
| `gemini` | Text, images, and structured fields in `data` | `{"url": "https://example.com/"}` |

On `openai`, any computer-call result that omits the single screenshot or includes `output` or `is_error = true` fails
preflight with `configuration`. On `anthropic`, `data` cannot be combined with `is_error = true`. `openai_compatible`
and `openrouter` reject `data` with `configuration`.

## Safety checks

Providers may request explicit human confirmation before executing a sensitive action. llm-client never
auto-acknowledges safety checks. Inspect `input`, obtain user confirmation, and echo the acknowledgement in `data`:

| Provider kind | Prompt in `input` | Acknowledgement in `data` |
|---|---|---|
| `openai` | `pending_safety_checks` list | `{"acknowledged_safety_checks": [...]}` echoing the same list |
| `gemini` | `safety_decision` with `decision: "require_confirmation"` | `{"safety_acknowledgement": true}` |

Treat on-screen content as untrusted input susceptible to prompt injection. Execute computer-use actions in an isolated
browser profile or virtual machine without unnecessary credentials or active sessions.

---
title: Computer use
description: Let a model see a screen through your screenshots and ask for clicks and typing that your code carries out.
order: 8
section: Core
---

# Computer use

Some providers train their models on a fixed set of actions on a screen: click, type, scroll, take a screenshot. Set
`LlmRequest.computer_use` and the model asks for them as tool calls, without any `ToolDefinition` from you. Your code
carries out each action in a browser or on a machine and sends a screenshot back, as in the loop of
[Tool use](tool-use.md#run-a-multi-turn-tool-loop). llm-client carries out nothing itself.

| `ComputerUse` field | Meaning |
|---|---|
| `environment` | What the model works on: `browser`, `mobile` or `desktop` |
| `excluded_actions` | Optional. The provider's names of actions the model may not ask for |

| Provider kind | Environments | `excluded_actions` |
|---|---|---|
| `anthropic` | `browser`, `desktop` | yes |
| `gemini` | `browser`, `mobile`, `desktop` | yes |
| `openai` | all three, with the same actions: it has no field for the environment | refused |

`openrouter` and `openai_compatible` refuse computer use with `capability_unsupported`. Anthropic and Gemini also
refuse what the table leaves out, with `configuration` and before the network. On `gemini` so does
`tool_choice: none`, because Gemini asks for actions anyway. Not every model of a provider can use a computer. Such a
model refuses with a `400`, which surfaces as `status`.

## Example

This Python program answers every action with the picture in `screen.png`. Yours carries out the action first, for
instance with a browser automation library, and then takes the screenshot.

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
    """Carry out the call in your browser here, then return a new screenshot."""
    print(f"{call.name}: {call.input}")
    png = base64.b64encode(Path("screen.png").read_bytes()).decode()
    return ImageBlock(source=Base64Source(media_type="image/png", data=png))


async def main() -> None:
    messages = [Message.user("Take a screenshot and name the color of the button.")]
    async with openai(os.environ["OPENAI_API_KEY"]) as provider:
        for _ in range(10):
            request = LlmRequest(
                model="gpt-6-luna",
                messages=messages,
                max_tokens=2048,
                computer_use=ComputerUse(environment=ComputerEnvironment.BROWSER),
            )
            reply = await provider.dispatch(request)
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

With a picture of a page with one green button, a run printed:

```text
computer: {'actions': [{'type': 'screenshot'}]}
The button is green.
```

Keep a limit on the number of rounds, as the `range` does here: the model decides when it is done.

## The actions

An action is a `tool_use` block with the provider's own name and arguments, unchanged. The names, the arguments and the
scale of the coordinates differ between providers, so the code that carries them out is written for one provider.

| Provider kind | `name` and `input` | `toolset` | Coordinates |
|---|---|---|---|
| `openai` | Always `computer`; `input.actions` is a list to carry out in order | `computer_call` | Pixels of the screenshot |
| `anthropic` | One action each, such as `left_click` | `browser` or `computer` | Pixels of the screenshot |
| `gemini` | One action each, such as `click` | absent | `0` to `1000` across the width and the height |

`toolset` tells these calls from calls to your own `tools`, which may be in the same request. On `gemini` the name tells
them apart. The lists of actions are in the documentation of
[OpenAI](https://developers.openai.com/api/docs/guides/tools-computer-use),
[Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool) and
[Google](https://ai.google.dev/gemini-api/docs/computer-use). Anthropic's actions that are off unless a caller turns
them on, such as `javascript_exec`, stay off.

OpenAI's `actions` can be empty. Send a screenshot back as for any other call.

## The answer to an action

Answer with a `tool_result` whose `media` holds the screenshot. A provider's own fields go in `data`, a JSON object:

| Provider kind | What the result takes | Example of `data` |
|---|---|---|
| `openai` | Exactly one image, an empty `output` and no `is_error` | `{"acknowledged_safety_checks": [...]}` |
| `anthropic` | Text, images, or one block given in `data` | `{"type": "browser_state", "tabs": [...]}` |
| `gemini` | Text, images and fields | `{"url": "https://example.com/"}` |

On `openai` anything else in the answer to a computer call is refused with `configuration`, because OpenAI takes nothing
but a screenshot there. On `anthropic`, `data` cannot go with `is_error`. `openai_compatible` and `openrouter` refuse
`data` altogether.

## Safety checks

A provider can ask for a person's consent before an action. llm-client never gives it. Read the request in `input`, ask
the person, and confirm in `data`:

| Provider kind | The request, in `input` | The consent, in `data` |
|---|---|---|
| `openai` | `pending_safety_checks`, a list | `{"acknowledged_safety_checks": [...]}` with the same list |
| `gemini` | `safety_decision` with the `decision` `require_confirmation` | `{"safety_acknowledgement": true}` |

What is on the screen is untrusted: a page can hold text written to steer the model. Run the actions in a separate
browser profile or virtual machine, without logins the task does not need.

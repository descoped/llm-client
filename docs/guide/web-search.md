---
title: Web search and fetch
description: Let the provider search the web and read pages itself, and read the sources it gives for its answer.
order: 7
section: Core
---

# Web search and fetch

Providers offer tools that run on their own servers. Name one in `LlmRequest.provider_tools` and the model uses it while
it writes the answer, inside the same call. Your code runs nothing and sends no result back, unlike the tools in
[Tool use](tool-use.md). Both kinds can be in one request.

| `ProviderTool` kind | What the provider does | Provider kinds |
|---|---|---|
| `web_search` | Searches the web | `anthropic`, `openai`, `gemini`, `openrouter` |
| `web_fetch` | Reads a page whose address is in the conversation | `anthropic`, `gemini`, `openrouter` |

A kind a provider does not have is refused with `capability_unsupported` before the network, and each kind may be given
once. Not every model of a provider can use its tools. Such a model refuses with a `400`, which surfaces as `status`.
The provider bills searches on top of tokens.

## Example

This Python example searches one site and prints the sources:

```python
import asyncio
import os

from descoped_llm_client import (
    LlmRequest,
    Message,
    ProviderToolBlock,
    TextBlock,
    UserLocation,
    WebSearch,
    anthropic,
)


async def main() -> None:
    request = LlmRequest(
        model="claude-haiku-5-5",
        messages=[Message.user("What is the newest stable version of Rust? One sentence.")],
        max_tokens=1024,
        provider_tools=[
            WebSearch(
                max_uses=2,
                allowed_domains=["rust-lang.org"],
                user_location=UserLocation(city="Oslo", country="NO"),
            )
        ],
    )
    async with anthropic(os.environ["ANTHROPIC_API_KEY"]) as provider:
        reply = await provider.dispatch(request)

    print(reply.text)
    for block in reply.content:
        match block:
            case TextBlock(citations=citations):
                for source in citations:
                    print(f"source: {source.url}")
            case ProviderToolBlock(data=data):
                print(f"tool: {data['type']}")
            case _:
                pass
    print(f"finish={reply.finish_reason.kind} searches={reply.usage.web_search_requests}")


asyncio.run(main())
```

One run printed:

```text
The newest stable release appears to be Rust 1.100.1, a point release published November 27, 2026, which fixes a regression where some types were not inferred as having Iterator impls.
tool: server_tool_use
tool: web_search_tool_result
source: https://blog.rust-lang.org/2026/11/27/Rust-1.100.1/
finish=end_turn searches=1
```

## Options

Every option is optional, and one you leave out is not sent.

| Option | Tool | Meaning |
|---|---|---|
| `max_uses` | both | The most times the model may use the tool in this request |
| `allowed_domains` | both | The only domains the tool may read |
| `blocked_domains` | both | Domains the tool may not read |
| `user_location` | `web_search` | Where the search is made from: any of `city`, `region`, `country` (two letters), `timezone` (an IANA name) |
| `max_content_tokens` | `web_fetch` | The most tokens one page may put into the prompt |

Preflight refuses these with `configuration`: both domain lists on one tool, an empty domain list, a `user_location`
without any field, and, on `gemini`, any option at all, because its tools take none. Gemini also searches when
`tool_choice` is `none`, so that combination is refused too; leave the tool out instead.

## Sources

A `text` block has a list of `citations`, empty when the provider gives no source for it.

| `Citation` field | Meaning |
|---|---|
| `url` | The address of the source |
| `title` | Its title, when given |
| `cited_text` | Text of the source, when given |
| `start`, `end` | The part of the block's text the source belongs to, `end` exclusive; both absent when the provider names no part |
| `encrypted` | Anthropic's opaque reference to the source |

`start` and `end` count Unicode code points. Rust, TypeScript, Java and Go index strings by bytes or UTF-16 units, so
convert before slicing there; Python slices by code points.

## What the provider did

A `provider_tool` block holds what the provider reports about its tool: `provider`, the kind it came from, and `data`,
the provider's own JSON object, unchanged. Its shape is the provider's: a search and its results on `anthropic`, a
`web_search_call` item on `openai`, and tool parts and grounding metadata on `gemini`. `openrouter` reports none.

To continue the conversation, append `response.to_assistant_message()`. The blocks and Anthropic's citations go back to
the provider they came from, except Gemini's grounding metadata, which has no place in a request. Another provider gets
the text alone, so a conversation can change provider.

`usage.web_search_requests` is the number of searches when the provider reports one (`anthropic` and `openrouter`),
otherwise absent. The text the provider reads from the web counts as `input_tokens`.

## A paused answer

Anthropic can stop a long turn in the middle of its own tool calls. The `finish_reason` is then `paused`. Append the
answer as it is and send the request again, with the same tools and no new user message; the model goes on from there.

```python
while response.finish_reason.kind == "paused":
    messages.append(response.to_assistant_message())
    response = await provider.dispatch(replace(request, messages=messages))
```

`replace` is `dataclasses.replace`.

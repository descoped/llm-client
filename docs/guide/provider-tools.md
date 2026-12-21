---
title: Provider tools
description: Let the provider search the web, read pages, run code, search your files, call MCP servers and find your tools itself, and read its sources.
order: 7
section: Core
---

# Provider tools

Providers offer tools that run on their own servers. Name one in `LlmRequest.provider_tools` and the model uses it while
it writes the answer, inside the same call. Your code runs nothing and sends no result back, unlike the tools in
[Tool use](tool-use.md). Both sorts can be in one request. Actions on a screen, which your code carries out, are
[computer use](computer-use.md).

| `ProviderTool` kind | What the provider does | Provider kinds |
|---|---|---|
| `web_search` | Searches the web | `anthropic`, `openai`, `gemini`, `openrouter` |
| `web_fetch` | Reads a page whose address is in the conversation | `anthropic`, `gemini`, `openrouter` |
| `code_execution` | Runs code the model writes, in a container | `anthropic`, `openai`, `gemini` |
| `file_search` | Searches files you have given the provider | `openai`, `gemini` |
| `mcp` | Lists the tools of remote MCP servers and calls them | `anthropic`, `openai`, `gemini` |
| `tool_search` | Finds your deferred tools and loads them into the model's context | `anthropic`, `openai` |

A kind a provider does not have is refused with `capability_unsupported` before the network, and each kind may be given
once. Not every model of a provider can use its tools. Such a model refuses with a `400`, which surfaces as `status`.
A provider can bill searches and containers on top of tokens.

## Web search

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

## Code execution

The model writes code, the provider runs it in a container on its own servers, and the model reads the output. The
container keeps its files for a while. To work with them in a later call, send its id along: `container_id` on the
answer (`responseContainerId(resp)` in TypeScript) goes into the `container` option.

```python
import asyncio
import os

from descoped_llm_client import CodeExecution, LlmRequest, Message, openai


async def main() -> None:
    question = Message.user("Add up the first 20 prime numbers with code, and keep the sum in sum.txt.")
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[question],
        max_tokens=2048,
        provider_tools=[CodeExecution()],
    )
    async with openai(os.environ["OPENAI_API_KEY"]) as provider:
        first = await provider.dispatch(request)
        print(first.text)

        request = LlmRequest(
            model="gpt-6-luna",
            messages=[
                question,
                first.to_assistant_message(),
                Message.user("Read sum.txt with code and subtract 39."),
            ],
            max_tokens=2048,
            provider_tools=[CodeExecution(container=first.container_id)],
        )
        second = await provider.dispatch(request)
        print(second.text)


asyncio.run(main())
```

One run printed:

```text
The sum of the first 20 prime numbers is **639**. I saved it in [sum.txt](sandbox:/mnt/data/sum.txt).
639 − 39 = **600**.
```

Gemini names no container, so `container_id` is absent there and `container` is refused. Without `container` a call gets
a new one, without the earlier files.

The code and its output are in the `provider_tool` blocks. A file the model made is there by the provider's id, and on
`gemini` as base64 data. llm-client has no call for a provider's file storage, so download such a file from the
provider's own API.

## File search

Upload the files to the provider's own storage first, a vector store on `openai` or a file search store on `gemini`, and
name the stores. The provider looks up the parts that fit the question and the model answers from them.

```python
from descoped_llm_client import FileSearch

on_openai = FileSearch(
    stores=["vs_123"],
    max_results=3,
    filter={"type": "eq", "key": "topic", "value": "cafe"},
)
on_gemini = FileSearch(
    stores=["fileSearchStores/cafe-123"],
    max_results=3,
    filter='topic = "cafe"',
)
```

`filter` limits the files by the attributes you stored with them, in the provider's own form: a JSON object on `openai`
and a string on `gemini`. The other form is refused before the network.

## MCP servers

The provider connects to each named [MCP](https://modelcontextprotocol.io) server over HTTPS, lists its tools and calls
the ones the model picks. The server must be reachable from the provider's network, so a server on your own machine
needs a public address.

```python
import asyncio
import os

from descoped_llm_client import LlmRequest, Mcp, McpServer, Message, ProviderToolBlock, anthropic


async def main() -> None:
    docs = McpServer(
        name="openai_docs",
        url="https://developers.openai.com/mcp",
        allowed_tools=["search_openai_docs", "fetch_openai_doc"],
    )
    request = LlmRequest(
        model="claude-haiku-5-5",
        messages=[Message.user("Use the docs server: what is the Responses API? One sentence.")],
        max_tokens=2048,
        provider_tools=[Mcp(servers=[docs])],
    )
    async with anthropic(os.environ["ANTHROPIC_API_KEY"]) as provider:
        reply = await provider.dispatch(request)

    for block in reply.content:
        if isinstance(block, ProviderToolBlock):
            print(f"tool: {block.data['type']} {block.data.get('name', '')}".rstrip())
    print(reply.text)


asyncio.run(main())
```

One run printed:

```text
tool: mcp_tool_listing
tool: mcp_tool_use search_openai_docs
tool: mcp_tool_result
tool: mcp_tool_use search_openai_docs
tool: mcp_tool_result
The Responses API is OpenAI's most advanced interface for generating model responses, supporting text and image inputs with text outputs, stateful multi-turn interactions, and built-in tools and function calling.
```

A server that needs a token gets it as `authorization`, a `ProviderCredential` of kind `oauth_bearer` that you obtained
from the server's OAuth flow. llm-client sends it to the provider and nowhere else: it is never part of the request's
JSON form, so a [cassette](cassettes.md) and the request digest do not hold it. The credential stays yours to close.
The provider reads the token each time it sends the request, a retry included: a credential closed during a call ends it
with `configuration`, and the next attempt is not sent. A request body already sent holds a copy of the token, which
closing the credential does not wipe.

On `openai` the calls run without asking for approval, because naming the server is the consent; `allowed_tools`
narrows it. `gemini` takes no `allowed_tools`, and through Vertex AI it has no MCP servers.

## Tool search

A request can offer many tools while the model sees only the ones it needs. Mark a tool with `defer_loading=True` and
add `ToolSearch()`: the provider leaves deferred tools out of the model's context, searches them when the model asks,
and loads the ones it finds. `anthropic` and `openai` have it; the other kinds refuse it before the network.

```python
import asyncio
import os

from descoped_llm_client import LlmRequest, Message, ProviderToolBlock, ToolDefinition, ToolSearch, openai

CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
TOOLS = [
    ToolDefinition("get_weather", "Return the current weather for a city.", CITY, defer_loading=True),
    ToolDefinition("get_time", "Return the local time in a city.", CITY, defer_loading=True),
    ToolDefinition("get_population", "Return the population of a city.", CITY, defer_loading=True),
]


async def main() -> None:
    messages = [Message.user("What is the weather in Oslo? Use your tools.")]
    async with openai(os.environ["OPENAI_API_KEY"]) as provider:
        first = await provider.dispatch(
            LlmRequest(model="gpt-6-luna", messages=messages, max_tokens=1024,
                       tools=TOOLS, provider_tools=[ToolSearch()])
        )
        for block in first.content:
            if isinstance(block, ProviderToolBlock):
                print(f"tool: {block.data['type']}")
        call = first.tool_uses[0]
        print(f"call: {call.name} {call.input} namespace={call.namespace}")

        messages += [first.to_assistant_message(), Message.tool_result(call, "Sunny, 3 C")]
        second = await provider.dispatch(
            LlmRequest(model="gpt-6-luna", messages=messages, max_tokens=1024,
                       tools=TOOLS, provider_tools=[ToolSearch()])
        )
    print(second.text)


asyncio.run(main())
```

One run printed:

```text
tool: tool_search_call
tool: tool_search_output
call: get_weather {'city': 'Oslo'} namespace=get_weather
It’s sunny in Oslo, with a temperature of 3°C.
```

The search and what it found come back as `provider_tool` blocks; you run the loaded tool as any other. On `openai` the
call has a `namespace`, and OpenAI refuses the call back without it, so send the answer back with
`to_assistant_message()`. A deferred tool or MCP server (`McpServer.defer_loading`) in a request without `ToolSearch()`
is refused with `configuration`, because nothing could load it. On `anthropic` the search is BM25 over the tools' names
and descriptions.

## Options

Every option but `stores`, `servers`, `name` and `url` is optional, and one you leave out is not sent.

| Option | Tool | Meaning |
|---|---|---|
| `max_uses` | `web_search`, `web_fetch` | The most times the model may use the tool in this request |
| `allowed_domains` | `web_search`, `web_fetch` | The only domains the tool may read |
| `blocked_domains` | `web_search`, `web_fetch` | Domains the tool may not read |
| `user_location` | `web_search` | Where the search is made from: any of `city`, `region`, `country` (two letters), `timezone` (an IANA name) |
| `max_content_tokens` | `web_fetch` | The most tokens one page may put into the prompt |
| `container` | `code_execution` | The id of an earlier container |
| `stores` | `file_search` | The provider's ids or names of the places that hold the files |
| `max_results` | `file_search` | The most results of one search |
| `filter` | `file_search` | Which files to search |
| `servers` | `mcp` | The servers, each with a `name` (once per request), an `https://` `url` and the two options below |
| `authorization` | `mcp` | The server's OAuth access token, as an `oauth_bearer` credential |
| `allowed_tools` | `mcp` | The only tools of the server the model may call |

Preflight refuses these with `configuration`:

- both domain lists on one tool, an empty domain list, or a `user_location` without any field
- an empty `container`, no `stores`, or an empty store name
- no `servers`, a blank or repeated server `name`, a `url` that is not `https://` with a host, an empty or repeated
  name in `allowed_tools`, or an `authorization` that is not `oauth_bearer` or is closed
- on `gemini`, `allowed_tools`, or `mcp` with a `gcp_adc` credential (Vertex AI)
- on `openai`, `max_uses` beside another provider tool, because OpenAI counts the calls of all its tools together
- on `gemini`, any option of `web_search` and `web_fetch`, because its tools take none
- on `gemini`, a provider tool with `tool_choice: none`, because Gemini uses the tool anyway; leave the tool out instead

## Sources

A `text` block has a list of `citations`, empty when the provider gives no source for it.

| `Citation` field | Meaning |
|---|---|
| `url` | The address of the source; absent for most stored files |
| `file_id` | The provider's id of a stored file, or of a file the model made (`openai`) |
| `container_id` | The container that holds the file, when it is there (`openai`) |
| `title` | The title of the page or the name of the file, when given |
| `cited_text` | Text of the source, when given |
| `page` | The page of the source, when given (`gemini`) |
| `start`, `end` | The part of the block's text the source belongs to, `end` exclusive; both absent when the provider names no part |
| `encrypted` | Anthropic's opaque reference to the source |

`start` and `end` count Unicode code points. Rust, TypeScript, Java and Go index strings by bytes or UTF-16 units, so
convert before slicing there; Python slices by code points.

## What the provider did

A `provider_tool` block holds what the provider reports about its tool: `provider`, the kind it came from, and `data`,
the provider's own JSON object, unchanged. Its shape is the provider's: a call and its result on `anthropic`, one item
such as `web_search_call`, `code_interpreter_call` or `mcp_call` on `openai`, and tool parts and grounding metadata on
`gemini`. `openrouter` reports none. Anthropic's container comes as a last block of its own, `{"container": {…}}`.

To continue the conversation, append `response.to_assistant_message()`. The blocks and Anthropic's citations go back to
the provider they came from, except Gemini's grounding metadata and Anthropic's container, which have no place among
the messages, and Gemini's MCP calls, which Gemini refuses back. Another provider gets the text alone, so a
conversation can change provider.

`usage.web_search_requests` is the number of searches when the provider reports one (`anthropic` and `openrouter`),
otherwise absent. The text the provider reads from the web counts as `input_tokens`.

## A paused answer

Anthropic can stop a long turn in the middle of its own tool calls. The `finish_reason` is then `paused`. Append the
answer as it is and send the request again, with the same tools and no new user message; the model goes on from there.
If it ran code, set `container` to `container_id` as well, so the rest runs where the files are.

```python
while response.finish_reason.kind == "paused":
    messages.append(response.to_assistant_message())
    response = await provider.dispatch(replace(request, messages=messages))
```

`replace` is `dataclasses.replace`.

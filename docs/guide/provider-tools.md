---
title: Provider tools
description: >-
  Configure server-side provider tools (web search, web fetch, code execution, file search, MCP, tool search) and
  inspect citations.
order: 7
section: Core
---

# Provider tools

Providers offer server-side tools that execute on vendor infrastructure during generation. Declare them in
`LlmRequest.provider_tools`; the model invokes them within the same request without local execution or tool-result round
trips, unlike client-side functions in [Tool use](tool-use.md). Both tool types can appear in one request. For
client-executed screen actions, see [Computer use](computer-use.md).

| `ProviderTool` kind | Behaviour | Provider kinds |
|---|---|---|
| `web_search` | Searches the web | `anthropic`, `openai`, `gemini`, `openrouter` |
| `web_fetch` | Fetches a URL referenced in the conversation | `anthropic`, `gemini`, `openrouter` |
| `code_execution` | Executes model-generated code in a hosted container | `anthropic`, `openai`, `gemini` |
| `file_search` | Queries vendor-hosted file or vector stores | `openai`, `gemini` |
| `mcp` | Lists and invokes tools on remote HTTPS MCP servers | `anthropic`, `openai`, `gemini` (not Vertex AI) |
| `tool_search` | Searches deferred client tools and loads matches into model context | `anthropic`, `openai` |

Preflight rejects unsupported provider tool kinds with `capability_unsupported` before any network call, and permits
each kind at most once per request. Individual models may not support every provider tool; a request to a model without
support returns HTTP `400` (`status`). Vendors may bill tool invocations and container runtime separately from tokens.

## Web search

This Python example searches a single domain and prints the returned citations:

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
        chat = provider.chat()
        assert chat is not None
        reply = await chat.dispatch(request)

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
    print(f"finish={reply.finish_reason.kind}")
    if reply.usage is not None:
        print(f"searches={reply.usage.web_search_requests}")


asyncio.run(main())
```

One run printed:

```text
The newest stable release appears to be Rust 1.100.1, a point release published November 27, 2026, which fixes a regression where some types were not inferred as having Iterator impls.
tool: server_tool_use
tool: web_search_tool_result
source: https://blog.rust-lang.org/2026/11/27/Rust-1.100.1/
finish=end_turn
searches=1
```

## Code execution

The model writes code that executes in a vendor-managed container and reads the resulting output. Containers retain
files across turns for a vendor-defined window. To reuse a container in a follow-up request, pass
`response.container_id` (`responseContainerId(resp)` in TypeScript) into `CodeExecution(container=...)`.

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
        chat = provider.chat()
        assert chat is not None
        first = await chat.dispatch(request)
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
        second = await chat.dispatch(request)
        print(second.text)


asyncio.run(main())
```

One run printed:

```text
The sum of the first 20 prime numbers is **639**. I saved it in [sum.txt](sandbox:/mnt/data/sum.txt).
639 − 39 = **600**.
```

Gemini does not expose container IDs, so `container_id` is absent and setting `container` fails preflight with
`configuration`. Omitting `container` allocates a fresh container without prior files.

Executed code and output appear in `provider_tool` blocks. Model-generated files appear as vendor file IDs (`openai`,
`anthropic`) or inline base64 data (`gemini`). llm-client does not expose vendor file-storage endpoints; download
referenced files through the provider's own API.

## File search

Upload documents to vendor storage first (a vector store on `openai`, a file search store on `gemini`), then reference
the store IDs. The provider retrieves relevant chunks and passes them to the model.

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

`filter` restricts retrieval by stored metadata attributes using the provider's native format: a JSON object on `openai`
and a filter expression string on `gemini`. Mismatched filter types fail preflight with `configuration`.

## MCP servers

The provider connects directly to each declared [MCP](https://modelcontextprotocol.io) server over HTTPS, discovers its
tools, and invokes tools selected by the model. Because connections originate from vendor infrastructure, local servers
require a publicly reachable HTTPS endpoint.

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
        chat = provider.chat()
        assert chat is not None
        reply = await chat.dispatch(request)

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

Authenticated servers accept an `authorization` credential of kind `oauth_bearer` obtained from the server's OAuth flow.
llm-client forwards this token only to the provider and omits it from JSON serialization, [cassettes](cassettes.md), and
request digests. The caller remains responsible for closing the credential. The provider reads the credential on each
attempt, including retries; closing it mid-call fails the next attempt with `configuration`. Closing the credential does
not wipe copies already serialized into an in-flight HTTP body.

On `openai`, remote MCP calls execute without interactive approval; declaring the server constitutes consent, which
`allowed_tools` restricts. `gemini` rejects `allowed_tools`. Vertex AI (`gcp_adc`) does not support MCP: its chat does
not advertise `mcp`, and a request with `Mcp` fails preflight with `capability_unsupported`.

## Tool search

Large tool catalogs can be loaded on demand instead of consuming initial context. Mark tools with `defer_loading=True`
and include `ToolSearch()` in `provider_tools`; the provider omits deferred tools from the initial prompt, searches them
when requested by the model, and loads matching definitions. Supported on `anthropic` and `openai`; other adapters
reject it with `capability_unsupported` during preflight.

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
        chat = provider.chat()
        assert chat is not None
        first = await chat.dispatch(
            LlmRequest(model="gpt-6-luna", messages=messages, max_tokens=1024,
                       tools=TOOLS, provider_tools=[ToolSearch()])
        )
        for block in first.content:
            if isinstance(block, ProviderToolBlock):
                print(f"tool: {block.data['type']}")
        call = first.tool_uses[0]
        print(f"call: {call.name} {call.input} namespace={call.namespace}")

        messages += [first.to_assistant_message(), Message.tool_result(call, "Sunny, 3 C")]
        second = await chat.dispatch(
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

Search queries and loaded definitions appear in `provider_tool` blocks, and invoked tools execute like normal client
tools. On `openai`, deferred tool calls include a `namespace` field required on replay, so replay assistant turns with
`to_assistant_message()`. Declaring a deferred tool or MCP server (`McpServer.defer_loading`) without `ToolSearch()`
fails preflight with `configuration`. On `anthropic`, tool search runs BM25 matching over tool names and descriptions.

## Options

All fields except `stores`, `servers`, `name`, and `url` are optional; omitted options are excluded from the wire
payload.

| Option | Tool | Meaning |
|---|---|---|
| `max_uses` | `web_search`, `web_fetch` | Maximum tool invocations per request |
| `allowed_domains` | `web_search`, `web_fetch` | Allowlist of domains the tool may access |
| `blocked_domains` | `web_search`, `web_fetch` | Denylist of domains the tool must not access |
| `user_location` | `web_search` | Geographic context: any of `city`, `region`, `country` (ISO 3166-1 alpha-2), or `timezone` (IANA identifier) |
| `time_range` | `web_search` | Restricts results to a time range, `start` inclusive and `end` exclusive; both are required RFC 3339 timestamps such as `2026-12-01T00:00:00Z` |
| `max_content_tokens` | `web_fetch` | Maximum tokens injected into context per fetched page |
| `container` | `code_execution` | Existing container ID to reuse across turns |
| `stores` | `file_search` | Provider store IDs or resource names to query |
| `max_results` | `file_search` | Maximum results returned per search |
| `filter` | `file_search` | Provider-native metadata filter (`object` on `openai`, `string` on `gemini`) |
| `servers` | `mcp` | Remote MCP server entries, each with a unique `name`, an `https://` `url`, and optional fields below |
| `authorization` | `mcp` | Server OAuth access token as an `oauth_bearer` credential |
| `allowed_tools` | `mcp` | Allowlist of remote tool names the model may invoke |

Preflight rejects these configurations with `configuration`:

- setting both `allowed_domains` and `blocked_domains` on one tool, an empty domain list, or an empty `user_location`
- an empty `container`, empty `stores`, or a blank store name
- empty `servers`, a blank or duplicate server `name`, a `url` without `https://` and host, an empty `allowed_tools` or
  one with empty or duplicate entries, or a non-`oauth_bearer` or closed `authorization` credential
- on `gemini`, setting `allowed_tools`
- on `openai`, setting `max_uses` alongside another provider tool (OpenAI enforces one shared invocation cap across all
  provider tools)
- setting `time_range` on any provider except the Gemini API; other providers and Vertex AI have no wire field for it
- on `gemini`, setting any other option on `web_search`, or any option on `web_fetch`
- on `gemini`, combining any provider tool with `tool_choice: none` (Gemini ignores `none` for server-side tools; omit
  the tool instead)

## Citations and sources

Each `text` block carries a `citations` list, empty when the provider emits no citations.

| `Citation` field | Meaning |
|---|---|
| `url` | Source URL; absent for most stored files |
| `file_id` | Provider ID of a stored or model-generated file (`openai`) |
| `container_id` | Container ID holding the referenced file (`openai`) |
| `title` | Page title or filename, when reported |
| `cited_text` | Quoted source excerpt, when reported |
| `page` | Source page number, when reported (`gemini`) |
| `start`, `end` | Half-open span `[start, end)` within the block's text; both absent when unanchored |
| `encrypted` | Anthropic opaque citation token |

`start` and `end` are Unicode code-point offsets. Python indexes strings by code points; Rust, TypeScript, Java, and Go
index by UTF-8 bytes or UTF-16 code units and require conversion before slicing.

## Provider tool blocks and replay

A `provider_tool` block preserves vendor-specific response content, usually provider tool activity. `provider` is the
source `ProviderKind`, and `data` is the verbatim vendor JSON object. Payload shapes are vendor-specific:

| Provider kind | `provider_tool` blocks for provider tools |
|---|---|
| `anthropic` | Paired call and result objects; container metadata as a trailing `{"container": {…}}` block |
| `openai` | Output items such as `web_search_call`, `code_interpreter_call`, or `mcp_call` |
| `gemini` | Tool parts, and grounding metadata |
| `openrouter` | None |

Continue multi-turn conversations by appending `response.to_assistant_message()`. Provider tool blocks and Anthropic
citations are replayed to the same provider kind. Gemini grounding metadata and Anthropic container blocks are omitted
because they are not message content, and Gemini MCP calls because Gemini rejects them on replay. When a conversation
[continues with a provider of another kind](reasoning.md#continue-with-another-provider), its adapter omits all
`provider_tool` blocks.

`usage.web_search_requests` reports the search count when provided (`anthropic` and `openrouter`), and is otherwise
absent. Fetched web content counts toward `input_tokens`.

### Blocks of an unknown type

Vendors add output types within an API version. An Anthropic content block, OpenAI Responses output item, Gemini part,
or Chat Completions `content` part that maps to no other `ContentBlock` kind also becomes a `provider_tool` block. The
block keeps its position in `content`, holds the complete object in `data`, and is replayed unchanged. Check
`data["type"]` (on Gemini, the field names) before interpreting a block.

Some Chat Completions servers return `content` as a list of parts instead of a string.
[Mistral](https://docs.mistral.ai/capabilities/citations) emits a `reference` part between two text parts, which maps to
a `text`, a `provider_tool`, and a `text` block; `response.text` concatenates the text blocks.

The call fails with `parse` when a block cannot be preserved completely: llm-client cannot apply a stream delta to it,
or an OpenAI `message` item contains a part of an unknown type. The error names the type and includes no other response
content.

## Paused turns

Anthropic may pause a long server-side tool loop mid-turn, returning `finish_reason` `paused`. Append
`response.to_assistant_message()` and resend the same request with identical tools and no new user message to resume
execution. For code execution turns, pass `container=response.container_id` so execution resumes in the same container.

```python
while response.finish_reason.kind == "paused":
    messages.append(response.to_assistant_message())
    response = await chat.dispatch(replace(request, messages=messages))
```

`replace` is `dataclasses.replace`, and `chat` is `provider.chat()`.

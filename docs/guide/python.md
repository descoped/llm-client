---
title: Python
description: >-
  Python 3.11 idioms and runnable examples for providers, requests, tools, reasoning, structured output, streaming,
  errors, retries, cancellation and observers.
order: 27
section: Languages
---

# Python

The Python package (`descoped-llm-client`) targets Python 3.11+ with `asyncio`, frozen dataclasses, and PEP 561 type
markers (`py.typed`). Every public symbol is re-exported from `descoped_llm_client`.

## Installation

`descoped-llm-client` is published on [PyPI](https://pypi.org/project/descoped-llm-client/) and requires Python 3.11 or
later.

```sh
uv add descoped-llm-client
# or
pip install descoped-llm-client
```

`httpx` is the sole runtime dependency. Because the transport keeps `httpx`'s default `trust_env=True`, `https://` calls
honour `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, and `SSL_CERT_DIR`. A plain `http://`
call, which only a loopback `base_url` allows, always goes direct and never through a proxy.

## Building a provider and closing

See [Providers](providers.md), [Credentials](credentials.md), [Secrets](secrets.md), and
[Retries and timeouts](retries-and-timeouts.md) for wire protocols, credential rules, redaction, and timeout defaults.

Direct factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`, and `openrouter`) take `base_url` and `options` as
keyword arguments. `openai_compatible` takes `base_url` first and `azure_openai` takes `endpoint` first; both take
`options` as a keyword argument. Close every provider with `async with` or
`await provider.aclose()`. Closing releases the `httpx.AsyncClient` pool, wipes the provider's owned secret
`bytearray`, and causes later calls to raise `LlmProviderError` (`kind == "configuration"`).

For profile-driven construction, pass a `ProviderProfile` and a `ProviderCredential` (`ApiKeyCredential`,
`OauthBearerCredential`, or `GcpAdcCredential`) to `create_provider`. Wrap credentials in `with` or call `cred.close()`
after `create_provider` clones its own copy. `ClientOptions` is a frozen dataclass whose durations are `float` seconds
(`connect_timeout`, `unary_deadline`, `awaiting_response`, and `stream_idle`). `retry_policy` defaults to
`RateLimitRetry()` and `limiter` to `None`; the policies and `AimdParams` also take their durations as `float` seconds,
while `RetryContext`, `RetryDecisionRetry` and `AttemptOutcome` carry integer milliseconds.

```python
import asyncio
import os

from descoped_llm_client import (
    ApiKeyCredential,
    ClientOptions,
    LlmRequest,
    Message,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    create_provider,
    openai,
)


async def call_direct(api_key: str, base_url: str | None) -> None:
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Ping")],
        max_tokens=32,
    )
    async with openai(api_key, base_url=base_url) as provider:
        reply = await provider.dispatch(request)
        print("direct:", reply.text)


async def call_from_profile(api_key: str, base_url: str | None) -> None:
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Ping")],
        max_tokens=32,
    )
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id="openai-main",
            kind=ProviderKind.OPENAI,
            base_url=base_url,
        )
    )
    options = ClientOptions(connect_timeout=10.0, unary_deadline=30.0)
    with ApiKeyCredential(api_key) as cred:
        provider = create_provider(profile, cred, options)
    try:
        reply = await provider.dispatch(request)
        print("profile:", reply.text)
    finally:
        await provider.aclose()


async def main() -> None:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL")
    await call_direct(api_key, base_url)
    await call_from_profile(api_key, base_url)


if __name__ == "__main__":
    asyncio.run(main())
```

Running both functions against the local loopback test server (`tck/server`) prints this output.

```text
direct: Pong
profile: Pong
```

## Requests and responses

See [Requests](requests.md) and [Responses](responses.md) for request fields, message helpers, and content blocks.

`dispatch` and `dispatch_stream` accept either a frozen `LlmRequest` dataclass or a plain `Mapping[str, Any]` validated
by `LlmRequest.from_dict`. Sequence fields on `LlmRequest` and `Message` are copied into tuples on construction.
`LlmResponse` exposes `text`, `thinking`, and `tool_uses` as properties, plus `parse_json()` and
`to_assistant_message()`.

```python
import asyncio
from typing import Any

from descoped_llm_client import (
    CassetteEntry,
    FinishReasonEndTurn,
    LlmCassette,
    LlmRequest,
    LlmResponse,
    Message,
    ProviderCapability,
    ProviderKind,
    ReplayProvider,
    ResponseFormatJsonSchema,
    TextBlock,
    TokenUsage,
    request_digest,
)


async def run_requests() -> None:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Return city and country for Oslo as JSON.")],
        max_tokens=64,
        response_format=ResponseFormatJsonSchema(
            name="location",
            schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["city", "country"],
                "properties": {
                    "city": {"type": "string"},
                    "country": {"type": "string"},
                },
            },
        ),
    )
    mapping_request: dict[str, Any] = {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": [{"kind": "text", "text": "Hi"}]}],
        "max_tokens": 32,
    }

    cassette = LlmCassette(
        scenario="requests-demo",
        capabilities=frozenset(
            {ProviderCapability.BASIC_COMPLETION, ProviderCapability.STRUCTURED_OUTPUTS}
        ),
        entries=(
            CassetteEntry(
                request_digest=request_digest(request),
                response=LlmResponse(
                    content=(TextBlock(text='{"city":"Oslo","country":"Norway"}'),),
                    finish_reason=FinishReasonEndTurn(),
                    usage=TokenUsage(input_tokens=12, output_tokens=9),
                    model_id="gpt-6-luna",
                ),
            ),
            CassetteEntry(
                request_digest=request_digest(mapping_request),
                response=LlmResponse(
                    content=(TextBlock(text="Hello!"),),
                    finish_reason=FinishReasonEndTurn(),
                    usage=TokenUsage(input_tokens=4, output_tokens=2),
                    model_id="gpt-6-luna",
                ),
            ),
        ),
    )

    async with ReplayProvider.from_cassette(ProviderKind.OPENAI, cassette) as provider:
        reply = await provider.dispatch(request)
        data: dict[str, Any] = reply.parse_json()
        assistant_msg = reply.to_assistant_message()
        mapping_reply = await provider.dispatch(mapping_request)

    print("text:", mapping_reply.text)
    print("json:", data["city"], data["country"])
    print("replay:", assistant_msg.role.value, len(assistant_msg.content))


if __name__ == "__main__":
    asyncio.run(run_requests())
```

This script runs offline through `ReplayProvider` and prints this output.

```text
text: Hello!
json: Oslo Norway
replay: assistant 1
```

## Tool use

See [Tool use](tool-use.md) for tool choice, the multi-turn loop, results with images and files, and a complete example
in Python.

`ToolDefinition(name, description, input_schema, strict=None, defer_loading=None)` takes the schema as a plain `dict`.
Each `ToolChoice` variant is a class of its own: `ToolChoiceAuto()`, `ToolChoiceNone()`, `ToolChoiceRequired()` and
`ToolChoiceTool(name=...)`. `response.tool_uses` is a tuple of `ToolUseBlock`, whose `input` is a `dict[str, Any]`.
`Message.tool_result` and `Message.tool_error` take the `ToolUseBlock` itself or its `id`. `ToolResultBlock` takes
`media` (a tuple of `ImageBlock` and `DocumentBlock`) and `data` (a `dict`) as keyword arguments.

A reply can ask for several calls. These functions run them at once with `asyncio.gather` and answer an unknown tool
with an error result, which the model reads. In the loop, append `await answer(response.tool_uses)` after
`response.to_assistant_message()`.

```python
import asyncio

from descoped_llm_client import Message, ToolResultBlock, ToolUseBlock


async def get_weather(city: str) -> str:
    return f"{city}: 14 C, clear"


TOOLS = {"get_weather": get_weather}


async def run_call(call: ToolUseBlock) -> ToolResultBlock:
    tool = TOOLS.get(call.name)
    if tool is None:
        return ToolResultBlock(
            tool_use_id=call.id, output=f"unknown tool {call.name}", is_error=True
        )
    return ToolResultBlock(tool_use_id=call.id, output=await tool(**call.input), is_error=False)


async def answer(calls: tuple[ToolUseBlock, ...]) -> Message:
    results = await asyncio.gather(*(run_call(call) for call in calls))
    return Message.tool_results(results)
```

## Provider tools

See [Provider tools](provider-tools.md) for what each tool does, the provider kinds that have it, its options, sources,
and examples in Python.

Each provider tool is a frozen dataclass: `WebSearch`, `WebFetch`, `CodeExecution`, `FileSearch`, `Mcp` with its
`McpServer` entries, and `ToolSearch`. `ProviderTool` is their union, and `LlmRequest(provider_tools=[...])` takes a
list of them. Options are keyword arguments, and an option left at `None` is not sent. A list option (`allowed_domains`,
`blocked_domains`, `stores`, `allowed_tools`) given a bare `str` fails with `configuration`, because Python would read
it as a list of letters. `FileSearch.filter` is a `dict` on `openai` and a `str` on `gemini`.

What the provider did comes back as `ProviderToolBlock`, with `provider` and `data` (a `dict`). Each `TextBlock` has
`citations`, a tuple of `Citation`. `response.container_id` is a property; give it to `CodeExecution(container=...)`.

`McpServer.authorization` takes an `OauthBearerCredential`, which stays yours to close. Keep it open with `with` until
the call has returned:

```python
import asyncio
import os

from descoped_llm_client import (
    LlmRequest,
    Mcp,
    McpServer,
    Message,
    OauthBearerCredential,
    anthropic,
)


async def main() -> None:
    async with anthropic(
        os.environ["ANTHROPIC_API_KEY"], base_url=os.environ.get("ANTHROPIC_BASE_URL")
    ) as provider:
        with OauthBearerCredential(os.environ["MCP_ACCESS_TOKEN"]) as token:
            tickets = McpServer(
                name="tickets", url="https://mcp.example.com/mcp", authorization=token
            )
            request = LlmRequest(
                model="claude-haiku-5-5",
                messages=[Message.user("List my open tickets.")],
                max_tokens=2048,
                provider_tools=[Mcp(servers=[tickets])],
            )
            reply = await provider.dispatch(request)
    print(reply.text)


asyncio.run(main())
```

Against the local loopback test server (`tck/server`), with a session that checks the token is sent to the provider as
the server's authorization and answers with one text block, this script prints this output.

```text
You have two open tickets.
```

## Computer use

See [Computer use](computer-use.md) for the environments each provider kind takes, the actions, the answer to an action,
safety checks, and a complete example in Python.

Set `LlmRequest(computer_use=ComputerUse(environment=ComputerEnvironment.BROWSER))`. `ComputerEnvironment` is a
`StrEnum` with `BROWSER`, `MOBILE` and `DESKTOP`, and `excluded_actions` takes a sequence of the provider's action
names. Each action arrives as a `ToolUseBlock` in `response.tool_uses`; `call.toolset` tells it from a call to your own
tools, and is `None` on `gemini`. Answer with
`ToolResultBlock(tool_use_id=call.id, output="", is_error=False, media=(screenshot,))`, and put a provider's own fields,
such as a safety check's consent, in `data` as a `dict`.

## Reasoning

See [Reasoning](reasoning.md) for how each provider kind sends the effort, the thinking blocks, multi-turn replay, and a
complete example in Python.

`ReasoningEffort` is a `StrEnum` (`NONE`, `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH`, `MAX`), so
`ReasoningEffort("high")` reads a level from a string. Pass it as `LlmRequest(reasoning=...)`; `None`, the default,
sends no reasoning field. Reasoning comes back as `ThinkingBlock` (`text`, `signature`, `encrypted`) and
`RedactedThinkingBlock` (`data`), and `response.thinking` joins the `text` of the thinking blocks.

An `openai_compatible` server takes its thinking text back only when the profile names the field, as a `ReasoningField`.
The direct factory has no parameter for it, so build the profile:

```python
import os

from descoped_llm_client import (
    ApiKeyCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    ReasoningField,
    create_provider,
)

profile = ProviderProfile.create(
    ProviderProfileParams(
        id="cerebras",
        kind=ProviderKind.OPENAI_COMPATIBLE,
        base_url=os.environ["LLM_BASE_URL"],
        reasoning_field=ReasoningField.REASONING,
    )
)
with ApiKeyCredential(os.environ["LLM_API_KEY"]) as cred:
    provider = create_provider(profile, cred)
```

Against the local loopback test server (`tck/server`), scenario `wire/openai-chat/reasoning-field-replayed`, this
provider sends the earlier thinking text back as `reasoning`.

## Structured output

See [Structured output](structured-output.md) for the schema dialect, strict parsing, tool coercion, and a complete
example in Python.

`ResponseFormatJsonSchema(name=..., schema=...)` takes the schema as a plain `dict`; `ResponseFormatAuto()` is the
default. `response.parse_json()` returns what the JSON holds (`Any`). `validate_dialect(schema)` returns `None` or
raises `DialectViolationError`, whose `violation` is a `DialectViolation` with `path` and `reason`. Before a call,
`dispatch` raises the same violation as an `LlmProviderError` with `kind == "configuration"`.

`coerce_via_tool_use` returns a `(ToolDefinition, ToolChoiceTool)` pair. `extract_coerced_response` returns the call's
`input` as a `dict`, or raises `CoercionError`, which is not an `LlmProviderError`. Match on its `detail`:

```python
import asyncio
import os
from typing import assert_never

from descoped_llm_client import (
    CoercionError,
    LlmRequest,
    Message,
    NoToolUseBlockDetail,
    ToolNameMismatchDetail,
    coerce_via_tool_use,
    extract_coerced_response,
    openai,
)

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "temp_c": {"type": "integer", "minimum": -90}},
    "required": ["city", "temp_c"],
}


async def main() -> None:
    tool, choice = coerce_via_tool_use("report_weather", "Report the weather in a city.", SCHEMA)
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Report the weather in Oslo.")],
        max_tokens=128,
        tools=[tool],
        tool_choice=choice,
    )
    async with openai(
        os.environ["OPENAI_API_KEY"], base_url=os.environ.get("OPENAI_BASE_URL")
    ) as provider:
        response = await provider.dispatch(request)

    try:
        print(extract_coerced_response(response, tool.name))
    except CoercionError as err:
        match err.detail:
            case NoToolUseBlockDetail():
                print("the model answered without the tool")
            case ToolNameMismatchDetail(found=found):
                print(f"the model called {found}")
            case _:
                assert_never(err.detail)


asyncio.run(main())
```

The schema holds `minimum`, which the dialect refuses and tool coercion lets through. Against the local loopback test
server (`tck/server`), a session that answers with a `report_weather` call prints the first line, and one that answers
with text prints the second.

```text
{'city': 'Oslo', 'temp_c': 12}
the model answered without the tool
```

## Embeddings

See [Embeddings](embeddings.md) for the request, long texts, comparing vectors, and a complete example in Python.

`provider.embedder()` returns an `Embedder`, or `None` when the provider has no embeddings. Each vector is a
`list[float]`.

## Transcription

See [Transcription](transcription.md) for the request, the media types, what each provider takes, and a complete example
in Python.

`provider.transcriber()` returns a `Transcriber`, or `None` when the provider has no speech to text.

## Images

See [Images](images.md) for the request, what each provider takes, refusals, and a complete example in Python.

`provider.image_generator()` returns an `ImageGenerator`, or `None` when the provider makes no images.

## Text to speech

See [Text to speech](speech.md) for the request, what each provider takes, and a complete example in Python.

`provider.speech_generator()` returns a `SpeechGenerator`, or `None` when the provider has no text to speech.

`generate_speech_stream` returns a `SpeechStream`, an async iterator of `SpeechAudioChunk` and `SpeechEndChunk`. Use it
with `async with` so it is closed when you leave early.

## Streaming

See [Streaming](streaming.md) for chunk variants, `StreamAggregator`, and aggregation semantics.

Call `await provider.dispatch_stream(request)` and pass the stream to `collect_stream(stream, on_chunk)` to fold chunks
into an `LlmResponse` while always closing the stream on exit or error. The `on_chunk` callback is synchronous.

`LlmProvider.dispatch_stream` annotates its return type as `AsyncIterator[StreamingChunk]`. At runtime, concrete HTTP
adapters return `ChunkStream` (or an observed wrapper when `ClientOptions.observer` is set), and both support
`async with stream:` and `await stream.aclose()`. When iterating manually with early exit, narrow with
`isinstance(stream, AbstractAsyncContextManager)` so static type checkers (`ty`, `mypy`) accept `async with stream:`.

```python
import asyncio
import os
from contextlib import AbstractAsyncContextManager

from descoped_llm_client import (
    LlmRequest,
    Message,
    StreamingChunk,
    TextDeltaChunk,
    collect_stream,
    openai_compatible,
)


async def stream_with_collect(base_url: str, api_key: str) -> None:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Stream")],
        max_tokens=64,
    )
    async with openai_compatible(base_url, api_key=api_key) as provider:
        deltas: list[str] = []

        def on_chunk(chunk: StreamingChunk) -> None:
            if isinstance(chunk, TextDeltaChunk):
                deltas.append(chunk.text)

        stream = await provider.dispatch_stream(request)
        response = await collect_stream(stream, on_chunk)
        print("collected:", "".join(deltas), "| final:", response.text)


async def stream_manual_break(base_url: str, api_key: str) -> None:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Stream")],
        max_tokens=64,
    )
    async with openai_compatible(base_url, api_key=api_key) as provider:
        stream = await provider.dispatch_stream(request)
        if isinstance(stream, AbstractAsyncContextManager):
            async with stream:
                async for chunk in stream:
                    if isinstance(chunk, TextDeltaChunk):
                        print("first delta:", chunk.text)
                        break


async def main() -> None:
    base_url = os.environ["LLM_BASE_URL"]
    api_key = os.environ["LLM_API_KEY"]
    await stream_with_collect(base_url, api_key)
    await stream_manual_break(base_url, api_key)


if __name__ == "__main__":
    asyncio.run(main())
```

Running both functions against the local loopback test server (`tck/server`) prints this output.

```text
collected: Hello | final: Hello
first delta: Hel
```

## Errors

See [Errors](errors.md) for the closed error variants and classification rules.

Provider calls raise `LlmProviderError`. Inspect `err.kind` for a string check, or match exhaustively on `err.detail`
(`LlmProviderErrorDetail`) with `typing.assert_never` so type checkers flag unhandled variants.

```python
import asyncio
import os
from typing import assert_never

from descoped_llm_client import (
    CancelledErrorDetail,
    CapabilityUnsupportedErrorDetail,
    ConfigurationErrorDetail,
    ContextExceededErrorDetail,
    FilteredErrorDetail,
    HttpErrorDetail,
    InternalErrorDetail,
    LlmProviderError,
    LlmRequest,
    Message,
    ParseErrorDetail,
    RateLimitedErrorDetail,
    StatusErrorDetail,
    TransientErrorDetail,
    UpstreamTimeoutErrorDetail,
    openai,
)


def describe_error(err: LlmProviderError) -> str:
    match err.detail:
        case CancelledErrorDetail():
            return "cancelled"
        case ConfigurationErrorDetail(message=msg):
            return f"configuration: {msg}"
        case CapabilityUnsupportedErrorDetail(capability=cap):
            return f"unsupported: {cap.value}"
        case ContextExceededErrorDetail(model=model):
            return f"context exceeded for {model}"
        case FilteredErrorDetail(reason=reason):
            return f"filtered: {reason.kind}"
        case RateLimitedErrorDetail(retry_after_seconds=wait):
            return f"rate limited (retry_after={wait})"
        case TransientErrorDetail(status=status):
            return f"transient HTTP {status}"
        case UpstreamTimeoutErrorDetail(phase=phase):
            return f"timeout during {phase.value}"
        case StatusErrorDetail(status=status, message=msg):
            return f"HTTP {status}: {msg}"
        case ParseErrorDetail(detail=msg):
            return f"parse error: {msg}"
        case HttpErrorDetail(detail=msg):
            return f"transport error: {msg}"
        case InternalErrorDetail(detail=msg):
            return f"internal error: {msg}"
        case _:
            assert_never(err.detail)


async def run_error(api_key: str, base_url: str | None) -> None:
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Too long")],
        max_tokens=32,
    )
    async with openai(api_key, base_url=base_url) as provider:
        try:
            await provider.dispatch(request)
        except LlmProviderError as err:
            print("error:", describe_error(err))


if __name__ == "__main__":
    asyncio.run(run_error(os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_BASE_URL")))
```

Against a loopback `tck/server` session returning HTTP 400 `context_length_exceeded`, this script prints this output.

```text
error: context exceeded for gpt-6.2-sol
```

## Retries and limiters

See [Retry policies](retries-and-timeouts.md#retry-policies) and [Limiters](limiters.md) for what each policy retries,
the retry budget, the AIMD rules, and an example of a limiter in Python.

`RateLimitRetry` and `ResilientRetry` take keyword-only arguments, with durations in `float` seconds, and `NoRetry()`
takes none. Pass a policy as `ClientOptions(retry_policy=...)`. `ResilientRetry`'s retry budget belongs to the
instance, and its `budget_tokens` property reads it. `AimdLimiter` takes an optional `AimdParams`; pass it as
`ClientOptions(limiter=...)`. One instance of each can serve several providers, on any event loop or thread:

```python
import asyncio
import os

from descoped_llm_client import (
    AimdLimiter,
    AimdParams,
    ClientOptions,
    LlmRequest,
    Message,
    ResilientRetry,
    anthropic,
    openai,
)


async def main() -> None:
    options = ClientOptions(
        retry_policy=ResilientRetry(max_retries=4, max_elapsed=60.0),
        limiter=AimdLimiter(AimdParams(initial_limit=16, max_limit=16)),
    )
    question = [Message.user("Name a prime above 100.")]
    async with (
        openai(
            os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL"),
            options=options,
        ) as gpt,
        anthropic(
            os.environ["ANTHROPIC_API_KEY"],
            base_url=os.environ.get("ANTHROPIC_BASE_URL"),
            options=options,
        ) as claude,
    ):
        replies = await asyncio.gather(
            gpt.dispatch(LlmRequest(model="gpt-6-luna", messages=question, max_tokens=64)),
            claude.dispatch(LlmRequest(model="claude-haiku-5-5", messages=question, max_tokens=64)),
        )
    for reply in replies:
        print(reply.text)


asyncio.run(main())
```

Against the local loopback test server (`tck/server`), with an `openai` session that answers `503` and then `200`,
`ResilientRetry` sends the request a second time, and this script prints this output.

```text
101
103
```

`AimdParams(max_limit=16)` alone fails with `configuration`, because `initial_limit` stays at `64`.

`RetryPolicy` and `Limiter` are `Protocol` classes, so your own policy or limiter needs no base class. A policy's
`decide(context)` is synchronous and returns `RetryDecisionStop()` or `RetryDecisionRetry(delay_ms=..., source=...)`,
with a `RetrySource`. Add `on_success(info)` only when the policy keeps state across calls. A limiter's
`acquire(info, cancel)` is a coroutine that returns a `Permit`, whose `release(outcome)` is synchronous.

## Cancellation

See [Cancellation](cancellation.md) for cancellation checkpoints and tie-breaking rules.

`CancellationToken` is backed by `asyncio.Event` and a `threading.Lock`, so calling `token.cancel()` from another
thread is safe and raises `LlmProviderError` (`kind == "cancelled"`). Native `asyncio.CancelledError` aborts in-flight
I/O and propagates verbatim, so `asyncio.timeout`, `asyncio.wait_for`, and `asyncio.TaskGroup` follow Python 3.11+
structured concurrency rules.

```python
import asyncio
import os
import threading

from descoped_llm_client import CancellationToken, LlmProviderError, LlmRequest, Message, openai


async def cancel_with_token(api_key: str, base_url: str | None) -> None:
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Cancel me")],
        max_tokens=32,
    )
    token = CancellationToken()
    timer = threading.Timer(0.08, token.cancel)
    timer.start()
    try:
        async with openai(api_key, base_url=base_url) as provider:
            try:
                await provider.dispatch(request, cancel=token)
            except LlmProviderError as err:
                print("token:", err.kind)
    finally:
        timer.cancel()


async def cancel_with_timeout(api_key: str, base_url: str | None) -> None:
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Cancel me")],
        max_tokens=32,
    )
    async with openai(api_key, base_url=base_url) as provider:
        try:
            async with asyncio.timeout(0.08):
                await provider.dispatch(request)
        except TimeoutError:
            print("timeout: asyncio.timeout fired")


async def main() -> None:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL")
    await cancel_with_token(api_key, base_url)
    await cancel_with_timeout(api_key, base_url)


if __name__ == "__main__":
    asyncio.run(main())
```

Against a slow loopback `tck/server` session, the thread timer and `asyncio.timeout` print this output.

```text
token: cancelled
timeout: asyncio.timeout fired
```

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event fields, ordering, and digest rules.

`LlmObserver` is a `@runtime_checkable` `Protocol` with synchronous `on_attempt_end(event)` and `on_call_end(event)`
methods. Pass an observer via `ClientOptions(observer=...)` on `create_provider` or a direct factory, and call
`event.to_json()` for JSON-safe dictionaries. Subclasses of `Exception` raised inside callbacks are suppressed while
`asyncio.CancelledError` still propagates.

Wrap a live provider in `RecordingProvider(inner)`, call `recorder.into_cassette(scenario)` to export an `LlmCassette`,
and serialize it with `cassette.to_dict()`. Load cassettes back with `LlmCassette.from_dict` and
`ReplayProvider.from_cassette`.

```python
import asyncio
import json
import os
from typing import Any

from descoped_llm_client import (
    AttemptEndEvent,
    CallEndEvent,
    ClientOptions,
    LlmCassette,
    LlmRequest,
    Message,
    ProviderKind,
    RateLimitRetry,
    RecordingProvider,
    ReplayProvider,
    openai,
)


class JsonObserver:
    def __init__(self) -> None:
        self.attempts: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.attempts.append(event.to_json())

    def on_call_end(self, event: CallEndEvent) -> None:
        self.calls.append(event.to_json())


async def run_observer_and_cassette(api_key: str, base_url: str | None) -> None:
    observer = JsonObserver()
    options = ClientOptions(retry_policy=RateLimitRetry(backoff_base=0.0), observer=observer)
    request = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.user("Ping")],
        max_tokens=32,
    )

    recorder = RecordingProvider(openai(api_key, base_url=base_url, options=options))
    async with recorder:
        recorded = await recorder.dispatch(request)

    cassette = recorder.into_cassette("retry-demo")
    reloaded = LlmCassette.from_dict(cassette.to_dict())
    async with ReplayProvider.from_cassette(ProviderKind.OPENAI, reloaded) as replayer:
        replayed = await replayer.dispatch(request)

    assert replayed == recorded
    print("attempts:", json.dumps(observer.attempts))
    print("calls:", json.dumps(observer.calls))
    print("replayed:", replayed.text)


if __name__ == "__main__":
    asyncio.run(
        run_observer_and_cassette(os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_BASE_URL"))
    )
```

Against a loopback `tck/server` session replying `429` with `Retry-After: 0` and then `200`, this script prints this
output (`duration_ms` varies per run).

```text
attempts: [{"call_id": 1, "operation": "dispatch", "attempt": 1, "duration_ms": 1, "safe_headers": {"retry-after": "0"}, "http_status": 429, "retry": {"delay_ms": 0, "source": "retry_after"}}, {"call_id": 1, "operation": "dispatch", "attempt": 2, "duration_ms": 1, "safe_headers": {}, "http_status": 200}]
calls: [{"call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "outcome": "ok", "duration_ms": 3, "attempts": 2, "model": "gpt-6.2-sol", "usage": {"input_tokens": 3, "output_tokens": 2, "cached_tokens": 0}}]
replayed: Pong
```

## Next

- [Names across languages](names.md) lists the main type, factory, option, and error names across all six languages.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.

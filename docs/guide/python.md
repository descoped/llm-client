---
title: Python
description: >-
  Python 3.11 idioms and runnable examples for providers, requests, tools, media endpoints, streaming, errors, retries,
  limiters, cancellation, and observers.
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
respect `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, and `SSL_CERT_DIR`. Loopback `http://` calls always
connect directly and bypass proxies.

## Provider lifecycle

See [Providers](providers.md), [Credentials](credentials.md), [Secrets](secrets.md), and
[Retries and timeouts](retries-and-timeouts.md) for wire protocols, credential rules, redaction, and timeout defaults.

Direct factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`, `openrouter`, and `system_one`) take `base_url` and
`options` as keyword arguments. `openai_compatible` takes `base_url` first and `azure_openai` takes `endpoint` first;
both take `options` as a keyword argument.

Close every provider with `async with` or `await provider.aclose()`. Closing zeroes the provider's owned secret
`bytearray` and makes later calls raise `LlmProviderError` (`kind == "configuration"`). Requests already sent run to
completion, and the `httpx.AsyncClient` closes after the last one. See [Closing a
provider](providers.md#closing-a-provider).

A provider and its streams are bound to the event loop of its first call, so create one provider in each `asyncio.run`.
A call from another loop raises `LlmProviderError` (`kind == "configuration"`), while `aclose()` works from any loop.

For profile-driven construction, pass a `ProviderProfile` and a `ProviderCredential` (`ApiKeyCredential`,
`OauthBearerCredential`, or `GcpAdcCredential`) to `create_provider`. Wrap credentials in `with` or call `cred.close()`
after `create_provider` clones its own copy.

`ClientOptions` is a frozen dataclass whose durations are `float` seconds (`connect_timeout`, `unary_deadline`,
`awaiting_response`, and `stream_idle`). `retry_policy` defaults to `RateLimitRetry()` and `limiter` to `None`. The
policies and `AimdParams` also accept durations as `float` seconds, while `RetryContext`, `RetryDecisionRetry`, and
`AttemptOutcome` carry integer milliseconds.

`provider.chat()` returns `Chat | None`: a `Chat` for every adapter except `system_one`. See [Providers](providers.md).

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
        chat = provider.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")
        reply = await chat.dispatch(request)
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
        chat = provider.chat()
        assert chat is not None
        reply = await chat.dispatch(request)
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

Observed output against `tck/server`:

```text
direct: Pong
profile: Pong
```

## Requests and responses

See [Requests](requests.md) and [Responses](responses.md) for request fields, message helpers, and content blocks.

`Chat.dispatch` and `Chat.dispatch_stream` accept either a frozen `LlmRequest` dataclass or a plain `Mapping[str, Any]`
validated by `LlmRequest.from_dict`. Sequence fields on `LlmRequest` and `Message` are copied into tuples on
construction. `LlmResponse` exposes `text`, `thinking`, and `tool_uses` as properties, plus `parse_json()` and
`to_assistant_message()`.

`to_dict()` serializes a request, a response, a `ModelSpec` or a `ModelInfo` to its [JSON form](responses.md#json-form),
and `from_dict` parses it. The chunk unions use the functions `streaming_chunk_to_dict`, `streaming_chunk_from_dict`,
`speech_chunk_to_dict` and `speech_chunk_from_dict`.

```python
import asyncio
from typing import Any

from descoped_llm_client import (
    CassetteEntry,
    ChatCapability,
    FinishReasonEndTurn,
    LlmCassette,
    LlmRequest,
    LlmResponse,
    Message,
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
        capabilities=frozenset({ChatCapability.STRUCTURED_OUTPUTS}),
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
        chat = provider.chat()
        reply = await chat.dispatch(request)
        data: dict[str, Any] = reply.parse_json()
        assistant_msg = reply.to_assistant_message()
        mapping_reply = await chat.dispatch(mapping_request)

    print("text:", mapping_reply.text)
    print("json:", data["city"], data["country"])
    print("replay:", assistant_msg.role.value, len(assistant_msg.content))


if __name__ == "__main__":
    asyncio.run(run_requests())
```

Observed offline output via `ReplayProvider`:

```text
text: Hello!
json: Oslo Norway
replay: assistant 1
```

## Tool use

See [Tool use](tool-use.md) for tool choice, multi-turn loops, media results, and a complete Python example.

`ToolDefinition(name, description, input_schema, strict=None, defer_loading=None)` accepts the schema as a plain
`dict`. Each `ToolChoice` variant is a distinct dataclass: `ToolChoiceAuto()`, `ToolChoiceNone()`,
`ToolChoiceRequired()`, and `ToolChoiceTool(name=...)`. `response.tool_uses` is a tuple of `ToolUseBlock` instances
whose `input` is `dict[str, Any]`. `Message.tool_result` and `Message.tool_error` accept either a `ToolUseBlock` or its
`id`. `ToolResultBlock` accepts keyword arguments `media` (a tuple of `ImageBlock` and `DocumentBlock`) and `data`
(`dict`).

When a response requests multiple tool calls, execute them concurrently with `asyncio.gather` and return an error
result for unknown tools so the model can recover. In the loop, append `await answer(response.tool_uses)` after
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

See [Provider tools](provider-tools.md) for tool semantics, provider support, options, citations, and Python examples.

Each provider tool is a frozen dataclass: `WebSearch`, `WebFetch`, `CodeExecution`, `FileSearch`, `Mcp` (with
`McpServer` entries), and `ToolSearch`. `ProviderTool` is their union, passed via `LlmRequest(provider_tools=[...])`.
Options are keyword arguments; any option left at `None` is omitted on the wire. Passing a bare `str` to a sequence
option (`allowed_domains`, `blocked_domains`, `stores`, `allowed_tools`) fails with `configuration` instead of
iterating characters. `FileSearch.filter` is a `dict` on `openai` and a `str` on `gemini`.

Provider-executed tool events arrive as `ProviderToolBlock` items carrying `provider` and `data` (`dict`). Each
`TextBlock` exposes `citations` (`tuple[Citation, ...]`), and `response.container_id` supplies the container ID for
follow-up `CodeExecution(container=...)` calls.

`McpServer.authorization` accepts an `OauthBearerCredential`; the caller retains ownership and keeps it open with
`with` until the call completes:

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
            chat = provider.chat()
            assert chat is not None
            reply = await chat.dispatch(request)
    print(reply.text)


asyncio.run(main())
```

Observed output against `tck/server` (verifying the MCP authorization header and returning a text block):

```text
You have two open tickets.
```

## Computer use

See [Computer use](computer-use.md) for supported environments, provider action schemas, result payloads, safety
acknowledgements, and a complete Python example.

Enable computer use with `LlmRequest(computer_use=ComputerUse(environment=ComputerEnvironment.BROWSER))`.
`ComputerEnvironment` is a `StrEnum` (`BROWSER`, `MOBILE`, `DESKTOP`), and `excluded_actions` accepts a sequence of
provider action names. Actions arrive as `ToolUseBlock` entries in `response.tool_uses`; `call.toolset` distinguishes
them from custom tool calls (it is `None` on `gemini`). Return screenshots with
`ToolResultBlock(tool_use_id=call.id, output="", is_error=False, media=(screenshot,))`, passing provider-specific
fields such as safety acknowledgements in `data` (`dict`).

## Reasoning

See [Reasoning](reasoning.md) for effort mapping, thinking blocks, multi-turn replay, and a complete Python example.

`ReasoningEffort` is a `StrEnum` (`NONE`, `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH`, `MAX`), so
`ReasoningEffort("high")` parses a level from a string. Pass it via `LlmRequest(reasoning=...)`; the default `None`
omits the field. Reasoning is returned as `ThinkingBlock` (`text`, `signature`, `encrypted`, `provider`) and
`RedactedThinkingBlock` (`data`), and `response.thinking` concatenates all thinking text.

An `openai_compatible` endpoint replays thinking text only when the profile specifies a `ReasoningField`. Because the
direct factory has no `reasoning_field` parameter, construct the provider from a profile:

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

Against `tck/server` (`wire/openai-chat/reasoning-field-replayed`), this profile replays prior thinking text under the
`reasoning` field.

## Structured output

See [Structured output](structured-output.md) for the schema dialect, strict parsing, tool coercion, and a
complete Python example.

`ResponseFormatJsonSchema(name=..., schema=...)` accepts the schema as a plain `dict`; `ResponseFormatAuto()` is the
default. `response.parse_json()` returns the parsed JSON value (`Any`). `validate_dialect(schema)` returns `None` or
raises `DialectViolationError` (exposing `violation.path` and `violation.reason`); requests never run it implicitly.

`coerce_via_tool_use` returns `(ToolDefinition, ToolChoiceTool)`. `extract_coerced_response` returns the tool call's
`input` dictionary or raises `CoercionError` (separate from `LlmProviderError`). Match exhaustively on `err.detail`:

```python
import asyncio
import os
from typing import assert_never

from descoped_llm_client import (
    CoercionError,
    LlmRequest,
    MalformedOutputDetail,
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
        chat = provider.chat()
        assert chat is not None
        response = await chat.dispatch(request)

    try:
        print(extract_coerced_response(response, tool.name))
    except CoercionError as err:
        match err.detail:
            case NoToolUseBlockDetail():
                print("the model answered without the tool")
            case ToolNameMismatchDetail(found=found):
                print(f"the model called {found}")
            case MalformedOutputDetail():
                print("the provider says that the output is malformed")
            case _:
                assert_never(err.detail)


asyncio.run(main())
```

The schema uses `minimum`, which Claude rejects in a `json_schema` response format but accepts in a tool's
`input_schema`. Against `tck/server`, a `report_weather` tool call prints the first line and a plain text response
prints the second:

```text
{'city': 'Oslo', 'temp_c': 12}
the model answered without the tool
```

## Embeddings

See [Embeddings](embeddings.md) for request parameters, truncation limits, vector comparison, and a complete Python
example.

`provider.embedder()` returns an `Embedder`, or `None` when the provider does not support embeddings. Each vector is a
`list[float]`.

## Transcription

See [Transcription](transcription.md) for request parameters, supported media types, provider support, and a complete
Python example.

`provider.transcriber()` returns a `Transcriber`, or `None` when the provider does not support transcription.

## Images

See [Images](images.md) for request options, provider support, image editing, refusal handling, and a complete Python
example.

`provider.image_generator()` returns an `ImageGenerator`, or `None` when the provider does not support image
generation.

## Text-to-speech

See [Text-to-speech](speech.md) for request options, provider support, audio output formats, and a complete Python
example.

`provider.speech_generator()` returns a `SpeechGenerator`, or `None` when the provider does not support text-to-speech.

`generate_speech_stream` returns a `SpeechStream`, an async iterator yielding `SpeechAudioChunk` and `SpeechEndChunk`.
Wrap it in `async with` so early exits close the stream cleanly.

## Decisions

See [Decisions](decisions.md) for question kinds, answers, preflight validation, errors, and a complete Python example.

`provider.decider()` returns a `Decider` for `system_one`, `openrouter`, and `openai` providers, and `None` for every
other kind. `system_one(base_url=...)` without an API key constructs a provider for a keyless local server. `decide`
accepts a `DecisionRequest` or its JSON form as a mapping. Answers are frozen dataclasses (`YesNoAnswer`,
`ChoiceAnswer`, `ScoreAnswer`, `RefusedAnswer`); distinguish them with `match`. An answer field that the provider omits
is `None`.

## Streaming

See [Streaming](streaming.md) for chunk variants, `StreamAggregator`, and aggregation semantics.

Call `await chat.dispatch_stream(request)` and pass the stream to `collect_stream(stream, on_chunk)` to fold chunks
into an `LlmResponse` while always closing the stream on exit or error. The `on_chunk` callback is synchronous.

`Chat.dispatch_stream` annotates its return type as `AsyncIterator[StreamingChunk]`. At runtime, concrete HTTP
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

        chat = provider.chat()
        assert chat is not None
        stream = await chat.dispatch_stream(request)
        response = await collect_stream(stream, on_chunk)
        print("collected:", "".join(deltas), "| final:", response.text)


async def stream_manual_break(base_url: str, api_key: str) -> None:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Stream")],
        max_tokens=64,
    )
    async with openai_compatible(base_url, api_key=api_key) as provider:
        chat = provider.chat()
        assert chat is not None
        stream = await chat.dispatch_stream(request)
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

Observed output against `tck/server`:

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
        case RateLimitedErrorDetail(retry_after_seconds=wait, message=message):
            return f"rate limited (retry_after={wait}): {message}"
        case TransientErrorDetail(status=status):
            return f"transient, status {status}"
        case UpstreamTimeoutErrorDetail(phase=phase):
            return f"timeout during {phase.value}"
        case StatusErrorDetail(status=status, message=msg):
            return f"status {status}: {msg}"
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
        chat = provider.chat()
        assert chat is not None
        try:
            await chat.dispatch(request)
        except LlmProviderError as err:
            print("error:", describe_error(err))


if __name__ == "__main__":
    asyncio.run(run_error(os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_BASE_URL")))
```

Observed output against `tck/server` returning HTTP 400 `context_length_exceeded`:

```text
error: context exceeded for gpt-6.2-sol
```

## Retries and limiters

See [Retry policies](retries-and-timeouts.md#retry-policies) and [Limiters](limiters.md) for retry rules, retry
budgets, AIMD admission control, and a Python limiter example.

`RateLimitRetry` and `ResilientRetry` take keyword-only arguments with `float` second durations, and expose each one as
a property of the same name. `NoRetry()` takes none. `ResilientRetry.budget_tokens` returns the current retry budget,
and `AimdLimiter.params` returns its `AimdParams`.

Pass a policy via `ClientOptions(retry_policy=...)` and `AimdLimiter(AimdParams(...))` via `ClientOptions(limiter=...)`.
A single policy or limiter instance can be shared across multiple providers, event loops, and threads:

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
        gpt_chat, claude_chat = gpt.chat(), claude.chat()
        assert gpt_chat is not None and claude_chat is not None
        replies = await asyncio.gather(
            gpt_chat.dispatch(LlmRequest(model="gpt-6-luna", messages=question, max_tokens=64)),
            claude_chat.dispatch(
                LlmRequest(model="claude-haiku-5-5", messages=question, max_tokens=64)
            ),
        )
    for reply in replies:
        print(reply.text)


asyncio.run(main())
```

Observed output against `tck/server` (where `openai` returns `503` then `200`, triggering a `ResilientRetry` attempt):

```text
101
103
```

`AimdParams(max_limit=16)` alone fails with `configuration` because `initial_limit` defaults to `64`.

`RetryPolicy` and `Limiter` are `Protocol` classes, so custom implementations require no base class. Implement
synchronous `decide(context)` returning `RetryDecisionStop()` or `RetryDecisionRetry(delay_ms=..., source=...)` with a
`RetrySource`, plus `on_success(info)` when stateful. Implement async `acquire(info, cancel)` returning a `Permit` with
synchronous `release(outcome)`.

## Cancellation

See [Cancellation](cancellation.md) for cancellation checkpoints and tie-breaking rules.

`CancellationToken` is backed by `asyncio.Event` and a `threading.Lock`, so `token.cancel()` is safe to call from
another thread. The cancelled call raises `LlmProviderError` (`kind == "cancelled"`). Native `asyncio.CancelledError`
aborts in-flight I/O and propagates verbatim, so `asyncio.timeout`, `asyncio.wait_for`, and `asyncio.TaskGroup` follow
Python 3.11+ structured concurrency rules.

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
            chat = provider.chat()
            assert chat is not None
            try:
                await chat.dispatch(request, cancel=token)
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
        chat = provider.chat()
        assert chat is not None
        try:
            async with asyncio.timeout(0.08):
                await chat.dispatch(request)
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

Observed output against a slow `tck/server` session:

```text
token: cancelled
timeout: asyncio.timeout fired
```

## Certificates and trace context

See [Trust anchors and mutual TLS](providers.md#certificates-of-one-provider) and
[Trace context propagation](observer.md#trace-context-propagation) for validation rules and header semantics.

The examples on those pages are in Python. `ClientIdentity` is a context manager. `trace_context` is a synchronous
function that runs in the calling task, so `ContextVar` values are visible. If it is a coroutine function, the trace
headers are omitted.

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event fields, ordering, and digest rules.

`LlmObserver` is a `@runtime_checkable` `Protocol` with synchronous `on_attempt_end(event)` and `on_call_end(event)`
methods. Pass an observer via `ClientOptions(observer=...)` on `create_provider` or a direct factory, and call
`event.to_json()` for JSON-safe dictionaries. Subclasses of `Exception` raised inside callbacks are suppressed while
`asyncio.CancelledError` still propagates.

Wrap a live provider in `RecordingProvider(inner)`; its chat records each successful unary `dispatch`. Call
`recorder.into_cassette(scenario)` to export an `LlmCassette` and serialize it with `cassette.to_dict()`. Load cassettes
back with `LlmCassette.from_dict` and `ReplayProvider.from_cassette`, whose `chat()` always returns a `Chat`.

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
        chat = recorder.chat()
        assert chat is not None
        recorded = await chat.dispatch(request)

    cassette = recorder.into_cassette("retry-demo")
    reloaded = LlmCassette.from_dict(cassette.to_dict())
    async with ReplayProvider.from_cassette(ProviderKind.OPENAI, reloaded) as replayer:
        replayed = await replayer.chat().dispatch(request)

    assert replayed == recorded
    print("attempts:", json.dumps(observer.attempts))
    print("calls:", json.dumps(observer.calls))
    print("replayed:", replayed.text)


if __name__ == "__main__":
    asyncio.run(
        run_observer_and_cassette(os.environ["OPENAI_API_KEY"], os.environ.get("OPENAI_BASE_URL"))
    )
```

Observed output against `tck/server` returning `429` (`Retry-After: 0`) then `200` (`duration_ms` varies per run):

```text
attempts: [{"call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "attempt": 1, "duration_ms": 14, "safe_headers": {"retry-after": "0"}, "model": "gpt-6.2-sol", "http_status": 429, "retry": {"delay_ms": 0, "source": "retry_after"}}, {"call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "attempt": 2, "duration_ms": 1, "safe_headers": {}, "model": "gpt-6.2-sol", "http_status": 200}]
calls: [{"call_id": 1, "operation": "dispatch", "provider": "openai", "provider_kind": "openai", "outcome": "ok", "duration_ms": 17, "attempts": 2, "model": "gpt-6.2-sol", "usage": {"input_tokens": 3, "output_tokens": 2}}]
replayed: Pong
```

## Next

- [Names across languages](names.md) lists the main type, factory, option, and error names across all six languages.
- [Getting started](getting-started.md) covers installing the package in every language and running a first call.

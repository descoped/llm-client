---
title: Python
description: >-
  Python 3.11 idioms and runnable examples for providers, requests, streaming, errors, cancellation and observers.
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

See [Requests](requests.md), [Responses](responses.md), and [Structured output](structured-output.md) for request
fields, message helpers, content blocks, and JSON schema rules.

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

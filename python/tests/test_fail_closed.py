"""Python-only fail-closed behaviour the declarative TCK cannot express.

Native asyncio cancellation, pickling, connection-pool concurrency, closing a provider in the middle
of a retry wait, and values (a lone surrogate, NaN) that no portable JSON fixture can carry.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import pickle
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest

from descoped_llm_client import (
    AggregatorError,
    ApiKeyCredential,
    CancellationToken,
    Chat,
    ClientOptions,
    CoercionError,
    DialectViolation,
    DialectViolationError,
    LlmProviderError,
    LlmRequest,
    Message,
    ModelRouteError,
    ProfileError,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    Role,
    Sampling,
    SseParseError,
    ToolUseBlock,
    UpstreamTimeoutPhase,
    create_provider,
    openai_compatible,
    request_digest,
)
from descoped_llm_client.egress import cancel_or
from descoped_llm_client.error import (
    ConfigurationErrorDetail,
    InvalidToolArgsDetail,
    ToolNameMismatchDetail,
)
from descoped_llm_client.sse import LineTooLongDetail


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


_OK_BODY = json.dumps(
    {
        "model": "m",
        "choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
).encode()

Responder = Callable[[int], Awaitable[tuple[int, dict[str, str], bytes]]]


@asynccontextmanager
async def _loopback(respond: Responder) -> AsyncGenerator[tuple[str, list[int]]]:
    """Minimal keep-alive HTTP/1.1 server on this event loop; ``respond(n)`` answers request n."""
    seen: list[int] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = 0
                for line in head.split(b"\r\n"):
                    name, _, value = line.partition(b":")
                    if name.strip().lower() == b"content-length":
                        length = int(value)
                await reader.readexactly(length)
                n = len(seen)
                seen.append(n)
                status, headers, body = await respond(n)
                lines = [f"HTTP/1.1 {status} X", f"content-length: {len(body)}"]
                lines += [f"{k}: {v}" for k, v in headers.items()]
                writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    # Above asyncio's default backlog of 100: a test opens 101 connections at once, and a full
    # listen queue refuses the rest while the accept loop catches up.
    server = await asyncio.start_server(handle, "127.0.0.1", 0, backlog=256)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", seen
    finally:
        server.close()


def _request(text: str = "hi", **kwargs: Any) -> LlmRequest:
    return LlmRequest(model="m", messages=(Message.user(text),), max_tokens=16, **kwargs)


# --- Errors survive pickle and copy (ProcessPoolExecutor, multiprocessing, deepcopy) ---


@pytest.mark.parametrize(
    "error",
    [
        LlmProviderError.cancelled(),
        LlmProviderError.configuration("bad request"),
        LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.REQUEST_DEADLINE),
        LlmProviderError.http("All connection attempts failed"),
        ProfileError.unknown_field("extra"),
        ModelRouteError.ambiguous_provider("m", ("a", "b")),
        AggregatorError(InvalidToolArgsDetail("not JSON")),
        CoercionError(ToolNameMismatchDetail(expected="a", found="b")),
        DialectViolationError(DialectViolation(path="/x", reason="no")),
        SseParseError(LineTooLongDetail()),
    ],
    ids=lambda e: type(e).__name__,
)
def test_errors_round_trip_through_pickle_and_copy(error: Exception) -> None:
    # Only errors this test builds itself are unpickled.
    for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
        assert type(clone) is type(error)
        assert str(clone) == str(error)
        assert vars(clone) == vars(error)  # the typed detail (or violation) survives


# --- A native cancel is never swallowed by the CancellationToken race ---


async def test_native_cancel_is_never_swallowed_by_the_token_race() -> None:
    async def work() -> int:
        await asyncio.sleep(0)
        return 1

    async def call() -> int:
        return await cancel_or(CancellationToken(), work())

    for steps in range(12):
        task = asyncio.create_task(call())
        for _ in range(steps):
            await asyncio.sleep(0)
        if task.done():
            continue
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_native_cancel_during_the_token_drain_stays_a_native_cancel() -> None:
    async def work() -> int:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            # In-flight I/O takes a few loop steps to unwind, as an httpx send does.
            for _ in range(3):
                await asyncio.sleep(0)
            raise
        return 1

    for steps in range(8):
        token = CancellationToken()
        task = asyncio.create_task(cancel_or(token, work()))
        await asyncio.sleep(0)
        token.cancel()
        for _ in range(steps):
            await asyncio.sleep(0)
        if task.done():
            with pytest.raises(LlmProviderError):
                task.result()
            continue
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


# --- No hidden client-side connection cap ---


async def test_concurrent_calls_past_one_hundred_are_all_sent() -> None:
    async def respond(_n: int) -> tuple[int, dict[str, str], bytes]:
        await asyncio.sleep(1.0)
        return 200, {"content-type": "application/json"}, _OK_BODY

    async with _loopback(respond) as (base, seen):
        provider = openai_compatible(base, options=ClientOptions(connect_timeout=0.5))
        async with provider:
            results = await asyncio.gather(
                *(_chat(provider).dispatch(_request()) for _ in range(101)), return_exceptions=True
            )
    failures = [r for r in results if isinstance(r, BaseException)]
    assert failures == []
    assert len(seen) == 101


# --- A request that cannot be encoded is refused as configuration, before any network call ---

_LONE_SURROGATE = json.loads('"hi \\ud83d"')


def _tool_turn(tool_input: dict[str, Any], output: str, *, error: bool = False) -> LlmRequest:
    call = ToolUseBlock(id="t1", name="f", input=tool_input)
    result = Message.tool_error(call, output) if error else Message.tool_result(call, output)
    return LlmRequest(
        model="m",
        messages=(Message.user("hi"), Message(role=Role.ASSISTANT, content=(call,)), result),
        max_tokens=16,
    )


@pytest.mark.parametrize(
    "request_",
    [
        _request(_LONE_SURROGATE),
        _request(sampling=Sampling(temperature=math.nan)),
        LlmRequest(
            model="m",
            messages=(
                Message.user("hi"),
                Message(
                    role=Role.ASSISTANT,
                    content=(ToolUseBlock(id="t1", name="f", input={"when": object()}),),
                ),
                Message.tool_result("t1", "done"),
            ),
            max_tokens=16,
        ),
        _tool_turn({"city": _LONE_SURROGATE}, "done"),
        _tool_turn({"city": "Oslo"}, _LONE_SURROGATE, error=True),
    ],
    ids=[
        "lone-surrogate",
        "nan-temperature",
        "non-json-tool-input",
        "lone-surrogate-tool-input",
        "lone-surrogate-tool-error-output",
    ],
)
async def test_unencodable_request_is_refused_as_configuration(request_: LlmRequest) -> None:
    async def respond(_n: int) -> tuple[int, dict[str, str], bytes]:
        return 200, {"content-type": "application/json"}, _OK_BODY

    async with _loopback(respond) as (base, seen):
        provider = openai_compatible(base)
        async with provider:
            with pytest.raises(LlmProviderError) as info:
                await _chat(provider).dispatch(request_)
            assert isinstance(info.value.detail, ConfigurationErrorDetail)
            with pytest.raises(LlmProviderError) as info:
                await _chat(provider).dispatch_stream(request_)
            assert isinstance(info.value.detail, ConfigurationErrorDetail)
    assert seen == []


@pytest.mark.parametrize("base_url", ["https://[v1.x]", "https://xn--a.com"])
async def test_unusable_request_url_is_refused_as_configuration(base_url: str) -> None:
    provider = openai_compatible(base_url, api_key="sk-local")
    request = _request()
    async with provider:
        with pytest.raises(LlmProviderError) as info:
            await _chat(provider).dispatch(request)
        assert isinstance(info.value.detail, ConfigurationErrorDetail)
        assert "example" not in str(info.value)
        with pytest.raises(LlmProviderError) as info:
            await _chat(provider).dispatch_stream(request)
        assert isinstance(info.value.detail, ConfigurationErrorDetail)


async def test_an_adapter_fault_while_building_the_request_is_not_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = openai_compatible("http://127.0.0.1:9")

    def broken_headers(stream: bool) -> dict[str, str]:
        raise TypeError("adapter bug")

    monkeypatch.setattr(provider, "_headers", broken_headers)
    request = _request()
    async with provider:
        with pytest.raises(TypeError, match="adapter bug"):
            await _chat(provider).dispatch(request)


def test_request_digest_refuses_a_lone_surrogate_as_internal() -> None:
    request = _request(_LONE_SURROGATE)
    with pytest.raises(LlmProviderError) as info:
        request_digest(request)
    assert info.value.kind == "internal"


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("key", ["temperature", "top_p"])
def test_request_map_refuses_non_finite_sampling(key: str, value: float) -> None:
    with pytest.raises(LlmProviderError) as info:
        Sampling.from_dict({key: value})
    assert isinstance(info.value.detail, ConfigurationErrorDetail)


# --- Closing a provider while a call waits out a 429 ---


@pytest.mark.parametrize("keyed", [False, True], ids=["keyless", "keyed"])
async def test_close_during_rate_limit_wait_is_configuration(keyed: bool) -> None:
    async def respond(_n: int) -> tuple[int, dict[str, str], bytes]:
        return 429, {"retry-after": "1"}, b"{}"

    async with _loopback(respond) as (base, _seen):
        profile = ProviderProfile.create(
            ProviderProfileParams(id="local", kind=ProviderKind.OPENAI_COMPATIBLE, base_url=base)
        )
        provider = create_provider(profile, ApiKeyCredential("sk-local") if keyed else None)
        call = asyncio.create_task(_chat(provider).dispatch(_request()))
        await asyncio.sleep(0.3)
        await provider.aclose()
        with pytest.raises(LlmProviderError) as info:
            await call
    assert isinstance(info.value.detail, ConfigurationErrorDetail)

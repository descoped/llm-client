"""The egress on a real socket: bodies, uploads, cookies, and what belongs to one event loop."""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import gzip
import json
import socket
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import contextmanager

import httpx
import pytest

from descoped_llm_client import (
    AttemptEndEvent,
    AttemptOutcome,
    CallEndEvent,
    CallInfo,
    CallOutcome,
    CancellationToken,
    Chat,
    ClientOptions,
    LlmProviderError,
    LlmRequest,
    Message,
    OpenAiChatProvider,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RecordingProvider,
    ResilientRetry,
    ToolDefinition,
    openai_compatible,
    request_digest,
)
from descoped_llm_client.egress import (
    HttpEgress,
    PermitGuard,
    ResponseStream,
    StreamHead,
    cancel_or,
)
from descoped_llm_client.observed import ObservedStream

ANSWER = json.dumps(
    {
        "model": "m",
        "choices": [
            {"message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"},
        ],
    }
).encode()
FIRST_CHUNK = b'data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
REQUEST = LlmRequest(model="m", messages=[Message.user("ping")], max_tokens=16)


def _read_request(conn: socket.socket, pace: Callable[[], None] = lambda: None) -> bytes:
    """The head of the next request, with its body read in pieces; empty once the peer closed."""
    data = b""
    while b"\r\n\r\n" not in data:
        piece = conn.recv(65_536)
        if not piece:
            return b""
        data += piece
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1])
    received = len(body)
    while received < length:
        pace()
        piece = conn.recv(262_144)
        if not piece:
            return b""
        received += len(piece)
    return head


@contextmanager
def _server(handle: Callable[[socket.socket], None]) -> Generator[str]:
    """A loopback server that gives each connection to ``handle`` in a thread of its own."""
    listener = socket.create_server(("127.0.0.1", 0))

    def run(conn: socket.socket) -> None:
        with conn:
            try:
                handle(conn)
            except OSError:
                return

    def accept() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=run, args=(conn,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        listener.close()


def _answer(conn: socket.socket, body: bytes = ANSWER, extra: str = "") -> None:
    head = f"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n{extra}"
    conn.sendall(f"{head}content-length: {len(body)}\r\n\r\n".encode() + body)


def _keep_alive(conn: socket.socket) -> None:
    while _read_request(conn):
        _answer(conn)


def _open_stream(conn: socket.socket) -> None:
    """One chunk, then silence until the client closes the connection."""
    if _read_request(conn):
        conn.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n" + FIRST_CHUNK)
        while conn.recv(1024):
            pass


class _Places:
    """A limiter that admits every attempt and counts the places held."""

    def __init__(self) -> None:
        self.held = 0

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> _Places:
        self.held += 1
        return self

    def release(self, outcome: AttemptOutcome) -> None:
        self.held -= 1


def _chat(provider: Provider) -> Chat:
    chat = provider.chat()
    assert chat is not None
    return chat


def _client_of(provider: Provider) -> httpx.AsyncClient:
    assert isinstance(provider, OpenAiChatProvider)
    return provider._egress._client


async def _stream(provider: Provider) -> ResponseStream:
    stream = await _chat(provider).dispatch_stream(REQUEST)
    assert isinstance(stream, ResponseStream)
    return stream


# In a process of its own, so that the peak is this call's: ru_maxrss never goes down.
_PEAK_MEMORY = """
import asyncio, resource, sys
from descoped_llm_client import LlmProviderError, LlmRequest, Message, openai_compatible

async def main() -> None:
    async with openai_compatible(sys.argv[1]) as provider:
        request = LlmRequest(model="m", messages=[Message.user("ping")], max_tokens=16)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        try:
            await provider.chat().dispatch(request)
        except LlmProviderError as err:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
            print(err.kind, peak if sys.platform == "darwin" else peak * 1024)

asyncio.run(main())
"""


@pytest.mark.parametrize(("status", "kind"), [(200, "parse"), (400, "status")])
def test_a_doubly_compressed_body_is_never_inflated(status: int, kind: str) -> None:
    deflate = zlib.compressobj(9, zlib.DEFLATED, 31)
    zeros = bytes(1 << 20)
    inner = b"".join(deflate.compress(zeros) for _ in range(512)) + deflate.flush()
    body = gzip.compress(inner)
    assert len(body) < 100_000

    def handle(conn: socket.socket) -> None:
        _read_request(conn)
        head = f"HTTP/1.1 {status} X\r\ncontent-encoding: gzip, gzip\r\n"
        conn.sendall(f"{head}content-length: {len(body)}\r\n\r\n".encode() + body)

    with _server(handle) as url:
        done = subprocess.run(
            [sys.executable, "-c", _PEAK_MEMORY, url], capture_output=True, text=True, timeout=60
        )
    got, peak = done.stdout.split()
    assert got == kind
    assert int(peak) < 32 << 20


async def test_connect_timeout_does_not_bound_the_upload() -> None:
    def handle(conn: socket.socket) -> None:
        _read_request(conn, lambda: time.sleep(0.02))
        _answer(conn)

    request = LlmRequest(model="m", messages=[Message.user("a" * 12_000_000)], max_tokens=16)
    options = ClientOptions(connect_timeout=0.3, unary_deadline=60.0)
    with _server(handle) as url:
        async with openai_compatible(url, options=options) as provider:
            started = time.monotonic()
            response = await _chat(provider).dispatch(request)
    assert response.text == "pong"
    assert time.monotonic() - started > 0.3


async def test_the_first_x_should_retry_counts() -> None:
    requests = 0

    def handle(conn: socket.socket) -> None:
        nonlocal requests
        while _read_request(conn):
            requests += 1
            head = "HTTP/1.1 503 X\r\nx-should-retry: false\r\nx-should-retry: false\r\n"
            conn.sendall(f"{head}content-length: 0\r\n\r\n".encode())

    options = ClientOptions(retry_policy=ResilientRetry(max_retries=2, backoff_base=0))
    with _server(handle) as url:
        async with openai_compatible(url, options=options) as provider:
            chat = _chat(provider)
            with pytest.raises(LlmProviderError):
                await chat.dispatch(REQUEST)
    assert requests == 1


async def test_no_cookie_is_stored_or_sent() -> None:
    heads: list[bytes] = []

    def handle(conn: socket.socket) -> None:
        while head := _read_request(conn):
            heads.append(head.lower())
            _answer(conn, extra="set-cookie: a=1; Path=/\r\nset-cookie: b=2\r\n")

    with _server(handle) as url:
        async with openai_compatible(url) as provider:
            for _ in range(2):
                await _chat(provider).dispatch(REQUEST)
    assert len(heads) == 2
    assert not any(b"\r\ncookie:" in head for head in heads)


def test_a_token_shared_by_event_loops_wakes_a_waiter_in_each() -> None:
    token = CancellationToken()
    waiting = threading.Barrier(4)
    ended: list[tuple[str, float]] = []

    async def wait() -> None:
        asyncio.get_running_loop().call_later(0.05, waiting.wait)
        try:
            await cancel_or(token, asyncio.sleep(3.0))
        except LlmProviderError as err:
            ended.append((err.kind, time.monotonic()))

    threads = [threading.Thread(target=asyncio.run, args=(wait(),)) for _ in range(3)]
    for thread in threads:
        thread.start()
    waiting.wait()
    cancelled_at = time.monotonic()
    token.cancel()
    for thread in threads:
        thread.join()
    assert [kind for kind, _ in ended] == ["cancelled"] * 3
    assert all(at - cancelled_at < 1.0 for _, at in ended)


def test_a_token_keeps_nothing_of_a_closed_event_loop() -> None:
    token = CancellationToken()

    async def wait() -> None:
        waiting = token.wait()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(waiting, 0.001)

    for _ in range(3):
        asyncio.run(wait())
    assert len(token._events) == 1
    token.cancel()
    asyncio.run(token.wait())


def test_a_provider_is_refused_on_a_second_event_loop() -> None:
    requests: list[bytes] = []

    def handle(conn: socket.socket) -> None:
        while head := _read_request(conn):
            requests.append(head)
            _answer(conn)

    limiter = _Places()
    with _server(handle) as url:
        provider = openai_compatible(url, options=ClientOptions(limiter=limiter))
        chat = _chat(provider)
        assert asyncio.run(chat.dispatch(REQUEST)).text == "pong"
        for _ in range(2):
            call = chat.dispatch(REQUEST)
            with pytest.raises(LlmProviderError, match="event loop") as info:
                asyncio.run(call)
            assert info.value.kind == "configuration"
        assert len(requests) == 1
        asyncio.run(provider.aclose())
        call = chat.dispatch(REQUEST)
        with pytest.raises(LlmProviderError, match="closed"):
            asyncio.run(call)

    assert limiter.held == 0


def test_closing_from_another_event_loop_closes_the_connection_on_its_own() -> None:
    gone = threading.Event()

    def handle(conn: socket.socket) -> None:
        _keep_alive(conn)
        gone.set()

    with _server(handle) as url:
        provider = openai_compatible(url, api_key="sk-test")
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        try:
            call = asyncio.run_coroutine_threadsafe(_chat(provider).dispatch(REQUEST), loop)
            assert call.result(5).text == "pong"
            asyncio.run(provider.aclose())
            assert gone.wait(5)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()


@pytest.mark.parametrize("loop_runs", [True, False])
def test_a_stream_is_refused_on_a_second_event_loop_and_closes_from_it(loop_runs: bool) -> None:
    limiter = _Places()
    with _server(_open_stream) as url:
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        provider = openai_compatible(url, options=ClientOptions(limiter=limiter))
        stream = asyncio.run_coroutine_threadsafe(_stream(provider), loop).result(5)
        if not loop_runs:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()

        async def elsewhere() -> None:
            with pytest.raises(LlmProviderError, match="event loop") as info:
                await anext(stream)
            assert info.value.kind == "configuration"
            assert limiter.held == 1
            await stream.aclose()
            with pytest.raises(StopAsyncIteration):
                await anext(stream)

        asyncio.run(elsewhere())
        assert limiter.held == 0
        if loop_runs:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()


async def test_closing_a_stream_ends_a_read_waiting_in_another_task() -> None:
    limiter = _Places()
    with _server(_open_stream) as url:
        async with openai_compatible(url, options=ClientOptions(limiter=limiter)) as provider:
            stream = await _stream(provider)

            async def read() -> list[str]:
                return [chunk.kind async for chunk in stream]

            reader = asyncio.create_task(read())
            await asyncio.sleep(0.1)
            await stream.aclose()
            with pytest.raises(LlmProviderError) as info:
                await asyncio.wait_for(reader, 2)
            assert info.value.kind == "cancelled"
            assert limiter.held == 0
            # Closed, it has nothing more to give.
            assert [chunk async for chunk in stream] == []


async def test_a_read_that_gets_a_chunk_after_the_close_ends_the_decoder_too() -> None:
    ready = asyncio.Event()
    ended = False

    async def chunks() -> AsyncGenerator[str]:
        nonlocal ended
        try:
            await ready.wait()
            yield "a"
        finally:
            ended = True

    profile = ProviderProfile.create(ProviderProfileParams(id="p", kind=ProviderKind.OPENAI))
    egress = HttpEgress(ClientOptions(), profile, None)
    head = StreamHead(httpx.Response(200), PermitGuard(None), egress._enter(None))
    stream = ResponseStream(head, chunks())
    reader = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)
    await stream.aclose()
    ready.set()
    with pytest.raises(LlmProviderError) as info:
        await reader
    assert info.value.kind == "cancelled"
    assert ended
    await egress.aclose()


async def test_a_recorder_digests_the_request_as_it_was_when_the_call_began() -> None:
    schema = {"type": "object", "properties": {}}
    tool = ToolDefinition(name="t", description="d", input_schema=schema)
    request = dataclasses.replace(REQUEST, tools=[tool])
    digest = request_digest(request)

    def handle(conn: socket.socket) -> None:
        if _read_request(conn):
            request.tools[0].input_schema["title"] = "changed"
            _answer(conn)

    with _server(handle) as url:
        async with RecordingProvider(openai_compatible(url)) as recorder:
            await _chat(recorder).dispatch(request)
            assert request_digest(request) != digest
            assert [entry.request_digest for entry in recorder.into_cassette("s").entries] == [
                digest
            ]


class _Outcomes:
    def __init__(self) -> None:
        self.ended: list[CallOutcome] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        pass

    def on_call_end(self, event: CallEndEvent) -> None:
        self.ended.append(event.outcome)


async def test_a_read_that_starts_while_the_stream_closes_leaves_the_call_abandoned() -> None:
    def handle(conn: socket.socket) -> None:
        _read_request(conn)
        conn.sendall(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
            + FIRST_CHUNK
        )
        conn.recv(1)  # Silent until the client closes the connection.

    observer = _Outcomes()
    with _server(handle) as base_url:
        async with openai_compatible(
            base_url, options=ClientOptions(observer=observer)
        ) as provider:
            chat = provider.chat()
            assert chat is not None
            stream = await chat.dispatch_stream(REQUEST)
            assert isinstance(stream, ObservedStream)
            async for chunk in stream:
                if chunk.kind == "text_delta":
                    break
            _, read = await asyncio.gather(stream.aclose(), anext(stream), return_exceptions=True)
    assert isinstance(read, StopAsyncIteration)
    assert observer.ended == [CallOutcome.ABANDONED]


@contextmanager
def _open_streams() -> Generator[tuple[str, threading.Semaphore]]:
    """A server of streams that send one chunk and stay open; the semaphore counts the
    connections the client has closed."""
    gone = threading.Semaphore(0)

    def handle(conn: socket.socket) -> None:
        try:
            _open_stream(conn)
        finally:
            gone.release()

    with _server(handle) as url:
        yield url, gone


async def _is_gone(gone: threading.Semaphore) -> bool:
    return await asyncio.to_thread(gone.acquire, timeout=5)


@pytest.mark.parametrize("other_loop", [False, True])
async def test_the_client_closes_when_the_last_call_of_a_closed_provider_ends(
    other_loop: bool,
) -> None:
    with _open_streams() as (url, gone):
        provider = openai_compatible(url)
        first, second = await _stream(provider), await _stream(provider)
        client = _client_of(provider)
        if other_loop:
            await asyncio.to_thread(asyncio.run, provider.aclose())
        else:
            await provider.aclose()
        await provider.aclose()
        assert (await anext(first)).kind == "model_id"
        await first.aclose()
        assert await _is_gone(gone)
        assert not client.is_closed
        assert (await anext(second)).kind == "model_id"
        await second.aclose()
        assert client.is_closed
        assert await _is_gone(gone)


async def test_a_call_cancelled_natively_after_the_close_closes_the_client() -> None:
    asked = asyncio.Event()
    loop = asyncio.get_running_loop()
    gone = threading.Semaphore(0)

    def handle(conn: socket.socket) -> None:
        if _read_request(conn):
            loop.call_soon_threadsafe(asked.set)
            while conn.recv(1024):
                pass
            gone.release()

    with _server(handle) as url:
        provider = openai_compatible(url)
        client = _client_of(provider)
        call = asyncio.create_task(_chat(provider).dispatch(REQUEST))
        await asked.wait()
        await provider.aclose()
        assert not client.is_closed
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert client.is_closed
        assert await _is_gone(gone)


async def test_a_forgotten_stream_of_a_closed_provider_closes_the_client() -> None:
    with _open_streams() as (url, gone):
        provider = openai_compatible(url)
        stream = await _stream(provider)
        client = _client_of(provider)
        await provider.aclose()
        assert not client.is_closed
        del stream
        gc.collect()
        assert await _is_gone(gone)
        assert client.is_closed


async def test_a_stream_dropped_before_its_first_read_closes_its_connection() -> None:
    ended: list[str] = []

    class Observer:
        def on_attempt_end(self, event: AttemptEndEvent) -> None:
            pass

        def on_call_end(self, event: CallEndEvent) -> None:
            ended.append(event.outcome)

    options = ClientOptions(observer=Observer())
    with _open_streams() as (url, gone):
        async with openai_compatible(url, options=options) as provider:
            await _chat(provider).dispatch_stream(REQUEST)
            gc.collect()
            assert await _is_gone(gone)
        assert ended == []


@pytest.mark.parametrize("location", ["mailto:x", "https://gateway.example.com:port/login"])
async def test_a_redirect_is_a_status_whatever_its_address(location: str) -> None:
    def redirect(conn: socket.socket) -> None:
        if _read_request(conn):
            head = f"HTTP/1.1 302 Found\r\nlocation: {location}\r\ncontent-length: 0\r\n\r\n"
            conn.sendall(head.encode())

    with _server(redirect) as base_url:
        async with openai_compatible(base_url) as provider:
            chat = _chat(provider)
            with pytest.raises(LlmProviderError) as caught:
                await chat.dispatch(REQUEST)
    assert caught.value.kind == "status"

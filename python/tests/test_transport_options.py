"""Trust anchors, client identity and trace context (spec §6.6, §6.7): what the shared cases cannot
say."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import pathlib
import socket
import ssl
import tempfile
import threading
import warnings
from collections.abc import AsyncGenerator, Callable
from contextvars import ContextVar
from typing import Any

import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    AttemptOutcome,
    CallInfo,
    CancellationToken,
    Chat,
    ClientIdentity,
    ClientOptions,
    LlmProviderError,
    LlmRequest,
    Message,
    OpenAiChatProvider,
    Permit,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RateLimitRetry,
    TraceContext,
    collect_stream,
    openai_compatible,
    tls,
)

_TLS_DIR = pathlib.Path(__file__).resolve().parents[2] / "tck" / "tls"
_ANSWER = json.dumps(
    {
        "id": "c",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello"},
            }
        ],
    }
)
_STREAM = (
    'data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"hello"},'
    '"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
)
_TRACE = TraceContext("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", "a=1")


def _pem(name: str) -> str:
    return (_TLS_DIR / name).read_text(encoding="utf-8")


def _identity() -> ClientIdentity:
    return ClientIdentity(_pem("client-ec.pem"), _pem("client-ec.pkcs8.key"))


def _http(status: str, body: str, content_type: str = "application/json") -> bytes:
    head = f"HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {len(body)}"
    return f"{head}\r\nconnection: close\r\n\r\n{body}".encode()


class _Server:
    """A server on loopback that gives its answers in order, the last one again and again, and
    keeps what each request had: its headers and the name in the client's certificate."""

    def __init__(self, answers: list[bytes], tls_context: ssl.SSLContext | None) -> None:
        self._answers = answers
        self._tls = tls_context
        self.headers: list[dict[str, str]] = []
        self.client_names: list[str | None] = []
        self.base_url = ""

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            head = (await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")[1:-2]
            headers = {k.lower(): v.strip() for k, _, v in (line.partition(":") for line in head)}
            await reader.readexactly(int(headers.get("content-length", "0")))
            self.headers.append(headers)
            subject = (writer.get_extra_info("peercert") or {}).get("subject", ())
            self.client_names.append(next((v for ((_, v),) in subject), None))
            answers = self._answers
            writer.write(answers.pop(0) if len(answers) > 1 else answers[0])
            await writer.drain()
        writer.close()

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncGenerator[_Server, None]:
        server = await asyncio.start_server(self._serve, "127.0.0.1", 0, ssl=self._tls)
        scheme = "http" if self._tls is None else "https"
        self.base_url = f"{scheme}://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            yield self
        finally:
            server.close()


def _plain_server(*answers: bytes) -> _Server:
    return _Server(list(answers) or [_http("200 OK", _ANSWER)], None)


def _server_context(*, client_certificate: bool) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(_TLS_DIR / "server.pem", _TLS_DIR / "server.key")
    if client_certificate:
        context.load_verify_locations(_TLS_DIR / "authority.pem")
        context.verify_mode = ssl.CERT_REQUIRED
    return context


def _tls_server(*, client_certificate: bool = False) -> _Server:
    context = _server_context(client_certificate=client_certificate)
    return _Server([_http("200 OK", _ANSWER)], context)


def _chat(provider: Any) -> Chat:
    chat = provider.chat()
    assert chat is not None
    return chat


def _request() -> LlmRequest:
    return LlmRequest("m", [Message.user("hi")], 16)


async def _ask(base_url: str, options: ClientOptions) -> str:
    async with openai_compatible(base_url, api_key="k", options=options) as provider:
        return (await _chat(provider).dispatch(_request())).text


async def _refusal(base_url: str, options: ClientOptions) -> LlmProviderError:
    with pytest.raises(LlmProviderError) as refused:
        await _ask(base_url, options)
    return refused.value


async def test_the_client_identity_may_be_closed_once_the_provider_is_built() -> None:
    async with _tls_server(client_certificate=True).running() as server:
        identity = _identity()
        options = ClientOptions(trust_anchors_pem=_pem("authority.pem"), client_identity=identity)
        async with openai_compatible(server.base_url, api_key="k", options=options) as provider:
            identity.close()
            assert identity.is_closed
            assert identity._key_buf == b""
            response = await _chat(provider).dispatch(_request())
    assert response.text == "hello"
    assert server.client_names == ["llm-client TCK client-ec"]


def test_a_closed_client_identity_is_configuration() -> None:
    with _identity() as identity:
        options = ClientOptions(client_identity=identity)
    identity.close()  # again, which does nothing
    assert repr(identity) == "<redacted:client_identity>"
    with pytest.raises(LlmProviderError) as refused:
        openai_compatible("https://127.0.0.1:1", api_key="k", options=options)
    assert refused.value.kind == "configuration"
    assert "client_identity has been closed" in str(refused.value)


def test_the_scheme_of_the_base_url_is_read_in_any_case() -> None:
    for options in (
        ClientOptions(trust_anchors_pem=_pem("authority.pem")),
        ClientOptions(client_identity=_identity()),
    ):
        with pytest.raises(LlmProviderError) as refused:
            openai_compatible("HTTP://127.0.0.1:1", options=options)
        assert "have no effect on an http:// base URL" in str(refused.value)


async def test_the_options_of_a_provider_hold_no_tls_material() -> None:
    options = ClientOptions(
        trust_anchors_pem=_pem("authority.pem"), client_identity=_identity(), unary_deadline=5
    )
    profile = ProviderProfile.create(
        ProviderProfileParams("p", ProviderKind.OPENAI_COMPATIBLE, "https://127.0.0.1:1")
    )
    async with OpenAiChatProvider(profile, ApiKeyCredential("k"), options) as provider:
        kept = provider._egress.options
    assert kept.trust_anchors_pem is None
    assert kept.client_identity is None
    assert kept.unary_deadline == 5
    assert options.client_identity is not None  # the caller's own options are as they were


async def test_the_trace_context_callback_may_close_the_provider() -> None:
    """From another thread, so that a lock held during the callback would stop the close. Nothing is
    sent: the close came first."""
    async with _plain_server().running() as server:
        closed: list[bool] = []

        def close() -> TraceContext:
            closer = threading.Thread(target=lambda: asyncio.run(provider.aclose()), daemon=True)
            closer.start()
            closer.join(10)
            closed.append(not closer.is_alive())
            return _TRACE

        provider = openai_compatible(
            server.base_url, api_key="k", options=ClientOptions(trace_context=close)
        )
        chat, request = _chat(provider), _request()
        with pytest.raises(LlmProviderError) as refused:
            await chat.dispatch(request)
        await provider.aclose()
    assert closed == [True]
    assert refused.value.kind == "configuration"
    assert "provider has been closed" in str(refused.value)
    assert server.headers == []


_REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)


async def test_the_trace_context_callback_sees_the_callers_context() -> None:
    """On the caller's own task, for a retry of a stream too."""
    seen: list[tuple[str | None, object]] = []

    def source() -> None:
        seen.append((_REQUEST_ID.get(), asyncio.current_task()))

    server = _plain_server(
        _http("429 Too Many Requests", "{}"), _http("200 OK", _STREAM, "text/event-stream")
    )
    options = ClientOptions(trace_context=source, retry_policy=RateLimitRetry(backoff_base=0))
    async with (
        server.running(),
        openai_compatible(server.base_url, api_key="k", options=options) as provider,
    ):
        token = _REQUEST_ID.set("req-7")
        try:
            response = await collect_stream(await _chat(provider).dispatch_stream(_request()))
        finally:
            _REQUEST_ID.reset(token)
    assert response.text == "hello"
    assert seen == [("req-7", asyncio.current_task())] * 2


async def test_a_coroutine_or_another_value_is_a_failed_trace_context_callback() -> None:
    async def coroutine() -> TraceContext:
        return _TRACE

    sources: list[Callable[[], Any]] = [
        coroutine,
        lambda: asyncio.get_running_loop().create_future(),
        lambda: _TRACE.traceparent,
        lambda: {"traceparent": _TRACE.traceparent},
        lambda: TraceContext(_TRACE.traceparent.encode()),  # ty: ignore[invalid-argument-type]
    ]
    async with _plain_server().running() as server:
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            for source in sources:
                assert await _ask(server.base_url, ClientOptions(trace_context=source)) == "hello"
            gc.collect()
        assert not [w for w in warned if "never awaited" in str(w.message)]
        assert len(server.headers) == len(sources)
        assert not any({"traceparent", "tracestate"} & headers.keys() for headers in server.headers)
        # The same server sees the headers of a callback that works.
        await _ask(server.base_url, ClientOptions(trace_context=lambda: _TRACE))
    assert server.headers[-1]["traceparent"] == _TRACE.traceparent
    assert server.headers[-1]["tracestate"] == "a=1"


async def test_a_native_cancellation_leaves_the_trace_context_callback() -> None:
    """As it leaves an observer (spec §6.5). The attempt's permit is released."""
    released: list[AttemptOutcome] = []

    class OnePermit:
        async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
            return self

        def release(self, outcome: AttemptOutcome) -> None:
            released.append(outcome)

    def cancelled() -> None:
        raise asyncio.CancelledError

    async with _plain_server().running() as server:
        options = ClientOptions(trace_context=cancelled, limiter=OnePermit())
        with pytest.raises(asyncio.CancelledError):
            await _ask(server.base_url, options)
    assert server.headers == []
    assert [o.error.kind for o in released if o.error is not None] == ["cancelled"]


async def test_the_anchors_replace_the_roots_the_environment_adds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(_TLS_DIR / "authority.pem"))
    async with _tls_server().running() as server:
        assert await _ask(server.base_url, ClientOptions()) == "hello"
        # An identity alone leaves the default roots as they are.
        assert await _ask(server.base_url, ClientOptions(client_identity=_identity())) == "hello"
        others = ClientOptions(trust_anchors_pem=_pem("other-authority.pem"))
        assert (await _refusal(server.base_url, others)).kind == "http"
    assert len(server.headers) == 2


async def test_the_chain_of_an_identity_is_never_trusted() -> None:
    chain = _pem("client-ec.pem") + _pem("authority.pem")
    identity = ClientIdentity(chain, _pem("client-ec.pkcs8.key"))
    async with _tls_server().running() as server:
        for anchors in (None, _pem("other-authority.pem")):
            options = ClientOptions(trust_anchors_pem=anchors, client_identity=identity)
            assert (await _refusal(server.base_url, options)).kind == "http"
    assert server.headers == []


@pytest.mark.parametrize("stream", [False, True])
async def test_the_alert_of_a_server_that_wants_a_certificate_is_http(stream: bool) -> None:
    """In TLS 1.3 the alert arrives after the client's side of the handshake, with the first read
    of the answer."""
    listener = socket.create_server(("127.0.0.1", 0))
    read_by_the_client = threading.Event()

    def refuse() -> None:
        incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        context = _server_context(client_certificate=True)
        session = context.wrap_bio(incoming, outgoing, server_side=True)
        connection, _ = listener.accept()
        with connection:
            while True:
                try:
                    session.do_handshake()
                except ssl.SSLWantReadError:
                    connection.sendall(outgoing.read())
                    incoming.write(connection.recv(65536))
                except ssl.SSLError:
                    connection.sendall(outgoing.read())
                    # Open until the client has read the alert: a reset would discard it.
                    read_by_the_client.wait(10)
                    return

    server = threading.Thread(target=refuse, daemon=True)
    server.start()
    base_url = f"https://127.0.0.1:{listener.getsockname()[1]}"
    options = ClientOptions(trust_anchors_pem=_pem("authority.pem"))
    try:
        async with openai_compatible(base_url, api_key="k", options=options) as provider:
            chat = _chat(provider)
            call, request = chat.dispatch_stream if stream else chat.dispatch, _request()
            with pytest.raises(LlmProviderError) as refused:
                await call(request)
    finally:
        read_by_the_client.set()
        server.join(10)
        listener.close()
    assert refused.value.kind == "http"
    assert "CERTIFICATE_REQUIRED" in str(refused.value)


async def test_both_options_hold_through_the_tunnel_of_a_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tunnels: list[bytes] = []

    async def copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError):
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        writer.close()

    async def tunnel(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        target = (await reader.readuntil(b"\r\n\r\n")).split(b" ")[1]
        tunnels.append(target)
        host, port = target.decode().split(":")
        server_reader, server_writer = await asyncio.open_connection(host, int(port))
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await asyncio.gather(copy(reader, server_writer), copy(server_reader, writer))

    proxy = await asyncio.start_server(tunnel, "127.0.0.1", 0)
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    options = ClientOptions(trust_anchors_pem=_pem("authority.pem"), client_identity=_identity())
    try:
        async with _tls_server(client_certificate=True).running() as server:
            assert await _ask(server.base_url, options) == "hello"
    finally:
        proxy.close()
    assert tunnels == [server.base_url.removeprefix("https://").encode()]
    assert server.client_names == ["llm-client TCK client-ec"]


def _refused_identity(chain: Any, key: Any) -> str:
    with pytest.raises(LlmProviderError) as refused:
        ClientIdentity(chain, key)
    assert refused.value.kind == "configuration"
    assert refused.value.__cause__ is None
    assert refused.value.__context__ is None
    return str(refused.value)


def test_the_error_of_an_identity_says_what_is_wrong() -> None:
    chain, key = _pem("client-ec.pem"), _pem("client-ec.pkcs8.key")
    a_key = "ClientIdentity.private_key_pem must be one unencrypted private key"
    assert a_key in _refused_identity(chain, _pem("client-ec.encrypted.key"))
    assert a_key in _refused_identity(chain, _pem("client-ec.encrypted-sec1.key"))
    assert "does not belong" in _refused_identity(chain, _pem("server.key"))
    assert "does not belong" in _refused_identity(chain, _pem("client-rsa.pkcs1.key"))
    indented = chain.replace("-----BEGIN", " -----BEGIN")
    assert "certificate_chain_pem" in _refused_identity(indented, key)
    assert "certificate_chain_pem must be a string" in _refused_identity(None, key)
    assert "private_key_pem must be a string" in _refused_identity(chain, key.encode())
    # A byte order mark is ignored, one at the start and no more.
    ClientIdentity(f"\ufeff{chain}", f"\ufeff{key}")
    assert "certificate_chain_pem" in _refused_identity(f"\ufeff\ufeff{chain}", key)
    # A lone surrogate, which os.environ can give, is text outside the blocks.
    ClientIdentity(chain, f"\udcff\n{key}")


def test_a_chain_may_be_longer_than_a_pipe_holds() -> None:
    chain = _pem("client-ec.pem") + _pem("authority.pem") * 300
    assert len(chain) > 128 * 1024
    before = threading.active_count()
    ClientIdentity(chain, _pem("client-ec.pkcs8.key"))
    # Refused at the key, with most of it unread.
    _refused_identity(chain, _pem("server.key"))
    with tls._pipe(chain.encode()):  # not read at all
        pass
    assert threading.active_count() == before


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the system has no fork")
@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_fork_waits_until_the_pipes_are_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child holding the end that writes would keep the constructor waiting while it lives."""
    load = tls._load_paths
    forked: list[int] = []

    def fork() -> None:
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        forked.append(pid)

    forker = threading.Thread(target=fork, daemon=True)

    def load_while_forking(context: ssl.SSLContext, chain_path: str, key_path: str) -> None:
        forker.start()
        forker.join(0.2)
        assert forked == []
        load(context, chain_path, key_path)

    monkeypatch.setattr(tls, "_load_paths", load_while_forking)
    _identity()
    forker.join(10)
    assert len(forked) == 1


def test_openssl_never_asks_for_a_password() -> None:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    chain = _pem("client-ec.pem").encode()
    key = bytearray(_pem("client-ec.encrypted.key").encode())
    with pytest.raises(LlmProviderError) as refused:
        tls._load_cert_chain(context, chain, key)
    assert "must be one unencrypted private key" in str(refused.value)


@pytest.mark.skipif(os.name == "nt", reason="Windows has no path for a pipe")
def test_a_key_that_cannot_go_through_a_pipe_is_refused_and_not_written_to_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    def no_pipe() -> tuple[int, int]:
        raise OSError(24, "Too many open files")

    def no_file(*args: object, **kwargs: object) -> str:
        raise AssertionError("a file was made")

    monkeypatch.setattr(tls.os, "pipe", no_pipe)
    monkeypatch.setattr(tempfile, "mkdtemp", no_file)
    text = _refused_identity(_pem("client-ec.pem"), _pem("client-ec.pkcs8.key"))
    assert "cannot be given to the TLS stack" in text


def test_the_files_windows_needs_are_the_owners_own_and_leave_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(tls, "_load_cert_chain", tls._load_through_files)
    left: list[bytes] = []
    remove = tls.shutil.rmtree

    def rmtree(directory: str) -> None:
        for path in pathlib.Path(directory).iterdir():
            if os.name != "nt":
                assert path.stat().st_mode & 0o777 == 0o600
        left.append((pathlib.Path(directory) / "key.pem").read_bytes())
        remove(directory)

    monkeypatch.setattr(tls.shutil, "rmtree", rmtree)
    key = _pem("client-ec.pkcs8.key")
    ClientIdentity(_pem("client-ec.pem"), key)
    _refused_identity(_pem("client-ec.pem"), _pem("server.key"))
    assert left == [bytes(len(key))] * 2
    assert list(tmp_path.iterdir()) == []


def test_the_key_file_is_deleted_also_when_it_cannot_be_overwritten(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    def full_disk(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(tls, "_load_cert_chain", tls._load_through_files)
    monkeypatch.setattr(tls.os, "fsync", full_disk)
    ClientIdentity(_pem("client-ec.pem"), _pem("client-ec.pkcs8.key"))
    assert list(tmp_path.iterdir()) == []

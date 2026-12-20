"""An MCP server's ``authorization`` is a secret inside a request (spec §1.6, §2.4).

It prints redacted, the JSON form leaves it out, and so the ``request_digest`` does not hold it; a
closed credential is refused pre-flight. The TCK cannot state this, because the JSON form of a
request has no place for the token.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import TracebackType

import pytest

from descoped_llm_client import (
    LlmProvider,
    LlmProviderError,
    LlmRequest,
    Mcp,
    McpServer,
    Message,
    OauthBearerCredential,
    anthropic,
    gemini,
    openai,
    request_digest,
)

TOKEN = "mcp-secret-token-0451"


def _server(authorization: OauthBearerCredential | None) -> McpServer:
    return McpServer(name="docs", url="https://mcp.example.com/mcp", authorization=authorization)


def _request(authorization: OauthBearerCredential | None) -> LlmRequest:
    return LlmRequest(
        model="claude-haiku-5-5",
        messages=[Message.user("Hi")],
        max_tokens=64,
        provider_tools=[Mcp(servers=[_server(authorization)])],
    )


@pytest.mark.parametrize("show", [repr, str, "{}".format, "{!r}".format])
def test_formatting_shows_the_token_redacted(show: Callable[[object], str]) -> None:
    server = _server(OauthBearerCredential(TOKEN))
    tool = Mcp(servers=[server])
    request = LlmRequest(
        model="m", messages=[Message.user("Hi")], max_tokens=64, provider_tools=[tool]
    )
    for value in (request, tool, server):
        shown = show(value)
        assert TOKEN not in shown, shown
        assert "<redacted:oauth_bearer>" in shown, shown


def test_json_form_leaves_the_token_out() -> None:
    shown = json.dumps(_request(OauthBearerCredential(TOKEN)).to_dict())
    assert TOKEN not in shown, shown
    assert "authorization" not in shown, shown


def test_equality_sees_whether_a_token_is_there_never_which() -> None:
    one = _server(OauthBearerCredential(TOKEN))
    other = _server(OauthBearerCredential("another-token"))
    assert one == other
    assert hash(one) == hash(other)
    assert one != _server(None)


def test_digest_is_the_same_with_and_without_a_token() -> None:
    assert request_digest(_request(OauthBearerCredential(TOKEN))) == request_digest(_request(None))


@asynccontextmanager
async def _counting_server() -> AsyncGenerator[tuple[str, list[int]]]:
    """A loopback port that counts the connections it is given and answers none of them."""
    connections: list[int] = []

    async def handle(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(1)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", connections
    finally:
        server.close()
        await server.wait_closed()


_FACTORIES: list[Callable[[str], LlmProvider]] = [
    lambda base_url: anthropic("sk-ant-mcp-test", base_url=base_url),
    lambda base_url: openai("sk-mcp-test", base_url=base_url),
    lambda base_url: gemini("gemini-mcp-test", base_url=base_url),
]


@pytest.mark.parametrize("make", _FACTORIES)
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_closed_authorization_is_refused_before_any_call(
    make: Callable[[str], LlmProvider], streaming: bool
) -> None:
    credential = OauthBearerCredential(TOKEN)
    request = _request(credential)
    credential.close()
    async with _counting_server() as (base_url, connections):
        async with make(base_url) as provider:
            with pytest.raises(LlmProviderError) as exc:
                if streaming:
                    await provider.dispatch_stream(request)
                else:
                    await provider.dispatch(request)
        assert exc.value.kind == "configuration"
        assert connections == []


Answer = Callable[[int], Awaitable[tuple[int, dict[str, str]]]]


@asynccontextmanager
async def _answering_server(answer: Answer) -> AsyncGenerator[tuple[str, list[bytes]]]:
    """A loopback HTTP/1.1 server that keeps each request's bytes and answers request n with the
    status and headers ``answer(n)`` gives, and an error body."""
    requests: list[bytes] = []
    body = b'{"error":{"type":"invalid_request_error","code":400,"message":"no"}}'

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = 0
                for line in head.split(b"\r\n"):
                    name, _, value = line.partition(b":")
                    if name.strip().lower() == b"content-length":
                        length = int(value)
                requests.append(head + await reader.readexactly(length))
                status, headers = await answer(len(requests) - 1)
                lines = [f"HTTP/1.1 {status} X", "content-type: application/json"]
                lines += [f"content-length: {len(body)}"]
                lines += [f"{k}: {v}" for k, v in headers.items()]
                writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", requests
    finally:
        server.close()
        await server.wait_closed()


def _frame_locals_holding(error: BaseException, secret: str) -> list[tuple[str, str]]:
    """Every (function, local) of a frame on the error's traceback, or on the traceback of an
    error in its chain, whose repr holds ``secret``. This file's own frames are left out."""
    found: list[tuple[str, str]] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        tb: TracebackType | None = current.__traceback__
        while tb is not None:
            frame = tb.tb_frame
            if frame.f_code.co_filename != __file__:
                for name, value in frame.f_locals.items():
                    if secret in repr(value):
                        found.append((frame.f_code.co_name, name))
            tb = tb.tb_next
        current = current.__cause__ or current.__context__
    return found


async def _bad_request(_n: int) -> tuple[int, dict[str, str]]:
    return 400, {}


@pytest.mark.parametrize("make", _FACTORIES, ids=["anthropic", "openai", "gemini"])
@pytest.mark.parametrize("streaming", [False, True], ids=["unary", "stream"])
async def test_no_frame_on_an_error_holds_the_token(
    make: Callable[[str], LlmProvider], streaming: bool
) -> None:
    async with (
        _answering_server(_bad_request) as (base_url, requests),
        make(base_url) as provider,
    ):
        with pytest.raises(LlmProviderError) as exc:
            if streaming:
                await provider.dispatch_stream(_request(OauthBearerCredential(TOKEN)))
            else:
                await provider.dispatch(_request(OauthBearerCredential(TOKEN)))
    assert exc.value.kind == "status"
    # The token still goes on the wire, in the body.
    assert len(requests) == 1
    assert TOKEN.encode() in requests[0].partition(b"\r\n\r\n")[2]
    assert _frame_locals_holding(exc.value, TOKEN) == []


@pytest.mark.parametrize("make", _FACTORIES, ids=["anthropic", "openai", "gemini"])
@pytest.mark.parametrize("streaming", [False, True], ids=["unary", "stream"])
async def test_an_authorization_closed_after_pre_flight_fails_as_configuration(
    make: Callable[[str], LlmProvider], streaming: bool
) -> None:
    """The provider reads the token when it writes the request (spec section 2.4): closed between
    a first attempt and its retry, the retry is not sent and the call ends as configuration."""
    credential = OauthBearerCredential(TOKEN)

    async def close_then_rate_limit(_n: int) -> tuple[int, dict[str, str]]:
        credential.close()
        return 429, {"retry-after-ms": "1"}

    async with (
        _answering_server(close_then_rate_limit) as (base_url, requests),
        make(base_url) as provider,
    ):
        with pytest.raises(LlmProviderError) as exc:
            if streaming:
                await provider.dispatch_stream(_request(credential))
            else:
                await provider.dispatch(_request(credential))
    assert exc.value.kind == "configuration"
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    assert getattr(exc.value, "__notes__", None) is None
    assert len(requests) == 1
    assert TOKEN not in f"{exc.value} {exc.value!r}"

"""An MCP server's ``authorization`` is a secret inside a request (spec §1.6, §2.4).

It prints redacted, the JSON form leaves it out, and so the ``request_digest`` does not hold it; a
closed credential is refused pre-flight. The TCK cannot state this, because the JSON form of a
request has no place for the token.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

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

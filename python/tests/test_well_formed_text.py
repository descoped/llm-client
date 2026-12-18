"""spec §7, "Well-formed text": a lone surrogate is ``configuration`` before the network.

Every provider points at a closed loopback port, so a request that got through would fail as
transport instead. A list-models cursor from the vendor that is not well-formed fails as ``parse``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest

from descoped_llm_client import (
    LlmProvider,
    LlmProviderError,
    LlmRequest,
    Message,
    Role,
    ToolResultBlock,
    ToolUseBlock,
    anthropic,
    azure_openai,
    gemini,
    openai,
    openai_compatible,
)

CLOSED = "http://127.0.0.1:1"
LONE = "a\ud800b"


async def _kind(call: Callable[[], Awaitable[Any]]) -> str:
    try:
        await call()
    except LlmProviderError as exc:
        return exc.kind
    return "ok"


def _request(model: str, *messages: Message) -> LlmRequest:
    return LlmRequest(model=model, messages=list(messages), max_tokens=16)


async def test_lone_surrogate_in_the_body_is_configuration() -> None:
    async with openai_compatible(CLOSED) as provider:
        req = _request("m", Message.user(LONE))
        assert await _kind(lambda: provider.dispatch(req)) == "configuration"

        async def first_chunk() -> None:
            async for _ in await provider.dispatch_stream(req):
                return

        assert await _kind(first_chunk) == "configuration"


async def test_lone_surrogate_in_replayed_tool_arguments_is_configuration() -> None:
    async with openai("sk-test", base_url=CLOSED) as provider:
        req = _request(
            "m",
            Message.user("hi"),
            Message(Role.ASSISTANT, (ToolUseBlock(id="c1", name="t", input={"k": "\udc00"}),)),
            Message(Role.USER, (ToolResultBlock(tool_use_id="c1", output="ok", is_error=False),)),
        )
        assert await _kind(lambda: provider.dispatch(req)) == "configuration"


async def test_lone_surrogate_in_a_path_segment_or_query_value_is_configuration() -> None:
    async with gemini("key", base_url=CLOSED) as provider:
        req = _request(f"g-{LONE}", Message.user("hi"))
        assert await _kind(lambda: provider.dispatch(req)) == "configuration"
    async with azure_openai(CLOSED, "dep", f"2024-{LONE}", "key") as provider:
        req = _request("m", Message.user("hi"))
        assert await _kind(lambda: provider.dispatch(req)) == "configuration"
        assert await _kind(provider.list_models) == "configuration"


@pytest.mark.parametrize("text", ["back\\ud800slash", "\\\\ud800", "pair \U0001f600"])
async def test_well_formed_text_that_looks_like_an_escape_is_sent(text: str) -> None:
    async with openai_compatible(CLOSED) as provider:
        req = _request("m", Message.user(text))
        assert await _kind(lambda: provider.dispatch(req)) != "configuration"


async def _serve(first: str | bytes, last: str) -> AsyncIterator[str]:
    """Answer the first request with ``first`` and every later one with ``last``: a client that
    followed the cursor would list models and pass."""
    answered = False

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal answered
        while (await reader.readline()) not in (b"\r\n", b""):
            pass
        reply = last if answered else first
        data = reply if isinstance(reply, bytes) else reply.encode()
        answered = True
        head = (
            f"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {len(data)}\r\n"
        )
        writer.write(head.encode() + b"connection: close\r\n\r\n" + data)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize(
    ("make", "page", "last"),
    [
        (
            lambda base: anthropic("sk-ant-test", base_url=base),
            {"data": [{"id": "claude-m", "type": "model"}], "has_more": True, "last_id": "x\ud800"},
            {"data": [{"id": "claude-n", "type": "model"}], "has_more": False},
        ),
        (
            lambda base: gemini("key", base_url=base),
            {"models": [{"name": "models/gemini-m"}], "nextPageToken": "x\udfff"},
            {"models": [{"name": "models/gemini-n"}]},
        ),
    ],
)
async def test_cursor_that_is_not_well_formed_is_parse(
    make: Callable[[str], LlmProvider], page: dict[str, Any], last: dict[str, Any]
) -> None:
    async for base in _serve(json.dumps(page), json.dumps(last)):
        async with make(base) as provider:
            assert await _kind(provider.list_models) == "parse"


async def test_cursor_of_bytes_that_are_not_utf8_is_parse() -> None:
    first = b'{"data":[{"id":"claude-m","type":"model"}],"has_more":true,"last_id":"x\xff"}'
    last = json.dumps({"data": [{"id": "claude-n", "type": "model"}], "has_more": False})
    async for base in _serve(first, last):
        async with anthropic("sk-ant-test", base_url=base) as provider:
            assert await _kind(provider.list_models) == "parse"

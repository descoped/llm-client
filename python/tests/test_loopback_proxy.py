"""A plain http:// request (loopback only) goes direct, never through a proxy (spec §6.1)."""

from __future__ import annotations

import asyncio

import pytest

from descoped_llm_client import LlmProviderError, LlmRequest, Message, openai_compatible


async def test_loopback_http_request_bypasses_environment_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proxied = 0
    seen: list[bytes] = []

    async def on_proxy(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal proxied
        proxied += 1
        writer.close()

    async def on_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")
        seen.append(head[0])
        for line in head:
            name, _, value = line.partition(b":")
            if name.lower() == b"content-length":
                await reader.readexactly(int(value))
        writer.write(b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    proxy = await asyncio.start_server(on_proxy, "127.0.0.1", 0)
    server = await asyncio.start_server(on_server, "127.0.0.1", 0)
    proxy_port = proxy.sockets[0].getsockname()[1]
    server_port = server.sockets[0].getsockname()[1]
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy_port}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    try:
        async with openai_compatible(
            f"http://127.0.0.1:{server_port}", api_key="sk-canary-proxy"
        ) as provider:
            request = LlmRequest("m", [Message.user("hi")], 16)
            chat = provider.chat()
            assert chat is not None
            with pytest.raises(LlmProviderError):
                await chat.dispatch(request)
    finally:
        proxy.close()
        server.close()
    assert proxied == 0
    assert seen == [b"POST /v1/chat/completions HTTP/1.1"]

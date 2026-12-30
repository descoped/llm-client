"""A plain http:// request (loopback only) goes direct, never through a proxy (spec §6.1)."""

from __future__ import annotations

import asyncio
import time

import pytest

from descoped_llm_client import (
    ClientOptions,
    LlmProviderError,
    LlmRequest,
    Message,
    UpstreamTimeoutErrorDetail,
    UpstreamTimeoutPhase,
    anthropic,
    gemini,
    gemini_vertex,
    openai,
    openai_compatible,
    openrouter,
    system_one,
)
from descoped_llm_client.adapters.openai_chat import OPENROUTER_DEFAULT_BASE_URL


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


async def test_a_provider_without_base_url_calls_its_vendors_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec §7. A loopback proxy records each host and refuses the tunnel: nothing leaves."""
    seen: set[bytes] = set()

    async def on_proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.add((await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")[0])
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    proxy = await asyncio.start_server(on_proxy, "127.0.0.1", 0)
    proxy_port = proxy.sockets[0].getsockname()[1]
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy_port}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    try:
        for host, make in (
            ("api.openai.com", lambda: openai("sk-canary")),
            ("generativelanguage.googleapis.com", lambda: gemini("canary")),
            ("api.anthropic.com", lambda: anthropic("sk-ant-canary")),
            ("openrouter.ai", lambda: openrouter("sk-or-canary")),
            ("api.typesafe.ai", lambda: system_one("ts-canary")),
            (
                "europe-west4-aiplatform.googleapis.com",
                lambda: gemini_vertex("p", "europe-west4", "ya29.canary"),
            ),
            ("aiplatform.googleapis.com", lambda: gemini_vertex("p", "global", "ya29.canary")),
        ):
            seen.clear()
            async with make() as provider:
                chat = provider.chat()
                if chat is not None:
                    request = LlmRequest("m", [Message.user("hi")], 16)
                    with pytest.raises(LlmProviderError):
                        await chat.dispatch(request)
                # On Vertex this is refused before the network.
                with pytest.raises(LlmProviderError):
                    await provider.list_models()
            assert seen == {f"CONNECT {host}:443 HTTP/1.1".encode()}
    finally:
        proxy.close()
    assert OPENROUTER_DEFAULT_BASE_URL == "https://openrouter.ai/api/v1"


async def test_connect_timeout_is_one_limit_for_the_tunnel_and_tls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec §6.1. The proxy opens the tunnel to ``slow.example`` late and never one to another
    host. Nothing answers the TLS handshake."""

    async def on_proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        if head.startswith(b"CONNECT slow.example:443 "):
            await asyncio.sleep(0.7)
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await reader.read()
        writer.close()

    async def call(host: str) -> float:
        options = ClientOptions(connect_timeout=1.0, unary_deadline=5.0)
        async with openai_compatible(f"https://{host}", api_key="k", options=options) as provider:
            chat = provider.chat()
            assert chat is not None
            request = LlmRequest("m", [Message.user("hi")], 16)
            started = time.monotonic()
            with pytest.raises(LlmProviderError) as ended:
                await chat.dispatch(request)
            took = time.monotonic() - started
        phase = UpstreamTimeoutPhase.REQUEST_DEADLINE
        assert ended.value.detail == UpstreamTimeoutErrorDetail(phase)
        return took

    proxy = await asyncio.start_server(on_proxy, "127.0.0.1", 0)
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    try:
        slow, silent = await asyncio.gather(call("slow.example"), call("silent.example"))
    finally:
        proxy.close()
    assert slow < 1.6
    assert silent < 1.6

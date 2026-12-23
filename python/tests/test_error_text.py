"""Error text must never echo caller-supplied URLs, identifiers, or response bytes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    Chat,
    GcpAdcCredential,
    LlmProviderError,
    LlmRequest,
    Message,
    OauthBearerCredential,
    ProfileError,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    SpeechFormat,
    SpeechRequest,
    credential_from_dict,
    openai_compatible,
)
from descoped_llm_client.adapters._models import parse_openai_models_list
from descoped_llm_client.egress import _transport_error_text
from descoped_llm_client.error import ParseErrorDetail


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


# The type of the conftest fixture of that name.
FrameLocalsHolding = Callable[[BaseException, str, str], list[tuple[str, str]]]

FrameLocalsHolding = Callable[
    [BaseException, str, str], list[tuple[str, str]]
]  # the conftest fixture of that name

CANARY = "pw-canary-4711"


@pytest.mark.parametrize(
    "raw",
    [
        f"https://user:{CANARY}@host:99999",
        f"https://user:{CANARY}@",
        f"https://user:{CANARY}@exa mple.com",
    ],
)
def test_malformed_base_url_error_does_not_echo_the_url(raw: str) -> None:
    with pytest.raises(ProfileError) as info:
        ProviderProfile.create(
            ProviderProfileParams(
                id="p",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                base_url=raw,
            )
        )
    assert CANARY not in f"{info.value} {info.value!r}"


def test_invalid_identifiers_are_not_echoed() -> None:
    bad = f"sk-{CANARY} "
    with pytest.raises(ProfileError) as info:
        ProviderProfile.create(ProviderProfileParams(id=bad, kind=ProviderKind.OPENAI))
    assert CANARY not in f"{info.value} {info.value!r}"


@pytest.mark.parametrize("key", [f"sk-{CANARY} ", f" sk-{CANARY}"])
def test_header_secret_with_edge_space_is_refused_without_echo(key: str) -> None:
    with pytest.raises(LlmProviderError) as info:
        ApiKeyCredential(key)
    assert CANARY not in f"{info.value} {info.value!r}"


# On POSIX, os.environ decodes a byte that is not UTF-8 as a lone surrogate (PEP 383), so a key
# read from the environment can carry one. It is refused as configuration, and no exception holds
# the key.
@pytest.mark.parametrize(
    "build",
    [
        ApiKeyCredential,
        OauthBearerCredential,
        lambda secret: GcpAdcCredential("demo-proj", "us-central1", access_token=secret),
        lambda secret: credential_from_dict({"kind": "api_key", "key": secret}),
    ],
)
def test_header_secret_with_lone_surrogate_is_refused_without_echo(
    build: Callable[[str], object],
) -> None:
    secret = f"sk-{CANARY}\udcff-tail"
    with pytest.raises(LlmProviderError) as info:
        build(secret)
    err = info.value
    assert err.kind == "configuration"
    assert CANARY not in f"{err} {err!r}"
    assert err.__context__ is None
    assert err.__cause__ is None


@pytest.mark.parametrize("body", [b"\xff\xfe\x00not-utf8", b"[" * 100_000])
def test_undecodable_success_body_maps_to_parse(body: bytes) -> None:
    with pytest.raises(LlmProviderError) as info:
        parse_openai_models_list(ProviderKind.OPENAI, body)
    assert isinstance(info.value.detail, ParseErrorDetail)


def test_local_protocol_error_text_does_not_echo_the_request() -> None:
    exc = httpx.LocalProtocolError(f"Illegal header value b'Bearer sk-{CANARY} '")
    assert CANARY not in _transport_error_text(exc)
    assert _transport_error_text(httpx.ConnectError("All connection attempts failed")) == (
        "All connection attempts failed"
    )


@pytest.mark.asyncio
async def test_transport_failure_does_not_echo_the_request_url() -> None:
    from descoped_llm_client import LlmRequest, Message

    provider = openai_compatible("http://127.0.0.1:1")
    request = LlmRequest(model="m", messages=(Message.user("hi"),), max_tokens=16)
    try:
        with pytest.raises(LlmProviderError) as raised:
            await _chat(provider).dispatch(request)
    finally:
        await provider.aclose()
    assert "/v1/chat/completions" not in f"{raised.value} {raised.value!r}"


Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


@asynccontextmanager
async def _server(handle: Handler) -> AsyncGenerator[str]:
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.close()
        await server.wait_closed()


async def _read_request(reader: asyncio.StreamReader) -> None:
    head = await reader.readuntil(b"\r\n\r\n")
    for line in head.split(b"\r\n"):
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            await reader.readexactly(int(value))


async def _drop_after_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    await _read_request(reader)
    writer.close()


async def _break_off_stream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """A 200 stream head that promises more body than it sends, then the connection closes."""
    await _read_request(reader)
    writer.write(
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: 4096\r\n\r\n"
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"He'
    )
    await writer.drain()
    writer.close()


async def _read_stream(provider: Provider, request: LlmRequest) -> None:
    """Starts a stream and reads it to its end."""
    async for _chunk in await _chat(provider).dispatch_stream(request):
        pass


async def _call(base_url: str, streaming: bool) -> LlmProviderError:
    request = LlmRequest(model="m", messages=(Message.user("hi"),), max_tokens=16)
    async with openai_compatible(base_url, api_key=f"sk-{CANARY}") as provider:
        call = _read_stream(provider, request) if streaming else _chat(provider).dispatch(request)
        with pytest.raises(LlmProviderError) as raised:
            await call
    return raised.value


# An httpx error keeps the request, with its Authorization header and body, on ``.request``. The
# error the call raises is made outside the handler, so it chains neither the httpx error nor
# anything else.
@pytest.mark.parametrize(
    ("handler", "streaming"),
    [(None, False), (_drop_after_request, False), (_break_off_stream, True)],
    ids=["connect-refused", "dropped-after-request", "stream-breaks-off"],
)
async def test_transport_failure_keeps_no_request_in_the_chain(
    handler: Handler | None, streaming: bool, frame_locals_holding: FrameLocalsHolding
) -> None:
    if handler is None:
        err = await _call("http://127.0.0.1:1", streaming)
    else:
        async with _server(handler) as base_url:
            err = await _call(base_url, streaming)
    assert err.kind == "http"
    assert err.__cause__ is None
    assert err.__context__ is None
    assert frame_locals_holding(err, CANARY, __file__) == []


# The interpreter's own recursion limit decides the depth, so no shared case can state it.
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_speech_answer_nested_too_deep_for_the_parser_is_parse(streaming: bool) -> None:
    async def nested(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _read_request(reader)
        body = b"[" * 200_000 + b"]" * 200_000
        head = f"content-type: application/json\r\ncontent-length: {len(body)}\r\n\r\n"
        writer.write(b"HTTP/1.1 200 OK\r\n" + head.encode() + body)
        await writer.drain()
        writer.close()

    request = SpeechRequest("m", "Hello.", SpeechFormat.PCM)
    async with _server(nested) as base_url, openai_compatible(base_url) as provider:
        generator = provider.speech_generator()
        assert generator is not None
        with pytest.raises(LlmProviderError) as raised:
            if streaming:
                async for _ in await generator.generate_speech_stream(request):
                    pass
            else:
                await generator.generate_speech(request)
    assert raised.value.kind == "parse"


def test_an_error_without_a_status_prints_no_number() -> None:
    def texts(status: int | None) -> list[str]:
        return [
            str(LlmProviderError.status_error(status, "boom")),
            str(LlmProviderError.transient(status, "busy")),
        ]

    assert texts(None) == ["upstream error: boom", "transient upstream error: busy"]
    assert texts(503) == [
        "unexpected HTTP status 503: boom",
        "transient upstream error (503): busy",
    ]

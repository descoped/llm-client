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
    AttemptOutcome,
    Base64Source,
    CallInfo,
    CancellationToken,
    Chat,
    ClientOptions,
    DecisionRequest,
    EmbeddingRequest,
    ImageRequest,
    LlmProviderError,
    LlmRequest,
    Message,
    Provider,
    RateLimitedErrorDetail,
    RateLimitReason,
    Role,
    SpeechFormat,
    SpeechRequest,
    TextState,
    ToolResultBlock,
    ToolUseBlock,
    TranscriptionRequest,
    YesNoQuestion,
    anthropic,
    azure_openai,
    gemini,
    openai,
    openai_compatible,
    openrouter,
    system_one,
)
from descoped_llm_client.adapters._common import json_body, json_in_string


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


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
        assert await _kind(lambda: _chat(provider).dispatch(req)) == "configuration"

        async def first_chunk() -> None:
            async for _ in await _chat(provider).dispatch_stream(req):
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
        assert await _kind(lambda: _chat(provider).dispatch(req)) == "configuration"


async def test_lone_surrogate_in_a_path_segment_or_query_value_is_configuration() -> None:
    async with gemini("key", base_url=CLOSED) as provider:
        req = _request(f"g-{LONE}", Message.user("hi"))
        assert await _kind(lambda: _chat(provider).dispatch(req)) == "configuration"
    async with azure_openai(CLOSED, "dep", f"2024-{LONE}", "key") as provider:
        req = _request("m", Message.user("hi"))
        assert await _kind(lambda: _chat(provider).dispatch(req)) == "configuration"
        assert await _kind(provider.list_models) == "configuration"


async def test_lone_surrogate_in_openrouter_preferences_is_configuration() -> None:
    options = ClientOptions(openrouter_provider_preferences={"order": [LONE]})
    async with openrouter("sk-test", base_url=CLOSED, options=options) as provider:
        embedder, transcriber = provider.embedder(), provider.transcriber()
        generator, speaker = provider.image_generator(), provider.speech_generator()
        decider = provider.decider()
        assert embedder
        assert transcriber
        assert generator
        assert speaker
        assert decider
        chat = _request("m", Message.user("hi"))
        audio = Base64Source("audio/wav", "UklGRg==")
        speech = SpeechRequest("m", "hi", SpeechFormat.MP3)
        question = DecisionRequest("m", TextState("s"), [YesNoQuestion("q", "x")])
        calls: list[Callable[[], Awaitable[Any]]] = [
            lambda: _chat(provider).dispatch(chat),
            lambda: _chat(provider).dispatch_stream(chat),
            lambda: embedder.embed(EmbeddingRequest("m", ["ok"])),
            lambda: transcriber.transcribe(TranscriptionRequest("m", audio)),
            lambda: generator.generate_image(ImageRequest("m", "a cat")),
            lambda: speaker.generate_speech(speech),
            lambda: decider.decide(question),
        ]
        assert [await _kind(call) for call in calls] == ["configuration"] * len(calls)


async def test_a_request_from_json_with_a_lone_surrogate_escape_is_configuration() -> None:
    text = (
        '{"model":"m","max_tokens":1,"messages":'
        '[{"role":"user","content":[{"kind":"text","text":"a\\ud800b"}]}]}'
    )
    async with openai_compatible(CLOSED) as provider:
        assert await _kind(lambda: _chat(provider).dispatch(json.loads(text))) == "configuration"


@pytest.mark.parametrize("text", ["back\\ud800slash", "\\\\ud800", "pair \U0001f600"])
async def test_well_formed_text_that_looks_like_an_escape_is_sent(text: str) -> None:
    async with openai_compatible(CLOSED) as provider:
        req = _request("m", Message.user(text))
        assert await _kind(lambda: _chat(provider).dispatch(req)) != "configuration"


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
    make: Callable[[str], Provider], page: dict[str, Any], last: dict[str, Any]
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


# spec §6.2.1, step 2: the request is written, its URL and its encoded body included, only once the
# attempt is admitted. So the answer to text that is not well-formed is the same on every
# operation: a limiter that refuses answers first, and one that admits gets its permit back with
# ``configuration``.


class _Refusing:
    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> _Permit:
        raise LlmProviderError.rate_limited(RateLimitReason.LIMITER)


class _Permit:
    def __init__(self, released: list[AttemptOutcome]) -> None:
        self._released = released

    def release(self, outcome: AttemptOutcome) -> None:
        self._released.append(outcome)


class _Admitting:
    def __init__(self) -> None:
        self.released: list[AttemptOutcome] = []

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> _Permit:
        return _Permit(self.released)


async def _counting_server() -> AsyncIterator[tuple[str, list[int]]]:
    """A server that counts the requests it gets and answers each with a 500."""
    received = [0]

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        received[0] += 1
        writer.write(b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", received
    finally:
        server.close()
        await server.wait_closed()


async def _first(stream: Any) -> None:
    async for _ in stream:
        return


_PNG = Base64Source(media_type="image/png", data="iVBORw0KGgo=")
_WAV = Base64Source(media_type="audio/wav", data="UklGRg==")
_SPEECH = SpeechRequest(model="m", input=LONE, format=SpeechFormat.MP3)
_REPLAY = _request(
    "m",
    Message.user("hi"),
    Message(Role.ASSISTANT, (ToolUseBlock(id="c1", name="t", input={"k": LONE}),)),
    Message(Role.USER, (ToolResultBlock(tool_use_id="c1", output="ok", is_error=False),)),
)


def _compat(base: str, options: ClientOptions) -> Provider:
    return openai_compatible(base, options=options)


async def _stream(provider: Provider) -> None:
    await _first(await _chat(provider).dispatch_stream(_request("m", Message.user(LONE))))


async def _speech_stream(provider: Provider) -> None:
    generator = provider.speech_generator()
    assert generator is not None
    await _first(await generator.generate_speech_stream(_SPEECH))


def _embed(provider: Provider) -> Awaitable[Any]:
    embedder = provider.embedder()
    assert embedder is not None
    return embedder.embed(EmbeddingRequest(model="m", inputs=["ok", LONE]))


def _image(provider: Provider, *images: Base64Source) -> Awaitable[Any]:
    generator = provider.image_generator()
    assert generator is not None
    return generator.generate_image(ImageRequest(model="m", prompt=LONE, images=images))


def _transcribe(provider: Provider) -> Awaitable[Any]:
    transcriber = provider.transcriber()
    assert transcriber is not None
    return transcriber.transcribe(TranscriptionRequest(model="m", audio=_WAV, prompt=LONE))


def _speech(provider: Provider) -> Awaitable[Any]:
    generator = provider.speech_generator()
    assert generator is not None
    return generator.generate_speech(_SPEECH)


def _decide(provider: Provider) -> Awaitable[Any]:
    decider = provider.decider()
    assert decider is not None
    return decider.decide(DecisionRequest("m", TextState(LONE), [YesNoQuestion("q", "Is it?")]))


#: Every operation of the attempt loop, each with one string that is not well-formed.
_OPERATIONS: list[
    tuple[Callable[[str, ClientOptions], Provider], Callable[[Provider], Awaitable[Any]]]
] = [
    (_compat, lambda p: _chat(p).dispatch(_request("m", Message.user(LONE)))),
    (_compat, _stream),
    (_compat, _embed),
    (_compat, _image),
    (_compat, lambda p: _image(p, _PNG)),
    (_compat, _transcribe),
    (_compat, _speech),
    (_compat, _speech_stream),
    (_compat, lambda p: _chat(p).dispatch(_REPLAY)),
    (
        lambda base, options: gemini("key", base_url=base, options=options),
        lambda p: _chat(p).dispatch(_request(f"g-{LONE}", Message.user("hi"))),
    ),
    (lambda base, options: system_one("key", base_url=base, options=options), _decide),
    (lambda base, options: openai("key", base_url=base, options=options), _decide),
    (lambda base, options: openrouter("key", base_url=base, options=options), _decide),
]
_IDS = [
    "dispatch",
    "dispatch_stream",
    "embed",
    "generate_image",
    "generate_image, an edit",
    "transcribe",
    "generate_speech",
    "generate_speech_stream",
    "dispatch, JSON inside a string",
    "dispatch, the model in the URL",
    "decide, system_one",
    "decide, openai",
    "decide, openrouter",
]


async def _error(call: Callable[[], Awaitable[Any]]) -> LlmProviderError:
    with pytest.raises(LlmProviderError) as caught:
        await call()
    return caught.value


@pytest.mark.parametrize(("make", "call"), _OPERATIONS, ids=_IDS)
async def test_a_limiter_that_refuses_answers_before_the_text_is_encoded(
    make: Callable[[str, ClientOptions], Provider],
    call: Callable[[Provider], Awaitable[Any]],
) -> None:
    async for base, received in _counting_server():
        async with make(base, ClientOptions(limiter=_Refusing())) as provider:
            error = await _error(lambda: call(provider))
        assert error.detail == RateLimitedErrorDetail(reason=RateLimitReason.LIMITER)
        assert received == [0]


@pytest.mark.parametrize(("make", "call"), _OPERATIONS, ids=_IDS)
async def test_an_admitted_attempt_fails_as_configuration_and_sends_nothing(
    make: Callable[[str, ClientOptions], Provider],
    call: Callable[[Provider], Awaitable[Any]],
) -> None:
    limiter = _Admitting()
    async for base, received in _counting_server():
        async with make(base, ClientOptions(limiter=limiter)) as provider:
            error = await _error(lambda: call(provider))
        assert error.kind == "configuration"
        assert received == [0]
    assert len(limiter.released) == 1
    released = limiter.released[0].error
    assert released is not None
    assert released.kind == "configuration"


def test_json_nested_too_deep_to_encode_is_configuration() -> None:
    nested: Any = {}
    for _ in range(200_000):
        nested = {"a": nested}
    for encode in (json_body, json_in_string):
        with pytest.raises(LlmProviderError) as caught:
            encode({"a": nested})
        assert caught.value.kind == "configuration"

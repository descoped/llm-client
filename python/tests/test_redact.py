"""A credential the vendor repeats in its error text is replaced before anything sees the error
(spec §2.6). The TCK has the api key cases, ``wire/openai-chat/err-*repeats-the-key``; here are
the parts it does not reach."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    AttemptOutcome,
    CallInfo,
    CancellationToken,
    Chat,
    ClientOptions,
    GcpAdcCredential,
    LlmProviderError,
    LlmRequest,
    Mcp,
    McpServer,
    Message,
    OauthBearerCredential,
    Provider,
    RetryContext,
    RetryDecision,
    RetryDecisionStop,
    SpeechFormat,
    SpeechRequest,
    StreamAggregator,
    ToolUseDeltaChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    anthropic,
    openai_compatible,
)
from descoped_llm_client._redact import Secrets
from descoped_llm_client.adapters.openai_chat import OpenAiChatProvider
from descoped_llm_client.egress import ResponseStream
from descoped_llm_client.error import (
    AggregatorError,
    ParseErrorDetail,
    StatusErrorDetail,
    TransientErrorDetail,
)

# The type of the conftest fixture of that name.
FrameLocalsHolding = Callable[[BaseException, str, str], list[tuple[str, str]]]

KEY = "local-key-0451"
TOKEN = "mcp-token-0451"
REQUEST = LlmRequest(model="m", messages=[Message.user("ping")], max_tokens=16)


def _chat(provider: Provider) -> Chat:
    chat = provider.chat()
    assert chat is not None
    return chat


@asynccontextmanager
async def _server(
    status: int,
    body: str,
    *,
    content_type: str = "application/json",
    before_body: Callable[[], object] = lambda: None,
    ready: asyncio.Event | None = None,
) -> AsyncGenerator[str]:
    """A loopback server that answers each request with ``status`` and ``body``, the body once
    ``ready`` is set."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            for line in head.split(b"\r\n"):
                name, _, value = line.partition(b":")
                if name.lower() == b"content-length":
                    await reader.readexactly(int(value))
            before_body()
            writer.write(
                f"HTTP/1.1 {status} X\r\ncontent-type: {content_type}\r\n"
                "connection: close\r\n\r\n".encode()
            )
            await writer.drain()
            if ready is not None:
                await ready.wait()
            writer.write(body.encode())
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        server.close()
        await server.wait_closed()


class _Seen:
    """A limiter and a retry policy that keep the errors they are given."""

    def __init__(self) -> None:
        self.released: list[LlmProviderError | None] = []
        self.decided: list[LlmProviderError] = []

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> _Seen:
        return self

    def release(self, outcome: AttemptOutcome) -> None:
        self.released.append(outcome.error)

    def decide(self, context: RetryContext) -> RetryDecision:
        self.decided.append(context.error)
        return RetryDecisionStop()

    def options(self) -> ClientOptions:
        return ClientOptions(limiter=self, retry_policy=self)


def _assert_unchained(error: LlmProviderError) -> None:
    assert error.__cause__ is None
    assert error.__context__ is None


def test_the_longer_secret_first_and_never_searches_a_replacement() -> None:
    secrets = Secrets([ApiKeyCredential("api"), OauthBearerCredential("api-token")])
    error = secrets.clean(LlmProviderError.http("api-token, api; café \ud800"))
    assert (
        error.detail
        == LlmProviderError.http("<redacted:oauth_bearer>, <redacted:api_key>; café \ud800").detail
    )
    assert repr(secrets) == "<redacted>"


def test_a_secret_that_is_not_there_is_not_searched_again_for_each_one_that_is() -> None:
    secrets = Secrets([ApiKeyCredential(KEY), OauthBearerCredential(TOKEN)])
    text = f"{KEY} " * 200_000
    started = time.monotonic()
    cleaned = secrets.clean(LlmProviderError.parse(text))
    # Searched again each time it takes over ten seconds.
    assert time.monotonic() - started < 3
    assert cleaned.detail == ParseErrorDetail("<redacted:api_key> " * 200_000)


@pytest.mark.parametrize(
    "make",
    [
        LlmProviderError.configuration,
        lambda text: LlmProviderError.transient(500, text),
        lambda text: LlmProviderError.status_error(400, text),
        LlmProviderError.parse,
        LlmProviderError.http,
        LlmProviderError.internal,
    ],
)
def test_every_kind_with_a_text_is_cleaned(make: Callable[[str], LlmProviderError]) -> None:
    secrets = Secrets([GcpAdcCredential("project", "global", access_token=KEY)])
    cleaned = secrets.clean(make(f"bad {KEY}"))
    assert cleaned.detail == make("bad <redacted:gcp_adc>").detail
    assert KEY not in f"{cleaned} {cleaned!r} {cleaned.detail!r}"
    other = make("no secret")
    assert secrets.clean(other) is other


def test_the_copy_outlives_its_credential_until_it_is_wiped() -> None:
    credential = ApiKeyCredential(KEY)
    secrets = Secrets([credential])
    credential.close()
    buffers = [secret for secret, _ in secrets._secrets]
    assert str(secrets.clean(LlmProviderError.parse(KEY))) == "parse error: <redacted:api_key>"
    # A close from another thread can empty a buffer while an error is cleaned.
    for buffer in buffers:
        buffer.clear()
    assert str(secrets.clean(LlmProviderError.parse("text"))) == "parse error: text"
    secrets.wipe()
    assert secrets._secrets == []


def test_wiping_overwrites_and_empties_the_copies() -> None:
    secrets = Secrets([ApiKeyCredential(KEY), OauthBearerCredential(TOKEN)])
    buffers = [secret for secret, _ in secrets._secrets]
    secrets.wipe()
    assert buffers == [bytearray(), bytearray()]


def test_a_closed_credential_and_a_gcp_adc_without_a_token_have_no_secret() -> None:
    closed = ApiKeyCredential(KEY)
    closed.close()
    error = LlmProviderError.parse("text")
    assert Secrets([closed, GcpAdcCredential("project", "global")]).clean(error) is error


@pytest.mark.parametrize("streaming", [False, True], ids=["unary", "stream"])
async def test_an_mcp_token_closed_while_the_call_is_out(
    streaming: bool, frame_locals_holding: FrameLocalsHolding
) -> None:
    token = OauthBearerCredential(TOKEN)
    server = McpServer(name="docs", url="https://mcp.example.com/mcp", authorization=token)
    request = LlmRequest(
        model="m",
        messages=[Message.user("ping")],
        max_tokens=16,
        provider_tools=[Mcp(servers=[server])],
    )
    body = f'{{"error":{{"type":"invalid_request_error","message":"{TOKEN} and {KEY}"}}}}'
    async with (
        _server(400, body, before_body=token.close) as url,
        anthropic(KEY, base_url=url) as provider,
    ):
        chat = _chat(provider)
        call = chat.dispatch_stream if streaming else chat.dispatch
        with pytest.raises(LlmProviderError) as info:
            await call(request)
    assert info.value.detail == StatusErrorDetail(
        400, "invalid_request_error: <redacted:oauth_bearer> and <redacted:api_key>"
    )
    _assert_unchained(info.value)
    assert frame_locals_holding(info.value, TOKEN, __file__) == []


async def test_an_error_event_after_the_provider_was_closed(
    frame_locals_holding: FrameLocalsHolding,
) -> None:
    seen, ready = _Seen(), asyncio.Event()
    event = f'data: {{"error":{{"message":"refused {KEY}","code":401}}}}\n\n'
    async with _server(200, event, content_type="text/event-stream", ready=ready) as url:
        provider = openai_compatible(url, api_key=KEY, options=seen.options())
        stream = await _chat(provider).dispatch_stream(REQUEST)
        assert isinstance(stream, ResponseStream)
        await anext(stream)
        # The provider's own copy of the key is gone; its connections stay, or nothing would come.
        assert isinstance(provider, OpenAiChatProvider)
        assert provider._credential is not None
        provider._credential.close()
        ready.set()
        with pytest.raises(LlmProviderError) as info:
            await anext(stream)
        await provider.aclose()
    assert info.value.detail == StatusErrorDetail(401, "refused <redacted:api_key>")
    assert seen.released == [info.value]
    assert stream._secrets._secrets == []
    _assert_unchained(info.value)
    assert frame_locals_holding(info.value, KEY, __file__) == []


async def test_a_stream_closed_before_it_was_read_wipes_its_copies() -> None:
    async with (
        _server(200, "", content_type="text/event-stream") as url,
        openai_compatible(url, api_key=KEY) as provider,
    ):
        stream = await _chat(provider).dispatch_stream(REQUEST)
        assert isinstance(stream, ResponseStream)
        assert len(stream._secrets._secrets) == 1
        await stream.aclose()
        assert stream._secrets._secrets == []


async def test_the_limiter_and_the_retry_policy_see_the_cleaned_error() -> None:
    seen = _Seen()
    async with (
        _server(500, f'{{"error":{{"message":"sent {KEY}"}}}}') as url,
        openai_compatible(url, api_key=KEY, options=seen.options()) as provider,
    ):
        chat = _chat(provider)
        with pytest.raises(LlmProviderError) as info:
            await chat.dispatch(REQUEST)
    assert info.value.detail == TransientErrorDetail(500, "sent <redacted:api_key>")
    assert seen.released == [info.value]
    assert seen.decided == [info.value]


async def test_an_error_inside_a_2xx_body(frame_locals_holding: FrameLocalsHolding) -> None:
    seen = _Seen()
    async with (
        _server(200, f'{{"error":{{"code":400,"message":"sent {KEY}"}}}}') as url,
        openai_compatible(url, api_key=KEY, options=seen.options()) as provider,
    ):
        chat = _chat(provider)
        with pytest.raises(LlmProviderError) as info:
            await chat.dispatch(REQUEST)
    assert info.value.detail == StatusErrorDetail(400, "sent <redacted:api_key>")
    assert seen.released == [info.value]
    _assert_unchained(info.value)
    assert frame_locals_holding(info.value, KEY, __file__) == []


async def test_a_2xx_body_that_is_not_json_is_not_chained(
    frame_locals_holding: FrameLocalsHolding,
) -> None:
    """The cause would be a `JSONDecodeError`, whose ``doc`` is the whole body."""
    async with (
        _server(200, f"{KEY} is refused") as url,
        openai_compatible(url, api_key=KEY) as provider,
    ):
        chat = _chat(provider)
        with pytest.raises(LlmProviderError) as info:
            await chat.dispatch(REQUEST)
    assert isinstance(info.value.detail, ParseErrorDetail)
    assert KEY not in str(info.value)
    _assert_unchained(info.value)
    assert frame_locals_holding(info.value, KEY, __file__) == []


async def test_a_2xx_answer_that_a_speech_stream_refuses(
    frame_locals_holding: FrameLocalsHolding,
) -> None:
    seen = _Seen()
    async with (
        _server(200, f'{{"error":{{"code":400,"message":"sent {KEY}"}}}}') as url,
        openai_compatible(url, api_key=KEY, options=seen.options()) as provider,
    ):
        generator = provider.speech_generator()
        assert generator is not None
        request = SpeechRequest(model="m", input="hi", voice="v", format=SpeechFormat.MP3)
        with pytest.raises(LlmProviderError) as info:
            await generator.generate_speech_stream(request)
    assert "<redacted:api_key>" in str(info.value)
    assert KEY not in str(info.value)
    assert seen.released == [info.value]
    _assert_unchained(info.value)
    assert frame_locals_holding(info.value, KEY, __file__) == []


@pytest.mark.parametrize(
    "args",
    [f'"{KEY}"', f'["{KEY}"]', KEY, f'{{"a":{KEY}}}', f'{{"a":"{KEY}', f"{{}}{KEY}", "4511"],
)
def test_an_error_about_tool_arguments_quotes_none_of_them(args: str) -> None:
    # The aggregator knows no secret (spec §4.2).
    aggregator = StreamAggregator()
    aggregator.push(ToolUseStartChunk(id="t", name="f"))
    aggregator.push(ToolUseDeltaChunk(args))
    with pytest.raises(AggregatorError) as info:
        aggregator.push(ToolUseStopChunk())
    for piece in ("loc", "key-", "451"):
        assert piece not in f"{info.value} {info.value!r}"

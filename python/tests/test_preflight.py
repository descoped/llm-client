"""A non-finite sampling value is refused pre-flight (spec §2.5 step 6): JSON cannot carry it."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest

from descoped_llm_client import (
    Base64Source,
    CancellationToken,
    Citation,
    ComputerEnvironment,
    ComputerUse,
    EmbeddingRequest,
    FileSearch,
    ImageRequest,
    ImageSize,
    LlmProviderError,
    LlmRequest,
    Message,
    Provider,
    RecordingProvider,
    Role,
    Sampling,
    TextBlock,
    ToolResultBlock,
    TranscriptionRequest,
    WebFetch,
    WebSearch,
    anthropic,
    openai_compatible,
    openrouter,
    preflight_check,
)


def _preflight(provider: Provider, request: LlmRequest) -> None:
    """The pre-flight of a unary request to the provider's chat."""
    chat = provider.chat()
    assert chat is not None
    preflight_check(chat, provider.kind(), provider.auth_mode(), request, False)


@pytest.mark.parametrize(
    "sampling",
    [
        Sampling(temperature=math.nan),
        Sampling(temperature=math.inf),
        Sampling(top_p=-math.inf),
        Sampling(top_p=math.nan),
    ],
)
@pytest.mark.parametrize(
    "make",
    [lambda: openai_compatible("http://127.0.0.1:1"), lambda: openrouter("sk-or-preflight-test")],
)
def test_non_finite_sampling_is_refused_as_configuration(sampling: Sampling, make) -> None:
    provider = make()
    request = LlmRequest(model="m", messages=[Message.user("hi")], max_tokens=16, sampling=sampling)
    with pytest.raises(LlmProviderError) as exc:
        _preflight(provider, request)
    assert exc.value.kind == "configuration"


def test_finite_sampling_passes() -> None:
    provider = openai_compatible("http://127.0.0.1:1")
    request = LlmRequest(
        model="m",
        messages=[Message.user("hi")],
        max_tokens=16,
        sampling=Sampling(temperature=0.7, top_p=1.0),
    )
    _preflight(provider, request)


def test_text_in_the_media_of_a_tool_result_is_refused() -> None:
    media: Any = (TextBlock(text="more"),)
    result = ToolResultBlock(tool_use_id="c1", output="ok", is_error=False, media=media)
    request = LlmRequest(model="m", messages=[Message.tool_results([result])], max_tokens=16)
    with pytest.raises(LlmProviderError) as exc:
        _preflight(anthropic("sk-ant-preflight-test"), request)
    assert exc.value.kind == "configuration"


@pytest.mark.parametrize(
    "build",
    [
        lambda: ComputerUse(ComputerEnvironment.BROWSER, excluded_actions="click"),
        lambda: WebSearch(allowed_domains="example.com"),
        lambda: WebFetch(blocked_domains="example.com"),
        lambda: FileSearch(stores="vs_1"),
    ],
)
def test_a_string_in_place_of_a_list_of_strings_is_refused(build) -> None:
    with pytest.raises(LlmProviderError) as exc:
        build()
    assert exc.value.kind == "configuration"


@pytest.mark.parametrize(
    "fields",
    [
        {"inputs": "one text"},
        {"inputs": [1, 2]},
        {"inputs": ["a"], "dimensions": 2.5},
        {"inputs": ["a"], "dimensions": True},
    ],
)
async def test_an_embedding_request_of_the_wrong_types_is_refused(fields: Any) -> None:
    embedder = openai_compatible("http://127.0.0.1:1").embedder()
    assert embedder is not None
    with pytest.raises(LlmProviderError) as exc:
        await embedder.embed(EmbeddingRequest("m", **fields))
    assert exc.value.kind == "configuration"


_RECORDING = Base64Source(media_type="audio/wav", data="UklGRg==")


@pytest.mark.parametrize(
    "fields",
    [
        {"audio": "UklGRg=="},
        {"audio": Base64Source(media_type="audio/wav", data=b"RIFF")},  # ty: ignore[invalid-argument-type]
        {"audio": _RECORDING, "languages": "en"},
        {"audio": _RECORDING, "prompt": 1},
    ],
)
async def test_a_transcription_request_of_the_wrong_types_is_refused(fields: Any) -> None:
    transcriber = openai_compatible("http://127.0.0.1:1").transcriber()
    assert transcriber is not None
    with pytest.raises(LlmProviderError) as exc:
        await transcriber.transcribe(TranscriptionRequest("m", **fields))
    assert exc.value.kind == "configuration"


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": 1},
        {"size": "1024x1024"},
        {"size": ImageSize(1.5, 1)},  # ty: ignore[invalid-argument-type]
        {"count": "2"},
        {"quality": 1},
        {"background": "opaque"},
        {"output_format": "png"},
        {"images": "iVBORw0KGgo="},
    ],
)
async def test_an_image_request_of_the_wrong_types_is_refused(fields: Any) -> None:
    generator = openrouter("sk-or").image_generator()
    assert generator is not None
    request: dict[str, Any] = {"model": "m", "prompt": "a circle", **fields}
    with pytest.raises(LlmProviderError) as exc:
        await generator.generate_image(ImageRequest(**request))
    assert exc.value.kind == "configuration"


@pytest.mark.parametrize(
    ("make", "fields"),
    [
        (anthropic, lambda n: {"max_tokens": n}),
        (openrouter, lambda n: {"sampling": Sampling(top_k=n)}),  # Anthropic has no top_k
        (anthropic, lambda n: {"provider_tools": [WebSearch(max_uses=n)]}),
        (anthropic, lambda n: {"provider_tools": [WebFetch(max_uses=n)]}),
        (anthropic, lambda n: {"provider_tools": [WebFetch(max_content_tokens=n)]}),
    ],
)
def test_a_count_outside_its_range_is_refused_as_configuration(make, fields) -> None:
    """The integers of a request are bounded alike in every language (spec §2.4), also when code
    sets them; the shared cases read them from JSON."""
    provider = make("sk-preflight-test")

    def check(n: Any) -> None:
        request = LlmRequest(model="m", messages=[Message.user("hi")], max_tokens=16)
        _preflight(provider, dataclasses.replace(request, **fields(n)))

    check(2**31 - 1)
    for n in (2**31, -1, 16.5, True):
        with pytest.raises(LlmProviderError) as exc:
            check(n)
        assert exc.value.kind == "configuration"


@pytest.mark.parametrize(
    ("bound", "fields"),
    [
        (2**53 - 1, lambda n: Citation(page=n)),
        (2**53 - 1, lambda n: Citation(start=n)),
        (2**53 - 1, lambda n: Citation(end=n)),
        (2**31 - 1, lambda n: EmbeddingRequest("m", ["hi"], dimensions=n)),
        (2**31 - 1, lambda n: ImageRequest("m", "a circle", count=n)),
        (2**31 - 1, lambda n: ImageRequest("m", "a circle", size=ImageSize(n, 1))),
        (2**31 - 1, lambda n: ImageRequest("m", "a circle", size=ImageSize(1, n))),
        (2**53 - 1, lambda n: ImageRequest("m", "a circle", seed=n)),
    ],
)
async def test_an_integer_of_a_citation_an_embedding_or_an_image_outside_its_range_is_refused(
    bound, fields
) -> None:
    # Nothing listens there, so a request that passes the checks ends in a transport error.
    provider = openai_compatible("http://127.0.0.1:1")

    async def refused(n: Any) -> bool:
        try:
            match fields(n):
                case Citation() as citation:
                    answer = Message(Role.ASSISTANT, (TextBlock("hi", citations=(citation,)),))
                    _preflight(provider, LlmRequest("m", [Message.user("hi"), answer], 16))
                case EmbeddingRequest() as embedding:
                    embedder = provider.embedder()
                    assert embedder is not None
                    await embedder.embed(embedding)
                case ImageRequest() as image:
                    generator = provider.image_generator()
                    assert generator is not None
                    await generator.generate_image(image)
        except LlmProviderError as err:
            return err.kind == "configuration"
        return False

    assert not await refused(bound)
    for n in (bound + 1, -1, 1.5, True):
        assert await refused(n)


@pytest.mark.parametrize(
    "refused",
    [
        LlmRequest("m", [Message.user("hi")], 16, sampling=Sampling(temperature=math.nan)),
        LlmRequest("m", [Message.user("a\ud800b")], 16),
    ],
)
async def test_a_recorder_refuses_with_the_error_of_its_provider(refused: LlmRequest) -> None:
    """The digest of such a request cannot be written: the recorder leaves the refusal to the
    provider it wraps."""
    cancelled = CancellationToken()
    cancelled.cancel()
    async with RecordingProvider(openai_compatible("http://127.0.0.1:1")) as recorder:
        chat = recorder.chat()
        assert chat is not None
        for cancel, kind in ((None, "configuration"), (cancelled, "cancelled")):
            with pytest.raises(LlmProviderError) as exc:
                await chat.dispatch(refused, cancel)
            assert exc.value.kind == kind


async def test_a_refused_provider_option_is_named_without_its_value() -> None:
    """Spec §7, provider options."""
    options = {"messages": [{"content": "s3cret"}]}
    request = LlmRequest("m", [Message.user("hi")], 16, provider_options=options)
    async with openai_compatible("http://127.0.0.1:1") as provider:
        chat = provider.chat()
        assert chat is not None
        with pytest.raises(LlmProviderError) as info:
            await chat.dispatch(request)
    assert info.value.kind == "configuration"
    assert "messages" in str(info.value)
    assert "s3cret" not in str(info.value) + repr(info.value)

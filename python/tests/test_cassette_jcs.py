"""Cassettes beyond what the TCK vectors can express: digest numbers, copies, and what the
recording and replay providers give out."""

from __future__ import annotations

from typing import Any

import pytest

from descoped_llm_client import (
    CancellationToken,
    Chat,
    LlmCassette,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    ModelInfo,
    Provider,
    ProviderAuthMode,
    ProviderKind,
    RecordingProvider,
    ReplayProvider,
    ToolUseBlock,
    request_digest,
)
from descoped_llm_client.cassette import _jcs_number
from descoped_llm_client.error import InternalErrorDetail


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


def test_jcs_refuses_an_integer_beyond_double_range() -> None:
    with pytest.raises(LlmProviderError) as info:
        _jcs_number(10**400)
    assert isinstance(info.value.detail, InternalErrorDetail)


def _tool_input(response: LlmResponse) -> dict[str, Any]:
    block = response.content[0]
    assert isinstance(block, ToolUseBlock)
    return block.input


async def test_cassette_responses_are_copies() -> None:
    """A caller's change to a response never reaches a recording or a cassette.

    docs/guide/cassettes.md: each entry holds a copy of the LlmResponse.
    """
    request = LlmRequest.from_dict(
        {
            "model": "gpt-test",
            "messages": [{"role": "user", "content": [{"kind": "text", "text": "weather"}]}],
            "max_tokens": 32,
            "tools": [],
            "response_format": {"kind": "auto"},
            "sampling": {},
        }
    )
    tool_use = {"kind": "tool_use", "id": "t1", "name": "get_weather"}
    response = {
        "content": [{**tool_use, "input": {"city": "Oslo", "days": ["mon"]}}],
        "finish_reason": {"kind": "tool_use"},
        "usage": {"input_tokens": 1, "output_tokens": 1, "cached_tokens": 0},
        "model_id": "gpt-test",
    }
    source = LlmCassette.from_dict(
        {
            "scenario": "copies",
            "capabilities": ["streaming"],
            "entries": [{"request_digest": request_digest(request), "response": response}],
        }
    )
    async with RecordingProvider(ReplayProvider(ProviderKind.OPENAI, source)) as recorder:
        got = _tool_input(await _chat(recorder).dispatch(request))
        got["city"] = "Bergen"
        got["days"][0] = "tue"
        assert _tool_input(source.entries[0].response) == {"city": "Oslo", "days": ["mon"]}
        recorded = recorder.into_cassette("copies").entries[0].response
        assert _tool_input(recorded) == {"city": "Oslo", "days": ["mon"]}
        _tool_input(recorded)["city"] = "Tromsø"
        again = recorder.into_cassette("copies").entries[0].response
        assert _tool_input(again)["city"] == "Oslo"


class _ModelsOnly(Provider):
    """A caller's own provider that offers no call interface: every one defaults to absent."""

    def name(self) -> str:
        return "models-only"

    def kind(self) -> ProviderKind:
        return ProviderKind.OPENAI

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.UNSPECIFIED

    async def list_models(self, cancel: CancellationToken | None = None) -> list[ModelInfo]:
        del cancel
        return [ModelInfo(id="m")]


async def test_a_recorder_gives_out_what_its_provider_gives_out() -> None:
    """spec §2.5 and §6.4: absent stays absent, and a cassette without a chat is empty."""
    async with RecordingProvider(_ModelsOnly()) as recorder:
        assert recorder.chat() is None
        assert recorder.embedder() is None
        assert [model.id for model in await recorder.list_models()] == ["m"]
        cassette = recorder.into_cassette("none")
    assert cassette.capabilities == frozenset()
    assert cassette.entries == ()


async def test_a_replay_gives_out_its_chat_and_nothing_else() -> None:
    cassette = LlmCassette(scenario="empty", capabilities=frozenset(), entries=())
    async with ReplayProvider(ProviderKind.OPENAI, cassette) as replay:
        assert replay.chat().capabilities() == frozenset()
        assert replay.embedder() is None
        assert replay.transcriber() is None
        assert replay.image_generator() is None
        assert replay.speech_generator() is None

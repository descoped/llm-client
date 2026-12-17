"""Cassette digest number formatting beyond what the TCK vectors can express."""

from __future__ import annotations

from typing import Any

import pytest

from descoped_llm_client import (
    LlmCassette,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    ProviderKind,
    RecordingProvider,
    ReplayProvider,
    ToolUseBlock,
    request_digest,
)
from descoped_llm_client.cassette import _jcs_number
from descoped_llm_client.error import InternalErrorDetail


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
            "capabilities": ["basic_completion"],
            "entries": [{"request_digest": request_digest(request), "response": response}],
        }
    )
    async with RecordingProvider(ReplayProvider(ProviderKind.OPENAI, source)) as recorder:
        got = _tool_input(await recorder.dispatch(request))
        got["city"] = "Bergen"
        got["days"][0] = "tue"
        assert _tool_input(source.entries[0].response) == {"city": "Oslo", "days": ["mon"]}
        recorded = recorder.into_cassette("copies").entries[0].response
        assert _tool_input(recorded) == {"city": "Oslo", "days": ["mon"]}
        _tool_input(recorded)["city"] = "Tromsø"
        again = recorder.into_cassette("copies").entries[0].response
        assert _tool_input(again)["city"] == "Oslo"

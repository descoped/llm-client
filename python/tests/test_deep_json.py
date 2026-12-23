"""JSON that is nested deeper than the interpreter recurses: ``configuration`` in a request,
``parse`` in an answer, never a ``RecursionError`` (spec §2.6). How deep that is depends on the
interpreter, so the TCK has no case.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    Chat,
    ChatCapability,
    FinishReasonToolUse,
    LlmCassette,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    Message,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RecordingProvider,
    ReplayProvider,
    TokenUsage,
    ToolDefinition,
    ToolUseBlock,
    create_provider,
)
from descoped_llm_client.adapters import _common, _errors
from descoped_llm_client.adapters._common import answer_in_string
from descoped_llm_client.adapters._errors import error_after_head
from descoped_llm_client.adapters.system_one import _error_text

_CHAT_KINDS = [kind for kind in ProviderKind if kind is not ProviderKind.SYSTEM_ONE]


def _nested(levels: int, wrap: Callable[[Any], Any]) -> Any:
    value: Any = {}
    for _ in range(levels):
        value = wrap(value)
    return value


def _chat(provider: Provider) -> Chat:
    chat = provider.chat()
    assert chat is not None
    return chat


def _provider(kind: ProviderKind, base_url: str) -> Provider:
    profile = ProviderProfile.create(ProviderProfileParams(id="p", kind=kind, base_url=base_url))
    return create_provider(profile, ApiKeyCredential("sk-test"))


@pytest.mark.parametrize("kind", _CHAT_KINDS)
async def test_a_tool_schema_that_is_nested_too_deeply_is_configuration(kind: ProviderKind) -> None:
    deep = _nested(200_000, lambda items: {"type": "array", "items": items})
    schema = {
        "type": "object",
        "properties": {"a": deep},
        "required": ["a"],
        "additionalProperties": False,
    }
    request = LlmRequest(
        model="m",
        messages=[Message.user("a")],
        max_tokens=16,
        tools=[ToolDefinition(name="f", description="", input_schema=schema)],
    )
    async with _provider(kind, "http://127.0.0.1:1") as provider:
        for call in (_chat(provider).dispatch, _chat(provider).dispatch_stream):
            with pytest.raises(LlmProviderError) as caught:
                await call(request)
            assert caught.value.kind == "configuration"


def _too_deep(*_args: Any, **_kwargs: Any) -> str:
    raise RecursionError


def test_json_of_an_answer_that_is_nested_too_deeply_is_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Some interpreters read JSON that is nested deeper than they can write.
    body = json.dumps({"detail": {"a": 1}}).encode()
    monkeypatch.setattr(_common.json, "dumps", _too_deep)
    monkeypatch.setattr(_errors.json, "dumps", _too_deep)
    with pytest.raises(LlmProviderError) as caught:
        answer_in_string({})
    assert caught.value.kind == "parse"
    error = error_after_head(
        ProviderKind.OPENAI, {"message": "m"}, lambda _: LlmProviderError.cancelled()
    )
    assert error.kind == "parse"
    assert _error_text(body) == body.decode()


class _Answering(ReplayProvider):
    """Gives one answer to every call, for a recorder to wrap."""

    def __init__(self, answer: LlmResponse) -> None:
        super().__init__(ProviderKind.OPENAI, LlmCassette("none", frozenset(), ()))
        self._answer = answer

    def chat(self) -> Any:
        return self

    def capabilities(self) -> frozenset[ChatCapability]:
        return frozenset()

    async def dispatch(self, _request: Any, cancel: Any = None) -> LlmResponse:
        return self._answer


async def test_a_deep_answer_is_recorded_and_replayed() -> None:
    deep = _nested(20_000, lambda a: {"a": [a]})
    answer = LlmResponse(
        content=(ToolUseBlock(id="c", name="f", input={"top": deep}),),
        finish_reason=FinishReasonToolUse(),
        usage=TokenUsage(),
        model_id="m",
    )
    request = LlmRequest(model="m", messages=[Message.user("a")], max_tokens=16)
    async with RecordingProvider(_Answering(answer)) as recorder:
        await _chat(recorder).dispatch(request)
        cassette = recorder.into_cassette("deep")
    async with ReplayProvider(ProviderKind.OPENAI, cassette) as replay:
        given = await _chat(replay).dispatch(request)
    block = given.content[0]
    assert isinstance(block, ToolUseBlock)
    levels, node, original = 0, block.input["top"], deep
    while node:
        assert node is not original
        node, original, levels = node["a"][0], original["a"][0], levels + 1
    assert levels == 20_000

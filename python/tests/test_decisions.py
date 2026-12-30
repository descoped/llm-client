"""Decisions (spec §7.6): the request rules, the System One body and answer, errors, and what a
`system_one`, `openrouter` or `openai` provider gives out. The TCK pins the shared cases; these
pin the Python forms."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace

import pytest

from descoped_llm_client import (
    Base64Source,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionCapabilities,
    DecisionRequest,
    DecisionResponse,
    DecisionUsage,
    GcpAdcCredential,
    ImagePart,
    JsonPart,
    JsonState,
    LlmCassette,
    LlmProviderError,
    LlmRequest,
    Message,
    OauthBearerCredential,
    PartsState,
    ProviderAuthMode,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    QuestionType,
    RecordingProvider,
    RefusedAnswer,
    ReplayProvider,
    ScoreQuestion,
    StatePart,
    TextPart,
    TextState,
    TokenUsage,
    UpstreamRoute,
    UrlSource,
    YesNoAnswer,
    YesNoQuestion,
    azure_openai,
    check_decision_request,
    create_provider,
    openai,
    openai_compatible,
    openrouter,
    parse_decision,
    preflight_check,
    system_one,
)
from descoped_llm_client.adapters._common import json_body
from descoped_llm_client.adapters._errors import openrouter_error_message
from descoped_llm_client.adapters._openai_decisions import over_context, request_body
from descoped_llm_client.adapters.openai_chat import (
    OpenAiChatProvider,
    parse_decision_answer,
)
from descoped_llm_client.adapters.openai_responses import OpenAiResponsesProvider
from descoped_llm_client.adapters.system_one import (
    SystemOneProvider,
    _classify_error,
    _error_text,
    _request_body,
)
from descoped_llm_client.egress import ErrorResponse

ALL = DecisionCapabilities(
    question_types=frozenset(QuestionType),
    yes_no_definitions=True,
    state_json=True,
    state_parts=True,
    refusal=True,
)


def _request(*questions: YesNoQuestion | ChoiceQuestion | ScoreQuestion) -> DecisionRequest:
    return DecisionRequest(model="m", state=TextState("state"), questions=questions)


def _refused(request: DecisionRequest, capabilities: DecisionCapabilities = ALL) -> str:
    with pytest.raises(LlmProviderError) as err:
        check_decision_request(request, capabilities)
    assert err.value.kind == "configuration"
    return str(err.value)


def test_the_body_keeps_the_order_of_questions_and_options() -> None:
    request = _request(
        ScoreQuestion(id="z", instructions="x", levels=("low", "high")),
        ChoiceQuestion(
            id="b",
            instructions="x",
            options=(ChoiceOption("zeta"), ChoiceOption("alpha", description="A")),
        ),
        YesNoQuestion(id="a", instructions="x", true_means="yes"),
    )
    assert json_body(_request_body(request)) == (
        b'{"model":"m","state":"state","questions":{'
        b'"z":{"type":"score","instructions":"x","criteria":["low","high"]},'
        b'"b":{"type":"choice","instructions":"x","criteria":{"zeta":null,"alpha":"A"}},'
        b'"a":{"type":"noul","instructions":"x","criteria":{"true":"yes"}}}}'
    )
    with_options = DecisionRequest(
        model="m",
        state=TextState("state"),
        questions=request.questions,
        provider_options={"questions": {"b": {"criteria": {"beta": "B"}}, "y": {}}},
    )
    body = json_body(_request_body(with_options)).decode()
    assert '"criteria":{"zeta":null,"alpha":"A","beta":"B"}' in body
    assert '"criteria":{"true":"yes"}},"y":{}}' in body


def test_structure_is_checked_before_capabilities() -> None:
    none = DecisionCapabilities(
        question_types=frozenset(),
        yes_no_definitions=True,
        state_json=True,
        state_parts=True,
        refusal=True,
    )
    assert "question id" in _refused(_request(YesNoQuestion(id="a b", instructions="x")), none)
    yes_no = _request(YesNoQuestion(id="ab", instructions="x"))
    assert "no yes_no questions" in _refused(yes_no, none)
    no_definitions = DecisionCapabilities(
        question_types=frozenset(QuestionType),
        yes_no_definitions=False,
        state_json=True,
        state_parts=True,
        refusal=True,
    )
    defined = _request(YesNoQuestion(id="a", instructions="x", false_means="no"))
    assert "definitions" in _refused(defined, no_definitions)


def test_a_json_state_holds_only_what_json_carries() -> None:
    def state(value: object) -> DecisionRequest:
        return DecisionRequest(
            model="m", state=JsonState(value), questions=(YesNoQuestion(id="a", instructions="x"),)
        )

    check_decision_request(state({"a": [1, 2.5, None, True, "x"]}), ALL)
    assert "NaN" in _refused(state({"a": [math.nan]}))
    assert "NaN" in _refused(state([math.inf]))
    assert "cannot carry" in _refused(state({"a": {1, 2}}))
    assert "object key" in _refused(state({1: "a"}))
    assert "object or an array" in _refused(state("text"))
    deep: list[object] = []
    for _ in range(63):
        deep = [deep]
    check_decision_request(state(deep), ALL)
    assert "64 levels" in _refused(state([deep]))


def test_mistyped_parts_are_refused_before_the_network() -> None:
    assert "ChoiceOption" in _refused(
        _request(ChoiceQuestion(id="a", instructions="x", options=("p", "q")))  # ty: ignore[invalid-argument-type]
    )
    assert "levels" in _refused(_request(ScoreQuestion(id="a", instructions="x", levels="ab")))
    assert "questions" in _refused(
        DecisionRequest(model="m", state=TextState("s"), questions=("a",))  # ty: ignore[invalid-argument-type]
    )


def _parts(*parts: StatePart) -> DecisionRequest:
    return DecisionRequest(
        model="m", state=PartsState(parts), questions=(YesNoQuestion(id="a", instructions="x"),)
    )


def test_mistyped_parts_of_a_state_are_refused() -> None:
    assert "NaN" in _refused(_parts(JsonPart({"a": math.nan})))
    assert "only StateParts" in _refused(_parts("text"))  # ty: ignore[invalid-argument-type]
    assert "Base64Source" in _refused(_parts(ImagePart("a.png")))  # ty: ignore[invalid-argument-type]
    assert "must be texts" in _refused(
        _parts(ImagePart(Base64Source("image/png", b"x")))  # ty: ignore[invalid-argument-type]
    )
    assert "url" in _refused(_parts(ImagePart(UrlSource(None))))  # ty: ignore[invalid-argument-type]
    assert "list of parts" in _refused(replace(_parts(), state=PartsState("text")))  # ty: ignore[invalid-argument-type]
    check_decision_request(replace(_parts(), state=PartsState([TextPart("x")])), ALL)


def test_a_state_of_parts_is_checked_before_it_is_refused_as_not_offered() -> None:
    none = replace(ALL, state_parts=False)
    assert "at least one part" in _refused(_parts(), none)
    assert "no state made of parts" in _refused(_parts(TextPart("x")), none)


def test_a_state_of_parts_decodes_from_its_json_form() -> None:
    request = DecisionRequest.from_dict(
        {
            "model": "m",
            "state": {
                "kind": "parts",
                "parts": [
                    {"kind": "text", "text": "a"},
                    {"kind": "json", "value": {"b": 1}},
                    {
                        "kind": "image",
                        "source": {"kind": "base64", "media_type": "image/png", "data": "AA=="},
                    },
                ],
            },
            "questions": [],
        }
    )
    assert request.state == PartsState(
        (TextPart("a"), JsonPart({"b": 1}), ImagePart(Base64Source("image/png", "AA==")))
    )


def test_the_json_form_leaves_out_what_is_absent() -> None:
    response = DecisionResponse(
        answers=(
            YesNoAnswer("a", probability=0.5),
            ChoiceAnswer("b", probabilities=(ChoiceProbability("p", 1.0),)),
            RefusedAnswer("c", vendor={"reason": "r"}),
        ),
        usage=DecisionUsage(input_tokens=7, cached_input_tokens=2),
    )
    assert response.to_dict() == {
        "answers": [
            {"kind": "yes_no", "id": "a", "probability": 0.5},
            {"kind": "choice", "id": "b", "probabilities": [{"name": "p", "probability": 1.0}]},
            {"kind": "refused", "id": "c", "vendor": {"reason": "r"}},
        ],
        "usage": {"input_tokens": 7, "cached_input_tokens": 2},
    }
    assert response.answer("b") is response.answers[1]
    assert response.answer("d") is None
    assert DecisionUsage(input_tokens=7, cached_input_tokens=2).to_token_usage() == TokenUsage(
        input_tokens=7, cached_tokens=2
    )


def test_the_request_decodes_from_its_json_form() -> None:
    request = DecisionRequest.from_dict(
        {
            "model": "m",
            "state": {"kind": "json", "value": {"a": 1}},
            "questions": [
                {"kind": "yes_no", "id": "a", "instructions": "x", "true_means": "y"},
                {"kind": "choice", "id": "b", "instructions": "x", "options": [{"name": "p"}]},
                {"kind": "score", "id": "c", "instructions": "x", "levels": ["l", "h"]},
            ],
        }
    )
    assert request.state == JsonState({"a": 1})
    assert request.questions == (
        YesNoQuestion(id="a", instructions="x", true_means="y"),
        ChoiceQuestion(id="b", instructions="x", options=(ChoiceOption("p"),)),
        ScoreQuestion(id="c", instructions="x", levels=("l", "h")),
    )


def test_a_key_given_twice_is_refused_at_any_depth() -> None:
    request = _request(YesNoQuestion(id="a", instructions="x"))
    with pytest.raises(LlmProviderError) as err:
        parse_decision(
            ProviderKind.SYSTEM_ONE,
            request,
            b'{"answers":{"a":{"type":"noul","noul":0.5}},"x":[{"b":1,"b":2}]}',
        )
    assert err.value.kind == "parse"
    response = parse_decision(
        ProviderKind.SYSTEM_ONE,
        request,
        b'{"answers":{"a":{"type":"noul","noul":1}},"x":[{"b":1.5,"c":null}],"truncated":false}',
    )
    assert response.answers == (YesNoAnswer("a", probability=1.0),)
    assert response.vendor == {"x": [{"b": 1.5, "c": None}], "truncated": False}


def test_a_body_nested_more_than_64_levels_is_refused_before_it_is_parsed() -> None:
    request = _request(YesNoQuestion(id="a", instructions="x"))
    answers = b'"answers":{"a":{"type":"noul","noul":1}}'
    deep = b"[" * 63 + b"]" * 63
    response = parse_decision(
        ProviderKind.SYSTEM_ONE, request, b'{"q":"[[[[","x":' + deep + b"," + answers + b"}"
    )
    assert response.vendor is not None
    assert response.vendor["q"] == "[[[["
    for body in (
        b'{"x":[' + deep + b"]," + answers + b"}",
        b"[" * (8 * 1024 * 1024) + b"]" * (8 * 1024 * 1024),
    ):
        with pytest.raises(LlmProviderError) as err:
            parse_decision(ProviderKind.SYSTEM_ONE, request, body)
        assert err.value.kind == "parse"
        assert "nested more than 64 levels deep" in str(err.value)


def test_a_string_never_closed_is_scanned_in_linear_time() -> None:
    # Each quote after the first is escaped, so the string never closes. A scan that retried at
    # every quote would read the rest of the body each time: minutes for this body.
    request = _request(YesNoQuestion(id="a", instructions="x"))
    body = b'{"answers":"' + b'\\"' * (2 * 1024 * 1024)
    started = time.monotonic()
    with pytest.raises(LlmProviderError) as err:
        parse_decision(ProviderKind.SYSTEM_ONE, request, body)
    assert err.value.kind == "parse"
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("value", [True, "0.5", 1.5, -0.1])
def test_a_probability_is_a_number_from_0_to_1(value: object) -> None:
    body = json.dumps({"answers": {"a": {"type": "noul", "noul": value}}}).encode()
    request = _request(YesNoQuestion("a", "x"))
    with pytest.raises(LlmProviderError) as err:
        parse_decision(ProviderKind.SYSTEM_ONE, request, body)
    assert err.value.kind == "parse"


def test_kinds_without_a_decider_have_no_answer() -> None:
    request = _request(YesNoQuestion(id="a", instructions="x"))
    for kind in ProviderKind:
        with pytest.raises(LlmProviderError) as err:
            parse_decision(kind, request, b"{}")
        decides = kind in (ProviderKind.SYSTEM_ONE, ProviderKind.OPENROUTER, ProviderKind.OPENAI)
        expected = "parse" if decides else "configuration"
        assert err.value.kind == expected


@pytest.mark.parametrize(
    ("body", "text"),
    [
        (b'{"detail":"bad"}', "bad"),
        (
            b'{"detail":[{"loc":["body",0],"msg":"m1"},{"loc":[],"msg":"m2"},{"msg":7}]}',
            "body.0: m1; m2",
        ),
        (b'{"detail":[{"loc":["a",1.5],"msg":"m"}]}', "m"),
        (b'{"detail":{"code":"c","message":"m"}}', "c: m"),
        (b'{"detail":{"reason":"r","code":"c"}}', '{"code":"c","reason":"r"}'),
        (b'{"error":{"code":500,"message":"m","type":"server_error"}}', "server_error: m"),
        (b'{"object":"error","message":"m","type":"","code":400}', "m"),
        (b'{"error":"plain"}', "plain"),
        (b'{"detail":[{"loc":["a"]}],"error":"e"}', "e"),
        (b"Bad Gateway", "Bad Gateway"),
        (b"[1]", "[1]"),
    ],
)
def test_error_text_reads_each_shape(body: bytes, text: str) -> None:
    assert _error_text(body) == text


def _error(status: int, body: bytes) -> LlmProviderError:
    response = ErrorResponse(
        status=status, body=body, retry_after_ms=None, kind=ProviderKind.SYSTEM_ONE
    )
    return _classify_error(response, "m")


def test_over_context_is_keyed_on_the_text_not_the_status() -> None:
    for status, body in [
        (400, b'{"detail":{"code":"max_tokens_exceeded","message":"m"}}'),
        (500, b'{"error":{"message":"input (9 tokens) is too large to process"}}'),
        (400, b'{"error":"The prompt is longer than the context length"}'),
        (
            400,
            b'{"error":{"message":"question \'q\': 9 prompt tokens exceed '
            b'max_num_batched_tokens=8","type":"BadRequestError","code":400}}',
        ),
    ]:
        assert _error(status, body).kind == "context_exceeded"
    assert _error(429, b'{"detail":"max_tokens_exceeded"}').kind == "rate_limited"
    assert _error(529, b'{"detail":"Overloaded"}').kind == "transient"
    assert _error(404, b'{"error":"model not found"}').kind == "status"


async def test_the_factory_gives_a_decider_and_nothing_else() -> None:
    with pytest.raises(LlmProviderError) as err:
        system_one()
    assert err.value.kind == "configuration"
    async with system_one(base_url="http://127.0.0.1:11434") as local:
        assert local.kind() is ProviderKind.SYSTEM_ONE
        assert local.auth_mode() is ProviderAuthMode.UNSPECIFIED
        decider = local.decider()
        assert decider is not None
        assert decider.capabilities() == replace(ALL, state_parts=False)
        assert local.chat() is None
        assert local.embedder() is None
        assert local.transcriber() is None
        assert local.image_generator() is None
        assert local.speech_generator() is None
    async with system_one("ts-key") as hosted:
        assert hosted.auth_mode() is ProviderAuthMode.API_KEY


async def test_closing_wipes_the_secret_and_ends_the_decider() -> None:
    provider = system_one("ts-key-canary")
    decider = provider.decider()
    assert decider is not None
    assert isinstance(provider, SystemOneProvider)
    owned = provider._connection.credential
    assert owned is not None
    await provider.aclose()
    assert owned.is_closed
    request = _request(YesNoQuestion(id="a", instructions="x"))
    with pytest.raises(LlmProviderError) as err:
        await decider.decide(request)
    assert err.value.kind == "configuration"
    assert "ts-key-canary" not in repr(err.value)


async def test_a_bearer_token_is_taken_and_gcp_adc_is_refused() -> None:
    profile = ProviderProfile.create(
        ProviderProfileParams(id="system-one", kind=ProviderKind.SYSTEM_ONE)
    )
    token = OauthBearerCredential("tok-canary")
    async with create_provider(profile, token) as provider:
        token.close()
        assert provider.auth_mode() is ProviderAuthMode.OAUTH_BEARER
    adc = GcpAdcCredential(project="p", location="us-central1", access_token="ya29.canary")
    with pytest.raises(LlmProviderError) as err:
        create_provider(profile, adc)
    assert err.value.kind == "configuration"
    assert "ya29.canary" not in str(err.value)


async def test_recording_passes_the_decider_and_replay_has_none() -> None:
    async with RecordingProvider(system_one(base_url="http://127.0.0.1:11434")) as recorder:
        assert recorder.decider() is not None
    cassette = LlmCassette(scenario="s", capabilities=frozenset(), entries=())
    async with ReplayProvider.from_cassette(ProviderKind.SYSTEM_ONE, cassette) as replayer:
        assert replayer.decider() is None


async def test_a_chat_request_to_system_one_is_refused() -> None:
    async with openai_compatible("http://127.0.0.1:11434") as local:
        chat = local.chat()
        assert chat is not None
        request = LlmRequest(model="m", messages=[Message.user("Hi")], max_tokens=16)
        with pytest.raises(LlmProviderError) as err:
            preflight_check(
                chat, ProviderKind.SYSTEM_ONE, ProviderAuthMode.UNSPECIFIED, request, False
            )
        assert err.value.kind == "configuration"


async def test_openrouter_and_openai_give_out_a_decider_beside_their_chat() -> None:
    async with openrouter("sk-or-canary") as routed:
        decider = routed.decider()
        assert decider is not None
        assert decider.capabilities() == replace(ALL, state_parts=False)
        assert routed.chat() is not None
    async with openai("sk-canary") as direct:
        decider = direct.decider()
        assert decider is not None
        assert decider.capabilities() == replace(ALL, yes_no_definitions=False)
        assert direct.chat() is not None
    async with openai_compatible("http://127.0.0.1:8080") as local:
        assert local.decider() is None
    async with azure_openai(
        "https://example.openai.azure.com", "d", "2024-10-21", "az-key"
    ) as azure:
        assert azure.decider() is None


def test_the_openrouter_body_carries_the_provider_preferences() -> None:
    request = _request(YesNoQuestion(id="a", instructions="x"))
    body = json_body(_request_body(request, {"sort": "price"})).decode()
    assert body.endswith('"provider":{"sort":"price"}}'), body


def test_the_openrouter_answer_carries_the_cost_and_the_receipt() -> None:
    request = _request(YesNoQuestion(id="q", instructions="Q?"))
    body = (
        b'{"model":"m-1","answers":{"q":{"type":"noul","noul":0.5}},'
        b'"usage":{"input_tokens":3,"cost":1.1e-7},"id":"gen-dec-1","provider":"P"}'
    )
    response = parse_decision_answer(request, body)
    assert response.upstream_route == UpstreamRoute(
        settled_cost_usd="0.00000011", provider_receipt="gen-dec-1"
    )
    assert response.usage is not None
    assert response.usage.vendor["cost"] == 1.1e-7
    assert response.vendor == {"id": "gen-dec-1", "provider": "P"}
    assert response.to_dict()["upstream_route"] == {
        "settled_cost_usd": "0.00000011",
        "provider_receipt": "gen-dec-1",
    }
    assert parse_decision(ProviderKind.SYSTEM_ONE, request, body).upstream_route is None


def test_the_openrouter_error_message_holds_the_provider_text() -> None:
    raw = (
        b'{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":'
        b'"{\\"error\\":{\\"message\\":\\"9 prompt tokens exceed max_num_batched_tokens=8\\"}}"}}}'
    )
    assert (
        openrouter_error_message(raw)
        == "Provider returned error: 9 prompt tokens exceed max_num_batched_tokens=8"
    )
    assert openrouter_error_message(b"Bad Gateway") == "Bad Gateway"


async def test_closing_openrouter_wipes_the_secret_and_ends_the_decider() -> None:
    provider = openrouter("sk-or-canary")
    decider = provider.decider()
    assert decider is not None
    assert isinstance(provider, OpenAiChatProvider)
    owned = provider._credential
    assert owned is not None
    await provider.aclose()
    assert owned.is_closed
    request = _request(YesNoQuestion(id="a", instructions="x"))
    with pytest.raises(LlmProviderError) as err:
        await decider.decide(request)
    assert err.value.kind == "configuration"
    assert "sk-or-canary" not in repr(err.value)


def test_the_openai_body_lists_the_questions_in_order_and_takes_a_tuple_state() -> None:
    request = DecisionRequest(
        model="m",
        state=JsonState(({"order": 1},)),
        questions=(
            ScoreQuestion(id="z", instructions="x", levels=("low", "high")),
            YesNoQuestion(id="a", instructions="x"),
        ),
    )
    assert json_body(request_body(request)) == (
        b'{"model":"m","input":[{"role":"user","content":[{"type":"input_json",'
        b'"data":[{"order":1}]}]}],"questions":['
        b'{"type":"score","name":"z","instructions":"x","levels":[{"label":"low"},{"label":"high"}]},'
        b'{"type":"predicate","name":"a","instructions":"x"}]}'
    )


async def test_openai_refuses_a_tuple_state_of_anything_but_objects() -> None:
    async with openai("sk-canary", base_url="http://127.0.0.1:9") as provider:
        decider = provider.decider()
        assert decider is not None
        request = DecisionRequest(
            model="m",
            state=JsonState(({"a": 1}, 2)),
            questions=(YesNoQuestion(id="a", instructions="x"),),
        )
        with pytest.raises(LlmProviderError) as err:
            await decider.decide(request)
    assert err.value.kind == "configuration"
    assert "array of objects" in str(err.value)


@pytest.mark.parametrize("value", [True, [1], {"a": 1}, None, "1"])
def test_an_openai_level_index_is_a_number(value: object) -> None:
    # True equals 1 in Python, and a list or an object is no dict key.
    entries = [{"value": 0, "probability": 0.5}, {"value": value, "probability": 0.5}]
    answer = {"type": "score", "name": "a", "probabilities": entries}
    request = _request(ScoreQuestion(id="a", instructions="x", levels=("low", "high")))
    body = json.dumps({"answers": [answer]}).encode()
    with pytest.raises(LlmProviderError) as err:
        parse_decision(
            ProviderKind.OPENAI,
            request,
            body,
        )
    assert err.value.kind == "parse"


def test_the_openai_over_context_error_is_a_400_without_a_code() -> None:
    def error(status: int, **fields: object) -> LlmProviderError | None:
        body = {"error": {"message": "Decision input exceeds the token limit.", **fields}}
        return over_context(
            ErrorResponse(
                status=status,
                body=json.dumps(body).encode(),
                retry_after_ms=None,
                kind=ProviderKind.OPENAI,
            ),
            "m",
        )

    found = error(400, type="invalid_request_error", code=None)
    assert found is not None
    assert found.kind == "context_exceeded"
    assert error(500) is None
    assert error(400, code="other") is None
    assert error(400, type="server_error") is None
    assert error(400, message=7) is None


async def test_closing_openai_wipes_the_secret_and_ends_the_decider() -> None:
    provider = openai("sk-canary")
    decider = provider.decider()
    assert decider is not None
    assert isinstance(provider, OpenAiResponsesProvider)
    owned = provider._credential
    await provider.aclose()
    assert owned.is_closed
    request = _request(YesNoQuestion(id="a", instructions="x"))
    with pytest.raises(LlmProviderError) as err:
        await decider.decide(request)
    assert err.value.kind == "configuration"
    assert "sk-canary" not in repr(err.value)

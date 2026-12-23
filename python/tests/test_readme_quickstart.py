from __future__ import annotations

import http.server
import inspect
import json
import pathlib
import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from descoped_llm_client import (
    ApiKeyCredential,
    Chat,
    ChatCapability,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceProbability,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    FinishReasonEndTurn,
    FinishReasonToolUse,
    LlmCassette,
    LlmRequest,
    LlmResponse,
    Message,
    ModelSpec,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RecordingProvider,
    ReplayProvider,
    ResponseFormatJsonSchema,
    ScoreAnswer,
    ScoreQuestion,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    TextState,
    ThinkingBlock,
    TokenUsage,
    ToolChoiceAuto,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    YesNoAnswer,
    YesNoQuestion,
    collect_stream,
    create_provider,
    openai,
    openai_compatible,
    refuse_ambiguous_routes,
    resolve_model_route,
    system_one,
)


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


class _QuickstartHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send_json({"object": "list", "data": [{"id": "gpt-6-luna"}]})
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if self.path == "/v1/responses":
            if payload.get("stream"):
                sse = (
                    'event: response.output_text.delta\ndata: {"type":"response.output_text.delta",'
                    '"delta":"Hello from stream!"}\n\n'
                    'event: response.completed\ndata: {"type":"response.completed","response":'
                    '{"model":"gpt-6-luna","status":"completed",'
                    '"usage":{"input_tokens":5,"output_tokens":4}}}\n\n'
                )
                self._send_sse(sse)
                return
            if "text" in payload and "format" in payload["text"]:
                self._send_json(
                    {
                        "model": "gpt-6-luna",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": '{"city":"Oslo","country":"Norway"}',
                                    }
                                ],
                            }
                        ],
                        "usage": {"input_tokens": 8, "output_tokens": 9},
                    }
                )
                return
            self._send_json(
                {
                    "model": "gpt-6-luna",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Hello from gpt-6-luna!"}],
                        }
                    ],
                    "usage": {"input_tokens": 5, "output_tokens": 4},
                }
            )
            return
        if self.path == "/v1/systemone":
            self._send_json(
                {
                    "model": payload["model"],
                    "answers": {
                        "topic": {
                            "type": "choice",
                            "choice": "delivery",
                            "probabilities": {"delivery": 0.875, "billing": 0.125},
                        },
                        "refund": {"type": "noul", "noul": 0.75},
                        "urgency": {
                            "type": "score",
                            "score": 1.5,
                            "probabilities": {"0": 0.125, "1": 0.25, "2": 0.625},
                        },
                    },
                }
            )
            return
        if self.path == "/v1/chat/completions":
            self._send_json(
                {
                    "model": "local-model",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Hello local!"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                }
            )
            return
        self.send_response(404)
        self.end_headers()

    def _send_json(self, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_sse(self, body: str) -> None:
        raw = body.encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@contextmanager
def _quickstart_server() -> Generator[str, None, None]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuickstartHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# --- README Snippet 1: Quickstart (unary, streaming with collect_stream, structured JSON) ---


async def quickstart_unary_stream_and_json(
    api_key: str,
    base_url: str | None = None,
) -> tuple[str, str, dict[str, Any], list[str]]:
    request = LlmRequest(
        model="gpt-6-luna",
        messages=[
            Message.system("Be concise."),
            Message.user("Say hello in one sentence."),
        ],
        max_tokens=64,
    )

    async with openai(api_key, base_url=base_url) as provider:
        chat = provider.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")

        # Unary completion
        response = await chat.dispatch(request)

        # Streaming with collect_stream
        deltas: list[str] = []

        def on_chunk(chunk: StreamingChunk) -> None:
            if isinstance(chunk, TextDeltaChunk):
                deltas.append(chunk.text)

        stream = await chat.dispatch_stream(request)
        streamed = await collect_stream(stream, on_chunk)

        # Structured JSON output
        json_request = LlmRequest(
            model="gpt-6-luna",
            messages=[Message.user("Extract the city and country from: Oslo, Norway.")],
            max_tokens=128,
            response_format=ResponseFormatJsonSchema(
                name="location",
                schema={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["city", "country"],
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                    },
                },
            ),
        )
        json_response = await chat.dispatch(json_request)
        data: dict[str, Any] = json_response.parse_json()

        # Live model listing
        models = await provider.list_models()
        return response.text, streamed.text, data, [m.id for m in models]


# --- README Snippet 2: Multi-turn tool replay ---


async def multi_turn_tool_replay(chat: Chat) -> LlmResponse:
    weather_tool = ToolDefinition(
        name="get_weather",
        description="Look up the current weather for a city.",
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["city"],
            "properties": {"city": {"type": "string"}},
        },
    )

    messages: list[Message] = [Message.user("What is the weather in Oslo?")]
    turn_1 = await chat.dispatch(
        LlmRequest(
            model="claude-sonnet-4-6",
            messages=messages,
            max_tokens=256,
            tools=[weather_tool],
            tool_choice=ToolChoiceAuto(),
        )
    )

    if not turn_1.tool_uses:
        return turn_1

    # Preserve thinking blocks, signatures, and tool_use blocks verbatim on replay.
    messages.append(turn_1.to_assistant_message())
    if len(turn_1.tool_uses) == 1:
        call = turn_1.tool_uses[0]
        messages.append(Message.tool_result(call, '{"city":"Oslo","temp_c":2}'))
    elif turn_1.tool_uses:
        messages.append(
            Message.tool_results(
                [
                    ToolResultBlock(
                        tool_use_id=call.id,
                        output='{"city":"Oslo","temp_c":2}',
                        is_error=False,
                    )
                    for call in turn_1.tool_uses
                ]
            )
        )

    return await chat.dispatch(
        LlmRequest(
            model="claude-sonnet-4-6",
            messages=messages,
            max_tokens=256,
            tools=[weather_tool],
        )
    )


# --- README Snippet 3: Cassette recording & deterministic replay ---


async def cassette_roundtrip(provider: Provider, request: LlmRequest) -> LlmResponse:
    recorder = RecordingProvider(provider)
    async with recorder:
        chat = recorder.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")
        live_response = await chat.dispatch(request)
    cassette = recorder.into_cassette("quickstart-demo")

    # Serialize to JSON-safe dict and replay deterministically offline
    reloaded = LlmCassette.from_dict(cassette.to_dict())
    async with ReplayProvider.from_cassette(ProviderKind.OPENAI, reloaded) as replayer:
        replay_response = await replayer.chat().dispatch(request)
    assert replay_response == live_response
    return replay_response


# --- README Snippet 4: Multi-provider routing ---


async def multi_provider_routing_example() -> tuple[str, str]:
    caps = frozenset(
        {
            ChatCapability.STREAMING,
            ChatCapability.TOOL_USE,
            ChatCapability.STRUCTURED_OUTPUTS,
        }
    )
    catalog = [
        ModelSpec(
            provider="openai",
            id="gpt-6-luna",
            context_window=200_000,
            max_output=16_384,
            capabilities=caps,
        ),
        ModelSpec(
            provider="gemini",
            id="gemini-3.5-flash-lite",
            context_window=1_048_576,
            max_output=65_536,
            capabilities=caps,
        ),
        ModelSpec(
            provider="anthropic",
            id="claude-sonnet-4-6",
            aliases=("sonnet",),
            context_window=200_000,
            max_output=16_384,
            capabilities=caps,
        ),
    ]
    profiles = [
        ProviderProfile.create(
            ProviderProfileParams(
                id="openai-main",
                kind=ProviderKind.OPENAI,
            )
        ),
        ProviderProfile.create(
            ProviderProfileParams(
                id="gemini-main",
                kind=ProviderKind.GEMINI,
            )
        ),
        ProviderProfile.create(
            ProviderProfileParams(
                id="anthropic-main",
                kind=ProviderKind.ANTHROPIC,
            )
        ),
    ]

    refuse_ambiguous_routes(catalog, profiles)
    route = resolve_model_route("sonnet", catalog, profiles)
    selected_profile = next(p for p in profiles if p.id == route.profile_id)
    with ApiKeyCredential("sk-ant-example") as cred:
        provider = create_provider(selected_profile, cred)
    async with provider:
        assert provider.kind() is ProviderKind.ANTHROPIC
    return route.profile_id, route.canonical_model


# --- README Snippet 5: Decisions ---


async def decide_example(base_url: str) -> DecisionResponse:
    # Keyless on a loopback server; system_one("<key>") calls TypeSafe's hosted API.
    async with system_one(base_url=base_url) as provider:
        decider = provider.decider()
        if decider is None:
            raise RuntimeError("the provider has no decider")
        response = await decider.decide(
            DecisionRequest(
                model="laya",
                state=TextState("A customer writes: my parcel never arrived."),
                questions=[
                    ChoiceQuestion(
                        id="topic",
                        instructions="What is the message about?",
                        options=[ChoiceOption("delivery"), ChoiceOption("billing")],
                    ),
                    YesNoQuestion(id="refund", instructions="Does the customer ask for a refund?"),
                    ScoreQuestion(
                        id="urgency",
                        instructions="How urgent is the message?",
                        levels=["low", "medium", "high"],
                    ),
                ],
            )
        )
    refund = response.answer("refund")
    if isinstance(refund, YesNoAnswer):
        print(refund.probability)  # the provider's probability of yes, from 0 to 1
    return response


# --- Pytest entrypoints executing every README snippet ---


async def test_readme_quickstart_unary_stream_json_and_local() -> None:
    with _quickstart_server() as base_url:
        unary_text, streamed_text, data, model_ids = await quickstart_unary_stream_and_json(
            "sk-readme-test", base_url=base_url
        )
        assert unary_text == "Hello from gpt-6-luna!"
        assert streamed_text == "Hello from stream!"
        assert data == {"city": "Oslo", "country": "Norway"}
        assert model_ids == ["gpt-6-luna"]

        async with openai_compatible(base_url) as local:
            resp = await _chat(local).dispatch(
                LlmRequest(
                    model="local-model",
                    messages=[Message.user("Hi")],
                    max_tokens=32,
                )
            )
            assert resp.text == "Hello local!"


async def test_readme_multi_turn_tool_replay() -> None:
    weather_tool = ToolDefinition(
        name="get_weather",
        description="Look up the current weather for a city.",
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["city"],
            "properties": {"city": {"type": "string"}},
        },
    )
    req_1 = LlmRequest(
        model="claude-sonnet-4-6",
        messages=[Message.user("What is the weather in Oslo?")],
        max_tokens=256,
        tools=[weather_tool],
        tool_choice=ToolChoiceAuto(),
    )
    resp_1 = LlmResponse(
        content=(
            ThinkingBlock(text="Need Oslo weather.", signature="sig-t1"),
            ToolUseBlock(id="call_1", name="get_weather", input={"city": "Oslo"}),
        ),
        finish_reason=FinishReasonToolUse(),
        usage=TokenUsage(input_tokens=10, output_tokens=15, cached_tokens=0),
        model_id="claude-sonnet-4-6",
    )
    req_2 = LlmRequest(
        model="claude-sonnet-4-6",
        messages=[
            Message.user("What is the weather in Oslo?"),
            resp_1.to_assistant_message(),
            Message.tool_result(resp_1.tool_uses[0], '{"city":"Oslo","temp_c":2}'),
        ],
        max_tokens=256,
        tools=[weather_tool],
    )
    resp_2 = LlmResponse(
        content=(TextBlock(text="It is 2C in Oslo."),),
        finish_reason=FinishReasonEndTurn(),
        usage=TokenUsage(input_tokens=25, output_tokens=10, cached_tokens=0),
        model_id="claude-sonnet-4-6",
    )

    from descoped_llm_client import CassetteEntry, request_digest

    cassette = LlmCassette(
        scenario="readme-tool-replay",
        capabilities=frozenset({ChatCapability.TOOL_USE}),
        entries=(
            CassetteEntry(request_digest=request_digest(req_1), response=resp_1),
            CassetteEntry(request_digest=request_digest(req_2), response=resp_2),
        ),
    )
    async with ReplayProvider.from_cassette(ProviderKind.ANTHROPIC, cassette) as replayer:
        final = await multi_turn_tool_replay(replayer.chat())
    assert final.text == "It is 2C in Oslo."


async def test_readme_cassette_roundtrip() -> None:
    with _quickstart_server() as base_url:
        req = LlmRequest(
            model="gpt-6-luna",
            messages=[Message.user("Hello cassette!")],
            max_tokens=64,
        )
        live = openai("sk-readme-cassette", base_url=base_url)
        replayed = await cassette_roundtrip(live, req)
        assert replayed.text == "Hello from gpt-6-luna!"


async def test_readme_multi_provider_routing() -> None:
    profile_id, canonical_model = await multi_provider_routing_example()
    assert profile_id == "anthropic-main"
    assert canonical_model == "claude-sonnet-4-6"


async def test_readme_decide() -> None:
    with _quickstart_server() as base_url:
        response = await decide_example(base_url)
    assert response.answers == (
        ChoiceAnswer(
            "topic",
            choice="delivery",
            probabilities=(
                ChoiceProbability("delivery", 0.875),
                ChoiceProbability("billing", 0.125),
            ),
        ),
        YesNoAnswer("refund", probability=0.75),
        ScoreAnswer("urgency", score=1.5, probabilities=(0.125, 0.25, 0.625)),
    )


def test_readme_snippets_match_verbatim() -> None:
    readme = (pathlib.Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for fn in (
        quickstart_unary_stream_and_json,
        multi_turn_tool_replay,
        cassette_roundtrip,
        multi_provider_routing_example,
        decide_example,
    ):
        source = inspect.getsource(fn).strip()
        assert source in readme, f"README.md drifted from {fn.__name__}"

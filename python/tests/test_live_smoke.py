from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import pathlib
import subprocess
import sys
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, assert_never

import httpx
import pytest

from descoped_llm_client import (
    AggregatorError,
    ApiKeyCredential,
    AttemptEndEvent,
    Base64Source,
    CallEndEvent,
    CancellationToken,
    Chat,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    ChunkStream,
    ClientOptions,
    CodeExecution,
    ComputerEnvironment,
    ComputerUse,
    ConfigurationErrorDetail,
    ContextExceededErrorDetail,
    DecisionRequest,
    DecisionState,
    DocumentBlock,
    EmbeddingRequest,
    ImageBlock,
    ImageFormat,
    ImageRequest,
    JsonState,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    Mcp,
    McpServer,
    Message,
    Provider,
    ProviderCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    ProviderToolBlock,
    ReasoningEffort,
    RecordingProvider,
    ResilientRetry,
    ResponseFormatJsonSchema,
    RetrySource,
    Role,
    Sampling,
    ScoreAnswer,
    ScoreQuestion,
    SpeechAudioChunk,
    SpeechEndChunk,
    SpeechFormat,
    SpeechRequest,
    SpeechUsage,
    StatusErrorDetail,
    StreamAggregator,
    TextBlock,
    TextDeltaChunk,
    TextState,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    ThinkingSignatureChunk,
    TimeRange,
    TokenUsage,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolDefinition,
    ToolResultBlock,
    ToolSearch,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseSignatureChunk,
    ToolUseStartChunk,
    TranscriptionRequest,
    WebFetch,
    WebSearch,
    YesNoAnswer,
    YesNoQuestion,
    create_provider,
)


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter but `system_one` gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


_ALLOWED_TEXT_FINISH_REASONS: frozenset[str] = frozenset(
    {"end_turn", "max_tokens", "stop_sequence"}
)

_SYSTEM_PROMPT = "You are a concise test assistant."
_PING_PROMPT = "Reply with exactly the single word PONG."
_TOOL_PROMPT = "Use the get_weather tool to check the weather in Oslo."
_TOOL_RESULT_JSON = '{"city":"Oslo","temp_c":2,"condition":"clear"}'
_NAMED_TOOL_PROMPT = "What time is it on the tracker? My ticket is number 1."
_MAX_LOOP_ROUNDS = 6
_STRUCTURED_PROMPT = "Return JSON with ok set to true and answer set to 42."
# Non-ASCII text in several scripts, an emoji, and characters JSON escapes.
_UNICODE_PROMPT = (
    "Repeat this line exactly and write nothing else: "
    'Ærø Ωμέγα 日本語 مرحبا 🙂 "quoted" back\\slash'
)
_UNICODE_NEEDLES: tuple[str, ...] = ("Ærø", "日本語", "🙂")


class _ThinkingProof(Enum):
    """What a vendor returns with its reasoning that it checks again when the reply is
    replayed."""

    # A thinking block's signature (Anthropic).
    SIGNATURE = "signature"
    # A thinking block's encrypted content (OpenAI, and OpenRouter's `reasoning_details`).
    ENCRYPTED = "encrypted"
    # A tool call's signature (Gemini's `thoughtSignature` on the `functionCall` part).
    TOOL_SIGNATURE = "tool_signature"


@dataclass(frozen=True, slots=True)
class _EdgeVendor:
    """What differs between the vendors that run the edge checks."""

    kind: ProviderKind
    # The profile id and the base URL variable of the provider that holds the refused key.
    bad_key_profile: str
    base_url_env: str
    bad_key: str
    unknown_model: str
    # The adapter's min_output_tokens: the smallest max_tokens a request may carry.
    min_tokens: int
    # The sampling values refused before the network (the API has no such parameter), not sent.
    sampling_preflight: tuple[str, ...]
    # Reasoning `none` is refused before the network (Gemini: no level turns thinking off).
    none_preflight: bool
    # What proves that a reply's reasoning can be replayed.
    thinking_proof: _ThinkingProof
    # The status the vendor answers a refused key with.
    bad_key_status: int
    # The status the vendor answers a model it does not have with.
    unknown_model_status: int
    # The adapter offers prompt caching (OpenRouter: no).
    prompt_cache: bool
    # The provider has a web fetch of its own (OpenAI: no).
    web_fetch: bool
    # The provider says what its tools did in blocks of their own (OpenRouter: no).
    provider_tool_blocks: bool
    # The prompt is cached on request (Anthropic), so a second call that reads nothing from the
    # cache fails; OpenAI and Gemini cache on their own as best effort, so it is reported as
    # `not_cached`.
    cache_guaranteed: bool
    # The model decides whether to reason (OpenAI): one without reasoning may refuse
    # structured_reasoning and thinking_replay with a 400 (reported as refused), and a
    # thinking_replay turn 1 without reasoning is reported as `not_reasoned` and replayed
    # without it. Where it is false (Anthropic, Gemini), both fail.
    reasoning_optional: bool
    # The model of the `embeddings` check (Anthropic has no embeddings).
    embedding_model: str | None
    # The model of the `transcription` check (Anthropic has no speech to text).
    transcription_model: str | None
    # The model of the `image` check (Anthropic makes no images).
    image_model: str | None
    # The model and voice of the `speech` check (OpenAI and Anthropic have no text to speech).
    speech: tuple[str, str] | None = None
    # The model of the `decisions` check (Anthropic and Gemini have no decisions).
    decision_model: str | None = None


_ANTHROPIC_EDGES = _EdgeVendor(
    kind=ProviderKind.ANTHROPIC,
    bad_key_profile="smoke-anthropic-bad-key",
    base_url_env="SMOKE_ANTHROPIC_BASE_URL",
    bad_key="sk-ant-api03-not-a-real-key",
    unknown_model="claude-no-such-model",
    min_tokens=1,
    sampling_preflight=("temperature", "top_p", "top_k"),
    none_preflight=False,
    thinking_proof=_ThinkingProof.SIGNATURE,
    bad_key_status=401,
    unknown_model_status=404,
    prompt_cache=True,
    web_fetch=True,
    provider_tool_blocks=True,
    cache_guaranteed=True,
    reasoning_optional=False,
    embedding_model=None,
    transcription_model=None,
    image_model=None,
)

_OPENAI_EDGES = _EdgeVendor(
    kind=ProviderKind.OPENAI,
    bad_key_profile="smoke-openai-bad-key",
    base_url_env="SMOKE_OPENAI_BASE_URL",
    bad_key="sk-proj-not-a-real-key",
    unknown_model="gpt-no-such-model",
    min_tokens=16,
    sampling_preflight=("top_k",),
    none_preflight=False,
    thinking_proof=_ThinkingProof.ENCRYPTED,
    bad_key_status=401,
    unknown_model_status=404,
    prompt_cache=True,
    web_fetch=False,
    provider_tool_blocks=True,
    cache_guaranteed=False,
    reasoning_optional=True,
    embedding_model="text-embedding-3-small",
    transcription_model="gpt-transcribe",
    image_model="gpt-image-2.5-flare",
    decision_model="gpt-6-luna",
)

_GEMINI_EDGES = _EdgeVendor(
    kind=ProviderKind.GEMINI,
    bad_key_profile="smoke-gemini-bad-key",
    base_url_env="SMOKE_GEMINI_BASE_URL",
    bad_key="AIza-not-a-real-key",
    unknown_model="gemini-no-such-model",
    min_tokens=1,
    sampling_preflight=(),
    none_preflight=True,
    thinking_proof=_ThinkingProof.TOOL_SIGNATURE,
    # Gemini answers a key it does not know with 400 INVALID_ARGUMENT, not 401.
    bad_key_status=400,
    unknown_model_status=404,
    prompt_cache=True,
    web_fetch=True,
    provider_tool_blocks=True,
    cache_guaranteed=False,
    reasoning_optional=False,
    embedding_model="gemini-embedding-2",
    transcription_model="gemini-transcribe-1",
    image_model="gemini-3.1-flash-lite-image",
    speech=("gemini-3.8-flash-lite-tts", "Kore"),
)

_OPENROUTER_EDGES = _EdgeVendor(
    kind=ProviderKind.OPENROUTER,
    bad_key_profile="smoke-openrouter-bad-key",
    base_url_env="SMOKE_OPENROUTER_BASE_URL",
    bad_key="sk-or-v1-not-a-real-key",
    unknown_model="openai/no-such-model",
    min_tokens=16,
    sampling_preflight=(),
    none_preflight=False,
    thinking_proof=_ThinkingProof.ENCRYPTED,
    bad_key_status=401,
    # OpenRouter answers a model id it does not know with 400, not 404.
    unknown_model_status=400,
    prompt_cache=False,
    web_fetch=True,
    provider_tool_blocks=False,
    cache_guaranteed=False,
    reasoning_optional=True,
    embedding_model="openai/text-embedding-3-small",
    transcription_model="elevenlabs/scribe-v2",
    image_model="openai/gpt-image-2.5-flare",
    speech=("google/gemini-3.8-flash-lite-tts", "Kore"),
    # OpenRouter's alias for the newest release of the family.
    decision_model="~typesafe/jev-latest",
)


def _edge_vendor(kind: ProviderKind) -> _EdgeVendor | None:
    """The edge checks the loopback self-test runs for a provider kind, if it has them."""
    match kind:
        case ProviderKind.ANTHROPIC:
            return _ANTHROPIC_EDGES
        case ProviderKind.OPENAI:
            return _OPENAI_EDGES
        case ProviderKind.GEMINI:
            return _GEMINI_EDGES
        case ProviderKind.OPENAI_COMPATIBLE | ProviderKind.OPENROUTER | ProviderKind.SYSTEM_ONE:
            return None
        case _:
            assert_never(kind)


# The live targets that run the edge checks, by target name.
_LIVE_EDGES: dict[str, _EdgeVendor] = {
    "anthropic": _ANTHROPIC_EDGES,
    "openai": _OPENAI_EDGES,
    "gemini": _GEMINI_EDGES,
    "openrouter": _OPENROUTER_EDGES,
}

_REASONING_LEVELS: tuple[tuple[str, ReasoningEffort], ...] = (
    ("none", ReasoningEffort.NONE),
    ("minimal", ReasoningEffort.MINIMAL),
    ("low", ReasoningEffort.LOW),
    ("medium", ReasoningEffort.MEDIUM),
    ("high", ReasoningEffort.HIGH),
)

_WEATHER_TOOL = ToolDefinition(
    name="get_weather",
    description="Return the current weather for a city.",
    input_schema={
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name"},
        },
        "required": ["city"],
        "additionalProperties": False,
    },
)

_STRUCTURED_FORMAT = ResponseFormatJsonSchema(
    name="smoke_answer",
    schema={
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "answer": {"type": "integer"},
        },
        "required": ["ok", "answer"],
        "additionalProperties": False,
    },
)


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _env(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _concat_text(blocks: tuple[Any, ...]) -> str:
    return "".join(block.text for block in blocks if isinstance(block, TextBlock))


class _SmokeServerGuard:
    def __init__(self, root: pathlib.Path) -> None:
        manifest = root / "tck" / "server" / "Cargo.toml"
        build = subprocess.run(
            ["cargo", "build", "--quiet", "--locked", "--manifest-path", str(manifest)],
            check=False,
        )
        assert build.returncode == 0, "tck/server build failed"

        bin_path = root / "tck" / "server" / "target" / "debug" / "llm-client-tck-server"
        wire_dir = root / "tck" / "smoke-selftest"
        if bin_path.is_file():
            cmd = [str(bin_path), "--wire-dir", str(wire_dir), "--port", "0"]
        else:
            cmd = [
                "cargo",
                "run",
                "--quiet",
                "--locked",
                "--manifest-path",
                str(manifest),
                "--",
                "--wire-dir",
                str(wire_dir),
                "--port",
                "0",
            ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
        )
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline().strip()
        assert line.startswith("TCK_SERVER_URL="), f"unexpected startup line: {line!r}"
        self.base_url: str = line.removeprefix("TCK_SERVER_URL=")

    def close(self) -> None:
        self._proc.kill()
        self._proc.wait()
        if self._proc.stdout is not None:
            self._proc.stdout.close()

    def __enter__(self) -> _SmokeServerGuard:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class _LiveTarget:
    name: str
    model: str
    profile: ProviderProfile
    credential: ProviderCredential | None


@dataclass(frozen=True, slots=True)
class _SelftestSpec:
    scenario_id: str
    profile_id: str
    kind: ProviderKind
    model: str
    api_key: str | None = None
    api_version: str | None = None
    deployment: str | None = None


_SELFTEST_SPECS: tuple[_SelftestSpec, ...] = (
    _SelftestSpec(
        scenario_id="smoke/openai",
        profile_id="smoke-openai",
        kind=ProviderKind.OPENAI,
        model="gpt-6-luna",
        api_key="sk-smoke-openai",
    ),
    _SelftestSpec(
        scenario_id="smoke/gemini",
        profile_id="smoke-gemini",
        kind=ProviderKind.GEMINI,
        model="gemini-3.5-flash-lite",
        api_key="AIza-smoke-gemini",
    ),
    _SelftestSpec(
        scenario_id="smoke/anthropic",
        profile_id="smoke-anthropic",
        kind=ProviderKind.ANTHROPIC,
        model="claude-sonnet-4-6",
        api_key="sk-ant-smoke",
    ),
    _SelftestSpec(
        scenario_id="smoke/openrouter",
        profile_id="smoke-openrouter",
        kind=ProviderKind.OPENROUTER,
        model="openai/gpt-6-luna",
        api_key="sk-or-smoke",
    ),
    _SelftestSpec(
        scenario_id="smoke/azure",
        profile_id="smoke-azure",
        kind=ProviderKind.OPENAI_COMPATIBLE,
        model="gpt-6-luna",
        api_key="az-smoke-key",
        api_version="2025-04-01-preview",
        deployment="gpt-6-luna",
    ),
    _SelftestSpec(
        scenario_id="smoke/compat",
        profile_id="smoke-compat",
        kind=ProviderKind.OPENAI_COMPATIBLE,
        model="llama3.3",
        api_key=None,
    ),
    _SelftestSpec(
        scenario_id="smoke/system_one",
        profile_id="smoke-system-one",
        kind=ProviderKind.SYSTEM_ONE,
        model="laya",
        api_key=None,
    ),
)


def _cache_prompt() -> str:
    """The prompt of the prompt_cache check: the same text in every language, longer than the
    vendor's minimum cacheable prompt."""
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    lines = [f"Entry {i}: {words}.\n" for i in range(1, 81)]
    return (
        "Reference list for the prompt cache check.\n"
        + "".join(lines)
        + "Reply with exactly the single word OK."
    )


async def run_smoke_target(
    provider: Provider, target_name: str, model: str, prompt_cache: _EdgeVendor | None
) -> None:
    """Run the smoke checks: unary, streaming, tool roundtrip, structured output, prompt cache
    (for the vendors with edge checks) and list_models."""
    # 1. unary_text
    unary_req = LlmRequest(
        model=model,
        messages=(
            Message.system(_SYSTEM_PROMPT),
            Message.user(_PING_PROMPT),
        ),
        max_tokens=1024,
    )
    unary_resp = await _chat(provider).dispatch(unary_req)
    unary_text = _concat_text(unary_resp.content)
    assert unary_resp.model_id.strip(), f"{target_name}: unary_text returned empty model_id"
    assert unary_text.strip(), f"{target_name}: unary_text returned empty text"
    no_usage = f"{target_name}: unary_text expected positive token usage, got {unary_resp.usage!r}"
    assert _total([unary_resp.usage], "input_tokens") > 0, no_usage
    assert _total([unary_resp.usage], "output_tokens") > 0, no_usage
    assert unary_resp.finish_reason.kind in _ALLOWED_TEXT_FINISH_REASONS, (
        f"{target_name}: unary_text unexpected finish_reason {unary_resp.finish_reason!r}"
    )
    _report_ok(target_name, model, "unary_text", unary_resp.usage)

    # 2. stream_text
    stream_req = LlmRequest(
        model=model,
        messages=(
            Message.system(_SYSTEM_PROMPT),
            Message.user(_PING_PROMPT),
        ),
        max_tokens=1024,
    )
    agg = StreamAggregator()
    text_delta_count = 0
    stream = await _chat(provider).dispatch_stream(stream_req)
    try:
        async for chunk in stream:
            if isinstance(chunk, TextDeltaChunk):
                text_delta_count += 1
            agg.push(chunk)
    finally:
        if isinstance(stream, ChunkStream):
            await stream.aclose()
    stream_resp = agg.finalize()
    stream_text = _concat_text(stream_resp.content)
    assert text_delta_count >= 1, f"{target_name}: stream_text emitted no TextDeltaChunk"
    assert stream_resp.model_id.strip(), f"{target_name}: stream_text returned empty model_id"
    assert stream_text.strip(), f"{target_name}: stream_text returned empty text"
    assert stream_resp.finish_reason.kind in _ALLOWED_TEXT_FINISH_REASONS, (
        f"{target_name}: stream_text unexpected finish_reason {stream_resp.finish_reason!r}"
    )
    _report_ok(target_name, model, "stream_text", stream_resp.usage)

    # 3. tool_roundtrip
    system_msg = Message.system(_SYSTEM_PROMPT)
    tool_user_msg = Message.user(_TOOL_PROMPT)
    turn1_req = LlmRequest(
        model=model,
        messages=(system_msg, tool_user_msg),
        max_tokens=1024,
        tools=(_WEATHER_TOOL,),
        # Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool
        # choice, and the prompt asks for the tool.
        tool_choice=ToolChoiceAuto(),
    )
    turn1_resp = await _chat(provider).dispatch(turn1_req)
    tool_uses = [block for block in turn1_resp.content if isinstance(block, ToolUseBlock)]
    matching_tool_uses = [
        tu
        for tu in tool_uses
        if tu.id.strip() and tu.name == "get_weather" and isinstance(tu.input, dict)
    ]
    assert matching_tool_uses, (
        f"{target_name}: tool_roundtrip turn 1 missing valid get_weather ToolUseBlock "
        f"in {turn1_resp.content!r}"
    )

    tool_result_blocks = tuple(
        ToolResultBlock(
            tool_use_id=tu.id,
            output=_TOOL_RESULT_JSON,
            is_error=False,
        )
        for tu in tool_uses
    )
    turn2_req = LlmRequest(
        model=model,
        messages=(
            system_msg,
            tool_user_msg,
            Message(role=Role.ASSISTANT, content=turn1_resp.content),
            Message(role=Role.USER, content=tool_result_blocks),
        ),
        max_tokens=1024,
        tools=(_WEATHER_TOOL,),
        tool_choice=ToolChoiceNone(),
    )
    turn2_resp = await _chat(provider).dispatch(turn2_req)
    turn2_text = _concat_text(turn2_resp.content)
    assert turn2_text.strip(), f"{target_name}: tool_roundtrip turn 2 returned empty text"
    assert turn2_resp.finish_reason.kind in _ALLOWED_TEXT_FINISH_REASONS, (
        f"{target_name}: tool_roundtrip turn 2 unexpected finish_reason "
        f"{turn2_resp.finish_reason!r}"
    )
    _report_ok(
        target_name,
        model,
        "tool_roundtrip",
        turn1_resp.usage,
        turn2_resp.usage,
    )

    # 4. structured_output
    structured_req = LlmRequest(
        model=model,
        messages=(
            Message.system(_SYSTEM_PROMPT),
            Message.user(_STRUCTURED_PROMPT),
        ),
        max_tokens=1024,
        response_format=_STRUCTURED_FORMAT,
    )
    structured_resp = await _chat(provider).dispatch(structured_req)
    # pytest shows this only when the test fails, next to the parse error.
    print(f"{target_name}: structured_output text: {structured_resp.text!r}")
    parsed = structured_resp.parse_json()
    assert isinstance(parsed, dict), (
        f"{target_name}: structured_output expected JSON object, got {type(parsed).__name__}"
    )
    assert parsed.get("ok") is True, (
        f"{target_name}: structured_output expected ok=True, got {parsed!r}"
    )
    assert parsed.get("answer") == 42, (
        f"{target_name}: structured_output expected answer=42, got {parsed!r}"
    )
    _report_ok(target_name, model, "structured_output", structured_resp.usage)

    # prompt_cache, for anthropic (whose wire the flag changes), openai and gemini (which cache a
    # long prompt on their own). The same request twice; the second reads what the first cached.
    # OpenAI and Gemini cache as best effort, so a second call that reads nothing is reported as
    # not_cached there.
    if prompt_cache is not None and prompt_cache.prompt_cache:
        cache_req = LlmRequest(
            model=model,
            messages=(Message.system(_SYSTEM_PROMPT), Message.user(_cache_prompt())),
            max_tokens=16,
            prompt_caching=True,
        )
        first = await _chat(provider).dispatch(cache_req)
        second = await _chat(provider).dispatch(cache_req)
        cached = _total([second.usage], "cached_tokens")
        guaranteed = prompt_cache.cache_guaranteed
        # A run just before this one may have written the cache that call 1 then reads.
        written = _total([first.usage], "cache_write_tokens")
        assert written + _total([first.usage], "cached_tokens") > 0 or not guaranteed, (
            f"{target_name}: prompt_cache expected cache_write_tokens or cached_tokens > 0 "
            f"on call 1, got {first.usage!r}"
        )
        cache_counts = f"got {second.usage!r}"
        assert cached > 0 or not guaranteed, (
            f"{target_name}: prompt_cache expected cached_tokens > 0 on call 2, {cache_counts}"
        )
        assert cached <= _total([second.usage], "input_tokens"), (
            f"{target_name}: prompt_cache expected cached_tokens <= input_tokens on call 2, "
            f"{cache_counts}"
        )
        usages = [first.usage, second.usage]
        print(
            f"[smoke] target={target_name} model={model} check=prompt_cache ok "
            f"input_tokens={_total(usages, 'input_tokens')} "
            f"output_tokens={_total(usages, 'output_tokens')} "
            f"cached_tokens={_total(usages, 'cached_tokens')}"
            f"{' not_cached' if cached == 0 else ''}"
        )

    # list_models
    models = await provider.list_models()
    assert models, f"{target_name}: list_models returned no models"
    for info in models:
        assert info.id.strip(), f"{target_name}: list_models returned an empty id"
    if target_name in ("anthropic", "gemini", "openrouter"):
        assert any(info.context_window is not None for info in models), (
            f"{target_name}: list_models returned no published context window"
        )
    print(f"[smoke] target={target_name} model={model} check=list_models ok models={len(models)}")


def _total(usages: Sequence[TokenUsage | None], count: str) -> int:
    """The total of one count over the calls that report it."""
    return sum(getattr(usage, count) or 0 for usage in usages if usage is not None)


def _report_ok(target_name: str, model: str, check: str, *usages: TokenUsage | None) -> None:
    input_tokens = _total(usages, "input_tokens")
    output_tokens = _total(usages, "output_tokens")
    print(
        f"[smoke] target={target_name} model={model} check={check} ok "
        f"input_tokens={input_tokens} output_tokens={output_tokens}"
    )


# ---------------------------------------------------------------------------------------------
# Edge checks (Anthropic, OpenAI, Gemini and OpenRouter): every request feature the adapter maps,
# run live once per language after the shared checks. `recorded` keeps the replies of requests
# built from fixed inputs; `direct` serves the calls whose request carries an earlier reply (or a
# stream), and `bad_key` holds a credential the vendor refuses.


@contextlib.asynccontextmanager
async def _bad_key_provider(vendor: _EdgeVendor, base_url: str | None) -> AsyncGenerator[Provider]:
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id=vendor.bad_key_profile,
            kind=vendor.kind,
            base_url=base_url,
        )
    )
    # The provider owns its own copy of the key, so the credential closes right away.
    with ApiKeyCredential(vendor.bad_key) as credential:
        provider = create_provider(profile, credential, ClientOptions())
    async with provider:
        yield provider


def _refused_by_model(err: LlmProviderError) -> bool:
    """A 400 saying the model does not accept a request feature: the vendor's choice per
    model, reported as refused_by_model rather than failed."""
    match err.detail:
        case StatusErrorDetail(status=400, message=message):
            m = message.lower()
            return (
                "not supported" in m
                or "does not support" in m
                or "deprecated" in m
                or "cannot be disabled" in m
            )
        # OpenRouter, for a model none of whose hosts takes the input.
        case StatusErrorDetail(status=404, message=message):
            return "No endpoints found that support" in message
        case _:
            return False


class _RetryReporter:
    """Prints one line per attempt the retry policy retried, so a run shows how it rode out a
    busy vendor."""

    def __init__(self, target: str) -> None:
        self._target = target

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        status = "none" if event.http_status is None else str(event.http_status)
        retry_text = ""
        retry = event.retry
        if retry is not None:
            match retry.source:
                case RetrySource.RETRY_AFTER:
                    source = "retry_after"
                case RetrySource.BACKOFF:
                    source = "backoff"
                case _:
                    assert_never(retry.source)
            retry_text = f" delay_ms={retry.delay_ms} source={source}"
        print(
            f"[smoke] attempt target={self._target} attempt={event.attempt} status={status} "
            f"duration_ms={event.duration_ms}{retry_text}"
        )

    def on_call_end(self, event: CallEndEvent) -> None:
        print(
            f"[smoke] call target={self._target} operation={event.operation} "
            f"outcome={event.outcome} attempts={event.attempts} duration_ms={event.duration_ms}"
        )


def _smoke_options(target: str) -> ClientOptions:
    """The options a smoke target runs with: `ResilientRetry`, as a caller that wants to ride
    out a busy vendor would choose, and an observer that reports each retry."""
    return ClientOptions(retry_policy=ResilientRetry(), observer=_RetryReporter(target))


def _report_params(
    target_name: str,
    model: str,
    check: str,
    usages: Sequence[TokenUsage | None],
    seen: list[str],
) -> None:
    """One line for a check that sends one request per parameter value: which were accepted
    (`:ok`), refused by the model (`:refused`) or refused before the network (`:preflight`)."""
    input_tokens = _total(usages, "input_tokens")
    output_tokens = _total(usages, "output_tokens")
    print(
        f"[smoke] target={target_name} model={model} check={check} ok "
        f"input_tokens={input_tokens} output_tokens={output_tokens} {','.join(seen)}"
    )


def _report_refused(target_name: str, model: str, check: str, err: LlmProviderError) -> None:
    print(f"[smoke] target={target_name} model={model} check={check} ok refused_by_model ({err})")


def _weather_request(
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    tool_choice: ToolChoiceAuto | ToolChoiceRequired,
    reasoning: ReasoningEffort | None = None,
) -> LlmRequest:
    return LlmRequest(
        model=model,
        messages=(Message.system(_SYSTEM_PROMPT), Message.user(prompt)),
        max_tokens=max_tokens,
        tools=(_WEATHER_TOOL,),
        tool_choice=tool_choice,
        reasoning=reasoning,
    )


def _smoke_tools() -> dict[str, Any]:
    """tck/smoke-tools.json: a tool list as an MCP server returns it, a task, and the results."""
    return json.loads((_repo_root() / "tck" / "smoke-tools.json").read_text(encoding="utf-8"))


def _smoke_media() -> dict[str, Any]:
    """tck/smoke-media.json: a question about an image and a PDF, and what the answer names."""
    return json.loads((_repo_root() / "tck" / "smoke-media.json").read_text(encoding="utf-8"))


def _tool_definitions(doc: dict[str, Any]) -> tuple[ToolDefinition, ...]:
    return tuple(
        ToolDefinition(
            name=tool["name"], description=tool["description"], input_schema=tool["inputSchema"]
        )
        for tool in doc["tools"]
    )


def _scripted_result(doc: dict[str, Any], call: ToolUseBlock) -> ToolResultBlock:
    """The first scripted result for the tool, with the id the call asks for if it names one."""
    for result in doc["results"]:
        if result["name"] == call.name and result.get("id") in (None, call.input.get("id")):
            return ToolResultBlock(
                tool_use_id=call.id, output=result["text"], is_error=result["isError"]
            )
    return ToolResultBlock(tool_use_id=call.id, output="Unknown tool", is_error=True)


async def _stream_collect(
    provider: Provider, request: LlmRequest, cancel: CancellationToken
) -> tuple[LlmResponse, list[str]]:
    """Stream the request into a StreamAggregator; also return the chunk kinds the checks
    look for, in order."""
    stream = await _chat(provider).dispatch_stream(request, cancel=cancel)
    agg = StreamAggregator()
    seen: list[str] = []
    try:
        async for chunk in stream:
            if isinstance(
                chunk,
                ThinkingDeltaChunk
                | ThinkingSignatureChunk
                | ThinkingEncryptedChunk
                | ToolUseStartChunk
                | ToolUseDeltaChunk
                | ToolUseSignatureChunk,
            ):
                seen.append(chunk.kind)
            agg.push(chunk)
    finally:
        if isinstance(stream, ChunkStream):
            await stream.aclose()
    return agg.finalize(), seen


#: A public MCP server that takes no token, which every provider with MCP servers can reach.
_MCP_SERVER_URL = "https://developers.openai.com/mcp"
#: The server's name: Gemini takes no ``-`` in it.
_MCP_SERVER_NAME = "openai_docs"


def _has_provider_tool(resp: LlmResponse) -> bool:
    return any(isinstance(block, ProviderToolBlock) for block in resp.content)


def _check_citations(resp: LlmResponse) -> tuple[bool, str | None]:
    """Whether the answer names a source, and one without a web address or outside its text."""
    cited = False
    for block in resp.content:
        if not isinstance(block, TextBlock):
            continue
        for citation in block.citations:
            cited = True
            if not (citation.url or "").startswith("http") or (citation.end or 0) > len(block.text):
                return cited, f"{citation!r} does not fit a text of {len(block.text)}"
    return cited, None


# Two texts that mean the same and one that does not.
_EMBEDDING_TEXTS = (
    "The cat sleeps on the sofa.",
    "A kitten is napping on the couch.",
    "The central bank raised interest rates.",
)


def _cosine(a: list[float], b: list[float]) -> float:
    def dot(x: list[float], y: list[float]) -> float:
        return sum(p * q for p, q in zip(x, y, strict=True))

    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


async def run_compat_extras(recorded: Provider, target_name: str, model: str) -> None:
    """What a server of one's own does beside chat, when its model is named.

    Such a server may count no tokens, and give no word times.
    """

    def fail(check: str, msg: str) -> AssertionError:
        return AssertionError(f"{target_name}: {check} {msg}")

    embedding_model = _env("SMOKE_COMPAT_EMBEDDING_MODEL")
    if embedding_model is not None:
        embedder = recorded.embedder()
        if embedder is None:
            raise fail("embeddings", "the provider gives out no embedder")
        try:
            embedded = await embedder.embed(EmbeddingRequest(embedding_model, _EMBEDDING_TEXTS))
        except LlmProviderError as exc:
            raise fail("embeddings", f"embed failed: {exc}") from exc
        cat, kitten, bank = embedded.embeddings
        near, far = _cosine(cat, kitten), _cosine(cat, bank)
        if not near > far:
            raise fail("embeddings", f"texts that mean the same are not closer: {near} and {far}")
        _report_ok(target_name, model, "embeddings")

    transcription_model = _env("SMOKE_COMPAT_TRANSCRIPTION_MODEL")
    if transcription_model is not None:
        transcriber = recorded.transcriber()
        if transcriber is None:
            raise fail("transcription", "the provider gives out no transcriber")
        recording = _smoke_media()["recording"]
        try:
            transcript = await transcriber.transcribe(
                TranscriptionRequest(
                    transcription_model,
                    Base64Source(media_type=recording["media_type"], data=recording["data"]),
                    languages=(recording["language"],),
                )
            )
        except LlmProviderError as exc:
            raise fail("transcription", f"transcribe failed: {exc}") from exc
        if recording["says"] not in transcript.text.lower():
            raise fail("transcription", f"unexpected transcript {transcript.text!r}")
        _report_ok(target_name, model, "transcription")

    speech_model = _env("SMOKE_COMPAT_SPEECH_MODEL")
    if speech_model is not None:
        try:
            spoken = await _speak(recorded, speech_model, None)
        except (LlmProviderError, ValueError) as exc:
            raise fail("speech", str(exc)) from exc
        _report_ok(target_name, model, "speech", spoken)
        try:
            streamed = await _speak_stream(recorded, speech_model, None)
        except (LlmProviderError, ValueError) as exc:
            raise fail("speech_stream", str(exc)) from exc
        _report_ok(target_name, model, "speech_stream", streamed)


async def _speak(provider: Provider, speech_model: str, voice: str | None) -> TokenUsage | None:
    """The `speech` check: `smoke-media.json`'s sentence read aloud, which must come back as WAV."""
    generator = provider.speech_generator()
    if generator is None:
        raise ValueError("the provider gives out no speech generator")
    resp = await generator.generate_speech(
        SpeechRequest(speech_model, _smoke_media()["speech_input"], SpeechFormat.WAV, voice=voice)
    )
    audio = resp.audio
    if (
        not resp.media_type.lower().startswith("audio/")
        or audio[:4] != b"RIFF"
        or audio[8:12] != b"WAVE"
    ):
        raise ValueError(f"not WAV: {resp.media_type} of {len(audio)} bytes")
    return _spoken_tokens(resp.usage)


async def _speak_stream(
    provider: Provider, speech_model: str, voice: str | None
) -> TokenUsage | None:
    """The `speech_stream` check: the same sentence streamed as PCM, which must come as audio
    chunks and then one end chunk."""
    generator = provider.speech_generator()
    if generator is None:
        raise ValueError("the provider gives out no speech generator")
    request = SpeechRequest(
        speech_model, _smoke_media()["speech_input"], SpeechFormat.PCM, voice=voice
    )
    audio_bytes = 0
    end: SpeechEndChunk | None = None
    async with await generator.generate_speech_stream(request) as stream:
        async for chunk in stream:
            match chunk:
                case SpeechAudioChunk() if end is not None:
                    raise ValueError("audio after the end chunk")
                case SpeechAudioChunk(data=data, media_type=media_type):
                    if not media_type.lower().startswith("audio/"):
                        raise ValueError(f"not audio: {media_type}")
                    audio_bytes += len(data)
                case SpeechEndChunk():
                    end = chunk
                case _:
                    assert_never(chunk)
    if end is None:
        raise ValueError("the stream has no end chunk")
    if audio_bytes == 0:
        raise ValueError("the stream has no audio")
    return _spoken_tokens(end.usage)


def _spoken_tokens(usage: SpeechUsage | None) -> TokenUsage | None:
    """The tokens of a speech check, None when the provider reports none."""
    return None if usage is None else TokenUsage(usage.input_tokens, usage.output_tokens)


# The message the `decisions` check asks about.
_DECISION_TEXT = (
    "My parcel arrived today and the screen is cracked. "
    "I want to send it back and get my money back."
)
_DECISION_TEAMS = ("billing", "shipping", "returns")


def _decision_request(model: str, state: DecisionState) -> DecisionRequest:
    """The three questions of the `decisions` check about a state, one of each kind.

    The yes/no question carries no definitions: OpenAI refuses them.
    """
    return DecisionRequest(
        model=model,
        state=state,
        questions=(
            YesNoQuestion("complaint", "The customer is complaining."),
            ChoiceQuestion(
                "team",
                "Which team should handle this message?",
                [ChoiceOption(name) for name in _DECISION_TEAMS],
            ),
            ScoreQuestion("urgency", "How urgent is this message?", ("low", "medium", "high")),
        ),
    )


async def _decide(
    provider: Provider, decision_model: str, state: DecisionState
) -> TokenUsage | None:
    """One call of the `decisions` check: the three questions about `state`, and what their answers
    must hold. The confidence, and the probabilities of a choice, may be absent.

    Returns the tokens, None when the provider counts none.
    """
    decider = provider.decider()
    if decider is None:
        raise ValueError("the provider gives out no decider")
    resp = await decider.decide(_decision_request(decision_model, state))
    match resp.answers:
        case (YesNoAnswer() as complaint, ChoiceAnswer() as team, ScoreAnswer() as urgency):
            pass
        case answers:
            raise ValueError(f"not a yes/no, a choice and a score, each answered: {answers}")
    ids = (complaint.id, team.id, urgency.id)
    if ids != ("complaint", "team", "urgency"):
        raise ValueError(f"the answers are not in question order: {ids}")
    if complaint.probability is None or not complaint.probability > 0.5:
        raise ValueError(f"the complaint is not seen: yes {complaint.probability}")
    if team.choice not in _DECISION_TEAMS:
        raise ValueError(f"the pick is no option: {team.choice}")
    if team.probabilities is not None:
        if tuple(p.name for p in team.probabilities) != _DECISION_TEAMS:
            raise ValueError(f"the probabilities are not in option order: {team.probabilities}")
        by_name = {p.name: p.probability for p in team.probabilities}
        if by_name[team.choice] != max(by_name.values()):
            raise ValueError(f"the pick {team.choice} is not the most probable: {by_name}")
    if urgency.score is None or not 0 <= urgency.score <= 2:
        raise ValueError(f"the score is not from 0 to 2: {urgency.score}")
    return resp.usage.to_token_usage() if resp.usage is not None else None


async def run_system_one(provider: Provider, target_name: str, model: str) -> None:
    """The `decisions` check of a System One server of one's own, its only check.

    It has no chat, and may count no tokens.
    """
    try:
        usage = await _decide(provider, model, TextState(_DECISION_TEXT))
    except (LlmProviderError, ValueError) as exc:
        raise AssertionError(f"{target_name}: decisions {exc}") from exc
    _report_ok(target_name, model, "decisions", usage)


async def run_edges(
    vendor: _EdgeVendor,
    recorded: Provider,
    direct: Provider,
    bad_key: Provider,
    target_name: str,
    model: str,
) -> None:
    cancel = CancellationToken()

    def fail(check: str, msg: str) -> AssertionError:
        return AssertionError(f"{target_name}: {check} {msg}")

    # unicode: non-ASCII and escaped characters out and back.
    req = LlmRequest(
        model=model,
        messages=(Message.system(_SYSTEM_PROMPT), Message.user(_UNICODE_PROMPT)),
        # Room for a model that reasons by default before it answers.
        max_tokens=1024,
    )
    try:
        resp = await _chat(recorded).dispatch(req, cancel=cancel)
    except LlmProviderError as exc:
        raise fail("unicode", f"dispatch failed: {exc}") from exc
    for needle in _UNICODE_NEEDLES:
        if needle not in resp.text:
            raise fail("unicode", f"reply lacks {needle!r}: {resp.text!r}")
    _report_ok(target_name, model, "unicode", resp.usage)

    # reasoning: every level, one call each; `none` sends thinking disabled, so its reply holds
    # no thinking (Gemini refuses `none` before the network). A model may refuse any level.
    reasoning_usage: list[TokenUsage | None] = []
    reasoning_seen: list[str] = []
    for name, level in _REASONING_LEVELS:
        req = LlmRequest(
            model=model,
            messages=(Message.system(_SYSTEM_PROMPT), Message.user(_PING_PROMPT)),
            max_tokens=256,
            reasoning=level,
        )
        if level is ReasoningEffort.NONE and vendor.none_preflight:
            outcome = await _dispatch_outcome(recorded, req, cancel)
            if isinstance(outcome, LlmProviderError) and isinstance(
                outcome.detail, ConfigurationErrorDetail
            ):
                reasoning_seen.append(f"{name}:preflight")
                continue
            raise fail("reasoning", f"{name} expected a configuration refusal, got {outcome!r}")
        try:
            resp = await _chat(recorded).dispatch(req, cancel=cancel)
        except LlmProviderError as exc:
            if not _refused_by_model(exc):
                raise fail("reasoning", f"{name} dispatch failed: {exc}") from exc
            reasoning_seen.append(f"{name}:refused")
            continue
        if level is ReasoningEffort.NONE and any(
            isinstance(block, ThinkingBlock) for block in resp.content
        ):
            raise fail("reasoning", "none returned thinking")
        reasoning_seen.append(f"{name}:ok")
        reasoning_usage.append(resp.usage)
    _report_params(target_name, model, "reasoning", reasoning_usage, reasoning_seen)

    # max_tokens: a reply cut at the caller's limit finishes as max_tokens.
    req = LlmRequest(
        model=model,
        messages=(
            Message.system(_SYSTEM_PROMPT),
            Message.user("Count from 1 to 50, separated by spaces."),
        ),
        max_tokens=vendor.min_tokens,
    )
    try:
        resp = await _chat(recorded).dispatch(req, cancel=cancel)
    except LlmProviderError as exc:
        raise fail("max_tokens", f"dispatch failed: {exc}") from exc
    if resp.finish_reason.kind != "max_tokens":
        raise fail("max_tokens", f"expected finish_reason max_tokens, got {resp.finish_reason!r}")
    _report_ok(target_name, model, "max_tokens", resp.usage)

    # sampling: temperature, top_p and top_k, one call each; a model may refuse any of them.
    sampling_usage: list[TokenUsage | None] = []
    sampling_seen: list[str] = []
    for name, sampling in (
        ("temperature", Sampling(temperature=0.5)),
        ("top_p", Sampling(top_p=0.9)),
        ("top_k", Sampling(top_k=1)),
    ):
        preflight = name in vendor.sampling_preflight
        req = LlmRequest(
            model=model,
            messages=(Message.system(_SYSTEM_PROMPT), Message.user(_PING_PROMPT)),
            max_tokens=1024,  # a thinking model spends output tokens on thoughts first
            sampling=sampling,
        )
        outcome = await _dispatch_outcome(recorded, req, cancel)
        if preflight:
            if isinstance(outcome, LlmProviderError) and isinstance(
                outcome.detail, ConfigurationErrorDetail
            ):
                sampling_seen.append(f"{name}:preflight")
                continue
            raise fail("sampling", f"{name} expected a configuration refusal, got {outcome!r}")
        if isinstance(outcome, LlmProviderError):
            if not _refused_by_model(outcome):
                raise fail("sampling", f"{name} dispatch failed: {outcome}") from outcome
            sampling_seen.append(f"{name}:refused")
            continue
        if not outcome.text.strip():
            raise fail("sampling", f"{name} returned empty text")
        sampling_seen.append(f"{name}:ok")
        sampling_usage.append(outcome.usage)
    _report_params(target_name, model, "sampling", sampling_usage, sampling_seen)

    # structured_reasoning: a JSON schema together with adaptive thinking, one output_config.
    req = LlmRequest(
        model=model,
        messages=(Message.system(_SYSTEM_PROMPT), Message.user(_STRUCTURED_PROMPT)),
        max_tokens=2048,
        response_format=_STRUCTURED_FORMAT,
        reasoning=ReasoningEffort.LOW,
    )
    try:
        resp = await _chat(recorded).dispatch(req, cancel=cancel)
    except LlmProviderError as exc:
        if not vendor.reasoning_optional or not _refused_by_model(exc):
            raise fail("structured_reasoning", f"dispatch failed: {exc}") from exc
        _report_refused(target_name, model, "structured_reasoning", exc)
    else:
        try:
            parsed = json.loads(resp.text.strip())
        except json.JSONDecodeError as exc:
            raise fail("structured_reasoning", f"reply is not JSON: {exc}") from exc
        if (
            not isinstance(parsed, dict)
            or parsed.get("ok") is not True
            or type(parsed.get("answer")) is not int
            or parsed.get("answer") != 42
        ):
            raise fail("structured_reasoning", f"unexpected JSON {parsed!r}")
        _report_ok(target_name, model, "structured_reasoning", resp.usage)

    # tool_choice_required: the model must call a tool.
    req = _weather_request(
        model,
        "What is the weather in Oslo right now?",
        256,
        tool_choice=ToolChoiceRequired(),
    )
    try:
        resp = await _chat(recorded).dispatch(req, cancel=cancel)
    except LlmProviderError as exc:
        if not _refused_by_model(exc):
            raise fail("tool_choice_required", f"dispatch failed: {exc}") from exc
        _report_refused(target_name, model, "tool_choice_required", exc)
    else:
        if not resp.tool_uses or resp.finish_reason.kind != "tool_use":
            raise fail("tool_choice_required", "returned no tool call")
        _report_ok(target_name, model, "tool_choice_required", resp.usage)

    # tool_choice_named: the model must call the named tool, though the question asks for another.
    tool_doc = _smoke_tools()
    req = LlmRequest(
        model=model,
        messages=(Message.system(_SYSTEM_PROMPT), Message.user(_NAMED_TOOL_PROMPT)),
        max_tokens=1024,
        tools=_tool_definitions(tool_doc),
        tool_choice=ToolChoiceTool(name="get-ticket"),
    )
    try:
        resp = await _chat(recorded).dispatch(req, cancel=cancel)
    except LlmProviderError as exc:
        if not _refused_by_model(exc):
            raise fail("tool_choice_named", f"dispatch failed: {exc}") from exc
        _report_refused(target_name, model, "tool_choice_named", exc)
    else:
        names = {call.name for call in resp.tool_uses}
        if "get-ticket" not in names or resp.finish_reason.kind != "tool_use":
            raise fail("tool_choice_named", f"expected a get-ticket call, got {sorted(names)}")
        _report_ok(target_name, model, "tool_choice_named", resp.usage)

    # parallel_tools: two tool calls in one reply, answered in one message with one result and
    # one error result.
    turn1 = _weather_request(
        model,
        "Get the current weather for Oslo and for Bergen. Call get_weather once for each city, "
        "both calls in this one reply.",
        512,
        tool_choice=ToolChoiceAuto(),
    )
    try:
        turn1_resp = await _chat(recorded).dispatch(turn1, cancel=cancel)
    except LlmProviderError as exc:
        raise fail("parallel_tools", f"turn 1 failed: {exc}") from exc
    calls = turn1_resp.tool_uses
    if len(calls) < 2 or calls[0].id == calls[1].id:
        raise fail("parallel_tools", f"expected two tool calls with distinct ids, got {len(calls)}")
    results = [ToolResultBlock(tool_use_id=calls[0].id, output=_TOOL_RESULT_JSON, is_error=False)]
    results.extend(
        ToolResultBlock(tool_use_id=call.id, output="weather service unavailable", is_error=True)
        for call in calls[1:]
    )
    turn2 = LlmRequest(
        model=model,
        messages=(
            *turn1.messages,
            turn1_resp.to_assistant_message(),
            Message.tool_results(results),
        ),
        # Room for a model that reasons by default before it answers.
        max_tokens=1024,
        tools=(_WEATHER_TOOL,),
        tool_choice=ToolChoiceNone(),
    )
    try:
        turn2_resp = await _chat(direct).dispatch(turn2, cancel=cancel)
    except LlmProviderError as exc:
        raise fail("parallel_tools", f"turn 2 failed: {exc}") from exc
    if (
        not turn2_resp.text.strip()
        or turn2_resp.finish_reason.kind not in _ALLOWED_TEXT_FINISH_REASONS
    ):
        raise fail("parallel_tools", "turn 2 returned no final text")
    _report_ok(target_name, model, "parallel_tools", turn1_resp.usage, turn2_resp.usage)

    # stream_tool: a tool call whose arguments arrive as deltas.
    req = _weather_request(
        model,
        "What is the weather in Oslo right now? Use the tool.",
        256,
        tool_choice=ToolChoiceAuto(),
    )
    try:
        resp, seen = await _stream_collect(direct, req, cancel)
    except (LlmProviderError, AggregatorError) as exc:
        raise fail("stream_tool", f"stream failed: {exc}") from exc
    city = resp.tool_uses[0].input.get("city") if resp.tool_uses else None
    if (
        "tool_use_start" not in seen
        or "tool_use_delta" not in seen
        or not isinstance(city, str)
        or not city
    ):
        raise fail("stream_tool", f"expected a streamed get_weather call with a city, saw {seen!r}")
    if resp.finish_reason.kind != "tool_use":
        raise fail("stream_tool", f"unexpected finish_reason {resp.finish_reason!r}")
    _report_ok(target_name, model, "stream_tool", resp.usage)

    # tool_loop: streamed rounds over several tools, one of them without arguments, with a failed
    # result among them, until the model answers.
    messages = [Message.system(_SYSTEM_PROMPT), Message.user(tool_doc["task"])]
    called: set[str] = set()
    failed_results = 0
    loop_usage: list[TokenUsage | None] = []
    while True:
        if len(loop_usage) == _MAX_LOOP_ROUNDS:
            raise fail("tool_loop", f"no answer after {_MAX_LOOP_ROUNDS} rounds")
        req = LlmRequest(
            model=model,
            messages=tuple(messages),
            max_tokens=4096,
            tools=_tool_definitions(tool_doc),
            tool_choice=ToolChoiceAuto(),
        )
        try:
            resp, _ = await _stream_collect(direct, req, cancel)
        except (LlmProviderError, AggregatorError) as exc:
            raise fail("tool_loop", f"round {len(loop_usage) + 1} failed: {exc}") from exc
        loop_usage.append(resp.usage)
        if not resp.tool_uses:
            break
        results = [_scripted_result(tool_doc, call) for call in resp.tool_uses]
        called.update(call.name for call in resp.tool_uses)
        failed_results += sum(result.is_error for result in results)
        messages += [resp.to_assistant_message(), Message.tool_results(results)]
    if called != {tool["name"] for tool in tool_doc["tools"]} or failed_results == 0:
        raise fail(
            "tool_loop", f"called only {sorted(called)}, with {failed_results} failed results"
        )
    if "4101" not in resp.text or resp.finish_reason.kind != "end_turn":
        raise fail("tool_loop", f"unexpected answer {resp.text!r} ({resp.finish_reason!r})")
    _report_ok(target_name, model, "tool_loop", *loop_usage)

    # media_input: an image and a PDF as data, in one message with a question about both. A model
    # that takes no images refuses it.
    media = _smoke_media()
    image, document = media["image"], media["document"]
    req = LlmRequest(
        model=model,
        messages=(
            Message(
                role=Role.USER,
                content=(
                    ImageBlock(
                        source=Base64Source(media_type=image["media_type"], data=image["data"])
                    ),
                    DocumentBlock(
                        source=Base64Source(
                            media_type=document["media_type"], data=document["data"]
                        ),
                        filename=document["filename"],
                    ),
                    TextBlock(text=media["question"]),
                ),
            ),
        ),
        max_tokens=1024,
    )
    try:
        resp = await _chat(direct).dispatch(req, cancel)
    except LlmProviderError as exc:
        if not _refused_by_model(exc):
            raise fail("media_input", f"dispatch failed: {exc}") from exc
        _report_refused(target_name, model, "media_input", exc)
    else:
        if not all(word in resp.text.lower() for word in media["answer_contains"]):
            raise fail("media_input", f"unexpected answer {resp.text!r}")
        _report_ok(target_name, model, "media_input", resp.usage)

    # tool_media: a tool gives an image and no text. A model that takes no images refuses it.
    look = ToolDefinition(**media["tool"])
    look_messages = [Message.user(media["tool_question"])]

    def look_request() -> LlmRequest:
        return LlmRequest(
            model=model, messages=tuple(look_messages), tools=(look,), max_tokens=1024
        )

    try:
        turn1 = await _chat(direct).dispatch(look_request(), cancel)
    except LlmProviderError as exc:
        raise fail("tool_media", f"turn 1 dispatch failed: {exc}") from exc
    picture = ImageBlock(source=Base64Source(media_type=image["media_type"], data=image["data"]))
    looks = [
        ToolResultBlock(tool_use_id=call.id, output="", is_error=False, media=(picture,))
        for call in turn1.tool_uses
    ]
    if not looks:
        raise fail("tool_media", "turn 1 called no tool")
    look_messages += [turn1.to_assistant_message(), Message.tool_results(looks)]
    try:
        turn2 = await _chat(direct).dispatch(look_request(), cancel)
    except LlmProviderError as exc:
        if not _refused_by_model(exc):
            raise fail("tool_media", f"turn 2 dispatch failed: {exc}") from exc
        _report_refused(target_name, model, "tool_media", exc)
    else:
        if not all(word in turn2.text.lower() for word in media["tool_answer_contains"]):
            raise fail("tool_media", f"unexpected answer {turn2.text!r}")
        _report_ok(target_name, model, "tool_media", turn1.usage, turn2.usage)

    # web_search: the provider searches by itself, with a tool of the caller in the same request;
    # the streamed answer then goes back whole, so the vendor checks its own blocks.
    question = Message.user(
        "Search the web for the newest stable version of the Rust programming language. "
        "Answer in one sentence."
    )
    search = LlmRequest(
        model=model,
        messages=(question,),
        max_tokens=4096,
        tools=(_WEATHER_TOOL,),
        provider_tools=(WebSearch(),),
    )
    try:
        first = search
        if target_name == "gemini":
            time_range = TimeRange(start="2026-10-01T00:00:00Z", end="2026-12-01T00:00:00Z")
            first = replace(search, provider_tools=(WebSearch(time_range=time_range),))
        found, _ = await _stream_collect(direct, first, cancel)
    except LlmProviderError as exc:
        if not _refused_by_model(exc):
            raise fail("web_search", f"turn 1 stream failed: {exc}") from exc
        _report_refused(target_name, model, "web_search", exc)
    except AggregatorError as exc:
        raise fail("web_search", f"turn 1 stream failed: {exc}") from exc
    else:
        cited, misfit = _check_citations(found)
        if misfit is not None:
            raise fail("web_search", misfit)
        if cited and vendor.provider_tool_blocks and not _has_provider_tool(found):
            raise fail("web_search", "sources without a provider_tool block")
        if not found.text.strip():
            raise fail("web_search", "turn 1 returned empty text")
        again = replace(
            search,
            messages=(
                question,
                found.to_assistant_message(),
                Message.user("Say that again in Norwegian."),
            ),
        )
        try:
            resp = await _chat(direct).dispatch(again, cancel)
        except LlmProviderError as exc:
            raise fail("web_search", f"turn 2 dispatch failed: {exc}") from exc
        if not resp.text.strip():
            raise fail("web_search", "turn 2 returned empty text")
        if cited:
            _report_ok(target_name, model, "web_search", found.usage, resp.usage)
        else:
            _report_params(
                target_name, model, "web_search", [found.usage, resp.usage], ["not_cited"]
            )

    # web_fetch: the provider reads a page by its address.
    if vendor.web_fetch:
        req = LlmRequest(
            model=model,
            messages=(
                Message.user("Fetch https://example.com and quote the heading of the page."),
            ),
            max_tokens=4096,
            provider_tools=(WebFetch(),),
        )
        try:
            resp = await _chat(direct).dispatch(req, cancel)
        except LlmProviderError as exc:
            if not _refused_by_model(exc):
                raise fail("web_fetch", f"dispatch failed: {exc}") from exc
            _report_refused(target_name, model, "web_fetch", exc)
        else:
            if "example domain" not in resp.text.lower():
                raise fail("web_fetch", f"unexpected answer {resp.text!r}")
            if vendor.provider_tool_blocks and not _has_provider_tool(resp):
                raise fail("web_fetch", "no provider_tool block")
            _report_ok(target_name, model, "web_fetch", resp.usage)

    # code_execution: the provider runs code the model writes; the streamed answer then goes back
    # whole, with its container where the provider names one.
    if vendor.kind is not ProviderKind.OPENROUTER:
        question = Message.user(
            "Use code execution to add up the first 20 prime numbers. Reply with only the number."
        )
        code = LlmRequest(
            model=model,
            messages=(question,),
            max_tokens=4096,
            provider_tools=(CodeExecution(),),
        )
        try:
            ran, _ = await _stream_collect(direct, code, cancel)
        except LlmProviderError as exc:
            if not _refused_by_model(exc):
                raise fail("code_execution", f"turn 1 stream failed: {exc}") from exc
            _report_refused(target_name, model, "code_execution", exc)
        except AggregatorError as exc:
            raise fail("code_execution", f"turn 1 stream failed: {exc}") from exc
        else:
            if "639" not in ran.text or not _has_provider_tool(ran):
                raise fail(
                    "code_execution", f"expected 639 and a provider_tool block, got {ran.text!r}"
                )
            container = ran.container_id
            if container is None and vendor.kind is not ProviderKind.GEMINI:
                raise fail("code_execution", "no container id")
            again = replace(
                code,
                messages=(
                    question,
                    ran.to_assistant_message(),
                    Message.user(
                        "Now use code execution to subtract 39 from it. Reply with only the number."
                    ),
                ),
                provider_tools=(CodeExecution(container=container),),
            )
            try:
                resp = await _chat(direct).dispatch(again, cancel)
            except LlmProviderError as exc:
                raise fail("code_execution", f"turn 2 dispatch failed: {exc}") from exc
            if "600" not in resp.text:
                raise fail("code_execution", f"expected 600, got {resp.text!r}")
            _report_ok(target_name, model, "code_execution", ran.usage, resp.usage)

    # computer_use: the model asks for a screenshot by its provider's own tool, streamed; the call
    # then goes back whole with a picture as the answer. Gemini wants the page's address beside it.
    if vendor.kind is not ProviderKind.OPENROUTER:
        question = Message.user(media["screen_question"])
        screen = LlmRequest(
            model=model,
            messages=(question,),
            max_tokens=2048,
            computer_use=ComputerUse(environment=ComputerEnvironment.BROWSER),
        )
        try:
            asked, _ = await _stream_collect(direct, screen, cancel)
        except LlmProviderError as exc:
            if not _refused_by_model(exc):
                raise fail("computer_use", f"turn 1 stream failed: {exc}") from exc
            _report_refused(target_name, model, "computer_use", exc)
        except AggregatorError as exc:
            raise fail("computer_use", f"turn 1 stream failed: {exc}") from exc
        else:
            gemini = vendor.kind is ProviderKind.GEMINI
            calls = asked.tool_uses
            if not calls or any((call.toolset is None) is not gemini for call in calls):
                raise fail("computer_use", f"turn 1 made no marked call: {asked.content!r}")
            screens = [
                ToolResultBlock(
                    tool_use_id=call.id,
                    output="",
                    is_error=False,
                    media=(picture,),
                    data={"url": "https://example.com/"} if gemini else None,
                )
                for call in calls
            ]
            again = replace(
                screen,
                messages=(question, asked.to_assistant_message(), Message.tool_results(screens)),
            )
            try:
                resp = await _chat(direct).dispatch(again, cancel)
            except LlmProviderError as exc:
                raise fail("computer_use", f"turn 2 dispatch failed: {exc}") from exc
            if not all(word in resp.text.lower() for word in media["tool_answer_contains"]):
                raise fail("computer_use", f"unexpected answer {resp.text!r}")
            _report_ok(target_name, model, "computer_use", asked.usage, resp.usage)

    # mcp: the provider lists a public MCP server's tools and calls them itself; the answer then
    # goes back whole for a second turn, which the vendor must take.
    if vendor.kind is not ProviderKind.OPENROUTER:
        docs = (Mcp(servers=(McpServer(name=_MCP_SERVER_NAME, url=_MCP_SERVER_URL),)),)
        question = Message.user(
            "Use the docs server to find what the Responses API is. Answer in one sentence."
        )
        listed = LlmRequest(model=model, messages=(question,), max_tokens=4096, provider_tools=docs)
        try:
            first = await _chat(direct).dispatch(listed, cancel)
        except LlmProviderError as exc:
            if not _refused_by_model(exc):
                raise fail("mcp", f"turn 1 dispatch failed: {exc}") from exc
            _report_refused(target_name, model, "mcp", exc)
        else:
            if not _has_provider_tool(first):
                raise fail("mcp", "turn 1 has no provider_tool block")
            if not first.text.strip():
                raise fail("mcp", "turn 1 has no text")
            again = replace(
                listed,
                messages=(
                    question,
                    first.to_assistant_message(),
                    Message.user("Now name one built-in tool of that API, in a few words."),
                ),
            )
            try:
                resp = await _chat(direct).dispatch(again, cancel)
            except LlmProviderError as exc:
                raise fail("mcp", f"turn 2 dispatch failed: {exc}") from exc
            if not resp.text.strip():
                raise fail("mcp", "turn 2 has no text")
            _report_ok(target_name, model, "mcp", first.usage, resp.usage)

    # tool_search: three deferred tools behind the provider's tool search; the model must find
    # and call the weather tool, and the answer goes back whole with the result. OpenAI takes the
    # call back only with its namespace.
    if vendor.kind in (ProviderKind.ANTHROPIC, ProviderKind.OPENAI):

        def other(name: str, description: str) -> ToolDefinition:
            return ToolDefinition(
                name=name,
                description=description,
                input_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
                defer_loading=True,
            )

        deferred = (
            replace(_WEATHER_TOOL, defer_loading=True),
            other("get_stock_price", "Return the price of a stock."),
            other("send_email", "Send an email."),
        )
        search = (ToolSearch(),)
        question = Message.user("What is the weather in Oslo? Use your tools.")
        asked = LlmRequest(
            model=model,
            messages=(question,),
            max_tokens=1024,
            tools=deferred,
            provider_tools=search,
        )
        try:
            first = await _chat(direct).dispatch(asked, cancel)
        except LlmProviderError as exc:
            if not _refused_by_model(exc):
                raise fail("tool_search", f"turn 1 dispatch failed: {exc}") from exc
            _report_refused(target_name, model, "tool_search", exc)
        else:
            if not _has_provider_tool(first):
                raise fail("tool_search", "turn 1 has no provider_tool block")
            call = next((c for c in first.tool_uses if c.name == _WEATHER_TOOL.name), None)
            if call is None:
                raise fail("tool_search", "turn 1 did not call get_weather")
            result = ToolResultBlock(tool_use_id=call.id, output="Sunny, 3 C", is_error=False)
            again = replace(
                asked,
                messages=(question, first.to_assistant_message(), Message.tool_results([result])),
            )
            try:
                resp = await _chat(direct).dispatch(again, cancel)
            except LlmProviderError as exc:
                raise fail("tool_search", f"turn 2 dispatch failed: {exc}") from exc
            if not resp.text.strip():
                raise fail("tool_search", "turn 2 has no text")
            _report_ok(target_name, model, "tool_search", first.usage, resp.usage)

    # thinking_replay: streamed reasoning with its signature (Anthropic), encrypted content
    # (OpenAI, OpenRouter) or tool call signature (Gemini), then the reply replayed verbatim with
    # the tool result; the vendor checks it. A model without reasoning refuses the level.
    turn1 = _weather_request(
        model,
        "First count the prime numbers below 200, then call get_weather for Oslo.",
        4096,
        tool_choice=ToolChoiceAuto(),
        reasoning=ReasoningEffort.HIGH,
    )
    try:
        turn1_resp, seen = await _stream_collect(direct, turn1, cancel)
    except LlmProviderError as exc:
        if not vendor.reasoning_optional or not _refused_by_model(exc):
            raise fail("thinking_replay", f"turn 1 stream failed: {exc}") from exc
        _report_refused(target_name, model, "thinking_replay", exc)
    except AggregatorError as exc:
        raise fail("thinking_replay", f"turn 1 stream failed: {exc}") from exc
    else:
        match vendor.thinking_proof:
            case _ThinkingProof.SIGNATURE:
                proof = any(
                    isinstance(block, ThinkingBlock) and bool(block.signature)
                    for block in turn1_resp.content
                )
                chunk = "thinking_signature"
            case _ThinkingProof.ENCRYPTED:
                proof = any(
                    isinstance(block, ThinkingBlock) and bool(block.encrypted)
                    for block in turn1_resp.content
                )
                chunk = "thinking_encrypted"
            case _ThinkingProof.TOOL_SIGNATURE:
                proof = any(
                    isinstance(block, ToolUseBlock) and bool(block.signature)
                    for block in turn1_resp.content
                )
                chunk = "tool_use_signature"
            case _:
                assert_never(vendor.thinking_proof)
        calls = turn1_resp.tool_uses
        not_reasoned = vendor.reasoning_optional and not any(
            isinstance(block, ThinkingBlock) for block in turn1_resp.content
        )
        if (not not_reasoned and (not proof or chunk not in seen)) or not calls:
            raise fail(
                "thinking_replay",
                f"expected replayable thinking ({chunk}) and a tool call, saw {seen!r} "
                f"and {len(calls)} calls",
            )
        turn2 = LlmRequest(
            model=model,
            messages=(
                *turn1.messages,
                turn1_resp.to_assistant_message(),
                Message.tool_results(
                    [
                        ToolResultBlock(
                            tool_use_id=call.id, output=_TOOL_RESULT_JSON, is_error=False
                        )
                        for call in calls
                    ]
                ),
            ),
            max_tokens=4096,
            tools=(_WEATHER_TOOL,),
            tool_choice=ToolChoiceAuto(),
            reasoning=ReasoningEffort.HIGH,
        )
        try:
            turn2_resp = await _chat(direct).dispatch(turn2, cancel=cancel)
        except LlmProviderError as exc:
            raise fail("thinking_replay", f"turn 2 failed: {exc}") from exc
        if not turn2_resp.text.strip():
            raise fail("thinking_replay", "turn 2 returned no text")
        if not_reasoned:
            _report_params(
                target_name,
                model,
                "thinking_replay",
                [turn1_resp.usage, turn2_resp.usage],
                ["not_reasoned"],
            )
        else:
            _report_ok(target_name, model, "thinking_replay", turn1_resp.usage, turn2_resp.usage)

    # cancel_stream: cancelling after the first text delta ends the stream as cancelled.
    req = LlmRequest(
        model=model,
        messages=(
            Message.system(_SYSTEM_PROMPT),
            Message.user("Write the numbers from 1 to 300, one per line."),
        ),
        max_tokens=1024,
    )
    call_cancel = CancellationToken()
    try:
        stream = await _chat(direct).dispatch_stream(req, cancel=call_cancel)
    except LlmProviderError as exc:
        raise fail("cancel_stream", f"dispatch_stream failed: {exc}") from exc
    cancelled = False
    try:
        async with asyncio.timeout(30):
            async for chunk in stream:
                if isinstance(chunk, TextDeltaChunk) and not call_cancel.is_cancelled:
                    call_cancel.cancel()
    except LlmProviderError as exc:
        if exc.kind != "cancelled":
            raise fail("cancel_stream", f"unexpected error {exc}") from exc
        cancelled = True
    except TimeoutError as exc:
        raise fail("cancel_stream", "no cancelled within 30 s") from exc
    finally:
        if isinstance(stream, ChunkStream):
            await stream.aclose()
    if not cancelled:
        raise fail("cancel_stream", "stream ended without cancelled")
    _report_ok(target_name, model, "cancel_stream")

    # embeddings: texts that mean the same lie closer, and a text that is too long is refused.
    if vendor.embedding_model is not None:
        embedder = recorded.embedder()
        if embedder is None:
            raise fail("embeddings", "the provider gives out no embedder")
        try:
            embedded = await embedder.embed(
                EmbeddingRequest(vendor.embedding_model, _EMBEDDING_TEXTS, dimensions=128), cancel
            )
        except LlmProviderError as exc:
            raise fail("embeddings", f"embed failed: {exc}") from exc
        if [len(vector) for vector in embedded.embeddings] != [128] * 3:
            lengths = [len(vector) for vector in embedded.embeddings]
            raise fail("embeddings", f"expected 3 vectors of 128 numbers, got {lengths}")
        cat, kitten, bank = embedded.embeddings
        near, far = _cosine(cat, kitten), _cosine(cat, bank)
        if not near > far:
            raise fail("embeddings", f"texts that mean the same are not closer: {near} and {far}")
        if embedded.usage is None or embedded.usage.input_tokens == 0:
            raise fail("embeddings", "no token count")
        refusal: object = "vectors"
        try:
            await embedder.embed(
                EmbeddingRequest(vendor.embedding_model, ["word " * 10_000]), cancel
            )
        except LlmProviderError as exc:
            refusal = exc.detail
        if not isinstance(refusal, ContextExceededErrorDetail):
            raise fail("embeddings", f"expected context_exceeded for a long text, got {refusal!r}")
        usage = TokenUsage(input_tokens=embedded.usage.input_tokens)
        _report_ok(target_name, model, "embeddings", usage)

    # transcription: the recording comes back as text, with word times and a speaker where the
    # provider has them.
    if vendor.transcription_model is not None:
        transcriber = recorded.transcriber()
        if transcriber is None:
            raise fail("transcription", "the provider gives out no transcriber")
        recording = media["recording"]
        detailed = recorded.kind() is not ProviderKind.OPENAI
        try:
            transcript = await transcriber.transcribe(
                TranscriptionRequest(
                    vendor.transcription_model,
                    Base64Source(media_type=recording["media_type"], data=recording["data"]),
                    languages=(recording["language"],),
                    vocabulary=(recording["term"],),
                    word_timestamps=detailed,
                    speakers=detailed,
                ),
                cancel,
            )
        except LlmProviderError as exc:
            raise fail("transcription", f"transcribe failed: {exc}") from exc
        if recording["says"] not in transcript.text.lower():
            raise fail("transcription", f"unexpected transcript {transcript.text!r}")
        if detailed and not transcript.words[0].start < transcript.words[-1].end:
            raise fail("transcription", f"the words are not in order: {transcript.words}")
        counted = transcript.usage
        if counted is None:
            raise fail("transcription", "no usage")
        usage = TokenUsage(input_tokens=counted.input_tokens, output_tokens=counted.output_tokens)
        _report_ok(target_name, model, "transcription", usage)

    # image: one image from a text, and that image changed.
    if vendor.image_model is not None:
        generator = recorded.image_generator()
        if generator is None:
            raise fail("image", "the provider gives out no image generator")
        made: tuple[Base64Source, ...] = ()
        image_usages: list[TokenUsage] = []
        for prompt in (media["image_prompt"], media["image_edit_prompt"]):
            try:
                drawn = await generator.generate_image(
                    ImageRequest(
                        vendor.image_model,
                        prompt,
                        images=made,
                        quality=None if recorded.kind() is ProviderKind.GEMINI else "low",
                        output_format=ImageFormat.JPEG,
                    ),
                    cancel,
                )
            except LlmProviderError as exc:
                raise fail("image", f"{prompt} failed: {exc}") from exc
            image = drawn.images[0]
            if image.media_type != "image/jpeg" or not image.data.startswith(b"\xff\xd8\xff"):
                raise fail("image", f"{prompt}: not a JPEG: {image}")
            made = (Base64Source(image.media_type, base64.b64encode(image.data).decode()),)
            if drawn.usage is None:
                raise fail("image", "no usage")
            image_usages.append(TokenUsage(drawn.usage.input_tokens, drawn.usage.output_tokens))
        _report_ok(target_name, model, "image", *image_usages)

    # speech: a sentence read aloud as WAV; speech_stream: the same as PCM while it is made.
    if vendor.speech is not None:
        speech_model, voice = vendor.speech
        try:
            spoken = await _speak(recorded, speech_model, voice)
        except (LlmProviderError, ValueError) as exc:
            raise fail("speech", str(exc)) from exc
        _report_ok(target_name, model, "speech", spoken)
        try:
            streamed = await _speak_stream(recorded, speech_model, voice)
        except (LlmProviderError, ValueError) as exc:
            raise fail("speech_stream", str(exc)) from exc
        _report_ok(target_name, model, "speech_stream", streamed)

    # decisions: a yes/no, a choice and a score about one text, a model the vendor does not have
    # refused, and on OpenAI the same questions about a JSON object.
    if vendor.decision_model is not None:
        decision_model = vendor.decision_model

        async def counted(state: DecisionState) -> TokenUsage:
            try:
                usage = await _decide(recorded, decision_model, state)
            except (LlmProviderError, ValueError) as exc:
                raise fail("decisions", f"{type(state).__name__}: {exc}") from exc
            if usage is None or not usage.input_tokens:
                raise fail("decisions", f"{type(state).__name__}: no token count")
            return usage

        text_state = TextState(_DECISION_TEXT)
        decision_usages = [await counted(text_state)]
        decider = recorded.decider()
        assert decider is not None
        decision_refusal: object = "answers"
        try:
            await decider.decide(_decision_request(vendor.unknown_model, text_state), cancel)
        except LlmProviderError as exc:
            decision_refusal = exc.detail
        if not isinstance(decision_refusal, StatusErrorDetail):
            raise fail(
                "decisions",
                f"expected a status error for an unknown model, got {decision_refusal!r}",
            )
        if vendor.kind is ProviderKind.OPENAI:
            message = {"order": 4471, "channel": "email", "message": _DECISION_TEXT}
            decision_usages.append(await counted(JsonState(message)))
        _report_ok(target_name, model, "decisions", *decision_usages)

    # error_unknown_model and error_bad_key: vendor refusals surface as status errors.
    req = LlmRequest(
        model=vendor.unknown_model,
        messages=(Message.user(_PING_PROMPT),),
        max_tokens=16,
    )
    outcome = await _dispatch_outcome(direct, req, cancel)
    if not _is_status(outcome, vendor.unknown_model_status):
        raise fail(
            "error_unknown_model",
            f"expected status {vendor.unknown_model_status}, got {outcome!r}",
        )
    _report_ok(target_name, model, "error_unknown_model")
    req = LlmRequest(model=model, messages=(Message.user(_PING_PROMPT),), max_tokens=16)
    outcome = await _dispatch_outcome(bad_key, req, cancel)
    if not _is_status(outcome, vendor.bad_key_status):
        raise fail("error_bad_key", f"expected status {vendor.bad_key_status}, got {outcome!r}")
    _report_ok(target_name, model, "error_bad_key")


async def _dispatch_outcome(
    provider: Provider, request: LlmRequest, cancel: CancellationToken
) -> LlmResponse | LlmProviderError:
    try:
        return await _chat(provider).dispatch(request, cancel=cancel)
    except LlmProviderError as exc:
        return exc


def _is_status(outcome: LlmResponse | LlmProviderError, status: int) -> bool:
    if not isinstance(outcome, LlmProviderError):
        return False
    match outcome.detail:
        case StatusErrorDetail(status=got):
            return got == status
        case _:
            return False


def _write_cassette(recorder: RecordingProvider, target_name: str) -> None:
    """Writes the cassette to ``SMOKE_CASSETTE_DIR/python-<target>.json`` when that is set."""
    directory = (os.environ.get("SMOKE_CASSETTE_DIR") or "").strip()
    if not directory:
        return
    path = pathlib.Path(directory) / f"python-{target_name}.json"
    cassette = recorder.into_cassette(f"smoke/{target_name}").to_dict()
    path.write_text(json.dumps(cassette, indent=2) + "\n", encoding="utf-8")
    print(f"[smoke] target={target_name} cassette={path}")


def _build_live_targets() -> list[_LiveTarget]:
    targets: list[_LiveTarget] = []

    openai_key = _env("OPENAI_API_KEY")
    if openai_key is not None:
        targets.append(
            _LiveTarget(
                name="openai",
                model=_env("SMOKE_OPENAI_MODEL") or "gpt-6-luna",
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-openai",
                        kind=ProviderKind.OPENAI,
                        base_url=_env("SMOKE_OPENAI_BASE_URL"),
                    )
                ),
                credential=ApiKeyCredential(openai_key),
            )
        )

    gemini_key = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
    if gemini_key is not None:
        targets.append(
            _LiveTarget(
                name="gemini",
                model=_env("SMOKE_GEMINI_MODEL") or "gemini-3.5-flash-lite",
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-gemini",
                        kind=ProviderKind.GEMINI,
                        base_url=_env("SMOKE_GEMINI_BASE_URL"),
                    )
                ),
                credential=ApiKeyCredential(gemini_key),
            )
        )

    anthropic_key = _env("ANTHROPIC_API_KEY")
    if anthropic_key is not None:
        targets.append(
            _LiveTarget(
                name="anthropic",
                model=_env("SMOKE_ANTHROPIC_MODEL") or "claude-haiku-5-5",
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-anthropic",
                        kind=ProviderKind.ANTHROPIC,
                        base_url=_env("SMOKE_ANTHROPIC_BASE_URL"),
                    )
                ),
                credential=ApiKeyCredential(anthropic_key),
            )
        )

    openrouter_key = _env("OPENROUTER_API_KEY")
    if openrouter_key is not None:
        targets.append(
            _LiveTarget(
                name="openrouter",
                model=_env("SMOKE_OPENROUTER_MODEL") or "openai/gpt-6-luna",
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-openrouter",
                        kind=ProviderKind.OPENROUTER,
                        base_url=_env("SMOKE_OPENROUTER_BASE_URL"),
                    )
                ),
                credential=ApiKeyCredential(openrouter_key),
            )
        )

    azure_key = _env("AZURE_OPENAI_API_KEY")
    azure_endpoint = _env("AZURE_OPENAI_ENDPOINT")
    azure_deployment = _env("AZURE_OPENAI_DEPLOYMENT")
    if azure_key is not None and azure_endpoint is not None and azure_deployment is not None:
        targets.append(
            _LiveTarget(
                name="azure",
                model=_env("SMOKE_AZURE_MODEL") or azure_deployment,
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-azure",
                        kind=ProviderKind.OPENAI_COMPATIBLE,
                        base_url=azure_endpoint,
                        api_version=_env("SMOKE_AZURE_API_VERSION") or "2025-04-01-preview",
                        deployment=azure_deployment,
                    )
                ),
                credential=ApiKeyCredential(azure_key),
            )
        )

    compat_base_url = _env("SMOKE_COMPAT_BASE_URL")
    compat_model = _env("SMOKE_COMPAT_MODEL")
    if compat_base_url is not None and compat_model is not None:
        compat_key = _env("SMOKE_COMPAT_API_KEY")
        targets.append(
            _LiveTarget(
                name="compat",
                model=compat_model,
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-compat",
                        kind=ProviderKind.OPENAI_COMPATIBLE,
                        base_url=compat_base_url,
                    )
                ),
                credential=ApiKeyCredential(compat_key) if compat_key is not None else None,
            )
        )

    system_one_base_url = _env("SMOKE_SYSTEM_ONE_BASE_URL")
    system_one_model = _env("SMOKE_SYSTEM_ONE_MODEL")
    if system_one_base_url is not None and system_one_model is not None:
        system_one_key = _env("SMOKE_SYSTEM_ONE_API_KEY")
        targets.append(
            _LiveTarget(
                name="system_one",
                model=system_one_model,
                profile=ProviderProfile.create(
                    ProviderProfileParams(
                        id="live-system-one",
                        kind=ProviderKind.SYSTEM_ONE,
                        base_url=system_one_base_url,
                    )
                ),
                credential=ApiKeyCredential(system_one_key) if system_one_key is not None else None,
            )
        )

    return targets


@pytest.mark.skipif(
    "CI" in os.environ,
    reason="the smoke harness runs only on a developer machine, not in CI",
)
async def test_smoke_harness_loopback_selftest() -> None:
    root = _repo_root()
    with _SmokeServerGuard(root) as server:
        async with httpx.AsyncClient() as http:
            for spec in _SELFTEST_SPECS:
                begin_resp = await http.post(
                    f"{server.base_url}/__tck/session",
                    json={"scenario_id": spec.scenario_id},
                )
                begin_resp.raise_for_status()
                begin = begin_resp.json()
                session_id: str = begin["session_id"]
                base_url: str = begin["base_url"]

                profile = ProviderProfile.create(
                    ProviderProfileParams(
                        id=spec.profile_id,
                        kind=spec.kind,
                        base_url=base_url,
                        api_version=spec.api_version,
                        deployment=spec.deployment,
                    )
                )
                credential = ApiKeyCredential(spec.api_key) if spec.api_key is not None else None
                cred_ctx = credential if credential is not None else contextlib.nullcontext()
                with cred_ctx:
                    async with create_provider(
                        profile, credential, _smoke_options(spec.scenario_id)
                    ) as provider:
                        edges = _edge_vendor(spec.kind)
                        if spec.kind is ProviderKind.SYSTEM_ONE:
                            await run_system_one(provider, spec.scenario_id, spec.model)
                        else:
                            await run_smoke_target(provider, spec.scenario_id, spec.model, edges)
                        if edges is not None:
                            async with _bad_key_provider(edges, base_url) as bad_key:
                                await run_edges(
                                    edges,
                                    provider,
                                    provider,
                                    bad_key,
                                    spec.scenario_id,
                                    spec.model,
                                )

                verify_resp = await http.post(
                    f"{server.base_url}/__tck/session/{session_id}/verify"
                )
                verify_resp.raise_for_status()
                verify = verify_resp.json()
                failure = f"{spec.scenario_id}: tck/server wire verification failed: {verify}"
                assert verify.get("ok") is True, failure
                assert not verify.get("errors"), failure


@pytest.mark.skipif(
    os.environ.get("LLM_CLIENT_LIVE_SMOKE") != "1",
    reason="opt-in live vendor smoke test (run via just smoke-python)",
)
async def test_live_vendor_smoke() -> None:
    targets = _build_live_targets()
    if not targets:
        print(
            "No live smoke targets configured. Set one or more vendor environment variables:\n"
            "  openai:     OPENAI_API_KEY "
            "[SMOKE_OPENAI_MODEL, SMOKE_OPENAI_BASE_URL]\n"
            "  gemini:     GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "[SMOKE_GEMINI_MODEL, SMOKE_GEMINI_BASE_URL]\n"
            "  anthropic:  ANTHROPIC_API_KEY "
            "[SMOKE_ANTHROPIC_MODEL, SMOKE_ANTHROPIC_BASE_URL]\n"
            "  openrouter: OPENROUTER_API_KEY "
            "[SMOKE_OPENROUTER_MODEL, SMOKE_OPENROUTER_BASE_URL]\n"
            "  azure:      AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + "
            "AZURE_OPENAI_DEPLOYMENT [SMOKE_AZURE_API_VERSION, SMOKE_AZURE_MODEL]\n"
            "  compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL "
            "[SMOKE_COMPAT_API_KEY, SMOKE_COMPAT_EMBEDDING_MODEL, "
            "SMOKE_COMPAT_TRANSCRIPTION_MODEL, SMOKE_COMPAT_SPEECH_MODEL]\n"
            "  system_one: SMOKE_SYSTEM_ONE_BASE_URL + SMOKE_SYSTEM_ONE_MODEL "
            "[SMOKE_SYSTEM_ONE_API_KEY]"
        )
        require_any = (os.environ.get("SMOKE_REQUIRE_ANY") or "").strip().lower()
        if require_any in {"1", "true"}:
            pytest.fail(
                "SMOKE_REQUIRE_ANY is set, but no live smoke vendor environment variables "
                "are configured."
            )
        return

    failures: list[str] = []
    for target in targets:
        cred_ctx = target.credential if target.credential is not None else contextlib.nullcontext()
        try:
            with cred_ctx:
                # The recorder passes every call through and keeps the unary replies, so a
                # passing target leaves a cassette at no extra cost.
                direct = create_provider(
                    target.profile, target.credential, _smoke_options(target.name)
                )
                async with RecordingProvider(direct) as recorder:
                    if target.name == "system_one":
                        # Decisions are not recorded, so this target leaves no cassette.
                        await run_system_one(direct, target.name, target.model)
                        continue
                    # azure and compat (both openai_compatible) have no edge checks.
                    edges = _LIVE_EDGES.get(target.name)
                    await run_smoke_target(recorder, target.name, target.model, edges)
                    if edges is not None:
                        async with _bad_key_provider(edges, _env(edges.base_url_env)) as bad_key:
                            await run_edges(
                                edges, recorder, direct, bad_key, target.name, target.model
                            )
                    if target.name == "compat":
                        await run_compat_extras(recorder, target.name, target.model)
                    _write_cassette(recorder, target.name)
        except (Exception, pytest.fail.Exception) as exc:
            msg = f"{target.name} ({target.model}): {exc}"
            print(f"[smoke] FAIL {msg}")
            failures.append(msg)

    if failures:
        pytest.fail("live vendor smoke failures:\n" + "\n".join(failures))

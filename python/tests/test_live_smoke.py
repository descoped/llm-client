from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    ChunkStream,
    ClientOptions,
    LlmProvider,
    LlmRequest,
    Message,
    ProviderCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RecordingProvider,
    ResponseFormatJsonSchema,
    Role,
    StreamAggregator,
    TextBlock,
    TextDeltaChunk,
    TokenUsage,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    create_provider,
)

_ALLOWED_TEXT_FINISH_REASONS: frozenset[str] = frozenset(
    {"end_turn", "max_tokens", "stop_sequence"}
)

_SYSTEM_PROMPT = "You are a concise test assistant."
_PING_PROMPT = "Reply with exactly the single word PONG."
_TOOL_PROMPT = "Use the get_weather tool to check the weather in Oslo."
_TOOL_RESULT_JSON = '{"city":"Oslo","temp_c":2,"condition":"clear"}'
_STRUCTURED_PROMPT = "Return JSON with ok set to true and answer set to 42."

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
)


def _cache_prompt() -> str:
    """The prompt of the prompt_cache check: the same text in every language, longer than the
    vendor's minimum cacheable prompt."""
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    lines = [f"Entry {i}: {words}.\n" for i in range(1, 41)]
    return (
        "Reference list for the prompt cache check.\n"
        + "".join(lines)
        + "Reply with exactly the single word OK."
    )


async def run_smoke_target(
    provider: LlmProvider, target_name: str, model: str, prompt_cache: bool
) -> None:
    """Run the smoke checks: unary, streaming, tool roundtrip, structured output, prompt cache
    (anthropic only) and list_models."""
    # 1. unary_text
    unary_req = LlmRequest(
        model=model,
        messages=(
            Message.system(_SYSTEM_PROMPT),
            Message.user(_PING_PROMPT),
        ),
        max_tokens=64,
    )
    unary_resp = await provider.dispatch(unary_req)
    unary_text = _concat_text(unary_resp.content)
    assert unary_resp.model_id.strip(), f"{target_name}: unary_text returned empty model_id"
    assert unary_text.strip(), f"{target_name}: unary_text returned empty text"
    assert unary_resp.usage.input_tokens > 0 and unary_resp.usage.output_tokens > 0, (
        f"{target_name}: unary_text expected positive token usage, got {unary_resp.usage!r}"
    )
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
        max_tokens=64,
    )
    agg = StreamAggregator()
    text_delta_count = 0
    stream = await provider.dispatch_stream(stream_req)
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
        max_tokens=256,
        tools=(_WEATHER_TOOL,),
        # Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool
        # choice, and the prompt asks for the tool.
        tool_choice=ToolChoiceAuto(),
    )
    turn1_resp = await provider.dispatch(turn1_req)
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
        max_tokens=128,
        tools=(_WEATHER_TOOL,),
        tool_choice=ToolChoiceNone(),
    )
    turn2_resp = await provider.dispatch(turn2_req)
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
        max_tokens=128,
        response_format=_STRUCTURED_FORMAT,
    )
    structured_resp = await provider.dispatch(structured_req)
    structured_text = _concat_text(structured_resp.content)
    try:
        parsed = json.loads(structured_text)
    except json.JSONDecodeError as exc:
        pytest.fail(
            f"{target_name}: structured_output response was not valid JSON "
            f"({exc}): {structured_text!r}"
        )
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

    # prompt_cache, for anthropic only: the one vendor whose wire the flag changes. The same
    # request twice; the second reads the prompt the first wrote to the cache.
    if prompt_cache:
        cache_req = LlmRequest(
            model=model,
            messages=(Message.system(_SYSTEM_PROMPT), Message.user(_cache_prompt())),
            max_tokens=16,
            prompt_caching=True,
        )
        first = await provider.dispatch(cache_req)
        second = await provider.dispatch(cache_req)
        cached = second.usage.cached_tokens
        assert 0 < cached <= second.usage.input_tokens, (
            f"{target_name}: prompt_cache expected 0 < cached_tokens <= input_tokens on call 2, "
            f"got cached={cached} input={second.usage.input_tokens}"
        )
        _report_ok(target_name, model, "prompt_cache", first.usage, second.usage)

    # list_models
    models = await provider.list_models()
    assert models, f"{target_name}: list_models returned no models"
    for info in models:
        assert info.id.strip(), f"{target_name}: list_models returned an empty id"
        assert info.capabilities, f"{target_name}: list_models {info.id!r} has no capabilities"
    print(f"[smoke] target={target_name} model={model} check=list_models ok models={len(models)}")


def _report_ok(target_name: str, model: str, check: str, *usages: TokenUsage) -> None:
    input_tokens = sum(u.input_tokens for u in usages)
    output_tokens = sum(u.output_tokens for u in usages)
    cached_tokens = sum(u.cached_tokens for u in usages)
    cached = f" cached_tokens={cached_tokens}" if check == "prompt_cache" else ""
    print(
        f"[smoke] target={target_name} model={model} check={check} ok "
        f"input_tokens={input_tokens} output_tokens={output_tokens}{cached}"
    )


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
                    async with create_provider(profile, credential, ClientOptions()) as provider:
                        await run_smoke_target(
                            provider,
                            spec.scenario_id,
                            spec.model,
                            spec.kind is ProviderKind.ANTHROPIC,
                        )

                verify_resp = await http.post(
                    f"{server.base_url}/__tck/session/{session_id}/verify"
                )
                verify_resp.raise_for_status()
                verify = verify_resp.json()
                assert verify.get("ok") is True and not verify.get("errors"), (
                    f"{spec.scenario_id}: tck/server wire verification failed: {verify}"
                )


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
            "[SMOKE_COMPAT_API_KEY]"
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
                async with RecordingProvider(
                    create_provider(target.profile, target.credential, ClientOptions())
                ) as recorder:
                    await run_smoke_target(
                        recorder, target.name, target.model, target.name == "anthropic"
                    )
                    _write_cassette(recorder, target.name)
        except (Exception, pytest.fail.Exception) as exc:
            msg = f"{target.name} ({target.model}): {exc}"
            print(f"[smoke] FAIL {msg}")
            failures.append(msg)

    if failures:
        pytest.fail("live vendor smoke failures:\n" + "\n".join(failures))

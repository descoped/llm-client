from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import pathlib
import pickle
import subprocess
import sys
import threading
from typing import Any, assert_never, cast

import httpx
import pytest

from descoped_llm_client import (
    MAX_MODEL_LIST_PAGES,
    MAX_SSE_LINE_BYTES,
    AggregatorError,
    AmbiguousProviderErrorDetail,
    ApiKeyCredential,
    AttemptEndEvent,
    CallEndEvent,
    CancellationToken,
    CapabilityUnsupportedErrorDetail,
    ChunkStream,
    ClientOptions,
    ContentBlock,
    ContextExceededErrorDetail,
    DialectViolationError,
    FieldNotHonouredErrorDetail,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMaxTokens,
    FinishReasonStopSequence,
    FinishReasonToolUse,
    GcpAdcCredential,
    LlmCassette,
    LlmObserver,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    Message,
    MessageDeltaChunk,
    ModelInfo,
    ModelRouteError,
    ModelSpec,
    NoConfiguredProviderErrorDetail,
    NotInCatalogErrorDetail,
    OauthBearerCredential,
    OpenAiChatProvider,
    ProfileError,
    ProviderAuthMode,
    ProviderCapability,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RateLimitedErrorDetail,
    ReasoningEffort,
    RecordingProvider,
    RedactedThinkingBlock,
    ReplayProvider,
    ResponseFormat,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    Role,
    SafetyCategory,
    SafetyCategoryBio,
    SafetyCategoryBlocklist,
    SafetyCategoryCyber,
    SafetyCategoryFrontierLlm,
    SafetyCategoryGeneralHarms,
    SafetyCategoryMalformedToolCall,
    SafetyCategoryOther,
    SafetyCategoryProhibitedContent,
    SafetyCategoryRecitation,
    SafetyCategorySafety,
    SafetyCategorySensitivePii,
    Sampling,
    SseEvent,
    SseParseError,
    SseParser,
    StatusErrorDetail,
    StreamAggregator,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ToolChoice,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseStopChunk,
    TransientErrorDetail,
    UnknownFieldErrorDetail,
    UpstreamTimeoutErrorDetail,
    UpstreamTimeoutPhase,
    anthropic,
    azure_openai,
    capture_safe_headers,
    coerce_via_tool_use,
    collect_stream,
    content_block_from_dict,
    content_block_to_dict,
    create_provider,
    credential_from_dict,
    exponential_backoff,
    extract_coerced_response,
    gemini,
    gemini_vertex,
    is_strict_conformant,
    jcs_canonicalize,
    openai,
    openai_compatible,
    openrouter,
    parse_retry_after,
    reconcile_catalog,
    refuse_ambiguous_routes,
    request_digest,
    resolve_model_route,
    response_format_from_dict,
    streaming_chunk_from_dict,
    tool_choice_from_dict,
    validate_dialect,
)
from descoped_llm_client.adapters._common import encode_path_segment
from descoped_llm_client.adapters.gemini import GeminiProvider
from descoped_llm_client.adapters.openai_chat import (
    _build_chat_body,
    _ChatDialect,
    _ChatStreamTranslator,
    _parse_chat_body,
)
from descoped_llm_client.adapters.openai_responses import _ResponsesStreamTranslator
from descoped_llm_client.egress import HttpEgress, cancel_or


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class TckServerGuard:
    def __init__(self, root: pathlib.Path) -> None:
        manifest = root / "tck" / "server" / "Cargo.toml"
        build = subprocess.run(
            ["cargo", "build", "--quiet", "--locked", "--manifest-path", str(manifest)],
            check=False,
        )
        assert build.returncode == 0, "tck/server build failed"

        bin_path = root / "tck" / "server" / "target" / "debug" / "llm-client-tck-server"
        wire_dir = root / "tck" / "wire"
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

    def __enter__(self) -> TckServerGuard:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _run_profile_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "profile-validation.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        exp = case["expected"]
        try:
            prof = ProviderProfile.from_dict(case["input"])
            if exp["ok"] and prof.to_dict() == exp["normalized"]:
                passed.append(cid)
            else:
                failed.append(cid)
        except ProfileError as err:
            if exp["ok"]:
                failed.append(cid)
                continue
            kind_ok = err.kind == exp["error_kind"]
            exp_field = exp.get("field")
            field_ok = True
            if exp_field is not None:
                match err.detail:
                    case UnknownFieldErrorDetail(field=f) | FieldNotHonouredErrorDetail(field=f):
                        field_ok = f == exp_field
                    case _:
                        field_ok = False
            if kind_ok and field_ok:
                passed.append(cid)
            else:
                failed.append(cid)


def _refuses_serialization(cred: object) -> bool:
    """JSON, pickle, copy and deepcopy of a credential all fail closed with TypeError."""
    for serialize in (json.dumps, pickle.dumps, copy.copy, copy.deepcopy):
        try:
            serialize(cred)
        except TypeError:
            continue
        return False
    return True


def _refusal_hides_secret(err: LlmProviderError, exp: dict[str, Any]) -> bool:
    """A refused credential's error must not echo the secret in its text."""
    secret = exp.get("must_not_contain")
    return secret is None or secret not in f"{err} {err!r} {err.args!r}"


def _run_credential_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "credential-redaction.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        exp = case["expected"]
        if "provider_kind" in case:
            kind = ProviderKind(case["provider_kind"])
            cred = None if case["credential"] is None else credential_from_dict(case["credential"])
            default_url = "https://example.com" if kind is ProviderKind.OPENAI_COMPATIBLE else None
            profile = ProviderProfile.create(
                ProviderProfileParams(
                    id="tck-cred-check",
                    kind=kind,
                    base_url=case.get("base_url", default_url),
                    api_version=case.get("api_version"),
                    deployment=case.get("deployment"),
                )
            )
            try:
                co = case.get("client_options", {})
                create_provider(
                    profile,
                    cred,
                    ClientOptions(
                        openrouter_referer=co.get("openrouter_referer"),
                        openrouter_title=co.get("openrouter_title"),
                    ),
                )
                (passed if exp["ok"] else failed).append(cid)
            except LlmProviderError as err:
                if (
                    not exp["ok"]
                    and err.kind == exp["error_kind"]
                    and _refusal_hides_secret(err, exp)
                ):
                    passed.append(cid)
                else:
                    failed.append(cid)
        elif exp["ok"]:
            try:
                cred = credential_from_dict(case["credential"])
            except LlmProviderError:
                failed.append(cid)
                continue
            s_val = str(cred)
            r_val = repr(cred)
            formatted = [f"{cred}", f"{cred:>40}", "%s" % cred, "%r" % cred, format(cred, "")]  # noqa: UP031
            secret = exp["must_not_contain"]
            expected_redacted = exp["redacted_string"]
            ok = (
                cred.auth_mode().value == exp["auth_mode"]
                and s_val == expected_redacted
                and r_val == expected_redacted
                and all(text == expected_redacted for text in formatted)
                and secret not in s_val
                and secret not in r_val
                and _refuses_serialization(cred)
            )
            if ok:
                passed.append(cid)
            else:
                failed.append(cid)
        else:
            try:
                credential_from_dict(case["credential"])
                failed.append(cid)
            except LlmProviderError as err:
                if err.kind == exp["error_kind"] and _refusal_hides_secret(err, exp):
                    passed.append(cid)
                else:
                    failed.append(cid)


def _run_reconcile_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "catalog-reconciliation.json")
    catalog = [ModelSpec.from_dict(item) for item in doc["catalog"]]
    for case in doc["cases"]:
        got = reconcile_catalog(
            ProviderKind(case["kind"]), catalog, [ModelInfo(id=i) for i in case["listed"]]
        )
        exp = case["expected"]
        if got.uncataloged == tuple(exp["uncataloged"]) and got.unlisted == tuple(exp["unlisted"]):
            passed.append(case["id"])
        else:
            failed.append(case["id"])


def _run_routing_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "model-routing.json")
    catalog = [ModelSpec.from_dict(item) for item in doc["catalog"]]
    for case in doc["cases"]:
        cid: str = case["id"]
        profiles = [ProviderProfile.from_dict(p) for p in case["profiles"]]
        exp = case["expected"]
        operation = case.get("operation", "resolve_model_route")
        try:
            if operation == "refuse_ambiguous_routes":
                refuse_ambiguous_routes(catalog, profiles)
                ok = exp["ok"] and "profile_id" not in exp
            elif operation == "resolve_model_route":
                route = resolve_model_route(case["model"], catalog, profiles)
                ok = (
                    exp["ok"]
                    and route.profile_id == exp["profile_id"]
                    and route.canonical_model == exp["canonical_model"]
                )
            else:
                raise AssertionError(f"unknown model-routing operation {operation!r} in {cid}")
            if ok:
                passed.append(cid)
            else:
                failed.append(cid)
        except ModelRouteError as err:
            if exp["ok"]:
                failed.append(cid)
                continue
            kind_ok = err.kind == exp["error_kind"]
            detail_ok = False
            match err.detail:
                case NotInCatalogErrorDetail(model=m):
                    detail_ok = m == exp["model"]
                case NoConfiguredProviderErrorDetail(model=m, providers=provs):
                    detail_ok = m == exp["model"] and list(provs) == exp["providers"]
                case AmbiguousProviderErrorDetail(model=m, profiles=profs):
                    detail_ok = m == exp["model"] and list(profs) == exp["profiles"]
                case _:
                    assert_never(err.detail)
            if kind_ok and detail_ok:
                passed.append(cid)
            else:
                failed.append(cid)


# Push size for a generated SSE case (spec §8.1).
_SSE_GENERATED_PUSH_BYTES = 65_536


def _generated_sse_input(generated: dict[str, Any]) -> bytes:
    """Build a generated SSE case: `lines` lines of `data: ` padded with `a` to `line_bytes` bytes,
    each followed by `\\n` except the last when `terminated` is false."""
    line = b"data: " + b"a" * (int(generated["line_bytes"]) - 6)
    lines = int(generated["lines"])
    data = b"\n".join([line] * lines)
    return data + b"\n" if generated["terminated"] else data


def _run_sse_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "sse-parser.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        exp = case["expected"]
        parser = SseParser()
        try:
            generated = case.get("generated")
            if generated is not None:
                data = _generated_sse_input(generated)
                pushes = [
                    data[i : i + _SSE_GENERATED_PUSH_BYTES]
                    for i in range(0, len(data), _SSE_GENERATED_PUSH_BYTES)
                ]
            else:
                pushes = [chunk.encode("utf-8") for chunk in case["chunks"]]
            events: list[SseEvent] = []
            for push in pushes:
                events.extend(parser.push_bytes(push))
            # A generated case that expects an error must fail in a push, so finish is not called.
            if exp["ok"] or generated is None:
                events.extend(parser.finish())
            if exp["ok"]:
                if "event_data_bytes" in exp:
                    matched = [len(ev.data.encode("utf-8")) for ev in events] == exp[
                        "event_data_bytes"
                    ]
                else:
                    expected_evs = [
                        SseEvent(event=e["event"], data=e["data"]) for e in exp["events"]
                    ]
                    matched = events == expected_evs
                if matched:
                    passed.append(cid)
                else:
                    failed.append(cid)
            else:
                failed.append(cid)
        except SseParseError as err:
            if not exp["ok"] and err.to_provider_error().kind == exp["error_kind"]:
                passed.append(cid)
            else:
                failed.append(cid)


def _run_aggregator_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "stream-aggregator.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        exp = case["expected"]
        chunks = [streaming_chunk_from_dict(c) for c in case["chunks"]]
        agg = StreamAggregator()
        try:
            for c in chunks:
                agg.push(c)
            resp = agg.finalize()
            if exp["ok"]:
                exp_resp = LlmResponse.from_dict(exp["response"])
                if resp == exp_resp:
                    passed.append(cid)
                else:
                    failed.append(cid)
            else:
                failed.append(cid)
        except AggregatorError as err:
            if not exp["ok"] and err.kind == exp["error_kind"]:
                passed.append(cid)
            else:
                failed.append(cid)


def _run_schema_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "schema-dialect.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        exp = case["expected"]
        op = case["operation"]
        ok = False
        if op == "validate_dialect":
            try:
                validate_dialect(case["schema"])
                ok = bool(exp["ok"])
            except DialectViolationError as exc:
                if not exp["ok"]:
                    exp_path = exp.get("path")
                    ok = True if exp_path is None else exc.violation.path == exp_path
        elif op == "is_strict_conformant":
            ok = is_strict_conformant(case["schema"]) is bool(exp["strict"])
        elif op == "coerce_roundtrip":
            tool_name = case["tool_name"]
            tool_def, choice = coerce_via_tool_use(tool_name, "coerce", case["schema"])
            resp = LlmResponse.from_dict(case["response"])
            extracted = extract_coerced_response(resp, tool_name)
            ok = (
                tool_def.name == tool_name
                and choice == ToolChoiceTool(name=tool_name)
                and extracted == exp["extracted"]
            )
        else:
            raise AssertionError(f"unknown schema operation {op!r}")

        if ok:
            passed.append(cid)
        else:
            failed.append(cid)


def _run_safe_header_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "safe-headers.json")
    for case in doc["cases"]:
        headers = httpx.Headers([tuple(pair) for pair in case["headers"]], encoding="utf-8")
        if capture_safe_headers(headers) == case["expected"]:
            passed.append(case["id"])
        else:
            failed.append(case["id"])


def _run_retry_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "retry-policy.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        op = case["operation"]
        if op == "backoff_schedule":
            base_s = case["base_ms"] / 1000.0
            ceiling_s = case["ceiling_ms"] / 1000.0
            max_retries = int(case["max_retries"])
            got = [
                round(exponential_backoff(i, base_s, ceiling_s) * 1000) for i in range(max_retries)
            ]
            ok = got == case["expected_delays_ms"]
        elif op == "parse_retry_after":
            res = parse_retry_after(
                case["header"],
                float(case["now_epoch_s"]),
                float(case["max_retry_after_s"]),
            )
            got_ms = None if res is None else round(res * 1000)
            ok = got_ms == case["expected_delay_ms"]
        else:
            raise AssertionError(f"unknown retry operation {op!r}")

        if ok:
            passed.append(cid)
        else:
            failed.append(cid)


def _run_cassette_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "cassette-digest.json")
    for case in doc["cases"]:
        if "cassette" in case:
            continue
        cid: str = case["id"]
        req = LlmRequest.from_dict(case["request"])
        canon = jcs_canonicalize(req.to_dict())
        sha = request_digest(req)
        if canon == case["expected_canonical_json"] and sha == case["expected_sha256_hex"]:
            passed.append(cid)
        else:
            failed.append(cid)


def _run_request_decoding_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "request-decoding.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        try:
            LlmRequest.from_dict(case["request"])
            decoded = True
        except LlmProviderError:
            decoded = False
        if decoded == case["expected"]["ok"]:
            passed.append(cid)
        else:
            failed.append(cid)


async def _run_cassette_replay_vectors(
    root: pathlib.Path, passed: list[str], failed: list[str]
) -> None:
    """Cassette replay cases (spec §6.4): load through the strict JSON form, then run each step."""
    doc = _load_json(root / "tck" / "vectors" / "cassette-digest.json")
    for case in doc["cases"]:
        if "cassette" not in case:
            continue
        cid: str = case["id"]
        try:
            await _run_cassette_replay_case(case)
        except (AssertionError, LlmProviderError) as exc:
            print(f"FAIL {cid}: {exc!r}")
            failed.append(cid)
        else:
            passed.append(cid)


async def _run_cassette_replay_case(case: dict[str, Any]) -> None:
    if case.get("expected_refused"):
        try:
            LlmCassette.from_dict(case["cassette"])
        except LlmProviderError as err:
            _verify_expected_error(err, case["expected_error"])
            return
        raise AssertionError("cassette loaded, expected a refusal")
    replayer = ReplayProvider.from_cassette(
        ProviderKind(case["provider_kind"]), LlmCassette.from_dict(case["cassette"])
    )
    for i, step in enumerate(case["steps"]):
        op = step["op"]
        if op == "close":
            await replayer.aclose()
            continue
        cancel = CancellationToken()
        if step.get("cancelled"):
            cancel.cancel()
        try:
            if op == "dispatch":
                got: dict[str, Any] | None = (
                    await replayer.dispatch(step["request"], cancel=cancel)
                ).to_dict()
            elif op == "dispatch_stream":
                await replayer.dispatch_stream(step["request"], cancel=cancel)
                got = None
            elif op == "list_models":
                await replayer.list_models(cancel=cancel)
                got = None
            else:
                raise AssertionError(f"step {i}: unknown op {op}")
        except LlmProviderError as err:
            assert "expected_error" in step, f"step {i}: failed with {err!r}, expected {step}"
            _verify_expected_error(err, step["expected_error"])
            continue
        assert "expected_response" in step, f"step {i}: succeeded, expected {step}"
        assert got == step["expected_response"], (
            f"step {i}: response\ngot: {got}\nexp: {step['expected_response']}"
        )


def _run_response_helper_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "response-helpers.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        resp = LlmResponse.from_dict(case["response"])
        exp = case["expected"]
        ok = True
        if "text" in exp and resp.text != exp["text"]:
            ok = False
        if "thinking" in exp and resp.thinking != exp["thinking"]:
            ok = False
        if "tool_uses" in exp:
            got_uses = [content_block_to_dict(b) for b in resp.tool_uses]
            if got_uses != exp["tool_uses"]:
                ok = False
        if "assistant_message" in exp:
            exp_msg = Message.from_dict(exp["assistant_message"])
            if resp.to_assistant_message() != exp_msg:
                ok = False
        if "parse_json" in exp:
            pj = exp["parse_json"]
            if pj["outcome"] == "ok":
                try:
                    if resp.parse_json() != pj["value"]:
                        ok = False
                except LlmProviderError:
                    ok = False
            elif pj["outcome"] == "error":
                try:
                    resp.parse_json()
                    ok = False
                except LlmProviderError as err:
                    if err.kind != pj["error_kind"]:
                        ok = False
            else:
                raise AssertionError(f"unknown parse_json outcome {pj['outcome']!r}")
        if ok:
            passed.append(cid)
        else:
            failed.append(cid)


def _run_message_helper_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "message-helpers.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        op: str = case["op"]
        exp = case["expected"]
        try:
            if op == "tool_result":
                msg = Message.tool_result(case["tool_use_id"], case["output"])
            elif op == "tool_error":
                msg = Message.tool_error(case["tool_use_id"], case["output"])
            elif op == "tool_results":
                raw_blocks = [content_block_from_dict(b) for b in case["blocks"]]
                blocks: list[ToolResultBlock] = []
                for b in raw_blocks:
                    assert isinstance(b, ToolResultBlock)
                    blocks.append(b)
                msg = Message.tool_results(blocks)
            else:
                raise AssertionError(f"unknown message-helpers op {op!r}")

            if exp["outcome"] == "ok" and msg == Message.from_dict(exp["message"]):
                passed.append(cid)
            else:
                failed.append(cid)
        except LlmProviderError as err:
            if exp["outcome"] == "error":
                exp_kind = exp.get("error", {}).get("kind")
                if exp_kind is None or err.kind == exp_kind:
                    passed.append(cid)
                else:
                    failed.append(cid)
            else:
                failed.append(cid)


def _verify_expected_error(call_err: LlmProviderError, exp_err: dict[str, Any]) -> None:
    assert call_err.kind == exp_err["kind"], (
        f"error kind mismatch: expected {exp_err['kind']!r}, got {call_err!r}"
    )
    match call_err.detail:
        case CapabilityUnsupportedErrorDetail(capability=cap):
            assert cap == ProviderCapability(exp_err["capability"])
        case ContextExceededErrorDetail(model=m):
            if "model" in exp_err:
                assert m == exp_err["model"]
        case TransientErrorDetail(status=st):
            if "status" in exp_err:
                assert st == exp_err["status"]
        case StatusErrorDetail(status=st):
            if "status" in exp_err:
                assert st == exp_err["status"]
        case UpstreamTimeoutErrorDetail(phase=ph):
            if "phase" in exp_err:
                assert ph.value == exp_err["phase"]
        case RateLimitedErrorDetail(retry_after_seconds=ras):
            if "retry_after_seconds" in exp_err:
                assert ras == exp_err["retry_after_seconds"]
        case _:
            pass


class _Recorder:
    """Records observer events as their JSON projection."""

    def __init__(self) -> None:
        self.attempts: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.ttft_seen: list[bool] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.attempts.append(event.to_json())

    def on_call_end(self, event: CallEndEvent) -> None:
        self.calls.append(event.to_json())
        self.ttft_seen.append(event.ttft_ms is not None)


class _FaultyObserver:
    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        raise RuntimeError("faulty observer")

    def on_call_end(self, event: CallEndEvent) -> None:
        raise RuntimeError("faulty observer")


async def _pause_after_first(stream: Any, pause_ms: int) -> Any:
    """Yield the stream's chunks, pausing pause_ms after the first; always closes the stream."""
    try:
        first = True
        async for chunk in stream:
            yield chunk
            if first:
                first = False
                await asyncio.sleep(pause_ms / 1000)
    finally:
        await stream.aclose()


def _is_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and _is_subset(v, actual[k]) for k, v in expected.items())
    return bool(expected == actual)


def _check_observer(recorder: _Recorder, expected: dict[str, Any], secret: str | None) -> None:
    obs = expected.get("observer")
    if obs is None:
        return
    exp_attempts = obs.get("attempts", [])
    assert len(recorder.attempts) == len(exp_attempts), (
        f"observer: expected {len(exp_attempts)} attempt events, got {recorder.attempts}"
    )
    for i, (exp, got) in enumerate(zip(exp_attempts, recorder.attempts, strict=True)):
        # safe_headers is compared exactly: a header outside the allowlist must be absent (§6.3).
        headers_differ = "safe_headers" in exp and exp["safe_headers"] != got.get("safe_headers")
        assert not headers_differ and _is_subset(exp, got), (
            f"observer: attempt[{i}] mismatch\ngot: {got}\nexp: {exp}"
        )
    assert len(recorder.calls) == 1, f"observer: expected one call event, got {recorder.calls}"
    call = {
        **recorder.calls[0],
        "has_ttft": recorder.ttft_seen[0],
        "has_usage": "usage" in recorder.calls[0],
    }
    for i, attempt in enumerate(recorder.attempts):
        assert attempt["call_id"] == call["call_id"], f"observer: attempt[{i}] call_id differs"
    exp_call = obs.get("call_end")
    if exp_call is not None:
        assert _is_subset(exp_call, call), (
            f"observer: call_end mismatch\ngot: {call}\nexp: {exp_call}"
        )
    if secret is not None:
        assert secret not in json.dumps([recorder.attempts, recorder.calls]), (
            "observer: an event carries the credential"
        )


async def _execute_wire_scenario(
    http: httpx.AsyncClient,
    server_url: str,
    sc: dict[str, Any],
) -> None:
    sid_resp = await http.post(f"{server_url}/__tck/session", json={"scenario_id": sc["id"]})
    begin = sid_resp.json()
    sid: str = begin["session_id"]
    base_url: str = begin["base_url"]

    prof_v = sc["profile"]
    if prof_v.get("base_url_suffix"):
        base_url += prof_v["base_url_suffix"]

    profile = ProviderProfile.create(
        ProviderProfileParams(
            id=prof_v["id"],
            kind=ProviderKind(prof_v["kind"]),
            base_url=base_url,
            api_version=prof_v.get("api_version"),
            deployment=prof_v.get("deployment"),
        )
    )
    raw_cred = sc.get("credential")
    credential = None if raw_cred is None else credential_from_dict(raw_cred)

    caps_override: frozenset[ProviderCapability] | None = None
    if prof_v.get("capabilities_override") is not None:
        caps_override = frozenset(ProviderCapability(c) for c in prof_v["capabilities_override"])

    co = sc.get("client_options") or {}
    cancel_after_ms: int | None = co.get("cancel_after_ms")
    opts = ClientOptions(
        connect_timeout=(
            co["connect_timeout_ms"] / 1000.0
            if "connect_timeout_ms" in co
            else ClientOptions().connect_timeout
        ),
        unary_deadline=(
            co["unary_deadline_ms"] / 1000.0
            if "unary_deadline_ms" in co
            else ClientOptions().unary_deadline
        ),
        awaiting_response=(
            co["awaiting_response_ms"] / 1000.0
            if "awaiting_response_ms" in co
            else ClientOptions().awaiting_response
        ),
        stream_idle=(
            co["stream_idle_ms"] / 1000.0 if "stream_idle_ms" in co else ClientOptions().stream_idle
        ),
        retry_backoff_base=(
            co["retry_backoff_base_ms"] / 1000.0
            if "retry_backoff_base_ms" in co
            else ClientOptions().retry_backoff_base
        ),
        max_rate_limit_retries=co.get(
            "max_rate_limit_retries", ClientOptions().max_rate_limit_retries
        ),
        capabilities_override=caps_override,
        openrouter_referer=co.get("openrouter_referer"),
        openrouter_title=co.get("openrouter_title"),
        openrouter_provider_preferences=co.get("openrouter_provider_preferences"),
    )

    recorder = _Recorder()
    observer: LlmObserver | None = None
    if sc.get("faulty_observer") is True:
        observer = _FaultyObserver()
    elif "observer" in sc["expected"]:
        observer = recorder
    if observer is not None:
        opts = dataclasses.replace(opts, observer=observer)
    secret: str | None = (raw_cred or {}).get("key")

    provider = create_provider(profile, credential, opts)

    cancel = CancellationToken()
    cancel_task: asyncio.Task[None] | None = None
    if cancel_after_ms is not None:
        if cancel_after_ms == 0:
            cancel.cancel()
        else:

            async def _delayed_cancel(ms: int = cancel_after_ms) -> None:
                await asyncio.sleep(ms / 1000.0)
                cancel.cancel()

            cancel_task = asyncio.create_task(_delayed_cancel())

    mode: str = sc["mode"]
    exp = sc["expected"]

    if mode == "list_models":
        list_res: list[ModelInfo] | None = None
        list_err: LlmProviderError | None = None
        try:
            async with provider:
                try:
                    list_res = await provider.list_models(cancel=cancel)
                except LlmProviderError as err:
                    list_err = err
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()

        if exp["outcome"] == "ok":
            assert list_err is None, f"expected ok, got error: {list_err!r}"
            assert list_res is not None
            exp_models = exp["models"]
            assert len(list_res) == len(exp_models), (
                f"model count mismatch: got {len(list_res)}, exp {len(exp_models)}"
            )
            for i, (actual, expected) in enumerate(zip(list_res, exp_models, strict=True)):
                assert actual.id == expected["id"], (
                    f"models[{i}].id mismatch: got {actual.id!r}, exp {expected['id']!r}"
                )
                assert actual.display_name == expected.get("display_name"), (
                    f"models[{i}].display_name mismatch: got {actual.display_name!r}, "
                    f"exp {expected.get('display_name')!r}"
                )
                assert actual.context_window == expected.get("context_window"), (
                    f"models[{i}].context_window mismatch: got {actual.context_window!r}, "
                    f"exp {expected.get('context_window')!r}"
                )
                assert actual.max_output == expected.get("max_output"), (
                    f"models[{i}].max_output mismatch: got {actual.max_output!r}, "
                    f"exp {expected.get('max_output')!r}"
                )
                if "capabilities" in expected:
                    exp_caps = frozenset(ProviderCapability(c) for c in expected["capabilities"])
                else:
                    exp_caps = provider.capabilities_for(actual.id)
                assert actual.capabilities == exp_caps, (
                    f"models[{i}].capabilities mismatch: got {actual.capabilities!r}, "
                    f"exp {exp_caps!r}"
                )
        elif exp["outcome"] == "error":
            assert list_err is not None, f"expected error, got ok model list: {list_res!r}"
            _verify_expected_error(list_err, exp["error"])
        else:
            raise AssertionError(f"unknown expected outcome {exp['outcome']!r}")
        _check_observer(recorder, exp, secret)

        verify_resp = await http.post(f"{server_url}/__tck/session/{sid}/verify")
        verify = verify_resp.json()
        assert verify.get("ok") is True, f"tck/server wire verification failed: {verify}"
        return

    request = LlmRequest.from_dict(sc["request"])

    chunk_count = 0
    call_resp: LlmResponse | None = None
    call_err: LlmProviderError | None = None
    abandoned = False
    # drop_after_ms: the call's task is cancelled, Python's native task cancellation; the runner
    # records the abandoned call as cancelled.
    drop_after_ms: int | None = sc.get("drop_after_ms")
    drop_after = drop_after_ms / 1000.0 if drop_after_ms is not None else None

    try:
        async with provider:
            if mode == "unary":
                try:
                    async with asyncio.timeout(drop_after):
                        call_resp = await provider.dispatch(request, cancel=cancel)
                except TimeoutError:
                    call_err = LlmProviderError.cancelled()
                except LlmProviderError as err:
                    call_err = err
            elif mode == "stream":
                try:
                    try:
                        async with asyncio.timeout(drop_after):
                            stream = await provider.dispatch_stream(request, cancel=cancel)
                    except TimeoutError:
                        raise LlmProviderError.cancelled() from None
                    abandon_after: int | None = sc.get("abandon_after_chunks")
                    if abandon_after is not None:
                        for _ in range(abandon_after):
                            await anext(stream)
                        await cast("Any", stream).aclose()
                        abandoned = True
                        raise LlmProviderError.cancelled()

                    def _count_chunk(_chunk: StreamingChunk) -> None:
                        nonlocal chunk_count
                        chunk_count += 1

                    pause_ms: int | None = sc.get("pause_after_first_chunk_ms")
                    if pause_ms is not None:
                        # The consumer stops pulling for pause_ms after the first chunk.
                        stream = _pause_after_first(stream, pause_ms)
                    call_resp = await collect_stream(stream, _count_chunk)
                except LlmProviderError as err:
                    call_err = err
            else:
                raise AssertionError(f"unknown mode {mode!r}")
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()

    if "max_chunks" in exp:
        assert chunk_count <= exp["max_chunks"], (
            f"expected at most {exp['max_chunks']} chunks, got {chunk_count}"
        )
    if abandoned:
        pass
    elif exp["outcome"] == "ok":
        assert call_err is None, f"expected ok, got error: {call_err!r}"
        assert call_resp is not None
        exp_resp = LlmResponse.from_dict(exp["response"])
        assert call_resp == exp_resp, f"\ngot: {call_resp.to_dict()}\nexp: {exp_resp.to_dict()}"
        if "min_chunks" in exp:
            assert chunk_count >= exp["min_chunks"], (
                f"expected at least {exp['min_chunks']} chunks, got {chunk_count}"
            )
    elif exp["outcome"] == "error":
        assert call_err is not None, f"expected error, got ok response: {call_resp!r}"
        _verify_expected_error(call_err, exp["error"])
    else:
        raise AssertionError(f"unknown expected outcome {exp['outcome']!r}")

    _check_observer(recorder, exp, secret)

    verify_resp = await http.post(f"{server_url}/__tck/session/{sid}/verify")
    verify = verify_resp.json()
    assert verify.get("ok") is True, f"tck/server wire verification failed: {verify}"


async def _run_wire_suites(
    root: pathlib.Path,
    server_url: str,
    passed: list[str],
    failed: list[str],
) -> None:
    wire_files = sorted((root / "tck" / "wire").glob("*.json"))
    async with httpx.AsyncClient() as http:
        for wf in wire_files:
            doc = _load_json(wf)
            for sc in doc["scenarios"]:
                sid: str = sc["id"]
                try:
                    await _execute_wire_scenario(http, server_url, sc)
                    passed.append(sid)
                except Exception as exc:
                    print(f"FAIL {sid}: {exc}", file=sys.stderr)
                    failed.append(sid)


async def test_tck_conformance_100_percent() -> None:
    root = _repo_root()
    passed: list[str] = []
    failed: list[str] = []

    with TckServerGuard(root) as server:
        _run_profile_vectors(root, passed, failed)
        _run_credential_vectors(root, passed, failed)
        _run_routing_vectors(root, passed, failed)
        _run_reconcile_vectors(root, passed, failed)
        _run_sse_vectors(root, passed, failed)
        _run_aggregator_vectors(root, passed, failed)
        _run_schema_vectors(root, passed, failed)
        _run_retry_vectors(root, passed, failed)
        _run_safe_header_vectors(root, passed, failed)
        _run_cassette_vectors(root, passed, failed)
        _run_request_decoding_vectors(root, passed, failed)
        await _run_cassette_replay_vectors(root, passed, failed)
        _run_response_helper_vectors(root, passed, failed)
        _run_message_helper_vectors(root, passed, failed)
        await _run_wire_suites(root, server.base_url, passed, failed)

    report = {
        "spec_version": "0.1",
        "language": "python",
        "passed": passed,
        "failed": failed,
        "skipped": [],
    }
    report_path = root / "tck-report-python.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest = _load_json(root / "tck" / "manifest.json")
    expected_cases = sum(len(s["cases"]) for s in manifest["suites"])
    assert not failed, f"TCK failed {len(failed)} case(s): {failed}"
    assert len(passed) == expected_cases, (
        f"expected {expected_cases} passed TCK cases per manifest.json, got {len(passed)}"
    )

    parity = subprocess.run(
        [
            sys.executable,
            str(root / "tck" / "verify_parity.py"),
            "--manifest",
            str(root / "tck" / "manifest.json"),
            "--repo-root",
            str(root),
            "--reports",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert parity.returncode == 0, f"parity gate failed:\n{parity.stdout}\n{parity.stderr}"


async def test_cassette_recording_and_replay_roundtrip() -> None:
    root = _repo_root()
    with TckServerGuard(root) as server:
        async with httpx.AsyncClient() as http:
            begin = (
                await http.post(
                    f"{server.base_url}/__tck/session",
                    json={"scenario_id": "wire/openai-chat/loopback-authless-unary"},
                )
            ).json()
            base_url: str = begin["base_url"]

        profile = ProviderProfile.create(
            ProviderProfileParams(
                id="ollama-local",
                kind=ProviderKind.OPENAI_COMPATIBLE,
                base_url=base_url,
            )
        )
        inner = create_provider(profile, None, ClientOptions())
        recorder = RecordingProvider(inner)

        req_dict = {
            "model": "qwen3-coder",
            "messages": [{"role": "user", "content": [{"kind": "text", "text": "Hello local"}]}],
            "max_tokens": 64,
            "tools": [],
            "response_format": {"kind": "auto"},
            "sampling": {"temperature": 0.2},
        }
        async with recorder:
            live_resp = await recorder.dispatch(req_dict)

        cassette = recorder.into_cassette("local-echo")
        # Round-trip cassette through JSON dict representation.
        reloaded = LlmCassette.from_dict(cassette.to_dict())
        assert reloaded == cassette

        replayer = ReplayProvider.from_cassette(ProviderKind.OPENAI_COMPATIBLE, reloaded)
        replay_resp = await replayer.dispatch(req_dict)
        assert replay_resp == live_resp
        # Replay itself (FIFO, the miss, the refusals) is pinned by the cassette replay vectors.


def test_closed_vocabulary_exhaustive_canaries() -> None:
    for k in ProviderKind:
        match k:
            case (
                ProviderKind.OPENAI
                | ProviderKind.OPENAI_COMPATIBLE
                | ProviderKind.GEMINI
                | ProviderKind.ANTHROPIC
                | ProviderKind.OPENROUTER
            ):
                pass
            case _:
                assert_never(k)

    for p in UpstreamTimeoutPhase:
        match p:
            case (
                UpstreamTimeoutPhase.REQUEST_DEADLINE
                | UpstreamTimeoutPhase.AWAITING_RESPONSE
                | UpstreamTimeoutPhase.STREAM_IDLE
            ):
                pass
            case _:
                assert_never(p)

    for a in ProviderAuthMode:
        match a:
            case (
                ProviderAuthMode.UNSPECIFIED
                | ProviderAuthMode.API_KEY
                | ProviderAuthMode.OAUTH_BEARER
                | ProviderAuthMode.GCP_ADC
            ):
                pass
            case _:
                assert_never(a)

    for e in ReasoningEffort:
        match e:
            case (
                ReasoningEffort.NONE
                | ReasoningEffort.MINIMAL
                | ReasoningEffort.LOW
                | ReasoningEffort.MEDIUM
                | ReasoningEffort.HIGH
            ):
                pass
            case _:
                assert_never(e)

    safety_cases: list[SafetyCategory] = [
        SafetyCategorySafety(),
        SafetyCategoryRecitation(),
        SafetyCategoryBlocklist(),
        SafetyCategoryProhibitedContent(),
        SafetyCategorySensitivePii(),
        SafetyCategoryMalformedToolCall(),
        SafetyCategoryCyber(),
        SafetyCategoryBio(),
        SafetyCategoryFrontierLlm(),
        SafetyCategoryGeneralHarms(),
        SafetyCategoryOther(reason="x"),
    ]
    for s in safety_cases:
        match s:
            case (
                SafetyCategorySafety()
                | SafetyCategoryRecitation()
                | SafetyCategoryBlocklist()
                | SafetyCategoryProhibitedContent()
                | SafetyCategorySensitivePii()
                | SafetyCategoryMalformedToolCall()
                | SafetyCategoryCyber()
                | SafetyCategoryBio()
                | SafetyCategoryFrontierLlm()
                | SafetyCategoryGeneralHarms()
                | SafetyCategoryOther()
            ):
                pass
            case _:
                assert_never(s)

    rf_cases: list[ResponseFormat] = [
        ResponseFormatAuto(),
        ResponseFormatJsonSchema(name="n", schema={}),
    ]
    for rf in rf_cases:
        match rf:
            case ResponseFormatAuto() | ResponseFormatJsonSchema():
                pass
            case _:
                assert_never(rf)

    cb_cases: list[ContentBlock] = [
        TextBlock(text="a"),
        ToolUseBlock(id="1", name="n", input={}),
        ToolResultBlock(tool_use_id="1", output="ok", is_error=False),
        ThinkingBlock(text="t"),
        RedactedThinkingBlock(data="d"),
    ]
    for cb in cb_cases:
        match cb:
            case (
                TextBlock()
                | ToolUseBlock()
                | ToolResultBlock()
                | ThinkingBlock()
                | RedactedThinkingBlock()
            ):
                pass
            case _:
                assert_never(cb)

    tc_cases: list[ToolChoice] = [
        ToolChoiceAuto(),
        ToolChoiceNone(),
        ToolChoiceRequired(),
        ToolChoiceTool(name="fn"),
    ]
    for tc in tc_cases:
        match tc:
            case ToolChoiceAuto() | ToolChoiceNone() | ToolChoiceRequired() | ToolChoiceTool():
                pass
            case _:
                assert_never(tc)

    fr_cases: list[FinishReason] = [
        FinishReasonEndTurn(),
        FinishReasonMaxTokens(),
        FinishReasonStopSequence(),
        FinishReasonToolUse(),
        FinishReasonFiltered(reason=SafetyCategorySafety()),
    ]
    for fr in fr_cases:
        match fr:
            case (
                FinishReasonEndTurn()
                | FinishReasonMaxTokens()
                | FinishReasonStopSequence()
                | FinishReasonToolUse()
                | FinishReasonFiltered()
            ):
                pass
            case _:
                assert_never(fr)


def test_review_regressions_fail_closed() -> None:
    # 1. Unknown fields on core request/sampling/message/block/tool/model structs fail closed.
    with pytest.raises(LlmProviderError) as exc_req:
        LlmRequest.from_dict(
            {
                "model": "gpt-6.2-sol",
                "messages": [{"role": "user", "content": [{"kind": "text", "text": "hi"}]}],
                "max_tokens": 64,
                "sampling": {"temprature": 0.2},
            }
        )
    assert exc_req.value.kind == "configuration"
    assert "unknown field" in str(exc_req.value)

    for bad_fn in [
        lambda: Sampling.from_dict({"extra": 1}),
        lambda: Message.from_dict({"role": "user", "content": [], "extra": 1}),
        lambda: content_block_from_dict({"kind": "text", "text": "a", "extra": 1}),
        lambda: ToolDefinition.from_dict(
            {"name": "t", "description": "d", "input_schema": {}, "extra": 1}
        ),
        lambda: tool_choice_from_dict({"kind": "auto", "extra": 1}),
        lambda: response_format_from_dict({"kind": "auto", "extra": 1}),
        lambda: ModelSpec.from_dict(
            {
                "provider": "openai",
                "id": "m",
                "context_window": 100,
                "max_output": 10,
                "capabilities": ["basic_completion"],
                "extra": 1,
            }
        ),
    ]:
        with pytest.raises(LlmProviderError) as err_info:
            bad_fn()
        assert err_info.value.kind == "configuration"
        assert "unknown field" in str(err_info.value)

    # 2. Hostile Vertex project/location values must be rejected in GcpAdcCredential.
    with pytest.raises(LlmProviderError):
        GcpAdcCredential("my-proj", "attacker.example/x", "tok")
    with pytest.raises(LlmProviderError):
        GcpAdcCredential("../evil", "us-central1", "tok")
    ok_gcp = GcpAdcCredential("my-proj-1", "us-central1", "tok")
    assert str(ok_gcp) == "<redacted:gcp_adc>"
    assert repr(ok_gcp) == "<redacted:gcp_adc>"
    with pytest.raises(TypeError):
        ok_gcp.to_dict()

    # Credential close() wipes bytearray and context manager closes cleanly.
    with ApiKeyCredential("sk-secret-wipe-test") as cred:
        assert str(cred) == "<redacted:api_key>"
        assert cred._expose_key() == "sk-secret-wipe-test"
    with pytest.raises(LlmProviderError):
        cred._expose_key()

    with OauthBearerCredential("oauth-secret-wipe") as oauth:
        assert repr(oauth) == "<redacted:oauth_bearer>"
        assert oauth._expose_token() == "oauth-secret-wipe"
    with pytest.raises(LlmProviderError):
        oauth._expose_token()

    # 3. Exact 1 MiB SSE line ending with CRLF succeeds; 1 MiB + 1 byte fails.
    parser = SseParser()
    exact_line = b"data: " + (b"a" * (MAX_SSE_LINE_BYTES - 6)) + b"\r\n\r\n"
    events = parser.push_bytes(exact_line)
    assert len(events) == 1
    assert len(events[0].data) == MAX_SSE_LINE_BYTES - 6

    parser2 = SseParser()
    over_line = b"data: " + (b"a" * (MAX_SSE_LINE_BYTES + 1 - 6)) + b"\r\n"
    with pytest.raises(SseParseError) as sse_err:
        parser2.push_bytes(over_line)
    assert sse_err.value.to_provider_error().kind == "parse"

    # 4. Conflicting canonical_model aliases on the same profile fail closed as ambiguous_provider.
    profile = ProviderProfile.create(ProviderProfileParams(id="dup", kind=ProviderKind.OPENAI))
    catalog = [
        ModelSpec.from_dict(
            {
                "id": "m-one",
                "aliases": ["shared"],
                "provider": "openai",
                "display_name": "One",
                "context_window": 128000,
                "max_output": 4096,
                "capabilities": ["basic_completion"],
            }
        ),
        ModelSpec.from_dict(
            {
                "id": "m-two",
                "aliases": ["shared"],
                "provider": "openai",
                "display_name": "Two",
                "context_window": 128000,
                "max_output": 4096,
                "capabilities": ["basic_completion"],
            }
        ),
    ]
    with pytest.raises(ModelRouteError) as route_err:
        resolve_model_route("shared", catalog, [profile])
    assert route_err.value.kind == "ambiguous_provider"

    # refuse_ambiguous_routes allows unserved models and fails on ambiguous models.
    refuse_ambiguous_routes(catalog, [])
    profile2 = ProviderProfile.create(ProviderProfileParams(id="dup-2", kind=ProviderKind.OPENAI))
    with pytest.raises(ModelRouteError) as refuse_err:
        refuse_ambiguous_routes(catalog, [profile, profile2])
    assert refuse_err.value.kind == "ambiguous_provider"

    # 5. Safe diagnostic header capture strips secrets and redacts non-ASCII.
    safe = capture_safe_headers(
        {
            "Authorization": "Bearer secret",
            "x-api-key": "sk-secret",
            "x-goog-api-key": "AIza-secret",
            "api-key": "az-secret",
            "Cookie": "sid=secret",
            "Retry-After": "12",
            "X-Request-Id": "req-123",
            "X-RateLimit-Remaining": "5",
            "Anthropic-RateLimit-Tokens-Reset": "2026-01-01T00:00:00Z",
            "Request-Id": "café",
        }
    )
    assert safe == {
        "retry-after": "12",
        "x-request-id": "req-123",
        "x-ratelimit-remaining": "5",
        "anthropic-ratelimit-tokens-reset": "2026-01-01T00:00:00Z",
        "request-id": "<non-ascii>",
    }

    # 6. Chat Completions replay omits thinking blocks and refuses invalid block placement.
    req_thinking = LlmRequest(
        model="qwen3-coder",
        messages=(
            Message.user("hi"),
            Message(
                role=Role.ASSISTANT,
                content=(ThinkingBlock(text="private"), TextBlock(text="visible")),
            ),
            Message.user("next"),
        ),
        max_tokens=32,
    )
    chat_body = _build_chat_body(
        req_thinking, stream=False, dialect=_ChatDialect.GENERIC_COMPAT, options=ClientOptions()
    )
    assert chat_body["messages"][1] == {"role": "assistant", "content": "visible"}

    req_bad_asst = LlmRequest(
        model="qwen3-coder",
        messages=(
            Message(
                role=Role.ASSISTANT,
                content=(ToolResultBlock(tool_use_id="1", output="x", is_error=False),),
            ),
        ),
        max_tokens=32,
    )
    with pytest.raises(LlmProviderError) as bad_asst_err:
        _build_chat_body(
            req_bad_asst, stream=False, dialect=_ChatDialect.GENERIC_COMPAT, options=ClientOptions()
        )
    assert bad_asst_err.value.kind == "internal"

    # 7. Gemini Vertex endpoint URL encoding (regional + global) and dot-segment escaping.
    gem_profile = ProviderProfile.create(
        ProviderProfileParams(id="vertex-main", kind=ProviderKind.GEMINI)
    )
    gem = GeminiProvider(gem_profile, GcpAdcCredential("proj-1", "europe-west4", "ya29.tok"))
    assert (
        gem._endpoint_url("gemini-3.8/flash", stream=False)
        == "https://europe-west4-aiplatform.googleapis.com/v1/projects/proj-1"
        "/locations/europe-west4/publishers/google/models/gemini-3.8%2Fflash:generateContent"
    )
    gem_global = GeminiProvider(gem_profile, GcpAdcCredential("proj-1", "global", "ya29.tok"))
    assert (
        gem_global._endpoint_url("gemini-3.8-flash", stream=False)
        == "https://aiplatform.googleapis.com/v1/projects/proj-1"
        "/locations/global/publishers/google/models/gemini-3.8-flash:generateContent"
    )
    assert encode_path_segment(".") == "%2E"
    assert encode_path_segment("..") == "%2E%2E"
    assert encode_path_segment("gpt-6.2/sol") == "gpt-6.2%2Fsol"

    # 8. A huge Retry-After (beyond u64, even thousands of digits) is capped instead of crashing.
    assert parse_retry_after("9" * 5000, 1_700_000_000.0, 60.0) == 60.0
    assert parse_retry_after("18446744073709551616", 1_700_000_000.0, 60.0) == 60.0
    assert parse_retry_after("18446744073709551615", 1_700_000_000.0, 60.0) == 60.0

    # 9. Non-ASCII secret refusal across all credential variants & read-only GCP attrs.
    for bad_cred_fn in [
        lambda: ApiKeyCredential("sk-secret-café"),
        lambda: OauthBearerCredential("tok-λ-secret"),
        lambda: GcpAdcCredential("proj-1", "us-central1", "ya29.café"),
    ]:
        with pytest.raises(LlmProviderError) as non_ascii_err:
            bad_cred_fn()
        assert non_ascii_err.value.kind == "configuration"
        assert "café" not in str(non_ascii_err.value)
        assert "λ" not in str(non_ascii_err.value)

    assert ok_gcp.project == "my-proj-1"
    assert ok_gcp.location == "us-central1"
    gcp_any: Any = ok_gcp
    with pytest.raises(AttributeError):
        gcp_any.project = "other-proj"
    with pytest.raises(AttributeError):
        gcp_any.location = "other-loc"

    # 10. List-literal ergonomics on LlmRequest, Message, and ProviderProfileParams.
    list_msg = Message(role=Role.USER, content=[TextBlock(text="hello")])
    assert isinstance(list_msg.content, tuple)
    assert list_msg == Message.user("hello")
    assert hash(list_msg) == hash(Message.user("hello"))

    tool_def = ToolDefinition(
        name="lookup",
        description="Lookup",
        input_schema={"type": "object", "additionalProperties": False, "properties": {}},
    )
    list_req = LlmRequest(
        model="gpt-6.2-sol",
        messages=[Message.system("sys"), list_msg],
        max_tokens=64,
        tools=[tool_def],
    )
    assert isinstance(list_req.messages, tuple)
    assert isinstance(list_req.tools, tuple)
    assert list_req == LlmRequest(
        model="gpt-6.2-sol",
        messages=(Message.system("sys"), Message.user("hello")),
        max_tokens=64,
        tools=(tool_def,),
    )

    list_params = ProviderProfileParams(
        id="ergo-prof",
        kind=ProviderKind.OPENAI,
        serves=["gpt-6.2-sol", "gpt-6-luna"],
    )
    assert isinstance(list_params.serves, tuple)
    assert list_params.serves == ("gpt-6.2-sol", "gpt-6-luna")

    # 11. Direct OpenAiChatProvider construction without private _ChatDialect.
    compat_prof = ProviderProfile.create(
        ProviderProfileParams(
            id="local-compat",
            kind=ProviderKind.OPENAI_COMPATIBLE,
            base_url="http://127.0.0.1:11434",
        )
    )
    direct_chat = OpenAiChatProvider(compat_prof)
    assert direct_chat.kind() is ProviderKind.OPENAI_COMPATIBLE
    assert direct_chat.auth_mode() is ProviderAuthMode.UNSPECIFIED

    # 12. Chat Completions truncated tool calls on length (unary + streaming) & midstream error.
    trunc_unary = _parse_chat_body(
        {
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "Partial",
                        "tool_calls": [
                            {
                                "id": "call_cut",
                                "type": "function",
                                "function": {"name": "write_doc", "arguments": '{"body":"trun'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 16},
        },
        "gpt-6-luna",
        is_openrouter=False,
    )
    assert trunc_unary.content == (TextBlock(text="Partial"),)
    assert isinstance(trunc_unary.finish_reason, FinishReasonMaxTokens)

    chat_tr = _ChatStreamTranslator(is_openrouter=False, model="gpt-6-luna")
    agg_trunc = StreamAggregator()
    for ev in [
        SseEvent(
            event=None,
            data=json.dumps(
                {
                    "model": "gpt-6-luna",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "content": "Partial",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_cut",
                                        "function": {
                                            "name": "write_doc",
                                            "arguments": '{"body":"trun',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            ),
        ),
        SseEvent(
            event=None,
            data=json.dumps(
                {
                    "model": "gpt-6-luna",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 16},
                }
            ),
        ),
    ]:
        for ch in chat_tr.translate(ev):
            agg_trunc.push(ch)
    trunc_stream_resp = agg_trunc.finalize()
    assert trunc_stream_resp.content == (TextBlock(text="Partial"),)
    assert isinstance(trunc_stream_resp.finish_reason, FinishReasonMaxTokens)

    # Midstream error events in OpenAI Chat and OpenAI Responses translators.
    with pytest.raises(LlmProviderError) as chat_err:
        _ChatStreamTranslator(is_openrouter=False, model="gpt-6-luna").translate(
            SseEvent(
                event=None,
                data='{"error":{"type":"server_error","message":"upstream boom"}}',
            )
        )
    assert chat_err.value.kind == "transient"

    resp_tr = _ResponsesStreamTranslator(model="gpt-6.2-sol")
    with pytest.raises(LlmProviderError) as resp_err:
        resp_tr.translate(
            SseEvent(
                event=None,
                data='{"type":"error","code":"rate_limit_exceeded","message":"slow down"}',
            )
        )
    assert resp_err.value.kind == "rate_limited"


async def test_uniterated_chunk_stream_aclose_closes_response() -> None:
    closed = False

    class _TrackingStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[override]
            yield b'data: {"ok":true}\n\n'

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    resp = httpx.Response(status_code=200, stream=_TrackingStream())
    egress = HttpEgress(ClientOptions())
    try:
        stream: ChunkStream = egress.iter_sse_stream(resp, [], None, lambda _ev: [])
        assert not closed
        await stream.aclose()
        assert closed
        assert resp.is_closed
        # Idempotent second close and immediate StopAsyncIteration.
        await stream.aclose()
        chunks = [c async for c in stream]
        assert chunks == []
    finally:
        await egress.aclose()


async def test_cancel_or_on_discard_closes_same_tick_resource() -> None:
    discarded: list[str] = []
    token = CancellationToken()

    async def _fast_resource() -> str:
        token.cancel()
        return "leaked-response"

    async def _discard(val: str) -> None:
        discarded.append(val)

    with pytest.raises(LlmProviderError) as exc_info:
        await cancel_or(token, _fast_resource(), on_discard=_discard)
    assert exc_info.value.kind == "cancelled"
    assert discarded == ["leaked-response"]


async def test_cancellation_token_thread_safe_cancel() -> None:
    token = CancellationToken()

    def _cancel_from_thread() -> None:
        import time

        time.sleep(0.03)
        token.cancel()

    thread = threading.Thread(target=_cancel_from_thread)
    thread.start()
    try:
        with pytest.raises(LlmProviderError) as exc_info:
            await cancel_or(token, asyncio.sleep(5.0))
        assert exc_info.value.kind == "cancelled"
    finally:
        thread.join()


async def test_python_311_structured_concurrency_cancellation() -> None:
    root = _repo_root()
    with TckServerGuard(root) as server:

        async def _make_provider() -> tuple[Any, LlmRequest]:
            async with httpx.AsyncClient() as http:
                begin = (
                    await http.post(
                        f"{server.base_url}/__tck/session",
                        json={"scenario_id": "wire/openai-responses/err-cancel-in-flight"},
                    )
                ).json()
                base_url: str = begin["base_url"]
            profile = ProviderProfile.create(
                ProviderProfileParams(
                    id="openai-tck",
                    kind=ProviderKind.OPENAI,
                    base_url=base_url,
                )
            )
            provider = create_provider(
                profile,
                ApiKeyCredential("sk-tck-openai"),
                ClientOptions(unary_deadline=5.0),
            )
            req = LlmRequest(
                model="gpt-6.2-sol",
                messages=[Message.user("Cancel me")],
                max_tokens=32,
            )
            return provider, req

        # (a) Cooperative CancellationToken raises LlmProviderError.cancelled.
        provider_a, req_a = await _make_provider()
        token_a = CancellationToken()
        async with provider_a:

            async def _fire_token() -> None:
                await asyncio.sleep(0.06)
                token_a.cancel()

            trigger = asyncio.create_task(_fire_token())
            try:
                with pytest.raises(LlmProviderError) as exc_info:
                    await provider_a.dispatch(req_a, cancel=token_a)
                assert exc_info.value.kind == "cancelled"
            finally:
                await trigger

        # (b1) asyncio.timeout raises TimeoutError (both with and without CancellationToken).
        for use_token in (False, True):
            provider_b, req_b = await _make_provider()
            tok = CancellationToken() if use_token else None
            async with provider_b:
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0.06):
                        await provider_b.dispatch(req_b, cancel=tok)

        # (b2) asyncio.wait_for raises TimeoutError.
        provider_w, req_w = await _make_provider()
        async with provider_w:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(
                    provider_w.dispatch(req_w, cancel=CancellationToken()),
                    timeout=0.06,
                )

        # (c) asyncio.TaskGroup sibling failure cancels dispatch cleanly without
        # leaking LlmProviderError('request cancelled') into the ExceptionGroup.
        provider_tg, req_tg = await _make_provider()
        async with provider_tg:

            async def _boom() -> None:
                await asyncio.sleep(0.06)
                raise ValueError("sibling failure")

            with pytest.raises(ExceptionGroup) as eg_info:
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(provider_tg.dispatch(req_tg, cancel=CancellationToken()))
                    tg.create_task(_boom())

            sub_excs = eg_info.value.exceptions
            assert len(sub_excs) == 1
            assert isinstance(sub_excs[0], ValueError)
            assert str(sub_excs[0]) == "sibling failure"


async def test_direct_vendor_factories_validate_fail_closed_and_wipe_on_aclose() -> None:
    assert MAX_MODEL_LIST_PAGES == 20

    # All 7 direct factories construct valid providers and wipe owned secrets on aclose().
    cases = [
        (openai("sk-openai-ok"), ProviderKind.OPENAI, ProviderAuthMode.API_KEY),
        (gemini("gem-ok"), ProviderKind.GEMINI, ProviderAuthMode.API_KEY),
        (
            gemini_vertex("demo-proj", "europe-west4", "ya29.vertex-tok"),
            ProviderKind.GEMINI,
            ProviderAuthMode.GCP_ADC,
        ),
        (anthropic("sk-ant-ok"), ProviderKind.ANTHROPIC, ProviderAuthMode.API_KEY),
        (openrouter("sk-or-ok"), ProviderKind.OPENROUTER, ProviderAuthMode.API_KEY),
        (
            openai_compatible("http://127.0.0.1:11434"),
            ProviderKind.OPENAI_COMPATIBLE,
            ProviderAuthMode.UNSPECIFIED,
        ),
        (
            openai_compatible("https://gateway.example.com", api_key="sk-compat-ok"),
            ProviderKind.OPENAI_COMPATIBLE,
            ProviderAuthMode.API_KEY,
        ),
        (
            azure_openai(
                "https://example.openai.azure.com",
                "gpt-6-luna",
                "2024-10-21",
                "az-secret-ok",
            ),
            ProviderKind.OPENAI_COMPATIBLE,
            ProviderAuthMode.API_KEY,
        ),
    ]
    for provider, expected_kind, expected_auth in cases:
        async with provider:
            assert provider.kind() is expected_kind
            assert provider.auth_mode() is expected_auth
        # After async with exit, owned credential is wiped and subsequent calls fail closed.
        owned: Any = getattr(provider, "_credential", None)
        if owned is not None:
            assert owned.is_closed
        with pytest.raises(LlmProviderError) as closed_err:
            await provider.list_models()
        assert closed_err.value.kind == "configuration"

    # Fail-closed validation checks.
    bad_calls = [
        lambda: openai("sk-non-ascii-\u00e9"),
        lambda: openai("   "),
        lambda: gemini("gem-ok", base_url="http://remote.example.com"),
        lambda: gemini_vertex("demo-proj", "europe-west4", "   "),
        lambda: gemini_vertex("demo-proj", "europe-west4", ""),
        lambda: anthropic("sk-ant-\n-crlf"),
        lambda: openrouter("sk-or", base_url="http://remote.example.com"),
        lambda: openai_compatible("http://remote.example.com", api_key="sk-k"),
        lambda: openai_compatible("https://remote.example.com"),
        lambda: azure_openai("https://example.openai.azure.com", "..", "2024-10-21", "az-key"),
        lambda: azure_openai(
            "http://example.openai.azure.com", "gpt-6-luna", "2024-10-21", "az-key"
        ),
    ]
    for bad_fn in bad_calls:
        with pytest.raises(LlmProviderError) as err_info:
            bad_fn()
        assert err_info.value.kind == "configuration"


async def test_collect_stream_push_before_callback_and_guaranteed_aclose() -> None:
    class _TrackingChunkStream:
        def __init__(
            self,
            items: list[StreamingChunk | BaseException],
        ) -> None:
            self._items = list(items)
            self.closed = False

        def __aiter__(self) -> _TrackingChunkStream:
            return self

        async def __anext__(self) -> StreamingChunk:
            if not self._items:
                raise StopAsyncIteration
            nxt = self._items.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

        async def aclose(self) -> None:
            self.closed = True

    # 1. Happy path with callback and without callback.
    s_ok = _TrackingChunkStream(
        [
            TextDeltaChunk(text="Hello "),
            TextDeltaChunk(text="world"),
            MessageDeltaChunk(finish_reason=FinishReasonEndTurn()),
        ]
    )
    seen_ok: list[StreamingChunk] = []
    resp_ok = await collect_stream(s_ok, seen_ok.append)
    assert resp_ok.text == "Hello world"
    assert len(seen_ok) == 3
    assert s_ok.closed is True

    s_no_cb = _TrackingChunkStream(
        [
            TextDeltaChunk(text="No callback"),
            MessageDeltaChunk(finish_reason=FinishReasonEndTurn()),
        ]
    )
    resp_no_cb = await collect_stream(s_no_cb)
    assert resp_no_cb.text == "No callback"
    assert s_no_cb.closed is True

    # 2. Invalid chunk fails agg.push() BEFORE on_chunk runs, and stream is closed.
    s_bad_agg = _TrackingChunkStream(
        [
            TextDeltaChunk(text="ok"),
            ToolUseStopChunk(),  # invalid: no matching start
        ]
    )
    seen_bad: list[StreamingChunk] = []
    with pytest.raises(LlmProviderError) as agg_err:
        await collect_stream(s_bad_agg, seen_bad.append)
    assert agg_err.value.kind == "parse"
    assert seen_bad == [TextDeltaChunk(text="ok")]
    assert s_bad_agg.closed is True

    # 3. Exception raised inside on_chunk still closes stream.
    s_cb_err = _TrackingChunkStream(
        [
            TextDeltaChunk(text="boom"),
            MessageDeltaChunk(finish_reason=FinishReasonEndTurn()),
        ]
    )

    def _boom_cb(_chunk: StreamingChunk) -> None:
        raise RuntimeError("callback exploded")

    with pytest.raises(RuntimeError, match="callback exploded"):
        await collect_stream(s_cb_err, _boom_cb)
    assert s_cb_err.closed is True

    # 4. Exception raised by stream iteration still closes stream.
    s_stream_err = _TrackingChunkStream(
        [
            TextDeltaChunk(text="partial"),
            LlmProviderError.http("connection reset"),
        ]
    )
    with pytest.raises(LlmProviderError) as http_err:
        await collect_stream(s_stream_err)
    assert http_err.value.kind == "http"
    assert s_stream_err.closed is True

    # 5. If aclose() also raises after an earlier error, the original error wins.
    class _ExplodingCloseStream(_TrackingChunkStream):
        async def aclose(self) -> None:
            await super().aclose()
            raise RuntimeError("close exploded")

    s_both_err = _ExplodingCloseStream(
        [
            TextDeltaChunk(text="ok"),
            ToolUseStopChunk(),  # triggers LlmProviderError.parse
        ]
    )
    with pytest.raises(LlmProviderError) as orig_err:
        await collect_stream(s_both_err)
    assert orig_err.value.kind == "parse"
    assert s_both_err.closed is True

    # On happy path, an aclose() error still surfaces cleanly.
    s_close_only_err = _ExplodingCloseStream(
        [
            TextDeltaChunk(text="done"),
            MessageDeltaChunk(finish_reason=FinishReasonEndTurn()),
        ]
    )
    with pytest.raises(RuntimeError, match="close exploded"):
        await collect_stream(s_close_only_err)
    assert s_close_only_err.closed is True


def test_message_helpers_accept_tool_use_block_and_reject_bad_blocks() -> None:
    call = ToolUseBlock(id="call_42", name="get_weather", input={"city": "Oslo"})
    assert Message.tool_result(call, '{"temp_c":2}') == Message.tool_result(
        "call_42", '{"temp_c":2}'
    )
    assert Message.tool_error(call, "timeout") == Message.tool_error("call_42", "timeout")

    bad_blocks: Any = [TextBlock(text="not a tool result")]
    with pytest.raises(LlmProviderError) as bad_err:
        Message.tool_results(bad_blocks)
    assert bad_err.value.kind == "configuration"

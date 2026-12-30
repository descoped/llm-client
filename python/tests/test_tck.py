from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import json
import pathlib
import pickle
import re
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from typing import Any, assert_never, cast

import httpx
import pytest

from descoped_llm_client import (
    MAX_MODEL_LIST_PAGES,
    MAX_SSE_LINE_BYTES,
    Admission,
    AdmissionAdmitted,
    AdmissionQueued,
    AdmissionRefused,
    AggregatorError,
    AimdCore,
    AimdKey,
    AimdLimiter,
    AimdParams,
    AmbiguousProviderErrorDetail,
    ApiKeyCredential,
    AttemptEndEvent,
    AttemptOutcome,
    Base64Source,
    CallEndEvent,
    CallInfo,
    CancellationToken,
    CapabilityUnsupportedErrorDetail,
    Chat,
    ChatCapability,
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    ChunkStream,
    ClientIdentity,
    ClientOptions,
    CodeExecution,
    CoercionError,
    ConfigurationErrorDetail,
    ContentBlock,
    ContextExceededErrorDetail,
    DecisionCapabilities,
    DecisionRequest,
    DecisionResponse,
    DialectViolationError,
    DocumentBlock,
    EmbeddingRequest,
    EmbeddingResponse,
    FieldNotHonouredErrorDetail,
    FileSearch,
    FilteredErrorDetail,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMalformedOutput,
    FinishReasonMaxTokens,
    FinishReasonPaused,
    FinishReasonStopSequence,
    FinishReasonToolUse,
    GcpAdcCredential,
    ImageBlock,
    ImagePart,
    ImageRequest,
    ImageResponse,
    JsonPart,
    JsonState,
    Limiter,
    LlmCassette,
    LlmObserver,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    Mcp,
    McpServer,
    Message,
    MessageDeltaChunk,
    ModelInfo,
    ModelRouteError,
    ModelSpec,
    NoConfiguredProviderErrorDetail,
    NoRetry,
    NotInCatalogErrorDetail,
    OauthBearerCredential,
    OpenAiChatProvider,
    Operation,
    PartsState,
    Permit,
    ProfileError,
    Provider,
    ProviderAuthMode,
    ProviderCredential,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    ProviderTool,
    ProviderToolBlock,
    QuestionType,
    RateLimitedErrorDetail,
    RateLimitReason,
    RateLimitRetry,
    ReasoningEffort,
    ReasoningField,
    RecordingProvider,
    RedactedThinkingBlock,
    RefusedAnswer,
    ReplayProvider,
    ResilientRetry,
    ResponseFormat,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    RetryContext,
    RetryDecision,
    RetryDecisionRetry,
    RetryDecisionStop,
    RetrySource,
    Role,
    SafetyCategory,
    SafetyCategoryBio,
    SafetyCategoryBlocklist,
    SafetyCategoryCyber,
    SafetyCategoryFrontierLlm,
    SafetyCategoryGeneralHarms,
    SafetyCategoryOther,
    SafetyCategoryProhibitedContent,
    SafetyCategoryRecitation,
    SafetyCategorySafety,
    SafetyCategorySensitivePii,
    Sampling,
    ScoreAnswer,
    ScoreQuestion,
    SpeechAudioChunk,
    SpeechChunk,
    SpeechRequest,
    SpeechResponse,
    SseEvent,
    SseParseError,
    SseParser,
    StatePart,
    StatusErrorDetail,
    StreamAggregator,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    TextPart,
    TextState,
    ThinkingBlock,
    TokenUsage,
    ToolChoice,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolDefinition,
    ToolResultBlock,
    ToolSearch,
    ToolUseBlock,
    ToolUseStopChunk,
    TraceContext,
    TranscriptionRequest,
    TranscriptionResponse,
    TransientErrorDetail,
    UnknownFieldErrorDetail,
    UpstreamTimeoutErrorDetail,
    UpstreamTimeoutPhase,
    UrlSource,
    WebFetch,
    WebSearch,
    YesNoAnswer,
    YesNoQuestion,
    anthropic,
    azure_openai,
    body_delay_hint,
    capture_safe_headers,
    check_decision_request,
    coerce_via_tool_use,
    collect_stream,
    content_block_from_dict,
    content_block_to_dict,
    create_provider,
    extract_coerced_response,
    gemini,
    gemini_vertex,
    is_strict_conformant,
    jcs_canonicalize,
    openai,
    openai_compatible,
    openrouter,
    parse_decision,
    parse_delay_hint,
    rate_limit_reason,
    reconcile_catalog,
    refuse_ambiguous_routes,
    request_digest,
    resolve_model_route,
    response_format_from_dict,
    safety_category_from_dict,
    safety_category_to_dict,
    speech_chunk_from_dict,
    speech_chunk_to_dict,
    streaming_chunk_from_dict,
    streaming_chunk_to_dict,
    system_one,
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
from descoped_llm_client.egress import HttpEgress, PermitGuard, StreamHead, cancel_or


class _NoChunks:
    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        return []

    def usage(self) -> None:
        return None


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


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


def _refuse_unknown_fields(value: Mapping[str, Any], allowed: frozenset[str], kind: str) -> None:
    """Strict unknown-key refusal for the credential of one kind."""
    for k in value:
        if k not in allowed:
            raise LlmProviderError.configuration(f"unknown field '{k}' in {kind}")


def _credential(value: Any) -> ProviderCredential:
    """The credential a case describes; the library reads none from JSON."""
    if not isinstance(value, Mapping):
        raise LlmProviderError.configuration("credential must be a mapping/object")
    kind = value.get("kind")
    if not isinstance(kind, str):
        raise LlmProviderError.configuration("credential.kind must be a string")
    match kind:
        case "api_key":
            _refuse_unknown_fields(value, frozenset({"kind", "key"}), "api_key")
            key = value.get("key")
            if not isinstance(key, str):
                raise LlmProviderError.configuration("api_key.key must be a string")
            return ApiKeyCredential(key=key)
        case "oauth_bearer":
            _refuse_unknown_fields(value, frozenset({"kind", "token"}), "oauth_bearer")
            token = value.get("token")
            if not isinstance(token, str):
                raise LlmProviderError.configuration("oauth_bearer.token must be a string")
            return OauthBearerCredential(token=token)
        case "gcp_adc":
            _refuse_unknown_fields(
                value, frozenset({"kind", "project", "location", "access_token"}), "gcp_adc"
            )
            project = value.get("project")
            location = value.get("location")
            access_token = value.get("access_token")
            if not isinstance(project, str):
                raise LlmProviderError.configuration("gcp_adc.project must be a string")
            if not isinstance(location, str):
                raise LlmProviderError.configuration("gcp_adc.location must be a string")
            if access_token is not None and not isinstance(access_token, str):
                raise LlmProviderError.configuration(
                    "gcp_adc.access_token must be a string or null"
                )
            return GcpAdcCredential(project=project, location=location, access_token=access_token)
        case _:
            raise LlmProviderError.configuration(f"unknown credential kind '{kind}'")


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
            cred = None if case["credential"] is None else _credential(case["credential"])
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
                cred = _credential(case["credential"])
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
                _credential(case["credential"])
                failed.append(cid)
            except LlmProviderError as err:
                if err.kind == exp["error_kind"] and _refusal_hides_secret(err, exp):
                    passed.append(cid)
                else:
                    failed.append(cid)


def _run_client_tls_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    """Trust anchors and client identity (spec §6.6): what a provider is built from, and what is
    refused."""
    for case in _load_json(root / "tck" / "vectors" / "client-tls.json")["cases"]:
        cid: str = case["id"]
        try:
            _check_client_tls_case(case)
            passed.append(cid)
        except (AssertionError, LlmProviderError) as exc:
            print(f"FAIL {cid}: {exc!r}", file=sys.stderr)
            failed.append(cid)


def _check_client_tls_case(case: dict[str, Any]) -> None:
    exp = case["expected"]
    pem = case.get("client_identity")
    printed = ""
    refusal: LlmProviderError | None = None
    profile = ProviderProfile.create(
        ProviderProfileParams("gateway", ProviderKind.OPENAI_COMPATIBLE, case["base_url"])
    )
    try:
        identity = None
        if pem is not None:
            identity = ClientIdentity(pem["certificate_chain_pem"], pem["private_key_pem"])
            redacted = "<redacted:client_identity>"
            assert exp.get("redacted_string", redacted) == redacted
            texts = [str(identity), repr(identity), f"{identity}", f"{identity:>40}"]
            assert texts == [redacted] * 4
            assert _refuses_serialization(identity)
        options = ClientOptions(
            trust_anchors_pem=case.get("trust_anchors_pem"), client_identity=identity
        )
        printed = f"{identity} {identity!r} {options!r}"
        create_provider(profile, ApiKeyCredential("key"), options)
    except LlmProviderError as err:
        refusal = err
    if exp["ok"]:
        assert refusal is None, f"expected ok, got {refusal!r}"
        secret = exp.get("must_not_contain")
        assert secret is None or secret not in printed, "the secret shows"
        return
    assert refusal is not None, "expected an error"
    assert refusal.kind == exp["error_kind"]
    assert _refusal_hides_secret(refusal, exp), "the secret shows"
    assert "trust_anchors_pem" in str(refusal) or "ClientIdentity" in str(refusal), refusal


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
                if "push_bytes" in case:
                    data, size = b"".join(pushes), int(case["push_bytes"])
                    pushes = [data[i : i + size] for i in range(0, len(data), size)]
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
            try:
                outcome: dict[str, Any] = {"extracted": extract_coerced_response(resp, tool_name)}
            except CoercionError as err:
                outcome = {"error": dataclasses.asdict(err.detail)}
            ok = (
                tool_def.name == tool_name
                and choice == ToolChoiceTool(name=tool_name)
                and outcome == exp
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
        if op == "parse_delay_hint":
            headers = httpx.Headers(list(case["headers"].items()), encoding="utf-8")
            hint = parse_delay_hint(headers, float(case["now_epoch_s"]))
            got = None if hint is None else min(hint, case["cap_ms"])
            ok = got == case["expected_ms"]
        elif op == "body_delay_hint":
            got = body_delay_hint(
                ProviderKind(case["provider_kind"]),
                case["body"].encode("utf-8"),
                float(case.get("now_epoch_s", 0)),
            )
            ok = got == case["expected_ms"]
        elif op == "rate_limit_reason":
            reason = rate_limit_reason(
                ProviderKind(case["provider_kind"]), case["body"].encode("utf-8")
            )
            ok = reason is RateLimitReason(case["expected"])
        elif op == "decide":
            policy = _build_shipped_policy(case["policy"])
            decision = policy.decide(_retry_context_from(case["context"]))
            ok = _decision_projection(decision) == case["expected"]
        elif op == "decide_sequence":
            ok = _run_decide_sequence(cid, case)
        elif op == "construct_policy":
            try:
                _build_shipped_policy(case["policy"])
                got_construct = "ok"
            except LlmProviderError as err:
                got_construct = "configuration" if err.kind == "configuration" else "other"
            ok = got_construct == case["expected"]
        else:
            raise AssertionError(f"unknown retry operation {op!r}")

        if ok:
            passed.append(cid)
        else:
            print(f"FAIL {cid}", file=sys.stderr)
            failed.append(cid)


def _run_decide_sequence(cid: str, case: dict[str, Any]) -> bool:
    """Runs `decide` and `on_success` steps in order on one policy instance (spec §8.1); a step
    with `repeat: N` runs N times with the same expectation."""
    policy = _build_shipped_policy(case["policy"])
    ok = True
    for n, step in enumerate(case["steps"]):
        for _ in range(step.get("repeat", 1)):
            if "success" in step:
                policy.on_success(_call_info_from(step["success"]))
                continue
            decision = policy.decide(_retry_context_from(step["decide"]))
            if _decision_projection(decision) != step["expected"]:
                print(f"{cid}: step {n} decided otherwise", file=sys.stderr)
                ok = False
    return ok


def _seconds_from_ms(params: dict[str, Any], name: str) -> dict[str, float]:
    """A TCK `<name>_ms` duration as the keyword argument `<name>` in seconds, when present."""
    key = f"{name}_ms"
    return {name: params[key] / 1000.0} if key in params else {}


def _build_shipped_policy(params: dict[str, Any]) -> RateLimitRetry | ResilientRetry | NoRetry:
    """A shipped policy from its TCK form: `kind`, durations in `_ms`, `random` fixing `r`, and
    the retry budget's integers for `resilient`."""
    kwargs: dict[str, Any] = {}
    if "max_retries" in params:
        kwargs["max_retries"] = params["max_retries"]
    for name in ("backoff_base", "backoff_ceiling", "max_retry_after"):
        kwargs.update(_seconds_from_ms(params, name))
    if "random" in params:
        fixed = float(params["random"])
        kwargs["random"] = lambda: fixed
    kind = params["kind"]
    if kind == "rate_limit":
        return RateLimitRetry(**kwargs)
    if kind == "resilient":
        for name in ("budget_capacity", "budget_retry_cost", "budget_success_credit"):
            if name in params:
                kwargs[name] = params[name]
        return ResilientRetry(**kwargs, **_seconds_from_ms(params, "max_elapsed"))
    if kind == "none":
        return NoRetry()
    raise AssertionError(f"unknown policy kind {kind!r}")


def _error_from(v: dict[str, Any]) -> LlmProviderError:
    """An `LlmProviderError` from its TCK form `{kind, reason?, retry_after_seconds?, status?,
    phase?}`."""
    kind = v["kind"]
    if kind == "rate_limited":
        return LlmProviderError.rate_limited(
            RateLimitReason(v["reason"]), v.get("retry_after_seconds")
        )
    if kind == "transient":
        return LlmProviderError.transient(status=v.get("status"), detail="")
    if kind == "status":
        return LlmProviderError.status_error(status=v.get("status"), message="")
    if kind == "upstream_timeout":
        return LlmProviderError.upstream_timeout(UpstreamTimeoutPhase(v["phase"]))
    if kind == "http":
        return LlmProviderError.http("")
    if kind == "cancelled":
        return LlmProviderError.cancelled()
    raise AssertionError(f"unsupported TCK error kind {kind!r}")


def _error_projection(error: LlmProviderError) -> dict[str, Any]:
    """The TCK projection of an error: its kind and the fields a case may state."""
    out: dict[str, Any] = {"kind": error.kind}
    match error.detail:
        case RateLimitedErrorDetail(reason=reason, retry_after_seconds=seconds):
            out["reason"] = reason.value
            if seconds is not None:
                out["retry_after_seconds"] = seconds
        case TransientErrorDetail(status=status) | StatusErrorDetail(status=status):
            if status is not None:
                out["status"] = status
        case UpstreamTimeoutErrorDetail(phase=phase):
            out["phase"] = phase.value
        case _:
            pass
    return out


def _call_info_from(v: dict[str, Any]) -> CallInfo:
    return CallInfo(
        operation=Operation(v["operation"]),
        provider=v["provider"],
        provider_kind=ProviderKind(v["provider_kind"]),
        model=v.get("model"),
    )


def _call_info_projection(info: CallInfo) -> dict[str, Any]:
    out: dict[str, Any] = {
        "operation": info.operation.value,
        "provider": info.provider,
        "provider_kind": info.provider_kind.value,
    }
    if info.model is not None:
        out["model"] = info.model
    return out


def _retry_context_from(v: dict[str, Any]) -> RetryContext:
    info = _call_info_from(v)
    return RetryContext(
        operation=info.operation,
        provider=info.provider,
        provider_kind=info.provider_kind,
        model=info.model,
        attempt=v["attempt"],
        elapsed_ms=v["elapsed_ms"],
        error=_error_from(v["error"]),
        retry_after_ms=v.get("retry_after_ms"),
    )


def _decision_from(v: Any) -> RetryDecision:
    if v == "stop":
        return RetryDecisionStop()
    if v == "invalid":
        # A delay that is not a whole number of milliseconds (spec §8.2).
        return RetryDecisionRetry(delay_ms=cast("Any", 1.5), source=RetrySource.BACKOFF)
    retry = v["retry"]
    return RetryDecisionRetry(delay_ms=retry["delay_ms"], source=RetrySource(retry["source"]))


def _decision_projection(decision: RetryDecision) -> Any:
    match decision:
        case RetryDecisionStop():
            return "stop"
        case RetryDecisionRetry(delay_ms=delay_ms, source=source):
            return {"delay_ms": delay_ms, "source": source.value}
        case _:
            assert_never(decision)


def _aimd_params_from(v: dict[str, Any]) -> AimdParams:
    kwargs: dict[str, Any] = {}
    if "key" in v:
        kwargs["key"] = AimdKey(v["key"])
    for name in (
        "initial_limit",
        "min_limit",
        "max_limit",
        "decrease_factor",
        "hinted_decrease_factor",
    ):
        if name in v:
            kwargs[name] = v[name]
    for name in ("max_pause", "max_queue_wait"):
        kwargs.update(_seconds_from_ms(v, name))
    return AimdParams(**kwargs)


def _outcome_from(v: dict[str, Any]) -> AttemptOutcome:
    return AttemptOutcome(
        http_status=v.get("http_status"),
        error=_error_from(v["error"]) if "error" in v else None,
        retry_after_ms=v.get("retry_after_ms"),
        usage=TokenUsage() if v.get("usage") is True else None,
    )


def _run_limiter_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "limiter-aimd.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        op = case["operation"]
        try:
            if op == "construct_aimd":
                try:
                    AimdCore(_aimd_params_from(case["limiter"]))
                    got = "ok"
                except LlmProviderError as err:
                    got = "configuration" if err.kind == "configuration" else "other"
                assert got == case["expected"], f"construct: got {got}"
            elif op == "aimd_sequence":
                _run_aimd_sequence(case)
            else:
                raise AssertionError(f"unknown limiter operation {op!r}")
            passed.append(cid)
        except (AssertionError, LlmProviderError) as exc:
            print(f"FAIL {cid}: {exc}", file=sys.stderr)
            failed.append(cid)


def _run_aimd_sequence(case: dict[str, Any]) -> None:
    core = AimdCore(_aimd_params_from(case["limiter"]))
    ids: dict[str, int] = {}
    names: dict[int, str] = {}

    def id_of(name: str) -> int:
        if name not in ids:
            ids[name] = len(ids) + 1
            names[ids[name]] = name
        return ids[name]

    for i, step in enumerate(case["steps"]):
        now: int = step["at_ms"]
        got_step = None
        if "acquire" in step:
            admission = core.try_acquire(_call_info_from(step["call"]), id_of(step["acquire"]), now)
            got: Any
            match admission:
                case AdmissionAdmitted():
                    got = "admitted"
                case AdmissionQueued():
                    got = "queued"
                case AdmissionRefused(retry_after_seconds=seconds):
                    got = {"refused": {"retry_after_seconds": seconds}}
                case _:
                    assert_never(admission)
            assert got == step["expect"], f"step {i}: got {got}, exp {step['expect']}"
        if "release" in step:
            got_step = core.release(id_of(step["release"]), _outcome_from(step["outcome"]), now)
        if "withdraw" in step:
            got_step = core.withdraw(id_of(step["withdraw"]), now)
        if step.get("advance") is True:
            got_step = core.advance(now)
        if "expect_step" in step:
            assert got_step is not None, f"step {i}: no step to compare"
            projected = {
                "admitted": [names[a] for a in got_step.admitted],
                "refused": [
                    {"id": names[r.id], "retry_after_seconds": r.retry_after_seconds}
                    for r in got_step.refused
                ],
            }
            assert projected == step["expect_step"], (
                f"step {i}: got {projected}, exp {step['expect_step']}"
            )
        if "expect_snapshot" in step:
            snap = core.snapshot(_call_info_from(step["snapshot"]))
            exp = step["expect_snapshot"]
            assert abs(snap.limit - exp["limit"]) < 1e-9, f"step {i}: snapshot {snap}, exp {exp}"
            assert (snap.in_flight, snap.waiting, snap.paused_until_ms) == (
                exp["in_flight"],
                exp["waiting"],
                exp["paused_until_ms"],
            ), f"step {i}: snapshot {snap}, exp {exp}"


def _run_cassette_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "cassette-digest.json")
    for case in doc["cases"]:
        if "cassette" in case:
            continue
        cid: str = case["id"]
        req = _with_mcp_authorization(
            LlmRequest.from_dict(case["request"]), case.get("mcp_authorization")
        )
        canon = jcs_canonicalize(req.to_dict())
        sha = request_digest(req)
        ok = canon == case["expected_canonical_json"] and sha == case["expected_sha256_hex"]
        # An MCP server's token is never in the JSON form, so neither in the digest, and formatting
        # the request shows it redacted (spec §1.6).
        if "must_not_contain" in case:
            forms = {
                "JSON": json.dumps(req.to_dict()),
                "canonical JSON": canon,
                "repr": repr(req),
                "str": str(req),
            }
            # A failure names the form and the secret's place in must_not_contain, never its text.
            for i, secret in enumerate(case["must_not_contain"]):
                for form, text in forms.items():
                    if secret in text:
                        print(f"FAIL {cid}: the {form} form holds must_not_contain[{i}]")
                        ok = False
            for form in ("repr", "str"):
                if "<redacted:oauth_bearer>" not in forms[form]:
                    print(f"FAIL {cid}: {form} shows no <redacted:oauth_bearer>")
                    ok = False
        for tool in req.provider_tools:
            if isinstance(tool, Mcp):
                for server in tool.servers:
                    if server.authorization is not None:
                        server.authorization.close()
        if ok:
            passed.append(cid)
        else:
            failed.append(cid)


def _run_decision_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    """``decisions.json`` (spec §7.6, §8.1): the rules of a decision request and the reading of an
    answer."""
    doc = _load_json(root / "tck" / "vectors" / "decisions.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        try:
            _run_decision_case(case)
        except (AssertionError, LlmProviderError) as exc:
            print(f"FAIL {cid}: {exc!r}", file=sys.stderr)
            failed.append(cid)
        else:
            passed.append(cid)


def _run_decision_case(case: dict[str, Any]) -> None:
    request = DecisionRequest.from_dict(case["request"])
    exp = case["expected"]
    result: DecisionResponse | None = None
    try:
        match case["operation"]:
            case "check_decision_request":
                caps = case["capabilities"]
                check_decision_request(
                    request,
                    DecisionCapabilities(
                        question_types=frozenset(QuestionType(t) for t in caps["question_types"]),
                        yes_no_definitions=caps["yes_no_definitions"],
                        state_json=caps["state_json"],
                        state_parts=caps["state_parts"],
                        refusal=caps["refusal"],
                    ),
                )
            case "parse_decision":
                body = (
                    case["body_text"].encode()
                    if "body_text" in case
                    else json.dumps(case["body_json"]).encode()
                )
                result = parse_decision(ProviderKind(case["provider_kind"]), request, body)
            case other:
                raise AssertionError(f"unknown operation {other!r}")
    except LlmProviderError as err:
        assert not exp["ok"], f"expected ok, got {err!r}"
        _verify_expected_error(err, exp["error"])
        return
    assert exp["ok"], f"expected {exp['error']}, got ok"
    if "response" in exp:
        assert result is not None
        got = result.to_dict()
        assert _same(got, exp["response"]), f"response\ngot: {got}\nexp: {exp['response']}"


def _run_request_decoding_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    doc = _load_json(root / "tck" / "vectors" / "request-decoding.json")
    for case in doc["cases"]:
        cid: str = case["id"]
        try:
            match case.get("type"):
                case None:
                    LlmRequest.from_dict(case["request"])
                case "embedding_request":
                    EmbeddingRequest.from_dict(case["request"])
                case "transcription_request":
                    TranscriptionRequest.from_dict(case["request"])
                case "image_request":
                    ImageRequest.from_dict(case["request"])
                case "speech_request":
                    SpeechRequest.from_dict(case["request"])
                case "decision_request":
                    DecisionRequest.from_dict(case["request"])
                case other:
                    raise AssertionError(f"{cid}: unknown type {other!r}")
            decoded = True
        except LlmProviderError as err:
            if err.kind != "configuration":
                raise
            decoded = False
        if decoded == case["expected"]["ok"]:
            passed.append(cid)
        else:
            failed.append(cid)


def _rewrite(value: Any, read: Callable[[Any], Any], write: Callable[[Any], Any]) -> Any:
    """Reads ``value`` and writes it; what was written must read back as an equal value."""
    first = read(value)
    written = json.loads(json.dumps(write(first)))
    again = read(written)
    assert again == first, f"{first!r} reads back as {again!r}"
    return written


def _provider_error(form: dict[str, Any]) -> LlmProviderError:
    """The error that ``form`` describes: an error has no reader (spec §1.5)."""
    match form["kind"]:
        case "cancelled":
            return LlmProviderError.cancelled()
        case "configuration":
            return LlmProviderError.configuration(form["message"])
        case "capability_unsupported":
            return LlmProviderError.capability_unsupported(ChatCapability(form["capability"]))
        case "context_exceeded":
            return LlmProviderError.context_exceeded(form["model"])
        case "filtered":
            return LlmProviderError.filtered(safety_category_from_dict(form["reason"]))
        case "rate_limited":
            return LlmProviderError.rate_limited(
                RateLimitReason(form["reason"]),
                form.get("retry_after_seconds"),
                form.get("message"),
            )
        case "transient":
            return LlmProviderError.transient(form.get("status"), form["detail"])
        case "upstream_timeout":
            return LlmProviderError.upstream_timeout(UpstreamTimeoutPhase(form["phase"]))
        case "status":
            return LlmProviderError.status_error(form.get("status"), form["message"])
        case "parse":
            return LlmProviderError.parse(form["detail"])
        case "http":
            return LlmProviderError.http(form["detail"])
        case "internal":
            return LlmProviderError.internal(form["detail"])
        case other:
            raise AssertionError(f"unknown error kind {other!r}")


#: The types of `json-forms.json` with a ``from_dict`` and a ``to_dict`` of their own.
_JSON_FORMS: dict[str, Any] = {
    "llm_request": LlmRequest,
    "embedding_request": EmbeddingRequest,
    "transcription_request": TranscriptionRequest,
    "image_request": ImageRequest,
    "speech_request": SpeechRequest,
    "decision_request": DecisionRequest,
    "llm_response": LlmResponse,
    "embedding_response": EmbeddingResponse,
    "transcription_response": TranscriptionResponse,
    "image_response": ImageResponse,
    "speech_response": SpeechResponse,
    "decision_response": DecisionResponse,
    "model_spec": ModelSpec,
    "model_info": ModelInfo,
}


def _rewrite_json_form(name: str, form: Any) -> Any:
    match name:
        case "streaming_chunk":
            return _rewrite(form, streaming_chunk_from_dict, streaming_chunk_to_dict)
        case "speech_chunk":
            return _rewrite(form, speech_chunk_from_dict, speech_chunk_to_dict)
        case "llm_provider_error":
            return json.loads(json.dumps(_provider_error(form).to_dict()))
        case _:
            # An unknown name is a KeyError, which fails the run.
            of = _JSON_FORMS[name]
            return _rewrite(form, of.from_dict, of.to_dict)


def _run_json_form_vectors(root: pathlib.Path, passed: list[str], failed: list[str]) -> None:
    for case in _load_json(root / "tck" / "vectors" / "json-forms.json")["cases"]:
        cid: str = case["id"]
        expect_ok: bool = case["expected"]["ok"]
        problem: str | None = None
        try:
            written = _rewrite_json_form(case["type"], case["json"])
            if not expect_ok:
                problem = f"read, and wrote {written}"
            elif not _same(written, case.get("written", case["json"])):
                problem = f"wrote {written}"
        except LlmProviderError as err:
            if expect_ok or err.kind != "configuration":
                problem = str(err)
        except AssertionError as err:
            problem = str(err)
        if problem is None:
            passed.append(cid)
        else:
            print(f"FAIL {cid}: {problem}")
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
            _verify_expected_error(err, {"kind": "configuration"})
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
        if op == "embedder":
            assert (replayer.embedder() is None) == step["expected_absent"], f"step {i}: {step}"
            continue
        if op == "decider":
            assert (replayer.decider() is None) == step["expected_absent"], f"step {i}: {step}"
            continue
        cancel = CancellationToken()
        if step.get("cancelled"):
            cancel.cancel()
        try:
            if op == "dispatch":
                got: dict[str, Any] | None = (
                    await _chat(replayer).dispatch(step["request"], cancel=cancel)
                ).to_dict()
            elif op == "dispatch_stream":
                await _chat(replayer).dispatch_stream(step["request"], cancel=cancel)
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
        if "container_id" in exp and resp.container_id != exp["container_id"]:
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
            assert cap == ChatCapability(exp_err["capability"])
        case ContextExceededErrorDetail(model=m):
            if "model" in exp_err:
                assert m == exp_err["model"]
        case TransientErrorDetail(status=st, detail=detail):
            want = exp_err.get("status")
            assert st == want, f"status mismatch: got {st!r}, exp {want!r}"
            if "detail" in exp_err:
                want = exp_err["detail"]
                assert detail == want, f"detail mismatch: got {detail!r}, exp {want!r}"
        case StatusErrorDetail(status=st, message=message):
            want = exp_err.get("status")
            assert st == want, f"status mismatch: got {st!r}, exp {want!r}"
            if "message" in exp_err:
                want = exp_err["message"]
                assert message == want, f"message mismatch: got {message!r}, exp {want!r}"
        case ConfigurationErrorDetail(message=message):
            if "message" in exp_err:
                want = exp_err["message"]
                assert message == want, f"message mismatch: got {message!r}, exp {want!r}"
        case UpstreamTimeoutErrorDetail(phase=ph):
            if "phase" in exp_err:
                assert ph.value == exp_err["phase"]
        case FilteredErrorDetail(reason=category):
            assert safety_category_to_dict(category) == exp_err["reason"]
        case RateLimitedErrorDetail(reason=reason, retry_after_seconds=ras, message=message):
            if "reason" in exp_err:
                assert reason.value == exp_err["reason"], (
                    f"reason mismatch: got {reason.value!r}, exp {exp_err['reason']!r}"
                )
            exp_ras = exp_err.get("retry_after_seconds")
            assert ras == exp_ras, f"retry_after_seconds: got {ras!r}, exp {exp_ras!r}"
            # A case with a provider text states it.
            want = exp_err.get("message")
            assert message == want, f"message mismatch: got {message!r}, exp {want!r}"
        case _:
            pass


class _Recorder:
    """Records observer events as their JSON projection."""

    def __init__(self) -> None:
        self.attempts: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.ttft_seen: list[bool] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.attempts.append({**event.to_json(), "has_queued_ms": event.queued_ms is not None})

    def on_call_end(self, event: CallEndEvent) -> None:
        self.calls.append(event.to_json())
        self.ttft_seen.append(event.ttft_ms is not None)


class _ScriptedPolicy:
    """A caller's own policy (spec §8.2): returns the scripted decisions in order, then a stop,
    and records every context it receives and every `on_success` call."""

    def __init__(self, decisions: list[RetryDecision]) -> None:
        self.decisions: deque[RetryDecision] = deque(decisions)
        self.contexts: list[dict[str, Any]] = []
        self.successes: list[dict[str, Any]] = []

    def on_success(self, info: CallInfo) -> None:
        self.successes.append(_call_info_projection(info))

    def decide(self, context: RetryContext) -> RetryDecision:
        recorded: dict[str, Any] = {
            "operation": context.operation.value,
            "provider": context.provider,
            "provider_kind": context.provider_kind.value,
            "attempt": context.attempt,
            "error": _error_projection(context.error),
        }
        if context.model is not None:
            recorded["model"] = context.model
        if context.retry_after_ms is not None:
            recorded["retry_after_ms"] = context.retry_after_ms
        self.contexts.append(recorded)
        return self.decisions.popleft() if self.decisions else RetryDecisionStop()


class _RecordingPermit:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events

    def release(self, outcome: AttemptOutcome) -> None:
        release: dict[str, Any] = {}
        if outcome.usage is not None:
            release["usage"] = outcome.usage.to_dict()
        if outcome.http_status is not None:
            release["http_status"] = outcome.http_status
        if outcome.error is not None:
            projected = _error_projection(outcome.error)
            projected.pop("retry_after_seconds", None)
            projected.pop("phase", None)
            release["error"] = projected
        if outcome.retry_after_ms is not None:
            release["retry_after_ms"] = outcome.retry_after_ms
        self._events.append({"release": release})


class _RecordingLimiter:
    """A limiter that admits every attempt, after ``wait_ms``, and records each acquire and
    release."""

    def __init__(self, wait_ms: int = 0) -> None:
        self.events: list[dict[str, Any]] = []
        self._wait_ms = wait_ms

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        self.events.append({"acquire": _call_info_projection(info)})
        if self._wait_ms:
            assert cancel is not None
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(cancel.wait(), self._wait_ms / 1000)
                raise LlmProviderError.cancelled()
        return _RecordingPermit(self.events)


def _tls_file(name: str) -> str:
    """The text of a file of `tck/tls`."""
    return (_repo_root() / "tck" / "tls" / name).read_text(encoding="utf-8")


class _ScriptedTraceContext:
    """Answers the `trace_context` callback from the scenario, one item for each attempt (spec
    §6.7)."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = deque(answers)
        self.extra_calls = 0

    def __call__(self) -> TraceContext | None:
        if not self.answers:
            self.extra_calls += 1
            return None
        answer = self.answers.popleft()
        if answer == "fail":
            raise RuntimeError("the scenario makes the callback fail")
        return None if answer is None else TraceContext(**answer)


def _check_attempt_parts(
    expected: dict[str, Any],
    policy: _ScriptedPolicy | None,
    limiter: _RecordingLimiter | None,
    trace_context: _ScriptedTraceContext | None,
) -> None:
    """`expected.policy_contexts`, `expected.policy_successes` and `expected.limiter_events`
    (spec §8.2), compared exactly, and the trace context callback: asked once for each attempt."""
    if trace_context is not None:
        left, extra = len(trace_context.answers), trace_context.extra_calls
        assert left + extra == 0, f"trace_context: {left} answers left, {extra} calls too many"
    if "policy_contexts" in expected:
        assert policy is not None, "policy_contexts without a scripted policy"
        assert policy.contexts == expected["policy_contexts"], (
            f"policy_contexts mismatch\ngot: {policy.contexts}\nexp: {expected['policy_contexts']}"
        )
    if "policy_successes" in expected:
        assert policy is not None, "policy_successes without a scripted policy"
        assert policy.successes == expected["policy_successes"], (
            f"policy_successes mismatch\ngot: {policy.successes}\n"
            f"exp: {expected['policy_successes']}"
        )
    if "limiter_events" in expected:
        assert limiter is not None, "limiter_events without a recording limiter"
        assert limiter.events == expected["limiter_events"], (
            f"limiter_events mismatch\ngot: {limiter.events}\nexp: {expected['limiter_events']}"
        )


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


def _speech_chunks_wire(chunks: list[SpeechChunk]) -> list[dict[str, Any]]:
    """The JSON form of the chunks of a speech stream, adjacent audio chunks of one media type
    joined: the pieces a reader gets from a body depend on the transport (spec §8.2)."""
    joined: list[SpeechChunk] = []
    for chunk in chunks:
        last = joined[-1] if joined else None
        if (
            isinstance(chunk, SpeechAudioChunk)
            and isinstance(last, SpeechAudioChunk)
            and chunk.media_type == last.media_type
        ):
            joined[-1] = dataclasses.replace(last, data=last.data + chunk.data)
        else:
            joined.append(chunk)
    return [speech_chunk_to_dict(chunk) for chunk in joined]


def _same(got: Any, expected: Any) -> bool:
    """Equal as JSON, where 4 is 4.0; ``==`` alone also takes ``True`` for 1."""
    if isinstance(got, dict) and isinstance(expected, dict):
        return got.keys() == expected.keys() and all(_same(got[k], expected[k]) for k in got)
    if isinstance(got, list | tuple) and isinstance(expected, list | tuple):
        return len(got) == len(expected) and all(map(_same, got, expected))
    return isinstance(got, bool) == isinstance(expected, bool) and bool(got == expected)


def _is_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and _is_subset(v, actual[k]) for k, v in expected.items())
    return _same(actual, expected)


def _unstated(expected: dict[str, Any], actual: dict[str, Any], *fields: str) -> list[str]:
    """The fields an event has and its case does not state: an unexpected one fails the case."""
    return [f for f in fields if f not in expected and actual.get(f) is not None]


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
        mismatch = f"observer: attempt[{i}] mismatch\ngot: {got}\nexp: {exp}"
        headers_differ = "safe_headers" in exp and exp["safe_headers"] != got.get("safe_headers")
        assert not headers_differ, mismatch
        assert not _unstated(exp, got, "http_status", "retry"), mismatch
        assert _is_subset(exp, got), mismatch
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
        mismatch = f"observer: call_end mismatch\ngot: {call}\nexp: {exp_call}"
        assert not _unstated(exp_call, call, "error_kind", "timeout_phase"), mismatch
        # A stated usage is compared exactly, and one that the case states in no way fails it.
        if "usage" in exp_call:
            assert _same(call.get("usage"), exp_call["usage"]), mismatch
        assert "has_usage" in exp_call or "usage" in exp_call or not call["has_usage"], mismatch
        assert _is_subset(exp_call, call), mismatch
    if secret is not None:
        assert secret not in json.dumps([recorder.attempts, recorder.calls]), (
            "observer: an event carries the credential"
        )


def _with_mcp_authorization(
    request: LlmRequest,
    auth: dict[str, Any] | None,
    close_timers: list[asyncio.TimerHandle] | None = None,
) -> LlmRequest:
    """The request with the credentials the scenario gives its MCP servers by name
    (``mcp_authorization``), which the JSON form of a request cannot hold. An entry with
    ``closed: true`` is closed once set; one with ``close_after_ms`` is closed that long after
    the call starts, which is now, by a timer added to ``close_timers`` for the caller to cancel
    when the call ends."""
    if not auth:
        return request
    unused = set(auth)

    def with_token(server: McpServer) -> McpServer:
        if server.name not in auth:
            return server
        unused.discard(server.name)
        entry = {
            k: v for k, v in auth[server.name].items() if k not in ("closed", "close_after_ms")
        }
        credential = _credential(entry)
        if auth[server.name].get("closed") is True:
            credential.close()
        close_after_ms = auth[server.name].get("close_after_ms")
        if close_after_ms is not None:
            assert close_timers is not None, "close_after_ms needs close_timers"
            close_timers.append(
                asyncio.get_running_loop().call_later(close_after_ms / 1000, credential.close)
            )
        return dataclasses.replace(server, authorization=credential)

    tools = tuple(
        Mcp(servers=tuple(with_token(server) for server in tool.servers))
        if isinstance(tool, Mcp)
        else tool
        for tool in request.provider_tools
    )
    assert not unused, f"mcp_authorization names no server {sorted(unused)!r}"
    return dataclasses.replace(request, provider_tools=tools)


#: A UUID in the text form of RFC 9562 section 4.
_UUID_TEXT = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE | re.ASCII
)


def _fill_minted(exp: Any, got: Any, minted: list[str]) -> Any:
    """``exp`` with each received id in the place of the ``{"minted": prefix}`` that stands for
    it, when it is the prefix and a UUID; lists those ids in ``minted`` (spec §8.2)."""
    if isinstance(exp, list):
        items = got if isinstance(got, list) else []
        return [
            _fill_minted(item, items[i] if i < len(items) else None, minted)
            for i, item in enumerate(exp)
        ]
    if not isinstance(exp, dict):
        return exp
    filled: dict[str, Any] = {}
    for key, field in exp.items():
        value = got.get(key) if isinstance(got, dict) else None
        prefix = field.get("minted") if key == "id" and isinstance(field, dict) else None
        if (
            isinstance(prefix, str)
            and isinstance(value, str)
            and value.startswith(prefix)
            and _UUID_TEXT.fullmatch(value.removeprefix(prefix))
        ):
            minted.append(value)
            filled[key] = value
        else:
            filled[key] = _fill_minted(field, value, minted)
    return filled


def _with_minted_ids(
    exp: dict[str, Any], chunks: list[StreamingChunk], response: LlmResponse | None
) -> dict[str, Any]:
    """A chat case's expectation with its minted ids filled in: all different, and the same in the
    chunks and the response of a stream."""
    streamed: list[str] = []
    answered: list[str] = []
    filled = dict(exp)
    if "chunks" in exp:
        ids = [{"id": getattr(chunk, "id", None)} for chunk in chunks]
        filled["chunks"] = _fill_minted(exp["chunks"], ids, streamed)
    if "response" in exp and response is not None:
        filled["response"] = _fill_minted(exp["response"], response.to_dict(), answered)
        assert not chunks or streamed == answered, (
            f"minted ids of the chunks {streamed}, of the response {answered}"
        )
    for ids_seen in (streamed, answered):
        assert len(set(ids_seen)) == len(ids_seen), f"a minted id twice: {ids_seen}"
    return filled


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
            reasoning_field=(
                ReasoningField(prof_v["reasoning_field"]) if "reasoning_field" in prof_v else None
            ),
        )
    )
    raw_cred = sc.get("credential")
    credential = None if raw_cred is None else _credential(raw_cred)

    caps_override: frozenset[ChatCapability] | None = None
    if prof_v.get("chat_capabilities_override") is not None:
        caps_override = frozenset(ChatCapability(c) for c in prof_v["chat_capabilities_override"])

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
        chat_capabilities_override=caps_override,
        openrouter_referer=co.get("openrouter_referer"),
        openrouter_title=co.get("openrouter_title"),
        openrouter_provider_preferences=co.get("openrouter_provider_preferences"),
    )

    scripted_trace: _ScriptedTraceContext | None = None
    if "trust_anchors" in co:
        anchors = "".join(_tls_file(name) for name in co["trust_anchors"])
        opts = dataclasses.replace(opts, trust_anchors_pem=anchors)
    if "client_identity" in co:
        files = co["client_identity"]
        identity = ClientIdentity(
            _tls_file(files["certificate_chain"]), _tls_file(files["private_key"])
        )
        opts = dataclasses.replace(opts, client_identity=identity)
    if "trace_context" in co:
        scripted_trace = _ScriptedTraceContext(co["trace_context"])
        opts = dataclasses.replace(opts, trace_context=scripted_trace)

    scripted_policy: _ScriptedPolicy | None = None
    recording_limiter: _RecordingLimiter | None = None
    if "retry_policy" in co:
        policy_v = co["retry_policy"]
        if policy_v["kind"] == "scripted":
            scripted_policy = _ScriptedPolicy([_decision_from(d) for d in policy_v["decisions"]])
            opts = dataclasses.replace(opts, retry_policy=scripted_policy)
        else:
            opts = dataclasses.replace(opts, retry_policy=_build_shipped_policy(policy_v))
    if "limiter" in co:
        limiter_v = co["limiter"]
        limiter: Limiter
        if limiter_v["kind"] == "recording":
            recording_limiter = _RecordingLimiter(limiter_v.get("wait_ms", 0))
            limiter = recording_limiter
        elif limiter_v["kind"] == "aimd":
            limiter = AimdLimiter(_aimd_params_from(limiter_v))
        else:
            raise AssertionError(f"unknown limiter kind {limiter_v['kind']!r}")
        opts = dataclasses.replace(opts, limiter=limiter)

    recorder = _Recorder()
    observer: LlmObserver | None = None
    if sc.get("faulty_observer") is True:
        observer = _FaultyObserver()
    elif "observer" in sc["expected"]:
        observer = recorder
    if observer is not None:
        opts = dataclasses.replace(opts, observer=observer)
    secret: str | None = (
        next((raw_cred[f] for f in ("key", "token", "access_token") if f in raw_cred), None)
        if raw_cred
        else None
    )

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

    close_after_ms: int | None = co.get("close_after_ms")
    close_task: asyncio.Task[None] | None = None
    # Taken before the provider is closed: closing must end it too.
    embedder = provider.embedder()
    transcriber = provider.transcriber()
    generator = provider.image_generator()
    speaker = provider.speech_generator()
    decider = provider.decider()
    close_times: int = co.get("close_times", 1)
    if close_after_ms == 0:
        for _ in range(close_times):
            await provider.aclose()
    elif close_after_ms is not None:

        async def _delayed_close(ms: int = close_after_ms) -> None:
            await asyncio.sleep(ms / 1000.0)
            for _ in range(close_times):
                await provider.aclose()

        close_task = asyncio.create_task(_delayed_close())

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
            if close_task is not None:
                close_task.cancel()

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
                for field in (
                    "input_modalities",
                    "output_modalities",
                    "reasoning_efforts",
                    "tool_use",
                    "structured_outputs",
                    "web_search",
                    "code_execution",
                ):
                    value = getattr(actual, field)
                    got = list(value) if isinstance(value, tuple) else value
                    assert got == expected.get(field), (
                        f"models[{i}].{field} mismatch: got {got!r}, exp {expected.get(field)!r}"
                    )
        elif exp["outcome"] == "error":
            assert list_err is not None, f"expected error, got ok model list: {list_res!r}"
            _verify_expected_error(list_err, exp["error"])
        else:
            raise AssertionError(f"unknown expected outcome {exp['outcome']!r}")
        _check_observer(recorder, exp, secret)
        _check_attempt_parts(exp, scripted_policy, recording_limiter, scripted_trace)

        verify_resp = await http.post(f"{server_url}/__tck/session/{sid}/verify")
        verify = verify_resp.json()
        assert verify.get("ok") is True, f"tck/server wire verification failed: {verify}"
        return

    if mode == "generate_speech_stream":
        assert speaker is not None, "generate_speech_stream: the provider gives out no speaker"
        speech_chunks: list[SpeechChunk] = []
        speech_err: LlmProviderError | None = None
        speech_abandoned = False
        try:
            async with provider:
                try:
                    speech_stream = await speaker.generate_speech_stream(
                        sc["request"], cancel=cancel
                    )
                    speech_abandon_after: int | None = sc.get("abandon_after_chunks")
                    if speech_abandon_after is not None:
                        for _ in range(speech_abandon_after):
                            speech_chunks.append(await anext(speech_stream))
                        await speech_stream.aclose()
                        speech_abandoned = True
                    else:
                        async with speech_stream:
                            async for speech_chunk in speech_stream:
                                speech_chunks.append(speech_chunk)
                except LlmProviderError as err:
                    speech_err = err
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
            if close_task is not None:
                close_task.cancel()

        got_chunks = _speech_chunks_wire(speech_chunks)
        want_chunks = exp.get("speech_chunks", [])
        assert got_chunks == want_chunks, f"speech_chunks\ngot: {got_chunks}\nexp: {want_chunks}"
        assert speech_abandoned == (exp["outcome"] == "abandoned"), (
            f"abandoned: {speech_abandoned}, expected {exp}"
        )
        if speech_abandoned:
            pass
        elif exp["outcome"] == "ok":
            assert speech_err is None, f"expected ok, got error: {speech_err!r}"
        elif exp["outcome"] == "error":
            assert speech_err is not None, f"expected error, got {got_chunks!r}"
            _verify_expected_error(speech_err, exp["error"])
        else:
            raise AssertionError(f"unknown expected outcome {exp['outcome']!r}")
        _check_observer(recorder, exp, secret)
        _check_attempt_parts(exp, scripted_policy, recording_limiter, scripted_trace)

        verify_resp = await http.post(f"{server_url}/__tck/session/{sid}/verify")
        verify = verify_resp.json()
        assert verify.get("ok") is True, f"tck/server wire verification failed: {verify}"
        return

    # The calls that are no chat: what the provider gives out for them, and the call.
    media_calls: dict[str, tuple[str, Any, Any]] = {
        "embed": ("embedding_response", embedder, embedder and embedder.embed),
        "transcribe": (
            "transcription_response",
            transcriber,
            transcriber and transcriber.transcribe,
        ),
        "generate_image": ("image_response", generator, generator and generator.generate_image),
        "generate_speech": ("speech_response", speaker, speaker and speaker.generate_speech),
        "decide": ("decision_response", decider, decider and decider.decide),
    }
    if mode in media_calls:
        field_name, given, invoke = media_calls[mode]
        assert (given is None) == (exp["outcome"] == "absent"), f"{mode}: {given!r}"
        answer: Any = None
        answer_err: LlmProviderError | None = None
        try:
            async with provider:
                try:
                    # An absent part makes no call; what the scenario left is checked all the same.
                    if given is not None:
                        answer = await invoke(sc["request"], cancel=cancel)
                except LlmProviderError as err:
                    answer_err = err
        finally:
            if cancel_task is not None:
                cancel_task.cancel()
            if close_task is not None:
                close_task.cancel()

        if exp["outcome"] == "ok":
            assert answer_err is None, f"expected ok, got error: {answer_err!r}"
            got_answer = answer.to_dict()
            want = exp[field_name]
            assert _same(got_answer, want), f"{field_name}\ngot: {got_answer}\nexp: {want}"
        elif exp["outcome"] == "error":
            assert answer_err is not None, f"expected error, got {answer!r}"
            _verify_expected_error(answer_err, exp["error"])
        elif exp["outcome"] == "absent":
            pass
        else:
            raise AssertionError(f"unknown expected outcome {exp['outcome']!r}")
        _check_observer(recorder, exp, secret)
        _check_attempt_parts(exp, scripted_policy, recording_limiter, scripted_trace)

        verify_resp = await http.post(f"{server_url}/__tck/session/{sid}/verify")
        verify = verify_resp.json()
        assert verify.get("ok") is True, f"tck/server wire verification failed: {verify}"
        return

    assert (provider.chat() is None) == (exp["outcome"] == "absent"), f"{mode}: {provider.chat()!r}"

    mcp_close_timers: list[asyncio.TimerHandle] = []
    request = _with_mcp_authorization(
        LlmRequest.from_dict(sc["request"]), sc.get("mcp_authorization"), mcp_close_timers
    )

    received: list[StreamingChunk] = []
    call_resp: LlmResponse | None = None
    call_err: LlmProviderError | None = None
    abandoned = False
    # drop_after_ms: the call's task is cancelled, Python's native task cancellation; the runner
    # records the abandoned call as cancelled.
    drop_after_ms: int | None = sc.get("drop_after_ms")
    drop_after = drop_after_ms / 1000.0 if drop_after_ms is not None else None

    try:
        async with provider:
            if exp["outcome"] == "absent":
                pass
            elif mode == "unary":
                try:
                    async with asyncio.timeout(drop_after):
                        call_resp = await _chat(provider).dispatch(request, cancel=cancel)
                except TimeoutError:
                    call_err = LlmProviderError.cancelled()
                except LlmProviderError as err:
                    call_err = err
            elif mode == "stream":
                try:
                    try:
                        async with asyncio.timeout(drop_after):
                            stream = await _chat(provider).dispatch_stream(request, cancel=cancel)
                    except TimeoutError:
                        raise LlmProviderError.cancelled() from None
                    if "pause_before_first_chunk_ms" in sc:
                        await asyncio.sleep(sc["pause_before_first_chunk_ms"] / 1000)
                    abandon_after: int | None = sc.get("abandon_after_chunks")
                    if abandon_after is not None:
                        for _ in range(abandon_after):
                            received.append(await anext(stream))
                        await cast("Any", stream).aclose()
                        abandoned = True
                        raise LlmProviderError.cancelled()

                    pause_ms: int | None = sc.get("pause_after_first_chunk_ms")
                    if pause_ms is not None:
                        # The consumer stops pulling for pause_ms after the first chunk.
                        stream = _pause_after_first(stream, pause_ms)

                    def on_chunk(chunk: StreamingChunk) -> None:
                        received.append(chunk)
                        if len(received) == sc.get("cancel_after_chunks"):
                            cancel.cancel()

                    call_resp = await collect_stream(stream, on_chunk)
                except LlmProviderError as err:
                    call_err = err
            else:
                raise AssertionError(f"unknown mode {mode!r}")
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
        if close_task is not None:
            close_task.cancel()
        for timer in mcp_close_timers:
            timer.cancel()

    exp = _with_minted_ids(exp, received, call_resp)
    # Exactly the chunks the caller received, before an error too; a case without any says so by
    # leaving `expected.chunks` out.
    exp_chunks = [streaming_chunk_from_dict(c) for c in exp.get("chunks", [])]
    assert received == exp_chunks, f"chunks mismatch\ngot: {received}\nexp: {exp_chunks}"
    assert abandoned == (exp["outcome"] == "abandoned"), f"abandoned: {abandoned}, expected {exp}"
    if abandoned or exp["outcome"] == "absent":
        pass
    elif exp["outcome"] == "ok":
        assert call_err is None, f"expected ok, got error: {call_err!r}"
        assert call_resp is not None
        if "response" in exp:
            exp_resp = LlmResponse.from_dict(exp["response"])
            assert call_resp == exp_resp, f"\ngot: {call_resp.to_dict()}\nexp: {exp_resp.to_dict()}"
    elif exp["outcome"] == "error":
        assert call_err is not None, f"expected error, got ok response: {call_resp!r}"
        _verify_expected_error(call_err, exp["error"])
    else:
        raise AssertionError(f"unknown expected outcome {exp['outcome']!r}")

    _check_observer(recorder, exp, secret)
    _check_attempt_parts(exp, scripted_policy, recording_limiter, scripted_trace)

    verify_resp = await http.post(f"{server_url}/__tck/session/{sid}/verify")
    verify = verify_resp.json()
    assert verify.get("ok") is True, f"tck/server wire verification failed: {verify}"


#: How many of the scenarios that state a wait run side by side.
_WAITING_SCENARIOS_AT_ONCE = 8
#: A wait a scenario states: a delay of the server, a cancellation, a close, a limit that passes.
_STATED_WAIT = re.compile(r'_ms": [1-9]')


async def _run_wire_suites(
    root: pathlib.Path,
    server_url: str,
    passed: list[str],
    failed: list[str],
) -> None:
    wire_files = sorted((root / "tck" / "wire").glob("*.json"))
    scenarios = [sc for wf in wire_files for sc in _load_json(wf)["scenarios"]]
    errors: dict[str, Exception] = {}

    async def run(queue: Iterator[dict[str, Any]]) -> None:
        for sc in queue:
            try:
                await _execute_wire_scenario(http, server_url, sc)
            except Exception as exc:
                errors[sc["id"]] = exc

    # The ones that wait run last, beside each other alone: a large body next to them would hold up
    # their timers.
    waiting = [sc for sc in scenarios if _STATED_WAIT.search(json.dumps(sc))]
    async with httpx.AsyncClient() as http:
        await run(sc for sc in scenarios if sc not in waiting)
        queue = iter(waiting)
        await asyncio.gather(*(run(queue) for _ in range(_WAITING_SCENARIOS_AT_ONCE)))
    for sc in scenarios:
        sid: str = sc["id"]
        if sid in errors:
            print(f"FAIL {sid}: {errors[sid]}", file=sys.stderr)
            failed.append(sid)
        else:
            passed.append(sid)


async def test_tck_conformance_100_percent() -> None:
    root = _repo_root()
    passed: list[str] = []
    failed: list[str] = []

    with TckServerGuard(root) as server:
        _run_profile_vectors(root, passed, failed)
        _run_credential_vectors(root, passed, failed)
        _run_client_tls_vectors(root, passed, failed)
        _run_routing_vectors(root, passed, failed)
        _run_reconcile_vectors(root, passed, failed)
        _run_sse_vectors(root, passed, failed)
        _run_aggregator_vectors(root, passed, failed)
        _run_schema_vectors(root, passed, failed)
        _run_retry_vectors(root, passed, failed)
        _run_limiter_vectors(root, passed, failed)
        _run_safe_header_vectors(root, passed, failed)
        _run_cassette_vectors(root, passed, failed)
        _run_request_decoding_vectors(root, passed, failed)
        _run_json_form_vectors(root, passed, failed)
        _run_decision_vectors(root, passed, failed)
        await _run_cassette_replay_vectors(root, passed, failed)
        _run_response_helper_vectors(root, passed, failed)
        _run_message_helper_vectors(root, passed, failed)
        await _run_wire_suites(root, server.base_url, passed, failed)

    report = {
        "spec_version": "0.3",
        "language": "python",
        "passed": passed,
        "failed": failed,
        "not_applicable": [],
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
            live_resp = await _chat(recorder).dispatch(req_dict)

        cassette = recorder.into_cassette("local-echo")
        # Round-trip cassette through JSON dict representation.
        reloaded = LlmCassette.from_dict(cassette.to_dict())
        assert reloaded == cassette

        replayer = ReplayProvider.from_cassette(ProviderKind.OPENAI_COMPATIBLE, reloaded)
        replay_resp = await _chat(replayer).dispatch(req_dict)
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
                | ProviderKind.SYSTEM_ONE
            ):
                pass
            case _:
                assert_never(k)

    for t in QuestionType:
        match t:
            case QuestionType.YES_NO | QuestionType.CHOICE | QuestionType.SCORE:
                pass
            case _:
                assert_never(t)

    for q in (
        YesNoQuestion(id="a", instructions="x"),
        ChoiceQuestion(id="b", instructions="x", options=(ChoiceOption("p"), ChoiceOption("q"))),
        ScoreQuestion(id="c", instructions="x", levels=("low", "high")),
    ):
        match q:
            case YesNoQuestion() | ChoiceQuestion() | ScoreQuestion():
                pass
            case _:
                assert_never(q)

    parts: tuple[StatePart, ...] = (
        TextPart("x"),
        JsonPart({}),
        ImagePart(UrlSource("https://example.com/a.png")),
    )
    for part in parts:
        match part:
            case TextPart() | JsonPart() | ImagePart():
                pass
            case _:
                assert_never(part)

    for state in (TextState("x"), JsonState({}), PartsState(parts)):
        match state:
            case TextState() | JsonState() | PartsState():
                pass
            case _:
                assert_never(state)

    for a in (YesNoAnswer("a"), ChoiceAnswer("b"), ScoreAnswer("c"), RefusedAnswer("d")):
        match a:
            case YesNoAnswer() | ChoiceAnswer() | ScoreAnswer() | RefusedAnswer():
                pass
            case _:
                assert_never(a)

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

    for reason in RateLimitReason:
        match reason:
            case RateLimitReason.RATE | RateLimitReason.QUOTA | RateLimitReason.LIMITER:
                pass
            case _:
                assert_never(reason)

    for source in RetrySource:
        match source:
            case RetrySource.RETRY_AFTER | RetrySource.BACKOFF:
                pass
            case _:
                assert_never(source)

    for key in AimdKey:
        match key:
            case AimdKey.PROVIDER_MODEL | AimdKey.PROVIDER:
                pass
            case _:
                assert_never(key)

    decision_cases: list[RetryDecision] = [
        RetryDecisionStop(),
        RetryDecisionRetry(delay_ms=0, source=RetrySource.BACKOFF),
    ]
    for decision in decision_cases:
        match decision:
            case RetryDecisionStop() | RetryDecisionRetry():
                pass
            case _:
                assert_never(decision)

    admission_cases: list[Admission] = [AdmissionAdmitted(), AdmissionQueued(), AdmissionRefused()]
    for admission in admission_cases:
        match admission:
            case AdmissionAdmitted() | AdmissionQueued() | AdmissionRefused():
                pass
            case _:
                assert_never(admission)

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
                | ReasoningEffort.XHIGH
                | ReasoningEffort.MAX
            ):
                pass
            case _:
                assert_never(e)

    for rf in ReasoningField:
        match rf:
            case (
                ReasoningField.REASONING_CONTENT | ReasoningField.REASONING | ReasoningField.CONTENT
            ):
                pass
            case _:
                assert_never(rf)

    safety_cases: list[SafetyCategory] = [
        SafetyCategorySafety(),
        SafetyCategoryRecitation(),
        SafetyCategoryBlocklist(),
        SafetyCategoryProhibitedContent(),
        SafetyCategorySensitivePii(),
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
        ImageBlock(source=UrlSource(url="https://example.com/a.png")),
        DocumentBlock(source=Base64Source(media_type="application/pdf", data="JVBERg==")),
        ToolUseBlock(id="1", name="n", input={}),
        ToolResultBlock(tool_use_id="1", output="ok", is_error=False),
        ThinkingBlock(text="t"),
        RedactedThinkingBlock(data="d"),
        ProviderToolBlock(provider=ProviderKind.ANTHROPIC, data={}),
    ]
    for cb in cb_cases:
        match cb:
            case (
                TextBlock()
                | ImageBlock()
                | DocumentBlock()
                | ToolUseBlock()
                | ToolResultBlock()
                | ThinkingBlock()
                | RedactedThinkingBlock()
                | ProviderToolBlock()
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

    pt_cases: list[ProviderTool] = [
        WebSearch(),
        WebFetch(),
        CodeExecution(),
        FileSearch(stores=("s",)),
        Mcp(servers=(McpServer(name="docs", url="https://mcp.example.com/mcp"),)),
        ToolSearch(),
    ]
    for pt in pt_cases:
        match pt:
            case WebSearch() | WebFetch() | CodeExecution() | FileSearch() | Mcp() | ToolSearch():
                pass
            case _:
                assert_never(pt)

    fr_cases: list[FinishReason] = [
        FinishReasonEndTurn(),
        FinishReasonMaxTokens(),
        FinishReasonStopSequence(),
        FinishReasonToolUse(),
        FinishReasonPaused(),
        FinishReasonMalformedOutput(),
        FinishReasonFiltered(reason=SafetyCategorySafety()),
    ]
    for fr in fr_cases:
        match fr:
            case (
                FinishReasonEndTurn()
                | FinishReasonMaxTokens()
                | FinishReasonStopSequence()
                | FinishReasonToolUse()
                | FinishReasonPaused()
                | FinishReasonMalformedOutput()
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
                "capabilities": ["streaming"],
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

    # 3. An SSE line of exactly the cap ending with CRLF succeeds; one byte more fails.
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
                "capabilities": ["streaming"],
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
                "capabilities": ["streaming"],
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

    # 6. Chat Completions replay keeps reasoning out of `content`; misplaced blocks are refused.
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
    visible: dict[str, Any] = {"role": "assistant", "content": "visible"}
    for field, sent in (
        (None, visible),
        (ReasoningField.REASONING_CONTENT, {**visible, "reasoning_content": "private"}),
        (ReasoningField.REASONING, {**visible, "reasoning": "private"}),
    ):
        chat_body = _build_chat_body(
            req_thinking,
            stream=False,
            dialect=_ChatDialect.GENERIC_COMPAT,
            profile=ProviderProfile.create(
                ProviderProfileParams(
                    id="local",
                    kind=ProviderKind.OPENAI_COMPATIBLE,
                    base_url="http://127.0.0.1:1/v1",
                    reasoning_field=field,
                )
            ),
            options=ClientOptions(),
        )
        assert chat_body["messages"][1] == sent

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
            req_bad_asst,
            stream=False,
            dialect=_ChatDialect.GENERIC_COMPAT,
            profile=ProviderProfile.create(
                ProviderProfileParams(
                    id="local",
                    kind=ProviderKind.OPENAI_COMPATIBLE,
                    base_url="http://127.0.0.1:1/v1",
                )
            ),
            options=ClientOptions(),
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

    # 8. A huge Retry-After (beyond u64, even thousands of digits) saturates instead of crashing.
    u64_max = 2**64 - 1
    assert parse_delay_hint({"retry-after": "9" * 5000}, 1_700_000_000.0) == u64_max
    assert parse_delay_hint({"retry-after-ms": "9" * 5000}, 1_700_000_000.0) == u64_max
    assert parse_delay_hint({"retry-after": "18446744073709551616"}, 1_700_000_000.0) == u64_max
    assert parse_delay_hint({"retry-after-ms": "18446744073709551615"}, 0.0) == u64_max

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
        ProviderKind.OPENAI_COMPATIBLE,
    )
    assert trunc_unary.content == (TextBlock(text="Partial"),)
    assert isinstance(trunc_unary.finish_reason, FinishReasonMaxTokens)

    chat_tr = _ChatStreamTranslator(kind=ProviderKind.OPENAI_COMPATIBLE, model="gpt-6-luna")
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
    chat_tr = _ChatStreamTranslator(kind=ProviderKind.OPENAI_COMPATIBLE, model="gpt-6-luna")
    chat_event = SseEvent(
        event=None,
        data='{"error":{"type":"server_error","message":"upstream boom"}}',
    )
    with pytest.raises(LlmProviderError) as chat_err:
        chat_tr.translate(chat_event)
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
    profile = ProviderProfile.create(ProviderProfileParams(id="tck", kind=ProviderKind.OPENAI))
    egress = HttpEgress(ClientOptions(), profile, None)
    try:
        head = StreamHead(resp, PermitGuard(None), egress._enter(None))
        stream: ChunkStream = egress.iter_sse_stream(head, [], None, _NoChunks())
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

    resource = _fast_resource()
    with pytest.raises(LlmProviderError) as exc_info:
        await cancel_or(token, resource, on_discard=_discard)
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
                chat_a = _chat(provider_a)
                with pytest.raises(LlmProviderError) as exc_info:
                    await chat_a.dispatch(req_a, cancel=token_a)
                assert exc_info.value.kind == "cancelled"
            finally:
                await trigger

        # (b1) asyncio.timeout raises TimeoutError (both with and without CancellationToken).
        for use_token in (False, True):
            provider_b, req_b = await _make_provider()
            tok = CancellationToken() if use_token else None
            async with provider_b:
                dispatching = _chat(provider_b).dispatch(req_b, cancel=tok)
                deadline = asyncio.timeout(0.06)
                with pytest.raises(TimeoutError):
                    async with deadline:
                        await dispatching

        # (b2) asyncio.wait_for raises TimeoutError.
        provider_w, req_w = await _make_provider()
        async with provider_w:
            dispatching = _chat(provider_w).dispatch(req_w, cancel=CancellationToken())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(dispatching, timeout=0.06)

        # (c) asyncio.TaskGroup sibling failure cancels dispatch cleanly without
        # leaking LlmProviderError('request cancelled') into the ExceptionGroup.
        provider_tg, req_tg = await _make_provider()
        async with provider_tg:

            async def _boom() -> None:
                await asyncio.sleep(0.06)
                raise ValueError("sibling failure")

            async def _dispatch_beside_a_failing_sibling() -> None:
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(_chat(provider_tg).dispatch(req_tg, cancel=CancellationToken()))
                    tg.create_task(_boom())

            with pytest.raises(ExceptionGroup) as eg_info:
                await _dispatch_beside_a_failing_sibling()

            sub_excs = eg_info.value.exceptions
            assert len(sub_excs) == 1
            assert isinstance(sub_excs[0], ValueError)
            assert str(sub_excs[0]) == "sibling failure"


async def test_direct_vendor_factories_validate_fail_closed_and_wipe_on_aclose() -> None:
    assert MAX_MODEL_LIST_PAGES == 20

    # Every direct factory constructs a valid provider and wipes its owned secret on aclose().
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
        (system_one("ts-ok"), ProviderKind.SYSTEM_ONE, ProviderAuthMode.API_KEY),
        (
            system_one(base_url="http://127.0.0.1:11434"),
            ProviderKind.SYSTEM_ONE,
            ProviderAuthMode.UNSPECIFIED,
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
        lambda: system_one(),
        lambda: system_one(base_url="https://decisions.example.com"),
        lambda: system_one("ts-key", base_url="http://decisions.example.com"),
        lambda: system_one("ts-key-\n-crlf"),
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

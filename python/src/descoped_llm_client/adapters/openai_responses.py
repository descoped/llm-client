from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, assert_never

import httpx

from descoped_llm_client.adapters._common import (
    as_nonneg_int,
    extract_single_system_text,
    is_openai_context_overflow,
    json_body,
    parse_openai_error,
    parse_openai_models_list,
    tool_input_json,
)
from descoped_llm_client.credential import (
    ApiKeyCredential,
    GcpAdcCredential,
    OauthBearerCredential,
    ProviderCredential,
    _clone_credential,
)
from descoped_llm_client.egress import ChunkStream, HttpEgress, classify_generic_status
from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import (
    CancellationToken,
    ClientOptions,
    LlmProvider,
    coerce_request,
    preflight_check,
)
from descoped_llm_client.schema import is_strict_conformant
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    ContentBlock,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMaxTokens,
    FinishReasonToolUse,
    LlmRequest,
    LlmResponse,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderCapability,
    ProviderKind,
    RedactedThinkingBlock,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    Role,
    SafetyCategoryOther,
    SafetyCategorySafety,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    TokenUsage,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    _loads_strict_json,
)

OPENAI_DEFAULT_BASE_URL: str = "https://api.openai.com"

_DEFAULT_CAPABILITIES: frozenset[ProviderCapability] = frozenset(
    {
        ProviderCapability.BASIC_COMPLETION,
        ProviderCapability.STREAMING,
        ProviderCapability.TOOL_USE,
        ProviderCapability.STRUCTURED_OUTPUTS,
        ProviderCapability.MULTI_TURN_REASONING,
        ProviderCapability.PROMPT_CACHING,
    }
)


class OpenAiResponsesProvider(LlmProvider):
    """OpenAI Responses API (/v1/responses) adapter."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ProviderCredential | None,
        options: ClientOptions | None = None,
    ) -> None:
        if profile.kind is not ProviderKind.OPENAI:
            raise LlmProviderError.configuration(
                "OpenAiResponsesProvider requires ProviderKind.OPENAI"
            )
        if credential is None:
            raise LlmProviderError.configuration("openai provider requires an api_key credential")
        match credential:
            case ApiKeyCredential():
                self._credential: ApiKeyCredential = _clone_credential(credential)
            case OauthBearerCredential() | GcpAdcCredential():
                raise LlmProviderError.configuration(
                    f"openai provider requires api_key credential, got "
                    f"{credential.auth_mode().value}"
                )
            case _:
                assert_never(credential)

        opts = options if options is not None else ClientOptions()
        self._profile = profile
        self._auth_mode = self._credential.auth_mode()
        self._capabilities = (
            opts.capabilities_override
            if opts.capabilities_override is not None
            else _DEFAULT_CAPABILITIES
        )
        try:
            self._egress = HttpEgress(opts)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            self._credential.close()
            raise
        self._closed: bool = False

    def _endpoint_url(self) -> str:
        base = self._profile.base_url or OPENAI_DEFAULT_BASE_URL
        return f"{base}/v1/responses"

    def _models_url(self) -> str:
        base = self._profile.base_url or OPENAI_DEFAULT_BASE_URL
        return f"{base}/v1/models"

    def _auth_headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._credential._expose_key()}"}

    def _headers(self, stream: bool) -> dict[str, str]:
        headers = self._auth_headers()
        headers["content-type"] = "application/json"
        if stream:
            headers["accept"] = "text/event-stream"
        return headers

    def name(self) -> str:
        return self._profile.id

    def kind(self) -> ProviderKind:
        return ProviderKind.OPENAI

    def auth_mode(self) -> ProviderAuthMode:
        return self._auth_mode

    def capabilities(self) -> frozenset[ProviderCapability]:
        return self._capabilities

    def min_output_tokens(self) -> int:
        return 16

    async def dispatch(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> LlmResponse:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration("provider has been closed")
        req = coerce_request(request)
        preflight_check(self, req, False, cancel)
        body = _build_responses_body(req, stream=False)
        url = self._endpoint_url()

        status, headers, raw_body = await self._egress.send_unary_with_retry(
            cancel,
            lambda client: client.build_request(
                "POST", url, headers=self._headers(stream=False), content=json_body(body)
            ),
        )

        if not (200 <= status < 300):
            classified = parse_openai_error(status, raw_body, req.model)
            if isinstance(classified, LlmProviderError):
                raise classified
            raise classify_generic_status(
                status, headers, classified, self._egress.options.max_retry_after
            )

        try:
            val = _loads_strict_json(raw_body)
        except (ValueError, RecursionError) as exc:
            raise LlmProviderError.parse(f"invalid Responses JSON: {exc}") from exc
        if not isinstance(val, dict):
            raise LlmProviderError.parse("invalid Responses JSON: root must be object")
        return _parse_responses_body(val, req.model)

    async def dispatch_stream(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> ChunkStream:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration("provider has been closed")
        req = coerce_request(request)
        preflight_check(self, req, True, cancel)
        body = _build_responses_body(req, stream=True)
        url = self._endpoint_url()

        resp = await self._egress.send_stream_with_retry(
            cancel,
            lambda client: client.build_request(
                "POST", url, headers=self._headers(stream=True), content=json_body(body)
            ),
        )

        status = resp.status_code
        if not (200 <= status < 300):
            headers = httpx.Headers(resp.headers)
            raw_body = await self._egress.read_error_body(resp, cancel)
            classified = parse_openai_error(status, raw_body, req.model)
            if isinstance(classified, LlmProviderError):
                raise classified
            raise classify_generic_status(
                status, headers, classified, self._egress.options.max_retry_after
            )

        initial = [ModelIdChunk(model=req.model)]
        translator = _ResponsesStreamTranslator(model=req.model)
        return self._egress.iter_sse_stream(resp, initial, cancel, translator.translate)

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration("provider has been closed")
        url = self._models_url()
        status, headers, raw_body = await self._egress.send_unary_with_retry(
            cancel,
            lambda client: client.build_request("GET", url, headers=self._auth_headers()),
        )
        if not (200 <= status < 300):
            classified = parse_openai_error(status, raw_body, "")
            if isinstance(classified, LlmProviderError):
                raise classified
            raise classify_generic_status(
                status, headers, classified, self._egress.options.max_retry_after
            )
        return parse_openai_models_list(self, raw_body, include_openrouter_fields=False)

    async def aclose(self) -> None:
        self._closed = True
        try:
            self._credential.close()
        finally:
            await self._egress.aclose()


def _build_responses_body(request: LlmRequest, *, stream: bool) -> dict[str, Any]:
    instructions = extract_single_system_text(request.messages)
    input_items: list[dict[str, Any]] = []

    for msg in request.messages:
        if msg.role is Role.SYSTEM:
            continue
        match msg.role:
            case Role.USER:
                role_str = "user"
                text_part_type = "input_text"
            case Role.ASSISTANT:
                role_str = "assistant"
                text_part_type = "output_text"
            case Role.SYSTEM:
                continue
            case _:
                assert_never(msg.role)

        pending_parts: list[dict[str, Any]] = []

        def _flush_parts(
            parts: list[dict[str, Any]] = pending_parts,
            role: str = role_str,
        ) -> None:
            if parts:
                input_items.append({"type": "message", "role": role, "content": list(parts)})
                parts.clear()

        for block in msg.content:
            match block:
                case TextBlock(text=text):
                    pending_parts.append({"type": text_part_type, "text": text})
                case ToolUseBlock(id=id_, name=name, input=inp):
                    _flush_parts()
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": id_,
                            "name": name,
                            "arguments": tool_input_json(inp),
                        }
                    )
                case ToolResultBlock(tool_use_id=tid, output=output, is_error=is_error):
                    _flush_parts()
                    wire_out = (
                        json.dumps({"error": output}, ensure_ascii=False) if is_error else output
                    )
                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": tid,
                            "output": wire_out,
                        }
                    )
                case ThinkingBlock(text=text, encrypted=encrypted):
                    _flush_parts()
                    item: dict[str, Any] = {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": text}] if text else [],
                    }
                    if encrypted is not None:
                        item["encrypted_content"] = encrypted
                    input_items.append(item)
                case RedactedThinkingBlock():
                    pass
                case _:
                    assert_never(block)
        _flush_parts()

    body: dict[str, Any] = {
        "model": request.model,
        "input": input_items,
        "max_output_tokens": request.max_tokens,
        "store": False,
        "stream": stream,
    }
    if instructions is not None:
        body["instructions"] = instructions
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
                "strict": is_strict_conformant(t.input_schema),
            }
            for t in request.tools
        ]
    if request.tool_choice is not None:
        tc = request.tool_choice
        match tc:
            case ToolChoiceAuto():
                body["tool_choice"] = "auto"
            case ToolChoiceNone():
                body["tool_choice"] = "none"
            case ToolChoiceRequired():
                body["tool_choice"] = "required"
            case ToolChoiceTool(name=name):
                body["tool_choice"] = {"type": "function", "name": name}
            case _:
                assert_never(tc)
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
            pass
        case ResponseFormatJsonSchema(name=name, schema=schema):
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": name,
                    "schema": schema,
                    "strict": True,
                }
            }
        case _:
            assert_never(rf)
    if request.sampling.temperature is not None:
        body["temperature"] = request.sampling.temperature
    if request.sampling.top_p is not None:
        body["top_p"] = request.sampling.top_p
    if request.reasoning is not None:
        body["reasoning"] = {"effort": request.reasoning.value}
    return body


def _parse_responses_usage(usage_val: Any) -> TokenUsage:
    if not isinstance(usage_val, dict):
        return TokenUsage()
    # OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
    input_tokens = as_nonneg_int(usage_val.get("input_tokens"))
    output_tokens = as_nonneg_int(usage_val.get("output_tokens"))
    details = usage_val.get("input_tokens_details")
    cached_tokens = as_nonneg_int(details.get("cached_tokens")) if isinstance(details, dict) else 0
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


def _map_incomplete_reason(reason: Any) -> FinishReason:
    if reason is None or reason == "max_output_tokens":
        return FinishReasonMaxTokens()
    if reason == "content_filter":
        return FinishReasonFiltered(reason=SafetyCategorySafety())
    if isinstance(reason, str) and reason:
        return FinishReasonFiltered(reason=SafetyCategoryOther(reason=reason))
    return FinishReasonMaxTokens()


def _parse_responses_body(val: dict[str, Any], fallback_model: str) -> LlmResponse:
    content: list[ContentBlock] = []
    saw_refusal = False
    saw_tool_call = False
    is_incomplete = val.get("status") == "incomplete"

    outputs = val.get("output")
    if isinstance(outputs, list):
        for item in outputs:
            if not isinstance(item, dict):
                continue
            ty = item.get("type")
            if ty == "message":
                parts = item.get("content")
                if isinstance(parts, list):
                    for p in parts:
                        if not isinstance(p, dict):
                            continue
                        pty = p.get("type")
                        if pty == "output_text":
                            t = p.get("text")
                            if isinstance(t, str) and t:
                                content.append(TextBlock(text=t))
                        elif pty == "refusal":
                            saw_refusal = True
                            t = p.get("refusal")
                            if isinstance(t, str) and t:
                                content.append(TextBlock(text=t))
            elif ty == "reasoning":
                summary = item.get("summary")
                if isinstance(summary, list):
                    summary_text = "\n".join(
                        s["text"]
                        for s in summary
                        if isinstance(s, dict) and isinstance(s.get("text"), str)
                    )
                else:
                    summary_text = ""
                raw_enc = item.get("encrypted_content")
                encrypted = raw_enc if isinstance(raw_enc, str) and raw_enc else None
                if summary_text or encrypted is not None:
                    content.append(
                        ThinkingBlock(text=summary_text, signature=None, encrypted=encrypted)
                    )
            elif ty == "function_call":
                if item.get("status") == "incomplete":
                    continue
                raw_call_id = item.get("call_id")
                raw_id = item.get("id")
                call_id = (
                    raw_call_id
                    if isinstance(raw_call_id, str)
                    else (raw_id if isinstance(raw_id, str) else "")
                )
                raw_name = item.get("name")
                name = raw_name if isinstance(raw_name, str) else ""
                raw_args = item.get("arguments")
                args_str = raw_args if isinstance(raw_args, str) else ""
                if not args_str:
                    if is_incomplete:
                        continue
                    inp: dict[str, Any] = {}
                else:
                    try:
                        parsed = _loads_strict_json(args_str)
                    except (ValueError, RecursionError) as exc:
                        if is_incomplete:
                            continue
                        raise LlmProviderError.parse(
                            f"invalid OpenAI function_call arguments JSON: {exc}"
                        ) from exc
                    if not isinstance(parsed, dict):
                        if is_incomplete:
                            continue
                        raise LlmProviderError.parse(
                            "OpenAI function_call arguments must be a JSON object"
                        )
                    inp = parsed
                saw_tool_call = True
                content.append(ToolUseBlock(id=call_id, name=name, input=inp, signature=None))
            elif ty == "refusal":
                saw_refusal = True
                t = item.get("refusal")
                if isinstance(t, str) and t:
                    content.append(TextBlock(text=t))

    finish_reason: FinishReason
    if saw_refusal:
        finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
    elif is_incomplete:
        inc = val.get("incomplete_details")
        reason = inc.get("reason") if isinstance(inc, dict) else None
        finish_reason = _map_incomplete_reason(reason)
    elif saw_tool_call:
        finish_reason = FinishReasonToolUse()
    else:
        finish_reason = FinishReasonEndTurn()

    raw_model = val.get("model")
    model_id = raw_model if isinstance(raw_model, str) and raw_model else fallback_model

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=_parse_responses_usage(val.get("usage")),
        model_id=model_id,
        upstream_route=None,
    )


@dataclass(slots=True)
class _PendingCall:
    """A function_call item held until response.output_item.done, so an incomplete call is
    dropped as unary drops it (spec §7)."""

    id: str
    name: str
    deltas: list[str] = field(default_factory=list)

    def args_complete(self) -> bool:
        """Whether the arguments are empty or a whole JSON object, as the aggregator requires."""
        args = "".join(self.deltas)
        if not args:
            return True
        try:
            return isinstance(_loads_strict_json(args), dict)
        except (ValueError, RecursionError):
            return False

    def chunks(self, *, stop: bool) -> list[StreamingChunk]:
        """The call's tool_use_start and argument deltas, then tool_use_stop when stop."""
        out: list[StreamingChunk] = [ToolUseStartChunk(id=self.id, name=self.name)]
        out.extend(ToolUseDeltaChunk(partial_args=d) for d in self.deltas)
        if stop:
            out.append(ToolUseStopChunk())
        return out


class _ResponsesStreamTranslator:
    def __init__(self, *, model: str) -> None:
        self._model = model
        self._open_items: dict[int, str] = {}
        self._pending_calls: dict[int, _PendingCall] = {}
        self._saw_refusal: bool = False
        self._saw_tool_call: bool = False

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        if not data:
            return []
        try:
            val = _loads_strict_json(data)
        except (ValueError, RecursionError) as exc:
            raise LlmProviderError.parse(f"invalid Responses SSE JSON: {exc}") from exc
        if not isinstance(val, dict):
            return []

        raw_type = val.get("type")
        event_name = (
            ev.event if ev.event is not None else (raw_type if isinstance(raw_type, str) else None)
        )
        if not event_name:
            return []

        chunks: list[StreamingChunk] = []
        if event_name == "error":
            err_obj = val.get("error")
            err_dict = err_obj if isinstance(err_obj, dict) else val
            raw_code = err_dict.get("code")
            code = raw_code if isinstance(raw_code, str) else None
            raw_ty = err_dict.get("type")
            err_ty = raw_ty if isinstance(raw_ty, str) and raw_ty != "error" else None
            raw_msg = err_dict.get("message")
            message = raw_msg if isinstance(raw_msg, str) else "upstream stream error"
            raw_status = err_dict.get("status")
            status = (
                raw_status
                if isinstance(raw_status, int) and not isinstance(raw_status, bool)
                else None
            )
            if is_openai_context_overflow(code, err_ty, message):
                raise LlmProviderError.context_exceeded(model=self._model)
            if code == "rate_limit_exceeded" or err_ty == "rate_limit_error" or status == 429:
                raise LlmProviderError.rate_limited()
            if err_ty in ("server_error", "overloaded_error") or (
                status is not None and 500 <= status <= 599
            ):
                raise LlmProviderError.transient(
                    status=status if status is not None else 500,
                    detail=message,
                )
            formatted = f"{code}: {message}" if code else message
            raise LlmProviderError.status_error(
                status=status if status is not None else 400,
                message=formatted,
            )
        if event_name == "response.created":
            resp = val.get("response")
            if isinstance(resp, dict):
                m = resp.get("model")
                if isinstance(m, str) and m:
                    chunks.append(ModelIdChunk(model=m))
        elif event_name == "response.output_item.added":
            idx = as_nonneg_int(val.get("output_index"))
            item = val.get("item")
            if isinstance(item, dict):
                ty = item.get("type")
                ty_str = ty if isinstance(ty, str) else ""
                self._open_items[idx] = ty_str
                if ty_str == "function_call":
                    raw_cid = item.get("call_id") or item.get("id")
                    call_id = (
                        raw_cid
                        if isinstance(raw_cid, str) and raw_cid
                        else f"openai-call:{uuid.uuid4()}"
                    )
                    raw_name = item.get("name")
                    name = raw_name if isinstance(raw_name, str) else ""
                    self._pending_calls[idx] = _PendingCall(id=call_id, name=name)
        elif event_name == "response.output_item.done":
            idx = as_nonneg_int(val.get("output_index"))
            ty_str = self._open_items.pop(idx, None)
            item = val.get("item")
            if ty_str == "function_call":
                item_status = item.get("status") if isinstance(item, dict) else None
                call = self._pending_calls.pop(idx, None)
                if call is not None and item_status != "incomplete":
                    if call.args_complete():
                        self._saw_tool_call = True
                        chunks.extend(call.chunks(stop=True))
                    else:
                        # Truncated arguments: held to the terminal event, which drops the call
                        # on an incomplete response.
                        self._pending_calls[idx] = call
            elif ty_str == "reasoning" and isinstance(item, dict):
                enc = item.get("encrypted_content")
                if isinstance(enc, str) and enc:
                    chunks.append(ThinkingEncryptedChunk(encrypted=enc))
        elif event_name == "response.output_text.delta":
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                chunks.append(TextDeltaChunk(text=delta))
        elif event_name == "response.refusal.delta":
            self._saw_refusal = True
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                chunks.append(TextDeltaChunk(text=delta))
        elif event_name == "response.function_call_arguments.delta":
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                pending = self._pending_calls.get(as_nonneg_int(val.get("output_index")))
                if pending is not None:
                    pending.deltas.append(delta)
                else:
                    # No open call: the aggregator refuses the stray delta.
                    chunks.append(ToolUseDeltaChunk(partial_args=delta))
        elif event_name == "response.reasoning_summary_text.delta":
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                chunks.append(ThinkingDeltaChunk(text=delta))
        elif event_name in ("response.completed", "response.incomplete", "response.failed"):
            resp_obj = val.get("response")
            resp = resp_obj if isinstance(resp_obj, dict) else val
            m = resp.get("model")
            if isinstance(m, str) and m:
                chunks.append(ModelIdChunk(model=m))
            status = resp.get("status")
            incomplete = status == "incomplete" or event_name == "response.incomplete"
            # A call never finished is dropped on an incomplete response, as unary drops it;
            # otherwise it stays open so the aggregator fails closed.
            for call in self._pending_calls.values():
                if not incomplete:
                    chunks.extend(call.chunks(stop=False))
            self._pending_calls.clear()
            finish_reason: FinishReason
            if self._saw_refusal:
                finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
            elif incomplete:
                inc = resp.get("incomplete_details")
                reason = inc.get("reason") if isinstance(inc, dict) else None
                finish_reason = _map_incomplete_reason(reason)
            elif self._saw_tool_call and status == "completed":
                finish_reason = FinishReasonToolUse()
            elif event_name == "response.failed":
                finish_reason = FinishReasonFiltered(
                    reason=SafetyCategoryOther(reason="response.failed")
                )
            else:
                finish_reason = FinishReasonEndTurn()
            usage_val = resp.get("usage")
            usage = _parse_responses_usage(usage_val) if usage_val is not None else None
            chunks.append(MessageDeltaChunk(finish_reason=finish_reason, usage=usage))
        return chunks

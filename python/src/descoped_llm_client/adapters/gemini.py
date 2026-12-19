from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any, assert_never
from urllib.parse import quote

from descoped_llm_client.adapters._common import (
    as_token_count,
    as_token_count_or_none,
    classify_generic_status,
    encode_path_segment,
    extract_single_system_text,
    is_well_formed,
    json_body,
    json_in_string,
    sum_token_counts,
)
from descoped_llm_client.credential import (
    ApiKeyCredential,
    GcpAdcCredential,
    OauthBearerCredential,
    ProviderCredential,
    _clone_credential,
)
from descoped_llm_client.egress import CallSpec, ChunkStream, ErrorResponse, HttpEgress
from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import (
    MAX_MODEL_LIST_PAGES,
    CancellationToken,
    ClientOptions,
    LlmProvider,
    coerce_request,
    preflight_check,
)
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    Base64Source,
    ContentBlock,
    DocumentBlock,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMaxTokens,
    FinishReasonToolUse,
    ImageBlock,
    LlmRequest,
    LlmResponse,
    MediaSource,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderCapability,
    ProviderKind,
    ReasoningEffort,
    RedactedThinkingBlock,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    Role,
    SafetyCategoryBlocklist,
    SafetyCategoryMalformedToolCall,
    SafetyCategoryOther,
    SafetyCategoryProhibitedContent,
    SafetyCategoryRecitation,
    SafetyCategorySafety,
    SafetyCategorySensitivePii,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingSignatureChunk,
    TokenUsage,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseSignatureChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    UrlSource,
    _loads_strict_json,
)

GEMINI_DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com"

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


class GeminiProvider(LlmProvider):
    """Google Gemini Developer API and Vertex AI adapter."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ProviderCredential | None,
        options: ClientOptions | None = None,
    ) -> None:
        if profile.kind is not ProviderKind.GEMINI:
            raise LlmProviderError.configuration("GeminiProvider requires ProviderKind.GEMINI")
        if credential is None:
            raise LlmProviderError.configuration("gemini provider requires a credential")
        cloned: ProviderCredential
        match credential:
            case ApiKeyCredential() | OauthBearerCredential():
                cloned = _clone_credential(credential)
            case GcpAdcCredential():
                cloned_gcp = _clone_credential(credential)
                if cloned_gcp._access_token_buf is None:
                    cloned_gcp.close()
                    raise LlmProviderError.configuration(
                        "gcp_adc credential requires an access_token"
                    )
                cloned = cloned_gcp
            case _:
                assert_never(credential)

        opts = options if options is not None else ClientOptions()
        self._profile = profile
        self._credential: ProviderCredential = cloned
        self._auth_mode = cloned.auth_mode()
        self._capabilities = (
            opts.capabilities_override
            if opts.capabilities_override is not None
            else _DEFAULT_CAPABILITIES
        )
        try:
            self._egress = HttpEgress(opts, profile)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            cloned.close()
            raise
        self._closed: bool = False

    def _endpoint_url(self, model: str, *, stream: bool) -> str:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        encoded_model = encode_path_segment(model)
        cred = self._credential
        match cred:
            case GcpAdcCredential(project=project, location=location):
                default_base = (
                    "https://aiplatform.googleapis.com"
                    if location == "global"
                    else f"https://{location}-aiplatform.googleapis.com"
                )
                base = self._profile.base_url or default_base
                return (
                    f"{base}/v1/projects/{project}/locations/{location}"
                    f"/publishers/google/models/{encoded_model}:{action}"
                )
            case ApiKeyCredential() | OauthBearerCredential():
                base = self._profile.base_url or GEMINI_DEFAULT_BASE_URL
                return f"{base}/v1beta/models/{encoded_model}:{action}"
            case _:
                assert_never(cred)

    def _models_url(self, page_token: str | None) -> str:
        base = self._profile.base_url or GEMINI_DEFAULT_BASE_URL
        if page_token is not None:
            return f"{base}/v1beta/models?pageSize=1000&pageToken={quote(page_token, safe='')}"
        return f"{base}/v1beta/models?pageSize=1000"

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        cred = self._credential
        match cred:
            case ApiKeyCredential():
                headers["x-goog-api-key"] = cred._expose_key()
            case OauthBearerCredential():
                headers["authorization"] = f"Bearer {cred._expose_token()}"
            case GcpAdcCredential():
                tok = cred._expose_access_token()
                if tok is None:
                    raise LlmProviderError.configuration(
                        "gcp_adc credential requires an access_token"
                    )
                headers["authorization"] = f"Bearer {tok}"
            case _:
                assert_never(cred)
        return headers

    def _headers(self, *, stream: bool) -> dict[str, str]:
        headers = self._auth_headers()
        headers["content-type"] = "application/json"
        if stream:
            headers["accept"] = "text/event-stream"
        return headers

    def name(self) -> str:
        return self._profile.id

    def kind(self) -> ProviderKind:
        return ProviderKind.GEMINI

    def auth_mode(self) -> ProviderAuthMode:
        return self._auth_mode

    def capabilities(self) -> frozenset[ProviderCapability]:
        return self._capabilities

    def min_output_tokens(self) -> int:
        return 1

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
        body = _build_gemini_body(req)
        url = self._endpoint_url(req.model, stream=False)

        model = req.model

        def parse(raw_body: bytes) -> LlmResponse:
            try:
                val = _loads_strict_json(raw_body)
            except (ValueError, RecursionError) as exc:
                raise LlmProviderError.parse(f"invalid Gemini JSON: {exc}") from exc
            if not isinstance(val, dict):
                raise LlmProviderError.parse("invalid Gemini JSON: root must be object")
            return _parse_gemini_body(val, model)

        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(model),
            lambda client: client.build_request(
                "POST", url, headers=self._headers(stream=False), content=json_body(body)
            ),
            lambda resp: _classify_gemini_error(resp, model),
            parse,
            lambda response: response.usage,
        )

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
        body = _build_gemini_body(req)
        url = self._endpoint_url(req.model, stream=True)

        head = await self._egress.stream(
            cancel,
            CallSpec.dispatch_stream(req.model),
            lambda client: client.build_request(
                "POST", url, headers=self._headers(stream=True), content=json_body(body)
            ),
            lambda resp: _classify_gemini_error(resp, req.model),
        )

        initial = [ModelIdChunk(model=req.model)]
        model = req.model
        return self._egress.iter_sse_stream(
            head, initial, cancel, lambda ev: _translate_gemini_sse(ev, model)
        )

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration("provider has been closed")
        if isinstance(self._credential, GcpAdcCredential):
            raise LlmProviderError.configuration(
                "list_models is not supported for Gemini Vertex (gcp_adc)"
            )

        models: list[ModelInfo] = []
        seen_tokens: set[str] = set()
        page_token: str | None = None
        call = CallSpec.list_models()

        for page in range(1, MAX_MODEL_LIST_PAGES + 1):
            url = self._models_url(page_token)
            val = await self._egress.unary(
                cancel,
                call,
                lambda client, _url=url: client.build_request(
                    "GET", _url, headers=self._auth_headers()
                ),
                lambda resp: _classify_gemini_error(resp, ""),
                _parse_models_page,
                lambda _page: None,
            )
            if not isinstance(val, dict):
                raise LlmProviderError.parse("Gemini models response missing 'models' array")
            items = val.get("models")
            if not isinstance(items, list):
                raise LlmProviderError.parse("Gemini models response missing 'models' array")

            for item in items:
                if not isinstance(item, dict):
                    raise LlmProviderError.parse("Gemini models entry must be an object")
                raw_name = item.get("name")
                if not isinstance(raw_name, str) or not raw_name:
                    raise LlmProviderError.parse("Gemini models entry missing non-empty 'name'")
                model_id = raw_name.removeprefix("models/")
                if not model_id:
                    raise LlmProviderError.parse("Gemini models entry 'name' resolves to empty id")
                raw_dn = item.get("displayName")
                display_name = raw_dn if isinstance(raw_dn, str) and raw_dn else None
                models.append(
                    ModelInfo(
                        id=model_id,
                        display_name=display_name,
                        context_window=as_token_count_or_none(item.get("inputTokenLimit")),
                        max_output=as_token_count_or_none(item.get("outputTokenLimit")),
                    )
                )

            raw_next = val.get("nextPageToken")
            next_token = raw_next if isinstance(raw_next, str) and raw_next else None
            if next_token is None:
                return models
            if not is_well_formed(next_token):
                raise LlmProviderError.parse(
                    "Gemini models list nextPageToken is not well-formed Unicode"
                )
            if next_token in seen_tokens:
                raise LlmProviderError.parse("Gemini models list repeated nextPageToken")
            seen_tokens.add(next_token)
            if page >= MAX_MODEL_LIST_PAGES:
                raise LlmProviderError.parse(
                    f"Gemini models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
                )
            page_token = next_token

        raise LlmProviderError.parse(
            f"Gemini models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
        )

    async def aclose(self) -> None:
        self._closed = True
        try:
            self._credential.close()
        finally:
            await self._egress.aclose()


def _is_minted_gemini_id(id_: str) -> bool:
    """A minted id is ``gemini:<name>:<uuid>``.

    The name may itself contain colons and a UUID never does, so the UUID is the text after
    the last colon.
    """
    if not id_.startswith("gemini:"):
        return False
    name, sep, tail = id_.removeprefix("gemini:").rpartition(":")
    if not sep or not name:
        return False
    try:
        uuid.UUID(tail)
    except ValueError:
        return False
    return True


def _outbound_call_id(id_: str) -> str | None:
    if not id_ or _is_minted_gemini_id(id_):
        return None
    return id_


def _media_part(source: MediaSource, url_type: str | None = None) -> dict[str, Any]:
    """One part; ``url_type`` is the media type sent with a URL, when the block tells it."""
    match source:
        case Base64Source(media_type=media_type, data=data):
            return {"inlineData": {"mimeType": media_type, "data": data}}
        case UrlSource(url=url):
            file = {"fileUri": url}
            if url_type is not None:
                file["mimeType"] = url_type
            return {"fileData": file}
        case _:
            assert_never(source)


def _build_gemini_body(request: LlmRequest) -> dict[str, Any]:
    system_text = extract_single_system_text(request.messages)

    id_to_name: dict[str, str] = {}
    for msg in request.messages:
        for block in msg.content:
            if isinstance(block, ToolUseBlock):
                id_to_name[block.id] = block.name

    contents: list[dict[str, Any]] = []
    for msg in request.messages:
        if msg.role is Role.SYSTEM:
            continue
        match msg.role:
            case Role.USER:
                role = "user"
            case Role.ASSISTANT:
                role = "model"
            case Role.SYSTEM:
                continue
            case _:
                assert_never(msg.role)

        parts: list[dict[str, Any]] = []
        for block in msg.content:
            match block:
                case TextBlock(text=text):
                    parts.append({"text": text})
                case ImageBlock(source=source):
                    parts.append(_media_part(source))
                case DocumentBlock(source=source):
                    parts.append(_media_part(source, "application/pdf"))
                case ThinkingBlock(text=text, signature=sig):
                    p: dict[str, Any] = {"thought": True, "text": text}
                    if sig:
                        p["thoughtSignature"] = sig
                    parts.append(p)
                case ToolUseBlock(id=id_, name=name, input=inp, signature=sig):
                    fc: dict[str, Any] = {}
                    real_id = _outbound_call_id(id_)
                    if real_id is not None:
                        fc["id"] = real_id
                    fc["name"] = name
                    fc["args"] = inp
                    p = {"functionCall": fc}
                    if sig:
                        p["thoughtSignature"] = sig
                    parts.append(p)
                case ToolResultBlock(tool_use_id=tid, output=output, is_error=is_error):
                    tool_name = id_to_name.get(tid)
                    if tool_name is None:
                        raise LlmProviderError.internal(
                            f"unknown tool_use_id '{tid}' in tool_result"
                        )
                    fr: dict[str, Any] = {}
                    real_id = _outbound_call_id(tid)
                    if real_id is not None:
                        fr["id"] = real_id
                    fr["name"] = tool_name
                    fr["response"] = (
                        {"name": tool_name, "error": output}
                        if is_error
                        else {"name": tool_name, "content": output}
                    )
                    parts.append({"functionResponse": fr})
                case RedactedThinkingBlock():
                    pass
                case _:
                    assert_never(block)
        contents.append({"role": role, "parts": parts})

    gen_cfg: dict[str, Any] = {"maxOutputTokens": request.max_tokens}
    if request.sampling.temperature is not None:
        gen_cfg["temperature"] = request.sampling.temperature
    if request.sampling.top_p is not None:
        gen_cfg["topP"] = request.sampling.top_p
    if request.sampling.top_k is not None:
        gen_cfg["topK"] = request.sampling.top_k
    if request.reasoning is not None:
        effort = request.reasoning
        match effort:
            case ReasoningEffort.NONE:
                # Refused pre-flight (spec §2.5 step 8): no Gemini level turns thinking off.
                raise LlmProviderError.configuration(
                    "reasoning none is not supported by Gemini: "
                    "thinkingLevel cannot turn thinking off"
                )
            case ReasoningEffort.MINIMAL:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingLevel": "MINIMAL"}
            case ReasoningEffort.LOW:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingLevel": "LOW"}
            case ReasoningEffort.MEDIUM:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingLevel": "MEDIUM"}
            case ReasoningEffort.HIGH:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingLevel": "HIGH"}
            case ReasoningEffort.XHIGH:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingLevel": "XHIGH"}
            case ReasoningEffort.MAX:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingLevel": "MAX"}
            case _:
                assert_never(effort)
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
            pass
        case ResponseFormatJsonSchema(schema=schema):
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseJsonSchema"] = schema
        case _:
            assert_never(rf)

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if system_text is not None:
        body["systemInstruction"] = {"parts": [{"text": system_text}]}
    if request.tools:
        body["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parametersJsonSchema": t.input_schema,
                    }
                    for t in request.tools
                ]
            }
        ]
    if request.tool_choice is not None:
        tc = request.tool_choice
        match tc:
            case ToolChoiceAuto():
                cfg: dict[str, Any] = {"mode": "AUTO"}
            case ToolChoiceNone():
                cfg = {"mode": "NONE"}
            case ToolChoiceRequired():
                cfg = {"mode": "ANY"}
            case ToolChoiceTool(name=name):
                cfg = {"mode": "ANY", "allowedFunctionNames": [name]}
            case _:
                assert_never(tc)
        body["toolConfig"] = {"functionCallingConfig": cfg}
    return body


def _map_gemini_finish_reason(raw: Any) -> FinishReason:
    if raw is None or raw == "STOP":
        return FinishReasonEndTurn()
    if raw == "MAX_TOKENS":
        return FinishReasonMaxTokens()
    if raw == "SAFETY":
        return FinishReasonFiltered(reason=SafetyCategorySafety())
    if raw == "RECITATION":
        return FinishReasonFiltered(reason=SafetyCategoryRecitation())
    if raw == "BLOCKLIST":
        return FinishReasonFiltered(reason=SafetyCategoryBlocklist())
    if raw == "PROHIBITED_CONTENT":
        return FinishReasonFiltered(reason=SafetyCategoryProhibitedContent())
    if raw == "SPII":
        return FinishReasonFiltered(reason=SafetyCategorySensitivePii())
    if raw == "MALFORMED_FUNCTION_CALL":
        return FinishReasonFiltered(reason=SafetyCategoryMalformedToolCall())
    if isinstance(raw, str):
        return FinishReasonFiltered(reason=SafetyCategoryOther(reason=raw))
    return FinishReasonEndTurn()


def _parse_gemini_usage(usage_val: Any) -> TokenUsage:
    if not isinstance(usage_val, dict):
        return TokenUsage()
    input_tokens = as_token_count(usage_val.get("promptTokenCount"))
    cand = as_token_count(usage_val.get("candidatesTokenCount"))
    thoughts = as_token_count(usage_val.get("thoughtsTokenCount"))
    cached_tokens = as_token_count(usage_val.get("cachedContentTokenCount"))
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=sum_token_counts(cand, thoughts),
        cached_tokens=cached_tokens,
    )


def _parse_gemini_body(val: dict[str, Any], fallback_model: str) -> LlmResponse:
    raw_mv = val.get("modelVersion")
    model_id = raw_mv if isinstance(raw_mv, str) and raw_mv else fallback_model
    usage = _parse_gemini_usage(val.get("usageMetadata"))

    candidates = val.get("candidates")
    cand = (
        candidates[0]
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict)
        else None
    )
    if cand is None:
        pf = val.get("promptFeedback")
        block_reason = pf.get("blockReason") if isinstance(pf, dict) else None
        finish_reason = (
            _map_gemini_finish_reason(block_reason)
            if isinstance(block_reason, str)
            else FinishReasonEndTurn()
        )
        return LlmResponse(
            content=(),
            finish_reason=finish_reason,
            usage=usage,
            model_id=model_id,
            upstream_route=None,
        )

    content: list[ContentBlock] = []
    saw_tool_call = False
    cand_content = cand.get("content")
    parts = cand_content.get("parts") if isinstance(cand_content, dict) else None
    if isinstance(parts, list):
        for p in parts:
            if not isinstance(p, dict):
                continue
            raw_sig = p.get("thoughtSignature")
            sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
            if p.get("thought") is True:
                raw_t = p.get("text")
                text = raw_t if isinstance(raw_t, str) else ""
                if text or sig is not None:
                    content.append(ThinkingBlock(text=text, signature=sig, encrypted=None))
            elif isinstance(p.get("functionCall"), dict):
                saw_tool_call = True
                fc = p["functionCall"]
                raw_name = fc.get("name")
                name = raw_name if isinstance(raw_name, str) else ""
                raw_id = fc.get("id")
                call_id = (
                    raw_id
                    if isinstance(raw_id, str) and raw_id
                    else f"gemini:{name}:{uuid.uuid4()}"
                )
                raw_args = fc.get("args")
                if raw_args is None:
                    inp: dict[str, Any] = {}
                elif isinstance(raw_args, dict):
                    inp = dict(raw_args)
                else:
                    raise LlmProviderError.parse("Gemini functionCall.args must be a JSON object")
                content.append(ToolUseBlock(id=call_id, name=name, input=inp, signature=sig))
            else:
                raw_t = p.get("text")
                if isinstance(raw_t, str) and raw_t:
                    content.append(TextBlock(text=raw_t))

    finish_reason = _map_gemini_finish_reason(cand.get("finishReason"))
    if saw_tool_call and isinstance(finish_reason, FinishReasonEndTurn):
        finish_reason = FinishReasonToolUse()

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=usage,
        model_id=model_id,
        upstream_route=None,
    )


def _translate_gemini_sse(ev: SseEvent, model: str) -> list[StreamingChunk]:
    data = ev.data.strip()
    if not data:
        return []
    try:
        val = _loads_strict_json(data)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid Gemini SSE JSON: {exc}") from exc
    if not isinstance(val, dict):
        return []

    # An error after the 2xx head ends the stream as that body would end a non-2xx response whose
    # status is its code (spec §7), without a delay hint; nothing is retried.
    err = val.get("error")
    if isinstance(err, dict):
        code = err.get("code")
        status = (
            code
            if isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599
            else 500
        )
        raise _classify_gemini_error(
            ErrorResponse(status, data.encode("utf-8"), None, ProviderKind.GEMINI), model
        )

    chunks: list[StreamingChunk] = []
    mv = val.get("modelVersion")
    if isinstance(mv, str) and mv:
        chunks.append(ModelIdChunk(model=mv))

    finish_reason: FinishReason | None = None
    candidates = val.get("candidates")
    cand = (
        candidates[0]
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict)
        else None
    )
    if cand is not None:
        cand_content = cand.get("content")
        parts = cand_content.get("parts") if isinstance(cand_content, dict) else None
        if isinstance(parts, list):
            for p in parts:
                if not isinstance(p, dict):
                    continue
                raw_sig = p.get("thoughtSignature")
                sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
                if p.get("thought") is True:
                    t = p.get("text")
                    if isinstance(t, str) and t:
                        chunks.append(ThinkingDeltaChunk(text=t))
                    if sig is not None:
                        chunks.append(ThinkingSignatureChunk(signature=sig))
                elif isinstance(p.get("functionCall"), dict):
                    fc = p["functionCall"]
                    raw_name = fc.get("name")
                    name = raw_name if isinstance(raw_name, str) else ""
                    raw_id = fc.get("id")
                    call_id = (
                        raw_id
                        if isinstance(raw_id, str) and raw_id
                        else f"gemini:{name}:{uuid.uuid4()}"
                    )
                    raw_args = fc.get("args")
                    args_str = "{}" if raw_args is None else json_in_string(raw_args)
                    chunks.append(ToolUseStartChunk(id=call_id, name=name))
                    chunks.append(ToolUseDeltaChunk(partial_args=args_str))
                    if sig is not None:
                        chunks.append(ToolUseSignatureChunk(signature=sig))
                    chunks.append(ToolUseStopChunk())
                else:
                    t = p.get("text")
                    if isinstance(t, str) and t:
                        chunks.append(TextDeltaChunk(text=t))

        raw_fr = cand.get("finishReason")
        if isinstance(raw_fr, str):
            finish_reason = _map_gemini_finish_reason(raw_fr)
    else:
        pf = val.get("promptFeedback")
        block_reason = pf.get("blockReason") if isinstance(pf, dict) else None
        if isinstance(block_reason, str) and block_reason:
            finish_reason = _map_gemini_finish_reason(block_reason)

    usage_val = val.get("usageMetadata")
    usage = _parse_gemini_usage(usage_val) if usage_val is not None else None
    if finish_reason is not None or usage is not None:
        chunks.append(MessageDeltaChunk(finish_reason=finish_reason, usage=usage))
    return chunks


def _parse_models_page(raw_body: bytes) -> object:
    try:
        return _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid Gemini models JSON: {exc}") from exc


def _classify_gemini_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    raw = resp.body.decode("utf-8", errors="replace")
    try:
        val = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        val = None
    if isinstance(val, dict) and isinstance(val.get("error"), dict):
        err = val["error"]
        raw_status = err.get("status")
        err_status = raw_status if isinstance(raw_status, str) else ""
        raw_msg = err.get("message")
        msg = raw_msg if isinstance(raw_msg, str) else raw
        lower = msg.lower()
        if (
            resp.status == 400
            and err_status == "INVALID_ARGUMENT"
            and "input token count" in lower
            and "exceeds the maximum number of tokens" in lower
        ):
            return LlmProviderError.context_exceeded(model=model)
        formatted = f"{err_status}: {msg}" if err_status else msg
        return classify_generic_status(resp, formatted)
    return classify_generic_status(resp, raw)

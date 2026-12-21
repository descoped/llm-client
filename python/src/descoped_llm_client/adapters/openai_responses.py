from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any, assert_never

from descoped_llm_client.adapters._common import (
    DEFAULT_DOCUMENT_NAME,
    TextBlocks,
    as_nonneg_int,
    as_token_count,
    citation_span,
    citations_in,
    classify_generic_status,
    extract_single_system_text,
    is_openai_context_overflow,
    is_openai_quota_code,
    json_body,
    json_in_string,
    mcp_token,
    media_url,
    non_empty_str,
    parse_openai_error,
    parse_openai_models_list,
    set_options,
    tool_result_output,
    url_citation,
    wire_domains,
    wire_location,
)
from descoped_llm_client.adapters._embeddings import (
    EmbeddingConnection,
    HttpEmbedder,
    openai_body,
    openai_text_too_long,
)
from descoped_llm_client.adapters._images import (
    HttpImageGenerator,
    ImageConnection,
    refused_prompt,
)
from descoped_llm_client.adapters._images import openai_body as openai_image_body
from descoped_llm_client.adapters._provider_options import with_options
from descoped_llm_client.adapters._transcription import (
    HttpTranscriber,
    TranscriptionConnection,
)
from descoped_llm_client.adapters._transcription import openai_body as openai_transcription_body
from descoped_llm_client.adapters.openai_chat import (
    parse_openai_embeddings,
    parse_openai_images,
    parse_openai_transcript,
)
from descoped_llm_client.credential import (
    ApiKeyCredential,
    GcpAdcCredential,
    OauthBearerCredential,
    ProviderCredential,
    _clone_credential,
)
from descoped_llm_client.egress import CallSpec, ChunkStream, ErrorResponse, HttpEgress
from descoped_llm_client.error import LlmProviderError, RateLimitReason
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import (
    OPENAI_COMPUTER_CALL,
    CancellationToken,
    ClientOptions,
    Embedder,
    ImageGenerator,
    LlmProvider,
    Transcriber,
    coerce_request,
    preflight_check,
    toolsets_by_id,
)
from descoped_llm_client.schema import is_strict_conformant
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    Citation,
    CitationChunk,
    CodeExecution,
    ContentBlock,
    DocumentBlock,
    FileSearch,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMaxTokens,
    FinishReasonPaused,
    FinishReasonStopSequence,
    FinishReasonToolUse,
    ImageBlock,
    LlmRequest,
    LlmResponse,
    Mcp,
    McpServer,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderCapability,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ProviderToolChunk,
    RedactedThinkingBlock,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    Role,
    SafetyCategoryOther,
    SafetyCategorySafety,
    StreamingChunk,
    TextBlock,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    TokenUsage,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolResultBlock,
    ToolSearch,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    UrlSource,
    WebFetch,
    WebSearch,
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
        ProviderCapability.WEB_SEARCH,
        ProviderCapability.CODE_EXECUTION,
        ProviderCapability.MCP,
        ProviderCapability.TOOL_SEARCH,
        ProviderCapability.COMPUTER_USE,
        ProviderCapability.FILE_SEARCH,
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
            self._egress = HttpEgress(opts, profile)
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

    def embedder(self) -> Embedder:
        return HttpEmbedder(
            EmbeddingConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda _model: (
                    f"{self._profile.base_url or OPENAI_DEFAULT_BASE_URL}/v1/embeddings"
                ),
                headers=lambda: self._headers(stream=False),
                body=lambda request: openai_body(request, "base64"),
                text_too_long=openai_text_too_long,
                classify_error=_classify_openai_error,
                read=lambda raw_body, request: parse_openai_embeddings(
                    raw_body, request, is_openrouter=False
                ),
            )
        )

    def transcriber(self) -> Transcriber:
        return HttpTranscriber(
            TranscriptionConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda _model: (
                    f"{self._profile.base_url or OPENAI_DEFAULT_BASE_URL}/v1/audio/transcriptions"
                ),
                headers=self._auth_headers,
                body=lambda request, audio: openai_transcription_body(
                    request, audio, "languages[]"
                ),
                classify_error=_classify_openai_error,
                read=lambda raw_body, model: parse_openai_transcript(
                    raw_body, model, is_openrouter=False
                ),
            )
        )

    def image_generator(self) -> ImageGenerator:
        base = self._profile.base_url or OPENAI_DEFAULT_BASE_URL
        return HttpImageGenerator(
            ImageConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda request: (
                    f"{base}/v1/images/{'edits' if request.images else 'generations'}"
                ),
                headers=self._auth_headers,
                body=openai_image_body,
                classify_error=lambda resp, model: (
                    refused_prompt(resp.body) or _classify_openai_error(resp, model)
                ),
                read=lambda raw_body, model: parse_openai_images(
                    raw_body, model, is_openrouter=False
                ),
            )
        )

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

        model = req.model

        def parse(raw_body: bytes) -> LlmResponse:
            try:
                val = _loads_strict_json(raw_body)
            except (ValueError, RecursionError) as exc:
                raise LlmProviderError.parse(f"invalid Responses JSON: {exc}") from exc
            if not isinstance(val, dict):
                raise LlmProviderError.parse("invalid Responses JSON: root must be object")
            return _parse_responses_body(val, model)

        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(model),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(),
                headers=self._headers(stream=False),
                content=json_body(body),
            ),
            lambda resp: _classify_openai_error(resp, model),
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
        body = _build_responses_body(req, stream=True)

        head = await self._egress.stream(
            cancel,
            CallSpec.dispatch_stream(req.model),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(),
                headers=self._headers(stream=True),
                content=json_body(body),
            ),
            lambda resp: _classify_openai_error(resp, req.model),
        )

        initial = [ModelIdChunk(model=req.model)]
        translator = _ResponsesStreamTranslator(model=req.model)
        return self._egress.iter_sse_stream(head, initial, cancel, translator.translate)

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration("provider has been closed")
        return await self._egress.unary(
            cancel,
            CallSpec.list_models(),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "GET", self._models_url(), headers=self._auth_headers()
            ),
            lambda resp: _classify_openai_error(resp, ""),
            lambda raw_body: parse_openai_models_list(raw_body, include_openrouter_fields=False),
            lambda _models: None,
        )

    async def aclose(self) -> None:
        self._closed = True
        try:
            self._credential.close()
        finally:
            await self._egress.aclose()


def _wire_provider_tool(tool: ProviderTool) -> list[dict[str, Any]]:
    """The entries of ``tools`` for one provider tool: one per MCP server, one for any other."""
    match tool:
        case WebSearch():
            filters = set_options(
                allowed_domains=wire_domains(tool.allowed_domains),
                blocked_domains=wire_domains(tool.blocked_domains),
            )
            return [
                set_options(
                    type="web_search",
                    filters=filters or None,
                    user_location=wire_location(tool.user_location),
                )
            ]
        case WebFetch():
            # Refused pre-flight (spec §2.5 step 5): OpenAI has no such tool.
            raise LlmProviderError.capability_unsupported(ProviderCapability.WEB_FETCH)
        case CodeExecution(container=container):
            return [
                {
                    "type": "code_interpreter",
                    "container": {"type": "auto"} if container is None else container,
                }
            ]
        case FileSearch():
            return [
                set_options(
                    type="file_search",
                    vector_store_ids=list(tool.stores),
                    max_num_results=tool.max_results,
                    filters=tool.filter,
                )
            ]
        case Mcp(servers=servers):
            return [_mcp_tool(server) for server in servers]
        case ToolSearch():
            return [{"type": "tool_search"}]
        case _:
            assert_never(tool)


def _mcp_tool(server: McpServer) -> dict[str, Any]:
    """One MCP server; naming it in the request is the caller's consent (spec §7)."""
    return set_options(
        type="mcp",
        server_label=server.name,
        server_url=server.url,
        authorization=None if server.authorization is None else mcp_token(server.authorization),
        allowed_tools=None if server.allowed_tools is None else list(server.allowed_tools),
        defer_loading=_deferred(server.defer_loading),
        require_approval="never",
    )


def _deferred(defer_loading: bool | None) -> bool | None:
    """``True`` for a deferred tool or server; only ``true`` is ever sent (spec §7)."""
    return True if defer_loading is True else None


def _include_of(tool: ProviderTool) -> tuple[str, ...]:
    """What OpenAI adds to its answer only when asked: what the tool found."""
    match tool:
        case CodeExecution():
            return ("code_interpreter_call.outputs",)
        case FileSearch():
            return ("file_search_call.results",)
        case WebSearch() | WebFetch() | Mcp() | ToolSearch():
            return ()
        case _:
            assert_never(tool)


def _parse_annotation(annotation: dict[str, Any]) -> Citation | None:
    kind = annotation.get("type")
    if kind == "url_citation":
        return url_citation(annotation)
    file_id = non_empty_str(annotation.get("file_id"))
    if file_id is None:
        return None
    title = non_empty_str(annotation.get("filename"))
    if kind == "file_citation":
        return Citation(file_id=file_id, title=title)
    if kind == "container_file_citation":
        start, end = citation_span(annotation)
        container_id = non_empty_str(annotation.get("container_id"))
        return Citation(
            file_id=file_id, container_id=container_id, title=title, start=start, end=end
        )
    return None


# Output items of the tools OpenAI runs itself, kept whole.
_PROVIDER_TOOL_ITEMS = (
    "web_search_call",
    "code_interpreter_call",
    "file_search_call",
    "mcp_list_tools",
    "mcp_call",
    "tool_search_call",
    "tool_search_output",
)


def _media_part(block: ImageBlock | DocumentBlock) -> dict[str, Any]:
    """An image or a document as one content part."""
    match block:
        case ImageBlock(source=source):
            return {"type": "input_image", "image_url": media_url(source)}
        # The API refuses a filename next to `file_url`, and file data without one.
        case DocumentBlock(source=UrlSource(url=url)):
            return {"type": "input_file", "file_url": url}
        case DocumentBlock(source=source, filename=filename):
            return {
                "type": "input_file",
                "filename": DEFAULT_DOCUMENT_NAME if filename is None else filename,
                "file_data": media_url(source),
            }
        case _:
            assert_never(block)


#: The name of a computer call, which has none on the wire.
_COMPUTER = "computer"


def _computer_call_id(item: Mapping[str, Any]) -> str:
    return non_empty_str(item.get("call_id")) or ""


def _computer_input(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a ``computer_call`` item asks for, or ``None`` when it was cut off."""
    if item.get("status") == "incomplete":
        return None
    actions, checks = item.get("actions"), item.get("pending_safety_checks")
    # OpenAI sends a finished call without actions at times, and refuses it back without the list.
    out: dict[str, Any] = {"actions": [] if actions is None else actions}
    if checks is not None:
        out["pending_safety_checks"] = checks
    return out


def _computer_screenshot(media: tuple[ImageBlock | DocumentBlock, ...]) -> dict[str, Any]:
    """The answer to a computer call; pre-flight has checked that it is one image."""
    if len(media) != 1:
        raise LlmProviderError.internal("the result of a computer call is not one image")
    return {"type": "computer_screenshot", "image_url": media_url(media[0].source)}


def _build_responses_body(request: LlmRequest, *, stream: bool) -> dict[str, Any]:
    instructions = extract_single_system_text(request.messages)
    input_items: list[dict[str, Any]] = []
    toolsets = toolsets_by_id(request.messages)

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
                case ImageBlock() | DocumentBlock():
                    pending_parts.append(_media_part(block))
                case ToolUseBlock(id=id_, input=inp, toolset=toolset) if (
                    toolset == OPENAI_COMPUTER_CALL
                ):
                    _flush_parts()
                    input_items.append({**inp, "type": OPENAI_COMPUTER_CALL, "call_id": id_})
                case ToolUseBlock(id=id_, name=name, input=inp, namespace=namespace):
                    _flush_parts()
                    # OpenAI refuses a loaded tool's call without its namespace (spec §7).
                    input_items.append(
                        set_options(
                            type="function_call",
                            call_id=id_,
                            name=name,
                            arguments=json_in_string(inp),
                            namespace=namespace,
                        )
                    )
                case ToolResultBlock(tool_use_id=tid, media=media, data=data) if (
                    toolsets.get(tid) == OPENAI_COMPUTER_CALL
                ):
                    _flush_parts()
                    input_items.append(
                        {
                            **(data or {}),
                            "type": "computer_call_output",
                            "call_id": tid,
                            "output": _computer_screenshot(media),
                        }
                    )
                case ToolResultBlock(
                    tool_use_id=tid, output=output, is_error=is_error, media=media, data=data
                ):
                    _flush_parts()
                    wire_out = tool_result_output(
                        output,
                        is_error=is_error,
                        text_type="input_text",
                        media=[_media_part(item) for item in media],
                    )
                    input_items.append(
                        {
                            **(data or {}),
                            "type": "function_call_output",
                            "call_id": tid,
                            "output": wire_out,
                        }
                    )
                case ThinkingBlock(text=text, encrypted=encrypted):
                    _flush_parts()
                    if not text and encrypted is None:
                        continue
                    item: dict[str, Any] = {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": text}] if text else [],
                    }
                    if encrypted is not None:
                        item["encrypted_content"] = encrypted
                    input_items.append(item)
                case RedactedThinkingBlock():
                    pass
                case ProviderToolBlock(provider=provider, data=tool_data):
                    if provider is ProviderKind.OPENAI:
                        _flush_parts()
                        input_items.append(tool_data)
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
    if request.tools or request.provider_tools or request.computer_use is not None:
        body["tools"] = [
            *(
                set_options(
                    type="function",
                    name=t.name,
                    description=t.description,
                    parameters=t.input_schema,
                    strict=(is_strict_conformant(t.input_schema) if t.strict is None else t.strict),
                    defer_loading=_deferred(t.defer_loading),
                )
                for t in request.tools
            ),
            *(entry for t in request.provider_tools for entry in _wire_provider_tool(t)),
            *([{"type": "computer"}] if request.computer_use is not None else []),
        ]
    for provider_tool in request.provider_tools:
        # OpenAI limits the calls of all its tools together; pre-flight keeps search the only one.
        if isinstance(provider_tool, WebSearch) and provider_tool.max_uses is not None:
            body["max_tool_calls"] = provider_tool.max_uses
    if include := [name for tool in request.provider_tools for name in _include_of(tool)]:
        body["include"] = include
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
    return with_options(body, request.provider_options)


def _parse_responses_usage(usage_val: Any) -> TokenUsage:
    if not isinstance(usage_val, dict):
        return TokenUsage()
    # OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
    input_tokens = as_token_count(usage_val.get("input_tokens"))
    output_tokens = as_token_count(usage_val.get("output_tokens"))
    details = usage_val.get("input_tokens_details")
    cached_tokens = as_token_count(details.get("cached_tokens")) if isinstance(details, dict) else 0
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


def _classify_error_object(error: dict[str, Any], model: str) -> LlmProviderError:
    """The error an OpenAI error object gives outside an error response: a stream's `error` event,
    or the `error` of a failed response (spec §7)."""
    # An empty code or type counts as absent, and the event's own type is no error type.
    raw_code = error.get("code")
    code = raw_code if isinstance(raw_code, str) and raw_code else None
    raw_ty = error.get("type")
    err_ty = raw_ty if isinstance(raw_ty, str) and raw_ty and raw_ty != "error" else None
    raw_msg = error.get("message")
    message = raw_msg if isinstance(raw_msg, str) else "upstream stream error"
    if is_openai_context_overflow(code, err_ty, message):
        return LlmProviderError.context_exceeded(model=model)
    quota = is_openai_quota_code(code)
    if quota or code == "rate_limit_exceeded" or err_ty == "rate_limit_error":
        return LlmProviderError.rate_limited(
            RateLimitReason.QUOTA if quota else RateLimitReason.RATE
        )
    if err_ty in ("server_error", "api_error", "overloaded_error") or code in (
        "server_error",
        "overloaded",
    ):
        overloaded = err_ty == "overloaded_error" or code == "overloaded"
        # The vendor's code (else type) names the error; the status is a field of its own.
        name = code or err_ty
        return LlmProviderError.transient(
            status=529 if overloaded else 500,
            detail=f"{name}: {message}" if name else message,
        )
    formatted = f"{code}: {message}" if code else message
    return LlmProviderError.status_error(status=400, message=formatted)


def _failed_response_error(response: dict[str, Any], model: str) -> LlmProviderError:
    """A failed response is the error it names, never an answer (spec §7)."""
    error = response.get("error")
    if isinstance(error, dict):
        return _classify_error_object(error, model)
    return LlmProviderError.transient(status=500, detail="response.failed")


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
    # A function_call cut off (incomplete, or arguments not an object): the stream leaves it open.
    saw_cut_call = False
    status = val.get("status")
    if status == "failed":
        raise _failed_response_error(val, fallback_model)
    is_incomplete = status == "incomplete"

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
                                citations = citations_in(p.get("annotations"), _parse_annotation)
                                content.append(TextBlock(text=t, citations=citations))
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
                # A cut-off call can only be the last one: the stream fails a later start as
                # overlapping_tool_use_start (spec §7).
                if saw_cut_call:
                    raise LlmProviderError.parse(
                        "OpenAI function_call item after a cut-off function_call"
                    )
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
                inp = _tool_args_object(args_str)
                if item.get("status") == "incomplete" or inp is None:
                    saw_cut_call = True
                    continue
                saw_tool_call = True
                content.append(
                    ToolUseBlock(
                        id=call_id,
                        name=name,
                        input=inp,
                        signature=None,
                        namespace=non_empty_str(item.get("namespace")),
                    )
                )
            elif ty == OPENAI_COMPUTER_CALL:
                if saw_cut_call:
                    raise LlmProviderError.parse("OpenAI computer_call item after a cut-off call")
                inp = _computer_input(item)
                if inp is None:
                    saw_cut_call = True
                    continue
                saw_tool_call = True
                content.append(
                    ToolUseBlock(
                        id=_computer_call_id(item),
                        name=_COMPUTER,
                        input=inp,
                        toolset=OPENAI_COMPUTER_CALL,
                    )
                )
            elif ty in _PROVIDER_TOOL_ITEMS:
                content.append(ProviderToolBlock(provider=ProviderKind.OPENAI, data=item))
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
    # As the aggregator does with a call still open: dropped under max_tokens or filtered, refused
    # otherwise, since a completed response with a cut-off call contradicts itself (spec §7).
    if saw_cut_call:
        match finish_reason:
            case FinishReasonMaxTokens() | FinishReasonFiltered():
                pass
            case (
                FinishReasonEndTurn()
                | FinishReasonToolUse()
                | FinishReasonStopSequence()
                | FinishReasonPaused()
            ):
                raise LlmProviderError.parse("OpenAI function_call cut off in a completed response")
            case _:
                assert_never(finish_reason)

    raw_model = val.get("model")
    model_id = raw_model if isinstance(raw_model, str) and raw_model else fallback_model

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=_parse_responses_usage(val.get("usage")),
        model_id=model_id,
        upstream_route=None,
    )


def _tool_args_object(args: str) -> dict[str, Any] | None:
    """Tool arguments parsed as the aggregator parses them.

    Empty arguments and ``null`` are ``{}``; None means they are not a JSON object.
    """
    if not args:
        return {}
    try:
        parsed = _loads_strict_json(args)
    except (ValueError, RecursionError):
        return None
    if parsed is None:
        return {}
    return parsed if isinstance(parsed, dict) else None


def _part_key(event: Mapping[str, Any]) -> tuple[int, int]:
    """The output and content index of the part an event is about."""
    return as_nonneg_int(event.get("output_index")), as_nonneg_int(event.get("content_index"))


class _ResponsesStreamTranslator:
    def __init__(self, *, model: str) -> None:
        self._model = model
        self._open_items: dict[int, str] = {}
        # The joined argument deltas of each open function_call, by output index.
        self._call_args: dict[int, list[str]] = {}
        self._saw_refusal: bool = False
        self._saw_tool_call: bool = False
        self._text = TextBlocks()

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
            error = val.get("error")
            raise _classify_error_object(error if isinstance(error, dict) else val, self._model)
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
                    self._call_args[idx] = []
                    chunks.append(
                        ToolUseStartChunk(
                            id=call_id,
                            name=name,
                            namespace=non_empty_str(item.get("namespace")),
                        )
                    )
        elif event_name == "response.output_item.done":
            idx = as_nonneg_int(val.get("output_index"))
            ty_str = self._open_items.pop(idx, None)
            item = val.get("item")
            if ty_str == "function_call":
                item_status = item.get("status") if isinstance(item, dict) else None
                args = "".join(self._call_args.pop(idx, []))
                # An incomplete or cut-off call stays open: the aggregator discards it under
                # max_tokens or filtered and fails closed otherwise (spec §7).
                if item_status != "incomplete" and _tool_args_object(args) is not None:
                    self._saw_tool_call = True
                    chunks.append(ToolUseStopChunk())
            elif ty_str == OPENAI_COMPUTER_CALL and isinstance(item, dict):
                chunks.append(
                    ToolUseStartChunk(
                        id=_computer_call_id(item), name=_COMPUTER, toolset=OPENAI_COMPUTER_CALL
                    )
                )
                inp = _computer_input(item)
                if inp is not None:
                    self._saw_tool_call = True
                    chunks.append(ToolUseDeltaChunk(partial_args=json_in_string(inp)))
                    chunks.append(ToolUseStopChunk())
            elif ty_str == "reasoning" and isinstance(item, dict):
                enc = item.get("encrypted_content")
                if isinstance(enc, str) and enc:
                    chunks.append(ThinkingEncryptedChunk(encrypted=enc))
            elif isinstance(item, dict) and item.get("type") in _PROVIDER_TOOL_ITEMS:
                chunks.append(ProviderToolChunk(provider=ProviderKind.OPENAI, data=item))
        elif event_name == "response.output_text.delta":
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                self._text.push(chunks, _part_key(val), delta)
        elif event_name == "response.output_text.annotation.added":
            if self._text.is_open(_part_key(val)):
                chunks.extend(
                    CitationChunk(citation=c)
                    for c in citations_in([val.get("annotation")], _parse_annotation)
                )
        elif event_name == "response.refusal.delta":
            self._saw_refusal = True
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                self._text.push(chunks, _part_key(val), delta)
        elif event_name == "response.function_call_arguments.delta":
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                idx = as_nonneg_int(val.get("output_index"))
                if idx in self._call_args:
                    self._call_args[idx].append(delta)
                chunks.append(ToolUseDeltaChunk(partial_args=delta))
        elif event_name == "response.reasoning_summary_part.added":
            # Unary joins the parts of a summary with a line break; so does the stream (spec §7).
            if as_nonneg_int(val.get("summary_index")) > 0:
                chunks.append(ThinkingDeltaChunk(text="\n"))
        elif event_name == "response.reasoning_summary_text.delta":
            delta = val.get("delta")
            if isinstance(delta, str) and delta:
                chunks.append(ThinkingDeltaChunk(text=delta))
        elif event_name in ("response.completed", "response.incomplete", "response.failed"):
            resp_obj = val.get("response")
            resp = resp_obj if isinstance(resp_obj, dict) else val
            status = resp.get("status")
            if status == "failed" or event_name == "response.failed":
                raise _failed_response_error(resp, self._model)
            m = resp.get("model")
            if isinstance(m, str) and m:
                chunks.append(ModelIdChunk(model=m))
            incomplete = status == "incomplete" or event_name == "response.incomplete"
            finish_reason: FinishReason
            if self._saw_refusal:
                finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
            elif incomplete:
                inc = resp.get("incomplete_details")
                reason = inc.get("reason") if isinstance(inc, dict) else None
                finish_reason = _map_incomplete_reason(reason)
            elif self._saw_tool_call and status == "completed":
                finish_reason = FinishReasonToolUse()
            else:
                finish_reason = FinishReasonEndTurn()
            usage_val = resp.get("usage")
            usage = _parse_responses_usage(usage_val) if usage_val is not None else None
            chunks.append(MessageDeltaChunk(finish_reason=finish_reason, usage=usage))
        self._text.after(chunks)
        return chunks


def _classify_openai_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    classified = parse_openai_error(resp.status, resp.body, model)
    if isinstance(classified, LlmProviderError):
        return classified
    return classify_generic_status(resp, classified)

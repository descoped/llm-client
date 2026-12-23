from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any, Literal, assert_never

from descoped_llm_client.adapters._chat import ChatConnection, HttpChat
from descoped_llm_client.adapters._common import (
    DEFAULT_DOCUMENT_NAME,
    NO_ERROR_MESSAGE,
    StreamBlocks,
    as_nonneg_int,
    as_token_count,
    citation_span,
    citations_in,
    classify_generic_status,
    entries,
    extract_single_system_text,
    is_openai_context_overflow,
    is_openai_quota_code,
    json_body,
    json_entry,
    json_in_string,
    mcp_token,
    media_url,
    no_answer,
    no_open_call,
    non_empty_str,
    openai_transient_status,
    parse_openai_error,
    parse_openai_models_list,
    read_answer,
    read_event,
    set_options,
    tool_arguments,
    tool_result_output,
    typed_entry,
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
from descoped_llm_client.adapters._openai_decisions import (
    CAPABILITIES as _DECISION_CAPABILITIES,
)
from descoped_llm_client.adapters._openai_decisions import (
    check_state,
    over_context,
    parse_openai_decision,
)
from descoped_llm_client.adapters._openai_decisions import request_body as decision_request_body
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
from descoped_llm_client.decision import (
    DecisionCapabilities,
    DecisionRequest,
    DecisionResponse,
    check_decision_request,
)
from descoped_llm_client.egress import CallSpec, ChunkStream, ErrorResponse, HttpEgress
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError, RateLimitReason
from descoped_llm_client.observed import decision_call_usage
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import (
    OPENAI_COMPUTER_CALL,
    CancellationToken,
    Chat,
    ClientOptions,
    Decider,
    Embedder,
    ImageGenerator,
    Provider,
    Transcriber,
    toolsets_by_id,
)
from descoped_llm_client.schema import is_strict_conformant
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    ChatCapability,
    Citation,
    CitationChunk,
    CodeExecution,
    ContentBlock,
    DocumentBlock,
    FileSearch,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMalformedOutput,
    FinishReasonMaxTokens,
    FinishReasonPaused,
    FinishReasonStopSequence,
    FinishReasonToolUse,
    ImageBlock,
    LlmRequest,
    LlmResponse,
    Mcp,
    McpServer,
    Message,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ProviderToolChunk,
    RedactedThinkingBlock,
    ResponseFormat,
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
    ToolChoice,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolDefinition,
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

_DEFAULT_CAPABILITIES: frozenset[ChatCapability] = frozenset(
    {
        ChatCapability.STREAMING,
        ChatCapability.TOOL_USE,
        ChatCapability.STRUCTURED_OUTPUTS,
        ChatCapability.PROMPT_CACHING,
        ChatCapability.WEB_SEARCH,
        ChatCapability.CODE_EXECUTION,
        ChatCapability.MCP,
        ChatCapability.TOOL_SEARCH,
        ChatCapability.COMPUTER_USE,
        ChatCapability.FILE_SEARCH,
    }
)


class OpenAiResponsesProvider(Provider):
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
        try:
            self._egress = HttpEgress(opts, profile, self._credential)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            self._credential.close()
            raise
        self._closed: bool = False
        self._chat = HttpChat(
            ChatConnection(
                kind=ProviderKind.OPENAI,
                auth_mode=self._auth_mode,
                capabilities=(
                    opts.chat_capabilities_override
                    if opts.chat_capabilities_override is not None
                    else _DEFAULT_CAPABILITIES
                ),
                min_output_tokens=16,
                is_closed=lambda: self._closed,
                send=self._send,
                open_stream=self._open_stream,
            )
        )

    def _endpoint_url(self) -> str:
        base = self._profile.base_url or OPENAI_DEFAULT_BASE_URL
        return f"{base}/v1/responses"

    def _models_url(self) -> str:
        base = self._profile.base_url or OPENAI_DEFAULT_BASE_URL
        return f"{base}/v1/models"

    def _decisions_url(self) -> str:
        base = self._profile.base_url or OPENAI_DEFAULT_BASE_URL
        return f"{base}/v1/decisions"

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

    def chat(self) -> Chat:
        return self._chat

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

    def decider(self) -> Decider:
        return _OpenAiDecider(self)

    async def _send(self, req: LlmRequest, cancel: CancellationToken | None) -> LlmResponse:
        body = _build_responses_body(req, stream=False)

        model = req.model

        def parse(raw_body: bytes) -> LlmResponse:
            return _parse_responses_body(read_answer(raw_body, "Responses"), model)

        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(req),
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

    async def _open_stream(self, req: LlmRequest, cancel: CancellationToken | None) -> ChunkStream:
        body = _build_responses_body(req, stream=True)

        head = await self._egress.stream(
            cancel,
            CallSpec.dispatch_stream(req),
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
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)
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


class _OpenAiDecider(Decider):
    """OpenAI's decision route (`spec/v0.3.md` §7.6, OpenAI): ``POST {base}/v1/decisions`` with the
    provider's key."""

    def __init__(self, provider: OpenAiResponsesProvider) -> None:
        self._provider = provider

    def capabilities(self) -> DecisionCapabilities:
        return _DECISION_CAPABILITIES

    async def decide(
        self,
        request: DecisionRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> DecisionResponse:
        provider = self._provider
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if provider._closed:
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)
        req = (
            request if isinstance(request, DecisionRequest) else DecisionRequest.from_dict(request)
        )
        check_decision_request(req, _DECISION_CAPABILITIES)
        check_state(req)
        body = json_body(decision_request_body(req))
        return await provider._egress.unary(
            cancel,
            CallSpec.decide(req.model),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                provider._decisions_url(),
                headers=provider._headers(stream=False),
                content=body,
            ),
            lambda resp: over_context(resp, req.model) or _classify_openai_error(resp, req.model),
            lambda raw_body: parse_openai_decision(req, raw_body),
            decision_call_usage,
        )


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
            raise LlmProviderError.capability_unsupported(ChatCapability.WEB_FETCH)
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


def _include_of(tool: ProviderTool) -> str | None:
    """What OpenAI adds to its answer only when asked: what the tool found; None when the tool's
    answer holds it already."""
    match tool:
        case CodeExecution():
            return "code_interpreter_call.outputs"
        case FileSearch():
            return "file_search_call.results"
        case WebSearch() | WebFetch() | Mcp() | ToolSearch():
            return None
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


def _call_id(item: Mapping[str, Any]) -> str:
    """The id of a call's item: its ``call_id``, else its ``id``, else a minted one (spec §7)."""
    return (
        non_empty_str(item.get("call_id"))
        or non_empty_str(item.get("id"))
        or f"openai-call:{uuid.uuid4()}"
    )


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


def _wire_role(role: Role) -> tuple[str, str] | None:
    """The role of a message on the wire and the type of its text parts; None for the system
    message, which travels as ``instructions``."""
    match role:
        case Role.USER:
            return "user", "input_text"
        case Role.ASSISTANT:
            return "assistant", "output_text"
        case Role.SYSTEM:
            return None
        case _:
            assert_never(role)


def _tool_use_item(block: ToolUseBlock) -> dict[str, Any]:
    """A tool call as an input item: a computer call, or a function call."""
    if block.toolset == OPENAI_COMPUTER_CALL:
        return {**block.input, "type": OPENAI_COMPUTER_CALL, "call_id": block.id}
    # OpenAI refuses a loaded tool's call without its namespace (spec §7).
    return set_options(
        type="function_call",
        call_id=block.id,
        name=block.name,
        arguments=json_in_string(block.input),
        namespace=block.namespace,
    )


def _tool_result_item(block: ToolResultBlock, toolsets: Mapping[str, str]) -> dict[str, Any]:
    """A tool result as an input item: the screenshot a computer call asked for, or a function's
    output."""
    if toolsets.get(block.tool_use_id) == OPENAI_COMPUTER_CALL:
        return {
            **(block.data or {}),
            "type": "computer_call_output",
            "call_id": block.tool_use_id,
            "output": _computer_screenshot(block.media),
        }
    wire_out = tool_result_output(
        block.output,
        is_error=block.is_error,
        text_type="input_text",
        media=[_media_part(item) for item in block.media],
    )
    return {
        **(block.data or {}),
        "type": "function_call_output",
        "call_id": block.tool_use_id,
        "output": wire_out,
    }


def _reasoning_item(block: ThinkingBlock) -> dict[str, Any] | None:
    """A thinking block as a reasoning item; None when it has neither summary nor encrypted
    content, or is another provider's."""
    if block.provider not in (None, ProviderKind.OPENAI):
        return None
    if not block.text and block.encrypted is None:
        return None
    item: dict[str, Any] = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": block.text}] if block.text else [],
    }
    if block.encrypted is not None:
        item["encrypted_content"] = block.encrypted
    return item


def _message_items(msg: Message, toolsets: Mapping[str, str]) -> list[dict[str, Any]]:
    """The input items of one message: its text, images and documents as one message item,
    split by every block that is an item of its own."""
    wire_role = _wire_role(msg.role)
    if wire_role is None:
        return []
    role, text_part_type = wire_role
    items: list[dict[str, Any]] = []
    pending_parts: list[dict[str, Any]] = []
    pending_phase: str | None = None

    def flush_parts() -> None:
        if pending_parts:
            items.append(
                set_options(
                    type="message", role=role, content=list(pending_parts), phase=pending_phase
                )
            )
            pending_parts.clear()

    for block in msg.content:
        match block:
            case TextBlock(text="", signature=str()):
                # Only Gemini reads a signature, and without a text nothing else is there.
                pass
            case TextBlock(text=text):
                # OpenAI asks for the phase of every assistant message back (spec §7).
                phase = block.phase if msg.role is Role.ASSISTANT else None
                if phase != pending_phase:
                    flush_parts()
                    pending_phase = phase
                pending_parts.append({"type": text_part_type, "text": text})
            case ImageBlock() | DocumentBlock():
                pending_parts.append(_media_part(block))
            case ToolUseBlock():
                flush_parts()
                items.append(_tool_use_item(block))
            case ToolResultBlock():
                flush_parts()
                items.append(_tool_result_item(block, toolsets))
            case ThinkingBlock():
                flush_parts()
                reasoning = _reasoning_item(block)
                if reasoning is not None:
                    items.append(reasoning)
            case RedactedThinkingBlock():
                # Only Anthropic can read a redacted thinking block; OpenAI is sent nothing.
                pass
            case ProviderToolBlock(provider=provider, data=tool_data):
                if provider is ProviderKind.OPENAI:
                    flush_parts()
                    items.append(tool_data)
            case _:
                assert_never(block)
    flush_parts()
    return items


def _function_tool(tool: ToolDefinition) -> dict[str, Any]:
    return set_options(
        type="function",
        name=tool.name,
        description=tool.description,
        parameters=tool.input_schema,
        strict=(is_strict_conformant(tool.input_schema) if tool.strict is None else tool.strict),
        defer_loading=_deferred(tool.defer_loading),
    )


def _wire_tools(request: LlmRequest) -> list[dict[str, Any]]:
    """The caller's functions, then OpenAI's own tools, then the computer."""
    return [
        *(_function_tool(t) for t in request.tools),
        *(entry for t in request.provider_tools for entry in _wire_provider_tool(t)),
        *([{"type": "computer"}] if request.computer_use is not None else []),
    ]


def _wire_tool_choice(tc: ToolChoice) -> str | dict[str, Any]:
    match tc:
        case ToolChoiceAuto():
            return "auto"
        case ToolChoiceNone():
            return "none"
        case ToolChoiceRequired():
            return "required"
        case ToolChoiceTool(name=name):
            return {"type": "function", "name": name}
        case _:
            assert_never(tc)


def _text_format(rf: ResponseFormat) -> dict[str, Any] | None:
    """The ``text`` field of the body; None for free text, the API's default."""
    match rf:
        case ResponseFormatAuto():
            return None
        case ResponseFormatJsonSchema(name=name, schema=schema):
            return {
                "format": {
                    "type": "json_schema",
                    "name": name,
                    "schema": schema,
                    "strict": True,
                }
            }
        case _:
            assert_never(rf)


def _build_responses_body(request: LlmRequest, *, stream: bool) -> dict[str, Any]:
    instructions = extract_single_system_text(request.messages)
    toolsets = toolsets_by_id(request.messages)
    body: dict[str, Any] = {
        "model": request.model,
        "input": [item for msg in request.messages for item in _message_items(msg, toolsets)],
        "max_output_tokens": request.max_tokens,
        "store": False,
        "stream": stream,
    }
    if instructions is not None:
        body["instructions"] = instructions
    if request.tools or request.provider_tools or request.computer_use is not None:
        body["tools"] = _wire_tools(request)
    for provider_tool in request.provider_tools:
        # OpenAI limits the calls of all its tools together; pre-flight keeps search the only one.
        if isinstance(provider_tool, WebSearch) and provider_tool.max_uses is not None:
            body["max_tool_calls"] = provider_tool.max_uses
    if include := [
        name for tool in request.provider_tools if (name := _include_of(tool)) is not None
    ]:
        body["include"] = include
    if request.tool_choice is not None:
        body["tool_choice"] = _wire_tool_choice(request.tool_choice)
    text_format = _text_format(request.response_format)
    if text_format is not None:
        body["text"] = text_format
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


#: The event of a response that failed, and the detail of its error when the response names none.
_RESPONSE_FAILED = "response.failed"


def _classify_error_object(error: dict[str, Any], model: str) -> LlmProviderError:
    """The error an OpenAI error object gives outside an error response: a stream's `error` event,
    or the `error` of a failed response (spec §7)."""
    # An empty code or type counts as absent, and the event's own type is no error type.
    code = non_empty_str(error.get("code"))
    err_ty = non_empty_str(error.get("type"))
    if err_ty == "error":
        err_ty = None
    raw_msg = error.get("message")
    message = raw_msg if isinstance(raw_msg, str) else NO_ERROR_MESSAGE
    if is_openai_context_overflow(code, err_ty, message):
        return LlmProviderError.context_exceeded(model=model)
    if is_openai_quota_code(code):
        return LlmProviderError.rate_limited(RateLimitReason.QUOTA)
    if code == "rate_limit_exceeded" or err_ty == "rate_limit_error":
        return LlmProviderError.rate_limited(RateLimitReason.RATE)
    status = openai_transient_status(code, err_ty)
    if status is not None:
        # The vendor's code (else type) names the error; the status is a field of its own.
        return LlmProviderError.transient(status=status, detail=f"{code or err_ty}: {message}")
    formatted = f"{code}: {message}" if code else message
    return LlmProviderError.status_error(status=400, message=formatted)


def _failed_response_error(response: dict[str, Any], model: str) -> LlmProviderError:
    """A failed response is the error it names, never an answer (spec §7)."""
    error = response.get("error")
    if isinstance(error, dict):
        return _classify_error_object(error, model)
    return LlmProviderError.transient(status=500, detail=_RESPONSE_FAILED)


def _incomplete_finish_reason(response: Mapping[str, Any]) -> FinishReason:
    """How an incomplete response finished, by the reason in its ``incomplete_details``."""
    details = response.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    if reason is None or reason == "max_output_tokens":
        return FinishReasonMaxTokens()
    if reason == "content_filter":
        return FinishReasonFiltered(reason=SafetyCategorySafety())
    if isinstance(reason, str) and reason:
        return FinishReasonFiltered(reason=SafetyCategoryOther(reason=reason))
    return FinishReasonMaxTokens()


class _ResponseOutput:
    """The blocks of a response's output items, one item type at a time, and what they tell about
    how it finished (spec §7)."""

    def __init__(self) -> None:
        self.content: list[ContentBlock] = []
        self.saw_refusal = False
        self.saw_tool_call = False
        # A call cut off (incomplete, or arguments not an object): the stream leaves it open.
        self.saw_cut_call = False

    def add(self, raw_item: Any) -> None:
        item, ty = typed_entry(raw_item, "an OpenAI output item")
        if ty == "message":
            self._message(item)
        elif ty == "reasoning":
            self._reasoning(item)
        elif ty == "function_call":
            self._function_call(item)
        elif ty == OPENAI_COMPUTER_CALL:
            self._computer_call(item)
        elif ty == "refusal":
            self._refusal(item)
        else:
            # Every other item is kept whole, whatever its type is (spec §7).
            self.content.append(ProviderToolBlock(provider=ProviderKind.OPENAI, data=item))

    def _message(self, item: dict[str, Any]) -> None:
        """Its output text and its refusals. A part of another type cannot go back on its own, so it
        fails the call (spec §7)."""
        phase = non_empty_str(item.get("phase"))
        parts = item.get("content")
        for raw_part in parts if isinstance(parts, list) else []:
            part, part_type = typed_entry(raw_part, "a part of an OpenAI message")
            if part_type == "output_text":
                if (text := non_empty_str(part.get("text"))) is not None:
                    citations = citations_in(part.get("annotations"), _parse_annotation)
                    self.content.append(TextBlock(text=text, citations=citations, phase=phase))
            elif part_type == "refusal":
                self._refusal(part, phase)
            else:
                raise LlmProviderError.parse(
                    f"an OpenAI message has a part of type {part_type}, "
                    "which the client does not know"
                )

    def _refusal(self, refusal: dict[str, Any], phase: str | None = None) -> None:
        """A refusal, as a message part or an item of its own."""
        self.saw_refusal = True
        text = non_empty_str(refusal.get("refusal"))
        if text is not None:
            self.content.append(TextBlock(text=text, phase=phase))

    def _reasoning(self, item: dict[str, Any]) -> None:
        """The text is the item's ``content``, or its ``summary`` when that has none (spec §7)."""
        text = _joined_parts(item.get("content")) or _joined_parts(item.get("summary"))
        encrypted = non_empty_str(item.get("encrypted_content"))
        if text or encrypted is not None:
            self.content.append(
                ThinkingBlock(
                    text=text,
                    encrypted=encrypted,
                    provider=None if encrypted is None else ProviderKind.OPENAI,
                )
            )

    def _function_call(self, item: dict[str, Any]) -> None:
        # A cut-off call can only be the last one: the stream fails a later start as
        # overlapping_tool_use_start (spec §7).
        if self.saw_cut_call:
            raise LlmProviderError.parse("OpenAI function_call item after a cut-off function_call")
        inp = _tool_args_object(tool_arguments(item.get("arguments")))
        if item.get("status") == "incomplete" or inp is None:
            self.saw_cut_call = True
            return
        raw_name = item.get("name")
        self.saw_tool_call = True
        self.content.append(
            ToolUseBlock(
                id=_call_id(item),
                name=raw_name if isinstance(raw_name, str) else "",
                input=inp,
                signature=None,
                namespace=non_empty_str(item.get("namespace")),
            )
        )

    def _computer_call(self, item: dict[str, Any]) -> None:
        if self.saw_cut_call:
            raise LlmProviderError.parse("OpenAI computer_call item after a cut-off call")
        inp = _computer_input(item)
        if inp is None:
            self.saw_cut_call = True
            return
        self.saw_tool_call = True
        self.content.append(
            ToolUseBlock(
                id=_call_id(item),
                name=_COMPUTER,
                input=inp,
                toolset=OPENAI_COMPUTER_CALL,
            )
        )


def _check_ended(status: Any) -> None:
    """Refuse a response that has not ended, such as a queued or a cancelled one; one without a
    status has (spec §7)."""
    if non_empty_str(status) is not None and status not in ("completed", "incomplete"):
        raise LlmProviderError.parse(f"the Responses answer is not final: its status is {status}")


#: The two forms of a ``reasoning`` item's text: the model's own, and a summary of it.
_ThinkingForm = Literal["content", "summary"]


def _joined_parts(parts: Any) -> str:
    """The parts of a ``reasoning`` item's text, joined with a line break."""
    return "\n".join(p["text"] for p in entries(parts) if isinstance(p.get("text"), str))


def _parse_responses_body(val: dict[str, Any], fallback_model: str) -> LlmResponse:
    status = val.get("status")
    if status == "failed":
        raise _failed_response_error(val, fallback_model)
    error = val.get("error")
    if isinstance(error, dict):
        raise _classify_error_object(error, fallback_model)
    _check_ended(status)
    items = val.get("output")
    if not isinstance(items, list):
        raise no_answer("Responses", "output")
    output = _ResponseOutput()
    for item in items:
        output.add(item)

    finish_reason: FinishReason
    if output.saw_refusal:
        finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
    elif status == "incomplete":
        finish_reason = _incomplete_finish_reason(val)
    elif output.saw_tool_call:
        finish_reason = FinishReasonToolUse()
    else:
        finish_reason = FinishReasonEndTurn()
    # As the aggregator does with a call still open: dropped under max_tokens or filtered, refused
    # otherwise, since a completed response with a cut-off call contradicts itself (spec §7).
    if output.saw_cut_call:
        match finish_reason:
            case FinishReasonMaxTokens() | FinishReasonFiltered():
                # The answer was cut short: the call that was cut off is dropped.
                pass
            case (
                FinishReasonEndTurn()
                | FinishReasonToolUse()
                | FinishReasonStopSequence()
                | FinishReasonPaused()
                | FinishReasonMalformedOutput()
            ):
                raise LlmProviderError.parse("OpenAI function_call cut off in a completed response")
            case _:
                assert_never(finish_reason)

    return LlmResponse(
        content=tuple(output.content),
        finish_reason=finish_reason,
        usage=_parse_responses_usage(val.get("usage")),
        model_id=non_empty_str(val.get("model")) or fallback_model,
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


def _function_call_start(item: dict[str, Any]) -> ToolUseStartChunk:
    """The start of a ``function_call`` item's tool call."""
    return ToolUseStartChunk(
        id=_call_id(item),
        name=non_empty_str(item.get("name")) or "",
        namespace=non_empty_str(item.get("namespace")),
    )


class _ResponsesStreamTranslator:
    def __init__(self, *, model: str) -> None:
        self._model = model
        self._open_items: dict[int, str] = {}
        # The phase of each open message, by output index.
        self._phases: dict[int, str | None] = {}
        # The joined argument deltas of each open function_call, by output index.
        self._call_args: dict[int, list[str]] = {}
        # The output indexes of the open items whose text came in deltas.
        self._streamed: set[int] = set()
        # The form of each open reasoning item's first delta, by output index: the other is not
        # read.
        self._thinking_forms: dict[int, _ThinkingForm] = {}
        # The line breaks between the parts of a reasoning text that are held back, by output
        # index: they go before the next delta of the item, and are dropped when no delta came
        # (spec §7).
        self._held_breaks: dict[int, list[StreamingChunk]] = {}
        self._saw_refusal: bool = False
        self._saw_tool_call: bool = False
        self._blocks = StreamBlocks()

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        # OpenRouter ends a stream with `[DONE]`, after the event that ends the answer (spec §7).
        if not data or data == "[DONE]":
            return []
        val = read_event(data, "Responses")
        # The SSE event name, else the type the data names.
        event_name = ev.event
        if event_name is None:
            raw_type = val.get("type")
            event_name = raw_type if isinstance(raw_type, str) else None
        if not event_name:
            return []

        chunks: list[StreamingChunk] = []
        match event_name:
            case "error":
                error = val.get("error")
                raise _classify_error_object(error if isinstance(error, dict) else val, self._model)
            case "response.created":
                self._response_created(val, chunks)
            case "response.output_item.added":
                self._output_item_added(val, chunks)
            case "response.output_item.done":
                self._output_item_done(val, chunks)
            case "response.output_text.delta":
                self._text_delta(val, chunks)
            case "response.output_text.annotation.added":
                self._annotation_added(val, chunks)
            case "response.refusal.delta":
                self._saw_refusal = True
                self._text_delta(val, chunks)
            case "response.function_call_arguments.delta":
                self._function_call_arguments_delta(val, chunks)
            case "response.function_call_arguments.done":
                self._function_call_arguments_done(val, chunks)
            case "response.content_part.added":
                part = val.get("part")
                if isinstance(part, dict) and part.get("type") == "reasoning_text":
                    self._thinking_part(val, "content_index", "content")
            case "response.reasoning_text.delta":
                self._thinking_delta(val, "content", chunks)
            case "response.reasoning_summary_part.added":
                self._thinking_part(val, "summary_index", "summary")
            case "response.reasoning_summary_text.delta":
                self._thinking_delta(val, "summary", chunks)
            case "response.completed" | "response.incomplete" | "response.failed":
                self._response_finished(event_name, val, chunks)
            case _:
                # Any other event carries nothing the stream gives out.
                pass
        self._blocks.after(chunks, as_nonneg_int(val.get("output_index")))
        return chunks

    def _thinking_part(self, val: dict[str, Any], index: str, form: _ThinkingForm) -> None:
        """The next part of a reasoning text begins. Unary joins the parts with a line break; so
        does the stream (spec §7)."""
        idx = as_nonneg_int(val.get("output_index"))
        if self._thinking_forms.get(idx, form) == form and as_nonneg_int(val.get(index)) > 0:
            self._held_breaks.setdefault(idx, []).append(ThinkingDeltaChunk(text="\n"))

    def _thinking_delta(
        self, val: dict[str, Any], form: _ThinkingForm, chunks: list[StreamingChunk]
    ) -> None:
        """A piece of a reasoning text."""
        delta = non_empty_str(val.get("delta"))
        idx = as_nonneg_int(val.get("output_index"))
        if delta is not None and self._thinking_forms.setdefault(idx, form) == form:
            self._streamed.add(idx)
            chunks.extend(self._held_breaks.pop(idx, []))
            chunks.append(ThinkingDeltaChunk(text=delta))

    def _response_created(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        resp = val.get("response")
        model = non_empty_str(resp.get("model")) if isinstance(resp, dict) else None
        if model is not None:
            chunks.append(ModelIdChunk(model=model))

    def _output_item_added(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        item = val.get("item")
        if not isinstance(item, dict):
            return
        idx = as_nonneg_int(val.get("output_index"))
        ty = item.get("type")
        ty_str = ty if isinstance(ty, str) else ""
        self._open_items[idx] = ty_str
        self._phases[idx] = non_empty_str(item.get("phase"))
        if ty_str != "function_call":
            return
        tool_arguments(item.get("arguments"))
        self._call_args[idx] = []
        chunks.append(_function_call_start(item))

    def _output_item_done(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """An output item ends, whole, by its type. What no delta brought is read from it, also when
        no ``added`` came before it (spec §7)."""
        idx = as_nonneg_int(val.get("output_index"))
        item = json_entry(val.get("item"), "an OpenAI output item")
        kind = self._open_items.pop(idx, None) or item.get("type")
        is_streamed = idx in self._streamed
        self._streamed.discard(idx)
        self._thinking_forms.pop(idx, None)
        self._phases.pop(idx, None)
        breaks = self._held_breaks.pop(idx, [])
        if is_streamed:
            chunks.extend(breaks)
        if kind == "function_call":
            self._function_call_done(idx, item, chunks)
        elif kind == OPENAI_COMPUTER_CALL:
            self._computer_call_done(item, chunks)
        elif kind in ("message", "refusal", "reasoning"):
            self._content_done(idx, {**item, "type": kind}, chunks, is_streamed=is_streamed)
        else:
            # Every other item is kept whole, whatever its type is (spec §7).
            typed_entry(item, "an OpenAI output item")
            chunks.append(ProviderToolChunk(provider=ProviderKind.OPENAI, data=item))

    def _function_call_done(
        self, idx: int, item: dict[str, Any], chunks: list[StreamingChunk]
    ) -> None:
        """A function call ends, with the arguments of its item when no delta brought any."""
        whole = tool_arguments(item.get("arguments"))
        fragments = self._call_args.pop(idx, None)
        if fragments is None:
            chunks.append(_function_call_start(item))
        args = "".join(fragments or [])
        if not args and whole:
            args = whole
            chunks.append(ToolUseDeltaChunk(partial_args=whole))
        # An incomplete or cut-off call stays open: the aggregator discards it under
        # max_tokens or filtered and fails closed otherwise (spec §7).
        if item.get("status") != "incomplete" and _tool_args_object(args) is not None:
            self._saw_tool_call = True
            chunks.append(ToolUseStopChunk())

    def _content_done(
        self, idx: int, item: dict[str, Any], chunks: list[StreamingChunk], *, is_streamed: bool
    ) -> None:
        """A ``message``, ``refusal`` or ``reasoning`` item ends: its text when no delta came, and
        its encrypted value."""
        whole = _ResponseOutput()
        whole.add(item)
        self._saw_refusal = self._saw_refusal or whole.saw_refusal
        for part, block in enumerate(whole.content):
            if isinstance(block, TextBlock) and not is_streamed:
                self._blocks.push(chunks, (idx, part), block.text, block.phase)
                chunks.extend(CitationChunk(citation=c) for c in block.citations)
            elif isinstance(block, ThinkingBlock):
                if block.text and not is_streamed:
                    chunks.append(ThinkingDeltaChunk(text=block.text))
                if block.encrypted is not None:
                    chunks.append(
                        ThinkingEncryptedChunk(
                            provider=ProviderKind.OPENAI, encrypted=block.encrypted
                        )
                    )

    def _computer_call_done(self, item: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """A computer call comes whole when its item is done: its start, its input, its stop."""
        chunks.append(
            ToolUseStartChunk(id=_call_id(item), name=_COMPUTER, toolset=OPENAI_COMPUTER_CALL)
        )
        inp = _computer_input(item)
        if inp is not None:
            self._saw_tool_call = True
            chunks.append(ToolUseDeltaChunk(partial_args=json_in_string(inp)))
            chunks.append(ToolUseStopChunk())

    def _annotation_added(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """A citation, given out only while the text block of its part is open."""
        if self._blocks.is_open(_part_key(val)):
            chunks.extend(
                CitationChunk(citation=c)
                for c in citations_in([val.get("annotation")], _parse_annotation)
            )

    def _text_delta(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """Text of an answer or of a refusal, in the text block of its part."""
        delta = non_empty_str(val.get("delta"))
        if delta is not None:
            idx = as_nonneg_int(val.get("output_index"))
            self._streamed.add(idx)
            self._blocks.push(chunks, _part_key(val), delta, self._phases.get(idx))

    def _function_call_arguments_delta(
        self, val: dict[str, Any], chunks: list[StreamingChunk]
    ) -> None:
        delta = tool_arguments(val.get("delta"))
        if delta:
            self._open_call(val).append(delta)
            chunks.append(ToolUseDeltaChunk(partial_args=delta))

    def _function_call_arguments_done(
        self, val: dict[str, Any], chunks: list[StreamingChunk]
    ) -> None:
        """The whole arguments, sent when no delta was."""
        whole = tool_arguments(val.get("arguments"))
        if not whole:
            return
        fragments = self._open_call(val)
        if not fragments:
            fragments.append(whole)
            chunks.append(ToolUseDeltaChunk(partial_args=whole))

    def _open_call(self, val: dict[str, Any]) -> list[str]:
        """The argument pieces of the open function call an event is about."""
        fragments = self._call_args.get(as_nonneg_int(val.get("output_index")))
        if fragments is None:
            raise no_open_call()
        return fragments

    def _response_finished(
        self, event_name: str, val: dict[str, Any], chunks: list[StreamingChunk]
    ) -> None:
        """The last event: the response completed, was cut short, or failed."""
        resp_obj = val.get("response")
        resp = resp_obj if isinstance(resp_obj, dict) else val
        status = resp.get("status")
        if status == "failed" or event_name == _RESPONSE_FAILED:
            raise _failed_response_error(resp, self._model)
        _check_ended(status)
        model = non_empty_str(resp.get("model"))
        if model is not None:
            chunks.append(ModelIdChunk(model=model))
        finish_reason: FinishReason
        if self._saw_refusal:
            finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
        elif status == "incomplete" or event_name == "response.incomplete":
            finish_reason = _incomplete_finish_reason(resp)
        elif self._saw_tool_call:
            finish_reason = FinishReasonToolUse()
        else:
            finish_reason = FinishReasonEndTurn()
        usage_val = resp.get("usage")
        usage = _parse_responses_usage(usage_val) if isinstance(usage_val, dict) else None
        chunks.append(MessageDeltaChunk(finish_reason=finish_reason, usage=usage))


def _classify_openai_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    classified = parse_openai_error(resp.status, resp.body, model)
    if isinstance(classified, LlmProviderError):
        return classified
    return classify_generic_status(resp, classified)

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, assert_never
from urllib.parse import quote

from descoped_llm_client.adapters._chat import ChatConnection, HttpChat
from descoped_llm_client.adapters._common import (
    StreamBlocks,
    StreamUsage,
    UsageForm,
    answer_in_string,
    as_token_count_or_none,
    classify_generic_status,
    encode_path_segment,
    gemini_metadata_counts,
    gemini_token_counts,
    has_mcp,
    json_body,
    json_entry,
    mcp_token,
    no_answer,
    non_empty_str,
    read_answer,
    read_event,
    reported,
    set_options,
    split_opening_system,
    usage_count,
)
from descoped_llm_client.adapters._embeddings import (
    EmbeddingConnection,
    HttpEmbedder,
    gemini_body,
    gemini_embedding_usage,
    gemini_text_too_long,
    read_gemini_embeddings,
)
from descoped_llm_client.adapters._errors import refuse_upstream_error
from descoped_llm_client.adapters._images import (
    HttpImageGenerator,
    ImageConnection,
    read_gemini_images,
)
from descoped_llm_client.adapters._images import gemini_body as gemini_image_body
from descoped_llm_client.adapters._provider_options import with_options
from descoped_llm_client.adapters._speech import (
    GeminiSpeechEvents,
    HttpSpeechGenerator,
    SpeechConnection,
    SpeechStreaming,
    gemini_speech_body,
    read_gemini_speech,
)
from descoped_llm_client.adapters._transcription import (
    HttpTranscriber,
    TranscriptionConnection,
    read_gemini_transcript,
)
from descoped_llm_client.adapters._transcription import gemini_body as gemini_transcription_body
from descoped_llm_client.aggregator import cite_last_text
from descoped_llm_client.credential import (
    ApiKeyCredential,
    GcpAdcCredential,
    OauthBearerCredential,
    ProviderCredential,
    _clone_credential,
)
from descoped_llm_client.egress import CallSpec, ChunkStream, ErrorResponse, HttpEgress
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import (
    MAX_MODEL_LIST_PAGES,
    CancellationToken,
    Chat,
    ClientOptions,
    Embedder,
    ImageGenerator,
    Provider,
    SpeechGenerator,
    Transcriber,
)
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    Base64Source,
    ChatCapability,
    Citation,
    CitationChunk,
    CodeExecution,
    ComputerEnvironment,
    ComputerUse,
    ContentBlock,
    DocumentBlock,
    FileSearch,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMalformedOutput,
    FinishReasonMaxTokens,
    FinishReasonToolUse,
    ImageBlock,
    LlmRequest,
    LlmResponse,
    Mcp,
    McpServer,
    MediaSource,
    Message,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ProviderToolChunk,
    ReasoningEffort,
    RedactedThinkingBlock,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    Role,
    SafetyCategoryBlocklist,
    SafetyCategoryOther,
    SafetyCategoryProhibitedContent,
    SafetyCategoryRecitation,
    SafetyCategorySafety,
    SafetyCategorySensitivePii,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    TextSignatureChunk,
    TextStopChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingSignatureChunk,
    TokenUsage,
    ToolChoice,
    ToolChoiceAuto,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolChoiceTool,
    ToolResultBlock,
    ToolSearch,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseSignatureChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    UrlSource,
    WebFetch,
    WebSearch,
    _loads_strict_json,
)

GEMINI_DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com"

#: Vertex AI (`gcp_adc`) has no MCP servers in ``generateContent`` (spec §2.5).
_VERTEX_CAPABILITIES: frozenset[ChatCapability] = frozenset(
    {
        ChatCapability.STREAMING,
        ChatCapability.TOOL_USE,
        ChatCapability.STRUCTURED_OUTPUTS,
        ChatCapability.PROMPT_CACHING,
        ChatCapability.WEB_SEARCH,
        ChatCapability.WEB_FETCH,
        ChatCapability.CODE_EXECUTION,
        ChatCapability.COMPUTER_USE,
        ChatCapability.FILE_SEARCH,
        ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES,
    }
)
_DEFAULT_CAPABILITIES = _VERTEX_CAPABILITIES | {ChatCapability.MCP}


class GeminiProvider(Provider):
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
        capabilities = opts.chat_capabilities_override
        if capabilities is None:
            on_vertex = isinstance(cloned, GcpAdcCredential)
            capabilities = _VERTEX_CAPABILITIES if on_vertex else _DEFAULT_CAPABILITIES
        self._profile = profile
        self._credential: ProviderCredential = cloned
        self._auth_mode = cloned.auth_mode()
        try:
            self._egress = HttpEgress(opts, profile, cloned)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            cloned.close()
            raise
        self._closed: bool = False
        self._chat = HttpChat(
            ChatConnection(
                kind=ProviderKind.GEMINI,
                auth_mode=self._auth_mode,
                capabilities=capabilities,
                min_output_tokens=1,
                is_closed=lambda: self._closed,
                send=self._send,
                open_stream=self._open_stream,
            )
        )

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

    def _embeddings_url(self, model: str) -> str:
        base = self._profile.base_url or GEMINI_DEFAULT_BASE_URL
        return f"{base}/v1beta/models/{encode_path_segment(model)}:batchEmbedContents"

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

    def chat(self) -> Chat:
        return self._chat

    def embedder(self) -> Embedder | None:
        """None when the credential is `gcp_adc` (spec §7.2)."""
        if isinstance(self._credential, GcpAdcCredential):
            return None
        return HttpEmbedder(
            EmbeddingConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=self._embeddings_url,
                headers=lambda: self._headers(stream=False),
                body=gemini_body,
                classify_error=_classify_embedding_error,
                read=lambda raw_body, request: read_gemini_embeddings(
                    _read_gemini_answer(
                        raw_body, "embeddings", request.model, _classify_embedding_error
                    ),
                    request,
                ),
                read_usage=gemini_embedding_usage,
            )
        )

    def transcriber(self) -> Transcriber | None:
        """None when the credential is `gcp_adc` (spec §7.3)."""
        if isinstance(self._credential, GcpAdcCredential):
            return None
        return HttpTranscriber(
            TranscriptionConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda model: self._endpoint_url(model, stream=False),
                headers=self._auth_headers,
                body=gemini_transcription_body,
                classify_error=_classify_gemini_error,
                read=lambda raw_body, model: read_gemini_transcript(
                    _read_gemini_answer(raw_body, "transcription", model), _map_gemini_finish_reason
                ),
                read_usage=_read_token_counts,
            )
        )

    def image_generator(self) -> ImageGenerator | None:
        """None when the credential is `gcp_adc` (spec §7.4)."""
        if isinstance(self._credential, GcpAdcCredential):
            return None
        return HttpImageGenerator(
            ImageConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda request: self._endpoint_url(request.model, stream=False),
                headers=self._auth_headers,
                body=gemini_image_body,
                classify_error=_classify_gemini_error,
                read=lambda raw_body, model: read_gemini_images(
                    _read_gemini_answer(raw_body, "image", model), _map_gemini_finish_reason
                ),
                read_usage=_read_token_counts,
            )
        )

    def speech_generator(self) -> SpeechGenerator | None:
        """None when the credential is `gcp_adc` (spec §7.5)."""
        if isinstance(self._credential, GcpAdcCredential):
            return None
        return HttpSpeechGenerator(
            SpeechConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda request: self._endpoint_url(request.model, stream=False),
                headers=self._auth_headers,
                body=gemini_speech_body,
                classify_error=_classify_gemini_error,
                read=lambda _content_type, raw_body, request: read_gemini_speech(
                    _read_gemini_answer(raw_body, "speech", request.model),
                    _map_gemini_finish_reason,
                ),
                read_usage=_read_token_counts,
                streaming=SpeechStreaming(
                    url=lambda request: self._endpoint_url(request.model, stream=True),
                    headers=lambda: {**self._auth_headers(), "accept": "text/event-stream"},
                    decoder=lambda _content_type, request: GeminiSpeechEvents(
                        _map_gemini_finish_reason,
                        lambda error: _refuse_gemini_error(error, request.model),
                    ).decoder(),
                ),
            )
        )

    async def _send(self, req: LlmRequest, cancel: CancellationToken | None) -> LlmResponse:
        body = _build_gemini_body(req)

        model = req.model

        def parse(raw_body: bytes) -> LlmResponse:
            return _parse_gemini_body(_read_gemini_answer(raw_body, "Gemini", model), model)

        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(req, _read_counts),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(req.model, stream=False),
                headers=self._headers(stream=False),
                content=json_body(body),
            ),
            lambda resp: _classify_gemini_error(resp, model),
            parse,
            lambda response: response.usage,
        )

    async def _open_stream(self, req: LlmRequest, cancel: CancellationToken | None) -> ChunkStream:
        body = _build_gemini_body(req)

        head = await self._egress.stream(
            cancel,
            CallSpec.dispatch_stream(req),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(req.model, stream=True),
                headers=self._headers(stream=True),
                content=json_body(body),
            ),
            lambda resp: _classify_gemini_error(resp, req.model),
        )

        initial = [ModelIdChunk(model=req.model)]
        translator = _GeminiStreamTranslator(model=req.model)
        return self._egress.iter_sse_stream(head, initial, cancel, translator)

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)
        if isinstance(self._credential, GcpAdcCredential):
            raise LlmProviderError.configuration(
                "list_models is not supported for Gemini Vertex (gcp_adc)"
            )

        models: list[ModelInfo] = []
        seen_tokens: set[str] = set()
        page_token: str | None = None
        call = CallSpec.list_models()

        for page in range(1, MAX_MODEL_LIST_PAGES + 1):
            val = await self._egress.unary(
                cancel,
                call,
                # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
                lambda client, _cursor=page_token: client.build_request(
                    "GET", self._models_url(_cursor), headers=self._auth_headers()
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
            models.extend(_gemini_model_info(item) for item in items)

            next_token = _next_page_token(val.get("nextPageToken"), seen_tokens)
            if next_token is None:
                return models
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


def _gemini_model_info(item: Any) -> ModelInfo:
    """One entry of Gemini's model list."""
    if not isinstance(item, dict):
        raise LlmProviderError.parse("Gemini models entry must be an object")
    raw_name = item.get("name")
    if not isinstance(raw_name, str) or not raw_name:
        raise LlmProviderError.parse("Gemini models entry missing non-empty 'name'")
    model_id = raw_name.removeprefix("models/")
    if not model_id:
        raise LlmProviderError.parse("Gemini models entry 'name' resolves to empty id")
    return ModelInfo(
        id=model_id,
        display_name=non_empty_str(item.get("displayName")),
        context_window=as_token_count_or_none(item.get("inputTokenLimit")),
        max_output=as_token_count_or_none(item.get("outputTokenLimit")),
    )


def _next_page_token(raw_next: Any, seen_tokens: set[str]) -> str | None:
    """The cursor of the next page, None on the last; a cursor that came before fails
    (spec §7.1)."""
    next_token = non_empty_str(raw_next)
    if next_token is None:
        return None
    if next_token in seen_tokens:
        raise LlmProviderError.parse("Gemini models list repeated nextPageToken")
    seen_tokens.add(next_token)
    return next_token


#: A UUID in the text form of RFC 9562 section 4.
_UUID_TEXT = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE | re.ASCII
)


def _is_minted_gemini_id(id_: str) -> bool:
    """A minted id is ``gemini:<name>:<uuid>``.

    The name may itself contain colons and a UUID never does, so the UUID is the text after
    the last colon.
    """
    if not id_.startswith("gemini:"):
        return False
    name, sep, tail = id_.removeprefix("gemini:").rpartition(":")
    return bool(sep and name) and _UUID_TEXT.fullmatch(tail) is not None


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


def _block_media(block: ImageBlock | DocumentBlock) -> dict[str, Any]:
    """An image or a document as one part."""
    url_type = "application/pdf" if isinstance(block, DocumentBlock) else None
    return _media_part(block.source, url_type)


def _wire_computer_use(computer_use: ComputerUse) -> dict[str, Any]:
    match computer_use.environment:
        case ComputerEnvironment.BROWSER:
            environment = "ENVIRONMENT_BROWSER"
        case ComputerEnvironment.MOBILE:
            environment = "ENVIRONMENT_MOBILE"
        case ComputerEnvironment.DESKTOP:
            environment = "ENVIRONMENT_DESKTOP"
        case _:
            assert_never(computer_use.environment)
    wire: dict[str, Any] = {"environment": environment}
    if computer_use.excluded_actions:
        wire["excludedPredefinedFunctions"] = list(computer_use.excluded_actions)
    return wire


def _build_gemini_body(request: LlmRequest) -> dict[str, Any]:
    opening, conversation = split_opening_system(request.messages)
    body: dict[str, Any] = {
        "contents": _gemini_contents(conversation),
        "generationConfig": _generation_config(request),
    }
    if opening:
        body["systemInstruction"] = {"parts": [{"text": text} for text in opening]}
    tools = _gemini_tools(request)
    if tools:
        body["tools"] = tools
    tool_config = _tool_config(request, tools)
    if tool_config:
        body["toolConfig"] = tool_config
    return with_options(body, request.provider_options)


#: The ``thoughtSignature`` that Google documents for a call Gemini did not make (spec §7). Gemini
#: refuses a conversation whose first call of an answer has none.
_FOREIGN_CALL_SIGNATURE = "skip_thought_signature_validator"


def _gemini_contents(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The conversation as Gemini's contents, without its opening system message."""
    id_to_name = {
        block.id: block.name
        for msg in messages
        for block in msg.content
        if isinstance(block, ToolUseBlock)
    }
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = _gemini_role(msg.role)
        parts: list[dict[str, Any]] = []
        called = False
        for block in msg.content:
            part = _gemini_part(block, id_to_name)
            if part is None:
                continue
            if isinstance(block, ToolUseBlock) and not called:
                called = True
                part.setdefault("thoughtSignature", _FOREIGN_CALL_SIGNATURE)
            parts.append(part)
        contents.append({"role": role, "parts": parts})
    return contents


def _gemini_role(role: Role) -> str:
    """The role of a content; a later system message has none and is refused."""
    match role:
        case Role.USER:
            return "user"
        case Role.ASSISTANT:
            return "model"
        case Role.SYSTEM:
            # Refused pre-flight (spec §2.5 step 5): `contents` has no role for a later one.
            raise LlmProviderError.capability_unsupported(ChatCapability.LATER_SYSTEM_MESSAGE)
        case _:
            assert_never(role)


def _gemini_part(block: ContentBlock, id_to_name: Mapping[str, str]) -> dict[str, Any] | None:
    """One content block as a part; None for a block that is not sent."""
    match block:
        case TextBlock(text=text, signature=sig):
            return _signed({"text": text}, sig)
        case ImageBlock() | DocumentBlock():
            return _block_media(block)
        case ThinkingBlock(text=text, signature=sig, provider=None | ProviderKind.GEMINI):
            return _signed({"thought": True, "text": text}, sig)
        case ToolUseBlock():
            return _function_call_part(block)
        case ToolResultBlock():
            return {"functionResponse": _function_response(block, id_to_name)}
        case ThinkingBlock() | RedactedThinkingBlock():
            # Only the provider that made it can read it.
            return None
        case ProviderToolBlock(provider=provider, data=tool_data):
            # The metadata of an answer is not a part, and Gemini refuses an MCP call back
            # (spec §7), so neither is sent.
            sent = (
                provider is ProviderKind.GEMINI
                and not _is_metadata(tool_data)
                and not _is_untyped_tool_part(tool_data)
            )
            return tool_data if sent else None
        case _:
            assert_never(block)


def _signed(part: dict[str, Any], signature: str | None) -> dict[str, Any]:
    """A part with the thought signature it carries back, when it has one."""
    if signature:
        part["thoughtSignature"] = signature
    return part


def _function_call_part(block: ToolUseBlock) -> dict[str, Any]:
    fc: dict[str, Any] = {}
    real_id = _outbound_call_id(block.id)
    if real_id is not None:
        fc["id"] = real_id
    fc["name"] = block.name
    fc["args"] = block.input
    return _signed({"functionCall": fc}, block.signature)


def _function_response(block: ToolResultBlock, id_to_name: Mapping[str, str]) -> dict[str, Any]:
    """A tool's result, under the name of the call it answers."""
    tool_name = id_to_name.get(block.tool_use_id)
    if tool_name is None:
        raise LlmProviderError.configuration(
            f"unknown tool_use_id '{block.tool_use_id}' in tool_result"
        )
    fr: dict[str, Any] = {}
    real_id = _outbound_call_id(block.tool_use_id)
    if real_id is not None:
        fr["id"] = real_id
    fr["name"] = tool_name
    fr["response"] = {
        **(block.data or {}),
        "name": tool_name,
        "error" if block.is_error else "content": block.output,
    }
    if block.media:
        fr["parts"] = [_block_media(item) for item in block.media]
    return fr


def _generation_config(request: LlmRequest) -> dict[str, Any]:
    gen_cfg: dict[str, Any] = {"maxOutputTokens": request.max_tokens}
    if request.sampling.temperature is not None:
        gen_cfg["temperature"] = request.sampling.temperature
    if request.sampling.top_p is not None:
        gen_cfg["topP"] = request.sampling.top_p
    if request.sampling.top_k is not None:
        gen_cfg["topK"] = request.sampling.top_k
    if request.reasoning is not None:
        gen_cfg["thinkingConfig"] = {
            "includeThoughts": True,
            "thinkingLevel": _thinking_level(request.reasoning),
        }
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
            # Gemini answers in free text unless a schema is given; there is nothing to send.
            pass
        case ResponseFormatJsonSchema(schema=schema):
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseJsonSchema"] = schema
        case _:
            assert_never(rf)
    return gen_cfg


def _thinking_level(effort: ReasoningEffort) -> str:
    match effort:
        case ReasoningEffort.NONE:
            # Refused pre-flight (spec §2.5 step 7): no Gemini level turns thinking off.
            raise LlmProviderError.configuration(
                "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off"
            )
        case ReasoningEffort.MINIMAL:
            return "MINIMAL"
        case ReasoningEffort.LOW:
            return "LOW"
        case ReasoningEffort.MEDIUM:
            return "MEDIUM"
        case ReasoningEffort.HIGH:
            return "HIGH"
        case ReasoningEffort.XHIGH:
            return "XHIGH"
        case ReasoningEffort.MAX:
            return "MAX"
        case _:
            assert_never(effort)


def _gemini_tools(request: LlmRequest) -> list[dict[str, Any]]:
    """The caller's functions, then Gemini's own tools in the order given, then the computer."""
    tools: list[dict[str, Any]] = []
    if request.tools:
        declarations = [
            {
                "name": t.name,
                "description": t.description,
                "parametersJsonSchema": t.input_schema,
            }
            for t in request.tools
        ]
        tools.append({"functionDeclarations": declarations})
    tools.extend(_provider_tool(provider_tool) for provider_tool in request.provider_tools)
    if request.computer_use is not None:
        tools.append({"computerUse": _wire_computer_use(request.computer_use)})
    return tools


def _provider_tool(provider_tool: ProviderTool) -> dict[str, Any]:
    match provider_tool:
        case WebSearch(time_range=time_range):
            if time_range is None:
                return {"googleSearch": {}}
            bounds = {"startTime": time_range.start, "endTime": time_range.end}
            return {"googleSearch": {"timeRangeFilter": bounds}}
        case WebFetch():
            return {"urlContext": {}}
        case CodeExecution():
            return {"codeExecution": {}}
        case FileSearch(stores=stores, max_results=max_results, filter=file_filter):
            search = set_options(
                fileSearchStoreNames=list(stores),
                topK=max_results,
                metadataFilter=file_filter,
            )
            return {"fileSearch": search}
        case Mcp():
            return _wire_mcp_servers(provider_tool)
        case ToolSearch():
            # Refused pre-flight (spec §2.5 step 5): generateContent has no tool search.
            raise LlmProviderError.capability_unsupported(ChatCapability.TOOL_SEARCH)
        case _:
            assert_never(provider_tool)


def _tool_config(request: LlmRequest, tools: list[dict[str, Any]]) -> dict[str, Any]:
    tool_config: dict[str, Any] = {}
    if (request.provider_tools and len(tools) > len(request.provider_tools)) or has_mcp(request):
        # Without it Gemini answers 400 to its own tools beside those the caller runs, and
        # answers an MCP server's calls with text alone, without a record of them.
        tool_config["includeServerSideToolInvocations"] = True
    if request.tool_choice is not None:
        tool_config["functionCallingConfig"] = _function_calling_config(request.tool_choice)
    return tool_config


def _function_calling_config(tc: ToolChoice) -> dict[str, Any]:
    match tc:
        case ToolChoiceAuto():
            return {"mode": "AUTO"}
        case ToolChoiceNone():
            return {"mode": "NONE"}
        case ToolChoiceRequired():
            return {"mode": "ANY"}
        case ToolChoiceTool(name=name):
            return {"mode": "ANY", "allowedFunctionNames": [name]}
        case _:
            assert_never(tc)


def _map_gemini_finish_reason(raw: str) -> FinishReason:
    if raw == "STOP":
        return FinishReasonEndTurn()
    if raw in ("MAX_TOKENS", "CONTINUATION"):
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
    if raw in ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "MALFORMED_RESPONSE"):
        return FinishReasonMalformedOutput()
    if isinstance(raw, str):
        return FinishReasonFiltered(reason=SafetyCategoryOther(reason=raw))
    return FinishReasonEndTurn()


def _read_token_counts(answer: dict[str, Any]) -> TokenUsage | None:
    """The input and output tokens of an answer that is an image, speech or a transcript."""
    return reported(TokenUsage(*gemini_token_counts(answer)))


def _read_counts(answer: Mapping[str, Any]) -> TokenUsage | None:
    """The counts of a unary answer."""
    return _usage_counts(answer.get("usageMetadata"))


def _usage_counts(metadata: Any) -> TokenUsage | None:
    input_tokens, output_tokens = gemini_metadata_counts(metadata)
    return reported(
        TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=usage_count(metadata, "cachedContentTokenCount"),
        )
    )


# `toolUsePromptTokenCount` and `thoughtsTokenCount` stay in `vendor`: the totals do not show them.
_USAGE = UsageForm(
    _usage_counts,
    {
        "promptTokenCount": (),
        "candidatesTokenCount": (),
        "cachedContentTokenCount": (),
        "serviceTier": (),
    },
)


def _wire_mcp_servers(mcp: Mcp) -> dict[str, Any]:
    """One ``tools`` entry with every MCP server, the token as a bearer header (spec §7)."""
    return {"mcpServers": [_wire_mcp_server(server) for server in mcp.servers]}


def _wire_mcp_server(server: McpServer) -> dict[str, Any]:
    transport: dict[str, Any] = {"url": server.url}
    if server.authorization is not None:
        transport["headers"] = {"Authorization": mcp_token(server.authorization, "Bearer ")}
    return {"name": server.name, "streamableHttpTransport": transport}


def _is_untyped_tool_part(part: Mapping[str, Any]) -> bool:
    """A ``toolCall`` or ``toolResponse`` part without a ``toolType``: a call of an MCP server's
    tool."""
    return any(
        name in part and not (isinstance(part[name], dict) and "toolType" in part[name])
        for name in ("toolCall", "toolResponse")
    )


def _is_metadata(data: Mapping[str, Any]) -> bool:
    """Whether the data of a ``provider_tool`` block is the metadata of an answer, which is no part
    of it (spec §7)."""
    return all(name in ("groundingMetadata", "urlContextMetadata") for name in data)


def _chunk_source(chunk: Mapping[str, Any]) -> Citation | None:
    """The source a grounding chunk names: a web page, or text of a stored file (spec §7)."""
    web = chunk.get("web")
    if isinstance(web, dict):
        url = non_empty_str(web.get("uri"))
        return None if url is None else Citation(url=url, title=non_empty_str(web.get("title")))
    retrieved = chunk.get("retrievedContext")
    if not isinstance(retrieved, dict):
        return None
    url, title = non_empty_str(retrieved.get("uri")), non_empty_str(retrieved.get("title"))
    if url is None and title is None:
        return None
    return Citation(
        url=url,
        title=title,
        cited_text=non_empty_str(retrieved.get("text")),
        page=as_token_count_or_none(retrieved.get("pageNumber")),
    )


def _indexed_source(sources: list[Any], index: Any) -> Citation | None:
    """The source a support's chunk index points at, when it is one."""
    at = as_token_count_or_none(index)
    if at is None or at >= len(sources):
        return None
    source = sources[at]
    return _chunk_source(source) if isinstance(source, dict) else None


class _Grounding:
    """What a candidate says about its sources (spec §7), collected over the events of a stream,
    and the answer's text, which the places in it refer to."""

    def __init__(self) -> None:
        self._metadata: dict[str, dict[str, Any]] = {}
        # The answer's text in UTF-8, and where its last text block begins.
        self._text = bytearray()
        self._block_start = 0
        self._block_open = False

    def add_text(self, text: str) -> None:
        if not self._block_open:
            self._block_start = len(self._text)
            self._block_open = True
        self._text += text.encode("utf-8", errors="surrogatepass")

    def close_text(self) -> None:
        self._block_open = False

    def add(self, candidate: Mapping[str, Any]) -> None:
        """Join the lists and let any other later value replace the earlier one."""
        for name in ("groundingMetadata", "urlContextMetadata"):
            later = candidate.get(name)
            if not isinstance(later, dict):
                continue
            held = self._metadata.setdefault(name, {})
            for key, value in later.items():
                earlier = held.get(key)
                joined = isinstance(earlier, list) and isinstance(value, list)
                held[key] = [*earlier, *value] if joined else value

    def take_metadata(self) -> dict[str, Any] | None:
        """The metadata collected so far, which is then forgotten."""
        metadata, self._metadata = self._metadata, {}
        return metadata or None

    def citations(self) -> list[Citation]:
        metadata = self._metadata.get("groundingMetadata", {})
        supports, sources = metadata.get("groundingSupports"), metadata.get("groundingChunks")
        if not isinstance(supports, list) or not isinstance(sources, list):
            return []
        found: list[Citation] = []
        for support in supports:
            indices = support.get("groundingChunkIndices") if isinstance(support, dict) else None
            if not isinstance(indices, list):
                continue
            start, end = self._span(support.get("segment"))
            for index in indices:
                cited = _indexed_source(sources, index)
                if cited is not None:
                    found.append(replace(cited, start=start, end=end))
        return found

    def _span(self, segment: Any) -> tuple[int, int] | tuple[None, None]:
        """A segment's bytes of the answer as characters of the last text block."""
        if not isinstance(segment, dict):
            return None, None
        raw_start = segment.get("startIndex")
        start = 0 if raw_start is None else as_token_count_or_none(raw_start)
        end = as_token_count_or_none(segment.get("endIndex"))
        if start is None or end is None or not self._block_start <= start < end <= len(self._text):
            return None, None
        try:
            before = self._text[self._block_start : start].decode("utf-8")
            cited = self._text[start:end].decode("utf-8")
        except UnicodeDecodeError:
            return None, None
        stated = segment.get("text")
        if isinstance(stated, str) and stated != cited:
            return None, None
        return len(before), len(before) + len(cited)


def _first_candidate(val: Mapping[str, Any]) -> dict[str, Any] | None:
    """The answer's candidate; Gemini is asked for one."""
    candidates = val.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        return candidates[0]
    return None


def _candidate_parts(cand: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The parts of a candidate's content."""
    cand_content = cand.get("content")
    parts = cand_content.get("parts") if isinstance(cand_content, dict) else None
    if not isinstance(parts, list):
        return []
    return [json_entry(p, "a Gemini part") for p in parts]


#: What a part of an answer is (spec §7); ``whole`` is one that no other kind of block holds.
_PartForm = Literal["thought", "call", "text", "whole", "empty"]


def _part_form(p: Mapping[str, Any]) -> _PartForm:
    """What ``p`` is. A field that is ``null`` counts as absent, and a part with no field but the
    marks of a thought holds nothing."""
    has_text = isinstance(p.get("text"), str)
    holds_more = any(
        value is not None and name not in ("thought", "thoughtSignature")
        for name, value in p.items()
    )
    if p.get("thought") is True:
        return "thought" if has_text or not holds_more else "whole"
    if isinstance(p.get("functionCall"), dict):
        return "call"
    if has_text:
        return "text"
    return "whole" if holds_more else "empty"


def _refused_prompt_finish(val: Mapping[str, Any]) -> FinishReason | None:
    """The end of a call whose prompt Gemini refused; None when it names no reason."""
    pf = val.get("promptFeedback")
    block_reason = non_empty_str(pf.get("blockReason")) if isinstance(pf, dict) else None
    return None if block_reason is None else _map_gemini_finish_reason(block_reason)


def _call_identity(fc: Mapping[str, Any]) -> tuple[str, str]:
    """A function call's id and name; a call without an id gets a minted one."""
    raw_name = fc.get("name")
    name = raw_name if isinstance(raw_name, str) else ""
    call_id = non_empty_str(fc.get("id")) or f"gemini:{name}:{uuid.uuid4()}"
    return call_id, name


def _parse_gemini_body(val: dict[str, Any], fallback_model: str) -> LlmResponse:
    if not isinstance(val.get("candidates"), list) and not isinstance(
        val.get("promptFeedback"), dict
    ):
        raise no_answer("Gemini", "candidates")
    model_id = non_empty_str(val.get("modelVersion")) or fallback_model
    metadata = val.get("usageMetadata")
    usage = _USAGE.read(metadata)
    tier = non_empty_str(metadata.get("serviceTier")) if isinstance(metadata, dict) else None

    cand = _first_candidate(val)
    if cand is None:
        blocked = _refused_prompt_finish(val)
        if blocked is None:
            raise no_answer("Gemini", "candidate or blockReason")
        return LlmResponse(
            content=(),
            finish_reason=blocked,
            usage=usage,
            model_id=model_id,
            service_tier=tier,
        )

    content: list[ContentBlock] = []
    grounding = _Grounding()
    for p in _candidate_parts(cand):
        block = _part_block(p, grounding)
        if block is not None:
            _add_piece(content, block, grounding)
    grounding.add(cand)
    for citation in grounding.citations():
        cite_last_text(content, citation)
    metadata = grounding.take_metadata()
    if metadata is not None:
        content.append(ProviderToolBlock(provider=ProviderKind.GEMINI, data=metadata))

    raw_fr = non_empty_str(cand.get("finishReason"))
    if raw_fr is None:
        raise no_answer("Gemini", "finishReason")
    finish_reason = _map_gemini_finish_reason(raw_fr)
    saw_tool_call = any(isinstance(block, ToolUseBlock) for block in content)
    if saw_tool_call and isinstance(finish_reason, FinishReasonEndTurn):
        finish_reason = FinishReasonToolUse()

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=usage,
        model_id=model_id,
        service_tier=tier,
    )


def _add_piece(content: list[ContentBlock], block: ContentBlock, grounding: _Grounding) -> None:
    """Add the block of one part: parts are pieces, so a text joins a text, and a thought a thought,
    without a signature."""
    last = content[-1] if content else None
    if isinstance(block, TextBlock):
        if isinstance(last, TextBlock) and last.signature is None:
            content[-1] = replace(block, text=last.text + block.text)
            return
    elif isinstance(block, ThinkingBlock) and (
        isinstance(last, ThinkingBlock) and last.signature is None
    ):
        content[-1] = replace(block, text=last.text + block.text)
        return
    else:
        grounding.close_text()
    content.append(block)


def _part_block(p: dict[str, Any], grounding: _Grounding) -> ContentBlock | None:
    """One part of an answer as a content block; None for one that holds nothing."""
    sig = non_empty_str(p.get("thoughtSignature"))
    text = non_empty_str(p.get("text")) or ""
    form = _part_form(p)
    match form:
        case "thought":
            if not text and sig is None:
                return None
            provider = None if sig is None else ProviderKind.GEMINI
            return ThinkingBlock(text=text, signature=sig, provider=provider)
        case "call":
            return _tool_use_block(p["functionCall"], sig)
        case "text":
            if not text and sig is None:
                return None
            grounding.add_text(text)
            # A signature ends the block, as in a thought.
            if sig is not None:
                grounding.close_text()
            return TextBlock(text=text, signature=sig)
        case "whole":
            return ProviderToolBlock(provider=ProviderKind.GEMINI, data=p)
        case "empty":
            return None
        case _:
            assert_never(form)


def _tool_use_block(fc: dict[str, Any], sig: str | None) -> ToolUseBlock:
    call_id, name = _call_identity(fc)
    return ToolUseBlock(id=call_id, name=name, input=_call_args(fc), signature=sig)


def _call_args(fc: dict[str, Any]) -> dict[str, Any]:
    """The ``args`` of a ``functionCall``: an object, or nothing for an empty one."""
    args = fc.get("args")
    if args is None:
        return {}
    if not isinstance(args, dict):
        raise LlmProviderError.parse("Gemini functionCall.args must be a JSON object")
    return args


class _GeminiStreamTranslator:
    def __init__(self, *, model: str) -> None:
        self._model = model
        self._grounding = _Grounding()
        self._blocks = StreamBlocks()
        # How many signatures the thoughts had: each ends a thinking block.
        self._signatures = 0
        # Whether the last block is a text that its signature ended.
        self._text_signed = False
        # What the `usageMetadata` of the events have said so far.
        self._usage = StreamUsage(_USAGE)

    def usage(self) -> TokenUsage | None:
        return self._usage.counts()

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        if not data:
            return []
        val = read_event(data, "Gemini")
        # Before anything that can fail: an event that fails states its usage too (spec §6.5).
        usage: TokenUsage | None = None
        if isinstance(metadata := val.get("usageMetadata"), dict):
            self._usage.add(metadata)
            self._usage.name_tier(metadata.get("serviceTier"))
            usage = self._usage.read()

        _refuse_gemini_error(val.get("error"), self._model)

        chunks: list[StreamingChunk] = []
        mv = non_empty_str(val.get("modelVersion"))
        if mv is not None:
            chunks.append(ModelIdChunk(model=mv))

        finish_reason: FinishReason | None = None
        cand = _first_candidate(val)
        if cand is not None:
            for p in _candidate_parts(cand):
                chunks.extend(self._separated(self._part_chunks(p)))
            self._grounding.add(cand)
            raw_fr = non_empty_str(cand.get("finishReason"))
            if raw_fr is not None:
                chunks.extend(self._source_chunks())
                finish_reason = _map_gemini_finish_reason(raw_fr)
        else:
            finish_reason = _refused_prompt_finish(val)

        if finish_reason is not None or usage is not None:
            chunks.append(
                MessageDeltaChunk(
                    finish_reason=finish_reason,
                    usage=usage,
                    service_tier=self._usage.service_tier,
                )
            )
        return chunks

    def _separated(self, part: list[StreamingChunk]) -> list[StreamingChunk]:
        """The chunks of a part, with the stop before them of a text or thinking block that they do
        not continue: a signature ends its block."""
        if part:
            if self._text_signed and isinstance(part[0], TextDeltaChunk | TextSignatureChunk):
                part.insert(0, TextStopChunk())
            self._text_signed = isinstance(part[-1], TextSignatureChunk)
        self._blocks.after(part, self._signatures)
        if part and isinstance(part[-1], ThinkingSignatureChunk):
            self._signatures += 1
        return part

    def _part_chunks(self, p: dict[str, Any]) -> list[StreamingChunk]:
        """The chunks of one part of a candidate."""
        sig = non_empty_str(p.get("thoughtSignature"))
        text = non_empty_str(p.get("text"))
        form = _part_form(p)
        match form:
            case "thought":
                return self._thought_chunks(text, sig)
            case "call":
                return self._call_chunks(p["functionCall"], sig)
            case "text":
                return self._text_chunks(text, sig)
            case "whole":
                self._grounding.close_text()
                return [ProviderToolChunk(provider=ProviderKind.GEMINI, data=p)]
            case "empty":
                return []
            case _:
                assert_never(form)

    def _text_chunks(self, text: str | None, sig: str | None) -> list[StreamingChunk]:
        if text is None and sig is None:
            return []
        self._grounding.add_text(text or "")
        chunks: list[StreamingChunk] = [] if text is None else [TextDeltaChunk(text=text)]
        if sig is not None:
            self._grounding.close_text()
            chunks.append(TextSignatureChunk(signature=sig))
        return chunks

    def _thought_chunks(self, text: str | None, sig: str | None) -> list[StreamingChunk]:
        chunks: list[StreamingChunk] = []
        if text is not None:
            self._grounding.close_text()
            chunks.append(ThinkingDeltaChunk(text=text))
        if sig is not None:
            self._grounding.close_text()
            chunks.append(ThinkingSignatureChunk(provider=ProviderKind.GEMINI, signature=sig))
        return chunks

    def _call_chunks(self, fc: dict[str, Any], sig: str | None) -> list[StreamingChunk]:
        """A whole function call: Gemini sends each call in one part."""
        call_id, name = _call_identity(fc)
        args_str = answer_in_string(_call_args(fc))
        self._grounding.close_text()
        chunks: list[StreamingChunk] = [
            ToolUseStartChunk(id=call_id, name=name),
            ToolUseDeltaChunk(partial_args=args_str),
        ]
        if sig is not None:
            chunks.append(ToolUseSignatureChunk(signature=sig))
        chunks.append(ToolUseStopChunk())
        return chunks

    def _source_chunks(self) -> list[StreamingChunk]:
        """At the candidate's end: the citations of its sources, then the metadata itself."""
        chunks: list[StreamingChunk] = [
            CitationChunk(citation=c) for c in self._grounding.citations()
        ]
        metadata = self._grounding.take_metadata()
        if metadata is not None:
            chunks.append(ProviderToolChunk(provider=ProviderKind.GEMINI, data=metadata))
        return chunks


def _parse_models_page(raw_body: bytes) -> object:
    try:
        page = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid Gemini models JSON: {exc}") from exc
    if isinstance(page, dict):
        _refuse_gemini_error(page.get("error"), "")
    return page


def _read_gemini_answer(
    raw_body: bytes,
    what: str,
    model: str,
    classify: Callable[[ErrorResponse, str], LlmProviderError] | None = None,
) -> dict[str, Any]:
    """The JSON object of a unary ``2xx`` body, or the error its ``error`` object is, by
    ``classify`` when the operation has errors of its own."""
    val = read_answer(raw_body, what)
    _refuse_gemini_error(val.get("error"), model, classify)
    return val


def _refuse_gemini_error(
    error: object,
    model: str,
    classify: Callable[[ErrorResponse, str], LlmProviderError] | None = None,
) -> None:
    """Refuses an answer, a page or an event whose ``error`` is an object."""
    by = classify or _classify_gemini_error
    refuse_upstream_error(ProviderKind.GEMINI, error, lambda resp: by(resp, model))


def _classify_embedding_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    """The error of an embeddings answer: a text that is too long, then the errors of every other
    operation."""
    return gemini_text_too_long(resp, model) or _classify_gemini_error(resp, model)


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

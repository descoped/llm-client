from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import replace
from decimal import Context, Decimal
from enum import StrEnum
from typing import Any, ClassVar, assert_never
from urllib.parse import quote, quote_plus

from descoped_llm_client.adapters._call_body import CallBody
from descoped_llm_client.adapters._chat import ChatConnection, HttpChat
from descoped_llm_client.adapters._common import (
    DEFAULT_DOCUMENT_NAME,
    StreamBlocks,
    StreamUsage,
    UsageForm,
    as_nonneg_int,
    citations_in,
    encode_path_segment,
    json_body,
    json_entry,
    json_in_string,
    media_url,
    no_answer,
    no_open_call,
    non_empty_str,
    read_answer,
    read_event,
    reported,
    require_well_formed,
    set_options,
    tool_arguments,
    tool_result_output,
    typed_entry,
    url_citation,
    usage_count,
    wire_domains,
    wire_location,
)
from descoped_llm_client.adapters._embeddings import (
    EmbeddingConnection,
    HttpEmbedder,
    embedding_usage,
    openai_body,
    openai_embedding_error,
    openai_embedding_usage,
    vectors_in_order,
)
from descoped_llm_client.adapters._errors import (
    openai_dialect_error,
    openrouter_error_message,
    refuse_upstream_error,
)
from descoped_llm_client.adapters._images import (
    HttpImageGenerator,
    ImageConnection,
    compat_body,
    openai_image_usage,
    read_openai_images,
)
from descoped_llm_client.adapters._images import openrouter_body as openrouter_image_body
from descoped_llm_client.adapters._models import parse_openai_models_list
from descoped_llm_client.adapters._provider_options import with_options
from descoped_llm_client.adapters._speech import (
    HttpSpeechGenerator,
    SpeechConnection,
    SpeechStreaming,
    audio_decoder,
    openai_speech_body,
    read_audio,
)
from descoped_llm_client.adapters._transcription import (
    HttpTranscriber,
    Recording,
    TranscriptionConnection,
    openai_transcription_usage,
    openrouter_body,
    read_openai_transcript,
)
from descoped_llm_client.adapters._transcription import openai_body as openai_transcription_body
from descoped_llm_client.adapters.system_one import (
    _CAPABILITIES as _DECISION_CAPABILITIES,
)
from descoped_llm_client.adapters.system_one import (
    _context_exceeded,
    _read_body,
    _read_decision,
    _request_body,
    decision_usage,
)
from descoped_llm_client.cassette import jcs_canonicalize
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
from descoped_llm_client.egress import (
    CallSpec,
    ChunkStream,
    ErrorResponse,
    HttpEgress,
)
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.observed import decision_call_usage
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.provider import (
    CancellationToken,
    Chat,
    ClientOptions,
    Decider,
    Embedder,
    ImageGenerator,
    Provider,
    SpeechGenerator,
    Transcriber,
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
    EmbeddingRequest,
    EmbeddingResponse,
    FileSearch,
    FinishReason,
    FinishReasonEndTurn,
    FinishReasonFiltered,
    FinishReasonMaxTokens,
    FinishReasonToolUse,
    ImageBlock,
    ImageRequest,
    ImageResponse,
    LlmRequest,
    LlmResponse,
    Mcp,
    Message,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ProviderToolChunk,
    ReasoningField,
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
    ThinkingSignatureChunk,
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
    TranscriptionRequest,
    TranscriptionResponse,
    UpstreamRoute,
    UpstreamRouteChunk,
    UrlSource,
    WebFetch,
    WebSearch,
    _loads_strict_json,
)

OPENROUTER_DEFAULT_BASE_URL: str = "https://openrouter.ai/api/v1"

_DEFAULT_CAPABILITIES: frozenset[ChatCapability] = frozenset(
    {
        ChatCapability.STREAMING,
        ChatCapability.TOOL_USE,
        ChatCapability.STRUCTURED_OUTPUTS,
        ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES,
        ChatCapability.LATER_SYSTEM_MESSAGE,
    }
)
#: What an error calls an answer of this API.
_ANSWER = "Chat Completions"

_OPENROUTER_CAPABILITIES = _DEFAULT_CAPABILITIES | {
    ChatCapability.WEB_SEARCH,
    ChatCapability.WEB_FETCH,
}


class _ChatDialect(StrEnum):
    GENERIC_COMPAT = "generic_compat"
    AZURE = "azure"
    OPENROUTER = "openrouter"


def _dialect_of(profile: ProviderProfile, credential: ProviderCredential | None) -> _ChatDialect:
    """The Chat Completions dialect the profile speaks, once its kind is one this provider serves
    and the credential it needs is given."""
    if profile.kind is ProviderKind.OPENAI_COMPATIBLE:
        if credential is None and not profile.allows_authless:
            raise LlmProviderError.configuration("profile requires a credential")
        return _ChatDialect.AZURE if profile.is_azure else _ChatDialect.GENERIC_COMPAT
    if profile.kind is ProviderKind.OPENROUTER:
        if credential is None:
            raise LlmProviderError.configuration("openrouter requires an api_key credential")
        return _ChatDialect.OPENROUTER
    raise LlmProviderError.configuration(
        "OpenAiChatProvider requires ProviderKind.OPENAI_COMPATIBLE or ProviderKind.OPENROUTER"
    )


def _own_api_key(kind: ProviderKind, credential: ProviderCredential) -> ApiKeyCredential:
    """The provider's own copy of the credential; the Chat Completions dialects take only an
    api_key."""
    match credential:
        case ApiKeyCredential():
            return _clone_credential(credential)
        case OauthBearerCredential() | GcpAdcCredential():
            raise LlmProviderError.configuration(
                f"{kind.value} requires api_key credential, got {credential.auth_mode().value}"
            )
        case _:
            assert_never(credential)


class OpenAiChatProvider(Provider):
    """Chat Completions adapter for openai_compatible (generic, loopback, Azure) and openrouter."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ProviderCredential | None = None,
        options: ClientOptions | None = None,
    ) -> None:
        dialect = _dialect_of(profile, credential)
        api_key_cred = None if credential is None else _own_api_key(profile.kind, credential)

        opts = options if options is not None else ClientOptions()
        self._profile = profile
        self._credential: ApiKeyCredential | None = api_key_cred
        self._auth_mode = (
            api_key_cred.auth_mode() if api_key_cred is not None else ProviderAuthMode.UNSPECIFIED
        )
        self._dialect = dialect
        capabilities = opts.chat_capabilities_override
        if capabilities is None:
            capabilities = (
                _OPENROUTER_CAPABILITIES
                if dialect is _ChatDialect.OPENROUTER
                else _DEFAULT_CAPABILITIES
            )
        try:
            self._egress = HttpEgress(opts, profile, api_key_cred)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            if api_key_cred is not None:
                api_key_cred.close()
            raise
        self._closed: bool = False
        self._chat = HttpChat(
            ChatConnection(
                kind=profile.kind,
                auth_mode=self._auth_mode,
                capabilities=capabilities,
                min_output_tokens=1,
                is_closed=lambda: self._closed,
                send=self._send,
                open_stream=self._open_stream,
            )
        )

    @classmethod
    def new_compatible(
        cls,
        profile: ProviderProfile,
        credential: ProviderCredential | None,
        options: ClientOptions | None = None,
    ) -> OpenAiChatProvider:
        if profile.kind is not ProviderKind.OPENAI_COMPATIBLE:
            raise LlmProviderError.configuration(
                "new_compatible requires ProviderKind.OPENAI_COMPATIBLE"
            )
        return cls(profile=profile, credential=credential, options=options)

    @classmethod
    def new_openrouter(
        cls,
        profile: ProviderProfile,
        credential: ProviderCredential | None,
        options: ClientOptions | None = None,
    ) -> OpenAiChatProvider:
        if profile.kind is not ProviderKind.OPENROUTER:
            raise LlmProviderError.configuration("new_openrouter requires ProviderKind.OPENROUTER")
        return cls(profile=profile, credential=credential, options=options)

    def _endpoint_url(self, operation: str = "chat/completions") -> str:
        match self._dialect:
            case _ChatDialect.AZURE:
                if self._profile.base_url is None:
                    raise LlmProviderError.configuration("missing Azure base_url")
                if self._profile.deployment is None:
                    raise LlmProviderError.configuration("missing Azure deployment")
                if self._profile.api_version is None:
                    raise LlmProviderError.configuration("missing Azure api_version")
                encoded_deployment = encode_path_segment(self._profile.deployment)
                encoded_version = quote_plus(require_well_formed(self._profile.api_version))
                return (
                    f"{self._profile.base_url}/openai/deployments/{encoded_deployment}"
                    f"/{operation}?api-version={encoded_version}"
                )
            case _ChatDialect.GENERIC_COMPAT:
                if self._profile.base_url is None:
                    raise LlmProviderError.configuration("missing openai_compatible base_url")
                return f"{self._profile.base_url}/v1/{operation}"
            case _ChatDialect.OPENROUTER:
                base = self._profile.base_url or OPENROUTER_DEFAULT_BASE_URL
                return f"{base}/{operation}"
            case _:
                assert_never(self._dialect)

    def _image_url(self, request: ImageRequest) -> str:
        if self._dialect is _ChatDialect.OPENROUTER:
            return self._endpoint_url("images")
        return self._endpoint_url("images/edits" if request.images else "images/generations")

    def _image_body(self, request: ImageRequest) -> CallBody:
        match self._dialect:
            case _ChatDialect.OPENROUTER:
                preferences = self._egress.options.openrouter_provider_preferences
                return openrouter_image_body(request, preferences)
            case _ChatDialect.AZURE:
                return compat_body(request, response_format=False)
            case _ChatDialect.GENERIC_COMPAT:
                return compat_body(request, response_format=True)
            case _:
                assert_never(self._dialect)

    def _transcription_body(
        self, request: TranscriptionRequest, audio: Recording | UrlSource
    ) -> CallBody:
        match self._dialect:
            case _ChatDialect.OPENROUTER:
                preferences = self._egress.options.openrouter_provider_preferences
                return openrouter_body(request, audio, preferences)
            case _ChatDialect.AZURE | _ChatDialect.GENERIC_COMPAT:
                return openai_transcription_body(request, audio, "language")
            case _:
                assert_never(self._dialect)

    def _embedding_body(self, request: EmbeddingRequest) -> dict[str, Any]:
        match self._dialect:
            case _ChatDialect.OPENROUTER:
                preferences = self._egress.options.openrouter_provider_preferences
                return openai_body(request, "base64", preferences)
            case _ChatDialect.AZURE | _ChatDialect.GENERIC_COMPAT:
                return openai_body(request, "float")
            case _:
                assert_never(self._dialect)

    def _models_url(self) -> str:
        match self._dialect:
            case _ChatDialect.AZURE:
                if self._profile.base_url is None:
                    raise LlmProviderError.configuration("missing Azure base_url")
                if self._profile.api_version is None:
                    raise LlmProviderError.configuration("missing Azure api_version")
                encoded_version = quote(require_well_formed(self._profile.api_version), safe="")
                return f"{self._profile.base_url}/openai/models?api-version={encoded_version}"
            case _ChatDialect.GENERIC_COMPAT:
                if self._profile.base_url is None:
                    raise LlmProviderError.configuration("missing openai_compatible base_url")
                return f"{self._profile.base_url}/v1/models"
            case _ChatDialect.OPENROUTER:
                base = self._profile.base_url or OPENROUTER_DEFAULT_BASE_URL
                return f"{base}/models"
            case _:
                assert_never(self._dialect)

    def _auth_and_vendor_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._credential is not None:
            key = self._credential._expose_key()
            match self._dialect:
                case _ChatDialect.AZURE:
                    headers["api-key"] = key
                case _ChatDialect.GENERIC_COMPAT | _ChatDialect.OPENROUTER:
                    headers["authorization"] = f"Bearer {key}"
                case _:
                    assert_never(self._dialect)
        if self._dialect is _ChatDialect.OPENROUTER:
            if self._egress.options.openrouter_referer is not None:
                headers["http-referer"] = self._egress.options.openrouter_referer
            if self._egress.options.openrouter_title is not None:
                headers["x-title"] = self._egress.options.openrouter_title
        return headers

    def _headers(self, stream: bool) -> dict[str, str]:
        headers = self._auth_and_vendor_headers()
        headers["content-type"] = "application/json"
        if stream:
            headers["accept"] = "text/event-stream"
        return headers

    def name(self) -> str:
        return self._profile.id

    def kind(self) -> ProviderKind:
        return self._profile.kind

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
                url=lambda _model: self._endpoint_url("embeddings"),
                headers=lambda: self._headers(stream=False),
                body=self._embedding_body,
                classify_error=openai_embedding_error,
                read=lambda raw_body, request: parse_openai_embeddings(
                    self.kind(), raw_body, request
                ),
                read_usage=openai_embedding_usage,
            )
        )

    def transcriber(self) -> Transcriber:
        return HttpTranscriber(
            TranscriptionConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda _model: self._endpoint_url("audio/transcriptions"),
                headers=self._auth_and_vendor_headers,
                body=self._transcription_body,
                classify_error=openai_dialect_error,
                read=lambda raw_body, model: parse_openai_transcript(self.kind(), raw_body, model),
                read_usage=openai_transcription_usage,
            )
        )

    def decider(self) -> Decider | None:
        """OpenRouter's decision route (`spec/v0.3.md` §7.6, OpenRouter); Chat Completions has
        none."""
        match self._dialect:
            case _ChatDialect.OPENROUTER:
                return _OpenRouterDecider(self)
            case _ChatDialect.GENERIC_COMPAT | _ChatDialect.AZURE:
                return None
            case _:
                assert_never(self._dialect)

    def image_generator(self) -> ImageGenerator:
        return HttpImageGenerator(
            ImageConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=self._image_url,
                headers=self._auth_and_vendor_headers,
                body=self._image_body,
                classify_error=openai_dialect_error,
                read=lambda raw_body, model: parse_openai_images(self.kind(), raw_body, model),
                read_usage=openai_image_usage,
            )
        )

    def speech_generator(self) -> SpeechGenerator:
        preferences = (
            self._egress.options.openrouter_provider_preferences
            if self._dialect is _ChatDialect.OPENROUTER
            else None
        )
        return HttpSpeechGenerator(
            SpeechConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=lambda _request: self._endpoint_url("audio/speech"),
                headers=self._auth_and_vendor_headers,
                body=lambda request: openai_speech_body(request, preferences),
                classify_error=openai_dialect_error,
                read=lambda content_type, raw_body, request: read_audio(
                    content_type, raw_body, request, self.kind()
                ),
                # The dialect's speech answers state no usage.
                read_usage=lambda _answer: None,
                streaming=SpeechStreaming(
                    url=lambda _request: self._endpoint_url("audio/speech"),
                    headers=self._auth_and_vendor_headers,
                    decoder=lambda content_type, request: audio_decoder(
                        content_type, request.format
                    ),
                ),
            )
        )

    async def _send(self, req: LlmRequest, cancel: CancellationToken | None) -> LlmResponse:
        body = _build_chat_body(
            req,
            stream=False,
            dialect=self._dialect,
            profile=self._profile,
            options=self._egress.options,
        )

        model = req.model
        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(req, _read_counts),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(),
                headers=self._headers(stream=False),
                content=json_body(body),
            ),
            lambda resp: openai_dialect_error(resp, model),
            lambda raw_body: _read_chat_answer(self.kind(), raw_body, model),
            lambda response: response.usage,
        )

    async def _open_stream(self, req: LlmRequest, cancel: CancellationToken | None) -> ChunkStream:
        body = _build_chat_body(
            req,
            stream=True,
            dialect=self._dialect,
            profile=self._profile,
            options=self._egress.options,
        )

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
            lambda resp: openai_dialect_error(resp, req.model),
        )

        initial = [ModelIdChunk(model=req.model)]
        translator = _ChatStreamTranslator(kind=self.kind(), model=req.model)
        return self._egress.iter_sse_stream(head, initial, cancel, translator)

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
                "GET", self._models_url(), headers=self._auth_and_vendor_headers()
            ),
            lambda resp: openai_dialect_error(resp, ""),
            lambda raw_body: parse_openai_models_list(self.kind(), raw_body),
            lambda _models: None,
        )

    async def aclose(self) -> None:
        self._closed = True
        try:
            if self._credential is not None:
                self._credential.close()
        finally:
            await self._egress.aclose()


class _OpenRouterDecider(Decider):
    """OpenRouter's decision route, which speaks the System One protocol (`spec/v0.3.md` §7.6,
    OpenRouter): ``POST {base}/decisions`` with the provider's key, headers and preferences."""

    def __init__(self, provider: OpenAiChatProvider) -> None:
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
        preferences = provider._egress.options.openrouter_provider_preferences
        body = _request_body(req, preferences)
        url = provider._endpoint_url("decisions")
        return await provider._egress.unary(
            cancel,
            CallSpec.decide(req.model, decision_usage),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST", url, headers=provider._headers(stream=False), content=json_body(body)
            ),
            lambda resp: _decision_error(resp, req.model),
            lambda raw_body: parse_decision_answer(req, raw_body),
            decision_call_usage,
        )


def _decision_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    """An error of the decision route: System One's over-context phrases in OpenRouter's message
    first, then the errors of its chat."""
    over_context = _context_exceeded(resp.status, openrouter_error_message(resp.body), model)
    return over_context if over_context is not None else openai_dialect_error(resp, model)


def parse_decision_answer(request: DecisionRequest, raw_body: bytes) -> DecisionResponse:
    """The answer to ``request`` in the body of a ``2xx`` answer from OpenRouter's decision route:
    System One's, with the cost and the receipt in ``upstream_route`` as on its chat."""
    body = _read_body(raw_body)
    refuse_upstream_error(
        ProviderKind.OPENROUTER,
        body.get("error"),
        lambda resp: _decision_error(resp, request.model),
    )
    upstream_route = _parse_openrouter_route(body)
    return replace(_read_decision(request, body), upstream_route=upstream_route)


def _read_chat_answer(kind: ProviderKind, raw_body: bytes, model: str) -> LlmResponse:
    """One Chat Completions answer, or the error it carries."""
    val = read_answer(raw_body, _ANSWER)

    def refuse(error: object) -> None:
        refuse_upstream_error(kind, error, lambda resp: openai_dialect_error(resp, model))

    refuse(val.get("error"))
    choice = _first_choice(val)
    if kind is ProviderKind.OPENROUTER and choice is not None:
        # A provider that failed after part of the answer: the error is on the choice.
        refuse(choice.get("error"))
    return _parse_chat_body(val, model, kind)


def _openrouter_tool(tool: ProviderTool) -> dict[str, Any]:
    """A tool OpenRouter runs; no other Chat Completions provider advertises one (spec §7)."""
    match tool:
        case WebSearch():
            parameters = set_options(
                max_uses=tool.max_uses,
                allowed_domains=wire_domains(tool.allowed_domains),
                # OpenRouter ignores a parameter it does not know, and this is its name for search.
                excluded_domains=wire_domains(tool.blocked_domains),
                user_location=wire_location(tool.user_location),
            )
        case WebFetch():
            parameters = set_options(
                max_uses=tool.max_uses,
                allowed_domains=wire_domains(tool.allowed_domains),
                blocked_domains=wire_domains(tool.blocked_domains),
                max_content_tokens=tool.max_content_tokens,
            )
        # Refused pre-flight (spec §2.5 step 5): OpenRouter has none of these here.
        case CodeExecution():
            raise LlmProviderError.capability_unsupported(ChatCapability.CODE_EXECUTION)
        case FileSearch():
            raise LlmProviderError.capability_unsupported(ChatCapability.FILE_SEARCH)
        case Mcp():
            raise LlmProviderError.capability_unsupported(ChatCapability.MCP)
        case ToolSearch():
            raise LlmProviderError.capability_unsupported(ChatCapability.TOOL_SEARCH)
        case _:
            assert_never(tool)
    return set_options(type=f"openrouter:{tool.kind}", parameters=parameters or None)


def _annotation_citations(obj: Mapping[str, Any]) -> tuple[Citation, ...]:
    """The URL citations in a message's or a delta's ``annotations``."""

    def read(annotation: dict[str, Any]) -> Citation | None:
        cited = annotation.get("url_citation")
        if annotation.get("type") != "url_citation" or not isinstance(cited, dict):
            return None
        return url_citation(cited)

    return citations_in(obj.get("annotations"), read)


def _media_part(block: ImageBlock | DocumentBlock, dialect: _ChatDialect) -> dict[str, Any]:
    """An image or a document as one content part."""
    match block:
        case ImageBlock(source=source):
            return {"type": "image_url", "image_url": {"url": media_url(source)}}
        case DocumentBlock(source=source, filename=filename):
            file = {"file_data": media_url(source)}
            if filename is None and dialect is not _ChatDialect.OPENROUTER:
                filename = DEFAULT_DOCUMENT_NAME
            if filename is not None:
                file["filename"] = filename
            return {"type": "file", "file": file}
        case _:
            assert_never(block)


def _system_message(msg: Message) -> dict[str, Any]:
    """A system message: its text blocks, joined."""
    sys_parts: list[str] = []
    for block in msg.content:
        match block:
            case TextBlock(text=text):
                sys_parts.append(text)
            case (
                ImageBlock()
                | DocumentBlock()
                | ToolUseBlock()
                | ToolResultBlock()
                | ThinkingBlock()
                | RedactedThinkingBlock()
                | ProviderToolBlock()
            ):
                raise LlmProviderError.configuration(
                    "system message may contain only text content blocks"
                )
            case _:
                assert_never(block)
    return {"role": "system", "content": "".join(sys_parts)}


def _user_messages(msg: Message, dialect: _ChatDialect) -> list[dict[str, Any]]:
    """A user message: one ``tool`` message per tool result, then the user's text and media, when
    there are any."""
    wire_messages: list[dict[str, Any]] = []
    user_parts: list[str] = []
    media_parts: list[dict[str, Any]] = []
    has_media = False
    for block in msg.content:
        match block:
            case ToolResultBlock(tool_use_id=tid, output=output, is_error=is_error, media=media):
                content = tool_result_output(
                    output,
                    is_error=is_error,
                    text_type="text",
                    media=[_media_part(item, dialect) for item in media],
                )
                wire_messages.append({"role": "tool", "tool_call_id": tid, "content": content})
            case TextBlock(text=text):
                user_parts.append(text)
                media_parts.append({"type": "text", "text": text})
            case ImageBlock() | DocumentBlock():
                has_media = True
                media_parts.append(_media_part(block, dialect))
            case ToolUseBlock() | ThinkingBlock() | RedactedThinkingBlock() | ProviderToolBlock():
                raise LlmProviderError.internal(
                    "a user message with a block of another role passed the pre-flight"
                )
            case _:
                assert_never(block)
    user_text = "".join(user_parts)
    if has_media:
        wire_messages.append({"role": "user", "content": media_parts})
    elif user_text:
        wire_messages.append({"role": "user", "content": user_text})
    return wire_messages


def _thinking_part(text: str, signature: str | None) -> dict[str, Any]:
    """A ``thinking`` part of an assistant message's ``content``."""
    part: dict[str, Any] = {
        "type": "thinking",
        "thinking": [{"type": "text", "text": text}] if text else [],
    }
    if signature is not None:
        part["signature"] = signature
    return part


def _content_parts(msg: Message, profile: ProviderProfile) -> list[dict[str, Any]] | None:
    """The ``content`` of an assistant message as a list of parts, or None when nothing in it goes
    back as a part: a block of this provider kind that has no other form, or reasoning that the
    profile's ``reasoning_field`` sends in the ``content`` (spec §7)."""
    kind = profile.kind
    parts: list[dict[str, Any]] = []
    needs_parts = False
    for block in msg.content:
        match block:
            case TextBlock(text=text) if text:
                parts.append({"type": "text", "text": text})
            case ThinkingBlock(text=text, signature=str(signature), provider=provider):
                if provider is kind:
                    needs_parts = True
                    parts.append(_thinking_part(text, signature))
            case ThinkingBlock(text=text, encrypted=None) if text:
                needs_parts = needs_parts or profile.reasoning_field is ReasoningField.CONTENT
                parts.append(_thinking_part(text, None))
            case ProviderToolBlock(provider=provider, data=data):
                if provider is kind:
                    needs_parts = True
                    parts.append(data)
            case (
                TextBlock()
                | ThinkingBlock()
                | RedactedThinkingBlock()
                | ToolUseBlock()
                | ImageBlock()
                | DocumentBlock()
                | ToolResultBlock()
            ):
                pass  # nothing to send, or sent outside the content
            case _:
                assert_never(block)
    return parts if needs_parts else None


def _assistant_message(
    msg: Message, dialect: _ChatDialect, profile: ProviderProfile
) -> dict[str, Any]:
    """An assistant message: its text, its tool calls and, where the dialect has a field for it,
    its reasoning."""
    asst_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    reasoning_parts: list[str] = []
    reasoning_details: list[dict[str, Any]] = []
    for block in msg.content:
        match block:
            case TextBlock(text=text):
                asst_parts.append(text)
            case ToolUseBlock(id=id_, name=name, input=inp):
                tool_calls.append(
                    {
                        "id": id_,
                        "type": "function",
                        "function": {"name": name, "arguments": json_in_string(inp)},
                    }
                )
            case ThinkingBlock(text=text, signature=None, encrypted=None):
                reasoning_parts.append(text)
            case ThinkingBlock(encrypted=str(encrypted), provider=ProviderKind.OPENROUTER):
                reasoning_details.extend(_parse_reasoning_details(encrypted))
            case ThinkingBlock() | RedactedThinkingBlock() | ProviderToolBlock():
                # Only as a part of the content, or left out of the message.
                pass
            case ImageBlock() | DocumentBlock() | ToolResultBlock():
                raise LlmProviderError.internal(
                    "an assistant message with a block of another role passed the pre-flight"
                )
            case _:
                assert_never(block)
    asst_text = "".join(asst_parts)
    parts = _content_parts(msg, profile)
    obj: dict[str, Any] = {"role": "assistant"}
    if parts is not None:
        obj["content"] = parts
    elif asst_text or not tool_calls:
        obj["content"] = asst_text
    if tool_calls:
        obj["tool_calls"] = tool_calls
    # The parts hold it when there are any.
    reasoning_text = "".join(reasoning_parts) if parts is None else ""
    match dialect:
        case _ChatDialect.OPENROUTER:
            if reasoning_details:
                obj["reasoning_details"] = reasoning_details
            elif reasoning_text:
                obj["reasoning"] = reasoning_text
        case _ChatDialect.GENERIC_COMPAT | _ChatDialect.AZURE:
            # Only in the field the profile names, which an Azure profile cannot: some
            # servers refuse a field they do not know.
            if profile.reasoning_field is not None and reasoning_text:
                obj[profile.reasoning_field.value] = reasoning_text
        case _:
            assert_never(dialect)
    return obj


def _function_tool(tool: ToolDefinition) -> dict[str, Any]:
    """A caller's function tool; ``strict`` when the caller leaves it open is whether its schema
    conforms to strict mode."""
    strict = is_strict_conformant(tool.input_schema) if tool.strict is None else tool.strict
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
            "strict": strict,
        },
    }


def _wire_tool_choice(tc: ToolChoice) -> str | dict[str, Any]:
    match tc:
        case ToolChoiceAuto():
            return "auto"
        case ToolChoiceNone():
            return "none"
        case ToolChoiceRequired():
            return "required"
        case ToolChoiceTool(name=name):
            return {"type": "function", "function": {"name": name}}
        case _:
            assert_never(tc)


def _build_chat_body(
    request: LlmRequest,
    *,
    stream: bool,
    dialect: _ChatDialect,
    profile: ProviderProfile,
    options: ClientOptions,
) -> dict[str, Any]:
    wire_messages: list[dict[str, Any]] = []
    for msg in request.messages:
        match msg.role:
            case Role.SYSTEM:
                wire_messages.append(_system_message(msg))
            case Role.USER:
                wire_messages.extend(_user_messages(msg, dialect))
            case Role.ASSISTANT:
                wire_messages.append(_assistant_message(msg, dialect, profile))
            case _:
                assert_never(msg.role)

    body: dict[str, Any] = {
        "model": request.model,
        "messages": wire_messages,
    }
    match dialect:
        case _ChatDialect.AZURE:
            body["max_completion_tokens"] = request.max_tokens
        case _ChatDialect.GENERIC_COMPAT | _ChatDialect.OPENROUTER:
            body["max_tokens"] = request.max_tokens
        case _:
            assert_never(dialect)

    body["stream"] = stream
    if stream:
        body["stream_options"] = {"include_usage": True}

    if request.tools or request.provider_tools:
        body["tools"] = [
            *(_function_tool(t) for t in request.tools),
            *(_openrouter_tool(t) for t in request.provider_tools),
        ]
    if request.tool_choice is not None:
        body["tool_choice"] = _wire_tool_choice(request.tool_choice)
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
            # The model answers as it likes: Chat Completions takes no response_format for it.
            pass
        case ResponseFormatJsonSchema(name=name, schema=schema):
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": name,
                    "schema": schema,
                    "strict": True,
                },
            }
        case _:
            assert_never(rf)
    sampling = request.sampling
    body.update(
        set_options(temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k)
    )
    if request.reasoning is not None:
        match dialect:
            case _ChatDialect.OPENROUTER:
                body["reasoning"] = {"effort": request.reasoning.value}
            case _ChatDialect.AZURE | _ChatDialect.GENERIC_COMPAT:
                body["reasoning_effort"] = request.reasoning.value
            case _:
                assert_never(dialect)
    if dialect is _ChatDialect.OPENROUTER and options.openrouter_provider_preferences is not None:
        body["provider"] = options.openrouter_provider_preferences
    return with_options(body, request.provider_options)


def _parse_reasoning_details(encrypted: str) -> list[dict[str, Any]]:
    """OpenRouter's ``reasoning_details`` as this adapter returned them in a thinking block's
    ``encrypted`` value; empty for another vendor's value."""
    try:
        items = _loads_strict_json(encrypted)
    except (ValueError, RecursionError):
        return []
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return []
    return items


def _reasoning_text(obj: dict[str, Any]) -> str | None:
    """The reasoning text of a message or a delta: ``reasoning_content`` (DeepSeek), or else
    ``reasoning`` (OpenRouter, vLLM)."""
    for key in ("reasoning_content", "reasoning"):
        text = obj.get(key)
        if isinstance(text, str) and text:
            return text
    return None


def _details_json(value: Any) -> str:
    """RFC 8785 form of ``reasoning_details`` or a part of it."""
    try:
        return jcs_canonicalize(value)
    except RecursionError as exc:
        raise LlmProviderError.parse("reasoning_details are nested too deeply") from exc


class _ReasoningDetails:
    """OpenRouter's ``reasoning_details`` (spec §7): a message's items as they came, or the items
    of a stream's deltas with the pieces of one item joined."""

    _TEXT_KEYS: ClassVar[dict[str, str]] = {
        "reasoning.text": "text",
        "reasoning.summary": "summary",
    }

    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        self._items: list[dict[str, Any]] = [] if items is None else items

    @classmethod
    def from_message(cls, msg: dict[str, Any]) -> _ReasoningDetails:
        return cls(cls._items_of(msg))

    @staticmethod
    def _items_of(obj: dict[str, Any]) -> list[dict[str, Any]]:
        items = obj.get("reasoning_details")
        return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []

    def add_delta(self, delta: dict[str, Any]) -> None:
        for item in self._items_of(delta):
            item_type = item.get("type")
            text_key = self._TEXT_KEYS.get(item_type) if isinstance(item_type, str) else None
            last = self._items[-1] if self._items else None
            if text_key is None or last is None or not self._same_item(last, item):
                self._items.append(dict(item))
            else:
                self._join(last, item, text_key)

    @staticmethod
    def _join(last: dict[str, Any], piece: dict[str, Any], text_key: str) -> None:
        """Adds a piece to the item it continues: its text goes after the item's, and every
        other key it sets replaces the item's."""
        for key, value in piece.items():
            if value is None:
                continue
            before = last.get(key)
            if key == text_key and isinstance(before, str) and isinstance(value, str):
                last[key] = before + value
            else:
                last[key] = value

    @staticmethod
    def _same_item(last: dict[str, Any], item: dict[str, Any]) -> bool:
        # Compared as JSON: in Python 0 == False and 1 == True, and an absent key reads as null.
        a, b = ({k: d[k] for k in ("type", "index") if k in d} for d in (last, item))
        return _details_json(a) == _details_json(b)

    def take(self) -> str | None:
        """The opaque value that replays the items, or None when there are none."""
        if not self._items:
            return None
        items, self._items = self._items, []
        return _details_json(items)


def _read_counts(answer: dict[str, Any]) -> TokenUsage | None:
    """The counts of a unary answer."""
    return _usage_counts(answer.get("usage"))


def _usage_counts(usage: Any) -> TokenUsage | None:
    return reported(
        TokenUsage(
            input_tokens=usage_count(usage, "prompt_tokens"),
            output_tokens=usage_count(usage, "completion_tokens"),
            cached_tokens=usage_count(usage, "prompt_tokens_details", "cached_tokens"),
            cache_write_tokens=usage_count(usage, "prompt_tokens_details", "cache_write_tokens"),
            web_search_requests=usage_count(
                usage, "server_tool_use_details", "web_search_requests"
            ),
        )
    )


_USAGE = UsageForm(
    _usage_counts,
    {
        "prompt_tokens": (),
        "completion_tokens": (),
        "prompt_tokens_details": ("cached_tokens", "cache_write_tokens"),
        "server_tool_use_details": ("web_search_requests",),
    },
)


def _format_decimal_cost(cost: Any) -> str | None:
    if isinstance(cost, str):
        return cost or None
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        if isinstance(cost, float) and not math.isfinite(cost):
            raise LlmProviderError.parse("OpenRouter usage.cost is not a finite number")
        # A context of its own: the caller's may round. A float needs 17 digits at most.
        return format(Decimal(str(cost)).normalize(Context()), "f")
    return None


def _parse_openrouter_route(val: dict[str, Any]) -> UpstreamRoute | None:
    usage = val.get("usage")
    settled_cost_usd = _format_decimal_cost(usage.get("cost")) if isinstance(usage, dict) else None
    raw_id = val.get("id")
    provider_receipt = raw_id if isinstance(raw_id, str) and raw_id else None
    if settled_cost_usd is not None or provider_receipt is not None:
        return UpstreamRoute(
            settled_cost_usd=settled_cost_usd,
            provider_receipt=provider_receipt,
        )
    return None


def _is_json_object(raw: str) -> bool:
    try:
        return isinstance(_loads_strict_json(raw), dict)
    except (ValueError, RecursionError):
        return False


# The finish reasons of an answer that may stop in the middle of a tool call: at the token limit,
# or where a content filter cut it (spec §7).
_ENDS_MID_CALL = ("length", "content_filter")


def _map_chat_finish_reason(raw: str | None) -> FinishReason:
    if raw is None or raw == "stop":
        return FinishReasonEndTurn()
    if raw == "length":
        return FinishReasonMaxTokens()
    if raw in ("tool_calls", "function_call"):
        return FinishReasonToolUse()
    if raw == "content_filter":
        return FinishReasonFiltered(reason=SafetyCategorySafety())
    return FinishReasonFiltered(reason=SafetyCategoryOther(reason=raw))


def _first_choice(val: dict[str, Any]) -> dict[str, Any] | None:
    """The first of an answer's or a chunk's ``choices``; Chat Completions asks for one."""
    choices = val.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return None


def _str_or_empty(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _tool_call_input(args_str: str, *, cut_off: bool) -> dict[str, Any] | None:
    """A tool call's arguments as an object; None when the call is cut off before they are
    whole, so it is dropped (spec §7)."""
    if not args_str:
        return None if cut_off else {}
    try:
        parsed = _loads_strict_json(args_str)
    except (ValueError, RecursionError) as exc:
        if cut_off:
            return None
        raise LlmProviderError.parse(
            "Chat Completions tool arguments must be a JSON object"
        ) from exc
    if parsed is None and not cut_off:
        parsed = {}  # a tool without arguments (spec §7)
    if not isinstance(parsed, dict):
        if cut_off:
            return None
        raise LlmProviderError.parse("Chat Completions tool arguments must be a JSON object")
    return parsed


def _minted_call_id() -> str:
    """The id of a call the server gave none (spec §7)."""
    return f"chat-call:{uuid.uuid4()}"


def _content_pieces(
    message: dict[str, Any], kind: ProviderKind
) -> list[TextBlock | ThinkingBlock | ProviderToolBlock]:
    """The pieces of the ``content`` of a message or a delta: a string, a list of typed parts, or
    null or absent when there is none (spec §7)."""
    content = message.get("content")
    if content is None or isinstance(content, str):
        return [TextBlock(text=content)] if content else []
    if not isinstance(content, list):
        raise LlmProviderError.parse(
            "the content of a Chat Completions message is neither a string nor a list"
        )
    pieces = [_content_piece(part, kind) for part in content]
    return [
        piece
        for piece in pieces
        if isinstance(piece, ProviderToolBlock)
        or piece.text
        or (isinstance(piece, ThinkingBlock) and piece.signature is not None)
    ]


def _content_piece(raw: Any, kind: ProviderKind) -> TextBlock | ThinkingBlock | ProviderToolBlock:
    """One part of a ``content`` list; a part without a kind of its own is a provider_tool block."""
    part, part_type = typed_entry(raw, "a Chat Completions content part")
    if part_type == "text":
        text = part.get("text")
        if not isinstance(text, str):
            raise LlmProviderError.parse("a Chat Completions text part has no string text")
        return TextBlock(text=text)
    thinking = _thinking_text(part.get("thinking")) if part_type == "thinking" else None
    if thinking is None:
        return ProviderToolBlock(provider=kind, data=part)
    signature = non_empty_str(part.get("signature"))
    return ThinkingBlock(
        text=thinking, signature=signature, provider=None if signature is None else kind
    )


def _thinking_text(entries: Any) -> str | None:
    """The joined text of a ``thinking`` part, or None when it holds anything but text entries."""
    if not isinstance(entries, list):
        return None
    texts: list[str] = []
    for entry in entries:
        text = entry.get("text") if isinstance(entry, dict) else None
        if not isinstance(text, str) or entry.get("type") != "text":
            return None
        texts.append(text)
    return "".join(texts)


def _join_pieces(
    content: list[ContentBlock], pieces: Iterable[TextBlock | ThinkingBlock | ProviderToolBlock]
) -> None:
    """Adds the pieces of a message's ``content`` to its blocks as the aggregator does (spec
    §4.2)."""
    # A refusal before the content is a text block of its own.
    start = len(content)
    for piece in pieces:
        last = content[-1] if content else None
        if isinstance(piece, TextBlock) and isinstance(last, TextBlock) and len(content) > start:
            content[-1] = replace(last, text=last.text + piece.text)
        elif (
            isinstance(piece, ThinkingBlock)
            and isinstance(last, ThinkingBlock)
            and last.signature is None
        ):
            content[-1] = replace(piece, text=last.text + piece.text)
        else:
            content.append(piece)


def _cite_last_text(
    content: list[ContentBlock], start: int, citations: tuple[Citation, ...]
) -> None:
    """Gives the ``citations`` to the last text of the blocks from ``start`` on."""
    for at in reversed(range(start, len(content))):
        block = content[at]
        if isinstance(block, TextBlock):
            content[at] = replace(block, citations=citations)
            return


def _called_function(call: dict[str, Any]) -> dict[str, Any] | None:
    """The ``function`` of an entry of ``tool_calls``, which must be a function call (spec §7)."""
    type_ = non_empty_str(call.get("type"))
    if type_ not in (None, "function"):
        raise LlmProviderError.parse(
            f"a Chat Completions tool call has the type {type_}, which the client does not know"
        )
    function = call.get("function")
    if function is not None and not isinstance(function, dict):
        raise LlmProviderError.parse(
            "the function of a Chat Completions tool call is not a JSON object"
        )
    return function


def _tool_calls(tcs: Any, *, is_cut_off: bool) -> list[ContentBlock]:
    """The tool calls of a message; the last one is dropped when the answer cut it off."""
    if not isinstance(tcs, list):
        return []
    blocks: list[ContentBlock] = []
    for i, entry in enumerate(tcs):
        tc = json_entry(entry, "a Chat Completions tool call")
        func = _called_function(tc)
        if func is None:
            raise LlmProviderError.parse("a Chat Completions tool call has no function")
        name = _str_or_empty(func.get("name"))
        args = tool_arguments(func.get("arguments"))
        if not name:
            if args:
                raise no_open_call()
            continue
        # Only the last call can be cut off (spec §7).
        inp = _tool_call_input(args, cut_off=is_cut_off and i == len(tcs) - 1)
        if inp is not None:
            blocks.append(
                ToolUseBlock(
                    id=non_empty_str(tc.get("id")) or _minted_call_id(),
                    name=name,
                    input=inp,
                    signature=None,
                )
            )
    return blocks


def _refusal(msg: dict[str, Any]) -> str | None:
    refusal = msg.get("refusal")
    return refusal if isinstance(refusal, str) and refusal else None


def _is_named_call(tc: Any) -> bool:
    """Whether an entry of ``tool_calls`` names a tool: one that does not is no call (spec §7)."""
    func = tc.get("function") if isinstance(tc, dict) else None
    return isinstance(func, dict) and non_empty_str(func.get("name")) is not None


def _add_reasoning_details(content: list[ContentBlock], msg: dict[str, Any]) -> None:
    """OpenRouter's ``reasoning_details`` of a message, as the ``encrypted`` value of a thinking
    block."""
    encrypted = _ReasoningDetails.from_message(msg).take()
    if encrypted is None:
        return
    # As the aggregator does: the value joins the thinking block it follows, and a
    # tool call ends that block even when it is dropped as truncated.
    tcs = msg.get("tool_calls")
    called = isinstance(tcs, list) and any(_is_named_call(tc) for tc in tcs)
    last = content[-1] if content and not called else None
    if isinstance(last, ThinkingBlock):
        content[-1] = replace(last, encrypted=encrypted, provider=ProviderKind.OPENROUTER)
    else:
        content.append(
            ThinkingBlock(text="", encrypted=encrypted, provider=ProviderKind.OPENROUTER)
        )


def _message_content(
    msg: dict[str, Any], kind: ProviderKind, *, is_cut_off: bool
) -> list[ContentBlock]:
    """The blocks of an answer's message: its reasoning, its refusal, its text and its tool
    calls."""
    content: list[ContentBlock] = []
    reasoning = _reasoning_text(msg)
    if reasoning is not None:
        content.append(ThinkingBlock(text=reasoning))
    refusal = _refusal(msg)
    if refusal is not None:
        content.append(TextBlock(text=refusal))
    start = len(content)
    _join_pieces(content, _content_pieces(msg, kind))
    _cite_last_text(content, start, _annotation_citations(msg))
    content.extend(_tool_calls(msg.get("tool_calls"), is_cut_off=is_cut_off))
    if kind is ProviderKind.OPENROUTER:
        _add_reasoning_details(content, msg)
    return content


def _parse_chat_body(
    val: dict[str, Any],
    fallback_model: str,
    kind: ProviderKind,
) -> LlmResponse:
    if not isinstance(val.get("choices"), list) or not val["choices"]:
        raise no_answer(_ANSWER, "choices")
    choice = _first_choice(val) or {}
    raw_fr = non_empty_str(choice.get("finish_reason"))
    msg = choice.get("message")
    if not isinstance(msg, dict):
        raise no_answer(_ANSWER, "message")
    content = _message_content(msg, kind, is_cut_off=raw_fr in _ENDS_MID_CALL)
    saw_refusal = _refusal(msg) is not None

    finish_reason: FinishReason
    if saw_refusal:
        finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
    else:
        finish_reason = _map_chat_finish_reason(raw_fr)
    # As the stream aggregator does (spec §4.2): only end_turn becomes tool_use.
    saw_tool_call = any(isinstance(block, ToolUseBlock) for block in content)
    if saw_tool_call and isinstance(finish_reason, FinishReasonEndTurn):
        finish_reason = FinishReasonToolUse()

    raw_model = val.get("model")
    model_id = raw_model if isinstance(raw_model, str) and raw_model else fallback_model

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=_USAGE.read(val.get("usage")),
        model_id=model_id,
        service_tier=non_empty_str(val.get("service_tier")),
        upstream_route=_parse_openrouter_route(val) if kind is ProviderKind.OPENROUTER else None,
    )


def parse_openai_transcript(
    kind: ProviderKind, raw_body: bytes, model: str
) -> TranscriptionResponse:
    """Reads a `transcribe` answer of OpenAI's dialect (spec §7.3)."""
    val = read_answer(raw_body, "transcription")
    refuse_upstream_error(kind, val.get("error"), lambda resp: openai_dialect_error(resp, model))
    transcript = read_openai_transcript(val)
    route = _parse_openrouter_route(val) if kind is ProviderKind.OPENROUTER else None
    return replace(transcript, upstream_route=route)


def parse_openai_images(kind: ProviderKind, raw_body: bytes, model: str) -> ImageResponse:
    """Reads a `generate_image` answer of OpenAI's dialect (spec §7.4)."""
    val = read_answer(raw_body, "image")
    refuse_upstream_error(kind, val.get("error"), lambda resp: openai_dialect_error(resp, model))
    route = _parse_openrouter_route(val) if kind is ProviderKind.OPENROUTER else None
    return replace(read_openai_images(val), upstream_route=route)


def parse_openai_embeddings(
    kind: ProviderKind, raw_body: bytes, request: EmbeddingRequest
) -> EmbeddingResponse:
    """Reads an `embed` answer of OpenAI's dialect (spec §7.2)."""
    val = read_answer(raw_body, "embeddings")
    refuse_upstream_error(
        kind, val.get("error"), lambda resp: openai_embedding_error(resp, request.model)
    )
    model = val.get("model")
    return EmbeddingResponse(
        embeddings=vectors_in_order(val.get("data"), "embedding", request),
        model=model if isinstance(model, str) and model else None,
        usage=embedding_usage(val.get("usage"), "prompt_tokens"),
        upstream_route=_parse_openrouter_route(val) if kind is ProviderKind.OPENROUTER else None,
    )


class _ChatStreamTranslator:
    def __init__(self, *, kind: ProviderKind, model: str) -> None:
        self._kind = kind
        self._is_openrouter = kind is ProviderKind.OPENROUTER
        self._model = model
        self._open_tool: tuple[int, str] | None = None
        self._open_tool_args: list[str] = []
        # The last id of each call that has no name yet, by index.
        self._early_ids: dict[int, str] = {}
        self._saw_refusal: bool = False
        self._finish_emitted: bool = False
        self._reasoning_details = _ReasoningDetails()
        # The refusal and the content of the message are a text block each.
        self._blocks = StreamBlocks()
        # What the events have said of the usage and the tier so far.
        self._usage = StreamUsage(_USAGE)

    def _take_reasoning_details(self) -> list[StreamingChunk]:
        """The collected ``reasoning_details``, sent once the answer's last block has ended."""
        encrypted = self._reasoning_details.take()
        if encrypted is None:
            return []
        return [ThinkingEncryptedChunk(provider=ProviderKind.OPENROUTER, encrypted=encrypted)]

    def usage(self) -> TokenUsage | None:
        return self._usage.counts()

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        if not data:
            return []
        if data == "[DONE]":
            return self._done()
        val = read_event(data, "Chat")
        # Before anything that can fail: an event that fails states its usage too (spec §6.5).
        usage: TokenUsage | None = None
        if isinstance(stated := val.get("usage"), dict):
            self._usage.add(stated)
            usage = self._usage.read()
        self._usage.name_tier(val.get("service_tier"))

        refuse_upstream_error(
            self._kind, val.get("error"), lambda resp: openai_dialect_error(resp, self._model)
        )

        chunks = self._names(val)
        choice = _first_choice(val)
        if choice is not None:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                chunks.extend(self._delta(delta))
            raw_fr = non_empty_str(choice.get("finish_reason"))
            if raw_fr is not None:
                chunks.extend(self._finish(raw_fr))

        if usage is not None:
            chunks.append(MessageDeltaChunk(usage=usage, service_tier=self._usage.service_tier))
        return chunks

    def _done(self) -> list[StreamingChunk]:
        """``[DONE]``: the open call and the answer end, if no finish reason ended them."""
        chunks: list[StreamingChunk] = []
        if self._open_tool is not None:
            self._open_tool = None
            chunks.append(ToolUseStopChunk())
        chunks.extend(self._take_reasoning_details())
        if not self._finish_emitted:
            self._finish_emitted = True
            fr: FinishReason = (
                FinishReasonFiltered(reason=SafetyCategorySafety())
                if self._saw_refusal
                else FinishReasonEndTurn()
            )
            chunks.append(
                MessageDeltaChunk(finish_reason=fr, service_tier=self._usage.service_tier)
            )
        return chunks

    def _names(self, val: dict[str, Any]) -> list[StreamingChunk]:
        """The model a chunk names, and on OpenRouter the route it took."""
        chunks: list[StreamingChunk] = []
        m = val.get("model")
        if isinstance(m, str) and m:
            chunks.append(ModelIdChunk(model=m))
        route = _parse_openrouter_route(val) if self._is_openrouter else None
        if route is not None:
            chunks.append(UpstreamRouteChunk(route=route))
        return chunks

    def _delta(self, delta: dict[str, Any]) -> list[StreamingChunk]:
        """A choice's delta: reasoning, refusal, text, citations and pieces of tool calls."""
        chunks: list[StreamingChunk] = []
        reasoning = _reasoning_text(delta)
        if reasoning is not None:
            chunks.append(ThinkingDeltaChunk(text=reasoning))
        if self._is_openrouter and not self._finish_emitted:
            self._reasoning_details.add_delta(delta)
        refusal = _refusal(delta)
        if refusal is not None:
            self._saw_refusal = True
            self._blocks.push(chunks, "refusal", refusal)
        for piece in _content_pieces(delta, self._kind):
            self._content_piece(piece, chunks)
        chunks.extend(CitationChunk(citation=c) for c in _annotation_citations(delta))
        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                chunks.extend(self._tool_call_delta(json_entry(tc, "a Chat Completions tool call")))
        self._blocks.after(chunks, 0)
        return chunks

    def _content_piece(
        self, piece: TextBlock | ThinkingBlock | ProviderToolBlock, chunks: list[StreamingChunk]
    ) -> None:
        match piece:
            case TextBlock(text=text):
                self._blocks.push(chunks, "content", text)
            case ThinkingBlock(text=text, signature=signature):
                chunks.append(ThinkingDeltaChunk(text=text))
                if signature is not None:
                    chunks.append(ThinkingSignatureChunk(provider=self._kind, signature=signature))
            case ProviderToolBlock(provider=provider, data=data):
                chunks.append(ProviderToolChunk(provider=provider, data=data))
            case _:
                assert_never(piece)

    def _tool_call_delta(self, tc: dict[str, Any]) -> list[StreamingChunk]:
        """A piece of a tool call: its name starts it, with the last id its index had, and its
        arguments continue the open call, which must have the same index."""
        chunks: list[StreamingChunk] = []
        idx = as_nonneg_int(tc.get("index"))
        func_dict = _called_function(tc) or {}
        raw_name = func_dict.get("name")
        explicit_id = non_empty_str(tc.get("id"))
        if isinstance(raw_name, str) and raw_name:
            chunks.extend(self._start_call(idx, explicit_id, raw_name))
        elif explicit_id is not None and (self._open_tool is None or self._open_tool[0] != idx):
            self._early_ids[idx] = explicit_id
        args = tool_arguments(func_dict.get("arguments"))
        if args:
            if self._open_tool is None or self._open_tool[0] != idx:
                raise no_open_call()
            self._open_tool_args.append(args)
            chunks.append(ToolUseDeltaChunk(partial_args=args))
        return chunks

    def _start_call(self, idx: int, explicit_id: str | None, name: str) -> list[StreamingChunk]:
        """A named piece starts a call, and ends the open one, unless it repeats the open call's
        index and id."""
        open_tool = self._open_tool
        if (
            open_tool is not None
            and open_tool[0] == idx
            and (explicit_id is None or open_tool[1] == explicit_id)
        ):
            return []
        chunks: list[StreamingChunk] = [] if open_tool is None else [ToolUseStopChunk()]
        early_id = self._early_ids.pop(idx, None)
        tc_id = explicit_id or early_id or _minted_call_id()
        self._open_tool = (idx, tc_id)
        self._open_tool_args = []
        chunks.append(ToolUseStartChunk(id=tc_id, name=name))
        return chunks

    def _finish(self, raw_fr: str) -> list[StreamingChunk]:
        """A choice's finish reason: the open call ends, unless the answer cut off its
        arguments, and so does the answer."""
        chunks: list[StreamingChunk] = []
        if self._open_tool is not None:
            self._open_tool = None
            args = "".join(self._open_tool_args)
            if raw_fr not in _ENDS_MID_CALL or _is_json_object(args):
                chunks.append(ToolUseStopChunk())
        chunks.extend(self._take_reasoning_details())
        self._finish_emitted = True
        fr = (
            FinishReasonFiltered(reason=SafetyCategorySafety())
            if self._saw_refusal
            else _map_chat_finish_reason(raw_fr)
        )
        chunks.append(MessageDeltaChunk(finish_reason=fr, service_tier=self._usage.service_tier))
        return chunks

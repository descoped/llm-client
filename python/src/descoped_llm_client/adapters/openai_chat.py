from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from enum import StrEnum
from typing import Any, ClassVar, assert_never
from urllib.parse import quote, quote_plus

from descoped_llm_client.adapters._call_body import CallBody
from descoped_llm_client.adapters._common import (
    DEFAULT_DOCUMENT_NAME,
    as_nonneg_int,
    as_token_count,
    as_token_count_or_none,
    citations_in,
    classify_generic_status,
    encode_path_segment,
    is_openai_context_overflow,
    is_openai_quota_code,
    json_body,
    json_in_string,
    media_url,
    parse_openai_error,
    parse_openai_models_list,
    read_answer,
    require_well_formed,
    set_options,
    tool_result_output,
    url_citation,
    wire_domains,
    wire_location,
)
from descoped_llm_client.adapters._embeddings import (
    EmbeddingConnection,
    HttpEmbedder,
    embedding_usage,
    openai_body,
    openai_text_too_long,
    vectors_in_order,
)
from descoped_llm_client.adapters._images import (
    HttpImageGenerator,
    ImageConnection,
    compat_body,
    read_openai_images,
    refused_prompt,
)
from descoped_llm_client.adapters._images import openrouter_body as openrouter_image_body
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
    openrouter_body,
    read_openai_transcript,
)
from descoped_llm_client.adapters._transcription import openai_body as openai_transcription_body
from descoped_llm_client.cassette import jcs_canonicalize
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
    CancellationToken,
    ClientOptions,
    Embedder,
    ImageGenerator,
    LlmProvider,
    SpeechGenerator,
    Transcriber,
    coerce_request,
    preflight_check,
)
from descoped_llm_client.schema import is_strict_conformant
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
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
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderAuthMode,
    ProviderCapability,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ReasoningField,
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

_DEFAULT_CAPABILITIES: frozenset[ProviderCapability] = frozenset(
    {
        ProviderCapability.BASIC_COMPLETION,
        ProviderCapability.STREAMING,
        ProviderCapability.TOOL_USE,
        ProviderCapability.STRUCTURED_OUTPUTS,
        ProviderCapability.MULTI_TURN_REASONING,
    }
)
_OPENROUTER_CAPABILITIES = _DEFAULT_CAPABILITIES | {
    ProviderCapability.WEB_SEARCH,
    ProviderCapability.WEB_FETCH,
}


class _ChatDialect(StrEnum):
    GENERIC_COMPAT = "generic_compat"
    AZURE = "azure"
    OPENROUTER = "openrouter"


class OpenAiChatProvider(LlmProvider):
    """Chat Completions adapter for openai_compatible (generic, loopback, Azure) and openrouter."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ProviderCredential | None = None,
        options: ClientOptions | None = None,
    ) -> None:
        api_key_cred: ApiKeyCredential | None = None
        if profile.kind is ProviderKind.OPENAI_COMPATIBLE:
            dialect = _ChatDialect.AZURE if profile.is_azure else _ChatDialect.GENERIC_COMPAT
            if credential is None and not profile.allows_authless:
                raise LlmProviderError.configuration("profile requires a credential")
            if credential is not None:
                match credential:
                    case ApiKeyCredential():
                        api_key_cred = _clone_credential(credential)
                    case OauthBearerCredential() | GcpAdcCredential():
                        raise LlmProviderError.configuration(
                            f"openai_compatible requires api_key credential, got "
                            f"{credential.auth_mode().value}"
                        )
                    case _:
                        assert_never(credential)
        elif profile.kind is ProviderKind.OPENROUTER:
            dialect = _ChatDialect.OPENROUTER
            if credential is None:
                raise LlmProviderError.configuration("openrouter requires an api_key credential")
            match credential:
                case ApiKeyCredential():
                    api_key_cred = _clone_credential(credential)
                case OauthBearerCredential() | GcpAdcCredential():
                    raise LlmProviderError.configuration(
                        f"openrouter requires api_key credential, got "
                        f"{credential.auth_mode().value}"
                    )
                case _:
                    assert_never(credential)
        else:
            raise LlmProviderError.configuration(
                "OpenAiChatProvider requires ProviderKind.OPENAI_COMPATIBLE "
                "or ProviderKind.OPENROUTER"
            )

        opts = options if options is not None else ClientOptions()
        self._profile = profile
        self._credential: ApiKeyCredential | None = api_key_cred
        self._auth_mode = (
            api_key_cred.auth_mode() if api_key_cred is not None else ProviderAuthMode.UNSPECIFIED
        )
        self._dialect = dialect
        self._capabilities = (
            opts.capabilities_override
            if opts.capabilities_override is not None
            else _OPENROUTER_CAPABILITIES
            if dialect is _ChatDialect.OPENROUTER
            else _DEFAULT_CAPABILITIES
        )
        try:
            self._egress = HttpEgress(opts, profile)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            if api_key_cred is not None:
                api_key_cred.close()
            raise
        self._closed: bool = False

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

    def _classify_error(self, resp: ErrorResponse, model: str) -> LlmProviderError:
        body = resp.body
        if self._dialect is _ChatDialect.OPENROUTER:
            body = _with_provider_message(body)
            or_err = _classify_openrouter_error(resp.status, body, model)
            if or_err is not None:
                return or_err
        classified = parse_openai_error(resp.status, body, model)
        if isinstance(classified, LlmProviderError):
            return classified
        return classify_generic_status(resp, classified)

    def name(self) -> str:
        return self._profile.id

    def kind(self) -> ProviderKind:
        return self._profile.kind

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
                url=lambda _model: self._endpoint_url("embeddings"),
                headers=lambda: self._headers(stream=False),
                body=self._embedding_body,
                text_too_long=openai_text_too_long,
                classify_error=self._classify_error,
                read=lambda raw_body, request: parse_openai_embeddings(
                    raw_body, request, is_openrouter=self._dialect is _ChatDialect.OPENROUTER
                ),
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
                classify_error=self._classify_error,
                read=lambda raw_body, model: parse_openai_transcript(
                    raw_body, model, is_openrouter=self._dialect is _ChatDialect.OPENROUTER
                ),
            )
        )

    def image_generator(self) -> ImageGenerator:
        is_openrouter = self._dialect is _ChatDialect.OPENROUTER
        return HttpImageGenerator(
            ImageConnection(
                kind=self.kind(),
                egress=self._egress,
                is_closed=lambda: self._closed,
                url=self._image_url,
                headers=self._auth_and_vendor_headers,
                body=self._image_body,
                classify_error=lambda resp, model: (
                    refused_prompt(resp.body) or self._classify_error(resp, model)
                ),
                read=lambda raw_body, model: parse_openai_images(
                    raw_body, model, is_openrouter=is_openrouter
                ),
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
                classify_error=self._classify_error,
                read=lambda content_type, raw_body, request: read_audio(
                    content_type,
                    raw_body,
                    request.format,
                    lambda error: _classify_chat_error_object(
                        error,
                        raw_body.decode("utf-8", errors="replace"),
                        model=request.model,
                        is_openrouter=self._dialect is _ChatDialect.OPENROUTER,
                    ),
                ),
                streaming=SpeechStreaming(
                    url=lambda _request: self._endpoint_url("audio/speech"),
                    headers=self._auth_and_vendor_headers,
                    decoder=lambda content_type, request: audio_decoder(
                        content_type, request.format
                    ),
                ),
            )
        )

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
        body = _build_chat_body(
            req,
            stream=False,
            dialect=self._dialect,
            reasoning_field=self._profile.reasoning_field,
            options=self._egress.options,
        )

        model = req.model
        is_openrouter = self._dialect is _ChatDialect.OPENROUTER

        def parse(raw_body: bytes) -> LlmResponse:
            try:
                val = _loads_strict_json(raw_body)
            except (ValueError, RecursionError) as exc:
                raise LlmProviderError.parse(f"invalid Chat Completions JSON: {exc}") from exc
            if not isinstance(val, dict):
                raise LlmProviderError.parse("invalid Chat Completions JSON: root must be object")
            err_obj = val.get("error")
            raw_error = raw_body.decode("utf-8", errors="replace")
            if not isinstance(err_obj, dict) and is_openrouter:
                # A provider that failed after part of the answer: the error is on the choice.
                choices = val.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                err_obj = choice.get("error") if isinstance(choice, dict) else None
                # The detail of an error without a message: never the partial answer beside it.
                raw_error = json.dumps({"error": err_obj})
            if isinstance(err_obj, dict):
                raise _classify_chat_error_object(
                    err_obj,
                    raw_error,
                    model=model,
                    is_openrouter=is_openrouter,
                )
            return _parse_chat_body(val, model, is_openrouter=is_openrouter)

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
            lambda resp: self._classify_error(resp, model),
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
        body = _build_chat_body(
            req,
            stream=True,
            dialect=self._dialect,
            reasoning_field=self._profile.reasoning_field,
            options=self._egress.options,
        )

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
            lambda resp: self._classify_error(resp, req.model),
        )

        initial = [ModelIdChunk(model=req.model)]
        translator = _ChatStreamTranslator(
            is_openrouter=self._dialect is _ChatDialect.OPENROUTER,
            model=req.model,
        )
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
                "GET", self._models_url(), headers=self._auth_and_vendor_headers()
            ),
            lambda resp: self._classify_error(resp, ""),
            lambda raw_body: parse_openai_models_list(
                raw_body, include_openrouter_fields=self._dialect is _ChatDialect.OPENROUTER
            ),
            lambda _models: None,
        )

    async def aclose(self) -> None:
        self._closed = True
        try:
            if self._credential is not None:
                self._credential.close()
        finally:
            await self._egress.aclose()


def _provider_message(err_obj: dict[str, Any]) -> str | None:
    """OpenRouter's message followed by the provider's own (spec §7, Provider errors), or None."""
    message = err_obj.get("message")
    metadata = err_obj.get("metadata")
    raw = metadata.get("raw") if isinstance(metadata, dict) else None
    if not isinstance(message, str) or not isinstance(raw, str):
        return None
    try:
        payload = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        payload = None
    text = raw
    if isinstance(payload, dict):
        inner = payload.get("error")
        nested = inner.get("message") if isinstance(inner, dict) else None
        for candidate in (nested, payload.get("message")):
            if isinstance(candidate, str):
                text = candidate
                break
    return f"{message}: {text}"


def _with_provider_message(body: bytes) -> bytes:
    """The error body with the provider's own message in it, or as it came."""
    try:
        val = _loads_strict_json(body)
    except (ValueError, RecursionError):
        return body
    err_obj = val.get("error") if isinstance(val, dict) else None
    if not isinstance(err_obj, dict) or (message := _provider_message(err_obj)) is None:
        return body
    return json.dumps({"error": {**err_obj, "message": message}}).encode()


def _classify_openrouter_error(status: int, raw_body: bytes, model: str) -> LlmProviderError | None:
    raw = raw_body.decode("utf-8", errors="replace")
    try:
        val = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        val = None
    err_obj = val.get("error") if isinstance(val, dict) else None
    err_dict = err_obj if isinstance(err_obj, dict) else {}
    return _classify_openrouter_error_object(status, err_dict, raw, model)


def _classify_openrouter_error_object(
    status: int, err_dict: dict[str, Any], raw: str, model: str
) -> LlmProviderError | None:
    raw_msg = err_dict.get("message")
    msg = raw_msg if isinstance(raw_msg, str) else raw
    meta_obj = err_dict.get("metadata")
    meta = meta_obj if isinstance(meta_obj, dict) else {}
    error_type = meta.get("error_type")
    if error_type == "context_length_exceeded":
        return LlmProviderError.context_exceeded(model=model)

    if status == 402:
        return LlmProviderError.configuration(msg)
    if status == 403:
        if meta.get("reasons") is not None or error_type in (
            "content_policy_violation",
            "refusal",
        ):
            return LlmProviderError.filtered(SafetyCategorySafety())
        return None
    if status == 408:
        return LlmProviderError.transient(status=408, detail=msg)
    return None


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
            raise LlmProviderError.capability_unsupported(ProviderCapability.CODE_EXECUTION)
        case FileSearch():
            raise LlmProviderError.capability_unsupported(ProviderCapability.FILE_SEARCH)
        case Mcp():
            raise LlmProviderError.capability_unsupported(ProviderCapability.MCP)
        case ToolSearch():
            raise LlmProviderError.capability_unsupported(ProviderCapability.TOOL_SEARCH)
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


def _build_chat_body(
    request: LlmRequest,
    *,
    stream: bool,
    dialect: _ChatDialect,
    reasoning_field: ReasoningField | None,
    options: ClientOptions,
) -> dict[str, Any]:
    wire_messages: list[dict[str, Any]] = []
    for msg in request.messages:
        match msg.role:
            case Role.SYSTEM:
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
                            raise LlmProviderError.internal(
                                "system message may contain only text content blocks"
                            )
                        case _:
                            assert_never(block)
                wire_messages.append({"role": "system", "content": "".join(sys_parts)})
            case Role.USER:
                user_parts: list[str] = []
                media_parts: list[dict[str, Any]] = []
                has_media = False
                for block in msg.content:
                    match block:
                        case ToolResultBlock(
                            tool_use_id=tid, output=output, is_error=is_error, media=media
                        ):
                            content = tool_result_output(
                                output,
                                is_error=is_error,
                                text_type="text",
                                media=[_media_part(item, dialect) for item in media],
                            )
                            wire_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tid,
                                    "content": content,
                                }
                            )
                        case TextBlock(text=text):
                            user_parts.append(text)
                            media_parts.append({"type": "text", "text": text})
                        case ImageBlock() | DocumentBlock():
                            has_media = True
                            media_parts.append(_media_part(block, dialect))
                        case (
                            ToolUseBlock()
                            | ThinkingBlock()
                            | RedactedThinkingBlock()
                            | ProviderToolBlock()
                        ):
                            raise LlmProviderError.internal(
                                "user message may contain only text, image, document "
                                "or tool_result blocks"
                            )
                        case _:
                            assert_never(block)
                user_text = "".join(user_parts)
                if has_media:
                    wire_messages.append({"role": "user", "content": media_parts})
                elif user_text:
                    wire_messages.append({"role": "user", "content": user_text})
            case Role.ASSISTANT:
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
                                    "function": {
                                        "name": name,
                                        "arguments": json_in_string(inp),
                                    },
                                }
                            )
                        # Never into the visible `content`. A block with another vendor's signature
                        # or encrypted value means nothing to this one, so it is left out.
                        case ThinkingBlock(text=text, signature=None, encrypted=None):
                            reasoning_parts.append(text)
                        case ThinkingBlock(encrypted=str(encrypted)):
                            reasoning_details.extend(_parse_reasoning_details(encrypted))
                        # Chat Completions has no block of its own for a provider's tools.
                        case ThinkingBlock() | RedactedThinkingBlock() | ProviderToolBlock():
                            pass
                        case ImageBlock() | DocumentBlock() | ToolResultBlock():
                            raise LlmProviderError.internal(
                                "assistant message cannot contain image, document "
                                "or tool_result blocks"
                            )
                        case _:
                            assert_never(block)
                asst_text = "".join(asst_parts)
                obj: dict[str, Any] = {"role": "assistant"}
                if asst_text or not tool_calls:
                    obj["content"] = asst_text
                if tool_calls:
                    obj["tool_calls"] = tool_calls
                reasoning_text = "".join(reasoning_parts)
                match dialect:
                    case _ChatDialect.OPENROUTER:
                        if reasoning_details:
                            obj["reasoning_details"] = reasoning_details
                        elif reasoning_text:
                            obj["reasoning"] = reasoning_text
                    case _ChatDialect.GENERIC_COMPAT | _ChatDialect.AZURE:
                        # Only in the field the profile names, which an Azure profile cannot: some
                        # servers refuse a field they do not know.
                        if reasoning_field is not None and reasoning_text:
                            obj[reasoning_field.value] = reasoning_text
                    case _:
                        assert_never(dialect)
                wire_messages.append(obj)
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
            *(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                        "strict": (
                            is_strict_conformant(t.input_schema) if t.strict is None else t.strict
                        ),
                    },
                }
                for t in request.tools
            ),
            *(_openrouter_tool(t) for t in request.provider_tools),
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
                body["tool_choice"] = {"type": "function", "function": {"name": name}}
            case _:
                assert_never(tc)
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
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
    if request.sampling.temperature is not None:
        body["temperature"] = request.sampling.temperature
    if request.sampling.top_p is not None:
        body["top_p"] = request.sampling.top_p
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
                continue
            for key, value in item.items():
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


def _parse_chat_usage(usage_val: Any) -> TokenUsage:
    if not isinstance(usage_val, dict):
        return TokenUsage()
    input_tokens = as_token_count(usage_val.get("prompt_tokens"))
    output_tokens = as_token_count(usage_val.get("completion_tokens"))
    details = usage_val.get("prompt_tokens_details")
    cached_tokens = as_token_count(details.get("cached_tokens")) if isinstance(details, dict) else 0
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        web_search_requests=(
            as_token_count_or_none(calls.get("web_search_requests"))
            if isinstance(calls := usage_val.get("server_tool_use_details"), dict)
            else None
        ),
    )


def _format_decimal_cost(cost: Any) -> str | None:
    if isinstance(cost, str):
        return cost
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        if isinstance(cost, float) and not math.isfinite(cost):
            raise LlmProviderError.parse("OpenRouter usage.cost is not a finite number")
        return format(Decimal(str(cost)).normalize(), "f")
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


def _map_chat_finish_reason(raw: Any) -> FinishReason:
    if raw is None or raw == "stop":
        return FinishReasonEndTurn()
    if raw == "length":
        return FinishReasonMaxTokens()
    if raw in ("tool_calls", "function_call"):
        return FinishReasonToolUse()
    if raw == "content_filter":
        return FinishReasonFiltered(reason=SafetyCategorySafety())
    if isinstance(raw, str):
        return FinishReasonFiltered(reason=SafetyCategoryOther(reason=raw))
    return FinishReasonEndTurn()


def _parse_chat_body(
    val: dict[str, Any],
    fallback_model: str,
    *,
    is_openrouter: bool,
) -> LlmResponse:
    content: list[ContentBlock] = []
    saw_refusal = False
    saw_tool_call = False

    choices = val.get("choices")
    choice = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict)
        else None
    )
    raw_fr = choice.get("finish_reason") if choice is not None else None
    is_cut_off = raw_fr in _ENDS_MID_CALL

    if choice is not None:
        msg = choice.get("message")
        if isinstance(msg, dict):
            reasoning = _reasoning_text(msg)
            if reasoning is not None:
                content.append(ThinkingBlock(text=reasoning))
            refusal = msg.get("refusal")
            if isinstance(refusal, str) and refusal:
                saw_refusal = True
                content.append(TextBlock(text=refusal))
            else:
                text = msg.get("content")
                if isinstance(text, str) and text:
                    content.append(TextBlock(text=text, citations=_annotation_citations(msg)))
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for i, tc in enumerate(tcs):
                        if not isinstance(tc, dict):
                            continue
                        # Only the last call can be cut off (spec §7).
                        cut_off = is_cut_off and i == len(tcs) - 1
                        raw_id = tc.get("id")
                        tc_id = raw_id if isinstance(raw_id, str) else ""
                        func = tc.get("function")
                        func_dict = func if isinstance(func, dict) else {}
                        raw_name = func_dict.get("name")
                        name = raw_name if isinstance(raw_name, str) else ""
                        raw_args = func_dict.get("arguments")
                        args_str = raw_args if isinstance(raw_args, str) else ""
                        if not args_str:
                            if cut_off:
                                continue
                            inp: dict[str, Any] = {}
                        else:
                            try:
                                parsed = _loads_strict_json(args_str)
                            except (ValueError, RecursionError) as exc:
                                if cut_off:
                                    continue
                                raise LlmProviderError.parse(
                                    "Chat Completions tool arguments must be a JSON object"
                                ) from exc
                            if parsed is None and not cut_off:
                                parsed = {}  # a tool without arguments (spec §7)
                            if not isinstance(parsed, dict):
                                if cut_off:
                                    continue
                                raise LlmProviderError.parse(
                                    "Chat Completions tool arguments must be a JSON object"
                                )
                            inp = parsed
                        saw_tool_call = True
                        content.append(ToolUseBlock(id=tc_id, name=name, input=inp, signature=None))
            if is_openrouter:
                encrypted = _ReasoningDetails.from_message(msg).take()
                if encrypted is not None:
                    # As the aggregator does: the value joins the thinking block it follows, and a
                    # tool call ends that block even when it is dropped as truncated.
                    tcs = msg.get("tool_calls")
                    called = isinstance(tcs, list) and bool(tcs)
                    last = content[-1] if content and not called else None
                    if isinstance(last, ThinkingBlock):
                        content[-1] = replace(last, encrypted=encrypted)
                    else:
                        content.append(ThinkingBlock(text="", encrypted=encrypted))

    finish_reason: FinishReason
    if saw_refusal:
        finish_reason = FinishReasonFiltered(reason=SafetyCategorySafety())
    else:
        finish_reason = _map_chat_finish_reason(raw_fr)
    # As the stream aggregator does (spec §4.2): only end_turn becomes tool_use.
    if saw_tool_call and isinstance(finish_reason, FinishReasonEndTurn):
        finish_reason = FinishReasonToolUse()

    raw_model = val.get("model")
    model_id = raw_model if isinstance(raw_model, str) and raw_model else fallback_model

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=_parse_chat_usage(val.get("usage")),
        model_id=model_id,
        upstream_route=_parse_openrouter_route(val) if is_openrouter else None,
    )


def parse_openai_transcript(
    raw_body: bytes, model: str, *, is_openrouter: bool
) -> TranscriptionResponse:
    """Reads a `transcribe` answer of OpenAI's dialect (spec §7.3)."""
    val = read_answer(raw_body, "transcription")
    error = val.get("error")
    if isinstance(error, dict):
        raw = raw_body.decode("utf-8", errors="replace")
        raise _classify_chat_error_object(error, raw, model=model, is_openrouter=is_openrouter)
    transcript = read_openai_transcript(val)
    route = _parse_openrouter_route(val) if is_openrouter else None
    return replace(transcript, upstream_route=route)


def parse_openai_images(raw_body: bytes, model: str, *, is_openrouter: bool) -> ImageResponse:
    """Reads a `generate_image` answer of OpenAI's dialect (spec §7.4)."""
    val = read_answer(raw_body, "image")
    error = val.get("error")
    if isinstance(error, dict):
        raw = raw_body.decode("utf-8", errors="replace")
        raise refused_prompt(raw_body) or _classify_chat_error_object(
            error, raw, model=model, is_openrouter=is_openrouter
        )
    route = _parse_openrouter_route(val) if is_openrouter else None
    return replace(read_openai_images(val), upstream_route=route)


def parse_openai_embeddings(
    raw_body: bytes, request: EmbeddingRequest, *, is_openrouter: bool
) -> EmbeddingResponse:
    """Reads an `embed` answer of OpenAI's dialect (spec §7.2)."""
    val = read_answer(raw_body, "embeddings")
    error = val.get("error")
    if isinstance(error, dict):
        raw = raw_body.decode("utf-8", errors="replace")
        raise _classify_chat_error_object(
            error, raw, model=request.model, is_openrouter=is_openrouter
        )
    model = val.get("model")
    return EmbeddingResponse(
        embeddings=vectors_in_order(val.get("data"), "embedding", request),
        model=model if isinstance(model, str) and model else None,
        usage=embedding_usage(val.get("usage"), "prompt_tokens"),
        upstream_route=_parse_openrouter_route(val) if is_openrouter else None,
    )


def _classify_chat_error_object(
    err_obj: dict[str, Any], raw: str, *, model: str, is_openrouter: bool
) -> LlmProviderError:
    """Classify a top-level ``error`` object sent in place of a completion.

    It arrives as a mid-stream error chunk or as a unary ``2xx`` body (OpenRouter sends one
    when the upstream provider fails after the headers went out). Both forms of one failure
    get one kind (spec §7, Chat Completions).
    """
    if is_openrouter and (message := _provider_message(err_obj)) is not None:
        err_obj = {**err_obj, "message": message}
    raw_code = err_obj.get("code")
    code = raw_code if isinstance(raw_code, str) else None
    status = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
    raw_ty = err_obj.get("type")
    err_ty = raw_ty if isinstance(raw_ty, str) else None
    raw_msg = err_obj.get("message")
    msg = raw_msg if isinstance(raw_msg, str) else raw
    if is_openrouter and status is not None:
        or_err = _classify_openrouter_error_object(status, err_obj, raw, model)
        if or_err is not None:
            return or_err
    if (status is None or status == 400) and is_openai_context_overflow(code, err_ty, msg):
        return LlmProviderError.context_exceeded(model=model)
    quota = not is_openrouter and is_openai_quota_code(code)
    if quota or status == 429 or err_ty == "rate_limit_error" or code == "rate_limit_exceeded":
        return LlmProviderError.rate_limited(
            RateLimitReason.QUOTA if quota else RateLimitReason.RATE
        )
    formatted = f"{code}: {msg}" if code else msg
    # The vendor's type names the error; the status is a field of its own.
    if status is not None and 500 <= status <= 599:
        return LlmProviderError.transient(
            status=status, detail=f"{err_ty}: {formatted}" if err_ty else formatted
        )
    if err_ty in ("server_error", "api_error", "overloaded_error"):
        return LlmProviderError.transient(
            status=529 if err_ty == "overloaded_error" else 500,
            detail=f"{err_ty}: {formatted}",
        )
    return LlmProviderError.status_error(
        status=status if status is not None else 400,
        message=formatted,
    )


class _ChatStreamTranslator:
    def __init__(self, *, is_openrouter: bool, model: str) -> None:
        self._is_openrouter = is_openrouter
        self._model = model
        self._open_tool: tuple[int, str] | None = None
        self._open_tool_args: list[str] = []
        self._saw_refusal: bool = False
        self._finish_emitted: bool = False
        self._reasoning_details = _ReasoningDetails()

    def _take_reasoning_details(self) -> list[StreamingChunk]:
        """The collected ``reasoning_details``, sent once the answer's last block has ended."""
        encrypted = self._reasoning_details.take()
        return [] if encrypted is None else [ThinkingEncryptedChunk(encrypted=encrypted)]

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        if not data:
            return []
        chunks: list[StreamingChunk] = []
        if data == "[DONE]":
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
                chunks.append(MessageDeltaChunk(finish_reason=fr, usage=None))
            return chunks

        try:
            val = _loads_strict_json(data)
        except (ValueError, RecursionError) as exc:
            raise LlmProviderError.parse(f"invalid Chat SSE JSON: {exc}") from exc
        if not isinstance(val, dict):
            return []

        err_obj = val.get("error")
        if isinstance(err_obj, dict):
            raise _classify_chat_error_object(
                err_obj, data, model=self._model, is_openrouter=self._is_openrouter
            )

        m = val.get("model")
        if isinstance(m, str) and m:
            chunks.append(ModelIdChunk(model=m))
        if self._is_openrouter:
            route = _parse_openrouter_route(val)
            if route is not None:
                chunks.append(UpstreamRouteChunk(route=route))

        choices = val.get("choices")
        choice = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else None
        )
        if choice is not None:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                reasoning = _reasoning_text(delta)
                if reasoning is not None:
                    chunks.append(ThinkingDeltaChunk(text=reasoning))
                if self._is_openrouter and not self._finish_emitted:
                    self._reasoning_details.add_delta(delta)
                refusal = delta.get("refusal")
                if isinstance(refusal, str) and refusal:
                    self._saw_refusal = True
                    chunks.append(TextDeltaChunk(text=refusal))
                text = delta.get("content")
                if isinstance(text, str) and text:
                    chunks.append(TextDeltaChunk(text=text))
                chunks.extend(CitationChunk(citation=c) for c in _annotation_citations(delta))
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if not isinstance(tc, dict):
                            continue
                        idx = as_nonneg_int(tc.get("index"))
                        func = tc.get("function")
                        func_dict = func if isinstance(func, dict) else {}
                        raw_id = tc.get("id")
                        explicit_id = raw_id if isinstance(raw_id, str) and raw_id else None
                        raw_name = func_dict.get("name")
                        name = raw_name if isinstance(raw_name, str) and raw_name else None
                        if name is not None:
                            is_same_open = (
                                self._open_tool is not None
                                and self._open_tool[0] == idx
                                and (explicit_id is None or self._open_tool[1] == explicit_id)
                            )
                            if not is_same_open:
                                if self._open_tool is not None:
                                    chunks.append(ToolUseStopChunk())
                                tc_id = (
                                    explicit_id
                                    if explicit_id is not None
                                    else f"chat-call:{uuid.uuid4()}"
                                )
                                self._open_tool = (idx, tc_id)
                                self._open_tool_args = []
                                chunks.append(ToolUseStartChunk(id=tc_id, name=name))
                        if self._open_tool is not None and self._open_tool[0] == idx:
                            args = func_dict.get("arguments")
                            if isinstance(args, str) and args:
                                self._open_tool_args.append(args)
                                chunks.append(ToolUseDeltaChunk(partial_args=args))

            raw_fr = choice.get("finish_reason")
            if isinstance(raw_fr, str):
                if self._open_tool is not None:
                    self._open_tool = None
                    if raw_fr not in _ENDS_MID_CALL or _is_json_object(
                        "".join(self._open_tool_args)
                    ):
                        chunks.append(ToolUseStopChunk())
                chunks.extend(self._take_reasoning_details())
                self._finish_emitted = True
                fr = (
                    FinishReasonFiltered(reason=SafetyCategorySafety())
                    if self._saw_refusal
                    else _map_chat_finish_reason(raw_fr)
                )
                chunks.append(
                    MessageDeltaChunk(
                        finish_reason=fr,
                        usage=None,
                    )
                )

        usage_val = val.get("usage")
        if usage_val is not None:
            chunks.append(MessageDeltaChunk(finish_reason=None, usage=_parse_chat_usage(usage_val)))
        return chunks

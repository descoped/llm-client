from __future__ import annotations

from collections.abc import Mapping
from typing import Any, assert_never
from urllib.parse import quote

from descoped_llm_client.adapters._common import (
    TextBlocks,
    as_nonneg_int,
    as_token_count,
    as_token_count_or_none,
    citations_in,
    classify_generic_status,
    extract_single_system_text,
    has_mcp,
    is_well_formed,
    json_body,
    mcp_token,
    non_empty_str,
    rate_limit_reason,
    set_options,
    sum_token_counts,
    text_and_media,
    wire_domains,
    wire_location,
)
from descoped_llm_client.adapters._provider_options import with_options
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
    toolsets_by_id,
)
from descoped_llm_client.sse import SseEvent
from descoped_llm_client.types import (
    Base64Source,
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
    FinishReasonMaxTokens,
    FinishReasonPaused,
    FinishReasonStopSequence,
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
    ProviderCapability,
    ProviderKind,
    ProviderTool,
    ProviderToolBlock,
    ProviderToolChunk,
    ReasoningEffort,
    RedactedThinkingBlock,
    RedactedThinkingChunk,
    ResponseFormatAuto,
    ResponseFormatJsonSchema,
    Role,
    SafetyCategory,
    SafetyCategoryBio,
    SafetyCategoryCyber,
    SafetyCategoryFrontierLlm,
    SafetyCategoryGeneralHarms,
    SafetyCategoryOther,
    SafetyCategorySafety,
    StreamingChunk,
    TextBlock,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingSignatureChunk,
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

ANTHROPIC_DEFAULT_BASE_URL: str = "https://api.anthropic.com"
ANTHROPIC_VERSION: str = "2023-06-01"
ANTHROPIC_OAUTH_BETA: str = "oauth-2025-04-20"
#: The beta of Anthropic's MCP connector, sent when a request has MCP servers (spec §7).
ANTHROPIC_MCP_BETA: str = "mcp-client-2026-11-21"

_DEFAULT_CAPABILITIES: frozenset[ProviderCapability] = frozenset(
    {
        ProviderCapability.BASIC_COMPLETION,
        ProviderCapability.STREAMING,
        ProviderCapability.TOOL_USE,
        ProviderCapability.STRUCTURED_OUTPUTS,
        ProviderCapability.MULTI_TURN_REASONING,
        ProviderCapability.PROMPT_CACHING,
        ProviderCapability.WEB_SEARCH,
        ProviderCapability.WEB_FETCH,
        ProviderCapability.CODE_EXECUTION,
        ProviderCapability.MCP,
        ProviderCapability.TOOL_SEARCH,
        ProviderCapability.COMPUTER_USE,
    }
)


class AnthropicProvider(LlmProvider):
    """Anthropic Messages API (/v1/messages) adapter."""

    def __init__(
        self,
        profile: ProviderProfile,
        credential: ProviderCredential | None,
        options: ClientOptions | None = None,
    ) -> None:
        if profile.kind is not ProviderKind.ANTHROPIC:
            raise LlmProviderError.configuration(
                "AnthropicProvider requires ProviderKind.ANTHROPIC"
            )
        if credential is None:
            raise LlmProviderError.configuration("anthropic provider requires a credential")
        cloned: ApiKeyCredential | OauthBearerCredential
        match credential:
            # Separate arms so `ty` narrows the overloaded `_clone_credential` return type.
            case ApiKeyCredential():
                cloned = _clone_credential(credential)
            case OauthBearerCredential():
                cloned = _clone_credential(credential)
            case GcpAdcCredential():
                raise LlmProviderError.configuration(
                    f"anthropic provider rejects credential auth mode "
                    f"'{credential.auth_mode().value}'"
                )
            case _:
                assert_never(credential)

        opts = options if options is not None else ClientOptions()
        self._profile = profile
        self._credential: ApiKeyCredential | OauthBearerCredential = cloned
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

    def _endpoint_url(self) -> str:
        base = self._profile.base_url or ANTHROPIC_DEFAULT_BASE_URL
        return f"{base}/v1/messages"

    def _models_url(self, after_id: str | None) -> str:
        base = self._profile.base_url or ANTHROPIC_DEFAULT_BASE_URL
        if after_id is not None:
            return f"{base}/v1/models?limit=1000&after_id={quote(after_id, safe='')}"
        return f"{base}/v1/models?limit=1000"

    def _auth_and_version_headers(self, *, mcp: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {"anthropic-version": ANTHROPIC_VERSION}
        betas: list[str] = []
        cred = self._credential
        match cred:
            case ApiKeyCredential():
                headers["x-api-key"] = cred._expose_key()
            case OauthBearerCredential():
                headers["authorization"] = f"Bearer {cred._expose_token()}"
                betas.append(ANTHROPIC_OAUTH_BETA)
            case _:
                assert_never(cred)
        if mcp:
            betas.append(ANTHROPIC_MCP_BETA)
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
        return headers

    def _headers(self, *, stream: bool, mcp: bool) -> dict[str, str]:
        headers = self._auth_and_version_headers(mcp=mcp)
        headers["content-type"] = "application/json"
        if stream:
            headers["accept"] = "text/event-stream"
        return headers

    def name(self) -> str:
        return self._profile.id

    def kind(self) -> ProviderKind:
        return ProviderKind.ANTHROPIC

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
        body = _build_anthropic_body(req, stream=False)
        mcp = has_mcp(req)

        model = req.model

        def parse(raw_body: bytes) -> LlmResponse:
            try:
                val = _loads_strict_json(raw_body)
            except (ValueError, RecursionError) as exc:
                raise LlmProviderError.parse(f"invalid Anthropic JSON: {exc}") from exc
            if not isinstance(val, dict):
                raise LlmProviderError.parse("invalid Anthropic JSON: root must be object")
            return _parse_anthropic_body(val, model)

        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(model),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(),
                headers=self._headers(stream=False, mcp=mcp),
                content=json_body(body),
            ),
            lambda resp: _classify_anthropic_error(resp, model),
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
        body = _build_anthropic_body(req, stream=True)
        mcp = has_mcp(req)

        head = await self._egress.stream(
            cancel,
            CallSpec.dispatch_stream(req.model),
            # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
            lambda client: client.build_request(
                "POST",
                self._endpoint_url(),
                headers=self._headers(stream=True, mcp=mcp),
                content=json_body(body),
            ),
            lambda resp: _classify_anthropic_error(resp, req.model),
        )

        initial = [ModelIdChunk(model=req.model)]
        translator = _AnthropicStreamTranslator(model=req.model)
        return self._egress.iter_sse_stream(head, initial, cancel, translator.translate)

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration("provider has been closed")

        models: list[ModelInfo] = []
        seen_cursors: set[str] = set()
        after_id: str | None = None
        call = CallSpec.list_models()

        for page in range(1, MAX_MODEL_LIST_PAGES + 1):
            val = await self._egress.unary(
                cancel,
                call,
                # Written at each attempt, once it is admitted (spec §6.2.1, step 2).
                lambda client, _cursor=after_id: client.build_request(
                    "GET", self._models_url(_cursor), headers=self._auth_and_version_headers()
                ),
                lambda resp: _classify_anthropic_error(resp, ""),
                _parse_models_page,
                lambda _page: None,
            )
            if not isinstance(val, dict):
                raise LlmProviderError.parse("Anthropic models response missing 'data' array")
            items = val.get("data")
            if not isinstance(items, list):
                raise LlmProviderError.parse("Anthropic models response missing 'data' array")

            for item in items:
                if not isinstance(item, dict):
                    raise LlmProviderError.parse("Anthropic models entry must be an object")
                raw_id = item.get("id")
                if not isinstance(raw_id, str) or not raw_id:
                    raise LlmProviderError.parse("Anthropic models entry missing non-empty 'id'")
                raw_dn = item.get("display_name")
                display_name = raw_dn if isinstance(raw_dn, str) and raw_dn else None
                models.append(
                    ModelInfo(
                        id=raw_id,
                        display_name=display_name,
                        context_window=as_token_count_or_none(item.get("max_input_tokens")),
                        max_output=as_token_count_or_none(item.get("max_tokens")),
                        input_modalities=_published_input(item),
                        reasoning_efforts=_published_efforts(item),
                        structured_outputs=_supported(item, "structured_outputs"),
                        web_search=_supported(item, "server_tools", "web_search"),
                        code_execution=_supported(item, "server_tools", "code_execution"),
                    )
                )

            has_more = val.get("has_more") is True
            if not has_more:
                return models

            last_id = val.get("last_id")
            if not isinstance(last_id, str) or not last_id:
                raise LlmProviderError.parse(
                    "Anthropic models response set has_more=true without non-empty last_id"
                )
            if not is_well_formed(last_id):
                raise LlmProviderError.parse(
                    "Anthropic models list last_id cursor is not well-formed Unicode"
                )
            if last_id in seen_cursors:
                raise LlmProviderError.parse("Anthropic models list repeated last_id cursor")
            seen_cursors.add(last_id)
            if page >= MAX_MODEL_LIST_PAGES:
                raise LlmProviderError.parse(
                    f"Anthropic models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
                )
            after_id = last_id

        raise LlmProviderError.parse(
            f"Anthropic models list exceeded maximum of {MAX_MODEL_LIST_PAGES} pages"
        )

    async def aclose(self) -> None:
        self._closed = True
        try:
            self._credential.close()
        finally:
            await self._egress.aclose()


def _media_block(block: ImageBlock | DocumentBlock) -> dict[str, Any]:
    """An image or a document as one block."""
    wire: dict[str, Any] = {"type": block.kind, "source": _media_source(block.source)}
    if isinstance(block, DocumentBlock) and block.filename is not None:
        wire["title"] = block.filename
    return wire


def _media_source(source: MediaSource) -> dict[str, Any]:
    match source:
        case Base64Source(media_type=media_type, data=data):
            return {"type": "base64", "media_type": media_type, "data": data}
        case UrlSource(url=url):
            return {"type": "url", "url": url}
        case _:
            assert_never(source)


def _continues_paused_answer(message: Message) -> bool:
    """An answer with a provider tool can be the last message: Anthropic goes on with it (§7)."""
    return message.role is Role.ASSISTANT and any(
        isinstance(block, ProviderToolBlock)
        and block.provider is ProviderKind.ANTHROPIC
        and _is_message_block(block.data)
        for block in message.content
    )


def _is_message_block(data: Mapping[str, Any]) -> bool:
    """The ``container`` of an answer is no block of its message, so it is not sent back (§7)."""
    return "container" not in data


def _wire_citations(citations: tuple[Citation, ...]) -> list[dict[str, Any]]:
    """The citations Anthropic gave, which it wants back with their text."""
    return [
        {
            "type": "web_search_result_location",
            "cited_text": c.cited_text or "",
            "url": c.url,
            "title": c.title,
            "encrypted_index": c.encrypted,
        }
        for c in citations
        if c.encrypted is not None
    ]


def _wire_provider_tool(tool: ProviderTool) -> list[dict[str, Any]]:
    """The entries of ``tools`` for one provider tool: one per MCP server, one for any other."""
    match tool:
        case WebSearch():
            return [
                set_options(
                    type="web_search_20250305",
                    name="web_search",
                    max_uses=tool.max_uses,
                    allowed_domains=wire_domains(tool.allowed_domains),
                    blocked_domains=wire_domains(tool.blocked_domains),
                    user_location=wire_location(tool.user_location),
                )
            ]
        case WebFetch():
            return [
                set_options(
                    type="web_fetch_20250910",
                    name="web_fetch",
                    max_uses=tool.max_uses,
                    allowed_domains=wire_domains(tool.allowed_domains),
                    blocked_domains=wire_domains(tool.blocked_domains),
                    max_content_tokens=tool.max_content_tokens,
                )
            ]
        case CodeExecution():
            return [{"type": "code_execution_20250825", "name": "code_execution"}]
        case FileSearch():
            # Refused pre-flight (spec §2.5 step 5): Anthropic has no such tool.
            raise LlmProviderError.capability_unsupported(ProviderCapability.FILE_SEARCH)
        case Mcp(servers=servers):
            return [_mcp_toolset(server) for server in servers]
        case ToolSearch():
            # The BM25 variant takes a query in words, as OpenAI's search does (spec §7).
            return [{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}]
        case _:
            assert_never(tool)


def _mcp_toolset(server: McpServer) -> dict[str, Any]:
    """The ``mcp_toolset`` of one server; its allowlist turns every other tool off (spec §7)."""
    toolset: dict[str, Any] = {"type": "mcp_toolset", "mcp_server_name": server.name}
    default_config: dict[str, Any] = {}
    if server.allowed_tools is not None:
        default_config["enabled"] = False
    # The tools of ``configs`` take the default's ``defer_loading`` (spec §7).
    if server.defer_loading is True:
        default_config["defer_loading"] = True
    if default_config:
        toolset["default_config"] = default_config
    if server.allowed_tools is not None:
        toolset["configs"] = {name: {"enabled": True} for name in server.allowed_tools}
    return toolset


def _mcp_server(server: McpServer) -> dict[str, Any]:
    """One server of the top-level ``mcp_servers``, with its token when it has one."""
    wire: dict[str, Any] = {"type": "url", "url": server.url, "name": server.name}
    if server.authorization is not None:
        wire["authorization_token"] = mcp_token(server.authorization)
    return wire


def _toolset_name(toolset: str | None) -> dict[str, Any]:
    """The toolset of a call as Anthropic's field; another provider's mark is left out."""
    return {"toolset_name": toolset} if toolset in ("computer", "browser") else {}


def _wire_computer_use(computer_use: ComputerUse) -> dict[str, Any]:
    match computer_use.environment:
        case ComputerEnvironment.BROWSER:
            toolset = "browser_toolset_20260801"
        case ComputerEnvironment.DESKTOP:
            toolset = "computer_toolset_20260801"
        case ComputerEnvironment.MOBILE:
            # Refused pre-flight (spec §2.5 step 12).
            raise LlmProviderError.configuration(
                "Anthropic's computer use has a desktop and a browser, no mobile"
            )
        case _:
            assert_never(computer_use.environment)
    wire: dict[str, Any] = {"type": toolset}
    if computer_use.excluded_actions:
        wire["configs"] = {action: {"enabled": False} for action in computer_use.excluded_actions}
    return wire


def _build_anthropic_body(request: LlmRequest, *, stream: bool) -> dict[str, Any]:
    system_text = extract_single_system_text(request.messages)
    non_system = [m for m in request.messages if m.role is not Role.SYSTEM]
    if not non_system or not (
        non_system[-1].role is Role.USER or _continues_paused_answer(non_system[-1])
    ):
        raise LlmProviderError.internal(
            "Anthropic conversation must end on a user turn or a paused answer"
        )

    toolsets = toolsets_by_id(request.messages)
    messages: list[dict[str, Any]] = []
    for msg in non_system:
        match msg.role:
            case Role.USER:
                role = "user"
            case Role.ASSISTANT:
                role = "assistant"
            case Role.SYSTEM:
                continue
            case _:
                assert_never(msg.role)

        blocks: list[dict[str, Any]] = []
        for block in msg.content:
            match block:
                case TextBlock(text=text, citations=citations):
                    text_block: dict[str, Any] = {"type": "text", "text": text}
                    if wire_citations := _wire_citations(citations):
                        text_block["citations"] = wire_citations
                    blocks.append(text_block)
                case ProviderToolBlock(provider=provider, data=tool_data):
                    if provider is ProviderKind.ANTHROPIC and _is_message_block(tool_data):
                        blocks.append(tool_data)
                case ImageBlock() | DocumentBlock():
                    blocks.append(_media_block(block))
                case ToolUseBlock(id=id_, name=name, input=inp, toolset=toolset):
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": id_,
                            "name": name,
                            "input": inp,
                            **_toolset_name(toolset),
                        }
                    )
                case ToolResultBlock(
                    tool_use_id=tid, output=output, is_error=is_error, media=media, data=own
                ):
                    media_blocks = [_media_block(item) for item in media]
                    if own is not None:
                        media_blocks.append(own)
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tid,
                            "content": text_and_media(output, "text", media_blocks),
                            "is_error": is_error,
                            **_toolset_name(toolsets.get(tid)),
                        }
                    )
                case ThinkingBlock(text=text, signature=sig):
                    if not sig:
                        raise LlmProviderError.configuration(
                            "replayed Anthropic thinking block requires a non-empty signature"
                        )
                    blocks.append(
                        {
                            "type": "thinking",
                            "thinking": text,
                            "signature": sig,
                        }
                    )
                case RedactedThinkingBlock(data=data):
                    blocks.append({"type": "redacted_thinking", "data": data})
                case _:
                    assert_never(block)
        messages.append({"role": role, "content": blocks})

    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": messages,
    }
    if system_text is not None:
        body["system"] = system_text
    if stream:
        body["stream"] = True
    if request.prompt_caching:
        body["cache_control"] = {"type": "ephemeral"}
    if request.tools or request.provider_tools or request.computer_use is not None:
        body["tools"] = [
            *(
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                    **({} if t.strict is None else {"strict": t.strict}),
                    **({"defer_loading": True} if t.defer_loading is True else {}),
                }
                for t in request.tools
            ),
            *(entry for t in request.provider_tools for entry in _wire_provider_tool(t)),
            *([] if request.computer_use is None else [_wire_computer_use(request.computer_use)]),
        ]
    for provider_tool in request.provider_tools:
        if isinstance(provider_tool, CodeExecution) and provider_tool.container is not None:
            body["container"] = provider_tool.container
        if isinstance(provider_tool, Mcp):
            body["mcp_servers"] = [_mcp_server(server) for server in provider_tool.servers]
    if request.tool_choice is not None:
        tc = request.tool_choice
        match tc:
            case ToolChoiceAuto():
                body["tool_choice"] = {"type": "auto"}
            case ToolChoiceNone():
                body["tool_choice"] = {"type": "none"}
            case ToolChoiceRequired():
                body["tool_choice"] = {"type": "any"}
            case ToolChoiceTool(name=name):
                body["tool_choice"] = {"type": "tool", "name": name}
            case _:
                assert_never(tc)
    output_config: dict[str, Any] = {}
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
            pass
        case ResponseFormatJsonSchema(schema=schema):
            output_config["format"] = {"type": "json_schema", "schema": schema}
        case _:
            assert_never(rf)
    if request.reasoning is not None:
        # Budget-free controls: `budget_tokens` is deprecated on Claude 4.6 and rejected from 4.7.
        effort = request.reasoning
        match effort:
            case ReasoningEffort.NONE:
                body["thinking"] = {"type": "disabled"}
            case ReasoningEffort.MINIMAL | ReasoningEffort.LOW:
                body["thinking"] = {"type": "adaptive"}
                output_config["effort"] = "low"
            case ReasoningEffort.MEDIUM:
                body["thinking"] = {"type": "adaptive"}
                output_config["effort"] = "medium"
            case ReasoningEffort.HIGH:
                body["thinking"] = {"type": "adaptive"}
                output_config["effort"] = "high"
            case ReasoningEffort.XHIGH:
                body["thinking"] = {"type": "adaptive"}
                output_config["effort"] = "xhigh"
            case ReasoningEffort.MAX:
                body["thinking"] = {"type": "adaptive"}
                output_config["effort"] = "max"
            case _:
                assert_never(effort)
    if output_config:
        body["output_config"] = output_config
    if request.sampling.temperature is not None:
        body["temperature"] = request.sampling.temperature
    if request.sampling.top_p is not None:
        body["top_p"] = request.sampling.top_p
    if request.sampling.top_k is not None:
        body["top_k"] = request.sampling.top_k
    return with_options(body, request.provider_options)


def _parse_anthropic_usage(usage_val: Any) -> TokenUsage:
    if not isinstance(usage_val, dict):
        return TokenUsage()
    base_in = as_token_count(usage_val.get("input_tokens"))
    cache_create = as_token_count(usage_val.get("cache_creation_input_tokens"))
    cache_read = as_token_count(usage_val.get("cache_read_input_tokens"))
    output_tokens = as_token_count(usage_val.get("output_tokens"))
    return TokenUsage(
        input_tokens=sum_token_counts(base_in, cache_create, cache_read),
        output_tokens=output_tokens,
        cached_tokens=cache_read,
        web_search_requests=_web_searches(usage_val),
    )


def _web_searches(usage: Mapping[str, Any]) -> int | None:
    calls = usage.get("server_tool_use")
    return (
        as_token_count_or_none(calls.get("web_search_requests"))
        if isinstance(calls, dict)
        else None
    )


def _parse_citation(location: dict[str, Any]) -> Citation | None:
    """A search result that backs a text; other kinds of location have no URL."""
    url = non_empty_str(location.get("url"))
    if location.get("type") != "web_search_result_location" or url is None:
        return None
    return Citation(
        url=url,
        title=non_empty_str(location.get("title")),
        cited_text=non_empty_str(location.get("cited_text")),
        encrypted=non_empty_str(location.get("encrypted_index")),
    )


# Blocks of the tools Anthropic runs itself, kept whole.
_PROVIDER_TOOL_BLOCKS = (
    "server_tool_use",
    "web_search_tool_result",
    "web_fetch_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "mcp_tool_listing",
    "mcp_tool_use",
    "mcp_tool_result",
    "tool_search_tool_result",
)


def _container_data(obj: Any) -> dict[str, Any] | None:
    """The container that ran code, which Anthropic names beside the blocks (spec §7)."""
    container = obj.get("container") if isinstance(obj, dict) else None
    return {"container": container} if isinstance(container, dict) else None


def _map_anthropic_stop_reason(stop_reason: Any, stop_details: Any) -> FinishReason:
    if stop_reason is None or stop_reason == "end_turn":
        return FinishReasonEndTurn()
    if stop_reason in ("max_tokens", "model_context_window_exceeded"):
        return FinishReasonMaxTokens()
    if stop_reason == "stop_sequence":
        return FinishReasonStopSequence()
    if stop_reason == "tool_use":
        return FinishReasonToolUse()
    if stop_reason == "pause_turn":
        return FinishReasonPaused()
    if stop_reason == "refusal":
        raw_cat = stop_details.get("category") if isinstance(stop_details, dict) else None
        category: SafetyCategory
        if raw_cat == "cyber":
            category = SafetyCategoryCyber()
        elif raw_cat == "bio":
            category = SafetyCategoryBio()
        elif raw_cat == "frontier_llm":
            category = SafetyCategoryFrontierLlm()
        elif raw_cat == "general_harms":
            category = SafetyCategoryGeneralHarms()
        elif isinstance(raw_cat, str):
            category = SafetyCategoryOther(reason=raw_cat)
        else:
            category = SafetyCategorySafety()
        return FinishReasonFiltered(reason=category)
    if isinstance(stop_reason, str):
        return FinishReasonFiltered(reason=SafetyCategoryOther(reason=stop_reason))
    return FinishReasonEndTurn()


def _parse_anthropic_body(val: dict[str, Any], fallback_model: str) -> LlmResponse:
    content: list[ContentBlock] = []
    blocks = val.get("content")
    if isinstance(blocks, list):
        for b in blocks:
            if not isinstance(b, dict):
                continue
            btype = b.get("type")
            if btype == "text":
                t = b.get("text")
                if isinstance(t, str) and t:
                    content.append(
                        TextBlock(
                            text=t, citations=citations_in(b.get("citations"), _parse_citation)
                        )
                    )
            elif btype == "thinking":
                raw_t = b.get("thinking")
                text = raw_t if isinstance(raw_t, str) else ""
                raw_sig = b.get("signature")
                sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
                content.append(ThinkingBlock(text=text, signature=sig, encrypted=None))
            elif btype == "redacted_thinking":
                d = b.get("data")
                if isinstance(d, str):
                    content.append(RedactedThinkingBlock(data=d))
            elif btype == "tool_use":
                raw_id = b.get("id")
                tid = raw_id if isinstance(raw_id, str) else ""
                raw_name = b.get("name")
                name = raw_name if isinstance(raw_name, str) else ""
                raw_inp = b.get("input")
                if raw_inp is None:
                    inp: dict[str, Any] = {}
                elif isinstance(raw_inp, dict):
                    inp = dict(raw_inp)
                else:
                    raise LlmProviderError.parse("Anthropic tool_use.input must be a JSON object")
                toolset = non_empty_str(b.get("toolset_name"))
                content.append(ToolUseBlock(id=tid, name=name, input=inp, toolset=toolset))
            elif btype in _PROVIDER_TOOL_BLOCKS:
                content.append(ProviderToolBlock(provider=ProviderKind.ANTHROPIC, data=b))

    finish_reason = _map_anthropic_stop_reason(val.get("stop_reason"), val.get("stop_details"))
    # A call cut off by the token limit: a stream never closes its block (spec §7).
    if isinstance(finish_reason, FinishReasonMaxTokens) and content:
        last = content[-1]
        if isinstance(last, ToolUseBlock) or (
            isinstance(last, ProviderToolBlock)
            and last.data.get("type") in ("server_tool_use", "mcp_tool_use")
        ):
            content.pop()
    if (container := _container_data(val)) is not None:
        content.append(ProviderToolBlock(provider=ProviderKind.ANTHROPIC, data=container))
    raw_model = val.get("model")
    model_id = raw_model if isinstance(raw_model, str) and raw_model else fallback_model

    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=_parse_anthropic_usage(val.get("usage")),
        model_id=model_id,
        upstream_route=None,
    )


def _is_anthropic_context_overflow(lower: str) -> bool:
    return (
        lower.startswith("prompt is too long")
        or lower.startswith("input is too long")
        or lower.startswith("input length and `max_tokens` exceed context limit")
    )


class _AnthropicStreamTranslator:
    def __init__(self, *, model: str) -> None:
        self._model = model
        # The `usage` object so far: counts of `message_delta` replace those of `message_start`.
        self._usage: dict[str, Any] = {}
        self._block_kinds: dict[int, str] = {}
        self._text = TextBlocks()
        # The citations of the open text block, which arrive before its text.
        self._citations: list[Citation] = []
        # The open provider tool block and the fragments of its input.
        self._provider_tool: tuple[dict[str, Any], list[str]] | None = None

    def _add_usage(self, usage: Any) -> None:
        """Take over the counts ``usage`` reports; one that is no token count is unreported."""
        if not isinstance(usage, dict):
            return
        for name, value in usage.items():
            reported = _web_searches(usage) if name == "server_tool_use" else value
            if as_token_count_or_none(reported) is not None:
                self._usage[name] = value

    def _close_provider_tool(self, chunks: list[StreamingChunk]) -> None:
        if self._provider_tool is None:
            return
        data, fragments = self._provider_tool
        self._provider_tool = None
        if fragments:
            try:
                tool_input = _loads_strict_json("".join(fragments))
            except (ValueError, RecursionError):
                tool_input = None
            if not isinstance(tool_input, dict):
                raise LlmProviderError.parse(
                    "the input of an Anthropic server tool call must be a JSON object"
                )
            data = {**data, "input": tool_input}
        chunks.append(ProviderToolChunk(provider=ProviderKind.ANTHROPIC, data=data))

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        if not data:
            return []
        try:
            val = _loads_strict_json(data)
        except (ValueError, RecursionError) as exc:
            raise LlmProviderError.parse(f"invalid Anthropic SSE JSON: {exc}") from exc
        if not isinstance(val, dict):
            return []

        raw_ty = val.get("type")
        ty = raw_ty if isinstance(raw_ty, str) else (ev.event or "")
        chunks: list[StreamingChunk] = []

        if ty == "message_start":
            msg = val.get("message")
            if isinstance(msg, dict):
                m = msg.get("model")
                if isinstance(m, str) and m:
                    chunks.append(ModelIdChunk(model=m))
                self._add_usage(msg.get("usage"))
        elif ty == "content_block_start":
            idx = as_nonneg_int(val.get("index"))
            cb = val.get("content_block")
            if isinstance(cb, dict):
                raw_kind = cb.get("type")
                kind = raw_kind if isinstance(raw_kind, str) else ""
                self._block_kinds[idx] = kind
                if kind == "tool_use":
                    raw_id = cb.get("id")
                    tid = raw_id if isinstance(raw_id, str) else ""
                    raw_name = cb.get("name")
                    name = raw_name if isinstance(raw_name, str) else ""
                    toolset = non_empty_str(cb.get("toolset_name"))
                    chunks.append(ToolUseStartChunk(id=tid, name=name, toolset=toolset))
                elif kind == "redacted_thinking":
                    d = cb.get("data")
                    if isinstance(d, str):
                        chunks.append(RedactedThinkingChunk(data=d))
                elif kind in _PROVIDER_TOOL_BLOCKS:
                    self._provider_tool = (cb, [])
        elif ty == "content_block_delta":
            delta = val.get("delta")
            if isinstance(delta, dict):
                dtype = delta.get("type")
                if dtype == "text_delta":
                    t = delta.get("text")
                    if isinstance(t, str) and t:
                        self._text.push(chunks, as_nonneg_int(val.get("index")), t)
                elif dtype == "citations_delta":
                    self._citations += citations_in([delta.get("citation")], _parse_citation)
                elif dtype == "thinking_delta":
                    t = delta.get("thinking")
                    if isinstance(t, str) and t:
                        chunks.append(ThinkingDeltaChunk(text=t))
                elif dtype == "signature_delta":
                    s = delta.get("signature")
                    if isinstance(s, str) and s:
                        chunks.append(ThinkingSignatureChunk(signature=s))
                elif dtype == "input_json_delta":
                    p = delta.get("partial_json")
                    if isinstance(p, str) and p:
                        if self._provider_tool is not None:
                            self._provider_tool[1].append(p)
                        else:
                            chunks.append(ToolUseDeltaChunk(partial_args=p))
        elif ty == "content_block_stop":
            idx = as_nonneg_int(val.get("index"))
            if self._block_kinds.pop(idx, None) == "tool_use":
                chunks.append(ToolUseStopChunk())
            if self._text.is_open(idx):
                chunks.extend(CitationChunk(citation=c) for c in self._citations)
            self._citations = []
            self._close_provider_tool(chunks)
        elif ty == "message_delta":
            delta = val.get("delta")
            stop_reason = delta.get("stop_reason") if isinstance(delta, dict) else None
            stop_details = delta.get("stop_details") if isinstance(delta, dict) else None
            finish_reason = (
                _map_anthropic_stop_reason(stop_reason, stop_details)
                if isinstance(stop_reason, str)
                else None
            )
            usage_val = val.get("usage")
            usage: TokenUsage | None = None
            if isinstance(usage_val, dict):
                self._add_usage(usage_val)
                usage = _parse_anthropic_usage(self._usage)
            if (container := _container_data(delta)) is not None:
                chunks.append(ProviderToolChunk(provider=ProviderKind.ANTHROPIC, data=container))
            chunks.append(MessageDeltaChunk(finish_reason=finish_reason, usage=usage))
        elif ty == "error":
            err_obj = val.get("error")
            err = err_obj if isinstance(err_obj, dict) else {}
            raw_err_ty = err.get("type")
            err_ty = raw_err_ty if isinstance(raw_err_ty, str) else ""
            raw_msg = err.get("message")
            msg = raw_msg if isinstance(raw_msg, str) else data
            if err_ty == "overloaded_error":
                raise LlmProviderError.transient(status=529, detail=f"overloaded_error: {msg}")
            if err_ty == "api_error":
                raise LlmProviderError.transient(status=500, detail=f"api_error: {msg}")
            if err_ty == "rate_limit_error":
                raise LlmProviderError.rate_limited(
                    rate_limit_reason(ProviderKind.ANTHROPIC, data.encode("utf-8"))
                )
            if err_ty == "invalid_request_error" and _is_anthropic_context_overflow(msg.lower()):
                raise LlmProviderError.context_exceeded(model=self._model)
            formatted = f"{err_ty}: {msg}" if err_ty else msg
            raise LlmProviderError.status_error(status=400, message=formatted)
        self._text.after(chunks)
        return chunks


def _parse_models_page(raw_body: bytes) -> object:
    try:
        return _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid Anthropic models JSON: {exc}") from exc


def _classify_anthropic_error(resp: ErrorResponse, model: str) -> LlmProviderError:
    raw = resp.body.decode("utf-8", errors="replace")
    try:
        val = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        val = None
    if isinstance(val, dict) and isinstance(val.get("error"), dict):
        err = val["error"]
        raw_ty = err.get("type")
        ty = raw_ty if isinstance(raw_ty, str) else ""
        raw_msg = err.get("message")
        msg = raw_msg if isinstance(raw_msg, str) else raw
        lower = msg.lower()
        if (
            resp.status == 400
            and ty == "invalid_request_error"
            and _is_anthropic_context_overflow(lower)
        ):
            return LlmProviderError.context_exceeded(model=model)
        formatted = f"{ty}: {msg}" if ty else msg
        return classify_generic_status(resp, formatted)
    return classify_generic_status(resp, raw)


def _published(model: Mapping[str, Any], *path: str) -> Any:
    """The value at ``capabilities.{path}`` of a listed model, or None."""
    value: Any = model.get("capabilities")
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _supported(model: Mapping[str, Any], *path: str) -> bool | None:
    value = _published(model, *path, "supported")
    return value if isinstance(value, bool) else None


def _published_input(model: Mapping[str, Any]) -> tuple[str, ...] | None:
    """The input kinds Anthropic publishes (§7.1): text, which every model takes, and two flags."""
    image, document = _supported(model, "image_input"), _supported(model, "pdf_input")
    if image is None or document is None:
        return None
    return ("text", *(("image",) if image else ()), *(("document",) if document else ()))


def _published_efforts(model: Mapping[str, Any]) -> tuple[ReasoningEffort, ...] | None:
    """The levels a request can set (§7.1). A level goes out together with adaptive thinking."""
    if not isinstance(_published(model, "effort"), dict) or not isinstance(
        _published(model, "thinking", "types"), dict
    ):
        return None
    efforts: list[ReasoningEffort] = []
    if _supported(model, "thinking", "types", "disabled"):
        efforts.append(ReasoningEffort.NONE)
    if _supported(model, "thinking", "types", "adaptive"):
        efforts += [
            level
            for level in (
                ReasoningEffort.LOW,
                ReasoningEffort.MEDIUM,
                ReasoningEffort.HIGH,
                ReasoningEffort.XHIGH,
                ReasoningEffort.MAX,
            )
            if _supported(model, "effort", level.value)
        ]
    return tuple(efforts)

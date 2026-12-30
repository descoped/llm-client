from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, assert_never
from urllib.parse import quote

from descoped_llm_client.adapters._chat import ChatConnection, HttpChat
from descoped_llm_client.adapters._common import (
    StreamBlocks,
    StreamUsage,
    UsageForm,
    answer_in_string,
    as_nonneg_int,
    as_token_count_or_none,
    citations_in,
    classify_generic_status,
    has_mcp,
    json_body,
    mcp_token,
    no_answer,
    no_open_call,
    non_empty_str,
    read_answer,
    read_event,
    reported,
    set_options,
    split_opening_system,
    sum_of,
    text_and_media,
    tool_arguments,
    typed_entry,
    usage_count,
    wire_domains,
    wire_location,
)
from descoped_llm_client.adapters._errors import error_after_head, refuse_upstream_error
from descoped_llm_client.adapters._provider_options import with_options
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
    Provider,
    toolsets_by_id,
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
    ToolChoice,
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
ANTHROPIC_VERSION: str = "2026-10-21"
ANTHROPIC_OAUTH_BETA: str = "oauth-2025-04-20"
#: The beta of Anthropic's MCP connector, sent when a request has MCP servers (spec §7).
ANTHROPIC_MCP_BETA: str = "mcp-client-2026-11-21"

_DEFAULT_CAPABILITIES: frozenset[ChatCapability] = frozenset(
    {
        ChatCapability.STREAMING,
        ChatCapability.TOOL_USE,
        ChatCapability.STRUCTURED_OUTPUTS,
        ChatCapability.PROMPT_CACHING,
        ChatCapability.WEB_SEARCH,
        ChatCapability.WEB_FETCH,
        ChatCapability.CODE_EXECUTION,
        ChatCapability.MCP,
        ChatCapability.TOOL_SEARCH,
        ChatCapability.COMPUTER_USE,
        ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES,
        ChatCapability.LATER_SYSTEM_MESSAGE,
    }
)


class AnthropicProvider(Provider):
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
        try:
            self._egress = HttpEgress(opts, profile, cloned)
        except BaseException:
            # The egress refuses an observer (spec §6.5); wipe the copy of the secret made above.
            cloned.close()
            raise
        self._closed: bool = False
        self._chat = HttpChat(
            ChatConnection(
                kind=ProviderKind.ANTHROPIC,
                auth_mode=self._auth_mode,
                capabilities=(
                    opts.chat_capabilities_override
                    if opts.chat_capabilities_override is not None
                    else _DEFAULT_CAPABILITIES
                ),
                min_output_tokens=1,
                is_closed=lambda: self._closed,
                send=self._send,
                open_stream=self._open_stream,
            )
        )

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

    def chat(self) -> Chat:
        return self._chat

    async def _send(self, req: LlmRequest, cancel: CancellationToken | None) -> LlmResponse:
        body = _build_anthropic_body(req, stream=False)
        mcp = has_mcp(req)

        model = req.model

        def parse(raw_body: bytes) -> LlmResponse:
            return _parse_anthropic_body(read_answer(raw_body, "Anthropic"), model)

        return await self._egress.unary(
            cancel,
            CallSpec.dispatch(req, _read_counts),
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

    async def _open_stream(self, req: LlmRequest, cancel: CancellationToken | None) -> ChunkStream:
        body = _build_anthropic_body(req, stream=True)
        mcp = has_mcp(req)

        head = await self._egress.stream(
            cancel,
            CallSpec.dispatch_stream(req),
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
        return self._egress.iter_sse_stream(head, initial, cancel, translator)

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)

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
            if not isinstance(val, dict) or not isinstance(val.get("data"), list):
                raise LlmProviderError.parse("Anthropic models response missing 'data' array")
            models += [_model_info(item) for item in val["data"]]

            last_id = _next_cursor(val, seen_cursors)
            if last_id is None:
                return models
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


def _model_info(item: Any) -> ModelInfo:
    """One entry of Anthropic's model list, with what it publishes (§7.1)."""
    if not isinstance(item, dict):
        raise LlmProviderError.parse("Anthropic models entry must be an object")
    raw_id = item.get("id")
    if not isinstance(raw_id, str) or not raw_id:
        raise LlmProviderError.parse("Anthropic models entry missing non-empty 'id'")
    return ModelInfo(
        id=raw_id,
        display_name=non_empty_str(item.get("display_name")),
        context_window=as_token_count_or_none(item.get("max_input_tokens")),
        max_output=as_token_count_or_none(item.get("max_tokens")),
        input_modalities=_published_input(item),
        reasoning_efforts=_published_efforts(item),
        structured_outputs=_supported(item, "structured_outputs"),
        web_search=_supported(item, "server_tools", "web_search"),
        code_execution=_supported(item, "server_tools", "code_execution"),
    )


def _next_cursor(page: dict[str, Any], seen: set[str]) -> str | None:
    """The cursor of the page after ``page``, or None when it is the last; a missing or
    repeated cursor fails as ``parse`` (§7.1)."""
    if page.get("has_more") is not True:
        return None
    last_id = page.get("last_id")
    if not isinstance(last_id, str) or not last_id:
        raise LlmProviderError.parse(
            "Anthropic models response set has_more=true without non-empty last_id"
        )
    if last_id in seen:
        raise LlmProviderError.parse("Anthropic models list repeated last_id cursor")
    seen.add(last_id)
    return last_id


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
    """The ``container`` of an answer is no block of its message, so it is not sent back (§7).

    It has no ``type``, which every block has."""
    return "type" in data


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
            raise LlmProviderError.capability_unsupported(ChatCapability.FILE_SEARCH)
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
            # Refused pre-flight (spec §2.5 step 11).
            raise LlmProviderError.configuration(
                "Anthropic's computer use has a desktop and a browser, no mobile"
            )
        case _:
            assert_never(computer_use.environment)
    wire: dict[str, Any] = {"type": toolset}
    if computer_use.excluded_actions:
        wire["configs"] = {action: {"enabled": False} for action in computer_use.excluded_actions}
    return wire


def _wire_messages(conversation: Sequence[Message]) -> list[dict[str, Any]]:
    """The conversation with its later system messages in their places; without them it must end on
    a user turn or a paused answer."""
    last = next((m for m in reversed(conversation) if m.role is not Role.SYSTEM), None)
    if last is None or not (last.role is Role.USER or _continues_paused_answer(last)):
        raise LlmProviderError.configuration(
            "Anthropic conversation must end on a user turn or a paused answer"
        )

    toolsets = toolsets_by_id(conversation)
    messages: list[dict[str, Any]] = []
    for msg in conversation:
        match msg.role:
            case Role.USER:
                role = "user"
            case Role.ASSISTANT:
                role = "assistant"
            case Role.SYSTEM:
                role = "system"
            case _:
                assert_never(msg.role)
        wire = (_wire_block(msg.role, block, toolsets) for block in msg.content)
        messages.append({"role": role, "content": [block for block in wire if block is not None]})
    return messages


def _wire_id(call_id: str) -> str:
    """The id of a call as Anthropic takes it: it refuses every other character (spec §7)."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", call_id)


def _wire_block(
    role: Role, block: ContentBlock, toolsets: Mapping[str, str]
) -> dict[str, Any] | None:
    """One block of a message as Anthropic takes it back; None for one it is not sent."""
    match block:
        case TextBlock(text="", signature=str()):
            return None
        case TextBlock(text=text, citations=citations):
            text_block: dict[str, Any] = {"type": "text", "text": text}
            # Anthropic refuses citations in a user message (spec §7).
            if role is Role.ASSISTANT and (wire_citations := _wire_citations(citations)):
                text_block["citations"] = wire_citations
            return text_block
        case ProviderToolBlock(provider=provider, data=tool_data):
            if provider is ProviderKind.ANTHROPIC and _is_message_block(tool_data):
                return tool_data
            return None
        case ImageBlock() | DocumentBlock():
            return _media_block(block)
        case ToolUseBlock(id=id_, name=name, input=inp, toolset=toolset):
            return {
                "type": "tool_use",
                "id": _wire_id(id_),
                "name": name,
                "input": inp,
                **_toolset_name(toolset),
            }
        case ToolResultBlock(
            tool_use_id=tid, output=output, is_error=is_error, media=media, data=own
        ):
            media_blocks = [_media_block(item) for item in media]
            if own is not None:
                media_blocks.append(own)
            return {
                "type": "tool_result",
                "tool_use_id": _wire_id(tid),
                "content": text_and_media(output, "text", media_blocks),
                "is_error": is_error,
                **_toolset_name(toolsets.get(tid)),
            }
        case ThinkingBlock(text=text, signature=sig, provider=provider):
            # Anthropic signs all its thinking and refuses a block without a signature.
            if provider is not ProviderKind.ANTHROPIC or not sig:
                return None
            return {"type": "thinking", "thinking": text, "signature": sig}
        case RedactedThinkingBlock(data=data):
            return {"type": "redacted_thinking", "data": data}
        case _:
            assert_never(block)


def _wire_tools(request: LlmRequest) -> list[dict[str, Any]]:
    """The entries of ``tools``: the caller's functions, the provider tools, then computer use."""
    return [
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


def _provider_tool_fields(provider_tools: Sequence[ProviderTool]) -> dict[str, Any]:
    """The top-level fields some provider tools add beside ``tools``: the container that runs
    code, and the MCP servers."""
    fields: dict[str, Any] = {}
    for provider_tool in provider_tools:
        if isinstance(provider_tool, CodeExecution) and provider_tool.container is not None:
            fields["container"] = provider_tool.container
        if isinstance(provider_tool, Mcp):
            fields["mcp_servers"] = [_mcp_server(server) for server in provider_tool.servers]
    return fields


def _wire_tool_choice(tc: ToolChoice) -> dict[str, Any]:
    match tc:
        case ToolChoiceAuto():
            return {"type": "auto"}
        case ToolChoiceNone():
            return {"type": "none"}
        case ToolChoiceRequired():
            return {"type": "any"}
        case ToolChoiceTool(name=name):
            return {"type": "tool", "name": name}
        case _:
            assert_never(tc)


def _wire_effort(effort: ReasoningEffort) -> str | None:
    """The effort of adaptive thinking for a reasoning level; None turns thinking off.

    Budget-free controls: `budget_tokens` is deprecated on Claude 4.6 and rejected from 4.7.
    """
    match effort:
        case ReasoningEffort.NONE:
            return None
        case ReasoningEffort.MINIMAL | ReasoningEffort.LOW:
            return "low"
        case ReasoningEffort.MEDIUM:
            return "medium"
        case ReasoningEffort.HIGH:
            return "high"
        case ReasoningEffort.XHIGH:
            return "xhigh"
        case ReasoningEffort.MAX:
            return "max"
        case _:
            assert_never(effort)


def _build_anthropic_body(request: LlmRequest, *, stream: bool) -> dict[str, Any]:
    opening, conversation = split_opening_system(request.messages)
    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": _wire_messages(conversation),
    }
    if len(opening) == 1:
        body["system"] = opening[0]
    elif opening:
        body["system"] = [{"type": "text", "text": text} for text in opening]
    if stream:
        body["stream"] = True
    if request.prompt_caching:
        body["cache_control"] = {"type": "ephemeral"}
    if request.tools or request.provider_tools or request.computer_use is not None:
        body["tools"] = _wire_tools(request)
    body.update(_provider_tool_fields(request.provider_tools))
    if request.tool_choice is not None:
        body["tool_choice"] = _wire_tool_choice(request.tool_choice)
    output_config: dict[str, Any] = {}
    rf = request.response_format
    match rf:
        case ResponseFormatAuto():
            # No format asked for: the answer is free text, so output_config names none.
            pass
        case ResponseFormatJsonSchema(schema=schema):
            output_config["format"] = {"type": "json_schema", "schema": schema}
        case _:
            assert_never(rf)
    if request.reasoning is not None:
        effort = _wire_effort(request.reasoning)
        body["thinking"] = {"type": "disabled" if effort is None else "adaptive"}
        if effort is not None:
            output_config["effort"] = effort
    if output_config:
        body["output_config"] = output_config
    return with_options(body, request.provider_options)


def _read_counts(answer: dict[str, Any]) -> TokenUsage | None:
    """The counts of a unary answer."""
    return _usage_counts(answer.get("usage"))


def _usage_counts(usage: Any) -> TokenUsage | None:
    return reported(
        TokenUsage(
            input_tokens=sum_of(
                usage, "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"
            ),
            output_tokens=usage_count(usage, "output_tokens"),
            cached_tokens=usage_count(usage, "cache_read_input_tokens"),
            cache_write_tokens=usage_count(usage, "cache_creation_input_tokens"),
            web_search_requests=usage_count(usage, "server_tool_use", "web_search_requests"),
        )
    )


_USAGE = UsageForm(
    _usage_counts,
    {
        "input_tokens": (),
        "output_tokens": (),
        "cache_creation_input_tokens": (),
        "cache_read_input_tokens": (),
        "service_tier": (),
        "server_tool_use": ("web_search_requests",),
    },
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


def _container_data(obj: Any) -> dict[str, Any] | None:
    """The container that ran code, which Anthropic names beside the blocks (spec §7)."""
    container = obj.get("container") if isinstance(obj, dict) else None
    return {"container": container} if isinstance(container, dict) else None


def _map_anthropic_stop_reason(stop_reason: str, stop_details: Any) -> FinishReason:
    if stop_reason == "end_turn":
        return FinishReasonEndTurn()
    if stop_reason in ("max_tokens", "model_context_window_exceeded"):
        return FinishReasonMaxTokens()
    if stop_reason == "stop_sequence":
        return FinishReasonStopSequence()
    if stop_reason == "tool_use":
        return FinishReasonToolUse()
    if stop_reason == "pause_turn":
        return FinishReasonPaused()
    if stop_reason == "schema_enforcement_failed":
        return FinishReasonMalformedOutput()
    if stop_reason == "refusal":
        return FinishReasonFiltered(reason=_refusal_category(stop_details))
    return FinishReasonFiltered(reason=SafetyCategoryOther(reason=stop_reason))


def _refusal_category(stop_details: Any) -> SafetyCategory:
    """The category ``stop_details`` gives a refusal; without one it is a refusal for safety."""
    raw_cat = stop_details.get("category") if isinstance(stop_details, dict) else None
    if raw_cat == "cyber":
        return SafetyCategoryCyber()
    if raw_cat == "bio":
        return SafetyCategoryBio()
    if raw_cat == "frontier_llm":
        return SafetyCategoryFrontierLlm()
    if raw_cat == "general_harms":
        return SafetyCategoryGeneralHarms()
    if isinstance(raw_cat, str):
        return SafetyCategoryOther(reason=raw_cat)
    return SafetyCategorySafety()


def _parse_anthropic_body(val: dict[str, Any], fallback_model: str) -> LlmResponse:
    refuse_upstream_error(
        ProviderKind.ANTHROPIC,
        val.get("error"),
        lambda resp: _classify_anthropic_error(resp, fallback_model),
    )
    blocks = val.get("content")
    if not isinstance(blocks, list):
        raise no_answer("Anthropic", "content")
    parsed = (_content_block(b) for b in blocks)
    content = [block for block in parsed if block is not None]

    stop_reason = non_empty_str(val.get("stop_reason"))
    if stop_reason is None:
        raise no_answer("Anthropic", "stop_reason")
    finish_reason = _map_anthropic_stop_reason(stop_reason, val.get("stop_details"))
    # As the stream aggregator does (spec §4.2).
    called = any(isinstance(block, ToolUseBlock) for block in content)
    if called and isinstance(finish_reason, FinishReasonEndTurn):
        finish_reason = FinishReasonToolUse()
    # A call cut off by the token limit: a stream never closes its block (spec §7).
    if isinstance(finish_reason, FinishReasonMaxTokens) and blocks and _is_call(blocks[-1]):
        content.pop()
    if (container := _container_data(val)) is not None:
        content.append(ProviderToolBlock(provider=ProviderKind.ANTHROPIC, data=container))
    raw_model = val.get("model")
    model_id = raw_model if isinstance(raw_model, str) and raw_model else fallback_model

    usage = val.get("usage")
    return LlmResponse(
        content=tuple(content),
        finish_reason=finish_reason,
        usage=_USAGE.read(usage),
        model_id=model_id,
        service_tier=non_empty_str(usage.get("service_tier")) if isinstance(usage, dict) else None,
    )


def _content_block(raw: Any) -> ContentBlock | None:
    """One block of an answer; None for one that holds nothing."""
    b, btype = typed_entry(raw, "an Anthropic block")
    if btype == "text":
        t = b.get("text")
        if not isinstance(t, str):
            raise LlmProviderError.parse("an Anthropic text block has no string text")
        if not t:
            return None
        return TextBlock(text=t, citations=citations_in(b.get("citations"), _parse_citation))
    if btype == "thinking":
        return _thinking_block(b)
    if btype == "redacted_thinking":
        d = b.get("data")
        return RedactedThinkingBlock(data=d) if isinstance(d, str) else None
    if btype == "tool_use":
        return _tool_use_block(b)
    # Every other block is kept whole, whatever its type is (spec §7).
    return ProviderToolBlock(provider=ProviderKind.ANTHROPIC, data=b)


def _thinking_block(b: dict[str, Any]) -> ThinkingBlock | None:
    """None for one with neither a text nor a signature."""
    raw_text = b.get("thinking")
    text = raw_text if isinstance(raw_text, str) else ""
    signature = non_empty_str(b.get("signature"))
    if not text and signature is None:
        return None
    provider = None if signature is None else ProviderKind.ANTHROPIC
    return ThinkingBlock(text=text, signature=signature, provider=provider)


def _tool_use_block(b: dict[str, Any]) -> ToolUseBlock:
    raw_inp = b.get("input")
    if raw_inp is None:
        inp: dict[str, Any] = {}
    elif isinstance(raw_inp, dict):
        inp = raw_inp
    else:
        raise LlmProviderError.parse("Anthropic tool_use.input must be a JSON object")
    raw_id = b.get("id")
    raw_name = b.get("name")
    return ToolUseBlock(
        id=raw_id if isinstance(raw_id, str) else "",
        name=raw_name if isinstance(raw_name, str) else "",
        input=inp,
        toolset=non_empty_str(b.get("toolset_name")),
    )


def _is_call(block: dict[str, Any]) -> bool:
    """A block whose input comes in pieces: a tool use, or a call of a tool Anthropic runs."""
    kind = block.get("type")
    if kind in ("text", "thinking", "redacted_thinking"):
        return False
    return kind == "tool_use" or "input" in block


def _is_anthropic_context_overflow(lower: str) -> bool:
    return lower.startswith(
        (
            "prompt is too long",
            "input is too long",
            "input length and `max_tokens` exceed context limit",
        )
    )


@dataclass(slots=True)
class _OpenBlock:
    """An open ``tool_use`` block, or one that is kept whole: as it started, and the pieces of its
    input."""

    kind: str
    block: dict[str, Any]
    fragments: list[str] = field(default_factory=list)

    def add(self, delta: dict[str, Any]) -> None:
        """Puts a delta into a block that is kept whole. One it has no place for fails the call: the
        block would not be what ``dispatch`` gives (spec §7)."""
        dtype = non_empty_str(delta.get("type"))
        if dtype == "input_json_delta":
            if fragment := tool_arguments(delta.get("partial_json")):
                self.fragments.append(fragment)
        elif dtype == "compaction_delta" and self.kind == "compaction":
            for name in ("content", "encrypted_content"):
                if (value := delta.get(name)) is not None:
                    self.block = {**self.block, name: value}
        else:
            raise LlmProviderError.parse(
                f"a delta of type {dtype or '(none)'} for an Anthropic block of type {self.kind}, "
                "which has no place for it"
            )


class _AnthropicStreamTranslator:
    def __init__(self, *, model: str) -> None:
        self._model = model
        # The `usage` object so far: counts of `message_delta` replace those of `message_start`.
        self._usage = StreamUsage(_USAGE)
        # The open calls and the open blocks that are kept whole, by the index of their block.
        self._open: dict[int, _OpenBlock] = {}
        self._blocks = StreamBlocks()
        # The citations not sent yet, by the index of their text block: they arrive before the text
        # they follow.
        self._citations: list[tuple[int, Citation]] = []

    def _close_block(self, open_block: _OpenBlock, chunks: list[StreamingChunk]) -> None:
        """The end of an open block: the stop of a call, or a block that is kept whole."""
        data = open_block.block
        if open_block.kind == "tool_use":
            # Without a piece the input is the one the block started with.
            started = _tool_use_block(data).input
            if started and not open_block.fragments:
                chunks.append(ToolUseDeltaChunk(partial_args=answer_in_string(started)))
            chunks.append(ToolUseStopChunk())
            return
        if open_block.fragments:
            try:
                tool_input = _loads_strict_json("".join(open_block.fragments))
            except (ValueError, RecursionError):
                tool_input = None
            if not isinstance(tool_input, dict):
                raise LlmProviderError.parse(
                    "the input of an Anthropic block must be a JSON object"
                )
            data = {**data, "input": tool_input}
        chunks.append(ProviderToolChunk(provider=ProviderKind.ANTHROPIC, data=data))

    def usage(self) -> TokenUsage | None:
        return self._usage.counts()

    def _add_usage(self, usage: Any) -> None:
        if isinstance(usage, dict):
            self._usage.add(usage)
            self._usage.name_tier(usage.get("service_tier"))

    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        data = ev.data.strip()
        if not data:
            return []
        val = read_event(data, "Anthropic")

        def classify(resp: ErrorResponse) -> LlmProviderError:
            return _classify_anthropic_error(resp, self._model)

        refuse_upstream_error(ProviderKind.ANTHROPIC, val.get("error"), classify)

        raw_ty = val.get("type")
        ty = raw_ty if isinstance(raw_ty, str) else (ev.event or "")
        chunks: list[StreamingChunk] = []

        if ty == "message_start":
            self._message_start(val, chunks)
        elif ty == "content_block_start":
            self._block_start(val, chunks)
        elif ty == "content_block_delta":
            self._block_delta(val, chunks)
        elif ty == "content_block_stop":
            self._block_stop(val, chunks)
        elif ty == "message_delta":
            self._message_delta(val, chunks)
        elif ty == "error":
            raise error_after_head(ProviderKind.ANTHROPIC, {}, classify)
        self._blocks.after(chunks, as_nonneg_int(val.get("index")))
        return chunks

    def _message_start(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """The model that answers, and the first counts."""
        msg = val.get("message")
        if not isinstance(msg, dict):
            return
        m = msg.get("model")
        if isinstance(m, str) and m:
            chunks.append(ModelIdChunk(model=m))
        self._add_usage(msg.get("usage"))

    def _block_start(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """A block opens, with what it already has."""
        cb, kind = typed_entry(val.get("content_block"), "an Anthropic block")
        idx = as_nonneg_int(val.get("index"))
        self._send_citations(chunks)
        # What the start already has comes before the deltas (spec §7).
        if kind == "text":
            citations = citations_in(cb.get("citations"), _parse_citation)
            self._citations += [(idx, c) for c in citations]
            if (text := non_empty_str(cb.get("text"))) is not None:
                self._blocks.push(chunks, idx, text)
        elif kind == "thinking":
            if (thinking := non_empty_str(cb.get("thinking"))) is not None:
                chunks.append(ThinkingDeltaChunk(text=thinking))
            if (signature := non_empty_str(cb.get("signature"))) is not None:
                chunks.append(
                    ThinkingSignatureChunk(provider=ProviderKind.ANTHROPIC, signature=signature)
                )
        elif kind == "tool_use":
            call = _tool_use_block(cb)
            self._open[idx] = _OpenBlock(kind, cb)
            chunks.append(ToolUseStartChunk(id=call.id, name=call.name, toolset=call.toolset))
        elif kind == "redacted_thinking":
            d = cb.get("data")
            if isinstance(d, str):
                chunks.append(RedactedThinkingChunk(data=d))
        else:
            # Every other block is kept whole, whatever its type is (spec §7).
            self._open[idx] = _OpenBlock(kind, cb)

    def _block_delta(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """A piece of the open block: text, a citation, thinking, its signature or tool input."""
        raw_delta = val.get("delta")
        delta = raw_delta if isinstance(raw_delta, dict) else {}
        open_block = self._open.get(as_nonneg_int(val.get("index")))
        if open_block is not None and open_block.kind != "tool_use":
            open_block.add(delta)
            return
        dtype = delta.get("type")
        if dtype == "text_delta":
            if (text := non_empty_str(delta.get("text"))) is not None:
                self._blocks.push(chunks, as_nonneg_int(val.get("index")), text)
        elif dtype == "citations_delta":
            idx = as_nonneg_int(val.get("index"))
            citations = citations_in([delta.get("citation")], _parse_citation)
            self._citations += [(idx, c) for c in citations]
        elif dtype == "thinking_delta":
            if (thinking := non_empty_str(delta.get("thinking"))) is not None:
                chunks.append(ThinkingDeltaChunk(text=thinking))
        elif dtype == "signature_delta":
            if (signature := non_empty_str(delta.get("signature"))) is not None:
                chunks.append(
                    ThinkingSignatureChunk(provider=ProviderKind.ANTHROPIC, signature=signature)
                )
        elif dtype == "input_json_delta":
            self._input_fragment(as_nonneg_int(val.get("index")), delta.get("partial_json"), chunks)

    def _input_fragment(self, idx: int, partial_json: Any, chunks: list[StreamingChunk]) -> None:
        """A piece of the input of the open call at ``idx``."""
        fragment = tool_arguments(partial_json)
        if not fragment:
            return
        call = self._open.get(idx)
        if call is None:
            raise no_open_call()
        call.fragments.append(fragment)
        chunks.append(ToolUseDeltaChunk(partial_args=fragment))

    def _block_stop(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """A block closes: the one with its index ends, or a text gives its citations."""
        idx = as_nonneg_int(val.get("index"))
        self._send_citations(chunks)
        self._citations = [held for held in self._citations if held[0] != idx]
        if (open_block := self._open.pop(idx, None)) is not None:
            self._close_block(open_block, chunks)

    def _send_citations(self, chunks: list[StreamingChunk]) -> None:
        """The citations of the text that is still open, before a block that starts or ends closes
        it."""
        held: list[tuple[int, Citation]] = []
        for idx, citation in self._citations:
            if self._blocks.is_open(idx):
                chunks.append(CitationChunk(citation=citation))
            else:
                held.append((idx, citation))
        self._citations = held

    def _message_delta(self, val: dict[str, Any], chunks: list[StreamingChunk]) -> None:
        """The end of the answer: why it stopped, the counts so far and the container that ran
        code."""
        delta = val.get("delta")
        stop_reason = non_empty_str(delta.get("stop_reason")) if isinstance(delta, dict) else None
        stop_details = delta.get("stop_details") if isinstance(delta, dict) else None
        finish_reason = (
            _map_anthropic_stop_reason(stop_reason, stop_details)
            if stop_reason is not None
            else None
        )
        # Without a new count those of `message_start` stand (spec §7).
        self._add_usage(val.get("usage"))
        if (container := _container_data(delta)) is not None:
            chunks.append(ProviderToolChunk(provider=ProviderKind.ANTHROPIC, data=container))
        chunks.append(
            MessageDeltaChunk(
                finish_reason=finish_reason,
                usage=self._usage.read(),
                service_tier=self._usage.service_tier,
            )
        )


def _parse_models_page(raw_body: bytes) -> object:
    try:
        page = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid Anthropic models JSON: {exc}") from exc
    if isinstance(page, dict):
        refuse_upstream_error(
            ProviderKind.ANTHROPIC,
            page.get("error"),
            lambda resp: _classify_anthropic_error(resp, ""),
        )
    return page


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

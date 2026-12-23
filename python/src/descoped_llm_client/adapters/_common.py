from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, assert_never
from urllib.parse import quote

from descoped_llm_client.credential import (
    ApiKeyCredential,
    GcpAdcCredential,
    OauthBearerCredential,
    ProviderCredential,
)
from descoped_llm_client.egress import ErrorResponse, ceil_seconds, gemini_quota
from descoped_llm_client.error import LlmProviderError, RateLimitReason
from descoped_llm_client.types import (
    Base64Source,
    Citation,
    CitationChunk,
    DocumentBlock,
    FinishReason,
    FinishReasonFiltered,
    FinishReasonMalformedOutput,
    FinishReasonMaxTokens,
    ImageBlock,
    LlmRequest,
    Mcp,
    MediaSource,
    Message,
    MessageDeltaChunk,
    ModelIdChunk,
    ModelInfo,
    ProviderKind,
    ProviderToolBlock,
    ProviderToolChunk,
    ReasoningEffort,
    RedactedThinkingBlock,
    RedactedThinkingChunk,
    Role,
    StreamingChunk,
    TextBlock,
    TextDeltaChunk,
    TextSignatureChunk,
    TextStopChunk,
    ThinkingBlock,
    ThinkingDeltaChunk,
    ThinkingEncryptedChunk,
    ThinkingSignatureChunk,
    ThinkingStopChunk,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDeltaChunk,
    ToolUseSignatureChunk,
    ToolUseStartChunk,
    ToolUseStopChunk,
    UpstreamRouteChunk,
    UrlSource,
    UserLocation,
    _loads_strict_json,
)


def json_in_string(value: Any) -> str:
    """JSON written into a string value of a vendor's wire (spec §7, "JSON inside a string").

    No whitespace, keys sorted by code point at every level (``sort_keys`` compares ``str``, which
    is code point order), non-ASCII text as itself. NaN or a non-JSON value is configuration.
    ``ensure_ascii=False`` keeps a lone surrogate as is, so ``json_body`` refuses it instead of
    sending it escaped.
    """
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
    except (ValueError, TypeError) as exc:
        error = type(exc).__name__
    raise LlmProviderError.configuration(f"request is not encodable: {error}")


class McpToken:
    """Where an MCP server's token goes in a request body: it holds the credential, not the token.

    It prints redacted, so the body, a local of ``dispatch`` while the call is awaited, shows no
    token on an error's traceback. ``json_body`` writes ``prefix`` and the token when it encodes
    the body for an attempt; a credential closed by then fails as ``configuration``.
    """

    __slots__ = ("_credential", "_prefix")

    def __init__(self, credential: OauthBearerCredential, prefix: str = "") -> None:
        self._credential = credential
        self._prefix = prefix

    def _expose(self) -> str:
        return self._prefix + self._credential._expose_token()

    def __repr__(self) -> str:
        return self._credential.redacted_string()

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return repr(self)


def _encode_secret(value: object) -> str:
    """``json.dumps``' hook for a value that is not JSON: an MCP token, else ``TypeError``."""
    if isinstance(value, McpToken):
        return value._expose()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def json_body(body: Mapping[str, Any]) -> bytes:
    """Encode a request body as UTF-8 JSON (as httpx's ``json=`` does), with the token of each
    ``McpToken`` in its place.

    A lone surrogate, NaN, a circular or a non-JSON value is ``configuration``, and so is an MCP
    token whose credential is closed; nothing is sent.
    """
    try:
        return json.dumps(
            body,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=_encode_secret,
        ).encode("utf-8")
    except (ValueError, TypeError) as exc:
        error = LlmProviderError.configuration(f"request is not encodable: {type(exc).__name__}")
    except LlmProviderError as exc:
        # A closed credential, made afresh without the notes ``json`` adds on the way out.
        error = LlmProviderError(exc.detail)
    raise error


def extract_single_system_text(messages: Sequence[Message]) -> str | None:
    """Extract at most one text-only Role.SYSTEM message (spec/v0.3.md §7)."""
    found: str | None = None
    for msg in messages:
        if msg.role is not Role.SYSTEM:
            continue
        if found is not None:
            raise LlmProviderError.internal("at most one system message is allowed")
        parts: list[str] = []
        for block in msg.content:
            match block:
                case TextBlock(text=text):
                    parts.append(text)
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
        found = "".join(parts)
    return found


# The filename OpenAI is sent for a document that has none: it refuses file data without one.
DEFAULT_DOCUMENT_NAME = "document.pdf"


def media_url(source: MediaSource) -> str:
    """A source as the one string the OpenAI wires take: a data URL, or the URL itself."""
    match source:
        case Base64Source(media_type=media_type, data=data):
            return f"data:{media_type};base64,{data}"
        case UrlSource(url=url):
            return url
        case _:
            assert_never(source)


def tool_result_output(
    output: str, *, is_error: bool, text_type: str, media: list[dict[str, Any]]
) -> str | list[dict[str, Any]]:
    """A tool result in an OpenAI dialect: the text, wrapped when it is an error, then the media."""
    text = json_in_string({"error": output}) if is_error else output
    return text_and_media(text, text_type, media)


def text_and_media(
    text: str, text_type: str, media: list[dict[str, Any]]
) -> str | list[dict[str, Any]]:
    """``text`` alone without media, otherwise a list: the text, if any, then the media."""
    if not media:
        return text
    return [*([{"type": text_type, "text": text}] if text else []), *media]


def is_well_formed(text: str) -> bool:
    """True when ``text`` holds no lone surrogate (spec §7, "Well-formed text")."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def require_well_formed(text: str) -> str:
    """Return ``text`` for a request URL; a lone surrogate in it is ``configuration``."""
    if not is_well_formed(text):
        raise LlmProviderError.configuration(
            "request is not encodable: a string is not well-formed Unicode"
        )
    return text


def encode_path_segment(segment: str) -> str:
    """Percent-encode a single URL path segment per RFC 3986, escaping dot-segments."""
    require_well_formed(segment)
    if segment == ".":
        return "%2E"
    if segment == "..":
        return "%2E%2E"
    return quote(segment, safe="-._~")


def as_nonneg_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


# The largest token count a vendor body can carry exactly in every language: 2**53 - 1, the
# I-JSON interoperable range (RFC 7493 §2.2).
MAX_TOKEN_COUNT = 2**53 - 1


def as_token_count_or_none(val: Any) -> int | None:
    """A vendor usage count: a non-negative integer up to MAX_TOKEN_COUNT, or None when it is
    unreported (spec §7)."""
    if isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= MAX_TOKEN_COUNT:
        return val
    return None


def as_token_count(val: Any) -> int:
    """A vendor usage count, 0 when unreported (spec §7)."""
    n = as_token_count_or_none(val)
    return 0 if n is None else n


def sum_token_counts(*counts: int) -> int:
    """A total of vendor usage counts, at most MAX_TOKEN_COUNT (spec §7)."""
    return min(sum(counts), MAX_TOKEN_COUNT)


def merge_counts(held: Mapping[str, Any], later: Mapping[str, Any]) -> dict[str, Any]:
    """The token counts of two ``usage`` objects of one stream.

    A count that the later one leaves out, or that is no token count, keeps its earlier value
    (spec §7).
    """
    counts = dict(held)
    for name, value in later.items():
        if isinstance(value, dict):
            nested = counts.get(name)
            try:
                counts[name] = merge_counts(nested if isinstance(nested, dict) else {}, value)
            except RecursionError as exc:
                raise LlmProviderError.parse("usage is nested too deeply") from exc
        elif as_token_count_or_none(value) is not None:
            counts[name] = value
    return counts


def is_openai_context_overflow(code: str | None, ty: str | None, message: str) -> bool:
    """The spec §7 OpenAI context-overflow rule, shared by error bodies and mid-stream
    Responses error events. ``BadRequestError`` is vLLM's type for every ``400``,
    ``invalid_request_error`` older llama.cpp's, so there the message decides."""
    if code == "context_length_exceeded" or ty == "exceed_context_size_error":
        return True
    # An empty code or type counts as absent.
    if code or ty not in (None, "", "BadRequestError", "invalid_request_error"):
        return False
    lower = message.lower()
    return (
        "exceeds the available context size" in lower
        or "maximum context length" in lower
        or "maximum model length" in lower
        or "longer than the model's context length" in lower
        or "context window" in lower
        or "n_ctx" in lower
    )


_OPENAI_QUOTA_CODES: frozenset[str] = frozenset(
    {
        "insufficient_quota",
        "billing_not_active",
        "credit_balance_exhausted",
        "project_spend_limit_exceeded",
        "organization_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }
)


def openai_transient_status(code: str | None, error_type: str | None) -> int | None:
    """The status of a server-side failure an OpenAI-family error object names by its code or its
    type, None for any other error (spec §7)."""
    if code == "overloaded" or error_type == "overloaded_error":
        return 529
    if code == "server_is_overloaded" or error_type == "service_unavailable_error":
        return 503
    if code == "server_error" or error_type in ("server_error", "api_error"):
        return 500
    return None


def is_openai_quota_code(code: object) -> bool:
    """Whether an OpenAI-family ``error.code`` says the account's credit or spend limit is
    reached (spec §6.2.4)."""
    return isinstance(code, str) and code in _OPENAI_QUOTA_CODES


def _json_path(body: bytes, *path: str) -> object:
    """The value at ``path`` in a JSON object body, or None when the body or a step is missing."""
    try:
        value: object = _loads_strict_json(body)
    except (ValueError, RecursionError):
        return None
    for name in path:
        if not isinstance(value, dict):
            return None
        value = value.get(name)
    return value


def rate_limit_reason(kind: ProviderKind, body: bytes) -> RateLimitReason:
    """The ``reason`` of a ``429`` (spec/v0.3.md §6.2.4): ``quota`` when the error body says the
    account's credit, spend or billing limit is reached, else ``rate``. A body that is not JSON, or
    lacks the vendor's field, gives ``rate``; the message text is never matched."""
    match kind:
        case ProviderKind.OPENAI | ProviderKind.OPENAI_COMPATIBLE:
            quota = is_openai_quota_code(_json_path(body, "error", "code"))
        case ProviderKind.ANTHROPIC:
            quota = _json_path(body, "error", "details", "error_code") == (
                "enforced_spend_limit_reached"
            )
        case ProviderKind.GEMINI:
            try:
                quota = gemini_quota(_loads_strict_json(body))
            except (ValueError, RecursionError):
                quota = False
        case ProviderKind.OPENROUTER | ProviderKind.SYSTEM_ONE:
            quota = False
        case _:
            assert_never(kind)
    return RateLimitReason.QUOTA if quota else RateLimitReason.RATE


def classify_generic_status(resp: ErrorResponse, message: str) -> LlmProviderError:
    """Generic non-2xx HTTP status classification after provider-specific checks."""
    status = resp.status
    if status == 429:
        return LlmProviderError.rate_limited(
            rate_limit_reason(resp.kind, resp.body),
            None if resp.retry_after_ms is None else ceil_seconds(resp.retry_after_ms),
        )
    if 500 <= status <= 599:
        return LlmProviderError.transient(status=status, detail=message)
    return LlmProviderError.status_error(status=status, message=message)


def parse_openai_error(status: int, body: bytes, model: str) -> LlmProviderError | str:
    """Classify OpenAI-family `{ error: { code, type, message } }` error bodies."""
    raw = body.decode("utf-8", errors="replace")
    try:
        val = _loads_strict_json(raw)
    except (ValueError, RecursionError):
        return raw
    if not isinstance(val, dict):
        return raw

    err_obj = val.get("error")
    err_dict = err_obj if isinstance(err_obj, dict) else {}
    raw_code = err_dict.get("code")
    code = raw_code if isinstance(raw_code, str) else None
    raw_ty = err_dict.get("type")
    ty = raw_ty if isinstance(raw_ty, str) else None
    raw_msg = err_dict.get("message")
    message = raw_msg if isinstance(raw_msg, str) else raw

    if status == 400 and is_openai_context_overflow(code, ty, message):
        return LlmProviderError.context_exceeded(model=model)

    if code:
        return f"{code}: {message}"
    return message


def parse_openai_models_list(
    raw_body: bytes,
    *,
    include_openrouter_fields: bool,
) -> list[ModelInfo]:
    """Parse an OpenAI-family `{ data: [{ id, ... }] }` model listing body (spec/v0.3.md §7.1)."""
    try:
        val = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid models list JSON: {exc}") from exc
    if not isinstance(val, dict):
        raise LlmProviderError.parse("models list response missing 'data' array")
    data = val.get("data")
    if not isinstance(data, list):
        raise LlmProviderError.parse("models list response missing 'data' array")

    models: list[ModelInfo] = []
    for item in data:
        if not isinstance(item, dict):
            raise LlmProviderError.parse("models list entry must be an object")
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id:
            raise LlmProviderError.parse("models list entry missing non-empty 'id'")

        models.append(
            _openrouter_model(raw_id, item) if include_openrouter_fields else ModelInfo(id=raw_id)
        )
    return models


def _openrouter_model(model_id: str, item: Mapping[str, Any]) -> ModelInfo:
    """The facts OpenRouter publishes about a model (spec/v0.3.md §7.1)."""

    def part(key: str) -> dict[str, Any]:
        value = item.get(key)
        return value if isinstance(value, dict) else {}

    name = item.get("name")
    levels = part("reasoning").get("supported_efforts")
    parameters = item.get("supported_parameters")
    return ModelInfo(
        id=model_id,
        display_name=name if isinstance(name, str) and name else None,
        context_window=as_token_count_or_none(item.get("context_length")),
        max_output=as_token_count_or_none(part("top_provider").get("max_completion_tokens")),
        input_modalities=_openrouter_modalities(part("architecture").get("input_modalities")),
        output_modalities=_openrouter_modalities(part("architecture").get("output_modalities")),
        reasoning_efforts=tuple(
            ReasoningEffort(level)
            for level in levels
            if isinstance(level, str) and level in _REASONING_EFFORTS
        )
        if isinstance(levels, list)
        else None,
        tool_use="tools" in parameters if isinstance(parameters, list) else None,
        structured_outputs="structured_outputs" in parameters
        if isinstance(parameters, list)
        else None,
    )


_REASONING_EFFORTS = frozenset(effort.value for effort in ReasoningEffort)


def _openrouter_modalities(names: Any) -> tuple[str, ...] | None:
    """OpenRouter's kinds of data under their standard names, in its order."""
    if not isinstance(names, list):
        return None
    return tuple("document" if n == "file" else n for n in names if isinstance(n, str))


def set_options(**options: Any) -> dict[str, Any]:
    """The options that are set, under the provider's names for them."""
    return {name: value for name, value in options.items() if value is not None}


def mcp_token(credential: ProviderCredential, prefix: str = "") -> McpToken:
    """The place of an MCP server's token in a body, ``prefix`` before it; pre-flight has
    checked the ``authorization`` is an open ``oauth_bearer`` credential."""
    match credential:
        case OauthBearerCredential():
            return McpToken(credential, prefix)
        case ApiKeyCredential() | GcpAdcCredential():
            raise LlmProviderError.configuration(
                "an MCP server's authorization must be an oauth_bearer credential"
            )
        case _:
            assert_never(credential)


def has_mcp(request: LlmRequest) -> bool:
    """Whether the request has MCP servers."""
    return any(isinstance(tool, Mcp) for tool in request.provider_tools)


def wire_domains(domains: Sequence[str] | None) -> list[str] | None:
    return None if domains is None else list(domains)


def wire_location(location: UserLocation | None) -> dict[str, Any] | None:
    """A location as Anthropic, OpenAI and OpenRouter take it."""
    return None if location is None else {"type": "approximate", **location.to_dict()}


def refuse_empty_texts(request: object, names: tuple[str, ...]) -> None:
    """Refuses an optional text field of the request that is set but not a text, or empty."""
    for name in names:
        text = getattr(request, name)
        if text is not None and (not isinstance(text, str) or not text):
            raise LlmProviderError.configuration(f"request.{name} must be a text that is not empty")


def non_empty_str(val: Any) -> str | None:
    return val if isinstance(val, str) and val else None


def tool_arguments(val: Any) -> str:
    """Tool arguments as a vendor sends them, JSON inside a string: ``null`` or nothing is empty,
    and anything else is ``parse`` (spec §7)."""
    if val is None:
        return ""
    if not isinstance(val, str):
        raise LlmProviderError.parse("tool arguments must be a string")
    return val


def no_open_call() -> LlmProviderError:
    """A piece of tool arguments for a call that has ended or never started (spec §7)."""
    return LlmProviderError.parse("a piece of tool arguments for a call that is not open")


def citation_span(obj: Mapping[str, Any]) -> tuple[int, int] | tuple[None, None]:
    """The part of the text an OpenAI annotation is about, when it names one (spec §7)."""
    start = as_token_count_or_none(obj.get("start_index"))
    end = as_token_count_or_none(obj.get("end_index"))
    if start is None or end is None or start >= end:
        return None, None
    return start, end


def url_citation(obj: Mapping[str, Any]) -> Citation | None:
    """A ``url_citation`` object of the OpenAI wires, None without a URL (spec §7)."""
    url = non_empty_str(obj.get("url"))
    if url is None:
        return None
    start, end = citation_span(obj)
    return Citation(
        url=url,
        title=non_empty_str(obj.get("title")),
        cited_text=non_empty_str(obj.get("content")),
        start=start,
        end=end,
    )


def citations_in(
    items: Any, read: Callable[[dict[str, Any]], Citation | None]
) -> tuple[Citation, ...]:
    """Every item of ``items`` that ``read`` finds a citation in; ``items`` may be anything."""
    if not isinstance(items, list):
        return ()
    found = (read(item) for item in items if isinstance(item, dict))
    return tuple(citation for citation in found if citation is not None)


class StreamBlocks:
    """Keeps apart the text blocks of a stream that follow each other directly, and its thinking
    blocks.

    It knows which block the last text or thinking came from, until another kind ends it (spec §7).
    """

    def __init__(self) -> None:
        self._text: object = None
        self._thinking: int | None = None

    def push(
        self, chunks: list[StreamingChunk], key: object, text: str, phase: str | None = None
    ) -> None:
        """Add text of the block ``key``, with its ``phase``, after a ``text_stop`` when another
        one is still open."""
        self._close_text(chunks)
        if self._text is not None and self._text != key:
            chunks.append(TextStopChunk())
        self._text = key
        chunks.append(TextDeltaChunk(text=text, phase=phase))

    def is_open(self, key: object) -> bool:
        return self._text == key

    def _close_text(self, chunks: list[StreamingChunk]) -> None:
        """Leave no text open when a chunk of another kind follows the last text among the event's
        ``chunks``."""
        for chunk in reversed(chunks):
            match chunk:
                case TextDeltaChunk():
                    return
                case (
                    ThinkingDeltaChunk()
                    | ThinkingSignatureChunk()
                    | ThinkingEncryptedChunk()
                    | RedactedThinkingChunk()
                    | ProviderToolChunk()
                    | ToolUseStartChunk()
                ):
                    self._text = None
                    return
                case (
                    TextSignatureChunk()
                    | TextStopChunk()
                    | ThinkingStopChunk()
                    | CitationChunk()
                    | ToolUseDeltaChunk()
                    | ToolUseSignatureChunk()
                    | ToolUseStopChunk()
                    | MessageDeltaChunk()
                    | ModelIdChunk()
                    | UpstreamRouteChunk()
                ):
                    pass
                case _:
                    assert_never(chunk)

    def after(self, chunks: list[StreamingChunk], thinking: int) -> None:
        """Look at the chunks of one event, whose thinking is of the block ``thinking``.

        A ``thinking_stop`` goes before it when another thinking block is still open, and a chunk of
        another kind leaves no block open.
        """
        self._close_text(chunks)
        stop_at: int | None = None
        for at, chunk in enumerate(chunks):
            match chunk:
                case ThinkingDeltaChunk() | ThinkingSignatureChunk() | ThinkingEncryptedChunk():
                    if self._thinking is not None and self._thinking != thinking:
                        stop_at = at
                    self._thinking = thinking
                case (
                    RedactedThinkingChunk()
                    | ProviderToolChunk()
                    | ToolUseStartChunk()
                    | TextDeltaChunk()
                ):
                    self._thinking = None
                case (
                    TextSignatureChunk()
                    | TextStopChunk()
                    | ThinkingStopChunk()
                    | CitationChunk()
                    | ToolUseDeltaChunk()
                    | ToolUseSignatureChunk()
                    | ToolUseStopChunk()
                    | MessageDeltaChunk()
                    | ModelIdChunk()
                    | UpstreamRouteChunk()
                ):
                    pass
                case _:
                    assert_never(chunk)
        if stop_at is not None:
            chunks.insert(stop_at, ThinkingStopChunk())


def read_answer(raw_body: bytes, what: str) -> dict[str, Any]:
    """The JSON object of an answer; ``what`` names the answer."""
    try:
        val = _loads_strict_json(raw_body)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid {what} JSON: {exc}") from exc
    if not isinstance(val, dict):
        raise LlmProviderError.parse(f"the {what} answer is not a JSON object")
    return val


#: The error text of an error object after a ``2xx`` head that has no message (spec §7).
NO_ERROR_MESSAGE = "upstream stream error"


def read_event(data: str, what: str) -> dict[str, Any]:
    """An SSE event's data as the JSON object it must be (spec §7)."""
    try:
        val = _loads_strict_json(data)
    except (ValueError, RecursionError) as exc:
        raise LlmProviderError.parse(f"invalid {what} SSE JSON: {exc}") from exc
    if not isinstance(val, dict):
        raise LlmProviderError.parse(f"a {what} SSE event is not a JSON object")
    return val


def no_answer(what: str, field: str) -> LlmProviderError:
    """The error of a ``2xx`` answer that lacks the field its content is in (spec §7)."""
    return LlmProviderError.parse(f"the {what} answer has no {field}")


def json_entry(entry: Any, what: str) -> dict[str, Any]:
    """One entry of an answer's content, as ``what`` calls it: the object it must be (spec §7)."""
    if not isinstance(entry, dict):
        raise LlmProviderError.parse(f"{what} is not a JSON object")
    return entry


def typed_entry(entry: Any, what: str) -> tuple[dict[str, Any], str]:
    """An entry that must state its type, and that type."""
    obj = json_entry(entry, what)
    kind = non_empty_str(obj.get("type"))
    if kind is None:
        raise LlmProviderError.parse(f"{what} has no type")
    return obj, kind


def entries(value: Any) -> list[dict[str, Any]]:
    """The objects of a list; another entry is an object without fields, so what it lacks is
    refused."""
    if not isinstance(value, list):
        return []
    return [entry if isinstance(entry, dict) else {} for entry in value]


def decode_base64(data: str) -> bytes | None:
    """The bytes, or None when there are none or the text is not base64."""
    try:
        decoded = base64.b64decode(data, validate=True)
    except ValueError:
        return None
    # The decoder takes a text with bits left over, which no encoder writes.
    return decoded if decoded and base64.b64encode(decoded).decode() == data else None


def _sum_of(counts: Mapping[str, Any], *names: str) -> int | None:
    """The sum of the named counts, or None when there is none of them."""
    found = [as_token_count_or_none(counts.get(name)) for name in names]
    present = [count for count in found if count is not None]
    return sum_token_counts(*present) if present else None


def gemini_token_counts(val: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """The input and output tokens of a Gemini answer (spec §8)."""
    metadata = val.get("usageMetadata")
    counts = metadata if isinstance(metadata, dict) else {}
    return (
        _sum_of(counts, "promptTokenCount", "toolUsePromptTokenCount"),
        _sum_of(counts, "candidatesTokenCount", "thoughtsTokenCount"),
    )


def read_gemini_candidate(
    val: Mapping[str, Any], what: str, finish_reason: Callable[[str], FinishReason]
) -> tuple[dict[str, Any], bool]:
    """The first candidate of a Gemini answer or of a stream's event, and whether it says that it is
    finished; or the error that says why there is none.

    ``what`` names the answer; ``finish_reason`` maps Gemini's reasons (spec §7)."""
    candidates = entries(val.get("candidates"))
    feedback = val.get("promptFeedback")
    if candidates:
        reason = non_empty_str(candidates[0].get("finishReason"))
    else:
        reason = non_empty_str(feedback.get("blockReason")) if isinstance(feedback, dict) else None
    finish = None if reason is None else finish_reason(reason)
    if isinstance(finish, FinishReasonFiltered):
        raise LlmProviderError.filtered(finish.reason)
    if isinstance(finish, FinishReasonMaxTokens):
        raise LlmProviderError.parse(f"the {what} answer is cut off at the model's output limit")
    if isinstance(finish, FinishReasonMalformedOutput):
        raise LlmProviderError.parse(f"Gemini says that the {what} answer is malformed")
    if not candidates:
        raise no_answer(what, "candidate")
    return candidates[0], finish is not None


def finished_gemini_candidate(
    val: Mapping[str, Any], what: str, finish_reason: Callable[[str], FinishReason]
) -> dict[str, Any]:
    """The first candidate of a complete Gemini answer; one without a ``finishReason`` is not
    finished (spec §7)."""
    candidate, finished = read_gemini_candidate(val, what, finish_reason)
    if not finished:
        raise no_answer(what, "finishReason")
    return candidate

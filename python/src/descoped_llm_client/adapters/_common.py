from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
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
    ProviderKind,
    ProviderToolBlock,
    ProviderToolChunk,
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
    TokenUsage,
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
        return _write_in_string(value)
    except (ValueError, TypeError, RecursionError) as exc:
        error = type(exc).__name__
    raise LlmProviderError.configuration(f"request is not encodable: {error}")


def answer_in_string(value: Any) -> str:
    """As ``json_in_string``, for JSON that a provider sent: nested too deeply to write, the answer
    is ``parse``."""
    try:
        return _write_in_string(value)
    except RecursionError:
        pass
    raise LlmProviderError.parse("JSON in the answer is nested too deeply")


def _write_in_string(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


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

    A lone surrogate, NaN, a circular, too deep or non-JSON value is ``configuration``, and so is
    an MCP token whose credential is closed; nothing is sent.
    """
    try:
        return json.dumps(
            body,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=_encode_secret,
        ).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        error = LlmProviderError.configuration(f"request is not encodable: {type(exc).__name__}")
    except LlmProviderError as exc:
        # A closed credential, made afresh without the notes ``json`` adds on the way out.
        error = LlmProviderError(exc.detail)
    raise error


def split_opening_system(messages: Sequence[Message]) -> tuple[list[str], Sequence[Message]]:
    """The text of each opening system message, and the messages from the first user or assistant
    message on, which hold the later system messages in their places (spec/v0.3.md §2.4).

    Every system message holds text alone.
    """
    start = next((i for i, m in enumerate(messages) if m.role is not Role.SYSTEM), len(messages))
    conversation = messages[start:]
    for msg in conversation:
        if msg.role is Role.SYSTEM:
            _system_text(msg)
    return [_system_text(msg) for msg in messages[:start]], conversation


def _system_text(msg: Message) -> str:
    """The text blocks of a system message, joined; any other block is refused."""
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
                raise LlmProviderError.configuration(
                    "system message may contain only text content blocks"
                )
            case _:
                assert_never(block)
    return "".join(parts)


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


def usage_count(usage: Any, *path: str) -> int | None:
    """The count at this path of a ``usage``, or None when it is unreported (spec §7)."""
    for name in path:
        usage = usage.get(name) if isinstance(usage, dict) else None
    return as_token_count_or_none(usage)


def sum_of(usage: Any, *names: str) -> int | None:
    """The total of the named counts that are reported, at most MAX_TOKEN_COUNT; None when none of
    them is (spec §2.4, §7)."""
    found = [usage_count(usage, name) for name in names]
    present = [count for count in found if count is not None]
    return min(sum(present), MAX_TOKEN_COUNT) if present else None


@dataclass(frozen=True, slots=True)
class UsageForm:
    """How a provider's ``usage`` of a chat answer is read."""

    counts: Callable[[Any], TokenUsage | None]
    #: The fields that a count or the service tier is read from, which ``vendor`` leaves out (spec
    #: §2.4): a whole field, or with names the ones of an object.
    named: Mapping[str, tuple[str, ...]]

    def read(self, usage: Any) -> TokenUsage | None:
        """The usage of a unary answer's ``usage`` object; None when it has no count."""
        return self.with_vendor(usage, usage) if isinstance(usage, dict) else None

    def with_vendor(
        self, counts: Mapping[str, Any], fields: Mapping[str, Any]
    ) -> TokenUsage | None:
        """The counts of ``counts`` with the ``vendor`` of ``fields``."""
        usage = self.counts(counts)
        if usage is None:
            return None
        vendor: dict[str, Any] = {}
        for name, value in fields.items():
            inner = self.named.get(name)
            if inner is None:
                vendor[name] = value
            elif inner and isinstance(value, dict):
                rest = {key: held for key, held in value.items() if key not in inner}
                if rest:
                    vendor[name] = rest
        return replace(usage, vendor=vendor)


class StreamUsage:
    """What the events of one chat stream have said of its usage and its service tier so far."""

    def __init__(self, form: UsageForm) -> None:
        self._form = form
        self._counts: dict[str, Any] = {}
        self._fields: dict[str, Any] = {}
        self.service_tier: str | None = None

    def add(self, usage: Mapping[str, Any]) -> None:
        """Reads a later ``usage`` object together with the earlier ones."""
        self._counts = merge_counts(self._counts, usage)
        self._fields = _merge_fields(self._fields, usage)

    def name_tier(self, value: object) -> None:
        """Notes the tier an event names; an event that names none leaves the earlier one."""
        self.service_tier = non_empty_str(value) or self.service_tier

    def counts(self) -> TokenUsage | None:
        return self._form.counts(self._counts)

    def read(self) -> TokenUsage | None:
        return self._form.with_vendor(self._counts, self._fields)


def reported(usage: TokenUsage) -> TokenUsage | None:
    """The ``usage``, or None when it has no count (spec §7)."""
    return None if usage == TokenUsage() else usage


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


def _merge_fields(held: Mapping[str, Any], later: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of two ``usage`` objects of one stream.

    A value of the later one replaces the earlier one of its name, None replaces nothing, and an
    object is read together with the earlier one (spec §7).
    """
    merged = dict(held)
    for name, value in later.items():
        if isinstance(value, dict):
            nested = merged.get(name)
            merged[name] = _merge_fields(nested if isinstance(nested, dict) else {}, value)
        elif value is not None or name not in merged:
            merged[name] = value
    return merged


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
    if status in (402, 429):
        return LlmProviderError.rate_limited(
            RateLimitReason.QUOTA if status == 402 else rate_limit_reason(resp.kind, resp.body),
            None if resp.retry_after_ms is None else ceil_seconds(resp.retry_after_ms),
            message,
        )
    if status == 408 or 500 <= status <= 599:
        return LlmProviderError.transient(status=status, detail=message)
    return LlmProviderError.status_error(status=status, message=message)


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
                    pass  # leaves an open text block open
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
                    pass  # leaves an open thinking block open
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


def gemini_token_counts(val: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """The input and output tokens of a Gemini answer (spec §8)."""
    return gemini_metadata_counts(val.get("usageMetadata"))


def gemini_metadata_counts(counts: Any) -> tuple[int | None, int | None]:
    """The input and output tokens of a ``usageMetadata``."""
    return (
        sum_of(counts, "promptTokenCount", "toolUsePromptTokenCount"),
        sum_of(counts, "candidatesTokenCount", "thoughtsTokenCount"),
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

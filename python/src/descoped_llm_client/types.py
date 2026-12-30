from __future__ import annotations

import base64
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypeAlias, TypeVar, assert_never

if TYPE_CHECKING:
    from descoped_llm_client.credential import ProviderCredential
    from descoped_llm_client.error import LlmProviderError


class ProviderKind(StrEnum):
    OPENAI = "openai"
    OPENAI_COMPATIBLE = "openai_compatible"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    OPENROUTER = "openrouter"
    #: TypeSafe's System One decision protocol (`spec/v0.3.md` §7.6): decisions and no chat.
    SYSTEM_ONE = "system_one"

    def catalog_provider(self) -> str:
        match self:
            case ProviderKind.OPENAI | ProviderKind.OPENAI_COMPATIBLE:
                return "openai"
            case ProviderKind.GEMINI:
                return "gemini"
            case ProviderKind.ANTHROPIC:
                return "anthropic"
            case ProviderKind.OPENROUTER:
                return "openrouter"
            case ProviderKind.SYSTEM_ONE:
                return "system_one"
            case _:
                assert_never(self)


class ProviderAuthMode(StrEnum):
    UNSPECIFIED = "unspecified"
    API_KEY = "api_key"
    OAUTH_BEARER = "oauth_bearer"
    GCP_ADC = "gcp_adc"


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ReasoningEffort(StrEnum):
    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ReasoningField(StrEnum):
    """The assistant message field in which an ``openai_compatible`` server takes its reasoning
    text back. Servers differ, and some refuse a field they do not know."""

    REASONING_CONTENT = "reasoning_content"
    REASONING = "reasoning"
    # As ``thinking`` parts of the message's ``content``, as Mistral takes it back.
    CONTENT = "content"


class ChatCapability(StrEnum):
    STREAMING = "streaming"
    TOOL_USE = "tool_use"
    STRUCTURED_OUTPUTS = "structured_outputs"
    PROMPT_CACHING = "prompt_caching"
    WEB_SEARCH = "web_search"
    WEB_FETCH = "web_fetch"
    CODE_EXECUTION = "code_execution"
    FILE_SEARCH = "file_search"
    MCP = "mcp"
    TOOL_SEARCH = "tool_search"
    COMPUTER_USE = "computer_use"
    MULTIPLE_OPENING_SYSTEM_MESSAGES = "multiple_opening_system_messages"
    LATER_SYSTEM_MESSAGE = "later_system_message"


_E = TypeVar("_E", bound=StrEnum)


def _config_error(message: str) -> LlmProviderError:
    from descoped_llm_client.error import LlmProviderError

    return LlmProviderError.configuration(message)


def _parse_error(detail: str) -> LlmProviderError:
    from descoped_llm_client.error import LlmProviderError

    return LlmProviderError.parse(detail)


def _reject_non_finite_json_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant {token!r}")


def is_finite(value: float) -> bool:
    """Whether a number fits a finite double. ``math.isfinite`` raises for a larger ``int``."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _finite_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("JSON number out of range for a double")
    return val


def _finite_json_int(token: str) -> int:
    _finite_json_float(token)
    return int(token)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """An object whose keys are each given once."""
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError("an object holds a key twice")
        found[key] = value
    return found


#: An escape in JSON text, read from the left: a surrogate pair, a lone surrogate (group 1), or a
#: backslash and the character it escapes, so that an escaped backslash never starts a ``\\u``.
_JSON_ESCAPE = re.compile(
    r"\\(?:u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|(u[dD][89a-fA-F])|.)",
    re.DOTALL,
)


def _refuse_lone_surrogates(text: str) -> None:
    """Raise ValueError when JSON text holds a lone surrogate, itself or as an escape: no UTF-8
    text can carry it (spec §7, "Text in vendor JSON")."""
    text.encode()
    # Almost no text holds an escape of a surrogate, and this test is much cheaper than the scan.
    if ("\\ud" in text or "\\uD" in text) and any(m[1] for m in _JSON_ESCAPE.finditer(text)):
        raise ValueError("a JSON string holds a lone surrogate")


def _loads_strict_json(raw: str | bytes, *, unique_keys: bool = False) -> Any:
    """Parse RFC 8259 JSON, refusing ``NaN``, ``Infinity``, numbers that overflow a double, lone
    surrogates and bytes that are not UTF-8 or start with a byte order mark, and with
    ``unique_keys`` an object anywhere that holds a key twice.

    The stdlib accepts them, UTF-16 and UTF-32 bytes included, turns ``1e400`` into ``inf`` and
    keeps the last of a repeated key; here they raise ValueError.
    """
    text = raw if isinstance(raw, str) else raw.decode()
    _refuse_lone_surrogates(text)
    return json.loads(
        text,
        parse_constant=_reject_non_finite_json_constant,
        parse_float=_finite_json_float,
        parse_int=_finite_json_int,
        object_pairs_hook=_unique_keys if unique_keys else None,
    )


def _check_unknown_keys(data: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    for key in data:
        if key not in allowed:
            raise _config_error(f"unknown field '{key}' in {context}")


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _config_error(f"{context} must be a mapping/object")
    return value


def _require_str(data: Mapping[str, Any], key: str, context: str) -> str:
    val = data.get(key)
    if not isinstance(val, str):
        raise _config_error(f"{context}.{key} must be a string")
    return val


def _optional_str(data: Mapping[str, Any], key: str, context: str) -> str | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise _config_error(f"{context}.{key} must be a string or null")
    return val


def _require_int(data: Mapping[str, Any], key: str, context: str) -> int:
    val = data.get(key)
    if not isinstance(val, int) or isinstance(val, bool):
        raise _config_error(f"{context}.{key} must be an integer")
    return val


def _optional_int(data: Mapping[str, Any], key: str, context: str) -> int | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, int) or isinstance(val, bool):
        raise _config_error(f"{context}.{key} must be an integer or null")
    return val


#: The largest value of a count a caller sets, the same in every language (spec §2.4).
MAX_COUNT = 2**31 - 1
#: The largest value of any other integer: the largest that every JSON reader holds exactly
#: (RFC 8259 §6, spec §1.5).
MAX_INTEGER = 2**53 - 1


def _at_most(most: int, val: int, name: str) -> int:
    if not 0 <= val <= most:
        raise _config_error(f"{name} must be from 0 to {most}")
    return val


def _require_nonneg_int(
    data: Mapping[str, Any], key: str, context: str, most: int = MAX_INTEGER
) -> int:
    return _at_most(most, _require_int(data, key, context), f"{context}.{key}")


def _optional_nonneg_int(
    data: Mapping[str, Any], key: str, context: str, most: int = MAX_INTEGER
) -> int | None:
    val = _optional_int(data, key, context)
    return None if val is None else _at_most(most, val, f"{context}.{key}")


def _optional_count(data: Mapping[str, Any], key: str, context: str) -> int | None:
    """A count a caller sets."""
    return _optional_nonneg_int(data, key, context, MAX_COUNT)


def _optional_list(data: Mapping[str, Any], key: str, context: str) -> Sequence[Any] | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        raise _config_error(f"{context}.{key} must be a list or null")
    return val


def _require_list(data: Mapping[str, Any], key: str, context: str) -> Sequence[Any]:
    val = _optional_list(data, key, context)
    if val is None:
        raise _config_error(f"{context}.{key} must be a list")
    return val


def _optional_strings(data: Mapping[str, Any], key: str, context: str) -> tuple[str, ...] | None:
    val = _optional_list(data, key, context)
    if val is None:
        return None
    if not all(isinstance(item, str) for item in val):
        raise _config_error(f"{context}.{key} must be a list of strings")
    return tuple(val)


def _provider_options(data: Mapping[str, Any], context: str) -> Mapping[str, Any] | None:
    options = data.get("provider_options")
    if options is None:
        return None
    return _require_mapping(options, f"{context}.provider_options") or None


def _present(**fields: Any) -> dict[str, Any]:
    """The fields that have a value."""
    return {name: value for name, value in fields.items() if value is not None}


def _optional_number(data: Mapping[str, Any], key: str, context: str) -> float | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise _config_error(f"{context}.{key} must be a finite number or null")
    try:
        num = float(val)
    except OverflowError:
        num = math.inf
    if not math.isfinite(num):
        raise _config_error(f"{context}.{key} must be a finite number or null")
    return num


def _require_number(data: Mapping[str, Any], key: str, context: str) -> float:
    val = _optional_number(data, key, context)
    if val is None:
        raise _config_error(f"{context}.{key} must be a finite number")
    return val


def _optional_bool(data: Mapping[str, Any], key: str, context: str) -> bool | None:
    return None if data.get(key) is None else _require_bool(data, key, context)


def _base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _require_bytes(data: Mapping[str, Any], key: str, context: str) -> bytes:
    text = _require_str(data, key, context)
    try:
        found = base64.b64decode(text, validate=True)
    except ValueError:
        found = None
    # The decoder takes leftover bits that no encoder writes, so the bytes are written back.
    if found is None or _base64(found) != text:
        raise _config_error(f"{context}.{key} must be base64 with padding")
    return found


def _require_bool(data: Mapping[str, Any], key: str, context: str) -> bool:
    val = data.get(key)
    if not isinstance(val, bool):
        raise _config_error(f"{context}.{key} must be a boolean")
    return val


# --- SafetyCategory (closed 10-variant union) ---


@dataclass(frozen=True, slots=True)
class SafetyCategorySafety:
    kind: Literal["safety"] = "safety"


@dataclass(frozen=True, slots=True)
class SafetyCategoryRecitation:
    kind: Literal["recitation"] = "recitation"


@dataclass(frozen=True, slots=True)
class SafetyCategoryBlocklist:
    kind: Literal["blocklist"] = "blocklist"


@dataclass(frozen=True, slots=True)
class SafetyCategoryProhibitedContent:
    kind: Literal["prohibited_content"] = "prohibited_content"


@dataclass(frozen=True, slots=True)
class SafetyCategorySensitivePii:
    kind: Literal["sensitive_pii"] = "sensitive_pii"


@dataclass(frozen=True, slots=True)
class SafetyCategoryCyber:
    kind: Literal["cyber"] = "cyber"


@dataclass(frozen=True, slots=True)
class SafetyCategoryBio:
    kind: Literal["bio"] = "bio"


@dataclass(frozen=True, slots=True)
class SafetyCategoryFrontierLlm:
    kind: Literal["frontier_llm"] = "frontier_llm"


@dataclass(frozen=True, slots=True)
class SafetyCategoryGeneralHarms:
    kind: Literal["general_harms"] = "general_harms"


@dataclass(frozen=True, slots=True)
class SafetyCategoryOther:
    reason: str
    kind: Literal["other"] = "other"


SafetyCategory: TypeAlias = (
    SafetyCategorySafety
    | SafetyCategoryRecitation
    | SafetyCategoryBlocklist
    | SafetyCategoryProhibitedContent
    | SafetyCategorySensitivePii
    | SafetyCategoryCyber
    | SafetyCategoryBio
    | SafetyCategoryFrontierLlm
    | SafetyCategoryGeneralHarms
    | SafetyCategoryOther
)


def safety_category_to_dict(cat: SafetyCategory) -> dict[str, Any]:
    match cat:
        case (
            SafetyCategorySafety()
            | SafetyCategoryRecitation()
            | SafetyCategoryBlocklist()
            | SafetyCategoryProhibitedContent()
            | SafetyCategorySensitivePii()
            | SafetyCategoryCyber()
            | SafetyCategoryBio()
            | SafetyCategoryFrontierLlm()
            | SafetyCategoryGeneralHarms()
        ):
            return {"kind": cat.kind}
        case SafetyCategoryOther(reason=reason):
            return {"kind": "other", "reason": reason}
        case _:
            assert_never(cat)


def safety_category_from_dict(value: Any) -> SafetyCategory:
    data = _require_mapping(value, "SafetyCategory")
    kind = _require_str(data, "kind", "SafetyCategory")
    if kind == "other":
        _check_unknown_keys(data, frozenset({"kind", "reason"}), "SafetyCategory")
        return SafetyCategoryOther(reason=_require_str(data, "reason", "SafetyCategory"))
    _check_unknown_keys(data, frozenset({"kind"}), "SafetyCategory")
    match kind:
        case "safety":
            return SafetyCategorySafety()
        case "recitation":
            return SafetyCategoryRecitation()
        case "blocklist":
            return SafetyCategoryBlocklist()
        case "prohibited_content":
            return SafetyCategoryProhibitedContent()
        case "sensitive_pii":
            return SafetyCategorySensitivePii()
        case "cyber":
            return SafetyCategoryCyber()
        case "bio":
            return SafetyCategoryBio()
        case "frontier_llm":
            return SafetyCategoryFrontierLlm()
        case "general_harms":
            return SafetyCategoryGeneralHarms()
        case _:
            raise _config_error(f"unknown SafetyCategory kind '{kind}'")


# --- FinishReason (closed 7-variant union) ---


@dataclass(frozen=True, slots=True)
class FinishReasonEndTurn:
    kind: Literal["end_turn"] = "end_turn"


@dataclass(frozen=True, slots=True)
class FinishReasonMaxTokens:
    kind: Literal["max_tokens"] = "max_tokens"


@dataclass(frozen=True, slots=True)
class FinishReasonStopSequence:
    kind: Literal["stop_sequence"] = "stop_sequence"


@dataclass(frozen=True, slots=True)
class FinishReasonToolUse:
    kind: Literal["tool_use"] = "tool_use"


@dataclass(frozen=True, slots=True)
class FinishReasonPaused:
    """The provider stopped in the middle of its own tool calls. Send the answer back as the last
    message to continue it."""

    kind: Literal["paused"] = "paused"


@dataclass(frozen=True, slots=True)
class FinishReasonMalformedOutput:
    """The provider says that the output broke the form it had to have: the schema of the request,
    or that of a tool call. Discard the answer and run none of its tool calls (spec §2.4)."""

    kind: Literal["malformed_output"] = "malformed_output"


@dataclass(frozen=True, slots=True)
class FinishReasonFiltered:
    reason: SafetyCategory
    kind: Literal["filtered"] = "filtered"


FinishReason: TypeAlias = (
    FinishReasonEndTurn
    | FinishReasonMaxTokens
    | FinishReasonStopSequence
    | FinishReasonToolUse
    | FinishReasonPaused
    | FinishReasonMalformedOutput
    | FinishReasonFiltered
)


def finish_reason_to_dict(fr: FinishReason) -> dict[str, Any]:
    match fr:
        case (
            FinishReasonEndTurn()
            | FinishReasonMaxTokens()
            | FinishReasonStopSequence()
            | FinishReasonToolUse()
            | FinishReasonPaused()
            | FinishReasonMalformedOutput()
        ):
            return {"kind": fr.kind}
        case FinishReasonFiltered(reason=reason):
            return {"kind": "filtered", "reason": safety_category_to_dict(reason)}
        case _:
            assert_never(fr)


def finish_reason_from_dict(value: Any) -> FinishReason:
    data = _require_mapping(value, "FinishReason")
    kind = _require_str(data, "kind", "FinishReason")
    if kind == "filtered":
        _check_unknown_keys(data, frozenset({"kind", "reason"}), "FinishReason")
        return FinishReasonFiltered(reason=safety_category_from_dict(data.get("reason")))
    _check_unknown_keys(data, frozenset({"kind"}), "FinishReason")
    match kind:
        case "end_turn":
            return FinishReasonEndTurn()
        case "max_tokens":
            return FinishReasonMaxTokens()
        case "stop_sequence":
            return FinishReasonStopSequence()
        case "tool_use":
            return FinishReasonToolUse()
        case "paused":
            return FinishReasonPaused()
        case "malformed_output":
            return FinishReasonMalformedOutput()
        case _:
            raise _config_error(f"unknown FinishReason kind '{kind}'")


# --- MediaSource (closed 2-variant union) ---


@dataclass(frozen=True, slots=True)
class Base64Source:
    """The bytes in standard base64 with padding (RFC 4648 §4), and their IANA media type."""

    media_type: str
    data: str
    kind: Literal["base64"] = "base64"


@dataclass(frozen=True, slots=True)
class UrlSource:
    """A public address the provider fetches; the library never fetches it."""

    url: str
    kind: Literal["url"] = "url"


MediaSource: TypeAlias = Base64Source | UrlSource


def _media_source_to_dict(source: MediaSource) -> dict[str, Any]:
    match source:
        case Base64Source(media_type=media_type, data=data):
            return {"kind": "base64", "media_type": media_type, "data": data}
        case UrlSource(url=url):
            return {"kind": "url", "url": url}
        case _:
            assert_never(source)


def _media_source_from_dict(value: Any) -> MediaSource:
    data = _require_mapping(value, "MediaSource")
    kind = _require_str(data, "kind", "MediaSource")
    match kind:
        case "base64":
            _check_unknown_keys(data, frozenset({"kind", "media_type", "data"}), "MediaSource")
            return Base64Source(
                media_type=_require_str(data, "media_type", "MediaSource"),
                data=_require_str(data, "data", "MediaSource"),
            )
        case "url":
            _check_unknown_keys(data, frozenset({"kind", "url"}), "MediaSource")
            return UrlSource(url=_require_str(data, "url", "MediaSource"))
        case _:
            raise _config_error(f"unknown MediaSource kind '{kind}'")


_IMAGE_MEDIA_TYPE = re.compile(r"image/[A-Za-z0-9!#$&^_.+-]+")


def _check_image_source(source: MediaSource) -> None:
    """Refuses an image's data whose media type is not an image type (`spec/v0.3.md` §2.5, step 8):
    the rule every image keeps, in a chat, in the state of a decision and in an image to change."""
    match source:
        case Base64Source(media_type=media_type, data=data):
            if not isinstance(media_type, str) or not isinstance(data, str):
                raise _config_error("the media_type and the data of an image must be texts")
            if _IMAGE_MEDIA_TYPE.fullmatch(media_type) is None:
                raise _config_error("an image must have an image media type, such as image/png")
        case UrlSource(url=url):
            if not isinstance(url, str):
                raise _config_error("the url of an image must be a text")
        case _:
            assert_never(source)


# --- Citation ---


@dataclass(frozen=True, slots=True)
class Citation:
    """One source of a ``TextBlock`` in a response (spec/v0.3.md §2.4).

    ``file_id`` is the provider's id of the file that is the source, or of a file the model made;
    ``container_id`` names the container that holds it, when it is there. ``cited_text`` is text of
    the source and ``page`` its page, as the provider counts it. ``start`` and ``end`` (exclusive)
    are indices into the block's ``text``, and None when the provider names no part of it.
    ``encrypted`` is Anthropic's opaque reference to the source, sent back with the block.
    """

    url: str | None = None
    file_id: str | None = None
    container_id: str | None = None
    title: str | None = None
    cited_text: str | None = None
    page: int | None = None
    start: int | None = None
    end: int | None = None
    encrypted: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            url=self.url,
            file_id=self.file_id,
            container_id=self.container_id,
            title=self.title,
            cited_text=self.cited_text,
            page=self.page,
            start=self.start,
            end=self.end,
            encrypted=self.encrypted,
        )

    @classmethod
    def from_dict(cls, value: Any) -> Citation:
        data = _require_mapping(value, "Citation")
        _check_unknown_keys(
            data,
            frozenset(
                {
                    "url",
                    "file_id",
                    "container_id",
                    "title",
                    "cited_text",
                    "page",
                    "start",
                    "end",
                    "encrypted",
                }
            ),
            "Citation",
        )
        return cls(
            url=_optional_str(data, "url", "Citation"),
            file_id=_optional_str(data, "file_id", "Citation"),
            container_id=_optional_str(data, "container_id", "Citation"),
            title=_optional_str(data, "title", "Citation"),
            cited_text=_optional_str(data, "cited_text", "Citation"),
            page=_optional_nonneg_int(data, "page", "Citation"),
            start=_optional_nonneg_int(data, "start", "Citation"),
            end=_optional_nonneg_int(data, "end", "Citation"),
            encrypted=_optional_str(data, "encrypted", "Citation"),
        )


# --- ContentBlock (closed 8-variant union) ---


@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str
    #: The sources a provider gives for this text.
    citations: tuple[Citation, ...] = ()
    #: What OpenAI says the text is, as it names it: ``commentary``, a remark on the way to the
    #: answer, or ``final_answer``.
    phase: str | None = None
    #: Gemini's opaque signature of the text, which Google recommends to send back.
    signature: str | None = None
    kind: Literal["text"] = "text"


@dataclass(frozen=True, slots=True)
class ImageBlock:
    """An image for the model to read, in a ``user`` message or a tool result."""

    source: MediaSource
    kind: Literal["image"] = "image"


@dataclass(frozen=True, slots=True)
class DocumentBlock:
    """A PDF for the model to read, in a ``user`` message or a tool result."""

    source: MediaSource
    filename: str | None = None
    kind: Literal["document"] = "document"


@dataclass(frozen=True, slots=True)
class ToolUseBlock:
    """A call the model asks the caller to run.

    ``toolset`` is the provider's own mark of a call that belongs to its computer use, not to
    ``LlmRequest.tools``. ``namespace`` is OpenAI's namespace of a call to a tool that tool search
    loaded, which OpenAI requires back with the call.
    """

    id: str
    name: str
    input: dict[str, Any]
    signature: str | None = None
    toolset: str | None = None
    namespace: str | None = None
    kind: Literal["tool_use"] = "tool_use"


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    """What a tool gave: its text, and the images and documents besides it, such as a screenshot.

    ``data`` is what the provider takes with a result in a form of its own, such as the open tabs of
    a browser or a confirmed safety check.
    """

    tool_use_id: str
    output: str
    is_error: bool
    media: tuple[ImageBlock | DocumentBlock, ...] = ()
    data: dict[str, Any] | None = None
    kind: Literal["tool_result"] = "tool_result"


@dataclass(frozen=True, slots=True)
class ThinkingBlock:
    text: str
    signature: str | None = None
    encrypted: str | None = None
    #: Whose ``signature`` or ``encrypted`` it is; there whenever one of them is.
    provider: ProviderKind | None = None
    kind: Literal["thinking"] = "thinking"


@dataclass(frozen=True, slots=True)
class RedactedThinkingBlock:
    data: str
    kind: Literal["redacted_thinking"] = "redacted_thinking"


@dataclass(frozen=True, slots=True)
class ProviderToolBlock:
    """A piece of an answer in the provider's own JSON: what it did with a tool it runs itself, or a
    block that has no other kind here.

    Send it back unchanged; only the same provider reads it.
    """

    provider: ProviderKind
    data: dict[str, Any]
    kind: Literal["provider_tool"] = "provider_tool"


ContentBlock: TypeAlias = (
    TextBlock
    | ImageBlock
    | DocumentBlock
    | ToolUseBlock
    | ToolResultBlock
    | ThinkingBlock
    | RedactedThinkingBlock
    | ProviderToolBlock
)


def content_block_to_dict(block: ContentBlock) -> dict[str, Any]:
    match block:
        case TextBlock(text=text, citations=citations, phase=phase, signature=text_sig):
            text_block: dict[str, Any] = {
                "kind": "text",
                "text": text,
                **_present(phase=phase, signature=text_sig),
            }
            if citations:
                text_block["citations"] = [c.to_dict() for c in citations]
            return text_block
        case ImageBlock(source=source):
            return {"kind": "image", "source": _media_source_to_dict(source)}
        case DocumentBlock(source=source, filename=filename):
            return {
                "kind": "document",
                "source": _media_source_to_dict(source),
                **_present(filename=filename),
            }
        case ToolUseBlock(
            id=id_, name=name, input=inp, signature=sig, toolset=toolset, namespace=namespace
        ):
            return {
                "kind": "tool_use",
                "id": id_,
                "name": name,
                "input": inp,
                **_present(toolset=toolset, signature=sig, namespace=namespace),
            }
        case ToolResultBlock(
            tool_use_id=tid, output=output, is_error=is_error, media=media, data=own
        ):
            result: dict[str, Any] = {
                "kind": "tool_result",
                "tool_use_id": tid,
                "output": output,
                "is_error": is_error,
            }
            if media:
                result["media"] = [content_block_to_dict(item) for item in media]
            return result | _present(data=own)
        case ThinkingBlock(text=text, signature=sig, encrypted=enc, provider=owner):
            return {
                "kind": "thinking",
                "text": text,
                **_present(
                    signature=sig, encrypted=enc, provider=None if owner is None else owner.value
                ),
            }
        case RedactedThinkingBlock(data=data):
            return {"kind": "redacted_thinking", "data": data}
        case ProviderToolBlock(provider=provider, data=tool_data):
            return {"kind": "provider_tool", "provider": provider.value, "data": tool_data}
        case _:
            assert_never(block)


def _provider_kind(data: Mapping[str, Any], context: str) -> ProviderKind:
    raw_provider = _require_str(data, "provider", context)
    try:
        return ProviderKind(raw_provider)
    except ValueError as exc:
        raise _config_error(f"invalid {context}.provider '{raw_provider}'") from exc


def _provider_tool_fields(
    data: Mapping[str, Any], context: str
) -> tuple[ProviderKind, dict[str, Any]]:
    _check_unknown_keys(data, frozenset({"kind", "provider", "data"}), context)
    provider = _provider_kind(data, context)
    tool_data = data.get("data")
    if not isinstance(tool_data, dict):
        raise _config_error(f"{context}.data must be a JSON object")
    return provider, dict(tool_data)


def _media_block_from_dict(value: Any) -> ImageBlock | DocumentBlock:
    block = content_block_from_dict(value)
    if not isinstance(block, (ImageBlock, DocumentBlock)):
        raise _config_error("the media of a tool result holds only image and document blocks")
    return block


def content_block_from_dict(value: Any) -> ContentBlock:
    data = _require_mapping(value, "ContentBlock")
    kind = _require_str(data, "kind", "ContentBlock")
    match kind:
        case "text":
            _check_unknown_keys(
                data,
                frozenset({"kind", "text", "citations", "phase", "signature"}),
                "ContentBlock",
            )
            return TextBlock(
                text=_require_str(data, "text", "ContentBlock"),
                citations=tuple(
                    Citation.from_dict(c)
                    for c in _optional_list(data, "citations", "ContentBlock") or ()
                ),
                phase=_optional_str(data, "phase", "ContentBlock"),
                signature=_optional_str(data, "signature", "ContentBlock"),
            )
        case "image":
            _check_unknown_keys(data, frozenset({"kind", "source"}), "ContentBlock")
            return ImageBlock(source=_media_source_from_dict(data.get("source")))
        case "document":
            _check_unknown_keys(data, frozenset({"kind", "source", "filename"}), "ContentBlock")
            return DocumentBlock(
                source=_media_source_from_dict(data.get("source")),
                filename=_optional_str(data, "filename", "ContentBlock"),
            )
        case "tool_use":
            _check_unknown_keys(
                data,
                frozenset({"kind", "id", "name", "input", "toolset", "signature", "namespace"}),
                "ContentBlock",
            )
            inp = data.get("input")
            if not isinstance(inp, dict):
                raise _config_error("ContentBlock.input must be a JSON object")
            return ToolUseBlock(
                id=_require_str(data, "id", "ContentBlock"),
                name=_require_str(data, "name", "ContentBlock"),
                input=dict(inp),
                signature=_optional_str(data, "signature", "ContentBlock"),
                toolset=_optional_str(data, "toolset", "ContentBlock"),
                namespace=_optional_str(data, "namespace", "ContentBlock"),
            )
        case "tool_result":
            _check_unknown_keys(
                data,
                frozenset({"kind", "tool_use_id", "output", "is_error", "media", "data"}),
                "ContentBlock",
            )
            return ToolResultBlock(
                tool_use_id=_require_str(data, "tool_use_id", "ContentBlock"),
                output=_require_str(data, "output", "ContentBlock"),
                is_error=_require_bool(data, "is_error", "ContentBlock"),
                media=tuple(
                    _media_block_from_dict(item)
                    for item in _optional_list(data, "media", "ContentBlock") or ()
                ),
                data=(
                    None
                    if data.get("data") is None
                    else dict(_require_mapping(data["data"], "ContentBlock.data"))
                ),
            )
        case "thinking":
            _check_unknown_keys(
                data,
                frozenset({"kind", "text", "signature", "encrypted", "provider"}),
                "ContentBlock",
            )
            return ThinkingBlock(
                text=_require_str(data, "text", "ContentBlock"),
                signature=_optional_str(data, "signature", "ContentBlock"),
                encrypted=_optional_str(data, "encrypted", "ContentBlock"),
                provider=(
                    None if data.get("provider") is None else _provider_kind(data, "ContentBlock")
                ),
            )
        case "redacted_thinking":
            _check_unknown_keys(data, frozenset({"kind", "data"}), "ContentBlock")
            return RedactedThinkingBlock(data=_require_str(data, "data", "ContentBlock"))
        case "provider_tool":
            provider, tool_data = _provider_tool_fields(data, "ContentBlock")
            return ProviderToolBlock(provider=provider, data=tool_data)
        case _:
            raise _config_error(f"unknown ContentBlock kind '{kind}'")


# --- Message ---


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: Sequence[ContentBlock]

    def __post_init__(self) -> None:
        if not isinstance(self.content, tuple):
            object.__setattr__(self, "content", tuple(self.content))

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role=Role.SYSTEM, content=(TextBlock(text=text),))

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role=Role.USER, content=(TextBlock(text=text),))

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role=Role.ASSISTANT, content=(TextBlock(text=text),))

    @classmethod
    def tool_result(cls, id_or_call: str | ToolUseBlock, output: str) -> Message:
        tool_use_id = id_or_call.id if isinstance(id_or_call, ToolUseBlock) else id_or_call
        return cls(
            role=Role.USER,
            content=(ToolResultBlock(tool_use_id=tool_use_id, output=output, is_error=False),),
        )

    @classmethod
    def tool_error(cls, id_or_call: str | ToolUseBlock, error: str) -> Message:
        tool_use_id = id_or_call.id if isinstance(id_or_call, ToolUseBlock) else id_or_call
        return cls(
            role=Role.USER,
            content=(ToolResultBlock(tool_use_id=tool_use_id, output=error, is_error=True),),
        )

    @classmethod
    def tool_results(cls, blocks: Sequence[ToolResultBlock]) -> Message:
        if isinstance(blocks, (str, bytes)) or not blocks:
            raise _config_error("tool_results requires at least one ToolResultBlock")
        validated: list[ToolResultBlock] = []
        for block in blocks:
            if not isinstance(block, ToolResultBlock):
                raise _config_error("tool_results accepts only ToolResultBlock instances")
            validated.append(block)
        return cls(role=Role.USER, content=tuple(validated))

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "content": [content_block_to_dict(b) for b in self.content],
        }

    @classmethod
    def from_dict(cls, value: Any) -> Message:
        data = _require_mapping(value, "Message")
        _check_unknown_keys(data, frozenset({"role", "content"}), "Message")
        role_raw = _require_str(data, "role", "Message")
        try:
            role = Role(role_raw)
        except ValueError as exc:
            raise _config_error(f"invalid Message.role '{role_raw}'") from exc
        raw_content = data.get("content")
        if not isinstance(raw_content, Sequence) or isinstance(raw_content, (str, bytes)):
            raise _config_error("Message.content must be a list of ContentBlock")
        blocks = tuple(content_block_from_dict(item) for item in raw_content)
        return cls(role=role, content=blocks)


# --- ToolDefinition & ToolChoice ---


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    strict: bool | None = None
    """Whether the provider must hold the arguments to the schema. ``None`` leaves the choice to
    the adapter."""
    defer_loading: bool | None = None
    """``True`` keeps the tool out of the model's context until a :class:`ToolSearch` finds it."""

    def to_dict(self) -> dict[str, Any]:
        return _present(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            strict=self.strict,
            defer_loading=self.defer_loading,
        )

    @classmethod
    def from_dict(cls, value: Any) -> ToolDefinition:
        data = _require_mapping(value, "ToolDefinition")
        _check_unknown_keys(
            data,
            frozenset({"name", "description", "input_schema", "strict", "defer_loading"}),
            "ToolDefinition",
        )
        schema = data.get("input_schema")
        if not isinstance(schema, dict):
            raise _config_error("ToolDefinition.input_schema must be a JSON object")
        return cls(
            name=_require_str(data, "name", "ToolDefinition"),
            description=_require_str(data, "description", "ToolDefinition"),
            input_schema=dict(schema),
            strict=(
                _require_bool(data, "strict", "ToolDefinition")
                if data.get("strict") is not None
                else None
            ),
            defer_loading=(
                _require_bool(data, "defer_loading", "ToolDefinition")
                if data.get("defer_loading") is not None
                else None
            ),
        )


# --- ProviderTool (closed 6-variant union) ---


@dataclass(frozen=True, slots=True)
class UserLocation:
    """An approximate place to search from: ``country`` is an ISO 3166-1 alpha-2 code and
    ``timezone`` an IANA time zone name."""

    city: str | None = None
    region: str | None = None
    country: str | None = None
    timezone: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            city=self.city, region=self.region, country=self.country, timezone=self.timezone
        )

    @classmethod
    def from_dict(cls, value: Any) -> UserLocation:
        data = _require_mapping(value, "UserLocation")
        _check_unknown_keys(
            data, frozenset({"city", "region", "country", "timezone"}), "UserLocation"
        )
        return cls(
            city=_optional_str(data, "city", "UserLocation"),
            region=_optional_str(data, "region", "UserLocation"),
            country=_optional_str(data, "country", "UserLocation"),
            timezone=_optional_str(data, "timezone", "UserLocation"),
        )


@dataclass(frozen=True, slots=True)
class TimeRange:
    """The time a web search is limited to: from ``start`` on and before ``end``, each an RFC 3339
    date and time with its offset, such as ``2026-12-01T00:00:00Z``."""

    start: str
    end: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end}

    @classmethod
    def from_dict(cls, value: Any) -> TimeRange:
        data = _require_mapping(value, "TimeRange")
        _check_unknown_keys(data, frozenset({"start", "end"}), "TimeRange")
        return cls(
            start=_require_str(data, "start", "TimeRange"),
            end=_require_str(data, "end", "TimeRange"),
        )


def _refuse_bare_string(value: Sequence[str] | None, name: str) -> None:
    """A ``str`` is a sequence of its letters, so a type checker lets one pass for a list."""
    if isinstance(value, str):
        raise _config_error(f"{name} must be a list of strings, not a string")


@dataclass(frozen=True, slots=True)
class WebSearch:
    """The provider searches the web (spec/v0.3.md §2.4).

    A provider refuses an option it has no field for. Give ``allowed_domains`` or
    ``blocked_domains``, not both. Only the Gemini API takes a ``time_range``.
    """

    max_uses: int | None = None
    allowed_domains: Sequence[str] | None = None
    blocked_domains: Sequence[str] | None = None
    user_location: UserLocation | None = None
    time_range: TimeRange | None = None
    kind: Literal["web_search"] = "web_search"

    def __post_init__(self) -> None:
        _refuse_bare_string(self.allowed_domains, "allowed_domains")
        _refuse_bare_string(self.blocked_domains, "blocked_domains")


@dataclass(frozen=True, slots=True)
class WebFetch:
    """The provider reads pages by their address (spec/v0.3.md §2.4).

    A provider refuses an option it has no field for. Give ``allowed_domains`` or
    ``blocked_domains``, not both. ``max_content_tokens`` is the most tokens of a page the model
    gets to read.
    """

    max_uses: int | None = None
    allowed_domains: Sequence[str] | None = None
    blocked_domains: Sequence[str] | None = None
    max_content_tokens: int | None = None
    kind: Literal["web_fetch"] = "web_fetch"

    def __post_init__(self) -> None:
        _refuse_bare_string(self.allowed_domains, "allowed_domains")
        _refuse_bare_string(self.blocked_domains, "blocked_domains")


@dataclass(frozen=True, slots=True)
class CodeExecution:
    """The provider runs code the model writes (spec/v0.3.md §2.4).

    ``container`` is the id of an earlier container, whose files are still there:
    ``LlmResponse.container_id``.
    """

    container: str | None = None
    kind: Literal["code_execution"] = "code_execution"


@dataclass(frozen=True, slots=True)
class FileSearch:
    """The provider searches files the caller has given it (spec/v0.3.md §2.4).

    ``stores`` holds the provider's ids or names of the places that hold the files. ``filter``
    limits the files, in the provider's own form: a JSON object on ``openai``, a string on
    ``gemini``.
    """

    stores: Sequence[str]
    max_results: int | None = None
    filter: str | dict[str, Any] | None = None
    kind: Literal["file_search"] = "file_search"

    def __post_init__(self) -> None:
        _refuse_bare_string(self.stores, "stores")


@dataclass(frozen=True, slots=True)
class McpServer:
    """One remote MCP server the provider reaches over HTTPS (spec/v0.3.md §2.4).

    ``name`` is the caller's name for the server, unique in the request; ``url`` its absolute
    ``https://`` URL. ``authorization`` is the OAuth access token the server takes, an
    :class:`OauthBearerCredential` that stays the caller's: it shows as
    ``<redacted:oauth_bearer>``, is never part of the JSON form (so the ``request_digest`` and a
    cassette never hold it), and decoding refuses the key. ``allowed_tools`` are the only tools of
    the server the model may call; all when ``None``. ``defer_loading`` ``True`` keeps the server's
    tools out of the model's context until a :class:`ToolSearch` finds them. Two servers that
    differ only in which token they hold are equal: equality sees whether a token is there, never
    the token.
    """

    name: str
    url: str
    authorization: ProviderCredential | None = None
    allowed_tools: Sequence[str] | None = None
    defer_loading: bool | None = None

    def __post_init__(self) -> None:
        _refuse_bare_string(self.allowed_tools, "allowed_tools")

    def _key(self) -> tuple[str, str, bool, tuple[str, ...] | None, bool | None]:
        tools = None if self.allowed_tools is None else tuple(self.allowed_tools)
        return (self.name, self.url, self.authorization is not None, tools, self.defer_loading)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, McpServer):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def to_dict(self) -> dict[str, Any]:
        """The JSON form, which never holds ``authorization``."""
        return _present(
            name=self.name,
            url=self.url,
            allowed_tools=None if self.allowed_tools is None else list(self.allowed_tools),
            defer_loading=self.defer_loading,
        )

    @classmethod
    def from_dict(cls, value: Any) -> McpServer:
        data = _require_mapping(value, "McpServer")
        _check_unknown_keys(
            data, frozenset({"name", "url", "allowed_tools", "defer_loading"}), "McpServer"
        )
        return cls(
            name=_require_str(data, "name", "McpServer"),
            url=_require_str(data, "url", "McpServer"),
            allowed_tools=_strings(data, "allowed_tools", "McpServer"),
            defer_loading=(
                _require_bool(data, "defer_loading", "McpServer")
                if data.get("defer_loading") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class Mcp:
    """The provider connects to remote MCP servers, lists their tools and calls them itself
    (spec/v0.3.md §2.4)."""

    servers: Sequence[McpServer]
    kind: Literal["mcp"] = "mcp"

    def __post_init__(self) -> None:
        if not isinstance(self.servers, tuple):
            object.__setattr__(self, "servers", tuple(self.servers))


@dataclass(frozen=True, slots=True)
class ToolSearch:
    """The model searches the deferred tools and MCP servers (``defer_loading``) by what they do
    and loads the ones it needs (spec/v0.3.md §2.4)."""

    kind: Literal["tool_search"] = "tool_search"


class ComputerEnvironment(StrEnum):
    """The screen the caller has for the model."""

    BROWSER = "browser"
    MOBILE = "mobile"
    DESKTOP = "desktop"


@dataclass(frozen=True, slots=True)
class ComputerUse:
    """Gives the model the provider's own actions on a screen (spec/v0.3.md §2.4).

    The caller carries the actions out. ``excluded_actions`` are the ones the model may not take, by
    the provider's own names.
    """

    environment: ComputerEnvironment
    excluded_actions: Sequence[str] = ()

    def __post_init__(self) -> None:
        _refuse_bare_string(self.excluded_actions, "excluded_actions")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"environment": self.environment.value}
        if self.excluded_actions:
            out["excluded_actions"] = list(self.excluded_actions)
        return out

    @classmethod
    def from_dict(cls, value: Any) -> ComputerUse:
        data = _require_mapping(value, "ComputerUse")
        _check_unknown_keys(data, frozenset({"environment", "excluded_actions"}), "ComputerUse")
        name = _require_str(data, "environment", "ComputerUse")
        try:
            environment = ComputerEnvironment(name)
        except ValueError as exc:
            raise _config_error(f"unknown ComputerUse.environment '{name}'") from exc
        return cls(
            environment=environment,
            excluded_actions=_strings(data, "excluded_actions", "ComputerUse") or (),
        )


ProviderTool: TypeAlias = WebSearch | WebFetch | CodeExecution | FileSearch | Mcp | ToolSearch


def provider_tool_to_dict(tool: ProviderTool) -> dict[str, Any]:
    match tool:
        case WebSearch() | WebFetch():
            return _web_tool_to_dict(tool)
        case CodeExecution():
            return _present(kind=tool.kind, container=tool.container)
        case FileSearch():
            return _present(
                kind=tool.kind,
                stores=list(tool.stores),
                max_results=tool.max_results,
                filter=tool.filter,
            )
        case Mcp(servers=servers):
            return {"kind": tool.kind, "servers": [server.to_dict() for server in servers]}
        case ToolSearch():
            return {"kind": tool.kind}
        case _:
            assert_never(tool)


def _web_tool_to_dict(tool: WebSearch | WebFetch) -> dict[str, Any]:
    out = _present(
        kind=tool.kind,
        max_uses=tool.max_uses,
        allowed_domains=None if tool.allowed_domains is None else list(tool.allowed_domains),
        blocked_domains=None if tool.blocked_domains is None else list(tool.blocked_domains),
    )
    match tool:
        case WebSearch(user_location=location, time_range=time_range):
            if location is not None:
                out["user_location"] = location.to_dict()
            if time_range is not None:
                out["time_range"] = time_range.to_dict()
        case WebFetch(max_content_tokens=limit):
            if limit is not None:
                out["max_content_tokens"] = limit
        case _:
            assert_never(tool)
    return out


def _strings(
    data: Mapping[str, Any], key: str, label: str = "ProviderTool"
) -> tuple[str, ...] | None:
    items = _optional_list(data, key, label)
    if items is None:
        return None
    if not all(isinstance(item, str) for item in items):
        raise _config_error(f"{label}.{key} entries must be strings")
    return tuple(items)


def _file_filter(value: Any) -> str | dict[str, Any] | None:
    if value is None or isinstance(value, str):
        return value
    return dict(_require_mapping(value, "ProviderTool.filter"))


def provider_tool_from_dict(value: Any) -> ProviderTool:
    data = _require_mapping(value, "ProviderTool")
    kind = _require_str(data, "kind", "ProviderTool")
    common = frozenset({"kind", "max_uses", "allowed_domains", "blocked_domains"})
    match kind:
        case "web_search":
            _check_unknown_keys(data, common | {"user_location", "time_range"}, "ProviderTool")
            raw_location = data.get("user_location")
            raw_range = data.get("time_range")
            return WebSearch(
                max_uses=_optional_count(data, "max_uses", "ProviderTool"),
                allowed_domains=_strings(data, "allowed_domains"),
                blocked_domains=_strings(data, "blocked_domains"),
                user_location=(
                    None if raw_location is None else UserLocation.from_dict(raw_location)
                ),
                time_range=None if raw_range is None else TimeRange.from_dict(raw_range),
            )
        case "web_fetch":
            _check_unknown_keys(data, common | {"max_content_tokens"}, "ProviderTool")
            return WebFetch(
                max_uses=_optional_count(data, "max_uses", "ProviderTool"),
                allowed_domains=_strings(data, "allowed_domains"),
                blocked_domains=_strings(data, "blocked_domains"),
                max_content_tokens=_optional_count(data, "max_content_tokens", "ProviderTool"),
            )
        case "code_execution":
            _check_unknown_keys(data, frozenset({"kind", "container"}), "ProviderTool")
            return CodeExecution(container=_optional_str(data, "container", "ProviderTool"))
        case "file_search":
            _check_unknown_keys(
                data, frozenset({"kind", "stores", "max_results", "filter"}), "ProviderTool"
            )
            stores = _strings(data, "stores")
            if stores is None:
                raise _config_error("ProviderTool.stores is required")
            return FileSearch(
                stores=stores,
                max_results=_optional_count(data, "max_results", "ProviderTool"),
                filter=_file_filter(data.get("filter")),
            )
        case "mcp":
            _check_unknown_keys(data, frozenset({"kind", "servers"}), "ProviderTool")
            servers = _optional_list(data, "servers", "ProviderTool")
            if servers is None:
                raise _config_error("ProviderTool.servers is required")
            return Mcp(servers=tuple(McpServer.from_dict(server) for server in servers))
        case "tool_search":
            _check_unknown_keys(data, frozenset({"kind"}), "ProviderTool")
            return ToolSearch()
        case _:
            raise _config_error(f"unknown ProviderTool kind '{kind}'")


@dataclass(frozen=True, slots=True)
class ToolChoiceAuto:
    kind: Literal["auto"] = "auto"


@dataclass(frozen=True, slots=True)
class ToolChoiceNone:
    kind: Literal["none"] = "none"


@dataclass(frozen=True, slots=True)
class ToolChoiceRequired:
    kind: Literal["required"] = "required"


@dataclass(frozen=True, slots=True)
class ToolChoiceTool:
    name: str
    kind: Literal["tool"] = "tool"


ToolChoice: TypeAlias = ToolChoiceAuto | ToolChoiceNone | ToolChoiceRequired | ToolChoiceTool


def tool_choice_to_dict(tc: ToolChoice) -> dict[str, Any]:
    match tc:
        case ToolChoiceAuto() | ToolChoiceNone() | ToolChoiceRequired():
            return {"kind": tc.kind}
        case ToolChoiceTool(name=name):
            return {"kind": "tool", "name": name}
        case _:
            assert_never(tc)


def tool_choice_from_dict(value: Any) -> ToolChoice:
    data = _require_mapping(value, "ToolChoice")
    kind = _require_str(data, "kind", "ToolChoice")
    if kind == "tool":
        _check_unknown_keys(data, frozenset({"kind", "name"}), "ToolChoice")
        return ToolChoiceTool(name=_require_str(data, "name", "ToolChoice"))
    _check_unknown_keys(data, frozenset({"kind"}), "ToolChoice")
    match kind:
        case "auto":
            return ToolChoiceAuto()
        case "none":
            return ToolChoiceNone()
        case "required":
            return ToolChoiceRequired()
        case _:
            raise _config_error(f"unknown ToolChoice kind '{kind}'")


# --- ResponseFormat ---


@dataclass(frozen=True, slots=True)
class ResponseFormatAuto:
    kind: Literal["auto"] = "auto"


@dataclass(frozen=True, slots=True)
class ResponseFormatJsonSchema:
    name: str
    schema: dict[str, Any]
    kind: Literal["json_schema"] = "json_schema"


ResponseFormat: TypeAlias = ResponseFormatAuto | ResponseFormatJsonSchema


def response_format_to_dict(rf: ResponseFormat) -> dict[str, Any]:
    match rf:
        case ResponseFormatAuto():
            return {"kind": "auto"}
        case ResponseFormatJsonSchema(name=name, schema=schema):
            return {"kind": "json_schema", "name": name, "schema": schema}
        case _:
            assert_never(rf)


def response_format_from_dict(value: Any) -> ResponseFormat:
    data = _require_mapping(value, "ResponseFormat")
    kind = _require_str(data, "kind", "ResponseFormat")
    match kind:
        case "auto":
            _check_unknown_keys(data, frozenset({"kind"}), "ResponseFormat")
            return ResponseFormatAuto()
        case "json_schema":
            _check_unknown_keys(data, frozenset({"kind", "name", "schema"}), "ResponseFormat")
            schema = data.get("schema")
            if not isinstance(schema, dict):
                raise _config_error("ResponseFormat.schema must be a JSON object")
            return ResponseFormatJsonSchema(
                name=_require_str(data, "name", "ResponseFormat"),
                schema=dict(schema),
            )
        case _:
            raise _config_error(f"unknown ResponseFormat kind '{kind}'")


# --- Sampling & LlmRequest ---


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.temperature is not None:
            out["temperature"] = self.temperature
        if self.top_p is not None:
            out["top_p"] = self.top_p
        if self.top_k is not None:
            out["top_k"] = self.top_k
        return out

    @classmethod
    def from_dict(cls, value: Any) -> Sampling:
        data = _require_mapping(value, "Sampling")
        _check_unknown_keys(data, frozenset({"temperature", "top_p", "top_k"}), "Sampling")
        top_k = _optional_count(data, "top_k", "Sampling")
        return cls(
            temperature=_optional_number(data, "temperature", "Sampling"),
            top_p=_optional_number(data, "top_p", "Sampling"),
            top_k=top_k,
        )


@dataclass(frozen=True, slots=True)
class LlmRequest:
    model: str
    messages: Sequence[Message]
    max_tokens: int
    tools: Sequence[ToolDefinition] = ()
    tool_choice: ToolChoice | None = None
    response_format: ResponseFormat = field(default_factory=ResponseFormatAuto)
    sampling: Sampling = field(default_factory=Sampling)
    reasoning: ReasoningEffort | None = None
    #: Ask the provider to cache the prompt (spec §7); omitted from the JSON form when False.
    prompt_caching: bool = False
    #: Tools the provider runs itself; omitted from the JSON form when empty.
    provider_tools: Sequence[ProviderTool] = ()
    #: Gives the model actions on a screen that the caller carries out.
    computer_use: ComputerUse | None = None
    #: Settings of the provider that the request has no field for, by its own names
    #: (`spec/v0.3.md` §7).
    provider_options: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.messages, tuple):
            object.__setattr__(self, "messages", tuple(self.messages))
        if not isinstance(self.tools, tuple):
            object.__setattr__(self, "tools", tuple(self.tools))
        if not isinstance(self.provider_tools, tuple):
            object.__setattr__(self, "provider_tools", tuple(self.provider_tools))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in self.messages],
            "max_tokens": self.max_tokens,
            "tools": [t.to_dict() for t in self.tools],
            "response_format": response_format_to_dict(self.response_format),
            "sampling": self.sampling.to_dict(),
        }
        if self.tool_choice is not None:
            out["tool_choice"] = tool_choice_to_dict(self.tool_choice)
        if self.reasoning is not None:
            out["reasoning"] = self.reasoning.value
        if self.prompt_caching:
            out["prompt_caching"] = True
        if self.provider_tools:
            out["provider_tools"] = [provider_tool_to_dict(t) for t in self.provider_tools]
        if self.computer_use is not None:
            out["computer_use"] = self.computer_use.to_dict()
        if self.provider_options:
            out["provider_options"] = dict(self.provider_options)
        return out

    @classmethod
    def from_dict(cls, value: Any) -> LlmRequest:
        data = _require_mapping(value, "LlmRequest")
        _check_unknown_keys(
            data,
            frozenset(
                {
                    "model",
                    "messages",
                    "max_tokens",
                    "tools",
                    "tool_choice",
                    "response_format",
                    "sampling",
                    "reasoning",
                    "prompt_caching",
                    "provider_tools",
                    "computer_use",
                    "provider_options",
                }
            ),
            "LlmRequest",
        )
        model = _require_str(data, "model", "LlmRequest")
        raw_msgs = data.get("messages")
        if not isinstance(raw_msgs, Sequence) or isinstance(raw_msgs, (str, bytes)):
            raise _config_error("LlmRequest.messages must be a list of Message")
        messages = tuple(Message.from_dict(m) for m in raw_msgs)
        max_tokens = _require_nonneg_int(data, "max_tokens", "LlmRequest", MAX_COUNT)

        raw_tools = data.get("tools")
        if raw_tools is None:
            tools: tuple[ToolDefinition, ...] = ()
        elif isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes)):
            tools = tuple(ToolDefinition.from_dict(t) for t in raw_tools)
        else:
            raise _config_error("LlmRequest.tools must be a list of ToolDefinition")

        raw_tc = data.get("tool_choice")
        tool_choice = None if raw_tc is None else tool_choice_from_dict(raw_tc)

        raw_rf = data.get("response_format")
        response_format: ResponseFormat = (
            ResponseFormatAuto() if raw_rf is None else response_format_from_dict(raw_rf)
        )

        raw_sampling = data.get("sampling")
        sampling = Sampling() if raw_sampling is None else Sampling.from_dict(raw_sampling)

        reasoning = _reasoning(data.get("reasoning"))

        prompt_caching = False
        if data.get("prompt_caching") is not None:
            prompt_caching = _require_bool(data, "prompt_caching", "LlmRequest")

        return cls(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            sampling=sampling,
            reasoning=reasoning,
            prompt_caching=prompt_caching,
            provider_tools=tuple(
                provider_tool_from_dict(t)
                for t in _optional_list(data, "provider_tools", "LlmRequest") or ()
            ),
            computer_use=(
                None
                if data.get("computer_use") is None
                else ComputerUse.from_dict(data["computer_use"])
            ),
            provider_options=_provider_options(data, "LlmRequest"),
        )


def _reasoning(raw: Any) -> ReasoningEffort | None:
    """``LlmRequest.reasoning``: null, or the name of a reasoning effort."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise _config_error("LlmRequest.reasoning must be a string or null")
    try:
        return ReasoningEffort(raw)
    except ValueError as exc:
        raise _config_error(f"invalid LlmRequest.reasoning '{raw}'") from exc


# --- TokenUsage, UpstreamRoute, LlmResponse ---


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """What the provider counted for one call; a count it does not report is None, never 0
    (`spec/v0.3.md` §2.4)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    #: The part of ``input_tokens`` read from the provider's cache.
    cached_tokens: int | None = None
    #: The part of ``input_tokens`` written to the provider's cache, which ``cached_tokens`` does
    #: not include.
    cache_write_tokens: int | None = None
    #: Searches the provider reports.
    web_search_requests: int | None = None
    #: What else the provider's usage says, as received, by the provider's own names. Empty when
    #: there is nothing, and always in the events of an observer or a limiter.
    vendor: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The JSON form; an empty ``vendor`` is left out."""
        return _present(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_tokens=self.cached_tokens,
            cache_write_tokens=self.cache_write_tokens,
            web_search_requests=self.web_search_requests,
            vendor=self.vendor or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> TokenUsage:
        data = _require_mapping(value, "TokenUsage")
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), "TokenUsage")
        usage = cls(
            input_tokens=_optional_nonneg_int(data, "input_tokens", "TokenUsage"),
            output_tokens=_optional_nonneg_int(data, "output_tokens", "TokenUsage"),
            cached_tokens=_optional_nonneg_int(data, "cached_tokens", "TokenUsage"),
            cache_write_tokens=_optional_nonneg_int(data, "cache_write_tokens", "TokenUsage"),
            web_search_requests=_optional_nonneg_int(data, "web_search_requests", "TokenUsage"),
        )
        if usage == cls():
            raise _config_error("TokenUsage must have a count")
        vendor = data.get("vendor")
        if vendor is None:
            return usage
        return replace(usage, vendor=dict(_require_mapping(vendor, "TokenUsage.vendor")))


@dataclass(frozen=True, slots=True)
class UpstreamRoute:
    settled_cost_usd: str | None = None
    provider_receipt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.settled_cost_usd is not None:
            out["settled_cost_usd"] = self.settled_cost_usd
        if self.provider_receipt is not None:
            out["provider_receipt"] = self.provider_receipt
        return out

    @classmethod
    def from_dict(cls, value: Any) -> UpstreamRoute:
        data = _require_mapping(value, "UpstreamRoute")
        _check_unknown_keys(
            data, frozenset({"settled_cost_usd", "provider_receipt"}), "UpstreamRoute"
        )
        return cls(
            settled_cost_usd=_optional_str(data, "settled_cost_usd", "UpstreamRoute"),
            provider_receipt=_optional_str(data, "provider_receipt", "UpstreamRoute"),
        )


def _route_to_dict(route: UpstreamRoute | None) -> dict[str, Any] | None:
    return None if route is None else route.to_dict()


def _optional_route(data: Mapping[str, Any]) -> UpstreamRoute | None:
    raw = data.get("upstream_route")
    return None if raw is None else UpstreamRoute.from_dict(raw)


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    """Texts to turn into vectors with `Embedder.embed` (`spec/v0.3.md` §7.2)."""

    model: str
    #: The texts, one vector each. Nothing is split: the provider limits how many one call takes.
    inputs: Sequence[str]
    #: Length of the vectors, for a model that can shorten them.
    dimensions: int | None = None
    #: What the texts are for, in the provider's own words (Gemini `RETRIEVAL_QUERY`, Cohere through
    #: OpenRouter `search_query`). Refused by providers without a field for it.
    input_type: str | None = None
    #: Settings of the provider that the request has no field for, by its own names
    #: (`spec/v0.3.md` §7).
    provider_options: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            model=self.model,
            inputs=list(self.inputs),
            dimensions=self.dimensions,
            input_type=self.input_type,
            provider_options=self.provider_options or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> EmbeddingRequest:
        data = _require_mapping(value, "EmbeddingRequest")
        _check_unknown_keys(
            data, frozenset(field.name for field in fields(cls)), "EmbeddingRequest"
        )
        inputs = _optional_list(data, "inputs", "EmbeddingRequest")
        if inputs is None or not all(isinstance(text, str) for text in inputs):
            raise _config_error("EmbeddingRequest.inputs must be a list of strings")
        return cls(
            model=_require_str(data, "model", "EmbeddingRequest"),
            inputs=tuple(inputs),
            dimensions=_optional_count(data, "dimensions", "EmbeddingRequest"),
            input_type=_optional_str(data, "input_type", "EmbeddingRequest"),
            provider_options=_provider_options(data, "EmbeddingRequest"),
        )


@dataclass(frozen=True, slots=True)
class EmbeddingUsage:
    input_tokens: int

    def to_dict(self) -> dict[str, int]:
        return {"input_tokens": self.input_tokens}

    @classmethod
    def from_dict(cls, value: Any) -> EmbeddingUsage:
        data = _require_mapping(value, "EmbeddingUsage")
        _check_unknown_keys(data, frozenset({"input_tokens"}), "EmbeddingUsage")
        return cls(input_tokens=_require_nonneg_int(data, "input_tokens", "EmbeddingUsage"))


def _to_float32(value: float) -> float:
    """``value`` as binary32; infinite when it is too large."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.inf


def _shortest_float32(value: float) -> float:
    """``value`` as the number that JSON writes with the fewest digits: 0.1, not
    0.10000000149011612. No binary32 value needs more than nine. Below a power of two the values
    lie closer together than above it, so the nearest decimal can miss where the next one up does
    not."""
    single = _to_float32(value)
    for digits in range(1, 9):
        nearest = f"{single:.{digits - 1}e}"
        if _to_float32(float(nearest)) == single:
            return float(nearest)
        mantissa, exponent = nearest.split("e")
        up = int(mantissa.replace(".", "")) + (1 if single > 0 else -1)
        following = float(f"{up}e{int(exponent) - digits + 1}")
        if _to_float32(following) == single:
            return following
    return float(f"{single:.8e}")


def _vector_from_list(value: Any) -> list[float]:
    context = "EmbeddingResponse.embeddings"
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise _config_error(f"{context} must hold lists of numbers")
    numbers: list[float] = []
    for item in value:
        is_number = isinstance(item, (int, float)) and not isinstance(item, bool)
        number = _to_float32(item) if is_number else math.inf
        if not math.isfinite(number):
            raise _config_error(f"{context} must hold finite binary32 numbers")
        numbers.append(number)
    return numbers


@dataclass(frozen=True, slots=True)
class EmbeddingResponse:
    #: One vector per text: ``embeddings[i]`` belongs to ``inputs[i]``.
    #: The numbers are 32-bit floats.
    embeddings: list[list[float]]
    #: The model the provider names in its answer; None when it names none.
    model: str | None = None
    #: One count for the whole call; None when the provider reports none.
    usage: EmbeddingUsage | None = None
    upstream_route: UpstreamRoute | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            embeddings=[[_shortest_float32(number) for number in vec] for vec in self.embeddings],
            model=self.model,
            usage=None if self.usage is None else self.usage.to_dict(),
            upstream_route=_route_to_dict(self.upstream_route),
        )

    @classmethod
    def from_dict(cls, value: Any) -> EmbeddingResponse:
        context = "EmbeddingResponse"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = data.get("usage")
        return cls(
            embeddings=[_vector_from_list(v) for v in _require_list(data, "embeddings", context)],
            model=_optional_str(data, "model", context),
            usage=None if usage is None else EmbeddingUsage.from_dict(usage),
            upstream_route=_optional_route(data),
        )


@dataclass(frozen=True, slots=True)
class TranscriptionRequest:
    """A recording to turn into text with `Transcriber.transcribe` (`spec/v0.3.md` §7.3)."""

    model: str
    #: The recording: base64 data of an `audio/*` type, or a URL where the provider fetches one.
    audio: MediaSource
    #: The languages that may be spoken, as the provider names them (`en`). Most take one.
    languages: Sequence[str] = ()
    #: Names and terms to expect.
    vocabulary: Sequence[str] = ()
    #: What the recording is about, in plain text.
    prompt: str | None = None
    #: Asks for the start and end of every word.
    word_timestamps: bool = False
    #: Asks who says what.
    speakers: bool = False
    #: Settings of the provider that the request has no field for, by its own names
    #: (`spec/v0.3.md` §7).
    provider_options: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            model=self.model,
            audio=_media_source_to_dict(self.audio),
            languages=list(self.languages) or None,
            vocabulary=list(self.vocabulary) or None,
            prompt=self.prompt,
            word_timestamps=self.word_timestamps or None,
            speakers=self.speakers or None,
            provider_options=self.provider_options or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> TranscriptionRequest:
        context = "TranscriptionRequest"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)

        return cls(
            model=_require_str(data, "model", context),
            audio=_media_source_from_dict(data.get("audio")),
            languages=_optional_strings(data, "languages", context) or (),
            vocabulary=_optional_strings(data, "vocabulary", context) or (),
            prompt=_optional_str(data, "prompt", context),
            word_timestamps=_optional_bool(data, "word_timestamps", context) or False,
            speakers=_optional_bool(data, "speakers", context) or False,
            provider_options=_provider_options(data, context),
        )


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """A part of a transcript, as the provider divides it. Times are seconds from the start."""

    text: str
    start: float | None = None
    end: float | None = None
    #: The provider's label for who speaks.
    speaker: str | None = None
    language: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            text=self.text,
            start=self.start,
            end=self.end,
            speaker=self.speaker,
            language=self.language,
        )

    @classmethod
    def from_dict(cls, value: Any) -> TranscriptSegment:
        context = "TranscriptSegment"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        return cls(
            text=_require_str(data, "text", context),
            start=_optional_number(data, "start", context),
            end=_optional_number(data, "end", context),
            speaker=_optional_str(data, "speaker", context),
            language=_optional_str(data, "language", context),
        )


@dataclass(frozen=True, slots=True)
class TranscriptWord:
    """One word and when it is said, in seconds from the start of the recording."""

    text: str
    start: float
    end: float
    speaker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(text=self.text, start=self.start, end=self.end, speaker=self.speaker)

    @classmethod
    def from_dict(cls, value: Any) -> TranscriptWord:
        context = "TranscriptWord"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        return cls(
            text=_require_str(data, "text", context),
            start=_require_number(data, "start", context),
            end=_require_number(data, "end", context),
            speaker=_optional_str(data, "speaker", context),
        )


@dataclass(frozen=True, slots=True)
class TranscriptionUsage:
    """What the provider counted for one `transcribe` call, in seconds or in tokens."""

    audio_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            audio_seconds=self.audio_seconds,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )

    @classmethod
    def from_dict(cls, value: Any) -> TranscriptionUsage:
        context = "TranscriptionUsage"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = cls(
            audio_seconds=_optional_number(data, "audio_seconds", context),
            input_tokens=_optional_nonneg_int(data, "input_tokens", context),
            output_tokens=_optional_nonneg_int(data, "output_tokens", context),
        )
        if usage == cls():
            raise _config_error(f"{context} must have a count")
        return usage


@dataclass(frozen=True, slots=True)
class TranscriptionResponse:
    #: The whole transcript; empty when nothing is said.
    text: str
    #: The languages the provider found, as it names them.
    languages: list[str]
    #: The parts the provider divides the transcript into; empty when it gives none.
    segments: list[TranscriptSegment]
    #: The words with their times; empty when none were asked for or given.
    words: list[TranscriptWord]
    #: The model the provider names in its answer; None when it names none.
    model: str | None = None
    #: None when the provider reports no count.
    usage: TranscriptionUsage | None = None
    upstream_route: UpstreamRoute | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            text=self.text,
            languages=list(self.languages),
            segments=[segment.to_dict() for segment in self.segments],
            words=[word.to_dict() for word in self.words],
            model=self.model,
            usage=None if self.usage is None else self.usage.to_dict(),
            upstream_route=_route_to_dict(self.upstream_route),
        )

    @classmethod
    def from_dict(cls, value: Any) -> TranscriptionResponse:
        context = "TranscriptionResponse"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        segments = _optional_list(data, "segments", context) or ()
        words = _optional_list(data, "words", context) or ()
        usage = data.get("usage")
        return cls(
            text=_require_str(data, "text", context),
            languages=list(_optional_strings(data, "languages", context) or ()),
            segments=[TranscriptSegment.from_dict(segment) for segment in segments],
            words=[TranscriptWord.from_dict(word) for word in words],
            model=_optional_str(data, "model", context),
            usage=None if usage is None else TranscriptionUsage.from_dict(usage),
            upstream_route=_optional_route(data),
        )


@dataclass(frozen=True, slots=True)
class ImageSize:
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        return {"width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, value: Any) -> ImageSize:
        data = _require_mapping(value, "ImageSize")
        _check_unknown_keys(data, frozenset({"width", "height"}), "ImageSize")
        return cls(
            width=_require_nonneg_int(data, "width", "ImageSize", MAX_COUNT),
            height=_require_nonneg_int(data, "height", "ImageSize", MAX_COUNT),
        )


class ImageBackground(StrEnum):
    OPAQUE = "opaque"
    TRANSPARENT = "transparent"


class ImageFormat(StrEnum):
    PNG = "png"
    JPEG = "jpeg"
    WEBP = "webp"


@dataclass(frozen=True, slots=True)
class ImageRequest:
    """An image to make or to change with `ImageGenerator.generate_image` (`spec/v0.3.md` §7.4)."""

    model: str
    #: What the image shows, or what to change.
    prompt: str
    #: Images to edit or to work from.
    images: Sequence[MediaSource] = ()
    #: The size in pixels. Gemini takes `aspect_ratio` and `resolution` instead.
    size: ImageSize | None = None
    #: The shape, such as `16:9`.
    aspect_ratio: str | None = None
    #: The size class that goes with a shape, such as `2K`.
    resolution: str | None = None
    #: In the provider's own words, such as `low` or `high`.
    quality: str | None = None
    background: ImageBackground | None = None
    output_format: ImageFormat | None = None
    #: How many images to make; the provider decides when it is left out.
    count: int | None = None
    #: Asks for the same image again, where the server honours it. From 0 to 2**53 - 1.
    seed: int | None = None
    #: Settings of the provider that the request has no field for, by its own names
    #: (`spec/v0.3.md` §7).
    provider_options: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            model=self.model,
            prompt=self.prompt,
            images=[_media_source_to_dict(image) for image in self.images] or None,
            size=None if self.size is None else self.size.to_dict(),
            aspect_ratio=self.aspect_ratio,
            resolution=self.resolution,
            quality=self.quality,
            background=None if self.background is None else self.background.value,
            output_format=None if self.output_format is None else self.output_format.value,
            count=self.count,
            seed=self.seed,
            provider_options=self.provider_options or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> ImageRequest:
        context = "ImageRequest"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        size = data.get("size")
        background = _optional_str(data, "background", context)
        output_format = _optional_str(data, "output_format", context)
        try:
            return cls(
                model=_require_str(data, "model", context),
                prompt=_require_str(data, "prompt", context),
                images=tuple(
                    _media_source_from_dict(image)
                    for image in _optional_list(data, "images", context) or ()
                ),
                size=None if size is None else ImageSize.from_dict(size),
                aspect_ratio=_optional_str(data, "aspect_ratio", context),
                resolution=_optional_str(data, "resolution", context),
                quality=_optional_str(data, "quality", context),
                background=None if background is None else ImageBackground(background),
                output_format=None if output_format is None else ImageFormat(output_format),
                count=_optional_count(data, "count", context),
                seed=_optional_nonneg_int(data, "seed", context),
                provider_options=_provider_options(data, context),
            )
        except ValueError as exc:
            raise _config_error(f"invalid {context}: {exc}") from exc


class SpeechFormat(StrEnum):
    WAV = "wav"
    #: 16-bit samples without a header.
    PCM = "pcm"
    MP3 = "mp3"
    #: Opus in an Ogg container.
    OPUS = "opus"
    AAC = "aac"
    FLAC = "flac"


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    """A text to read aloud with `SpeechGenerator.generate_speech` (`spec/v0.3.md` §7.5)."""

    model: str
    #: The text to read.
    input: str
    #: Required: the providers' defaults differ.
    format: SpeechFormat
    #: The provider's name for a voice.
    voice: str | None = None
    #: How to speak: tone, pace, accent.
    instructions: str | None = None
    #: How fast, 1.0 being the model's own pace.
    speed: float | None = None
    #: Settings of the provider that the request has no field for, by its own names
    #: (`spec/v0.3.md` §7).
    provider_options: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _present(
            model=self.model,
            input=self.input,
            format=self.format.value,
            voice=self.voice,
            instructions=self.instructions,
            speed=self.speed,
            provider_options=self.provider_options or None,
        )

    @classmethod
    def from_dict(cls, value: Any) -> SpeechRequest:
        context = "SpeechRequest"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        try:
            return cls(
                model=_require_str(data, "model", context),
                input=_require_str(data, "input", context),
                format=SpeechFormat(_require_str(data, "format", context)),
                voice=_optional_str(data, "voice", context),
                instructions=_optional_str(data, "instructions", context),
                speed=_optional_number(data, "speed", context),
                provider_options=_provider_options(data, context),
            )
        except ValueError as exc:
            raise _config_error(f"invalid {context}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class SpeechUsage:
    """What the provider counted for one `generate_speech` call."""

    input_tokens: int | None = None
    output_tokens: int | None = None

    def to_dict(self) -> dict[str, int]:
        return _present(input_tokens=self.input_tokens, output_tokens=self.output_tokens)

    @classmethod
    def from_dict(cls, value: Any) -> SpeechUsage:
        context = "SpeechUsage"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = cls(
            input_tokens=_optional_nonneg_int(data, "input_tokens", context),
            output_tokens=_optional_nonneg_int(data, "output_tokens", context),
        )
        if usage == cls():
            raise _config_error(f"{context} must have a count")
        return usage


@dataclass(frozen=True, slots=True)
class SpeechResponse:
    #: Never empty.
    audio: bytes = field(repr=False)
    #: As the provider states it, with its parameters, such as ``audio/pcm;rate=24000``.
    media_type: str = ""
    #: The model the provider names in its answer; None when it names none.
    model: str | None = None
    #: None when the provider reports no count.
    usage: SpeechUsage | None = None

    def to_dict(self) -> dict[str, Any]:
        """The JSON form, the audio as base64."""
        return _present(
            audio=_base64(self.audio),
            media_type=self.media_type,
            model=self.model,
            usage=None if self.usage is None else self.usage.to_dict(),
        )

    @classmethod
    def from_dict(cls, value: Any) -> SpeechResponse:
        context = "SpeechResponse"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = data.get("usage")
        return cls(
            audio=_require_bytes(data, "audio", context),
            media_type=_require_str(data, "media_type", context),
            model=_optional_str(data, "model", context),
            usage=None if usage is None else SpeechUsage.from_dict(usage),
        )


@dataclass(frozen=True, slots=True)
class SpeechAudioChunk:
    """A piece of the audio of `SpeechGenerator.generate_speech_stream`, never empty; the pieces
    joined in order are the audio (`spec/v0.3.md` §7.5)."""

    data: bytes = field(repr=False)
    #: As in `SpeechResponse`, as the provider states it for this piece.
    media_type: str
    kind: Literal["audio"] = "audio"


@dataclass(frozen=True, slots=True)
class SpeechEndChunk:
    """The last chunk of a speech stream that ended well, after at least one `SpeechAudioChunk`."""

    #: The model the provider names in its answer; None when it names none.
    model: str | None = None
    #: None when the provider reports no count.
    usage: SpeechUsage | None = None
    kind: Literal["end"] = "end"


SpeechChunk: TypeAlias = SpeechAudioChunk | SpeechEndChunk


def speech_chunk_to_dict(chunk: SpeechChunk) -> dict[str, Any]:
    """The JSON form of a speech chunk, the audio as base64."""
    match chunk:
        case SpeechAudioChunk(data=data, media_type=media_type):
            return {"kind": chunk.kind, "data": _base64(data), "media_type": media_type}
        case SpeechEndChunk(model=model, usage=usage):
            return _present(
                kind=chunk.kind, model=model, usage=None if usage is None else usage.to_dict()
            )
        case _:
            assert_never(chunk)


def speech_chunk_from_dict(value: Any) -> SpeechChunk:
    context = "SpeechChunk"
    data = _require_mapping(value, context)
    kind = _require_str(data, "kind", context)
    match kind:
        case "audio":
            _check_unknown_keys(data, frozenset({"kind", "data", "media_type"}), context)
            return SpeechAudioChunk(
                data=_require_bytes(data, "data", context),
                media_type=_require_str(data, "media_type", context),
            )
        case "end":
            _check_unknown_keys(data, frozenset({"kind", "model", "usage"}), context)
            usage = data.get("usage")
            return SpeechEndChunk(
                model=_optional_str(data, "model", context),
                usage=None if usage is None else SpeechUsage.from_dict(usage),
            )
        case _:
            raise _config_error(f"unknown {context} kind '{kind}'")


@dataclass(frozen=True, slots=True)
class GeneratedImage:
    media_type: str
    data: bytes = field(repr=False)

    def to_dict(self) -> dict[str, str]:
        """The JSON form, the bytes as base64."""
        return {"media_type": self.media_type, "data": _base64(self.data)}

    @classmethod
    def from_dict(cls, value: Any) -> GeneratedImage:
        context = "GeneratedImage"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset({"media_type", "data"}), context)
        return cls(
            media_type=_require_str(data, "media_type", context),
            data=_require_bytes(data, "data", context),
        )


@dataclass(frozen=True, slots=True)
class ImageUsage:
    """What the provider counted for one `generate_image` call."""

    input_tokens: int | None = None
    output_tokens: int | None = None

    def to_dict(self) -> dict[str, int]:
        return _present(input_tokens=self.input_tokens, output_tokens=self.output_tokens)

    @classmethod
    def from_dict(cls, value: Any) -> ImageUsage:
        context = "ImageUsage"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = cls(
            input_tokens=_optional_nonneg_int(data, "input_tokens", context),
            output_tokens=_optional_nonneg_int(data, "output_tokens", context),
        )
        if usage == cls():
            raise _config_error(f"{context} must have a count")
        return usage


@dataclass(frozen=True, slots=True)
class ImageResponse:
    #: At least one.
    images: list[GeneratedImage]
    #: The model the provider names in its answer; None when it names none.
    model: str | None = None
    #: None when the provider reports no count.
    usage: ImageUsage | None = None
    upstream_route: UpstreamRoute | None = None

    def to_dict(self) -> dict[str, Any]:
        """The JSON form, the bytes of an image as base64."""
        return _present(
            images=[image.to_dict() for image in self.images],
            model=self.model,
            usage=None if self.usage is None else self.usage.to_dict(),
            upstream_route=_route_to_dict(self.upstream_route),
        )

    @classmethod
    def from_dict(cls, value: Any) -> ImageResponse:
        context = "ImageResponse"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        usage = data.get("usage")
        return cls(
            images=[
                GeneratedImage.from_dict(image) for image in _require_list(data, "images", context)
            ],
            model=_optional_str(data, "model", context),
            usage=None if usage is None else ImageUsage.from_dict(usage),
            upstream_route=_optional_route(data),
        )


def _block_container_id(block: ContentBlock) -> str | None:
    if not isinstance(block, ProviderToolBlock):
        return None
    match block.provider:
        case ProviderKind.ANTHROPIC:
            container = block.data.get("container")
            found = container.get("id") if isinstance(container, dict) else None
        case ProviderKind.OPENAI:
            found = block.data.get("container_id")
        case (
            ProviderKind.GEMINI
            | ProviderKind.OPENROUTER
            | ProviderKind.OPENAI_COMPATIBLE
            | ProviderKind.SYSTEM_ONE
        ):
            return None
        case _:
            assert_never(block.provider)
    return found if isinstance(found, str) else None


@dataclass(frozen=True, slots=True)
class LlmResponse:
    content: tuple[ContentBlock, ...]
    finish_reason: FinishReason
    #: None when the provider reports no count.
    usage: TokenUsage | None
    model_id: str
    #: The service tier the provider says served the call, in its own word; None when it names none.
    service_tier: str | None = None
    upstream_route: UpstreamRoute | None = None

    @property
    def text(self) -> str:
        """Concatenate all TextBlock.text values in wire order (empty string if none)."""
        parts: list[str] = []
        for block in self.content:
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
                    # Only a text block holds text of the answer.
                    pass
                case _:
                    assert_never(block)
        return "".join(parts)

    @property
    def thinking(self) -> str:
        """Concatenate all ThinkingBlock.text values in wire order (excludes RedactedThinking)."""
        parts: list[str] = []
        for block in self.content:
            match block:
                case ThinkingBlock(text=text):
                    parts.append(text)
                case (
                    TextBlock()
                    | ImageBlock()
                    | DocumentBlock()
                    | ToolUseBlock()
                    | ToolResultBlock()
                    | RedactedThinkingBlock()
                    | ProviderToolBlock()
                ):
                    # Only a thinking block holds readable thinking; redacted thinking is opaque.
                    pass
                case _:
                    assert_never(block)
        return "".join(parts)

    @property
    def tool_uses(self) -> tuple[ToolUseBlock, ...]:
        """Return all ToolUseBlock instances in wire order."""
        found: list[ToolUseBlock] = []
        for block in self.content:
            match block:
                case ToolUseBlock():
                    found.append(block)
                case (
                    TextBlock()
                    | ImageBlock()
                    | DocumentBlock()
                    | ToolResultBlock()
                    | ThinkingBlock()
                    | RedactedThinkingBlock()
                    | ProviderToolBlock()
                ):
                    # Only a tool_use block is a call of a caller's tool.
                    pass
                case _:
                    assert_never(block)
        return tuple(found)

    @property
    def container_id(self) -> str | None:
        """The container the provider ran code in, from the last block that names one.

        Give it to ``CodeExecution.container`` to go on with the same files.
        """
        ids = (_block_container_id(block) for block in reversed(self.content))
        return next((found for found in ids if found is not None), None)

    def to_assistant_message(self) -> Message:
        """Wrap response content verbatim as an assistant Message for multi-turn replay."""
        return Message(role=Role.ASSISTANT, content=self.content)

    def _final_text(self) -> str:
        """The text of the final answer: without what a model wrote between the calls of a
        provider's tools before it (spec/v0.3.md §4.3)."""
        parts: list[str] = []
        after_tool = False
        for block in self.content:
            match block:
                case TextBlock(phase="commentary"):
                    pass  # no part of the answer
                case TextBlock(text=text):
                    if after_tool:
                        parts.clear()
                        after_tool = False
                    parts.append(text)
                case ProviderToolBlock():
                    after_tool = True
                case (
                    ImageBlock()
                    | DocumentBlock()
                    | ToolUseBlock()
                    | ToolResultBlock()
                    | ThinkingBlock()
                    | RedactedThinkingBlock()
                ):
                    pass  # hold no text of the answer
                case _:
                    assert_never(block)
        return "".join(parts)

    def parse_json(self) -> Any:
        """Parse the text of the final answer strictly as JSON (no markdown-fence stripping).

        An answer that ended as ``malformed_output`` is refused, whatever its text is."""
        if isinstance(self.finish_reason, FinishReasonMalformedOutput):
            raise _parse_error("the provider says that the output is malformed")
        raw = self._final_text()
        try:
            return _loads_strict_json(raw)
        except (ValueError, RecursionError) as exc:
            raise _parse_error(f"response text is not valid JSON: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "content": [content_block_to_dict(b) for b in self.content],
            "finish_reason": finish_reason_to_dict(self.finish_reason),
            "model_id": self.model_id,
        }
        if self.usage is not None:
            out["usage"] = self.usage.to_dict()
        if self.service_tier is not None:
            out["service_tier"] = self.service_tier
        if self.upstream_route is not None:
            out["upstream_route"] = self.upstream_route.to_dict()
        return out

    @classmethod
    def from_dict(cls, value: Any) -> LlmResponse:
        data = _require_mapping(value, "LlmResponse")
        _check_unknown_keys(
            data,
            frozenset(field.name for field in fields(cls)),
            "LlmResponse",
        )
        raw_content = data.get("content")
        if not isinstance(raw_content, Sequence) or isinstance(raw_content, (str, bytes)):
            raise _config_error("LlmResponse.content must be a list")
        content = tuple(content_block_from_dict(b) for b in raw_content)
        finish_reason = finish_reason_from_dict(data.get("finish_reason"))
        raw_usage = data.get("usage")
        usage = None if raw_usage is None else TokenUsage.from_dict(raw_usage)
        model_id = _require_str(data, "model_id", "LlmResponse")
        raw_route = data.get("upstream_route")
        upstream_route = None if raw_route is None else UpstreamRoute.from_dict(raw_route)
        return cls(
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            model_id=model_id,
            service_tier=_optional_str(data, "service_tier", "LlmResponse"),
            upstream_route=upstream_route,
        )


# --- ModelSpec, ModelInfo ---


@dataclass(frozen=True, slots=True)
class ModelSpec:
    provider: str
    id: str
    context_window: int
    max_output: int
    capabilities: frozenset[ChatCapability]
    aliases: tuple[str, ...] = ()
    display_name: str | None = None
    supported_reasoning: tuple[ReasoningEffort, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """The JSON form; ``capabilities`` is a list in the order of `ChatCapability`."""
        return _present(
            provider=self.provider,
            id=self.id,
            aliases=list(self.aliases),
            display_name=self.display_name,
            context_window=self.context_window,
            max_output=self.max_output,
            capabilities=[cap.value for cap in ChatCapability if cap in self.capabilities],
            supported_reasoning=[effort.value for effort in self.supported_reasoning],
        )

    @classmethod
    def from_dict(cls, value: Any) -> ModelSpec:
        context = "ModelSpec"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        capabilities = _require_list(data, "capabilities", context)
        reasoning = _optional_list(data, "supported_reasoning", context) or ()
        return cls(
            provider=_require_str(data, "provider", context),
            id=_require_str(data, "id", context),
            aliases=_optional_strings(data, "aliases", context) or (),
            display_name=_optional_str(data, "display_name", context),
            context_window=_require_nonneg_int(data, "context_window", context),
            max_output=_require_nonneg_int(data, "max_output", context),
            capabilities=frozenset(
                _enum_names(capabilities, ChatCapability, f"{context}.capabilities")
            ),
            supported_reasoning=_enum_names(
                reasoning, ReasoningEffort, f"{context}.supported_reasoning"
            ),
        )


def _enum_names(raw: Sequence[Any], enum: type[_E], what: str) -> tuple[_E, ...]:
    """The members of the closed set ``enum`` that the list ``what`` names."""
    members: list[_E] = []
    for name in raw:
        if not isinstance(name, str):
            raise _config_error(f"{what} entries must be strings")
        try:
            members.append(enum(name))
        except ValueError as exc:
            raise _config_error(f"unknown {enum.__name__} '{name}'") from exc
    return tuple(members)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One model as its provider publishes it in the model list (spec/v0.3.md §2.5).

    ``None`` means the provider does not publish the fact, never that the model lacks it.
    ``input_modalities`` and ``output_modalities`` name the kinds of data the model takes and gives:
    ``text``, ``image``, ``audio``, ``video``, ``document``, or the provider's own name for anything
    else. ``reasoning_efforts`` holds the published levels that ``LlmRequest.reasoning`` can set.
    """

    id: str
    display_name: str | None = None
    context_window: int | None = None
    max_output: int | None = None
    input_modalities: tuple[str, ...] | None = None
    output_modalities: tuple[str, ...] | None = None
    reasoning_efforts: tuple[ReasoningEffort, ...] | None = None
    tool_use: bool | None = None
    structured_outputs: bool | None = None
    web_search: bool | None = None
    code_execution: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        def items(values: tuple[str, ...] | None) -> list[str] | None:
            return None if values is None else [str(value) for value in values]

        return _present(
            id=self.id,
            display_name=self.display_name,
            context_window=self.context_window,
            max_output=self.max_output,
            input_modalities=items(self.input_modalities),
            output_modalities=items(self.output_modalities),
            reasoning_efforts=items(self.reasoning_efforts),
            tool_use=self.tool_use,
            structured_outputs=self.structured_outputs,
            web_search=self.web_search,
            code_execution=self.code_execution,
        )

    @classmethod
    def from_dict(cls, value: Any) -> ModelInfo:
        context = "ModelInfo"
        data = _require_mapping(value, context)
        _check_unknown_keys(data, frozenset(field.name for field in fields(cls)), context)
        efforts = _optional_list(data, "reasoning_efforts", context)
        return cls(
            id=_require_str(data, "id", context),
            display_name=_optional_str(data, "display_name", context),
            context_window=_optional_nonneg_int(data, "context_window", context),
            max_output=_optional_nonneg_int(data, "max_output", context),
            input_modalities=_optional_strings(data, "input_modalities", context),
            output_modalities=_optional_strings(data, "output_modalities", context),
            reasoning_efforts=None
            if efforts is None
            else _enum_names(efforts, ReasoningEffort, f"{context}.reasoning_efforts"),
            tool_use=_optional_bool(data, "tool_use", context),
            structured_outputs=_optional_bool(data, "structured_outputs", context),
            web_search=_optional_bool(data, "web_search", context),
            code_execution=_optional_bool(data, "code_execution", context),
        )


# --- StreamingChunk (closed 17-variant union) ---


@dataclass(frozen=True, slots=True)
class TextDeltaChunk:
    text: str
    #: The ``phase`` of the text block.
    phase: str | None = None
    kind: Literal["text_delta"] = "text_delta"


@dataclass(frozen=True, slots=True)
class TextSignatureChunk:
    """The opaque signature of the current text block, which closes it (Gemini)."""

    signature: str
    kind: Literal["text_signature"] = "text_signature"


@dataclass(frozen=True, slots=True)
class TextStopChunk:
    """Closes the current text block; sent only when another one follows directly."""

    kind: Literal["text_stop"] = "text_stop"


@dataclass(frozen=True, slots=True)
class CitationChunk:
    """A source of the current text block, or of the last one when none is open."""

    citation: Citation
    kind: Literal["citation"] = "citation"


@dataclass(frozen=True, slots=True)
class ThinkingDeltaChunk:
    text: str
    kind: Literal["thinking_delta"] = "thinking_delta"


@dataclass(frozen=True, slots=True)
class ThinkingSignatureChunk:
    provider: ProviderKind
    signature: str
    kind: Literal["thinking_signature"] = "thinking_signature"


@dataclass(frozen=True, slots=True)
class ThinkingEncryptedChunk:
    provider: ProviderKind
    encrypted: str
    kind: Literal["thinking_encrypted"] = "thinking_encrypted"


@dataclass(frozen=True, slots=True)
class ThinkingStopChunk:
    """Closes the current reasoning block; sent only when another one follows directly."""

    kind: Literal["thinking_stop"] = "thinking_stop"


@dataclass(frozen=True, slots=True)
class RedactedThinkingChunk:
    data: str
    kind: Literal["redacted_thinking"] = "redacted_thinking"


@dataclass(frozen=True, slots=True)
class ProviderToolChunk:
    """A whole ``ProviderToolBlock``."""

    provider: ProviderKind
    data: dict[str, Any]
    kind: Literal["provider_tool"] = "provider_tool"


@dataclass(frozen=True, slots=True)
class ToolUseStartChunk:
    id: str
    name: str
    toolset: str | None = None
    namespace: str | None = None
    kind: Literal["tool_use_start"] = "tool_use_start"


@dataclass(frozen=True, slots=True)
class ToolUseDeltaChunk:
    partial_args: str
    kind: Literal["tool_use_delta"] = "tool_use_delta"


@dataclass(frozen=True, slots=True)
class ToolUseSignatureChunk:
    signature: str
    kind: Literal["tool_use_signature"] = "tool_use_signature"


@dataclass(frozen=True, slots=True)
class ToolUseStopChunk:
    kind: Literal["tool_use_stop"] = "tool_use_stop"


@dataclass(frozen=True, slots=True)
class MessageDeltaChunk:
    finish_reason: FinishReason | None = None
    usage: TokenUsage | None = None
    service_tier: str | None = None
    kind: Literal["message_delta"] = "message_delta"


@dataclass(frozen=True, slots=True)
class ModelIdChunk:
    model: str
    kind: Literal["model_id"] = "model_id"


@dataclass(frozen=True, slots=True)
class UpstreamRouteChunk:
    route: UpstreamRoute
    kind: Literal["upstream_route"] = "upstream_route"


StreamingChunk: TypeAlias = (
    TextDeltaChunk
    | TextSignatureChunk
    | TextStopChunk
    | CitationChunk
    | ThinkingDeltaChunk
    | ThinkingSignatureChunk
    | ThinkingEncryptedChunk
    | ThinkingStopChunk
    | RedactedThinkingChunk
    | ProviderToolChunk
    | ToolUseStartChunk
    | ToolUseDeltaChunk
    | ToolUseSignatureChunk
    | ToolUseStopChunk
    | MessageDeltaChunk
    | ModelIdChunk
    | UpstreamRouteChunk
)


def streaming_chunk_to_dict(chunk: StreamingChunk) -> dict[str, Any]:
    """The JSON form of a chunk."""
    kind = chunk.kind
    match chunk:
        case TextDeltaChunk(text=text, phase=phase):
            return _present(kind=kind, text=text, phase=phase)
        case TextSignatureChunk(signature=signature) | ToolUseSignatureChunk(signature=signature):
            return {"kind": kind, "signature": signature}
        case TextStopChunk() | ThinkingStopChunk() | ToolUseStopChunk():
            return {"kind": kind}
        case CitationChunk(citation=citation):
            return {"kind": kind, "citation": citation.to_dict()}
        case ThinkingDeltaChunk(text=text):
            return {"kind": kind, "text": text}
        case ThinkingSignatureChunk(provider=provider, signature=signature):
            return {"kind": kind, "provider": provider.value, "signature": signature}
        case ThinkingEncryptedChunk(provider=provider, encrypted=encrypted):
            return {"kind": kind, "provider": provider.value, "encrypted": encrypted}
        case RedactedThinkingChunk(data=data):
            return {"kind": kind, "data": data}
        case ProviderToolChunk(provider=provider, data=data):
            return {"kind": kind, "provider": provider.value, "data": data}
        case ToolUseStartChunk(id=id_, name=name, toolset=toolset, namespace=namespace):
            return _present(kind=kind, id=id_, name=name, toolset=toolset, namespace=namespace)
        case ToolUseDeltaChunk(partial_args=partial_args):
            return {"kind": kind, "partial_args": partial_args}
        case MessageDeltaChunk(finish_reason=finish_reason, usage=usage, service_tier=tier):
            return _present(
                kind=kind,
                finish_reason=None
                if finish_reason is None
                else finish_reason_to_dict(finish_reason),
                usage=None if usage is None else usage.to_dict(),
                service_tier=tier,
            )
        case ModelIdChunk(model=model):
            return {"kind": kind, "model": model}
        case UpstreamRouteChunk(route=route):
            return {"kind": kind, "route": route.to_dict()}
        case _:
            assert_never(chunk)


def streaming_chunk_from_dict(value: Any) -> StreamingChunk:
    data = _require_mapping(value, "StreamingChunk")
    kind = _require_str(data, "kind", "StreamingChunk")
    match kind:
        case "text_delta":
            _check_unknown_keys(data, frozenset({"kind", "text", "phase"}), "StreamingChunk")
            return TextDeltaChunk(
                text=_require_str(data, "text", "StreamingChunk"),
                phase=_optional_str(data, "phase", "StreamingChunk"),
            )
        case "text_signature":
            _check_unknown_keys(data, frozenset({"kind", "signature"}), "StreamingChunk")
            return TextSignatureChunk(signature=_require_str(data, "signature", "StreamingChunk"))
        case "text_stop":
            _check_unknown_keys(data, frozenset({"kind"}), "StreamingChunk")
            return TextStopChunk()
        case "thinking_stop":
            _check_unknown_keys(data, frozenset({"kind"}), "StreamingChunk")
            return ThinkingStopChunk()
        case "citation":
            _check_unknown_keys(data, frozenset({"kind", "citation"}), "StreamingChunk")
            return CitationChunk(citation=Citation.from_dict(data.get("citation")))
        case "thinking_delta":
            _check_unknown_keys(data, frozenset({"kind", "text"}), "StreamingChunk")
            return ThinkingDeltaChunk(text=_require_str(data, "text", "StreamingChunk"))
        case "thinking_signature":
            _check_unknown_keys(
                data, frozenset({"kind", "provider", "signature"}), "StreamingChunk"
            )
            return ThinkingSignatureChunk(
                provider=_provider_kind(data, "StreamingChunk"),
                signature=_require_str(data, "signature", "StreamingChunk"),
            )
        case "thinking_encrypted":
            _check_unknown_keys(
                data, frozenset({"kind", "provider", "encrypted"}), "StreamingChunk"
            )
            return ThinkingEncryptedChunk(
                provider=_provider_kind(data, "StreamingChunk"),
                encrypted=_require_str(data, "encrypted", "StreamingChunk"),
            )
        case "redacted_thinking":
            _check_unknown_keys(data, frozenset({"kind", "data"}), "StreamingChunk")
            return RedactedThinkingChunk(data=_require_str(data, "data", "StreamingChunk"))
        case "provider_tool":
            provider, tool_data = _provider_tool_fields(data, "StreamingChunk")
            return ProviderToolChunk(provider=provider, data=tool_data)
        case "tool_use_start":
            _check_unknown_keys(
                data, frozenset({"kind", "id", "name", "toolset", "namespace"}), "StreamingChunk"
            )
            return ToolUseStartChunk(
                id=_require_str(data, "id", "StreamingChunk"),
                name=_require_str(data, "name", "StreamingChunk"),
                toolset=_optional_str(data, "toolset", "StreamingChunk"),
                namespace=_optional_str(data, "namespace", "StreamingChunk"),
            )
        case "tool_use_delta":
            _check_unknown_keys(data, frozenset({"kind", "partial_args"}), "StreamingChunk")
            return ToolUseDeltaChunk(
                partial_args=_require_str(data, "partial_args", "StreamingChunk")
            )
        case "tool_use_signature":
            _check_unknown_keys(data, frozenset({"kind", "signature"}), "StreamingChunk")
            return ToolUseSignatureChunk(
                signature=_require_str(data, "signature", "StreamingChunk")
            )
        case "tool_use_stop":
            _check_unknown_keys(data, frozenset({"kind"}), "StreamingChunk")
            return ToolUseStopChunk()
        case "message_delta":
            _check_unknown_keys(
                data,
                frozenset({"kind", "finish_reason", "usage", "service_tier"}),
                "StreamingChunk",
            )
            raw_fr = data.get("finish_reason")
            raw_u = data.get("usage")
            return MessageDeltaChunk(
                finish_reason=None if raw_fr is None else finish_reason_from_dict(raw_fr),
                usage=None if raw_u is None else TokenUsage.from_dict(raw_u),
                service_tier=_optional_str(data, "service_tier", "StreamingChunk"),
            )
        case "model_id":
            _check_unknown_keys(data, frozenset({"kind", "model"}), "StreamingChunk")
            return ModelIdChunk(model=_require_str(data, "model", "StreamingChunk"))
        case "upstream_route":
            _check_unknown_keys(data, frozenset({"kind", "route"}), "StreamingChunk")
            return UpstreamRouteChunk(route=UpstreamRoute.from_dict(data.get("route")))
        case _:
            raise _config_error(f"unknown StreamingChunk kind '{kind}'")

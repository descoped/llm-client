from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypeVar, assert_never
from urllib.parse import SplitResult, urlsplit

from descoped_llm_client.error import ProfileError
from descoped_llm_client.types import ProviderKind, ReasoningEffort, ReasoningField

_E = TypeVar("_E", bound=StrEnum)

# The Unicode White_Space property (PropList.txt, spec §2.5). str.isspace is a different set: it
# also takes U+001C..U+001F, which are not White_Space.
WHITE_SPACE = frozenset(
    "\t\n\v\f\r \u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008"
    "\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
_WHITE_SPACE_CHARS = "".join(sorted(WHITE_SPACE))


def _is_blank(text: str) -> bool:
    """Empty or whitespace-only, whitespace being the Unicode White_Space property (spec §2.5)."""
    return all(ch in WHITE_SPACE for ch in text)


_IDENT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$", re.ASCII)
_KNOWN_PROFILE_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "kind",
        "base_url",
        "api_version",
        "deployment",
        "reasoning_field",
        "serves",
        "default_model",
        "default_reasoning",
    }
)


def is_valid_identifier(value: str) -> bool:
    return bool(_IDENT_RE.fullmatch(value))


def _is_loopback_authority(authority: str) -> bool:
    """Exact loopback hosts only (spec §2.1), judged on the host as written.

    `localhost` (case-insensitive), `127.0.0.1` and `[::1]`; the parser's normal forms (`127.1`,
    `2130706433`, `0x7f.0.0.1`, `[0:0:0:0:0:0:0:1]`) are refused.
    """
    host = (
        authority[: authority.find("]") + 1]
        if authority.startswith("[")
        else authority.split(":")[0]
    )
    return host.lower() == "localhost" or host in ("127.0.0.1", "[::1]")


def validate_and_normalize_base_url(raw: str) -> tuple[str, bool]:
    if not raw or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw):
        # Messages never echo `raw`: it may carry `user:password@` userinfo.
        raise ProfileError.invalid_base_url("malformed URL")
    if any(ch in WHITE_SPACE for ch in raw):
        raise ProfileError.invalid_base_url("base_url must not contain whitespace")
    if "?" in raw or "#" in raw:
        raise ProfileError.invalid_base_url("base_url must not contain query or fragment")
    try:
        parsed = urlsplit(raw)
        # Validate port eagerly (raises ValueError on malformed or out-of-range port).
        _ = parsed.port
    except ValueError as exc:
        raise ProfileError.invalid_base_url("malformed URL") from exc

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ProfileError.invalid_base_url("base_url must not contain userinfo")
    if parsed.query or parsed.fragment:
        raise ProfileError.invalid_base_url("base_url must not contain query or fragment")

    _check_authority(parsed)

    loopback = _is_loopback_authority(parsed.netloc)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise ProfileError.invalid_base_url(f"unsupported scheme '{parsed.scheme}'")
    if scheme == "http" and not loopback:
        raise ProfileError.insecure_base_url(raw)

    normalized = raw.rstrip("/")
    return normalized, loopback


def _check_authority(parsed: SplitResult) -> None:
    """The authority (netloc, as written) must be what httpx connects to (spec §2.3): ASCII only,
    since an IDNA mapping would turn it into another host, and no `\\` or `%`, which other URL
    parsers read as a path delimiter or decode into the host."""
    if not parsed.netloc.isascii():
        raise ProfileError.invalid_base_url(
            "base_url host must be ASCII; write an internationalized host in its IDNA form (xn--)"
        )
    if "\\" in parsed.netloc or "%" in parsed.netloc:
        raise ProfileError.invalid_base_url("base_url authority must not contain '\\' or '%'")
    if not parsed.hostname:
        raise ProfileError.invalid_base_url("base_url must have a host")


@dataclass(frozen=True, slots=True)
class ProviderProfileParams:
    id: str
    kind: ProviderKind
    base_url: str | None = None
    api_version: str | None = None
    deployment: str | None = None
    serves: Sequence[str] = ()
    default_model: str | None = None
    default_reasoning: ReasoningEffort | None = None
    reasoning_field: ReasoningField | None = None

    def __post_init__(self) -> None:
        if isinstance(self.serves, (str, bytes)):
            raise TypeError("ProviderProfileParams.serves must be a sequence of strings")
        if not isinstance(self.serves, tuple):
            object.__setattr__(self, "serves", tuple(self.serves))


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    """Validated, immutable, secret-free provider profile."""

    id: str
    kind: ProviderKind
    base_url: str | None
    api_version: str | None
    deployment: str | None
    serves: tuple[str, ...]
    default_model: str | None
    default_reasoning: ReasoningEffort | None
    reasoning_field: ReasoningField | None = None
    """The assistant message field in which the server takes its reasoning text back."""
    allows_authless: bool = field(init=False)
    """Whether a provider may be built without a credential: a loopback `system_one`, or a loopback
    `openai_compatible` that is not Azure."""

    def __post_init__(self) -> None:
        # Every construction path (create, from_dict, the constructor, dataclasses.replace)
        # runs the same rules, so an unvalidated profile cannot exist.
        if not is_valid_identifier(self.id):
            raise ProfileError.invalid_id("id must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

        # Fields allowed ONLY on openai_compatible
        if self.kind is not ProviderKind.OPENAI_COMPATIBLE:
            if self.api_version is not None:
                raise ProfileError.field_not_honoured("api_version", self.kind)
            if self.deployment is not None:
                raise ProfileError.field_not_honoured("deployment", self.kind)
            if self.reasoning_field is not None:
                raise ProfileError.field_not_honoured("reasoning_field", self.kind)

        self._check_azure_fields()

        is_loopback = False
        if self.base_url is not None:
            base_url, is_loopback = validate_and_normalize_base_url(self.base_url)
            object.__setattr__(self, "base_url", base_url)
        elif self.kind is ProviderKind.OPENAI_COMPATIBLE:
            raise ProfileError.missing_base_url(self.id)

        object.__setattr__(self, "serves", tuple(dict.fromkeys(self.serves)))
        object.__setattr__(self, "allows_authless", self._allows_authless(is_loopback))

    def _allows_authless(self, is_loopback: bool) -> bool:
        """A local server often runs without a key (spec §2.2)."""
        kind = self.kind
        match kind:
            case ProviderKind.OPENAI_COMPATIBLE:
                return is_loopback and self.api_version is None
            case ProviderKind.SYSTEM_ONE:
                return is_loopback
            case (
                ProviderKind.OPENAI
                | ProviderKind.GEMINI
                | ProviderKind.ANTHROPIC
                | ProviderKind.OPENROUTER
            ):
                return False
            case _:
                assert_never(kind)

    def _check_azure_fields(self) -> None:
        """Azure's api_version and deployment come together, non-blank, and without
        reasoning_field."""
        if self.api_version is not None and self.deployment is not None:
            # Blank and surrounding whitespace are the Unicode White_Space property (spec §2.5),
            # not str.strip's set.
            if not self.api_version.strip(_WHITE_SPACE_CHARS) or not self.deployment.strip(
                _WHITE_SPACE_CHARS
            ):
                raise ProfileError.invalid_azure_config(
                    "api_version and deployment must be non-empty"
                )
            if self.deployment.strip(_WHITE_SPACE_CHARS) in {".", ".."}:
                raise ProfileError.invalid_azure_config("deployment must not be '.' or '..'")
            if self.reasoning_field is not None:
                raise ProfileError.invalid_azure_config(
                    "reasoning_field cannot be set with the Azure fields"
                )
        elif self.api_version is not None or self.deployment is not None:
            raise ProfileError.invalid_azure_config(
                "api_version and deployment must both be set or both omitted"
            )

    @property
    def is_azure(self) -> bool:
        return self.api_version is not None and self.deployment is not None

    @classmethod
    def create(cls, params: ProviderProfileParams) -> ProviderProfile:
        return cls(
            id=params.id,
            kind=params.kind,
            base_url=params.base_url,
            api_version=params.api_version,
            deployment=params.deployment,
            serves=tuple(params.serves),
            default_model=params.default_model,
            default_reasoning=params.default_reasoning,
            reasoning_field=params.reasoning_field,
        )

    @classmethod
    def from_dict(cls, value: Any) -> ProviderProfile:
        if not isinstance(value, Mapping):
            raise ProfileError.invalid_id("profile must be a JSON object")

        for k in value:
            if k not in _KNOWN_PROFILE_FIELDS:
                raise ProfileError.unknown_field(str(k))

        raw_id = value.get("id")
        if not isinstance(raw_id, str):
            raise ProfileError.invalid_id("missing string field 'id'")

        raw_kind = value.get("kind")
        if not isinstance(raw_kind, str):
            raise ProfileError.invalid_id("missing field 'kind'")
        try:
            kind = ProviderKind(raw_kind)
        except ValueError as exc:
            raise ProfileError.invalid_id("invalid kind") from exc

        base_url = _opt_str(value, "base_url")
        api_version = _opt_str(value, "api_version")
        deployment = _opt_str(value, "deployment")
        reasoning_field = _opt_enum(value, "reasoning_field", ReasoningField)
        default_model = _opt_str(value, "default_model")

        serves = _serves(value)

        default_reasoning = _opt_enum(value, "default_reasoning", ReasoningEffort)

        return cls.create(
            ProviderProfileParams(
                id=raw_id,
                kind=kind,
                base_url=base_url,
                api_version=api_version,
                deployment=deployment,
                serves=serves,
                default_model=default_model,
                default_reasoning=default_reasoning,
                reasoning_field=reasoning_field,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "base_url": self.base_url,
            "api_version": self.api_version,
            "deployment": self.deployment,
            "reasoning_field": None if self.reasoning_field is None else self.reasoning_field.value,
            "serves": list(self.serves),
            "default_model": self.default_model,
            "default_reasoning": (
                None if self.default_reasoning is None else self.default_reasoning.value
            ),
        }


def _opt_str(data: Mapping[str, Any], key: str) -> str | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ProfileError.invalid_id(f"field '{key}' must be a string")
    return val


def _serves(data: Mapping[str, Any]) -> tuple[str, ...]:
    """The ``serves`` field: absent, or an array of strings."""
    raw_serves = data.get("serves")
    if raw_serves is None:
        return ()
    if not isinstance(raw_serves, Sequence) or isinstance(raw_serves, (str, bytes)):
        raise ProfileError.invalid_id("serves must be an array of strings")
    items: list[str] = []
    for item in raw_serves:
        if not isinstance(item, str):
            raise ProfileError.invalid_id("serves entries must be strings")
        items.append(item)
    return tuple(items)


def _opt_enum(data: Mapping[str, Any], key: str, enum: type[_E]) -> _E | None:
    val = _opt_str(data, key)
    if val is None:
        return None
    try:
        return enum(val)
    except ValueError as exc:
        raise ProfileError.invalid_id(f"invalid {key}") from exc

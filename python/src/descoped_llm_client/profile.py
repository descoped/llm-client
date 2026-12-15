from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from descoped_llm_client.credential import CredentialRef, is_valid_identifier
from descoped_llm_client.error import ProfileError
from descoped_llm_client.types import ProviderKind, ReasoningEffort

_KNOWN_PROFILE_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "kind",
        "credential_ref",
        "base_url",
        "api_version",
        "deployment",
        "serves",
        "default_model",
        "default_reasoning",
    }
)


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
        raise ProfileError.invalid_base_url(f"malformed URL '{raw}'")
    if "?" in raw or "#" in raw:
        raise ProfileError.invalid_base_url("base_url must not contain query or fragment")
    try:
        parsed = urlsplit(raw)
        # Validate port eagerly (raises ValueError on malformed or out-of-range port).
        _ = parsed.port
    except ValueError as exc:
        raise ProfileError.invalid_base_url(f"malformed URL '{raw}': {exc}") from exc

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ProfileError.invalid_base_url("base_url must not contain userinfo")
    if parsed.query or parsed.fragment:
        raise ProfileError.invalid_base_url("base_url must not contain query or fragment")

    hostname = parsed.hostname
    if not hostname:
        raise ProfileError.invalid_base_url("base_url must have a host")

    loopback = _is_loopback_authority(parsed.netloc)
    scheme = parsed.scheme.lower()
    if scheme == "https":
        pass
    elif scheme == "http":
        if not loopback:
            raise ProfileError.insecure_base_url(raw)
    else:
        raise ProfileError.invalid_base_url(f"unsupported scheme '{parsed.scheme}'")

    normalized = raw.rstrip("/")
    return normalized, loopback


@dataclass(frozen=True, slots=True)
class ProviderProfileParams:
    id: str
    kind: ProviderKind
    credential_ref: str | None = None
    base_url: str | None = None
    api_version: str | None = None
    deployment: str | None = None
    serves: Sequence[str] = ()
    default_model: str | None = None
    default_reasoning: ReasoningEffort | None = None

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
    credential_ref: CredentialRef | None
    base_url: str | None
    api_version: str | None
    deployment: str | None
    serves: tuple[str, ...]
    default_model: str | None
    default_reasoning: ReasoningEffort | None

    @property
    def is_azure(self) -> bool:
        return self.api_version is not None and self.deployment is not None

    @classmethod
    def create(cls, params: ProviderProfileParams) -> ProviderProfile:
        if not is_valid_identifier(params.id):
            raise ProfileError.invalid_id(
                f"id '{params.id}' must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$"
            )

        cred_ref: CredentialRef | None = None
        if params.credential_ref is not None:
            try:
                cred_ref = CredentialRef(params.credential_ref)
            except ValueError as exc:
                raise ProfileError.invalid_credential_ref(str(exc)) from exc

        # Azure fields allowed ONLY on openai_compatible
        if params.kind is not ProviderKind.OPENAI_COMPATIBLE:
            if params.api_version is not None:
                raise ProfileError.field_not_honoured("api_version", params.kind)
            if params.deployment is not None:
                raise ProfileError.field_not_honoured("deployment", params.kind)

        api_version: str | None
        deployment: str | None
        if params.api_version is not None and params.deployment is not None:
            if not params.api_version.strip() or not params.deployment.strip():
                raise ProfileError.invalid_azure_config(
                    "api_version and deployment must be non-empty"
                )
            if params.deployment.strip() in {".", ".."}:
                raise ProfileError.invalid_azure_config("deployment must not be '.' or '..'")
            api_version = params.api_version
            deployment = params.deployment
        elif params.api_version is None and params.deployment is None:
            api_version = None
            deployment = None
        else:
            raise ProfileError.invalid_azure_config(
                "api_version and deployment must both be set or both omitted"
            )

        base_url: str | None
        is_loopback = False
        if params.base_url is not None:
            base_url, is_loopback = validate_and_normalize_base_url(params.base_url)
        else:
            if params.kind is ProviderKind.OPENAI_COMPATIBLE:
                raise ProfileError.missing_base_url(params.id)
            base_url = None

        allows_authless = (
            params.kind is ProviderKind.OPENAI_COMPATIBLE and is_loopback and api_version is None
        )
        if cred_ref is None and not allows_authless:
            raise ProfileError.missing_credential_ref(params.id)

        return cls(
            id=params.id,
            kind=params.kind,
            credential_ref=cred_ref,
            base_url=base_url,
            api_version=api_version,
            deployment=deployment,
            serves=tuple(params.serves),
            default_model=params.default_model,
            default_reasoning=params.default_reasoning,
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
            raise ProfileError.invalid_id(f"invalid kind '{raw_kind}'") from exc

        cred_ref = _opt_str(value, "credential_ref")
        base_url = _opt_str(value, "base_url")
        api_version = _opt_str(value, "api_version")
        deployment = _opt_str(value, "deployment")
        default_model = _opt_str(value, "default_model")

        raw_serves = value.get("serves")
        if raw_serves is None:
            serves: tuple[str, ...] = ()
        elif isinstance(raw_serves, Sequence) and not isinstance(raw_serves, (str, bytes)):
            items: list[str] = []
            for item in raw_serves:
                if not isinstance(item, str):
                    raise ProfileError.invalid_id("serves entries must be strings")
                items.append(item)
            serves = tuple(items)
        else:
            raise ProfileError.invalid_id("serves must be an array of strings")

        raw_reasoning = value.get("default_reasoning")
        default_reasoning: ReasoningEffort | None
        if raw_reasoning is None:
            default_reasoning = None
        elif isinstance(raw_reasoning, str):
            try:
                default_reasoning = ReasoningEffort(raw_reasoning)
            except ValueError as exc:
                raise ProfileError.invalid_id(
                    f"invalid default_reasoning '{raw_reasoning}'"
                ) from exc
        else:
            raise ProfileError.invalid_id("field 'default_reasoning' must be a string")

        return cls.create(
            ProviderProfileParams(
                id=raw_id,
                kind=kind,
                credential_ref=cred_ref,
                base_url=base_url,
                api_version=api_version,
                deployment=deployment,
                serves=serves,
                default_model=default_model,
                default_reasoning=default_reasoning,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "credential_ref": None if self.credential_ref is None else self.credential_ref.value,
            "base_url": self.base_url,
            "api_version": self.api_version,
            "deployment": self.deployment,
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

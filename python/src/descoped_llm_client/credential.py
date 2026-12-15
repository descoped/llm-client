from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, Self, TypeAlias, assert_never, overload

from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.types import ProviderAuthMode

_IDENT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$", re.ASCII)
_GCP_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$", re.ASCII)


def is_valid_identifier(value: str) -> bool:
    return bool(_IDENT_RE.fullmatch(value))


def is_valid_gcp_label(value: str) -> bool:
    return bool(_GCP_LABEL_RE.fullmatch(value))


def _validate_header_secret(val: str, label: str) -> bytes:
    if not isinstance(val, str) or not val.strip():
        raise LlmProviderError.configuration(f"{label} must not be empty or whitespace")
    encoded = val.encode("utf-8")
    for b in encoded:
        if b < 0x20 or b >= 0x7F:
            raise LlmProviderError.configuration(
                f"{label} must contain only printable ASCII characters (0x20..0x7E)"
            )
    if encoded[0] == 0x20 or encoded[-1] == 0x20:
        raise LlmProviderError.configuration(f"{label} must not start or end with a space")
    return encoded


def _wipe_bytearray(buf: bytearray | None) -> None:
    if buf is None:
        return
    for i in range(len(buf)):
        buf[i] = 0
    buf.clear()


@dataclass(frozen=True, slots=True)
class CredentialRef:
    """Validated ASCII identifier matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`."""

    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not is_valid_identifier(self.value):
            raise ValueError("identifier must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

    def __str__(self) -> str:
        return self.value


class ApiKeyCredential:
    """Redacting API key credential backed by a wipeable bytearray."""

    __slots__ = ("_closed", "_key_buf")
    kind: Literal["api_key"] = "api_key"

    def __init__(self, key: str) -> None:
        encoded = _validate_header_secret(key, "api_key")
        self._key_buf: bytearray = bytearray(encoded)
        self._closed: bool = False

    @classmethod
    def _from_buf(cls, buf: bytearray) -> Self:
        obj = cls.__new__(cls)
        obj._key_buf = bytearray(buf)
        obj._closed = False
        return obj

    @property
    def is_closed(self) -> bool:
        return self._closed

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.API_KEY

    def redacted_string(self) -> str:
        return "<redacted:api_key>"

    def _expose_key(self) -> str:
        if self._closed:
            raise LlmProviderError.configuration("api_key credential has been closed")
        return self._key_buf.decode("utf-8")

    def close(self) -> None:
        if not self._closed:
            _wipe_bytearray(self._key_buf)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_key_buf"):
            _wipe_bytearray(self._key_buf)

    def __str__(self) -> str:
        return self.redacted_string()

    def __repr__(self) -> str:
        return self.redacted_string()

    def __format__(self, format_spec: str) -> str:
        return self.redacted_string()

    def to_dict(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be serialized to dict or JSON")

    def __getstate__(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be serialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be pickled")


class OauthBearerCredential:
    """Redacting OAuth bearer credential backed by a wipeable bytearray."""

    __slots__ = ("_closed", "_token_buf")
    kind: Literal["oauth_bearer"] = "oauth_bearer"

    def __init__(self, token: str) -> None:
        encoded = _validate_header_secret(token, "oauth_bearer")
        self._token_buf: bytearray = bytearray(encoded)
        self._closed: bool = False

    @classmethod
    def _from_buf(cls, buf: bytearray) -> Self:
        obj = cls.__new__(cls)
        obj._token_buf = bytearray(buf)
        obj._closed = False
        return obj

    @property
    def is_closed(self) -> bool:
        return self._closed

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.OAUTH_BEARER

    def redacted_string(self) -> str:
        return "<redacted:oauth_bearer>"

    def _expose_token(self) -> str:
        if self._closed:
            raise LlmProviderError.configuration("oauth_bearer credential has been closed")
        return self._token_buf.decode("utf-8")

    def close(self) -> None:
        if not self._closed:
            _wipe_bytearray(self._token_buf)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_token_buf"):
            _wipe_bytearray(self._token_buf)

    def __str__(self) -> str:
        return self.redacted_string()

    def __repr__(self) -> str:
        return self.redacted_string()

    def __format__(self, format_spec: str) -> str:
        return self.redacted_string()

    def to_dict(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be serialized to dict or JSON")

    def __getstate__(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be serialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be pickled")


class GcpAdcCredential:
    """Redacting GCP ADC / Vertex AI credential backed by a wipeable bytearray."""

    __slots__ = ("_access_token_buf", "_closed", "_location", "_project")
    kind: Literal["gcp_adc"] = "gcp_adc"

    def __init__(
        self,
        project: str,
        location: str,
        access_token: str | None = None,
    ) -> None:
        if not isinstance(project, str) or not is_valid_gcp_label(project):
            raise LlmProviderError.configuration(
                "gcp_adc project must match ^[a-z0-9][a-z0-9-]{0,62}$"
            )
        if not isinstance(location, str) or not is_valid_gcp_label(location):
            raise LlmProviderError.configuration(
                "gcp_adc location must match ^[a-z0-9][a-z0-9-]{0,62}$"
            )
        token_buf: bytearray | None = None
        if access_token is not None:
            encoded = _validate_header_secret(access_token, "gcp_adc.access_token")
            token_buf = bytearray(encoded)
        self._project: str = project
        self._location: str = location
        self._access_token_buf: bytearray | None = token_buf
        self._closed: bool = False

    @classmethod
    def _from_buf(
        cls,
        project: str,
        location: str,
        access_token_buf: bytearray | None,
    ) -> Self:
        obj = cls.__new__(cls)
        obj._project = project
        obj._location = location
        obj._access_token_buf = (
            bytearray(access_token_buf) if access_token_buf is not None else None
        )
        obj._closed = False
        return obj

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def project(self) -> str:
        return self._project

    @property
    def location(self) -> str:
        return self._location

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.GCP_ADC

    def redacted_string(self) -> str:
        return "<redacted:gcp_adc>"

    def _expose_access_token(self) -> str | None:
        if self._closed:
            raise LlmProviderError.configuration("gcp_adc credential has been closed")
        if self._access_token_buf is None:
            return None
        return self._access_token_buf.decode("utf-8")

    def close(self) -> None:
        if not self._closed:
            _wipe_bytearray(self._access_token_buf)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_access_token_buf"):
            _wipe_bytearray(self._access_token_buf)

    def __str__(self) -> str:
        return self.redacted_string()

    def __repr__(self) -> str:
        return self.redacted_string()

    def __format__(self, format_spec: str) -> str:
        return self.redacted_string()

    def to_dict(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be serialized to dict or JSON")

    def __getstate__(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be serialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError("ProviderCredential cannot be pickled")


ProviderCredential: TypeAlias = ApiKeyCredential | OauthBearerCredential | GcpAdcCredential


@overload
def _clone_credential(cred: ApiKeyCredential) -> ApiKeyCredential: ...


@overload
def _clone_credential(cred: OauthBearerCredential) -> OauthBearerCredential: ...


@overload
def _clone_credential(cred: GcpAdcCredential) -> GcpAdcCredential: ...


@overload
def _clone_credential(cred: ProviderCredential) -> ProviderCredential: ...


def _clone_credential(cred: ProviderCredential) -> ProviderCredential:
    """Return a fresh owned copy of ``cred`` backed by an independent wipeable buffer."""
    if cred.is_closed:
        raise LlmProviderError.configuration("credential has been closed")
    match cred:
        case ApiKeyCredential():
            return ApiKeyCredential._from_buf(cred._key_buf)
        case OauthBearerCredential():
            return OauthBearerCredential._from_buf(cred._token_buf)
        case GcpAdcCredential():
            return GcpAdcCredential._from_buf(
                cred._project,
                cred._location,
                cred._access_token_buf,
            )
        case _:
            assert_never(cred)


def credential_auth_mode(credential: ProviderCredential | None) -> ProviderAuthMode:
    if credential is None:
        return ProviderAuthMode.UNSPECIFIED
    match credential:
        case ApiKeyCredential():
            return ProviderAuthMode.API_KEY
        case OauthBearerCredential():
            return ProviderAuthMode.OAUTH_BEARER
        case GcpAdcCredential():
            return ProviderAuthMode.GCP_ADC
        case _:
            assert_never(credential)


def credential_from_dict(value: Any) -> ProviderCredential:
    if not isinstance(value, Mapping):
        raise LlmProviderError.configuration("credential must be a mapping/object")
    kind = value.get("kind")
    if not isinstance(kind, str):
        raise LlmProviderError.configuration("credential.kind must be a string")
    match kind:
        case "api_key":
            allowed = frozenset({"kind", "key"})
            for k in value:
                if k not in allowed:
                    raise LlmProviderError.configuration(f"unknown field '{k}' in api_key")
            key = value.get("key")
            if not isinstance(key, str):
                raise LlmProviderError.configuration("api_key.key must be a string")
            return ApiKeyCredential(key=key)
        case "oauth_bearer":
            allowed = frozenset({"kind", "token"})
            for k in value:
                if k not in allowed:
                    raise LlmProviderError.configuration(f"unknown field '{k}' in oauth_bearer")
            token = value.get("token")
            if not isinstance(token, str):
                raise LlmProviderError.configuration("oauth_bearer.token must be a string")
            return OauthBearerCredential(token=token)
        case "gcp_adc":
            allowed = frozenset({"kind", "project", "location", "access_token"})
            for k in value:
                if k not in allowed:
                    raise LlmProviderError.configuration(f"unknown field '{k}' in gcp_adc")
            project = value.get("project")
            location = value.get("location")
            access_token = value.get("access_token")
            if not isinstance(project, str):
                raise LlmProviderError.configuration("gcp_adc.project must be a string")
            if not isinstance(location, str):
                raise LlmProviderError.configuration("gcp_adc.location must be a string")
            if access_token is not None and not isinstance(access_token, str):
                raise LlmProviderError.configuration(
                    "gcp_adc.access_token must be a string or null"
                )
            return GcpAdcCredential(project=project, location=location, access_token=access_token)
        case _:
            raise LlmProviderError.configuration(f"unknown credential kind '{kind}'")

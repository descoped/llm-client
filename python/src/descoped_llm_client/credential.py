from __future__ import annotations

import re
from typing import ClassVar, Literal, NoReturn, Self, TypeAlias, assert_never, overload

from descoped_llm_client.error import LlmProviderError
from descoped_llm_client.types import ProviderAuthMode

_GCP_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$", re.ASCII)


def is_valid_gcp_label(value: str) -> bool:
    return bool(_GCP_LABEL_RE.fullmatch(value))


def _validate_header_secret(val: str, label: str) -> bytes:
    if not isinstance(val, str) or not val.strip():
        raise LlmProviderError.configuration(f"{label} must not be empty or whitespace")
    # Check the characters before encoding: an encode error (a lone surrogate from os.environ) would
    # carry the whole secret in its `.object`.
    if any(not 0x20 <= ord(ch) <= 0x7E for ch in val):
        raise LlmProviderError.configuration(
            f"{label} must contain only printable ASCII characters (0x20..0x7E)"
        )
    if val[0] == " " or val[-1] == " ":
        raise LlmProviderError.configuration(f"{label} must not start or end with a space")
    return val.encode("ascii")


def _wipe_bytearray(buf: bytearray) -> None:
    for i in range(len(buf)):
        buf[i] = 0
    buf.clear()


class _SecretHolder:
    """What holds a secret: it is wiped on close and when the holder goes, and it never leaves as
    text, JSON or a pickle."""

    __slots__ = ("_closed", "_secret")
    #: The name a refusal to serialize gives the holder.
    _named: ClassVar[str]

    def __init__(self, secret: bytes | bytearray) -> None:
        self._secret: bytearray = bytearray(secret)
        self._closed: bool = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    def redacted_string(self) -> str:
        raise NotImplementedError

    def close(self) -> None:
        if not self._closed:
            _wipe_bytearray(self._secret)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_secret"):
            _wipe_bytearray(self._secret)

    def __str__(self) -> str:
        return self.redacted_string()

    def __repr__(self) -> str:
        return self.redacted_string()

    def __format__(self, format_spec: str) -> str:
        return self.redacted_string()

    def to_dict(self) -> NoReturn:
        raise TypeError(f"{self._named} cannot be serialized to dict or JSON")

    def __getstate__(self) -> NoReturn:
        raise TypeError(f"{self._named} cannot be serialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError(f"{self._named} cannot be pickled")


class ApiKeyCredential(_SecretHolder):
    """Redacting API key credential backed by a wipeable bytearray."""

    __slots__ = ()
    _named = "ProviderCredential"
    kind: Literal["api_key"] = "api_key"

    def __init__(self, key: str) -> None:
        super().__init__(_validate_header_secret(key, "api_key"))

    @classmethod
    def _from_buf(cls, buf: bytearray) -> Self:
        obj = cls.__new__(cls)
        _SecretHolder.__init__(obj, buf)
        return obj

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.API_KEY

    def redacted_string(self) -> str:
        return "<redacted:api_key>"

    def _expose_key(self) -> str:
        if self._closed:
            raise LlmProviderError.configuration("api_key credential has been closed")
        return self._secret.decode("utf-8")


class OauthBearerCredential(_SecretHolder):
    """Redacting OAuth bearer credential backed by a wipeable bytearray."""

    __slots__ = ()
    _named = "ProviderCredential"
    kind: Literal["oauth_bearer"] = "oauth_bearer"

    def __init__(self, token: str) -> None:
        super().__init__(_validate_header_secret(token, "oauth_bearer"))

    @classmethod
    def _from_buf(cls, buf: bytearray) -> Self:
        obj = cls.__new__(cls)
        _SecretHolder.__init__(obj, buf)
        return obj

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.OAUTH_BEARER

    def redacted_string(self) -> str:
        return "<redacted:oauth_bearer>"

    def _expose_token(self) -> str:
        if self._closed:
            raise LlmProviderError.configuration("oauth_bearer credential has been closed")
        return self._secret.decode("utf-8")


class GcpAdcCredential(_SecretHolder):
    """Redacting GCP ADC / Vertex AI credential backed by a wipeable bytearray, which is empty
    without an access token."""

    __slots__ = ("_location", "_project")
    _named = "ProviderCredential"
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
        token = b""
        if access_token is not None:
            token = _validate_header_secret(access_token, "gcp_adc.access_token")
        super().__init__(token)
        self._project: str = project
        self._location: str = location

    @classmethod
    def _from_buf(
        cls,
        project: str,
        location: str,
        access_token_buf: bytearray,
    ) -> Self:
        obj = cls.__new__(cls)
        _SecretHolder.__init__(obj, access_token_buf)
        obj._project = project
        obj._location = location
        return obj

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
        return self._secret.decode("utf-8") or None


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
            return ApiKeyCredential._from_buf(cred._secret)
        case OauthBearerCredential():
            return OauthBearerCredential._from_buf(cred._secret)
        case GcpAdcCredential():
            return GcpAdcCredential._from_buf(
                cred._project,
                cred._location,
                cred._secret,
            )
        case _:
            assert_never(cred)


def _copy_secret(cred: ProviderCredential) -> bytearray | None:
    """A copy of the secret bytes, which the caller wipes. None for a closed credential, and for a
    `gcp_adc` without an access token."""
    if cred.is_closed:
        return None
    return bytearray(cred._secret) or None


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

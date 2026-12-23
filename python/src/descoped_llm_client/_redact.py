"""Keeps the secrets a call sent out of its errors, when the vendor repeats them
(`spec/v0.3.md` §2.6)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import assert_never

from descoped_llm_client.credential import (
    ProviderCredential,
    _copy_secret,
    _wipe_bytearray,
)
from descoped_llm_client.error import (
    CancelledErrorDetail,
    CapabilityUnsupportedErrorDetail,
    ConfigurationErrorDetail,
    ContextExceededErrorDetail,
    FilteredErrorDetail,
    HttpErrorDetail,
    InternalErrorDetail,
    LlmProviderError,
    LlmProviderErrorDetail,
    ParseErrorDetail,
    RateLimitedErrorDetail,
    StatusErrorDetail,
    TransientErrorDetail,
    UpstreamTimeoutErrorDetail,
)
from descoped_llm_client.types import SafetyCategoryOther


@dataclass(slots=True)
class _Place:
    """The next occurrence of a secret in a text, ``-1`` when there is none."""

    at: int
    length: int
    secret: bytearray = field(repr=False)
    redacted: bytes


class Secrets:
    """One call's own copies of the secrets it sends, each with the text that replaces it. The
    credentials may be closed while the call or its stream is in flight; whoever ends the call
    wipes the copies, and so does the garbage collector for a stream nobody closed."""

    __slots__ = ("_secrets",)

    def __init__(self, credentials: Iterable[ProviderCredential] = ()) -> None:
        self._secrets: list[tuple[bytearray, bytes]] = []
        for credential in credentials:
            secret = _copy_secret(credential)
            if secret is not None:
                self._secrets.append((secret, credential.redacted_string().encode()))
        # The longer first, so that a secret that holds another is replaced whole.
        self._secrets.sort(key=lambda entry: len(entry[0]), reverse=True)

    def clean(self, error: LlmProviderError) -> LlmProviderError:
        """``error`` without any of the secrets in its text. A new error, raised by nobody yet,
        when its text had one or it is chained: the cause of an error that says the answer is
        not JSON holds the whole answer."""
        if not self._secrets:
            return error
        detail = self._clean_detail(error.detail)
        chained = error.__cause__ is not None or error.__context__ is not None
        return LlmProviderError(detail) if chained or detail is not error.detail else error

    def wipe(self) -> None:
        """Overwrites the copies with zeros; the call has ended and has no more errors to clean."""
        for secret, _ in self._secrets:
            _wipe_bytearray(secret)
        self._secrets.clear()

    def __del__(self) -> None:
        self.wipe()

    def __repr__(self) -> str:
        return "<redacted>"

    def _clean_detail(self, detail: LlmProviderErrorDetail) -> LlmProviderErrorDetail:
        """``detail`` itself when its text has none of the secrets."""
        match detail:
            case ConfigurationErrorDetail(message=text):
                clean = self._redact(text)
                return detail if clean is text else ConfigurationErrorDetail(clean)
            case TransientErrorDetail(status=status, detail=text):
                clean = self._redact(text)
                return detail if clean is text else TransientErrorDetail(status, clean)
            case RateLimitedErrorDetail(message=str(text)):
                clean = self._redact(text)
                return detail if clean is text else replace(detail, message=clean)
            case StatusErrorDetail(status=status, message=text):
                clean = self._redact(text)
                return detail if clean is text else StatusErrorDetail(status, clean)
            case ParseErrorDetail(detail=text):
                clean = self._redact(text)
                return detail if clean is text else ParseErrorDetail(clean)
            case HttpErrorDetail(detail=text):
                clean = self._redact(text)
                return detail if clean is text else HttpErrorDetail(clean)
            case InternalErrorDetail(detail=text):
                clean = self._redact(text)
                return detail if clean is text else InternalErrorDetail(clean)
            case FilteredErrorDetail(reason=SafetyCategoryOther(reason=text)):
                clean = self._redact(text)
                return detail if clean is text else FilteredErrorDetail(SafetyCategoryOther(clean))
            # No text of the vendor's: a model the caller named, or a closed value.
            case (
                CancelledErrorDetail()
                | CapabilityUnsupportedErrorDetail()
                | ContextExceededErrorDetail()
                | FilteredErrorDetail()
                | RateLimitedErrorDetail()
                | UpstreamTimeoutErrorDetail()
            ):
                return detail
            case _:
                assert_never(detail)

    def _redact(self, text: str) -> str:
        """``text`` with every secret in it replaced, or ``text`` itself when it has none. One pass
        from the left, so a replacement is never itself searched. It compares bytes, so no string
        of a secret is made; ``surrogatepass`` keeps a lone surrogate of the text."""
        data = text.encode("utf-8", "surrogatepass")
        out = bytearray()
        kept = 0
        # Where each secret is next; one is searched again only once the text up to there is done.
        ahead = [
            _Place(data.find(secret), len(secret), secret, redacted)
            for secret, redacted in self._secrets
            if secret
        ]
        while ahead := [place for place in ahead if place.at >= 0]:
            # The first, and of those that start there the longest: the secrets are in that order.
            first = min(ahead, key=lambda place: place.at)
            out += data[kept : first.at] + first.redacted
            kept = first.at + first.length
            for place in ahead:
                if place.at < kept:
                    # A close from another thread can have emptied the secret just now.
                    place.at = data.find(place.secret, kept) if place.secret else -1
        if kept == 0:
            return text
        return (out + data[kept:]).decode("utf-8", "surrogatepass")

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, assert_never

from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError
from descoped_llm_client.provider import (
    CancellationToken,
    Chat,
    Decider,
    Embedder,
    ImageGenerator,
    Provider,
    SpeechGenerator,
    Transcriber,
    coerce_request,
)
from descoped_llm_client.types import (
    ChatCapability,
    DocumentBlock,
    ImageBlock,
    LlmRequest,
    LlmResponse,
    ModelInfo,
    ProviderAuthMode,
    ProviderKind,
    ProviderToolBlock,
    RedactedThinkingBlock,
    StreamingChunk,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)

_MAX_SAFE_INT = 9_007_199_254_740_991


def _jcs_number(val: int | float) -> str:
    """Serialize an IEEE 754 number per RFC 8785 §3.2.2.3 (ECMAScript Number::toString)."""
    if isinstance(val, int) and not isinstance(val, bool):
        if -_MAX_SAFE_INT <= val <= _MAX_SAFE_INT:
            return str(val)
        try:
            val = float(val)
        except OverflowError as exc:
            raise LlmProviderError.internal(
                "integer too large for JCS (not an IEEE 754 double)"
            ) from exc
    if not math.isfinite(val):
        raise LlmProviderError.internal(
            f"non-finite floating point number not allowed in JCS: {val!r}"
        )
    # -0.0 < 0 is false, so -0 takes no sign and prints as 0 (RFC 8785, section 3.2.2.3).
    sign = "-" if val < 0 else ""
    a = abs(val)
    # Integers up to 2^53 are exact. Above that, ECMAScript Number::toString (RFC 8785) prints the
    # shortest round-trip digits padded with zeros, which the repr() path below produces; int(a)
    # would print the exact binary expansion instead.
    if a == math.trunc(a) and a <= 2**53:
        return f"{sign}{int(a)}"
    s = repr(a)
    if "e" in s or "E" in s:
        return f"{sign}{_ecmascript_from_exponent(s)}"
    return f"{sign}{s.removesuffix('.0')}"


def _ecmascript_from_exponent(s: str) -> str:
    """A positive double that repr() printed in exponent notation, as ECMAScript's
    Number::toString prints it: plain digits when the exponent is in [-6, 21), else exponent
    notation with a signed exponent and no ``.0``."""
    mant, exp_s = s.lower().split("e")
    exp = int(exp_s)
    if not -6 <= exp < 21:
        exp_sign = "+" if exp >= 0 else "-"
        return f"{mant.removesuffix('.0')}e{exp_sign}{abs(exp)}"
    digits = mant.replace(".", "")
    if exp < 0:
        return f"0.{'0' * (-exp - 1)}{digits}"
    int_len = exp + 1
    if int_len >= len(digits):
        return f"{digits}{'0' * (int_len - len(digits))}"
    return f"{digits[:int_len]}.{digits[int_len:]}"


def jcs_canonicalize(value: Any) -> str:
    """Serialize any JSON value according to RFC 8785 (JCS)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _jcs_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(jcs_canonicalize(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        return (
            "{"
            + ",".join(
                f"{json.dumps(str(k), ensure_ascii=False)}:{jcs_canonicalize(v)}" for k, v in items
            )
            + "}"
        )
    raise LlmProviderError.internal(f"unsupported JCS value type: {type(value).__name__}")


def _copied(response: LlmResponse) -> LlmResponse:
    """A deep copy of ``response``. The JSON in it can be nested deeper than ``deepcopy`` goes."""
    copies: dict[int, Any] = {}
    for block in response.content:
        match block:
            case ToolUseBlock(input=data) | ProviderToolBlock(data=data):
                copies[id(data)] = _copied_json(data)
            case (
                TextBlock()
                | ImageBlock()
                | DocumentBlock()
                | ToolResultBlock()
                | ThinkingBlock()
                | RedactedThinkingBlock()
            ):
                pass  # hold no JSON
            case _:
                assert_never(block)
    return copy.deepcopy(response, copies)


def _copied_json(value: Any) -> Any:
    top = [value]
    holders: list[Any] = [top]
    while holders:
        holder = holders.pop()
        for key in list(holder) if isinstance(holder, dict) else range(len(holder)):
            if isinstance(holder[key], dict | list):
                holder[key] = holder[key].copy()
                holders.append(holder[key])
    return top[0]


def request_digest(request: LlmRequest | Mapping[str, Any]) -> str:
    """Compute the deterministic cross-language RFC 8785 (JCS) SHA-256 request digest."""
    req = coerce_request(request)
    encoded: bytes | None = None
    too_deep = False
    try:
        encoded = jcs_canonicalize(req.to_dict()).encode("utf-8")
    except UnicodeEncodeError:
        pass
    except RecursionError:
        too_deep = True
    if too_deep:
        raise LlmProviderError.configuration("request is not encodable: RecursionError")
    if encoded is None:
        # RFC 8785 takes I-JSON, which has no lone surrogates.
        raise LlmProviderError.internal("request text is not valid Unicode (lone surrogate)")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class CassetteEntry:
    request_digest: str
    response: LlmResponse

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_digest": self.request_digest,
            "response": self.response.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Any) -> CassetteEntry:
        if not isinstance(value, Mapping):
            raise LlmProviderError.configuration("CassetteEntry must be a JSON object")
        allowed = frozenset({"request_digest", "response"})
        for k in value:
            if k not in allowed:
                raise LlmProviderError.configuration(f"unknown field '{k}' in CassetteEntry")
        digest = value.get("request_digest")
        if not isinstance(digest, str):
            raise LlmProviderError.configuration("CassetteEntry.request_digest must be a string")
        return cls(
            request_digest=digest,
            response=LlmResponse.from_dict(value.get("response")),
        )


@dataclass(frozen=True, slots=True)
class LlmCassette:
    scenario: str
    capabilities: frozenset[ChatCapability]
    entries: tuple[CassetteEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "capabilities": sorted(c.value for c in self.capabilities),
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, value: Any) -> LlmCassette:
        if not isinstance(value, Mapping):
            raise LlmProviderError.configuration("LlmCassette must be a JSON object")
        allowed = frozenset({"scenario", "capabilities", "entries"})
        for k in value:
            if k not in allowed:
                raise LlmProviderError.configuration(f"unknown field '{k}' in LlmCassette")
        scenario = value.get("scenario")
        if not isinstance(scenario, str):
            raise LlmProviderError.configuration("LlmCassette.scenario must be a string")
        raw_caps = value.get("capabilities")
        if not isinstance(raw_caps, Sequence) or isinstance(raw_caps, (str, bytes)):
            raise LlmProviderError.configuration("LlmCassette.capabilities must be a list")
        caps: set[ChatCapability] = set()
        for c in raw_caps:
            if not isinstance(c, str):
                raise LlmProviderError.configuration(
                    "LlmCassette.capabilities entries must be strings"
                )
            try:
                caps.add(ChatCapability(c))
            except ValueError as exc:
                raise LlmProviderError.configuration(f"unknown capability '{c}'") from exc
        raw_entries = value.get("entries")
        if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
            raise LlmProviderError.configuration("LlmCassette.entries must be a list")
        entries = tuple(CassetteEntry.from_dict(e) for e in raw_entries)
        return cls(scenario=scenario, capabilities=frozenset(caps), entries=entries)


class RecordingProvider(Provider):
    """Wraps a provider and records the successful unary ``dispatch`` responses of its chat as
    cassette entries (`spec/v0.3.md` §6.4). It gives out what the inner provider gives out; only
    the chat's calls are recorded."""

    def __init__(self, inner: Provider) -> None:
        self._inner = inner
        chat = inner.chat()
        self._chat = None if chat is None else _RecordingChat(chat)

    def into_cassette(self, scenario: str) -> LlmCassette:
        """The entries recorded so far, with the inner chat's capabilities; none without a
        chat."""
        chat = self._chat
        return LlmCassette(
            scenario=scenario,
            capabilities=frozenset() if chat is None else chat.capabilities(),
            entries=()
            if chat is None
            else tuple(CassetteEntry(e.request_digest, _copied(e.response)) for e in chat.entries),
        )

    def name(self) -> str:
        return self._inner.name()

    def kind(self) -> ProviderKind:
        return self._inner.kind()

    def auth_mode(self) -> ProviderAuthMode:
        return self._inner.auth_mode()

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        return await self._inner.list_models(cancel=cancel)

    def chat(self) -> Chat | None:
        """The inner provider's chat, whose unary responses are recorded."""
        return self._chat

    def embedder(self) -> Embedder | None:
        """The inner provider's; its calls are not recorded."""
        return self._inner.embedder()

    def transcriber(self) -> Transcriber | None:
        """The inner provider's; its calls are not recorded."""
        return self._inner.transcriber()

    def speech_generator(self) -> SpeechGenerator | None:
        """The inner provider's; its calls are not recorded."""
        return self._inner.speech_generator()

    def image_generator(self) -> ImageGenerator | None:
        """The inner provider's; its calls are not recorded."""
        return self._inner.image_generator()

    def decider(self) -> Decider | None:
        """The inner provider's; its calls are not recorded."""
        return self._inner.decider()

    async def aclose(self) -> None:
        await self._inner.aclose()


class _RecordingChat(Chat):
    """Delegates to ``inner`` and records each successful unary response."""

    def __init__(self, inner: Chat) -> None:
        self._inner = inner
        self.entries: list[CassetteEntry] = []

    def capabilities(self) -> frozenset[ChatCapability]:
        return self._inner.capabilities()

    def min_output_tokens(self) -> int:
        return self._inner.min_output_tokens()

    async def dispatch(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> LlmResponse:
        req = coerce_request(request)
        # Of the request as it is now. Its error waits, so that a request the provider refuses
        # fails with the provider's.
        digest: str | LlmProviderError
        try:
            digest = request_digest(req)
        except LlmProviderError as exc:
            digest = exc
        resp = await self._inner.dispatch(req, cancel=cancel)
        if isinstance(digest, LlmProviderError):
            raise digest
        # The cassette owns a copy: a caller's change to resp never reaches the recording
        # (docs/guide/cassettes.md).
        self.entries.append(CassetteEntry(request_digest=digest, response=_copied(resp)))
        return resp

    async def dispatch_stream(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> AsyncIterator[StreamingChunk]:
        return await self._inner.dispatch_stream(request, cancel=cancel)


class ReplayProvider(Provider):
    """Serves a cassette's entries with no network access (`spec/v0.3.md` §6.4). Its chat replays
    them in FIFO order per request digest; it gives out no other call interface, no decider either,
    whatever its kind."""

    def __init__(self, kind: ProviderKind, cassette: LlmCassette) -> None:
        self._kind = kind
        self._closed = False
        self._chat = _ReplayChat(cassette, is_closed=lambda: self._closed)

    @classmethod
    def from_cassette(cls, kind: ProviderKind, cassette: LlmCassette) -> ReplayProvider:
        return cls(kind=kind, cassette=cassette)

    def name(self) -> str:
        return "cassette-replay"

    def kind(self) -> ProviderKind:
        return self._kind

    def auth_mode(self) -> ProviderAuthMode:
        return ProviderAuthMode.UNSPECIFIED

    async def list_models(
        self,
        cancel: CancellationToken | None = None,
    ) -> list[ModelInfo]:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._closed:
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)
        raise LlmProviderError.configuration("ReplayProvider does not support list_models")

    def chat(self) -> Chat:
        return self._chat

    async def aclose(self) -> None:
        self._closed = True


class _ReplayChat(Chat):
    """Serves the recorded responses and advertises the cassette's capabilities."""

    def __init__(self, cassette: LlmCassette, *, is_closed: Callable[[], bool]) -> None:
        self._capabilities = cassette.capabilities
        self._is_closed = is_closed
        self._queues: dict[str, deque[LlmResponse]] = {}
        for entry in cassette.entries:
            queue = self._queues.setdefault(entry.request_digest, deque())
            queue.append(_copied(entry.response))

    def capabilities(self) -> frozenset[ChatCapability]:
        return self._capabilities

    def _check(self, cancel: CancellationToken | None) -> None:
        """Cancellation first, then a closed provider (`spec/v0.3.md` §6.4)."""
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        if self._is_closed():
            raise LlmProviderError.configuration(_PROVIDER_CLOSED)

    async def dispatch(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> LlmResponse:
        self._check(cancel)
        req = coerce_request(request)
        digest = request_digest(req)
        q = self._queues.get(digest)
        if q:
            return _copied(q.popleft())
        raise LlmProviderError.internal(f"cassette miss for request digest {digest}")

    async def dispatch_stream(
        self,
        request: LlmRequest | Mapping[str, Any],
        cancel: CancellationToken | None = None,
    ) -> AsyncIterator[StreamingChunk]:
        del request
        self._check(cancel)
        raise LlmProviderError.capability_unsupported(ChatCapability.STREAMING)

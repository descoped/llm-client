"""The observer (`spec/v0.3.md` §6.5): one optional hook for what only the client sees, every HTTP
attempt and how each call ended. Events carry closed, secret-free data and nothing else."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Generator
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from descoped_llm_client.error import LlmProviderError, UpstreamTimeoutErrorDetail
from descoped_llm_client.types import ProviderKind, TokenUsage


class Operation(StrEnum):
    DISPATCH = "dispatch"
    DISPATCH_STREAM = "dispatch_stream"
    LIST_MODELS = "list_models"
    EMBED = "embed"
    TRANSCRIBE = "transcribe"
    GENERATE_IMAGE = "generate_image"
    GENERATE_SPEECH = "generate_speech"
    GENERATE_SPEECH_STREAM = "generate_speech_stream"
    DECIDE = "decide"


class RetrySource(StrEnum):
    RETRY_AFTER = "retry_after"
    BACKOFF = "backoff"


class CallOutcome(StrEnum):
    OK = "ok"
    ERROR = "error"
    #: A stream closed or dropped before it ended.
    ABANDONED = "abandoned"


@dataclass(frozen=True, slots=True)
class RetryWait:
    """The wait the retry policy decided on after an attempt (spec §6.2)."""

    delay_ms: int
    source: RetrySource


@dataclass(frozen=True, slots=True)
class AttemptEndEvent:
    call_id: int
    operation: Operation
    #: The profile `id`.
    provider: str
    provider_kind: ProviderKind
    #: The request's model; None for `list_models`.
    model: str | None
    attempt: int
    #: None when no response head arrived (transport error, timeout, cancellation).
    http_status: int | None
    duration_ms: int
    safe_headers: dict[str, str] = field(default_factory=dict)
    retry: RetryWait | None = None
    #: Present only when a `Limiter` is set: what this attempt waited in `acquire` (spec §6.2.5).
    queued_ms: int | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "call_id": self.call_id,
            "operation": self.operation.value,
            "provider": self.provider,
            "provider_kind": self.provider_kind.value,
            "attempt": self.attempt,
            "duration_ms": self.duration_ms,
            "safe_headers": dict(self.safe_headers),
        }
        if self.model is not None:
            out["model"] = self.model
        if self.http_status is not None:
            out["http_status"] = self.http_status
        if self.retry is not None:
            out["retry"] = {"delay_ms": self.retry.delay_ms, "source": self.retry.source.value}
        if self.queued_ms is not None:
            out["queued_ms"] = self.queued_ms
        return out


@dataclass(frozen=True, slots=True)
class CallEndEvent:
    call_id: int
    operation: Operation
    #: The profile `id`.
    provider: str
    provider_kind: ProviderKind
    #: The request's model; None for `list_models`.
    model: str | None
    outcome: CallOutcome
    duration_ms: int
    #: HTTP attempts made; 0 when the call was refused before any network call.
    attempts: int
    #: Streaming only: start of the call to the first output chunk.
    ttft_ms: int | None = None
    #: The latest usage the provider stated in the call's `2xx` answer, whatever the outcome; for
    #: `embed`, its input tokens. None for `list_models`, and when the provider stated none. The
    #: counts of a stream that did not end can be lower than those the provider bills.
    usage: TokenUsage | None = None
    #: `transcribe` only: the length of the recording, when the provider reports it.
    audio_seconds: float | None = None
    error_kind: str | None = None
    timeout_phase: str | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "call_id": self.call_id,
            "operation": self.operation.value,
            "provider": self.provider,
            "provider_kind": self.provider_kind.value,
            "outcome": self.outcome.value,
            "duration_ms": self.duration_ms,
            "attempts": self.attempts,
        }
        for key in ("model", "ttft_ms", "audio_seconds", "error_kind", "timeout_phase"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.usage is not None:
            out["usage"] = self.usage.to_dict()
        return out


@runtime_checkable
class LlmObserver(Protocol):
    """Receives attempt and call events. Both methods are synchronous, must not block, and cannot
    fail: an exception inside one is contained and never changes the call's result."""

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        """After every HTTP attempt."""

    def on_call_end(self, event: CallEndEvent) -> None:
        """Exactly once per call, after its last attempt event."""


class CallState:
    __slots__ = (
        "attempts",
        "call_id",
        "model",
        "observer",
        "operation",
        "provider",
        "provider_kind",
        "usage",
    )

    def __init__(
        self,
        observer: LlmObserver,
        call_id: int,
        operation: Operation,
        provider: str,
        provider_kind: ProviderKind,
        model: str | None,
    ) -> None:
        self.observer = observer
        self.call_id = call_id
        self.operation = operation
        self.provider = provider
        self.provider_kind = provider_kind
        self.model = model
        self.attempts = 0
        #: What the provider stated in the `2xx` answer so far.
        self.usage: TokenUsage | None = None


_CURRENT: ContextVar[CallState | None] = ContextVar("descoped_llm_client_call", default=None)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def active() -> bool:
    """True inside an observed call (so callers can skip building event data otherwise)."""
    return _CURRENT.get() is not None


def current() -> CallState | None:
    """The observed call in scope, for a stream that outlives the scope."""
    return _CURRENT.get()


@contextlib.contextmanager
def outside_call() -> Generator[None]:
    """Around a limiter's ``acquire`` or an observer's callback: a call it makes itself is no part
    of the call in scope."""
    token = _CURRENT.set(None)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def attempt_end(
    status: int | None,
    safe_headers: dict[str, str],
    duration: float,
    retry: RetryWait | None,
    queued: float | None,
) -> None:
    """Reports one finished HTTP attempt of the call in scope; a no-op outside an observed call."""
    call = _CURRENT.get()
    if call is None:
        return
    call.attempts += 1
    event = AttemptEndEvent(
        call_id=call.call_id,
        operation=call.operation,
        provider=call.provider,
        provider_kind=call.provider_kind,
        model=call.model,
        attempt=call.attempts,
        http_status=status,
        duration_ms=_ms(duration),
        safe_headers=safe_headers,
        retry=retry,
        queued_ms=None if queued is None else _ms(queued),
    )
    # `Exception` only: a native `asyncio.CancelledError` must still propagate (spec §1.7).
    with contextlib.suppress(Exception), outside_call():
        call.observer.on_attempt_end(event)


class Call:
    """One observed call: its state and clock, and how to report how it ended."""

    def __init__(
        self,
        observer: LlmObserver,
        call_id: int,
        operation: Operation,
        provider: str,
        provider_kind: ProviderKind,
        model: str | None,
    ) -> None:
        self._state = CallState(observer, call_id, operation, provider, provider_kind, model)
        self._started = time.monotonic()
        self._finished = False

    @property
    def started(self) -> float:
        return self._started

    def enter(self) -> Token[CallState | None]:
        """Makes this call current for the attempts made by the code that follows."""
        return _CURRENT.set(self._state)

    @staticmethod
    def leave(token: Token[CallState | None]) -> None:
        _CURRENT.reset(token)

    def finish(
        self,
        outcome: CallOutcome,
        error: BaseException | None = None,
        ttft: float | None = None,
        audio_seconds: float | None = None,
    ) -> None:
        """Reports the call's end; only the first report of a call is delivered."""
        if self._finished:
            return
        self._finished = True
        error_kind: str | None = None
        timeout_phase: str | None = None
        if error is not None:
            if isinstance(error, LlmProviderError):
                error_kind = error.kind
                if isinstance(error.detail, UpstreamTimeoutErrorDetail):
                    timeout_phase = error.detail.phase.value
            elif isinstance(error, asyncio.CancelledError):
                error_kind = "cancelled"
            else:
                error_kind = "internal"
        event = CallEndEvent(
            call_id=self._state.call_id,
            operation=self._state.operation,
            provider=self._state.provider,
            provider_kind=self._state.provider_kind,
            model=self._state.model,
            outcome=outcome,
            duration_ms=_ms(time.monotonic() - self._started),
            attempts=self._state.attempts,
            ttft_ms=None if ttft is None else _ms(ttft),
            usage=self._state.usage,
            audio_seconds=audio_seconds,
            error_kind=error_kind,
            timeout_phase=timeout_phase,
        )
        with contextlib.suppress(Exception):
            self._state.observer.on_call_end(event)

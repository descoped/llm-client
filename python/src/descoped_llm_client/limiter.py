"""The limiter (spec/v0.3.md §6.2.5, §6.2.6): an optional, caller-replaceable part of the attempt
loop that admits each attempt and is told its outcome. `AimdCore` is the shipped limiter's pure
state machine on a caller-given clock; `AimdLimiter` drives it with asyncio's timers."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, assert_never, runtime_checkable

from descoped_llm_client.error import (
    CancelledErrorDetail,
    CapabilityUnsupportedErrorDetail,
    ConfigurationErrorDetail,
    ContextExceededErrorDetail,
    FilteredErrorDetail,
    HttpErrorDetail,
    InternalErrorDetail,
    LlmProviderError,
    ParseErrorDetail,
    RateLimitedErrorDetail,
    RateLimitReason,
    StatusErrorDetail,
    TransientErrorDetail,
    UpstreamTimeoutErrorDetail,
)
from descoped_llm_client.observer import Operation
from descoped_llm_client.types import ProviderKind, TokenUsage, is_finite

if TYPE_CHECKING:
    from descoped_llm_client.provider import CancellationToken

DEFAULT_MIN_LIMIT: int = 2
DEFAULT_MAX_LIMIT: int = 64
#: The limit stays open until a vendor says it is busy; it does not follow a caller's `max_limit`.
DEFAULT_INITIAL_LIMIT: int = DEFAULT_MAX_LIMIT
DEFAULT_DECREASE_FACTOR: float = 0.7
DEFAULT_HINTED_DECREASE_FACTOR: float = 0.5
DEFAULT_MAX_PAUSE: float = 60.0
DEFAULT_MAX_QUEUE_WAIT: float = 60.0


@dataclass(frozen=True, slots=True)
class CallInfo:
    """The call an attempt belongs to."""

    operation: Operation
    #: The profile id.
    provider: str
    provider_kind: ProviderKind
    #: None for `list_models`.
    model: str | None = None


@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    """How an admitted attempt ended."""

    #: None when no response head arrived.
    http_status: int | None = None
    #: None when the attempt succeeded.
    error: LlmProviderError | None = None
    #: The delay hint (spec §6.2.4).
    retry_after_ms: int | None = None
    #: Response headers filtered through spec §6.3.
    safe_headers: dict[str, str] = field(default_factory=dict)
    #: Stated in the attempt's `2xx` answer, with or without an error; read as
    #: `CallEndEvent.usage` is.
    usage: TokenUsage | None = None


@runtime_checkable
class Permit(Protocol):
    """An admitted attempt's place. The egress releases it exactly once, on every path."""

    def release(self, outcome: AttemptOutcome) -> None:
        """Gives the place back with the attempt's outcome; an exception inside is ignored."""
        ...


@runtime_checkable
class Limiter(Protocol):
    """Admits each attempt. `acquire` may wait; it must raise `LlmProviderError.cancelled` at once
    when ``cancel`` fires, let a native `asyncio.CancelledError` propagate, and may refuse with
    `LlmProviderError.rate_limited(RateLimitReason.LIMITER, ...)`. One limiter may be shared by
    several providers, so implementations are safe for concurrent use."""

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        """Admits the attempt, waiting if it must."""
        ...


class AimdKey(StrEnum):
    """What `AimdCore` keys its limits on."""

    #: The profile id and the model; `list_models` uses the profile id alone.
    PROVIDER_MODEL = "provider_model"
    #: The profile id.
    PROVIDER = "provider"


def _limit(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LlmProviderError.configuration(f"AimdParams.{name} must be an integer")
    return value


def _seconds(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LlmProviderError.configuration(f"AimdParams.{name} must be a number")
    if not (is_finite(value) and value >= 0):
        raise LlmProviderError.configuration(f"AimdParams.{name} must be finite and not negative")


@dataclass(frozen=True, slots=True)
class AimdParams:
    """The parameters of `AimdCore` and `AimdLimiter` (spec §6.2.6). Durations are in seconds and
    honoured to the millisecond. Parameters outside the rules fail with `configuration`."""

    key: AimdKey = AimdKey.PROVIDER_MODEL
    initial_limit: int = DEFAULT_INITIAL_LIMIT
    min_limit: int = DEFAULT_MIN_LIMIT
    max_limit: int = DEFAULT_MAX_LIMIT
    #: Applied to a busy answer without a delay hint; in ``(0, 1)``.
    decrease_factor: float = DEFAULT_DECREASE_FACTOR
    #: Applied to a busy answer with a delay hint; in ``(0, 1)``.
    hinted_decrease_factor: float = DEFAULT_HINTED_DECREASE_FACTOR
    #: Caps the pause a delay hint sets.
    max_pause: float = DEFAULT_MAX_PAUSE
    #: The longest an attempt waits for admission.
    max_queue_wait: float = DEFAULT_MAX_QUEUE_WAIT

    def __post_init__(self) -> None:
        if not isinstance(self.key, AimdKey):
            raise LlmProviderError.configuration("AimdParams.key must be an AimdKey")
        min_limit = _limit("min_limit", self.min_limit)
        max_limit = _limit("max_limit", self.max_limit)
        initial = _limit("initial_limit", self.initial_limit)
        if min_limit < 1:
            raise LlmProviderError.configuration("AimdParams: min_limit must be at least 1")
        if max_limit < min_limit:
            raise LlmProviderError.configuration(
                "AimdParams: max_limit must not be below min_limit"
            )
        if not min_limit <= initial <= max_limit:
            raise LlmProviderError.configuration(
                "AimdParams: initial_limit must lie between min_limit and max_limit; "
                "the default does not follow a lower max_limit"
            )
        for name in ("decrease_factor", "hinted_decrease_factor"):
            factor = getattr(self, name)
            if (
                isinstance(factor, bool)
                or not isinstance(factor, (int, float))
                or not 0.0 < factor < 1.0
            ):
                raise LlmProviderError.configuration(f"AimdParams: {name} must lie in (0, 1)")
        _seconds("max_pause", self.max_pause)
        _seconds("max_queue_wait", self.max_queue_wait)


@dataclass(frozen=True, slots=True)
class AdmissionAdmitted:
    kind: Literal["admitted"] = "admitted"


@dataclass(frozen=True, slots=True)
class AdmissionQueued:
    kind: Literal["queued"] = "queued"


@dataclass(frozen=True, slots=True)
class AdmissionRefused:
    retry_after_seconds: int | None = None
    kind: Literal["refused"] = "refused"


#: The answer of `AimdCore.try_acquire`.
Admission: TypeAlias = AdmissionAdmitted | AdmissionQueued | AdmissionRefused


@dataclass(frozen=True, slots=True)
class Refusal:
    """A waiting attempt that was refused."""

    id: int
    retry_after_seconds: int | None = None


@dataclass(frozen=True, slots=True)
class Step:
    """What a `release`, `advance` or `withdraw` decided for waiting attempts, in order."""

    admitted: list[int] = field(default_factory=list)
    refused: list[Refusal] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AimdSnapshot:
    """One key's state as `AimdCore.snapshot` reports it."""

    limit: float
    in_flight: int
    waiting: int
    paused_until_ms: int | None = None


_KeyId: TypeAlias = tuple[str, str | None]


def _key_order(key: _KeyId) -> tuple[str, int, str]:
    """Ascending (profile id, model) by code point, a key without a model first."""
    provider, model = key
    return (provider, 0, "") if model is None else (provider, 1, model)


class _KeyState:
    __slots__ = ("epoch", "good", "in_flight", "limit", "paused_until_ms", "waiting")

    def __init__(self, limit: int) -> None:
        self.limit: float = float(limit)
        self.in_flight = 0
        self.good = 0
        self.paused_until_ms: int | None = None
        self.epoch = 0
        #: ``(id, queued_at_ms)`` in arrival order.
        self.waiting: deque[tuple[int, int]] = deque()

    def paused_at(self, now_ms: int) -> int | None:
        until = self.paused_until_ms
        return until if until is not None and until > now_ms else None

    def places(self) -> int:
        return math.floor(self.limit)

    def has_room(self, now_ms: int) -> bool:
        return self.paused_at(now_ms) is None and self.in_flight < self.places()

    def count_good(self, max_limit: int) -> None:
        """A good answer: when the good count reaches ``floor(limit)``, the limit grows by one, up
        to ``max_limit``, and the count restarts."""
        self.good += 1
        if self.good >= self.places():
            self.limit = min(self.limit + 1.0, float(max_limit))
            self.good = 0

    def cut(self, factor: float, min_limit: int) -> None:
        """A busy answer admitted in the current epoch: the limit shrinks by ``factor``, down to
        ``min_limit``, the good count restarts and the epoch advances."""
        self.limit = max(self.limit * factor, float(min_limit))
        self.good = 0
        self.epoch += 1

    def pause(self, until_ms: int) -> None:
        """Pauses the key until ``until_ms``; a later pause end is kept."""
        current = self.paused_until_ms
        self.paused_until_ms = until_ms if current is None else max(current, until_ms)

    def refuse_overdue(self, now_ms: int, max_queue_wait_ms: int) -> list[Refusal]:
        """Refuses each attempt that has waited ``max_queue_wait`` or longer, with the remaining
        pause rounded up to seconds; the others keep their place in arrival order."""
        until = self.paused_at(now_ms)
        retry_after_seconds = None if until is None else _ceil_seconds(until - now_ms)
        refused: list[Refusal] = []
        kept: deque[tuple[int, int]] = deque()
        for attempt_id, queued_at in self.waiting:
            if now_ms - queued_at >= max_queue_wait_ms:
                refused.append(Refusal(id=attempt_id, retry_after_seconds=retry_after_seconds))
            else:
                kept.append((attempt_id, queued_at))
        self.waiting = kept
        return refused


def _ceil_seconds(ms: int) -> int:
    return -(-ms // 1000)


def _is_busy(error: LlmProviderError) -> bool:
    """A busy answer is `rate_limited` with reason `rate`; anything else, `transient` included,
    only frees the place (spec §6.2.6): a `5xx` or overload answer reports the vendor's shared
    capacity, which this caller's concurrency does not move."""
    detail = error.detail
    match detail:
        case RateLimitedErrorDetail(reason=reason):
            match reason:
                case RateLimitReason.RATE:
                    return True
                case RateLimitReason.QUOTA | RateLimitReason.LIMITER:
                    return False
                case _:
                    assert_never(reason)
        case (
            TransientErrorDetail()
            | CancelledErrorDetail()
            | ConfigurationErrorDetail()
            | CapabilityUnsupportedErrorDetail()
            | ContextExceededErrorDetail()
            | FilteredErrorDetail()
            | UpstreamTimeoutErrorDetail()
            | StatusErrorDetail()
            | ParseErrorDetail()
            | HttpErrorDetail()
            | InternalErrorDetail()
        ):
            return False
        case _:
            assert_never(detail)


class AimdCore:
    """The additive-increase, multiplicative-decrease concurrency limit per key, as a pure state
    machine on a caller-given clock in integer milliseconds (spec §6.2.6). Not thread-safe: the
    caller serialises access."""

    def __init__(self, params: AimdParams | None = None) -> None:
        self._params = params if params is not None else AimdParams()
        if not isinstance(self._params, AimdParams):
            raise LlmProviderError.configuration("AimdCore needs AimdParams")
        self._max_pause_ms = round(self._params.max_pause * 1000)
        self._max_queue_wait_ms = round(self._params.max_queue_wait * 1000)
        self._keys: dict[_KeyId, _KeyState] = {}
        #: Admitted ids with their key and the epoch they were admitted in.
        self._admitted: dict[int, tuple[_KeyId, int]] = {}

    @property
    def params(self) -> AimdParams:
        """The parameters in use, the defaults included."""
        return self._params

    def _key_of(self, info: CallInfo) -> _KeyId:
        key = self._params.key
        match key:
            case AimdKey.PROVIDER_MODEL:
                operation = info.operation
                match operation:
                    case (
                        Operation.DISPATCH
                        | Operation.DISPATCH_STREAM
                        | Operation.EMBED
                        | Operation.TRANSCRIBE
                        | Operation.GENERATE_IMAGE
                        | Operation.GENERATE_SPEECH
                        | Operation.GENERATE_SPEECH_STREAM
                        | Operation.DECIDE
                    ):
                        return (info.provider, info.model)
                    case Operation.LIST_MODELS:
                        return (info.provider, None)
                    case _:
                        assert_never(operation)
            case AimdKey.PROVIDER:
                return (info.provider, None)
            case _:
                assert_never(key)

    def _sorted_states(self) -> list[tuple[_KeyId, _KeyState]]:
        return sorted(self._keys.items(), key=lambda item: _key_order(item[0]))

    def try_acquire(self, info: CallInfo, id: int, now_ms: int) -> Admission:
        """Admits ``id`` at once, queues it, or refuses it when the key's pause ends more than
        ``max_queue_wait`` after ``now_ms``."""
        key = self._key_of(info)
        state = self._keys.get(key)
        if state is None:
            state = _KeyState(self._params.initial_limit)
            self._keys[key] = state
        until = state.paused_at(now_ms)
        if until is not None and until - now_ms > self._max_queue_wait_ms:
            return AdmissionRefused(retry_after_seconds=_ceil_seconds(until - now_ms))
        if not state.waiting and state.has_room(now_ms):
            state.in_flight += 1
            self._admitted[id] = (key, state.epoch)
            return AdmissionAdmitted()
        state.waiting.append((id, now_ms))
        return AdmissionQueued()

    def release(self, id: int, outcome: AttemptOutcome, now_ms: int) -> Step:
        """Frees ``id``'s place and applies its outcome, then ``advance(now_ms)``. An id that is
        not admitted is ignored."""
        entry = self._admitted.pop(id, None)
        state = None if entry is None else self._keys.get(entry[0])
        if entry is None or state is None:
            return self.advance(now_ms)
        state.in_flight = max(state.in_flight - 1, 0)
        error = outcome.error
        hint = outcome.retry_after_ms
        status = outcome.http_status
        if error is None and status is not None and 200 <= status < 300:
            state.count_good(self._params.max_limit)
        elif error is not None and _is_busy(error):
            # One cut per epoch, so that a burst of answers to one overload cuts the limit once.
            if entry[1] == state.epoch:
                params = self._params
                factor = params.decrease_factor if hint is None else params.hinted_decrease_factor
                state.cut(factor, params.min_limit)
            if hint is not None:
                state.pause(now_ms + min(hint, self._max_pause_ms))
        return self.advance(now_ms)

    def advance(self, now_ms: int) -> Step:
        """Ends pauses that have ended, admits waiting attempts of each key in arrival order while
        there is room, then refuses each attempt that has waited ``max_queue_wait`` or longer.
        Each phase takes the keys in ascending (profile id, model) order by code point."""
        step = Step()
        states = self._sorted_states()
        for _, state in states:
            if state.paused_until_ms is not None and state.paused_until_ms <= now_ms:
                state.paused_until_ms = None
        for key, state in states:
            while state.waiting and state.has_room(now_ms):
                attempt_id, _ = state.waiting.popleft()
                state.in_flight += 1
                self._admitted[attempt_id] = (key, state.epoch)
                step.admitted.append(attempt_id)
        for _, state in states:
            step.refused.extend(state.refuse_overdue(now_ms, self._max_queue_wait_ms))
        return step

    def withdraw(self, id: int, now_ms: int) -> Step:
        """Removes a waiting ``id`` whose caller gave up, then ``advance(now_ms)``. An id that is
        not waiting is ignored."""
        for state in self._keys.values():
            state.waiting = deque(entry for entry in state.waiting if entry[0] != id)
        return self.advance(now_ms)

    def snapshot(self, info: CallInfo) -> AimdSnapshot:
        """The key's state; a key not seen yet reports its starting state."""
        state = self._keys.get(self._key_of(info))
        if state is None:
            return AimdSnapshot(
                limit=float(self._params.initial_limit),
                in_flight=0,
                waiting=0,
                paused_until_ms=None,
            )
        return AimdSnapshot(
            limit=state.limit,
            in_flight=state.in_flight,
            waiting=len(state.waiting),
            paused_until_ms=state.paused_until_ms,
        )


def _refused(retry_after_seconds: int | None) -> LlmProviderError:
    return LlmProviderError.rate_limited(RateLimitReason.LIMITER, retry_after_seconds)


class _Waiter:
    """A queued `acquire`: how to wake it, and the decision once one is made."""

    __slots__ = ("decision", "event", "loop")

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.event = asyncio.Event()
        self.decision: AdmissionAdmitted | AdmissionRefused | None = None

    def wake(self) -> None:
        # RuntimeError: the waiter's event loop is closed.
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self.event.set)


class AimdLimiter:
    """`AimdCore` driven by asyncio's timers on a monotonic clock that starts at construction.
    One limiter may be shared by providers on several event loops; its state is guarded by a lock.
    """

    def __init__(self, params: AimdParams | None = None) -> None:
        self._core = AimdCore(params)
        self._max_queue_wait_ms = round(self._core.params.max_queue_wait * 1000)
        self._lock = threading.Lock()
        self._waiters: dict[int, _Waiter] = {}
        self._ids = itertools.count(1)
        self._started = time.monotonic()

    @property
    def params(self) -> AimdParams:
        """The parameters in use, the defaults included."""
        return self._core.params

    def _now_ms(self) -> int:
        return math.floor((time.monotonic() - self._started) * 1000)

    def snapshot(self, info: CallInfo) -> AimdSnapshot:
        """The key's current state."""
        with self._lock:
            return self._core.snapshot(info)

    def _deliver(self, step: Step) -> None:
        """Hands decisions to waiting attempts; called with the lock held."""
        decided: list[tuple[int, AdmissionAdmitted | AdmissionRefused]] = [
            (id, AdmissionAdmitted()) for id in step.admitted
        ]
        decided.extend((r.id, AdmissionRefused(r.retry_after_seconds)) for r in step.refused)
        for id, decision in decided:
            waiter = self._waiters.get(id)
            if waiter is not None:
                waiter.decision = decision
                waiter.wake()

    def _release(self, id: int, outcome: AttemptOutcome) -> None:
        now = self._now_ms()
        with self._lock:
            self._deliver(self._core.release(id, outcome, now))
            # A hint may have set or extended a pause: waiting attempts re-read when to wake.
            if outcome.retry_after_ms is not None:
                for waiter in self._waiters.values():
                    waiter.wake()

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        attempt_id = next(self._ids)
        queued_at = self._now_ms()
        with self._lock:
            admission = self._core.try_acquire(info, attempt_id, queued_at)
            match admission:
                case AdmissionAdmitted():
                    return _AimdPermit(self, attempt_id)
                case AdmissionRefused(retry_after_seconds=seconds):
                    raise _refused(seconds)
                case AdmissionQueued():
                    waiter = _Waiter(asyncio.get_running_loop())
                    self._waiters[attempt_id] = waiter
                case _:
                    assert_never(admission)
            queue_end = queued_at + self._max_queue_wait_ms
        taken = False
        try:
            while True:
                with self._lock:
                    decision = waiter.decision
                    if decision is not None:
                        del self._waiters[attempt_id]
                        taken = True
                        return self._take(attempt_id, decision)
                    waiter.event.clear()
                    paused = self._core.snapshot(info).paused_until_ms
                    wake_ms = queue_end if paused is None else min(paused, queue_end)
                try:
                    async with asyncio.timeout(max(wake_ms - self._now_ms(), 0) / 1000):
                        await self._wait(waiter.event, cancel)
                    continue
                except TimeoutError:
                    # Cancellation wins a tie with the timeout.
                    if cancel is not None and cancel.is_cancelled:
                        raise LlmProviderError.cancelled() from None
                now = self._now_ms()
                with self._lock:
                    self._deliver(self._core.advance(now))
        finally:
            if not taken:
                self._give_up(attempt_id)

    def _take(self, attempt_id: int, decision: AdmissionAdmitted | AdmissionRefused) -> Permit:
        """The permit of a waiting attempt that was admitted; a refusal raises."""
        match decision:
            case AdmissionAdmitted():
                return _AimdPermit(self, attempt_id)
            case AdmissionRefused(retry_after_seconds=seconds):
                raise _refused(seconds)
            case _:
                assert_never(decision)

    @staticmethod
    async def _wait(event: asyncio.Event, cancel: CancellationToken | None) -> None:
        """Waits for a wake-up; cancellation wins ties."""
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()
        woken = asyncio.ensure_future(event.wait())
        waits: list[asyncio.Future[Any]] = [woken]
        if cancel is not None:
            waits.append(asyncio.ensure_future(cancel.wait()))
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiting in waits:
                waiting.cancel()
        if cancel is not None and cancel.is_cancelled:
            raise LlmProviderError.cancelled()

    def _give_up(self, id: int) -> None:
        """Withdraws a waiting attempt whose `acquire` ended without taking its decision, or
        releases as cancelled a place it was given."""
        now = self._now_ms()
        with self._lock:
            waiter = self._waiters.pop(id, None)
            decision = None if waiter is None else waiter.decision
            match decision:
                case AdmissionAdmitted():
                    step = self._core.release(
                        id, AttemptOutcome(error=LlmProviderError.cancelled()), now
                    )
                case AdmissionRefused():
                    return
                case None:
                    step = self._core.withdraw(id, now)
                case _:
                    assert_never(decision)
            self._deliver(step)


class _AimdPermit:
    __slots__ = ("_id", "_limiter")

    def __init__(self, limiter: AimdLimiter, id: int) -> None:
        self._limiter = limiter
        self._id = id

    def release(self, outcome: AttemptOutcome) -> None:
        self._limiter._release(self._id, outcome)

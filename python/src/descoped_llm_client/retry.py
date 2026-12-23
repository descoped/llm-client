"""The retry policy (spec/v0.3.md §6.2.2, §6.2.3): a caller-replaceable part of the attempt loop
that decides whether a failed attempt is tried again and after how long. It sees only typed,
vendor-neutral data: the adapter has already read the vendor's error and delay hint."""

from __future__ import annotations

import math
import random as _random
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias, assert_never, runtime_checkable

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
from descoped_llm_client.limiter import CallInfo
from descoped_llm_client.observer import Operation, RetrySource
from descoped_llm_client.types import ProviderKind, is_finite

DEFAULT_MAX_RETRIES: int = 6
DEFAULT_BACKOFF_BASE: float = 0.5
DEFAULT_BACKOFF_CEILING: float = 8.0
DEFAULT_MAX_RETRY_AFTER: float = 60.0
DEFAULT_MAX_ELAPSED: float = 120.0
DEFAULT_BUDGET_CAPACITY: int = 500
DEFAULT_BUDGET_RETRY_COST: int = 5
DEFAULT_BUDGET_SUCCESS_CREDIT: int = 1


@dataclass(frozen=True, slots=True)
class RetryContext:
    """What a policy sees of one failed attempt."""

    operation: Operation
    #: The profile id.
    provider: str
    provider_kind: ProviderKind
    #: None for `list_models`.
    model: str | None
    #: 1-based number of the attempt that failed.
    attempt: int
    #: Since the call started, waits included.
    elapsed_ms: int
    #: Exactly what the call raises if the policy stops.
    error: LlmProviderError
    #: The attempt's delay hint (spec §6.2.4), uncapped.
    retry_after_ms: int | None = None


@dataclass(frozen=True, slots=True)
class RetryDecisionStop:
    """End the call with the attempt's error."""

    kind: Literal["stop"] = "stop"


@dataclass(frozen=True, slots=True)
class RetryDecisionRetry:
    """Wait `delay_ms`, then try again. A delay that is not an `int >= 0` ends the call with
    `LlmProviderError.internal` (spec §6.2.2)."""

    delay_ms: int
    source: RetrySource
    kind: Literal["retry"] = "retry"


RetryDecision: TypeAlias = RetryDecisionStop | RetryDecisionRetry


@runtime_checkable
class RetryPolicy(Protocol):
    """Decides whether a failed attempt is retried. `decide` is synchronous, must not block, and
    may be called concurrently from many calls. An exception inside it is contained and counts as
    a stop. An answer whose ``x-should-retry`` header is ``false`` ends the call without asking
    the policy (spec §6.2.1).

    A policy may also define ``on_success(self, info: CallInfo) -> None`` (spec §6.2.2): the
    egress calls it once for each attempt that gets a `2xx` response head, whatever follows it,
    so a policy can keep state across calls, such as `ResilientRetry`'s retry budget. It is
    synchronous, must not block, and may be called concurrently; an exception inside it is
    contained and ignored. It is not a member of this protocol, so a policy that keeps no such
    state leaves it out and is still a `RetryPolicy`; leaving it out is the same as defining one
    that does nothing.
    """

    def decide(self, context: RetryContext) -> RetryDecision:
        """The decision for one failed attempt."""
        ...


def _count(policy: str, name: str, value: object) -> int:
    """An integer `>= 0`; a bool is not one."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LlmProviderError.configuration(f"{policy}.{name} must be an integer >= 0")
    return value


def _duration(policy: str, name: str, value: object) -> int:
    """A finite, non-negative duration in seconds, honoured to the millisecond."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LlmProviderError.configuration(f"{policy}.{name} must be a number")
    if not (is_finite(value) and value >= 0):
        raise LlmProviderError.configuration(f"{policy}.{name} must be finite and not negative")
    return round(value * 1000)


class _RetryParams:
    """The parameters both shipped retrying policies share (spec §6.2.3)."""

    __slots__ = (
        "backoff_base_ms",
        "backoff_ceiling_ms",
        "max_retries",
        "max_retry_after_ms",
        "random",
    )

    def __init__(
        self,
        policy: str,
        max_retries: int,
        backoff_base: float,
        backoff_ceiling: float,
        max_retry_after: float,
        random: Callable[[], float],
    ) -> None:
        self.max_retries = _count(policy, "max_retries", max_retries)
        self.backoff_base_ms = _duration(policy, "backoff_base", backoff_base)
        self.backoff_ceiling_ms = _duration(policy, "backoff_ceiling", backoff_ceiling)
        self.max_retry_after_ms = _duration(policy, "max_retry_after", max_retry_after)
        if self.backoff_ceiling_ms < self.backoff_base_ms:
            raise LlmProviderError.configuration(
                f"{policy}.backoff_ceiling must not be below backoff_base"
            )
        if not callable(random):
            raise LlmProviderError.configuration(f"{policy}.random must be callable")
        self.random = random

    def delay(self, context: RetryContext) -> RetryDecisionRetry | None:
        """Steps 2 and 3 of spec §6.2.3: the attempt budget, then the delay."""
        if context.attempt > self.max_retries:
            return None
        if context.retry_after_ms is not None:
            if context.retry_after_ms > self.max_retry_after_ms:
                return None
            return RetryDecisionRetry(context.retry_after_ms, RetrySource.RETRY_AFTER)
        return RetryDecisionRetry(self._equal_jitter(context.attempt), RetrySource.BACKOFF)

    def _equal_jitter(self, attempt: int) -> int:
        """`cap = min(base * 2^(attempt - 1), ceiling)`, `delay = floor(cap / 2 + r * cap / 2)`."""
        exponent = min(max(attempt - 1, 0), 1023)
        base = float(self.backoff_base_ms)
        ceiling = float(self.backoff_ceiling_ms)
        cap = min(base * 2.0**exponent, ceiling)
        r = self.random()
        if not (isinstance(r, (int, float)) and 0.0 <= r < 1.0):
            r = 0.0
        return math.floor(cap / 2.0 + r * cap / 2.0)


def _budgeted(error: LlmProviderError) -> bool:
    """Whether a `ResilientRetry` retry of this error takes from the retry budget: `transient`
    and `http` do; a `429` rate limit does not."""
    detail = error.detail
    match detail:
        case TransientErrorDetail() | HttpErrorDetail():
            return True
        case (
            RateLimitedErrorDetail()
            | CancelledErrorDetail()
            | ConfigurationErrorDetail()
            | CapabilityUnsupportedErrorDetail()
            | ContextExceededErrorDetail()
            | FilteredErrorDetail()
            | UpstreamTimeoutErrorDetail()
            | StatusErrorDetail()
            | ParseErrorDetail()
            | InternalErrorDetail()
        ):
            return False
        case _:
            assert_never(detail)


def _retried_by(error: LlmProviderError, *, resilient: bool) -> bool:
    """Whether a shipped retrying policy retries this error: `rate_limited` with reason `rate`
    always; `transient` and `http` only when resilient."""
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
        case TransientErrorDetail() | HttpErrorDetail():
            return resilient
        case (
            CancelledErrorDetail()
            | ConfigurationErrorDetail()
            | CapabilityUnsupportedErrorDetail()
            | ContextExceededErrorDetail()
            | FilteredErrorDetail()
            | UpstreamTimeoutErrorDetail()
            | StatusErrorDetail()
            | ParseErrorDetail()
            | InternalErrorDetail()
        ):
            return False
        case _:
            assert_never(detail)


class _SharedParams:
    """Reads back the parameters both shipped retrying policies share. A duration is the one
    honoured, to the millisecond."""

    __slots__ = ("_params",)
    _params: _RetryParams

    @property
    def max_retries(self) -> int:
        return self._params.max_retries

    @property
    def backoff_base(self) -> float:
        return self._params.backoff_base_ms / 1000

    @property
    def backoff_ceiling(self) -> float:
        return self._params.backoff_ceiling_ms / 1000

    @property
    def max_retry_after(self) -> float:
        return self._params.max_retry_after_ms / 1000

    @property
    def random(self) -> Callable[[], float]:
        return self._params.random


class RateLimitRetry(_SharedParams):
    """The default policy: retries `rate_limited` with reason `rate` only.

    Durations are in seconds and honoured to the millisecond. ``random`` returns a number in
    ``[0, 1)``; it is a parameter so that tests can fix it.
    """

    __slots__ = ()

    def __init__(
        self,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_ceiling: float = DEFAULT_BACKOFF_CEILING,
        max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
        random: Callable[[], float] = _random.random,
    ) -> None:
        self._params = _RetryParams(
            "RateLimitRetry", max_retries, backoff_base, backoff_ceiling, max_retry_after, random
        )

    def decide(self, context: RetryContext) -> RetryDecision:
        if not _retried_by(context.error, resilient=False):
            return RetryDecisionStop()
        decision = self._params.delay(context)
        return RetryDecisionStop() if decision is None else decision

    def on_success(self, info: CallInfo) -> None:
        """Keeps no state across calls: does nothing."""
        del info


class _RetryBudget:
    """The tokens of `ResilientRetry`'s retry budget (spec §6.2.3), shared by every call that uses
    one policy instance. A lock makes take and credit atomic, also across threads and event
    loops, so concurrent decisions never take more than the budget holds."""

    __slots__ = ("_lock", "_tokens", "capacity", "retry_cost", "success_credit")

    def __init__(self, capacity: int, retry_cost: int, success_credit: int) -> None:
        self.capacity = _count("ResilientRetry", "budget_capacity", capacity)
        self.retry_cost = _count("ResilientRetry", "budget_retry_cost", retry_cost)
        self.success_credit = _count("ResilientRetry", "budget_success_credit", success_credit)
        self._tokens = self.capacity
        self._lock = threading.Lock()

    @property
    def tokens(self) -> int:
        with self._lock:
            return self._tokens

    def try_take(self) -> bool:
        """Takes `retry_cost` tokens if there are that many; a cost of 0 turns the budget off."""
        if self.retry_cost == 0:
            return True
        with self._lock:
            if self._tokens < self.retry_cost:
                return False
            self._tokens -= self.retry_cost
            return True

    def credit(self) -> None:
        """Adds `success_credit` tokens, up to `capacity`."""
        with self._lock:
            self._tokens = min(self._tokens + self.success_credit, self.capacity)


class ResilientRetry(_SharedParams):
    """Retries `rate_limited` with reason `rate`, `transient` and `http`, within `max_elapsed`.

    The retries of `transient` and `http` are paid from a retry budget (spec §6.2.3): it starts
    at ``budget_capacity`` tokens, each such retry takes ``budget_retry_cost`` (the decision stops
    when fewer remain), and each `on_success` adds ``budget_success_credit`` up to
    ``budget_capacity``; a `429` rate retry takes nothing, and ``budget_retry_cost = 0`` turns the
    budget off. The budget belongs to the instance and is shared by every call and provider that
    uses it. The three are integers ``>= 0``; otherwise construction fails with `configuration`.
    """

    __slots__ = ("_budget", "_max_elapsed_ms")

    def __init__(
        self,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_ceiling: float = DEFAULT_BACKOFF_CEILING,
        max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
        max_elapsed: float = DEFAULT_MAX_ELAPSED,
        random: Callable[[], float] = _random.random,
        budget_capacity: int = DEFAULT_BUDGET_CAPACITY,
        budget_retry_cost: int = DEFAULT_BUDGET_RETRY_COST,
        budget_success_credit: int = DEFAULT_BUDGET_SUCCESS_CREDIT,
    ) -> None:
        self._params = _RetryParams(
            "ResilientRetry", max_retries, backoff_base, backoff_ceiling, max_retry_after, random
        )
        self._max_elapsed_ms = _duration("ResilientRetry", "max_elapsed", max_elapsed)
        self._budget = _RetryBudget(budget_capacity, budget_retry_cost, budget_success_credit)

    @property
    def max_elapsed(self) -> float:
        return self._max_elapsed_ms / 1000

    @property
    def budget_capacity(self) -> int:
        return self._budget.capacity

    @property
    def budget_retry_cost(self) -> int:
        return self._budget.retry_cost

    @property
    def budget_success_credit(self) -> int:
        return self._budget.success_credit

    @property
    def budget_tokens(self) -> int:
        """The tokens the retry budget holds now."""
        return self._budget.tokens

    def decide(self, context: RetryContext) -> RetryDecision:
        if not _retried_by(context.error, resilient=True):
            return RetryDecisionStop()
        decision = self._params.delay(context)
        if decision is None or context.elapsed_ms + decision.delay_ms > self._max_elapsed_ms:
            return RetryDecisionStop()
        if _budgeted(context.error) and not self._budget.try_take():
            return RetryDecisionStop()
        return decision

    def on_success(self, info: CallInfo) -> None:
        """Adds `budget_success_credit` tokens to the retry budget, up to `budget_capacity`."""
        del info
        self._budget.credit()


class NoRetry:
    """Never retries: for a caller that paces its own calls."""

    __slots__ = ()

    def decide(self, context: RetryContext) -> RetryDecision:
        del context
        return RetryDecisionStop()

    def on_success(self, info: CallInfo) -> None:
        """Keeps no state across calls: does nothing."""
        del info

"""The retry policy (spec/v0.1.md §6.2.2, §6.2.3): a caller-replaceable part of the attempt loop
that decides whether a failed attempt is tried again and after how long. It sees only typed,
vendor-neutral data: the adapter has already read the vendor's error and delay hint."""

from __future__ import annotations

import math
import random as _random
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
from descoped_llm_client.observer import Operation, RetrySource
from descoped_llm_client.types import ProviderKind

DEFAULT_MAX_RETRIES: int = 6
DEFAULT_BACKOFF_BASE: float = 0.5
DEFAULT_BACKOFF_CEILING: float = 8.0
DEFAULT_MAX_RETRY_AFTER: float = 60.0
DEFAULT_MAX_ELAPSED: float = 120.0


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
    a stop."""

    def decide(self, context: RetryContext) -> RetryDecision:
        """The decision for one failed attempt."""
        ...


def _duration(policy: str, name: str, value: object) -> int:
    """A finite, non-negative duration in seconds, honoured to the millisecond."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LlmProviderError.configuration(f"{policy}.{name} must be a number")
    if not (math.isfinite(value) and value >= 0):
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
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise LlmProviderError.configuration(f"{policy}.max_retries must be an integer >= 0")
        self.max_retries = max_retries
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
            return RetryDecisionRetry(
                min(context.retry_after_ms, self.max_retry_after_ms), RetrySource.RETRY_AFTER
            )
        return RetryDecisionRetry(self._equal_jitter(context.attempt), RetrySource.BACKOFF)

    def _equal_jitter(self, attempt: int) -> int:
        """`cap = min(base * 2^(attempt - 1), ceiling)`, `delay = floor(cap / 2 + r * cap / 2)`."""
        exponent = min(max(attempt - 1, 0), 1023)
        base = float(self.backoff_base_ms)
        ceiling = float(self.backoff_ceiling_ms)
        cap = 0.0 if base == 0.0 else min(base * 2.0**exponent, ceiling)
        r = self.random()
        if not (isinstance(r, (int, float)) and 0.0 <= r < 1.0):
            r = 0.0
        return math.floor(cap / 2.0 + r * cap / 2.0)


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


class RateLimitRetry:
    """The default policy: retries `rate_limited` with reason `rate` only.

    Durations are in seconds and honoured to the millisecond. ``random`` returns a number in
    ``[0, 1)``; it is a parameter so that tests can fix it.
    """

    __slots__ = ("_params",)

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


class ResilientRetry:
    """Retries `rate_limited` with reason `rate`, `transient` and `http`, within `max_elapsed`."""

    __slots__ = ("_max_elapsed_ms", "_params")

    def __init__(
        self,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_ceiling: float = DEFAULT_BACKOFF_CEILING,
        max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
        max_elapsed: float = DEFAULT_MAX_ELAPSED,
        random: Callable[[], float] = _random.random,
    ) -> None:
        self._params = _RetryParams(
            "ResilientRetry", max_retries, backoff_base, backoff_ceiling, max_retry_after, random
        )
        self._max_elapsed_ms = _duration("ResilientRetry", "max_elapsed", max_elapsed)

    def decide(self, context: RetryContext) -> RetryDecision:
        if not _retried_by(context.error, resilient=True):
            return RetryDecisionStop()
        decision = self._params.delay(context)
        if decision is None or context.elapsed_ms + decision.delay_ms > self._max_elapsed_ms:
            return RetryDecisionStop()
        return decision


class NoRetry:
    """Never retries: for a caller that paces its own calls."""

    __slots__ = ()

    def decide(self, context: RetryContext) -> RetryDecision:
        del context
        return RetryDecisionStop()

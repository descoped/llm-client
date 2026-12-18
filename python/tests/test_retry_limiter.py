"""The retry policy and limiter paths the TCK does not reach (spec/v0.1.md §6.2): containment of a
raising policy or limiter, an invalid decision, transport-error retries, deadlines and cancellation
around admission, permit release on a closed stream, and `AimdLimiter`'s queue under asyncio's
timers."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import httpx
import pytest

from descoped_llm_client import (
    AimdLimiter,
    AimdParams,
    AttemptEndEvent,
    AttemptOutcome,
    CallEndEvent,
    CallInfo,
    CancellationToken,
    ClientOptions,
    LlmProvider,
    LlmProviderError,
    LlmRequest,
    Message,
    Operation,
    Permit,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RateLimitedErrorDetail,
    RateLimitReason,
    ResilientRetry,
    RetryContext,
    RetryDecision,
    RetryDecisionRetry,
    RetrySource,
    UpstreamTimeoutErrorDetail,
    UpstreamTimeoutPhase,
    create_provider,
)
from descoped_llm_client.egress import HttpEgress, PermitGuard, StreamHead


class _Attempts:
    def __init__(self) -> None:
        self.events: list[AttemptEndEvent] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.events.append(event)

    def on_call_end(self, event: CallEndEvent) -> None:
        pass


def _unreachable_provider(options: ClientOptions) -> LlmProvider:
    """A provider whose every attempt fails as a transport error: nothing listens on port 1."""
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id="loopback", kind=ProviderKind.OPENAI_COMPATIBLE, base_url="http://127.0.0.1:1"
        )
    )
    return create_provider(profile, None, options)


def _request() -> LlmRequest:
    return LlmRequest(model="m", messages=(Message.user("ping"),), max_tokens=16)


async def _dispatch_observed(
    **options: Any,
) -> tuple[LlmProviderError | None, list[AttemptEndEvent]]:
    observer = _Attempts()
    provider = _unreachable_provider(ClientOptions(observer=observer, **options))
    try:
        await provider.dispatch(_request())
    except LlmProviderError as err:
        return err, observer.events
    finally:
        await provider.aclose()
    return None, observer.events


class _Raising:
    def decide(self, context: RetryContext) -> RetryDecision:
        raise RuntimeError("policy fails")


class _Returns:
    def __init__(self, decision: Any) -> None:
        self._decision = decision

    def decide(self, context: RetryContext) -> RetryDecision:
        return self._decision


async def test_a_raising_policy_stops_with_the_attempts_error() -> None:
    err, attempts = await _dispatch_observed(retry_policy=_Raising())
    assert err is not None and err.kind == "http", err
    assert len(attempts) == 1
    assert attempts[0].retry is None


@pytest.mark.parametrize(
    "decision",
    [
        RetryDecisionRetry(delay_ms=cast("Any", 1.5), source=RetrySource.BACKOFF),
        RetryDecisionRetry(delay_ms=-1, source=RetrySource.BACKOFF),
        RetryDecisionRetry(delay_ms=True, source=RetrySource.BACKOFF),
        RetryDecisionRetry(delay_ms=0, source=cast("Any", "backoff")),
        None,
        "stop",
    ],
)
async def test_an_invalid_decision_ends_as_internal(decision: Any) -> None:
    err, attempts = await _dispatch_observed(retry_policy=_Returns(decision))
    assert err is not None and err.kind == "internal", err
    assert len(attempts) == 1
    assert attempts[0].retry is None


async def test_resilient_retry_retries_a_transport_error_before_any_head() -> None:
    policy = ResilientRetry(max_retries=2, backoff_base=0, backoff_ceiling=0)
    err, attempts = await _dispatch_observed(retry_policy=policy)
    assert err is not None and err.kind == "http", err
    assert len(attempts) == 3
    assert all(a.retry is not None for a in attempts[:2])
    assert attempts[2].retry is None


class _Refusing:
    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        raise LlmProviderError.rate_limited(RateLimitReason.LIMITER, 2)


class _RaisingLimiter:
    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        raise RuntimeError("limiter fails")


async def test_a_limiter_refusal_ends_the_call_without_an_attempt() -> None:
    err, attempts = await _dispatch_observed(limiter=_Refusing())
    assert err is not None
    assert err.detail == RateLimitedErrorDetail(
        reason=RateLimitReason.LIMITER, retry_after_seconds=2
    )
    assert attempts == []


async def test_a_raising_limiter_ends_the_call_as_internal() -> None:
    err, attempts = await _dispatch_observed(limiter=_RaisingLimiter())
    assert err is not None and err.kind == "internal", err
    assert attempts == []


def _call(model: str = "m") -> CallInfo:
    return CallInfo(
        operation=Operation.DISPATCH, provider="p", provider_kind=ProviderKind.OPENAI, model=model
    )


def _loopback_call() -> CallInfo:
    return CallInfo(
        operation=Operation.DISPATCH,
        provider="loopback",
        provider_kind=ProviderKind.OPENAI_COMPATIBLE,
        model="m",
    )


async def test_an_admitted_attempt_reports_its_queue_time_and_releases_its_place() -> None:
    limiter = AimdLimiter()
    err, attempts = await _dispatch_observed(limiter=limiter)
    assert err is not None and err.kind == "http", err
    assert len(attempts) == 1
    assert attempts[0].queued_ms is not None
    assert limiter.snapshot(_loopback_call()).in_flight == 0


def _one_place(max_queue_wait: float) -> AimdLimiter:
    return AimdLimiter(AimdParams(initial_limit=1, max_queue_wait=max_queue_wait))


async def test_a_waiting_attempt_is_admitted_when_a_place_is_released() -> None:
    limiter = _one_place(5.0)
    first = await limiter.acquire(_call(), None)
    waiter = asyncio.create_task(limiter.acquire(_call(), None))
    await asyncio.sleep(0.02)
    assert limiter.snapshot(_call()).waiting == 1
    first.release(AttemptOutcome(http_status=200))
    second = await waiter
    assert limiter.snapshot(_call()).in_flight == 1
    second.release(AttemptOutcome(http_status=200))
    assert limiter.snapshot(_call()).in_flight == 0


async def test_a_waiting_attempt_is_refused_after_max_queue_wait() -> None:
    limiter = _one_place(0.05)
    held = await limiter.acquire(_call(), None)
    with pytest.raises(LlmProviderError) as info:
        await limiter.acquire(_call(), None)
    assert info.value.detail == RateLimitedErrorDetail(
        reason=RateLimitReason.LIMITER, retry_after_seconds=None
    )
    assert limiter.snapshot(_call()).waiting == 0
    held.release(AttemptOutcome(http_status=200))


async def test_a_cancelled_or_dropped_waiter_leaves_the_queue() -> None:
    limiter = _one_place(5.0)
    held = await limiter.acquire(_call(), None)

    token = CancellationToken()
    cancelled = asyncio.create_task(limiter.acquire(_call(), token))
    await asyncio.sleep(0.02)
    token.cancel()
    with pytest.raises(LlmProviderError) as info:
        await cancelled
    assert info.value.kind == "cancelled"
    assert limiter.snapshot(_call()).waiting == 0

    # Native task cancellation withdraws it too, and propagates as asyncio cancellation.
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.02):
            await limiter.acquire(_call(), None)
    assert limiter.snapshot(_call()).waiting == 0

    held.release(AttemptOutcome(http_status=200))
    snapshot = limiter.snapshot(_call())
    assert (snapshot.in_flight, snapshot.waiting) == (0, 0)


async def test_the_unary_deadline_bounds_admission() -> None:
    limiter = _one_place(60.0)
    held = await limiter.acquire(_loopback_call(), None)
    err, attempts = await _dispatch_observed(limiter=limiter, unary_deadline=0.05)
    assert err is not None
    assert err.detail == UpstreamTimeoutErrorDetail(phase=UpstreamTimeoutPhase.REQUEST_DEADLINE)
    assert attempts == []
    assert limiter.snapshot(_loopback_call()).waiting == 0
    held.release(AttemptOutcome(http_status=200))


async def test_native_cancellation_while_waiting_for_admission_withdraws() -> None:
    limiter = _one_place(60.0)
    held = await limiter.acquire(_loopback_call(), None)
    provider = _unreachable_provider(ClientOptions(limiter=limiter))
    try:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await provider.dispatch(_request())
    finally:
        await provider.aclose()
    assert limiter.snapshot(_loopback_call()).waiting == 0
    held.release(AttemptOutcome(http_status=200))


class _RecordingPermit:
    def __init__(self) -> None:
        self.outcomes: list[AttemptOutcome] = []

    def release(self, outcome: AttemptOutcome) -> None:
        self.outcomes.append(outcome)


async def test_a_stream_closed_before_it_ended_releases_as_cancelled_with_its_status() -> None:
    permit = _RecordingPermit()
    guard = PermitGuard(permit)
    guard.head(200, httpx.Headers({"x-request-id": "r-1", "authorization": "secret"}))
    resp = httpx.Response(status_code=200, content=b'data: {"ok":true}\n\n')
    profile = ProviderProfile.create(ProviderProfileParams(id="p", kind=ProviderKind.OPENAI))
    egress = HttpEgress(ClientOptions(), profile)
    try:
        stream = egress.iter_sse_stream(StreamHead(resp, guard), [], None, lambda _ev: [])
        await stream.aclose()
        await stream.aclose()
    finally:
        await egress.aclose()
    assert len(permit.outcomes) == 1
    outcome = permit.outcomes[0]
    assert outcome.http_status == 200
    assert outcome.error is not None and outcome.error.kind == "cancelled"
    assert outcome.safe_headers == {"x-request-id": "r-1"}
    assert outcome.usage is None


async def test_a_permit_guard_dropped_unreleased_releases_as_cancelled() -> None:
    permit = _RecordingPermit()
    guard = PermitGuard(permit)
    del guard
    await asyncio.sleep(0)
    assert len(permit.outcomes) == 1
    error = permit.outcomes[0].error
    assert error is not None and error.kind == "cancelled"


async def test_a_raising_permit_release_is_contained() -> None:
    class _Raises:
        def release(self, outcome: AttemptOutcome) -> None:
            raise RuntimeError("release fails")

    guard = PermitGuard(_Raises())
    guard.release(None)
    guard.release(None)


@pytest.mark.parametrize("r", [float("nan"), 1.0, -0.5, float("inf")])
def test_random_outside_the_unit_interval_is_taken_as_zero(r: float) -> None:
    from descoped_llm_client import RateLimitRetry, RetryDecisionRetry

    context = RetryContext(
        operation=Operation.DISPATCH,
        provider="p",
        provider_kind=ProviderKind.OPENAI,
        model="m",
        attempt=1,
        elapsed_ms=0,
        error=LlmProviderError.rate_limited(RateLimitReason.RATE),
    )
    decision = RateLimitRetry(random=lambda: r).decide(context)
    assert decision == RetryDecisionRetry(delay_ms=250, source=RetrySource.BACKOFF)

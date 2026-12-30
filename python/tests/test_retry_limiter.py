"""The retry policy and limiter paths the TCK does not reach (spec/v0.3.md §6.2): containment of a
raising policy or limiter, an invalid decision, transport-error retries, deadlines and cancellation
around admission, permit release on a closed stream, and `AimdLimiter`'s queue under asyncio's
timers."""

from __future__ import annotations

import asyncio
import contextvars
import time
from typing import Any, cast

import httpx
import pytest

from descoped_llm_client import (
    AimdCore,
    AimdLimiter,
    AimdParams,
    AttemptEndEvent,
    AttemptOutcome,
    CallEndEvent,
    CallInfo,
    CancellationToken,
    Chat,
    ClientOptions,
    LlmProviderError,
    LlmRequest,
    Mcp,
    McpServer,
    Message,
    OauthBearerCredential,
    Operation,
    Permit,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    RateLimitedErrorDetail,
    RateLimitReason,
    RateLimitRetry,
    ResilientRetry,
    RetryContext,
    RetryDecision,
    RetryDecisionRetry,
    RetrySource,
    StreamingChunk,
    UpstreamTimeoutErrorDetail,
    UpstreamTimeoutPhase,
    anthropic,
    collect_stream,
    create_provider,
    gemini,
    openai,
    openai_compatible,
    parse_delay_hint,
)
from descoped_llm_client.egress import HttpEgress, PermitGuard, StreamHead
from descoped_llm_client.sse import SseEvent


class _NoChunks:
    def translate(self, ev: SseEvent) -> list[StreamingChunk]:
        return []

    def usage(self) -> None:
        return None


def _chat(provider: Provider) -> Chat:
    """The provider's chat, which every adapter gives out."""
    chat = provider.chat()
    assert chat is not None
    return chat


class _Attempts:
    def __init__(self) -> None:
        self.events: list[AttemptEndEvent] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.events.append(event)

    def on_call_end(self, event: CallEndEvent) -> None:
        pass


def _unreachable_provider(options: ClientOptions) -> Provider:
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
        await _chat(provider).dispatch(_request())
    except LlmProviderError as err:
        return err, observer.events
    finally:
        await provider.aclose()
    return None, observer.events


class _ContextObserver:
    def __init__(self, request_id: contextvars.ContextVar[str]) -> None:
        self._request_id = request_id
        self.seen: list[str] = []

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        self.seen.append(self._request_id.get("none"))

    def on_call_end(self, event: CallEndEvent) -> None:
        self.seen.append(self._request_id.get("none"))


async def test_the_observer_sees_the_callers_context() -> None:
    answers = [
        b"HTTP/1.1 429 Too Many Requests\r\nretry-after-ms: 1\r\ncontent-length: 0\r\n"
        b"connection: close\r\n\r\n",
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
        b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n",
    ]

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        await reader.readexactly(int(head.split("content-length:")[1].split("\r\n")[0]))
        writer.write(answers.pop(0))
        await writer.drain()
        writer.close()

    request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id")
    observer = _ContextObserver(request_id)
    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        options = ClientOptions(observer=observer)
        async with openai_compatible(f"http://127.0.0.1:{port}", options=options) as provider:
            request_id.set("req-7")
            await collect_stream(await _chat(provider).dispatch_stream(_request()), lambda _: None)
    assert observer.seen == ["req-7", "req-7", "req-7"]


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
    assert err is not None
    assert err.kind == "http", err
    assert len(attempts) == 1
    assert attempts[0].retry is None


class _Async:
    async def decide(self, context: RetryContext) -> RetryDecision:
        return RetryDecisionRetry(delay_ms=0, source=RetrySource.BACKOFF)


async def test_an_async_policy_ends_as_internal() -> None:
    # Python's own warning names the mistake, so the client does not silence it. The coroutine
    # `decide` returned is dropped, and so warns, before the call returns.
    policy = cast("Any", _Async())
    with pytest.warns(RuntimeWarning, match="never awaited"):
        err, attempts = await _dispatch_observed(retry_policy=policy)
    assert err is not None
    assert err.kind == "internal", err
    assert len(attempts) == 1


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
    assert err is not None
    assert err.kind == "internal", err
    assert len(attempts) == 1
    assert attempts[0].retry is None


async def test_resilient_retry_retries_a_transport_error_before_any_head() -> None:
    policy = ResilientRetry(max_retries=2, backoff_base=0, backoff_ceiling=0)
    err, attempts = await _dispatch_observed(retry_policy=policy)
    assert err is not None
    assert err.kind == "http", err
    assert len(attempts) == 3
    assert all(a.retry is not None for a in attempts[:2])
    assert attempts[2].retry is None


class _Refusing:
    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        raise LlmProviderError.rate_limited(RateLimitReason.LIMITER, 2)


class _RaisingLimiter:
    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        raise RuntimeError("limiter fails")


class _FreePermit:
    def release(self, outcome: AttemptOutcome) -> None:
        pass


class _CallingLimiter:
    """Makes a call of its own before it admits, as one that asks another service does."""

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        async with _unreachable_provider(ClientOptions()) as inner:
            chat, request = _chat(inner), _request()
            with pytest.raises(LlmProviderError):
                await chat.dispatch(request)
        return _FreePermit()


async def test_a_call_of_a_limiter_is_no_attempt_of_the_call_it_admits() -> None:
    _, attempts = await _dispatch_observed(limiter=_CallingLimiter())
    assert len(attempts) == 1


class _CallingObserver(_Attempts):
    """Starts a call of its own, once, when an attempt ends."""

    def __init__(self) -> None:
        super().__init__()
        self.own: asyncio.Task[None] | None = None

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        super().on_attempt_end(event)
        if self.own is None:
            self.own = asyncio.create_task(self._call())

    async def _call(self) -> None:
        async with _unreachable_provider(ClientOptions()) as inner:
            chat, request = _chat(inner), _request()
            with pytest.raises(LlmProviderError):
                await chat.dispatch(request)


async def test_a_call_of_an_observer_is_no_attempt_of_the_call_it_reports() -> None:
    observer = _CallingObserver()
    async with _unreachable_provider(ClientOptions(observer=observer)) as provider:
        chat, request = _chat(provider), _request()
        with pytest.raises(LlmProviderError):
            await chat.dispatch(request)
    assert observer.own is not None
    await observer.own
    assert len(observer.events) == 1


async def test_a_limiter_refusal_ends_the_call_without_an_attempt() -> None:
    err, attempts = await _dispatch_observed(limiter=_Refusing())
    assert err is not None
    assert err.detail == RateLimitedErrorDetail(
        reason=RateLimitReason.LIMITER, retry_after_seconds=2
    )
    assert attempts == []


async def test_a_raising_limiter_ends_the_call_as_internal() -> None:
    err, attempts = await _dispatch_observed(limiter=_RaisingLimiter())
    assert err is not None
    assert err.kind == "internal", err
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
    assert err is not None
    assert err.kind == "http", err
    assert len(attempts) == 1
    assert attempts[0].queued_ms is not None
    assert limiter.snapshot(_loopback_call()).in_flight == 0


def _one_place(max_queue_wait: float) -> AimdLimiter:
    return AimdLimiter(AimdParams(initial_limit=1, min_limit=1, max_queue_wait=max_queue_wait))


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
    call = _call()
    with pytest.raises(LlmProviderError) as info:
        await limiter.acquire(call, None)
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
    acquiring = limiter.acquire(_call(), None)
    deadline = asyncio.timeout(0.02)
    with pytest.raises(TimeoutError):
        async with deadline:
            await acquiring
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
        dispatching = _chat(provider).dispatch(_request())
        deadline = asyncio.timeout(0.05)
        with pytest.raises(TimeoutError):
            async with deadline:
                await dispatching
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
    egress = HttpEgress(ClientOptions(), profile, None)
    try:
        head = StreamHead(resp, guard, egress._enter(None))
        stream = egress.iter_sse_stream(head, [], None, _NoChunks())
        await stream.aclose()
        await stream.aclose()
    finally:
        await egress.aclose()
    assert len(permit.outcomes) == 1
    outcome = permit.outcomes[0]
    assert outcome.http_status == 200
    assert outcome.error is not None
    assert outcome.error.kind == "cancelled"
    assert outcome.safe_headers == {"x-request-id": "r-1"}
    assert outcome.usage is None


async def test_a_permit_guard_dropped_unreleased_releases_as_cancelled() -> None:
    permit = _RecordingPermit()
    guard = PermitGuard(permit)
    del guard
    await asyncio.sleep(0)
    assert len(permit.outcomes) == 1
    error = permit.outcomes[0].error
    assert error is not None
    assert error.kind == "cancelled"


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


_CHAT_COMPLETION = (
    b'{"id":"c-1","object":"chat.completion","model":"m","choices":[{"index":0,'
    b'"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}],'
    b'"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}'
)


async def _dispatch_to_a_2xx_server(policy: Any, observer: Any = None) -> str:
    """Dispatches once to a loopback server that answers `200` with a chat completion."""

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":", 1)[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length:")
        )
        await reader.readexactly(length)
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\n"
            b"content-length: " + str(len(_CHAT_COMPLETION)).encode() + b"\r\n\r\n"
        )
        writer.write(_CHAT_COMPLETION)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    profile = ProviderProfile.create(
        ProviderProfileParams(
            id="loopback",
            kind=ProviderKind.OPENAI_COMPATIBLE,
            base_url=f"http://127.0.0.1:{port}",
        )
    )
    provider = create_provider(profile, None, ClientOptions(retry_policy=policy, observer=observer))
    try:
        return (await _chat(provider).dispatch(_request())).text
    finally:
        await provider.aclose()
        server.close()
        await server.wait_closed()


class _RaisingOnSuccess:
    def __init__(self) -> None:
        self.successes: list[CallInfo] = []

    def decide(self, context: RetryContext) -> RetryDecision:
        raise AssertionError("no attempt fails")

    def on_success(self, info: CallInfo) -> None:
        self.successes.append(info)
        raise RuntimeError("on_success fails")


async def test_a_raising_on_success_is_contained() -> None:
    policy = _RaisingOnSuccess()
    assert await _dispatch_to_a_2xx_server(policy) == "pong"
    assert policy.successes == [_loopback_call()]


class _CancelledOnSuccess(_RaisingOnSuccess):
    def on_success(self, info: CallInfo) -> None:
        raise asyncio.CancelledError


async def test_a_cancellation_in_on_success_closes_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # It propagates (spec §1.7): the response is closed and its attempt is reported once.
    closed: list[int] = []
    aclose = httpx.Response.aclose

    async def recording(self: httpx.Response) -> None:
        closed.append(self.status_code)
        await aclose(self)

    monkeypatch.setattr(httpx.Response, "aclose", recording)
    observer = _Attempts()
    policy = _CancelledOnSuccess()
    with pytest.raises(asyncio.CancelledError):
        await _dispatch_to_a_2xx_server(policy, observer)
    assert closed == [200]
    assert [event.http_status for event in observer.events] == [200]


async def test_a_policy_without_on_success_is_still_a_retry_policy() -> None:
    # `on_success` is optional (spec §6.2.2): `_Raising` defines `decide` only.
    assert await _dispatch_to_a_2xx_server(_Raising()) == "pong"


class _AsyncOnSuccess:
    def decide(self, context: RetryContext) -> RetryDecision:
        raise AssertionError("never called")

    async def on_success(self, info: CallInfo) -> None:
        del info


class _OnSuccessNotCallable:
    on_success = None

    def decide(self, context: RetryContext) -> RetryDecision:
        raise AssertionError("never called")


@pytest.mark.parametrize("policy", [_AsyncOnSuccess(), _OnSuccessNotCallable()])
def test_client_options_refuse_an_unusable_on_success(policy: object) -> None:
    # An async `on_success` would never run and a non-callable one would be skipped: both are
    # refused before any provider exists (spec §6.2.2: `on_success` is synchronous).
    with pytest.raises(LlmProviderError) as raised:
        ClientOptions(retry_policy=cast(Any, policy))
    assert raised.value.kind == "configuration"


async def test_a_success_refills_the_resilient_budget() -> None:
    policy = ResilientRetry(budget_capacity=10, budget_retry_cost=5)
    context = RetryContext(
        operation=Operation.DISPATCH,
        provider="p",
        provider_kind=ProviderKind.OPENAI,
        model="m",
        attempt=1,
        elapsed_ms=0,
        error=LlmProviderError.transient(status=503, detail=""),
    )
    assert isinstance(policy.decide(context), RetryDecisionRetry)
    assert policy.budget_tokens == 5
    assert await _dispatch_to_a_2xx_server(policy) == "pong"
    assert policy.budget_tokens == 6


def test_the_resilient_budget_is_never_overdrawn_across_threads() -> None:
    import threading

    policy = ResilientRetry(budget_capacity=500, budget_retry_cost=5, budget_success_credit=0)
    context = RetryContext(
        operation=Operation.DISPATCH,
        provider="p",
        provider_kind=ProviderKind.OPENAI,
        model="m",
        attempt=1,
        elapsed_ms=0,
        error=LlmProviderError.http(""),
    )
    retried: list[int] = []

    def decide_many() -> None:
        n = sum(isinstance(policy.decide(context), RetryDecisionRetry) for _ in range(100))
        retried.append(n)

    threads = [threading.Thread(target=decide_many) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(retried) == 100
    assert policy.budget_tokens == 0


@pytest.mark.parametrize(
    "budget",
    [
        {"budget_capacity": -1},
        {"budget_retry_cost": True},
        {"budget_success_credit": 1.0},
    ],
)
def test_a_resilient_budget_parameter_that_is_not_an_integer_ge_zero_is_refused(
    budget: dict[str, Any],
) -> None:
    with pytest.raises(LlmProviderError) as info:
        ResilientRetry(**budget)
    assert info.value.kind == "configuration"


def test_the_default_limiter_starts_at_max_limit() -> None:
    assert AimdLimiter().snapshot(_call()).limit == 64.0


async def test_a_waiting_attempt_is_admitted_when_a_pause_set_while_it_waits_ends() -> None:
    limiter = AimdLimiter(AimdParams(initial_limit=1, min_limit=1, max_queue_wait=3.0))
    held = await limiter.acquire(_loopback_call(), None)
    waiter = asyncio.create_task(limiter.acquire(_loopback_call(), None))
    await asyncio.sleep(0.02)
    assert limiter.snapshot(_loopback_call()).waiting == 1
    started = time.monotonic()
    held.release(
        AttemptOutcome(
            http_status=429,
            error=LlmProviderError.rate_limited(RateLimitReason.RATE, 1),
            retry_after_ms=200,
        )
    )
    await waiter
    assert 0.19 <= time.monotonic() - started < 1.5


# spec §2.5, step 12: ``provider_options`` that cannot be merged into the body are refused
# pre-flight, before any attempt is admitted, so a limiter that would refuse is never asked. An MCP
# server in the request changes nothing.


class _CountingRefusal:
    def __init__(self) -> None:
        self.acquired = 0

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        self.acquired += 1
        raise LlmProviderError.rate_limited(RateLimitReason.LIMITER)


_CLOSED = "http://127.0.0.1:1"


@pytest.mark.parametrize(
    ("kind", "field"),
    [("openai", "model"), ("anthropic", "model"), ("gemini", "contents"), ("compat", "model")],
)
async def test_a_provider_options_refusal_comes_before_admission(kind: str, field: str) -> None:
    limiter = _CountingRefusal()
    options = ClientOptions(limiter=limiter)
    provider = {
        "openai": lambda: openai("sk-test", base_url=_CLOSED, options=options),
        "anthropic": lambda: anthropic("sk-ant-test", base_url=_CLOSED, options=options),
        "gemini": lambda: gemini("key", base_url=_CLOSED, options=options),
        "compat": lambda: openai_compatible(_CLOSED, options=options),
    }[kind]()
    server = McpServer(
        name="docs",
        url="https://mcp.example.com/mcp",
        authorization=OauthBearerCredential("mcp-token"),
    )
    tools = [()] if kind == "compat" else [(), (Mcp(servers=(server,)),)]
    async with provider:
        for provider_tools in tools:
            req = LlmRequest(
                model="m",
                messages=[Message.user("hi")],
                max_tokens=16,
                provider_options={field: "taken"},
                provider_tools=provider_tools,
            )
            chat = _chat(provider)
            with pytest.raises(LlmProviderError) as unary:
                await chat.dispatch(req)
            assert unary.value.kind == "configuration"
            with pytest.raises(LlmProviderError) as streamed:
                async for _ in await chat.dispatch_stream(req):
                    pass
            assert streamed.value.kind == "configuration"
    assert limiter.acquired == 0


@pytest.mark.parametrize(
    ("date", "expected_ms"),
    [
        ("Mon, 06 Nov 1994 08:49:37 GMT", 7000),
        ("Sunday, 06-Nov-94 08:49:37 GMT", 7000),
        ("Sun Nov  6 08:49:37 1994", 7000),
        ("Thu, 31 Nov 1994 08:49:37 GMT", None),
        ("Mon, 29 Feb 2100 08:49:37 GMT", None),
        ("Sun, 00 Nov 1994 08:49:37 GMT", None),
        ("Sun, 06 Nov 1994 24:00:00 GMT", None),
        ("Sun, 06 Nov 1994 08:60:37 GMT", None),
        ("Sun, 06 Nov 1994 08:49:61 GMT", None),
        ("Mon, 06 Nov 1899 08:49:37 GMT", None),
        ("sun, 06 Nov 1994 08:49:37 GMT", None),
        ("Sun, 06 nov 1994 08:49:37 GMT", None),
        ("Sun, 06 Nov 1994 08:49:37 gmt", None),
        ("Sun, 06 Nov 1994 08:49:37.5 GMT", None),
        ("Sunday, 06 Nov 1994 08:49:37 GMT", None),
        ("Sun, 06-Nov-94 08:49:37 GMT", None),
        ("Sun Nov 6 08:49:37 1994", None),
    ],
)
def test_an_http_date_is_read_by_its_date_and_strictly(date: str, expected_ms: int | None) -> None:
    """What the shared cases leave out of the HTTP-date rule, the same rows in every language."""
    assert parse_delay_hint({"retry-after": date}, 784111770.0) == expected_ms


async def test_call_ids_count_from_one_for_each_provider() -> None:
    """Spec §6.5: a second provider on the same observer starts at 1 again."""
    observer = _Attempts()
    for _ in range(2):
        async with _unreachable_provider(ClientOptions(observer=observer)) as provider:
            chat, request = _chat(provider), _request()
            for _ in range(2):
                with pytest.raises(LlmProviderError):
                    await chat.dispatch(request)
    assert [event.call_id for event in observer.events] == [1, 2, 1, 2]


async def test_a_cancelled_retry_keeps_the_tokens_it_took() -> None:
    """Spec §6.2.3: the retry never runs, because the call is cancelled in its wait."""
    policy = ResilientRetry(
        backoff_base=3600,
        backoff_ceiling=3600,
        max_elapsed=36000,
        budget_capacity=10,
        budget_retry_cost=4,
    )
    options = ClientOptions(retry_policy=policy, unary_deadline=36000)
    async with _unreachable_provider(options) as provider:
        cancel = CancellationToken()
        call = asyncio.create_task(_chat(provider).dispatch(_request(), cancel))
        while policy.budget_tokens == 10:
            await asyncio.sleep(0.005)
        cancel.cancel()
        with pytest.raises(LlmProviderError) as info:
            await call
    assert info.value.kind == "cancelled"
    assert policy.budget_tokens == 6


def test_a_rate_limit_prints_the_text_of_the_provider() -> None:
    with_text = LlmProviderError.rate_limited(RateLimitReason.QUOTA, None, "Insufficient credits")
    assert str(with_text) == "rate limited (quota): Insufficient credits"
    assert (
        str(LlmProviderError.rate_limited(RateLimitReason.LIMITER, 2)) == "rate limited (limiter)"
    )


def test_the_parameters_of_a_policy_and_a_limiter_are_read_back() -> None:
    def draw() -> float:
        return 0.25

    shared: dict[str, Any] = {
        "max_retries": 2,
        "backoff_base": 0.1,
        "backoff_ceiling": 1.0,
        "max_retry_after": 30.0,
        "random": draw,
    }
    resilient: dict[str, Any] = {
        "max_elapsed": 20.0,
        "budget_capacity": 50,
        "budget_retry_cost": 10,
        "budget_success_credit": 2,
    }
    rate_limit = RateLimitRetry(**shared)
    assert {name: getattr(rate_limit, name) for name in shared} == shared
    policy = ResilientRetry(**shared, **resilient)
    assert {name: getattr(policy, name) for name in shared | resilient} == shared | resilient
    params = AimdParams(initial_limit=3)
    assert AimdCore(params).params == params
    assert AimdLimiter(params).params == params
    assert AimdLimiter().params == AimdParams()

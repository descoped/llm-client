from __future__ import annotations

import asyncio
import contextlib
import math
import re
import ssl
import threading
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import TYPE_CHECKING, Any, Generic, NoReturn, Protocol, Self, TypeVar, assert_never

import httpx

from descoped_llm_client._redact import Secrets
from descoped_llm_client.error import _PROVIDER_CLOSED, LlmProviderError, UpstreamTimeoutPhase
from descoped_llm_client.limiter import AttemptOutcome, CallInfo, Limiter, Permit
from descoped_llm_client.observer import (
    Operation,
    RetrySource,
    RetryWait,
    active,
    attempt_end,
    current,
    outside_call,
)
from descoped_llm_client.provider import CancellationToken, ClientOptions, SpeechStream
from descoped_llm_client.retry import (
    RetryContext,
    RetryDecision,
    RetryDecisionRetry,
    RetryDecisionStop,
)
from descoped_llm_client.sse import SseEvent, SseParseError, SseParser
from descoped_llm_client.tls import verification
from descoped_llm_client.trace_context import trace_headers
from descoped_llm_client.types import (
    CodeExecution,
    FileSearch,
    LlmRequest,
    Mcp,
    ProviderKind,
    ProviderTool,
    SpeechChunk,
    StreamingChunk,
    TokenUsage,
    ToolSearch,
    WebFetch,
    WebSearch,
    _loads_strict_json,
)

if TYPE_CHECKING:
    from descoped_llm_client.credential import ProviderCredential
    from descoped_llm_client.profile import ProviderProfile

MAX_ERROR_BODY_BYTES: int = 1_048_576

# Largest unary response body that is buffered (spec §6.1); a larger one fails closed as `parse`.
MAX_RESPONSE_BODY_BYTES: int = 33_554_432

# The limit of an `embed` answer, whose content is data: the vectors of one full OpenAI call are
# 118 MiB as JSON numbers.
MAX_DATA_RESPONSE_BODY_BYTES: int = 268_435_456

_SAFE_EXACT_HEADERS: frozenset[str] = frozenset(
    {
        "retry-after",
        "retry-after-ms",
        "request-id",
        "anthropic-request-id",
        "x-request-id",
        "x-typesafe-request-id",
    }
)
_SAFE_PREFIX_HEADERS: tuple[str, ...] = ("x-ratelimit", "anthropic-ratelimit")
# A value is reported verbatim only if every character is visible ASCII or HTAB (spec §6.3).
_SAFE_VALUE = re.compile(r"[\x20-\x7e\t]*")

T = TypeVar("T")
C = TypeVar("C")
C_co = TypeVar("C_co", covariant=True)


async def _drain_and_discard(
    work_task: asyncio.Task[T],
    on_discard: Callable[[T], Awaitable[None]] | None,
) -> None:
    if not work_task.done():
        work_task.cancel()
    # asyncio.wait never raises work_task's own outcome, but a cancel aimed at the caller while it
    # waits here still propagates (catching CancelledError around `await work_task` would turn it
    # into LlmProviderError.cancelled).
    await asyncio.wait((work_task,))
    if work_task.cancelled() or work_task.exception() is not None:
        return
    result = work_task.result()
    if on_discard is not None:
        with contextlib.suppress(Exception):
            await on_discard(result)


async def _drain_token_tasks(token_tasks: list[asyncio.Task[None]]) -> None:
    for task in token_tasks:
        task.cancel()
    # asyncio.wait never raises a task's own cancellation, but a cancel aimed at the caller
    # while it waits here still propagates (suppressing CancelledError would swallow it).
    await asyncio.wait(token_tasks)


def _ended(
    cancel: CancellationToken | None, closing: CancellationToken | None
) -> LlmProviderError | None:
    """Why a wait ends: the caller cancelled, which wins, or the provider is closed."""
    if cancel is not None and cancel.is_cancelled:
        return LlmProviderError.cancelled()
    if closing is not None and closing.is_cancelled:
        return LlmProviderError.configuration(_PROVIDER_CLOSED)
    return None


def _raise_if_cancelled(cancel: CancellationToken | None) -> None:
    if cancel is not None and cancel.is_cancelled:
        raise LlmProviderError.cancelled()


async def cancel_or(
    cancel: CancellationToken | None,
    coro: Coroutine[Any, Any, T],
    *,
    on_discard: Callable[[T], Awaitable[None]] | None = None,
    closing: CancellationToken | None = None,
) -> T:
    """Biased cancellation race: cooperative CancellationToken wins same-poll ties. A wait before
    a request is sent also races ``closing``, the close of its provider, which ends it as
    ``configuration``.

    Cooperative cancellation via ``CancellationToken`` raises ``LlmProviderError.cancelled()``.
    Native ``asyncio.CancelledError`` cancels and drains in-flight work, invokes ``on_discard``
    if a resource was produced on the same tick, and re-raises ``asyncio.CancelledError``
    verbatim so ``asyncio.timeout``, ``asyncio.wait_for``, and ``asyncio.TaskGroup`` operate
    per Python 3.11+ structured concurrency rules (spec/v0.3.md §1.7).
    """
    ended = _ended(cancel, closing)
    if ended is not None:
        coro.close()
        raise ended

    tokens = [token for token in (cancel, closing) if token is not None]
    if not tokens:
        return await coro

    work_task: asyncio.Task[T] = asyncio.create_task(coro)
    token_tasks: list[asyncio.Task[None]] = [asyncio.create_task(t.wait()) for t in tokens]
    try:
        await asyncio.wait({work_task, *token_tasks}, return_when=asyncio.FIRST_COMPLETED)
        ended = _ended(cancel, closing)
        if ended is not None:
            await _drain_and_discard(work_task, on_discard)
            await _drain_token_tasks(token_tasks)
            raise ended

        await _drain_token_tasks(token_tasks)
        return work_task.result()
    except asyncio.CancelledError:
        await _drain_and_discard(work_task, on_discard)
        await _drain_token_tasks(token_tasks)
        raise


_U64_MAX: int = 2**64 - 1


def _parse_unsigned(value: str) -> int | None:
    """An unsigned decimal integer, trimmed of ASCII space and tab only; past 64 bits saturates."""
    trimmed = value.strip(" \t")
    if not trimmed or not all("0" <= ch <= "9" for ch in trimmed):
        return None
    # int() refuses very long strings, and more than 20 significant digits exceeds 64 bits.
    significant = trimmed.lstrip("0")
    if len(significant) > 20:
        return _U64_MAX
    return min(int(significant or "0"), _U64_MAX)


def _first_header(headers: httpx.Headers | Mapping[str, str], name: str) -> str | None:
    if isinstance(headers, httpx.Headers):
        values = headers.get_list(name)
        return values[0] if values else None
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_DAY_NAME = "(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_LONG_DAY_NAME = "(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day"
_MONTH = f"(?P<month>{'|'.join(_MONTHS)})"
_DAY = "(?P<day>[0-9]{2})"
_YEAR = "(?P<year>[0-9]{4})"
_TIME = "(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
# The three forms of an RFC 9110 HTTP-date (section 5.6.7): IMF-fixdate, RFC 850 and asctime. The
# standard library's reader takes every RFC 5322 mail date, with zones and comments HTTP has not.
_HTTP_DATE_FORMS = (
    re.compile(f"{_DAY_NAME}, {_DAY} {_MONTH} {_YEAR} {_TIME} GMT"),
    re.compile(f"{_LONG_DAY_NAME}, {_DAY}-{_MONTH}-(?P<year>[0-9]{{2}}) {_TIME} GMT"),
    re.compile(f"{_DAY_NAME} {_MONTH} (?P<day>[ 0-9][0-9]) {_TIME} {_YEAR}"),
)


def _parse_http_date(value: str, now_epoch_s: float) -> datetime | None:
    """An HTTP-date. The day name is not compared with the date (spec/v0.3.md §6.2.4)."""
    date = next((m for form in _HTTP_DATE_FORMS if (m := form.fullmatch(value))), None)
    if date is None:
        return None
    year, second = int(date["year"]), int(date["second"])
    if len(date["year"]) == 2:
        latest = datetime.fromtimestamp(now_epoch_s, UTC).year + 50
        year = latest - (latest - year) % 100
    if year < 1900 or second > 60:
        return None
    month, day = _MONTHS.index(date["month"]) + 1, int(date["day"])
    try:
        start = datetime(year, month, day, int(date["hour"]), int(date["minute"]), tzinfo=UTC)
        return start + timedelta(seconds=second)
    except (OverflowError, ValueError):
        return None


def parse_delay_hint(headers: httpx.Headers | Mapping[str, str], now_epoch_s: float) -> int | None:
    """The delay hint of a non-2xx response in whole milliseconds, uncapped (spec/v0.3.md §6.2.4).

    A valid ``retry-after-ms`` wins over ``Retry-After`` (delta-seconds or an RFC 9110 HTTP-date,
    where a past date is a ``0`` ms hint). Anything else is no hint.
    """
    raw_ms = _first_header(headers, "retry-after-ms")
    if raw_ms is not None:
        ms = _parse_unsigned(raw_ms)
        if ms is not None:
            return ms
    value = _first_header(headers, "retry-after")
    if value is None:
        return None
    seconds = _parse_unsigned(value)
    if seconds is not None:
        return min(seconds * 1000, _U64_MAX)
    date = _parse_http_date(value.strip(" \t"), now_epoch_s)
    if date is None:
        return None
    return max(0, math.floor((date.timestamp() - now_epoch_s) * 1000))


_GEMINI_QUOTA_FAILURE = "type.googleapis.com/google.rpc.QuotaFailure"
_GEMINI_RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo"
# The `limit_source`s of an OpenRouter 429 whose limit resets at the next full minute.
_OPENROUTER_MINUTE_LIMITS = ("openrouter_free_tier_per_minute", "openrouter_new_account")
# The largest protobuf `Duration`, in seconds.
_MAX_PROTO_DURATION_SECONDS = 315_576_000_000
_ASCII_DIGITS = frozenset("0123456789")


def _google_details(body: object, type_url: str) -> list[dict[str, Any]]:
    """The entries of a Google error body's ``error.details[]`` with this ``@type``."""
    err = body.get("error") if isinstance(body, dict) else None
    details = err.get("details") if isinstance(err, dict) else None
    if not isinstance(details, list):
        return []
    return [d for d in details if isinstance(d, dict) and d.get("@type") == type_url]


def gemini_quota(body: object) -> bool:
    """A Gemini ``429`` is a quota when a ``QuotaFailure`` violation names the daily quota
    (``quotaId`` containing ``PerDay``) or a quota of ``"0"`` for the model on the caller's tier
    (spec/v0.3.md §6.2.4). The message text is never matched."""
    for detail in _google_details(body, _GEMINI_QUOTA_FAILURE):
        violations = detail.get("violations")
        if not isinstance(violations, list):
            continue
        for v in violations:
            if not isinstance(v, dict):
                continue
            quota_id = v.get("quotaId")
            if (isinstance(quota_id, str) and "PerDay" in quota_id) or v.get("quotaValue") == "0":
                return True
    return False


def _parse_proto_duration_ms(text: str) -> int | None:
    """A protobuf JSON duration (``"39s"``, ``"39.844676573s"``) in whole milliseconds, rounded
    up: whole seconds in ASCII digits, an optional ``.`` and one to nine digits, then ``s``; at
    most the protobuf range. Anything else is None."""
    if not text.endswith("s"):
        return None
    whole, dot, fraction = text[:-1].partition(".")
    if not whole or not set(whole) <= _ASCII_DIGITS:
        return None
    # More than 12 significant digits exceeds the protobuf range (and int() refuses very long
    # strings).
    significant = whole.lstrip("0")
    if len(significant) > 12:
        return None
    seconds = int(significant or "0")
    if seconds > _MAX_PROTO_DURATION_SECONDS:
        return None
    nanos = 0
    if dot:
        if not 1 <= len(fraction) <= 9 or not set(fraction) <= _ASCII_DIGITS:
            return None
        nanos = int(fraction.ljust(9, "0"))
    return seconds * 1000 + -(-nanos // 1_000_000)


def parse_proto_seconds(value: object) -> float | None:
    """The seconds of a protobuf JSON duration, as written."""
    if not isinstance(value, str) or _parse_proto_duration_ms(value) is None:
        return None
    return float(value[:-1])


def body_delay_hint(kind: ProviderKind, body: bytes, now_epoch_s: float) -> int | None:
    """The delay hint a ``429``'s body gives when its headers give none, in whole milliseconds
    (spec/v0.3.md §6.2.4): a Gemini ``RetryInfo.retryDelay`` on a rate limit, rounded up, or the
    time until a per-minute limit of OpenRouter resets. Everything else gives None."""
    match kind:
        case ProviderKind.GEMINI:
            return _gemini_delay_hint(body)
        case ProviderKind.OPENROUTER:
            return _openrouter_delay_hint(body, now_epoch_s)
        case (
            ProviderKind.OPENAI
            | ProviderKind.OPENAI_COMPATIBLE
            | ProviderKind.ANTHROPIC
            | ProviderKind.SYSTEM_ONE
        ):
            return None
        case _:
            assert_never(kind)


def _gemini_delay_hint(body: bytes) -> int | None:
    """The ``RetryInfo.retryDelay`` of a Gemini rate limit, rounded up; a quota gives none."""
    try:
        parsed: object = _loads_strict_json(body)
    except (ValueError, RecursionError):
        return None
    if gemini_quota(parsed):
        return None
    retry_info = _google_details(parsed, _GEMINI_RETRY_INFO)
    if not retry_info:
        return None
    delay = retry_info[0].get("retryDelay")
    return _parse_proto_duration_ms(delay) if isinstance(delay, str) else None


def _openrouter_delay_hint(body: bytes, now_epoch_s: float) -> int | None:
    """The time until a per-minute limit of OpenRouter resets, from
    ``error.metadata.headers.X-RateLimit-Reset``."""
    try:
        value: object = _loads_strict_json(body)
    except (ValueError, RecursionError):
        return None
    for key in ("error", "metadata"):
        value = value.get(key) if isinstance(value, dict) else None
    if not isinstance(value, dict):
        return None
    headers = value.get("headers")
    reset = headers.get("X-RateLimit-Reset") if isinstance(headers, dict) else None
    if value.get("limit_source") not in _OPENROUTER_MINUTE_LIMITS or not isinstance(reset, str):
        return None
    reset_ms = _parse_unsigned(reset)
    wait = 0 if reset_ms is None else reset_ms - int(now_epoch_s * 1000)
    return wait if wait > 0 else None


def ceil_seconds(ms: int) -> int:
    """A delay hint rounded up to whole seconds, as ``rate_limited.retry_after_seconds``."""
    return -(-ms // 1000)


def capture_safe_headers(
    headers: httpx.Headers | Mapping[str, str],
) -> dict[str, str]:
    """Extract only the safe diagnostic header allowlist (spec/v0.3.md §6.3)."""
    items = headers.multi_items() if isinstance(headers, httpx.Headers) else headers.items()
    grouped: dict[str, list[str]] = {}
    for name, value in items:
        lower = name.lower()
        if lower in _SAFE_EXACT_HEADERS or lower.startswith(_SAFE_PREFIX_HEADERS):
            grouped.setdefault(lower, []).append(value)
    safe: dict[str, str] = {}
    for lower, values in grouped.items():
        joined = ", ".join(values)
        safe[lower] = joined if _SAFE_VALUE.fullmatch(joined) else "<non-ascii>"
    return safe


def _is_content_encoded(headers: httpx.Headers) -> bool:
    """Whether a response names a content coding other than ``identity``. The body of such a
    response is never read: ``identity`` was requested, and a small compressed body can hold any
    amount of data (spec §6.1)."""
    return any(
        coding.strip() and coding.strip().lower() != "identity"
        for value in headers.get_list("content-encoding")
        for coding in value.split(",")
    )


def _other_loop() -> LlmProviderError:
    return LlmProviderError.configuration(
        "a provider and its streams belong to the event loop of the provider's first call: "
        "create a provider in each event loop"
    )


async def _close_on(
    loop: asyncio.AbstractEventLoop | None, close: Callable[[], Coroutine[Any, Any, None]]
) -> None:
    """Runs ``close`` on ``loop``, which owns the connections it closes. From another loop it is
    handed over and not awaited; a loop that no longer runs leaves nothing that could fail the
    caller."""
    if loop is None or loop is asyncio.get_running_loop():
        await close()
    elif loop.is_running():
        _hand_over(loop, close)
    else:
        with contextlib.suppress(Exception):
            await close()


def _hand_over(
    loop: asyncio.AbstractEventLoop, close: Callable[[], Coroutine[Any, Any, None]]
) -> None:
    closing = close()
    try:
        asyncio.run_coroutine_threadsafe(closing, loop)
    except RuntimeError:  # it was closed just now
        closing.close()


def _mcp_credentials(tool: ProviderTool) -> list[ProviderCredential]:
    """The ``authorization`` of each MCP server of ``tool`` that has one."""
    match tool:
        case Mcp(servers=servers):
            return [s.authorization for s in servers if s.authorization is not None]
        case WebSearch() | WebFetch() | CodeExecution() | FileSearch() | ToolSearch():
            return []
        case _:
            assert_never(tool)


#: Reads the usage in the JSON object of a `2xx` answer, as an event and a limiter get it.
ReadUsage = Callable[[dict[str, Any]], TokenUsage | None]


def _no_usage(_answer: dict[str, Any]) -> None:
    return None


def _usage_in(body: bytes, read_usage: ReadUsage) -> TokenUsage | None:
    """The usage in the body of a `2xx` answer that failed; None when the body is not JSON."""
    try:
        answer = _loads_strict_json(body)
    except (ValueError, RecursionError):
        return None
    return read_usage(answer) if isinstance(answer, dict) else None


@dataclass(frozen=True, slots=True)
class CallSpec:
    """The call an egress request belongs to: what the retry policy and the limiter are told."""

    operation: Operation
    model: str | None
    #: `time.monotonic()` when the call started; every `list_models` page shares it.
    started: float
    #: The credentials the call sends beside the provider's own: those of the request's MCP
    #: servers.
    mcp_credentials: tuple[ProviderCredential, ...] = ()
    #: Reads the usage of a unary answer that failed (spec §6.5).
    read_usage: ReadUsage = _no_usage

    @classmethod
    def dispatch(cls, request: LlmRequest, read_usage: ReadUsage) -> CallSpec:
        return cls._chat(Operation.DISPATCH, request, read_usage)

    @classmethod
    def dispatch_stream(cls, request: LlmRequest) -> CallSpec:
        return cls._chat(Operation.DISPATCH_STREAM, request, _no_usage)

    @classmethod
    def _chat(cls, operation: Operation, request: LlmRequest, read_usage: ReadUsage) -> CallSpec:
        credentials = tuple(c for t in request.provider_tools for c in _mcp_credentials(t))
        return cls(operation, request.model, time.monotonic(), credentials, read_usage)

    @classmethod
    def list_models(cls) -> CallSpec:
        return cls(Operation.LIST_MODELS, None, time.monotonic())

    @classmethod
    def embed(cls, model: str, read_usage: ReadUsage) -> CallSpec:
        return cls(Operation.EMBED, model, time.monotonic(), read_usage=read_usage)

    @classmethod
    def transcribe(cls, model: str, read_usage: ReadUsage) -> CallSpec:
        return cls(Operation.TRANSCRIBE, model, time.monotonic(), read_usage=read_usage)

    @classmethod
    def generate_image(cls, model: str, read_usage: ReadUsage) -> CallSpec:
        return cls(Operation.GENERATE_IMAGE, model, time.monotonic(), read_usage=read_usage)

    @classmethod
    def generate_speech(cls, model: str, read_usage: ReadUsage) -> CallSpec:
        return cls(Operation.GENERATE_SPEECH, model, time.monotonic(), read_usage=read_usage)

    @classmethod
    def generate_speech_stream(cls, model: str) -> CallSpec:
        return cls(Operation.GENERATE_SPEECH_STREAM, model, time.monotonic())

    @classmethod
    def decide(cls, model: str, read_usage: ReadUsage) -> CallSpec:
        return cls(Operation.DECIDE, model, time.monotonic(), read_usage=read_usage)

    @property
    def body_limit(self) -> int:
        """The most bytes a `2xx` body of this call may have (spec §6.1)."""
        operation = self.operation
        match operation:
            case (
                Operation.DISPATCH
                | Operation.DISPATCH_STREAM
                | Operation.LIST_MODELS
                | Operation.TRANSCRIBE
                | Operation.DECIDE
            ):
                return MAX_RESPONSE_BODY_BYTES
            case (
                Operation.EMBED
                | Operation.GENERATE_IMAGE
                | Operation.GENERATE_SPEECH
                | Operation.GENERATE_SPEECH_STREAM
            ):
                return MAX_DATA_RESPONSE_BODY_BYTES
            case _:
                assert_never(operation)


@dataclass(frozen=True, slots=True)
class ErrorResponse:
    """A non-2xx response as an adapter's classifier sees it: the adapter owns the vendor's error
    format and the `429` reason; the egress has already read the delay hint (the headers', else a
    `429`'s body's, spec §6.2.4)."""

    status: int
    body: bytes
    retry_after_ms: int | None
    kind: ProviderKind
    #: Whether it is an error object after a `2xx` head, read as an answer with the status it gives.
    after_head: bool = False


def _outcome_error(exc: BaseException) -> LlmProviderError:
    """The error a permit is released with when an attempt ends by an exception."""
    if isinstance(exc, LlmProviderError):
        return exc
    if isinstance(exc, Exception):
        return LlmProviderError.internal(f"attempt failed: {type(exc).__name__}")
    # asyncio.CancelledError, GeneratorExit: the caller went away.
    return LlmProviderError.cancelled()


def _release(permit: Permit, outcome: AttemptOutcome) -> None:
    # A failing `release` is contained and ignored (spec §6.2.5).
    with contextlib.suppress(Exception):
        permit.release(outcome)


async def _discard_permit(permit: Permit) -> None:
    """A permit granted on the same tick as a cancellation is given back as cancelled."""
    _release(permit, AttemptOutcome(error=LlmProviderError.cancelled()))


class PermitGuard:
    """An admitted attempt's permit (spec §6.2.5). It is released exactly once: explicitly with
    the attempt's outcome, or, when garbage collected first, with `cancelled`. The usage the
    attempt's answer states goes to the permit and to the observed call alike."""

    __slots__ = ("_call", "_headers", "_loop", "_permit", "_status", "_usage")

    def __init__(self, permit: Permit | None) -> None:
        self._permit = permit
        self._call = current()
        self._usage: TokenUsage | None = None
        self._status: int | None = None
        self._headers: dict[str, str] = {}
        self._loop = asyncio.get_running_loop() if permit is not None else None

    def head(self, status: int, headers: httpx.Headers) -> None:
        """The attempt's response head arrived."""
        if self._permit is not None:
            self._status = status
            self._headers = capture_safe_headers(headers)

    def stated(self, usage: TokenUsage | None) -> None:
        """Notes the counts the answer has stated so far, without the ``vendor``; None when it has
        stated none."""
        if usage is None:
            return
        usage = replace(usage, vendor={})
        self._usage = usage
        if self._call is not None:
            self._call.usage = usage

    def release(self, error: LlmProviderError | None, retry_after_ms: int | None = None) -> None:
        permit = self._permit
        if permit is None:
            return
        self._permit = None
        _release(
            permit,
            AttemptOutcome(
                http_status=self._status,
                error=error,
                retry_after_ms=retry_after_ms,
                safe_headers=self._headers,
                usage=self._usage,
            ),
        )

    def __del__(self) -> None:
        permit = self._permit
        if permit is None:
            return
        self._permit = None
        outcome = AttemptOutcome(
            http_status=self._status,
            error=LlmProviderError.cancelled(),
            safe_headers=self._headers,
            usage=self._usage,
        )
        # Released on the loop, not inside the garbage collector, which may run while the
        # limiter's own lock is held.
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_release, permit, outcome)
                return
        _release(permit, outcome)


@dataclass(frozen=True, slots=True)
class _Exchange:
    """What one attempt's send got back (spec §6.2.1, steps 2 and 3): a response with a `2xx`
    head, or the attempt's error with its delay hint; the status when a head arrived."""

    outcome: httpx.Response | LlmProviderError
    duration: float
    status: int | None = None
    safe_headers: dict[str, str] = field(default_factory=dict)
    retry_after_ms: int | None = None
    #: The vendor says that the request must not be sent again (spec §6.2.1).
    retry_refused: bool = False


class RunningCall:
    """A call or stream that has begun: the provider's HTTP client stays open until it ends. One
    that is garbage collected first has ended too."""

    __slots__ = ("_egress", "_ended")

    def __init__(self, egress: HttpEgress) -> None:
        self._egress = egress
        self._ended = False

    async def end(self) -> None:
        """Ends the call, once; the last one of a closed provider closes its client."""
        if not self._ended:
            self._ended = True
            if self._egress._leave():
                await self._egress._close_client()

    def __del__(self) -> None:
        if not self._ended:
            self._ended = True
            if self._egress._leave():
                self._egress._close_client_later()


@dataclass(frozen=True, slots=True)
class StreamHead:
    """A streaming response whose `2xx` head arrived, with the call its stream ends, the permit it
    releases and the secrets it wipes."""

    response: httpx.Response
    permit: PermitGuard
    call: RunningCall
    secrets: Secrets = field(default_factory=Secrets)

    @property
    def content_type(self) -> str | None:
        """The ``Content-Type`` of the answer; None when there is none."""
        return _first_header(self.response.headers, "content-type")


class ResponseStream(AsyncIterator[C], Generic[C]):
    """Async iterator over the chunks of a stream that owns the underlying HTTP response.

    Calling ``aclose()`` or exiting ``async with`` always closes the underlying HTTP response,
    even if iteration never started, wipes the call's copies of its secrets, and releases the
    attempt's limiter permit as cancelled when the stream had not ended. A read that waits in
    another task meanwhile fails as ``cancelled``. The stream is read on the event loop it was
    opened on, and closed from any.
    """

    def __init__(
        self,
        head: StreamHead,
        gen: AsyncGenerator[C, None],
    ) -> None:
        self._resp = head.response
        self._gen = gen
        self._permit = head.permit
        self._secrets = head.secrets
        self._call = head.call
        self._loop = asyncio.get_running_loop()
        self._closed = False
        self._reading = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> C:
        if self._closed:
            raise StopAsyncIteration
        if self._loop is not asyncio.get_running_loop():
            raise _other_loop()
        self._reading = True
        try:
            chunk = await self._gen.__anext__()
            if not self._closed:
                return chunk
        except Exception:
            if not self._closed:
                await self.aclose()
                raise
        except BaseException:
            await self.aclose()
            raise
        finally:
            self._reading = False
        # Closed while this read waited: the answer was cut off, which is not its end.
        await self._gen.aclose()
        raise LlmProviderError.cancelled()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        # A read that waits in another task fails as cancelled, whatever error it ends with.
        self._secrets.wipe()
        self._permit.release(LlmProviderError.cancelled())
        await _close_on(self._loop, self._close_response)

    async def _close_response(self) -> None:
        try:
            # A generator that runs cannot be closed: closing its response ends the read it waits
            # in.
            if not self._reading:
                await self._gen.aclose()
        finally:
            try:
                await self._resp.aclose()
            finally:
                await self._call.end()

    def __del__(self) -> None:
        """Dropped before it ended: the permit, the secrets and the call end by themselves, the
        response does not."""
        if not self._resp.is_closed and self._loop.is_running():
            _hand_over(self._loop, self._resp.aclose)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()


class ChunkStream(ResponseStream[StreamingChunk]):
    """The chunks of `dispatch_stream` over HTTP."""


class HttpSpeechStream(ResponseStream[SpeechChunk], SpeechStream):
    """The chunks of `generate_speech_stream` over HTTP."""


class Decoder(Protocol[C_co]):
    """Turns the bytes of a response body into chunks. Each method gives its chunks as it reads
    them, so that the chunks before an error reach the caller before the error."""

    def push(self, data: bytes) -> Iterable[C_co]:
        """The chunks the next bytes of the body complete."""
        ...

    def finish(self) -> Iterable[C_co]:
        """The last chunks, once the body ended."""
        ...

    def usage(self) -> TokenUsage | None:
        """The usage the body has stated so far, also in a piece that failed."""
        ...


class Translator(Protocol[C_co]):
    """Turns the events of one stream into chunks."""

    def translate(self, ev: SseEvent) -> Iterable[C_co]: ...

    def usage(self) -> TokenUsage | None:
        """The usage the events have stated so far, the one that failed included."""
        ...


class SseDecoder(Generic[C]):
    """Reads `text/event-stream`, each event through its translator; ``end`` gives the chunks after
    the last event, once the body ended."""

    def __init__(
        self,
        translator: Translator[C],
        end: Callable[[], Iterable[C]] = tuple,
    ) -> None:
        self._parser = SseParser()
        self._translator = translator
        self._end = end

    def push(self, data: bytes) -> Iterator[C]:
        yield from self._chunks(lambda: self._parser.push_bytes(data))

    def finish(self) -> Iterator[C]:
        yield from self._chunks(self._parser.finish)
        yield from self._end()

    def _chunks(self, parse: Callable[[], list[SseEvent]]) -> Iterator[C]:
        try:
            events = parse()
        except SseParseError as exc:
            raise exc.to_provider_error() from exc
        for event in events:
            yield from self._translator.translate(event)

    def usage(self) -> TokenUsage | None:
        return self._translator.usage()


#: A failure of the connection. The alert of a server that refuses the client's certificate arrives
#: with the first read, after the handshake of TLS 1.3, and httpx passes it on as it is.
_TRANSPORT_ERRORS = (httpx.HTTPError, ssl.SSLError)


def _connect_limit(
    bound: asyncio.Timeout, connect_timeout: float
) -> Callable[[str, Mapping[str, Any]], Coroutine[Any, Any, None]]:
    """The ``trace`` extension of a request sent under ``bound``: while its connection is being
    opened, a proxy's tunnel and TLS included, ``bound`` ends after ``connect_timeout`` (spec §6.1).
    The connect timeout of httpx starts again at each step."""
    whole = bound.when()

    async def trace(event: str, info: Mapping[str, Any]) -> None:
        if event.endswith(".connect_tcp.started"):
            connect = asyncio.get_running_loop().time() + connect_timeout
            bound.reschedule(connect if whole is None else min(whole, connect))
        elif (
            event.endswith(".send_request_headers.started") and info["request"].method != b"CONNECT"
        ):
            bound.reschedule(whole)

    return trace


async def _drop_location(response: httpx.Response) -> None:
    """Takes the address off a redirect. It is never followed (spec §6.1), but httpx reads it all
    the same, and fails the call when it cannot."""
    response.headers.pop("location", None)


def _transport_error_text(exc: httpx.HTTPError | ssl.SSLError) -> str:
    """Message for a transport failure.

    h11 puts a rejected header value (which can be the API key) into its exception text, and httpx
    re-raises it as `LocalProtocolError`, so that class gets a fixed message. Other transport
    messages carry no request data.
    """
    if isinstance(exc, httpx.LocalProtocolError):
        return "invalid HTTP request (local protocol error)"
    return str(exc)


def _is_cancelled(error: LlmProviderError) -> bool:
    return error.kind == "cancelled"


def _valid_decision(decision: object) -> bool:
    """A `stop`, or a `retry` whose delay is an `int >= 0` and whose source is a `RetrySource`."""
    if isinstance(decision, RetryDecisionStop):
        return True
    if not isinstance(decision, RetryDecisionRetry):
        return False
    delay = decision.delay_ms
    return (
        isinstance(delay, int)
        and not isinstance(delay, bool)
        and delay >= 0
        and isinstance(decision.source, RetrySource)
    )


class HttpEgress:
    """Shared async HTTP transport: timeouts, the attempt loop (retry policy and limiter), and SSE
    streaming."""

    def __init__(
        self,
        options: ClientOptions,
        profile: ProviderProfile,
        credential: ProviderCredential | None,
    ) -> None:
        """``credential`` is the provider's own, of which each call keeps a copy to clean its
        errors with (spec §2.6)."""
        if options.observer is not None:
            # Only `create_provider` attaches an observer (spec §6.5); a concrete adapter built
            # directly would silently drop it.
            raise LlmProviderError.configuration(
                "ClientOptions.observer is honoured by create_provider only"
            )
        verify = verification(profile.base_url, options.trust_anchors_pem, options.client_identity)
        # Read once, here: the options the provider keeps hold neither (spec §6.6).
        self._options = replace(options, trust_anchors_pem=None, client_identity=None)
        self._provider = profile.id
        self._kind = profile.kind
        self._credential = credential
        # `_send_once` bounds the connect and the attempt as a whole. The timeout of httpx bounds
        # each step of the connect, should a later httpcore name its trace events differently.
        timeout = httpx.Timeout(None, connect=options.connect_timeout)
        # Plain http:// reaches only loopback (spec §2.3) and never goes through a proxy
        # (spec §6.1): the `None` mount sends it direct whatever HTTP_PROXY or ALL_PROXY say.
        # No client-side connection cap (httpx defaults to 100): a call past it would wait for a
        # free connection and fail as upstream_timeout without being sent.
        # Every request asks for a body as it is, and no cookie is stored or sent (spec §6.1).
        self._client = httpx.AsyncClient(
            verify=verify,
            timeout=timeout,
            headers={"accept-encoding": "identity"},
            cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
            follow_redirects=False,
            event_hooks={"response": [_drop_location]},
            mounts={"http://": None},
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
        )
        #: Cancelled by the provider's close: nothing is sent from then on (spec §1.7).
        self._closing = CancellationToken()
        # The event loop of the first call, which the client's connections belong to.
        self._loop: asyncio.AbstractEventLoop | None = None
        #: How many calls and streams have begun and not ended.
        self._running = 0
        # Reentrant: a garbage collection inside it may end an abandoned stream.
        self._lock = threading.RLock()
        self._closing_client: asyncio.Task[None] | None = None

    @property
    def options(self) -> ClientOptions:
        return self._options

    async def aclose(self) -> None:
        """Sends nothing from now on: a call that waits to send ends as `configuration`, and one
        already sent runs on. The client closes now, or when the last of those ends."""
        self._closing.cancel()
        with self._lock:
            idle = self._running == 0
        if idle:
            await self._close_client()

    def _enter(self, cancel: CancellationToken | None) -> RunningCall:
        """Begins a call, on the event loop of the first one: the pooled connections would fail in
        another with an error of asyncio's own."""
        loop = asyncio.get_running_loop()
        with self._lock:
            ended = _ended(cancel, self._closing)
            if ended is not None:
                raise ended
            if self._loop is None:
                self._loop = loop
            if self._loop is not loop:
                raise _other_loop()
            self._running += 1
        return RunningCall(self)

    def _leave(self) -> bool:
        """A call ended: whether it was the last one of a closed provider."""
        with self._lock:
            self._running -= 1
            return self._running == 0 and self._closing.is_cancelled

    async def _close_client(self) -> None:
        await _close_on(self._loop, self._close_client_here)

    async def _close_client_here(self) -> None:
        # In a task of its own, so that the native cancellation of the call that ended last does
        # not leave connections open.
        self._closing_client = asyncio.create_task(self._client.aclose())
        await asyncio.shield(self._closing_client)

    def _close_client_later(self) -> None:
        """As `_close_client`, for the garbage collector, which may run in any thread."""
        if self._loop is not None and self._loop.is_running():
            _hand_over(self._loop, self._client.aclose)

    def _secrets(self, call: CallSpec) -> Secrets:
        """The call's own copies of every secret it sends."""
        own = () if self._credential is None else (self._credential,)
        return Secrets((*own, *call.mcp_credentials))

    async def unary(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
        classify: Callable[[ErrorResponse], LlmProviderError],
        parse: Callable[[bytes], T],
        usage: Callable[[T], TokenUsage | None],
    ) -> T:
        """Runs a unary request through the attempt loop (spec §6.2.1) within one
        `unary_deadline`, then reads and parses the 2xx body. ``classify`` turns a non-2xx
        response into the call's error; ``parse`` turns the 2xx body into the result, whose
        ``usage`` is reported to the limiter and the observer. When it fails, ``call`` reads the
        usage that is in the body."""
        return await self.unary_typed(
            cancel, call, build_request, classify, lambda _type, body: parse(body), usage
        )

    async def unary_typed(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
        classify: Callable[[ErrorResponse], LlmProviderError],
        parse: Callable[[str | None, bytes], T],
        usage: Callable[[T], TokenUsage | None],
    ) -> T:
        """As `unary`, for an answer whose ``Content-Type`` says what its body is: ``parse`` gets
        the header, None when there is none."""
        deadline = asyncio.get_running_loop().time() + self._options.unary_deadline
        phase = UpstreamTimeoutPhase.REQUEST_DEADLINE
        running = self._enter(cancel)
        secrets = self._secrets(call)
        try:
            resp, permit = await self._attempts(
                cancel, call, secrets, deadline, phase, build_request, classify
            )
            try:
                result = await self._read_answer(cancel, call, resp, permit, deadline, parse)
            except LlmProviderError as exc:
                error = secrets.clean(exc)
            except BaseException as exc:
                permit.release(_outcome_error(exc))
                raise
            else:
                permit.stated(usage(result))
                permit.release(None)
                return result
            permit.release(error)
            raise error  # outside the handler, so the error as the vendor wrote it is not chained
        finally:
            secrets.wipe()
            await running.end()

    async def _read_answer(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        resp: httpx.Response,
        permit: PermitGuard,
        deadline: float,
        parse: Callable[[str | None, bytes], T],
    ) -> T:
        """Reads the body of a unary call's 2xx answer within ``deadline`` (loop time), and what
        ``parse`` makes of it; ``permit`` is told the usage in a body that ``parse`` refuses."""
        try:
            if cancel is not None and cancel.is_cancelled:
                raise LlmProviderError.cancelled()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                raise LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.REQUEST_DEADLINE)
            body = await cancel_or(cancel, self._read_unary_body(resp, remaining, call.body_limit))
        finally:
            await resp.aclose()
        try:
            return parse(_first_header(resp.headers, "content-type"), body)
        except BaseException:
            permit.stated(_usage_in(body, call.read_usage))
            raise

    async def _read_unary_body(self, resp: httpx.Response, remaining: float, limit: int) -> bytes:
        try:
            async with asyncio.timeout(remaining):
                buf = bytearray()
                async for chunk in resp.aiter_raw():
                    if len(buf) + len(chunk) > limit:
                        raise LlmProviderError.parse(f"response body exceeds {limit} bytes")
                    buf.extend(chunk)
                return bytes(buf)
        except (TimeoutError, httpx.TimeoutException):
            error = LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.REQUEST_DEADLINE)
        except _TRANSPORT_ERRORS as exc:
            error = LlmProviderError.http(_transport_error_text(exc))
        # Raised outside the handler, so the httpx error, which holds the request with its
        # Authorization header and body, is neither its cause nor its context.
        raise error

    async def stream(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
        classify: Callable[[ErrorResponse], LlmProviderError],
    ) -> StreamHead:
        """Runs a streaming request through the attempt loop (spec §6.2.1), each attempt bounded
        by `awaiting_response`, until a 2xx head arrives."""
        phase = UpstreamTimeoutPhase.AWAITING_RESPONSE
        running = self._enter(cancel)
        secrets = self._secrets(call)
        try:
            resp, permit = await self._attempts(
                cancel, call, secrets, None, phase, build_request, classify
            )
        except BaseException:
            secrets.wipe()
            await running.end()
            raise
        return StreamHead(resp, permit, running, secrets)

    def _build(
        self,
        permit: PermitGuard,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
    ) -> httpx.Request:
        """Builds the request, with its trace context, only once admitted (spec §6.2.1, step 2): a
        provider closed while the call waited for a retry or a place, or by the trace context's
        own callback, fails like any call on a closed provider, and sends nothing. A build that
        fails releases the permit with its error."""
        url_error: str | None = None
        try:
            if self._closing.is_cancelled:
                raise LlmProviderError.configuration(_PROVIDER_CLOSED)
            request = build_request(self._client)
            request.headers.update(trace_headers(self._options.trace_context))
            if self._closing.is_cancelled:
                raise LlmProviderError.configuration(_PROVIDER_CLOSED)
            return request
        except (httpx.InvalidURL, UnicodeError) as exc:
            # A URL httpx refuses (a bad IPv6 literal, an xn-- label that is not IDNA); nothing is
            # sent. The body is encoded by the adapters (json_body). Raised outside the handler so
            # the builtin error, which holds the URL, is not chained.
            url_error = type(exc).__name__
        except BaseException as exc:
            permit.release(_outcome_error(exc))
            raise
        error = LlmProviderError.configuration(f"request URL is not usable: {url_error}")
        permit.release(error)
        raise error

    async def _attempts(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        secrets: Secrets,
        deadline: float | None,
        phase: UpstreamTimeoutPhase,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
        classify: Callable[[ErrorResponse], LlmProviderError],
    ) -> tuple[httpx.Response, PermitGuard]:
        """The attempt loop (spec §6.2.1): admit, send, classify, release, decide. Returns the
        first response with a 2xx head and its still-held permit, or raises the call's error. A
        2xx answer with a content coding ends the call as `parse`. A failed attempt's error is
        cleaned of ``secrets`` before anything else sees it (spec §2.6).

        ``deadline`` (loop time) bounds a unary call as a whole, waits and admissions included;
        a stream's attempts are bounded by `awaiting_response` each."""
        attempt = 0
        while True:
            attempt += 1
            ended = _ended(cancel, self._closing)
            if ended is not None:
                raise ended
            permit, queued = await self._admit(cancel, call, deadline, phase)
            step_timeout = self._attempt_timeout(permit, deadline, phase)
            req = self._build(permit, build_request)
            sent_at = time.monotonic()
            try:
                exchange = await self._exchange(
                    cancel, req, secrets, step_timeout, deadline, phase, permit, classify, sent_at
                )
            except BaseException as exc:
                # Native cancellation (or a fault) while the attempt was in flight.
                attempt_end(None, {}, time.monotonic() - sent_at, None, queued)
                permit.release(_outcome_error(exc))
                raise
            outcome = exchange.outcome
            if isinstance(outcome, httpx.Response):
                attempt_end(exchange.status, exchange.safe_headers, exchange.duration, None, queued)
                await self._accept(call, permit, outcome)
                if _is_content_encoded(outcome.headers):
                    error = LlmProviderError.parse(
                        "response is content-encoded although identity was requested"
                    )
                    permit.release(error)
                    await outcome.aclose()
                    raise error
                return outcome, permit
            permit.release(outcome, exchange.retry_after_ms)
            delay_ms = self._retry_delay(call, attempt, outcome, exchange, queued)
            await self._wait(cancel, deadline, phase, delay_ms)

    def _attempt_timeout(
        self, permit: PermitGuard, deadline: float | None, phase: UpstreamTimeoutPhase
    ) -> float:
        """How long the attempt may wait for its head: what is left of a unary call's deadline,
        or `awaiting_response` for a stream. A deadline already passed releases the permit and
        ends the call as `upstream_timeout`."""
        if deadline is None:
            return self._options.awaiting_response
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.0:
            timed_out = LlmProviderError.upstream_timeout(phase)
            permit.release(timed_out)
            raise timed_out
        return remaining

    async def _exchange(
        self,
        cancel: CancellationToken | None,
        req: httpx.Request,
        secrets: Secrets,
        step_timeout: float,
        deadline: float | None,
        phase: UpstreamTimeoutPhase,
        permit: PermitGuard,
        classify: Callable[[ErrorResponse], LlmProviderError],
        sent_at: float,
    ) -> _Exchange:
        """Sends the request and classifies the outcome (spec §6.2.1, steps 2 and 3): a `2xx`
        head is accepted; anything else becomes the attempt's error with its delay hint."""
        try:
            resp = await cancel_or(
                cancel,
                self._send_once(req, step_timeout, phase),
                on_discard=lambda r: r.aclose(),
            )
        except LlmProviderError as exc:
            return _Exchange(secrets.clean(exc), time.monotonic() - sent_at)
        status = resp.status_code
        duration = time.monotonic() - sent_at
        permit.head(status, resp.headers)
        safe = capture_safe_headers(resp.headers) if active() else {}
        if 200 <= status < 300:
            return _Exchange(resp, duration, status, safe)
        error, retry_after_ms = await self._classify_failure(
            cancel, resp, deadline, duration, classify
        )
        refused = _first_header(resp.headers, "x-should-retry") == "false"
        return _Exchange(secrets.clean(error), duration, status, safe, retry_after_ms, refused)

    async def _classify_failure(
        self,
        cancel: CancellationToken | None,
        resp: httpx.Response,
        deadline: float | None,
        until_head: float,
        classify: Callable[[ErrorResponse], LlmProviderError],
    ) -> tuple[LlmProviderError, int | None]:
        """The error of a non-2xx response, read from its body, and its delay hint. A header hint
        wins; a 429's body may give one (spec §6.2.4). The response is closed."""
        status = resp.status_code
        retry_after_ms = parse_delay_hint(resp.headers, time.time())
        # A stream attempt has what the wait for its head left of `awaiting_response`.
        body_timeout = (
            self._options.awaiting_response - until_head
            if deadline is None
            else deadline - asyncio.get_running_loop().time()
        )
        try:
            body = await cancel_or(cancel, self._read_error_body(resp, body_timeout))
            if retry_after_ms is None and status == 429:
                retry_after_ms = body_delay_hint(self._kind, body, time.time())
            return classify(ErrorResponse(status, body, retry_after_ms, self._kind)), retry_after_ms
        except LlmProviderError as exc:
            return exc, retry_after_ms
        finally:
            await resp.aclose()

    async def _accept(self, call: CallSpec, permit: PermitGuard, accepted: httpx.Response) -> None:
        """A `2xx` head is a success: the policy's `on_success` is called once (spec §6.2.1, step
        3). A non-`Exception` it raises, which `_on_success` does not contain, releases the
        permit and closes the response: the caller gets none."""
        try:
            self._on_success(call)
        except BaseException as exc:
            permit.release(_outcome_error(exc))
            await accepted.aclose()
            raise

    def _retry_delay(
        self,
        call: CallSpec,
        attempt: int,
        error: LlmProviderError,
        exchange: _Exchange,
        queued: float | None,
    ) -> int:
        """Decides on a failed attempt (spec §6.2.1, step 5) and reports its end: the delay before
        the next attempt, or the call's error when it stops. ``error`` is the attempt's outcome;
        ``exchange`` gives its head, its time and its delay hint. Only a failure that is
        retryable in kind asks the policy: a non-2xx, non-3xx status, a transport error or a
        timeout, all before any 2xx head; never a cancellation, a refused redirect, or an
        answer whose vendor says not to retry."""
        status = exchange.status

        def report(retry: RetryWait | None) -> None:
            attempt_end(status, exchange.safe_headers, exchange.duration, retry, queued)

        redirect = status is not None and 300 <= status < 400
        decision: RetryDecision | None = (
            RetryDecisionStop()
            if redirect or exchange.retry_refused or _is_cancelled(error)
            else self._decide(call, attempt, error, exchange.retry_after_ms)
        )
        if decision is None or not _valid_decision(decision):
            report(None)
            raise LlmProviderError.internal(
                "retry policy returned a decision that is not a stop or a retry with a "
                "whole number of milliseconds >= 0"
            )
        match decision:
            case RetryDecisionStop():
                report(None)
                raise error
            case RetryDecisionRetry(delay_ms=delay_ms, source=source):
                report(RetryWait(delay_ms, source))
                return delay_ms
            case _:
                assert_never(decision)

    async def _admit(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        deadline: float | None,
        phase: UpstreamTimeoutPhase,
    ) -> tuple[PermitGuard, float | None]:
        """Asks the limiter, when one is set, to admit the attempt; returns its permit and the
        time spent waiting. A unary call's deadline bounds the wait."""
        limiter = self._options.limiter
        if limiter is None:
            return PermitGuard(None), None
        info = self._call_info(call)
        started = time.monotonic()
        permit = await cancel_or(
            cancel,
            self._acquire(limiter, info, cancel, deadline, phase),
            on_discard=_discard_permit,
            closing=self._closing,
        )
        return PermitGuard(permit), time.monotonic() - started

    @staticmethod
    async def _acquire(
        limiter: Limiter,
        info: CallInfo,
        cancel: CancellationToken | None,
        deadline: float | None,
        phase: UpstreamTimeoutPhase,
    ) -> Permit:
        """`Limiter.acquire`; an exception other than `LlmProviderError` (or native
        cancellation) ends the call as `internal` (spec §6.2.5)."""
        try:
            if deadline is None:
                with outside_call():
                    return await limiter.acquire(info, cancel)
            bound = asyncio.timeout_at(deadline)
            try:
                async with bound:
                    with outside_call():
                        return await limiter.acquire(info, cancel)
            except TimeoutError:
                if bound.expired():
                    raise LlmProviderError.upstream_timeout(phase) from None
                raise
        except LlmProviderError:
            raise
        except Exception as exc:
            raise LlmProviderError.internal(
                f"limiter acquire failed: {type(exc).__name__}"
            ) from None

    def _call_info(self, call: CallSpec) -> CallInfo:
        return CallInfo(
            operation=call.operation,
            provider=self._provider,
            provider_kind=self._kind,
            model=call.model,
        )

    def _on_success(self, call: CallSpec) -> None:
        """Tells the retry policy an attempt got a `2xx` head, when it defines `on_success` (an
        optional method, spec §6.2.2); an exception inside it is contained and ignored."""
        on_success = getattr(self._options.retry_policy, "on_success", None)
        if not callable(on_success):
            return
        # `Exception` only: a native `asyncio.CancelledError` must still propagate (spec §1.7).
        with contextlib.suppress(Exception):
            on_success(self._call_info(call))

    def _decide(
        self,
        call: CallSpec,
        attempt: int,
        error: LlmProviderError,
        retry_after_ms: int | None,
    ) -> RetryDecision | None:
        """Calls the retry policy; an exception inside it counts as a stop (spec §6.2.2). None
        when it returned something that is not a `RetryDecision`."""
        context = RetryContext(
            operation=call.operation,
            provider=self._provider,
            provider_kind=self._kind,
            model=call.model,
            attempt=attempt,
            elapsed_ms=math.floor((time.monotonic() - call.started) * 1000),
            error=error,
            retry_after_ms=retry_after_ms,
        )
        try:
            decision: object = self._options.retry_policy.decide(context)
        except Exception:
            return RetryDecisionStop()
        if isinstance(decision, (RetryDecisionStop, RetryDecisionRetry)):
            return decision
        return None

    async def _wait(
        self,
        cancel: CancellationToken | None,
        deadline: float | None,
        phase: UpstreamTimeoutPhase,
        delay_ms: int,
    ) -> None:
        """Sleeps a retry's delay; a cancellation or the provider's close ends it at once. A wait
        that would outlast a unary call's deadline ends at the deadline as `upstream_timeout`."""
        if delay_ms == 0:
            return
        delay = delay_ms / 1000
        ended = _ended(cancel, self._closing)
        if ended is not None:
            raise ended
        if deadline is not None:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0:
                raise LlmProviderError.upstream_timeout(phase)
            if delay >= remaining:
                await cancel_or(cancel, asyncio.sleep(remaining), closing=self._closing)
                raise LlmProviderError.upstream_timeout(phase)
        await cancel_or(cancel, asyncio.sleep(delay), closing=self._closing)

    async def _send_once(
        self,
        req: httpx.Request,
        step_timeout: float,
        timeout_phase: UpstreamTimeoutPhase,
    ) -> httpx.Response:
        try:
            async with asyncio.timeout(step_timeout) as bound:
                req.extensions["trace"] = _connect_limit(bound, self._options.connect_timeout)
                return await self._client.send(req, stream=True)
        except (TimeoutError, httpx.TimeoutException):
            error = LlmProviderError.upstream_timeout(timeout_phase)
        except _TRANSPORT_ERRORS as exc:
            error = LlmProviderError.http(_transport_error_text(exc))
        raise error  # outside the handler, so nothing holding the request is chained

    async def _read_error_body(self, resp: httpx.Response, timeout_s: float) -> bytes:
        """A non-2xx body, truncated at `MAX_ERROR_BODY_BYTES`. The status has already decided the
        error, so one that breaks off or is not there in time is what arrived of it, and one with
        a content coding is not read, as if there were none (§6.1).
        Bytes that are not UTF-8 are replaced, so that the rest stays readable (§7, "Encoding of
        vendor JSON")."""
        if _is_content_encoded(resp.headers):
            return b""
        buf = bytearray()
        with contextlib.suppress(TimeoutError, *_TRANSPORT_ERRORS):
            async with asyncio.timeout(max(timeout_s, 0.0)):
                async for chunk in resp.aiter_raw():
                    buf.extend(chunk[: MAX_ERROR_BODY_BYTES - len(buf)])
                    if len(buf) >= MAX_ERROR_BODY_BYTES:
                        break
        return buf.decode(errors="replace").encode()

    def iter_sse_stream(
        self,
        head: StreamHead,
        initial_chunks: Sequence[StreamingChunk],
        cancel: CancellationToken | None,
        translator: Translator[StreamingChunk],
    ) -> ChunkStream:
        """Drive an HTTP SSE stream with raw-byte stream_idle liveness and biased cancellation.
        The permit is released when the stream ends, fails, or is closed."""
        return ChunkStream(
            head,
            self.decode_stream(head, initial_chunks, cancel, SseDecoder(translator)),
        )

    async def decode_stream(
        self,
        head: StreamHead,
        initial_chunks: Sequence[C],
        cancel: CancellationToken | None,
        decoder: Decoder[C],
    ) -> AsyncGenerator[C, None]:
        """The chunks ``decoder`` reads from the body of a stream's `2xx` head, as
        `iter_sse_stream` drives them. The permit is released when the stream ends, fails, or is
        closed, with the usage stated in what was read; the call's secrets are wiped with it."""
        resp, permit, secrets = head.response, head.permit, head.secrets
        idle = self._options.stream_idle
        # The initial chunks first, then each piece the decoder reads from the body.
        pending: Iterable[C] = initial_chunks
        ended = False
        try:
            byte_iter = resp.aiter_raw().__aiter__()
            while True:
                for c in pending:
                    _raise_if_cancelled(cancel)
                    permit.stated(decoder.usage())
                    yield c
                if ended:
                    _raise_if_cancelled(cancel)
                    permit.stated(decoder.usage())
                    permit.release(None)
                    return
                raw_bytes = await cancel_or(cancel, self._next_chunk_with_idle(byte_iter, idle))
                ended = raw_bytes is None
                pending = decoder.finish() if raw_bytes is None else decoder.push(raw_bytes)
                del raw_bytes  # an error's traceback shows this frame
        except LlmProviderError as exc:
            if cancel is not None and cancel.is_cancelled:
                # The caller cancelled before it read this error (spec §1.7).
                error = LlmProviderError.cancelled()
            else:
                error = secrets.clean(exc)
            # What arrived but was not read when the call was cancelled does not count (spec §6.5).
            if not _is_cancelled(error):
                permit.stated(decoder.usage())
            # Released before the error reaches the consumer.
            permit.release(error)
        except BaseException as exc:
            # GeneratorExit (closed early) and native cancellation release as cancelled.
            permit.release(_outcome_error(exc))
            raise
        finally:
            secrets.wipe()
            await resp.aclose()
        raise error  # outside the handler, so the error as the vendor wrote it is not chained

    async def refuse_stream(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        head: StreamHead,
        refuse: Callable[[bytes], LlmProviderError],
    ) -> NoReturn:
        """Reads the whole body of a stream's `2xx` head that the call refuses, within the call's
        body limit and `stream_idle`, and ends the call with the error ``refuse`` makes of it."""
        permit, secrets = head.permit, head.secrets
        try:
            error = secrets.clean(await self._refusal(cancel, call, head.response, refuse))
        except BaseException as exc:
            permit.release(_outcome_error(exc))
            raise
        finally:
            secrets.wipe()
            await head.call.end()
        permit.release(error)
        raise error

    async def _refusal(
        self,
        cancel: CancellationToken | None,
        call: CallSpec,
        resp: httpx.Response,
        refuse: Callable[[bytes], LlmProviderError],
    ) -> LlmProviderError:
        """The error of a stream's `2xx` head that the call refuses: what ``refuse`` makes of its
        body, or why the body could not be read."""
        try:
            return refuse(await cancel_or(cancel, self._read_stream_body(resp, call.body_limit)))
        except LlmProviderError as exc:
            return exc
        finally:
            await resp.aclose()

    async def _read_stream_body(self, resp: httpx.Response, limit: int) -> bytes:
        buf = bytearray()
        byte_iter = resp.aiter_raw().__aiter__()
        idle = self._options.stream_idle
        while (piece := await self._next_chunk_with_idle(byte_iter, idle)) is not None:
            if len(buf) + len(piece) > limit:
                raise LlmProviderError.parse(f"response body exceeds {limit} bytes")
            buf.extend(piece)
        return bytes(buf)

    async def _next_chunk_with_idle(
        self,
        byte_iter: AsyncIterator[bytes],
        idle: float,
    ) -> bytes | None:
        try:
            async with asyncio.timeout(idle):
                return await anext(byte_iter)
        except StopAsyncIteration:
            return None
        except (TimeoutError, httpx.TimeoutException):
            error = LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.STREAM_IDLE)
        except _TRANSPORT_ERRORS as exc:
            error = LlmProviderError.http(_transport_error_text(exc))
        raise error  # outside the handler, so nothing holding the request is chained

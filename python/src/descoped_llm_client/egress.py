from __future__ import annotations

import asyncio
import contextlib
import email.utils
import logging
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from datetime import UTC
from typing import Any, TypeVar

import httpx

from descoped_llm_client.error import LlmProviderError, UpstreamTimeoutPhase
from descoped_llm_client.provider import CancellationToken, ClientOptions
from descoped_llm_client.sse import SseEvent, SseParseError, SseParser
from descoped_llm_client.types import StreamingChunk

MAX_ERROR_BODY_BYTES: int = 1_048_576

_SAFE_EXACT_HEADERS: frozenset[str] = frozenset(
    {
        "retry-after",
        "request-id",
        "anthropic-request-id",
        "x-request-id",
    }
)
_SAFE_PREFIX_HEADERS: tuple[str, ...] = ("x-ratelimit", "anthropic-ratelimit")

_logger = logging.getLogger("descoped_llm_client.egress")

T = TypeVar("T")


async def cancel_or(
    cancel: CancellationToken | None,
    coro: Coroutine[Any, Any, T],
) -> T:
    """Biased cancellation race: cancelled always wins same-poll ties (spec/v0.1.md §1.7)."""
    if cancel is not None and cancel.is_cancelled:
        coro.close()
        raise LlmProviderError.cancelled()

    if cancel is None:
        try:
            return await coro
        except asyncio.CancelledError:
            raise LlmProviderError.cancelled() from None

    work_task: asyncio.Task[T] = asyncio.create_task(coro)
    cancel_task: asyncio.Task[None] = asyncio.create_task(cancel.wait())
    try:
        done, _pending = await asyncio.wait(
            {work_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel.is_cancelled or cancel_task in done:
            work_task.cancel()
            with contextlib.suppress(BaseException):
                await work_task
            raise LlmProviderError.cancelled()

        cancel_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cancel_task
        return work_task.result()
    except asyncio.CancelledError:
        work_task.cancel()
        cancel_task.cancel()
        with contextlib.suppress(BaseException):
            await work_task
        with contextlib.suppress(asyncio.CancelledError):
            await cancel_task
        raise LlmProviderError.cancelled() from None


def exponential_backoff(attempt: int, base: float, ceiling: float) -> float:
    """Deterministic exponential backoff: min(base * 2^attempt, ceiling) (spec/v0.1.md §6.2)."""
    if base <= 0.0 or ceiling <= 0.0:
        return 0.0
    shift = min(max(attempt, 0), 62)
    factor = 1 << shift
    scaled = base * factor
    return min(scaled, ceiling)


def parse_retry_after(
    header_value: str,
    now_epoch_s: float,
    max_retry_after: float,
) -> float | None:
    """Parse Retry-After as trimmed unsigned integer delta-seconds or RFC 9110 HTTP-date.

    Caps the result at `max_retry_after`. Past HTTP-dates return `0.0`.
    """
    trimmed = header_value.strip()
    if not trimmed or not trimmed.isascii():
        return None
    if all("0" <= ch <= "9" for ch in trimmed):
        secs = int(trimmed)
        return min(float(secs), max_retry_after)
    try:
        dt = email.utils.parsedate_to_datetime(trimmed)
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = dt.timestamp() - now_epoch_s
    if delta <= 0.0:
        return 0.0
    return min(delta, max_retry_after)


def capture_safe_headers(
    headers: httpx.Headers | Mapping[str, str],
) -> dict[str, str]:
    """Extract only the 6-item safe diagnostic header allowlist (spec/v0.1.md §6.3)."""
    safe: dict[str, str] = {}
    items = headers.multi_items() if isinstance(headers, httpx.Headers) else headers.items()
    for name, value in items:
        lower = name.lower()
        if lower in _SAFE_EXACT_HEADERS or lower.startswith(_SAFE_PREFIX_HEADERS):
            rendered = value if value.isascii() else "<non-ascii>"
            safe[lower] = rendered
    return safe


def classify_generic_status(
    status: int,
    headers: httpx.Headers,
    message: str,
    max_retry_after: float,
) -> LlmProviderError:
    """Generic non-2xx HTTP status classification after provider-specific checks."""
    safe = capture_safe_headers(headers)
    _logger.warning("upstream provider returned error status %d (headers=%s)", status, safe)
    if status == 429:
        retry_after_seconds: int | None = None
        raw_ra = headers.get("retry-after")
        if raw_ra is not None:
            parsed = parse_retry_after(raw_ra, time.time(), max_retry_after)
            if parsed is not None:
                retry_after_seconds = int(parsed)
        return LlmProviderError.rate_limited(retry_after_seconds=retry_after_seconds)
    if 500 <= status <= 599:
        return LlmProviderError.transient(status=status, detail=f"{status}: {message}")
    return LlmProviderError.status_error(status=status, message=message)


class HttpEgress:
    """Shared async HTTP transport with configured timeouts, 429 retry, and SSE streaming."""

    def __init__(self, options: ClientOptions) -> None:
        self._options = options
        timeout = httpx.Timeout(
            connect=options.connect_timeout,
            read=None,
            write=options.connect_timeout,
            pool=options.connect_timeout,
        )
        self._unary = httpx.AsyncClient(timeout=timeout)
        self._stream = httpx.AsyncClient(timeout=timeout)

    @property
    def options(self) -> ClientOptions:
        return self._options

    async def aclose(self) -> None:
        await self._unary.aclose()
        await self._stream.aclose()

    async def send_unary_with_retry(
        self,
        cancel: CancellationToken | None,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
    ) -> tuple[int, httpx.Headers, bytes]:
        """Execute a unary request with 429-only RateLimitRetry, unary_deadline, and cancel."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._options.unary_deadline
        resp = await self._retry_429(
            cancel=cancel,
            overall_deadline=deadline,
            timeout_phase=UpstreamTimeoutPhase.REQUEST_DEADLINE,
            client=self._unary,
            build_request=build_request,
        )
        try:
            status = resp.status_code
            headers = httpx.Headers(resp.headers)
            remaining = deadline - loop.time()
            if remaining <= 0.0:
                raise LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.REQUEST_DEADLINE)
            body = await cancel_or(
                cancel,
                self._read_unary_body(resp, remaining),
            )
            return status, headers, body
        finally:
            await resp.aclose()

    async def _read_unary_body(self, resp: httpx.Response, remaining: float) -> bytes:
        try:
            async with asyncio.timeout(remaining):
                return await resp.aread()
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.REQUEST_DEADLINE) from exc
        except httpx.HTTPError as exc:
            raise LlmProviderError.http(str(exc)) from exc

    async def send_stream_with_retry(
        self,
        cancel: CancellationToken | None,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
    ) -> httpx.Response:
        """Execute a streaming request with 429 retry, awaiting_response timeout, and cancel."""
        return await self._retry_429(
            cancel=cancel,
            overall_deadline=None,
            timeout_phase=UpstreamTimeoutPhase.AWAITING_RESPONSE,
            client=self._stream,
            build_request=build_request,
        )

    async def _retry_429(
        self,
        cancel: CancellationToken | None,
        overall_deadline: float | None,
        timeout_phase: UpstreamTimeoutPhase,
        client: httpx.AsyncClient,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
    ) -> httpx.Response:
        loop = asyncio.get_running_loop()
        attempt = 0
        while True:
            if cancel is not None and cancel.is_cancelled:
                raise LlmProviderError.cancelled()

            if overall_deadline is not None:
                step_timeout = overall_deadline - loop.time()
                if step_timeout <= 0.0:
                    raise LlmProviderError.upstream_timeout(timeout_phase)
            else:
                step_timeout = self._options.awaiting_response

            req = build_request(client)
            resp = await cancel_or(
                cancel,
                self._send_once(client, req, step_timeout, timeout_phase),
            )

            if resp.status_code != 429 or attempt >= self._options.max_rate_limit_retries:
                return resp

            raw_ra = resp.headers.get("retry-after")
            parsed_delay = (
                parse_retry_after(raw_ra, time.time(), self._options.max_retry_after)
                if raw_ra is not None
                else None
            )
            delay = (
                parsed_delay
                if parsed_delay is not None
                else exponential_backoff(
                    attempt,
                    self._options.retry_backoff_base,
                    self._options.retry_backoff_ceiling,
                )
            )
            await resp.aclose()
            attempt += 1

            if delay > 0.0:
                if overall_deadline is not None:
                    rem = overall_deadline - loop.time()
                    if rem <= 0.0:
                        raise LlmProviderError.upstream_timeout(timeout_phase)
                    if delay >= rem:
                        await cancel_or(cancel, asyncio.sleep(rem))
                        raise LlmProviderError.upstream_timeout(timeout_phase)
                await cancel_or(cancel, asyncio.sleep(delay))

    async def _send_once(
        self,
        client: httpx.AsyncClient,
        req: httpx.Request,
        step_timeout: float,
        timeout_phase: UpstreamTimeoutPhase,
    ) -> httpx.Response:
        try:
            async with asyncio.timeout(step_timeout):
                return await client.send(req, stream=True)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LlmProviderError.upstream_timeout(timeout_phase) from exc
        except httpx.HTTPError as exc:
            raise LlmProviderError.http(str(exc)) from exc

    async def read_error_body(
        self,
        resp: httpx.Response,
        cancel: CancellationToken | None,
    ) -> bytes:
        """Read a non-2xx streaming error body bounded by cancel, awaiting_response, and 1 MiB."""
        try:
            return await cancel_or(
                cancel,
                self._read_capped_error_body(resp, self._options.awaiting_response),
            )
        finally:
            await resp.aclose()

    async def _read_capped_error_body(self, resp: httpx.Response, timeout_s: float) -> bytes:
        buf = bytearray()
        try:
            async with asyncio.timeout(timeout_s):
                async for chunk in resp.aiter_bytes():
                    remaining = MAX_ERROR_BODY_BYTES - len(buf)
                    if remaining <= 0:
                        break
                    buf.extend(chunk[:remaining])
                    if len(buf) >= MAX_ERROR_BODY_BYTES:
                        break
            return bytes(buf)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.AWAITING_RESPONSE) from exc
        except httpx.HTTPError as exc:
            raise LlmProviderError.http(str(exc)) from exc

    async def iter_sse_stream(
        self,
        resp: httpx.Response,
        initial_chunks: Sequence[StreamingChunk],
        cancel: CancellationToken | None,
        translate: Callable[[SseEvent], list[StreamingChunk]],
    ) -> AsyncIterator[StreamingChunk]:
        """Drive an HTTP SSE stream with raw-byte stream_idle liveness and biased cancellation."""
        idle = self._options.stream_idle
        parser = SseParser()
        try:
            for chunk in initial_chunks:
                if cancel is not None and cancel.is_cancelled:
                    raise LlmProviderError.cancelled()
                yield chunk

            byte_iter = resp.aiter_bytes().__aiter__()
            while True:
                raw_bytes = await cancel_or(cancel, self._next_chunk_with_idle(byte_iter, idle))
                if raw_bytes is None:
                    try:
                        events = parser.finish()
                    except SseParseError as exc:
                        raise exc.to_provider_error() from exc
                    for ev in events:
                        for c in translate(ev):
                            yield c
                    return

                try:
                    events = parser.push_bytes(raw_bytes)
                except SseParseError as exc:
                    raise exc.to_provider_error() from exc
                for ev in events:
                    for c in translate(ev):
                        yield c
        finally:
            await resp.aclose()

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
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.STREAM_IDLE) from exc
        except httpx.HTTPError as exc:
            raise LlmProviderError.http(str(exc)) from exc

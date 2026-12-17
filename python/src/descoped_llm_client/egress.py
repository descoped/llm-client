from __future__ import annotations

import asyncio
import contextlib
import email.utils
import re
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
    Sequence,
)
from datetime import UTC
from typing import Any, Self, TypeVar

import httpx

from descoped_llm_client.error import LlmProviderError, UpstreamTimeoutPhase
from descoped_llm_client.observer import RetrySource, RetryWait, active, attempt_end
from descoped_llm_client.provider import CancellationToken, ClientOptions
from descoped_llm_client.sse import SseEvent, SseParseError, SseParser
from descoped_llm_client.types import StreamingChunk

MAX_ERROR_BODY_BYTES: int = 1_048_576

# Largest unary response body that is buffered (spec §6.1); a larger one fails closed as `parse`.
MAX_RESPONSE_BODY_BYTES: int = 33_554_432

_SAFE_EXACT_HEADERS: frozenset[str] = frozenset(
    {
        "retry-after",
        "request-id",
        "anthropic-request-id",
        "x-request-id",
    }
)
_SAFE_PREFIX_HEADERS: tuple[str, ...] = ("x-ratelimit", "anthropic-ratelimit")
# A value is reported verbatim only if every character is visible ASCII or HTAB (spec §6.3).
_SAFE_VALUE = re.compile(r"[\x20-\x7e\t]*")

T = TypeVar("T")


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


async def _drain_cancel_task(cancel_task: asyncio.Task[None]) -> None:
    if not cancel_task.done():
        cancel_task.cancel()
    # asyncio.wait never raises cancel_task's own cancellation, but a cancel aimed at the caller
    # while it waits here still propagates (suppressing CancelledError would swallow it).
    await asyncio.wait((cancel_task,))


async def cancel_or(
    cancel: CancellationToken | None,
    coro: Coroutine[Any, Any, T],
    *,
    on_discard: Callable[[T], Awaitable[None]] | None = None,
) -> T:
    """Biased cancellation race: cooperative CancellationToken wins same-poll ties.

    Cooperative cancellation via ``CancellationToken`` raises ``LlmProviderError.cancelled()``.
    Native ``asyncio.CancelledError`` cancels and drains in-flight work, invokes ``on_discard``
    if a resource was produced on the same tick, and re-raises ``asyncio.CancelledError``
    verbatim so ``asyncio.timeout``, ``asyncio.wait_for``, and ``asyncio.TaskGroup`` operate
    per Python 3.11+ structured concurrency rules (spec/v0.1.md §1.7).
    """
    if cancel is not None and cancel.is_cancelled:
        coro.close()
        raise LlmProviderError.cancelled()

    if cancel is None:
        return await coro

    work_task: asyncio.Task[T] = asyncio.create_task(coro)
    cancel_task: asyncio.Task[None] = asyncio.create_task(cancel.wait())
    try:
        done, _pending = await asyncio.wait(
            {work_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel.is_cancelled or cancel_task in done:
            await _drain_and_discard(work_task, on_discard)
            await _drain_cancel_task(cancel_task)
            raise LlmProviderError.cancelled()

        await _drain_cancel_task(cancel_task)
        return work_task.result()
    except asyncio.CancelledError:
        await _drain_and_discard(work_task, on_discard)
        await _drain_cancel_task(cancel_task)
        raise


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
    # Only ASCII space and tab are trimmed (RFC 9110 OWS), never Unicode whitespace.
    trimmed = header_value.strip(" \t")
    if not trimmed or not trimmed.isascii():
        return None
    if all("0" <= ch <= "9" for ch in trimmed):
        # A huge delta-seconds is capped like any other. More than 20 significant digits exceeds
        # u64, so it exceeds any cap, and int() refuses very long strings, so it is not converted.
        significant = trimmed.lstrip("0")
        if len(significant) > 20:
            return max_retry_after
        return float(min(int(significant or "0"), max_retry_after))
    try:
        dt = email.utils.parsedate_to_datetime(trimmed)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    try:
        delta = dt.timestamp() - now_epoch_s
    except (OverflowError, ValueError):
        return None
    if delta <= 0.0:
        return 0.0
    return min(delta, max_retry_after)


def capture_safe_headers(
    headers: httpx.Headers | Mapping[str, str],
) -> dict[str, str]:
    """Extract only the 6-item safe diagnostic header allowlist (spec/v0.1.md §6.3)."""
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


def classify_generic_status(
    status: int,
    headers: httpx.Headers,
    message: str,
    max_retry_after: float,
) -> LlmProviderError:
    """Generic non-2xx HTTP status classification after provider-specific checks."""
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


class ChunkStream(AsyncIterator[StreamingChunk]):
    """Async iterator over streaming chunks that owns the underlying HTTP response.

    Calling ``aclose()`` or exiting ``async with`` always closes the underlying
    HTTP response, even if iteration never started.
    """

    def __init__(
        self,
        resp: httpx.Response,
        gen: AsyncGenerator[StreamingChunk, None],
    ) -> None:
        self._resp = resp
        self._gen = gen
        self._closed = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamingChunk:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await self._gen.__anext__()
        except StopAsyncIteration:
            await self.aclose()
            raise
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._gen.aclose()
        finally:
            await self._resp.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()


def _transport_error_text(exc: httpx.HTTPError) -> str:
    """Message for a transport failure.

    h11 puts a rejected header value (which can be the API key) into its exception text, and httpx
    re-raises it as `LocalProtocolError`, so that class gets a fixed message. Other transport
    messages carry no request data.
    """
    if isinstance(exc, httpx.LocalProtocolError):
        return "invalid HTTP request (local protocol error)"
    return str(exc)


class HttpEgress:
    """Shared async HTTP transport with configured timeouts, 429 retry, and SSE streaming."""

    def __init__(self, options: ClientOptions) -> None:
        if options.observer is not None:
            # Only `create_provider` attaches an observer (spec §6.5); a concrete adapter built
            # directly would silently drop it.
            raise LlmProviderError.configuration(
                "ClientOptions.observer is honoured by create_provider only"
            )
        self._options = options
        timeout = httpx.Timeout(
            connect=options.connect_timeout,
            read=None,
            write=options.connect_timeout,
            pool=options.connect_timeout,
        )
        # Plain http:// reaches only loopback (spec §2.3) and never goes through a proxy
        # (spec §6.1): the `None` mount sends it direct whatever HTTP_PROXY or ALL_PROXY say.
        # No client-side connection cap (httpx defaults to 100): a call past it would wait for a
        # free connection and fail as upstream_timeout without being sent.
        self._client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            mounts={"http://": None},
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
        )

    @property
    def options(self) -> ClientOptions:
        return self._options

    async def aclose(self) -> None:
        await self._client.aclose()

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
            client=self._client,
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
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    if not resp.is_success:
                        # An upstream error body is only read up to 1 MiB, then truncated.
                        buf.extend(chunk[: MAX_ERROR_BODY_BYTES - len(buf)])
                        if len(buf) >= MAX_ERROR_BODY_BYTES:
                            break
                        continue
                    if len(buf) + len(chunk) > MAX_RESPONSE_BODY_BYTES:
                        raise LlmProviderError.parse(
                            f"response body exceeds {MAX_RESPONSE_BODY_BYTES} bytes"
                        )
                    buf.extend(chunk)
                return bytes(buf)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LlmProviderError.upstream_timeout(UpstreamTimeoutPhase.REQUEST_DEADLINE) from exc
        except httpx.HTTPError as exc:
            raise LlmProviderError.http(_transport_error_text(exc)) from exc

    async def send_stream_with_retry(
        self,
        cancel: CancellationToken | None,
        build_request: Callable[[httpx.AsyncClient], httpx.Request],
    ) -> httpx.Response:
        """Execute a streaming request with 429 retry, awaiting_response timeout, and cancel."""

        def identity_encoded(client: httpx.AsyncClient) -> httpx.Request:
            # Stream idle is measured on raw wire bytes, so the body must not be content-encoded.
            req = build_request(client)
            req.headers["accept-encoding"] = "identity"  # replaces httpx's gzip/deflate default
            return req

        resp = await self._retry_429(
            cancel=cancel,
            overall_deadline=None,
            timeout_phase=UpstreamTimeoutPhase.AWAITING_RESPONSE,
            client=self._client,
            build_request=identity_encoded,
        )
        # A server that ignores `identity` would feed compressed bytes to the SSE parser: refuse.
        if resp.is_success and any(
            token.strip() and token.strip().lower() != "identity"
            for value in resp.headers.get_list("content-encoding")
            for token in value.split(",")
        ):
            await resp.aclose()
            raise LlmProviderError.parse(
                "streaming response is content-encoded although identity was requested"
            )
        return resp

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
            if client.is_closed:
                # Closed while waiting out a 429: fail like any call on a closed provider.
                raise LlmProviderError.configuration("provider has been closed")

            if overall_deadline is not None:
                step_timeout = overall_deadline - loop.time()
                if step_timeout <= 0.0:
                    raise LlmProviderError.upstream_timeout(timeout_phase)
            else:
                step_timeout = self._options.awaiting_response

            url_error: str | None = None
            try:
                req = build_request(client)
            except (httpx.InvalidURL, UnicodeError) as exc:
                # A URL httpx refuses (a bad IPv6 literal, an xn-- label that is not IDNA); nothing
                # is sent. The body is encoded by the adapters (json_body). Raised outside the
                # handler so the builtin error, which holds the URL, is not chained.
                url_error = type(exc).__name__
            if url_error is not None:
                raise LlmProviderError.configuration(f"request URL is not usable: {url_error}")
            sent_at = time.monotonic()
            try:
                resp = await cancel_or(
                    cancel,
                    self._send_once(client, req, step_timeout, timeout_phase),
                    on_discard=lambda r: r.aclose(),
                )
            except BaseException:
                attempt_end(None, {}, time.monotonic() - sent_at, None)
                raise
            head_seconds = time.monotonic() - sent_at
            safe = capture_safe_headers(resp.headers) if active() else {}

            if resp.status_code != 429 or attempt >= self._options.max_rate_limit_retries:
                attempt_end(resp.status_code, safe, head_seconds, None)
                return resp

            try:
                raw_ra = resp.headers.get("retry-after")
            finally:
                await resp.aclose()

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
            attempt_end(
                429,
                safe,
                head_seconds,
                RetryWait(
                    round(delay * 1000),
                    RetrySource.RETRY_AFTER if parsed_delay is not None else RetrySource.BACKOFF,
                ),
            )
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
            raise LlmProviderError.http(_transport_error_text(exc)) from exc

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
            raise LlmProviderError.http(_transport_error_text(exc)) from exc

    def iter_sse_stream(
        self,
        resp: httpx.Response,
        initial_chunks: Sequence[StreamingChunk],
        cancel: CancellationToken | None,
        translate: Callable[[SseEvent], list[StreamingChunk]],
    ) -> ChunkStream:
        """Drive an HTTP SSE stream with raw-byte stream_idle liveness and biased cancellation."""
        return ChunkStream(
            resp,
            self._sse_chunk_generator(resp, initial_chunks, cancel, translate),
        )

    async def _sse_chunk_generator(
        self,
        resp: httpx.Response,
        initial_chunks: Sequence[StreamingChunk],
        cancel: CancellationToken | None,
        translate: Callable[[SseEvent], list[StreamingChunk]],
    ) -> AsyncGenerator[StreamingChunk, None]:
        idle = self._options.stream_idle
        parser = SseParser()
        try:
            for chunk in initial_chunks:
                if cancel is not None and cancel.is_cancelled:
                    raise LlmProviderError.cancelled()
                yield chunk

            byte_iter = resp.aiter_raw().__aiter__()
            while True:
                raw_bytes = await cancel_or(cancel, self._next_chunk_with_idle(byte_iter, idle))
                if raw_bytes is None:
                    try:
                        events = parser.finish()
                    except SseParseError as exc:
                        raise exc.to_provider_error() from exc
                    for ev in events:
                        for c in translate(ev):
                            if cancel is not None and cancel.is_cancelled:
                                raise LlmProviderError.cancelled()
                            yield c
                    return

                try:
                    events = parser.push_bytes(raw_bytes)
                except SseParseError as exc:
                    raise exc.to_provider_error() from exc
                for ev in events:
                    for c in translate(ev):
                        if cancel is not None and cancel.is_cancelled:
                            raise LlmProviderError.cancelled()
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
            raise LlmProviderError.http(_transport_error_text(exc)) from exc

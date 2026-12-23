"""The trace context of a request (`spec/v0.3.md` §6.7)."""

from __future__ import annotations

import re
from collections.abc import Callable, Coroutine
from dataclasses import dataclass

_TRACEPARENT = re.compile(
    r"(?!ff)[0-9a-f]{2}-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}"
)
#: Printable ASCII, not blank, with no space at either end.
_TRACESTATE = re.compile(r"(?! )[\x20-\x7e]+(?<! )")


@dataclass(frozen=True, slots=True)
class TraceContext:
    """The W3C Trace Context (https://www.w3.org/TR/trace-context/) headers of one HTTP
    attempt."""

    traceparent: str
    tracestate: str | None = None


def trace_headers(source: Callable[[], TraceContext | None] | None) -> dict[str, str]:
    """The headers of what ``source`` gives, those whose values pass their check. A source that
    raises, or returns anything but None or a `TraceContext`, gives none."""
    if source is None:
        return {}
    # `Exception` only: a native `asyncio.CancelledError` must still propagate (spec §1.7).
    try:
        given: object = source()
        if isinstance(given, Coroutine):
            given.close()  # never awaited, which Python would warn about
    except Exception:
        return {}
    if not isinstance(given, TraceContext) or not _is_valid(_TRACEPARENT, given.traceparent):
        return {}
    headers = {"traceparent": given.traceparent}
    if given.tracestate is not None and _is_valid(_TRACESTATE, given.tracestate):
        headers["tracestate"] = given.tracestate
    return headers


def _is_valid(form: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and form.fullmatch(value) is not None

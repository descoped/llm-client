from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, assert_never

from descoped_llm_client.error import LlmProviderError

# Caps one line in UTF-8 bytes, its terminator excluded; as large as an event, because vendors send
# a whole event as one `data:` line (spec §3).
MAX_SSE_LINE_BYTES: int = 33_554_432
# Caps one event's data (its `data:` values joined with `\n`) in UTF-8 bytes; equal to the unary
# body cap so a stream accepts every response that dispatch accepts (spec §3).
MAX_SSE_EVENT_BYTES: int = 33_554_432


@dataclass(frozen=True, slots=True)
class SseEvent:
    event: str | None
    data: str


@dataclass(frozen=True, slots=True)
class LineTooLongDetail:
    kind: Literal["line_too_long"] = "line_too_long"


@dataclass(frozen=True, slots=True)
class EventTooLargeDetail:
    kind: Literal["event_too_large"] = "event_too_large"


SseParseErrorDetail: TypeAlias = LineTooLongDetail | EventTooLargeDetail


class SseParseError(Exception):
    """Error raised by the bounded SSE parser."""

    def __init__(self, detail: SseParseErrorDetail) -> None:
        self.detail: SseParseErrorDetail = detail
        match detail:
            case LineTooLongDetail():
                msg = "SSE line exceeded maximum length of 33,554,432 bytes"
            case EventTooLargeDetail():
                msg = "SSE event data exceeded maximum size of 33,554,432 bytes"
            case _:
                assert_never(detail)
        super().__init__(msg)

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild from the detail, since args holds only the formatted message.

        pickle and copy keep the detail; __cause__, __context__ and __notes__ are not carried.
        """
        return (type(self), (self.detail,))

    def to_provider_error(self) -> LlmProviderError:
        return LlmProviderError.parse(str(self))


class SseParser:
    """Incremental bounded WHATWG-subset SSE parser (spec/v0.1.md §3)."""

    def __init__(self) -> None:
        self._line_buf: bytearray = bytearray()
        self._started = False
        self._event: str | None = None
        self._data_lines: list[str] = []
        # UTF-8 bytes of _data_lines joined with "\n".
        self._data_bytes = 0

    def push_bytes(self, data: bytes | bytearray | memoryview) -> list[SseEvent]:
        """Feed raw bytes and emit any completed SseEvents.

        MAX_SSE_LINE_BYTES caps content bytes excluding the trailing `\\r\\n` or `\\n` terminator.
        """
        events: list[SseEvent] = []
        raw = bytes(data)
        pos = 0
        n = len(raw)

        while pos < n:
            nl = raw.find(b"\n", pos)
            if nl == -1:
                segment = raw[pos:]
                new_len = len(self._line_buf) + len(segment)
                if new_len > MAX_SSE_LINE_BYTES + 1 or (
                    new_len == MAX_SSE_LINE_BYTES + 1 and segment[-1] != 0x0D
                ):
                    raise SseParseError(LineTooLongDetail())
                self._line_buf.extend(segment)
                break

            segment = raw[pos:nl]
            pos = nl + 1
            new_len = len(self._line_buf) + len(segment)
            if new_len > MAX_SSE_LINE_BYTES + 1:
                raise SseParseError(LineTooLongDetail())
            self._line_buf.extend(segment)
            if self._line_buf and self._line_buf[-1] == 0x0D:
                self._line_buf.pop()
            if len(self._line_buf) > MAX_SSE_LINE_BYTES:
                raise SseParseError(LineTooLongDetail())
            line = self._line_buf.decode("utf-8", errors="replace")
            self._line_buf.clear()
            ev = self._process_line(line)
            if ev is not None:
                events.append(ev)

        return events

    def finish(self) -> list[SseEvent]:
        """Flush any buffered line and unterminated event at EOF."""
        events: list[SseEvent] = []
        if self._line_buf:
            if self._line_buf[-1] == 0x0D:
                self._line_buf.pop()
            if len(self._line_buf) > MAX_SSE_LINE_BYTES:
                raise SseParseError(LineTooLongDetail())
            line = self._line_buf.decode("utf-8", errors="replace")
            self._line_buf.clear()
            ev = self._process_line(line)
            if ev is not None:
                events.append(ev)
        ev = self._flush_event()
        if ev is not None:
            events.append(ev)
        return events

    def _process_line(self, line: str) -> SseEvent | None:
        # A byte order mark is discarded at the very start of the stream, nowhere else (WHATWG).
        if not self._started:
            self._started = True
            line = line.removeprefix("\ufeff")
        if not line:
            return self._flush_event()
        if line.startswith(":"):
            return None
        if ":" in line:
            field_name, raw_val = line.split(":", 1)
            val = raw_val[1:] if raw_val.startswith(" ") else raw_val
        else:
            field_name = line
            val = ""

        if field_name == "data":
            self._data_bytes += (1 if self._data_lines else 0) + len(val.encode("utf-8"))
            if self._data_bytes > MAX_SSE_EVENT_BYTES:
                raise SseParseError(EventTooLargeDetail())
            self._data_lines.append(val)
        elif field_name == "event":
            self._event = val
        return None

    def _flush_event(self) -> SseEvent | None:
        if not self._data_lines and self._event is None:
            return None
        data = "\n".join(self._data_lines)
        self._data_lines.clear()
        self._data_bytes = 0
        event = self._event
        self._event = None
        return SseEvent(event=event, data=data)

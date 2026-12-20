package io.descoped.llm.client.streaming;

import io.descoped.llm.client.error.SseParseError;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.jspecify.annotations.Nullable;
import java.util.Objects;

/**
 * Incremental bounded WHATWG-subset SSE parser ({@code spec/v0.1.md} §3).
 *
 * <p>Enforces {@link #MAX_SSE_LINE_BYTES} (32 MiB) excluding the trailing {@code \r\n} or {@code \n}
 * terminator so exact 32 MiB CRLF lines succeed while 32 MiB + 1 byte fails immediately with
 * {@link SseParseError#LINE_TOO_LONG}, and {@link #MAX_SSE_EVENT_BYTES} (32 MiB) on one event's
 * data so a stream of {@code data:} lines with no blank line fails with {@link
 * SseParseError#EVENT_TOO_LARGE}.
 */
public final class SseParser {
    /**
     * Maximum line length in UTF-8 bytes, its terminator excluded (32 MiB): as large as an event,
     * because vendors send a whole event as one {@code data:} line.
     */
    public static final int MAX_SSE_LINE_BYTES = 33_554_432;

    /**
     * Maximum UTF-8 bytes of one event's data (its {@code data:} values joined with {@code \n}),
     * equal to the unary body cap so a stream accepts every response that dispatch accepts (32
     * MiB).
     */
    public static final int MAX_SSE_EVENT_BYTES = 33_554_432;

    private final ByteArrayOutputStream lineBuf = new ByteArrayOutputStream(256);
    private byte lastByte = 0;
    private boolean started;
    private @Nullable String event;
    private final List<String> dataLines = new ArrayList<>();
    // UTF-8 bytes of dataLines joined with "\n".
    private long dataBytes;

    /** Creates a fresh incremental SSE parser. */
    public SseParser() {}

    /**
     * Feeds raw bytes into the parser and returns any completed {@link SseEvent} frames.
     *
     * @param bytes raw wire bytes
     * @return list of completed SSE events
     * @throws io.descoped.llm.client.error.SseParseException if any line exceeds 32 MiB or an event's
     *     data exceeds 32 MiB
     */
    public List<SseEvent> pushBytes(byte[] bytes) {
        Objects.requireNonNull(bytes, "bytes");
        return pushBytes(bytes, 0, bytes.length);
    }

    /**
     * Feeds a slice of raw bytes into the parser and returns any completed {@link SseEvent} frames.
     *
     * @param bytes raw wire buffer
     * @param offset start offset
     * @param length number of bytes
     * @return list of completed SSE events
     * @throws io.descoped.llm.client.error.SseParseException if any line exceeds 32 MiB or an event's
     *     data exceeds 32 MiB
     */
    public List<SseEvent> pushBytes(byte[] bytes, int offset, int length) {
        Objects.requireNonNull(bytes, "bytes");
        List<SseEvent> events = new ArrayList<>();
        int end = offset + length;
        for (int i = offset; i < end; i++) {
            byte b = bytes[i];
            if (b == '\n') {
                byte[] raw = lineBuf.toByteArray();
                int len = raw.length;
                if (len > 0 && raw[len - 1] == '\r') {
                    len--;
                }
                if (len > MAX_SSE_LINE_BYTES) {
                    throw SseParseError.LINE_TOO_LONG.toException();
                }
                String line = new String(raw, 0, len, StandardCharsets.UTF_8);
                lineBuf.reset();
                lastByte = 0;
                SseEvent ev = processLine(line);
                if (ev != null) {
                    events.add(ev);
                }
            } else {
                lineBuf.write(b);
                lastByte = b;
                int size = lineBuf.size();
                // Allow one extra byte while it could still be the '\r' of a "\r\n" terminator.
                boolean overLimit =
                        size > MAX_SSE_LINE_BYTES + 1
                                || (size == MAX_SSE_LINE_BYTES + 1 && lastByte != '\r');
                if (overLimit) {
                    throw SseParseError.LINE_TOO_LONG.toException();
                }
            }
        }
        return events;
    }

    /**
     * Flushes any buffered unterminated line and buffered event at EOF.
     *
     * @return remaining SSE events
     * @throws io.descoped.llm.client.error.SseParseException if the buffered line exceeds 32 MiB or
     *     the event's data exceeds 32 MiB
     */
    public List<SseEvent> finish() {
        List<SseEvent> events = new ArrayList<>();
        if (lineBuf.size() > 0) {
            byte[] raw = lineBuf.toByteArray();
            int len = raw.length;
            if (len > 0 && raw[len - 1] == '\r') {
                len--;
            }
            if (len > MAX_SSE_LINE_BYTES) {
                throw SseParseError.LINE_TOO_LONG.toException();
            }
            String line = new String(raw, 0, len, StandardCharsets.UTF_8);
            lineBuf.reset();
            lastByte = 0;
            SseEvent ev = processLine(line);
            if (ev != null) {
                events.add(ev);
            }
        }
        SseEvent rem = flushEvent();
        if (rem != null) {
            events.add(rem);
        }
        return events;
    }

    private @Nullable SseEvent processLine(String rawLine) {
        String line = rawLine;
        // A byte order mark is discarded at the very start of the stream, nowhere else (WHATWG).
        if (!started) {
            started = true;
            if (line.startsWith("\uFEFF")) {
                line = line.substring(1);
            }
        }
        if (line.isEmpty()) {
            return flushEvent();
        }
        if (line.charAt(0) == ':') {
            return null;
        }
        int colon = line.indexOf(':');
        String field;
        String rawVal;
        if (colon >= 0) {
            field = line.substring(0, colon);
            rawVal = line.substring(colon + 1);
            if (!rawVal.isEmpty() && rawVal.charAt(0) == ' ') {
                rawVal = rawVal.substring(1);
            }
        } else {
            field = line;
            rawVal = "";
        }
        switch (field) {
            case "data" -> {
                dataBytes +=
                        (dataLines.isEmpty() ? 0 : 1)
                                + rawVal.getBytes(StandardCharsets.UTF_8).length;
                if (dataBytes > MAX_SSE_EVENT_BYTES) {
                    throw SseParseError.EVENT_TOO_LARGE.toException();
                }
                dataLines.add(rawVal);
            }
            case "event" -> event = rawVal;
            default -> {}
        }
        return null;
    }

    private @Nullable SseEvent flushEvent() {
        if (dataLines.isEmpty() && event == null) {
            return null;
        }
        String data = String.join("\n", dataLines);
        dataLines.clear();
        dataBytes = 0;
        String ev = event;
        event = null;
        return new SseEvent(ev, data);
    }
}

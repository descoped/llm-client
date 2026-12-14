package io.descoped.llm.client.streaming;

import java.util.Objects;

/**
 * Parsed Server-Sent Event frame ({@code spec/v0.1.md} §3).
 *
 * @param event optional {@code event:} field value (null if omitted)
 * @param data joined {@code data:} lines
 */
public record SseEvent(String event, String data) {
    /** Compact constructor checking non-null data. */
    public SseEvent {
        Objects.requireNonNull(data, "data");
    }
}

package io.descoped.llm.client.streaming;

import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * Parsed Server-Sent Event frame ({@code spec/v0.3.md} §3).
 *
 * @param event optional {@code event:} field value (null if omitted)
 * @param data joined {@code data:} lines
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record SseEvent(@Nullable String event, String data) {
    /** Compact constructor checking non-null data. */
    public SseEvent {
        Objects.requireNonNull(data, "data");
    }
}

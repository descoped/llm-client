package io.descoped.llm.client.observer;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;

/**
 * The wait that follows a {@code 429} attempt that will be retried.
 *
 * @param delayMs the wait in milliseconds, after the {@code Retry-After} cap
 * @param source whether the wait came from {@code Retry-After} or from the client backoff
 */
public record RetryWait(long delayMs, RetrySource source) {

    /** Compact constructor rejecting a null source. */
    public RetryWait {
        Objects.requireNonNull(source, "source");
    }

    /**
     * Returns the normative JSON projection.
     *
     * @return JSON object with {@code delay_ms} and {@code source}
     */
    public JsonValue.JsonObject toJson() {
        return JsonValue.objectBuilder()
                .put("delay_ms", delayMs)
                .put("source", source.wireValue())
                .build();
    }
}

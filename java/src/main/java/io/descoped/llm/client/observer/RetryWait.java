package io.descoped.llm.client.observer;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;

/**
 * The wait the retry policy decided on after an attempt ({@code spec/v0.3.md} §6.2, §6.5).
 *
 * @param delayMs the wait in milliseconds, as the policy decided it
 * @param source whether the wait came from the delay hint or from the backoff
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

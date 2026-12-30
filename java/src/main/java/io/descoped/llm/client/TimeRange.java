package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * The time a web search is limited to ({@code spec/v0.3.md} §2.4): from {@code start} on and before
 * {@code end}, each an RFC 3339 date and time with its offset, such as {@code
 * 2026-12-01T00:00:00Z}.
 *
 * @param start first moment of the range
 * @param end first moment after the range
 */
public record TimeRange(String start, String end) {

    private static final String START_KEY = "start";

    private static final Set<String> KNOWN_FIELDS = Set.of(START_KEY, "end");

    /** Compact constructor refusing an absent bound. */
    public TimeRange {
        Objects.requireNonNull(start, START_KEY);
        Objects.requireNonNull(end, "end");
    }

    /**
     * Serializes this range to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return JsonValue.objectBuilder().put(START_KEY, start).put("end", end).build();
    }

    /**
     * Strictly parses a {@link TimeRange} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return time range
     */
    public static TimeRange fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TimeRange", KNOWN_FIELDS);
        return new TimeRange(fields.string(START_KEY), fields.string("end"));
    }
}

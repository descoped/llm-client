package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * What the provider counted for one call ({@code spec/v0.3.md} §2.4). A count it does not report is
 * {@code null}, never zero in its place.
 *
 * @param inputTokens total input tokens including cached tokens, or {@code null} when not reported
 * @param outputTokens total output tokens including billed reasoning tokens (never double-counted), or
 *     {@code null} when not reported
 * @param cachedTokens input tokens read from the provider's cache, or {@code null} when not reported
 * @param webSearchRequests searches the provider made, or {@code null} when not reported
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TokenUsage(
        @Nullable Long inputTokens,
        @Nullable Long outputTokens,
        @Nullable Long cachedTokens,
        @Nullable Long webSearchRequests) {
    private static final String INPUT_TOKENS = "input_tokens";
    private static final String OUTPUT_TOKENS = "output_tokens";
    private static final String CACHED_TOKENS = "cached_tokens";
    private static final String WEB_SEARCH_REQUESTS = "web_search_requests";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(INPUT_TOKENS, OUTPUT_TOKENS, CACHED_TOKENS, WEB_SEARCH_REQUESTS);

    /**
     * Creates usage without a search count.
     *
     * @param inputTokens total input tokens including cached tokens, or {@code null}
     * @param outputTokens total output tokens including billed reasoning tokens, or {@code null}
     * @param cachedTokens cached input tokens, or {@code null}
     */
    public TokenUsage(
            @Nullable Long inputTokens, @Nullable Long outputTokens, @Nullable Long cachedTokens) {
        this(inputTokens, outputTokens, cachedTokens, null);
    }

    /**
     * Serializes this usage record to JSON, without the counts that are not reported.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder out = JsonValue.objectBuilder();
        put(out, INPUT_TOKENS, inputTokens);
        put(out, OUTPUT_TOKENS, outputTokens);
        put(out, CACHED_TOKENS, cachedTokens);
        put(out, WEB_SEARCH_REQUESTS, webSearchRequests);
        return out.build();
    }

    private static void put(JsonValue.JsonObject.Builder out, String key, @Nullable Long count) {
        if (count != null) {
            out.put(key, count.longValue());
        }
    }

    /**
     * Strictly parses {@link TokenUsage} from JSON, refusing unknown fields, negative counts and an
     * object without a count.
     *
     * @param value JSON object
     * @return token usage
     */
    public static TokenUsage fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TokenUsage", KNOWN_FIELDS);
        TokenUsage usage = new TokenUsage(
                fields.optionalCount(INPUT_TOKENS, Long.MAX_VALUE),
                fields.optionalCount(OUTPUT_TOKENS, Long.MAX_VALUE),
                fields.optionalCount(CACHED_TOKENS, Long.MAX_VALUE),
                fields.optionalCount(WEB_SEARCH_REQUESTS, Long.MAX_VALUE));
        if (usage.equals(new TokenUsage(null, null, null))) {
            throw JsonFields.refused("TokenUsage must have a count");
        }
        return usage;
    }
}

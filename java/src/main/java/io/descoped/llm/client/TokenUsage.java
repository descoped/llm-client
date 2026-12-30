package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * What the provider counted for one call ({@code spec/v0.3.md} §2.4). A count it does not report is
 * {@code null}, never zero in its place.
 *
 * @param inputTokens total input tokens, those read from and written to a cache included, or {@code
 *     null} when not reported
 * @param outputTokens total output tokens including billed reasoning tokens (never double-counted), or
 *     {@code null} when not reported
 * @param cachedTokens input tokens read from the provider's cache, or {@code null} when not reported
 * @param cacheWriteTokens input tokens written to the provider's cache, which {@code cachedTokens} does
 *     not include, or {@code null} when not reported
 * @param webSearchRequests searches the provider made, or {@code null} when not reported
 * @param vendor what else the provider's usage says, as received, by the provider's own names; empty
 *     when there is nothing, and always in the events of an observer or a limiter
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TokenUsage(
        @Nullable Long inputTokens,
        @Nullable Long outputTokens,
        @Nullable Long cachedTokens,
        @Nullable Long cacheWriteTokens,
        @Nullable Long webSearchRequests,
        JsonValue.JsonObject vendor) {
    private static final String INPUT_TOKENS = "input_tokens";
    private static final String OUTPUT_TOKENS = "output_tokens";
    private static final String CACHED_TOKENS = "cached_tokens";
    private static final String CACHE_WRITE_TOKENS = "cache_write_tokens";
    private static final String WEB_SEARCH_REQUESTS = "web_search_requests";
    private static final String VENDOR_KEY = "vendor";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    INPUT_TOKENS,
                    OUTPUT_TOKENS,
                    CACHED_TOKENS,
                    CACHE_WRITE_TOKENS,
                    WEB_SEARCH_REQUESTS,
                    VENDOR_KEY);

    /** Compact constructor requiring {@code vendor}. */
    public TokenUsage {
        Objects.requireNonNull(vendor, VENDOR_KEY);
    }

    /**
     * Creates usage without the other counts and with an empty {@code vendor}.
     *
     * @param inputTokens total input tokens including cached tokens, or {@code null}
     * @param outputTokens total output tokens including billed reasoning tokens, or {@code null}
     * @param cachedTokens cached input tokens, or {@code null}
     */
    public TokenUsage(
            @Nullable Long inputTokens, @Nullable Long outputTokens, @Nullable Long cachedTokens) {
        this(inputTokens, outputTokens, cachedTokens, null, null, JsonValue.emptyObject());
    }

    /**
     * Serializes this usage record to JSON, without the counts that are not reported and without an
     * empty {@code vendor}.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(INPUT_TOKENS, inputTokens)
                .put(OUTPUT_TOKENS, outputTokens)
                .put(CACHED_TOKENS, cachedTokens)
                .put(CACHE_WRITE_TOKENS, cacheWriteTokens)
                .put(WEB_SEARCH_REQUESTS, webSearchRequests)
                .nonEmpty(VENDOR_KEY, vendor)
                .build();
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
                fields.optionalCount(INPUT_TOKENS),
                fields.optionalCount(OUTPUT_TOKENS),
                fields.optionalCount(CACHED_TOKENS),
                fields.optionalCount(CACHE_WRITE_TOKENS),
                fields.optionalCount(WEB_SEARCH_REQUESTS),
                fields.objectOrEmpty(VENDOR_KEY));
        if (!usage.hasCount()) {
            throw JsonFields.refused("TokenUsage must have a count");
        }
        return usage;
    }

    private boolean hasCount() {
        return inputTokens != null
                || outputTokens != null
                || cachedTokens != null
                || cacheWriteTokens != null
                || webSearchRequests != null;
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Normalized token usage accounting ({@code spec/v0.3.md} §2.4).
 *
 * @param inputTokens total input tokens including cached tokens
 * @param outputTokens total output tokens including billed reasoning tokens (never double-counted)
 * @param cachedTokens cached input tokens (0 if unreported)
 * @param webSearchRequests searches the provider reports; {@code null} when it reports no count
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TokenUsage(
        long inputTokens,
        long outputTokens,
        long cachedTokens,
        @Nullable Long webSearchRequests) {
    /** Zero token usage constant. */
    public static final TokenUsage ZERO = new TokenUsage(0L, 0L, 0L);

    private static final String INPUT_TOKENS = "input_tokens";
    private static final String OUTPUT_TOKENS = "output_tokens";
    private static final String CACHED_TOKENS = "cached_tokens";
    private static final String WEB_SEARCH_REQUESTS = "web_search_requests";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(INPUT_TOKENS, OUTPUT_TOKENS, CACHED_TOKENS, WEB_SEARCH_REQUESTS);

    /**
     * Creates usage without a search count.
     *
     * @param inputTokens total input tokens including cached tokens
     * @param outputTokens total output tokens including billed reasoning tokens
     * @param cachedTokens cached input tokens
     */
    public TokenUsage(long inputTokens, long outputTokens, long cachedTokens) {
        this(inputTokens, outputTokens, cachedTokens, null);
    }

    /**
     * Serializes this usage record to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder()
                        .put(INPUT_TOKENS, inputTokens)
                        .put(OUTPUT_TOKENS, outputTokens)
                        .put(CACHED_TOKENS, cachedTokens);
        if (webSearchRequests != null) {
            b.put(WEB_SEARCH_REQUESTS, webSearchRequests.longValue());
        }
        return b.build();
    }

    /**
     * Strictly parses {@link TokenUsage} from JSON, refusing unknown fields and negative counts.
     *
     * @param value JSON object
     * @return token usage
     */
    public static TokenUsage fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in TokenUsage")
                        .toException();
            }
        }
        long in =
                obj.getLong(INPUT_TOKENS)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage missing integer 'input_tokens'")
                                                .toException());
        long out =
                obj.getLong(OUTPUT_TOKENS)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage missing integer 'output_tokens'")
                                                .toException());
        long cached =
                obj.getLong(CACHED_TOKENS)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage missing integer 'cached_tokens'")
                                                .toException());
        if (in < 0 || out < 0 || cached < 0) {
            throw new LlmProviderError.Configuration("TokenUsage counts must be non-negative")
                    .toException();
        }
        Long searches =
                new JsonFields(obj, "TokenUsage")
                        .optionalCount(WEB_SEARCH_REQUESTS, Long.MAX_VALUE);
        return new TokenUsage(in, out, cached, searches);
    }
}

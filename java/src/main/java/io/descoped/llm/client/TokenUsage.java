package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Set;

/**
 * Normalized token usage accounting ({@code spec/v0.1.md} §2.4).
 *
 * @param inputTokens total input tokens including cached tokens
 * @param outputTokens total output tokens including billed reasoning tokens (never double-counted)
 * @param cachedTokens cached input tokens (0 if unreported)
 */
public record TokenUsage(long inputTokens, long outputTokens, long cachedTokens) {
    /** Zero token usage constant. */
    public static final TokenUsage ZERO = new TokenUsage(0L, 0L, 0L);

    private static final Set<String> KNOWN_FIELDS =
            Set.of("input_tokens", "output_tokens", "cached_tokens");

    /**
     * Serializes this usage record to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return JsonValue.objectBuilder()
                .put("input_tokens", inputTokens)
                .put("output_tokens", outputTokens)
                .put("cached_tokens", cachedTokens)
                .build();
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
                obj.getLong("input_tokens")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage missing integer 'input_tokens'")
                                                .toException());
        long out =
                obj.getLong("output_tokens")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage missing integer 'output_tokens'")
                                                .toException());
        long cached =
                obj.getLong("cached_tokens")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "TokenUsage missing integer 'cached_tokens'")
                                                .toException());
        if (in < 0 || out < 0 || cached < 0) {
            throw new LlmProviderError.Configuration("TokenUsage counts must be non-negative")
                    .toException();
        }
        return new TokenUsage(in, out, cached);
    }
}

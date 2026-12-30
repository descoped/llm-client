package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Set;

/**
 * Tokens of one {@code embed} call, which has no output tokens ({@code spec/v0.3.md} §7.2).
 *
 * @param inputTokens tokens of all texts together
 */
public record EmbeddingUsage(long inputTokens) {
    private static final String INPUT_TOKENS_KEY = "input_tokens";

    private static final Set<String> KNOWN_FIELDS = Set.of(INPUT_TOKENS_KEY);

    /**
     * Serializes this usage to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter().put(INPUT_TOKENS_KEY, inputTokens).build();
    }

    /**
     * Strictly parses a usage from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed usage
     */
    public static EmbeddingUsage fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "EmbeddingUsage", KNOWN_FIELDS);
        return new EmbeddingUsage(fields.count(INPUT_TOKENS_KEY));
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * What the provider counted for one {@code decide} call ({@code spec/v0.3.md} §7.6). A count it
 * does not report is {@code null}, never zero in its place.
 *
 * @param inputTokens tokens of the state and the questions
 * @param outputTokens tokens the model wrote, or {@code null} when not reported
 * @param cachedInputTokens input tokens read from the provider's cache, or {@code null} when not
 *     reported
 * @param vendor the fields of the provider's {@code usage} that no count here names, as received
 *     (a cost, for one); empty when there are none
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record DecisionUsage(
        long inputTokens,
        @Nullable Long outputTokens,
        @Nullable Long cachedInputTokens,
        JsonValue.JsonObject vendor) {
    private static final String INPUT_TOKENS_KEY = "input_tokens";
    private static final String OUTPUT_TOKENS_KEY = "output_tokens";
    private static final String CACHED_INPUT_TOKENS_KEY = "cached_input_tokens";
    private static final String VENDOR_KEY = "vendor";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(INPUT_TOKENS_KEY, OUTPUT_TOKENS_KEY, CACHED_INPUT_TOKENS_KEY, VENDOR_KEY);

    /** Compact constructor requiring {@code vendor}. */
    public DecisionUsage {
        Objects.requireNonNull(vendor, VENDOR_KEY);
    }

    /**
     * Returns the usage as an observer and a limiter get it ({@code spec/v0.3.md} §6.5).
     *
     * @return the token usage
     */
    public TokenUsage toTokenUsage() {
        return new TokenUsage(inputTokens, outputTokens, cachedInputTokens);
    }

    /**
     * Serializes this usage to its JSON form, without the counts that are not reported and without
     * an empty {@code vendor}.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(INPUT_TOKENS_KEY, inputTokens)
                .put(OUTPUT_TOKENS_KEY, outputTokens)
                .put(CACHED_INPUT_TOKENS_KEY, cachedInputTokens)
                .nonEmpty(VENDOR_KEY, vendor)
                .build();
    }

    /**
     * Strictly parses a usage from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed usage
     */
    public static DecisionUsage fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "DecisionUsage", KNOWN_FIELDS);
        return new DecisionUsage(
                fields.count(INPUT_TOKENS_KEY),
                fields.optionalCount(OUTPUT_TOKENS_KEY),
                fields.optionalCount(CACHED_INPUT_TOKENS_KEY),
                fields.objectOrEmpty(VENDOR_KEY));
    }
}

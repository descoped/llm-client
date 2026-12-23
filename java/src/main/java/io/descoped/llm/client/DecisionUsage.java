package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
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

    /** Compact constructor requiring {@code vendor}. */
    public DecisionUsage {
        Objects.requireNonNull(vendor, "vendor");
    }

    /**
     * Returns the usage as an observer and a limiter get it ({@code spec/v0.3.md} §6.5): a count
     * that is not reported is {@code 0} there.
     *
     * @return the token usage
     */
    public TokenUsage toTokenUsage() {
        return new TokenUsage(
                inputTokens,
                outputTokens == null ? 0L : outputTokens,
                cachedInputTokens == null ? 0L : cachedInputTokens);
    }

    /**
     * Serializes this usage to its JSON form, without the counts that are not reported and without
     * an empty {@code vendor}.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder out =
                JsonValue.objectBuilder().put("input_tokens", inputTokens);
        if (outputTokens != null) {
            out.put("output_tokens", (long) outputTokens);
        }
        if (cachedInputTokens != null) {
            out.put("cached_input_tokens", (long) cachedInputTokens);
        }
        if (!vendor.isEmpty()) {
            out.put("vendor", vendor);
        }
        return out.build();
    }
}

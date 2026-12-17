package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Optional sampling controls ({@code spec/v0.1.md} §2.4). Absent fields are omitted on wire.
 *
 * @param temperature optional sampling temperature
 * @param topP optional nucleus sampling top_p
 * @param topK optional top_k (Gemini / Anthropic only; rejected pre-flight on OpenAI-family)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record Sampling(
        @Nullable Double temperature, @Nullable Double topP, @Nullable Integer topK) {
    /** Empty default sampling controls. */
    public static final Sampling EMPTY = new Sampling(null, null, null);

    private static final Set<String> KNOWN_FIELDS = Set.of("temperature", "top_p", "top_k");

    /**
     * Validates the sampling controls: a JSON number is finite, and {@code top_k} is never
     * negative.
     *
     * @throws io.descoped.llm.client.error.LlmProviderException {@link
     *     LlmProviderError.Configuration} for a non-finite {@code temperature} or {@code top_p}, or
     *     a negative {@code top_k}
     */
    public Sampling {
        if (temperature != null && !Double.isFinite(temperature)) {
            throw new LlmProviderError.Configuration("sampling.temperature must be a finite number")
                    .toException();
        }
        if (topP != null && !Double.isFinite(topP)) {
            throw new LlmProviderError.Configuration("sampling.top_p must be a finite number")
                    .toException();
        }
        if (topK != null && topK < 0) {
            throw new LlmProviderError.Configuration("sampling.top_k must not be negative")
                    .toException();
        }
    }

    /**
     * Serializes non-null sampling fields to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder();
        if (temperature != null) {
            b.put("temperature", temperature);
        }
        if (topP != null) {
            b.put("top_p", topP);
        }
        if (topK != null) {
            b.put("top_k", topK.longValue());
        }
        return b.build();
    }

    /**
     * Strictly parses {@link Sampling} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return sampling record
     */
    public static Sampling fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "Sampling must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in Sampling")
                        .toException();
            }
        }
        Double temp = optDouble(obj.get("temperature"), "temperature");
        Double topP = optDouble(obj.get("top_p"), "top_p");
        Integer topK = optUnsignedInt(obj.get("top_k"), "top_k");
        return new Sampling(temp, topP, topK);
    }

    private static @Nullable Double optDouble(@Nullable JsonValue v, String field) {
        if (v == null || v.isNull()) {
            return null;
        }
        return v.asNumber()
                .map(JsonValue.JsonNumber::doubleValue)
                .orElseThrow(
                        () ->
                                new LlmProviderError.Configuration(
                                                "field '" + field + "' must be a number")
                                        .toException());
    }

    private static @Nullable Integer optUnsignedInt(@Nullable JsonValue v, String field) {
        if (v == null || v.isNull()) {
            return null;
        }
        long n =
                v.asNumber()
                        .flatMap(JsonValue.JsonNumber::exactLong)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "field '" + field + "' must be an integer")
                                                .toException());
        if (n < 0 || n > Integer.MAX_VALUE) {
            throw new LlmProviderError.Configuration(
                            "field '" + field + "' out of range: " + n)
                    .toException();
        }
        return (int) n;
    }
}

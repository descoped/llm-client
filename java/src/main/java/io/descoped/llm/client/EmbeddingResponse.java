package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * The vectors of an {@link EmbeddingRequest} ({@code spec/v0.3.md} §7.2). {@code equals}
 * compares the vectors by their numbers.
 *
 * @param embeddings one vector per text: {@code embeddings.get(i)} belongs to {@code inputs.get(i)}
 * @param model the model the provider names in its answer, or {@code null} when it names none
 * @param usage one count for the whole call, or {@code null} when the provider reports none
 * @param upstreamRoute optional routing metadata (OpenRouter's settled cost and receipt)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record EmbeddingResponse(
        List<float[]> embeddings,
        @Nullable String model,
        @Nullable EmbeddingUsage usage,
        @Nullable UpstreamRoute upstreamRoute) {
    private static final String EMBEDDINGS_KEY = "embeddings";
    private static final String MODEL_KEY = "model";
    private static final String USAGE_KEY = "usage";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(EMBEDDINGS_KEY, MODEL_KEY, USAGE_KEY, "upstream_route");

    /** Compact constructor taking an immutable copy of the list. */
    public EmbeddingResponse {
        embeddings = List.copyOf(Objects.requireNonNull(embeddings, EMBEDDINGS_KEY));
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof EmbeddingResponse(
                        var otherEmbeddings, var otherModel, var otherUsage, var otherRoute)
                && Arrays.deepEquals(embeddings.toArray(), otherEmbeddings.toArray())
                && Objects.equals(model, otherModel)
                && Objects.equals(usage, otherUsage)
                && Objects.equals(upstreamRoute, otherRoute);
    }

    @Override
    public int hashCode() {
        return Objects.hash(
                Arrays.deepHashCode(embeddings.toArray()), model, usage, upstreamRoute);
    }

    /**
     * Serializes this response to its JSON form, each number with the fewest digits that name the
     * binary32 value.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(EMBEDDINGS_KEY, embeddings.stream().map(EmbeddingResponse::numbers).toList())
                .put(MODEL_KEY, model)
                .put(USAGE_KEY, usage == null ? null : usage.toJson())
                .route(upstreamRoute)
                .build();
    }

    /**
     * Strictly parses a response from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed response
     */
    public static EmbeddingResponse fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "EmbeddingResponse", KNOWN_FIELDS);
        return new EmbeddingResponse(
                fields.list(EMBEDDINGS_KEY, EmbeddingResponse::vector),
                fields.optionalString(MODEL_KEY),
                fields.optionalOf(USAGE_KEY, EmbeddingUsage::fromJson),
                fields.route());
    }

    private static JsonValue numbers(float[] vector) {
        List<JsonValue> numbers = new ArrayList<>(vector.length);
        for (float number : vector) {
            numbers.add(JsonWriter.number(number));
        }
        return JsonValue.array(numbers);
    }

    private static float[] vector(JsonValue value) {
        List<JsonValue> numbers =
                value.asArray()
                        .orElseThrow(() -> JsonFields.refused("a vector must be an array"))
                        .elements();
        float[] vector = new float[numbers.size()];
        for (int i = 0; i < vector.length; i++) {
            vector[i] =
                    (float)
                            numbers.get(i)
                                    .asNumber()
                                    .map(JsonValue.JsonNumber::doubleValue)
                                    .orElse(Double.NaN)
                                    .doubleValue();
            if (!Float.isFinite(vector[i])) {
                throw JsonFields.refused("a vector must hold finite binary32 numbers");
            }
        }
        return vector;
    }
}

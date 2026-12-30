package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Texts to turn into vectors with {@link Embedder#embed(EmbeddingRequest, CancellationToken)}
 * ({@code spec/v0.3.md} §7.2).
 *
 * @param model model ID
 * @param inputs the texts, one vector each; nothing is split, and the provider limits how many one
 *     call takes
 * @param dimensions optional length of the vectors, for a model that can shorten them
 * @param inputType optional purpose of the texts in the provider's own words (Gemini {@code
 *     RETRIEVAL_QUERY}, Cohere through OpenRouter {@code search_query}); refused by providers
 *     without a field for it
 * @param providerOptions settings of the provider that the request has no field for, by its own
 *     names ({@code spec/v0.3.md} §7); default empty
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record EmbeddingRequest(
        String model,
        List<String> inputs,
        @Nullable Integer dimensions,
        @Nullable String inputType,
        JsonValue.JsonObject providerOptions) {
    private static final String MODEL_KEY = "model";
    private static final String INPUTS_KEY = "inputs";
    private static final String DIMENSIONS_KEY = "dimensions";
    private static final String INPUT_TYPE_KEY = "input_type";
    private static final String PROVIDER_OPTIONS_KEY = "provider_options";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(MODEL_KEY, INPUTS_KEY, DIMENSIONS_KEY, INPUT_TYPE_KEY, PROVIDER_OPTIONS_KEY);

    /** Compact constructor taking an immutable copy of the texts. */
    public EmbeddingRequest {
        Objects.requireNonNull(model, MODEL_KEY);
        inputs = List.copyOf(Objects.requireNonNull(inputs, INPUTS_KEY));
        providerOptions = providerOptions == null ? JsonValue.JsonObject.EMPTY : providerOptions;
    }

    /**
     * Creates a request for vectors of the model's own length.
     *
     * @param model model ID
     * @param inputs the texts
     */
    public EmbeddingRequest(String model, List<String> inputs) {
        this(model, inputs, null, null, JsonValue.JsonObject.EMPTY);
    }

    /**
     * Returns this request with the length of the vectors set.
     *
     * @param dimensions length of the vectors
     * @return the new request
     */
    public EmbeddingRequest withDimensions(int dimensions) {
        return new EmbeddingRequest(model, inputs, dimensions, inputType, providerOptions);
    }

    /**
     * Returns this request with the purpose of the texts set.
     *
     * @param inputType the purpose, in the provider's own words
     * @return the new request
     */
    public EmbeddingRequest withInputType(String inputType) {
        return new EmbeddingRequest(model, inputs, dimensions, inputType, providerOptions);
    }

    /**
     * Returns this request with settings of the provider that it has no field for; they cannot
     * replace a field.
     *
     * @param providerOptions the settings, by the provider's own names
     * @return the new request
     */
    public EmbeddingRequest withProviderOptions(JsonValue.JsonObject providerOptions) {
        return new EmbeddingRequest(
                model, inputs, dimensions, inputType, providerOptions);
    }

    /**
     * Strictly parses a request from a plain {@link Map}, refusing unknown fields.
     *
     * @param map plain parameter map
     * @return parsed request
     */
    public static EmbeddingRequest fromMap(Map<String, ? extends @Nullable Object> map) {
        return fromJson(JsonValue.fromJava(Objects.requireNonNull(map, "map")));
    }

    /**
     * Strictly parses a request from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed request
     */
    public static EmbeddingRequest fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "EmbeddingRequest", KNOWN_FIELDS);
        return new EmbeddingRequest(
                fields.string(MODEL_KEY),
                fields.strings(INPUTS_KEY),
                fields.optionalInt(DIMENSIONS_KEY),
                fields.optionalString(INPUT_TYPE_KEY),
                fields.objectOrEmpty(PROVIDER_OPTIONS_KEY));
    }

    /**
     * Serializes this request to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(MODEL_KEY, model)
                .put(INPUTS_KEY, inputs)
                .put(DIMENSIONS_KEY, dimensions)
                .put(INPUT_TYPE_KEY, inputType)
                .nonEmpty(PROVIDER_OPTIONS_KEY, providerOptions)
                .build();
    }
}

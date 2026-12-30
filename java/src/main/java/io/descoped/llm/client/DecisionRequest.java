package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Questions about one state, asked with {@link Decider#decide(DecisionRequest, CancellationToken)}
 * in one call ({@code spec/v0.3.md} §7.6).
 *
 * @param model model ID, always the caller's
 * @param state what the questions are about
 * @param questions the questions, in the order asked; each is answered on its own, about the same
 *     state
 * @param providerOptions settings of the provider that the request has no field for, by its own
 *     names ({@code spec/v0.3.md} §7); default empty
 */
public record DecisionRequest(
        String model,
        DecisionState state,
        List<Question> questions,
        JsonValue.JsonObject providerOptions) {
    private static final String MODEL_KEY = "model";
    private static final String STATE_KEY = "state";
    private static final String QUESTIONS_KEY = "questions";
    private static final String PROVIDER_OPTIONS_KEY = "provider_options";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(MODEL_KEY, STATE_KEY, QUESTIONS_KEY, PROVIDER_OPTIONS_KEY);

    /** Compact constructor taking an immutable copy of the questions. */
    public DecisionRequest {
        Objects.requireNonNull(model, MODEL_KEY);
        Objects.requireNonNull(state, STATE_KEY);
        questions = List.copyOf(Objects.requireNonNull(questions, QUESTIONS_KEY));
        providerOptions = providerOptions == null ? JsonValue.JsonObject.EMPTY : providerOptions;
    }

    /**
     * Creates a request without provider options.
     *
     * @param model model ID
     * @param state what the questions are about
     * @param questions the questions, in the order asked
     */
    public DecisionRequest(String model, DecisionState state, List<Question> questions) {
        this(model, state, questions, JsonValue.JsonObject.EMPTY);
    }

    /**
     * Returns this request with settings of the provider that it has no field for; they cannot
     * replace a field.
     *
     * @param providerOptions the settings, by the provider's own names
     * @return the new request
     */
    public DecisionRequest withProviderOptions(JsonValue.JsonObject providerOptions) {
        return new DecisionRequest(model, state, questions, providerOptions);
    }

    /**
     * Strictly parses a request from a plain {@link Map}, refusing unknown fields.
     *
     * @param map plain parameter map
     * @return parsed request
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static DecisionRequest fromMap(Map<String, ? extends @Nullable Object> map) {
        return fromJson(JsonValue.fromJava(Objects.requireNonNull(map, "map")));
    }

    /**
     * Strictly parses a request from JSON, refusing unknown fields in it, its state, a part of
     * the state, a question and an option.
     *
     * @param value JSON object
     * @return parsed request
     */
    public static DecisionRequest fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "DecisionRequest", KNOWN_FIELDS);
        return new DecisionRequest(
                fields.string(MODEL_KEY),
                DecisionState.fromJson(fields.object(STATE_KEY)),
                fields.list(QUESTIONS_KEY, Question::fromJson),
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
                .put(STATE_KEY, state.toJson())
                .put(QUESTIONS_KEY, questions.stream().map(Question::toJson).toList())
                .nonEmpty(PROVIDER_OPTIONS_KEY, providerOptions)
                .build();
    }
}

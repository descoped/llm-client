package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * The answers to a {@link DecisionRequest}, one per question in the order asked ({@code
 * spec/v0.3.md} §7.6).
 *
 * @param model the model the provider names in its answer, or {@code null} when it names none; it
 *     may be a version of the model asked for
 * @param answers one per question, in the order asked
 * @param usage what the provider counted, or {@code null} when it reports no input tokens
 * @param upstreamRoute OpenRouter's settled cost and receipt, read as on its chat; only the {@code
 *     openrouter} decider fills it, and it is {@code null} when the body has neither
 * @param vendor the fields of the answer's body that no field here names, as received; empty when
 *     there are none
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record DecisionResponse(
        @Nullable String model,
        List<Answer> answers,
        @Nullable DecisionUsage usage,
        @Nullable UpstreamRoute upstreamRoute,
        JsonValue.JsonObject vendor) {
    private static final String MODEL_KEY = "model";
    private static final String ANSWERS_KEY = "answers";
    private static final String USAGE_KEY = "usage";
    private static final String VENDOR_KEY = "vendor";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(MODEL_KEY, ANSWERS_KEY, USAGE_KEY, "upstream_route", VENDOR_KEY);

    /** Compact constructor taking an immutable copy of the answers. */
    public DecisionResponse {
        answers = List.copyOf(Objects.requireNonNull(answers, ANSWERS_KEY));
        Objects.requireNonNull(vendor, VENDOR_KEY);
    }

    /**
     * Returns the answer to the question {@code id}.
     *
     * @param id the question's id
     * @return its answer, or empty when no question has that id
     */
    public Optional<Answer> answer(String id) {
        return answers.stream().filter(answer -> answer.id().equals(id)).findFirst();
    }

    /**
     * Serializes this response to its JSON form, without the fields that are absent and without
     * an empty {@code vendor}.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(MODEL_KEY, model)
                .put(ANSWERS_KEY, answers.stream().map(Answer::toJson).toList())
                .put(USAGE_KEY, usage == null ? null : usage.toJson())
                .route(upstreamRoute)
                .nonEmpty(VENDOR_KEY, vendor)
                .build();
    }

    /**
     * Strictly parses a response from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed response
     */
    public static DecisionResponse fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "DecisionResponse", KNOWN_FIELDS);
        return new DecisionResponse(
                fields.optionalString(MODEL_KEY),
                fields.list(ANSWERS_KEY, Answer::fromJson),
                fields.optionalOf(USAGE_KEY, DecisionUsage::fromJson),
                fields.route(),
                fields.objectOrEmpty(VENDOR_KEY));
    }
}

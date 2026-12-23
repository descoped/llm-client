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
    private static final Set<String> KNOWN_FIELDS =
            Set.of("model", "answers", "usage", "upstream_route", "vendor");

    /** Compact constructor taking an immutable copy of the answers. */
    public DecisionResponse {
        answers = List.copyOf(Objects.requireNonNull(answers, "answers"));
        Objects.requireNonNull(vendor, "vendor");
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
                .put("model", model)
                .put("answers", answers.stream().map(Answer::toJson).toList())
                .put("usage", usage == null ? null : usage.toJson())
                .route(upstreamRoute)
                .nonEmpty("vendor", vendor)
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
                fields.optionalString("model"),
                fields.list("answers", Answer::fromJson),
                fields.optionalOf("usage", DecisionUsage::fromJson),
                fields.route(),
                fields.objectOrEmpty("vendor"));
    }
}

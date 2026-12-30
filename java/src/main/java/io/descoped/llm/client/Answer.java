package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * The provider's answer to one {@link Question}, a closed union of four kinds ({@code
 * spec/v0.3.md} §7.6). Every field is what the provider sent, and {@code null} when it sent none:
 * llm-client computes no probability, pick, score or confidence, and checks none against another.
 * A {@code confidence} is a different figure at each provider, so it means what its provider says.
 */
public sealed interface Answer
        permits Answer.YesNo, Answer.Choice, Answer.Score, Answer.Refused {

    /**
     * Returns the id of the question this answers.
     *
     * @return the question id
     */
    String id();

    /**
     * Returns the fields of the provider's answer that no field of the kind names, as received,
     * its {@code type} not among them; empty when there are none.
     *
     * @return the other fields
     */
    JsonValue.JsonObject vendor();

    /**
     * Serializes this answer to its JSON form, without the fields that are absent and without an
     * empty {@code vendor}.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonWriter out = new JsonWriter();
        switch (this) {
            case YesNo(var id, var probability, var confidence, _) ->
                    out.put("kind", "yes_no")
                            .put("id", id)
                            .put("probability", probability)
                            .put(SharedKeys.CONFIDENCE, confidence);
            case Choice(var id, var choice, var probabilities, var confidence, _) ->
                    out.put("kind", "choice")
                            .put("id", id)
                            .put(Choice.CHOICE_KEY, choice)
                            .put(
                                    SharedKeys.PROBABILITIES,
                                    probabilities == null
                                            ? null
                                            : probabilities.stream()
                                                    .map(ChoiceProbability::toJson)
                                                    .toList())
                            .put(SharedKeys.CONFIDENCE, confidence);
            case Score(var id, var score, var probabilities, var confidence, _) ->
                    out.put("kind", "score")
                            .put("id", id)
                            .put(Score.SCORE_KEY, score)
                            .put(SharedKeys.PROBABILITIES, probabilities)
                            .put(SharedKeys.CONFIDENCE, confidence);
            case Refused(var id, _) -> out.put("kind", "refused").put("id", id);
        }
        return out.nonEmpty(SharedKeys.VENDOR, vendor()).build();
    }

    /**
     * Strictly parses an answer from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed answer
     */
    static Answer fromJson(JsonValue value) {
        String kind =
                value.asObject()
                        .flatMap(object -> object.getString("kind"))
                        .orElseThrow(
                                () ->
                                        JsonFields.refused(
                                                "Answer must be a JSON object with a string kind"));
        return switch (kind) {
            case "yes_no" -> {
                JsonFields fields =
                        read(
                                value,
                                Set.of(
                                        "kind",
                                        "id",
                                        "probability",
                                        SharedKeys.CONFIDENCE,
                                        SharedKeys.VENDOR));
                yield new YesNo(
                        fields.string("id"),
                        fields.optionalNumber("probability"),
                        fields.optionalNumber(SharedKeys.CONFIDENCE),
                        fields.objectOrEmpty(SharedKeys.VENDOR));
            }
            case "choice" -> {
                JsonFields fields =
                        read(
                                value,
                                Set.of(
                                        "kind",
                                        "id",
                                        Choice.CHOICE_KEY,
                                        SharedKeys.PROBABILITIES,
                                        SharedKeys.CONFIDENCE,
                                        SharedKeys.VENDOR));
                yield new Choice(
                        fields.string("id"),
                        fields.optionalString(Choice.CHOICE_KEY),
                        fields.optionalList(SharedKeys.PROBABILITIES, ChoiceProbability::fromJson),
                        fields.optionalNumber(SharedKeys.CONFIDENCE),
                        fields.objectOrEmpty(SharedKeys.VENDOR));
            }
            case "score" -> {
                JsonFields fields =
                        read(
                                value,
                                Set.of(
                                        "kind",
                                        "id",
                                        Score.SCORE_KEY,
                                        SharedKeys.PROBABILITIES,
                                        SharedKeys.CONFIDENCE,
                                        SharedKeys.VENDOR));
                yield new Score(
                        fields.string("id"),
                        fields.optionalNumber(Score.SCORE_KEY),
                        fields.optionalNumbers(SharedKeys.PROBABILITIES),
                        fields.optionalNumber(SharedKeys.CONFIDENCE),
                        fields.objectOrEmpty(SharedKeys.VENDOR));
            }
            case "refused" -> {
                JsonFields fields = read(value, Set.of("kind", "id", SharedKeys.VENDOR));
                yield new Refused(fields.string("id"), fields.objectOrEmpty(SharedKeys.VENDOR));
            }
            default -> throw JsonFields.refused("unknown Answer kind '" + kind + "'");
        };
    }

    private static JsonFields read(JsonValue value, Set<String> known) {
        return JsonFields.of(value, "Answer", known);
    }

    /**
     * The probability of yes and the provider's confidence.
     *
     * @param id the question's id
     * @param probability the probability of yes, from 0 to 1, or {@code null}
     * @param confidence the provider's confidence, from 0 to 1, or {@code null}
     * @param vendor the other fields of the provider's answer
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record YesNo(
            String id,
            @Nullable Double probability,
            @Nullable Double confidence,
            JsonValue.JsonObject vendor)
            implements Answer {
        /** Compact constructor checking required fields. */
        public YesNo {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(vendor, SharedKeys.VENDOR);
        }
    }

    /**
     * The option the provider picks, the probability of each option and the provider's
     * confidence.
     *
     * @param id the question's id
     * @param choice the name of the option the provider picks, or {@code null}
     * @param probabilities the probability of each option in the order of the question's options,
     *     or {@code null}
     * @param confidence the provider's confidence, from 0 to 1, or {@code null}
     * @param vendor the other fields of the provider's answer
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Choice(
            String id,
            @Nullable String choice,
            @Nullable List<ChoiceProbability> probabilities,
            @Nullable Double confidence,
            JsonValue.JsonObject vendor)
            implements Answer {
        private static final String CHOICE_KEY = "choice";

        /** Compact constructor taking an immutable copy of the probabilities. */
        public Choice {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(vendor, SharedKeys.VENDOR);
            probabilities = probabilities == null ? null : List.copyOf(probabilities);
        }
    }

    /**
     * The provider's score, the probability of each level and the provider's confidence.
     *
     * @param id the question's id
     * @param score the score, from 0 to the last level's index and possibly between two levels,
     *     or {@code null}
     * @param probabilities the probability of each level in the order of the question's levels,
     *     or {@code null}
     * @param confidence the provider's confidence, from 0 to 1, or {@code null}
     * @param vendor the other fields of the provider's answer
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Score(
            String id,
            @Nullable Double score,
            @Nullable List<Double> probabilities,
            @Nullable Double confidence,
            JsonValue.JsonObject vendor)
            implements Answer {
        private static final String SCORE_KEY = "score";

        /** Compact constructor taking an immutable copy of the probabilities. */
        public Score {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(vendor, SharedKeys.VENDOR);
            probabilities = probabilities == null ? null : List.copyOf(probabilities);
        }
    }

    /**
     * The provider declined this question; the others may still be answered.
     *
     * @param id the question's id
     * @param vendor the other fields of the provider's answer
     */
    record Refused(String id, JsonValue.JsonObject vendor) implements Answer {
        /** Compact constructor checking required fields. */
        public Refused {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(vendor, SharedKeys.VENDOR);
        }
    }
}

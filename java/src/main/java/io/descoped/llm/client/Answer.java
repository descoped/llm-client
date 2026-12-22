package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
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
        JsonValue.JsonObject.Builder out = JsonValue.objectBuilder();
        switch (this) {
            case YesNo(var id, var probability, var confidence, _) -> {
                out.put("kind", "yes_no").put("id", id);
                putNumber(out, "probability", probability);
                putNumber(out, "confidence", confidence);
            }
            case Choice(var id, var choice, var probabilities, var confidence, _) -> {
                out.put("kind", "choice").put("id", id);
                if (choice != null) {
                    out.put("choice", choice);
                }
                if (probabilities != null) {
                    out.put(
                            "probabilities",
                            JsonValue.array(
                                    probabilities.stream()
                                            .map(
                                                    p ->
                                                            (JsonValue)
                                                                    JsonValue.objectBuilder()
                                                                            .put("name", p.name())
                                                                            .put(
                                                                                    "probability",
                                                                                    p.probability())
                                                                            .build())
                                            .toList()));
                }
                putNumber(out, "confidence", confidence);
            }
            case Score(var id, var score, var probabilities, var confidence, _) -> {
                out.put("kind", "score").put("id", id);
                putNumber(out, "score", score);
                if (probabilities != null) {
                    out.put(
                            "probabilities",
                            JsonValue.array(
                                    probabilities.stream()
                                            .map(p -> (JsonValue) JsonValue.of(p))
                                            .toList()));
                }
                putNumber(out, "confidence", confidence);
            }
            case Refused(var id, _) -> out.put("kind", "refused").put("id", id);
        }
        if (!vendor().isEmpty()) {
            out.put("vendor", vendor());
        }
        return out.build();
    }

    private static void putNumber(
            JsonValue.JsonObject.Builder out, String key, @Nullable Double value) {
        if (value != null) {
            out.put(key, (double) value);
        }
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
            Objects.requireNonNull(vendor, "vendor");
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
        /** Compact constructor taking an immutable copy of the probabilities. */
        public Choice {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(vendor, "vendor");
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
        /** Compact constructor taking an immutable copy of the probabilities. */
        public Score {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(vendor, "vendor");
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
            Objects.requireNonNull(vendor, "vendor");
        }
    }
}

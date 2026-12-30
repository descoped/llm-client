package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * One question of a {@link DecisionRequest}, a closed union of three kinds ({@code
 * spec/v0.3.md} §7.6). Its {@link #id()} is the name its answer comes back under; {@link
 * #instructions()} is the question, or the statement it asks about the state.
 */
public sealed interface Question permits Question.YesNo, Question.Choice, Question.Score {

    /**
     * Returns the name the answer comes back under.
     *
     * @return the question id
     */
    String id();

    /**
     * Returns the question, or the statement it asks about the state.
     *
     * @return the instructions
     */
    String instructions();

    /**
     * Returns the kind of this question.
     *
     * @return its type
     */
    default QuestionType type() {
        return switch (this) {
            case YesNo _ -> QuestionType.YES_NO;
            case Choice _ -> QuestionType.CHOICE;
            case Score _ -> QuestionType.SCORE;
        };
    }

    /**
     * Creates a yes/no question without definitions of yes and no.
     *
     * @param id the name the answer comes back under
     * @param instructions the question, or the statement it asks about
     * @return the question
     */
    static YesNo yesNo(String id, String instructions) {
        return new YesNo(id, instructions, null, null);
    }

    /**
     * Creates a choice question.
     *
     * @param id the name the answer comes back under
     * @param instructions the question
     * @param options the options, in order: the order can change the answer
     * @return the question
     */
    static Choice choice(String id, String instructions, List<ChoiceOption> options) {
        return new Choice(id, instructions, options);
    }

    /**
     * Creates a choice question whose options have no description.
     *
     * @param id the name the answer comes back under
     * @param instructions the question
     * @param names the names of the options, in order
     * @return the question
     */
    static Choice choice(String id, String instructions, String... names) {
        return new Choice(id, instructions, Arrays.stream(names).map(ChoiceOption::of).toList());
    }

    /**
     * Creates a score question.
     *
     * @param id the name the answer comes back under
     * @param instructions the question
     * @param levels the levels of the scale, lowest first
     * @return the question
     */
    static Score score(String id, String instructions, List<String> levels) {
        return new Score(id, instructions, levels);
    }

    /**
     * Creates a score question.
     *
     * @param id the name the answer comes back under
     * @param instructions the question
     * @param levels the levels of the scale, lowest first
     * @return the question
     */
    static Score score(String id, String instructions, String... levels) {
        return new Score(id, instructions, List.of(levels));
    }

    /**
     * Serializes this question to its JSON form.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonWriter out =
                new JsonWriter()
                        .put("kind", type().wireValue())
                        .put("id", id())
                        .put(SharedKeys.INSTRUCTIONS, instructions());
        switch (this) {
            case YesNo(_, _, var trueMeans, var falseMeans) ->
                    out.put("true_means", trueMeans).put("false_means", falseMeans);
            case Choice(_, _, var options) ->
                    out.put(Choice.OPTIONS_KEY, options.stream().map(ChoiceOption::toJson).toList());
            case Score(_, _, var levels) -> out.put(Score.LEVELS_KEY, levels);
        }
        return out.build();
    }

    /**
     * Strictly parses a question from JSON, refusing unknown fields and kinds.
     *
     * @param value JSON object
     * @return the question
     */
    static Question fromJson(JsonValue value) {
        String kind =
                value.asObject()
                        .flatMap(object -> object.getString("kind"))
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "Question must be a JSON object with a string kind")
                                                .toException());
        return switch (kind) {
            case "yes_no" -> {
                JsonFields fields =
                        read(
                                value,
                                Set.of(
                                        "kind",
                                        "id",
                                        SharedKeys.INSTRUCTIONS,
                                        "true_means",
                                        "false_means"));
                yield new YesNo(
                        fields.string("id"),
                        fields.string(SharedKeys.INSTRUCTIONS),
                        fields.optionalString("true_means"),
                        fields.optionalString("false_means"));
            }
            case "choice" -> {
                JsonFields fields =
                        read(
                                value,
                                Set.of("kind", "id", SharedKeys.INSTRUCTIONS, Choice.OPTIONS_KEY));
                yield new Choice(
                        fields.string("id"),
                        fields.string(SharedKeys.INSTRUCTIONS),
                        fields.list(Choice.OPTIONS_KEY, ChoiceOption::fromJson));
            }
            case "score" -> {
                JsonFields fields =
                        read(
                                value,
                                Set.of("kind", "id", SharedKeys.INSTRUCTIONS, Score.LEVELS_KEY));
                yield new Score(
                        fields.string("id"),
                        fields.string(SharedKeys.INSTRUCTIONS),
                        fields.strings(Score.LEVELS_KEY));
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown Question kind '" + kind + "'")
                            .toException();
        };
    }

    private static JsonFields read(JsonValue value, Set<String> known) {
        return JsonFields.of(value, "Question", known);
    }

    /**
     * Asks for the probability that the answer is yes, or that the statement is true.
     *
     * @param id the name the answer comes back under
     * @param instructions the question, or the statement it asks about
     * @param trueMeans optional words on what a yes means, where the line is fine
     * @param falseMeans optional words on what a no means
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record YesNo(
            String id,
            String instructions,
            @Nullable String trueMeans,
            @Nullable String falseMeans)
            implements Question {
        /** Compact constructor checking required fields. */
        public YesNo {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(instructions, SharedKeys.INSTRUCTIONS);
        }

        /**
         * Returns this question with what a yes and a no mean.
         *
         * @param trueMeans what a yes means, or {@code null} for none
         * @param falseMeans what a no means, or {@code null} for none
         * @return the new question
         */
        public YesNo withDefinitions(@Nullable String trueMeans, @Nullable String falseMeans) {
            return new YesNo(id, instructions, trueMeans, falseMeans);
        }
    }

    /**
     * Asks which of the options fits.
     *
     * @param id the name the answer comes back under
     * @param instructions the question
     * @param options the options, in order: the order can change the answer
     */
    record Choice(String id, String instructions, List<ChoiceOption> options)
            implements Question {
        private static final String OPTIONS_KEY = "options";

        /** Compact constructor taking an immutable copy of the options. */
        public Choice {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(instructions, SharedKeys.INSTRUCTIONS);
            options = List.copyOf(Objects.requireNonNull(options, OPTIONS_KEY));
        }
    }

    /**
     * Asks for a level on a scale, lowest first; a level is known by its index.
     *
     * @param id the name the answer comes back under
     * @param instructions the question
     * @param levels the levels, lowest first
     */
    record Score(String id, String instructions, List<String> levels) implements Question {
        private static final String LEVELS_KEY = "levels";

        /** Compact constructor taking an immutable copy of the levels. */
        public Score {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(instructions, SharedKeys.INSTRUCTIONS);
            levels = List.copyOf(Objects.requireNonNull(levels, LEVELS_KEY));
        }
    }
}

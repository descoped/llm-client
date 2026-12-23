package io.descoped.llm.client;

import java.util.EnumSet;
import java.util.Objects;
import java.util.Set;

/**
 * What a {@link Decider}'s wire can send ({@code spec/v0.3.md} §7.6). The provider kind decides it,
 * never a model name.
 *
 * @param questionTypes the kinds of question the wire has a form for
 * @param yesNoDefinitions whether a yes/no question can carry what a yes and a no mean
 * @param stateJson whether a JSON state is sent as JSON; {@code false} means as its JSON text
 * @param stateParts whether the wire has a form for a state of parts; {@code false} means such a
 *     state is refused
 * @param refusal whether the wire can answer a question with a refusal
 */
public record DecisionCapabilities(
        Set<QuestionType> questionTypes,
        boolean yesNoDefinitions,
        boolean stateJson,
        boolean stateParts,
        boolean refusal) {

    /** Compact constructor taking an immutable copy of the question types. */
    public DecisionCapabilities {
        Objects.requireNonNull(questionTypes, "questionTypes");
        EnumSet<QuestionType> types = EnumSet.noneOf(QuestionType.class);
        types.addAll(questionTypes);
        questionTypes = Set.copyOf(types);
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.internal.adapters.OpenAiChatProvider;
import io.descoped.llm.client.internal.adapters.OpenAiResponsesProvider;
import io.descoped.llm.client.internal.adapters.SystemOneProvider;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayDeque;
import java.util.Collection;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/**
 * The rules of decisions ({@code spec/v0.3.md} §7.6) as pure functions: the checks of a request
 * before any network call, and the answer a provider kind reads from the body of a {@code 2xx}
 * answer.
 */
public final class Decisions {
    /** The most options of a choice question: TypeSafe's bound. */
    public static final int MAX_CHOICE_OPTIONS = 255;

    /** The most levels of a score question: TypeSafe's bound. */
    public static final int MAX_SCORE_LEVELS = 10;

    /** The deepest a JSON state may be nested: TypeSafe's bound. */
    public static final int MAX_STATE_DEPTH = 64;

    /** The longest question id, in ASCII characters. */
    public static final int MAX_QUESTION_ID_LENGTH = 64;

    private static final Pattern QUESTION_ID =
            Pattern.compile("[A-Za-z0-9_-]{1," + MAX_QUESTION_ID_LENGTH + "}");

    private Decisions() {}

    /**
     * Checks a decision request, steps 1 to 4 of its pre-flight ({@code spec/v0.3.md} §7.6): a
     * blank model, a state or a question that breaks a rule, or a question or a state {@code
     * capabilities} cannot send.
     *
     * @param request the request
     * @param capabilities what the decider's wire can send
     * @throws LlmProviderException with {@link LlmProviderError.Configuration} on the first
     *     rule the request breaks
     */
    public static void checkRequest(DecisionRequest request, DecisionCapabilities capabilities) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(capabilities, "capabilities");
        if (AdapterSupport.isBlank(request.model())) {
            throw refused("request.model must not be empty");
        }
        checkState(request.state());
        if (request.questions().isEmpty()) {
            throw refused("request.questions must not be empty");
        }
        Set<String> ids = HashSet.newHashSet(request.questions().size());
        for (Question question : request.questions()) {
            checkQuestion(question);
            if (!ids.add(question.id())) {
                throw refused("two questions have the id \"" + question.id() + "\"");
            }
        }
        for (Question question : request.questions()) {
            QuestionType type = question.type();
            if (!capabilities.questionTypes().contains(type)) {
                throw refused("this decider has no " + type.wireValue() + " questions");
            }
            if (question instanceof Question.YesNo(_, _, var trueMeans, var falseMeans)
                    && (trueMeans != null || falseMeans != null)
                    && !capabilities.yesNoDefinitions()) {
                throw refused("this decider has no definitions for a yes/no question");
            }
        }
        if (request.state() instanceof DecisionState.Parts && !capabilities.stateParts()) {
            throw refused("this decider has no state made of parts");
        }
    }

    /**
     * Reads the answer a provider of {@code kind} gives to {@code request} from the body of a
     * {@code 2xx} answer ({@code spec/v0.3.md} §7.6, "Reading the answer").
     *
     * @param kind the provider kind
     * @param request the request the body answers
     * @param body the body
     * @return the answers, one per question in the order asked
     * @throws LlmProviderException with {@link LlmProviderError.Parse} when the body breaks a
     *     rule, {@link LlmProviderError.ContextExceeded} when it says the state was truncated, or
     *     {@link LlmProviderError.Configuration} for a kind without a decider
     */
    public static DecisionResponse parse(ProviderKind kind, DecisionRequest request, byte[] body) {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(body, "body");
        return switch (kind) {
            case SYSTEM_ONE -> SystemOneProvider.parseAnswer(request, body);
            case OPENROUTER -> OpenAiChatProvider.parseDecisionAnswer(request, body);
            case OPENAI -> OpenAiResponsesProvider.parseDecisionAnswer(request, body);
            case OPENAI_COMPATIBLE, GEMINI, ANTHROPIC ->
                    throw refused("provider kind " + kind.wireValue() + " has no decider");
        };
    }

    /** The rules of a state, whatever the decider can send. */
    private static void checkState(DecisionState state) {
        switch (state) {
            case DecisionState.Text(var text) -> checkText(text, "a text state");
            case DecisionState.Json(var value) -> checkJson(value, "a JSON state");
            case DecisionState.Parts(var parts) -> {
                if (parts.isEmpty()) {
                    throw refused("a state of parts must have at least one part");
                }
                parts.forEach(Decisions::checkPart);
            }
        }
    }

    private static void checkPart(StatePart part) {
        switch (part) {
            case StatePart.Text(var text) -> checkText(text, "a text part of the state");
            case StatePart.Json(var value) -> checkJson(value, "a JSON part of the state");
            case StatePart.Image(var source) -> AdapterSupport.checkImageSource(source);
        }
    }

    /** {@code what} names the text in the error. */
    private static void checkText(String text, String what) {
        if (AdapterSupport.isBlank(text)) {
            throw refused(what + " must not be empty");
        }
    }

    /**
     * Refuses a value that is not an object or an array, a number that is not finite and nesting
     * deeper than {@link #MAX_STATE_DEPTH}: an object or an array is one level deeper than the
     * deepest object or array in it, and one that holds neither is one level. Walks without
     * recursion. {@code what} names the value in the error.
     */
    private static void checkJson(JsonValue state, String what) {
        if (!(state instanceof JsonValue.JsonObject || state instanceof JsonValue.JsonArray)) {
            throw refused(what + " must be an object or an array");
        }
        record Level(JsonValue value, int depth) {}
        Deque<Level> stack = new ArrayDeque<>();
        stack.push(new Level(state, 1));
        while (!stack.isEmpty()) {
            Level level = stack.pop();
            Collection<JsonValue> children =
                    switch (level.value()) {
                        case JsonValue.JsonObject(var fields) -> fields.values();
                        case JsonValue.JsonArray(var elements) -> elements;
                        case JsonValue.JsonNumber number -> {
                            if (!Double.isFinite(number.doubleValue())) {
                                throw refused(what + " must hold finite numbers only");
                            }
                            yield List.of();
                        }
                        case JsonValue.JsonNull _, JsonValue.JsonBool _, JsonValue.JsonString _ ->
                                List.of();
                    };
            boolean container =
                    level.value() instanceof JsonValue.JsonObject
                            || level.value() instanceof JsonValue.JsonArray;
            if (container && level.depth() > MAX_STATE_DEPTH) {
                throw refused(
                        what
                                + " must not be nested more than "
                                + MAX_STATE_DEPTH
                                + " levels deep");
            }
            for (JsonValue child : children) {
                stack.push(new Level(child, level.depth() + 1));
            }
        }
    }

    /** The rules of one question, on its own. */
    private static void checkQuestion(Question question) {
        String id = question.id();
        String named = "question \"" + id + "\"";
        if (!QUESTION_ID.matcher(id).matches()) {
            throw refused(
                    named
                            + " must have an id of 1 to "
                            + MAX_QUESTION_ID_LENGTH
                            + " of A-Z, a-z, 0-9, _ and -");
        }
        if (AdapterSupport.isBlank(question.instructions())) {
            throw refused(named + " must have instructions");
        }
        switch (question) {
            case Question.YesNo(_, _, var trueMeans, var falseMeans) -> {
                if (blankWhenGiven(trueMeans) || blankWhenGiven(falseMeans)) {
                    throw refused(
                            named + ": true_means and false_means must not be empty when given");
                }
            }
            case Question.Choice(_, _, var options) -> {
                if (options.size() < 2 || options.size() > MAX_CHOICE_OPTIONS) {
                    throw refused(named + " must have 2 to " + MAX_CHOICE_OPTIONS + " options");
                }
                Set<String> names = HashSet.newHashSet(options.size());
                for (ChoiceOption option : options) {
                    if (AdapterSupport.isBlank(option.name())
                            || blankWhenGiven(option.description())) {
                        throw refused(
                                named
                                        + ": an option's name, and its description when given, must not be empty");
                    }
                    if (!names.add(option.name())) {
                        throw refused(
                                named + " has the option \"" + option.name() + "\" twice");
                    }
                }
            }
            case Question.Score(_, _, var levels) -> {
                if (levels.size() < 2 || levels.size() > MAX_SCORE_LEVELS) {
                    throw refused(named + " must have 2 to " + MAX_SCORE_LEVELS + " levels");
                }
                if (levels.stream().anyMatch(AdapterSupport::isBlank)) {
                    throw refused(named + ": a level must not be empty");
                }
            }
        }
    }

    private static boolean blankWhenGiven(@Nullable String text) {
        return text != null && AdapterSupport.isBlank(text);
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

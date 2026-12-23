package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.Answer;
import io.descoped.llm.client.ChoiceOption;
import io.descoped.llm.client.ChoiceProbability;
import io.descoped.llm.client.DecisionCapabilities;
import io.descoped.llm.client.DecisionRequest;
import io.descoped.llm.client.DecisionResponse;
import io.descoped.llm.client.DecisionState;
import io.descoped.llm.client.DecisionUsage;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.Question;
import io.descoped.llm.client.QuestionType;
import io.descoped.llm.client.StatePart;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.ToIntFunction;
import org.jspecify.annotations.Nullable;

/**
 * OpenAI's decision route ({@code spec/v0.3.md} §7.6, OpenAI): {@code POST {base}/v1/decisions}.
 * {@link OpenAiResponsesProvider} gives out the decider; this class writes its body and reads its
 * answer, with {@link SystemOneProvider}'s readers for the body, the usage and the fields the two
 * wires share.
 */
final class OpenAiDecisions {
    /** OpenAI's message for a state longer than the model reads, lowercased. */
    private static final String OVER_CONTEXT_PHRASE = "decision input exceeds the token limit";

    /**
     * Every question type, JSON state, a state of parts and refusals; no definitions of yes and no,
     * for which OpenAI's {@code predicate} has no field.
     */
    static final DecisionCapabilities CAPABILITIES =
            new DecisionCapabilities(EnumSet.allOf(QuestionType.class), false, true, true, true);

    private OpenAiDecisions() {}

    /**
     * Step 5 of the pre-flight: OpenAI takes JSON as an object or an array of objects, so an array
     * that holds anything else is refused, as the whole state or as a part of it.
     */
    static void checkState(DecisionRequest request) {
        switch (request.state()) {
            case DecisionState.Text _ -> {}
            case DecisionState.Json(var value) -> checkJson(value);
            case DecisionState.Parts(var parts) -> {
                for (StatePart part : parts) {
                    switch (part) {
                        case StatePart.Json(var value) -> checkJson(value);
                        case StatePart.Text _, StatePart.Image _ -> {}
                    }
                }
            }
        }
    }

    private static void checkJson(JsonValue value) {
        if (value instanceof JsonValue.JsonArray(var elements)
                && !elements.stream().allMatch(JsonValue.JsonObject.class::isInstance)) {
            throw new LlmProviderError.Configuration(
                            "openai takes JSON in a state as an object or an array of objects")
                    .toException();
        }
    }

    /** The body of {@code POST /v1/decisions}: the questions in the order asked, each named by its id. */
    static JsonValue.JsonObject requestBody(DecisionRequest request) {
        JsonValue input =
                switch (request.state()) {
                    case DecisionState.Text(var text) -> JsonValue.of(text);
                    case DecisionState.Json(var value) ->
                            userMessage(JsonValue.array(jsonPart(value)));
                    case DecisionState.Parts(var parts) ->
                            userMessage(list(parts, OpenAiDecisions::wirePart));
                };
        JsonValue.JsonObject body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("input", input)
                        .put(
                                "questions",
                                list(request.questions(), OpenAiDecisions::wireQuestion))
                        .build();
        return ProviderOptions.addTo(body, request.providerOptions());
    }

    /** The {@code input} of one user message with {@code content} as its parts. */
    private static JsonValue.JsonArray userMessage(JsonValue.JsonArray content) {
        return JsonValue.array(
                JsonValue.objectBuilder().put("role", "user").put("content", content).build());
    }

    private static JsonValue.JsonObject wirePart(StatePart part) {
        return switch (part) {
            case StatePart.Text(var text) ->
                    JsonValue.objectBuilder().put("type", "input_text").put("text", text).build();
            case StatePart.Json(var value) -> jsonPart(value);
            case StatePart.Image(var source) ->
                    JsonValue.objectBuilder()
                            .put("type", "input_image")
                            .put("image_url", AdapterSupport.mediaUrl(source))
                            .build();
        };
    }

    private static JsonValue.JsonObject jsonPart(JsonValue value) {
        return JsonValue.objectBuilder().put("type", "input_json").put("data", value).build();
    }

    private static JsonValue.JsonObject wireQuestion(Question question) {
        JsonValue.JsonObject.Builder wire =
                JsonValue.objectBuilder()
                        .put("type", wireType(question))
                        .put("name", question.id())
                        .put("instructions", question.instructions());
        switch (question) {
            // Definitions of yes and no are refused before the body is written.
            case Question.YesNo _ -> {}
            case Question.Choice(_, _, var options) ->
                    wire.put("choices", list(options, OpenAiDecisions::wireOption));
            case Question.Score(_, _, var levels) ->
                    wire.put(
                            "levels",
                            list(
                                    levels,
                                    level -> JsonValue.objectBuilder().put("label", level).build()));
        }
        return wire.build();
    }

    private static JsonValue.JsonObject wireOption(ChoiceOption option) {
        JsonValue.JsonObject.Builder wire = JsonValue.objectBuilder().put("value", option.name());
        if (option.description() != null) {
            wire.put("description", option.description());
        }
        return wire.build();
    }

    private static String wireType(Question question) {
        return switch (question) {
            case Question.YesNo _ -> "predicate";
            case Question.Choice _ -> "choice";
            case Question.Score _ -> "score";
        };
    }

    private static <T> JsonValue.JsonArray list(
            List<T> items, Function<T, JsonValue.JsonObject> wire) {
        return new JsonValue.JsonArray(
                items.stream().map(item -> (JsonValue) wire.apply(item)).toList());
    }

    /**
     * The answer to {@code request} in the body of a {@code 2xx} answer ({@code spec/v0.3.md}
     * §7.6, OpenAI, "Reading the answer").
     */
    static DecisionResponse parseAnswer(DecisionRequest request, byte[] raw) {
        JsonValue.JsonObject object = SystemOneProvider.readBody(raw);
        VendorErrors.refuse(ProviderKind.OPENAI, object, resp -> classifyError(resp, request.model()));
        Map<String, JsonValue> body = new LinkedHashMap<>(object.fields());
        String model = SystemOneProvider.takeModel(body);
        DecisionUsage usage = SystemOneProvider.takeUsage(body);
        if (!(body.remove("answers") instanceof JsonValue.JsonArray(var list))) {
            throw SystemOneProvider.malformed("the decision answer has no list of answers");
        }
        Map<String, Map<String, JsonValue>> byId = answersById(request, list);
        List<Answer> answers = new ArrayList<>(request.questions().size());
        for (Question question : request.questions()) {
            Map<String, JsonValue> answer = byId.get(question.id());
            if (answer == null) {
                throw SystemOneProvider.malformed("no answer to " + quoted(question.id()));
            }
            answers.add(readAnswer(question, answer));
        }
        return new DecisionResponse(model, answers, usage, null, new JsonValue.JsonObject(body));
    }

    /** The answers without their {@code name}, by the id of the question it names. */
    private static Map<String, Map<String, JsonValue>> answersById(
            DecisionRequest request, List<JsonValue> list) {
        Map<String, Map<String, JsonValue>> byId = HashMap.newHashMap(list.size());
        for (JsonValue item : list) {
            if (!(item instanceof JsonValue.JsonObject(var fields))) {
                throw SystemOneProvider.malformed("an answer is not an object");
            }
            Map<String, JsonValue> answer = new LinkedHashMap<>(fields);
            JsonValue name = answer.remove("name");
            if (!(name instanceof JsonValue.JsonString(var id))
                    || request.questions().stream().noneMatch(q -> q.id().equals(id))) {
                throw SystemOneProvider.malformed(
                        "an answer named "
                                + (name == null ? "nothing" : JsonCodec.stringify(name))
                                + ", which is not the id of a question");
            }
            if (byId.put(id, answer) != null) {
                throw SystemOneProvider.malformed("two answers to " + quoted(id));
            }
        }
        return byId;
    }

    /** One answer, of the question's type or a refusal. */
    private static Answer readAnswer(Question question, Map<String, JsonValue> answer) {
        String id = question.id();
        Function<String, LlmProviderException> wrong =
                detail ->
                        SystemOneProvider.malformed(
                                "the answer to " + quoted(id) + ": " + detail);
        if (SystemOneProvider.takeRefusal(answer, wireType(question), wrong)) {
            return new Answer.Refused(id, new JsonValue.JsonObject(answer));
        }
        Double confidence = SystemOneProvider.probabilityField(answer, "confidence", wrong);
        return switch (question) {
            case Question.YesNo _ ->
                    new Answer.YesNo(
                            id,
                            SystemOneProvider.probabilityField(answer, "probability", wrong),
                            confidence,
                            new JsonValue.JsonObject(answer));
            case Question.Choice(_, _, var options) -> {
                List<String> names = options.stream().map(ChoiceOption::name).toList();
                String choice = SystemOneProvider.choiceField(answer, names, wrong);
                List<Double> read =
                        listed(
                                answer,
                                names.size(),
                                value -> value.asString().map(names::indexOf).orElse(-1),
                                wrong);
                List<ChoiceProbability> probabilities =
                        read == null ? null : SystemOneProvider.byName(names, read);
                yield new Answer.Choice(
                        id, choice, probabilities, confidence, new JsonValue.JsonObject(answer));
            }
            case Question.Score(_, _, var levels) -> {
                Double score = SystemOneProvider.scoreField(answer, levels.size(), wrong);
                List<Double> probabilities =
                        listed(answer, levels.size(), value -> levelIndex(value, levels.size()), wrong);
                yield new Answer.Score(
                        id, score, probabilities, confidence, new JsonValue.JsonObject(answer));
            }
        };
    }

    /** The index a number is equal to, or {@code -1} when it is no level's. */
    private static int levelIndex(JsonValue value, int levels) {
        return value.asNumber()
                .map(JsonValue.JsonNumber::doubleValue)
                .filter(n -> n >= 0.0 && n < levels && n == Math.rint(n))
                .map(Double::intValue)
                .orElse(-1);
    }

    /**
     * Takes {@code probabilities} out of an answer: absent, or a list of {@code { value,
     * probability }} entries, one for each of {@code count} options or levels, adding up to 1.
     *
     * @param indexOf the place of an entry's {@code value}, or {@code -1} when it has none
     * @return the probabilities in the order of the places
     */
    private static @Nullable List<Double> listed(
            Map<String, JsonValue> answer,
            int count,
            ToIntFunction<JsonValue> indexOf,
            Function<String, LlmProviderException> wrong) {
        Optional<JsonValue> found = SystemOneProvider.take(answer, "probabilities");
        if (found.isEmpty()) {
            return null;
        }
        if (!(found.get() instanceof JsonValue.JsonArray(var entries))) {
            throw wrong.apply("probabilities is not a list");
        }
        if (entries.size() != count) {
            throw wrong.apply("probabilities does not have one entry per option or level");
        }
        @Nullable Double[] read = new @Nullable Double[count];
        for (JsonValue item : entries) {
            if (!(item instanceof JsonValue.JsonObject entry)) {
                throw wrong.apply("an entry of probabilities is not an object");
            }
            JsonValue value = entry.optional("value").orElse(JsonValue.NULL);
            String shown = JsonCodec.stringify(value);
            int index = indexOf.applyAsInt(value);
            if (index < 0) {
                throw wrong.apply(
                        "an entry of probabilities has the value "
                                + shown
                                + ", which is not an option or level");
            }
            if (read[index] != null) {
                throw wrong.apply("probabilities has the value " + shown + " twice");
            }
            read[index] =
                    entry.optional("probability")
                            .flatMap(SystemOneProvider::probability)
                            .orElseThrow(
                                    () ->
                                            wrong.apply(
                                                    "the probability of "
                                                            + shown
                                                            + " is not a number from 0 to 1"));
        }
        // One entry for each place and none twice, so every place is filled.
        List<Double> probabilities = List.copyOf(Arrays.asList(read));
        SystemOneProvider.checkSum(probabilities, wrong);
        return probabilities;
    }

    /**
     * The error of OpenAI's decision route ({@code spec/v0.3.md} §7.6, OpenAI, "Errors"): {@code
     * context_exceeded} for the {@code 400} for a state longer than the model reads, which has no code,
     * then the errors of the {@code openai} kind.
     */
    static LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
        return AdapterSupport.openAiInputTooLong(resp, model, List.of(OVER_CONTEXT_PHRASE))
                .orElseGet(() -> VendorErrors.openAiDialect(resp, model));
    }

    private static String quoted(String id) {
        return AdapterSupport.jsonInString(JsonValue.of(id));
    }
}

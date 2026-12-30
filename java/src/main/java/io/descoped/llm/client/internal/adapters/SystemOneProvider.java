package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.Answer;
import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ChoiceOption;
import io.descoped.llm.client.ChoiceProbability;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.Decider;
import io.descoped.llm.client.DecisionCapabilities;
import io.descoped.llm.client.DecisionRequest;
import io.descoped.llm.client.DecisionResponse;
import io.descoped.llm.client.DecisionState;
import io.descoped.llm.client.DecisionUsage;
import io.descoped.llm.client.Decisions;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.Question;
import io.descoped.llm.client.QuestionType;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.internal.json.JacksonBridge;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.URI;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Function;
import java.util.stream.IntStream;
import org.jspecify.annotations.Nullable;

/**
 * TypeSafe's System One decision protocol ({@code spec/v0.3.md} §7.6), as TypeSafe, the hosts that
 * serve its protocol and local decision servers speak it: {@code POST {base}/v1/systemone} for
 * decisions and {@code GET {base}/v1/models} for the model list. A {@code system_one} provider
 * gives out a {@link Decider} and no other call interface. OpenRouter's decision route speaks the
 * same protocol, so the {@code openrouter} decider writes its body and reads its answer here, and
 * {@link OpenAiDecisions} reads its body, its usage and the fields of its answers with the readers
 * here.
 */
public final class SystemOneProvider implements Provider {
    /** TypeSafe's base URL, used when the profile has none. */
    public static final String SYSTEM_ONE_DEFAULT_BASE_URL = "https://api.typesafe.ai";

    /** How far the probabilities of one answer may add up away from 1: servers round each of them. */
    private static final double SUM_TOLERANCE = 0.02;

    /**
     * The phrases of an error that says the state does not fit the model: TypeSafe's code,
     * llama.cpp's {@code 500}, Ollama's {@code 400} and DeepInfra's {@code 400} for a decision
     * model, which reads a prompt in one step. Matched on the lowercased text of the error.
     */
    private static final List<String> CONTEXT_EXCEEDED_PHRASES =
            List.of(
                    "max_tokens_exceeded",
                    "is too large to process",
                    "the prompt is longer than the context length",
                    "prompt tokens exceed max_num_batched_tokens");

    /**
     * Every question type, definitions, JSON state and refusals: the wire has a form for each, and
     * none for a state of parts. The {@code openrouter} decider has the same.
     */
    static final DecisionCapabilities CAPABILITIES =
            new DecisionCapabilities(EnumSet.allOf(QuestionType.class), true, true, false, true);

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final HttpEgress egress;
    private final ProviderLifecycle lifecycle;
    private final Decider decider = new SystemOneDecider();

    /**
     * Constructs a System One adapter.
     *
     * @param profile validated {@code system_one} profile
     * @param authMode projected auth mode
     * @param authApplier scoped auth header applier ({@link AdapterSupport.AuthHeaderApplier#NONE}
     *     on a keyless loopback profile)
     * @param options client options
     */
    public SystemOneProvider(
            ProviderProfile profile,
            ProviderAuthMode authMode,
            AdapterSupport.AuthHeaderApplier authApplier,
            ClientOptions options) {
        this.profile = Objects.requireNonNull(profile, "profile");
        if (profile.kind() != ProviderKind.SYSTEM_ONE) {
            throw new LlmProviderError.Configuration(
                            "SystemOneProvider requires ProviderKind.SYSTEM_ONE")
                    .toException();
        }
        this.authMode = Objects.requireNonNull(authMode, "authMode");
        this.authApplier = Objects.requireNonNull(authApplier, "authApplier");
        this.egress =
                new HttpEgress(
                        Objects.requireNonNull(options, "options"),
                        profile,
                        authApplier::copySecret);
        this.lifecycle = new ProviderLifecycle(egress, authApplier);
    }

    @Override
    public String name() {
        return profile.id();
    }

    @Override
    public ProviderKind kind() {
        return ProviderKind.SYSTEM_ONE;
    }

    @Override
    public ProviderAuthMode authMode() {
        return authMode;
    }

    @Override
    public Optional<Decider> decider() {
        return Optional.of(decider);
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        lifecycle.enter(cancel);
        return egress.unary(
                cancel,
                HttpEgress.CallSpec.listModels(),
                // Built at each attempt, once it is admitted (spec §6.2.1).
                () -> {
                    HttpRequest.Builder builder = HttpEgress.newRequestBuilder(uri("/v1/models")).GET();
                    authApplier.apply(builder);
                    return builder.build();
                },
                resp -> classifyError(resp, ""),
                SystemOneProvider::parseModels,
                _ -> null);
    }

    @Override
    public void close() {
        lifecycle.close();
    }

    private URI uri(String path) {
        return URI.create(profile.baseUrl().orElse(SYSTEM_ONE_DEFAULT_BASE_URL) + path);
    }

    /** The decider this provider gives out; closing the provider ends it. */
    private final class SystemOneDecider implements Decider {
        @Override
        public DecisionCapabilities capabilities() {
            return CAPABILITIES;
        }

        @Override
        public DecisionResponse decide(DecisionRequest request, CancellationToken cancel) {
            Objects.requireNonNull(request, "request");
            lifecycle.enter(cancel);
            Decisions.checkRequest(request, CAPABILITIES);
            JsonValue.JsonObject body = requestBody(request, null);
            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.decide(model, SystemOneProvider::readUsage),
                    // Built at each attempt, once it is admitted (spec §6.2.1).
                    () -> {
                        HttpRequest.Builder builder =
                                HttpEgress.newRequestBuilder(uri("/v1/systemone"))
                                        .header("content-type", "application/json")
                                        .POST(
                                                HttpRequest.BodyPublishers.ofByteArray(
                                                        AdapterSupport.jsonBody(body)));
                        authApplier.apply(builder);
                        return builder.build();
                    },
                    resp -> classifyError(resp, model),
                    raw -> parseAnswer(request, raw),
                    SystemOneProvider::callUsage);
        }
    }

    /**
     * The tokens of a call as a limiter and an observer get them ({@code spec/v0.3.md} §6.5).
     *
     * @param response the answer
     * @return its usage, or {@code null} when the provider reports none
     */
    public static @Nullable TokenUsage callUsage(DecisionResponse response) {
        return callUsage(response.usage());
    }

    private static @Nullable TokenUsage callUsage(@Nullable DecisionUsage usage) {
        return usage == null ? null : usage.toTokenUsage();
    }

    /** The usage of an answer, as {@link #callUsage} gives it. */
    static @Nullable TokenUsage readUsage(JsonValue.JsonObject answer) {
        return callUsage(takeUsage(new LinkedHashMap<>(answer.fields())));
    }

    /**
     * The body of {@code POST /v1/systemone}. The members of {@code questions} and of a choice's
     * {@code criteria} keep the order given, and any that {@code provider_options} adds come after
     * them: the servers read them in the order written.
     *
     * @param request the request
     * @param provider OpenRouter's provider preferences, sent as {@code provider}; {@code null}
     *     sends none
     * @return the body
     */
    static JsonValue.JsonObject requestBody(DecisionRequest request, @Nullable JsonValue provider) {
        JsonValue.JsonObject.Builder questions = JsonValue.objectBuilder();
        for (Question question : request.questions()) {
            questions.put(question.id(), wireQuestion(question));
        }
        JsonValue state =
                switch (request.state()) {
                    case DecisionState.Text(var text) -> JsonValue.of(text);
                    case DecisionState.Json(var value) -> value;
                    case DecisionState.Parts _ ->
                            throw new LlmProviderError.Internal(
                                            "a state of parts passed the pre-flight of a wire that has no form for it")
                                    .toException();
                };
        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("state", state)
                        .put("questions", questions.build());
        if (provider != null) {
            body.put("provider", provider);
        }
        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    private static JsonValue.JsonObject wireQuestion(Question question) {
        JsonValue.JsonObject.Builder wire = JsonValue.objectBuilder();
        switch (question) {
            case Question.YesNo(_, var instructions, var trueMeans, var falseMeans) -> {
                wire.put("type", "noul").put("instructions", instructions);
                if (trueMeans != null || falseMeans != null) {
                    JsonValue.JsonObject.Builder criteria = JsonValue.objectBuilder();
                    if (trueMeans != null) {
                        criteria.put("true", trueMeans);
                    }
                    if (falseMeans != null) {
                        criteria.put("false", falseMeans);
                    }
                    wire.put("criteria", criteria.build());
                }
            }
            case Question.Choice(_, var instructions, var options) -> {
                JsonValue.JsonObject.Builder criteria = JsonValue.objectBuilder();
                for (ChoiceOption option : options) {
                    criteria.put(option.name(), option.description());
                }
                wire.put("type", "choice")
                        .put("instructions", instructions)
                        .put("criteria", criteria.build());
            }
            case Question.Score(_, var instructions, var levels) ->
                    wire.put("type", "score")
                            .put("instructions", instructions)
                            .put(
                                    "criteria",
                                    JsonValue.array(
                                            levels.stream()
                                                    .map(level -> (JsonValue) JsonValue.of(level))
                                                    .toList()));
        }
        return wire.build();
    }

    /**
     * The answer to {@code request} in the body of a {@code 2xx} answer ({@code spec/v0.3.md}
     * §7.6, "Reading the answer"): {@link Decisions#parse} for {@link ProviderKind#SYSTEM_ONE}.
     *
     * @param request the request the body answers
     * @param raw the body
     * @return the answers, one per question in the order asked
     */
    public static DecisionResponse parseAnswer(DecisionRequest request, byte[] raw) {
        JsonValue.JsonObject body = readBody(raw);
        VendorErrors.refuse(
                ProviderKind.SYSTEM_ONE, body, resp -> classifyError(resp, request.model()));
        return readDecision(request, body, null);
    }

    /**
     * The body of a {@code 2xx} answer: a JSON object, each key once, nested at most {@link
     * Decisions#MAX_STATE_DEPTH} levels.
     *
     * @param raw the body
     * @return the object
     */
    static JsonValue.JsonObject readBody(byte[] raw) {
        JsonValue parsed;
        try {
            parsed = JacksonBridge.parseDecisionBody(raw);
        } catch (IllegalArgumentException ex) {
            throw malformed("invalid decision JSON: " + ex.getMessage());
        }
        if (!(parsed instanceof JsonValue.JsonObject object)) {
            throw malformed("the decision answer is not a JSON object");
        }
        return object;
    }

    /**
     * The answer to {@code request} in a body {@link #readBody} read.
     *
     * @param request the request the body answers
     * @param object the body
     * @param upstreamRoute the route the {@code openrouter} decider read from the body, or {@code
     *     null}
     * @return the answers, one per question in the order asked
     */
    static DecisionResponse readDecision(
            DecisionRequest request, JsonValue.JsonObject object, @Nullable UpstreamRoute upstreamRoute) {
        if (object.getBoolean("truncated").orElse(false)) {
            throw new LlmProviderError.ContextExceeded(request.model()).toException();
        }
        Map<String, JsonValue> body = new LinkedHashMap<>(object.fields());
        String model = takeModel(body);
        DecisionUsage usage = takeUsage(body);
        if (!(body.remove("answers") instanceof JsonValue.JsonObject answers)) {
            throw malformed("the decision answer has no object of answers");
        }
        for (String id : answers.fields().keySet()) {
            if (request.questions().stream().noneMatch(q -> q.id().equals(id))) {
                throw malformed(
                        "an answer for " + AdapterSupport.jsonInString(JsonValue.of(id))
                                + ", which was not asked");
            }
        }
        List<Answer> read = new ArrayList<>(request.questions().size());
        for (Question question : request.questions()) {
            String quoted = AdapterSupport.jsonInString(JsonValue.of(question.id()));
            JsonValue answer = answers.get(question.id());
            if (answer == null) {
                throw malformed("no answer to " + quoted);
            }
            if (!(answer instanceof JsonValue.JsonObject fields)) {
                throw malformed("the answer to " + quoted + " is not an object");
            }
            read.add(readAnswer(question, new LinkedHashMap<>(fields.fields()), ANSWERS));
        }
        return new DecisionResponse(model, read, usage, upstreamRoute, new JsonValue.JsonObject(body));
    }

    /** Takes {@code model} out of the body of an answer: {@code null} unless a non-empty string. */
    static @Nullable String takeModel(Map<String, JsonValue> body) {
        return body.remove("model") instanceof JsonValue.JsonString(var name) && !name.isEmpty()
                ? name
                : null;
    }

    /**
     * Takes {@code usage} out of the body of an answer, read as token counts; {@code null} without
     * {@code input_tokens}. Its fields that no count names are its {@code vendor}, {@code
     * input_tokens_details} among them without {@code cached_tokens} when anything else is left in
     * it.
     */
    static @Nullable DecisionUsage takeUsage(Map<String, JsonValue> body) {
        if (!(body.remove("usage") instanceof JsonValue.JsonObject usage)) {
            return null;
        }
        Optional<Long> input = AdapterSupport.tokenCount(usage, "input_tokens");
        if (input.isEmpty()) {
            return null;
        }
        Long cached = null;
        Map<String, JsonValue> vendor = new LinkedHashMap<>();
        for (Map.Entry<String, JsonValue> field : usage.fields().entrySet()) {
            switch (field.getKey()) {
                case "input_tokens", "output_tokens" -> {}
                case "input_tokens_details" -> {
                    if (field.getValue() instanceof JsonValue.JsonObject details) {
                        cached = AdapterSupport.tokenCount(details, "cached_tokens").orElse(null);
                        Map<String, JsonValue> rest = new LinkedHashMap<>(details.fields());
                        rest.remove("cached_tokens");
                        if (!rest.isEmpty()) {
                            vendor.put(field.getKey(), new JsonValue.JsonObject(rest));
                        }
                    }
                }
                default -> vendor.put(field.getKey(), field.getValue());
            }
        }
        return new DecisionUsage(
                input.get(),
                AdapterSupport.tokenCount(usage, "output_tokens").orElse(null),
                cached,
                new JsonValue.JsonObject(vendor));
    }

    /**
     * How a wire writes an answer, where System One's and OpenAI's differ.
     *
     * @param yesNoType the type of the answer to a yes or no question
     * @param yesNoField the field of that answer with its probability
     * @param legend whether the answer to a score question gives the levels again as {@code legend}
     * @param byName reads the probabilities of the options with these names, in their order
     * @param byLevel reads the probabilities of the levels from 0, as many as given, in their order
     */
    record AnswerForm(
            String yesNoType,
            String yesNoField,
            boolean legend,
            ProbabilityReader<List<String>> byName,
            ProbabilityReader<Integer> byLevel) {
        String wireType(Question question) {
            return switch (question) {
                case Question.YesNo _ -> yesNoType;
                case Question.Choice _ -> "choice";
                case Question.Score _ -> "score";
            };
        }
    }

    /** Reads one probability for each option or level, adding up to 1. */
    @FunctionalInterface
    interface ProbabilityReader<T> {
        List<Double> read(JsonValue value, T of, Function<String, LlmProviderException> wrong);
    }

    /** System One's form: the probabilities are an object, keyed by option name or level index. */
    private static final AnswerForm ANSWERS =
            new AnswerForm(
                    "noul",
                    "noul",
                    true,
                    SystemOneProvider::keyed,
                    (value, levels, wrong) ->
                            keyed(
                                    value,
                                    IntStream.range(0, levels).mapToObj(Integer::toString).toList(),
                                    wrong));

    /** One answer, of the question's type or a refusal. */
    static Answer readAnswer(Question question, Map<String, JsonValue> answer, AnswerForm form) {
        String id = question.id();
        Function<String, LlmProviderException> wrong =
                detail ->
                        malformed(
                                "the answer to "
                                        + AdapterSupport.jsonInString(JsonValue.of(id))
                                        + ": "
                                        + detail);
        if (takeRefusal(answer, form.wireType(question), wrong)) {
            return new Answer.Refused(id, new JsonValue.JsonObject(answer));
        }
        Double confidence = probabilityField(answer, "confidence", wrong);
        return switch (question) {
            case Question.YesNo _ ->
                    new Answer.YesNo(
                            id,
                            probabilityField(answer, form.yesNoField(), wrong),
                            confidence,
                            new JsonValue.JsonObject(answer));
            case Question.Choice(_, _, var options) -> {
                List<String> names = options.stream().map(ChoiceOption::name).toList();
                String choice = choiceField(answer, names, wrong);
                List<ChoiceProbability> probabilities =
                        take(answer, "probabilities")
                                .map(v -> byName(names, form.byName().read(v, names, wrong)))
                                .orElse(null);
                yield new Answer.Choice(
                        id, choice, probabilities, confidence, new JsonValue.JsonObject(answer));
            }
            case Question.Score(_, _, var levels) -> {
                if (form.legend()) {
                    // The levels again by index: the caller has them.
                    answer.remove("legend");
                }
                Double score = scoreField(answer, levels.size(), wrong);
                List<Double> probabilities =
                        take(answer, "probabilities")
                                .map(v -> form.byLevel().read(v, levels.size(), wrong))
                                .orElse(null);
                yield new Answer.Score(
                        id, score, probabilities, confidence, new JsonValue.JsonObject(answer));
            }
        };
    }

    /**
     * Takes {@code type} out of an answer: {@code true} for a refusal, {@code false} for the
     * question's own type; any other is refused.
     */
    private static boolean takeRefusal(
            Map<String, JsonValue> answer,
            String wireType,
            Function<String, LlmProviderException> wrong) {
        JsonValue type = answer.remove("type");
        String name = type == null ? null : type.asString().orElse(null);
        if ("refusal".equals(name)) {
            return true;
        }
        if (!wireType.equals(name)) {
            throw wrong.apply(
                    "its type is "
                            + (type == null ? "absent" : JsonCodec.stringify(type))
                            + ", not "
                            + wireType
                            + " or refusal");
        }
        return false;
    }

    /** The {@code choice} of an answer: absent, or the name of an option. */
    private static @Nullable String choiceField(
            Map<String, JsonValue> answer,
            List<String> names,
            Function<String, LlmProviderException> wrong) {
        return take(answer, "choice")
                .map(
                        v ->
                                v.asString()
                                        .filter(names::contains)
                                        .orElseThrow(
                                                () ->
                                                        wrong.apply(
                                                                "choice is not the name of an option")))
                .orElse(null);
    }

    /** The {@code score} of an answer: absent, or a number from 0 to the index of the last level. */
    private static @Nullable Double scoreField(
            Map<String, JsonValue> answer,
            int levels,
            Function<String, LlmProviderException> wrong) {
        int top = levels - 1;
        return take(answer, "score")
                .map(
                        v ->
                                v.asNumber()
                                        .map(JsonValue.JsonNumber::doubleValue)
                                        .filter(n -> n >= 0.0 && n <= top)
                                        .orElseThrow(
                                                () ->
                                                        wrong.apply(
                                                                "score is not a number from 0 to "
                                                                        + top)))
                .orElse(null);
    }

    /** The probability of each option, {@code probabilities} being in the order of {@code names}. */
    private static List<ChoiceProbability> byName(List<String> names, List<Double> probabilities) {
        return IntStream.range(0, names.size())
                .mapToObj(i -> new ChoiceProbability(names.get(i), probabilities.get(i)))
                .toList();
    }

    /** A probability or a confidence of an answer: absent, or a number from 0 to 1. */
    private static @Nullable Double probabilityField(
            Map<String, JsonValue> answer, String name, Function<String, LlmProviderException> wrong) {
        return take(answer, name)
                .map(
                        v ->
                                probability(v)
                                        .orElseThrow(
                                                () -> wrong.apply(name + " is not a number from 0 to 1")))
                .orElse(null);
    }

    /** A field of an answer; one whose value is null is absent. */
    private static Optional<JsonValue> take(Map<String, JsonValue> answer, String name) {
        return Optional.ofNullable(answer.remove(name)).filter(v -> !v.isNull());
    }

    /** The probabilities of an object whose keys are exactly {@code keys}, in their order, adding up to 1. */
    private static List<Double> keyed(
            JsonValue value, List<String> keys, Function<String, LlmProviderException> wrong) {
        if (!(value instanceof JsonValue.JsonObject object)) {
            throw wrong.apply("probabilities is not an object");
        }
        if (object.fields().size() != keys.size()) {
            throw wrong.apply("probabilities does not have one entry per option or level");
        }
        List<Double> read = new ArrayList<>(keys.size());
        for (String key : keys) {
            String quoted = AdapterSupport.jsonInString(JsonValue.of(key));
            JsonValue p = object.get(key);
            if (p == null) {
                throw wrong.apply("probabilities has no entry for " + quoted);
            }
            read.add(
                    probability(p)
                            .orElseThrow(
                                    () ->
                                            wrong.apply(
                                                    "the probability of "
                                                            + quoted
                                                            + " is not a number from 0 to 1")));
        }
        checkSum(read, wrong);
        return List.copyOf(read);
    }

    /** Refuses the probabilities of one answer that do not add up to 1. */
    static void checkSum(
            List<Double> probabilities, Function<String, LlmProviderException> wrong) {
        double sum = 0.0;
        for (double probability : probabilities) {
            sum += probability;
        }
        if (Math.abs(sum - 1.0) > SUM_TOLERANCE) {
            throw wrong.apply("the probabilities add up to " + sum + ", not 1");
        }
    }

    /** A number from 0 to 1. */
    static Optional<Double> probability(JsonValue value) {
        return value.asNumber()
                .map(JsonValue.JsonNumber::doubleValue)
                .filter(p -> p >= 0.0 && p <= 1.0);
    }

    /** {@code GET /v1/models} in TypeSafe's shape: {@code models[].name}. */
    private static List<ModelInfo> parseModels(byte[] raw) {
        Optional<JsonValue.JsonObject> answer =
                AdapterSupport.parseJson(raw, "models list").asObject();
        answer.ifPresent(
                body ->
                        VendorErrors.refuse(
                                ProviderKind.SYSTEM_ONE, body, resp -> classifyError(resp, "")));
        JsonValue.JsonArray models =
                answer.flatMap(body -> body.getArray("models"))
                        .orElseThrow(
                                () -> malformed("models list response missing 'models' array"));
        List<ModelInfo> out = new ArrayList<>(models.size());
        for (JsonValue entry : models.elements()) {
            String name =
                    entry.asObject()
                            .flatMap(model -> model.getString("name"))
                            .filter(n -> !n.isEmpty())
                            .orElseThrow(
                                    () -> malformed("models list entry missing non-empty 'name'"));
            out.add(new ModelInfo(name));
        }
        return List.copyOf(out);
    }

    /**
     * The error of an answer ({@code spec/v0.3.md} §7.6, "Errors"), keyed on the protocol and
     * never on a model name.
     */
    private static LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
        String text = errorText(resp.body());
        return contextExceeded(resp.status(), text, model)
                .orElseGet(() -> HttpEgress.classifyGenericStatus(resp, text));
    }

    /**
     * {@code context_exceeded} when an error of {@code status}, {@code 400} or above but not
     * {@code 402} or {@code 429}, says in {@code text} that the state does not fit the model
     * ({@code spec/v0.3.md} §7.6, System One rule 2), whatever the status says.
     *
     * @param status the HTTP status
     * @param text the error's text
     * @param model the model asked for
     * @return the error, or empty when the text names none of the over-context phrases
     */
    static Optional<LlmProviderError> contextExceeded(int status, String text, String model) {
        String lower = text.toLowerCase(Locale.ROOT);
        return status >= 400
                        && status != 402
                        && status != 429
                        && CONTEXT_EXCEEDED_PHRASES.stream().anyMatch(lower::contains)
                ? Optional.of(new LlmProviderError.ContextExceeded(model))
                : Optional.empty();
    }

    /**
     * The text of an error body, read from the shapes the servers of the protocol send; the first
     * shape the body has gives it.
     *
     * @param body the error body
     * @return its text
     */
    static String errorText(byte[] body) {
        String raw = new String(body, StandardCharsets.UTF_8);
        JsonValue.JsonObject fields;
        try {
            if (!(JsonCodec.parse(body) instanceof JsonValue.JsonObject object)) {
                return raw;
            }
            fields = object;
        } catch (IllegalArgumentException _) {
            return raw;
        }
        JsonValue detail = fields.get("detail");
        JsonValue error = fields.get("error");
        if (detail instanceof JsonValue.JsonString(var text)) {
            return text;
        }
        if (detail instanceof JsonValue.JsonArray entries) {
            Optional<String> text = validationText(entries);
            if (text.isPresent()) {
                return text.get();
            }
        }
        if (detail instanceof JsonValue.JsonObject object) {
            return codedMessage(object).orElseGet(() -> AdapterSupport.jsonInString(object));
        }
        if (error instanceof JsonValue.JsonObject object) {
            Optional<String> text = codedMessage(object);
            if (text.isPresent()) {
                return text.get();
            }
        }
        Optional<String> text = codedMessage(fields);
        if (text.isPresent()) {
            return text.get();
        }
        if (error instanceof JsonValue.JsonString(var plain)) {
            return plain;
        }
        return raw;
    }

    /** FastAPI's validation entries: each {@code msg}, after its {@code loc} joined with {@code .} and {@code : }. */
    private static Optional<String> validationText(JsonValue.JsonArray entries) {
        List<String> texts = new ArrayList<>();
        for (JsonValue entry : entries.elements()) {
            if (!(entry instanceof JsonValue.JsonObject object)
                    || !(object.get("msg") instanceof JsonValue.JsonString(var message))) {
                continue;
            }
            Optional<String> location =
                    object.getArray("loc").filter(loc -> !loc.isEmpty()).flatMap(SystemOneProvider::joined);
            texts.add(location.map(at -> at + ": " + message).orElse(message));
        }
        return texts.isEmpty() ? Optional.empty() : Optional.of(String.join("; ", texts));
    }

    /** The parts of a {@code loc} joined with {@code .}, when each is a string or an integer. */
    private static Optional<String> joined(JsonValue.JsonArray location) {
        List<String> parts = new ArrayList<>(location.size());
        for (JsonValue part : location.elements()) {
            switch (part) {
                case JsonValue.JsonString(var text) -> parts.add(text);
                case JsonValue.JsonNumber number when number.isIntegral() ->
                        parts.add(number.decimalString());
                case JsonValue.JsonNumber _,
                        JsonValue.JsonNull _,
                        JsonValue.JsonBool _,
                        JsonValue.JsonArray _,
                        JsonValue.JsonObject _ -> {
                    return Optional.empty();
                }
            }
        }
        return Optional.of(String.join(".", parts));
    }

    /**
     * An object's {@code message} string, after its {@code code}, or else its {@code type}, and
     * {@code : } when that is a non-empty string.
     */
    private static Optional<String> codedMessage(JsonValue.JsonObject object) {
        return object.getString("message")
                .map(
                        message ->
                                object.getString("code")
                                        .filter(s -> !s.isEmpty())
                                        .or(() -> object.getString("type").filter(s -> !s.isEmpty()))
                                        .map(prefix -> prefix + ": " + message)
                                        .orElse(message));
    }

    /** A {@code parse} error. */
    static LlmProviderException malformed(String detail) {
        return new LlmProviderError.Parse(detail).toException();
    }
}

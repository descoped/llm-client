package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.egress.NoRetry;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * Decisions ({@code spec/v0.1.md} §7.6): the types, the request rules, the System One wire, and
 * the decision routes of OpenRouter and OpenAI.
 */
class DecisionTest {
    private static final DecisionCapabilities ALL =
            new DecisionCapabilities(EnumSet.allOf(QuestionType.class), true, true, true, true);

    /** What the System One wire can send, which OpenRouter's decider shares. */
    private static final DecisionCapabilities NO_PARTS =
            new DecisionCapabilities(EnumSet.allOf(QuestionType.class), true, true, false, true);

    private static DecisionRequest request(Question... questions) {
        return new DecisionRequest("m", DecisionState.text("state"), List.of(questions));
    }

    private static LlmProviderError refusal(Runnable call) {
        return assertThrows(LlmProviderException.class, call::run).error();
    }

    @Test
    void buildersMakeAValidRequest() {
        DecisionRequest request =
                request(
                        Question.choice(
                                "topic",
                                "About?",
                                List.of(ChoiceOption.of("a").withDescription("A"), ChoiceOption.of("b"))),
                        Question.yesNo("refund", "Refund?").withDefinitions("yes", null),
                        Question.score("urgency", "Urgent?", "low", "high"));
        Decisions.checkRequest(request, ALL);
        assertEquals(
                List.of(QuestionType.CHOICE, QuestionType.YES_NO, QuestionType.SCORE),
                request.questions().stream().map(Question::type).toList());
        String json =
                "{\"model\":\"m\",\"state\":{\"kind\":\"text\",\"text\":\"state\"},\"questions\":["
                        + "{\"kind\":\"choice\",\"id\":\"topic\",\"instructions\":\"About?\","
                        + "\"options\":[{\"name\":\"a\",\"description\":\"A\"},{\"name\":\"b\"}]},"
                        + "{\"kind\":\"yes_no\",\"id\":\"refund\",\"instructions\":\"Refund?\",\"true_means\":\"yes\"},"
                        + "{\"kind\":\"score\",\"id\":\"urgency\",\"instructions\":\"Urgent?\",\"levels\":[\"low\",\"high\"]}]}";
        assertEquals(request, DecisionRequest.fromJson(JsonCodec.parse(json)));
    }

    @Test
    void structureIsCheckedBeforeCapabilities() {
        DecisionCapabilities none = new DecisionCapabilities(EnumSet.noneOf(QuestionType.class), true, true, true, true);
        LlmProviderError badId = refusal(() -> Decisions.checkRequest(request(Question.yesNo("a b", "x")), none));
        assertTrue(
                ((LlmProviderError.Configuration) badId).message().contains("must have an id"),
                badId::toString);
        LlmProviderError noType = refusal(() -> Decisions.checkRequest(request(Question.yesNo("ab", "x")), none));
        assertTrue(
                ((LlmProviderError.Configuration) noType).message().contains("no yes_no questions"),
                noType::toString);
        DecisionCapabilities noDefinitions =
                new DecisionCapabilities(ALL.questionTypes(), false, true, true, true);
        LlmProviderError definitions =
                refusal(
                        () ->
                                Decisions.checkRequest(
                                        request(Question.yesNo("ab", "x").withDefinitions(null, "no")),
                                        noDefinitions));
        assertInstanceOf(LlmProviderError.Configuration.class, definitions);
    }

    @Test
    void aStateHasItsJsonForm() {
        DecisionState state =
                DecisionState.parts(
                        StatePart.text("a"),
                        StatePart.json(JsonCodec.parse("{\"b\":1}")),
                        StatePart.image(MediaSource.base64("image/png", "iVBORw0KGgo=")),
                        StatePart.image(MediaSource.url("https://example.com/a.png")));
        String json =
                "{\"kind\":\"parts\",\"parts\":[{\"kind\":\"text\",\"text\":\"a\"},"
                        + "{\"kind\":\"json\",\"value\":{\"b\":1}},"
                        + "{\"kind\":\"image\",\"source\":{\"kind\":\"base64\","
                        + "\"media_type\":\"image/png\",\"data\":\"iVBORw0KGgo=\"}},"
                        + "{\"kind\":\"image\",\"source\":{\"kind\":\"url\","
                        + "\"url\":\"https://example.com/a.png\"}}]}";
        assertEquals(json, JsonCodec.stringify(state.toJson()));
        for (DecisionState each :
                List.of(state, DecisionState.text("a"), DecisionState.json(JsonValue.array()))) {
            assertEquals(each, DecisionState.fromJson(each.toJson()));
        }
    }

    @Test
    void aStateKeepsItsOwnCopyOfTheParts() {
        List<StatePart> given = new ArrayList<>(List.of(StatePart.text("a")));
        DecisionState.Parts state = DecisionState.parts(given);
        given.clear();
        assertEquals(List.of(StatePart.text("a")), state.parts());
        assertThrows(UnsupportedOperationException.class, () -> state.parts().clear());
    }

    @Test
    void aStateOfPartsIsCheckedBeforeItIsRefusedAsNotOffered() {
        String[] expected = {"at least one part", "no state made of parts"};
        List<DecisionState> states =
                List.of(DecisionState.parts(), DecisionState.parts(StatePart.text("x")));
        for (int i = 0; i < expected.length; i++) {
            DecisionRequest request =
                    new DecisionRequest("m", states.get(i), List.of(Question.yesNo("a", "x")));
            LlmProviderError error = refusal(() -> Decisions.checkRequest(request, NO_PARTS));
            String message =
                    assertInstanceOf(LlmProviderError.Configuration.class, error).message();
            assertTrue(message.contains(expected[i]), message);
        }
    }

    @Test
    void depthCountsContainersOnly() {
        JsonValue deep = JsonValue.array();
        for (int i = 1; i < Decisions.MAX_STATE_DEPTH; i++) {
            deep = JsonValue.array(deep);
        }
        JsonValue atLimit = deep;
        Decisions.checkRequest(
                new DecisionRequest("m", DecisionState.json(atLimit), List.of(Question.yesNo("a", "x"))), ALL);
        JsonValue over = JsonValue.array(atLimit);
        assertInstanceOf(
                LlmProviderError.Configuration.class,
                refusal(
                        () ->
                                Decisions.checkRequest(
                                        new DecisionRequest(
                                                "m", DecisionState.json(over), List.of(Question.yesNo("a", "x"))),
                                        ALL)));
        JsonValue scalarsDeep = JsonValue.array(JsonValue.of(1L), JsonValue.of("x"));
        Decisions.checkRequest(
                new DecisionRequest("m", DecisionState.json(scalarsDeep), List.of(Question.yesNo("a", "x"))),
                ALL);
    }

    @Test
    void usageReportsAbsentCountsAsZeroToTheObserver() {
        TokenUsage usage = new DecisionUsage(7L, null, 2L, JsonValue.JsonObject.EMPTY).toTokenUsage();
        assertEquals(new TokenUsage(7L, 0L, 2L), usage);
    }

    @Test
    void kindsWithoutADeciderHaveNoAnswer() {
        DecisionRequest request = request(Question.yesNo("a", "x"));
        byte[] body = "{}".getBytes(StandardCharsets.UTF_8);
        for (ProviderKind kind : ProviderKind.values()) {
            LlmProviderError error = refusal(() -> Decisions.parse(kind, request, body));
            switch (kind) {
                case SYSTEM_ONE, OPENROUTER, OPENAI ->
                        assertInstanceOf(LlmProviderError.Parse.class, error);
                case OPENAI_COMPATIBLE, GEMINI, ANTHROPIC ->
                        assertInstanceOf(LlmProviderError.Configuration.class, error);
            }
        }
    }

    @Test
    void aKeyGivenTwiceIsRefusedAtAnyDepth() {
        DecisionRequest request = request(Question.yesNo("a", "x"));
        byte[] twice =
                "{\"answers\":{\"a\":{\"type\":\"noul\",\"noul\":0.5,\"noul\":0.6}}}"
                        .getBytes(StandardCharsets.UTF_8);
        assertInstanceOf(
                LlmProviderError.Parse.class,
                refusal(() -> Decisions.parse(ProviderKind.SYSTEM_ONE, request, twice)));
    }

    @Test
    void aBodyNestedMoreThan64LevelsIsRefusedAsItIsRead() {
        DecisionRequest request = request(Question.yesNo("a", "x"));
        int levels = 8 * 1024 * 1024;
        byte[] deep =
                ("[".repeat(levels) + "]".repeat(levels)).getBytes(StandardCharsets.UTF_8);
        LlmProviderError error =
                refusal(() -> Decisions.parse(ProviderKind.SYSTEM_ONE, request, deep));
        LlmProviderError.Parse parse = assertInstanceOf(LlmProviderError.Parse.class, error);
        assertTrue(parse.detail().contains("nesting depth"), parse.detail());
    }

    @Test
    void theFactoryGivesADeciderAndNothingElse() {
        try (Provider local = LlmProviders.systemOne("http://127.0.0.1:11434", null)) {
            assertEquals(ProviderKind.SYSTEM_ONE, local.kind());
            assertEquals(ProviderAuthMode.UNSPECIFIED, local.authMode());
            assertTrue(local.decider().isPresent());
            assertTrue(local.chat().isEmpty());
            assertTrue(local.embedder().isEmpty());
            assertTrue(local.transcriber().isEmpty());
            assertTrue(local.imageGenerator().isEmpty());
            assertTrue(local.speechGenerator().isEmpty());
            assertEquals(NO_PARTS, local.decider().orElseThrow().capabilities());
        }
        try (Provider hosted = LlmProviders.systemOne("ts-key")) {
            assertEquals(ProviderAuthMode.API_KEY, hosted.authMode());
        }
        char[] key = "ts-char-key".toCharArray();
        try (Provider hosted = LlmProviders.systemOne(key)) {
            assertEquals(ProviderAuthMode.API_KEY, hosted.authMode());
        }
        assertArrayEquals(new char["ts-char-key".length()], key);
    }

    @Test
    void aKeylessProviderNeedsALoopbackAddress() {
        for (String url :
                List.of(
                        "https://api.typesafe.ai",
                        "https://decisions.example.com",
                        "http://decisions.example.com")) {
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    refusal(() -> LlmProviders.systemOne(url, null).close()),
                    url);
        }
    }

    @Test
    void aBearerTokenIsTakenAndGcpAdcIsRefused() {
        ProviderProfile profile =
                ProviderProfile.of(ProviderProfileParams.builder("s1", ProviderKind.SYSTEM_ONE).build());
        try (ProviderCredential token = ProviderCredential.oauthBearer("tok-canary");
                Provider provider = LlmProviders.create(profile, token)) {
            assertEquals(ProviderAuthMode.OAUTH_BEARER, provider.authMode());
        }
        try (ProviderCredential adc = ProviderCredential.gcpAdc("p", "us-central1", "ya29.canary")) {
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> LlmProviders.create(profile, adc).close());
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
            assertFalse(String.valueOf(ex).contains("ya29.canary"));
        }
    }

    @Test
    void aClosedProviderEndsItsDecider() {
        Decider decider;
        try (Provider provider = LlmProviders.systemOne("http://127.0.0.1:9", null)) {
            decider = provider.decider().orElseThrow();
        }
        assertInstanceOf(
                LlmProviderError.Configuration.class,
                refusal(() -> decider.decide(request(Question.yesNo("a", "x")))));
    }

    @Test
    void aRecordingProviderPassesTheDeciderThrough() {
        try (Provider provider = LlmProviders.systemOne("http://127.0.0.1:9", null);
                RecordingProvider recording = new RecordingProvider(provider)) {
            assertSame(provider.decider().orElseThrow(), recording.decider().orElseThrow());
            assertTrue(recording.chat().isEmpty());
        }
    }

    @Test
    void theBodyKeepsTheOrderOfQuestionsAndOptions() throws Exception {
        DecisionRequest request =
                new DecisionRequest(
                        "m",
                        DecisionState.text("s"),
                        List.of(
                                Question.score("z", "x", "low", "high"),
                                Question.choice(
                                        "b",
                                        "x",
                                        List.of(ChoiceOption.of("zeta"), ChoiceOption.of("alpha").withDescription("A"))),
                                Question.yesNo("a", "x")));
        String answer =
                "{\"answers\":{\"a\":{\"type\":\"refusal\"},\"b\":{\"type\":\"refusal\"},"
                        + "\"z\":{\"type\":\"refusal\"}}}";
        assertEquals(
                "{\"model\":\"m\",\"state\":\"s\",\"questions\":{"
                        + "\"z\":{\"type\":\"score\",\"instructions\":\"x\",\"criteria\":[\"low\",\"high\"]},"
                        + "\"b\":{\"type\":\"choice\",\"instructions\":\"x\",\"criteria\":{\"zeta\":null,\"alpha\":\"A\"}},"
                        + "\"a\":{\"type\":\"noul\",\"instructions\":\"x\"}}}",
                exchange(request, 200, answer).body());
        JsonValue.JsonObject options =
                JsonCodec.parse("{\"questions\":{\"b\":{\"criteria\":{\"beta\":\"B\"}},\"y\":{}}}")
                        .asObject()
                        .orElseThrow();
        String body = exchange(request.withProviderOptions(options), 200, answer).body();
        assertTrue(body.contains("\"criteria\":{\"zeta\":null,\"alpha\":\"A\",\"beta\":\"B\"}"), body);
        assertTrue(
                body.contains("\"a\":{\"type\":\"noul\",\"instructions\":\"x\"},\"y\":{}}"), body);
    }

    @Test
    void errorTextIsReadFromEachShape() throws Exception {
        String[][] cases = {
            {"{\"detail\":\"bad\"}", "bad"},
            {
                "{\"detail\":[{\"loc\":[\"body\",0],\"msg\":\"m1\"},{\"loc\":[],\"msg\":\"m2\"},{\"msg\":7}]}",
                "body.0: m1; m2"
            },
            {"{\"detail\":{\"code\":\"c\",\"message\":\"m\"}}", "c: m"},
            {"{\"detail\":{\"reason\":\"r\"}}", "{\"reason\":\"r\"}"},
            {"{\"error\":{\"code\":500,\"message\":\"m\",\"type\":\"server_error\"}}", "server_error: m"},
            {"{\"object\":\"error\",\"message\":\"m\",\"type\":\"\",\"code\":400}", "m"},
            {"{\"error\":\"plain\"}", "plain"},
            {"{\"detail\":[{\"loc\":[\"a\"]}],\"error\":\"e\"}", "e"},
            {"Bad Request", "Bad Request"},
        };
        DecisionRequest request = request(Question.yesNo("a", "x"));
        for (String[] c : cases) {
            LlmProviderError error = exchange(request, 400, c[0]).error();
            assertEquals(new LlmProviderError.Status(400, c[1]), error, c[0]);
        }
    }

    @Test
    void overContextIsKeyedOnTheTextNotTheStatus() throws Exception {
        DecisionRequest request = request(Question.yesNo("a", "x"));
        String[][] cases = {
            {"400", "{\"detail\":{\"code\":\"max_tokens_exceeded\",\"message\":\"m\"}}"},
            {"500", "{\"error\":{\"message\":\"input (9 tokens) is too large to process\"}}"},
            {"400", "{\"error\":\"The prompt is longer than the context length\"}"},
            {
                "400",
                "{\"error\":{\"message\":\"question 'q': 9 prompt tokens exceed max_num_batched_tokens=8\","
                        + "\"type\":\"BadRequestError\",\"code\":400}}"
            },
        };
        for (String[] c : cases) {
            LlmProviderError error = exchange(request, Integer.parseInt(c[0]), c[1]).error();
            assertEquals(new LlmProviderError.ContextExceeded("m", null, null), error, c[1]);
        }
        LlmProviderError limited =
                exchange(request, 429, "{\"detail\":\"max_tokens_exceeded\"}").error();
        assertInstanceOf(LlmProviderError.RateLimited.class, limited);
    }

    @Test
    void onlyOpenRouterOfTheChatKindsGivesOutADecider() {
        try (Provider openrouter = LlmProviders.openrouter("sk-or-canary")) {
            assertTrue(openrouter.chat().isPresent());
            assertEquals(NO_PARTS, openrouter.decider().orElseThrow().capabilities());
        }
        try (Provider compatible = LlmProviders.openaiCompatible("http://127.0.0.1:8080")) {
            assertTrue(compatible.chat().isPresent());
            assertTrue(compatible.decider().isEmpty());
        }
    }

    @Test
    void aClosedOpenRouterProviderEndsItsDecider() {
        Decider decider;
        try (Provider provider = LlmProviders.openrouter("sk-or-canary")) {
            decider = provider.decider().orElseThrow();
        }
        LlmProviderException ex =
                assertThrows(
                        LlmProviderException.class,
                        () -> decider.decide(request(Question.yesNo("a", "x"))));
        assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        assertFalse(String.valueOf(ex).contains("sk-or-canary"));
    }

    @Test
    void theOpenRouterAnswerCarriesTheCostAndTheReceipt() {
        DecisionRequest request = request(Question.yesNo("q", "Q?"));
        byte[] body =
                ("{\"model\":\"m-1\",\"answers\":{\"q\":{\"type\":\"noul\",\"noul\":0.5}},"
                                + "\"usage\":{\"input_tokens\":3,\"cost\":1.1e-7},\"id\":\"gen-dec-1\",\"provider\":\"P\"}")
                        .getBytes(StandardCharsets.UTF_8);
        DecisionResponse response = Decisions.parse(ProviderKind.OPENROUTER, request, body);
        assertEquals(new UpstreamRoute("0.00000011", "gen-dec-1"), response.upstreamRoute());
        assertEquals(JsonValue.of(1.1e-7), response.usage().vendor().get("cost"));
        assertEquals(JsonValue.of("gen-dec-1"), response.vendor().get("id"));
        assertEquals(
                "{\"settled_cost_usd\":\"0.00000011\",\"provider_receipt\":\"gen-dec-1\"}",
                JsonCodec.stringify(response.toJson().get("upstream_route")));
        assertEquals(null, Decisions.parse(ProviderKind.SYSTEM_ONE, request, body).upstreamRoute());
    }

    @Test
    void openRouterSendsItsPreferencesAndReadsItsErrors() throws Exception {
        DecisionRequest request = request(Question.yesNo("a", "x"));
        JsonValue preferences = JsonCodec.parse("{\"sort\":\"price\"}");
        String answer = "{\"answers\":{\"a\":{\"type\":\"refusal\"}},\"id\":\"gen-1\"}";
        Exchange sent = openRouterExchange(request, preferences, 200, answer);
        assertEquals(
                "{\"model\":\"m\",\"state\":\"state\",\"questions\":{"
                        + "\"a\":{\"type\":\"noul\",\"instructions\":\"x\"}},\"provider\":{\"sort\":\"price\"}}",
                sent.body());
        assertEquals(new UpstreamRoute(null, "gen-1"), sent.response().upstreamRoute());
        String wrapped =
                "{\"error\":{\"message\":\"Provider returned error\",\"code\":400,\"metadata\":{\"raw\":"
                        + "\"{\\\"error\\\":{\\\"message\\\":\\\"9 prompt tokens exceed max_num_batched_tokens=8\\\"}}\"}}}";
        assertEquals(
                new LlmProviderError.ContextExceeded("m", null, null),
                openRouterExchange(request, null, 400, wrapped).error());
        String inMessage =
                "{\"error\":{\"message\":\"HTTP 400: {\\\"detail\\\":\\\"9 prompt tokens exceed "
                        + "max_num_batched_tokens=8\\\"}\",\"code\":400}}";
        assertEquals(
                new LlmProviderError.ContextExceeded("m", null, null),
                openRouterExchange(request, null, 400, inMessage).error());
        String refused =
                "{\"error\":{\"message\":\"The model does not take score questions\",\"code\":400,"
                        + "\"metadata\":{\"accepted_question_types\":[\"noul\"]}}}";
        assertInstanceOf(
                LlmProviderError.Status.class, openRouterExchange(request, null, 400, refused).error());
    }

    @Test
    void theOpenAiProviderGivesOutADeciderBesideItsChatUntilItCloses() {
        Decider decider;
        try (Provider provider = LlmProviders.openai("sk-canary")) {
            assertTrue(provider.chat().isPresent());
            decider = provider.decider().orElseThrow();
            assertEquals(
                    new DecisionCapabilities(ALL.questionTypes(), false, true, true, true),
                    decider.capabilities());
        }
        LlmProviderException ex =
                assertThrows(
                        LlmProviderException.class,
                        () -> decider.decide(request(Question.yesNo("a", "x"))));
        assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        assertFalse(String.valueOf(ex).contains("sk-canary"));
    }

    @Test
    void theOverContextMessageOfDecisionsIsNotReadOnChat() throws Exception {
        String over =
                "{\"error\":{\"message\":\"Decision input exceeds the token limit.\","
                        + "\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}";
        assertEquals(
                new LlmProviderError.ContextExceeded("m", null, null),
                openAiExchange(request(Question.yesNo("a", "x")), 400, over).error());
        LlmRequest chat = LlmRequest.builder("m", List.of(Message.user("x")), 16).build();
        Exchange onChat =
                exchange(
                        400,
                        over,
                        DecisionTest::openAi,
                        ClientOptions.builder(),
                        provider -> {
                            provider.chat().orElseThrow().dispatch(chat);
                            return null;
                        });
        assertInstanceOf(LlmProviderError.Status.class, onChat.error());
    }

    /** What one decide call sent and how it ended. */
    private record Exchange(String body, DecisionResponse response, LlmProviderError error) {}

    /**
     * Runs one decide call against a loopback server that answers {@code status} with {@code
     * answer}, never retrying.
     */
    private static Exchange exchange(DecisionRequest request, int status, String answer)
            throws Exception {
        return exchange(
                request,
                status,
                answer,
                (url, options) -> LlmProviders.systemOne(url, options),
                ClientOptions.builder());
    }

    /** As {@link #exchange}, against an {@code openrouter} provider sending {@code preferences}. */
    private static Exchange openRouterExchange(
            DecisionRequest request, JsonValue preferences, int status, String answer)
            throws Exception {
        return exchange(
                request,
                status,
                answer,
                (url, options) -> LlmProviders.openrouter("sk-or-canary", url, options),
                ClientOptions.builder().openrouterProviderPreferences(preferences));
    }

    /** As {@link #exchange}, against an {@code openai} provider. */
    private static Exchange openAiExchange(DecisionRequest request, int status, String answer)
            throws Exception {
        return exchange(request, status, answer, DecisionTest::openAi, ClientOptions.builder());
    }

    private static Provider openAi(String baseUrl, ClientOptions options) {
        return LlmProviders.openai("sk-canary", baseUrl, options);
    }

    /** A provider of one kind, built for a loopback base URL. */
    private interface Factory {
        Provider create(String baseUrl, ClientOptions options);
    }

    private static Exchange exchange(
            DecisionRequest request,
            int status,
            String answer,
            Factory factory,
            ClientOptions.Builder options)
            throws Exception {
        return exchange(
                status,
                answer,
                factory,
                options,
                provider -> provider.decider().orElseThrow().decide(request));
    }

    /** Runs {@code call}, which makes one call and returns its decisions, if it made any. */
    private static Exchange exchange(
            int status,
            String answer,
            Factory factory,
            ClientOptions.Builder options,
            Function<Provider, @Nullable DecisionResponse> call)
            throws Exception {
        try (ServerSocket server = new ServerSocket(0, 50, InetAddress.getLoopbackAddress())) {
            CompletableFuture<String> seen = new CompletableFuture<>();
            Thread.ofVirtual().start(() -> answerOnce(server, status, answer, seen));
            DecisionResponse response = null;
            LlmProviderError error = null;
            try (Provider provider =
                    factory.create(
                            "http://127.0.0.1:" + server.getLocalPort(),
                            options.retryPolicy(NoRetry.INSTANCE).build())) {
                response = call.apply(provider);
            } catch (LlmProviderException ex) {
                error = ex.error();
            }
            return new Exchange(seen.get(5, TimeUnit.SECONDS), response, error);
        }
    }

    /** Accepts one connection, completes {@code seen} with its body, answers {@code status}. */
    private static void answerOnce(
            ServerSocket server, int status, String answer, CompletableFuture<String> seen) {
        try (Socket socket = server.accept()) {
            InputStream in = socket.getInputStream();
            StringBuilder head = new StringBuilder();
            int b;
            while (!head.toString().endsWith("\r\n\r\n") && (b = in.read()) != -1) {
                head.append((char) b);
            }
            int length = 0;
            for (String line : head.toString().split("\r\n")) {
                if (line.toLowerCase(Locale.ROOT).startsWith("content-length:")) {
                    length = Integer.parseInt(line.substring("content-length:".length()).trim());
                }
            }
            ByteArrayOutputStream body = new ByteArrayOutputStream();
            body.write(in.readNBytes(length));
            seen.complete(body.toString(StandardCharsets.UTF_8));
            byte[] bytes = answer.getBytes(StandardCharsets.UTF_8);
            OutputStream out = socket.getOutputStream();
            out.write(
                    ("HTTP/1.1 " + status + " X\r\ncontent-type: application/json\r\ncontent-length: "
                                    + bytes.length
                                    + "\r\nconnection: close\r\n\r\n")
                            .getBytes(StandardCharsets.US_ASCII));
            out.write(bytes);
            out.flush();
        } catch (IOException e) {
            seen.completeExceptionally(e);
        }
    }
}

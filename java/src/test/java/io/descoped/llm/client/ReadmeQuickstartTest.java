package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.CassetteEntry;
import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.cassette.ReplayProvider;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.AimdLimiter;
import io.descoped.llm.client.routing.ModelRouter;
import io.descoped.llm.client.routing.ResolvedModelRoute;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import org.junit.jupiter.api.Test;

/**
 * Compile-checked and executable verification of every snippet published in {@code java/README.md}:
 * direct vendor quickstart, streaming {@link ChunkStream#collect}, multi-turn tool replay,
 * structured output {@link LlmResponse#parseJson()}, live model discovery, deterministic cassette
 * recording/replay, and config-driven multi-provider routing.
 */
final class ReadmeQuickstartTest {

    /**
     * Compile-checks the exact direct-factory unary snippet from {@code java/README.md} §1
     * without hitting the network.
     */
    @SuppressWarnings("unused")
    static void readmeSection1UnaryCompileCheck() {
        try (LlmProvider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
            LlmRequest request =
                    LlmRequest.builder(
                                    "gpt-6-luna",
                                    List.of(
                                            Message.system("Be concise."),
                                            Message.user(
                                                    "Summarize the Java Module System in one sentence.")),
                                    128)
                            .build();

            LlmResponse response = provider.dispatch(request);
            System.out.println(response.text());
        }
    }

    /**
     * Compile-checks the exact live {@link LlmProvider#listModels()} snippet from
     * {@code java/README.md} §5 without hitting the network.
     */
    @SuppressWarnings("unused")
    static void readmeSection5ListModelsCompileCheck() {
        try (LlmProvider provider = LlmProviders.gemini(System.getenv("GEMINI_API_KEY"))) {
            List<ModelInfo> models = provider.listModels();
            for (ModelInfo model : models) {
                System.out.println(model.id() + " -> " + model.contextWindow()); // null: not published
            }
        }
    }

    /**
     * Compile-checks the retry policy and limiter snippet from {@code java/README.md} without
     * hitting the network.
     *
     * @param request the request the snippet sends
     */
    @SuppressWarnings("unused")
    static void readmeRetryPolicyAndLimiterCompileCheck(LlmRequest request) {
        AimdLimiter limiter = new AimdLimiter();
        ClientOptions options =
                ClientOptions.builder().retryPolicy(new ResilientRetry()).limiter(limiter).build();

        try (LlmProvider provider =
                LlmProviders.anthropic(System.getenv("ANTHROPIC_API_KEY"), null, options)) {
            System.out.println(provider.dispatch(request).text());
        }
    }

    @Test
    void streamingCollectSnippetMatchesReadme() {
        LlmRequest request =
                LlmRequest.builder("gpt-6-luna", List.of(Message.user("Stream a haiku")), 128)
                        .build();
        LlmProvider provider =
                new InMemoryStubProvider(
                        ProviderKind.OPENAI,
                        List.of(),
                        List.of(
                                new StreamingChunk.ModelId("gpt-6-luna"),
                                new StreamingChunk.TextDelta("Modules "),
                                new StreamingChunk.TextDelta("guard packages."),
                                new StreamingChunk.MessageDelta(
                                        FinishReason.END_TURN, new TokenUsage(10, 5, 0))));

        StringBuilder printed = new StringBuilder();
        CancellationToken cancel = CancellationToken.create();
        LlmResponse assembled =
                provider.dispatchStream(request, cancel)
                        .collect(
                                chunk -> {
                                    if (chunk instanceof StreamingChunk.TextDelta(var delta)) {
                                        printed.append(delta);
                                    }
                                });

        assertEquals("Modules guard packages.", printed.toString());
        assertEquals("Modules guard packages.", assembled.text());
        assertEquals(5L, assembled.usage().outputTokens());
    }

    @Test
    void multiTurnToolReplaySnippetMatchesReadme() {
        JsonValue weatherSchema =
                JsonCodec.parse(
                        """
                        {
                          "type": "object",
                          "additionalProperties": false,
                          "required": ["city"],
                          "properties": {
                            "city": { "type": "string" }
                          }
                        }
                        """);

        List<ToolDefinition> tools =
                List.of(new ToolDefinition("get_weather", "Lookup current weather", weatherSchema));

        LlmResponse scriptedTurn1 =
                new LlmResponse(
                        List.of(
                                new ContentBlock.Thinking("Need Oslo weather.", "sig-think-1", null),
                                new ContentBlock.ToolUse(
                                        "call_1",
                                        "get_weather",
                                        JsonValue.objectBuilder().put("city", "Oslo").build(),
                                        "sig-tool-1")),
                        FinishReason.TOOL_USE,
                        new TokenUsage(20, 15, 0),
                        "claude-sonnet-4-6",
                        null);
        LlmResponse scriptedTurn2 =
                new LlmResponse(
                        List.of(ContentBlock.text("It is 4 C in Oslo.")),
                        FinishReason.END_TURN,
                        new TokenUsage(45, 10, 0),
                        "claude-sonnet-4-6",
                        null);

        InMemoryStubProvider provider =
                new InMemoryStubProvider(
                        ProviderKind.ANTHROPIC, List.of(scriptedTurn1, scriptedTurn2), List.of());

        List<Message> history = new ArrayList<>();
        history.add(Message.user("What is the weather in Oslo?"));

        LlmRequest turn1 =
                LlmRequest.builder("claude-sonnet-4-6", history, 256)
                        .tools(tools)
                        .toolChoice(ToolChoice.AUTO)
                        .build();

        LlmResponse first = provider.dispatch(turn1);
        history.add(first.toAssistantMessage());

        List<ContentBlock.ToolResult> results = new ArrayList<>();
        for (ContentBlock.ToolUse call : first.toolUses()) {
            String city = call.input().getString("city").orElse("unknown");
            results.add(ContentBlock.toolResult(call, "{\"city\":\"" + city + "\",\"temp_c\":4}"));
        }
        history.add(Message.toolResults(results));

        LlmRequest turn2 =
                LlmRequest.builder("claude-sonnet-4-6", history, 256).tools(tools).build();
        LlmResponse answer = provider.dispatch(turn2);

        assertEquals("It is 4 C in Oslo.", answer.text());
        assertEquals(3, history.size());
        assertEquals(Role.ASSISTANT, history.get(1).role());
        assertEquals(scriptedTurn1.content(), history.get(1).content());
        assertEquals(Role.USER, history.get(2).role());
        assertEquals(
                new ContentBlock.ToolResult("call_1", "{\"city\":\"Oslo\",\"temp_c\":4}", false),
                history.get(2).content().getFirst());
    }

    @Test
    void structuredOutputParseJsonSnippetMatchesReadme() {
        JsonValue personSchema =
                JsonCodec.parse(
                        """
                        {
                          "type": "object",
                          "additionalProperties": false,
                          "required": ["name", "age"],
                          "properties": {
                            "name": { "type": "string" },
                            "age": { "type": "integer" }
                          }
                        }
                        """);

        LlmRequest request =
                LlmRequest.builder(
                                "gemini-3.5-flash-lite",
                                List.of(Message.user("Extract: Ada Lovelace, age 36.")),
                                128)
                        .responseFormat(ResponseFormat.jsonSchema("person", personSchema))
                        .build();

        LlmProvider provider =
                new InMemoryStubProvider(
                        ProviderKind.GEMINI,
                        List.of(
                                new LlmResponse(
                                        List.of(
                                                ContentBlock.text(
                                                        "{\"name\":\"Ada Lovelace\",\"age\":36}")),
                                        FinishReason.END_TURN,
                                        new TokenUsage(12, 9, 0),
                                        "gemini-3.5-flash-lite",
                                        null)),
                        List.of());

        LlmResponse response = provider.dispatch(request);
        JsonValue extracted = response.parseJson();
        assertEquals("Ada Lovelace", extracted.asObject().orElseThrow().getString("name").orElseThrow());
        assertEquals(36L, extracted.asObject().orElseThrow().getLong("age").orElseThrow());
    }

    @Test
    void cassetteSnippetMatchesReadme() {
        LlmRequest request =
                LlmRequest.builder("gpt-6-luna", List.of(Message.user("Weather in Oslo?")), 128)
                        .build();
        LlmResponse scripted =
                new LlmResponse(
                        List.of(ContentBlock.text("Clear and 4 C.")),
                        FinishReason.END_TURN,
                        new TokenUsage(8, 6, 0),
                        "gpt-6-luna",
                        null);
        LlmProvider liveProvider =
                new InMemoryStubProvider(ProviderKind.OPENAI, List.of(scripted), List.of());

        LlmCassette cassette;
        try (RecordingProvider recorder = new RecordingProvider(liveProvider)) {
            recorder.dispatch(request);
            cassette = recorder.toCassette("weather-turn-1");
        }

        String serialized = JsonCodec.stringifyPretty(cassette.toJson());
        LlmCassette loaded = LlmCassette.fromJson(JsonCodec.parse(serialized));

        try (ReplayProvider replayer = ReplayProvider.fromCassette(ProviderKind.OPENAI, loaded)) {
            LlmResponse replayed = replayer.dispatch(request);
            assertEquals("Clear and 4 C.", replayed.text());
        }
    }

    @Test
    void multiProviderRoutingSnippetMatchesReadme() {
        ProviderProfile openaiProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("openai-main", ProviderKind.OPENAI)
                                .serves(List.of("gpt-6-luna"))
                                .build());
        ProviderProfile geminiProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("gemini-main", ProviderKind.GEMINI)
                                .serves(List.of("gemini-3.5-flash-lite"))
                                .build());

        List<ModelSpec> catalog =
                List.of(
                        new ModelSpec(
                                "openai",
                                "gpt-6-luna",
                                List.of("luna"),
                                "GPT-6 Luna",
                                200_000L,
                                16_384L,
                                Set.of(
                                        ProviderCapability.BASIC_COMPLETION,
                                        ProviderCapability.TOOL_USE),
                                List.of(ReasoningEffort.LOW, ReasoningEffort.MEDIUM)),
                        new ModelSpec(
                                "gemini",
                                "gemini-3.5-flash-lite",
                                List.of("flash-lite"),
                                "Gemini 3.5 Flash Lite",
                                1_048_576L,
                                65_536L,
                                Set.of(
                                        ProviderCapability.BASIC_COMPLETION,
                                        ProviderCapability.STRUCTURED_OUTPUTS),
                                List.of(ReasoningEffort.NONE, ReasoningEffort.LOW)));

        List<ProviderProfile> profiles = List.of(openaiProfile, geminiProfile);
        ModelRouter.refuseAmbiguousRoutes(catalog, profiles);

        ResolvedModelRoute route = ModelRouter.resolveModelRoute("luna", catalog, profiles);
        Map<String, ProviderProfile> byId =
                Map.of(
                        openaiProfile.id(), openaiProfile,
                        geminiProfile.id(), geminiProfile);

        ProviderProfile selected = byId.get(route.profileId());
        assertEquals("openai-main", selected.id());
        assertEquals("gpt-6-luna", route.canonicalModel());

        LlmProvider provider;
        try (ProviderCredential credential = ProviderCredential.apiKey("sk-readme-routing-test")) {
            provider = LlmProviders.create(selected, credential);
        }
        try (provider) {
            assertEquals(ProviderKind.OPENAI, provider.kind());
            assertFalse(provider.capabilities().isEmpty());
        }

        // Verify the routed request also replays cleanly through a cassette.
        LlmRequest req =
                LlmRequest.builder(route.canonicalModel(), List.of(Message.user("Hello!")), 64)
                        .build();
        LlmResponse expected =
                new LlmResponse(
                        List.of(ContentBlock.text("Hi!")),
                        FinishReason.END_TURN,
                        new TokenUsage(3, 2, 0),
                        "gpt-6-luna",
                        null);
        LlmCassette cassette =
                new LlmCassette(
                        "routing-check",
                        Set.of(ProviderCapability.BASIC_COMPLETION),
                        List.of(new CassetteEntry(JcsCanonicalizer.requestDigest(req), expected)));
        try (ReplayProvider replayer = ReplayProvider.fromCassette(selected.kind(), cassette)) {
            LlmResponse resp = replayer.dispatch(req);
            assertTrue(resp.text().equals("Hi!"));
        }
    }

    private static final class InMemoryStubProvider implements LlmProvider {
        private final ProviderKind kind;
        private final Deque<LlmResponse> unaryResponses;
        private final List<StreamingChunk> streamChunks;

        InMemoryStubProvider(
                ProviderKind kind,
                List<LlmResponse> unaryResponses,
                List<StreamingChunk> streamChunks) {
            this.kind = kind;
            this.unaryResponses = new ArrayDeque<>(unaryResponses);
            this.streamChunks = List.copyOf(streamChunks);
        }

        @Override
        public String name() {
            return "readme-stub";
        }

        @Override
        public ProviderKind kind() {
            return kind;
        }

        @Override
        public ProviderAuthMode authMode() {
            return ProviderAuthMode.UNSPECIFIED;
        }

        @Override
        public Set<ProviderCapability> capabilities() {
            return Set.of(
                    ProviderCapability.BASIC_COMPLETION,
                    ProviderCapability.STREAMING,
                    ProviderCapability.TOOL_USE,
                    ProviderCapability.STRUCTURED_OUTPUTS);
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            Preflight.check(this, request, false, cancel);
            return unaryResponses.removeFirst();
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            Preflight.check(this, request, true, cancel);
            Deque<StreamingChunk> queue = new ArrayDeque<>(streamChunks);
            return new ChunkStream() {
                @Override
                public Optional<StreamingChunk> next() {
                    return Optional.ofNullable(queue.pollFirst());
                }

                @Override
                public void close() {
                    queue.clear();
                }
            };
        }

        @Override
        public List<ModelInfo> listModels(CancellationToken cancel) {
            cancel.throwIfCancelled();
            return List.of();
        }
    }
}

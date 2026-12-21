package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.cassette.ReplayProvider;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;

/**
 * Unit and integration tests for facade ergonomics ({@code spec/v0.1.md} §1.6, §4.3, §6.4, §7.1):
 * all 7 direct vendor factories, {@code char[]} wiping, closed-provider check ordering,
 * {@link ChunkStream#collect}, 1-arg {@link Provider} overloads, and {@link ReplayProvider}.
 */
final class FacadeErgonomicsTest {

    private static void assertWiped(char[] chars, String label) {
        for (char c : chars) {
            assertEquals('\0', c, label + " must be wiped to '\\0'");
        }
    }

    @Test
    void listModelsFollowsAtMostTwentyPages() {
        assertEquals(20, Provider.MAX_MODEL_LIST_PAGES);
    }

    @Test
    void openaiFactoryConstructsAndWipesCharArrays() {
        // OpenAI (String and char[])
        try (Provider p = LlmProviders.openai("sk-openai-direct")) {
            assertEquals(ProviderKind.OPENAI, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
            assertEquals(16, p.chat().orElseThrow().minOutputTokens());
        }
        char[] openaiChars = "sk-openai-chars".toCharArray();
        try (Provider p = LlmProviders.openai(openaiChars)) {
            assertEquals(ProviderKind.OPENAI, p.kind());
            assertWiped(openaiChars, "openai(char[])");
        }
    }

    @Test
    void geminiFactoryConstructsAndWipesCharArrays() {
        // Gemini Developer API (String and char[])
        try (Provider p = LlmProviders.gemini("gem-direct-key")) {
            assertEquals(ProviderKind.GEMINI, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
            assertEquals(1, p.chat().orElseThrow().minOutputTokens());
        }
        char[] geminiChars = "gem-direct-chars".toCharArray();
        try (Provider p = LlmProviders.gemini(geminiChars)) {
            assertEquals(ProviderKind.GEMINI, p.kind());
            assertWiped(geminiChars, "gemini(char[])");
        }
    }

    @Test
    void geminiVertexFactoryConstructsRefusesBlankTokensAndWipesCharArrays() {
        // Gemini Vertex (String and char[], eager non-empty accessToken)
        try (Provider p = LlmProviders.geminiVertex("demo-proj", "europe-west4", "ya29.tok")) {
            assertEquals(ProviderKind.GEMINI, p.kind());
            assertEquals(ProviderAuthMode.GCP_ADC, p.authMode());
        }
        char[] vertexChars = "ya29.vertex-chars".toCharArray();
        try (Provider p = LlmProviders.geminiVertex("demo-proj", "global", vertexChars)) {
            assertEquals(ProviderKind.GEMINI, p.kind());
            assertEquals(ProviderAuthMode.GCP_ADC, p.authMode());
            assertWiped(vertexChars, "geminiVertex(char[])");
        }
        for (String blank : Arrays.asList(null, "", "   ")) {
            LlmProviderException ex =
                    assertThrows(
                            LlmProviderException.class,
                            () -> LlmProviders.geminiVertex("demo-proj", "us-central1", blank));
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
        LlmProviderException nullVertexChars =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.geminiVertex(
                                        "demo-proj", "us-central1", (char[]) null));
        assertInstanceOf(LlmProviderError.Configuration.class, nullVertexChars.error());
        char[] blankVertexChars = "   ".toCharArray();
        LlmProviderException blankVertexErr =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.geminiVertex(
                                        "demo-proj", "us-central1", blankVertexChars));
        assertInstanceOf(LlmProviderError.Configuration.class, blankVertexErr.error());
        assertWiped(blankVertexChars, "geminiVertex blank char[]");

        // geminiVertex(char[]) rejects null and blank arrays fail-closed and wipes blank arrays.
        LlmProviderException nullVertexErr =
                assertThrows(
                        LlmProviderException.class,
                        () -> LlmProviders.geminiVertex("demo-proj", "europe-west4", (char[]) null));
        assertInstanceOf(LlmProviderError.Configuration.class, nullVertexErr.error());

        char[] blankVertexTok = "   ".toCharArray();
        LlmProviderException blankVertexCharErr =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.geminiVertex(
                                        "demo-proj", "europe-west4", blankVertexTok));
        assertInstanceOf(LlmProviderError.Configuration.class, blankVertexCharErr.error());
        assertWiped(blankVertexTok, "geminiVertex(char[]) on blank token");
    }

    @Test
    void nullSecretsAndProfileFieldsFromJavaCallersFailClosed() {
        // @NullMarked is not checked at run time: a Java caller can still pass null, and each
        // guard turns it into the documented error rather than a NullPointerException.
        List<Runnable> configuration =
                List.of(
                        () -> ProviderCredential.apiKey((String) null),
                        () -> ProviderCredential.apiKey((char[]) null),
                        () -> ProviderCredential.apiKey((char[]) null, SecretStorage.HEAP),
                        () -> ProviderCredential.oauthBearer((char[]) null),
                        () -> ProviderCredential.oauthBearer((char[]) null, SecretStorage.HEAP),
                        () -> LlmProviders.geminiVertex("demo-proj", "europe-west4", (String) null));
        for (Runnable call : configuration) {
            LlmProviderException ex = assertThrows(LlmProviderException.class, call::run);
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
        List<Runnable> profiles =
                List.of(
                        () ->
                                ProviderProfile.of(
                                        new ProviderProfileParams(
                                                null, ProviderKind.OPENAI, null, null, null, null,
                                                List.of(), null, null)),
                        () ->
                                ProviderProfile.of(
                                        new ProviderProfileParams(
                                                "p", null, null, null, null, null, List.of(), null,
                                                null)));
        for (Runnable call : profiles) {
            assertThrows(ProfileException.class, call::run);
        }
    }

    @Test
    void anthropicFactoryConstructsAndWipesCharArrays() {
        // Anthropic (String and char[])
        try (Provider p = LlmProviders.anthropic("sk-ant-direct")) {
            assertEquals(ProviderKind.ANTHROPIC, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
        }
        char[] anthropicChars = "sk-ant-chars".toCharArray();
        try (Provider p = LlmProviders.anthropic(anthropicChars)) {
            assertEquals(ProviderKind.ANTHROPIC, p.kind());
            assertWiped(anthropicChars, "anthropic(char[])");
        }
    }

    @Test
    void openrouterFactoryConstructsAndWipesCharArrays() {
        // OpenRouter (String and char[])
        try (Provider p = LlmProviders.openrouter("sk-or-direct")) {
            assertEquals(ProviderKind.OPENROUTER, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
        }
        char[] openrouterChars = "sk-or-chars".toCharArray();
        try (Provider p = LlmProviders.openrouter(openrouterChars)) {
            assertEquals(ProviderKind.OPENROUTER, p.kind());
            assertWiped(openrouterChars, "openrouter(char[])");
        }
    }

    @Test
    void openaiCompatibleFactoryConstructsAndRefusesARemoteWithoutKey() {
        // OpenAI-compatible (keyless loopback, keyed String, keyed char[], fail-closed remote)
        try (Provider p = LlmProviders.openaiCompatible("http://127.0.0.1:11434")) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, p.kind());
            assertEquals(ProviderAuthMode.UNSPECIFIED, p.authMode());
        }
        try (Provider p =
                LlmProviders.openaiCompatible(
                        "http://localhost:8000", ClientOptions.DEFAULTS)) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, p.kind());
            assertEquals(ProviderAuthMode.UNSPECIFIED, p.authMode());
        }
        try (Provider p =
                LlmProviders.openaiCompatible("https://compat.example.test", "sk-compat")) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
        }
        char[] compatChars = "sk-compat-chars".toCharArray();
        try (Provider p =
                LlmProviders.openaiCompatible("https://compat.example.test", compatChars)) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
            assertWiped(compatChars, "openaiCompatible(char[])");
        }
        LlmProviderException remoteKeyless =
                assertThrows(
                        LlmProviderException.class,
                        () -> LlmProviders.openaiCompatible("https://remote.example.test"));
        assertInstanceOf(LlmProviderError.Configuration.class, remoteKeyless.error());
        LlmProviderException insecureRemote =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.openaiCompatible(
                                        "http://remote.example.test", "sk-compat"));
        assertInstanceOf(LlmProviderError.Configuration.class, insecureRemote.error());
    }

    @Test
    void azureOpenaiFactoryConstructsAndWipesCharArrays() {
        // Azure OpenAI (String and char[])
        try (Provider p =
                LlmProviders.azureOpenai(
                        "https://my-azure.openai.azure.com",
                        "gpt-6-luna",
                        "2025-04-01-preview",
                        "az-secret")) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, p.kind());
            assertEquals(ProviderAuthMode.API_KEY, p.authMode());
        }
        char[] azureChars = "az-secret-chars".toCharArray();
        try (Provider p =
                LlmProviders.azureOpenai(
                        "https://my-azure.openai.azure.com",
                        "gpt-6-luna",
                        "2025-04-01-preview",
                        azureChars)) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, p.kind());
            assertWiped(azureChars, "azureOpenai(char[])");
        }
    }

    @Test
    void charArraysAreWipedWhenTheProfileIsRefused() {
        // Error-path char[] wiping when profile validation fails before credential creation.
        char[] badUrlSecret = "sk-canary-bad-url".toCharArray();
        LlmProviderException badUrlErr =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.openai(
                                        badUrlSecret,
                                        "http://not-loopback.example",
                                        ClientOptions.DEFAULTS));
        assertInstanceOf(LlmProviderError.Configuration.class, badUrlErr.error());
        assertFalse(badUrlErr.getMessage().contains("sk-canary-bad-url"));
        assertWiped(badUrlSecret, "openai(char[]) on bad baseUrl");

        char[] badVertexSecret = "ya29.canary-bad-proj".toCharArray();
        LlmProviderException badVertexErr =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.geminiVertex(
                                        "../evil",
                                        "us-central1",
                                        badVertexSecret,
                                        null,
                                        ClientOptions.DEFAULTS));
        assertInstanceOf(LlmProviderError.Configuration.class, badVertexErr.error());
        assertFalse(badVertexErr.getMessage().contains("ya29.canary-bad-proj"));
        assertWiped(badVertexSecret, "geminiVertex(char[]) on bad project");

        char[] badAzureSecret = "az-canary-dot-deploy".toCharArray();
        LlmProviderException badAzureErr =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmProviders.azureOpenai(
                                        "https://my-azure.openai.azure.com",
                                        "..",
                                        "2025-04-01-preview",
                                        badAzureSecret,
                                        ClientOptions.DEFAULTS));
        assertInstanceOf(LlmProviderError.Configuration.class, badAzureErr.error());
        assertFalse(badAzureErr.getMessage().contains("az-canary-dot-deploy"));
        assertWiped(badAzureSecret, "azureOpenai(char[]) on dot-segment deployment");
    }

    @Test
    void closedProviderCheckOrderIsCancelThenClosedThenPreflightAcrossAllProviders() {
        // Each provider is built inside the try, so one that fails to build leaves none of the
        // others open.
        List<Supplier<Provider>> factories =
                List.of(
                        () -> LlmProviders.openai("sk-close-openai"),
                        () -> LlmProviders.openaiCompatible("http://127.0.0.1:11434"),
                        () -> LlmProviders.openaiCompatible("https://compat.example.test", "sk-compat"),
                        () -> LlmProviders.azureOpenai(
                                "https://my-azure.openai.azure.com",
                                "gpt-6-luna",
                                "2025-04-01-preview",
                                "az-close"),
                        () -> LlmProviders.openrouter("sk-close-or"),
                        () -> LlmProviders.gemini("gem-close-key"),
                        () -> LlmProviders.geminiVertex("demo-proj", "us-central1", "ya29.close"),
                        () -> LlmProviders.anthropic("sk-close-ant"),
                        () -> ReplayProvider.fromCassette(
                                ProviderKind.OPENAI,
                                new LlmCassette("empty", Set.of(), List.of())));
        List<Provider> providers = new ArrayList<>();

        // Deliberately invalid preflight request (empty model, maxTokens = 0) so we prove the
        // closed check fires BEFORE Preflight.check, while cancellation still wins over closed.
        LlmRequest invalidPreflightReq =
                LlmRequest.builder("", List.of(Message.user("hi")), 0).build();
        CancellationToken cancelled = CancellationToken.create();
        cancelled.cancel();

        try {
            for (Supplier<Provider> factory : factories) {
                providers.add(factory.get());
            }
            for (Provider provider : providers) {
                // The chat is taken before the close: closing the provider ends it.
                Chat chat = provider.chat().orElseThrow();
                provider.close();
                provider.close(); // idempotent

                // 1. Closed beats preflight (dispatch, dispatchStream, listModels).
                LlmProviderException dispatchClosed =
                        assertThrows(
                                LlmProviderException.class,
                                () -> chat.dispatch(invalidPreflightReq));
                assertInstanceOf(LlmProviderError.Configuration.class, dispatchClosed.error());
                assertTrue(
                        dispatchClosed.getMessage().contains("closed"),
                        "expected closed error before preflight for " + provider.name());

                LlmProviderException streamClosed =
                        assertThrows(
                                LlmProviderException.class,
                                () -> chat.dispatchStream(invalidPreflightReq));
                assertInstanceOf(LlmProviderError.Configuration.class, streamClosed.error());
                assertTrue(
                        streamClosed.getMessage().contains("closed"),
                        "expected closed error before preflight for " + provider.name());

                LlmProviderException listClosed =
                        assertThrows(LlmProviderException.class, provider::listModels);
                assertInstanceOf(LlmProviderError.Configuration.class, listClosed.error());
                assertTrue(
                        listClosed.getMessage().contains("closed"),
                        "expected closed error on listModels for " + provider.name());

                // 2. Cancellation beats closed (dispatch, dispatchStream, listModels).
                LlmProviderException dispatchCancel =
                        assertThrows(
                                LlmProviderException.class,
                                () -> chat.dispatch(invalidPreflightReq, cancelled));
                assertInstanceOf(LlmProviderError.Cancelled.class, dispatchCancel.error());

                LlmProviderException streamCancel =
                        assertThrows(
                                LlmProviderException.class,
                                () -> chat.dispatchStream(invalidPreflightReq, cancelled));
                assertInstanceOf(LlmProviderError.Cancelled.class, streamCancel.error());

                LlmProviderException listCancel =
                        assertThrows(
                                LlmProviderException.class, () -> provider.listModels(cancelled));
                assertInstanceOf(LlmProviderError.Cancelled.class, listCancel.error());
            }
        } finally {
            providers.forEach(Provider::close);
        }
    }

    @Test
    void chunkStreamCollectPushesBeforeCallbackAndAlwaysCloses() {
        // 1. Happy path: collects full response, invokes callback in order, and closes stream.
        List<StreamingChunk> seen = new ArrayList<>();
        StubChunkStream happy =
                new StubChunkStream(
                        List.of(
                                new StreamingChunk.ModelId("gpt-6-luna"),
                                new StreamingChunk.TextDelta("Hello, "),
                                new StreamingChunk.TextDelta("world!"),
                                new StreamingChunk.MessageDelta(
                                        FinishReason.END_TURN, new TokenUsage(3, 4, 0))),
                        null);
        LlmResponse resp = happy.collect(seen::add);
        assertTrue(happy.closed.get(), "collect() must close stream on success");
        assertEquals(4, seen.size());
        assertEquals("Hello, world!", resp.text());
        assertEquals("gpt-6-luna", resp.modelId());
        assertEquals(FinishReason.END_TURN, resp.finishReason());

        // 2. Push-before-callback invariant: invalid chunk fails aggregator before onChunk sees it.
        List<StreamingChunk> seenBeforeErr = new ArrayList<>();
        StubChunkStream badChunkStream =
                new StubChunkStream(
                        List.of(
                                new StreamingChunk.TextDelta("ok"),
                                new StreamingChunk.ToolUseDelta("{\"a\":1}")),
                        null);
        LlmProviderException aggErr =
                assertThrows(
                        LlmProviderException.class,
                        () -> badChunkStream.collect(seenBeforeErr::add));
        assertInstanceOf(LlmProviderError.Parse.class, aggErr.error());
        assertTrue(badChunkStream.closed.get(), "collect() must close stream on aggregator error");
        assertEquals(
                List.of(new StreamingChunk.TextDelta("ok")),
                seenBeforeErr,
                "onChunk must NOT be invoked for a chunk rejected by StreamAggregator.push");

        // 3. Callback throws: stream must still be closed.
        StubChunkStream cbThrowStream =
                new StubChunkStream(
                        List.of(
                                new StreamingChunk.TextDelta("first"),
                                new StreamingChunk.TextDelta("second")),
                        null);
        IllegalStateException boom =
                assertThrows(
                        IllegalStateException.class,
                        () ->
                                cbThrowStream.collect(
                                        _ -> {
                                            throw new IllegalStateException("callback boom");
                                        }));
        assertEquals("callback boom", boom.getMessage());
        assertTrue(cbThrowStream.closed.get(), "collect() must close stream when onChunk throws");

        // 4. Missing finish_reason on EOF maps AggregatorException to LlmProviderError.Parse.
        StubChunkStream missingFinish =
                new StubChunkStream(List.of(new StreamingChunk.TextDelta("partial")), null);
        LlmProviderException missingErr =
                assertThrows(LlmProviderException.class, missingFinish::collect);
        assertInstanceOf(LlmProviderError.Parse.class, missingErr.error());
        assertTrue(missingFinish.closed.get(), "collect() must close stream on finalize error");

        // 5. Underlying stream next() failure closes stream and propagates.
        StubChunkStream transportErr =
                new StubChunkStream(
                        List.of(new StreamingChunk.TextDelta("before-err")),
                        new LlmProviderError.Http("connection reset").toException());
        LlmProviderException httpEx =
                assertThrows(LlmProviderException.class, transportErr::collect);
        assertInstanceOf(LlmProviderError.Http.class, httpEx.error());
        assertTrue(transportErr.closed.get(), "collect() must close stream on next() error");
    }

    @Test
    void replayProviderListModelsFailsClosedAndHonoursCancellation() {
        LlmCassette cassette =
                new LlmCassette(
                        "demo", Set.of(), List.of());
        try (ReplayProvider replayer = ReplayProvider.fromCassette(ProviderKind.OPENAI, cassette)) {
            LlmProviderException err =
                    assertThrows(LlmProviderException.class, replayer::listModels);
            assertInstanceOf(LlmProviderError.Configuration.class, err.error());
            assertTrue(err.getMessage().contains("ReplayProvider does not support listModels"));

            CancellationToken cancelled = CancellationToken.create();
            cancelled.cancel();
            LlmProviderException cancelErr =
                    assertThrows(
                            LlmProviderException.class, () -> replayer.listModels(cancelled));
            assertInstanceOf(LlmProviderError.Cancelled.class, cancelErr.error());
        }
    }

    @Test
    void directFactoryAndOneArgOverloadsWorkEndToEndAgainstTckServer() throws Exception {
        Path root = TckServerGuard.repoRoot();
        try (TckServerGuard server = TckServerGuard.start(root);
                HttpClient http =
                        HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()) {
            // 1. Unary 1-arg dispatch via LlmProviders.openai(key, baseUrl, opts)
            String unaryBase =
                    beginTckSession(
                            http,
                            server.baseUrl(),
                            "wire/openai-responses/unary-chat-no-reasoning-double-count");
            try (Provider provider =
                    LlmProviders.openai("sk-tck-openai", unaryBase, ClientOptions.DEFAULTS)) {
                LlmRequest req =
                        LlmRequest.builder(
                                        "gpt-6.2-sol",
                                        List.of(
                                                Message.system("Be concise."),
                                                Message.user("Hi")),
                                        64)
                                .reasoning(ReasoningEffort.LOW)
                                .build();
                LlmResponse resp = provider.chat().orElseThrow().dispatch(req);
                assertEquals("Hello!", resp.text());
                assertEquals("Short greeting.", resp.thinking());
            }

            // 2. Streaming 1-arg dispatchStream + ChunkStream.collect()
            String streamBase =
                    beginTckSession(
                            http,
                            server.baseUrl(),
                            "wire/openai-responses/streaming-tool-call-parity");
            try (Provider provider =
                    LlmProviders.openai("sk-tck-stream", streamBase, ClientOptions.DEFAULTS)) {
                JsonValue schema =
                        JsonCodec.parse(
                                """
                                {
                                  "type": "object",
                                  "additionalProperties": false,
                                  "required": ["city"],
                                  "properties": { "city": { "type": "string" } }
                                }
                                """);
                LlmRequest req =
                        LlmRequest.builder(
                                        "gpt-6.2-sol",
                                        List.of(Message.user("Weather in Oslo?")),
                                        64)
                                .tools(
                                        List.of(
                                                new ToolDefinition(
                                                        "get_weather", "Lookup weather", schema)))
                                .toolChoice(ToolChoice.AUTO)
                                .build();
                LlmResponse resp = provider.chat().orElseThrow().dispatchStream(req).collect();
                assertEquals(1, resp.toolUses().size());
                assertEquals("get_weather", resp.toolUses().getFirst().name());
                assertEquals(FinishReason.TOOL_USE, resp.finishReason());
            }

            // 3. 1-arg listModels()
            String modelsBase =
                    beginTckSession(
                            http, server.baseUrl(), "wire/list-models/openai-single-page");
            try (Provider provider =
                    LlmProviders.openai("sk-tck-openai", modelsBase, ClientOptions.DEFAULTS)) {
                List<ModelInfo> models = provider.listModels();
                assertEquals(2, models.size());
                assertEquals("gpt-6-luna", models.get(0).id());
                assertEquals("gpt-6.2-sol", models.get(1).id());
            }
        }
    }

    @Test
    void responseAndMessageHelperEdgeCases() {
        ContentBlock.ToolUse call =
                new ContentBlock.ToolUse(
                        "call_42", "lookup", JsonValue.objectBuilder().put("q", "x").build(), "sig");
        assertEquals(
                new ContentBlock.ToolResult("call_42", "ok", false),
                ContentBlock.toolResult(call, "ok"));
        assertEquals(
                new ContentBlock.ToolResult("call_42", "boom", true),
                ContentBlock.toolError(call, "boom"));
        assertEquals(Message.toolResult("call_42", "ok"), Message.toolResult(call, "ok"));
        assertEquals(Message.toolError("call_42", "boom"), Message.toolError(call, "boom"));

        // Message.toolResults rejects null, empty, or null element fail-closed.
        assertInstanceOf(
                LlmProviderError.Configuration.class,
                assertThrows(LlmProviderException.class, () -> Message.toolResults(null)).error());
        assertInstanceOf(
                LlmProviderError.Configuration.class,
                assertThrows(LlmProviderException.class, () -> Message.toolResults(List.of()))
                        .error());
        List<ContentBlock.ToolResult> nullElement = Arrays.asList((ContentBlock.ToolResult) null);
        assertInstanceOf(
                LlmProviderError.Configuration.class,
                assertThrows(LlmProviderException.class, () -> Message.toolResults(nullElement))
                        .error());

        // parseJson rejects whitespace-only and trailing tokens, accepts JSON primitives.
        LlmResponse whitespaceResp =
                new LlmResponse(
                        List.of(ContentBlock.text("   \n\t  ")),
                        FinishReason.END_TURN,
                        TokenUsage.ZERO,
                        "m",
                        null);
        assertInstanceOf(
                LlmProviderError.Parse.class,
                assertThrows(LlmProviderException.class, whitespaceResp::parseJson).error());

        LlmResponse trailingResp =
                new LlmResponse(
                        List.of(ContentBlock.text("{\"a\":1} trailing")),
                        FinishReason.END_TURN,
                        TokenUsage.ZERO,
                        "m",
                        null);
        assertInstanceOf(
                LlmProviderError.Parse.class,
                assertThrows(LlmProviderException.class, trailingResp::parseJson).error());

        LlmResponse primitiveResp =
                new LlmResponse(
                        List.of(ContentBlock.text("42")),
                        FinishReason.END_TURN,
                        TokenUsage.ZERO,
                        "m",
                        null);
        assertEquals(JsonValue.of(42L), primitiveResp.parseJson());
    }

    private static String beginTckSession(HttpClient http, String serverUrl, String scenarioId)
            throws Exception {
        HttpRequest req =
                HttpRequest.newBuilder(URI.create(serverUrl + "/__tck/session"))
                        .header("content-type", "application/json")
                        .POST(
                                HttpRequest.BodyPublishers.ofString(
                                        JsonCodec.stringify(
                                                JsonValue.objectBuilder()
                                                        .put("scenario_id", scenarioId)
                                                        .build())))
                        .build();
        HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
        return JsonCodec.parse(resp.body())
                .asObject()
                .orElseThrow()
                .getString("base_url")
                .orElseThrow();
    }

    private static final class StubChunkStream implements ChunkStream {
        private final Deque<StreamingChunk> chunks;
        private final RuntimeException errorAtEnd;
        final AtomicBoolean closed = new AtomicBoolean(false);

        StubChunkStream(List<StreamingChunk> chunks, RuntimeException errorAtEnd) {
            this.chunks = new ArrayDeque<>(chunks);
            this.errorAtEnd = errorAtEnd;
        }

        @Override
        public Optional<StreamingChunk> next() {
            if (!chunks.isEmpty()) {
                return Optional.of(chunks.removeFirst());
            }
            if (errorAtEnd != null) {
                throw errorAtEnd;
            }
            return Optional.empty();
        }

        @Override
        public void close() {
            closed.set(true);
        }
    }
}

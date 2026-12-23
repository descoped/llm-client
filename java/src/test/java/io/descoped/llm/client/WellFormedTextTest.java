package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.AttemptOutcome;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.streaming.ChunkStream;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.IntFunction;
import java.util.function.LongFunction;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;

/**
 * spec §7, "Well-formed text": a lone surrogate is refused with {@code configuration} before the
 * network, never sent with {@code ?} in its place. Every provider points at a closed loopback port,
 * so a request that got through would fail as transport. A list-models cursor from the vendor that
 * is not well-formed fails with {@code parse}.
 */
class WellFormedTextTest {

    private static final String CLOSED = "http://127.0.0.1:1";
    private static final String LONE = "a\ud800b";

    private static LlmProviderError errorOf(Executable call) {
        return assertThrows(LlmProviderException.class, call).error();
    }

    private static LlmRequest request(String model, Message... messages) {
        return LlmRequest.builder(model, List.of(messages), 16).build();
    }

    @Test
    void loneSurrogateInTheBodyIsConfiguration() {
        try (Provider provider = LlmProviders.openaiCompatible(CLOSED)) {
            LlmRequest req = request("m", Message.user(LONE));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> provider.chat().orElseThrow().dispatch(req)));
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    errorOf(
                            () -> {
                                try (ChunkStream stream = provider.chat().orElseThrow().dispatchStream(req)) {
                                    stream.next();
                                }
                            }));
        }
    }

    @Test
    void loneSurrogateInReplayedToolArgumentsIsConfiguration() {
        try (Provider provider = LlmProviders.openai("sk-test", CLOSED, null)) {
            ContentBlock.ToolUse call =
                    new ContentBlock.ToolUse(
                            "c1",
                            "t",
                            JsonValue.objectBuilder().put("k", "\udc00").build(),
                            null);
            LlmRequest req =
                    request(
                            "m",
                            Message.user("hi"),
                            new Message(Role.ASSISTANT, List.of(call)),
                            Message.toolResult(call, "ok"));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> provider.chat().orElseThrow().dispatch(req)));
        }
    }

    @Test
    void loneSurrogateInThePromptOfARecordingIsConfiguration() {
        try (Provider provider = LlmProviders.openaiCompatible(CLOSED)) {
            TranscriptionRequest req =
                    new TranscriptionRequest("m", MediaSource.base64("audio/wav", "UklGRg=="))
                            .withPrompt(LONE);
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    errorOf(() -> provider.transcriber().orElseThrow().transcribe(req)));
        }
    }

    @Test
    void loneSurrogateInThePromptOfAnImageIsConfiguration() {
        try (Provider provider = LlmProviders.openaiCompatible(CLOSED)) {
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    errorOf(
                            () ->
                                    provider.imageGenerator()
                                            .orElseThrow()
                                            .generateImage(new ImageRequest("m", LONE))));
        }
    }

    @Test
    void loneSurrogateInTheTextOfSpeechIsConfiguration() {
        try (Provider provider = LlmProviders.openaiCompatible(CLOSED)) {
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    errorOf(
                            () ->
                                    provider.speechGenerator()
                                            .orElseThrow()
                                            .generateSpeech(
                                                    new SpeechRequest(
                                                            "m", LONE, SpeechFormat.WAV))));
        }
    }

    @Test
    void loneSurrogateInAPathSegmentOrQueryValueIsConfiguration() {
        try (Provider provider = LlmProviders.gemini("key", CLOSED, null)) {
            LlmRequest req = request("g-" + LONE, Message.user("hi"));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> provider.chat().orElseThrow().dispatch(req)));
        }
        try (Provider azure = LlmProviders.azureOpenai(CLOSED, "dep", "2024-" + LONE, "key")) {
            LlmRequest req = request("m", Message.user("hi"));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> azure.chat().orElseThrow().dispatch(req)));
            assertInstanceOf(LlmProviderError.Configuration.class, errorOf(azure::listModels));
        }
    }

    /** The digest of such a request cannot be written: the recorder leaves the refusal to its provider. */
    @Test
    void aRecorderRefusesWithTheErrorOfItsProvider() {
        try (Provider recorder = new RecordingProvider(LlmProviders.openaiCompatible(CLOSED))) {
            LlmRequest req = request("m", Message.user(LONE));
            assertInstanceOf(
                    LlmProviderError.Internal.class, errorOf(() -> JcsCanonicalizer.requestDigest(req)));
            Chat chat = recorder.chat().orElseThrow();
            assertInstanceOf(LlmProviderError.Configuration.class, errorOf(() -> chat.dispatch(req)));
            CancellationToken cancelled = CancellationToken.create();
            cancelled.cancel();
            assertInstanceOf(
                    LlmProviderError.Cancelled.class, errorOf(() -> chat.dispatch(req, cancelled)));
        }
    }

    @Test
    void loneSurrogateInOpenRoutersPreferencesIsConfigurationOnEveryOperation() {
        ClientOptions options =
                ClientOptions.builder()
                        .openrouterProviderPreferences(
                                JsonValue.fromJava(Map.of("order", List.of(LONE))))
                        .build();
        LlmRequest chat = request("m", Message.user("hi"));
        Map<String, Call> calls =
                Map.of(
                        "dispatch", p -> p.chat().orElseThrow().dispatch(chat),
                        "dispatch_stream", p -> p.chat().orElseThrow().dispatchStream(chat),
                        "embed",
                                p -> p.embedder().orElseThrow()
                                        .embed(new EmbeddingRequest("m", List.of("ok"))),
                        "transcribe",
                                p -> p.transcriber().orElseThrow()
                                        .transcribe(
                                                new TranscriptionRequest(
                                                        "m", MediaSource.base64("audio/wav", "UklGRg=="))),
                        "generate_image",
                                p -> p.imageGenerator().orElseThrow()
                                        .generateImage(new ImageRequest("m", "a cat")),
                        "generate_speech",
                                p -> p.speechGenerator().orElseThrow()
                                        .generateSpeech(new SpeechRequest("m", "hi", SpeechFormat.MP3)),
                        "decide",
                                p -> p.decider().orElseThrow()
                                        .decide(
                                                new DecisionRequest(
                                                        "m",
                                                        DecisionState.text("s"),
                                                        List.of(Question.yesNo("q", "x")))));
        try (Provider provider = LlmProviders.openrouter("sk-test", CLOSED, options)) {
            calls.forEach(
                    (operation, call) ->
                            assertInstanceOf(
                                    LlmProviderError.Configuration.class,
                                    errorOf(() -> call.call(provider)),
                                    operation));
        }
    }

    /**
     * spec §6.2.1, step 2: the request is built, its body encoded, once the attempt is admitted,
     * whichever operation it comes through. A limiter that refuses answers first; one that admits
     * gets its permit back with the {@code configuration} error, and nothing is sent.
     */
    @Test
    void textThatIsNotWellFormedFailsAfterAdmissionOnEveryOperation() {
        List<Map.Entry<String, Call>> calls =
                List.of(
                        Map.entry("dispatch", p -> p.chat().orElseThrow().dispatch(request("m", Message.user(LONE)))),
                        Map.entry(
                                "embed",
                                p ->
                                        p.embedder()
                                                .orElseThrow()
                                                .embed(new EmbeddingRequest("m", List.of(LONE)))),
                        Map.entry(
                                "generate_image",
                                p ->
                                        p.imageGenerator()
                                                .orElseThrow()
                                                .generateImage(new ImageRequest("m", LONE))));
        Limiter refusing =
                (_, _) -> {
                    throw new LlmProviderError.RateLimited(RateLimitReason.LIMITER, null)
                            .toException();
                };
        List<AttemptOutcome> released = new CopyOnWriteArrayList<>();
        Limiter admitting = (_, _) -> released::add;
        List<String> refused = new ArrayList<>();
        List<String> admitted = new ArrayList<>();
        for (var call : calls) {
            try (Provider provider =
                    LlmProviders.openaiCompatible(
                            CLOSED, ClientOptions.builder().limiter(refusing).build())) {
                refused.add(call.getKey() + ": " + errorOf(() -> call.getValue().call(provider)));
            }
            released.clear();
            try (Provider provider =
                    LlmProviders.openaiCompatible(
                            CLOSED, ClientOptions.builder().limiter(admitting).build())) {
                LlmProviderError error = errorOf(() -> call.getValue().call(provider));
                assertInstanceOf(LlmProviderError.Configuration.class, error, call.getKey());
                // The permit comes back with the error, and no response: nothing was sent.
                assertEquals(1, released.size(), call.getKey());
                assertEquals(error, released.getFirst().error(), call.getKey());
                assertNull(released.getFirst().httpStatus(), call.getKey());
                admitted.add(call.getKey() + ": " + error);
            }
        }
        LlmProviderError limiter = new LlmProviderError.RateLimited(RateLimitReason.LIMITER, null);
        assertEquals(
                calls.stream().map(call -> call.getKey() + ": " + limiter).toList(), refused);
        assertEquals(3, admitted.size());
    }

    @Test
    void decideOnTextThatIsNotWellFormedFailsAfterAdmission() {
        Limiter refusing =
                (_, _) -> {
                    throw new LlmProviderError.RateLimited(RateLimitReason.LIMITER, null)
                            .toException();
                };
        ClientOptions options = ClientOptions.builder().limiter(refusing).build();
        DecisionRequest request =
                new DecisionRequest(
                        "m", DecisionState.text(LONE), List.of(Question.yesNo("q", "Is it?")));
        List<LlmProviderError> errors = new ArrayList<>();
        try (Provider systemOne = LlmProviders.systemOne("k", CLOSED, options);
                Provider openai = LlmProviders.openai("k", CLOSED, options);
                Provider openrouter = LlmProviders.openrouter("k", CLOSED, options)) {
            for (Provider p : List.of(systemOne, openai, openrouter)) {
                errors.add(errorOf(() -> p.decider().orElseThrow().decide(request)));
            }
        }
        LlmProviderError limiter = new LlmProviderError.RateLimited(RateLimitReason.LIMITER, null);
        assertEquals(List.of(limiter, limiter, limiter), errors);
    }

    @FunctionalInterface
    private interface Call {
        void call(Provider provider) throws Exception;
    }

    @Test
    void wellFormedTextThatLooksLikeAnEscapeIsSent() {
        try (Provider provider = LlmProviders.openaiCompatible(CLOSED)) {
            for (String text : List.of("back\\ud800slash", "\\\\ud800", "pair 😀")) {
                LlmRequest req = request("m", Message.user(text));
                LlmProviderError error = errorOf(() -> provider.chat().orElseThrow().dispatch(req));
                assertTrue(
                        !(error instanceof LlmProviderError.Configuration),
                        () -> text + " was refused: " + error);
            }
        }
    }

    /** A tool part of Gemini without a type is not sent back, so its text is never written. */
    @Test
    void geminiToolPartThatIsNoObjectIsLeftOutOfAReplay() {
        JsonValue.JsonObject part = JsonValue.objectBuilder().put("toolResponse", LONE).build();
        LlmRequest req =
                request(
                        "m",
                        Message.user("a"),
                        new Message(
                                Role.ASSISTANT,
                                List.of(new ContentBlock.ProviderTool(ProviderKind.GEMINI, part))),
                        Message.user("b"));
        try (Provider provider = LlmProviders.gemini("key", CLOSED, null)) {
            assertInstanceOf(
                    LlmProviderError.Http.class, errorOf(() -> provider.chat().orElseThrow().dispatch(req)));
        }
    }

    @Test
    void anthropicCursorThatIsNotWellFormedIsParse() throws Exception {
        String page =
                "{\"data\":[{\"id\":\"claude-m\",\"type\":\"model\"}],\"has_more\":true,"
                        + "\"last_id\":\"x\\ud800\"}";
        String last = "{\"data\":[{\"id\":\"claude-n\",\"type\":\"model\"}],\"has_more\":false}";
        try (PagesServer server = new PagesServer(page, last);
                Provider provider = LlmProviders.anthropic("sk-ant-test", server.base(), null)) {
            assertInstanceOf(LlmProviderError.Parse.class, errorOf(provider::listModels));
        }
    }

    @Test
    void anthropicCursorOfBytesThatAreNotUtf8IsParse() throws Exception {
        String last = "{\"data\":[{\"id\":\"claude-n\",\"type\":\"model\"}],\"has_more\":false}";
        byte[] head =
                ("{\"data\":[{\"id\":\"claude-m\",\"type\":\"model\"}],\"has_more\":true,"
                                + "\"last_id\":\"x")
                        .getBytes(StandardCharsets.UTF_8);
        byte[] page = new byte[head.length + 3];
        System.arraycopy(head, 0, page, 0, head.length);
        page[head.length] = (byte) 0xff;
        page[head.length + 1] = '"';
        page[head.length + 2] = '}';
        try (PagesServer server = new PagesServer(page, last.getBytes(StandardCharsets.UTF_8));
                Provider provider = LlmProviders.anthropic("sk-ant-test", server.base(), null)) {
            assertInstanceOf(LlmProviderError.Parse.class, errorOf(provider::listModels));
        }
    }

    @Test
    void geminiCursorThatIsNotWellFormedIsParse() throws Exception {
        String page =
                "{\"models\":[{\"name\":\"models/gemini-m\"}],\"nextPageToken\":\"x\\udfff\"}";
        String last = "{\"models\":[{\"name\":\"models/gemini-n\"}]}";
        try (PagesServer server = new PagesServer(page, last);
                Provider provider = LlmProviders.gemini("key", server.base(), null)) {
            assertInstanceOf(LlmProviderError.Parse.class, errorOf(provider::listModels));
        }
    }

    /**
     * A loopback HTTP/1.1 server that answers the first request with {@code first} and every later
     * one with {@code last}, so a client that followed the cursor would list models and pass.
     */
    private static final class PagesServer implements AutoCloseable {
        private final ServerSocket socket;

        PagesServer(String first, String last) throws IOException {
            this(first.getBytes(StandardCharsets.UTF_8), last.getBytes(StandardCharsets.UTF_8));
        }

        PagesServer(byte[] firstData, byte[] lastData) throws IOException {
            socket = new ServerSocket(0, 8, InetAddress.getLoopbackAddress());
            Thread.ofVirtual()
                    .start(
                            () -> {
                                boolean answered = false;
                                while (!socket.isClosed()) {
                                    try (Socket client = socket.accept()) {
                                        reply(client, answered ? lastData : firstData);
                                        answered = true;
                                    } catch (IOException _) {
                                        return;
                                    }
                                }
                            });
        }

        private static void reply(Socket client, byte[] data) throws IOException {
            BufferedReader in =
                    new BufferedReader(
                            new InputStreamReader(
                                    client.getInputStream(), StandardCharsets.ISO_8859_1));
            for (String line = in.readLine(); line != null && !line.isEmpty(); ) {
                line = in.readLine();
            }
            OutputStream out = client.getOutputStream();
            String head =
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: "
                            + data.length
                            + "\r\nconnection: close\r\n\r\n";
            out.write(head.getBytes(StandardCharsets.ISO_8859_1));
            out.write(data);
            out.flush();
        }

        String base() {
            return "http://127.0.0.1:" + socket.getLocalPort();
        }

        @Override
        public void close() throws IOException {
            socket.close();
        }
    }

    /** An int holds no count above the bound of spec §2.4, but a negative one. */
    @Test
    void aNegativeCountOfAProviderToolIsConfiguration() {
        try (Provider provider = LlmProviders.anthropic("sk-test", CLOSED, null)) {
            for (ProviderTool tool :
                    List.of(
                            new ProviderTool.WebSearch(-1, null, null, null, null),
                            new ProviderTool.WebFetch(-1, null, null, null),
                            new ProviderTool.WebFetch(null, null, null, -1))) {
                LlmRequest request =
                        LlmRequest.builder("m", List.of(Message.user("hi")), 16)
                                .providerTools(List.of(tool))
                                .build();
                assertInstanceOf(
                        LlmProviderError.Configuration.class,
                        errorOf(() -> provider.chat().orElseThrow().dispatch(request)));
            }
        }
    }

    /** An int holds no count above its limit, so only the integers of a long have one to refuse. */
    @Test
    void anIntegerOfACitationAnEmbeddingOrAnImageOutsideItsRangeIsRefused() {
        long limit = (1L << 53) - 1;
        try (Provider provider = LlmProviders.openaiCompatible(CLOSED)) {
            Chat chat = provider.chat().orElseThrow();
            Embedder embedder = provider.embedder().orElseThrow();
            ImageGenerator generator = provider.imageGenerator().orElseThrow();
            LongFunction<Executable> page = n -> () -> chat.dispatch(cited(n, null, null));
            LongFunction<Executable> start = n -> () -> chat.dispatch(cited(null, n, null));
            LongFunction<Executable> end = n -> () -> chat.dispatch(cited(null, null, n));
            LongFunction<Executable> seed = n -> () -> generator.generateImage(image().seed(n).build());
            for (LongFunction<Executable> call : List.of(page, start, end, seed)) {
                assertFalse(errorOf(call.apply(limit)) instanceof LlmProviderError.Configuration);
                for (long n : new long[] {limit + 1, -1}) {
                    assertInstanceOf(LlmProviderError.Configuration.class, errorOf(call.apply(n)));
                }
            }
            IntFunction<Executable> dimensions =
                    n -> () -> embedder.embed(new EmbeddingRequest("m", List.of("hi")).withDimensions(n));
            IntFunction<Executable> count = n -> () -> generator.generateImage(image().count(n).build());
            IntFunction<Executable> width =
                    n -> () -> generator.generateImage(image().size(n, 1).build());
            IntFunction<Executable> height =
                    n -> () -> generator.generateImage(image().size(1, n).build());
            for (IntFunction<Executable> call : List.of(dimensions, count, width, height)) {
                LlmProviderError atLimit = errorOf(call.apply(Integer.MAX_VALUE));
                assertFalse(atLimit instanceof LlmProviderError.Configuration);
                assertInstanceOf(LlmProviderError.Configuration.class, errorOf(call.apply(-1)));
            }
        }
    }

    private static ImageRequest.Builder image() {
        return ImageRequest.builder("m", "a circle");
    }

    private static LlmRequest cited(Long page, Long start, Long end) {
        Citation citation = new Citation(null, null, null, null, null, page, start, end, null);
        ContentBlock text = new ContentBlock.Text("hi", List.of(citation), null, null);
        return request("m", Message.user("hi"), new Message(Role.ASSISTANT, List.of(text)));
    }
}

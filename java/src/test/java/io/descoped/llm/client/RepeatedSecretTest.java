package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.egress.RetryDecision;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.error.AggregatorException;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.internal.egress.SentSecret;
import io.descoped.llm.client.internal.egress.SentSecrets;
import io.descoped.llm.client.internal.json.JacksonBridge;
import io.descoped.llm.client.limiter.AttemptOutcome;
import io.descoped.llm.client.limiter.CallInfo;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.limiter.Permit;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamAggregator;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URI;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * A secret the vendor repeats is kept out of the call's error (spec §2.6). The TCK pins one key in
 * each error the vendor can send in {@code wire/openai-chat/err-*repeats-the-key}; here is what it
 * cannot reach.
 */
class RepeatedSecretTest {
    private static final String KEY = "vendor-key-0817";
    private static final String TOKEN = "mcp-token-0451";
    private static final String CLOSED = "closed";
    private static final String OPEN_CHUNK =
            "data: {\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";

    /** Admits every attempt and keeps the outcome each permit is released with. */
    private static final class Outcomes implements Limiter {
        final List<AttemptOutcome> released = new CopyOnWriteArrayList<>();
        final CountDownLatch firstRelease = new CountDownLatch(1);

        @Override
        public Permit acquire(CallInfo call, CancellationToken cancel) {
            return outcome -> {
                released.add(outcome);
                firstRelease.countDown();
            };
        }
    }

    /** Writes the answer to one request. */
    @FunctionalInterface
    private interface Answer {
        void to(OutputStream out) throws IOException, InterruptedException;
    }

    /** A loopback vendor that gives every request the one answer it was made with. */
    private static final class Vendor implements AutoCloseable {
        private final ServerSocket listener =
                new ServerSocket(0, 4, InetAddress.getLoopbackAddress());

        /** Lets a stream go on from its first chunk to its error. */
        final CountDownLatch release = new CountDownLatch(1);

        final CountDownLatch errorSent = new CountDownLatch(1);

        private Vendor() throws IOException {}

        private Vendor serve(Answer answer) {
            Thread.ofVirtual()
                    .start(
                            () -> {
                                while (!listener.isClosed()) {
                                    try (Socket socket = listener.accept()) {
                                        readRequest(socket.getInputStream());
                                        answer.to(socket.getOutputStream());
                                    } catch (IOException _) {
                                        // The client or the test closed it.
                                    } catch (InterruptedException _) {
                                        return;
                                    }
                                }
                            });
            return this;
        }

        static Vendor answering(int status, String text) throws IOException {
            return saying(
                    status, "application/json", "{\"error\":{\"message\":\"" + text + "\"}}");
        }

        static Vendor saying(int status, String contentType, String body) throws IOException {
            return new Vendor().serve(out -> write(out, head(status, contentType) + body));
        }

        /** Streams {@code first}, then, once released, an error event that says {@code text}. */
        static Vendor streaming(String first, String text) throws IOException {
            String event =
                    "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\""
                            + text
                            + "\",\"code\":401}}\n\n";
            Vendor vendor = new Vendor();
            return vendor.serve(
                    out -> {
                        write(out, head(200, "text/event-stream") + first);
                        if (vendor.release.await(10, TimeUnit.SECONDS)) {
                            write(out, event);
                            vendor.errorSent.countDown();
                        }
                    });
        }

        private static String head(int status, String contentType) {
            return "HTTP/1.1 " + status + " X\r\ncontent-type: " + contentType
                    + "\r\nconnection: close\r\n\r\n";
        }

        private static void write(OutputStream out, String text) throws IOException {
            out.write(text.getBytes(StandardCharsets.UTF_8));
            out.flush();
        }

        private static void readRequest(InputStream in) throws IOException {
            StringBuilder head = new StringBuilder();
            while (head.indexOf("\r\n\r\n") < 0) {
                int next = in.read();
                if (next < 0) {
                    throw new EOFException();
                }
                head.append((char) next);
            }
            for (String line : head.toString().split("\r\n")) {
                if (line.toLowerCase(Locale.ROOT).startsWith("content-length:")) {
                    in.readNBytes(Integer.parseInt(line.substring(15).trim()));
                }
            }
        }

        String url() {
            return "http://127.0.0.1:" + listener.getLocalPort();
        }

        /** Sends the error event. */
        void sendError() throws InterruptedException {
            release.countDown();
            assertTrue(errorSent.await(10, TimeUnit.SECONDS));
        }

        @Override
        public void close() throws IOException {
            release.countDown();
            listener.close();
        }
    }

    private static Provider compatible(Vendor vendor, ClientOptions options) {
        return loopback(vendor.url(), options);
    }

    private static Provider loopback(String url, ClientOptions options) {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("loopback", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl(url)
                                .build());
        try (ProviderCredential key = ProviderCredential.apiKey(KEY)) {
            return LlmProviders.create(profile, key, options);
        }
    }

    private static LlmRequest ping() {
        return LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
    }

    private static LlmRequest withMcp(ProviderCredential token) {
        McpServer server =
                new McpServer("docs", "https://mcp.example.com/mcp").withAuthorization(token);
        return LlmRequest.builder("m", List.of(Message.user("ping")), 16)
                .providerTools(List.of(new ProviderTool.Mcp(List.of(server))))
                .build();
    }

    private static LlmProviderException drain(ChunkStream stream) {
        return assertThrows(LlmProviderException.class, () -> readToEnd(stream));
    }

    private static void readToEnd(ChunkStream stream) {
        while (stream.next().isPresent()) {
            // Reads on to the error.
        }
    }

    /** The exception says {@code text}, and no exception behind it says anything else. */
    private static void assertCleaned(LlmProviderException ex, String text) {
        assertTrue(ex.getMessage().endsWith(text), ex.getMessage());
        assertNull(ex.getCause());
        assertEquals(0, ex.getSuppressed().length);
    }

    private static SentSecrets secretsOf(ProviderCredential... credentials) {
        List<SentSecret> copies = new ArrayList<>();
        for (ProviderCredential credential : credentials) {
            copies.add(CredentialCopy.of(credential, CLOSED));
        }
        return new SentSecrets(copies);
    }

    @Test
    void replacesTheLongerSecretFirstAndNeverSearchesAReplacement() {
        try (ProviderCredential key = ProviderCredential.apiKey("api");
                ProviderCredential token = ProviderCredential.oauthBearer("api-token");
                SentSecrets secrets = secretsOf(key, token)) {
            assertEquals(
                    new LlmProviderError.Parse("<redacted:oauth_bearer>, <redacted:api_key>; café"),
                    secrets.clean(new LlmProviderError.Parse("api-token, api; café")));
            assertEquals("<redacted>", secrets.toString());
        }
    }

    @Test
    void cleansEveryErrorWithText() {
        try (ProviderCredential token = ProviderCredential.gcpAdc("p", "global", KEY);
                SentSecrets secrets = secretsOf(token)) {
            String sent = "sent " + KEY;
            String clean = "sent <redacted:gcp_adc>";
            assertEquals(
                    new LlmProviderError.Configuration(clean),
                    secrets.clean(new LlmProviderError.Configuration(sent)));
            assertEquals(
                    new LlmProviderError.Transient(500, clean),
                    secrets.clean(new LlmProviderError.Transient(500, sent)));
            assertEquals(
                    new LlmProviderError.Status(401, clean),
                    secrets.clean(new LlmProviderError.Status(401, sent)));
            assertEquals(
                    new LlmProviderError.Parse(clean),
                    secrets.clean(new LlmProviderError.Parse(sent)));
            assertEquals(
                    new LlmProviderError.Http(clean),
                    secrets.clean(new LlmProviderError.Http(sent)));
            assertEquals(
                    new LlmProviderError.Internal(clean),
                    secrets.clean(new LlmProviderError.Internal(sent)));
        }
    }

    @Test
    void anMcpTokenTheVendorRepeatsIsRedacted() throws Exception {
        String text = "server docs refused <redacted:oauth_bearer> for <redacted:api_key>";
        try (Vendor vendor =
                        Vendor.answering(400, "server docs refused " + TOKEN + " for " + KEY);
                ProviderCredential token = ProviderCredential.oauthBearer(TOKEN);
                Provider provider = LlmProviders.anthropic(KEY, vendor.url(), null)) {
            Chat chat = provider.chat().orElseThrow();
            LlmRequest request = withMcp(token);
            assertCleaned(
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request)), text);
            assertCleaned(
                    assertThrows(LlmProviderException.class, () -> chat.dispatchStream(request)),
                    text);
        }
    }

    @Test
    void theLimiterAndThePolicyGetTheCleanedError() throws Exception {
        Outcomes limiter = new Outcomes();
        List<LlmProviderError> asked = new CopyOnWriteArrayList<>();
        RetryPolicy policy =
                context -> {
                    asked.add(context.error());
                    return RetryDecision.stop();
                };
        try (Vendor vendor = Vendor.answering(500, "sent " + KEY);
                Provider provider =
                        compatible(
                                vendor,
                                ClientOptions.builder().limiter(limiter).retryPolicy(policy).build())) {
            Chat chat = provider.chat().orElseThrow();
            LlmRequest request = ping();
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request));
            assertCleaned(ex, "sent <redacted:api_key>");
            assertEquals(List.of(ex.error()), asked);
            assertEquals(1, limiter.released.size());
            assertEquals(ex.error(), limiter.released.getFirst().error());
        }
    }

    @Test
    void aStreamOutlivesItsProviderAndStillRedacts() throws Exception {
        Outcomes limiter = new Outcomes();
        try (Vendor vendor = Vendor.streaming(OPEN_CHUNK, "refused " + KEY)) {
            ChunkStream opened;
            try (Provider provider =
                    compatible(vendor, ClientOptions.builder().limiter(limiter).build())) {
                opened = provider.chat().orElseThrow().dispatchStream(ping());
                assertInstanceOf(StreamingChunk.ModelId.class, opened.next().orElseThrow());
                opened.next().orElseThrow();
            }
            vendor.sendError();
            try (ChunkStream stream = opened) {
                LlmProviderException ex = drain(stream);
                assertCleaned(ex, "refused <redacted:api_key>");
                assertEquals(1, limiter.released.size());
                assertEquals(ex.error(), limiter.released.getFirst().error());
            }
        }
    }

    @Test
    void aStreamOutlivesItsMcpCredentialAndStillRedacts() throws Exception {
        String start =
                """
                event: message_start
                data: {"type":"message_start","message":{"model":"m","usage":{"input_tokens":1}}}

                """;
        ProviderCredential token = ProviderCredential.oauthBearer(TOKEN);
        try (Vendor vendor = Vendor.streaming(start, "refused " + TOKEN);
                Provider provider = LlmProviders.anthropic(KEY, vendor.url(), null);
                ChunkStream stream = provider.chat().orElseThrow().dispatchStream(withMcp(token))) {
            token.close();
            vendor.release.countDown();
            assertCleaned(drain(stream), "refused <redacted:oauth_bearer>");
        } finally {
            token.close();
        }
    }

    @Test
    void aRefusedStreamRedacts() throws Exception {
        Outcomes limiter = new Outcomes();
        try (Vendor vendor = Vendor.answering(200, "sent " + KEY);
                Provider provider =
                        compatible(vendor, ClientOptions.builder().limiter(limiter).build())) {
            SpeechGenerator speech = provider.speechGenerator().orElseThrow();
            SpeechRequest request = SpeechRequest.builder("m", "hi", SpeechFormat.PCM).build();
            LlmProviderException ex =
                    assertThrows(
                            LlmProviderException.class,
                            () -> speech.generateSpeechStream(request));
            assertCleaned(ex, "sent <redacted:api_key>");
            assertEquals(ex.error(), limiter.released.getFirst().error());
        }
    }

    /** The exception and everything behind it hold no piece of {@link #KEY}. */
    private static void assertNoPieceOfTheKey(Throwable thrown) {
        for (Throwable at = thrown; at != null; at = at.getCause()) {
            for (String piece : List.of("vendor", "0817")) {
                assertFalse(String.valueOf(at.getMessage()).contains(piece), at.getMessage());
            }
        }
    }

    /** A JSON parser stops inside a key, so what it quotes of it would not match the whole key. */
    @Test
    void anAnswerThatIsNotJsonLeavesNoPieceOfTheKey() throws Exception {
        for (String body : List.of(KEY, "{\"error\":" + KEY + "}")) {
            try (Vendor vendor = Vendor.saying(200, "application/json", body);
                    Provider provider = compatible(vendor, ClientOptions.DEFAULTS)) {
                Chat chat = provider.chat().orElseThrow();
                LlmRequest request = ping();
                LlmProviderException ex =
                        assertThrows(LlmProviderException.class, () -> chat.dispatch(request));
                assertInstanceOf(LlmProviderError.Parse.class, ex.error());
                assertNoPieceOfTheKey(ex);
            }
        }
        try (Vendor vendor =
                        Vendor.saying(200, "text/event-stream", "data: " + KEY + "\n\n");
                Provider provider = compatible(vendor, ClientOptions.DEFAULTS);
                ChunkStream stream = provider.chat().orElseThrow().dispatchStream(ping())) {
            LlmProviderException ex = drain(stream);
            assertInstanceOf(LlmProviderError.Parse.class, ex.error());
            assertNoPieceOfTheKey(ex);
        }
    }

    @Test
    void noJsonReaderQuotesTheText() {
        List<Function<String, Object>> readers =
                List.of(
                        JacksonBridge::parse,
                        text -> JacksonBridge.parse(text.getBytes(StandardCharsets.UTF_8)),
                        text -> JacksonBridge.parseApart(text.getBytes(StandardCharsets.UTF_8), "a"),
                        text -> JacksonBridge.parseDecisionBody(text.getBytes(StandardCharsets.UTF_8)));
        List<String> texts =
                List.of(
                        KEY,
                        "{\"a\":" + KEY + "}",
                        "{\"a\":1}" + KEY,
                        "{" + KEY + ":1}",
                        "{\"a\":\"" + KEY,
                        "{\"a\":\"\\" + KEY + "\"}",
                        "{\"a\":\"\\u" + KEY + "\"}",
                        "{\"a\":0817}",
                        "{\"a\":1.vendor}",
                        "{\"a\":true" + KEY + "}");
        for (Function<String, Object> reader : readers) {
            for (String text : texts) {
                assertNoPieceOfTheKey(
                        assertThrows(
                                IllegalArgumentException.class, () -> reader.apply(text), text));
            }
        }
        byte[] twice = ("{\"" + KEY + "\":1,\"" + KEY + "\":2}").getBytes(StandardCharsets.UTF_8);
        assertNoPieceOfTheKey(
                assertThrows(
                        IllegalArgumentException.class,
                        () -> JacksonBridge.parseDecisionBody(twice)));
    }

    /** How a consumer ends a stream. */
    @FunctionalInterface
    private interface End {
        void of(ChunkStream stream, CancellationToken cancel, Vendor vendor) throws Exception;
    }

    private static void assertWipedAfter(End end) throws Exception {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("loopback", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:1")
                                .build());
        CancellationToken cancel = CancellationToken.create();
        try (ProviderCredential key = ProviderCredential.apiKey(KEY);
                CredentialCopy copy = CredentialCopy.of(key, CLOSED);
                Vendor vendor = Vendor.streaming(OPEN_CHUNK, "late");
                HttpEgress egress = new HttpEgress(ClientOptions.DEFAULTS, profile, () -> copy)) {
            HttpRequest request =
                    HttpEgress.newRequestBuilder(URI.create(vendor.url()))
                            .POST(HttpRequest.BodyPublishers.noBody())
                            .build();
            HttpEgress.StreamHead head =
                    egress.stream(
                            cancel,
                            HttpEgress.CallSpec.dispatchStream("m"),
                            () -> request,
                            _ -> new LlmProviderError.Internal("not reached"));
            ChunkStream stream =
                    egress.openSseStream(
                            head,
                            List.of(),
                            cancel,
                            new HttpEgress.Translator() {
                                @Override
                                public List<StreamingChunk> translate(SseEvent event) {
                                    if (event.data().contains("late")) {
                                        throw new LlmProviderError.Parse("late").toException();
                                    }
                                    return List.of(new StreamingChunk.ModelId("m"));
                                }

                                @Override
                                public TokenUsage usage() {
                                    return null;
                                }
                            });
            assertTrue(stream.next().isPresent());
            assertEquals(KEY.length(), copy.<Integer>withBytes(bytes -> bytes.length));
            end.of(stream, cancel, vendor);
            assertThrows(
                    IllegalStateException.class,
                    () -> copy.<Integer>withBytes(bytes -> bytes.length));
            assertFalse(key.isClosed());
        }
    }

    @Test
    void aStreamWipesItsSecretsHoweverItEnds() throws Exception {
        assertWipedAfter((stream, _, _) -> stream.close());
        assertWipedAfter(
                (stream, cancel, _) -> {
                    cancel.cancel();
                    drain(stream);
                });
        assertWipedAfter(
                (stream, cancel, _) -> {
                    CompletableFuture<Void> read =
                            onceItReads(Thread.currentThread(), cancel::cancel);
                    drain(stream);
                    read.join();
                });
        assertWipedAfter(
                (stream, _, _) -> {
                    Thread reader = Thread.currentThread();
                    CompletableFuture<Void> read = onceItReads(reader, reader::interrupt);
                    drain(stream);
                    assertTrue(Thread.interrupted());
                    read.join();
                });
        assertWipedAfter(
                (stream, _, vendor) -> {
                    vendor.release.countDown();
                    drain(stream);
                });
    }

    /**
     * Runs {@code cancel} on another thread once {@code reader} waits for the next bytes, and also when
     * it never does, so that the reader ends; the result then fails.
     */
    private static CompletableFuture<Void> onceItReads(Thread reader, Runnable cancel) {
        return CompletableFuture.runAsync(
                () -> {
                    try {
                        awaitRead(reader);
                    } finally {
                        cancel.run();
                    }
                },
                Thread::startVirtualThread);
    }

    /** Waits until {@code reader} waits for bytes: a read is a wait with a time limit. */
    static void awaitRead(Thread reader) {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        while (reader.getState() != Thread.State.TIMED_WAITING) {
            assertTrue(System.nanoTime() < deadline, "the reader never waited");
            Thread.onSpinWait();
            Thread.yield();
        }
    }

    @Test
    void aStreamCancelledWhileItsReadWaitsReleasesItsPermitBeforeTheErrorIsThrown() throws Exception {
        Outcomes outcomes = new Outcomes();
        ClientOptions options = ClientOptions.builder().limiter(outcomes).build();
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("a")), 16).build();
        CancellationToken cancel = CancellationToken.create();
        try (Vendor vendor = Vendor.streaming(OPEN_CHUNK, "late");
                Provider provider = compatible(vendor, options);
                ChunkStream stream =
                        provider.chat().orElseThrow().dispatchStream(request, cancel)) {
            CompletableFuture<Void> read = onceItReads(Thread.currentThread(), cancel::cancel);
            drain(stream);
            read.join();
            assertEquals(1, outcomes.released.size());
            assertEquals(new LlmProviderError.Cancelled(), outcomes.released.getFirst().error());
        }
    }

    @Test
    void aStreamDroppedBeforeItsFirstReadClosesItsConnection() throws Exception {
        CountDownLatch gone = new CountDownLatch(1);
        Outcomes outcomes = new Outcomes();
        List<CallEndEvent> ended = new CopyOnWriteArrayList<>();
        LlmObserver observer =
                new LlmObserver() {
                    @Override
                    public void onCallEnd(CallEndEvent event) {
                        ended.add(event);
                    }
                };
        ClientOptions options = ClientOptions.builder().limiter(outcomes).observer(observer).build();
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("a")), 16).build();
        try (ServerSocket listener = new ServerSocket(0, 4, InetAddress.getLoopbackAddress());
                Provider provider =
                        loopback("http://127.0.0.1:" + listener.getLocalPort(), options)) {
            Thread.ofVirtual().start(() -> streamUntilGone(listener, gone));
            provider.chat().orElseThrow().dispatchStream(request);
            boolean dropped = false;
            for (int i = 0; i < 100 && !dropped; i++) {
                System.gc();
                dropped =
                        gone.await(50, TimeUnit.MILLISECONDS)
                                && outcomes.firstRelease.await(50, TimeUnit.MILLISECONDS);
            }
            assertTrue(dropped);
            assertEquals(new LlmProviderError.Cancelled(), outcomes.released.getFirst().error());
            assertEquals(List.of(), ended);
        }
    }

    /** Streams chunks to the one request until its client has closed the connection. */
    private static void streamUntilGone(ServerSocket listener, CountDownLatch gone) {
        try (Socket socket = listener.accept()) {
            OutputStream out = socket.getOutputStream();
            out.write(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                            .getBytes(StandardCharsets.UTF_8));
            while (true) {
                out.write(OPEN_CHUNK.getBytes(StandardCharsets.UTF_8));
                out.flush();
                Thread.sleep(1);
            }
        } catch (IOException | InterruptedException _) {
            gone.countDown();
        }
    }

    @Test
    void anErrorReadAsTheStreamClosesIsCancelled() {
        try (ProviderCredential key = ProviderCredential.apiKey(KEY)) {
            SentSecrets secrets = secretsOf(key);
            secrets.close();
            assertEquals(
                    new LlmProviderError.Cancelled(),
                    secrets.clean(new LlmProviderError.Parse("sent " + KEY)));
        }
    }

    /** The aggregator knows no secret, so its error quotes nothing of the arguments (spec §4.2). */
    @Test
    void anErrorAboutToolArgumentsQuotesNoneOfThem() {
        for (String args :
                List.of(
                        "\"" + KEY + "\"",
                        "[\"" + KEY + "\"]",
                        KEY,
                        "{\"a\":" + KEY + "}",
                        "{\"a\":\"" + KEY,
                        "{}" + KEY,
                        "\"4711\"")) {
            StreamAggregator aggregator = new StreamAggregator();
            aggregator.push(new StreamingChunk.ToolUseStart("t", "f", null, null));
            aggregator.push(new StreamingChunk.ToolUseDelta(args));
            StreamingChunk stop = new StreamingChunk.ToolUseStop();
            AggregatorException ex = assertThrows(AggregatorException.class, () -> aggregator.push(stop));
            for (String piece : List.of(KEY.substring(0, 4), "key-", "4711")) {
                assertFalse(ex.getMessage().contains(piece), () -> args + ": " + ex.getMessage());
            }
        }
    }
}

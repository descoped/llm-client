package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.List;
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
    void loneSurrogateInTheBodyIsConfiguration() throws Exception {
        try (LlmProvider provider = LlmProviders.openaiCompatible(CLOSED)) {
            LlmRequest req = request("m", Message.user(LONE));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> provider.dispatch(req)));
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    errorOf(
                            () -> {
                                try (ChunkStream stream = provider.dispatchStream(req)) {
                                    stream.next();
                                }
                            }));
        }
    }

    @Test
    void loneSurrogateInReplayedToolArgumentsIsConfiguration() throws Exception {
        try (LlmProvider provider = LlmProviders.openai("sk-test", CLOSED, null)) {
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
                    LlmProviderError.Configuration.class, errorOf(() -> provider.dispatch(req)));
        }
    }

    @Test
    void loneSurrogateInThePromptOfARecordingIsConfiguration() throws Exception {
        try (LlmProvider provider = LlmProviders.openaiCompatible(CLOSED)) {
            TranscriptionRequest req =
                    new TranscriptionRequest("m", MediaSource.base64("audio/wav", "UklGRg=="))
                            .withPrompt(LONE);
            assertInstanceOf(
                    LlmProviderError.Configuration.class,
                    errorOf(() -> provider.transcriber().orElseThrow().transcribe(req)));
        }
    }

    @Test
    void loneSurrogateInThePromptOfAnImageIsConfiguration() throws Exception {
        try (LlmProvider provider = LlmProviders.openaiCompatible(CLOSED)) {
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
    void loneSurrogateInTheTextOfSpeechIsConfiguration() throws Exception {
        try (LlmProvider provider = LlmProviders.openaiCompatible(CLOSED)) {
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
    void loneSurrogateInAPathSegmentOrQueryValueIsConfiguration() throws Exception {
        try (LlmProvider provider = LlmProviders.gemini("key", CLOSED, null)) {
            LlmRequest req = request("g-" + LONE, Message.user("hi"));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> provider.dispatch(req)));
        }
        try (LlmProvider azure = LlmProviders.azureOpenai(CLOSED, "dep", "2024-" + LONE, "key")) {
            LlmRequest req = request("m", Message.user("hi"));
            assertInstanceOf(
                    LlmProviderError.Configuration.class, errorOf(() -> azure.dispatch(req)));
            assertInstanceOf(LlmProviderError.Configuration.class, errorOf(azure::listModels));
        }
    }

    @Test
    void wellFormedTextThatLooksLikeAnEscapeIsSent() throws Exception {
        try (LlmProvider provider = LlmProviders.openaiCompatible(CLOSED)) {
            for (String text : List.of("back\\ud800slash", "\\\\ud800", "pair 😀")) {
                LlmRequest req = request("m", Message.user(text));
                LlmProviderError error = errorOf(() -> provider.dispatch(req));
                assertTrue(
                        !(error instanceof LlmProviderError.Configuration),
                        () -> text + " was refused: " + error);
            }
        }
    }

    @Test
    void anthropicCursorThatIsNotWellFormedIsParse() throws Exception {
        String page =
                "{\"data\":[{\"id\":\"claude-m\",\"type\":\"model\"}],\"has_more\":true,"
                        + "\"last_id\":\"x\\ud800\"}";
        String last = "{\"data\":[{\"id\":\"claude-n\",\"type\":\"model\"}],\"has_more\":false}";
        try (PagesServer server = new PagesServer(page, last);
                LlmProvider provider = LlmProviders.anthropic("sk-ant-test", server.base(), null)) {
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
                LlmProvider provider = LlmProviders.anthropic("sk-ant-test", server.base(), null)) {
            assertInstanceOf(LlmProviderError.Parse.class, errorOf(provider::listModels));
        }
    }

    @Test
    void geminiCursorThatIsNotWellFormedIsParse() throws Exception {
        String page =
                "{\"models\":[{\"name\":\"models/gemini-m\"}],\"nextPageToken\":\"x\\udfff\"}";
        String last = "{\"models\":[{\"name\":\"models/gemini-n\"}]}";
        try (PagesServer server = new PagesServer(page, last);
                LlmProvider provider = LlmProviders.gemini("key", server.base(), null)) {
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
                                    } catch (IOException closed) {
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
}

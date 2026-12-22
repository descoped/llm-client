package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.streaming.ChunkStream;
import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;

/**
 * What a provider's close (spec §1.7) does that the TCK cannot see: it sees requests and answers, and
 * not connections.
 */
class ProviderCloseTest {
    private static final String CHUNK =
            "data: {\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";
    private static final String END =
            "data: {\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                    + "data: [DONE]\n\n";

    @Test
    void theConnectionOfAClosedProviderGoesWithItsLastStream() throws Exception {
        CountDownLatch finish = new CountDownLatch(1);
        CountDownLatch gone = new CountDownLatch(1);
        try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
            Thread.ofVirtual().start(() -> serve(server, finish, gone));
            ChunkStream opened;
            try (Provider provider =
                    LlmProviders.openaiCompatible(
                            "http://127.0.0.1:" + server.getLocalPort(), "sk-test")) {
                opened =
                        provider.chat()
                                .orElseThrow()
                                .dispatchStream(
                                        LlmRequest.builder("m", List.of(Message.user("ping")), 8)
                                                .build());
            }
            try (ChunkStream stream = opened) {
                assertFalse(gone.await(100, TimeUnit.MILLISECONDS));
                finish.countDown();
                assertEquals("a", stream.collect(_ -> {}).text());
            }
            assertTrue(gone.await(5, TimeUnit.SECONDS), "the connection outlived the stream");
        }
    }

    /** Answers one request, over a connection it keeps open, and waits until the client closes it. */
    private static void serve(ServerSocket server, CountDownLatch finish, CountDownLatch gone) {
        try (Socket socket = server.accept()) {
            byte[] buffer = new byte[65_536];
            StringBuilder request = new StringBuilder();
            while (!request.toString().endsWith("}")) {
                int read = socket.getInputStream().read(buffer);
                request.append(new String(buffer, 0, read, StandardCharsets.UTF_8));
            }
            String head =
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: "
                            + (CHUNK.length() + END.length())
                            + "\r\n\r\n";
            socket.getOutputStream().write((head + CHUNK).getBytes(StandardCharsets.UTF_8));
            finish.await();
            socket.getOutputStream().write(END.getBytes(StandardCharsets.UTF_8));
            while (socket.getInputStream().read(buffer) >= 0) {
                // Nothing more is asked of it.
            }
            gone.countDown();
        } catch (IOException | InterruptedException _) {
            // The test ended first.
        }
    }
}

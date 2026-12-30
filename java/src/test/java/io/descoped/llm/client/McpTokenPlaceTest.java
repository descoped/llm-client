package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.error.LlmProviderException;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.Test;

/**
 * An MCP server's token is written into the body at each attempt, in the one place the body keeps
 * for it (spec §6.2.1, step 2). Text of the caller that reads like that place stays as it is.
 */
class McpTokenPlaceTest {

    @Test
    void theTokenGoesOnlyWhereTheServerTakesIt() throws Exception {
        String lookalike = "<redacted:oauth_bearer:0>";
        try (ProviderCredential token = ProviderCredential.oauthBearer("mcp-secret");
                ServerSocket socket = new ServerSocket(0, 1, InetAddress.getLoopbackAddress());
                Provider provider =
                        LlmProviders.anthropic(
                                "sk-ant-test",
                                "http://127.0.0.1:" + socket.getLocalPort(),
                                null)) {
            McpServer server =
                    new McpServer("docs", "https://mcp.example.com/mcp", token, null, null);
            LlmRequest request =
                    LlmRequest.builder("m", List.of(Message.user(lookalike)), 16)
                            .providerTools(List.of(new ProviderTool.Mcp(List.of(server))))
                            .build();
            CompletableFuture<String> body =
                    CompletableFuture.supplyAsync(() -> answer(socket), Thread::startVirtualThread);
            Chat chat = provider.chat().orElseThrow();
            assertThrows(LlmProviderException.class, () -> chat.dispatch(request));
            String sent = body.get();
            assertTrue(sent.contains("\"text\":\"" + lookalike + "\""), sent);
            assertTrue(sent.contains("\"authorization_token\":\"mcp-secret\""), sent);
            assertEquals(1, sent.split("mcp-secret", -1).length - 1, sent);
        }
    }

    /** Reads one request, answers it with a 500 and returns its body. */
    private static String answer(ServerSocket socket) {
        try (Socket client = socket.accept()) {
            InputStream in = client.getInputStream();
            ByteArrayOutputStream head = new ByteArrayOutputStream();
            while (!head.toString(StandardCharsets.ISO_8859_1).endsWith("\r\n\r\n")) {
                head.write(in.read());
            }
            int length = 0;
            for (String line : head.toString(StandardCharsets.ISO_8859_1).split("\r\n")) {
                if (line.toLowerCase(Locale.ROOT).startsWith("content-length:")) {
                    length = Integer.parseInt(line.substring(15).trim());
                }
            }
            String body = new String(in.readNBytes(length), StandardCharsets.UTF_8);
            OutputStream out = client.getOutputStream();
            out.write(
                    "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n"
                            .getBytes(StandardCharsets.US_ASCII));
            out.flush();
            return body;
        } catch (IOException ex) {
            throw new IllegalStateException(ex);
        }
    }
}

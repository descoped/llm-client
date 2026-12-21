package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.net.ProxySelector;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

/**
 * A plain {@code http://} request (loopback only) goes direct, never through a proxy (spec §6.1),
 * even when the default {@link ProxySelector} (system properties, {@code
 * java.net.useSystemProxies}, or an application's own) would proxy it.
 */
class LoopbackProxyTest {

    @Test
    void loopbackHttpRequestBypassesDefaultProxySelector() throws Exception {
        ProxySelector original = ProxySelector.getDefault();
        AtomicInteger consulted = new AtomicInteger();
        try (ServerSocket proxy = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
                ServerSocket server = new ServerSocket(0, 50, InetAddress.getLoopbackAddress())) {
            AtomicInteger proxied = new AtomicInteger();
            Thread.ofVirtual()
                    .start(
                            () -> {
                                try {
                                    proxy.accept().close();
                                    proxied.incrementAndGet();
                                } catch (IOException _) {
                                    // closed at the end of the test
                                }
                            });
            CompletableFuture<String> seen = new CompletableFuture<>();
            Thread.ofVirtual().start(() -> answer500(server, seen));
            InetSocketAddress proxyAddress =
                    new InetSocketAddress(InetAddress.getLoopbackAddress(), proxy.getLocalPort());
            ProxySelector.setDefault(
                    new ProxySelector() {
                        @Override
                        public List<Proxy> select(URI uri) {
                            consulted.incrementAndGet();
                            return List.of(new Proxy(Proxy.Type.HTTP, proxyAddress));
                        }

                        @Override
                        public void connectFailed(URI uri, SocketAddress sa, IOException ioe) {
                            // Nothing to record: select() already counts every consultation.
                        }
                    });

            try (Provider provider =
                    LlmProviders.openaiCompatible(
                            "http://127.0.0.1:" + server.getLocalPort(), "sk-canary-proxy")) {
                LlmRequest request =
                        LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();
                CancellationToken none = CancellationToken.none();
                assertThrows(LlmProviderException.class, () -> provider.chat().orElseThrow().dispatch(request, none));
            }
            assertEquals(0, proxied.get(), "the loopback request reached the proxy");
            assertEquals(0, consulted.get(), "the proxy selector was asked for a loopback URL");
            assertEquals(
                    "POST /v1/chat/completions HTTP/1.1", seen.get(5, TimeUnit.SECONDS));
        } finally {
            ProxySelector.setDefault(original);
        }
    }

    /** Accepts one connection, completes {@code seen} with its request line, answers 500. */
    private static void answer500(ServerSocket server, CompletableFuture<String> seen) {
        try (Socket socket = server.accept()) {
            InputStream in = socket.getInputStream();
            StringBuilder head = new StringBuilder();
            int b;
            while (!head.toString().endsWith("\r\n\r\n") && (b = in.read()) != -1) {
                head.append((char) b);
            }
            seen.complete(head.substring(0, Math.max(0, head.indexOf("\r\n"))));
            OutputStream out = socket.getOutputStream();
            out.write(
                    "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                            .getBytes(StandardCharsets.US_ASCII));
            out.flush();
        } catch (IOException e) {
            seen.completeExceptionally(e);
        }
    }
}

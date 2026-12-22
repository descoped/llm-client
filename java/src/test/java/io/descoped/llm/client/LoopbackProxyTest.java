package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.adapters.OpenAiChatProvider;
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
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;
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

    /**
     * Without a base URL every provider kind calls its own vendor's host (spec §7). A loopback proxy
     * records the host each call asks for and refuses the tunnel, so nothing leaves the machine.
     */
    @Test
    void aProviderWithoutBaseUrlCallsItsVendorsHost() throws Exception {
        ProxySelector original = ProxySelector.getDefault();
        try (ServerSocket proxy = new ServerSocket(0, 50, InetAddress.getLoopbackAddress())) {
            Set<String> seen = ConcurrentHashMap.newKeySet();
            Thread.ofVirtual().start(() -> refuseEveryTunnel(proxy, seen));
            ProxySelector.setDefault(
                    ProxySelector.of(
                            new InetSocketAddress(
                                    InetAddress.getLoopbackAddress(), proxy.getLocalPort())));
            Map<String, Supplier<Provider>> providers =
                    Map.of(
                            "api.openai.com", () -> LlmProviders.openai("sk-canary"),
                            "generativelanguage.googleapis.com", () -> LlmProviders.gemini("canary"),
                            "api.anthropic.com", () -> LlmProviders.anthropic("sk-ant-canary"),
                            "openrouter.ai", () -> LlmProviders.openrouter("sk-or-canary"),
                            "api.typesafe.ai", () -> LlmProviders.systemOne("ts-canary"),
                            "europe-west4-aiplatform.googleapis.com",
                                    () -> LlmProviders.geminiVertex("p", "europe-west4", "ya29.canary"),
                            "aiplatform.googleapis.com",
                                    () -> LlmProviders.geminiVertex("p", "global", "ya29.canary"));
            LlmRequest request = LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();
            CancellationToken none = CancellationToken.none();
            for (var entry : providers.entrySet()) {
                seen.clear();
                try (Provider provider = entry.getValue().get()) {
                    provider.chat()
                            .ifPresent(
                                    chat ->
                                            assertThrows(
                                                    LlmProviderException.class,
                                                    () -> chat.dispatch(request, none)));
                    // On Vertex this is refused before the network.
                    assertThrows(LlmProviderException.class, () -> provider.listModels(none));
                }
                assertEquals(Set.of("CONNECT " + entry.getKey() + ":443 HTTP/1.1"), seen);
            }
        } finally {
            ProxySelector.setDefault(original);
        }
        assertEquals("https://openrouter.ai/api/v1", OpenAiChatProvider.OPENROUTER_DEFAULT_BASE_URL);
    }

    /** Adds the request line of every connection to {@code seen} and answers 502. */
    private static void refuseEveryTunnel(ServerSocket proxy, Set<String> seen) {
        while (true) {
            try (Socket socket = proxy.accept()) {
                InputStream in = socket.getInputStream();
                StringBuilder head = new StringBuilder();
                int b;
                while (!head.toString().endsWith("\r\n\r\n") && (b = in.read()) != -1) {
                    head.append((char) b);
                }
                seen.add(head.substring(0, Math.max(0, head.indexOf("\r\n"))));
                socket.getOutputStream()
                        .write(
                                "HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n"
                                        .getBytes(StandardCharsets.US_ASCII));
            } catch (IOException _) {
                return; // closed at the end of the test
            }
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

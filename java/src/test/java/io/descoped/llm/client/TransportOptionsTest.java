package io.descoped.llm.client;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.egress.NoRetry;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyFactory;
import java.security.KeyStore;
import java.security.cert.Certificate;
import java.security.cert.CertificateFactory;
import java.security.spec.PKCS8EncodedKeySpec;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Deque;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLParameters;
import javax.net.ssl.SSLServerSocket;
import javax.net.ssl.SSLSocket;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Trust anchors, client identity and trace context (spec sections 6.6 and 6.7): what the shared
 * cases do not see.
 */
class TransportOptionsTest {
    private static final LlmRequest PING =
            LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();

    private static TckServerGuard server;
    private static HttpClient control;

    @BeforeAll
    static void startServer() throws Exception {
        server = TckServerGuard.start(TckServerGuard.repoRoot());
        control = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build();
    }

    @AfterAll
    static void stopServer() {
        control.close();
        server.close();
    }

    @Test
    void theClientIdentityMayBeClosedOnceTheProviderIsBuilt() throws Exception {
        TckSession session = new TckSession("wire/transport/client-identity-pkcs8");
        ClientIdentity identity = identity();
        try (Provider provider =
                session.provider(
                        ClientOptions.builder()
                                .trustAnchorsPem(TckConformanceTest.tlsFile("authority.pem"))
                                .clientIdentity(identity))) {
            identity.close();
            assertTrue(identity.isClosed());
            assertEquals(
                    "Hi from local!",
                    provider.chat().orElseThrow().dispatch(session.request).text());
        }
        session.verify();
    }

    @Test
    void aClosedClientIdentityIsConfiguration() throws Exception {
        ClientIdentity identity = identity();
        identity.close();
        ClientOptions options = ClientOptions.builder().clientIdentity(identity).build();
        assertRefused(
                "ClientOptions.clientIdentity",
                () -> LlmProviders.openaiCompatible("https://127.0.0.1:1", options));
    }

    /** The JDK reads the property once, so a JVM of its own has it. */
    @Test
    void theHostNameIsCheckedAlsoWhenAJvmPropertyTurnsThatOff() throws Exception {
        TckSession session = new TckSession("wire/transport/err-other-host");
        assertEquals(
                "Http",
                dispatchInAJvmWith(
                        List.of("-Djdk.internal.httpclient.disableHostnameVerification=true"),
                        session.baseUrl,
                        TckConformanceTest.tlsFile("authority.pem")));
    }

    /** The JDK reads its default trust store once too. */
    @Test
    void trustAnchorsReplaceTheDefaultRoots(@TempDir Path dir) throws Exception {
        KeyStore store = KeyStore.getInstance("PKCS12");
        store.load(null, null);
        byte[] authority = TckConformanceTest.tlsFile("authority.pem").getBytes(UTF_8);
        store.setCertificateEntry(
                "authority",
                CertificateFactory.getInstance("X.509")
                        .generateCertificate(new ByteArrayInputStream(authority)));
        Path file = dir.resolve("roots.p12");
        try (var out = Files.newOutputStream(file)) {
            store.store(out, "changeit".toCharArray());
        }
        List<String> trustsTheAuthority =
                List.of(
                        "-Djavax.net.ssl.trustStore=" + file,
                        "-Djavax.net.ssl.trustStorePassword=changeit");
        String baseUrl = new TckSession("wire/transport/trust-anchor").baseUrl;
        assertEquals("Hi from local!", dispatchInAJvmWith(trustsTheAuthority, baseUrl));
        assertEquals(
                "Http",
                dispatchInAJvmWith(
                        trustsTheAuthority,
                        baseUrl,
                        TckConformanceTest.tlsFile("other-authority.pem")));
    }

    /** What {@link Dispatch} prints in a JVM of its own. */
    private static String dispatchInAJvmWith(List<String> properties, String... args)
            throws Exception {
        String testClasses =
                Path.of(
                                TransportOptionsTest.class
                                        .getProtectionDomain()
                                        .getCodeSource()
                                        .getLocation()
                                        .toURI())
                        .toString();
        List<String> command = new ArrayList<>();
        command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
        command.addAll(properties);
        command.add("-cp");
        command.add(
                Stream.of(
                                testClasses,
                                System.getProperty("jdk.module.path"),
                                System.getProperty("java.class.path"))
                        .filter(Objects::nonNull)
                        .collect(Collectors.joining(File.pathSeparator)));
        command.add(Dispatch.class.getName());
        command.addAll(List.of(args));
        Process child = new ProcessBuilder(command).redirectErrorStream(true).start();
        return assertTimeoutPreemptively(
                Duration.ofSeconds(30),
                () -> new String(child.getInputStream().readAllBytes(), UTF_8).strip());
    }

    /** Makes one call to {@code args[0]}, trusting {@code args[1]} if given, and prints how it ended. */
    static final class Dispatch {
        public static void main(String[] args) {
            ClientOptions.Builder builder = ClientOptions.builder();
            if (args.length > 1) {
                builder.trustAnchorsPem(args[1]);
            }
            ClientOptions options = builder.build();
            try (Provider provider = LlmProviders.openaiCompatible(args[0], "key", options)) {
                System.out.println(provider.chat().orElseThrow().dispatch(PING).text());
            } catch (LlmProviderException ex) {
                System.out.println(ex.error().getClass().getSimpleName());
            }
        }
    }

    @Test
    void theOptionsOfAProviderHoldNoTlsMaterial() throws Exception {
        TraceContextSource source = () -> null;
        ProviderProfile profile = profile("https://127.0.0.1:1");
        try (ClientIdentity identity = identity()) {
            ClientOptions given =
                    ClientOptions.builder()
                            .unaryDeadline(Duration.ofSeconds(7))
                            .trustAnchorsPem(TckConformanceTest.tlsFile("authority.pem"))
                            .clientIdentity(identity)
                            .traceContext(source)
                            .build();
            try (HttpEgress egress = new HttpEgress(given, profile, () -> null)) {
                ClientOptions kept = egress.options();
                assertNull(kept.trustAnchorsPem());
                assertNull(kept.clientIdentity());
                assertEquals(
                        ClientOptions.builder()
                                .unaryDeadline(Duration.ofSeconds(7))
                                .traceContext(source)
                                .build(),
                        kept);
            }
        }
    }

    @Test
    void theTraceContextCallbackMayCloseTheProvider() throws Exception {
        try (ServerSocket listener = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
            AtomicReference<Provider> built = new AtomicReference<>();
            AtomicInteger asked = new AtomicInteger();
            ClientOptions options =
                    ClientOptions.builder()
                            .traceContext(
                                    () -> {
                                        asked.incrementAndGet();
                                        built.get().close();
                                        return null;
                                    })
                            .build();
            String baseUrl = "http://127.0.0.1:" + listener.getLocalPort();
            try (Provider provider = LlmProviders.openaiCompatible(baseUrl, options)) {
                built.set(provider);
                Chat chat = provider.chat().orElseThrow();
                LlmProviderException ex =
                        assertTimeoutPreemptively(
                                Duration.ofSeconds(10),
                                () ->
                                        assertThrows(
                                                LlmProviderException.class,
                                                () -> chat.dispatch(PING)));
                assertEquals(
                        new LlmProviderError.Configuration("provider has been closed"), ex.error());
            }
            assertEquals(1, asked.get());
            listener.setSoTimeout(200);
            assertThrows(SocketTimeoutException.class, listener::accept, "a request was sent");
        }
    }

    @Test
    void theTraceContextCallbackSeesTheCallersThreadLocals() throws Exception {
        ThreadLocal<Deque<TraceContext>> span = ThreadLocal.withInitial(ArrayDeque::new);
        ClientOptions.Builder options =
                ClientOptions.builder().traceContext(() -> span.get().poll());

        // The server checks the headers of every request against the scenario's, a retry's too.
        TckSession unary = new TckSession("wire/transport/trace-context-each-attempt");
        span.get().addAll(unary.traceContexts());
        try (Provider provider = unary.provider(options)) {
            provider.chat().orElseThrow().dispatch(unary.request);
        }
        assertTrue(span.get().isEmpty(), "each answer of the scenario is asked for");
        unary.verify();

        TckSession streamed = new TckSession("wire/transport/trace-context-stream");
        span.get().addAll(streamed.traceContexts());
        try (Provider provider = streamed.provider(options);
                ChunkStream stream =
                        provider.chat().orElseThrow().dispatchStream(streamed.request)) {
            stream.collect(_ -> {});
        }
        assertTrue(span.get().isEmpty(), "each answer of the scenario is asked for");
        streamed.verify();
    }

    /** Fails before a request is sent, so there is no attempt to give a trace context to. */
    @Test
    void theTraceContextCallbackIsNotAskedForARequestThatCannotBeBuilt() {
        AtomicInteger asked = new AtomicInteger();
        ProviderCredential token = ProviderCredential.oauthBearer("mcp-token");
        ClientOptions options =
                ClientOptions.builder()
                        .limiter(
                                (_, _) -> {
                                    token.close();
                                    return _ -> {};
                                })
                        .traceContext(
                                () -> {
                                    asked.incrementAndGet();
                                    return null;
                                })
                        .build();
        McpServer server = new McpServer("docs", "https://mcp.example").withAuthorization(token);
        try (Provider provider =
                LlmProviders.anthropic("sk-test", "http://127.0.0.1:1", options)) {
            Chat chat = provider.chat().orElseThrow();
            LlmRequest request =
                    LlmRequest.builder("m", List.of(Message.user("ping")), 16)
                            .providerTools(List.of(new ProviderTool.Mcp(List.of(server))))
                            .build();
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request));
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
        assertEquals(0, asked.get());
    }

    @Test
    void theKeyCharactersAreWipedAlsoWhenTheyAreRefused() throws Exception {
        String chain = TckConformanceTest.tlsFile("client-ec.pem");
        char[] key = TckConformanceTest.tlsFile("client-ec.pkcs8.key").toCharArray();
        char[] sameKey = key.clone();
        try (ClientIdentity identity = ClientIdentity.of(chain, key)) {
            assertEquals("<redacted:client_identity>", identity.toString());
            assertEquals(SecretStorage.defaultStorage(), identity.secretStorage());
        }
        assertArrayEquals(new char[key.length], key);
        assertRefused(
                "ClientIdentity.certificateChainPem",
                () -> ClientIdentity.of("no certificate", sameKey));
        assertArrayEquals(new char[sameKey.length], sameKey);
    }

    @Test
    void anUnusableOptionIsRefusedByName() throws Exception {
        String chain = TckConformanceTest.tlsFile("client-ec.pem");
        String key = TckConformanceTest.tlsFile("client-ec.pkcs8.key");
        assertRefused("ClientIdentity.certificateChainPem", () -> ClientIdentity.of(null, key));
        assertRefused(
                "ClientIdentity.privateKeyPem", () -> ClientIdentity.of(chain, (String) null));
        for (String unreadable :
                List.of(
                        key.indent(2),
                        key.replace("\n", ""),
                        key.replace("-----END PRIVATE KEY-----", "-----END RSA PRIVATE KEY-----"),
                        key.replace("-----END", "é\n-----END"),
                        key.replace("-----END", "A\n-----END"),
                        key + key)) {
            assertRefused(
                    "ClientIdentity.privateKeyPem", () -> ClientIdentity.of(chain, unreadable));
        }
        assertRefused(
                "ClientIdentity has a key that does not belong to its certificate",
                () -> ClientIdentity.of(chain, TckConformanceTest.tlsFile("server.key")));
        ClientOptions noAnchor = ClientOptions.builder().trustAnchorsPem("no certificate").build();
        assertRefused(
                "ClientOptions.trustAnchorsPem",
                () -> LlmProviders.openaiCompatible("https://127.0.0.1:1", noAnchor));
    }

    /** The key types JSSE authenticates a client with, beside those the shared cases have. */
    @ParameterizedTest
    @CsvSource({"Ed25519, ''", "EC, secp521r1", "RSASSA-PSS, 2048"})
    void aKeyTypeThatTlsTakesIsAccepted(String algorithm, String size, @TempDir Path dir)
            throws Exception {
        String[] pem = keyPair(dir, algorithm, size);
        try (ClientIdentity identity = ClientIdentity.of(pem[0], pem[1]);
                Provider provider =
                        LlmProviders.openaiCompatible(
                                "https://127.0.0.1:1",
                                ClientOptions.builder().clientIdentity(identity).build())) {
            assertNotNull(provider);
        }
    }

    @Test
    void aKeyTypeThatTlsDoesNotTakeIsRefused(@TempDir Path dir) throws Exception {
        String[] pem = keyPair(dir, "DSA", "2048");
        assertRefused(
                "ClientIdentity has a key that TLS does not take",
                () -> ClientIdentity.of(pem[0], pem[1]));
    }

    /** The JDK reads a certificate on secp256k1 but has no signature for it, whatever the key is. */
    @Test
    void aCurveThatTlsDoesNotTakeIsNamedAsTheCause() throws Exception {
        String chain =
                """
                -----BEGIN CERTIFICATE-----
                MIIBiDCCAS2gAwIBAgIUfq7iKZsDmSDcBSMPkarCyP1egqswCgYIKoZIzj0EAwIw
                KjEoMCYGA1UEAwwfbGxtLWNsaWVudCBUQ0sgY2xpZW50LXNlY3AyNTZrMTAgFw0y
                NjEyMjMwMjQ1MTVaGA8yMTI2MTEyOTAyNDUxNVowKjEoMCYGA1UEAwwfbGxtLWNs
                aWVudCBUQ0sgY2xpZW50LXNlY3AyNTZrMTBWMBAGByqGSM49AgEGBSuBBAAKA0IA
                BKYdonRTh1tVnPwf1ZIcJc8C73JvsuEpGINvPUqrrNORC5XKoz6ebZHEFzDryRC2
                EOjQ8p/4wySwSwf+vZpWIQmjMjAwMB0GA1UdDgQWBBRaJ7Evbld8qGCgQnW+m7Id
                GSKzWjAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0kAMEYCIQDO7bXIc3Fv
                Iavr2eUZFh5Sxupm0Z3jXUe95+P5rxnTpQIhAISt+gBd8O+NwNOSSD16C8JaOJ++
                iBU3URegBF1r5Jy5
                -----END CERTIFICATE-----
                """;
        String key = TckConformanceTest.tlsFile("client-ec.sec1.key");
        assertRefused(
                "ClientIdentity has a key that TLS does not take",
                () -> ClientIdentity.of(chain, key));
    }

    private interface Refused {
        AutoCloseable run() throws Exception;
    }

    /** {@code configuration}, with a text that names the option and holds none of the key. */
    private static void assertRefused(String option, Refused refused) throws Exception {
        LlmProviderException ex = assertThrows(LlmProviderException.class, refused::run);
        LlmProviderError.Configuration error =
                assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        assertTrue(error.message().startsWith(option), error.message());
        String secret =
                TckConformanceTest.tlsFile("client-ec.pkcs8.key")
                        .lines()
                        .skip(1)
                        .findFirst()
                        .orElseThrow();
        assertFalse(ex.toString().contains(secret), ex.toString());
        assertNull(ex.getCause());
    }

    private static ClientIdentity identity() throws IOException {
        return ClientIdentity.of(
                TckConformanceTest.tlsFile("client-ec.pem"),
                TckConformanceTest.tlsFile("client-ec.pkcs8.key"));
    }

    private static ProviderProfile profile(String baseUrl) {
        return ProviderProfile.of(
                ProviderProfileParams.builder("gateway", ProviderKind.OPENAI_COMPATIBLE)
                        .baseUrl(baseUrl)
                        .build());
    }

    /** A server that speaks HTTP/2 would allow only so many calls on the JDK's one connection to it. */
    @Test
    void moreCallsRunAtOnceThanAnHttp2ConnectionAllows() throws Exception {
        List<ChunkStream> open = new ArrayList<>();
        try (SSLServerSocket listener = http2Listener();
                Provider provider =
                        LlmProviders.create(
                                profile("https://127.0.0.1:" + listener.getLocalPort()),
                                null,
                                ClientOptions.builder()
                                        .retryPolicy(NoRetry.INSTANCE)
                                        .trustAnchorsPem(TckConformanceTest.tlsFile("authority.pem"))
                                        .build())) {
            Thread.ofVirtual().start(() -> holdStreams(listener));
            Chat chat = provider.chat().orElseThrow();
            for (int i = 0; i < 120; i++) {
                open.add(chat.dispatchStream(PING));
            }
            assertEquals(120, open.size());
        } finally {
            open.forEach(ChunkStream::close);
        }
    }

    /** Starts an answer to every request and leaves it open; 100 at once on an HTTP/2 connection. */
    private static void holdStreams(SSLServerSocket listener) {
        try {
            while (true) {
                SSLSocket socket = (SSLSocket) listener.accept();
                Thread.ofVirtual().start(() -> holdStreams(socket));
            }
        } catch (IOException _) {
            // The test closed it.
        }
    }

    private static void holdStreams(SSLSocket socket) {
        try (socket) {
            socket.startHandshake();
            DataInputStream in = new DataInputStream(socket.getInputStream());
            OutputStream out = socket.getOutputStream();
            if (!"h2".equals(socket.getApplicationProtocol())) {
                out.write("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n".getBytes(UTF_8));
                in.transferTo(OutputStream.nullOutputStream());
                return;
            }
            // SETTINGS with MAX_CONCURRENT_STREAMS 100 (RFC 9113 §6.5).
            out.write(new byte[] {0, 0, 6, 0x4, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 100});
            in.skipNBytes("PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".length());
            while (true) {
                int lengthAndType = in.readInt();
                int flags = in.readUnsignedByte();
                int stream = in.readInt();
                in.skipNBytes(lengthAndType >>> 8);
                if ((lengthAndType & 0xff) == 0 && (flags & 1) != 0) { // the last DATA
                    // HEADERS with ":status: 200", the eighth entry of HPACK's static table.
                    ByteBuffer head = ByteBuffer.allocate(10).putInt(1 << 8 | 0x1).put((byte) 0x4);
                    out.write(head.putInt(stream).put((byte) 0x88).array());
                }
            }
        } catch (IOException _) {
            // The client closed it.
        }
    }

    /** A {@code POST} whose kept-alive connection the server closes unanswered is not sent again. */
    @Test
    void aPostIsSentOncePerAttempt() throws Exception {
        AtomicInteger posts = new AtomicInteger();
        String answer =
                "{\"choices\":[{\"message\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}";
        try (ServerSocket listener = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
                Provider provider =
                        LlmProviders.create(
                                profile("http://127.0.0.1:" + listener.getLocalPort()),
                                null,
                                ClientOptions.builder().retryPolicy(NoRetry.INSTANCE).build())) {
            Thread.ofVirtual()
                    .start(
                            () -> {
                                while (!listener.isClosed()) {
                                    try (Socket socket = listener.accept()) {
                                        readPost(socket, posts);
                                        socket.getOutputStream()
                                                .write(
                                                        ("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                                                                        + "content-length: "
                                                                        + answer.length()
                                                                        + "\r\n\r\n"
                                                                        + answer)
                                                                .getBytes(UTF_8));
                                        readPost(socket, posts);
                                    } catch (IOException _) {
                                        // The client closed it.
                                    }
                                }
                            });
            Chat chat = provider.chat().orElseThrow();
            assertEquals("a", chat.dispatch(PING).text());
            LlmProviderException thrown =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(PING));
            assertInstanceOf(LlmProviderError.Http.class, thrown.error());
            assertEquals(2, posts.get());
        }
    }

    private static void readPost(Socket socket, AtomicInteger posts) throws IOException {
        var in = socket.getInputStream();
        StringBuilder head = new StringBuilder();
        while (head.indexOf("\r\n\r\n") < 0) {
            int next = in.read();
            if (next < 0) {
                throw new EOFException();
            }
            head.append((char) next);
        }
        var length = Pattern.compile("(?i)content-length: *(\\d+)").matcher(head);
        assertTrue(length.find());
        in.skipNBytes(Integer.parseInt(length.group(1)));
        posts.incrementAndGet();
    }

    private static SSLServerSocket http2Listener() throws Exception {
        String key = TckConformanceTest.tlsFile("server.key").replaceAll("-----[A-Z ]+-----", "");
        var certificate =
                CertificateFactory.getInstance("X.509")
                        .generateCertificate(
                                new ByteArrayInputStream(
                                        TckConformanceTest.tlsFile("server.pem").getBytes(UTF_8)));
        KeyStore store = KeyStore.getInstance("PKCS12");
        store.load(null, null);
        store.setKeyEntry(
                "server",
                KeyFactory.getInstance(certificate.getPublicKey().getAlgorithm())
                        .generatePrivate(
                                new PKCS8EncodedKeySpec(Base64.getMimeDecoder().decode(key))),
                new char[0],
                new Certificate[] {certificate});
        KeyManagerFactory keys =
                KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        keys.init(store, new char[0]);
        SSLContext context = SSLContext.getInstance("TLS");
        context.init(keys.getKeyManagers(), null, null);
        SSLServerSocket listener =
                (SSLServerSocket)
                        context.getServerSocketFactory()
                                .createServerSocket(0, 50, InetAddress.getLoopbackAddress());
        SSLParameters parameters = listener.getSSLParameters();
        parameters.setApplicationProtocols(new String[] {"h2", "http/1.1"});
        listener.setSSLParameters(parameters);
        return listener;
    }

    /** A self-signed certificate and its key as PEM, made by the JDK's keytool. */
    private static String[] keyPair(Path dir, String algorithm, String size) throws Exception {
        Path file = dir.resolve("client.p12");
        List<String> command =
                new ArrayList<>(
                        List.of(
                                Path.of(System.getProperty("java.home"), "bin", "keytool").toString(),
                                "-genkeypair",
                                "-alias",
                                "client",
                                "-dname",
                                "CN=client",
                                "-storepass",
                                "changeit",
                                "-keystore",
                                file.toString(),
                                "-keyalg",
                                algorithm));
        if (!size.isEmpty()) {
            command.addAll(List.of(size.startsWith("secp") ? "-groupname" : "-keysize", size));
        }
        Process keytool = new ProcessBuilder(command).redirectErrorStream(true).start();
        String output = new String(keytool.getInputStream().readAllBytes());
        assertEquals(0, keytool.waitFor(), output);
        KeyStore store = KeyStore.getInstance("PKCS12");
        try (var in = Files.newInputStream(file)) {
            store.load(in, "changeit".toCharArray());
        }
        return new String[] {
            pem("CERTIFICATE", store.getCertificate("client").getEncoded()),
            pem("PRIVATE KEY", store.getKey("client", "changeit".toCharArray()).getEncoded())
        };
    }

    private static String pem(String label, byte[] der) {
        return "-----BEGIN %s-----\n%s\n-----END %s-----\n"
                .formatted(label, Base64.getMimeEncoder().encodeToString(der), label);
    }

    /** One scenario of {@code tck/wire/transport.json} at the test server. */
    private static final class TckSession {
        private final JsonValue.JsonObject scenario;
        private final String id;
        private final String baseUrl;
        final LlmRequest request;

        TckSession(String scenarioId) throws Exception {
            Path file = TckServerGuard.repoRoot().resolve("tck/wire/transport.json");
            this.scenario =
                    JsonCodec.parse(Files.readString(file))
                            .asObject()
                            .orElseThrow()
                            .getArray("scenarios")
                            .orElseThrow()
                            .elements()
                            .stream()
                            .map(s -> s.asObject().orElseThrow())
                            .filter(s -> scenarioId.equals(s.getString("id").orElseThrow()))
                            .findFirst()
                            .orElseThrow();
            this.request = LlmRequest.fromJson(scenario.get("request"));
            JsonValue.JsonObject begun =
                    post(
                            "",
                            JsonCodec.stringify(
                                    JsonValue.objectBuilder().put("scenario_id", scenarioId).build()));
            this.id = begun.getString("session_id").orElseThrow();
            this.baseUrl = begun.getString("base_url").orElseThrow();
        }

        Provider provider(ClientOptions.Builder options) {
            String key =
                    scenario.getObject("credential").flatMap(c -> c.getString("key")).orElse(null);
            return LlmProviders.openaiCompatible(baseUrl, key, options.build());
        }

        List<TraceContext> traceContexts() {
            return scenario.getObject("client_options")
                    .flatMap(o -> o.getArray("trace_context"))
                    .orElseThrow()
                    .elements()
                    .stream()
                    .map(answer -> answer.asObject().orElseThrow())
                    .map(
                            answer ->
                                    new TraceContext(
                                            answer.getString("traceparent").orElseThrow(),
                                            answer.getString("tracestate").orElse(null)))
                    .toList();
        }

        /** The server got the scenario's requests, each as it is written there. */
        void verify() throws Exception {
            JsonValue.JsonObject verified = post("/" + id + "/verify", "");
            assertEquals(true, verified.getBoolean("ok").orElse(null), verified::toString);
        }

        private JsonValue.JsonObject post(String path, String body) throws Exception {
            HttpRequest post =
                    HttpRequest.newBuilder(
                                    URI.create(server.baseUrl() + "/__tck/session" + path))
                            .header("content-type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(body))
                            .build();
            return JsonCodec.parse(control.send(post, HttpResponse.BodyHandlers.ofString()).body())
                    .asObject()
                    .orElseThrow();
        }
    }
}

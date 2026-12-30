package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeout;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.cassette.ReplayProvider;
import io.descoped.llm.client.egress.RateLimitRetry;
import io.descoped.llm.client.egress.RetryParams;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.AggregatorError;
import io.descoped.llm.client.error.CoercionError;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ModelRouteError;
import io.descoped.llm.client.error.ModelRouteException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.error.SseParseError;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.internal.egress.SentSecrets;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.routing.ModelRouter;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.SseParser;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.lang.reflect.Field;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;

/**
 * Canary tests for secret safety/wiping (both default heap and opt-in {@code safe-buffers}),
 * closed-vocabulary exhaustive switch
 * checks, cassette recording/replay roundtrip, and fail-closed review regressions.
 */
final class SecurityAndRegressionTest {

    private static final String API_CANARY = "sk-canary-never-leak-774411";
    private static final String OAUTH_CANARY = "oauth-canary-never-leak-885522";
    private static final String ADC_CANARY = "ya29.adc-canary-never-leak-996633";
    private static final String NON_ASCII_CANARY = "sk-nonascii-canary-caf\u00e9";

    private static void assertNoCanary(String text) {
        assertFalse(text.contains(API_CANARY));
        assertFalse(text.contains(OAUTH_CANARY));
        assertFalse(text.contains(ADC_CANARY));
    }

    @Test
    void credentialStringFormsAreRedacted() {
        try (ProviderCredential.ApiKey apiCred = ProviderCredential.apiKey(API_CANARY);
                ProviderCredential.OauthBearer oauthCred =
                        ProviderCredential.oauthBearer(OAUTH_CANARY);
                ProviderCredential.GcpAdc adcCred =
                        ProviderCredential.gcpAdc("my-proj-1", "us-central1", ADC_CANARY)) {
            // toString() and redactedString() always emit <redacted:kind>, never secrets.
            assertEquals("<redacted:api_key>", apiCred.toString());
            assertEquals("<redacted:oauth_bearer>", oauthCred.toString());
            assertEquals("<redacted:gcp_adc>", adcCred.toString());
            assertNoCanary(apiCred.toString());
            assertNoCanary(oauthCred.toString());
            assertNoCanary(adcCred.toString());
        }
    }

    @Test
    void credentialSerializationIsRefusedWithoutTheSecret() {
        try (ProviderCredential.ApiKey apiCred = ProviderCredential.apiKey(API_CANARY);
                ProviderCredential.OauthBearer oauthCred =
                        ProviderCredential.oauthBearer(OAUTH_CANARY);
                ProviderCredential.GcpAdc adcCred =
                        ProviderCredential.gcpAdc("my-proj-1", "us-central1", ADC_CANARY)) {
            // Serialization via JsonCodec or JsonValue.fromJava is refused fail-closed.
            for (ProviderCredential cred : List.of(apiCred, oauthCred, adcCred)) {
                UnsupportedOperationException ex =
                        assertThrows(
                                UnsupportedOperationException.class,
                                () -> JsonCodec.stringify(cred));
                assertNoCanary(ex.getMessage());
                IllegalArgumentException ex2 =
                        assertThrows(IllegalArgumentException.class, () -> JsonValue.fromJava(cred));
                assertNoCanary(ex2.getMessage());
            }
        }
    }

    @Test
    void incompatibleCredentialErrorHidesTheSecret() {
        ProviderProfile openaiProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("openai-main", ProviderKind.OPENAI)
                                .build());
        try (ProviderCredential.OauthBearer oauthCred =
                ProviderCredential.oauthBearer(OAUTH_CANARY)) {
            LlmProviderException incompat =
                    assertThrows(
                            LlmProviderException.class,
                            () -> LlmProviders.create(openaiProfile, oauthCred));
            assertInstanceOf(LlmProviderError.Configuration.class, incompat.error());
            assertFalse(incompat.getMessage().contains(OAUTH_CANARY));
        }
    }

    @Test
    void closeWipesTheSecretOnceAndForAll() {
        ProviderCredential.ApiKey apiCred = ProviderCredential.apiKey(API_CANARY);
        try {
            // Closing wipes the secret memory and invalidates subsequent secret access.
            assertFalse(apiCred.isClosed());
            apiCred.close();
            assertTrue(apiCred.isClosed());
            apiCred.close(); // idempotent

            IllegalStateException afterClose =
                    assertThrows(
                            IllegalStateException.class,
                            () -> apiCred.withSecretBytes(b -> b.length));
            assertFalse(afterClose.getMessage().contains(API_CANARY));
        } finally {
            apiCred.close();
        }

        ProviderCredential.OauthBearer oauthCred = ProviderCredential.oauthBearer(OAUTH_CANARY);
        oauthCred.close();
        assertTrue(oauthCred.isClosed());
        ProviderCredential.GcpAdc adcCred =
                ProviderCredential.gcpAdc("my-proj-1", "us-central1", ADC_CANARY);
        adcCred.close();
        assertTrue(adcCred.isClosed());
    }

    @Test
    void headerInjectionIsRefusedWithoutEchoingTheSecret() {
        LlmProviderException crlfErr =
                assertThrows(
                        LlmProviderException.class,
                        () -> ProviderCredential.apiKey("sk-secret-canary\r\nX-Evil: 1"));
        assertInstanceOf(LlmProviderError.Configuration.class, crlfErr.error());
        assertFalse(crlfErr.getMessage().contains("sk-secret-canary"));
    }

    @Test
    void nonAsciiCredentialIsRefusedWithoutEchoingTheSecret() {
        LlmProviderException nonAsciiErr =
                assertThrows(
                        LlmProviderException.class,
                        () -> ProviderCredential.apiKey(NON_ASCII_CANARY));
        assertInstanceOf(LlmProviderError.Configuration.class, nonAsciiErr.error());
        assertFalse(nonAsciiErr.getMessage().contains("sk-nonascii-canary"));
        assertFalse(nonAsciiErr.getMessage().contains("caf\u00e9"));

        LlmProviderException nonAsciiOauth =
                assertThrows(
                        LlmProviderException.class,
                        () -> ProviderCredential.oauthBearer(NON_ASCII_CANARY));
        assertInstanceOf(LlmProviderError.Configuration.class, nonAsciiOauth.error());
        assertFalse(nonAsciiOauth.getMessage().contains("sk-nonascii-canary"));
    }

    @Test
    void charArrayOverloadsWipeTheCallerBuffer() {
        // On success and on a validation failure alike.
        char[] validChars = "sk-char-wipe-canary-123".toCharArray();
        try (ProviderCredential.ApiKey charCred = ProviderCredential.apiKey(validChars)) {
            assertEquals("<redacted:api_key>", charCred.toString());
            for (char c : validChars) {
                assertEquals('\0', c);
            }
        }
        char[] badChars = NON_ASCII_CANARY.toCharArray();
        LlmProviderException badCharErr =
                assertThrows(
                        LlmProviderException.class, () -> ProviderCredential.apiKey(badChars));
        assertInstanceOf(LlmProviderError.Configuration.class, badCharErr.error());
        assertFalse(badCharErr.getMessage().contains("sk-nonascii-canary"));
        for (char c : badChars) {
            assertEquals('\0', c);
        }

        char[] badOauthChars = "oauth-bad-\u00e9".toCharArray();
        assertThrows(
                LlmProviderException.class, () -> ProviderCredential.oauthBearer(badOauthChars));
        for (char c : badOauthChars) {
            assertEquals('\0', c);
        }
    }

    @Test
    void providerOwnedSecretLifecycleSurvivesCallerCloseAndWipesOnProviderClose() throws Exception {
        // 1. Constructing a provider with an already-closed credential fails closed.
        ProviderProfile openaiProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("openai-closed", ProviderKind.OPENAI)
                                .build());
        ProviderCredential.ApiKey closedCred = ProviderCredential.apiKey("sk-closed-canary");
        closedCred.close();
        LlmProviderException closedErr =
                assertThrows(
                        LlmProviderException.class,
                        () -> LlmProviders.create(openaiProfile, closedCred));
        assertInstanceOf(LlmProviderError.Configuration.class, closedErr.error());
        assertFalse(closedErr.getMessage().contains("sk-closed-canary"));

        // 2. Provider owns its own native Secret copy: closing the caller's credential after
        // construction does not break dispatch, while closing the provider wipes it fail-closed.
        Path root = TckServerGuard.repoRoot();
        try (TckServerGuard server = TckServerGuard.start(root);
                HttpClient http =
                        HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()) {
            HttpRequest beginReq =
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__tck/session"))
                            .header("content-type", "application/json")
                            .POST(
                                    HttpRequest.BodyPublishers.ofString(
                                            JsonCodec.stringify(
                                                    JsonValue.objectBuilder()
                                                            .put(
                                                                    "scenario_id",
                                                                    "wire/anthropic/unary-api-key-and-three-bucket-usage")
                                                            .build())))
                            .build();
            HttpResponse<String> beginResp =
                    http.send(beginReq, HttpResponse.BodyHandlers.ofString());
            String baseUrl =
                    JsonCodec.parse(beginResp.body())
                            .asObject()
                            .orElseThrow()
                            .getString("base_url")
                            .orElseThrow();

            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("anthropic-tck", ProviderKind.ANTHROPIC)
                                    .baseUrl(baseUrl)
                                    .build());
            ProviderCredential.ApiKey callerCred = ProviderCredential.apiKey("sk-ant-tck");
            Provider provider;
            try {
                provider = LlmProviders.create(profile, callerCred);
            } finally {
                // Caller immediately closes and wipes its own credential.
                callerCred.close();
            }
            assertTrue(callerCred.isClosed());

            try {
                LlmRequest req =
                        LlmRequest.builder(
                                        "claude-sonnet-4-5",
                                        List.of(
                                                Message.system("You are terse."),
                                                Message.user("Hi")),
                                        64)
                                .build();

                // Provider still succeeds using its own guarded native Secret copy.
                LlmResponse resp =
                        provider.chat().orElseThrow().dispatch(req, CancellationToken.none());
                assertEquals("claude-sonnet-4-5-202610", resp.modelId());

                // Closing the provider wipes its owned Secret; subsequent dispatch fails closed.
                provider.close();
                CancellationToken none = CancellationToken.none();
                Chat chat = provider.chat().orElseThrow();
                LlmProviderException afterProviderClose =
                        assertThrows(LlmProviderException.class, () -> chat.dispatch(req, none));
                assertInstanceOf(LlmProviderError.Configuration.class, afterProviderClose.error());
                assertFalse(afterProviderClose.getMessage().contains("sk-ant-tck"));
            } finally {
                provider.close();
            }
        }
    }

    /**
     * Closing reaches the bytes: the caller's credential box, and each provider's own copy of the
     * secret, are zero-filled on close for every adapter and every auth-header branch. The
     * closed-flag checks elsewhere cannot see a dropped wipe; this test reads the bytes.
     */
    @Test
    void providerCloseZeroesOwnedCopyForEveryKind() throws ReflectiveOperationException {
        record WipeCase(
                String name, ProviderProfile profile, Supplier<ProviderCredential> credential) {}
        ProviderProfile compat =
                ProviderProfile.of(
                        ProviderProfileParams.builder("wipe-compat", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("https://example.com")
                                .build());
        ProviderProfile azure =
                ProviderProfile.of(
                        ProviderProfileParams.builder("wipe-azure", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:11434")
                                .apiVersion("2024-10-21")
                                .deployment("wipe-deployment")
                                .build());
        ProviderProfile openai =
                ProviderProfile.of(
                        ProviderProfileParams.builder("wipe-openai", ProviderKind.OPENAI).build());
        ProviderProfile openrouter =
                ProviderProfile.of(
                        ProviderProfileParams.builder("wipe-or", ProviderKind.OPENROUTER).build());
        ProviderProfile gemini =
                ProviderProfile.of(
                        ProviderProfileParams.builder("wipe-gemini", ProviderKind.GEMINI).build());
        ProviderProfile anthropic =
                ProviderProfile.of(
                        ProviderProfileParams.builder("wipe-anthropic", ProviderKind.ANTHROPIC)
                                .build());
        String secret = "sk-wipe-canary-4711";
        List<WipeCase> cases =
                List.of(
                        new WipeCase(
                                "openai api_key",
                                openai,
                                () -> ProviderCredential.apiKey(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "openai_compatible api_key",
                                compat,
                                () -> ProviderCredential.apiKey(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "azure api-key",
                                azure,
                                () -> ProviderCredential.apiKey(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "openrouter api_key",
                                openrouter,
                                () -> ProviderCredential.apiKey(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "gemini api_key",
                                gemini,
                                () -> ProviderCredential.apiKey(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "gemini oauth_bearer",
                                gemini,
                                () -> ProviderCredential.oauthBearer(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "gemini gcp_adc",
                                gemini,
                                () ->
                                        ProviderCredential.gcpAdc(
                                                "demo-proj",
                                                "europe-west4",
                                                secret,
                                                SecretStorage.HEAP)),
                        new WipeCase(
                                "anthropic api_key",
                                anthropic,
                                () -> ProviderCredential.apiKey(secret, SecretStorage.HEAP)),
                        new WipeCase(
                                "anthropic oauth_bearer",
                                anthropic,
                                () -> ProviderCredential.oauthBearer(secret, SecretStorage.HEAP)));
        List<String> failures = new ArrayList<>();
        for (WipeCase c : cases) {
            ProviderCredential credential = c.credential().get();
            byte[] credentialBytes;
            Provider provider;
            try {
                credentialBytes =
                        heapBytes(
                                credential instanceof ProviderCredential.GcpAdc
                                        ? field(credential, "accessTokenSecret")
                                        : field(field(credential, "secret"), "secret"));
                provider = LlmProviders.create(c.profile(), credential);
            } finally {
                credential.close();
            }
            if (!allZero(credentialBytes)) {
                failures.add(c.name() + ": credential close must zero its bytes");
            }
            try {
                Object ownedCopy = field(field(provider, "authApplier"), "ownedSecret");
                byte[] ownedBytes = heapBytes(field(ownedCopy, "secret"));
                if (allZero(ownedBytes)) {
                    failures.add(c.name() + ": the provider's copy must hold the secret before close");
                }
                provider.close();
                if (!allZero(ownedBytes)) {
                    failures.add(c.name() + ": provider close must zero its own copy");
                }
            } finally {
                provider.close();
            }
        }
        assertEquals(List.of(), failures);
    }

    private static Object field(Object target, String name) throws ReflectiveOperationException {
        for (Class<?> type = target.getClass(); type != null; type = type.getSuperclass()) {
            for (Field f : type.getDeclaredFields()) {
                if (f.getName().equals(name)) {
                    f.setAccessible(true);
                    return Objects.requireNonNull(f.get(target), name);
                }
            }
        }
        throw new NoSuchFieldException(target.getClass().getName() + "." + name);
    }

    private static byte[] heapBytes(Object box) throws ReflectiveOperationException {
        assertInstanceOf(HeapSecretBox.class, box);
        return (byte[]) field(box, "bytes");
    }

    private static boolean allZero(byte[] bytes) {
        for (byte b : bytes) {
            if (b != 0) {
                return false;
            }
        }
        return true;
    }

    @Test
    void hardeningEgressRetryOptionsAndPathEncoding() {
        // 1. RFC 850 2-digit year parses cleanly to a 0 ms delay hint when in the past.
        Instant now = Instant.parse("2026-12-14T23:00:00Z");
        Optional<Duration> rfc850 =
                RetryPolicy.parseDelayHint(
                        Map.of("Retry-After", List.of("Sunday, 06-Nov-94 08:49:37 GMT")), now);
        assertEquals(Optional.of(Duration.ZERO), rfc850);

        // 2. SseChunkStream.close() clears pending chunks so subsequent next() returns empty.
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("loopback", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:1")
                                .build());
        try (HttpEgress egress = new HttpEgress(ClientOptions.DEFAULTS, profile, () -> null)) {
            HttpEgress.RawByteStream raw = new HttpEgress.RawByteStream();
            ChunkStream stream =
                    egress.openSseStream(
                            new HttpEgress.StreamHead(
                                    raw,
                                    HttpEgress.PermitGuard.none(),
                                    new SentSecrets(List.of()),
                                    null),
                            List.of(
                                    new StreamingChunk.ModelId("m1"),
                                    new StreamingChunk.TextDelta("buffered-after-close")),
                            CancellationToken.none(),
                            new HttpEgress.Translator() {
                                @Override
                                public List<StreamingChunk> translate(SseEvent event) {
                                    return List.of();
                                }

                                @Override
                                public TokenUsage usage() {
                                    return null;
                                }
                            });
            assertEquals(Optional.of(new StreamingChunk.ModelId("m1")), stream.next());
            stream.close();
            assertEquals(Optional.empty(), stream.next());
        }

        // 3. ClientOptions rejects non-positive timeouts and invalid OpenRouter headers.
        for (Runnable invalid :
                List.<Runnable>of(
                        () -> ClientOptions.builder().connectTimeout(Duration.ZERO).build(),
                        () -> ClientOptions.builder().connectTimeout(Duration.ofSeconds(-1)).build(),
                        () -> ClientOptions.builder().unaryDeadline(Duration.ZERO).build(),
                        () -> ClientOptions.builder().awaitingResponse(Duration.ZERO).build(),
                        () -> ClientOptions.builder().streamIdle(Duration.ofMillis(-5)).build(),
                        () -> RetryParams.builder().backoffBase(Duration.ofMillis(-1)).build(),
                        () -> RetryParams.builder().maxRetries(-1).build(),
                        () ->
                                ClientOptions.builder()
                                        .openrouterReferer("https://example.com\r\nX-Evil: 1")
                                        .build(),
                        () -> ClientOptions.builder().openrouterReferer("https://caf\u00e9.no").build(),
                        () -> ClientOptions.builder().openrouterTitle("Bad\nTitle").build(),
                        () -> ClientOptions.builder().openrouterTitle("   ").build())) {
            LlmProviderException ex = assertThrows(LlmProviderException.class, invalid::run);
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }

        // Zero retry backoff / zero retries remain valid.
        RateLimitRetry zeroRetry =
                new RateLimitRetry(
                        RetryParams.builder()
                                .backoffBase(Duration.ZERO)
                                .backoffCeiling(Duration.ZERO)
                                .maxRetryAfter(Duration.ZERO)
                                .maxRetries(0)
                                .build());
        ClientOptions.builder()
                .retryPolicy(zeroRetry)
                .openrouterReferer("https://example.com")
                .openrouterTitle("My App")
                .build();
        assertEquals(0, zeroRetry.params().maxRetries());

        // 4. Dot-segment path encoding prevents path traversal.
        assertEquals("%2E", AdapterSupport.encodePathSegment("."));
        assertEquals("%2E%2E", AdapterSupport.encodePathSegment(".."));
        assertEquals("gemini-3.8-flash", AdapterSupport.encodePathSegment("gemini-3.8-flash"));
    }

    @Test
    void safeHeadersAllowlistAndNonAscii() {
        Map<String, List<String>> raw =
                Map.of(
                        "Authorization", List.of("Bearer sk-secret"),
                        "X-API-Key", List.of("sk-secret"),
                        "X-Goog-Api-Key", List.of("sk-secret"),
                        "Cookie", List.of("session=secret"),
                        "Retry-After", List.of("5"),
                        "X-Request-Id", List.of("req_123"),
                        "Anthropic-Request-Id", List.of("areq_456"),
                        "X-RateLimit-Remaining", List.of("9"),
                        "Anthropic-RateLimit-Tokens-Reset", List.of("2026-12-14T23:00:00Z"),
                        "Request-Id", List.of("bad-\u00E9-val"));
        Map<String, String> safe = SafeHeaders.capture(raw);
        assertEquals(6, safe.size());
        assertEquals("5", safe.get("retry-after"));
        assertEquals("req_123", safe.get("x-request-id"));
        assertEquals("areq_456", safe.get("anthropic-request-id"));
        assertEquals("9", safe.get("x-ratelimit-remaining"));
        assertEquals("2026-12-14T23:00:00Z", safe.get("anthropic-ratelimit-tokens-reset"));
        assertEquals("<non-ascii>", safe.get("request-id"));
        assertFalse(safe.containsKey("authorization"));
        assertFalse(safe.containsKey("x-api-key"));
        assertFalse(safe.containsKey("x-goog-api-key"));
        assertFalse(safe.containsKey("cookie"));
    }

    @Test
    void cassetteRecordingAndReplayRoundtrip() throws Exception {
        Path root = TckServerGuard.repoRoot();
        try (TckServerGuard server = TckServerGuard.start(root);
                HttpClient http =
                        HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()) {
            HttpRequest beginReq =
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__tck/session"))
                            .header("content-type", "application/json")
                            .POST(
                                    HttpRequest.BodyPublishers.ofString(
                                            JsonCodec.stringify(
                                                    JsonValue.objectBuilder()
                                                            .put(
                                                                    "scenario_id",
                                                                    "wire/openai-chat/loopback-authless-unary")
                                                            .build())))
                            .build();
            HttpResponse<String> beginResp =
                    http.send(beginReq, HttpResponse.BodyHandlers.ofString());
            String baseUrl =
                    JsonCodec.parse(beginResp.body())
                            .asObject()
                            .orElseThrow()
                            .getString("base_url")
                            .orElseThrow();

            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "ollama-local", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(baseUrl)
                                    .build());

            LlmRequest req =
                    LlmRequest.builder(
                                    "qwen3-coder",
                                    List.of(Message.user("Hello local")),
                                    64)
                            .sampling(new Sampling(0.2, null, null))
                            .build();

            CancellationToken cancel = CancellationToken.create();
            LlmResponse liveResp;
            LlmCassette cassette;
            Embedder embedder;
            Transcriber transcriber;
            ImageGenerator imageGenerator;
            SpeechGenerator speechGenerator;
            try (RecordingProvider recorder =
                    new RecordingProvider(LlmProviders.create(profile, null))) {
                embedder = recorder.embedder().orElseThrow();
                transcriber = recorder.transcriber().orElseThrow();
                imageGenerator = recorder.imageGenerator().orElseThrow();
                speechGenerator = recorder.speechGenerator().orElseThrow();
                liveResp = recorder.chat().orElseThrow().dispatch(req, cancel);
                cassette = recorder.toCassette("local-echo");
            }

            // The recorder gives out those of the provider inside it, closed with it.
            EmbeddingRequest embedding = new EmbeddingRequest("m", List.of("hi"));
            LlmProviderException closed =
                    assertThrows(LlmProviderException.class, () -> embedder.embed(embedding));
            assertEquals("configuration", closed.error().kind());
            TranscriptionRequest recording =
                    new TranscriptionRequest("m", MediaSource.base64("audio/wav", "UklGRg=="));
            LlmProviderException closedToo =
                    assertThrows(
                            LlmProviderException.class, () -> transcriber.transcribe(recording));
            assertEquals("configuration", closedToo.error().kind());
            ImageRequest image = new ImageRequest("m", "a circle");
            LlmProviderException closedAsWell =
                    assertThrows(
                            LlmProviderException.class, () -> imageGenerator.generateImage(image));
            assertEquals("configuration", closedAsWell.error().kind());
            SpeechRequest speech = new SpeechRequest("m", "hello", SpeechFormat.WAV);
            LlmProviderException closedAlso =
                    assertThrows(
                            LlmProviderException.class,
                            () -> speechGenerator.generateSpeech(speech));
            assertEquals("configuration", closedAlso.error().kind());
            LlmProviderException closedStream =
                    assertThrows(
                            LlmProviderException.class,
                            () -> speechGenerator.generateSpeechStream(speech));
            assertEquals("configuration", closedStream.error().kind());

            // Round-trip cassette through JSON.
            LlmCassette reparsed = LlmCassette.fromJson(JsonCodec.parse(JsonCodec.stringify(cassette.toJson())));
            assertEquals(cassette, reparsed);

            try (ReplayProvider replayer =
                    ReplayProvider.fromCassette(ProviderKind.OPENAI_COMPATIBLE, reparsed)) {
                Chat replayed = replayer.chat().orElseThrow();
                LlmResponse replayResp = replayed.dispatch(req, cancel);
                assertEquals(liveResp, replayResp);

                // Exhausted FIFO queue fails closed with internal error.
                LlmProviderException miss =
                        assertThrows(
                                LlmProviderException.class, () -> replayed.dispatch(req, cancel));
                assertEquals("internal", miss.error().kind());
            }
        }
    }

    @Test
    void reviewRegressionsFailClosed() {
        // 1. Unknown fields on core request/sampling/profile structs fail closed.
        JsonValue misspelledSampling =
                JsonCodec.parse(
                        """
                        {
                          "model": "gpt-6.2-sol",
                          "messages": [{"role": "user", "content": [{"kind": "text", "text": "hi"}]}],
                          "max_tokens": 64,
                          "sampling": {"temprature": 0.2}
                        }
                        """);
        LlmProviderException unknownSampling =
                assertThrows(
                        LlmProviderException.class, () -> LlmRequest.fromJson(misspelledSampling));
        assertTrue(unknownSampling.getMessage().contains("unknown field"));

        Map<String, String> extraField = Map.of("id", "p1", "kind", "openai", "extra", "bad");
        ProfileException unknownProfile =
                assertThrows(ProfileException.class, () -> ProviderProfile.fromMap(extraField));
        assertInstanceOf(ProfileError.UnknownField.class, unknownProfile.error());

        // 2. Hostile Vertex project/location values must be rejected.
        assertThrows(
                LlmProviderException.class,
                () -> ProviderCredential.gcpAdc("my-proj", "attacker.example/x", "tok"));
        assertThrows(
                LlmProviderException.class,
                () -> ProviderCredential.gcpAdc("../evil", "us-central1", "tok"));
        assertThrows(
                LlmProviderException.class,
                () -> ProviderCredential.gcpAdc("UpperCase", "us-central1", "tok"));
        try (ProviderCredential.GcpAdc okAdc =
                ProviderCredential.gcpAdc("my-proj-1", "us-central1", "tok")) {
            assertEquals("my-proj-1", okAdc.project());
            assertEquals("us-central1", okAdc.location());
        }

        // 3. An SSE line of exactly the cap ending with CRLF passes; one byte more fails.
        SseParser parser = new SseParser();
        byte[] exact = new byte[SseParser.MAX_SSE_LINE_BYTES + 4];
        byte[] prefix = "data: ".getBytes(StandardCharsets.UTF_8);
        System.arraycopy(prefix, 0, exact, 0, prefix.length);
        Arrays.fill(exact, prefix.length, SseParser.MAX_SSE_LINE_BYTES, (byte) 'a');
        exact[SseParser.MAX_SSE_LINE_BYTES] = '\r';
        exact[SseParser.MAX_SSE_LINE_BYTES + 1] = '\n';
        exact[SseParser.MAX_SSE_LINE_BYTES + 2] = '\r';
        exact[SseParser.MAX_SSE_LINE_BYTES + 3] = '\n';
        List<SseEvent> events = parser.pushBytes(exact);
        assertEquals(1, events.size());
        assertEquals(SseParser.MAX_SSE_LINE_BYTES - 6, events.getFirst().data().length());

        SseParser parser2 = new SseParser();
        byte[] over = new byte[SseParser.MAX_SSE_LINE_BYTES + 3];
        System.arraycopy(prefix, 0, over, 0, prefix.length);
        Arrays.fill(over, prefix.length, SseParser.MAX_SSE_LINE_BYTES + 1, (byte) 'a');
        over[SseParser.MAX_SSE_LINE_BYTES + 1] = '\r';
        over[SseParser.MAX_SSE_LINE_BYTES + 2] = '\n';
        SseParseException sseErr =
                assertThrows(SseParseException.class, () -> parser2.pushBytes(over));
        assertEquals(SseParseError.LINE_TOO_LONG, sseErr.error());

        // 4. Conflicting canonical_model aliases on the same profile fail closed as AmbiguousProvider.
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("dup", ProviderKind.OPENAI)
                                .build());
        List<ModelSpec> catalog =
                List.of(
                        ModelSpec.fromJson(
                                JsonCodec.parse(
                                        """
                                        {
                                          "id": "m-one",
                                          "aliases": ["shared"],
                                          "provider": "openai",
                                          "display_name": "One",
                                          "context_window": 128000,
                                          "max_output": 4096,
                                          "capabilities": ["streaming"]
                                        }
                                        """)),
                        ModelSpec.fromJson(
                                JsonCodec.parse(
                                        """
                                        {
                                          "id": "m-two",
                                          "aliases": ["shared"],
                                          "provider": "openai",
                                          "display_name": "Two",
                                          "context_window": 128000,
                                          "max_output": 4096,
                                          "capabilities": ["streaming"]
                                        }
                                        """)));
        List<ProviderProfile> profiles = List.of(profile);
        ModelRouteException routeErr =
                assertThrows(
                        ModelRouteException.class,
                        () -> ModelRouter.resolveModelRoute("shared", catalog, profiles));
        assertInstanceOf(ModelRouteError.AmbiguousProvider.class, routeErr.error());

        // 5. Chat Completions fails closed on invalid block placement (e.g. tool_result in assistant).
        ProviderProfile localProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("local", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:11434")
                                .build());
        try (Provider compat = LlmProviders.create(localProfile, null)) {
            LlmRequest badReq =
                    LlmRequest.builder(
                                    "qwen",
                                    List.of(
                                            new Message(
                                                    Role.ASSISTANT,
                                                    List.of(
                                                            new ContentBlock.ToolResult(
                                                                    "c1", "out", false)))),
                                    32)
                            .build();
            CancellationToken none = CancellationToken.none();
            Chat chat = compat.chat().orElseThrow();
            LlmProviderException badBlock =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(badReq, none));
            assertInstanceOf(LlmProviderError.Configuration.class, badBlock.error());
        }

        // 6. IPv4-mapped IPv6 loopback [::ffff:127.0.0.1] must fail closed as InsecureBaseUrl.
        ProviderProfileParams mappedParams =
                ProviderProfileParams.builder("v4mapped", ProviderKind.OPENAI_COMPATIBLE)
                        .baseUrl("http://[::ffff:127.0.0.1]:8080")
                        .build();
        ProfileException mappedLoopback =
                assertThrows(ProfileException.class, () -> ProviderProfile.of(mappedParams));
        assertInstanceOf(ProfileError.InsecureBaseUrl.class, mappedLoopback.error());
    }

    @Test
    void closedVocabularyExhaustiveCanaries() {
        for (ProviderKind k : ProviderKind.values()) {
            int tag =
                    switch (k) {
                        case OPENAI -> 1;
                        case OPENAI_COMPATIBLE -> 2;
                        case GEMINI -> 3;
                        case ANTHROPIC -> 4;
                        case OPENROUTER -> 5;
                        case SYSTEM_ONE -> 6;
                    };
            assertTrue(tag > 0);
        }
        for (QuestionType t : QuestionType.values()) {
            int tag =
                    switch (t) {
                        case YES_NO -> 1;
                        case CHOICE -> 2;
                        case SCORE -> 3;
                    };
            assertTrue(tag > 0);
        }
        for (Question q :
                List.of(
                        Question.yesNo("a", "x"),
                        Question.choice("b", "x", "p", "q"),
                        Question.score("c", "x", "low", "high"))) {
            int tag =
                    switch (q) {
                        case Question.YesNo _ -> 1;
                        case Question.Choice _ -> 2;
                        case Question.Score _ -> 3;
                    };
            assertTrue(tag > 0);
        }
        List<StatePart> parts =
                List.of(
                        StatePart.text("x"),
                        StatePart.json(JsonValue.emptyObject()),
                        StatePart.image(MediaSource.url("https://example.com/a.png")));
        for (StatePart part : parts) {
            int tag =
                    switch (part) {
                        case StatePart.Text _ -> 1;
                        case StatePart.Json _ -> 2;
                        case StatePart.Image _ -> 3;
                    };
            assertTrue(tag > 0);
        }
        for (DecisionState state :
                List.of(
                        DecisionState.text("x"),
                        DecisionState.json(JsonValue.emptyObject()),
                        DecisionState.parts(parts))) {
            int tag =
                    switch (state) {
                        case DecisionState.Text _ -> 1;
                        case DecisionState.Json _ -> 2;
                        case DecisionState.Parts _ -> 3;
                    };
            assertTrue(tag > 0);
        }
        for (Answer a :
                List.<Answer>of(
                        new Answer.YesNo("a", null, null, JsonValue.emptyObject()),
                        new Answer.Choice("b", null, null, null, JsonValue.emptyObject()),
                        new Answer.Score("c", null, null, null, JsonValue.emptyObject()),
                        new Answer.Refused("d", JsonValue.emptyObject()))) {
            int tag =
                    switch (a) {
                        case Answer.YesNo _ -> 1;
                        case Answer.Choice _ -> 2;
                        case Answer.Score _ -> 3;
                        case Answer.Refused _ -> 4;
                    };
            assertTrue(tag > 0);
        }
        for (ChatCapability c : ChatCapability.values()) {
            int tag =
                    switch (c) {
                        case STREAMING -> 1;
                        case TOOL_USE -> 2;
                        case STRUCTURED_OUTPUTS -> 3;
                        case PROMPT_CACHING -> 5;
                        case WEB_SEARCH -> 6;
                        case WEB_FETCH -> 7;
                        case CODE_EXECUTION -> 8;
                        case FILE_SEARCH -> 9;
                        case MCP -> 10;
                        case TOOL_SEARCH -> 11;
                        case COMPUTER_USE -> 12;
                        case LATER_SYSTEM_MESSAGE -> 13;
                        case MULTIPLE_OPENING_SYSTEM_MESSAGES -> 14;
                    };
            assertTrue(tag > 0);
            assertEquals(c, ChatCapability.fromWireValue(c.wireValue()));
        }
        for (ReasoningField f : ReasoningField.values()) {
            int tag =
                    switch (f) {
                        case REASONING_CONTENT -> 1;
                        case REASONING -> 2;
                        case CONTENT -> 3;
                    };
            assertTrue(tag > 0);
        }
        for (ProviderAuthMode m : ProviderAuthMode.values()) {
            int tag =
                    switch (m) {
                        case UNSPECIFIED -> 1;
                        case API_KEY -> 2;
                        case OAUTH_BEARER -> 3;
                        case GCP_ADC -> 4;
                    };
            assertTrue(tag > 0);
        }
        for (UpstreamTimeoutPhase p : UpstreamTimeoutPhase.values()) {
            int tag =
                    switch (p) {
                        case REQUEST_DEADLINE -> 1;
                        case AWAITING_RESPONSE -> 2;
                        case STREAM_IDLE -> 3;
                    };
            assertTrue(tag > 0);
        }
        for (ReasoningEffort e : ReasoningEffort.values()) {
            int tag =
                    switch (e) {
                        case NONE -> 1;
                        case MINIMAL -> 2;
                        case LOW -> 3;
                        case MEDIUM -> 4;
                        case HIGH -> 5;
                        case XHIGH -> 6;
                        case MAX -> 7;
                    };
            assertTrue(tag > 0);
        }
        List<SafetyCategory> safety =
                List.of(
                        SafetyCategory.SAFETY,
                        SafetyCategory.RECITATION,
                        SafetyCategory.BLOCKLIST,
                        SafetyCategory.PROHIBITED_CONTENT,
                        SafetyCategory.SENSITIVE_PII,
                        SafetyCategory.CYBER,
                        SafetyCategory.BIO,
                        SafetyCategory.FRONTIER_LLM,
                        SafetyCategory.GENERAL_HARMS,
                        SafetyCategory.other("x"));
        for (SafetyCategory s : safety) {
            int tag =
                    switch (s) {
                        case SafetyCategory.Safety _ -> 1;
                        case SafetyCategory.Recitation _ -> 2;
                        case SafetyCategory.Blocklist _ -> 3;
                        case SafetyCategory.ProhibitedContent _ -> 4;
                        case SafetyCategory.SensitivePii _ -> 5;
                        case SafetyCategory.Cyber _ -> 6;
                        case SafetyCategory.Bio _ -> 7;
                        case SafetyCategory.FrontierLlm _ -> 8;
                        case SafetyCategory.GeneralHarms _ -> 9;
                        case SafetyCategory.Other _ -> 10;
                    };
            assertTrue(tag > 0);
        }
        List<FinishReason> reasons =
                List.of(
                        FinishReason.END_TURN,
                        FinishReason.MAX_TOKENS,
                        FinishReason.STOP_SEQUENCE,
                        FinishReason.TOOL_USE,
                        FinishReason.PAUSED,
                        FinishReason.MALFORMED_OUTPUT,
                        FinishReason.filtered(SafetyCategory.SAFETY));
        for (FinishReason fr : reasons) {
            int tag =
                    switch (fr) {
                        case FinishReason.EndTurn _ -> 1;
                        case FinishReason.MaxTokens _ -> 2;
                        case FinishReason.StopSequence _ -> 3;
                        case FinishReason.ToolUse _ -> 4;
                        case FinishReason.Filtered _ -> 5;
                        case FinishReason.Paused _ -> 6;
                        case FinishReason.MalformedOutput _ -> 7;
                    };
            assertTrue(tag > 0);
        }
        List<ContentBlock> blocks =
                List.of(
                        ContentBlock.text("a"),
                        ContentBlock.image(MediaSource.url("https://example.com/a.png")),
                        ContentBlock.document(MediaSource.base64("application/pdf", "JVBERg==")),
                        new ContentBlock.ToolUse("1", "n", JsonValue.emptyObject(), null),
                        new ContentBlock.ToolResult("1", "ok", false),
                        new ContentBlock.Thinking("t", null, null, null),
                        new ContentBlock.RedactedThinking("d"),
                        new ContentBlock.ProviderTool(
                                ProviderKind.ANTHROPIC, JsonValue.emptyObject()));
        for (ContentBlock b : blocks) {
            int tag =
                    switch (b) {
                        case ContentBlock.Text _ -> 1;
                        case ContentBlock.ToolUse _ -> 2;
                        case ContentBlock.ToolResult _ -> 3;
                        case ContentBlock.Thinking _ -> 4;
                        case ContentBlock.RedactedThinking _ -> 5;
                        case ContentBlock.Image _ -> 6;
                        case ContentBlock.Document _ -> 7;
                        case ContentBlock.ProviderTool _ -> 8;
                    };
            assertTrue(tag > 0);
        }
        for (ProviderTool tool :
                List.of(
                        ProviderTool.webSearch(),
                        ProviderTool.webFetch(),
                        ProviderTool.codeExecution(),
                        ProviderTool.fileSearch(List.of("store")),
                        ProviderTool.mcp(
                                List.of(new McpServer("docs", "https://mcp.example.com/mcp"))),
                        ProviderTool.toolSearch())) {
            int tag =
                    switch (tool) {
                        case ProviderTool.WebSearch _ -> 1;
                        case ProviderTool.WebFetch _ -> 2;
                        case ProviderTool.CodeExecution _ -> 3;
                        case ProviderTool.FileSearch _ -> 4;
                        case ProviderTool.Mcp _ -> 5;
                        case ProviderTool.ToolSearch _ -> 6;
                    };
            assertTrue(tag > 0);
        }
        List<AggregatorError> aggErrors =
                List.of(
                        new AggregatorError.OverlappingToolUseStart(),
                        new AggregatorError.UnstartedToolUseDelta(),
                        new AggregatorError.UnstartedToolUseSignature(),
                        new AggregatorError.UnstartedToolUseStop(),
                        new AggregatorError.InvalidToolArgs("x"),
                        new AggregatorError.MissingFinishReason(),
                        new AggregatorError.UnterminatedToolUse());
        for (AggregatorError ae : aggErrors) {
            assertFalse(ae.kind().isEmpty());
        }
        List<CoercionError> coercionErrors =
                List.of(
                        new CoercionError.NoToolUseBlock(),
                        new CoercionError.MalformedOutput(),
                        new CoercionError.ToolNameMismatch("a", "b"));
        for (CoercionError ce : coercionErrors) {
            assertFalse(ce.message().isEmpty());
        }
        List<StreamingChunk> chunks =
                List.of(
                        new StreamingChunk.TextDelta("a"),
                        StreamingChunk.TEXT_STOP,
                        new StreamingChunk.CitationChunk(
                                new Citation(
                                        "https://example.com",
                                        null,
                                        null,
                                        null,
                                        null,
                                        null,
                                        null,
                                        null,
                                        null)),
                        new StreamingChunk.ProviderTool(
                                ProviderKind.OPENAI, JsonValue.emptyObject()),
                        new StreamingChunk.ThinkingDelta("b"),
                        new StreamingChunk.TextSignature("s"),
                        new StreamingChunk.ThinkingSignature(ProviderKind.ANTHROPIC, "s"),
                        new StreamingChunk.ThinkingEncrypted(ProviderKind.OPENAI, "e"),
                        StreamingChunk.THINKING_STOP,
                        new StreamingChunk.RedactedThinking("r"),
                        new StreamingChunk.ToolUseStart("1", "n"),
                        new StreamingChunk.ToolUseDelta("{}"),
                        new StreamingChunk.ToolUseSignature("sig"),
                        StreamingChunk.TOOL_USE_STOP,
                        new StreamingChunk.MessageDelta(FinishReason.END_TURN, null, null),
                        new StreamingChunk.ModelId("m"),
                        new StreamingChunk.UpstreamRouteChunk(new UpstreamRoute("0.01", "id")));
        assertEquals(17, chunks.size());
    }

    @Test
    void nonFiniteOrNegativeSamplingIsRefusedAsConfiguration() {
        List<Runnable> invalid =
                List.of(
                        () -> new Sampling(Double.NaN, null, null),
                        () -> new Sampling(Double.POSITIVE_INFINITY, null, null),
                        () -> new Sampling(null, Double.NEGATIVE_INFINITY, null),
                        () -> new Sampling(null, Double.NaN, null),
                        () -> new Sampling(null, null, -1));
        for (Runnable build : invalid) {
            LlmProviderException ex = assertThrows(LlmProviderException.class, build::run);
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
        Sampling ok = new Sampling(0.7, 1.0, 0);
        assertEquals(0, ok.topK());
    }

    /**
     * The Azure deployment check strips Unicode White_Space at both edges only: each side of the
     * class (White_Space, and the look-alikes outside it) and of the edges (leading, trailing,
     * interior).
     */
    @Test
    void azureDeploymentStripsOnlyEdgeWhiteSpace() {
        List<String> refused =
                List.of(
                        ".",
                        "..",
                        " .",
                        ". ",
                        "\t..\n",
                        "\u3000.\u0085",
                        "\u2028..\u2029",
                        "\u00A0\u1680.\u202F\u205F",
                        "\u000B\u000C\r",
                        "\u00A0");
        List<String> accepted =
                List.of(
                        "a",
                        ". .",
                        ".\u3000.",
                        " a ",
                        "\u200B.",
                        ".\u200B",
                        "\uFEFF..",
                        "\u180E.",
                        ".\u001C",
                        "\u200B");
        for (String deployment : refused) {
            ProfileException ex =
                    assertThrows(
                            ProfileException.class,
                            () -> azureProfile(deployment),
                            () -> "refused: " + deployment.codePoints().boxed().toList());
            assertInstanceOf(ProfileError.InvalidAzureConfig.class, ex.error());
        }
        for (String deployment : accepted) {
            assertEquals(Optional.of(deployment), azureProfile(deployment).deployment());
        }
    }

    @Test
    void azureDeploymentWithALongInnerWhiteSpaceRunIsValidatedInLinearTime() {
        // A regex anchored at the end once retried from every position of an inner run: quadratic,
        // seconds on this length. One pass from each end takes milliseconds.
        String deployment = "a" + " ".repeat(100_000) + "a";
        assertTimeout(
                Duration.ofSeconds(1),
                () -> assertEquals(Optional.of(deployment), azureProfile(deployment).deployment()));
    }

    private static ProviderProfile azureProfile(String deployment) {
        return ProviderProfile.of(
                ProviderProfileParams.builder("azure-edge", ProviderKind.OPENAI_COMPATIBLE)
                        .baseUrl("https://example.openai.azure.com")
                        .apiVersion("2025-04-01-preview")
                        .deployment(deployment)
                        .build());
    }
}

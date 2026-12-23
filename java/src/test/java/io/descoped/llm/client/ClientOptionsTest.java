package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.egress.RateLimitRetry;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.egress.RetryBudgetParams;
import io.descoped.llm.client.egress.RetryParams;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.limiter.AimdParams;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.time.Duration;
import java.time.temporal.ChronoUnit;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;

/**
 * ClientOptions, retry policy and limiter validation (spec sections 6.1, 6.2.3, 6.2.6): unusable
 * parameters fail closed before any provider exists.
 */
class ClientOptionsTest {
    @Test
    void zeroOrNegativeTimeoutsAreRefused() {
        ClientOptions.Builder zeroConnect = ClientOptions.builder().connectTimeout(Duration.ZERO);
        assertThrows(LlmProviderException.class, zeroConnect::build);
        ClientOptions.Builder negativeDeadline =
                ClientOptions.builder().unaryDeadline(Duration.ofSeconds(-1));
        assertThrows(LlmProviderException.class, negativeDeadline::build);
        ClientOptions.Builder zeroAwaiting =
                ClientOptions.builder().awaitingResponse(Duration.ZERO);
        assertThrows(LlmProviderException.class, zeroAwaiting::build);
        ClientOptions.Builder zeroIdle = ClientOptions.builder().streamIdle(Duration.ZERO);
        assertThrows(LlmProviderException.class, zeroIdle::build);
    }

    @Test
    void theDefaultRetryPolicyIsRateLimitRetryAndNoLimiter() {
        assertInstanceOf(RateLimitRetry.class, ClientOptions.DEFAULTS.retryPolicy());
        assertNull(ClientOptions.DEFAULTS.limiter());
    }

    @Test
    void invalidRetryParametersAreRefusedWhenThePolicyIsBuilt() {
        List<Supplier<RetryParams.Builder>> invalid =
                List.of(
                        () -> RetryParams.builder().maxRetries(-1),
                        () -> RetryParams.builder().backoffBase(Duration.ofMillis(-1)),
                        () -> RetryParams.builder().backoffCeiling(Duration.ofMillis(-1)),
                        () -> RetryParams.builder().maxRetryAfter(Duration.ofSeconds(-1)),
                        () ->
                                RetryParams.builder()
                                        .backoffBase(Duration.ofSeconds(2))
                                        .backoffCeiling(Duration.ofSeconds(1)),
                        () -> RetryParams.builder().maxRetryAfter(ChronoUnit.FOREVER.getDuration()));
        for (Supplier<RetryParams.Builder> params : invalid) {
            RetryParams.Builder builder = params.get();
            LlmProviderException ex = assertThrows(LlmProviderException.class, builder::build);
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
        Duration negativeMaxElapsed = Duration.ofMillis(-1);
        LlmProviderException ex =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                new ResilientRetry(
                                        RetryParams.DEFAULTS,
                                        negativeMaxElapsed,
                                        RetryBudgetParams.DEFAULTS));
        assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        List<Supplier<RetryBudgetParams>> invalidBudgets =
                List.of(
                        () -> new RetryBudgetParams(-1, 5, 1),
                        () -> new RetryBudgetParams(500, -1, 1),
                        () -> new RetryBudgetParams(500, 5, -1));
        for (Supplier<RetryBudgetParams> budget : invalidBudgets) {
            LlmProviderException refused = assertThrows(LlmProviderException.class, budget::get);
            assertInstanceOf(LlmProviderError.Configuration.class, refused.error());
        }
    }

    @Test
    void theDefaultsMatchTheSpec() {
        assertEquals(Duration.ofSeconds(600), ClientOptions.DEFAULTS.unaryDeadline());
        assertEquals(64, AimdParams.DEFAULTS.initialLimit());
        assertEquals(new RetryBudgetParams(500, 5, 1), new ResilientRetry().budget());
        assertEquals(500, new ResilientRetry().budgetTokens());
    }

    @Test
    void invalidAimdParametersAreRefused() {
        List<Supplier<AimdParams.Builder>> invalid =
                List.of(
                        () -> AimdParams.builder().minLimit(0).initialLimit(1),
                        () -> AimdParams.builder().maxLimit(2).initialLimit(4),
                        () -> AimdParams.builder().decreaseFactor(Double.NaN),
                        () -> AimdParams.builder().hintedDecreaseFactor(1.0),
                        () -> AimdParams.builder().maxPause(Duration.ofMillis(-1)),
                        () -> AimdParams.builder().maxQueueWait(ChronoUnit.FOREVER.getDuration()));
        for (Supplier<AimdParams.Builder> params : invalid) {
            AimdParams.Builder builder = params.get();
            LlmProviderException ex = assertThrows(LlmProviderException.class, builder::build);
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
    }

    @Test
    void blankOrMultilineOpenRouterHeadersAreRefused() {
        for (String bad : new String[] {"", "   ", "a\nb", "café"}) {
            ClientOptions.Builder badReferer = ClientOptions.builder().openrouterReferer(bad);
            assertThrows(LlmProviderException.class, badReferer::build);
            ClientOptions.Builder badTitle = ClientOptions.builder().openrouterTitle(bad);
            assertThrows(LlmProviderException.class, badTitle::build);
        }
    }

    @Test
    void zeroBackoffAndRetriesAreAccepted() {
        RetryParams zero =
                RetryParams.builder()
                        .backoffBase(Duration.ZERO)
                        .backoffCeiling(Duration.ZERO)
                        .maxRetryAfter(Duration.ZERO)
                        .maxRetries(0)
                        .build();
        ClientOptions options =
                ClientOptions.builder()
                        .retryPolicy(new RateLimitRetry(zero))
                        .openrouterReferer("https://example.test/app")
                        .openrouterTitle("My App")
                        .build();
        assertEquals(0, zero.maxRetries());
        assertEquals(Duration.ZERO, zero.backoffCeiling());
        assertInstanceOf(RateLimitRetry.class, options.retryPolicy());
        assertEquals("https://example.test/app", options.openrouterReferer());
        assertEquals("My App", options.openrouterTitle());
    }

    @Test
    void durationsBeyondTheNanosecondRangeAreRefused() {
        List<BiFunction<ClientOptions.Builder, Duration, ClientOptions.Builder>> setters =
                List.of(
                        ClientOptions.Builder::connectTimeout,
                        ClientOptions.Builder::unaryDeadline,
                        ClientOptions.Builder::awaitingResponse,
                        ClientOptions.Builder::streamIdle);
        for (Duration value :
                List.of(Duration.ofSeconds(Long.MAX_VALUE), ChronoUnit.FOREVER.getDuration())) {
            for (var set : setters) {
                ClientOptions.Builder builder = set.apply(ClientOptions.builder(), value);
                LlmProviderException ex = assertThrows(LlmProviderException.class, builder::build);
                assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
            }
        }
        // The largest representable value is still accepted.
        ClientOptions.builder()
                .unaryDeadline(Duration.ofNanos(Long.MAX_VALUE))
                .streamIdle(Duration.ofNanos(Long.MAX_VALUE))
                .build();
    }

    /**
     * A server that takes the connection and never answers the TLS handshake: the connect timeout ends the
     * call, long before the deadline, as the phase of a unary call and of a stream (spec §6.1).
     */
    @Test
    void connectTimeoutEndsAStalledHandshake() throws Exception {
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();
        CancellationToken none = CancellationToken.none();
        try (ServerSocket server = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
                Provider provider =
                        LlmProviders.openaiCompatible(
                                "https://127.0.0.1:" + server.getLocalPort(),
                                "k",
                                ClientOptions.builder().connectTimeout(Duration.ofMillis(100)).build())) {
            Chat chat = provider.chat().orElseThrow();
            LlmProviderException unary =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request, none));
            LlmProviderException stream =
                    assertThrows(LlmProviderException.class, () -> chat.dispatchStream(request, none));
            assertEquals(new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.REQUEST_DEADLINE), unary.error());
            assertEquals(new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.AWAITING_RESPONSE), stream.error());
        }
    }

    /** What the chat of each kind advertises when the caller says nothing (spec §2.5). */
    @Test
    void everyKindAdvertisesItsOwnCapabilities() {
        assertAdvertises(ProviderKind.OPENAI, ProviderCredential.apiKey("k"),
                "prompt_caching web_search code_execution file_search mcp tool_search computer_use"
                        + " later_system_message");
        assertAdvertises(ProviderKind.OPENAI_COMPATIBLE, ProviderCredential.apiKey("k"), "later_system_message");
        assertAdvertises(ProviderKind.GEMINI, ProviderCredential.apiKey("k"),
                "prompt_caching web_search web_fetch code_execution file_search mcp computer_use");
        assertAdvertises(ProviderKind.GEMINI, ProviderCredential.gcpAdc("project", "global", "token"),
                "prompt_caching web_search web_fetch code_execution file_search computer_use");
        assertAdvertises(ProviderKind.ANTHROPIC, ProviderCredential.apiKey("k"),
                "prompt_caching web_search web_fetch code_execution mcp tool_search computer_use"
                        + " later_system_message");
        assertAdvertises(ProviderKind.OPENROUTER, ProviderCredential.apiKey("k"),
                "web_search web_fetch later_system_message");
    }

    /** Every chat advertises the first four, and {@code more} beside them. */
    private static void assertAdvertises(ProviderKind kind, ProviderCredential credential, String more) {
        ProviderProfileParams.Builder params = ProviderProfileParams.builder("p", kind);
        if (kind == ProviderKind.OPENAI_COMPATIBLE) {
            params.baseUrl("http://127.0.0.1:1");
        }
        try (credential;
                Provider provider = LlmProviders.create(ProviderProfile.of(params.build()), credential)) {
            Set<String> expected = new TreeSet<>(
                    List.of("streaming", "tool_use", "structured_outputs", "multiple_opening_system_messages"));
            expected.addAll(List.of(more.split(" ")));
            Set<String> got = new TreeSet<>();
            provider.chat()
                    .orElseThrow()
                    .capabilities()
                    .forEach(capability -> got.add(capability.wireValue()));
            assertEquals(expected, got, kind + " with " + credential.authMode());
        }
    }

    /** The refusal of a plain http:// address names the address as the caller wrote it (spec §2.3). */
    @Test
    void anInsecureBaseUrlIsNamedInItsError() {
        String url = "http://Models.example.com/v1/";
        ProviderProfileParams params =
                ProviderProfileParams.builder("p", ProviderKind.OPENAI_COMPATIBLE).baseUrl(url).build();
        ProfileException error =
                assertThrows(ProfileException.class, () -> ProviderProfile.of(params));
        assertEquals(new ProfileError.InsecureBaseUrl(url), error.error());
    }

    /** A refused key of provider_options is named, never its value (spec §7). */
    @Test
    void aRefusedProviderOptionIsNamedWithoutItsValue() {
        LlmRequest request =
                LlmRequest.builder("m", List.of(Message.user("hi")), 16)
                        .providerOptions(
                                (JsonValue.JsonObject)
                                        JsonCodec.parse("{\"messages\": [{\"content\": \"s3cret\"}]}"))
                        .build();
        try (Provider provider = LlmProviders.openaiCompatible("http://127.0.0.1:1")) {
            Chat chat = provider.chat().orElseThrow();
            LlmProviderException refused =
                    assertThrows(
                            LlmProviderException.class,
                            () -> chat.dispatch(request, CancellationToken.none()));
            assertInstanceOf(LlmProviderError.Configuration.class, refused.error());
            assertTrue(refused.toString().contains("messages"), refused.toString());
            assertFalse(refused.toString().contains("s3cret"), refused.toString());
        }
    }
}

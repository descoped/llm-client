package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.egress.RateLimitRetry;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.egress.RetryBudgetParams;
import io.descoped.llm.client.egress.RetryParams;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.limiter.AimdParams;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.time.Duration;
import java.time.temporal.ChronoUnit;
import java.util.List;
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
}

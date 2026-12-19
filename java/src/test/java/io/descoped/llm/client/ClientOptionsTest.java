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
import io.descoped.llm.client.limiter.AimdParams;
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
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().connectTimeout(Duration.ZERO).build());
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().unaryDeadline(Duration.ofSeconds(-1)).build());
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().awaitingResponse(Duration.ZERO).build());
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().streamIdle(Duration.ZERO).build());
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
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> params.get().build());
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
        LlmProviderException ex =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                new ResilientRetry(
                                        RetryParams.DEFAULTS,
                                        Duration.ofMillis(-1),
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
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> params.get().build());
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
        }
    }

    @Test
    void blankOrMultilineOpenRouterHeadersAreRefused() {
        for (String bad : new String[] {"", "   ", "a\nb", "café"}) {
            assertThrows(
                    LlmProviderException.class,
                    () -> ClientOptions.builder().openrouterReferer(bad).build());
            assertThrows(
                    LlmProviderException.class,
                    () -> ClientOptions.builder().openrouterTitle(bad).build());
        }
    }

    @Test
    void zeroBackoffAndRetriesAreAccepted() {
        ClientOptions.builder()
                .retryPolicy(
                        new RateLimitRetry(
                                RetryParams.builder()
                                        .backoffBase(Duration.ZERO)
                                        .backoffCeiling(Duration.ZERO)
                                        .maxRetryAfter(Duration.ZERO)
                                        .maxRetries(0)
                                        .build()))
                .openrouterReferer("https://example.test/app")
                .openrouterTitle("My App")
                .build();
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
                LlmProviderException ex =
                        assertThrows(
                                LlmProviderException.class,
                                () -> set.apply(ClientOptions.builder(), value).build());
                assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
            }
        }
        // The largest representable value is still accepted.
        ClientOptions.builder()
                .unaryDeadline(Duration.ofNanos(Long.MAX_VALUE))
                .streamIdle(Duration.ofNanos(Long.MAX_VALUE))
                .build();
    }
}

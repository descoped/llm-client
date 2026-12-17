package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import java.time.Duration;
import java.time.temporal.ChronoUnit;
import java.util.List;
import java.util.function.BiFunction;
import org.junit.jupiter.api.Test;

/** ClientOptions validation (spec section 6.1): unusable options fail closed before any provider exists. */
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
    void negativeBackoffAndRetriesAreRefused() {
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().retryBackoffBase(Duration.ofMillis(-1)).build());
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().retryBackoffCeiling(Duration.ofMillis(-1)).build());
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().maxRetryAfter(Duration.ofSeconds(-1)).build());
        assertThrows(
                LlmProviderException.class,
                () -> ClientOptions.builder().maxRateLimitRetries(-1).build());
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
                .retryBackoffBase(Duration.ZERO)
                .maxRateLimitRetries(0)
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
                        ClientOptions.Builder::streamIdle,
                        ClientOptions.Builder::retryBackoffBase,
                        ClientOptions.Builder::retryBackoffCeiling,
                        ClientOptions.Builder::maxRetryAfter);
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

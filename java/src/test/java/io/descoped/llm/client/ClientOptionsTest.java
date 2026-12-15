package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderException;
import java.time.Duration;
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
}

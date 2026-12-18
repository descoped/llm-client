package io.descoped.llm.client.egress;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.observer.Operation;
import java.time.Duration;
import java.util.Objects;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/**
 * What a {@link RetryPolicy} sees of one failed attempt ({@code spec/v0.1.md} §6.2.2).
 *
 * @param operation the provider method invoked
 * @param provider the profile id
 * @param providerKind the provider's wire kind
 * @param model the requested model, or {@code null} for {@code listModels}
 * @param attempt the 1-based number of the attempt that failed
 * @param elapsed the time since the call started, waits included (spec {@code elapsed_ms})
 * @param error exactly what the call returns if the policy stops
 * @param retryAfter the attempt's delay hint (§6.2.4), uncapped, in whole milliseconds, or {@code
 *     null} when there is none
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record RetryContext(
        Operation operation,
        String provider,
        ProviderKind providerKind,
        @Nullable String model,
        int attempt,
        Duration elapsed,
        LlmProviderError error,
        @Nullable Duration retryAfter) {

    /** Compact constructor checking the required components. */
    public RetryContext {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(providerKind, "providerKind");
        Objects.requireNonNull(elapsed, "elapsed");
        Objects.requireNonNull(error, "error");
    }

    /**
     * Returns the optional delay hint.
     *
     * @return the delay hint, or empty when there is none
     */
    public Optional<Duration> retryAfterOpt() {
        return Optional.ofNullable(retryAfter);
    }
}

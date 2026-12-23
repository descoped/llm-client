package io.descoped.llm.client.limiter;

import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.LlmProviderError;
import java.time.Duration;
import java.util.Map;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * How an admitted attempt ended ({@code spec/v0.3.md} §6.2.5). A stream closed before it ended is
 * released with {@code error} {@link LlmProviderError.Cancelled} and the {@code 2xx} status it
 * started with.
 *
 * @param httpStatus the response status, or {@code null} when no response head arrived
 * @param error what the attempt failed with, or {@code null} when it succeeded
 * @param retryAfter the delay hint (§6.2.4) in whole milliseconds, or {@code null}
 * @param safeHeaders the response headers filtered through §6.3; empty without a response
 * @param usage the usage stated in the attempt's {@code 2xx} answer, with or without an error, read
 *     as that of {@link io.descoped.llm.client.observer.CallEndEvent} is; {@code null} when it
 *     stated none
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record AttemptOutcome(
        @Nullable Integer httpStatus,
        @Nullable LlmProviderError error,
        @Nullable Duration retryAfter,
        Map<String, String> safeHeaders,
        @Nullable TokenUsage usage) {

    /** Compact constructor defensively copying the headers. */
    public AttemptOutcome {
        safeHeaders = Map.copyOf(Objects.requireNonNull(safeHeaders, "safeHeaders"));
    }

    /**
     * An outcome with only a status, an error and a delay hint: no headers and no usage.
     *
     * @param httpStatus the response status, or {@code null}
     * @param error the error, or {@code null}
     * @param retryAfter the delay hint, or {@code null}
     * @return the outcome
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static AttemptOutcome of(
            @Nullable Integer httpStatus,
            @Nullable LlmProviderError error,
            @Nullable Duration retryAfter) {
        return new AttemptOutcome(httpStatus, error, retryAfter, Map.of(), null);
    }
}

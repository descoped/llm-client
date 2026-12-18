package io.descoped.llm.client.egress;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.RateLimitReason;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Decides whether a failed attempt is tried again and after how long ({@code spec/v0.1.md}
 * §6.2.2). It sees only typed, vendor-neutral data: the adapter has already read the vendor's error
 * and delay hint.
 *
 * <p>{@link #decide} is synchronous, must not block, and is called concurrently from many calls. If
 * it throws, the egress contains the fault and treats the decision as {@link RetryDecision.Stop}: the
 * call returns the attempt's own error. A {@link RetryDecision.Retry} whose delay is negative or not
 * a whole number of milliseconds ends the call with {@code LlmProviderError.Internal}.
 *
 * <p>llm-client ships {@link RateLimitRetry} (the default), {@link ResilientRetry} and {@link
 * NoRetry}; a caller may pass its own through {@code ClientOptions.retryPolicy}.
 */
@FunctionalInterface
public interface RetryPolicy {

    /**
     * Decides what follows one failed attempt.
     *
     * @param context the failed attempt
     * @return {@link RetryDecision.Stop} or {@link RetryDecision.Retry}
     */
    RetryDecision decide(RetryContext context);

    /**
     * The delay hint of a non-{@code 2xx} response ({@code spec/v0.1.md} §6.2.4), uncapped and in
     * whole milliseconds. A valid {@code retry-after-ms} (unsigned integer milliseconds) wins over
     * {@code Retry-After} (unsigned integer delta-seconds, or an RFC 9110 HTTP-date, where a date in
     * the past is a {@code 0 ms} hint). Values are trimmed of ASCII space and horizontal tab only;
     * an integer beyond 64 bits saturates. Anything else is no hint. Header names match
     * case-insensitively; the first value of a header is read.
     *
     * @param headers the response headers
     * @param now the current wall-clock time, from which an HTTP-date counts
     * @return the hint, or empty when there is none
     */
    static Optional<Duration> parseDelayHint(Map<String, List<String>> headers, Instant now) {
        return DelayHints.parse(headers, now);
    }

    /**
     * The {@code reason} of a {@code 429} ({@code spec/v0.1.md} §6.2.4): {@link
     * RateLimitReason#QUOTA} when the error body says the account's credit, spend or billing limit
     * is reached, else {@link RateLimitReason#RATE}. A body that is not JSON, or lacks the vendor's
     * field, gives {@code RATE}.
     *
     * @param kind the provider's wire kind
     * @param body the {@code 429}'s error body
     * @return the reason
     */
    static RateLimitReason rateLimitReason(ProviderKind kind, byte[] body) {
        return DelayHints.rateLimitReason(kind, body);
    }
}

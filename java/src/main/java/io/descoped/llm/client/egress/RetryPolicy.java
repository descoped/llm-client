package io.descoped.llm.client.egress;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.limiter.CallInfo;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Decides whether a failed attempt is tried again and after how long ({@code spec/v0.3.md}
 * §6.2.2). It sees only typed, vendor-neutral data: the adapter has already read the vendor's error
 * and delay hint.
 *
 * <p>{@link #decide} and {@link #onSuccess} are synchronous, must not block, and are called
 * concurrently from many calls. If {@code decide} throws, the egress contains the fault and treats
 * the decision as {@link RetryDecision.Stop}: the call returns the attempt's own error. If {@code
 * onSuccess} throws, the egress contains the fault and ignores it. A {@link RetryDecision.Retry} whose delay is negative or not
 * a whole number of milliseconds ends the call with {@code LlmProviderError.Internal}.
 *
 * <p>An answer whose {@code x-should-retry} header is {@code false} ends the call without asking the
 * policy ({@code spec/v0.3.md} §6.2.1).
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
     * Called once for each attempt that gets a {@code 2xx} response head, whatever follows it, so a
     * policy can keep state across calls, such as {@link ResilientRetry}'s retry budget ({@code
     * spec/v0.3.md} §6.2.2). The default does nothing.
     *
     * @param info the call the successful attempt belongs to
     */
    default void onSuccess(CallInfo info) {}

    /**
     * The delay hint of a non-{@code 2xx} response ({@code spec/v0.3.md} §6.2.4), uncapped and in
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
     * The {@code reason} of a {@code 429} ({@code spec/v0.3.md} §6.2.4): {@link
     * RateLimitReason#QUOTA} when the error body says the account's credit, spend or billing limit
     * is reached, else {@link RateLimitReason#RATE}. For Gemini that is a {@code QuotaFailure}
     * violation whose {@code quotaId} contains {@code PerDay} or whose {@code quotaValue} is the
     * string {@code "0"}. A body that is not JSON, or lacks the vendor's field, gives {@code RATE};
     * the message text is never matched.
     *
     * @param kind the provider's wire kind
     * @param body the {@code 429}'s error body
     * @return the reason
     */
    static RateLimitReason rateLimitReason(ProviderKind kind, byte[] body) {
        return DelayHints.rateLimitReason(kind, body);
    }

    /**
     * The delay hint a {@code 429}'s body gives when its headers give none ({@code spec/v0.3.md}
     * §6.2.4): a Gemini {@code RetryInfo.retryDelay} on a rate limit, the first such entry of {@code
     * error.details[]}. It is a protobuf JSON duration (ASCII digits for whole seconds, optionally
     * {@code .} and one to nine digits, then {@code s}; at most {@code 315576000000} seconds),
     * rounded up to whole milliseconds; any other form is no hint. For OpenRouter it is the time
     * until its per-minute limit resets (free models, new accounts). Every other vendor, and a
     * Gemini quota ({@link #rateLimitReason} {@link RateLimitReason#QUOTA}), gives none.
     *
     * @param kind the provider's wire kind
     * @param body the {@code 429}'s error body
     * @param now the current time, for a hint given as a point in time
     * @return the hint, or empty when there is none
     */
    static Optional<Duration> bodyDelayHint(ProviderKind kind, byte[] body, Instant now) {
        return DelayHints.bodyDelayHint(kind, body, now);
    }
}

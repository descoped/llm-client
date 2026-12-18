package io.descoped.llm.client.egress;

import java.time.Duration;
import java.util.Objects;

/**
 * A retry policy for transient faults ({@code spec/v0.1.md} §6.2.3): retries {@code rate_limited}
 * with reason {@code rate}, {@code transient} and {@code http}, all before any {@code 2xx} head, as
 * {@link RateLimitRetry} does, and stops when the next wait would take the call past {@link
 * #maxElapsed()}. It does not retry {@code upstream_timeout}: a timeout's length is the caller's
 * choice.
 */
public final class ResilientRetry implements RetryPolicy {
    /** Default bound on the call's elapsed time with the next wait (120 s). */
    public static final Duration DEFAULT_MAX_ELAPSED = Duration.ofSeconds(120);

    private final RetryParams params;
    private final Duration maxElapsed;

    /** Creates the policy with {@link RetryParams#DEFAULTS} and {@link #DEFAULT_MAX_ELAPSED}. */
    public ResilientRetry() {
        this(RetryParams.DEFAULTS, DEFAULT_MAX_ELAPSED);
    }

    /**
     * Creates the policy with validated parameters.
     *
     * @param params the shared retry parameters
     * @param maxElapsed bound on the call's elapsed time with the next wait; finite and
     *     non-negative
     * @throws io.descoped.llm.client.error.LlmProviderException with {@code configuration} when
     *     {@code maxElapsed} is negative or unbounded
     */
    public ResilientRetry(RetryParams params, Duration maxElapsed) {
        this.params = Objects.requireNonNull(params, "params");
        this.maxElapsed = Objects.requireNonNull(maxElapsed, "maxElapsed");
        RetryParams.requireFiniteNonNegative(maxElapsed, "ResilientRetry.maxElapsed");
    }

    /**
     * Returns the shared retry parameters.
     *
     * @return parameters
     */
    public RetryParams params() {
        return params;
    }

    /**
     * Returns the bound on the call's elapsed time with the next wait.
     *
     * @return max elapsed
     */
    public Duration maxElapsed() {
        return maxElapsed;
    }

    @Override
    public RetryDecision decide(RetryContext context) {
        if (!RetryParams.retries(context.error(), true)) {
            return RetryDecision.stop();
        }
        RetryDecision decision = params.delay(context).orElse(RetryDecision.STOP);
        return switch (decision) {
            case RetryDecision.Stop stop -> stop;
            case RetryDecision.Retry(var delay, _) ->
                    saturatingMillis(context.elapsed()) + saturatingMillis(delay)
                                    > saturatingMillis(maxElapsed)
                            ? RetryDecision.stop()
                            : decision;
        };
    }

    /** Whole milliseconds, saturating; a negative duration counts as zero. */
    private static long saturatingMillis(Duration d) {
        if (d.isNegative()) {
            return 0L;
        }
        try {
            return d.toMillis();
        } catch (ArithmeticException overflow) {
            return Long.MAX_VALUE / 2;
        }
    }

    @Override
    public String toString() {
        return "ResilientRetry[params=" + params + ", maxElapsed=" + maxElapsed + "]";
    }
}

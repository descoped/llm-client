package io.descoped.llm.client.egress;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.observer.RetrySource;
import java.time.Duration;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.DoubleSupplier;

/**
 * The parameters both shipped retrying policies share ({@code spec/v0.1.md} §6.2.3). Every duration
 * is finite and non-negative, {@code backoffCeiling >= backoffBase}, and {@code maxRetries >= 0};
 * otherwise construction fails with {@link LlmProviderError.Configuration}.
 *
 * @param maxRetries retries after the first attempt: {@code 6} makes at most 7 attempts, {@code 0}
 *     exactly one
 * @param backoffBase the first backoff cap
 * @param backoffCeiling the largest backoff cap
 * @param maxRetryAfter the longest delay hint to wait for; a longer one stops the call at once
 * @param random returns a number in {@code [0, 1)}; a parameter so that tests can fix it
 */
public record RetryParams(
        int maxRetries,
        Duration backoffBase,
        Duration backoffCeiling,
        Duration maxRetryAfter,
        DoubleSupplier random) {

    /** Default retries after the first attempt (6, so at most 7 attempts). */
    public static final int DEFAULT_MAX_RETRIES = 6;
    /** Default first backoff cap (500 ms). */
    public static final Duration DEFAULT_BACKOFF_BASE = Duration.ofMillis(500);
    /** Default largest backoff cap (8 s). */
    public static final Duration DEFAULT_BACKOFF_CEILING = Duration.ofSeconds(8);
    /** Default longest delay hint to wait for (60 s). */
    public static final Duration DEFAULT_MAX_RETRY_AFTER = Duration.ofSeconds(60);

    /** The largest duration the egress can arm: it counts time in {@code long} nanoseconds. */
    private static final Duration MAX_DURATION = Duration.ofNanos(Long.MAX_VALUE);

    /** The defaults, drawing {@code r} from {@link ThreadLocalRandom}. */
    public static final RetryParams DEFAULTS = builder().build();

    /** Compact constructor validating every parameter fail-closed. */
    public RetryParams {
        Objects.requireNonNull(backoffBase, "backoffBase");
        Objects.requireNonNull(backoffCeiling, "backoffCeiling");
        Objects.requireNonNull(maxRetryAfter, "maxRetryAfter");
        Objects.requireNonNull(random, "random");
        if (maxRetries < 0) {
            throw new LlmProviderError.Configuration("RetryParams.maxRetries must be >= 0")
                    .toException();
        }
        requireFiniteNonNegative(backoffBase, "RetryParams.backoffBase");
        requireFiniteNonNegative(backoffCeiling, "RetryParams.backoffCeiling");
        requireFiniteNonNegative(maxRetryAfter, "RetryParams.maxRetryAfter");
        if (backoffCeiling.compareTo(backoffBase) < 0) {
            throw new LlmProviderError.Configuration(
                            "RetryParams.backoffCeiling must not be below backoffBase")
                    .toException();
        }
    }

    /**
     * Refuses a negative or unbounded duration with {@link LlmProviderError.Configuration}.
     *
     * @param d the duration
     * @param name its name in the refusal
     */
    static void requireFiniteNonNegative(Duration d, String name) {
        if (d.isNegative()) {
            throw new LlmProviderError.Configuration(name + " must not be negative").toException();
        }
        if (d.compareTo(MAX_DURATION) > 0) {
            throw new LlmProviderError.Configuration(
                            name + " must be finite (at most " + MAX_DURATION + ")")
                    .toException();
        }
    }

    /**
     * Returns a builder initialized with the defaults.
     *
     * @return new builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Steps 2 and 3 of §6.2.3: the attempt budget, then the delay (the hint, or equal-jitter
     * backoff). Empty when the budget is spent or the hint is longer than {@code maxRetryAfter}.
     */
    Optional<RetryDecision> delay(RetryContext context) {
        if (context.attempt() > maxRetries) {
            return Optional.empty();
        }
        Duration hint = context.retryAfter();
        if (hint != null) {
            return hint.compareTo(maxRetryAfter) > 0
                    ? Optional.empty()
                    : Optional.of(RetryDecision.retry(hint, RetrySource.RETRY_AFTER));
        }
        return Optional.of(RetryDecision.retry(equalJitter(context.attempt()), RetrySource.BACKOFF));
    }

    /** {@code cap = min(base * 2^(attempt - 1), ceiling)}, {@code delay = floor(cap / 2 + r * cap / 2)}. */
    private Duration equalJitter(int attempt) {
        double baseMs = backoffBase.toNanos() / 1_000_000.0;
        double ceilingMs = backoffCeiling.toNanos() / 1_000_000.0;
        int exponent = Math.min(Math.max(attempt - 1, 0), 1023);
        double cap = baseMs == 0.0 ? 0.0 : Math.min(baseMs * Math.pow(2.0, exponent), ceilingMs);
        double r = random.getAsDouble();
        if (!(r >= 0.0 && r < 1.0)) {
            r = 0.0;
        }
        return Duration.ofMillis((long) Math.floor(cap / 2.0 + r * cap / 2.0));
    }

    /**
     * Whether a shipped retrying policy retries this error: {@code rate_limited} with reason {@code
     * rate} always; {@code transient} and {@code http} only when {@code resilient}.
     */
    static boolean retries(LlmProviderError error, boolean resilient) {
        return switch (error) {
            case LlmProviderError.RateLimited(var reason, _) ->
                    switch (reason) {
                        case RATE -> true;
                        case QUOTA, LIMITER -> false;
                    };
            case LlmProviderError.Transient _, LlmProviderError.Http _ -> resilient;
            case LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.UpstreamTimeout _,
                    LlmProviderError.Status _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Internal _ ->
                    false;
        };
    }

    /** Fluent builder for {@link RetryParams}, starting from the defaults. */
    public static final class Builder {
        private int maxRetries = DEFAULT_MAX_RETRIES;
        private Duration backoffBase = DEFAULT_BACKOFF_BASE;
        private Duration backoffCeiling = DEFAULT_BACKOFF_CEILING;
        private Duration maxRetryAfter = DEFAULT_MAX_RETRY_AFTER;
        private DoubleSupplier random = () -> ThreadLocalRandom.current().nextDouble();

        private Builder() {}

        /**
         * Sets the retries after the first attempt.
         *
         * @param maxRetries retries, {@code >= 0}
         * @return this builder
         */
        public Builder maxRetries(int maxRetries) {
            this.maxRetries = maxRetries;
            return this;
        }

        /**
         * Sets the first backoff cap.
         *
         * @param backoffBase backoff base
         * @return this builder
         */
        public Builder backoffBase(Duration backoffBase) {
            this.backoffBase = Objects.requireNonNull(backoffBase, "backoffBase");
            return this;
        }

        /**
         * Sets the largest backoff cap.
         *
         * @param backoffCeiling backoff ceiling
         * @return this builder
         */
        public Builder backoffCeiling(Duration backoffCeiling) {
            this.backoffCeiling = Objects.requireNonNull(backoffCeiling, "backoffCeiling");
            return this;
        }

        /**
         * Sets the longest delay hint to wait for; a longer one stops the call at once.
         *
         * @param maxRetryAfter longest delay hint
         * @return this builder
         */
        public Builder maxRetryAfter(Duration maxRetryAfter) {
            this.maxRetryAfter = Objects.requireNonNull(maxRetryAfter, "maxRetryAfter");
            return this;
        }

        /**
         * Sets the source of {@code r} in {@code [0, 1)}; a value outside it counts as {@code 0}.
         *
         * @param random random source
         * @return this builder
         */
        public Builder random(DoubleSupplier random) {
            this.random = Objects.requireNonNull(random, "random");
            return this;
        }

        /**
         * Builds the validated parameters.
         *
         * @return parameters
         * @throws io.descoped.llm.client.error.LlmProviderException with {@link
         *     LlmProviderError.Configuration} when a parameter breaks its rule
         */
        public RetryParams build() {
            return new RetryParams(maxRetries, backoffBase, backoffCeiling, maxRetryAfter, random);
        }
    }
}

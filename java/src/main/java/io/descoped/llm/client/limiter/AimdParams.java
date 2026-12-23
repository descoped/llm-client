package io.descoped.llm.client.limiter;

import io.descoped.llm.client.error.LlmProviderError;
import java.time.Duration;
import java.util.Objects;

/**
 * The parameters of {@link AimdCore} and {@link AimdLimiter} ({@code spec/v0.3.md} §6.2.6).
 * Construction with a parameter outside its rule fails with {@link LlmProviderError.Configuration}.
 *
 * @param key what the limits are kept per
 * @param initialLimit each key's starting limit; {@code minLimit <= initialLimit <= maxLimit}
 * @param minLimit the lowest limit; {@code >= 1}
 * @param maxLimit the highest limit; {@code >= minLimit}
 * @param decreaseFactor applied to a busy answer without a delay hint; in {@code (0, 1)}
 * @param hintedDecreaseFactor applied to a busy answer with a delay hint; in {@code (0, 1)}
 * @param maxPause caps the pause a delay hint sets; finite and non-negative
 * @param maxQueueWait the longest an attempt waits for admission; finite and non-negative
 */
public record AimdParams(
        AimdKey key,
        int initialLimit,
        int minLimit,
        int maxLimit,
        double decreaseFactor,
        double hintedDecreaseFactor,
        Duration maxPause,
        Duration maxQueueWait) {

    /** Default lowest limit (2). */
    public static final int DEFAULT_MIN_LIMIT = 2;
    /** Default highest limit (64). */
    public static final int DEFAULT_MAX_LIMIT = 64;
    /**
     * Default starting limit ({@link #DEFAULT_MAX_LIMIT}, 64): the limit stays open until a vendor
     * says it is busy. It does not follow a {@code maxLimit} the caller sets.
     */
    public static final int DEFAULT_INITIAL_LIMIT = DEFAULT_MAX_LIMIT;
    /** Default factor for a busy answer without a delay hint (0.7). */
    public static final double DEFAULT_DECREASE_FACTOR = 0.7;
    /** Default factor for a busy answer with a delay hint (0.5). */
    public static final double DEFAULT_HINTED_DECREASE_FACTOR = 0.5;
    /** Default cap of a pause (60 s). */
    public static final Duration DEFAULT_MAX_PAUSE = Duration.ofSeconds(60);
    /** Default longest wait for admission (60 s). */
    public static final Duration DEFAULT_MAX_QUEUE_WAIT = Duration.ofSeconds(60);

    /** The largest duration the limiter can arm: it counts time in {@code long} nanoseconds. */
    private static final Duration MAX_DURATION = Duration.ofNanos(Long.MAX_VALUE);

    // The names of the two durations, as the messages of a refusal give them.
    private static final String MAX_PAUSE = "maxPause";
    private static final String MAX_QUEUE_WAIT = "maxQueueWait";

    /** The defaults. */
    public static final AimdParams DEFAULTS = builder().build();

    /** Compact constructor validating every parameter fail-closed. */
    public AimdParams {
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(maxPause, MAX_PAUSE);
        Objects.requireNonNull(maxQueueWait, MAX_QUEUE_WAIT);
        if (minLimit < 1) {
            throw refuse("minLimit must be at least 1");
        }
        if (maxLimit < minLimit) {
            throw refuse("maxLimit must not be below minLimit");
        }
        if (initialLimit < minLimit || initialLimit > maxLimit) {
            throw refuse(
                    "initialLimit must lie between minLimit and maxLimit; the default does not follow a lower maxLimit");
        }
        if (!(decreaseFactor > 0.0 && decreaseFactor < 1.0)) {
            throw refuse("decreaseFactor must lie in (0, 1)");
        }
        if (!(hintedDecreaseFactor > 0.0 && hintedDecreaseFactor < 1.0)) {
            throw refuse("hintedDecreaseFactor must lie in (0, 1)");
        }
        requireFiniteNonNegative(maxPause, MAX_PAUSE);
        requireFiniteNonNegative(maxQueueWait, MAX_QUEUE_WAIT);
    }

    private static RuntimeException refuse(String rule) {
        return new LlmProviderError.Configuration("AimdParams: " + rule).toException();
    }

    private static void requireFiniteNonNegative(Duration d, String name) {
        if (d.isNegative()) {
            throw refuse(name + " must not be negative");
        }
        if (d.compareTo(MAX_DURATION) > 0) {
            throw refuse(name + " must be finite (at most " + MAX_DURATION + ")");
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

    /** Fluent builder for {@link AimdParams}, starting from the defaults. */
    public static final class Builder {
        private AimdKey key = AimdKey.PROVIDER_MODEL;
        private int initialLimit = DEFAULT_INITIAL_LIMIT;
        private int minLimit = DEFAULT_MIN_LIMIT;
        private int maxLimit = DEFAULT_MAX_LIMIT;
        private double decreaseFactor = DEFAULT_DECREASE_FACTOR;
        private double hintedDecreaseFactor = DEFAULT_HINTED_DECREASE_FACTOR;
        private Duration maxPause = DEFAULT_MAX_PAUSE;
        private Duration maxQueueWait = DEFAULT_MAX_QUEUE_WAIT;

        private Builder() {}

        /**
         * Sets what the limits are kept per.
         *
         * @param key the key
         * @return this builder
         */
        public Builder key(AimdKey key) {
            this.key = Objects.requireNonNull(key, "key");
            return this;
        }

        /**
         * Sets each key's starting limit.
         *
         * @param initialLimit starting limit
         * @return this builder
         */
        public Builder initialLimit(int initialLimit) {
            this.initialLimit = initialLimit;
            return this;
        }

        /**
         * Sets the lowest limit.
         *
         * @param minLimit lowest limit
         * @return this builder
         */
        public Builder minLimit(int minLimit) {
            this.minLimit = minLimit;
            return this;
        }

        /**
         * Sets the highest limit.
         *
         * @param maxLimit highest limit
         * @return this builder
         */
        public Builder maxLimit(int maxLimit) {
            this.maxLimit = maxLimit;
            return this;
        }

        /**
         * Sets the factor for a busy answer without a delay hint.
         *
         * @param decreaseFactor factor in {@code (0, 1)}
         * @return this builder
         */
        public Builder decreaseFactor(double decreaseFactor) {
            this.decreaseFactor = decreaseFactor;
            return this;
        }

        /**
         * Sets the factor for a busy answer with a delay hint.
         *
         * @param hintedDecreaseFactor factor in {@code (0, 1)}
         * @return this builder
         */
        public Builder hintedDecreaseFactor(double hintedDecreaseFactor) {
            this.hintedDecreaseFactor = hintedDecreaseFactor;
            return this;
        }

        /**
         * Sets the cap of a pause.
         *
         * @param maxPause pause cap
         * @return this builder
         */
        public Builder maxPause(Duration maxPause) {
            this.maxPause = Objects.requireNonNull(maxPause, MAX_PAUSE);
            return this;
        }

        /**
         * Sets the longest wait for admission.
         *
         * @param maxQueueWait longest wait
         * @return this builder
         */
        public Builder maxQueueWait(Duration maxQueueWait) {
            this.maxQueueWait = Objects.requireNonNull(maxQueueWait, MAX_QUEUE_WAIT);
            return this;
        }

        /**
         * Builds the validated parameters.
         *
         * @return parameters
         * @throws io.descoped.llm.client.error.LlmProviderException with {@link
         *     LlmProviderError.Configuration} when a parameter breaks its rule
         */
        public AimdParams build() {
            return new AimdParams(
                    key,
                    initialLimit,
                    minLimit,
                    maxLimit,
                    decreaseFactor,
                    hintedDecreaseFactor,
                    maxPause,
                    maxQueueWait);
        }
    }
}

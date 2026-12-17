package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.observer.LlmObserver;
import java.time.Duration;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Caller-configurable HTTP egress, retry, and provider options ({@code spec/v0.1.md} §6.1–6.2).
 *
 * @param connectTimeout TCP connect timeout (default 30 s)
 * @param unaryDeadline total unary request deadline (default 120 s)
 * @param awaitingResponse streaming response header timeout (default 600 s)
 * @param streamIdle streaming raw-byte inter-chunk idle timeout (default 600 s)
 * @param retryBackoffBase base backoff delay for 429 retries without Retry-After (default 500 ms)
 * @param retryBackoffCeiling maximum exponential backoff delay (default 8 s)
 * @param maxRetryAfter maximum honoured Retry-After delay (default 60 s)
 * @param maxRateLimitRetries maximum number of 429 retries (default 6 -> up to 7 attempts)
 * @param capabilitiesOverride optional override for advertised provider capabilities
 * @param openrouterReferer optional {@code HTTP-Referer} attribution header for OpenRouter
 * @param openrouterTitle optional {@code X-Title} attribution header for OpenRouter
 * @param openrouterProviderPreferences optional {@code provider} preferences object for OpenRouter
 * @param observer optional hook reporting every HTTP attempt and how each call ended
 *     ({@code spec/v0.1.md} §6.5); a provider without one pays nothing
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ClientOptions(
        Duration connectTimeout,
        Duration unaryDeadline,
        Duration awaitingResponse,
        Duration streamIdle,
        Duration retryBackoffBase,
        Duration retryBackoffCeiling,
        Duration maxRetryAfter,
        int maxRateLimitRetries,
        @Nullable Set<ProviderCapability> capabilitiesOverride,
        @Nullable String openrouterReferer,
        @Nullable String openrouterTitle,
        @Nullable JsonValue openrouterProviderPreferences,
        @Nullable LlmObserver observer) {

    /** Default connect timeout (30 s). */
    public static final Duration DEFAULT_CONNECT_TIMEOUT = Duration.ofSeconds(30);
    /** Default unary deadline (120 s). */
    public static final Duration DEFAULT_UNARY_DEADLINE = Duration.ofSeconds(120);
    /** Default streaming awaiting-response header timeout (600 s). */
    public static final Duration DEFAULT_AWAITING_RESPONSE = Duration.ofSeconds(600);
    /** Default streaming raw-byte idle timeout (600 s). */
    public static final Duration DEFAULT_STREAM_IDLE = Duration.ofSeconds(600);
    /** Default retry backoff base (500 ms). */
    public static final Duration DEFAULT_RETRY_BACKOFF_BASE = Duration.ofMillis(500);
    /** Default retry backoff ceiling (8 s). */
    public static final Duration DEFAULT_RETRY_BACKOFF_CEILING = Duration.ofSeconds(8);
    /** Default max Retry-After cap (60 s). */
    public static final Duration DEFAULT_MAX_RETRY_AFTER = Duration.ofSeconds(60);
    /** Default max 429 retries (6 -> 7 total attempts). */
    public static final int DEFAULT_MAX_RATE_LIMIT_RETRIES = 6;

    /** The largest duration the egress can arm: it counts time in {@code long} nanoseconds. */
    private static final Duration MAX_DURATION = Duration.ofNanos(Long.MAX_VALUE);

    /** Default {@link ClientOptions} instance. */
    public static final ClientOptions DEFAULTS = builder().build();

    /** Compact constructor applying defaults, validation, and defensive copying. */
    public ClientOptions {
        connectTimeout = connectTimeout == null ? DEFAULT_CONNECT_TIMEOUT : connectTimeout;
        unaryDeadline = unaryDeadline == null ? DEFAULT_UNARY_DEADLINE : unaryDeadline;
        awaitingResponse = awaitingResponse == null ? DEFAULT_AWAITING_RESPONSE : awaitingResponse;
        streamIdle = streamIdle == null ? DEFAULT_STREAM_IDLE : streamIdle;
        retryBackoffBase = retryBackoffBase == null ? DEFAULT_RETRY_BACKOFF_BASE : retryBackoffBase;
        retryBackoffCeiling =
                retryBackoffCeiling == null ? DEFAULT_RETRY_BACKOFF_CEILING : retryBackoffCeiling;
        maxRetryAfter = maxRetryAfter == null ? DEFAULT_MAX_RETRY_AFTER : maxRetryAfter;
        requirePositiveDuration(connectTimeout, "connectTimeout");
        requirePositiveDuration(unaryDeadline, "unaryDeadline");
        requirePositiveDuration(awaitingResponse, "awaitingResponse");
        requirePositiveDuration(streamIdle, "streamIdle");
        requireNonNegativeDuration(retryBackoffBase, "retryBackoffBase");
        requireNonNegativeDuration(retryBackoffCeiling, "retryBackoffCeiling");
        requireNonNegativeDuration(maxRetryAfter, "maxRetryAfter");
        if (maxRateLimitRetries < 0) {
            throw new LlmProviderError.Configuration("maxRateLimitRetries must be >= 0")
                    .toException();
        }
        if (openrouterReferer != null) {
            validateHeaderOption(openrouterReferer, "openrouterReferer");
        }
        if (openrouterTitle != null) {
            validateHeaderOption(openrouterTitle, "openrouterTitle");
        }
        if (capabilitiesOverride != null) {
            capabilitiesOverride =
                    capabilitiesOverride.isEmpty()
                            ? Set.of()
                            : Collections.unmodifiableSet(EnumSet.copyOf(capabilitiesOverride));
        }
    }

    private static void requirePositiveDuration(Duration d, String name) {
        if (d.isZero() || d.isNegative()) {
            throw new LlmProviderError.Configuration(name + " must be positive").toException();
        }
        requireFinite(d, name);
    }

    private static void requireNonNegativeDuration(Duration d, String name) {
        if (d.isNegative()) {
            throw new LlmProviderError.Configuration(name + " must not be negative").toException();
        }
        requireFinite(d, name);
    }

    private static void requireFinite(Duration d, String name) {
        if (d.compareTo(MAX_DURATION) > 0) {
            throw new LlmProviderError.Configuration(
                            name + " must be finite (at most " + MAX_DURATION + ")")
                    .toException();
        }
    }

    private static void validateHeaderOption(String val, String name) {
        if (val.trim().isEmpty()) {
            throw new LlmProviderError.Configuration(name + " must not be empty or whitespace")
                    .toException();
        }
        for (int i = 0; i < val.length(); i++) {
            char c = val.charAt(i);
            if (c < 0x20 || c >= 0x7f) {
                throw new LlmProviderError.Configuration(
                                name + " must contain only single-line printable ASCII characters")
                        .toException();
            }
        }
    }

    /**
     * Returns a builder initialized with normative defaults.
     *
     * @return new builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /** Fluent builder for {@link ClientOptions}. */
    public static final class Builder {
        private Duration connectTimeout = DEFAULT_CONNECT_TIMEOUT;
        private Duration unaryDeadline = DEFAULT_UNARY_DEADLINE;
        private Duration awaitingResponse = DEFAULT_AWAITING_RESPONSE;
        private Duration streamIdle = DEFAULT_STREAM_IDLE;
        private Duration retryBackoffBase = DEFAULT_RETRY_BACKOFF_BASE;
        private Duration retryBackoffCeiling = DEFAULT_RETRY_BACKOFF_CEILING;
        private Duration maxRetryAfter = DEFAULT_MAX_RETRY_AFTER;
        private int maxRateLimitRetries = DEFAULT_MAX_RATE_LIMIT_RETRIES;
        private @Nullable Set<ProviderCapability> capabilitiesOverride;
        private @Nullable String openrouterReferer;
        private @Nullable String openrouterTitle;
        private @Nullable JsonValue openrouterProviderPreferences;
        private @Nullable LlmObserver observer;

        private Builder() {}

        /**
         * Sets connect timeout.
         *
         * @param connectTimeout connect timeout
         * @return this builder
         */
        public Builder connectTimeout(Duration connectTimeout) {
            this.connectTimeout = Objects.requireNonNull(connectTimeout, "connectTimeout");
            return this;
        }

        /**
         * Sets unary deadline.
         *
         * @param unaryDeadline unary deadline
         * @return this builder
         */
        public Builder unaryDeadline(Duration unaryDeadline) {
            this.unaryDeadline = Objects.requireNonNull(unaryDeadline, "unaryDeadline");
            return this;
        }

        /**
         * Sets streaming awaiting-response timeout.
         *
         * @param awaitingResponse header timeout
         * @return this builder
         */
        public Builder awaitingResponse(Duration awaitingResponse) {
            this.awaitingResponse = Objects.requireNonNull(awaitingResponse, "awaitingResponse");
            return this;
        }

        /**
         * Sets streaming raw-byte idle timeout.
         *
         * @param streamIdle stream idle timeout
         * @return this builder
         */
        public Builder streamIdle(Duration streamIdle) {
            this.streamIdle = Objects.requireNonNull(streamIdle, "streamIdle");
            return this;
        }

        /**
         * Sets retry backoff base delay.
         *
         * @param retryBackoffBase backoff base
         * @return this builder
         */
        public Builder retryBackoffBase(Duration retryBackoffBase) {
            this.retryBackoffBase = Objects.requireNonNull(retryBackoffBase, "retryBackoffBase");
            return this;
        }

        /**
         * Sets retry backoff ceiling delay.
         *
         * @param retryBackoffCeiling backoff ceiling
         * @return this builder
         */
        public Builder retryBackoffCeiling(Duration retryBackoffCeiling) {
            this.retryBackoffCeiling =
                    Objects.requireNonNull(retryBackoffCeiling, "retryBackoffCeiling");
            return this;
        }

        /**
         * Sets maximum honoured {@code Retry-After} cap.
         *
         * @param maxRetryAfter max Retry-After duration
         * @return this builder
         */
        public Builder maxRetryAfter(Duration maxRetryAfter) {
            this.maxRetryAfter = Objects.requireNonNull(maxRetryAfter, "maxRetryAfter");
            return this;
        }

        /**
         * Sets maximum number of 429 retries.
         *
         * @param maxRateLimitRetries max retries
         * @return this builder
         */
        public Builder maxRateLimitRetries(int maxRateLimitRetries) {
            this.maxRateLimitRetries = maxRateLimitRetries;
            return this;
        }

        /**
         * Overrides the provider's advertised capabilities.
         *
         * @param capabilitiesOverride capability set
         * @return this builder
         */
        public Builder capabilitiesOverride(
                @Nullable Set<ProviderCapability> capabilitiesOverride) {
            this.capabilitiesOverride = capabilitiesOverride;
            return this;
        }

        /**
         * Sets OpenRouter {@code HTTP-Referer} header.
         *
         * @param openrouterReferer referer value
         * @return this builder
         */
        public Builder openrouterReferer(@Nullable String openrouterReferer) {
            this.openrouterReferer = openrouterReferer;
            return this;
        }

        /**
         * Sets OpenRouter {@code X-Title} header.
         *
         * @param openrouterTitle title value
         * @return this builder
         */
        public Builder openrouterTitle(@Nullable String openrouterTitle) {
            this.openrouterTitle = openrouterTitle;
            return this;
        }

        /**
         * Sets OpenRouter {@code provider} routing preferences JSON value.
         *
         * @param openrouterProviderPreferences preferences JSON value
         * @return this builder
         */
        public Builder openrouterProviderPreferences(
                @Nullable JsonValue openrouterProviderPreferences) {
            this.openrouterProviderPreferences = openrouterProviderPreferences;
            return this;
        }

        /**
         * Sets the observer that reports every HTTP attempt and how each call ended. It must be
         * thread-safe when the provider is shared by concurrent calls; a fault it throws is
         * contained ({@code spec/v0.1.md} §6.5).
         *
         * @param observer the observer, or {@code null} for none
         * @return this builder
         */
        public Builder observer(@Nullable LlmObserver observer) {
            this.observer = observer;
            return this;
        }

        /**
         * Builds the immutable {@link ClientOptions}.
         *
         * @return options
         */
        public ClientOptions build() {
            return new ClientOptions(
                    connectTimeout,
                    unaryDeadline,
                    awaitingResponse,
                    streamIdle,
                    retryBackoffBase,
                    retryBackoffCeiling,
                    maxRetryAfter,
                    maxRateLimitRetries,
                    capabilitiesOverride,
                    openrouterReferer,
                    openrouterTitle,
                    openrouterProviderPreferences,
                    observer);
        }
    }
}

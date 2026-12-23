package io.descoped.llm.client;

import io.descoped.llm.client.egress.RateLimitRetry;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.observer.LlmObserver;
import java.time.Duration;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Caller-configurable HTTP egress, retry policy, limiter, and provider options ({@code
 * spec/v0.3.md} §6.1–6.2).
 *
 * @param connectTimeout limit for opening a connection: TCP, the tunnel of a proxy and TLS together
 *     (default 30 s)
 * @param unaryDeadline total unary request deadline (default 600 s)
 * @param awaitingResponse streaming response header timeout (default 600 s)
 * @param streamIdle streaming raw-byte inter-chunk idle timeout (default 600 s)
 * @param retryPolicy decides whether a failed attempt is retried ({@code spec/v0.3.md} §6.2;
 *     default {@link RateLimitRetry} with its defaults)
 * @param limiter optional {@link Limiter} that admits each attempt ({@code spec/v0.3.md} §6.2.5);
 *     without one there is no admission step and no overhead
 * @param chatCapabilitiesOverride optional set replacing the capabilities the adapter's {@link
 *     Chat} advertises by default ({@code spec/v0.3.md} §2.5); an empty set is a chat with no
 *     capabilities. It changes nothing else the provider gives out
 * @param openrouterReferer optional {@code HTTP-Referer} attribution header for OpenRouter
 * @param openrouterTitle optional {@code X-Title} attribution header for OpenRouter
 * @param openrouterProviderPreferences optional {@code provider} preferences object for OpenRouter
 * @param observer optional hook reporting every HTTP attempt and how each call ended
 *     ({@code spec/v0.3.md} §6.5); a provider without one pays nothing
 * @param trustAnchorsPem optional PEM certificates of the only authorities the provider trusts
 *     ({@code spec/v0.3.md} §6.6); unset, it trusts the JDK's default roots
 * @param clientIdentity optional certificate chain and private key for a server that asks for a
 *     client certificate ({@code spec/v0.3.md} §6.6)
 * @param traceContext optional callback that gives each HTTP attempt its {@code traceparent} and
 *     {@code tracestate} headers ({@code spec/v0.3.md} §6.7); without one neither is sent
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ClientOptions(
        Duration connectTimeout,
        Duration unaryDeadline,
        Duration awaitingResponse,
        Duration streamIdle,
        RetryPolicy retryPolicy,
        @Nullable Limiter limiter,
        @Nullable Set<ChatCapability> chatCapabilitiesOverride,
        @Nullable String openrouterReferer,
        @Nullable String openrouterTitle,
        @Nullable JsonValue openrouterProviderPreferences,
        @Nullable LlmObserver observer,
        @Nullable String trustAnchorsPem,
        @Nullable ClientIdentity clientIdentity,
        @Nullable TraceContextSource traceContext) {

    /** Default connect timeout (30 s). */
    public static final Duration DEFAULT_CONNECT_TIMEOUT = Duration.ofSeconds(30);
    /** Default unary deadline (600 s, as long as {@code awaitingResponse}). */
    public static final Duration DEFAULT_UNARY_DEADLINE = Duration.ofSeconds(600);
    /** Default streaming awaiting-response header timeout (600 s). */
    public static final Duration DEFAULT_AWAITING_RESPONSE = Duration.ofSeconds(600);
    /** Default streaming raw-byte idle timeout (600 s). */
    public static final Duration DEFAULT_STREAM_IDLE = Duration.ofSeconds(600);
    /** Default retry policy: {@link RateLimitRetry} with its defaults. */
    public static final RetryPolicy DEFAULT_RETRY_POLICY = new RateLimitRetry();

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
        retryPolicy = retryPolicy == null ? DEFAULT_RETRY_POLICY : retryPolicy;
        requirePositiveDuration(connectTimeout, "connectTimeout");
        requirePositiveDuration(unaryDeadline, "unaryDeadline");
        requirePositiveDuration(awaitingResponse, "awaitingResponse");
        requirePositiveDuration(streamIdle, "streamIdle");
        if (openrouterReferer != null) {
            validateHeaderOption(openrouterReferer, "openrouterReferer");
        }
        if (openrouterTitle != null) {
            validateHeaderOption(openrouterTitle, "openrouterTitle");
        }
        if (chatCapabilitiesOverride != null) {
            chatCapabilitiesOverride =
                    chatCapabilitiesOverride.isEmpty()
                            ? Set.of()
                            : Collections.unmodifiableSet(EnumSet.copyOf(chatCapabilitiesOverride));
        }
    }

    private static void requirePositiveDuration(Duration d, String name) {
        if (d.isZero() || d.isNegative()) {
            throw new LlmProviderError.Configuration(name + " must be positive").toException();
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
        if (val.startsWith(" ") || val.endsWith(" ")) {
            throw new LlmProviderError.Configuration(name + " must not start or end with a space")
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
        private RetryPolicy retryPolicy = DEFAULT_RETRY_POLICY;
        private @Nullable Limiter limiter;
        private @Nullable Set<ChatCapability> chatCapabilitiesOverride;
        private @Nullable String openrouterReferer;
        private @Nullable String openrouterTitle;
        private @Nullable JsonValue openrouterProviderPreferences;
        private @Nullable LlmObserver observer;
        private @Nullable String trustAnchorsPem;
        private @Nullable ClientIdentity clientIdentity;
        private @Nullable TraceContextSource traceContext;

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
         * Sets the retry policy that decides whether a failed attempt is retried ({@code
         * spec/v0.3.md} §6.2). It is called concurrently from many calls and must not block.
         *
         * @param retryPolicy the policy, for example {@link RateLimitRetry}, {@link
         *     io.descoped.llm.client.egress.ResilientRetry} or {@link
         *     io.descoped.llm.client.egress.NoRetry}
         * @return this builder
         */
        public Builder retryPolicy(RetryPolicy retryPolicy) {
            this.retryPolicy = Objects.requireNonNull(retryPolicy, "retryPolicy");
            return this;
        }

        /**
         * Sets the limiter that admits each attempt ({@code spec/v0.3.md} §6.2.5). One limiter may
         * be shared by several providers so that they share its state.
         *
         * @param limiter the limiter, for example {@link
         *     io.descoped.llm.client.limiter.AimdLimiter}, or {@code null} for none
         * @return this builder
         */
        public Builder limiter(@Nullable Limiter limiter) {
            this.limiter = limiter;
            return this;
        }

        /**
         * Replaces the capabilities the provider's {@link Chat} advertises; an empty set is a chat
         * with no capabilities, {@code null} keeps the adapter's default.
         *
         * @param chatCapabilitiesOverride capability set
         * @return this builder
         */
        public Builder chatCapabilitiesOverride(
                @Nullable Set<ChatCapability> chatCapabilitiesOverride) {
            this.chatCapabilitiesOverride = chatCapabilitiesOverride;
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
         * contained ({@code spec/v0.3.md} §6.5).
         *
         * @param observer the observer, or {@code null} for none
         * @return this builder
         */
        public Builder observer(@Nullable LlmObserver observer) {
            this.observer = observer;
            return this;
        }

        /**
         * Sets the only authorities the provider trusts ({@code spec/v0.3.md} §6.6). They replace
         * the JDK's default roots and are never added to them: give both to trust both. Host name
         * verification stays on. Refused on a provider whose base URL is {@code http://}.
         *
         * @param trustAnchorsPem PEM text with one or more certificates of root or intermediate
         *     authorities, or {@code null} for the default roots
         * @return this builder
         */
        public Builder trustAnchorsPem(@Nullable String trustAnchorsPem) {
            this.trustAnchorsPem = trustAnchorsPem;
            return this;
        }

        /**
         * Sets the certificate chain and private key the provider presents to a server that asks
         * for a client certificate ({@code spec/v0.3.md} §6.6). The identity stays the caller's,
         * who may close it once the provider is built. Refused on a provider whose base URL is
         * {@code http://}.
         *
         * @param clientIdentity the identity, or {@code null} for none
         * @return this builder
         */
        public Builder clientIdentity(@Nullable ClientIdentity clientIdentity) {
            this.clientIdentity = clientIdentity;
            return this;
        }

        /**
         * Sets the callback that gives each HTTP attempt its {@code traceparent} and {@code
         * tracestate} headers ({@code spec/v0.3.md} §6.7). The provider's vendor or gateway
         * receives them.
         *
         * @param traceContext the callback, or {@code null} to send neither header
         * @return this builder
         */
        public Builder traceContext(@Nullable TraceContextSource traceContext) {
            this.traceContext = traceContext;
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
                    retryPolicy,
                    limiter,
                    chatCapabilitiesOverride,
                    openrouterReferer,
                    openrouterTitle,
                    openrouterProviderPreferences,
                    observer,
                    trustAnchorsPem,
                    clientIdentity,
                    traceContext);
        }
    }
}

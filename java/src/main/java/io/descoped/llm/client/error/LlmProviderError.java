package io.descoped.llm.client.error;

import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;
import org.jspecify.annotations.Nullable;

/**
 * Closed 12-variant provider error sum type ({@code spec/v0.3.md} §2.6).
 */
public sealed interface LlmProviderError
        permits LlmProviderError.Cancelled,
                LlmProviderError.Configuration,
                LlmProviderError.CapabilityUnsupported,
                LlmProviderError.ContextExceeded,
                LlmProviderError.Filtered,
                LlmProviderError.RateLimited,
                LlmProviderError.Transient,
                LlmProviderError.UpstreamTimeout,
                LlmProviderError.Status,
                LlmProviderError.Parse,
                LlmProviderError.Http,
                LlmProviderError.Internal {

    /**
     * Returns the normative snake_case error kind string.
     *
     * @return error kind
     */
    default String kind() {
        return switch (this) {
            case Cancelled _ -> "cancelled";
            case Configuration _ -> "configuration";
            case CapabilityUnsupported _ -> "capability_unsupported";
            case ContextExceeded _ -> "context_exceeded";
            case Filtered _ -> "filtered";
            case RateLimited _ -> "rate_limited";
            case Transient _ -> "transient";
            case UpstreamTimeout _ -> "upstream_timeout";
            case Status _ -> "status";
            case Parse _ -> "parse";
            case Http _ -> "http";
            case Internal _ -> "internal";
        };
    }

    /**
     * Returns a human-readable diagnostic message for this error. {@link Configuration} and {@link
     * Status} carry a {@code message} component whose accessor returns the field instead; {@link
     * LlmProviderException#getMessage()} always holds the full diagnostic.
     *
     * @return diagnostic message
     */
    default String message() {
        return LlmProviderException.describe(this);
    }

    /**
     * Serializes this error to its JSON form ({@code spec/v0.3.md} §1.5), which nothing reads back.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder out = JsonValue.objectBuilder().put("kind", kind());
        switch (this) {
            case Cancelled _ -> {
                // The kind is all there is.
            }
            case Configuration(var message) -> out.put("message", message);
            case CapabilityUnsupported(var capability) ->
                    out.put("capability", capability.wireValue());
            case ContextExceeded(var model) -> out.put("model", model);
            case Filtered(var reason) -> out.put("reason", reason.toJson());
            case RateLimited(var reason, var retryAfterSeconds, var providerMessage) -> {
                out.put("reason", reason.wireValue());
                if (retryAfterSeconds != null) {
                    out.put("retry_after_seconds", retryAfterSeconds.longValue());
                }
                if (providerMessage != null) {
                    out.put("message", providerMessage);
                }
            }
            case Transient(var status, var detail) -> {
                if (status != null) {
                    out.put("status", status.longValue());
                }
                out.put("detail", detail);
            }
            case UpstreamTimeout(var phase) -> out.put("phase", phase.wireValue());
            case Status(var status, var message) -> {
                if (status != null) {
                    out.put("status", status.longValue());
                }
                out.put("message", message);
            }
            case Parse(var detail) -> out.put("detail", detail);
            case Http(var detail) -> out.put("detail", detail);
            case Internal(var detail) -> out.put("detail", detail);
        }
        return out.build();
    }

    /**
     * Wraps this error into a {@link LlmProviderException}.
     *
     * @return runtime exception carrying this error
     */
    default LlmProviderException toException() {
        return new LlmProviderException(this);
    }

    /** Caller cancelled via {@link io.descoped.llm.client.CancellationToken}. */
    record Cancelled() implements LlmProviderError {}

    /**
     * Invalid credential, profile, request, schema dialect, or duplicate tool names.
     *
     * @param message diagnostic message
     */
    record Configuration(String message) implements LlmProviderError {
        /** Compact constructor checking non-null message. */
        public Configuration {
            Objects.requireNonNull(message, "message");
        }
    }

    /**
     * Caller invoked a capability not advertised by provider or model.
     *
     * @param capability unsupported capability
     */
    record CapabilityUnsupported(ChatCapability capability) implements LlmProviderError {
        /** Compact constructor checking non-null capability. */
        public CapabilityUnsupported {
            Objects.requireNonNull(capability, "capability");
        }
    }

    /**
     * Deterministic vendor refusal because input exceeds model context window.
     *
     * @param model model identifier
     */
    record ContextExceeded(String model) implements LlmProviderError {
        /** Compact constructor checking non-null model. */
        public ContextExceeded {
            Objects.requireNonNull(model, "model");
        }
    }

    /**
     * Vendor refused request on safety/policy grounds.
     *
     * @param reason safety category
     */
    record Filtered(SafetyCategory reason) implements LlmProviderError {
        /** Compact constructor checking non-null reason. */
        public Filtered {
            Objects.requireNonNull(reason, "reason");
        }
    }

    /**
     * The vendor's rate limit or the account's quota answered {@code 429}, or the caller's limiter
     * refused the attempt ({@code spec/v0.3.md} §2.6, §6.2).
     *
     * @param reason why the call was rate limited
     * @param retryAfterSeconds the delay hint of that {@code 429} (or the limiter's remaining pause),
     *     rounded up to whole seconds, or {@code null} when there is none
     * @param providerMessage the provider's own error text, as a {@link Status} has it, or {@code null}
     *     for {@link RateLimitReason#LIMITER} and when the provider sent none; an empty text is none
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record RateLimited(
            RateLimitReason reason,
            @Nullable Long retryAfterSeconds,
            @Nullable String providerMessage)
            implements LlmProviderError {
        /** Compact constructor checking non-null reason. */
        public RateLimited {
            Objects.requireNonNull(reason, "reason");
            providerMessage = "".equals(providerMessage) ? null : providerMessage;
        }

        /**
         * An error without a text of a provider, such as a limiter's.
         *
         * @param reason why the call was rate limited
         * @param retryAfterSeconds the wait in whole seconds, or {@code null} when there is none
         */
        public RateLimited(RateLimitReason reason, @Nullable Long retryAfterSeconds) {
            this(reason, retryAfterSeconds, null);
        }

        /**
         * Returns the optional text of the provider.
         *
         * @return optional text of the provider
         */
        public Optional<String> providerMessageOpt() {
            return Optional.ofNullable(providerMessage);
        }

        /**
         * Returns the optional retry-after seconds.
         *
         * @return optional retry-after seconds
         */
        public OptionalLong retryAfterSecondsOpt() {
            return retryAfterSeconds == null
                    ? OptionalLong.empty()
                    : OptionalLong.of(retryAfterSeconds);
        }
    }

    /**
     * Vendor returned a retryable transient status (5xx or 408), or an error that names a failure of
     * the server.
     *
     * @param status HTTP status code, or {@code null} for an error inside a {@code 2xx} answer or
     *     stream that states none
     * @param detail diagnostic detail
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Transient(@Nullable Integer status, String detail) implements LlmProviderError {
        /** Compact constructor checking non-null detail. */
        public Transient {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * Upstream timeout in one of the three normative phases.
     *
     * @param phase timeout phase
     */
    record UpstreamTimeout(UpstreamTimeoutPhase phase) implements LlmProviderError {
        /** Compact constructor checking non-null phase. */
        public UpstreamTimeout {
            Objects.requireNonNull(phase, "phase");
        }
    }

    /**
     * Error of the vendor not classified into a more specific variant.
     *
     * @param status HTTP status code, or {@code null} for an error inside a {@code 2xx} answer or
     *     stream that states none
     * @param message diagnostic message
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Status(@Nullable Integer status, String message) implements LlmProviderError {
        /** Compact constructor checking non-null message. */
        public Status {
            Objects.requireNonNull(message, "message");
        }
    }

    /**
     * Wire JSON, SSE framing, or {@link io.descoped.llm.client.streaming.StreamAggregator} error.
     *
     * @param detail diagnostic detail
     */
    record Parse(String detail) implements LlmProviderError {
        /** Compact constructor checking non-null detail. */
        public Parse {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * HTTP transport error (DNS, TLS, connection reset).
     *
     * @param detail diagnostic detail
     */
    record Http(String detail) implements LlmProviderError {
        /** Compact constructor checking non-null detail. */
        public Http {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /**
     * A mistake in llm-client or in code the caller gave it (an observer, a limiter, a retry policy).
     *
     * @param detail diagnostic detail
     */
    record Internal(String detail) implements LlmProviderError {
        /** Compact constructor checking non-null detail. */
        public Internal {
            Objects.requireNonNull(detail, "detail");
        }
    }
}

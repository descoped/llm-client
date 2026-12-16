package io.descoped.llm.client.error;

import io.descoped.llm.client.ProviderCapability;
import io.descoped.llm.client.SafetyCategory;
import java.util.Objects;
import java.util.OptionalLong;
import org.jspecify.annotations.Nullable;

/**
 * Closed 12-variant provider error sum type ({@code spec/v0.1.md} §2.6).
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
     * Returns a human-readable diagnostic message for this error.
     *
     * @return diagnostic message
     */
    default String message() {
        return switch (this) {
            case Cancelled _ -> "request cancelled";
            case Configuration(var msg) -> "configuration error: " + msg;
            case CapabilityUnsupported(var cap) -> "capability unsupported: " + cap.wireValue();
            case ContextExceeded(var model, _, _) -> "context window exceeded for model " + model;
            case Filtered(var reason) -> "request filtered: " + reason;
            case RateLimited _ -> "rate limited";
            case Transient(var status, var detail) ->
                    "transient upstream error (" + status + "): " + detail;
            case UpstreamTimeout(var phase) -> "upstream timeout during " + phase.wireValue();
            case Status(var status, var msg) -> "unexpected HTTP status " + status + ": " + msg;
            case Parse(var detail) -> "parse error: " + detail;
            case Http(var detail) -> "HTTP transport error: " + detail;
            case Internal(var detail) -> "internal invariant error: " + detail;
        };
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
    record CapabilityUnsupported(ProviderCapability capability) implements LlmProviderError {
        /** Compact constructor checking non-null capability. */
        public CapabilityUnsupported {
            Objects.requireNonNull(capability, "capability");
        }
    }

    /**
     * Deterministic vendor refusal because input exceeds model context window.
     *
     * @param model model identifier
     * @param limitTokens optional context window limit
     * @param requestedTokens optional requested token count
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record ContextExceeded(
            String model, @Nullable Long limitTokens, @Nullable Long requestedTokens)
            implements LlmProviderError {
        /** Compact constructor checking non-null model. */
        public ContextExceeded {
            Objects.requireNonNull(model, "model");
        }

        /**
         * Creates a {@link ContextExceeded} without token counts.
         *
         * @param model model identifier
         * @return context exceeded error
         */
        public static ContextExceeded of(String model) {
            return new ContextExceeded(model, null, null);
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
     * Vendor returned HTTP 429 past in-call retry budget.
     *
     * @param retryAfterSeconds optional parsed integer seconds from final 429
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record RateLimited(@Nullable Long retryAfterSeconds) implements LlmProviderError {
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
     * Vendor returned a retryable transient status (5xx or OpenRouter 408/502 upstream fault).
     *
     * @param status HTTP status code
     * @param detail diagnostic detail
     */
    record Transient(int status, String detail) implements LlmProviderError {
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
     * Non-2xx HTTP status not classified into a more specific variant.
     *
     * @param status HTTP status code
     * @param message diagnostic message
     */
    record Status(int status, String message) implements LlmProviderError {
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
     * Internal invariant violation (e.g. unknown {@code tool_use_id}, >1 system message).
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

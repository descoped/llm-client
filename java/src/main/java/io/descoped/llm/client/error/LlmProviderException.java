package io.descoped.llm.client.error;

import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * Runtime exception wrapping a closed {@link LlmProviderError}.
 */
public final class LlmProviderException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient LlmProviderError error;

    /**
     * Creates an exception wrapping {@code error}.
     *
     * @param error provider error
     */
    public LlmProviderException(LlmProviderError error) {
        super(describe(Objects.requireNonNull(error, "error")));
        this.error = error;
    }

    /**
     * Creates an exception wrapping {@code error} with a cause.
     *
     * @param error provider error
     * @param cause underlying cause
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public LlmProviderException(LlmProviderError error, @Nullable Throwable cause) {
        super(describe(Objects.requireNonNull(error, "error")), cause);
        this.error = error;
    }

    /**
     * Renders the diagnostic for every variant. It lives here, not in {@link
     * LlmProviderError#message()}, because the {@code message} component accessors of {@link
     * LlmProviderError.Configuration} and {@link LlmProviderError.Status} override that default.
     */
    static String describe(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Cancelled _ -> "request cancelled";
            case LlmProviderError.Configuration(var msg) -> "configuration error: " + msg;
            case LlmProviderError.CapabilityUnsupported(var cap) ->
                    "capability unsupported: " + cap.wireValue();
            case LlmProviderError.ContextExceeded(var model) ->
                    "context window exceeded for model " + model;
            case LlmProviderError.Filtered(var reason) -> "request filtered: " + reason;
            case LlmProviderError.RateLimited(var reason, _, var text) ->
                    "rate limited (" + reason.wireValue() + ")" + (text == null ? "" : ": " + text);
            case LlmProviderError.Transient(var status, var detail) ->
                    "transient upstream error"
                            + (status == null ? "" : " (" + status + ")")
                            + ": "
                            + detail;
            case LlmProviderError.UpstreamTimeout(var phase) ->
                    "upstream timeout during " + phase.wireValue();
            case LlmProviderError.Status(var status, var msg) ->
                    (status == null ? "upstream error" : "unexpected HTTP status " + status)
                            + ": "
                            + msg;
            case LlmProviderError.Parse(var detail) -> "parse error: " + detail;
            case LlmProviderError.Http(var detail) -> "HTTP transport error: " + detail;
            case LlmProviderError.Internal(var detail) -> "internal invariant error: " + detail;
        };
    }

    /**
     * Returns the structured closed {@link LlmProviderError}.
     *
     * @return provider error
     */
    public LlmProviderError error() {
        return error;
    }
}

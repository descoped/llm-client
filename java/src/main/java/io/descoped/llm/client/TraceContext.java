package io.descoped.llm.client;

import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * The <a href="https://www.w3.org/TR/trace-context/">W3C Trace Context</a> headers of one HTTP
 * attempt ({@code spec/v0.3.md} §6.7), as a {@link TraceContextSource} gives them. A value that is
 * not valid is left out of the request.
 *
 * @param traceparent {@code version-trace_id-parent_id-flags} in lower-case hexadecimal digits
 * @param tracestate the vendors' own state, sent only next to a valid {@code traceparent}
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TraceContext(String traceparent, @Nullable String tracestate) {
    /** Compact constructor checking the required field. */
    public TraceContext {
        Objects.requireNonNull(traceparent, "traceparent");
    }

    /**
     * A trace context without {@code tracestate}.
     *
     * @param traceparent the {@code traceparent} header
     */
    public TraceContext(String traceparent) {
        this(traceparent, null);
    }
}

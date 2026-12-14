package io.descoped.llm.client.error;

/**
 * Closed timeout phase vocabulary for {@link LlmProviderError.UpstreamTimeout}.
 */
public enum UpstreamTimeoutPhase {
    /** Total unary deadline covering connect, send, retries, and full body read. */
    REQUEST_DEADLINE("request_deadline"),
    /** Streaming header timeout between request dispatch and HTTP response headers. */
    AWAITING_RESPONSE("awaiting_response"),
    /** Streaming inter-byte silence timeout measured on raw wire bytes. */
    STREAM_IDLE("stream_idle");

    private final String wireValue;

    UpstreamTimeoutPhase(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string for this phase.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }
}

package io.descoped.llm.client.error;

/**
 * Closed error enum for the bounded SSE parser ({@code spec/v0.1.md} §3).
 */
public enum SseParseError {
    /** A single SSE line exceeded {@code MAX_SSE_LINE_BYTES} (1,048,576 bytes). */
    LINE_TOO_LONG;

    /**
     * Maps this SSE parse error into {@link LlmProviderError.Parse}.
     *
     * @return parse provider error
     */
    public LlmProviderError toProviderError() {
        return switch (this) {
            case LINE_TOO_LONG ->
                    new LlmProviderError.Parse(
                            "SSE line exceeded maximum length of 1,048,576 bytes");
        };
    }

    /**
     * Wraps this error into an {@link SseParseException}.
     *
     * @return runtime exception
     */
    public SseParseException toException() {
        return new SseParseException(this);
    }
}

package io.descoped.llm.client.error;

/**
 * Closed error enum for the bounded SSE parser ({@code spec/v0.1.md} §3).
 */
public enum SseParseError {
    /** A single SSE line exceeded {@code MAX_SSE_LINE_BYTES} (33,554,432 bytes). */
    LINE_TOO_LONG,
    /**
     * One event's data exceeded {@code MAX_SSE_EVENT_BYTES} (33,554,432 bytes) before a blank line
     * ended it.
     */
    EVENT_TOO_LARGE;

    /**
     * Maps this SSE parse error into {@link LlmProviderError.Parse}.
     *
     * @return parse provider error
     */
    public LlmProviderError toProviderError() {
        return switch (this) {
            case LINE_TOO_LONG ->
                    new LlmProviderError.Parse(
                            "SSE line exceeded maximum length of 33,554,432 bytes");
            case EVENT_TOO_LARGE ->
                    new LlmProviderError.Parse(
                            "SSE event data exceeded maximum size of 33,554,432 bytes");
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

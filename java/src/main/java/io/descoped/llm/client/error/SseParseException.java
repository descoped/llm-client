package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Runtime exception wrapping a closed {@link SseParseError}.
 */
public final class SseParseException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient SseParseError error;

    /**
     * Creates an exception wrapping {@code error}.
     *
     * @param error SSE parse error
     */
    public SseParseException(SseParseError error) {
        super(Objects.requireNonNull(error, "error").toProviderError().message());
        this.error = error;
    }

    /**
     * Returns the closed {@link SseParseError}.
     *
     * @return SSE parse error
     */
    public SseParseError error() {
        return error;
    }

    /**
     * Converts this exception to a {@link LlmProviderException}.
     *
     * @return provider exception
     */
    public LlmProviderException toProviderException() {
        return new LlmProviderException(error.toProviderError(), this);
    }
}

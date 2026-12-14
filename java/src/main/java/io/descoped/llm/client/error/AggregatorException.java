package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Runtime exception wrapping a closed {@link AggregatorError}.
 */
public final class AggregatorException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient AggregatorError error;

    /**
     * Creates an exception wrapping {@code error}.
     *
     * @param error aggregator error
     */
    public AggregatorException(AggregatorError error) {
        super(Objects.requireNonNull(error, "error").message());
        this.error = error;
    }

    /**
     * Returns the closed {@link AggregatorError}.
     *
     * @return aggregator error
     */
    public AggregatorError error() {
        return error;
    }

    /**
     * Converts this exception to a {@link LlmProviderException} wrapping {@link LlmProviderError.Parse}.
     *
     * @return provider exception
     */
    public LlmProviderException toProviderException() {
        return new LlmProviderException(error.toProviderError(), this);
    }
}

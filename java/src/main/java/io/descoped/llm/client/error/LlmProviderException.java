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
        super(Objects.requireNonNull(error, "error").message());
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
        super(Objects.requireNonNull(error, "error").message(), cause);
        this.error = error;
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

package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Runtime exception wrapping a closed {@link CoercionError}.
 */
public final class CoercionException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient CoercionError error;

    /**
     * Creates an exception wrapping {@code error}.
     *
     * @param error coercion error
     */
    public CoercionException(CoercionError error) {
        super(Objects.requireNonNull(error, "error").message());
        this.error = error;
    }

    /**
     * Returns the closed {@link CoercionError}.
     *
     * @return coercion error
     */
    public CoercionError error() {
        return error;
    }
}

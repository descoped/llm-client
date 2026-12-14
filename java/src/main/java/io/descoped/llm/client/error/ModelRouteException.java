package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Runtime exception wrapping a closed {@link ModelRouteError}.
 */
public final class ModelRouteException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient ModelRouteError error;

    /**
     * Creates an exception wrapping {@code error}.
     *
     * @param error routing error
     */
    public ModelRouteException(ModelRouteError error) {
        super(Objects.requireNonNull(error, "error").message());
        this.error = error;
    }

    /**
     * Returns the closed {@link ModelRouteError}.
     *
     * @return routing error
     */
    public ModelRouteError error() {
        return error;
    }
}

package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Runtime exception wrapping a closed {@link ProfileError}.
 */
public final class ProfileException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient ProfileError error;

    /**
     * Creates an exception wrapping {@code error}.
     *
     * @param error profile error
     */
    public ProfileException(ProfileError error) {
        super(Objects.requireNonNull(error, "error").message());
        this.error = error;
    }

    /**
     * Returns the closed {@link ProfileError}.
     *
     * @return profile error
     */
    public ProfileError error() {
        return error;
    }
}

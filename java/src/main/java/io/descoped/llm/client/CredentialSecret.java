package io.descoped.llm.client;

import java.util.Objects;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * The one secret a token credential ({@code api_key}, {@code oauth_bearer}) owns: wiped once, on
 * {@link #close()}, and never read after that ({@code spec/v0.1.md} §2.2).
 */
final class CredentialSecret {
    private final SecretBox secret;
    private volatile boolean closed;

    CredentialSecret(SecretBox secret) {
        this.secret = Objects.requireNonNull(secret, "secret");
    }

    SecretStorage storage() {
        return secret.storage();
    }

    boolean isClosed() {
        return closed;
    }

    void close() {
        if (!closed) {
            closed = true;
            secret.close();
        }
    }

    <R extends @Nullable Object> R withBytes(Function<byte[], R> fn) {
        if (closed) {
            throw new IllegalStateException("ProviderCredential has been closed and wiped");
        }
        return secret.withBytes(fn);
    }
}

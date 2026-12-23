package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.egress.SentSecret;
import java.util.Objects;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * A copy of a credential's secret, in the same {@link SecretStorage}, that its owner wipes: the
 * provider's own, and the one each call keeps for as long as it runs. Closing the credential or
 * another copy leaves it as it is.
 */
final class CredentialCopy implements SentSecret {
    private final SecretBox secret;
    private final int length;
    private final String redacted;

    private CredentialCopy(byte[] bytes, SecretStorage storage, String redacted) {
        this.secret = SecretHolder.allocate(bytes, storage);
        this.length = bytes.length;
        this.redacted = Objects.requireNonNull(redacted, "redacted");
    }

    /**
     * Copies the secret of {@code credential}; a closed one fails with {@code configuration} and the
     * text {@code closedMessage}.
     */
    static CredentialCopy of(ProviderCredential credential, String closedMessage) {
        Function<byte[], CredentialCopy> copy =
                bytes ->
                        new CredentialCopy(
                                bytes, credential.secretStorage(), credential.redactedString());
        try {
            return switch (credential) {
                case ProviderCredential.ApiKey apiKey -> apiKey.withSecretBytes(copy);
                case ProviderCredential.OauthBearer oauth -> oauth.withSecretBytes(copy);
                case ProviderCredential.GcpAdc adc -> adc.withAccessTokenBytes(copy);
            };
        } catch (IllegalStateException _) {
            throw new LlmProviderError.Configuration(closedMessage).toException();
        }
    }

    /** Another copy of this one, which throws {@link IllegalStateException} once it is closed. */
    CredentialCopy copy() {
        return secret.withBytes(bytes -> new CredentialCopy(bytes, secret.storage(), redacted));
    }

    @Override
    public String redacted() {
        return redacted;
    }

    @Override
    public int length() {
        return length;
    }

    @Override
    public <R extends @Nullable Object> R withBytes(Function<byte[], R> fn) {
        return secret.withBytes(fn);
    }

    @Override
    public void close() {
        secret.close();
    }

    @Override
    public String toString() {
        return redacted;
    }
}

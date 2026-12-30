package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.tls.ClientKey;
import io.descoped.llm.client.internal.tls.ClientKeyManager;
import io.descoped.llm.client.internal.tls.Pem;
import io.descoped.llm.client.internal.tls.ProviderTls;
import java.nio.CharBuffer;
import java.security.cert.X509Certificate;
import java.util.Arrays;
import java.util.List;

/**
 * The certificate chain and private key a provider presents to a server that asks for a client
 * certificate ({@code spec/v0.3.md} §6.6), set with {@link ClientOptions.Builder#clientIdentity}.
 *
 * <p>The key is a secret, kept as {@link ProviderCredential} keeps one: in the {@link SecretStorage}
 * chosen, redacted in {@link #toString()}, and wiped on {@link #close()}. A provider reads it once,
 * when it is built, so the identity may be closed right after. The key as the JDK's TLS stack holds
 * it lives until the provider's HTTP client goes, and is not wiped.
 */
public final class ClientIdentity implements AutoCloseable {
    private static final String REDACTED = "<redacted:client_identity>";
    private static final String CHAIN_OPTION = "ClientIdentity.certificateChainPem";
    private static final String KEY = "ClientIdentity.privateKeyPem";

    static {
        ProviderTls.install(ClientIdentity::keyManager);
    }

    private final List<X509Certificate> chain;
    private final SecretBox pkcs8;

    private ClientIdentity(List<X509Certificate> chain, SecretBox pkcs8) {
        this.chain = chain;
        this.pkcs8 = pkcs8;
    }

    /**
     * Creates a validated client identity using {@link SecretStorage#defaultStorage()}.
     *
     * @param certificateChainPem one or more {@code CERTIFICATE} blocks, the client's own first
     * @param privateKeyPem the one unencrypted private key of the first certificate, as {@code
     *     PRIVATE KEY} (PKCS#8), {@code RSA PRIVATE KEY} (PKCS#1) or {@code EC PRIVATE KEY} (SEC1)
     * @return validated client identity
     */
    public static ClientIdentity of(String certificateChainPem, String privateKeyPem) {
        return of(certificateChainPem, privateKeyPem, SecretStorage.defaultStorage());
    }

    /**
     * Creates a validated client identity using the specified {@link SecretStorage}.
     *
     * @param certificateChainPem one or more {@code CERTIFICATE} blocks, the client's own first
     * @param privateKeyPem the one unencrypted private key of the first certificate, as {@code
     *     PRIVATE KEY} (PKCS#8), {@code RSA PRIVATE KEY} (PKCS#1) or {@code EC PRIVATE KEY} (SEC1)
     * @param storage secret storage backend
     * @return validated client identity
     */
    public static ClientIdentity of(
            String certificateChainPem, String privateKeyPem, SecretStorage storage) {
        requireNonNull(privateKeyPem, KEY);
        return of(certificateChainPem, privateKeyPem.toCharArray(), storage);
    }

    /**
     * Creates a validated client identity from a char array using {@link
     * SecretStorage#defaultStorage()}.
     *
     * <p>The supplied {@code privateKeyPem} array is wiped in-place (filled with {@code '\0'})
     * before this method returns, including when validation or storage resolution fails.
     *
     * @param certificateChainPem one or more {@code CERTIFICATE} blocks, the client's own first
     * @param privateKeyPem the private key's PEM characters (wiped in-place before returning)
     * @return validated client identity
     */
    public static ClientIdentity of(String certificateChainPem, char[] privateKeyPem) {
        requireNonNull(privateKeyPem, KEY);
        try {
            return of(certificateChainPem, privateKeyPem, SecretStorage.defaultStorage());
        } finally {
            Arrays.fill(privateKeyPem, '\0');
        }
    }

    /**
     * Creates a validated client identity from a char array using the specified {@link
     * SecretStorage}.
     *
     * <p>The supplied {@code privateKeyPem} array is wiped in-place (filled with {@code '\0'})
     * before this method returns, including when validation fails.
     *
     * @param certificateChainPem one or more {@code CERTIFICATE} blocks, the client's own first
     * @param privateKeyPem the private key's PEM characters (wiped in-place before returning)
     * @param storage secret storage backend
     * @return validated client identity
     */
    public static ClientIdentity of(
            String certificateChainPem, char[] privateKeyPem, SecretStorage storage) {
        requireNonNull(privateKeyPem, KEY);
        try {
            requireNonNull(certificateChainPem, CHAIN_OPTION);
            requireNonNull(storage, "secret storage");
            List<X509Certificate> chain = Pem.certificates(CHAIN_OPTION, certificateChainPem);
            byte[] pkcs8 = ClientKey.pkcs8(chain.getFirst(), CharBuffer.wrap(privateKeyPem));
            try {
                return new ClientIdentity(chain, SecretHolder.allocate(pkcs8, storage));
            } finally {
                Arrays.fill(pkcs8, (byte) 0);
            }
        } finally {
            Arrays.fill(privateKeyPem, '\0');
        }
    }

    private static void requireNonNull(Object value, String name) {
        if (value == null) {
            throw new LlmProviderError.Configuration(name + " must not be null").toException();
        }
    }

    /** What the TLS stack presents, read from the identity once for each provider. */
    private static ClientKeyManager keyManager(ClientIdentity identity) {
        try {
            return identity.pkcs8.withBytes(
                    key ->
                            new ClientKeyManager(
                                    identity.chain,
                                    ClientKey.privateKey(identity.chain.getFirst(), key)));
        } catch (IllegalStateException _) {
            throw new LlmProviderError.Configuration("ClientOptions.clientIdentity has been closed")
                    .toException();
        }
    }

    /**
     * Returns the normative redacted string ({@code <redacted:client_identity>}).
     *
     * @return redacted marker string
     */
    public String redactedString() {
        return REDACTED;
    }

    /**
     * Returns the secret-free {@link SecretStorage} backend that holds the private key.
     *
     * @return secret storage backend
     */
    public SecretStorage secretStorage() {
        return pkcs8.storage();
    }

    /**
     * Returns whether this identity's private key has been closed and wiped.
     *
     * @return {@code true} if closed
     */
    public boolean isClosed() {
        return pkcs8.isClosed();
    }

    /** Wipes and releases the private key held by this identity. */
    @Override
    public void close() {
        pkcs8.close();
    }

    @Override
    public String toString() {
        return REDACTED;
    }
}

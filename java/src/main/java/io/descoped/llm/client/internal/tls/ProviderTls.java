package io.descoped.llm.client.internal.tls;

import io.descoped.llm.client.ClientIdentity;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.error.LlmProviderError;
import java.io.IOException;
import java.security.GeneralSecurityException;
import java.security.KeyStore;
import java.security.cert.X509Certificate;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import javax.net.ssl.KeyManager;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManager;
import javax.net.ssl.TrustManagerFactory;
import org.jspecify.annotations.Nullable;

/**
 * The TLS context of a provider that has trust anchors or a client identity of its own ({@code
 * spec/v0.3.md} §6.6). An identity keeps its key behind its own package, so {@link ClientIdentity}
 * installs the reader when its class is initialized, which is before any identity exists.
 */
public final class ProviderTls {
    private static final String TRUST_ANCHORS = "ClientOptions.trustAnchorsPem";
    private static final AtomicReference<@Nullable Function<ClientIdentity, ClientKeyManager>>
            READER = new AtomicReference<>();

    private ProviderTls() {}

    /**
     * Installs the reader; only the first install counts.
     *
     * @param reader makes the key manager of an identity, or fails with {@code configuration} when
     *     it is closed
     */
    public static void install(Function<ClientIdentity, ClientKeyManager> reader) {
        READER.compareAndSet(null, Objects.requireNonNull(reader, "reader"));
    }

    /**
     * The TLS context of a provider, or {@code null} when neither option is set and the HTTP
     * client's default stays.
     *
     * @param options the client options
     * @param profile the provider's profile
     * @return the context
     */
    public static @Nullable SSLContext context(ClientOptions options, ProviderProfile profile) {
        String anchors = options.trustAnchorsPem();
        ClientIdentity identity = options.clientIdentity();
        if (anchors == null && identity == null) {
            return null;
        }
        if (profile.baseUrl().filter(ProviderTls::isPlainHttp).isPresent()) {
            throw Pem.refused(
                    TRUST_ANCHORS + " and ClientOptions.clientIdentity",
                    "have no effect on an http:// base URL");
        }
        KeyManager[] keys = identity == null ? null : new KeyManager[] {keyManager(identity)};
        List<X509Certificate> trusted =
                anchors == null ? null : Pem.certificates(TRUST_ANCHORS, anchors);
        try {
            SSLContext context = SSLContext.getInstance("TLS");
            // Null keeps the JDK's own: its default roots, and no client certificate.
            context.init(keys, trusted == null ? null : trustManagers(trusted), null);
            return context;
        } catch (GeneralSecurityException | IOException ex) {
            throw new LlmProviderError.Configuration(
                            "the TLS context could not be created: " + ex.getClass().getSimpleName())
                    .toException();
        }
    }

    private static boolean isPlainHttp(String baseUrl) {
        return baseUrl.regionMatches(true, 0, "http://", 0, 7);
    }

    private static ClientKeyManager keyManager(ClientIdentity identity) {
        Function<ClientIdentity, ClientKeyManager> reader = READER.get();
        if (reader == null) {
            throw new LlmProviderError.Internal("the client identity reader is not installed")
                    .toException();
        }
        return reader.apply(identity);
    }

    /** Trusts {@code anchors} and nothing else. */
    private static TrustManager[] trustManagers(List<X509Certificate> anchors)
            throws GeneralSecurityException, IOException {
        KeyStore store = KeyStore.getInstance("PKCS12");
        store.load(null, null);
        for (int i = 0; i < anchors.size(); i++) {
            store.setCertificateEntry("anchor-" + i, anchors.get(i));
        }
        TrustManagerFactory factory = TrustManagerFactory.getInstance("PKIX");
        factory.init(store);
        return factory.getTrustManagers();
    }
}

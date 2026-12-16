package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * Closed, redacting outbound provider credential ({@code spec/v0.1.md} §2.2).
 *
 * <p>By default ({@link SecretStorage#HEAP}), secret bytes at rest are stored in a private mutable
 * {@code byte[]} wiped on {@link #close()} with no optional dependencies or JVM flags required.
 * Callers requiring off-heap guarded native memory may opt into {@link SecretStorage#SAFE_BUFFERS}
 * via {@code -D}{@value SecretStorage#SYSTEM_PROPERTY}{@code =true} or the {@link SecretStorage}
 * factory overloads when optional {@code io.descoped.safe:safe-buffers} is present. Because {@code
 * HttpRequest.Builder#header(String, String)} requires a {@code String}, each outbound HTTP request
 * briefly materializes a header string on the JVM heap inside a scoped callback. {@link
 * Object#toString()} always returns {@code <redacted:kind>} and never reveals secret bytes.
 */
public sealed interface ProviderCredential extends AutoCloseable
        permits ProviderCredential.ApiKey,
                ProviderCredential.OauthBearer,
                ProviderCredential.GcpAdc {

    /**
     * Returns the secret-free auth mode projection safe for health/status output.
     *
     * @return provider auth mode
     */
    ProviderAuthMode authMode();

    /**
     * Returns the normative redacted string ({@code <redacted:kind>}).
     *
     * @return redacted marker string
     */
    String redactedString();

    /**
     * Returns the secret-free {@link SecretStorage} backend backing this credential.
     *
     * @return secret storage backend
     */
    SecretStorage secretStorage();

    /**
     * Returns whether this credential's secret memory has been closed and wiped.
     *
     * @return {@code true} if closed
     */
    boolean isClosed();

    /** Wipes and releases all secret memory held by this credential. */
    @Override
    void close();

    /**
     * Creates a validated {@code api_key} credential using {@link SecretStorage#defaultStorage()}.
     *
     * @param key API key string
     * @return validated API key credential
     */
    static ApiKey apiKey(String key) {
        return apiKey(key, SecretStorage.defaultStorage());
    }

    /**
     * Creates a validated {@code api_key} credential using the specified {@link SecretStorage}.
     *
     * @param key API key string
     * @param storage secret storage backend
     * @return validated API key credential
     */
    static ApiKey apiKey(String key, SecretStorage storage) {
        requireStorage(storage);
        validateHeaderSecret(key, "api_key");
        byte[] utf8 = key.getBytes(StandardCharsets.UTF_8);
        try {
            return new ApiKey(SecretHolder.allocate(utf8, storage));
        } finally {
            Arrays.fill(utf8, (byte) 0);
        }
    }

    /**
     * Creates a validated {@code api_key} credential from a char array using {@link
     * SecretStorage#defaultStorage()}.
     *
     * <p>The supplied {@code key} array is wiped in-place (filled with {@code '\0'}) before this
     * method returns, including when validation or storage resolution fails.
     *
     * @param key API key characters (wiped in-place before returning)
     * @return validated API key credential
     */
    static ApiKey apiKey(char[] key) {
        if (key == null) {
            throw new LlmProviderError.Configuration("api_key must not be null").toException();
        }
        try {
            return apiKey(key, SecretStorage.defaultStorage());
        } finally {
            Arrays.fill(key, '\0');
        }
    }

    /**
     * Creates a validated {@code api_key} credential from a char array using the specified {@link
     * SecretStorage}.
     *
     * <p>The supplied {@code key} array is wiped in-place (filled with {@code '\0'}) before this
     * method returns, including when validation fails.
     *
     * @param key API key characters (wiped in-place before returning)
     * @param storage secret storage backend
     * @return validated API key credential
     */
    static ApiKey apiKey(char[] key, SecretStorage storage) {
        if (key == null) {
            throw new LlmProviderError.Configuration("api_key must not be null").toException();
        }
        try {
            requireStorage(storage);
            validateHeaderSecretChars(key, "api_key");
            return new ApiKey(SecretHolder.allocateChars(key, storage));
        } finally {
            Arrays.fill(key, '\0');
        }
    }

    /**
     * Creates a validated {@code oauth_bearer} credential using {@link
     * SecretStorage#defaultStorage()}.
     *
     * @param token OAuth bearer token string
     * @return validated OAuth bearer credential
     */
    static OauthBearer oauthBearer(String token) {
        return oauthBearer(token, SecretStorage.defaultStorage());
    }

    /**
     * Creates a validated {@code oauth_bearer} credential using the specified {@link
     * SecretStorage}.
     *
     * @param token OAuth bearer token string
     * @param storage secret storage backend
     * @return validated OAuth bearer credential
     */
    static OauthBearer oauthBearer(String token, SecretStorage storage) {
        requireStorage(storage);
        validateHeaderSecret(token, "oauth_bearer");
        byte[] utf8 = token.getBytes(StandardCharsets.UTF_8);
        try {
            return new OauthBearer(SecretHolder.allocate(utf8, storage));
        } finally {
            Arrays.fill(utf8, (byte) 0);
        }
    }

    /**
     * Creates a validated {@code oauth_bearer} credential from a char array using {@link
     * SecretStorage#defaultStorage()}.
     *
     * <p>The supplied {@code token} array is wiped in-place (filled with {@code '\0'}) before this
     * method returns, including when validation or storage resolution fails.
     *
     * @param token OAuth bearer token characters (wiped in-place before returning)
     * @return validated OAuth bearer credential
     */
    static OauthBearer oauthBearer(char[] token) {
        if (token == null) {
            throw new LlmProviderError.Configuration("oauth_bearer must not be null").toException();
        }
        try {
            return oauthBearer(token, SecretStorage.defaultStorage());
        } finally {
            Arrays.fill(token, '\0');
        }
    }

    /**
     * Creates a validated {@code oauth_bearer} credential from a char array using the specified
     * {@link SecretStorage}.
     *
     * <p>The supplied {@code token} array is wiped in-place (filled with {@code '\0'}) before this
     * method returns, including when validation fails.
     *
     * @param token OAuth bearer token characters (wiped in-place before returning)
     * @param storage secret storage backend
     * @return validated OAuth bearer credential
     */
    static OauthBearer oauthBearer(char[] token, SecretStorage storage) {
        if (token == null) {
            throw new LlmProviderError.Configuration("oauth_bearer must not be null").toException();
        }
        try {
            requireStorage(storage);
            validateHeaderSecretChars(token, "oauth_bearer");
            return new OauthBearer(SecretHolder.allocateChars(token, storage));
        } finally {
            Arrays.fill(token, '\0');
        }
    }

    /**
     * Creates a validated {@code gcp_adc} credential for Google Vertex AI using {@link
     * SecretStorage#defaultStorage()}.
     *
     * @param project GCP project identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param location GCP location identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param accessToken optional bearer access token
     * @return validated GCP ADC credential
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    static GcpAdc gcpAdc(String project, String location, @Nullable String accessToken) {
        return gcpAdc(project, location, accessToken, SecretStorage.defaultStorage());
    }

    /**
     * Creates a validated {@code gcp_adc} credential for Google Vertex AI using the specified {@link
     * SecretStorage}.
     *
     * @param project GCP project identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param location GCP location identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param accessToken optional bearer access token
     * @param storage secret storage backend
     * @return validated GCP ADC credential
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    static GcpAdc gcpAdc(
            String project, String location, @Nullable String accessToken, SecretStorage storage) {
        requireStorage(storage);
        if (!isValidGcpLabel(project)) {
            throw new LlmProviderError.Configuration(
                            "gcp_adc project must match ^[a-z0-9][a-z0-9-]{0,62}$")
                    .toException();
        }
        if (!isValidGcpLabel(location)) {
            throw new LlmProviderError.Configuration(
                            "gcp_adc location must match ^[a-z0-9][a-z0-9-]{0,62}$")
                    .toException();
        }
        SecretBox secret = null;
        if (accessToken != null) {
            validateHeaderSecret(accessToken, "gcp_adc.access_token");
            byte[] utf8 = accessToken.getBytes(StandardCharsets.UTF_8);
            try {
                secret = SecretHolder.allocate(utf8, storage);
            } finally {
                Arrays.fill(utf8, (byte) 0);
            }
        }
        return new GcpAdc(project, location, secret, storage);
    }

    /**
     * Validates a GCP project/location label against {@code ^[a-z0-9][a-z0-9-]{0,62}$}.
     *
     * @param s candidate label
     * @return {@code true} if valid
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    static boolean isValidGcpLabel(@Nullable String s) {
        if (s == null || s.isEmpty() || s.length() > 63) {
            return false;
        }
        char first = s.charAt(0);
        if (!((first >= 'a' && first <= 'z') || (first >= '0' && first <= '9'))) {
            return false;
        }
        for (int i = 1; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')) {
                return false;
            }
        }
        return true;
    }

    private static void requireStorage(SecretStorage storage) {
        if (storage == null) {
            throw new LlmProviderError.Configuration("secret storage must not be null")
                    .toException();
        }
    }

    private static void validateHeaderSecret(String val, String label) {
        if (val == null || val.trim().isEmpty()) {
            throw new LlmProviderError.Configuration(
                            label + " must not be empty or whitespace")
                    .toException();
        }
        for (int i = 0; i < val.length(); i++) {
            char c = val.charAt(i);
            if (c < 0x20 || c >= 0x7f) {
                throw new LlmProviderError.Configuration(
                                label + " must contain only printable ASCII characters")
                        .toException();
            }
        }
        if (val.charAt(0) == ' ' || val.charAt(val.length() - 1) == ' ') {
            throw new LlmProviderError.Configuration(label + " must not start or end with a space")
                    .toException();
        }
    }

    private static void validateHeaderSecretChars(char[] val, String label) {
        boolean allWhitespace = true;
        for (char c : val) {
            if (c < 0x20 || c >= 0x7f) {
                throw new LlmProviderError.Configuration(
                                label + " must contain only printable ASCII characters")
                        .toException();
            }
            if (!Character.isWhitespace(c)) {
                allWhitespace = false;
            }
        }
        if (val.length == 0 || allWhitespace) {
            throw new LlmProviderError.Configuration(
                            label + " must not be empty or whitespace")
                    .toException();
        }
        if (val[0] == ' ' || val[val.length - 1] == ' ') {
            throw new LlmProviderError.Configuration(label + " must not start or end with a space")
                    .toException();
        }
    }

    /** API key credential backed by a {@link SecretStorage} secret box. */
    final class ApiKey implements ProviderCredential {
        private final SecretBox secret;
        private volatile boolean closed;

        ApiKey(SecretBox secret) {
            this.secret = Objects.requireNonNull(secret, "secret");
        }

        @Override
        public ProviderAuthMode authMode() {
            return ProviderAuthMode.API_KEY;
        }

        @Override
        public String redactedString() {
            return "<redacted:api_key>";
        }

        @Override
        public SecretStorage secretStorage() {
            return secret.storage();
        }

        @Override
        public boolean isClosed() {
            return closed;
        }

        @Override
        public void close() {
            if (!closed) {
                closed = true;
                secret.close();
            }
        }

        <R extends @Nullable Object> R withSecretBytes(Function<byte[], R> fn) {
            if (closed) {
                throw new IllegalStateException("ProviderCredential has been closed and wiped");
            }
            return secret.withBytes(fn);
        }

        @Override
        public String toString() {
            return redactedString();
        }
    }

    /** OAuth Bearer token credential backed by a {@link SecretStorage} secret box. */
    final class OauthBearer implements ProviderCredential {
        private final SecretBox secret;
        private volatile boolean closed;

        OauthBearer(SecretBox secret) {
            this.secret = Objects.requireNonNull(secret, "secret");
        }

        @Override
        public ProviderAuthMode authMode() {
            return ProviderAuthMode.OAUTH_BEARER;
        }

        @Override
        public String redactedString() {
            return "<redacted:oauth_bearer>";
        }

        @Override
        public SecretStorage secretStorage() {
            return secret.storage();
        }

        @Override
        public boolean isClosed() {
            return closed;
        }

        @Override
        public void close() {
            if (!closed) {
                closed = true;
                secret.close();
            }
        }

        <R extends @Nullable Object> R withSecretBytes(Function<byte[], R> fn) {
            if (closed) {
                throw new IllegalStateException("ProviderCredential has been closed and wiped");
            }
            return secret.withBytes(fn);
        }

        @Override
        public String toString() {
            return redactedString();
        }
    }

    /** Google Cloud Application Default Credentials for Vertex AI. */
    final class GcpAdc implements ProviderCredential {
        private final String project;
        private final String location;
        private final @Nullable SecretBox accessTokenSecret;
        private final SecretStorage storage;
        private volatile boolean closed;

        GcpAdc(
                String project,
                String location,
                @Nullable SecretBox accessTokenSecret,
                SecretStorage storage) {
            this.project = Objects.requireNonNull(project, "project");
            this.location = Objects.requireNonNull(location, "location");
            this.accessTokenSecret = accessTokenSecret;
            this.storage = Objects.requireNonNull(storage, "storage");
        }

        static GcpAdc fromChars(String project, String location, char @Nullable [] accessToken) {
            try {
                SecretStorage storage = SecretStorage.defaultStorage();
                requireStorage(storage);
                if (!isValidGcpLabel(project)) {
                    throw new LlmProviderError.Configuration(
                                    "gcp_adc project must match ^[a-z0-9][a-z0-9-]{0,62}$")
                            .toException();
                }
                if (!isValidGcpLabel(location)) {
                    throw new LlmProviderError.Configuration(
                                    "gcp_adc location must match ^[a-z0-9][a-z0-9-]{0,62}$")
                            .toException();
                }
                SecretBox secret = null;
                if (accessToken != null) {
                    validateHeaderSecretChars(accessToken, "gcp_adc.access_token");
                    secret = SecretHolder.allocateChars(accessToken, storage);
                }
                return new GcpAdc(project, location, secret, storage);
            } finally {
                if (accessToken != null) {
                    Arrays.fill(accessToken, '\0');
                }
            }
        }

        /**
         * Returns the validated non-secret GCP project identifier.
         *
         * @return project ID
         */
        public String project() {
            return project;
        }

        /**
         * Returns the validated non-secret GCP location identifier.
         *
         * @return location ID
         */
        public String location() {
            return location;
        }

        /**
         * Returns whether an access token was supplied.
         *
         * @return {@code true} if an access token is present
         */
        public boolean hasAccessToken() {
            return accessTokenSecret != null;
        }

        @Override
        public ProviderAuthMode authMode() {
            return ProviderAuthMode.GCP_ADC;
        }

        @Override
        public String redactedString() {
            return "<redacted:gcp_adc>";
        }

        @Override
        public SecretStorage secretStorage() {
            return storage;
        }

        @Override
        public boolean isClosed() {
            return closed;
        }

        @Override
        public void close() {
            if (!closed) {
                closed = true;
                if (accessTokenSecret != null) {
                    accessTokenSecret.close();
                }
            }
        }

        <R extends @Nullable Object> R withAccessTokenBytes(Function<byte[], R> fn) {
            if (closed) {
                throw new IllegalStateException("ProviderCredential has been closed and wiped");
            }
            if (accessTokenSecret == null) {
                throw new LlmProviderError.Configuration(
                                "gcp_adc credential requires an access_token")
                        .toException();
            }
            return accessTokenSecret.withBytes(fn);
        }

        @Override
        public String toString() {
            return redactedString();
        }
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.internal.adapters.AnthropicProvider;
import io.descoped.llm.client.internal.adapters.GeminiProvider;
import io.descoped.llm.client.internal.adapters.OpenAiChatProvider;
import io.descoped.llm.client.internal.adapters.OpenAiResponsesProvider;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Factory creating concrete {@link LlmProvider} adapters from a validated {@link ProviderProfile},
 * optional {@link ProviderCredential}, and {@link ClientOptions}, failing closed on incompatible
 * or closed credentials ({@code spec/v0.1.md} §1.5, §7).
 *
 * <p>Each constructed provider copies secret bytes into its own provider-owned secret box using
 * the credential's {@link SecretStorage} backend so the caller may safely close its
 * {@link ProviderCredential} immediately after construction; calling {@link LlmProvider#close()}
 * wipes the provider-owned secret memory.
 */
public final class LlmProviders {
    private LlmProviders() {}

    /**
     * Constructs the concrete {@link LlmProvider} for {@code profile} with default
     * {@link ClientOptions}.
     *
     * @param profile validated provider profile
     * @param credential optional credential (null allowed only for authless loopback
     *     {@code openai_compatible})
     * @return concrete provider adapter
     */
    public static LlmProvider create(ProviderProfile profile, ProviderCredential credential) {
        return create(profile, credential, ClientOptions.DEFAULTS);
    }

    /**
     * Constructs the concrete {@link LlmProvider} for {@code profile} and {@code options}.
     *
     * @param profile validated provider profile
     * @param credential optional credential (null allowed only for authless loopback
     *     {@code openai_compatible})
     * @param options client options
     * @return concrete provider adapter
     * @throws io.descoped.llm.client.error.LlmProviderException with
     *     {@link LlmProviderError.Configuration} if the credential is missing, closed, or
     *     incompatible
     */
    public static LlmProvider create(
            ProviderProfile profile, ProviderCredential credential, ClientOptions options) {
        Objects.requireNonNull(profile, "profile");
        ClientOptions opts = options == null ? ClientOptions.DEFAULTS : options;
        if (credential != null && credential.isClosed()) {
            throw new LlmProviderError.Configuration("credential has been closed").toException();
        }

        return switch (profile.kind()) {
            case OPENAI -> createOpenAi(profile, credential, opts);
            case OPENAI_COMPATIBLE -> createOpenAiCompatible(profile, credential, opts);
            case OPENROUTER -> createOpenRouter(profile, credential, opts);
            case GEMINI -> createGemini(profile, credential, opts);
            case ANTHROPIC -> createAnthropic(profile, credential, opts);
        };
    }

    private static LlmProvider createOpenAi(
            ProviderProfile profile, ProviderCredential credential, ClientOptions opts) {
        if (credential == null) {
            throw new LlmProviderError.Configuration(
                            "openai provider requires an api_key credential")
                    .toException();
        }
        if (!(credential instanceof ProviderCredential.ApiKey apiKey)) {
            throw new LlmProviderError.Configuration(
                            "openai provider requires api_key credential, got "
                                    + credential.authMode().wireValue())
                    .toException();
        }
        AdapterSupport.AuthHeaderApplier applier =
                new OwnedSecretHeaderApplier(copyOwnedSecret(apiKey), "authorization", "Bearer ");
        try {
            return new OpenAiResponsesProvider(profile, apiKey.authMode(), applier, opts);
        } catch (RuntimeException ex) {
            applier.close();
            throw ex;
        }
    }

    private static LlmProvider createOpenAiCompatible(
            ProviderProfile profile, ProviderCredential credential, ClientOptions opts) {
        OpenAiChatProvider.ChatDialect dialect =
                profile.isAzure()
                        ? OpenAiChatProvider.ChatDialect.AZURE
                        : OpenAiChatProvider.ChatDialect.GENERIC_COMPAT;
        if (profile.credentialRef().isPresent() && credential == null) {
            throw new LlmProviderError.Configuration("profile requires a credential").toException();
        }
        if (credential == null) {
            return new OpenAiChatProvider(
                    profile,
                    ProviderAuthMode.UNSPECIFIED,
                    AdapterSupport.AuthHeaderApplier.NONE,
                    dialect,
                    opts);
        }
        if (!(credential instanceof ProviderCredential.ApiKey apiKey)) {
            throw new LlmProviderError.Configuration(
                            "openai_compatible requires api_key credential, got "
                                    + credential.authMode().wireValue())
                    .toException();
        }
        AdapterSupport.AuthHeaderApplier applier =
                switch (dialect) {
                    case AZURE ->
                            new OwnedSecretHeaderApplier(copyOwnedSecret(apiKey), "api-key", "");
                    case GENERIC_COMPAT, OPENROUTER ->
                            new OwnedSecretHeaderApplier(
                                    copyOwnedSecret(apiKey), "authorization", "Bearer ");
                };
        try {
            return new OpenAiChatProvider(profile, apiKey.authMode(), applier, dialect, opts);
        } catch (RuntimeException ex) {
            applier.close();
            throw ex;
        }
    }

    private static LlmProvider createOpenRouter(
            ProviderProfile profile, ProviderCredential credential, ClientOptions opts) {
        if (credential == null) {
            throw new LlmProviderError.Configuration("openrouter requires an api_key credential")
                    .toException();
        }
        if (!(credential instanceof ProviderCredential.ApiKey apiKey)) {
            throw new LlmProviderError.Configuration(
                            "openrouter requires api_key credential, got "
                                    + credential.authMode().wireValue())
                    .toException();
        }
        AdapterSupport.AuthHeaderApplier applier =
                new OwnedSecretHeaderApplier(copyOwnedSecret(apiKey), "authorization", "Bearer ");
        try {
            return new OpenAiChatProvider(
                    profile,
                    apiKey.authMode(),
                    applier,
                    OpenAiChatProvider.ChatDialect.OPENROUTER,
                    opts);
        } catch (RuntimeException ex) {
            applier.close();
            throw ex;
        }
    }

    private static LlmProvider createGemini(
            ProviderProfile profile, ProviderCredential credential, ClientOptions opts) {
        if (credential == null) {
            throw new LlmProviderError.Configuration("gemini provider requires a credential")
                    .toException();
        }
        return switch (credential) {
            case ProviderCredential.ApiKey apiKey -> {
                AdapterSupport.AuthHeaderApplier applier =
                        new OwnedSecretHeaderApplier(
                                copyOwnedSecret(apiKey), "x-goog-api-key", "");
                try {
                    yield new GeminiProvider(profile, apiKey.authMode(), applier, null, opts);
                } catch (RuntimeException ex) {
                    applier.close();
                    throw ex;
                }
            }
            case ProviderCredential.OauthBearer oauth -> {
                AdapterSupport.AuthHeaderApplier applier =
                        new OwnedSecretHeaderApplier(
                                copyOwnedSecret(oauth), "authorization", "Bearer ");
                try {
                    yield new GeminiProvider(profile, oauth.authMode(), applier, null, opts);
                } catch (RuntimeException ex) {
                    applier.close();
                    throw ex;
                }
            }
            case ProviderCredential.GcpAdc adc -> {
                if (!adc.hasAccessToken()) {
                    throw new LlmProviderError.Configuration(
                                    "gcp_adc credential requires an access_token")
                            .toException();
                }
                AdapterSupport.AuthHeaderApplier applier =
                        new OwnedSecretHeaderApplier(
                                copyOwnedSecret(adc), "authorization", "Bearer ");
                try {
                    yield new GeminiProvider(
                            profile,
                            adc.authMode(),
                            applier,
                            new GeminiProvider.VertexTarget(adc.project(), adc.location()),
                            opts);
                } catch (RuntimeException ex) {
                    applier.close();
                    throw ex;
                }
            }
        };
    }

    private static LlmProvider createAnthropic(
            ProviderProfile profile, ProviderCredential credential, ClientOptions opts) {
        if (credential == null) {
            throw new LlmProviderError.Configuration("anthropic provider requires a credential")
                    .toException();
        }
        return switch (credential) {
            case ProviderCredential.ApiKey apiKey -> {
                AdapterSupport.AuthHeaderApplier applier =
                        new OwnedSecretHeaderApplier(copyOwnedSecret(apiKey), "x-api-key", "");
                try {
                    yield new AnthropicProvider(profile, apiKey.authMode(), applier, false, opts);
                } catch (RuntimeException ex) {
                    applier.close();
                    throw ex;
                }
            }
            case ProviderCredential.OauthBearer oauth -> {
                AdapterSupport.AuthHeaderApplier applier =
                        new OwnedSecretHeaderApplier(
                                copyOwnedSecret(oauth), "authorization", "Bearer ");
                try {
                    yield new AnthropicProvider(profile, oauth.authMode(), applier, true, opts);
                } catch (RuntimeException ex) {
                    applier.close();
                    throw ex;
                }
            }
            case ProviderCredential.GcpAdc adc ->
                    throw new LlmProviderError.Configuration(
                                    "anthropic provider rejects credential auth mode '"
                                            + adc.authMode().wireValue()
                                            + "'")
                            .toException();
        };
    }

    private static SecretBox copyOwnedSecret(ProviderCredential credential) {
        if (credential.isClosed()) {
            throw new LlmProviderError.Configuration("credential has been closed").toException();
        }
        SecretStorage storage = credential.secretStorage();
        try {
            return switch (credential) {
                case ProviderCredential.ApiKey apiKey ->
                        apiKey.withSecretBytes(bytes -> cloneToOwnedSecret(bytes, storage));
                case ProviderCredential.OauthBearer oauth ->
                        oauth.withSecretBytes(bytes -> cloneToOwnedSecret(bytes, storage));
                case ProviderCredential.GcpAdc adc ->
                        adc.withAccessTokenBytes(bytes -> cloneToOwnedSecret(bytes, storage));
            };
        } catch (IllegalStateException ex) {
            throw new LlmProviderError.Configuration("credential has been closed").toException();
        }
    }

    private static SecretBox cloneToOwnedSecret(byte[] bytes, SecretStorage storage) {
        byte[] copy = Arrays.copyOf(bytes, bytes.length);
        try {
            return SecretHolder.allocate(copy, storage);
        } finally {
            Arrays.fill(copy, (byte) 0);
        }
    }

    private static final class OwnedSecretHeaderApplier
            implements AdapterSupport.AuthHeaderApplier {
        private final SecretBox ownedSecret;
        private final String headerName;
        private final String valuePrefix;
        private final AtomicBoolean closed = new AtomicBoolean(false);

        OwnedSecretHeaderApplier(SecretBox ownedSecret, String headerName, String valuePrefix) {
            this.ownedSecret = Objects.requireNonNull(ownedSecret, "ownedSecret");
            this.headerName = Objects.requireNonNull(headerName, "headerName");
            this.valuePrefix = Objects.requireNonNull(valuePrefix, "valuePrefix");
        }

        @Override
        public void apply(HttpRequest.Builder builder) {
            if (closed.get()) {
                throw new LlmProviderError.Configuration("provider has been closed").toException();
            }
            try {
                ownedSecret.withBytes(
                        bytes -> {
                            String raw = new String(bytes, StandardCharsets.UTF_8);
                            String value = valuePrefix.isEmpty() ? raw : valuePrefix + raw;
                            try {
                                builder.header(headerName, value);
                            } catch (IllegalArgumentException ex) {
                                throw new LlmProviderError.Configuration(
                                                "credential contains invalid HTTP header bytes")
                                        .toException();
                            }
                            return null;
                        });
            } catch (IllegalStateException ex) {
                throw new LlmProviderError.Configuration("provider has been closed").toException();
            }
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                ownedSecret.close();
            }
        }
    }
}

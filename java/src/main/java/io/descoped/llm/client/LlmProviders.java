package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.internal.adapters.AnthropicProvider;
import io.descoped.llm.client.internal.adapters.GeminiProvider;
import io.descoped.llm.client.internal.adapters.OpenAiChatProvider;
import io.descoped.llm.client.internal.adapters.OpenAiResponsesProvider;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/**
 * Factory creating concrete {@link LlmProvider} adapters from a validated {@link ProviderProfile},
 * optional {@link ProviderCredential}, and {@link ClientOptions}, failing closed on incompatible
 * credential kinds ({@code spec/v0.1.md} §1.5, §7).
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
     *     {@link LlmProviderError.Configuration} if the credential is missing or incompatible
     */
    public static LlmProvider create(
            ProviderProfile profile, ProviderCredential credential, ClientOptions options) {
        Objects.requireNonNull(profile, "profile");
        ClientOptions opts = options == null ? ClientOptions.DEFAULTS : options;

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
                rb ->
                        apiKey.withSecretBytes(
                                bytes -> {
                                    rb.header(
                                            "authorization",
                                            "Bearer " + new String(bytes, StandardCharsets.UTF_8));
                                    return null;
                                });
        return new OpenAiResponsesProvider(profile, apiKey.authMode(), applier, opts);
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
                            rb ->
                                    apiKey.withSecretBytes(
                                            bytes -> {
                                                rb.header(
                                                        "api-key",
                                                        new String(bytes, StandardCharsets.UTF_8));
                                                return null;
                                            });
                    case GENERIC_COMPAT, OPENROUTER ->
                            rb ->
                                    apiKey.withSecretBytes(
                                            bytes -> {
                                                rb.header(
                                                        "authorization",
                                                        "Bearer "
                                                                + new String(
                                                                        bytes,
                                                                        StandardCharsets.UTF_8));
                                                return null;
                                            });
                };
        return new OpenAiChatProvider(profile, apiKey.authMode(), applier, dialect, opts);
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
                rb ->
                        apiKey.withSecretBytes(
                                bytes -> {
                                    rb.header(
                                            "authorization",
                                            "Bearer " + new String(bytes, StandardCharsets.UTF_8));
                                    return null;
                                });
        return new OpenAiChatProvider(
                profile,
                apiKey.authMode(),
                applier,
                OpenAiChatProvider.ChatDialect.OPENROUTER,
                opts);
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
                        rb ->
                                apiKey.withSecretBytes(
                                        bytes -> {
                                            rb.header(
                                                    "x-goog-api-key",
                                                    new String(bytes, StandardCharsets.UTF_8));
                                            return null;
                                        });
                yield new GeminiProvider(profile, apiKey.authMode(), applier, null, opts);
            }
            case ProviderCredential.OauthBearer oauth -> {
                AdapterSupport.AuthHeaderApplier applier =
                        rb ->
                                oauth.withSecretBytes(
                                        bytes -> {
                                            rb.header(
                                                    "authorization",
                                                    "Bearer "
                                                            + new String(
                                                                    bytes, StandardCharsets.UTF_8));
                                            return null;
                                        });
                yield new GeminiProvider(profile, oauth.authMode(), applier, null, opts);
            }
            case ProviderCredential.GcpAdc adc -> {
                if (!adc.hasAccessToken()) {
                    throw new LlmProviderError.Configuration(
                                    "gcp_adc credential requires an access_token")
                            .toException();
                }
                AdapterSupport.AuthHeaderApplier applier =
                        rb ->
                                adc.withAccessTokenBytes(
                                        bytes -> {
                                            rb.header(
                                                    "authorization",
                                                    "Bearer "
                                                            + new String(
                                                                    bytes, StandardCharsets.UTF_8));
                                            return null;
                                        });
                yield new GeminiProvider(
                        profile,
                        adc.authMode(),
                        applier,
                        new GeminiProvider.VertexTarget(adc.project(), adc.location()),
                        opts);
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
                        rb ->
                                apiKey.withSecretBytes(
                                        bytes -> {
                                            rb.header(
                                                    "x-api-key",
                                                    new String(bytes, StandardCharsets.UTF_8));
                                            return null;
                                        });
                yield new AnthropicProvider(profile, apiKey.authMode(), applier, false, opts);
            }
            case ProviderCredential.OauthBearer oauth -> {
                AdapterSupport.AuthHeaderApplier applier =
                        rb ->
                                oauth.withSecretBytes(
                                        bytes -> {
                                            rb.header(
                                                    "authorization",
                                                    "Bearer "
                                                            + new String(
                                                                    bytes, StandardCharsets.UTF_8));
                                            return null;
                                        });
                yield new AnthropicProvider(profile, oauth.authMode(), applier, true, opts);
            }
            case ProviderCredential.GcpAdc adc ->
                    throw new LlmProviderError.Configuration(
                                    "anthropic provider rejects credential auth mode '"
                                            + adc.authMode().wireValue()
                                            + "'")
                            .toException();
        };
    }
}

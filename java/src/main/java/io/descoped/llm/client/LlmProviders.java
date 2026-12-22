package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.internal.adapters.AnthropicProvider;
import io.descoped.llm.client.internal.adapters.GeminiProvider;
import io.descoped.llm.client.internal.adapters.OpenAiChatProvider;
import io.descoped.llm.client.internal.adapters.OpenAiResponsesProvider;
import io.descoped.llm.client.internal.adapters.SystemOneProvider;
import io.descoped.llm.client.internal.observer.ObservedProvider;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import org.jspecify.annotations.Nullable;

/**
 * Factory creating concrete {@link Provider} adapters from a validated {@link ProviderProfile},
 * optional {@link ProviderCredential}, and {@link ClientOptions}, failing closed on incompatible
 * or closed credentials ({@code spec/v0.3.md} §1.5, §7).
 *
 * <p>Each constructed provider copies secret bytes into its own provider-owned secret box using
 * the credential's {@link SecretStorage} backend so the caller may safely close its
 * {@link ProviderCredential} immediately after construction; calling {@link Provider#close()}
 * wipes the provider-owned secret memory. A chat call goes through the provider's {@link
 * Provider#chat()}, and a decision through the {@link Provider#decider()} of a {@code
 * system_one}, {@code openrouter} or {@code openai} provider ({@code spec/v0.3.md} §2.5).
 */
public final class LlmProviders {
    private static final String CREDENTIAL_CLOSED = "credential has been closed";
    private static final String VERTEX_TOKEN_REQUIRED =
            "geminiVertex requires a non-empty accessToken";

    private LlmProviders() {}

    /**
     * Constructs the concrete {@link Provider} for {@code profile} with default
     * {@link ClientOptions}.
     *
     * @param profile validated provider profile
     * @param credential optional credential (null allowed only for authless loopback
     *     {@code openai_compatible} and {@code system_one})
     * @return concrete provider adapter
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider create(
            ProviderProfile profile, @Nullable ProviderCredential credential) {
        return create(profile, credential, ClientOptions.DEFAULTS);
    }

    /**
     * Constructs the concrete {@link Provider} for {@code profile} and {@code options}.
     *
     * @param profile validated provider profile
     * @param credential optional credential (null allowed only for authless loopback
     *     {@code openai_compatible} and {@code system_one})
     * @param options client options
     * @return concrete provider adapter
     * @throws io.descoped.llm.client.error.LlmProviderException with
     *     {@link LlmProviderError.Configuration} if the credential is missing, closed, or
     *     incompatible
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider create(
            ProviderProfile profile,
            @Nullable ProviderCredential credential,
            @Nullable ClientOptions options) {
        Objects.requireNonNull(profile, "profile");
        ClientOptions opts = options == null ? ClientOptions.DEFAULTS : options;
        if (credential != null && credential.isClosed()) {
            throw new LlmProviderError.Configuration(CREDENTIAL_CLOSED).toException();
        }

        Provider provider =
                switch (profile.kind()) {
                    case OPENAI -> createOpenAi(profile, credential, opts);
                    case OPENAI_COMPATIBLE -> createOpenAiCompatible(profile, credential, opts);
                    case OPENROUTER -> createOpenRouter(profile, credential, opts);
                    case GEMINI -> createGemini(profile, credential, opts);
                    case ANTHROPIC -> createAnthropic(profile, credential, opts);
                    case SYSTEM_ONE -> createSystemOne(profile, credential, opts);
                };
        return opts.observer() == null
                ? provider
                : new ObservedProvider(provider, opts.observer(), profile.id(), profile.kind());
    }

    /**
     * Direct factory for vendor OpenAI (Responses API) using default options
     * ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey OpenAI API key
     * @return concrete OpenAI provider owning its own secret copy
     */
    public static Provider openai(String apiKey) {
        return openai(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for vendor OpenAI (Responses API) from a char array using default options.
     * The supplied {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param apiKey OpenAI API key characters (wiped in-place)
     * @return concrete OpenAI provider owning its own secret copy
     */
    public static Provider openai(char[] apiKey) {
        return openai(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for vendor OpenAI (Responses API) with optional base URL override and client
     * options ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey OpenAI API key
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenAI provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openai(
            String apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder("openai", ProviderKind.OPENAI)
                                .baseUrl(baseUrl)
                                .build());
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for vendor OpenAI (Responses API) from a char array with optional base URL
     * override and client options. The supplied {@code apiKey} array is wiped in-place before
     * returning, including on error.
     *
     * @param apiKey OpenAI API key characters (wiped in-place)
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenAI provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openai(
            char[] apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        try {
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder("openai", ProviderKind.OPENAI)
                                    .baseUrl(baseUrl)
                                    .build());
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    /**
     * Direct factory for Google Gemini (Developer API) using default options
     * ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey Gemini API key
     * @return concrete Gemini provider owning its own secret copy
     */
    public static Provider gemini(String apiKey) {
        return gemini(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Google Gemini (Developer API) from a char array using default options.
     * The supplied {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param apiKey Gemini API key characters (wiped in-place)
     * @return concrete Gemini provider owning its own secret copy
     */
    public static Provider gemini(char[] apiKey) {
        return gemini(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Google Gemini (Developer API) with optional base URL override and client
     * options ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey Gemini API key
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Gemini provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider gemini(
            String apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder("gemini", ProviderKind.GEMINI)
                                .baseUrl(baseUrl)
                                .build());
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for Google Gemini (Developer API) from a char array with optional base URL
     * override and client options. The supplied {@code apiKey} array is wiped in-place before
     * returning, including on error.
     *
     * @param apiKey Gemini API key characters (wiped in-place)
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Gemini provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider gemini(
            char[] apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        try {
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder("gemini", ProviderKind.GEMINI)
                                    .baseUrl(baseUrl)
                                    .build());
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    /**
     * Direct factory for Google Gemini on Vertex AI ({@code gcp_adc}) using default options
     * ({@code spec/v0.3.md} §4.3). Requires a non-empty {@code accessToken} eagerly.
     *
     * @param project GCP project identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param location GCP location identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param accessToken non-empty OAuth2 bearer access token
     * @return concrete Gemini Vertex provider owning its own secret copy
     */
    public static Provider geminiVertex(String project, String location, String accessToken) {
        return geminiVertex(project, location, accessToken, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Google Gemini on Vertex AI ({@code gcp_adc}) from a char array using
     * default options. Requires a non-empty {@code accessToken} eagerly; wipes {@code accessToken}
     * in-place before returning, including on error.
     *
     * @param project GCP project identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param location GCP location identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param accessToken non-empty OAuth2 bearer access token characters (wiped in-place)
     * @return concrete Gemini Vertex provider owning its own secret copy
     */
    public static Provider geminiVertex(String project, String location, char[] accessToken) {
        return geminiVertex(project, location, accessToken, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Google Gemini on Vertex AI ({@code gcp_adc}) with optional base URL
     * override and client options ({@code spec/v0.3.md} §4.3). Requires a non-empty
     * {@code accessToken} eagerly.
     *
     * @param project GCP project identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param location GCP location identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param accessToken non-empty OAuth2 bearer access token
     * @param baseUrl optional base URL override (null uses Vertex location default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Gemini Vertex provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider geminiVertex(
            String project,
            String location,
            String accessToken,
            @Nullable String baseUrl,
            @Nullable ClientOptions options) {
        if (accessToken == null || accessToken.trim().isEmpty()) {
            throw new LlmProviderError.Configuration(VERTEX_TOKEN_REQUIRED).toException();
        }
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder("gemini-vertex", ProviderKind.GEMINI)
                                .baseUrl(baseUrl)
                                .build());
        try (ProviderCredential cred = ProviderCredential.gcpAdc(project, location, accessToken)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for Google Gemini on Vertex AI ({@code gcp_adc}) from a char array with
     * optional base URL override and client options ({@code spec/v0.3.md} §4.3). Requires a
     * non-empty {@code accessToken} eagerly; wipes {@code accessToken} in-place before returning,
     * including on error.
     *
     * @param project GCP project identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param location GCP location identifier matching {@code ^[a-z0-9][a-z0-9-]{0,62}$}
     * @param accessToken non-empty OAuth2 bearer access token characters (wiped in-place)
     * @param baseUrl optional base URL override (null uses Vertex location default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Gemini Vertex provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider geminiVertex(
            String project,
            String location,
            char[] accessToken,
            @Nullable String baseUrl,
            @Nullable ClientOptions options) {
        if (accessToken == null) {
            throw new LlmProviderError.Configuration(VERTEX_TOKEN_REQUIRED).toException();
        }
        try {
            if (isBlankChars(accessToken)) {
                throw new LlmProviderError.Configuration(VERTEX_TOKEN_REQUIRED).toException();
            }
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder("gemini-vertex", ProviderKind.GEMINI)
                                    .baseUrl(baseUrl)
                                    .build());
            try (ProviderCredential cred =
                    ProviderCredential.GcpAdc.fromChars(project, location, accessToken)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(accessToken);
        }
    }

    /**
     * Direct factory for Anthropic (Messages API) using default options
     * ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey Anthropic API key
     * @return concrete Anthropic provider owning its own secret copy
     */
    public static Provider anthropic(String apiKey) {
        return anthropic(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Anthropic (Messages API) from a char array using default options. The
     * supplied {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param apiKey Anthropic API key characters (wiped in-place)
     * @return concrete Anthropic provider owning its own secret copy
     */
    public static Provider anthropic(char[] apiKey) {
        return anthropic(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Anthropic (Messages API) with optional base URL override and client
     * options ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey Anthropic API key
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Anthropic provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider anthropic(
            String apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder("anthropic", ProviderKind.ANTHROPIC)
                                .baseUrl(baseUrl)
                                .build());
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for Anthropic (Messages API) from a char array with optional base URL
     * override and client options. The supplied {@code apiKey} array is wiped in-place before
     * returning, including on error.
     *
     * @param apiKey Anthropic API key characters (wiped in-place)
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Anthropic provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider anthropic(
            char[] apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        try {
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder("anthropic", ProviderKind.ANTHROPIC)
                                    .baseUrl(baseUrl)
                                    .build());
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    /**
     * Direct factory for OpenRouter using default options ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey OpenRouter API key
     * @return concrete OpenRouter provider owning its own secret copy
     */
    public static Provider openrouter(String apiKey) {
        return openrouter(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for OpenRouter from a char array using default options. The supplied
     * {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param apiKey OpenRouter API key characters (wiped in-place)
     * @return concrete OpenRouter provider owning its own secret copy
     */
    public static Provider openrouter(char[] apiKey) {
        return openrouter(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for OpenRouter with optional base URL override and client options
     * ({@code spec/v0.3.md} §4.3).
     *
     * @param apiKey OpenRouter API key
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenRouter provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openrouter(
            String apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder("openrouter", ProviderKind.OPENROUTER)
                                .baseUrl(baseUrl)
                                .build());
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for OpenRouter from a char array with optional base URL override and client
     * options. The supplied {@code apiKey} array is wiped in-place before returning, including on
     * error.
     *
     * @param apiKey OpenRouter API key characters (wiped in-place)
     * @param baseUrl optional base URL override (null uses vendor default)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenRouter provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openrouter(
            char[] apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        try {
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder("openrouter", ProviderKind.OPENROUTER)
                                    .baseUrl(baseUrl)
                                    .build());
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    /**
     * Direct factory for keyless local loopback OpenAI-compatible servers (e.g. Ollama, vLLM, LM
     * Studio) using default options ({@code spec/v0.3.md} §4.3). Non-loopback endpoints fail
     * closed requiring an API key.
     *
     * @param baseUrl server base URL without {@code /v1} suffix
     * @return concrete OpenAI-compatible provider
     */
    public static Provider openaiCompatible(String baseUrl) {
        return openaiCompatible(baseUrl, (String) null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for keyless local loopback OpenAI-compatible servers with custom client
     * options ({@code spec/v0.3.md} §4.3). Non-loopback endpoints fail closed requiring an API
     * key.
     *
     * @param baseUrl server base URL without {@code /v1} suffix
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenAI-compatible provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openaiCompatible(String baseUrl, @Nullable ClientOptions options) {
        return openaiCompatible(baseUrl, (String) null, options);
    }

    /**
     * Direct factory for OpenAI-compatible servers with an optional API key and default options
     * ({@code spec/v0.3.md} §4.3).
     *
     * @param baseUrl server base URL without {@code /v1} suffix
     * @param apiKey optional API key (null allowed only for loopback endpoints)
     * @return concrete OpenAI-compatible provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openaiCompatible(String baseUrl, @Nullable String apiKey) {
        return openaiCompatible(baseUrl, apiKey, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for OpenAI-compatible servers with an optional char-array API key and default
     * options. When non-null, {@code apiKey} is wiped in-place before returning, including on
     * error.
     *
     * @param baseUrl server base URL without {@code /v1} suffix
     * @param apiKey optional API key characters (wiped in-place if non-null; null allowed only for
     *     loopback endpoints)
     * @return concrete OpenAI-compatible provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openaiCompatible(String baseUrl, char @Nullable [] apiKey) {
        return openaiCompatible(baseUrl, apiKey, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for OpenAI-compatible servers with an optional API key and custom client
     * options ({@code spec/v0.3.md} §4.3).
     *
     * @param baseUrl server base URL without {@code /v1} suffix
     * @param apiKey optional API key (null allowed only for loopback endpoints)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenAI-compatible provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openaiCompatible(
            String baseUrl, @Nullable String apiKey, @Nullable ClientOptions options) {
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder(
                                        "openai-compatible", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl(baseUrl)
                                .build());
        if (apiKey == null) {
            return create(profile, null, options);
        }
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for OpenAI-compatible servers with an optional char-array API key and custom
     * client options. When non-null, {@code apiKey} is wiped in-place before returning, including
     * on error.
     *
     * @param baseUrl server base URL without {@code /v1} suffix
     * @param apiKey optional API key characters (wiped in-place if non-null; null allowed only for
     *     loopback endpoints)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete OpenAI-compatible provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider openaiCompatible(
            String baseUrl, char @Nullable [] apiKey, @Nullable ClientOptions options) {
        try {
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder(
                                            "openai-compatible", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(baseUrl)
                                    .build());
            if (apiKey == null) {
                return create(profile, null, options);
            }
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    /**
     * Direct factory for Azure OpenAI (Chat Completions and {@code /openai/models}) using default
     * options ({@code spec/v0.3.md} §4.3).
     *
     * @param endpoint Azure OpenAI endpoint URL
     * @param deployment Azure deployment name
     * @param apiVersion Azure API version string
     * @param apiKey Azure OpenAI API key
     * @return concrete Azure OpenAI provider owning its own secret copy
     */
    public static Provider azureOpenai(
            String endpoint, String deployment, String apiVersion, String apiKey) {
        return azureOpenai(endpoint, deployment, apiVersion, apiKey, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Azure OpenAI from a char-array API key using default options. The
     * supplied {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param endpoint Azure OpenAI endpoint URL
     * @param deployment Azure deployment name
     * @param apiVersion Azure API version string
     * @param apiKey Azure OpenAI API key characters (wiped in-place)
     * @return concrete Azure OpenAI provider owning its own secret copy
     */
    public static Provider azureOpenai(
            String endpoint, String deployment, String apiVersion, char[] apiKey) {
        return azureOpenai(endpoint, deployment, apiVersion, apiKey, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for Azure OpenAI with custom client options ({@code spec/v0.3.md} §4.3).
     *
     * @param endpoint Azure OpenAI endpoint URL
     * @param deployment Azure deployment name
     * @param apiVersion Azure API version string
     * @param apiKey Azure OpenAI API key
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Azure OpenAI provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider azureOpenai(
            String endpoint,
            String deployment,
            String apiVersion,
            String apiKey,
            @Nullable ClientOptions options) {
        ProviderProfile profile =
                buildDirectProfile(
                        ProviderProfileParams.builder(
                                        "azure-openai", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl(endpoint)
                                .deployment(deployment)
                                .apiVersion(apiVersion)
                                .build());
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for Azure OpenAI from a char-array API key with custom client options. The
     * supplied {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param endpoint Azure OpenAI endpoint URL
     * @param deployment Azure deployment name
     * @param apiVersion Azure API version string
     * @param apiKey Azure OpenAI API key characters (wiped in-place)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete Azure OpenAI provider owning its own secret copy
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider azureOpenai(
            String endpoint,
            String deployment,
            String apiVersion,
            char[] apiKey,
            @Nullable ClientOptions options) {
        try {
            ProviderProfile profile =
                    buildDirectProfile(
                            ProviderProfileParams.builder(
                                            "azure-openai", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(endpoint)
                                    .deployment(deployment)
                                    .apiVersion(apiVersion)
                                    .build());
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    /**
     * Direct factory for TypeSafe's System One decisions at {@code https://api.typesafe.ai} using
     * default options ({@code spec/v0.3.md} §7.6). The provider gives out a {@link Decider} and no
     * chat.
     *
     * @param apiKey TypeSafe API key
     * @return concrete System One provider owning its own secret copy
     */
    public static Provider systemOne(String apiKey) {
        return systemOne(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for TypeSafe's System One decisions from a char array using default options.
     * The supplied {@code apiKey} array is wiped in-place before returning, including on error.
     *
     * @param apiKey TypeSafe API key characters (wiped in-place)
     * @return concrete System One provider owning its own secret copy
     */
    public static Provider systemOne(char[] apiKey) {
        return systemOne(apiKey, null, ClientOptions.DEFAULTS);
    }

    /**
     * Direct factory for a keyless System One server, such as a local decision server ({@code
     * spec/v0.3.md} §7.6). Without a key the base URL must be an exact loopback address; any other
     * fails closed with {@link LlmProviderError.Configuration}.
     *
     * @param baseUrl server base URL without {@code /v1}, an exact loopback address
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete System One provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider systemOne(String baseUrl, @Nullable ClientOptions options) {
        Objects.requireNonNull(baseUrl, "baseUrl");
        return create(systemOneProfile(baseUrl), null, options);
    }

    /**
     * Direct factory for a System One server: TypeSafe's without a base URL, or one that speaks
     * its protocol, such as a local decision server ({@code spec/v0.3.md} §7.6). Without an API
     * key the base URL must be an exact loopback address; {@link #systemOne(String, ClientOptions)}
     * builds a keyless one. An OAuth bearer token goes through {@link #create}, as for the other kinds that
     * take one.
     *
     * @param apiKey optional API key (null allowed only for loopback endpoints)
     * @param baseUrl optional base URL override (null uses TypeSafe's)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete System One provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider systemOne(
            @Nullable String apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        ProviderProfile profile = systemOneProfile(baseUrl);
        if (apiKey == null) {
            return create(profile, null, options);
        }
        try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
            return create(profile, cred, options);
        }
    }

    /**
     * Direct factory for a System One server from an optional char-array API key. When non-null,
     * {@code apiKey} is wiped in-place before returning, including on error.
     *
     * @param apiKey optional API key characters (wiped in-place if non-null; null allowed only for
     *     loopback endpoints)
     * @param baseUrl optional base URL override (null uses TypeSafe's)
     * @param options optional client options (null uses {@link ClientOptions#DEFAULTS})
     * @return concrete System One provider
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Provider systemOne(
            char @Nullable [] apiKey, @Nullable String baseUrl, @Nullable ClientOptions options) {
        try {
            ProviderProfile profile = systemOneProfile(baseUrl);
            if (apiKey == null) {
                return create(profile, null, options);
            }
            try (ProviderCredential cred = ProviderCredential.apiKey(apiKey)) {
                return create(profile, cred, options);
            }
        } finally {
            wipeChars(apiKey);
        }
    }

    private static ProviderProfile systemOneProfile(@Nullable String baseUrl) {
        return buildDirectProfile(
                ProviderProfileParams.builder("system-one", ProviderKind.SYSTEM_ONE)
                        .baseUrl(baseUrl)
                        .build());
    }

    private static ProviderProfile buildDirectProfile(ProviderProfileParams params) {
        try {
            return ProviderProfile.of(params);
        } catch (ProfileException ex) {
            throw new LlmProviderException(
                    new LlmProviderError.Configuration(ex.getMessage()), ex);
        }
    }

    private static boolean isBlankChars(char[] chars) {
        for (char c : chars) {
            if (!Character.isWhitespace(c)) {
                return false;
            }
        }
        return true;
    }

    private static void wipeChars(char @Nullable [] chars) {
        if (chars != null) {
            Arrays.fill(chars, '\0');
        }
    }

    private static Provider createOpenAi(
            ProviderProfile profile, @Nullable ProviderCredential credential, ClientOptions opts) {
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
                OwnedSecretHeaderApplier.bearer(copyOwnedSecret(apiKey));
        try {
            return new OpenAiResponsesProvider(profile, apiKey.authMode(), applier, opts);
        } catch (RuntimeException ex) {
            applier.close();
            throw ex;
        }
    }

    private static Provider createOpenAiCompatible(
            ProviderProfile profile, @Nullable ProviderCredential credential, ClientOptions opts) {
        OpenAiChatProvider.ChatDialect dialect =
                profile.isAzure()
                        ? OpenAiChatProvider.ChatDialect.AZURE
                        : OpenAiChatProvider.ChatDialect.GENERIC_COMPAT;
        if (credential == null && !profile.allowsAuthless()) {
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
                            OwnedSecretHeaderApplier.bearer(copyOwnedSecret(apiKey));
                };
        try {
            return new OpenAiChatProvider(profile, apiKey.authMode(), applier, dialect, opts);
        } catch (RuntimeException ex) {
            applier.close();
            throw ex;
        }
    }

    private static Provider createOpenRouter(
            ProviderProfile profile, @Nullable ProviderCredential credential, ClientOptions opts) {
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
                OwnedSecretHeaderApplier.bearer(copyOwnedSecret(apiKey));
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

    private static Provider createGemini(
            ProviderProfile profile, @Nullable ProviderCredential credential, ClientOptions opts) {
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
                        OwnedSecretHeaderApplier.bearer(copyOwnedSecret(oauth));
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
                        OwnedSecretHeaderApplier.bearer(copyOwnedSecret(adc));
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

    private static Provider createAnthropic(
            ProviderProfile profile, @Nullable ProviderCredential credential, ClientOptions opts) {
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
                        OwnedSecretHeaderApplier.bearer(copyOwnedSecret(oauth));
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

    private static Provider createSystemOne(
            ProviderProfile profile, @Nullable ProviderCredential credential, ClientOptions opts) {
        if (credential == null) {
            if (!profile.allowsAuthless()) {
                throw new LlmProviderError.Configuration(
                                "system_one requires an api_key or oauth_bearer credential unless its base_url is a loopback address")
                        .toException();
            }
            return new SystemOneProvider(
                    profile, ProviderAuthMode.UNSPECIFIED, AdapterSupport.AuthHeaderApplier.NONE, opts);
        }
        AdapterSupport.AuthHeaderApplier applier =
                switch (credential) {
                    case ProviderCredential.ApiKey apiKey ->
                            OwnedSecretHeaderApplier.bearer(copyOwnedSecret(apiKey));
                    case ProviderCredential.OauthBearer oauth ->
                            OwnedSecretHeaderApplier.bearer(copyOwnedSecret(oauth));
                    case ProviderCredential.GcpAdc adc ->
                            throw new LlmProviderError.Configuration(
                                            "system_one requires an api_key or oauth_bearer credential, got "
                                                    + adc.authMode().wireValue())
                                    .toException();
                };
        try {
            return new SystemOneProvider(profile, credential.authMode(), applier, opts);
        } catch (RuntimeException ex) {
            applier.close();
            throw ex;
        }
    }

    private static SecretBox copyOwnedSecret(ProviderCredential credential) {
        if (credential.isClosed()) {
            throw new LlmProviderError.Configuration(CREDENTIAL_CLOSED).toException();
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
        } catch (IllegalStateException _) {
            throw new LlmProviderError.Configuration(CREDENTIAL_CLOSED).toException();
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

        /** Sends the secret as {@code Authorization: Bearer <secret>} (RFC 6750). */
        static OwnedSecretHeaderApplier bearer(SecretBox ownedSecret) {
            return new OwnedSecretHeaderApplier(ownedSecret, "authorization", "Bearer ");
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
                            } catch (IllegalArgumentException _) {
                                throw new LlmProviderError.Configuration(
                                                "credential contains invalid HTTP header bytes")
                                        .toException();
                            }
                            return null;
                        });
            } catch (IllegalStateException _) {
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

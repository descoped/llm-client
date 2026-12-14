package io.descoped.llm.client;

import java.util.List;
import java.util.Objects;

/**
 * Unvalidated parameter bundle for constructing a {@link ProviderProfile}.
 *
 * @param id profile identifier
 * @param kind provider wire kind
 * @param credentialRef optional credential reference identifier
 * @param baseUrl optional base URL (required for {@link ProviderKind#OPENAI_COMPATIBLE})
 * @param apiVersion optional Azure API version (only on {@code openai_compatible})
 * @param deployment optional Azure deployment name (only on {@code openai_compatible})
 * @param serves explicit canonical model IDs served by this profile (empty = wildcard)
 * @param defaultModel optional convenience default model ID
 * @param defaultReasoning optional convenience default reasoning effort
 */
public record ProviderProfileParams(
        String id,
        ProviderKind kind,
        String credentialRef,
        String baseUrl,
        String apiVersion,
        String deployment,
        List<String> serves,
        String defaultModel,
        ReasoningEffort defaultReasoning) {

    /** Compact constructor defaulting {@code serves} to an empty immutable list. */
    public ProviderProfileParams {
        serves = serves == null ? List.of() : List.copyOf(serves);
    }

    /**
     * Returns a builder initialized with required {@code id} and {@code kind}.
     *
     * @param id profile identifier
     * @param kind provider kind
     * @return builder
     */
    public static Builder builder(String id, ProviderKind kind) {
        return new Builder(id, kind);
    }

    /** Fluent builder for {@link ProviderProfileParams}. */
    public static final class Builder {
        private final String id;
        private final ProviderKind kind;
        private String credentialRef;
        private String baseUrl;
        private String apiVersion;
        private String deployment;
        private List<String> serves = List.of();
        private String defaultModel;
        private ReasoningEffort defaultReasoning;

        private Builder(String id, ProviderKind kind) {
            this.id = Objects.requireNonNull(id, "id");
            this.kind = Objects.requireNonNull(kind, "kind");
        }

        /**
         * Sets the credential reference.
         *
         * @param credentialRef credential reference
         * @return this builder
         */
        public Builder credentialRef(String credentialRef) {
            this.credentialRef = credentialRef;
            return this;
        }

        /**
         * Sets the base URL.
         *
         * @param baseUrl base URL
         * @return this builder
         */
        public Builder baseUrl(String baseUrl) {
            this.baseUrl = baseUrl;
            return this;
        }

        /**
         * Sets the Azure API version.
         *
         * @param apiVersion Azure API version
         * @return this builder
         */
        public Builder apiVersion(String apiVersion) {
            this.apiVersion = apiVersion;
            return this;
        }

        /**
         * Sets the Azure deployment name.
         *
         * @param deployment Azure deployment name
         * @return this builder
         */
        public Builder deployment(String deployment) {
            this.deployment = deployment;
            return this;
        }

        /**
         * Sets the explicit canonical models served by this profile.
         *
         * @param serves canonical model IDs
         * @return this builder
         */
        public Builder serves(List<String> serves) {
            this.serves = serves == null ? List.of() : List.copyOf(serves);
            return this;
        }

        /**
         * Sets the optional default model.
         *
         * @param defaultModel default model ID
         * @return this builder
         */
        public Builder defaultModel(String defaultModel) {
            this.defaultModel = defaultModel;
            return this;
        }

        /**
         * Sets the optional default reasoning effort.
         *
         * @param defaultReasoning default reasoning effort
         * @return this builder
         */
        public Builder defaultReasoning(ReasoningEffort defaultReasoning) {
            this.defaultReasoning = defaultReasoning;
            return this;
        }

        /**
         * Builds {@link ProviderProfileParams}.
         *
         * @return params record
         */
        public ProviderProfileParams build() {
            return new ProviderProfileParams(
                    id,
                    kind,
                    credentialRef,
                    baseUrl,
                    apiVersion,
                    deployment,
                    serves,
                    defaultModel,
                    defaultReasoning);
        }
    }
}

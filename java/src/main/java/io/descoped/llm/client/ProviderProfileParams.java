package io.descoped.llm.client;

import java.util.List;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * Unvalidated parameter bundle for constructing a {@link ProviderProfile}.
 *
 * @param id profile identifier
 * @param kind provider wire kind
 * @param baseUrl optional base URL (required for {@link ProviderKind#OPENAI_COMPATIBLE})
 * @param apiVersion optional Azure API version (only on {@code openai_compatible})
 * @param deployment optional Azure deployment name (only on {@code openai_compatible})
 * @param reasoningField optional message field in which the server takes its reasoning text back
 *     (only on {@code openai_compatible}, not with the Azure fields)
 * @param serves explicit canonical model IDs served by this profile (empty = wildcard)
 * @param defaultModel optional convenience default model ID
 * @param defaultReasoning optional convenience default reasoning effort
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ProviderProfileParams(
        String id,
        ProviderKind kind,
        @Nullable String baseUrl,
        @Nullable String apiVersion,
        @Nullable String deployment,
        @Nullable ReasoningField reasoningField,
        List<String> serves,
        @Nullable String defaultModel,
        @Nullable ReasoningEffort defaultReasoning) {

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
        private @Nullable String baseUrl;
        private @Nullable String apiVersion;
        private @Nullable String deployment;
        private @Nullable ReasoningField reasoningField;
        private List<String> serves = List.of();
        private @Nullable String defaultModel;
        private @Nullable ReasoningEffort defaultReasoning;

        private Builder(String id, ProviderKind kind) {
            this.id = Objects.requireNonNull(id, "id");
            this.kind = Objects.requireNonNull(kind, "kind");
        }

        /**
         * Sets the base URL.
         *
         * @param baseUrl base URL
         * @return this builder
         */
        public Builder baseUrl(@Nullable String baseUrl) {
            this.baseUrl = baseUrl;
            return this;
        }

        /**
         * Sets the Azure API version.
         *
         * @param apiVersion Azure API version
         * @return this builder
         */
        public Builder apiVersion(@Nullable String apiVersion) {
            this.apiVersion = apiVersion;
            return this;
        }

        /**
         * Sets the Azure deployment name.
         *
         * @param deployment Azure deployment name
         * @return this builder
         */
        public Builder deployment(@Nullable String deployment) {
            this.deployment = deployment;
            return this;
        }

        /**
         * Sets the message field in which the server takes its reasoning text back.
         *
         * @param reasoningField reasoning field
         * @return this builder
         */
        public Builder reasoningField(@Nullable ReasoningField reasoningField) {
            this.reasoningField = reasoningField;
            return this;
        }

        /**
         * Sets the explicit canonical models served by this profile.
         *
         * @param serves canonical model IDs
         * @return this builder
         */
        public Builder serves(@Nullable List<String> serves) {
            this.serves = serves == null ? List.of() : List.copyOf(serves);
            return this;
        }

        /**
         * Sets the optional default model.
         *
         * @param defaultModel default model ID
         * @return this builder
         */
        public Builder defaultModel(@Nullable String defaultModel) {
            this.defaultModel = defaultModel;
            return this;
        }

        /**
         * Sets the optional default reasoning effort.
         *
         * @param defaultReasoning default reasoning effort
         * @return this builder
         */
        public Builder defaultReasoning(@Nullable ReasoningEffort defaultReasoning) {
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
                    baseUrl,
                    apiVersion,
                    deployment,
                    reasoningField,
                    serves,
                    defaultModel,
                    defaultReasoning);
        }
    }
}

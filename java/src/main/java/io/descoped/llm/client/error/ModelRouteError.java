package io.descoped.llm.client.error;

import java.util.List;
import java.util.Objects;

/**
 * Closed 3-variant model routing error sum type ({@code spec/v0.1.md} §5.1).
 */
public sealed interface ModelRouteError
        permits ModelRouteError.NotInCatalog,
                ModelRouteError.NoConfiguredProvider,
                ModelRouteError.AmbiguousProvider {

    /**
     * Returns the normative snake_case error kind string.
     *
     * @return error kind
     */
    default String kind() {
        return switch (this) {
            case NotInCatalog _ -> "not_in_catalog";
            case NoConfiguredProvider _ -> "no_configured_provider";
            case AmbiguousProvider _ -> "ambiguous_provider";
        };
    }

    /**
     * Returns a human-readable diagnostic message.
     *
     * @return diagnostic message
     */
    default String message() {
        return switch (this) {
            case NotInCatalog(var model) -> "model '" + model + "' not found in catalog";
            case NoConfiguredProvider(var model, var providers) ->
                    "no configured provider for model '" + model + "' (providers: " + providers + ")";
            case AmbiguousProvider(var model, var profiles) ->
                    "ambiguous provider route for model '" + model + "' (profiles: " + profiles + ")";
        };
    }

    /**
     * Wraps this error into a {@link ModelRouteException}.
     *
     * @return runtime exception
     */
    default ModelRouteException toException() {
        return new ModelRouteException(this);
    }

    /**
     * Requested model ID or alias does not appear in the catalog.
     *
     * @param model requested model
     */
    record NotInCatalog(String model) implements ModelRouteError {
        /** Compact constructor checking non-null model. */
        public NotInCatalog {
            Objects.requireNonNull(model, "model");
        }
    }

    /**
     * Model exists in catalog, but no configured profile serves it.
     *
     * @param model requested model
     * @param providers sorted deduplicated catalog providers listing this model
     */
    record NoConfiguredProvider(String model, List<String> providers) implements ModelRouteError {
        /** Compact constructor copying providers defensively. */
        public NoConfiguredProvider {
            Objects.requireNonNull(model, "model");
            providers = List.copyOf(Objects.requireNonNull(providers, "providers"));
        }
    }

    /**
     * Multiple profiles or multiple canonical models matched without disambiguation.
     *
     * @param model requested model
     * @param profiles sorted deduplicated candidate profile IDs
     */
    record AmbiguousProvider(String model, List<String> profiles) implements ModelRouteError {
        /** Compact constructor copying profiles defensively. */
        public AmbiguousProvider {
            Objects.requireNonNull(model, "model");
            profiles = List.copyOf(Objects.requireNonNull(profiles, "profiles"));
        }
    }
}

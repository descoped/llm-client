package io.descoped.llm.client.routing;

import java.util.Objects;

/**
 * Resolved model route pairing a configured profile ID with the canonical catalog model ID.
 *
 * @param profileId winning configured profile ID
 * @param canonicalModel canonical catalog model ID
 */
public record ResolvedModelRoute(String profileId, String canonicalModel) {
    /** Compact constructor checking non-null fields. */
    public ResolvedModelRoute {
        Objects.requireNonNull(profileId, "profileId");
        Objects.requireNonNull(canonicalModel, "canonicalModel");
    }
}

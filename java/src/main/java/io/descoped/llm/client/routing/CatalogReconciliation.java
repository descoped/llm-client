package io.descoped.llm.client.routing;

import java.util.List;
import java.util.Objects;

/**
 * What a platform lists compared with what the caller's catalog declares for it ({@code
 * spec/v0.3.md} §5.1.1).
 *
 * @param uncataloged listed ids that no cataloged model has: candidates to add
 * @param unlisted cataloged ids the platform did not list: not available to this credential
 */
public record CatalogReconciliation(List<String> uncataloged, List<String> unlisted) {
    /** Compact constructor checking non-null lists and copying them defensively. */
    public CatalogReconciliation {
        uncataloged = List.copyOf(Objects.requireNonNull(uncataloged, "uncataloged"));
        unlisted = List.copyOf(Objects.requireNonNull(unlisted, "unlisted"));
    }
}

package io.descoped.llm.client.routing;

import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.ModelSpec;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.error.ModelRouteError;
import io.descoped.llm.client.error.ModelRouteException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Deterministic, fail-closed model route resolver ({@code spec/v0.1.md} §5.1).
 */
public final class ModelRouter {
    private ModelRouter() {}

    /** Orders strings by Unicode code point, as the other four languages do (spec §5.1). */
    private static final Comparator<String> CODE_POINT_ORDER =
            (a, b) -> {
                int i = 0;
                int j = 0;
                while (i < a.length() && j < b.length()) {
                    int ca = a.codePointAt(i);
                    int cb = b.codePointAt(j);
                    if (ca != cb) {
                        return Integer.compare(ca, cb);
                    }
                    i += Character.charCount(ca);
                    j += Character.charCount(cb);
                }
                return Integer.compare(a.length() - i, b.length() - j);
            };

    /**
     * Resolves a canonical model ID or alias to a single configured {@link ProviderProfile}.
     *
     * <p>Profiles explicitly listing the canonical model ID in {@code serves} take precedence over
     * wildcard ({@code serves.isEmpty()}) profiles. Multiple surviving profiles or conflicting
     * canonical models on the same profile always fail closed with
     * {@link ModelRouteError.AmbiguousProvider} (no namesake tie-breaker).
     *
     * @param model requested canonical model ID or alias
     * @param catalog available catalog model specifications
     * @param profiles configured provider profiles
     * @return resolved route
     * @throws ModelRouteException on unknown model, unserved model, or ambiguous route
     */
    public static ResolvedModelRoute resolveModelRoute(
            String model, List<ModelSpec> catalog, List<ProviderProfile> profiles) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(catalog, "catalog");
        Objects.requireNonNull(profiles, "profiles");

        List<ModelSpec> matchingSpecs = new ArrayList<>();
        for (ModelSpec spec : catalog) {
            if (spec.id().equals(model) || spec.aliases().contains(model)) {
                matchingSpecs.add(spec);
            }
        }
        if (matchingSpecs.isEmpty()) {
            throw new ModelRouteError.NotInCatalog(model).toException();
        }

        TreeSet<String> listingProviders = new TreeSet<>(CODE_POINT_ORDER);
        TreeMap<String, TreeSet<String>> explicitMatches = new TreeMap<>(CODE_POINT_ORDER);
        TreeMap<String, TreeSet<String>> wildcardMatches = new TreeMap<>(CODE_POINT_ORDER);

        for (ModelSpec spec : matchingSpecs) {
            listingProviders.add(spec.provider());
            for (ProviderProfile profile : profiles) {
                if (!profile.kind().catalogProvider().equals(spec.provider())) {
                    continue;
                }
                if (profile.serves().isEmpty()) {
                    wildcardMatches
                            .computeIfAbsent(profile.id(), _ -> new TreeSet<>(CODE_POINT_ORDER))
                            .add(spec.id());
                } else if (profile.serves().contains(spec.id())) {
                    explicitMatches
                            .computeIfAbsent(profile.id(), _ -> new TreeSet<>(CODE_POINT_ORDER))
                            .add(spec.id());
                }
            }
        }

        TreeMap<String, TreeSet<String>> winners =
                !explicitMatches.isEmpty() ? explicitMatches : wildcardMatches;

        if (winners.isEmpty()) {
            throw new ModelRouteError.NoConfiguredProvider(model, List.copyOf(listingProviders))
                    .toException();
        }
        if (winners.size() == 1) {
            Map.Entry<String, TreeSet<String>> entry = winners.firstEntry();
            String profileId = entry.getKey();
            TreeSet<String> canonicalModels = entry.getValue();
            if (canonicalModels.size() > 1) {
                throw new ModelRouteError.AmbiguousProvider(model, List.of(profileId))
                        .toException();
            }
            return new ResolvedModelRoute(profileId, canonicalModels.first());
        }
        throw new ModelRouteError.AmbiguousProvider(model, List.copyOf(winners.keySet()))
                .toException();
    }

    /**
     * Checks every unique canonical model ID in sorted lexicographic order and fails on the first
     * ambiguous route. Unserved models ({@link ModelRouteError.NoConfiguredProvider}) are allowed.
     *
     * @param catalog catalog model specifications
     * @param profiles configured provider profiles
     * @throws ModelRouteException on the first ambiguous route
     */
    public static void refuseAmbiguousRoutes(
            List<ModelSpec> catalog, List<ProviderProfile> profiles) {
        Objects.requireNonNull(catalog, "catalog");
        Objects.requireNonNull(profiles, "profiles");

        TreeSet<String> canonicalIds = new TreeSet<>(CODE_POINT_ORDER);
        for (ModelSpec spec : catalog) {
            canonicalIds.add(spec.id());
        }
        for (String id : canonicalIds) {
            try {
                resolveModelRoute(id, catalog, profiles);
            } catch (ModelRouteException ex) {
                switch (ex.error()) {
                    case ModelRouteError.NoConfiguredProvider _ -> {}
                    case ModelRouteError.AmbiguousProvider _, ModelRouteError.NotInCatalog _ ->
                            throw ex;
                }
            }
        }
    }

    /**
     * Compares the models a platform lists with the caller's catalog for {@code kind}.
     *
     * <p>Pure: only {@link ModelSpec}s of the kind's catalog key count, ids match exactly (aliases
     * never do), and both lists come back sorted and deduplicated.
     *
     * @param kind provider kind whose catalog key is reconciled
     * @param catalog the caller's catalog model specifications
     * @param listed models the platform lists, from {@code list_models()}
     * @return the uncataloged and unlisted ids
     */
    public static CatalogReconciliation reconcileCatalog(
            ProviderKind kind, List<ModelSpec> catalog, List<ModelInfo> listed) {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(catalog, "catalog");
        Objects.requireNonNull(listed, "listed");
        TreeSet<String> cataloged = new TreeSet<>(CODE_POINT_ORDER);
        for (ModelSpec spec : catalog) {
            if (spec.provider().equals(kind.catalogProvider())) {
                cataloged.add(spec.id());
            }
        }
        TreeSet<String> listedIds = new TreeSet<>(CODE_POINT_ORDER);
        for (ModelInfo model : listed) {
            listedIds.add(model.id());
        }
        TreeSet<String> uncataloged = new TreeSet<>(CODE_POINT_ORDER);
        uncataloged.addAll(listedIds);
        uncataloged.removeAll(cataloged);
        TreeSet<String> unlisted = new TreeSet<>(CODE_POINT_ORDER);
        unlisted.addAll(cataloged);
        unlisted.removeAll(listedIds);
        return new CatalogReconciliation(List.copyOf(uncataloged), List.copyOf(unlisted));
    }
}

import { ModelRoutingError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import { catalogProviderForKind, type ProviderProfile } from "./profile.js";
import type { ModelSpec } from "./types.js";

export interface ResolvedModelRoute {
  readonly profile_id: string;
  readonly canonical_model: string;
}

/**
 * Resolves a model ID or alias to a single configured `ProviderProfile`.
 *
 * Precedence: profiles explicitly listing `canonical_id` in `serves` beat wildcard
 * (`serves.length === 0`) profiles. Multiple surviving candidates always fail closed with
 * `ModelRouteError.ambiguous_provider` (no namesake tie-breaker).
 */
export function resolveModelRoute(
  model: string,
  catalog: readonly ModelSpec[],
  profiles: readonly ProviderProfile[],
): ResolvedModelRoute {
  const matchingSpecs = catalog.filter(
    (spec) => spec.id === model || spec.aliases.includes(model),
  );

  if (matchingSpecs.length === 0) {
    throw new ModelRoutingError({ kind: "not_in_catalog", model });
  }

  const listingProviders = new Set<string>();
  const explicitMatches = new Map<string, Set<string>>();
  const wildcardMatches = new Map<string, Set<string>>();

  for (const spec of matchingSpecs) {
    listingProviders.add(spec.provider);
    for (const profile of profiles) {
      if (catalogProviderForKind(profile.kind) !== spec.provider) {
        continue;
      }
      if (profile.serves.length === 0) {
        let models = wildcardMatches.get(profile.id);
        if (models === undefined) {
          models = new Set<string>();
          wildcardMatches.set(profile.id, models);
        }
        models.add(spec.id);
      } else if (profile.serves.includes(spec.id)) {
        let models = explicitMatches.get(profile.id);
        if (models === undefined) {
          models = new Set<string>();
          explicitMatches.set(profile.id, models);
        }
        models.add(spec.id);
      }
    }
  }

  const winners = explicitMatches.size > 0 ? explicitMatches : wildcardMatches;

  if (winners.size === 0) {
    throw new ModelRoutingError({
      kind: "no_configured_provider",
      model,
      providers: [...listingProviders].sort(),
    });
  }

  if (winners.size === 1) {
    const firstEntry = winners.entries().next().value;
    if (firstEntry === undefined) {
      throw new ModelRoutingError({
        kind: "no_configured_provider",
        model,
        providers: [...listingProviders].sort(),
      });
    }
    const [profileId, canonicalModels] = firstEntry;
    if (canonicalModels.size > 1) {
      throw new ModelRoutingError({
        kind: "ambiguous_provider",
        model,
        profiles: [profileId],
      });
    }
    const canonicalModel = canonicalModels.values().next().value as string;
    return {
      profile_id: profileId,
      canonical_model: canonicalModel,
    };
  }

  throw new ModelRoutingError({
    kind: "ambiguous_provider",
    model,
    profiles: [...winners.keys()].sort(),
  });
}

/**
 * Checks every canonical model ID in sorted lexicographic order and fails on the first
 * ambiguous route. Unserved models (`no_configured_provider`) are allowed.
 */
export function refuseAmbiguousRoutes(
  catalog: readonly ModelSpec[],
  profiles: readonly ProviderProfile[],
): void {
  const canonicalIds = [...new Set(catalog.map((s) => s.id))].sort();
  for (const id of canonicalIds) {
    try {
      resolveModelRoute(id, catalog, profiles);
    } catch (err) {
      if (err instanceof ModelRoutingError) {
        switch (err.error.kind) {
          case "no_configured_provider":
            continue;
          case "ambiguous_provider":
          case "not_in_catalog":
            throw err;
          default:
            assertNever(err.error, "unhandled ModelRouteError");
        }
      }
      throw err;
    }
  }
}

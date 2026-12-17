import { ModelRoutingError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import { catalogProviderForKind, type ProviderKind, type ProviderProfile } from "./profile.js";
import type { ModelInfo, ModelSpec } from "./types.js";

/** Orders strings by Unicode code point, as the other four languages do (spec §5.1, §5.2). */
export function compareCodePoints(a: string, b: string): number {
  const left = a[Symbol.iterator]();
  const right = b[Symbol.iterator]();
  for (;;) {
    const x = left.next();
    const y = right.next();
    if (x.done || y.done) {
      return Number(!x.done) - Number(!y.done);
    }
    const diff = (x.value.codePointAt(0) ?? 0) - (y.value.codePointAt(0) ?? 0);
    if (diff !== 0) {
      return diff;
    }
  }
}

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
  // Surviving profiles are counted by position, not by id: two profiles that share an id
  // are two competitors (spec §5.1).
  const explicitProfiles = new Set<number>();
  const wildcardProfiles = new Set<number>();

  for (const spec of matchingSpecs) {
    listingProviders.add(spec.provider);
    for (const [index, profile] of profiles.entries()) {
      if (catalogProviderForKind(profile.kind) !== spec.provider) {
        continue;
      }
      if (profile.serves.length === 0) {
        wildcardProfiles.add(index);
        let models = wildcardMatches.get(profile.id);
        if (models === undefined) {
          models = new Set<string>();
          wildcardMatches.set(profile.id, models);
        }
        models.add(spec.id);
      } else if (profile.serves.includes(spec.id)) {
        explicitProfiles.add(index);
        let models = explicitMatches.get(profile.id);
        if (models === undefined) {
          models = new Set<string>();
          explicitMatches.set(profile.id, models);
        }
        models.add(spec.id);
      }
    }
  }

  const [winners, competitors] =
    explicitMatches.size > 0
      ? [explicitMatches, explicitProfiles.size]
      : [wildcardMatches, wildcardProfiles.size];

  if (winners.size === 0) {
    throw new ModelRoutingError({
      kind: "no_configured_provider",
      model,
      providers: [...listingProviders].sort(compareCodePoints),
    });
  }

  if (competitors === 1) {
    const firstEntry = winners.entries().next().value;
    if (firstEntry === undefined) {
      throw new ModelRoutingError({
        kind: "no_configured_provider",
        model,
        providers: [...listingProviders].sort(compareCodePoints),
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
    profiles: [...winners.keys()].sort(compareCodePoints),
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
  const canonicalIds = [...new Set(catalog.map((s) => s.id))].sort(compareCodePoints);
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

/** What a platform lists compared with what the caller's catalog declares for it. */
export interface CatalogReconciliation {
  /** Listed ids that no cataloged model has: candidates to add. */
  readonly uncataloged: readonly string[];
  /** Cataloged ids the platform did not list: not available to this credential. */
  readonly unlisted: readonly string[];
}

/**
 * Compares the models a platform lists with the caller's catalog for `kind`.
 *
 * Pure: only `ModelSpec`s of `kind`'s catalog key count, ids match exactly (aliases never do),
 * and both lists come back sorted and deduplicated.
 */
export function reconcileCatalog(
  kind: ProviderKind,
  catalog: readonly ModelSpec[],
  listed: readonly ModelInfo[],
): CatalogReconciliation {
  const key = catalogProviderForKind(kind);
  const cataloged = new Set(catalog.filter((spec) => spec.provider === key).map((spec) => spec.id));
  const listedIds = new Set(listed.map((m) => m.id));
  const sorted = (ids: Iterable<string>): string[] => [...ids].sort(compareCodePoints);
  return {
    uncataloged: sorted([...listedIds].filter((id) => !cataloged.has(id))),
    unlisted: sorted([...cataloged].filter((id) => !listedIds.has(id))),
  };
}

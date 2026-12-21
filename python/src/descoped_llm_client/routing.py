from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

from descoped_llm_client.error import (
    AmbiguousProviderErrorDetail,
    ModelRouteError,
    NoConfiguredProviderErrorDetail,
    NotInCatalogErrorDetail,
)
from descoped_llm_client.profile import ProviderProfile
from descoped_llm_client.types import ModelInfo, ModelSpec, ProviderKind


@dataclass(frozen=True, slots=True)
class ResolvedModelRoute:
    profile_id: str
    canonical_model: str


def resolve_model_route(
    model: str,
    catalog: Sequence[ModelSpec],
    profiles: Sequence[ProviderProfile],
) -> ResolvedModelRoute:
    """Resolve a model ID or alias to a single configured ProviderProfile.

    Explicit `serves` entries beat wildcard (`serves == ()`) profiles. Multiple surviving
    profiles or conflicting canonical models on the same profile always fail closed with
    `ModelRouteError.ambiguous_provider` (no hidden namesake tie-breaker).
    """
    matching_specs = [spec for spec in catalog if spec.id == model or model in spec.aliases]
    if not matching_specs:
        raise ModelRouteError.not_in_catalog(model)

    listing_providers: set[str] = set()
    explicit_matches: dict[str, set[str]] = {}
    wildcard_matches: dict[str, set[str]] = {}
    # Surviving profiles are counted by position, not by id: two profiles that share an id
    # are two competitors (spec §5.1).
    explicit_profiles: set[int] = set()
    wildcard_profiles: set[int] = set()

    for spec in matching_specs:
        listing_providers.add(spec.provider)
        of_provider = (
            (index, profile)
            for index, profile in enumerate(profiles)
            if profile.kind.catalog_provider() == spec.provider
        )
        for index, profile in of_provider:
            if not profile.serves:
                wildcard_profiles.add(index)
                wildcard_matches.setdefault(profile.id, set()).add(spec.id)
            elif spec.id in profile.serves:
                explicit_profiles.add(index)
                explicit_matches.setdefault(profile.id, set()).add(spec.id)

    if explicit_matches:
        winners, competitors = explicit_matches, len(explicit_profiles)
    else:
        winners, competitors = wildcard_matches, len(wildcard_profiles)

    if not winners:
        raise ModelRouteError.no_configured_provider(model, tuple(sorted(listing_providers)))

    if competitors != 1:
        raise ModelRouteError.ambiguous_provider(model, tuple(sorted(winners.keys())))

    profile_id, canonical_models = next(iter(winners.items()))
    if len(canonical_models) > 1:
        raise ModelRouteError.ambiguous_provider(model, (profile_id,))
    canonical_model = next(iter(canonical_models))
    return ResolvedModelRoute(profile_id=profile_id, canonical_model=canonical_model)


def refuse_ambiguous_routes(
    catalog: Sequence[ModelSpec],
    profiles: Sequence[ProviderProfile],
) -> None:
    """Check unique canonical model IDs in sorted order and fail on the first ambiguous route."""
    for canonical_id in sorted({spec.id for spec in catalog}):
        try:
            resolve_model_route(canonical_id, catalog, profiles)
        except ModelRouteError as err:
            match err.detail:
                case NoConfiguredProviderErrorDetail():
                    continue
                case AmbiguousProviderErrorDetail() | NotInCatalogErrorDetail():
                    raise
                case _:
                    assert_never(err.detail)


@dataclass(frozen=True, slots=True)
class CatalogReconciliation:
    """What a platform lists compared with what the caller's catalog declares for it."""

    uncataloged: tuple[str, ...]
    """Listed ids that no cataloged model has: candidates to add."""
    unlisted: tuple[str, ...]
    """Cataloged ids the platform did not list: not available to this credential."""


def reconcile_catalog(
    kind: ProviderKind,
    catalog: Sequence[ModelSpec],
    listed: Sequence[ModelInfo],
) -> CatalogReconciliation:
    """Compare the models a platform lists with the caller's catalog for `kind`.

    Pure: only `ModelSpec`s of `kind`'s catalog key count, ids match exactly (aliases never do),
    and both tuples come back sorted and deduplicated.
    """
    cataloged = {spec.id for spec in catalog if spec.provider == kind.catalog_provider()}
    listed_ids = {model.id for model in listed}
    return CatalogReconciliation(
        uncataloged=tuple(sorted(listed_ids - cataloged)),
        unlisted=tuple(sorted(cataloged - listed_ids)),
    )

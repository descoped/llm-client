use crate::error::ModelRouteError;
use crate::profile::{ProviderKind, ProviderProfile};
use crate::types::{ModelInfo, ModelSpec};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModelRoute {
    pub profile_id: String,
    pub canonical_model: String,
}

/// Resolves a model ID or alias to a single configured `ProviderProfile`.
///
/// Precedence: profiles explicitly listing `canonical_id` in `serves` beat wildcard
/// (`serves.is_empty()`) profiles. Multiple surviving candidates always fail closed with
/// `ModelRouteError::AmbiguousProvider` (no namesake tie-breaker).
pub fn resolve_model_route(
    model: &str,
    catalog: &[ModelSpec],
    profiles: &[ProviderProfile],
) -> Result<ResolvedModelRoute, ModelRouteError> {
    let matching_specs: Vec<&ModelSpec> = catalog
        .iter()
        .filter(|spec| spec.id == model || spec.aliases.iter().any(|a| a == model))
        .collect();

    if matching_specs.is_empty() {
        return Err(ModelRouteError::NotInCatalog {
            model: model.to_string(),
        });
    }

    let mut listing_providers = BTreeSet::new();
    let mut explicit_matches: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut wildcard_matches: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    // Surviving profiles are counted by position, not by id: two profiles that share an id
    // are two competitors (spec §5.1).
    let mut explicit_profiles = BTreeSet::new();
    let mut wildcard_profiles = BTreeSet::new();

    for spec in &matching_specs {
        listing_providers.insert(spec.provider.clone());
        for (index, profile) in profiles.iter().enumerate() {
            if profile.kind().catalog_provider() != spec.provider {
                continue;
            }
            if profile.serves().is_empty() {
                wildcard_profiles.insert(index);
                wildcard_matches
                    .entry(profile.id().to_string())
                    .or_default()
                    .insert(spec.id.clone());
            } else if profile.serves().iter().any(|s| s == &spec.id) {
                explicit_profiles.insert(index);
                explicit_matches
                    .entry(profile.id().to_string())
                    .or_default()
                    .insert(spec.id.clone());
            }
        }
    }

    let (winners, competitors) = if explicit_matches.is_empty() {
        (wildcard_matches, wildcard_profiles.len())
    } else {
        (explicit_matches, explicit_profiles.len())
    };

    match competitors {
        0 => Err(ModelRouteError::NoConfiguredProvider {
            model: model.to_string(),
            providers: listing_providers.into_iter().collect(),
        }),
        1 => {
            let (profile_id, canonical_models) = winners.into_iter().next().unwrap();
            if canonical_models.len() > 1 {
                return Err(ModelRouteError::AmbiguousProvider {
                    model: model.to_string(),
                    profiles: vec![profile_id],
                });
            }
            let canonical_model = canonical_models.into_iter().next().unwrap();
            Ok(ResolvedModelRoute {
                profile_id,
                canonical_model,
            })
        }
        _ => Err(ModelRouteError::AmbiguousProvider {
            model: model.to_string(),
            profiles: winners.into_keys().collect(),
        }),
    }
}

/// Checks every canonical model ID in sorted lexicographic order and fails on the first
/// ambiguous route. Unserved models (`NoConfiguredProvider`) are allowed.
pub fn refuse_ambiguous_routes(
    catalog: &[ModelSpec],
    profiles: &[ProviderProfile],
) -> Result<(), ModelRouteError> {
    let canonical_ids: BTreeSet<&str> = catalog.iter().map(|s| s.id.as_str()).collect();
    for id in canonical_ids {
        match resolve_model_route(id, catalog, profiles) {
            Ok(_) | Err(ModelRouteError::NoConfiguredProvider { .. }) => {}
            Err(err @ ModelRouteError::AmbiguousProvider { .. }) => return Err(err),
            Err(err @ ModelRouteError::NotInCatalog { .. }) => return Err(err),
        }
    }
    Ok(())
}

/// What a platform lists compared with what the caller's catalog declares for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogReconciliation {
    /// Listed ids that no cataloged model has: candidates to add.
    pub uncataloged: Vec<String>,
    /// Cataloged ids the platform did not list: not available to this credential.
    pub unlisted: Vec<String>,
}

/// Compares the models a platform lists with the caller's catalog for `kind`.
///
/// Pure: only `ModelSpec`s of `kind`'s catalog key count, ids match exactly (aliases never do),
/// and both lists come back sorted and deduplicated.
pub fn reconcile_catalog(
    kind: ProviderKind,
    catalog: &[ModelSpec],
    listed: &[ModelInfo],
) -> CatalogReconciliation {
    let cataloged: BTreeSet<&str> = catalog
        .iter()
        .filter(|spec| spec.provider == kind.catalog_provider())
        .map(|spec| spec.id.as_str())
        .collect();
    let listed: BTreeSet<&str> = listed.iter().map(|m| m.id.as_str()).collect();
    CatalogReconciliation {
        uncataloged: listed
            .difference(&cataloged)
            .copied()
            .map(String::from)
            .collect(),
        unlisted: cataloged
            .difference(&listed)
            .copied()
            .map(String::from)
            .collect(),
    }
}

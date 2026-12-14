use crate::error::ModelRouteError;
use crate::profile::ProviderProfile;
use crate::types::ModelSpec;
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

    for spec in &matching_specs {
        listing_providers.insert(spec.provider.clone());
        for profile in profiles {
            if profile.kind().catalog_provider() != spec.provider {
                continue;
            }
            if profile.serves().is_empty() {
                wildcard_matches
                    .entry(profile.id().to_string())
                    .or_default()
                    .insert(spec.id.clone());
            } else if profile.serves().iter().any(|s| s == &spec.id) {
                explicit_matches
                    .entry(profile.id().to_string())
                    .or_default()
                    .insert(spec.id.clone());
            }
        }
    }

    let winners = if !explicit_matches.is_empty() {
        explicit_matches
    } else {
        wildcard_matches
    };

    match winners.len() {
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

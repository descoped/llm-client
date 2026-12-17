package llmclient

import (
	"errors"
	"slices"
)

// ResolvedModelRoute is the unambiguous profile and canonical model ID resolved for a caller model.
type ResolvedModelRoute struct {
	ProfileID      string
	CanonicalModel string
}

// ResolveModelRoute resolves a model ID or alias to a single configured ProviderProfile.
//
// Precedence: profiles explicitly listing the canonical model ID in serves beat wildcard
// (empty serves) profiles. Multiple surviving candidates or conflicting canonical models
// on the same profile always fail closed with ModelRouteError(ambiguous_provider).
func ResolveModelRoute(model string, catalog []ModelSpec, profiles []*ProviderProfile) (ResolvedModelRoute, error) {
	var matchingSpecs []ModelSpec
	for _, spec := range catalog {
		if spec.ID == model || slices.Contains(spec.Aliases, model) {
			matchingSpecs = append(matchingSpecs, spec)
		}
	}

	if len(matchingSpecs) == 0 {
		return ResolvedModelRoute{}, &ModelRouteError{
			Kind:  RouteErrNotInCatalog,
			Model: model,
		}
	}

	listingProviders := make(map[string]struct{})
	explicitMatches := make(map[string]map[string]struct{})
	wildcardMatches := make(map[string]map[string]struct{})
	// Surviving profiles are counted by position, not by id: two profiles that share an id
	// are two competitors (spec §5.1).
	explicitProfiles := make(map[int]struct{})
	wildcardProfiles := make(map[int]struct{})

	for _, spec := range matchingSpecs {
		listingProviders[spec.Provider] = struct{}{}
		for index, profile := range profiles {
			if profile.Kind().CatalogProvider() != spec.Provider {
				continue
			}
			serves := profile.Serves()
			if len(serves) == 0 {
				wildcardProfiles[index] = struct{}{}
				if wildcardMatches[profile.ID()] == nil {
					wildcardMatches[profile.ID()] = make(map[string]struct{})
				}
				wildcardMatches[profile.ID()][spec.ID] = struct{}{}
			} else if slices.Contains(serves, spec.ID) {
				explicitProfiles[index] = struct{}{}
				if explicitMatches[profile.ID()] == nil {
					explicitMatches[profile.ID()] = make(map[string]struct{})
				}
				explicitMatches[profile.ID()][spec.ID] = struct{}{}
			}
		}
	}

	winners, competitors := wildcardMatches, len(wildcardProfiles)
	if len(explicitMatches) > 0 {
		winners, competitors = explicitMatches, len(explicitProfiles)
	}

	switch competitors {
	case 0:
		providers := make([]string, 0, len(listingProviders))
		for p := range listingProviders {
			providers = append(providers, p)
		}
		slices.Sort(providers)
		return ResolvedModelRoute{}, &ModelRouteError{
			Kind:      RouteErrNoConfiguredProvider,
			Model:     model,
			Providers: providers,
		}
	case 1:
		for profileID, canonicalModels := range winners {
			if len(canonicalModels) > 1 {
				return ResolvedModelRoute{}, &ModelRouteError{
					Kind:     RouteErrAmbiguousProvider,
					Model:    model,
					Profiles: []string{profileID},
				}
			}
			for canonicalModel := range canonicalModels {
				return ResolvedModelRoute{
					ProfileID:      profileID,
					CanonicalModel: canonicalModel,
				}, nil
			}
		}
	}

	winnerIDs := make([]string, 0, len(winners))
	for pid := range winners {
		winnerIDs = append(winnerIDs, pid)
	}
	slices.Sort(winnerIDs)
	return ResolvedModelRoute{}, &ModelRouteError{
		Kind:     RouteErrAmbiguousProvider,
		Model:    model,
		Profiles: winnerIDs,
	}
}

// RefuseAmbiguousRoutes checks every unique canonical model ID in sorted lexicographic order
// and fails on the first ambiguous route. Unserved models (no_configured_provider) are allowed.
func RefuseAmbiguousRoutes(catalog []ModelSpec, profiles []*ProviderProfile) error {
	idSet := make(map[string]struct{}, len(catalog))
	for _, spec := range catalog {
		idSet[spec.ID] = struct{}{}
	}
	ids := make([]string, 0, len(idSet))
	for id := range idSet {
		ids = append(ids, id)
	}
	slices.Sort(ids)

	for _, id := range ids {
		_, err := ResolveModelRoute(id, catalog, profiles)
		if err == nil {
			continue
		}
		var routeErr *ModelRouteError
		if errors.As(err, &routeErr) {
			switch routeErr.Kind {
			case RouteErrNoConfiguredProvider:
				continue
			case RouteErrAmbiguousProvider, RouteErrNotInCatalog:
				return routeErr
			}
		}
		return err
	}
	return nil
}

// CatalogReconciliation is what a platform lists compared with what the caller's catalog declares
// for it.
type CatalogReconciliation struct {
	// Uncataloged are listed ids that no cataloged model has: candidates to add.
	Uncataloged []string
	// Unlisted are cataloged ids the platform did not list: not available to this credential.
	Unlisted []string
}

// ReconcileCatalog compares the models a platform lists with the caller's catalog for kind.
//
// Pure: only ModelSpecs of kind's catalog key count, ids match exactly (aliases never do), and
// both slices come back sorted and deduplicated (never nil).
func ReconcileCatalog(kind ProviderKind, catalog []ModelSpec, listed []ModelInfo) CatalogReconciliation {
	cataloged := map[string]bool{}
	for _, spec := range catalog {
		if spec.Provider == kind.CatalogProvider() {
			cataloged[spec.ID] = true
		}
	}
	listedIDs := map[string]bool{}
	for _, model := range listed {
		listedIDs[model.ID] = true
	}
	return CatalogReconciliation{
		Uncataloged: idsMissingFrom(listedIDs, cataloged),
		Unlisted:    idsMissingFrom(cataloged, listedIDs),
	}
}

// idsMissingFrom returns the sorted ids of have that are absent from other.
func idsMissingFrom(have, other map[string]bool) []string {
	missing := []string{}
	for id := range have {
		if !other[id] {
			missing = append(missing, id)
		}
	}
	slices.Sort(missing)
	return missing
}

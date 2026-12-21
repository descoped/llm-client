package llmclient

import (
	"errors"
	"maps"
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
	matchingSpecs := catalogSpecsForModel(model, catalog)
	if len(matchingSpecs) == 0 {
		return ResolvedModelRoute{}, &ModelRouteError{
			Kind:  RouteErrNotInCatalog,
			Model: model,
		}
	}

	listingProviders := make(map[string]struct{})
	explicit, wildcard := newModelRouteTier(), newModelRouteTier()
	for _, spec := range matchingSpecs {
		listingProviders[spec.Provider] = struct{}{}
		for index, profile := range profiles {
			if profile.Kind().CatalogProvider() != spec.Provider {
				continue
			}
			serves := profile.Serves()
			if len(serves) == 0 {
				wildcard.bind(index, profile.ID(), spec.ID)
			} else if slices.Contains(serves, spec.ID) {
				explicit.bind(index, profile.ID(), spec.ID)
			}
		}
	}

	survivors := wildcard
	if len(explicit.canonicalByProfile) > 0 {
		survivors = explicit
	}
	return survivors.outcome(model, listingProviders)
}

// catalogSpecsForModel returns the catalog's specs whose id or one of whose aliases is model,
// exactly and case-sensitively (spec §5.1, rule 1).
func catalogSpecsForModel(model string, catalog []ModelSpec) []ModelSpec {
	var matchingSpecs []ModelSpec
	for _, spec := range catalog {
		if spec.ID == model || slices.Contains(spec.Aliases, model) {
			matchingSpecs = append(matchingSpecs, spec)
		}
	}
	return matchingSpecs
}

// modelRouteTier holds the profiles of one precedence tier (explicit serves, or wildcard) that bind
// a matched spec (spec §5.1, rules 2 to 4).
type modelRouteTier struct {
	// canonicalByProfile is the canonical model ids each profile id binds.
	canonicalByProfile map[string]map[string]struct{}
	// positions counts the surviving profiles by position, not by id: two profiles that share an
	// id are two competitors (spec §5.1).
	positions map[int]struct{}
}

func newModelRouteTier() modelRouteTier {
	return modelRouteTier{
		canonicalByProfile: make(map[string]map[string]struct{}),
		positions:          make(map[int]struct{}),
	}
}

// bind records that the profile at position, with profileID, binds canonicalModel.
func (t modelRouteTier) bind(position int, profileID, canonicalModel string) {
	t.positions[position] = struct{}{}
	if t.canonicalByProfile[profileID] == nil {
		t.canonicalByProfile[profileID] = make(map[string]struct{})
	}
	t.canonicalByProfile[profileID][canonicalModel] = struct{}{}
}

// outcome is the route the surviving tier gives, failing closed with no hidden tie-breaker
// (spec §5.1, rule 5).
func (t modelRouteTier) outcome(model string, listingProviders map[string]struct{}) (ResolvedModelRoute, error) {
	switch len(t.positions) {
	case 0:
		return ResolvedModelRoute{}, &ModelRouteError{
			Kind:      RouteErrNoConfiguredProvider,
			Model:     model,
			Providers: slices.Sorted(maps.Keys(listingProviders)),
		}
	case 1:
		for profileID, canonicalModels := range t.canonicalByProfile {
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
	return ResolvedModelRoute{}, &ModelRouteError{
		Kind:     RouteErrAmbiguousProvider,
		Model:    model,
		Profiles: slices.Sorted(maps.Keys(t.canonicalByProfile)),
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

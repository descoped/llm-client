package llmclient

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/netip"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// ProviderKind identifies the wire protocol adapter (closed 5-variant enum).
type ProviderKind string

const (
	ProviderKindOpenAI           ProviderKind = "openai"
	ProviderKindOpenAICompatible ProviderKind = "openai_compatible"
	ProviderKindGemini           ProviderKind = "gemini"
	ProviderKindAnthropic        ProviderKind = "anthropic"
	ProviderKindOpenRouter       ProviderKind = "openrouter"
)

// AllProviderKinds returns all 5 closed ProviderKind variants.
func AllProviderKinds() []ProviderKind {
	return []ProviderKind{
		ProviderKindOpenAI,
		ProviderKindOpenAICompatible,
		ProviderKindGemini,
		ProviderKindAnthropic,
		ProviderKindOpenRouter,
	}
}

func (k ProviderKind) IsValid() bool {
	switch k {
	case ProviderKindOpenAI,
		ProviderKindOpenAICompatible,
		ProviderKindGemini,
		ProviderKindAnthropic,
		ProviderKindOpenRouter:
		return true
	}
	return false
}

// CatalogProvider maps a ProviderKind to its model catalog provider key.
func (k ProviderKind) CatalogProvider() string {
	switch k {
	case ProviderKindOpenAI, ProviderKindOpenAICompatible:
		return "openai"
	case ProviderKindGemini:
		return "gemini"
	case ProviderKindAnthropic:
		return "anthropic"
	case ProviderKindOpenRouter:
		return "openrouter"
	}
	return ""
}

func (k *ProviderKind) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	v := ProviderKind(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown provider kind %q", s)
	}
	*k = v
	return nil
}

// ProviderProfileParams holds caller-supplied parameters for constructing a ProviderProfile.
type ProviderProfileParams struct {
	ID               string
	Kind             ProviderKind
	CredentialRef    *string
	BaseURL          *string
	APIVersion       *string
	Deployment       *string
	Serves           []string
	DefaultModel     *string
	DefaultReasoning *ReasoningEffort
}

// ProviderProfile is a validated, immutable, secret-free configured provider instance.
type ProviderProfile struct {
	id               string
	kind             ProviderKind
	credentialRef    *CredentialRef
	baseURL          *string
	apiVersion       *string
	deployment       *string
	serves           []string
	defaultModel     *string
	defaultReasoning *ReasoningEffort
}

// NewProviderProfile validates params and returns an immutable ProviderProfile or *ProfileError.
func NewProviderProfile(params ProviderProfileParams) (*ProviderProfile, error) {
	if !isValidIdentifier(params.ID) {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: fmt.Sprintf("id %q must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$", params.ID),
		}
	}
	if !params.Kind.IsValid() {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: fmt.Sprintf("invalid provider kind %q", params.Kind),
		}
	}

	var credRef *CredentialRef
	if params.CredentialRef != nil {
		ref, err := NewCredentialRef(*params.CredentialRef)
		if err != nil {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidCredentialRef,
				Detail: err.Error(),
			}
		}
		credRef = &ref
	}

	// Azure fields are allowed ONLY on openai_compatible.
	if params.Kind != ProviderKindOpenAICompatible {
		if params.APIVersion != nil {
			return nil, &ProfileError{
				Kind:         ProfileErrFieldNotHonoured,
				Field:        "api_version",
				ProviderKind: params.Kind,
			}
		}
		if params.Deployment != nil {
			return nil, &ProfileError{
				Kind:         ProfileErrFieldNotHonoured,
				Field:        "deployment",
				ProviderKind: params.Kind,
			}
		}
	}

	var apiVersion, deployment *string
	switch {
	case params.APIVersion != nil && params.Deployment != nil:
		if strings.TrimSpace(*params.APIVersion) == "" || strings.TrimSpace(*params.Deployment) == "" {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidAzureConfig,
				Detail: "api_version and deployment must be non-empty",
			}
		}
		v := *params.APIVersion
		d := *params.Deployment
		apiVersion = &v
		deployment = &d
	case params.APIVersion == nil && params.Deployment == nil:
	default:
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidAzureConfig,
			Detail: "api_version and deployment must both be set or both omitted",
		}
	}

	var baseURL *string
	var isLoopback bool
	if params.BaseURL != nil {
		norm, loopback, err := validateAndNormalizeBaseURL(*params.BaseURL)
		if err != nil {
			return nil, err
		}
		baseURL = &norm
		isLoopback = loopback
	} else if params.Kind == ProviderKindOpenAICompatible {
		return nil, &ProfileError{
			Kind:      ProfileErrMissingBaseURL,
			ProfileID: params.ID,
		}
	}

	allowsAuthless := params.Kind == ProviderKindOpenAICompatible && isLoopback && apiVersion == nil
	if credRef == nil && !allowsAuthless {
		return nil, &ProfileError{
			Kind:      ProfileErrMissingCredentialRef,
			ProfileID: params.ID,
		}
	}

	serves := make([]string, 0, len(params.Serves))
	seenServes := make(map[string]struct{}, len(params.Serves))
	for _, s := range params.Serves {
		if _, dup := seenServes[s]; !dup {
			seenServes[s] = struct{}{}
			serves = append(serves, s)
		}
	}

	var defModel *string
	if params.DefaultModel != nil {
		m := *params.DefaultModel
		defModel = &m
	}
	var defReasoning *ReasoningEffort
	if params.DefaultReasoning != nil {
		if !params.DefaultReasoning.IsValid() {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidID,
				Detail: fmt.Sprintf("invalid default_reasoning %q", *params.DefaultReasoning),
			}
		}
		r := *params.DefaultReasoning
		defReasoning = &r
	}

	return &ProviderProfile{
		id:               params.ID,
		kind:             params.Kind,
		credentialRef:    credRef,
		baseURL:          baseURL,
		apiVersion:       apiVersion,
		deployment:       deployment,
		serves:           serves,
		defaultModel:     defModel,
		defaultReasoning: defReasoning,
	}, nil
}

// ParseProviderProfileJSON strictly decodes a JSON object into a validated ProviderProfile,
// refusing unknown keys and duplicate keys fail-closed.
func ParseProviderProfileJSON(data []byte) (*ProviderProfile, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	tok, err := dec.Token()
	if err != nil {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "profile must be a JSON object",
		}
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "profile must be a JSON object",
		}
	}
	raw := make(map[string]json.RawMessage)
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidID,
				Detail: "malformed profile JSON object",
			}
		}
		key, ok := keyTok.(string)
		if !ok {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidID,
				Detail: "profile object keys must be strings",
			}
		}
		if _, dup := raw[key]; dup {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidID,
				Detail: fmt.Sprintf("duplicate field %q in profile JSON", key),
			}
		}
		var val json.RawMessage
		if err := dec.Decode(&val); err != nil {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidID,
				Detail: "malformed profile JSON value",
			}
		}
		raw[key] = val
	}
	if endTok, err := dec.Token(); err != nil {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "unterminated profile JSON object",
		}
	} else if delim, ok := endTok.(json.Delim); !ok || delim != '}' {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "malformed profile JSON object",
		}
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "unexpected trailing JSON content",
		}
	}

	known := allowedKeys(
		"id",
		"kind",
		"credential_ref",
		"base_url",
		"api_version",
		"deployment",
		"serves",
		"default_model",
		"default_reasoning",
	)
	// Sort keys for deterministic unknown_field reporting.
	keys := make([]string, 0, len(raw))
	for k := range raw {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		if _, ok := known[k]; !ok {
			return nil, &ProfileError{
				Kind:  ProfileErrUnknownField,
				Field: k,
			}
		}
	}

	idRaw, ok := raw["id"]
	if !ok {
		return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "missing string field 'id'"}
	}
	id, err := decodeExactString(idRaw)
	if err != nil {
		return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "field 'id' must be a string"}
	}

	kindRaw, ok := raw["kind"]
	if !ok {
		return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "missing field 'kind'"}
	}
	var kind ProviderKind
	if err := json.Unmarshal(kindRaw, &kind); err != nil {
		return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: fmt.Sprintf("invalid kind: %v", err)}
	}

	credRef, err := parseOptProfileString(raw, "credential_ref")
	if err != nil {
		return nil, err
	}
	baseURL, err := parseOptProfileString(raw, "base_url")
	if err != nil {
		return nil, err
	}
	apiVersion, err := parseOptProfileString(raw, "api_version")
	if err != nil {
		return nil, err
	}
	deployment, err := parseOptProfileString(raw, "deployment")
	if err != nil {
		return nil, err
	}
	defaultModel, err := parseOptProfileString(raw, "default_model")
	if err != nil {
		return nil, err
	}

	var serves []string
	if sRaw, ok := raw["serves"]; ok && !isJSONNull(sRaw) {
		var rawItems []json.RawMessage
		if err := json.Unmarshal(sRaw, &rawItems); err != nil {
			return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "serves must be an array of strings"}
		}
		serves = make([]string, 0, len(rawItems))
		for _, item := range rawItems {
			s, err := decodeExactString(item)
			if err != nil {
				return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "serves entries must be strings"}
			}
			serves = append(serves, s)
		}
	}

	var defReasoning *ReasoningEffort
	if rRaw, ok := raw["default_reasoning"]; ok && string(bytes.TrimSpace(rRaw)) != "null" {
		var re ReasoningEffort
		if err := json.Unmarshal(rRaw, &re); err != nil {
			return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: fmt.Sprintf("invalid default_reasoning: %v", err)}
		}
		defReasoning = &re
	}

	return NewProviderProfile(ProviderProfileParams{
		ID:               id,
		Kind:             kind,
		CredentialRef:    credRef,
		BaseURL:          baseURL,
		APIVersion:       apiVersion,
		Deployment:       deployment,
		Serves:           serves,
		DefaultModel:     defaultModel,
		DefaultReasoning: defReasoning,
	})
}

func parseOptProfileString(raw map[string]json.RawMessage, field string) (*string, error) {
	v, ok := raw[field]
	if !ok || string(bytes.TrimSpace(v)) == "null" {
		return nil, nil
	}
	s, err := decodeExactString(v)
	if err != nil {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: fmt.Sprintf("field %q must be a string", field),
		}
	}
	return &s, nil
}

func (p *ProviderProfile) ID() string                         { return p.id }
func (p *ProviderProfile) Kind() ProviderKind                 { return p.kind }
func (p *ProviderProfile) CredentialRef() *CredentialRef      { return p.credentialRef }
func (p *ProviderProfile) BaseURL() *string                   { return p.baseURL }
func (p *ProviderProfile) APIVersion() *string                { return p.apiVersion }
func (p *ProviderProfile) Deployment() *string                { return p.deployment }
func (p *ProviderProfile) IsAzure() bool                      { return p.apiVersion != nil && p.deployment != nil }
func (p *ProviderProfile) DefaultModel() *string              { return p.defaultModel }
func (p *ProviderProfile) DefaultReasoning() *ReasoningEffort { return p.defaultReasoning }

func (p *ProviderProfile) Serves() []string {
	out := make([]string, len(p.serves))
	copy(out, p.serves)
	return out
}

func (p ProviderProfile) MarshalJSON() ([]byte, error) {
	serves := p.serves
	if serves == nil {
		serves = []string{}
	}
	return json.Marshal(struct {
		ID               string           `json:"id"`
		Kind             ProviderKind     `json:"kind"`
		CredentialRef    *CredentialRef   `json:"credential_ref"`
		BaseURL          *string          `json:"base_url"`
		APIVersion       *string          `json:"api_version"`
		Deployment       *string          `json:"deployment"`
		Serves           []string         `json:"serves"`
		DefaultModel     *string          `json:"default_model"`
		DefaultReasoning *ReasoningEffort `json:"default_reasoning"`
	}{
		ID:               p.id,
		Kind:             p.kind,
		CredentialRef:    p.credentialRef,
		BaseURL:          p.baseURL,
		APIVersion:       p.apiVersion,
		Deployment:       p.deployment,
		Serves:           serves,
		DefaultModel:     p.defaultModel,
		DefaultReasoning: p.defaultReasoning,
	})
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	addr, err := netip.ParseAddr(host)
	if err != nil {
		return false
	}
	if addr.Is4() {
		return addr == netip.AddrFrom4([4]byte{127, 0, 0, 1})
	}
	if addr.Is6() {
		return !addr.Is4In6() && addr.IsLoopback()
	}
	return false
}

func validateAndNormalizeBaseURL(raw string) (string, bool, error) {
	if strings.TrimSpace(raw) == "" {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url must not be empty",
		}
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: fmt.Sprintf("malformed URL %q: %v", raw, err),
		}
	}
	if parsed.User != nil {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url must not contain userinfo",
		}
	}
	if parsed.RawQuery != "" || parsed.ForceQuery || parsed.Fragment != "" || strings.Contains(raw, "#") {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url must not contain query or fragment",
		}
	}
	host := parsed.Hostname()
	if host == "" {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url must have a host",
		}
	}
	if portStr := parsed.Port(); portStr != "" {
		port, err := strconv.Atoi(portStr)
		if err != nil || port < 1 || port > 65535 {
			return "", false, &ProfileError{
				Kind:   ProfileErrInvalidBaseURL,
				Detail: fmt.Sprintf("invalid port %q", portStr),
			}
		}
	}
	loopback := isLoopbackHost(host)
	switch parsed.Scheme {
	case "https":
	case "http":
		if !loopback {
			return "", false, &ProfileError{
				Kind: ProfileErrInsecureBaseURL,
				URL:  raw,
			}
		}
	default:
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: fmt.Sprintf("unsupported scheme %q", parsed.Scheme),
		}
	}
	normalized := strings.TrimRight(raw, "/")
	return normalized, loopback, nil
}

package llmclient

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"strings"
	"unicode"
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
	s, err := decodeExactString(data)
	if err != nil {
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
	baseURL          *string
	apiVersion       *string
	deployment       *string
	serves           []string
	defaultModel     *string
	defaultReasoning *ReasoningEffort
	allowsAuthless   bool
}

// NewProviderProfile validates params and returns an immutable ProviderProfile or *ProfileError.
func NewProviderProfile(params ProviderProfileParams) (*ProviderProfile, error) {
	if !isValidIdentifier(params.ID) {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "id must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$",
		}
	}
	if !params.Kind.IsValid() {
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: "invalid provider kind",
		}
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
		if dTrim := strings.TrimSpace(*params.Deployment); dTrim == "." || dTrim == ".." {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidAzureConfig,
				Detail: "deployment must not be '.' or '..'",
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
				Detail: "invalid default_reasoning",
			}
		}
		r := *params.DefaultReasoning
		defReasoning = &r
	}

	return &ProviderProfile{
		id:               params.ID,
		kind:             params.Kind,
		baseURL:          baseURL,
		apiVersion:       apiVersion,
		deployment:       deployment,
		serves:           serves,
		defaultModel:     defModel,
		defaultReasoning: defReasoning,
		allowsAuthless:   allowsAuthless,
	}, nil
}

// ParseProviderProfileJSON strictly decodes a JSON object into a validated ProviderProfile,
// refusing unknown keys and duplicate keys fail-closed.
func ParseProviderProfileJSON(data []byte) (*ProviderProfile, error) {
	known := allowedKeys(
		"id",
		"kind",
		"base_url",
		"api_version",
		"deployment",
		"serves",
		"default_model",
		"default_reasoning",
	)
	raw, err := decodeStrictObject(data, known)
	if err != nil {
		var ufe *unknownFieldError
		if errors.As(err, &ufe) {
			return nil, &ProfileError{
				Kind:  ProfileErrUnknownField,
				Field: ufe.field,
			}
		}
		return nil, &ProfileError{
			Kind:   ProfileErrInvalidID,
			Detail: err.Error(),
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
		return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "invalid kind"}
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
	if rRaw, ok := raw["default_reasoning"]; ok && !isJSONNull(rRaw) {
		var re ReasoningEffort
		if err := json.Unmarshal(rRaw, &re); err != nil {
			return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "invalid default_reasoning"}
		}
		defReasoning = &re
	}

	return NewProviderProfile(ProviderProfileParams{
		ID:               id,
		Kind:             kind,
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
	if !ok || isJSONNull(v) {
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

func (p *ProviderProfile) ID() string          { return p.id }
func (p *ProviderProfile) Kind() ProviderKind  { return p.kind }
func (p *ProviderProfile) BaseURL() *string    { return p.baseURL }
func (p *ProviderProfile) APIVersion() *string { return p.apiVersion }
func (p *ProviderProfile) Deployment() *string { return p.deployment }
func (p *ProviderProfile) IsAzure() bool       { return p.apiVersion != nil && p.deployment != nil }

// AllowsAuthless reports whether a provider may be built without a credential: loopback
// openai_compatible without Azure fields only.
func (p *ProviderProfile) AllowsAuthless() bool { return p.allowsAuthless }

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
		BaseURL          *string          `json:"base_url"`
		APIVersion       *string          `json:"api_version"`
		Deployment       *string          `json:"deployment"`
		Serves           []string         `json:"serves"`
		DefaultModel     *string          `json:"default_model"`
		DefaultReasoning *ReasoningEffort `json:"default_reasoning"`
	}{
		ID:               p.id,
		Kind:             p.kind,
		BaseURL:          p.baseURL,
		APIVersion:       p.apiVersion,
		Deployment:       p.deployment,
		Serves:           serves,
		DefaultModel:     p.defaultModel,
		DefaultReasoning: p.defaultReasoning,
	})
}

func (p *ProviderProfile) UnmarshalJSON(data []byte) error {
	parsed, err := ParseProviderProfileJSON(data)
	if err != nil {
		return err
	}
	*p = *parsed
	return nil
}

// isLoopbackAuthority accepts exact loopback hosts only (spec §2.1), judged on the host as written:
// localhost (case-insensitive), 127.0.0.1 and [::1]. The parser's normal forms (127.1, 2130706433,
// 0x7f.0.0.1, [0:0:0:0:0:0:0:1]) are refused.
func isLoopbackAuthority(authority string) bool {
	host, _, _ := strings.Cut(authority, ":")
	if strings.HasPrefix(authority, "[") {
		if end := strings.Index(authority, "]"); end >= 0 {
			host = authority[:end+1]
		}
	}
	return strings.EqualFold(host, "localhost") || host == "127.0.0.1" || host == "[::1]"
}

// compatibilityDelimiters holds every code point whose compatibility mapping (NFKC, which IDNA applies to
// a host before it is sent) contains a URL delimiter @ ? # : / \ or %, such as the full-width ＠ (U+FF20). The other
// languages' URL parsers refuse such a host because the mapped delimiter is not allowed in a host name; net/url keeps
// it as part of the host, so it is refused here before net/http's IDNA mapping could fail on it at send time. The set
// is complete under Unicode 15.1 and 16.0 (spec §2.3).
const compatibilityDelimiters = "\u2047\u2048\u2049\u2100\u2101\u2105\u2106\u2a74" +
	"\ufe13\ufe16\ufe55\ufe56\ufe5f\ufe68\ufe6a\ufe6b" +
	"\uff03\uff05\uff0f\uff1a\uff1f\uff20\uff3c"

func validateAndNormalizeBaseURL(raw string) (string, bool, error) {
	if strings.TrimSpace(raw) == "" {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url must not be empty",
		}
	}
	// unicode.IsSpace is the Unicode White_Space property (spec §2.5); a base_url is never trimmed.
	if strings.ContainsFunc(raw, unicode.IsSpace) {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url must not contain whitespace",
		}
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return "", false, &ProfileError{
			Kind: ProfileErrInvalidBaseURL,
			// Never echo raw or err: both carry the URL, which may hold user:password@ userinfo.
			Detail: "malformed URL",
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
	if strings.ContainsAny(host, compatibilityDelimiters) {
		return "", false, &ProfileError{
			Kind:   ProfileErrInvalidBaseURL,
			Detail: "base_url host contains a compatibility form of a URL delimiter",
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
	loopback := isLoopbackAuthority(parsed.Host)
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

func isValidIdentifier(s string) bool {
	if len(s) == 0 || len(s) > 64 {
		return false
	}
	if !isASCIIAlphaNum(s[0]) {
		return false
	}
	for i := 1; i < len(s); i++ {
		b := s[i]
		if !isASCIIAlphaNum(b) && b != '.' && b != '_' && b != '-' {
			return false
		}
	}
	return true
}

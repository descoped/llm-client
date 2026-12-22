package llmclient

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
)

// ProviderKind identifies the wire protocol adapter (closed 6-variant enum).
type ProviderKind string

const (
	ProviderKindOpenAI           ProviderKind = "openai"
	ProviderKindOpenAICompatible ProviderKind = "openai_compatible"
	ProviderKindGemini           ProviderKind = "gemini"
	ProviderKindAnthropic        ProviderKind = "anthropic"
	ProviderKindOpenRouter       ProviderKind = "openrouter"
	// ProviderKindSystemOne is TypeSafe's System One decision protocol (spec §7.6): decisions and no chat.
	ProviderKindSystemOne ProviderKind = "system_one"
)

// AllProviderKinds returns all 6 closed ProviderKind variants.
func AllProviderKinds() []ProviderKind {
	return []ProviderKind{
		ProviderKindOpenAI,
		ProviderKindOpenAICompatible,
		ProviderKindGemini,
		ProviderKindAnthropic,
		ProviderKindOpenRouter,
		ProviderKindSystemOne,
	}
}

func (k ProviderKind) IsValid() bool {
	switch k {
	case ProviderKindOpenAI,
		ProviderKindOpenAICompatible,
		ProviderKindGemini,
		ProviderKindAnthropic,
		ProviderKindOpenRouter,
		ProviderKindSystemOne:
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
	case ProviderKindSystemOne:
		return "system_one"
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

// ReasoningField names the assistant message field in which an openai_compatible server takes its
// reasoning text back (closed vocabulary). Servers differ, and some refuse a field they do not know.
type ReasoningField string

const (
	ReasoningFieldReasoningContent ReasoningField = "reasoning_content"
	ReasoningFieldReasoning        ReasoningField = "reasoning"
)

func AllReasoningFields() []ReasoningField {
	return []ReasoningField{
		ReasoningFieldReasoningContent,
		ReasoningFieldReasoning,
	}
}

func (f ReasoningField) IsValid() bool {
	switch f {
	case ReasoningFieldReasoningContent, ReasoningFieldReasoning:
		return true
	}
	return false
}

func (f *ReasoningField) UnmarshalJSON(data []byte) error {
	s, err := decodeExactString(data)
	if err != nil {
		return err
	}
	v := ReasoningField(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown reasoning field %q", s)
	}
	*f = v
	return nil
}

// ProviderProfileParams holds caller-supplied parameters for constructing a ProviderProfile.
type ProviderProfileParams struct {
	ID               string
	Kind             ProviderKind
	BaseURL          *string
	APIVersion       *string
	Deployment       *string
	ReasoningField   *ReasoningField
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
	reasoningField   *ReasoningField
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

	var reasoningField *ReasoningField
	if params.ReasoningField != nil {
		if !params.ReasoningField.IsValid() {
			return nil, &ProfileError{
				Kind:   ProfileErrInvalidID,
				Detail: "invalid reasoning_field",
			}
		}
		f := *params.ReasoningField
		reasoningField = &f
	}

	if err := refuseCompatibleOnlyProfileFields(params, reasoningField != nil); err != nil {
		return nil, err
	}
	apiVersion, deployment, err := profileAzureFields(params, reasoningField != nil)
	if err != nil {
		return nil, err
	}
	baseURL, isLoopback, err := profileBaseURL(params)
	if err != nil {
		return nil, err
	}

	allowsAuthless := profileAllowsAuthless(params.Kind, isLoopback, apiVersion != nil)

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
		reasoningField:   reasoningField,
		serves:           serves,
		defaultModel:     defModel,
		defaultReasoning: defReasoning,
		allowsAuthless:   allowsAuthless,
	}, nil
}

// profileAllowsAuthless reports whether a provider of kind may be built without a credential: a local server
// often runs without a key (spec §2.2), so a loopback system_one profile, or a loopback openai_compatible one that
// is not Azure.
func profileAllowsAuthless(kind ProviderKind, isLoopback, isAzure bool) bool {
	switch kind {
	case ProviderKindOpenAICompatible:
		return isLoopback && !isAzure
	case ProviderKindSystemOne:
		return isLoopback
	case ProviderKindOpenAI, ProviderKindGemini, ProviderKindAnthropic, ProviderKindOpenRouter:
		return false
	}
	return false
}

// refuseCompatibleOnlyProfileFields refuses api_version, deployment and reasoning_field on any kind but
// openai_compatible, the only kind that honours them.
func refuseCompatibleOnlyProfileFields(params ProviderProfileParams, hasReasoningField bool) error {
	if params.Kind == ProviderKindOpenAICompatible {
		return nil
	}
	for _, field := range []struct {
		name string
		set  bool
	}{
		{"api_version", params.APIVersion != nil},
		{"deployment", params.Deployment != nil},
		{"reasoning_field", hasReasoningField},
	} {
		if field.set {
			return &ProfileError{
				Kind:         ProfileErrFieldNotHonoured,
				Field:        field.name,
				ProviderKind: params.Kind,
			}
		}
	}
	return nil
}

// profileAzureFields returns copies of the Azure api_version and deployment, which are set together
// or not at all, are non-blank, and leave no room for a reasoning_field.
func profileAzureFields(params ProviderProfileParams, hasReasoningField bool) (apiVersion, deployment *string, err error) {
	switch {
	case params.APIVersion != nil && params.Deployment != nil:
	case params.APIVersion == nil && params.Deployment == nil:
		return nil, nil, nil
	default:
		return nil, nil, &ProfileError{
			Kind:   ProfileErrInvalidAzureConfig,
			Detail: "api_version and deployment must both be set or both omitted",
		}
	}
	if strings.TrimSpace(*params.APIVersion) == "" || strings.TrimSpace(*params.Deployment) == "" {
		return nil, nil, &ProfileError{
			Kind:   ProfileErrInvalidAzureConfig,
			Detail: "api_version and deployment must be non-empty",
		}
	}
	if dTrim := strings.TrimSpace(*params.Deployment); dTrim == "." || dTrim == ".." {
		return nil, nil, &ProfileError{
			Kind:   ProfileErrInvalidAzureConfig,
			Detail: "deployment must not be '.' or '..'",
		}
	}
	if hasReasoningField {
		return nil, nil, &ProfileError{
			Kind:   ProfileErrInvalidAzureConfig,
			Detail: "reasoning_field cannot be set with the Azure fields",
		}
	}
	v := *params.APIVersion
	d := *params.Deployment
	return &v, &d, nil
}

// profileBaseURL returns the normalized base_url and whether it is a loopback one; openai_compatible
// must have one.
func profileBaseURL(params ProviderProfileParams) (*string, bool, error) {
	if params.BaseURL == nil {
		if params.Kind == ProviderKindOpenAICompatible {
			return nil, false, &ProfileError{
				Kind:      ProfileErrMissingBaseURL,
				ProfileID: params.ID,
			}
		}
		return nil, false, nil
	}
	norm, loopback, err := validateAndNormalizeBaseURL(*params.BaseURL)
	if err != nil {
		return nil, false, err
	}
	return &norm, loopback, nil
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
		"reasoning_field",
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
	var reasoningField *ReasoningField
	if fRaw, ok := raw["reasoning_field"]; ok && !isJSONNull(fRaw) {
		var f ReasoningField
		if err := json.Unmarshal(fRaw, &f); err != nil {
			return nil, &ProfileError{Kind: ProfileErrInvalidID, Detail: "invalid reasoning_field"}
		}
		reasoningField = &f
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
		ReasoningField:   reasoningField,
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

// copyOf is a pointer to a copy of the value, or nil: a profile hands out none into itself.
func copyOf[T any](value *T) *T {
	if value == nil {
		return nil
	}
	return new(*value)
}

func (p *ProviderProfile) ID() string          { return p.id }
func (p *ProviderProfile) Kind() ProviderKind  { return p.kind }
func (p *ProviderProfile) BaseURL() *string    { return copyOf(p.baseURL) }
func (p *ProviderProfile) APIVersion() *string { return copyOf(p.apiVersion) }
func (p *ProviderProfile) Deployment() *string { return copyOf(p.deployment) }
func (p *ProviderProfile) IsAzure() bool       { return p.apiVersion != nil && p.deployment != nil }

// ReasoningField returns the assistant message field in which the server takes its reasoning text
// back, or nil when it is sent none.
func (p *ProviderProfile) ReasoningField() *ReasoningField { return copyOf(p.reasoningField) }

// AllowsAuthless reports whether a provider may be built without a credential: a loopback system_one
// profile, or a loopback openai_compatible one without Azure fields.
func (p *ProviderProfile) AllowsAuthless() bool { return p.allowsAuthless }

func (p *ProviderProfile) DefaultModel() *string              { return copyOf(p.defaultModel) }
func (p *ProviderProfile) DefaultReasoning() *ReasoningEffort { return copyOf(p.defaultReasoning) }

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
		ReasoningField   *ReasoningField  `json:"reasoning_field"`
		Serves           []string         `json:"serves"`
		DefaultModel     *string          `json:"default_model"`
		DefaultReasoning *ReasoningEffort `json:"default_reasoning"`
	}{
		ID:               p.id,
		Kind:             p.kind,
		BaseURL:          p.baseURL,
		APIVersion:       p.apiVersion,
		Deployment:       p.deployment,
		ReasoningField:   p.reasoningField,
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

func invalidBaseURL(detail string) *ProfileError {
	return &ProfileError{Kind: ProfileErrInvalidBaseURL, Detail: detail}
}

var (
	urlScheme = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9+.-]*$`)
	// urlHostPort is a host, an IPv6 one with its brackets, and the port after it, if any.
	urlHostPort = regexp.MustCompile(`^(\[[^\]]*\]|[^:\[][^:]*)(?::([0-9]*))?$`)
	urlLabel    = regexp.MustCompile(`^[A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?$`)
	// urlNumber is the last label of a host that URL parsers read as an IPv4 address (WHATWG URL, "ends in
	// a number").
	urlNumber = regexp.MustCompile(`^(?:[0-9]+|0[xX][0-9A-Fa-f]*)$`)
	// urlPath has the characters of an RFC 3986 path, each % with its two hexadecimal digits.
	urlPath = regexp.MustCompile(`^(?:[A-Za-z0-9._~!$&'()*+,;=:@/-]|%[0-9A-Fa-f]{2})*$`)
)

// validateAndNormalizeBaseURL checks a base URL as written (spec §2.3), so what is judged is what the request
// goes to, and every language refuses the same ones. No detail holds raw: it may carry user:password@ userinfo.
func validateAndNormalizeBaseURL(raw string) (string, bool, error) {
	// unicode.IsSpace is the Unicode White_Space property (spec §2.5); a base_url is never trimmed.
	if strings.ContainsFunc(raw, unicode.IsSpace) {
		return "", false, invalidBaseURL("base_url must not contain whitespace")
	}
	if strings.ContainsFunc(raw, func(r rune) bool { return r < ' ' || r == 0x7f }) {
		return "", false, invalidBaseURL("base_url must not contain control characters")
	}
	// The scheme must be followed directly by //: the authority judged below is then the one the request
	// connects to (http:evil.example/://localhost is refused).
	scheme, afterScheme, found := strings.Cut(raw, "://")
	if !found || !urlScheme.MatchString(scheme) {
		return "", false, invalidBaseURL("base_url must be an absolute URL with scheme://authority")
	}
	authority, path := afterScheme, ""
	if end := strings.IndexAny(afterScheme, "/?#"); end >= 0 {
		authority, path = afterScheme[:end], afterScheme[end:]
	}
	host, err := baseURLHost(authority)
	if err != nil {
		return "", false, err
	}
	if strings.ContainsAny(path, "?#") {
		return "", false, invalidBaseURL("base_url must not contain query or fragment")
	}
	loopback := isLoopbackHost(host)
	switch strings.ToLower(scheme) {
	case "https":
	case "http":
		if !loopback {
			return "", false, &ProfileError{Kind: ProfileErrInsecureBaseURL, URL: raw}
		}
	default:
		return "", false, invalidBaseURL(fmt.Sprintf("unsupported scheme %q", scheme))
	}
	if !isURLHost(host) {
		return "", false, invalidBaseURL("base_url host is not a valid host name")
	}
	if !urlPath.MatchString(path) {
		return "", false, invalidBaseURL("base_url path must be percent-encoded (RFC 3986)")
	}
	if _, err := url.Parse(raw); err != nil {
		return "", false, invalidBaseURL("malformed URL")
	}
	return strings.TrimRight(raw, "/"), loopback, nil
}

// baseURLHost is the host of an authority as written. The authority is ASCII only, since net/http's IDNA mapping
// would turn it into another host, and holds no userinfo and no \ or %, which URL parsers read as a path delimiter
// or decode into the host. An empty port is the scheme's own (RFC 3986 §3.2.3); port 0 is reserved (RFC 6335 §6).
func baseURLHost(authority string) (string, error) {
	if strings.ContainsFunc(authority, func(r rune) bool { return r > unicode.MaxASCII }) {
		return "", invalidBaseURL("base_url host must be ASCII; write an internationalized host in its IDNA form (xn--)")
	}
	if strings.ContainsAny(authority, `\%`) {
		return "", invalidBaseURL(`base_url authority must not contain '\' or '%'`)
	}
	if strings.Contains(authority, "@") {
		return "", invalidBaseURL("base_url must not contain userinfo")
	}
	parts := urlHostPort.FindStringSubmatch(authority)
	if parts == nil {
		return "", invalidBaseURL("base_url must have a host and, after it, at most a port")
	}
	if parts[2] != "" {
		if port, err := strconv.ParseUint(parts[2], 10, 16); err != nil || port == 0 {
			return "", invalidBaseURL("base_url port must be a number from 1 to 65535")
		}
	}
	return parts[1], nil
}

// isLoopbackHost accepts exact loopback hosts only (spec §2.3), judged on the host as written: localhost
// (case-insensitive), 127.0.0.1 and [::1], and no other spelling of them.
func isLoopbackHost(host string) bool {
	return strings.EqualFold(host, "localhost") || host == "127.0.0.1" || host == "[::1]"
}

// The longest label and host name DNS carries (RFC 1035 section 2.3.4).
const (
	maxHostLabel = 63
	maxHostName  = 253
)

// isURLHost reports whether host is an IPv6 address in brackets, an IPv4 address, or a name (spec §2.3): labels of
// letters, digits, - and _, with no - at either end, and one trailing dot allowed.
func isURLHost(host string) bool {
	if inner, isBracketed := strings.CutPrefix(host, "["); isBracketed {
		addr, err := netip.ParseAddr(strings.TrimSuffix(inner, "]"))
		return err == nil && addr.Is6()
	}
	labels := strings.Split(strings.TrimSuffix(host, "."), ".")
	if urlNumber.MatchString(labels[len(labels)-1]) {
		addr, err := netip.ParseAddr(host)
		return err == nil && addr.Is4()
	}
	return len(strings.TrimSuffix(host, ".")) <= maxHostName && !slices.ContainsFunc(labels, func(label string) bool {
		return len(label) > maxHostLabel || !urlLabel.MatchString(label) || !isASCIIOrPunycode(label)
	})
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

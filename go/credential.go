package llmclient

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
)

// ProviderAuthMode is the secret-free projection of outbound credential kind,
// safe for health/status output and logs.
type ProviderAuthMode string

const (
	AuthModeUnspecified ProviderAuthMode = "unspecified"
	AuthModeAPIKey      ProviderAuthMode = "api_key"
	AuthModeOAuthBearer ProviderAuthMode = "oauth_bearer"
	AuthModeGCPADC      ProviderAuthMode = "gcp_adc"
)

// AllProviderAuthModes returns all 4 closed ProviderAuthMode variants.
func AllProviderAuthModes() []ProviderAuthMode {
	return []ProviderAuthMode{
		AuthModeUnspecified,
		AuthModeAPIKey,
		AuthModeOAuthBearer,
		AuthModeGCPADC,
	}
}

func (m ProviderAuthMode) IsValid() bool {
	switch m {
	case AuthModeUnspecified, AuthModeAPIKey, AuthModeOAuthBearer, AuthModeGCPADC:
		return true
	}
	return false
}

// CredentialRef is a validated ASCII identifier matching ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$.
type CredentialRef struct {
	value string
}

func NewCredentialRef(raw string) (CredentialRef, error) {
	if !isValidIdentifier(raw) {
		return CredentialRef{}, errors.New("identifier must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
	}
	return CredentialRef{value: raw}, nil
}

func (r CredentialRef) String() string {
	return r.value
}

func (r CredentialRef) MarshalJSON() ([]byte, error) {
	return json.Marshal(r.value)
}

func (r *CredentialRef) UnmarshalJSON(data []byte) error {
	s, err := decodeExactString(data)
	if err != nil {
		return err
	}
	ref, err := NewCredentialRef(s)
	if err != nil {
		return err
	}
	*r = ref
	return nil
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

func isASCIIAlphaNum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func isValidGCPLabel(s string) bool {
	if len(s) == 0 || len(s) > 63 {
		return false
	}
	if !((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= '0' && s[0] <= '9')) {
		return false
	}
	for i := 1; i < len(s); i++ {
		b := s[i]
		if !((b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || b == '-') {
			return false
		}
	}
	return true
}

func validateHeaderSecret(val, label string) *LlmProviderError {
	if strings.TrimSpace(val) == "" {
		return NewConfigurationError(fmt.Sprintf("%s must not be empty or whitespace", label))
	}
	for i := 0; i < len(val); i++ {
		b := val[i]
		if b < 0x20 || b >= 0x7f {
			return NewConfigurationError(fmt.Sprintf("%s must contain only printable ASCII characters (0x20..0x7E)", label))
		}
	}
	if val[0] == ' ' || val[len(val)-1] == ' ' {
		return NewConfigurationError(fmt.Sprintf("%s must not start or end with a space", label))
	}
	return nil
}

type credentialKind uint8

const (
	credKindAPIKey credentialKind = iota + 1
	credKindOAuthBearer
	credKindGCPADC
)

// ProviderCredential holds outbound provider authentication material.
//
// Secret bytes are stored in mutable []byte slices and zeroed in-place on Close() via clear(...).
// String(), GoString(), Format(), and LogValue() always emit <redacted:kind> and never reveal
// secret bytes. MarshalJSON() and MarshalText() always return an error.
type ProviderCredential struct {
	mu       sync.RWMutex
	kind     credentialKind
	secret   []byte
	hasToken bool
	project  string
	location string
	closed   bool
}

// NewAPIKeyCredential constructs an api_key credential.
func NewAPIKeyCredential(key string) (*ProviderCredential, error) {
	if err := validateHeaderSecret(key, "api_key"); err != nil {
		return nil, err
	}
	return &ProviderCredential{
		kind:     credKindAPIKey,
		secret:   []byte(key),
		hasToken: true,
	}, nil
}

// NewOAuthBearerCredential constructs an oauth_bearer credential.
func NewOAuthBearerCredential(token string) (*ProviderCredential, error) {
	if err := validateHeaderSecret(token, "oauth_bearer"); err != nil {
		return nil, err
	}
	return &ProviderCredential{
		kind:     credKindOAuthBearer,
		secret:   []byte(token),
		hasToken: true,
	}, nil
}

// NewGCPADCCredential constructs a gcp_adc credential with validated project and location labels.
func NewGCPADCCredential(project, location string, accessToken *string) (*ProviderCredential, error) {
	if !isValidGCPLabel(project) {
		return nil, NewConfigurationError("gcp_adc project must match ^[a-z0-9][a-z0-9-]{0,62}$")
	}
	if !isValidGCPLabel(location) {
		return nil, NewConfigurationError("gcp_adc location must match ^[a-z0-9][a-z0-9-]{0,62}$")
	}
	var secret []byte
	var hasToken bool
	if accessToken != nil {
		if err := validateHeaderSecret(*accessToken, "gcp_adc.access_token"); err != nil {
			return nil, err
		}
		secret = []byte(*accessToken)
		hasToken = true
	}
	return &ProviderCredential{
		kind:     credKindGCPADC,
		secret:   secret,
		hasToken: hasToken,
		project:  project,
		location: location,
	}, nil
}

// AuthMode returns the secret-free ProviderAuthMode projection.
func (c *ProviderCredential) AuthMode() ProviderAuthMode {
	if c == nil {
		return AuthModeUnspecified
	}
	switch c.kind {
	case credKindAPIKey:
		return AuthModeAPIKey
	case credKindOAuthBearer:
		return AuthModeOAuthBearer
	case credKindGCPADC:
		return AuthModeGCPADC
	}
	return AuthModeUnspecified
}

// RedactedString returns the canonical <redacted:kind> representation.
func (c *ProviderCredential) RedactedString() string {
	if c == nil {
		return "<redacted:unspecified>"
	}
	switch c.kind {
	case credKindAPIKey:
		return "<redacted:api_key>"
	case credKindOAuthBearer:
		return "<redacted:oauth_bearer>"
	case credKindGCPADC:
		return "<redacted:gcp_adc>"
	}
	return "<redacted:unknown>"
}

// String implements fmt.Stringer without revealing secrets.
func (c *ProviderCredential) String() string {
	return c.RedactedString()
}

// GoString implements fmt.GoStringer (%#v) without revealing secrets.
func (c *ProviderCredential) GoString() string {
	return c.RedactedString()
}

// Format implements fmt.Formatter so %v, %+v, %#v, and %s all emit <redacted:kind>.
func (c *ProviderCredential) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(c.RedactedString()))
}

// LogValue implements slog.LogValuer without revealing secrets.
func (c *ProviderCredential) LogValue() slog.Value {
	return slog.StringValue(c.RedactedString())
}

// MarshalJSON always fails closed so credentials can never be serialized to JSON.
func (c *ProviderCredential) MarshalJSON() ([]byte, error) {
	return nil, errors.New("ProviderCredential cannot be serialized to JSON")
}

// MarshalText always fails closed so credentials can never be serialized to text.
func (c *ProviderCredential) MarshalText() ([]byte, error) {
	return nil, errors.New("ProviderCredential cannot be serialized to text")
}

// Close zeroes the backing secret byte slice in-place via clear(...).
func (c *ProviderCredential) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.secret != nil {
		clear(c.secret)
		c.secret = nil
	}
	c.hasToken = false
	c.closed = true
	return nil
}

// exposeAPIKey returns a copy of the API key bytes if this credential is api_key.
func (c *ProviderCredential) exposeAPIKey() ([]byte, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed || c.kind != credKindAPIKey || !c.hasToken {
		return nil, false
	}
	out := make([]byte, len(c.secret))
	copy(out, c.secret)
	return out, true
}

// exposeOAuthBearer returns a copy of the bearer token bytes if this credential is oauth_bearer.
func (c *ProviderCredential) exposeOAuthBearer() ([]byte, bool) {
	if c == nil {
		return nil, false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed || c.kind != credKindOAuthBearer || !c.hasToken {
		return nil, false
	}
	out := make([]byte, len(c.secret))
	copy(out, c.secret)
	return out, true
}

// exposeGCPADC returns project, location, and an optional copy of the access_token bytes.
func (c *ProviderCredential) exposeGCPADC() (project, location string, token []byte, hasToken bool, ok bool) {
	if c == nil {
		return "", "", nil, false, false
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.closed || c.kind != credKindGCPADC {
		return "", "", nil, false, false
	}
	if c.hasToken {
		tok := make([]byte, len(c.secret))
		copy(tok, c.secret)
		return c.project, c.location, tok, true, true
	}
	return c.project, c.location, nil, false, true
}

// CredentialStore resolves a CredentialRef to a ProviderCredential.
type CredentialStore interface {
	Resolve(ref CredentialRef) (*ProviderCredential, error)
}

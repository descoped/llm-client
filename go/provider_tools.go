package llmclient

import (
	"encoding/json"
	"fmt"
)

// ProviderTool is a tool the provider runs itself: a closed sum type (WebSearchTool, WebFetchTool)
// sealed by an unexported marker method.
type ProviderTool interface {
	isProviderTool()
	ProviderToolKind() string
}

// WebSearchTool lets the provider search the web. A nil field is not sent.
type WebSearchTool struct {
	// MaxUses is the most searches in one request.
	MaxUses *uint32
	// AllowedDomains are the only domains to search; not together with BlockedDomains.
	AllowedDomains []string
	BlockedDomains []string
	// UserLocation is the place to search from.
	UserLocation *UserLocation
}

// WebFetchTool lets the provider read pages by their address. A nil field is not sent.
type WebFetchTool struct {
	// MaxUses is the most fetches in one request.
	MaxUses *uint32
	// AllowedDomains are the only domains to read; not together with BlockedDomains.
	AllowedDomains []string
	BlockedDomains []string
	// MaxContentTokens is the most tokens one page may put into the prompt.
	MaxContentTokens *uint32
}

func (WebSearchTool) isProviderTool() {}
func (WebFetchTool) isProviderTool()  {}

func (WebSearchTool) ProviderToolKind() string { return "web_search" }
func (WebFetchTool) ProviderToolKind() string  { return "web_fetch" }

func (t WebSearchTool) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind           string        `json:"kind"`
		MaxUses        *uint32       `json:"max_uses,omitempty"`
		AllowedDomains []string      `json:"allowed_domains,omitzero"`
		BlockedDomains []string      `json:"blocked_domains,omitzero"`
		UserLocation   *UserLocation `json:"user_location,omitempty"`
	}{"web_search", t.MaxUses, t.AllowedDomains, t.BlockedDomains, t.UserLocation})
}

func (t WebFetchTool) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind             string   `json:"kind"`
		MaxUses          *uint32  `json:"max_uses,omitempty"`
		AllowedDomains   []string `json:"allowed_domains,omitzero"`
		BlockedDomains   []string `json:"blocked_domains,omitzero"`
		MaxContentTokens *uint32  `json:"max_content_tokens,omitempty"`
	}{"web_fetch", t.MaxUses, t.AllowedDomains, t.BlockedDomains, t.MaxContentTokens})
}

// UnmarshalProviderTool strictly decodes a tagged ProviderTool JSON object.
func UnmarshalProviderTool(data []byte) (ProviderTool, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "web_search":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "max_uses", "allowed_domains", "blocked_domains", "user_location")); err != nil {
			return nil, err
		}
		var t WebSearchTool
		if t.MaxUses, err = decodeOptional[uint32](raw, "max_uses"); err != nil {
			return nil, err
		}
		if t.AllowedDomains, err = decodeOptionalStrings(raw, "allowed_domains"); err != nil {
			return nil, err
		}
		if t.BlockedDomains, err = decodeOptionalStrings(raw, "blocked_domains"); err != nil {
			return nil, err
		}
		if t.UserLocation, err = decodeOptional[UserLocation](raw, "user_location"); err != nil {
			return nil, err
		}
		return t, nil
	case "web_fetch":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "max_uses", "allowed_domains", "blocked_domains", "max_content_tokens")); err != nil {
			return nil, err
		}
		var t WebFetchTool
		if t.MaxUses, err = decodeOptional[uint32](raw, "max_uses"); err != nil {
			return nil, err
		}
		if t.AllowedDomains, err = decodeOptionalStrings(raw, "allowed_domains"); err != nil {
			return nil, err
		}
		if t.BlockedDomains, err = decodeOptionalStrings(raw, "blocked_domains"); err != nil {
			return nil, err
		}
		if t.MaxContentTokens, err = decodeOptional[uint32](raw, "max_content_tokens"); err != nil {
			return nil, err
		}
		return t, nil
	default:
		return nil, fmt.Errorf("unknown provider tool kind %q", kind)
	}
}

// UserLocation is the approximate place a search is made from. A nil field is not sent.
type UserLocation struct {
	City   *string `json:"city,omitempty"`
	Region *string `json:"region,omitempty"`
	// Country is a two-letter ISO 3166-1 code.
	Country *string `json:"country,omitempty"`
	// Timezone is an IANA time zone name.
	Timezone *string `json:"timezone,omitempty"`
}

func (l *UserLocation) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("city", "region", "country", "timezone"))
	if err != nil {
		return err
	}
	var out UserLocation
	if out.City, err = decodeOptional[string](raw, "city"); err != nil {
		return err
	}
	if out.Region, err = decodeOptional[string](raw, "region"); err != nil {
		return err
	}
	if out.Country, err = decodeOptional[string](raw, "country"); err != nil {
		return err
	}
	if out.Timezone, err = decodeOptional[string](raw, "timezone"); err != nil {
		return err
	}
	*l = out
	return nil
}

// Citation is a source the provider gives for a TextBlock. A nil field was not given.
type Citation struct {
	URL   string  `json:"url"`
	Title *string `json:"title,omitempty"`
	// CitedText is text of the source.
	CitedText *string `json:"cited_text,omitempty"`
	// Start and End bound the part of the block's text that the source belongs to, in Unicode code
	// points (runes, not bytes), End exclusive. Both are nil when the provider names no part.
	Start *uint64 `json:"start,omitempty"`
	End   *uint64 `json:"end,omitempty"`
	// Encrypted is Anthropic's opaque reference to the source, sent back with the block.
	Encrypted *string `json:"encrypted,omitempty"`
}

func (c *Citation) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("url", "title", "cited_text", "start", "end", "encrypted"))
	if err != nil {
		return err
	}
	urlRaw, ok := raw["url"]
	if !ok {
		return fmt.Errorf("citation missing required field \"url\"")
	}
	var out Citation
	if out.URL, err = decodeExactString(urlRaw); err != nil {
		return err
	}
	if out.Title, err = decodeOptional[string](raw, "title"); err != nil {
		return err
	}
	if out.CitedText, err = decodeOptional[string](raw, "cited_text"); err != nil {
		return err
	}
	if out.Start, err = decodeOptional[uint64](raw, "start"); err != nil {
		return err
	}
	if out.End, err = decodeOptional[uint64](raw, "end"); err != nil {
		return err
	}
	if out.Encrypted, err = decodeOptional[string](raw, "encrypted"); err != nil {
		return err
	}
	*c = out
	return nil
}

// decodeOptional decodes the field key, nil when it is absent or null.
func decodeOptional[T any](raw map[string]json.RawMessage, key string) (*T, error) {
	val, ok := raw[key]
	if !ok || isJSONNull(val) {
		return nil, nil
	}
	var out T
	if err := json.Unmarshal(val, &out); err != nil {
		return nil, fmt.Errorf("field %q: %w", key, err)
	}
	return &out, nil
}

// decodeOptionalStrings decodes a list of strings, nil when it is absent or null.
func decodeOptionalStrings(raw map[string]json.RawMessage, key string) ([]string, error) {
	items, err := decodeOptional[[]json.RawMessage](raw, key)
	if err != nil || items == nil {
		return nil, err
	}
	out := make([]string, 0, len(*items))
	for _, item := range *items {
		s, err := decodeExactString(item)
		if err != nil {
			return nil, fmt.Errorf("field %q: %w", key, err)
		}
		out = append(out, s)
	}
	return out, nil
}

// decodeProviderToolData decodes the provider and data fields of a provider_tool block or chunk.
func decodeProviderToolData(raw map[string]json.RawMessage) (ProviderKind, map[string]any, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "provider", "data")); err != nil {
		return "", nil, err
	}
	providerRaw, ok := raw["provider"]
	if !ok {
		return "", nil, fmt.Errorf("provider_tool missing required field \"provider\"")
	}
	var provider ProviderKind
	if err := json.Unmarshal(providerRaw, &provider); err != nil {
		return "", nil, err
	}
	dataRaw, ok := raw["data"]
	if !ok {
		return "", nil, fmt.Errorf("provider_tool missing required field \"data\"")
	}
	data, err := decodeJSONObjectMap(dataRaw)
	return provider, data, err
}

func marshalProviderToolData(provider ProviderKind, data map[string]any) ([]byte, error) {
	if data == nil {
		data = map[string]any{}
	}
	return json.Marshal(struct {
		Kind     string         `json:"kind"`
		Provider ProviderKind   `json:"provider"`
		Data     map[string]any `json:"data"`
	}{"provider_tool", provider, data})
}

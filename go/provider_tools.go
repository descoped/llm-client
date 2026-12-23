package llmclient

import (
	"encoding/json"
	"fmt"
	"math"
)

// ProviderTool is a tool the provider runs itself: a closed sum type (WebSearchTool, WebFetchTool,
// CodeExecutionTool, FileSearchTool, MCPTool, ToolSearchTool) sealed by an unexported marker method.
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
	// TimeRange limits the search to pages of this time. Only the Gemini API takes it.
	TimeRange *TimeRange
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

// CodeExecutionTool lets the provider run code the model writes.
type CodeExecutionTool struct {
	// Container is the id of an earlier container, whose files are still there (LlmResponse.ContainerID);
	// nil for a new one.
	Container *string
}

// FileSearchTool lets the provider search files the caller has given it. A nil field is not sent.
type FileSearchTool struct {
	// Stores are the provider's ids or names of the places that hold the files.
	Stores []string
	// MaxResults is the most results of one search.
	MaxResults *uint32
	// Filter limits the files, in the provider's own form: a FileFilterObject on openai, a
	// FileFilterExpression on gemini.
	Filter FileFilter
}

// MCPTool lets the provider connect to remote MCP servers, list their tools and call them itself.
type MCPTool struct {
	// Servers are the servers the provider reaches, at least one, each with a name of its own.
	Servers []MCPServer
}

// MCPServer is one remote MCP server the provider reaches over HTTPS (spec §2.4).
//
// Authorization is a secret: formatting a server or a request that holds one shows
// <redacted:oauth_bearer>, and it is never part of the JSON form, so the request_digest and a
// cassette do not hold it and decoding refuses the key. The credential stays the caller's: the
// provider reads it each time it writes the request, at every attempt, so the caller closes it after
// the call; one closed before an attempt ends the call with configuration.
type MCPServer struct {
	// Name is the caller's name for the server, unique in the request.
	Name string
	// URL is the server's absolute https:// URL.
	URL string
	// Authorization is the OAuth access token the server takes, an oauth_bearer credential; nil for none.
	Authorization *ProviderCredential
	// AllowedTools are the only tools of the server the model may call; nil for all of them.
	AllowedTools []string
	// DeferLoading set to true keeps the server's tools out of the model's context until a
	// ToolSearchTool finds them; only true is sent.
	DeferLoading *bool
}

// ToolSearchTool lets the model search the deferred tools and MCP servers (DeferLoading) by what
// they do and load the ones it needs. It has no options.
type ToolSearchTool struct{}

// MarshalJSON writes the server's JSON form, which never holds Authorization.
func (s MCPServer) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Name         string   `json:"name"`
		URL          string   `json:"url"`
		AllowedTools []string `json:"allowed_tools,omitzero"`
		DeferLoading *bool    `json:"defer_loading,omitempty"`
	}{s.Name, s.URL, s.AllowedTools, s.DeferLoading})
}

// UnmarshalJSON strictly decodes a server; an authorization key is refused as unknown.
func (s *MCPServer) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("name", "url", "allowed_tools", "defer_loading"))
	if err != nil {
		return err
	}
	var out MCPServer
	for _, field := range []struct {
		key string
		to  *string
	}{{"name", &out.Name}, {"url", &out.URL}} {
		val, ok := raw[field.key]
		if !ok {
			return fmt.Errorf("MCP server missing required field %q", field.key)
		}
		if *field.to, err = decodeExactString(val); err != nil {
			return fmt.Errorf("field %q: %w", field.key, err)
		}
	}
	if out.AllowedTools, err = decodeOptionalStrings(raw, "allowed_tools"); err != nil {
		return err
	}
	if out.DeferLoading, err = decodeOptional[bool](raw, "defer_loading"); err != nil {
		return err
	}
	*s = out
	return nil
}

// FileFilter is what limits the files of a FileSearchTool: a closed sum type (FileFilterExpression,
// FileFilterObject) sealed by an unexported marker method.
type FileFilter interface {
	isFileFilter()
}

// FileFilterExpression is a filter as a string, the form gemini takes.
type FileFilterExpression string

// FileFilterObject is a filter as a JSON object, the form openai takes.
type FileFilterObject map[string]any

func (FileFilterExpression) isFileFilter() { /* seals the FileFilter union */ }
func (FileFilterObject) isFileFilter()     { /* seals the FileFilter union */ }

func (WebSearchTool) isProviderTool()     { /* seals the ProviderTool union */ }
func (WebFetchTool) isProviderTool()      { /* seals the ProviderTool union */ }
func (CodeExecutionTool) isProviderTool() { /* seals the ProviderTool union */ }
func (FileSearchTool) isProviderTool()    { /* seals the ProviderTool union */ }
func (MCPTool) isProviderTool()           { /* seals the ProviderTool union */ }
func (ToolSearchTool) isProviderTool()    { /* seals the ProviderTool union */ }

func (WebSearchTool) ProviderToolKind() string     { return "web_search" }
func (WebFetchTool) ProviderToolKind() string      { return "web_fetch" }
func (CodeExecutionTool) ProviderToolKind() string { return "code_execution" }
func (FileSearchTool) ProviderToolKind() string    { return "file_search" }
func (MCPTool) ProviderToolKind() string           { return "mcp" }
func (ToolSearchTool) ProviderToolKind() string    { return "tool_search" }

func (t WebSearchTool) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind           string        `json:"kind"`
		MaxUses        *uint32       `json:"max_uses,omitempty"`
		AllowedDomains []string      `json:"allowed_domains,omitzero"`
		BlockedDomains []string      `json:"blocked_domains,omitzero"`
		UserLocation   *UserLocation `json:"user_location,omitempty"`
		TimeRange      *TimeRange    `json:"time_range,omitempty"`
	}{"web_search", t.MaxUses, t.AllowedDomains, t.BlockedDomains, t.UserLocation, t.TimeRange})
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

func (t CodeExecutionTool) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string  `json:"kind"`
		Container *string `json:"container,omitempty"`
	}{"code_execution", t.Container})
}

func (t FileSearchTool) MarshalJSON() ([]byte, error) {
	stores := t.Stores
	if stores == nil {
		stores = []string{}
	}
	return json.Marshal(struct {
		Kind       string     `json:"kind"`
		Stores     []string   `json:"stores"`
		MaxResults *uint32    `json:"max_results,omitempty"`
		Filter     FileFilter `json:"filter,omitempty"`
	}{"file_search", stores, t.MaxResults, t.Filter})
}

func (t MCPTool) MarshalJSON() ([]byte, error) {
	servers := t.Servers
	if servers == nil {
		servers = []MCPServer{}
	}
	return json.Marshal(struct {
		Kind    string      `json:"kind"`
		Servers []MCPServer `json:"servers"`
	}{"mcp", servers})
}

func (ToolSearchTool) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
	}{"tool_search"})
}

// UnmarshalProviderTool strictly decodes a tagged ProviderTool JSON object.
func UnmarshalProviderTool(data []byte) (ProviderTool, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "web_search":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "max_uses", "allowed_domains", "blocked_domains", "user_location", "time_range")); err != nil {
			return nil, err
		}
		var t WebSearchTool
		if t.MaxUses, err = decodeOptionalCount(raw, "max_uses"); err != nil {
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
		if t.TimeRange, err = decodeOptional[TimeRange](raw, "time_range"); err != nil {
			return nil, err
		}
		return t, nil
	case "web_fetch":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "max_uses", "allowed_domains", "blocked_domains", "max_content_tokens")); err != nil {
			return nil, err
		}
		var t WebFetchTool
		if t.MaxUses, err = decodeOptionalCount(raw, "max_uses"); err != nil {
			return nil, err
		}
		if t.AllowedDomains, err = decodeOptionalStrings(raw, "allowed_domains"); err != nil {
			return nil, err
		}
		if t.BlockedDomains, err = decodeOptionalStrings(raw, "blocked_domains"); err != nil {
			return nil, err
		}
		if t.MaxContentTokens, err = decodeOptionalCount(raw, "max_content_tokens"); err != nil {
			return nil, err
		}
		return t, nil
	case "code_execution":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "container")); err != nil {
			return nil, err
		}
		var t CodeExecutionTool
		if t.Container, err = decodeOptional[string](raw, "container"); err != nil {
			return nil, err
		}
		return t, nil
	case "file_search":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "stores", "max_results", "filter")); err != nil {
			return nil, err
		}
		var t FileSearchTool
		if t.Stores, err = decodeOptionalStrings(raw, "stores"); err != nil {
			return nil, err
		}
		if t.Stores == nil {
			return nil, fmt.Errorf("file_search missing required field \"stores\"")
		}
		if t.MaxResults, err = decodeOptionalCount(raw, "max_results"); err != nil {
			return nil, err
		}
		if t.Filter, err = decodeFileFilter(raw["filter"]); err != nil {
			return nil, err
		}
		return t, nil
	case "mcp":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "servers")); err != nil {
			return nil, err
		}
		servers, err := decodeOptional[[]MCPServer](raw, "servers")
		if err != nil {
			return nil, err
		}
		if servers == nil {
			return nil, fmt.Errorf("mcp missing required field \"servers\"")
		}
		return MCPTool{Servers: *servers}, nil
	case "tool_search":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolSearchTool{}, nil
	default:
		return nil, fmt.Errorf("unknown provider tool kind %q", kind)
	}
}

// decodeFileFilter decodes a string or an object, nil when the field is absent or null.
func decodeFileFilter(raw json.RawMessage) (FileFilter, error) {
	if len(raw) == 0 || isJSONNull(raw) {
		return nil, nil
	}
	if text, err := decodeExactString(raw); err == nil {
		return FileFilterExpression(text), nil
	}
	object, err := decodeJSONObjectMap(raw)
	if err != nil {
		return nil, fmt.Errorf("field \"filter\" must be a string or an object: %w", err)
	}
	return FileFilterObject(object), nil
}

// TimeRange is the time a web search is limited to: from Start on and before End, each an RFC 3339 date
// and time with its offset, such as 2026-12-01T00:00:00Z.
type TimeRange struct {
	Start string `json:"start"`
	End   string `json:"end"`
}

func (r *TimeRange) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("start", "end"))
	if err != nil {
		return err
	}
	var out TimeRange
	for _, field := range []struct {
		key string
		to  *string
	}{{"start", &out.Start}, {"end", &out.End}} {
		val, ok := raw[field.key]
		if !ok {
			return fmt.Errorf("time range missing required field %q", field.key)
		}
		if *field.to, err = decodeExactString(val); err != nil {
			return fmt.Errorf("field %q: %w", field.key, err)
		}
	}
	*r = out
	return nil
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
	URL *string `json:"url,omitempty"`
	// FileID is the provider's id of the file that is the source, or of a file the model made.
	FileID *string `json:"file_id,omitempty"`
	// ContainerID names the container that holds the file, when it is there.
	ContainerID *string `json:"container_id,omitempty"`
	Title       *string `json:"title,omitempty"`
	// CitedText is text of the source.
	CitedText *string `json:"cited_text,omitempty"`
	// Page is the page of the source, as the provider counts it.
	Page *uint64 `json:"page,omitempty"`
	// Start and End bound the part of the block's text that the source belongs to, in Unicode code
	// points (runes, not bytes), End exclusive. Both are nil when the provider names no part.
	Start *uint64 `json:"start,omitempty"`
	End   *uint64 `json:"end,omitempty"`
	// Encrypted is Anthropic's opaque reference to the source, sent back with the block.
	Encrypted *string `json:"encrypted,omitempty"`
}

func (c *Citation) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("url", "file_id", "container_id", "title", "cited_text", "page", "start", "end", "encrypted"))
	if err != nil {
		return err
	}
	var out Citation
	if out.URL, err = decodeOptional[string](raw, "url"); err != nil {
		return err
	}
	if out.FileID, err = decodeOptional[string](raw, "file_id"); err != nil {
		return err
	}
	if out.ContainerID, err = decodeOptional[string](raw, "container_id"); err != nil {
		return err
	}
	if out.Title, err = decodeOptional[string](raw, "title"); err != nil {
		return err
	}
	if out.CitedText, err = decodeOptional[string](raw, "cited_text"); err != nil {
		return err
	}
	if out.Page, err = decodeOptionalInteger(raw, "page"); err != nil {
		return err
	}
	if out.Start, err = decodeOptionalInteger(raw, "start"); err != nil {
		return err
	}
	if out.End, err = decodeOptionalInteger(raw, "end"); err != nil {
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

const (
	// maxCount is the largest value of a count a caller sets, the same in every language (spec §2.4).
	maxCount = math.MaxInt32
	// maxInteger is the largest value of any other integer: the largest that every JSON reader holds exactly
	// (RFC 8259 §6, spec §1.5).
	maxInteger = 1<<53 - 1
)

// decodeOptionalCount decodes a count a caller sets, at most maxCount, nil when it is absent or null.
func decodeOptionalCount(raw map[string]json.RawMessage, key string) (*uint32, error) {
	return decodeOptionalAtMost[uint32](raw, key, maxCount)
}

// decodeOptionalInteger decodes any other integer, at most maxInteger, nil when it is absent or null.
func decodeOptionalInteger(raw map[string]json.RawMessage, key string) (*uint64, error) {
	return decodeOptionalAtMost[uint64](raw, key, maxInteger)
}

func decodeOptionalAtMost[T uint32 | uint64](raw map[string]json.RawMessage, key string, most T) (*T, error) {
	val, err := decodeOptional[T](raw, key)
	if err == nil && val != nil && *val > most {
		return nil, fmt.Errorf("field %q must not be above %d", key, most)
	}
	return val, err
}

// decodeOptionalString decodes a string, nil when it is absent or null.
func decodeOptionalString(raw map[string]json.RawMessage, key string) (*string, error) {
	val, ok := raw[key]
	if !ok || isJSONNull(val) {
		return nil, nil
	}
	text, err := decodeExactString(val)
	if err != nil {
		return nil, fmt.Errorf("field %q: %w", key, err)
	}
	return &text, nil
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

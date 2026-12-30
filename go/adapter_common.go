package llmclient

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptrace"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

// CreateProvider constructs the concrete Provider for any validated ProviderProfile and optional
// ProviderCredential, failing closed on incompatible credential kinds.
func CreateProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (Provider, error) {
	if profile == nil {
		return nil, NewConfigurationError("profile must not be nil")
	}
	observer := options.Observer
	options.Observer = nil
	provider, err := buildProvider(profile, cred, options)
	if err != nil {
		return nil, err
	}
	if observer != nil {
		return observeProvider(provider, observer), nil
	}
	return provider, nil
}

func buildProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (Provider, error) {
	switch profile.Kind() {
	case ProviderKindOpenAI:
		return NewOpenAIResponsesProvider(profile, cred, options)
	case ProviderKindOpenAICompatible:
		return NewOpenAICompatibleProvider(profile, cred, options)
	case ProviderKindOpenRouter:
		return NewOpenRouterProvider(profile, cred, options)
	case ProviderKindGemini:
		return NewGeminiProvider(profile, cred, options)
	case ProviderKindAnthropic:
		return NewAnthropicProvider(profile, cred, options)
	case ProviderKindSystemOne:
		return NewSystemOneProvider(profile, cred, options)
	}
	return nil, NewConfigurationError(fmt.Sprintf("unsupported provider kind %q", profile.Kind()))
}

// DirectOption configures optional settings for direct vendor factory functions.
type DirectOption func(*directConfig)

type directConfig struct {
	baseURL    *string
	baseURLSet bool
	options    ClientOptions
}

// WithBaseURL overrides the provider's base URL on a direct vendor factory that uses a vendor default
// (OpenAI, Gemini, GeminiVertex, Anthropic, OpenRouter, SystemOne). Passing WithBaseURL to OpenAICompatible
// or AzureOpenAI fails closed with configuration error because those factories take the URL positionally.
func WithBaseURL(baseURL string) DirectOption {
	return func(c *directConfig) {
		u := baseURL
		c.baseURL = &u
		c.baseURLSet = true
	}
}

// WithClientOptions supplies custom ClientOptions to a direct vendor factory.
func WithClientOptions(opts ClientOptions) DirectOption {
	return func(c *directConfig) {
		c.options = opts
	}
}

func applyDirectOptions(baseURL *string, opts []DirectOption) directConfig {
	cfg := directConfig{
		baseURL: baseURL,
		options: DefaultClientOptions(),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// OpenAI constructs an OpenAI Responses API provider directly from an API key. It gives out a Decider over
// OpenAI's decision route (spec §7.6) beside its other call interfaces.
func OpenAI(apiKey string, opts ...DirectOption) (Provider, error) {
	cfg := applyDirectOptions(nil, opts)
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "openai",
		Kind:    ProviderKindOpenAI,
		BaseURL: cfg.baseURL,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	cred, err := NewAPIKeyCredential(apiKey)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cred.Close() }()
	return CreateProvider(profile, cred, cfg.options)
}

// Gemini constructs a Google Gemini Developer API provider directly from an API key.
func Gemini(apiKey string, opts ...DirectOption) (Provider, error) {
	cfg := applyDirectOptions(nil, opts)
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "gemini",
		Kind:    ProviderKindGemini,
		BaseURL: cfg.baseURL,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	cred, err := NewAPIKeyCredential(apiKey)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cred.Close() }()
	return CreateProvider(profile, cred, cfg.options)
}

// GeminiVertex constructs a Google Gemini Vertex AI provider using gcp_adc credentials.
// Requires a non-empty accessToken eagerly.
func GeminiVertex(project, location, accessToken string, opts ...DirectOption) (Provider, error) {
	if strings.TrimSpace(accessToken) == "" {
		return nil, NewConfigurationError("GeminiVertex requires a non-empty access_token")
	}
	cfg := applyDirectOptions(nil, opts)
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "gemini-vertex",
		Kind:    ProviderKindGemini,
		BaseURL: cfg.baseURL,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	tok := accessToken
	cred, err := NewGCPADCCredential(project, location, &tok)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cred.Close() }()
	return CreateProvider(profile, cred, cfg.options)
}

// Anthropic constructs an Anthropic Messages API provider directly from an API key.
func Anthropic(apiKey string, opts ...DirectOption) (Provider, error) {
	cfg := applyDirectOptions(nil, opts)
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "anthropic",
		Kind:    ProviderKindAnthropic,
		BaseURL: cfg.baseURL,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	cred, err := NewAPIKeyCredential(apiKey)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cred.Close() }()
	return CreateProvider(profile, cred, cfg.options)
}

// OpenRouter constructs an OpenRouter provider directly from an API key. Its chat is Chat Completions, and it gives
// out a Decider over OpenRouter's decision route (spec §7.6) beside its other call interfaces.
func OpenRouter(apiKey string, opts ...DirectOption) (Provider, error) {
	cfg := applyDirectOptions(nil, opts)
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "openrouter",
		Kind:    ProviderKindOpenRouter,
		BaseURL: cfg.baseURL,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	cred, err := NewAPIKeyCredential(apiKey)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cred.Close() }()
	return CreateProvider(profile, cred, cfg.options)
}

// OpenAICompatible constructs an OpenAI-compatible Chat Completions provider.
// Pass apiKey == "" for keyless loopback servers; remote endpoints without an API key fail closed.
func OpenAICompatible(baseURL, apiKey string, opts ...DirectOption) (Provider, error) {
	u := baseURL
	cfg := applyDirectOptions(&u, opts)
	if cfg.baseURLSet {
		return nil, NewConfigurationError("OpenAICompatible takes baseURL positionally and does not accept WithBaseURL")
	}
	params := ProviderProfileParams{
		ID:      "openai-compatible",
		Kind:    ProviderKindOpenAICompatible,
		BaseURL: cfg.baseURL,
	}
	var cred *ProviderCredential
	profile, err := NewProviderProfile(params)
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	if apiKey != "" {
		c, err := NewAPIKeyCredential(apiKey)
		if err != nil {
			return nil, err
		}
		defer func() { _ = c.Close() }()
		cred = c
	}
	return CreateProvider(profile, cred, cfg.options)
}

// SystemOne constructs a provider of TypeSafe's System One decisions (spec §7.6), at https://api.typesafe.ai or,
// with WithBaseURL, at a server that speaks its protocol, such as a local one. It gives out a Decider and no chat.
// Pass apiKey == "" for a keyless server, which must be on an exact loopback address. An oauth_bearer token goes
// through CreateProvider, as for the other kinds that take one.
func SystemOne(apiKey string, opts ...DirectOption) (Provider, error) {
	cfg := applyDirectOptions(nil, opts)
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "system-one",
		Kind:    ProviderKindSystemOne,
		BaseURL: cfg.baseURL,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	var cred *ProviderCredential
	if apiKey != "" {
		c, err := NewAPIKeyCredential(apiKey)
		if err != nil {
			return nil, err
		}
		defer func() { _ = c.Close() }()
		cred = c
	}
	return CreateProvider(profile, cred, cfg.options)
}

// AzureOpenAI constructs an Azure OpenAI provider (Chat Completions + /openai/models).
func AzureOpenAI(endpoint, deployment, apiVersion, apiKey string, opts ...DirectOption) (Provider, error) {
	u := endpoint
	cfg := applyDirectOptions(&u, opts)
	if cfg.baseURLSet {
		return nil, NewConfigurationError("AzureOpenAI takes endpoint positionally and does not accept WithBaseURL")
	}
	dep := deployment
	ver := apiVersion
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:         "azure-openai",
		Kind:       ProviderKindOpenAICompatible,
		BaseURL:    cfg.baseURL,
		Deployment: &dep,
		APIVersion: &ver,
	})
	if err != nil {
		return nil, NewConfigurationError(err.Error())
	}
	cred, err := NewAPIKeyCredential(apiKey)
	if err != nil {
		return nil, err
	}
	defer func() { _ = cred.Close() }()
	return CreateProvider(profile, cred, cfg.options)
}

func parseOpenAIModelsList(kind ProviderKind, rawBody []byte) ([]ModelInfo, error) {
	val, err := decodeJSONMap(rawBody)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid models list JSON: %v", err))
	}
	if err := refuseOpenAIDialectError(kind, val, ""); err != nil {
		return nil, err
	}
	data, ok := jsonSlice(val, "data")
	if !ok {
		return nil, NewParseError("models list response missing 'data' array")
	}
	models := make([]ModelInfo, 0, len(data))
	for _, item := range data {
		obj, ok := item.(map[string]any)
		if !ok {
			return nil, NewParseError("models list entry must be an object")
		}
		id, ok := jsonString(obj, "id")
		if !ok || id == "" {
			return nil, NewParseError("models list entry missing non-empty 'id'")
		}
		info := ModelInfo{ID: id}
		if kind == ProviderKindOpenRouter {
			addOpenRouterFacts(&info, obj)
		}
		models = append(models, info)
	}
	return models, nil
}

// addOpenRouterFacts fills in the facts OpenRouter publishes about a model (spec §7.1).
func addOpenRouterFacts(info *ModelInfo, obj map[string]any) {
	if name, ok := jsonString(obj, "name"); ok && name != "" {
		info.DisplayName = &name
	}
	topProvider, _ := jsonMap(obj, "top_provider")
	architecture, _ := jsonMap(obj, "architecture")
	reasoning, _ := jsonMap(obj, "reasoning")
	info.ContextWindow = tokenCount(obj, "context_length")
	info.MaxOutput = tokenCount(topProvider, "max_completion_tokens")
	info.InputModalities = openRouterModalities(architecture, "input_modalities")
	info.OutputModalities = openRouterModalities(architecture, "output_modalities")
	if levels, ok := jsonSlice(reasoning, "supported_efforts"); ok {
		info.ReasoningEfforts = []ReasoningEffort{}
		for _, item := range levels {
			name, _ := item.(string)
			level := ReasoningEffort(name)
			if slices.Contains(AllReasoningEfforts(), level) {
				info.ReasoningEfforts = append(info.ReasoningEfforts, level)
			}
		}
	}
	if parameters, ok := jsonSlice(obj, "supported_parameters"); ok {
		tools := slices.Contains(parameters, any("tools"))
		structured := slices.Contains(parameters, any("structured_outputs"))
		info.ToolUse, info.StructuredOutputs = &tools, &structured
	}
}

// openRouterModalities gives OpenRouter's kinds of data their standard names, in its order (spec
// §7.1). It is nil when the list is not published.
func openRouterModalities(architecture map[string]any, key string) []string {
	items, ok := jsonSlice(architecture, key)
	if !ok {
		return nil
	}
	names := []string{}
	for _, item := range items {
		if name, ok := item.(string); ok {
			if name == "file" {
				name = "document"
			}
			names = append(names, name)
		}
	}
	return names
}

// tokenCount reads a count or a published token limit as jsonTokenCount does, nil when it is not there.
func tokenCount(obj map[string]any, key string) *uint64 {
	if n, ok := jsonTokenCount(obj, key); ok {
		return &n
	}
	return nil
}

// defaultDocumentName is the filename OpenAI is sent for a document that has none: it refuses file
// data without one.
const defaultDocumentName = "document.pdf"

// mediaURL is a source as the one string the OpenAI wires take: a data URL, or the URL itself.
func mediaURL(source MediaSource) (string, error) {
	switch s := source.(type) {
	case Base64Source:
		return "data:" + s.MediaType + ";base64," + s.Data, nil
	case URLSource:
		return s.URL, nil
	}
	return "", NewInternalError(fmt.Sprintf("unreachable media source %T", source))
}

// mediaParts is the wire form of each block, made by part.
func mediaParts(media []MediaBlock, part func(ContentBlock) (map[string]any, error)) ([]any, error) {
	parts := make([]any, 0, len(media))
	for _, block := range media {
		p, err := part(block)
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	return parts, nil
}

// toolResultOutput is a tool result in an OpenAI dialect: the text, wrapped when it is an error, and
// the media after it (spec §7, "Images and documents in a tool result").
func toolResultOutput(b ToolResultBlock, textType string, part func(ContentBlock) (map[string]any, error)) (any, error) {
	text := b.Output
	if b.IsError {
		wrapped, err := jsonInString(map[string]any{"error": b.Output})
		if err != nil {
			return nil, encodeError("tool error", err)
		}
		text = string(wrapped)
	}
	return textAndMedia(text, textType, b.Media, part)
}

// textAndMedia is text alone without media, otherwise a list: the text, if any, then the media.
func textAndMedia(text, textType string, media []MediaBlock, part func(ContentBlock) (map[string]any, error)) (any, error) {
	if len(media) == 0 {
		return text, nil
	}
	parts, err := mediaParts(media, part)
	if err != nil {
		return nil, err
	}
	if text != "" {
		parts = append([]any{map[string]any{"type": textType, "text": text}}, parts...)
	}
	return parts, nil
}

// splitOpeningSystem is the text of each opening system message, and the messages from the first user or assistant
// message on, which hold the later system messages in their places (spec §2.4). Every system message holds text
// alone.
func splitOpeningSystem(messages []Message) ([]string, []Message, error) {
	start := openingSystemMessages(messages)
	conversation := messages[start:]
	for _, msg := range conversation {
		if msg.Role == RoleSystem {
			if _, err := systemText(msg); err != nil {
				return nil, nil, err
			}
		}
	}
	opening := make([]string, start)
	for i, msg := range messages[:start] {
		text, err := systemText(msg)
		if err != nil {
			return nil, nil, err
		}
		opening[i] = text
	}
	return opening, conversation, nil
}

// systemText is the text blocks of a system message, joined; any other block is refused.
func systemText(msg Message) (string, error) {
	var buf strings.Builder
	for _, block := range msg.Content {
		switch b := block.(type) {
		case TextBlock:
			buf.WriteString(b.Text)
			continue
		case ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
			return "", NewConfigurationError("system message may contain only text content blocks")
		}
		return "", NewInternalError(fmt.Sprintf("unreachable content block %T", block))
	}
	return buf.String(), nil
}

// citeLastText adds citation to the last text block; without one it is dropped (spec §4.2).
func citeLastText(content []ContentBlock, citation Citation) {
	for i := len(content) - 1; i >= 0; i-- {
		if text, ok := content[i].(TextBlock); ok {
			text.Citations = append(text.Citations, citation)
			content[i] = text
			return
		}
	}
}

// urlCitation reads a url_citation object of the OpenAI wires; ok is false without a URL (spec §7).
func urlCitation(obj map[string]any) (citation Citation, ok bool) {
	url := nonEmptyString(obj, "url")
	if url == nil {
		return Citation{}, false
	}
	citation = Citation{URL: url, Title: nonEmptyString(obj, "title"), CitedText: nonEmptyString(obj, "content")}
	citation.Start, citation.End = citationSpan(obj)
	return citation, true
}

// citationSpan is the part of the text an OpenAI annotation is about, nil when it names none (spec §7).
func citationSpan(obj map[string]any) (start, end *uint64) {
	from, hasStart := jsonTokenCount(obj, "start_index")
	to, hasEnd := jsonTokenCount(obj, "end_index")
	if hasStart && hasEnd && from < to {
		return &from, &to
	}
	return nil, nil
}

// citationsIn returns every item of the array key that read finds a citation in.
func citationsIn(obj map[string]any, key string, read func(map[string]any) (Citation, bool)) []Citation {
	items, _ := jsonSlice(obj, key)
	var found []Citation
	for _, raw := range items {
		if item, ok := raw.(map[string]any); ok {
			if citation, ok := read(item); ok {
				found = append(found, citation)
			}
		}
	}
	return found
}

// bearerScheme is the Authorization scheme of an OAuth 2.0 bearer token with its separator (RFC 6750, section 2.1).
const bearerScheme = "Bearer "

// bearerAuthorization is the Authorization value for token, in a new slice the caller owns and wipes.
func bearerAuthorization(token []byte) []byte {
	value := make([]byte, 0, len(bearerScheme)+len(token))
	value = append(value, bearerScheme...)
	return append(value, token...)
}

// vendorKeyOrBearer is the auth header of a provider that takes an api_key in a header of its own, keyHeader, or
// an oauth_bearer token as a bearer token in Authorization (RFC 6750). ok is false for any other credential. The
// value is a copy the provider owns and wipes when it closes.
func vendorKeyOrBearer(cred *ProviderCredential, keyHeader string) (name string, value []byte, bearer, ok bool) {
	if key, isKey := cred.exposeAPIKey(); isKey {
		defer clear(key)
		return keyHeader, slices.Clone(key), false, true
	}
	if token, isToken := cred.exposeOAuthBearer(); isToken {
		defer clear(token)
		return "Authorization", bearerAuthorization(token), true, true
	}
	return "", nil, false, false
}

// apiKeyBearer is the Authorization value of a provider that takes nothing but an api_key, which it sends as a
// bearer token (RFC 6750). provider names it in the error for a missing or other credential.
func apiKeyBearer(cred *ProviderCredential, provider string) ([]byte, error) {
	if cred == nil {
		return nil, NewConfigurationError(provider + " requires an api_key credential")
	}
	key, ok := cred.exposeAPIKey()
	if !ok {
		return nil, NewConfigurationError(fmt.Sprintf("%s requires api_key credential, got %s", provider, cred.AuthMode()))
	}
	defer clear(key)
	return bearerAuthorization(key), nil
}

// advertisedCapabilities is what an adapter's Chat advertises: ClientOptions.ChatCapabilitiesOverride when it is
// set, in place of the adapter's own defaults. An empty override is set: a chat with no capabilities.
func advertisedCapabilities(options ClientOptions, defaults ...ChatCapability) ChatCapabilitySet {
	if options.ChatCapabilitiesOverride != nil {
		return options.ChatCapabilitiesOverride.Clone()
	}
	return NewChatCapabilitySet(defaults...)
}

// attemptPost is the POST of one attempt, built in step 2 of the attempt loop, once the attempt is admitted
// (spec §6.2.1): the call's request checked for well-formed text (spec §7), then its URL written, its body
// encoded (an MCP server's token read as it is) and its headers set. Every operation of every provider builds
// its request this way, so a request that cannot be built fails the same way whatever it came through.
type attemptPost struct {
	request any
	url     func() (string, error)
	encode  func() ([]byte, error)
	headers func(*http.Request) error
	// contentType, when set, is the body's own type, set after headers.
	contentType string
}

func (a attemptPost) build(ctx context.Context) (*http.Request, error) {
	if err := requireWellFormed(a.request); err != nil {
		return nil, err
	}
	endpoint, err := a.url()
	if err != nil {
		return nil, err
	}
	content, err := a.encode()
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(content))
	if err != nil {
		return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
	}
	if err := a.headers(httpReq); err != nil {
		return nil, err
	}
	if a.contentType != "" {
		httpReq.Header.Set(headerContentType, a.contentType)
	}
	return sentOnce(httpReq), nil
}

// sentOnce keeps net/http from sending a POST again that an HTTP/2 server refused (REFUSED_STREAM, GOAWAY): it would,
// with its own waits, and past the retry policy, the limiter and the observer (spec §6.1, "One send per attempt").
// Before the request is on a connection, it may still take another one.
func sentOnce(req *http.Request) *http.Request {
	var http2, sent atomic.Bool
	body := req.GetBody
	req.GetBody = func() (io.ReadCloser, error) {
		if sent.Load() {
			return nil, errors.New("the server refused the request before it processed it")
		}
		return body()
	}
	return req.WithContext(httptrace.WithClientTrace(req.Context(), &httptrace.ClientTrace{
		GotConn: func(info httptrace.GotConnInfo) {
			conn, ok := info.Conn.(*tls.Conn)
			http2.Store(ok && conn.ConnectionState().NegotiatedProtocol == "h2")
		},
		WroteHeaders: func() { sent.Store(http2.Load()) },
	}))
}

// mcpToken is the place of an MCP server's token in a request body, prefix before it: it holds the
// credential, not the token. attemptBody reads the token when it encodes the body for an attempt, so
// a credential closed by then fails as configuration and nothing is sent (spec §2.4, §6.2.1).
// Pre-flight has checked the authorization is an open oauth_bearer credential.
type mcpToken struct {
	credential *ProviderCredential
	prefix     string
}

// MarshalJSON writes prefix and the token as a JSON string.
func (t mcpToken) MarshalJSON() ([]byte, error) {
	token, ok := t.credential.exposeOAuthBearer()
	if !ok {
		return nil, NewConfigurationError("an MCP server's authorization must be an oauth_bearer credential that is not closed")
	}
	defer clear(token)
	return marshalJSONNoEscape(t.prefix + string(token))
}

// requireWellFormed refuses a request that holds text that is not well-formed Unicode (spec §7,
// "Well-formed text"). encoding/json would write such text with U+FFFD in its place, so each build
// closure checks the call's request before it writes the URL and encodes the body: in step 2 of the
// attempt loop, once the attempt is admitted (spec §6.2.1), whatever the operation.
func requireWellFormed(request any) error {
	if !wellFormedText(reflect.ValueOf(request), map[visit]bool{}) {
		return NewConfigurationError(errNotWellFormed)
	}
	return nil
}

// wellFormedJSON is a caller's value in a request body that is not part of the request, whose text attemptPost
// checks: its own text is checked as it is encoded.
type wellFormedJSON struct{ value any }

func (j wellFormedJSON) MarshalJSON() ([]byte, error) {
	if err := requireWellFormed(j.value); err != nil {
		return nil, err
	}
	return marshalJSONNoEscape(j.value)
}

// attemptBody encodes a request body for one attempt and reads each MCP server's token as it does: a
// credential closed by then, or preferences that are not well-formed text, fail with their own configuration
// error, and any other failure to encode is internal, named after what, the kind of request.
func attemptBody(body map[string]any, what string) ([]byte, error) {
	encoded, err := marshalJSONNoEscape(body)
	if err != nil {
		return nil, encodeError(what, err)
	}
	return encoded, nil
}

// encodeError is the error of a value that failed to encode: its own, or configuration, named after what. What
// encoding/json refuses came with the request: a value that is no JSON, or one that is nested too deeply.
func encodeError(what string, err error) error {
	var providerErr *LlmProviderError
	if errors.As(err, &providerErr) {
		return providerErr
	}
	return NewConfigurationError(fmt.Sprintf("the request cannot be written as JSON: %s: %v", what, err))
}

// setToolOptions adds the options of a web tool that are set to wire, as Anthropic and OpenRouter name
// them, with the blocked domains under blockedName.
func setToolOptions(wire map[string]any, tool ProviderTool, blockedName string) {
	var maxUses *uint32
	var allowed, blocked []string
	switch t := tool.(type) {
	case WebSearchTool:
		maxUses, allowed, blocked = t.MaxUses, t.AllowedDomains, t.BlockedDomains
		setWireLocation(wire, t.UserLocation)
	case WebFetchTool:
		maxUses, allowed, blocked = t.MaxUses, t.AllowedDomains, t.BlockedDomains
		if t.MaxContentTokens != nil {
			wire["max_content_tokens"] = *t.MaxContentTokens
		}
	case CodeExecutionTool, FileSearchTool, MCPTool, ToolSearchTool:
	}
	if maxUses != nil {
		wire["max_uses"] = *maxUses
	}
	if allowed != nil {
		wire["allowed_domains"] = allowed
	}
	if blocked != nil {
		wire[blockedName] = blocked
	}
}

// setWireLocation adds a location as Anthropic, OpenAI and OpenRouter take it.
func setWireLocation(wire map[string]any, location *UserLocation) {
	if location != nil {
		wire["user_location"] = struct {
			Type string `json:"type"`
			UserLocation
		}{"approximate", *location}
	}
}

// textBlockKey is what a vendor names a text block by: one index, or two.
type textBlockKey [2]uint64

// streamBlocks keeps apart the text blocks of a stream that follow each other directly, and its thinking
// blocks: it knows which block the last text or thinking came from, until another kind ends it (spec §7).
type streamBlocks struct {
	text     *textBlockKey
	thinking *uint64
}

// push appends text of the block key, after a text_stop when another one is open.
func (b *streamBlocks) push(chunks []StreamingChunk, key textBlockKey, text string) []StreamingChunk {
	return b.pushInPhase(chunks, key, text, nil)
}

// pushInPhase appends text as push does, with the phase of its block.
func (b *streamBlocks) pushInPhase(chunks []StreamingChunk, key textBlockKey, text string, phase *string) []StreamingChunk {
	b.closeText(chunks)
	if b.text != nil && *b.text != key {
		chunks = append(chunks, TextStopChunk{})
	}
	b.text = &key
	return append(chunks, TextDeltaChunk{Text: text, Phase: phase})
}

func (b *streamBlocks) isOpen(key textBlockKey) bool {
	return b.text != nil && *b.text == key
}

// closeText leaves no text open when a chunk of another kind follows the last text among the event's chunks.
func (b *streamBlocks) closeText(chunks []StreamingChunk) {
	for _, chunk := range slices.Backward(chunks) {
		switch chunk.(type) {
		case TextDeltaChunk:
			return
		case ThinkingDeltaChunk, ThinkingSignatureChunk, ThinkingEncryptedChunk, RedactedThinkingChunk,
			ProviderToolChunk, ToolUseStartChunk:
			b.text = nil
			return
		case TextSignatureChunk, TextStopChunk, ThinkingStopChunk, CitationChunk, ToolUseDeltaChunk, ToolUseSignatureChunk,
			ToolUseStopChunk, MessageDeltaChunk, ModelIDChunk, UpstreamRouteChunk:
		}
	}
}

// after looks at the chunks of one event, whose thinking is of the block thinking: a thinking_stop goes
// before it when another thinking block is still open, and a chunk of another kind leaves no block open.
func (b *streamBlocks) after(chunks []StreamingChunk, thinking uint64) []StreamingChunk {
	b.closeText(chunks)
	stopAt := -1
	for at, chunk := range chunks {
		switch chunk.(type) {
		case ThinkingDeltaChunk, ThinkingSignatureChunk, ThinkingEncryptedChunk:
			if b.thinking != nil && *b.thinking != thinking {
				stopAt = at
			}
			b.thinking = &thinking
		case RedactedThinkingChunk, ProviderToolChunk, ToolUseStartChunk, TextDeltaChunk:
			b.thinking = nil
		case TextSignatureChunk, TextStopChunk, ThinkingStopChunk, CitationChunk, ToolUseDeltaChunk, ToolUseSignatureChunk,
			ToolUseStopChunk, MessageDeltaChunk, ModelIDChunk, UpstreamRouteChunk:
		}
	}
	if stopAt >= 0 {
		chunks = slices.Insert(chunks, stopAt, StreamingChunk(ThinkingStopChunk{}))
	}
	return chunks
}

func formatProviderSummary(profile *ProviderProfile, kind ProviderKind, authMode ProviderAuthMode) string {
	id := "<nil>"
	if profile != nil {
		id = profile.ID()
	}
	return fmt.Sprintf("<provider id=%s kind=%s auth_mode=%s>", id, kind, authMode)
}

var errIllFormedJSON = errors.New("the text is not well-formed Unicode")

// rawJSONWellFormed reports whether JSON text holds only well-formed Unicode: valid UTF-8 and no
// \u escape of a lone surrogate. encoding/json decodes either into U+FFFD without a word.
func rawJSONWellFormed(b []byte) bool {
	if !utf8.Valid(b) {
		return false
	}
	// Almost no text holds an escape of a surrogate, and this test is much cheaper than the scan.
	if !bytes.Contains(b, []byte(`\ud`)) && !bytes.Contains(b, []byte(`\uD`)) {
		return true
	}
	for i := 0; i < len(b); {
		if b[i] != '\\' || i+1 >= len(b) {
			i++
			continue
		}
		size, ok := jsonEscapeSize(b[i:])
		if !ok {
			return false
		}
		i += size
	}
	return true
}

// jsonEscapeSize is the number of bytes of the escape that b, of two bytes or more, starts with: both halves for a
// surrogate pair, false for a lone surrogate.
func jsonEscapeSize(b []byte) (int, bool) {
	if b[1] != 'u' {
		return 2, true
	}
	r, ok := hex4(b, 2)
	switch {
	case !ok:
		return 2, true
	case r >= 0xD800 && r <= 0xDBFF:
		lo, ok := hex4(b, 8)
		return 12, ok && b[6] == '\\' && b[7] == 'u' && lo >= 0xDC00 && lo <= 0xDFFF
	case r >= 0xDC00 && r <= 0xDFFF:
		return 0, false
	}
	return 6, true
}

// hex4 reads the four hex digits at b[at:at+4].
func hex4(b []byte, at int) (rune, bool) {
	if at+4 > len(b) {
		return 0, false
	}
	n, err := strconv.ParseUint(string(b[at:at+4]), 16, 16)
	return rune(n), err == nil
}

// encodePathSegment percent-encodes a single URL path segment per RFC 3986 unreserved characters
// so caller-controlled model/deployment names cannot inject path traversal or query delimiters.
func encodePathSegment(segment string) string {
	if segment == "." {
		return "%2E"
	}
	if segment == ".." {
		return "%2E%2E"
	}
	var out strings.Builder
	out.Grow(len(segment))
	for i := 0; i < len(segment); i++ {
		b := segment[i]
		if (b >= 'a' && b <= 'z') ||
			(b >= 'A' && b <= 'Z') ||
			(b >= '0' && b <= '9') ||
			b == '-' || b == '.' || b == '_' || b == '~' {
			out.WriteByte(b)
		} else {
			fmt.Fprintf(&out, "%%%02X", b)
		}
	}
	return out.String()
}

// jsonInString writes JSON that goes into a string value of a vendor's wire (spec §7, "JSON
// inside a string"): no whitespace, keys sorted by code point (encoding/json sorts map keys by
// bytes, which for UTF-8 is code point order) and non-ASCII text as itself. encoding/json escapes
// U+2028 and U+2029 even without HTML escaping, so those two escapes are written back as the
// characters; the scan steps over whole escape sequences, so an escaped backslash followed by
// "u2028" stays as it is.
func jsonInString(v any) ([]byte, error) {
	b, err := marshalJSONNoEscape(v)
	if err != nil {
		return nil, err
	}
	if !bytes.Contains(b, []byte(`\u202`)) {
		return b, nil
	}
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); i++ {
		if b[i] != '\\' || i+1 >= len(b) {
			out = append(out, b[i])
			continue
		}
		if b[i+1] == 'u' && i+6 <= len(b) {
			switch string(b[i+2 : i+6]) {
			case "2028":
				out = append(out, "\u2028"...)
				i += 5
				continue
			case "2029":
				out = append(out, "\u2029"...)
				i += 5
				continue
			}
		}
		out = append(out, b[i], b[i+1])
		i++
	}
	return out, nil
}

func marshalJSONNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	b := buf.Bytes()
	if len(b) > 0 && b[len(b)-1] == '\n' {
		b = b[:len(b)-1]
	}
	return b, nil
}

// parseModelsPage decodes a list_models page of vendor: one JSON object.
func parseModelsPage(kind ProviderKind, vendor string, classify classifier) func([]byte) (map[string]any, error) {
	return func(raw []byte) (map[string]any, error) {
		val, err := decodeJSONMap(raw)
		if err != nil {
			return nil, NewParseError(fmt.Sprintf("invalid %s models JSON: %v", vendor, err))
		}
		if err := refuseUpstreamError(kind, val, classify); err != nil {
			return nil, err
		}
		return val, nil
	}
}

// responseUsage is the usage of a dispatch's response as an event and a limiter get it.
func responseUsage(resp *LlmResponse) *TokenUsage {
	return resp.Usage
}

// decodeJSONMap decodes a vendor's JSON object. The text must be well-formed Unicode, which encoding/json does not
// check: it would put U+FFFD in place of what is not (spec §7, "Encoding of vendor JSON", "Text in vendor JSON").
func decodeJSONMap(data []byte) (map[string]any, error) {
	if !rawJSONWellFormed(data) {
		return nil, errIllFormedJSON
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var m map[string]any
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	if m == nil {
		return nil, fmt.Errorf("expected JSON object")
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return nil, fmt.Errorf("unexpected trailing JSON content")
	}
	if err := checkFiniteNumbers(m); err != nil {
		return nil, err
	}
	return m, nil
}

// checkFiniteNumbers refuses a decoded JSON value holding a number no finite double can hold (1e400): UseNumber
// keeps such a number as text, so it would reach a tool input and be written back verbatim (spec §7, common
// response rules).
func checkFiniteNumbers(v any) error {
	switch val := v.(type) {
	case json.Number:
		f, err := strconv.ParseFloat(string(val), 64)
		if err != nil || math.IsInf(f, 0) {
			return fmt.Errorf("JSON number %s is out of range for a double", val)
		}
	case map[string]any:
		for _, item := range val {
			if err := checkFiniteNumbers(item); err != nil {
				return err
			}
		}
	case []any:
		for _, item := range val {
			if err := checkFiniteNumbers(item); err != nil {
				return err
			}
		}
	}
	return nil
}

// toolArguments is m[key], tool arguments as a vendor sends them, JSON inside a string: null or nothing is
// empty, and anything else is a parse error (spec §7).
func toolArguments(m map[string]any, key string) (string, error) {
	value := m[key]
	if value == nil {
		return "", nil
	}
	args, ok := value.(string)
	if !ok {
		return "", NewParseError("tool arguments must be a string")
	}
	return args, nil
}

// noOpenCall is the error of a piece of tool arguments for a call that has ended or never started (spec §7).
func noOpenCall() *LlmProviderError {
	return NewParseError("a piece of tool arguments for a call that is not open")
}

func jsonString(m map[string]any, key string) (string, bool) {
	if m == nil {
		return "", false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// nonEmptyString reads a string field, nil when it is missing, empty or no string.
func nonEmptyString(m map[string]any, key string) *string {
	if s, ok := jsonString(m, key); ok && s != "" {
		return &s
	}
	return nil
}

func jsonMap(m map[string]any, key string) (map[string]any, bool) {
	if m == nil {
		return nil, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return nil, false
	}
	sub, ok := v.(map[string]any)
	return sub, ok
}

func jsonSlice(m map[string]any, key string) ([]any, bool) {
	if m == nil {
		return nil, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return nil, false
	}
	s, ok := v.([]any)
	return s, ok
}

func jsonBool(m map[string]any, key string) (bool, bool) {
	if m == nil {
		return false, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return false, false
	}
	b, ok := v.(bool)
	return b, ok
}

func jsonUint64(m map[string]any, key string) (uint64, bool) {
	if m == nil {
		return 0, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return 0, false
	}
	return asNonNegInt(v)
}

// maxTokenCount is the largest token count a vendor body can carry exactly in every language:
// 2^53 - 1, the I-JSON interoperable range (RFC 7493 §2.2). A larger count is unreported (spec §7).
const maxTokenCount = 1<<53 - 1

// mergeCounts takes the token counts of next, the later of two usage objects of one stream, into counts and
// returns them: a count it leaves out, or that is no token count, keeps its earlier value (spec §7).
func mergeCounts(counts, next map[string]any) map[string]any {
	if counts == nil {
		counts = map[string]any{}
	}
	for name, value := range next {
		if nested, ok := value.(map[string]any); ok {
			held, _ := counts[name].(map[string]any)
			counts[name] = mergeCounts(held, nested)
		} else if _, ok := jsonTokenCount(next, name); ok {
			counts[name] = value
		}
	}
	return counts
}

// mergeFields takes the fields of next, the later of two usage objects of one stream, into fields and returns them: a
// value replaces the earlier one of its name, null replaces nothing, and an object is read together with the earlier
// one (spec §7).
func mergeFields(fields, next map[string]any) map[string]any {
	if fields == nil {
		fields = map[string]any{}
	}
	for name, value := range next {
		held, known := fields[name]
		if nested, ok := value.(map[string]any); ok {
			object, _ := held.(map[string]any)
			fields[name] = mergeFields(object, nested)
		} else if value != nil || !known {
			fields[name] = value
		}
	}
	return fields
}

// usageForm is how a provider's usage of a chat answer is read.
type usageForm struct {
	counts func(usage map[string]any) *TokenUsage
	// named is the fields that a count or the service tier is read from, which Vendor leaves out (spec §2.4): a whole
	// field, or with names the ones of an object.
	named map[string][]string
}

// read is the counts of a usage with its Vendor, nil when it has no count. On a stream, counts and fields are what
// the events have said so far.
func (f usageForm) read(counts, fields map[string]any) *TokenUsage {
	usage := f.counts(counts)
	if usage == nil {
		return nil
	}
	vendor := cloneJSONObject(fields)
	for name, inner := range f.named {
		object, ok := vendor[name].(map[string]any)
		for _, key := range inner {
			delete(object, key)
		}
		if !ok || len(inner) == 0 || len(object) == 0 {
			delete(vendor, name)
		}
	}
	if len(vendor) > 0 {
		usage.Vendor = vendor
	}
	return usage
}

// readUsage is the usage of a unary answer's usage object.
func (f usageForm) readUsage(usage map[string]any) *TokenUsage { return f.read(usage, usage) }

// streamUsage is what the events of one chat stream have said of its usage and its service tier so far.
type streamUsage struct {
	counts map[string]any
	fields map[string]any
	tier   *string
}

// add reads a later usage object together with the earlier ones.
func (s *streamUsage) add(usage map[string]any) {
	s.counts = mergeCounts(s.counts, usage)
	s.fields = mergeFields(s.fields, usage)
}

// nameTier notes the tier an event names; an event that names none leaves the earlier one.
func (s *streamUsage) nameTier(tier *string) {
	if tier != nil {
		s.tier = tier
	}
}

func (s *streamUsage) serviceTier() *string { return cloneString(s.tier) }

// stated is the counts so far, as an event and a limiter get them.
func (s *streamUsage) stated(form usageForm) *TokenUsage { return form.counts(s.counts) }

func (s *streamUsage) read(form usageForm) *TokenUsage { return form.read(s.counts, s.fields) }

// jsonTokenCount reads a vendor usage count: a non-negative integer up to maxTokenCount, else
// unreported.
func jsonTokenCount(m map[string]any, key string) (uint64, bool) {
	n, ok := jsonUint64(m, key)
	if !ok || n > maxTokenCount {
		return 0, false
	}
	return n, true
}

// mintUUIDv7 generates an RFC 9562 UUIDv7 string using stdlib crypto/rand.
func mintUUIDv7() string {
	var b [16]byte
	ms := uint64(time.Now().UnixMilli())
	b[0] = byte(ms >> 40)
	b[1] = byte(ms >> 32)
	b[2] = byte(ms >> 24)
	b[3] = byte(ms >> 16)
	b[4] = byte(ms >> 8)
	b[5] = byte(ms)
	_, _ = rand.Read(b[6:])
	b[6] = (b[6] & 0x0f) | 0x70 // version 7
	b[8] = (b[8] & 0x3f) | 0x80 // RFC 4122/9562 variant
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		binary.BigEndian.Uint32(b[0:4]),
		binary.BigEndian.Uint16(b[4:6]),
		binary.BigEndian.Uint16(b[6:8]),
		binary.BigEndian.Uint16(b[8:10]),
		b[10:16],
	)
}

func isValidUUID(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i := 0; i < 36; i++ {
		c := s[i]
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if c != '-' {
				return false
			}
			continue
		}
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

// strictTool is the caller's choice for an OpenAI-family tool, or what its schema allows (spec §5.3).
func strictTool(t ToolDefinition) bool {
	if t.Strict != nil {
		return *t.Strict
	}
	return IsStrictConformant(t.InputSchema)
}

// jsonObjects returns the objects of a list; another entry is a nil map, so what it lacks is refused.
func jsonObjects(m map[string]any, key string) []map[string]any {
	list, _ := jsonSlice(m, key)
	objects := make([]map[string]any, 0, len(list))
	for _, entry := range list {
		object, _ := entry.(map[string]any)
		objects = append(objects, object)
	}
	return objects
}

// tokenCountSum is the sum of the counts that are there, at most maxTokenCount; nil when none is (spec §2.4, §7).
func tokenCountSum(usage map[string]any, keys ...string) *uint64 {
	var sum *uint64
	for _, key := range keys {
		if n, ok := jsonTokenCount(usage, key); ok {
			if sum != nil {
				n = min(n+*sum, maxTokenCount)
			}
			sum = &n
		}
	}
	return sum
}

// reportedUsage is the usage, nil when it has no count (spec §7).
func reportedUsage(usage TokenUsage) *TokenUsage {
	if !usage.hasCount() {
		return nil
	}
	return &usage
}

// countedTokens is the tokens as an event and a limiter get them, nil when the provider reports none.
func countedTokens(inputTokens, outputTokens *uint64) *TokenUsage {
	return reportedUsage(TokenUsage{InputTokens: inputTokens, OutputTokens: outputTokens})
}

// readGeminiTokenCounts is the input and output tokens of a Gemini answer that is an image, speech or a transcript.
func readGeminiTokenCounts(answer map[string]any) *TokenUsage {
	return countedTokens(geminiTokenCounts(answer))
}

// decodeBase64 is the bytes, or false when there are none or the text is not base64.
func decodeBase64(text string) ([]byte, bool) {
	data, err := base64.StdEncoding.Strict().DecodeString(text)
	// The decoder skips line breaks, which a base64 string has none of.
	if err != nil || len(data) == 0 || strings.ContainsAny(text, "\r\n") {
		return nil, false
	}
	return data, true
}

// noAnswer is the error of a 2xx answer that lacks the field its content is in (spec §7).
func noAnswer(what, field string) error {
	return NewParseError(fmt.Sprintf("the %s answer has no %s", what, field))
}

// jsonEntry is one entry of an answer's content, as what calls it: the object it must be (spec §7).
func jsonEntry(entry any, what string) (map[string]any, error) {
	object, ok := entry.(map[string]any)
	if !ok {
		return nil, NewParseError(what + " is not a JSON object")
	}
	return object, nil
}

// typedEntry is an entry that must state its type, and that type.
func typedEntry(entry any, what string) (map[string]any, string, error) {
	object, err := jsonEntry(entry, what)
	if err != nil {
		return nil, "", err
	}
	kind := nonEmptyString(object, "type")
	if kind == nil {
		return nil, "", NewParseError(what + " has no type")
	}
	return object, *kind, nil
}

// readAnswer is the JSON object of an answer; what names the answer.
func readAnswer(raw []byte, what string) (map[string]any, error) {
	answer, err := decodeJSONMap(raw)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("decode the %s answer: %v", what, err))
	}
	return answer, nil
}

// geminiTokenCounts is the input and output tokens of a Gemini answer (spec §8), nil when it reports none.
func geminiTokenCounts(answer map[string]any) (inputTokens, outputTokens *uint64) {
	usage, _ := jsonMap(answer, "usageMetadata")
	return geminiMetadataCounts(usage)
}

func geminiMetadataCounts(usage map[string]any) (inputTokens, outputTokens *uint64) {
	return tokenCountSum(usage, "promptTokenCount", "toolUsePromptTokenCount"),
		tokenCountSum(usage, "candidatesTokenCount", "thoughtsTokenCount")
}

// finishedGeminiCandidate is the first candidate of a complete Gemini answer; one without a finishReason is not
// finished (spec §7).
func finishedGeminiCandidate(answer map[string]any, what string) (map[string]any, error) {
	candidate, finished, err := readGeminiCandidate(answer, what)
	if err == nil && !finished {
		err = noAnswer(what, "finishReason")
	}
	return candidate, err
}

// readGeminiCandidate is the first candidate of a Gemini answer or of a stream's event and whether it says that it
// is finished, or the error that says why there is none. what names the answer.
func readGeminiCandidate(answer map[string]any, what string) (candidate map[string]any, finished bool, err error) {
	candidates := jsonObjects(answer, "candidates")
	var reason *string
	if len(candidates) > 0 {
		reason = nonEmptyString(candidates[0], "finishReason")
	} else {
		feedback, _ := jsonMap(answer, "promptFeedback")
		reason = nonEmptyString(feedback, "blockReason")
	}
	if reason != nil {
		switch f := mapGeminiFinishReason(*reason).(type) {
		case FinishReasonFiltered:
			return nil, false, NewFilteredError(f.Reason)
		case FinishReasonMaxTokens:
			return nil, false, NewParseError("the " + what + " answer is cut off at the model's output limit")
		case FinishReasonMalformedOutput:
			return nil, false, NewParseError("Gemini says that the " + what + " answer is malformed")
		case FinishReasonEndTurn, FinishReasonStopSequence, FinishReasonToolUse, FinishReasonPaused:
		}
	}
	if len(candidates) == 0 {
		return nil, false, noAnswer(what, "candidate")
	}
	return candidates[0], reason != nil, nil
}

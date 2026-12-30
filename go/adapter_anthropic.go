package llmclient

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
)

const (
	anthropicDefaultBaseURL = "https://api.anthropic.com"
	AnthropicVersion        = "2026-10-21"
	AnthropicOAuthBeta      = "oauth-2025-04-20"
	// AnthropicMCPBeta is the beta of Anthropic's MCP connector, sent when a request has MCP servers
	// (spec §7).
	AnthropicMCPBeta = "mcp-client-2026-11-21"
)

// AnthropicProvider implements the Anthropic Messages API (/v1/messages).
type AnthropicProvider struct {
	NoCalls
	profile          *ProviderProfile
	authMode         ProviderAuthMode
	authHeaderName   string
	mu               sync.RWMutex
	authHeaderVal    *secretBytes
	closed           bool
	sendOAuthBeta    bool
	egress           *httpEgress
	chatCapabilities ChatCapabilitySet
}

func NewAnthropicProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (*AnthropicProvider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if profile == nil || profile.Kind() != ProviderKindAnthropic {
		return nil, NewConfigurationError("AnthropicProvider requires ProviderKindAnthropic")
	}
	transport, err := newTransport(options, profile)
	if err != nil {
		return nil, err
	}
	if cred == nil {
		return nil, NewConfigurationError("anthropic provider requires a credential")
	}

	authHeaderName, authHeaderVal, sendOAuthBeta, ok := vendorKeyOrBearer(cred, "x-api-key")
	if !ok {
		return nil, NewConfigurationError(fmt.Sprintf(
			"anthropic provider rejects credential auth mode %q",
			cred.AuthMode(),
		))
	}

	caps := advertisedCapabilities(options,
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityPromptCaching,
		CapabilityWebSearch,
		CapabilityWebFetch,
		CapabilityCodeExecution,
		CapabilityMCP,
		CapabilityToolSearch,
		CapabilityComputerUse,
		CapabilityMultipleOpeningSystemMessages,
		CapabilityLaterSystemMessage,
	)

	return &AnthropicProvider{
		profile:          profile,
		authMode:         cred.AuthMode(),
		authHeaderName:   authHeaderName,
		authHeaderVal:    newSecretBytes(authHeaderVal),
		sendOAuthBeta:    sendOAuthBeta,
		egress:           newHTTPEgress(options, profile, cred, transport),
		chatCapabilities: caps,
	}, nil
}

// Close zeroes secret header bytes held by this provider and closes idle connections.
func (p *AnthropicProvider) Close() error {
	p.mu.Lock()
	p.closed = true
	if p.authHeaderVal != nil {
		clear(p.authHeaderVal.b)
		p.authHeaderVal = nil
	}
	p.mu.Unlock()
	p.egress.Close()
	return nil
}

func (p *AnthropicProvider) Name() string               { return p.profile.ID() }
func (p *AnthropicProvider) Kind() ProviderKind         { return ProviderKindAnthropic }
func (p *AnthropicProvider) AuthMode() ProviderAuthMode { return p.authMode }

// Chat returns the provider's chat, over the Messages API; it always has one.
func (p *AnthropicProvider) Chat() (Chat, bool) { return anthropicChat{p}, true }

// anthropicChat is what AnthropicProvider.Chat gives out: its calls go through the provider's connection.
type anthropicChat struct{ p *AnthropicProvider }

func (c anthropicChat) Capabilities() ChatCapabilitySet { return c.p.chatCapabilities.Clone() }
func (c anthropicChat) MinOutputTokens() uint32         { return 1 }

func (p *AnthropicProvider) String() string {
	if p == nil {
		return "<provider nil>"
	}
	return formatProviderSummary(p.profile, ProviderKindAnthropic, p.authMode)
}

func (p *AnthropicProvider) GoString() string {
	return p.String()
}

func (p *AnthropicProvider) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(p.String()))
}

func (p *AnthropicProvider) LogValue() slog.Value {
	return slog.StringValue(p.String())
}

func (p *AnthropicProvider) MarshalJSON() ([]byte, error) {
	return nil, errors.New("AnthropicProvider cannot be serialized to JSON")
}

func (p *AnthropicProvider) MarshalText() ([]byte, error) {
	return nil, errors.New("AnthropicProvider cannot be serialized to text")
}

func (p *AnthropicProvider) endpointURL() string {
	base := anthropicDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/messages"
}

func (p *AnthropicProvider) modelsURL(afterID string) string {
	base := anthropicDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	if afterID == "" {
		return base + "/v1/models?limit=1000"
	}
	return fmt.Sprintf("%s/v1/models?limit=1000&after_id=%s", base, url.QueryEscape(afterID))
}

func (p *AnthropicProvider) checkOpen(ctx context.Context) error {
	if ctx != nil && ctx.Err() != nil {
		return NewCancelledError()
	}
	p.mu.RLock()
	closed := p.closed
	p.mu.RUnlock()
	if closed {
		return NewConfigurationError(errProviderClosed)
	}
	return nil
}

func (p *AnthropicProvider) applyAuthAndVersionHeaders(req *http.Request, mcp bool) error {
	p.mu.RLock()
	if p.closed || p.authHeaderVal == nil {
		p.mu.RUnlock()
		return NewConfigurationError(errProviderClosed)
	}
	val := string(p.authHeaderVal.b)
	p.mu.RUnlock()

	req.Header.Set("anthropic-version", AnthropicVersion)
	req.Header.Set(p.authHeaderName, val)
	var betas []string
	if p.sendOAuthBeta {
		betas = append(betas, AnthropicOAuthBeta)
	}
	if mcp {
		betas = append(betas, AnthropicMCPBeta)
	}
	if len(betas) > 0 {
		req.Header.Set("anthropic-beta", strings.Join(betas, ","))
	}
	return nil
}

func (p *AnthropicProvider) applyHeaders(req *http.Request, stream, mcp bool) error {
	if err := p.applyAuthAndVersionHeaders(req, mcp); err != nil {
		return err
	}
	req.Header.Set(headerContentType, "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return nil
}

func (c anthropicChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	p := c.p
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, c, p.Kind(), p.AuthMode(), req, false); err != nil {
		return nil, err
	}
	bodyMap, err := buildAnthropicBody(req, false)
	if err != nil {
		return nil, err
	}
	return unaryCall(p.egress, ctx, dispatchCall(req.Model, readAnthropicCounts).withMCPTokens(req),
		p.attemptRequest(req, bodyMap, false),
		func(r errorResponse) *LlmProviderError { return classifyAnthropicError(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := readAnswer(rawBody, "Anthropic")
			if err != nil {
				return nil, err
			}
			return parseAnthropicBody(val, req.Model)
		},
		responseUsage,
	)
}

// attemptRequest builds the request of a dispatch, streamed or not, at each attempt (spec §6.2.1).
func (p *AnthropicProvider) attemptRequest(req LlmRequest, body map[string]any, stream bool) func(context.Context) (*http.Request, error) {
	what := "Anthropic request"
	if stream {
		what = "Anthropic stream request"
	}
	mcp := hasMCP(req)
	return attemptPost{
		request: req,
		url:     func() (string, error) { return p.endpointURL(), nil },
		encode:  func() ([]byte, error) { return attemptBody(body, what) },
		headers: func(r *http.Request) error { return p.applyHeaders(r, stream, mcp) },
	}.build
}

func (c anthropicChat) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
	p := c.p
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, c, p.Kind(), p.AuthMode(), req, true); err != nil {
		return nil, err
	}
	bodyMap, err := buildAnthropicBody(req, true)
	if err != nil {
		return nil, err
	}
	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model).withMCPTokens(req),
		p.attemptRequest(req, bodyMap, true),
		func(r errorResponse) *LlmProviderError { return classifyAnthropicError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &anthropicStreamTranslator{
		model: req.Model,
		open:  make(map[uint64]*anthropicOpenBlock),
	}
	return p.egress.spawnSSEStream(ctx, head, initial, translator), nil
}

func (p *AnthropicProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}

	models := []ModelInfo{}
	seenCursors := make(map[string]struct{})
	afterID := ""
	call := listModelsCall()

	classify := func(r errorResponse) *LlmProviderError { return classifyAnthropicError(r, "") }
	for page := 1; page <= MaxModelListPages; page++ {
		val, err := unaryCall(p.egress, ctx, call,
			func(reqCtx context.Context) (*http.Request, error) {
				endpoint := p.modelsURL(afterID)
				httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodGet, endpoint, nil)
				if err != nil {
					return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
				}
				if err := p.applyAuthAndVersionHeaders(httpReq, false); err != nil {
					return nil, err
				}
				return httpReq, nil
			},
			classify,
			parseModelsPage(ProviderKindAnthropic, "Anthropic", classify),
			noUsage[map[string]any],
		)
		if err != nil {
			return nil, err
		}
		pageModels, err := anthropicPageModels(val)
		if err != nil {
			return nil, err
		}
		models = append(models, pageModels...)

		hasMore, _ := jsonBool(val, "has_more")
		if !hasMore {
			return models, nil
		}

		nextCursor, ok := jsonString(val, "last_id")
		if !ok || nextCursor == "" {
			return nil, NewParseError("Anthropic models response set has_more=true without non-empty last_id")
		}
		if _, dup := seenCursors[nextCursor]; dup {
			return nil, NewParseError("Anthropic models list repeated last_id cursor")
		}
		seenCursors[nextCursor] = struct{}{}
		if page >= MaxModelListPages {
			return nil, NewParseError(fmt.Sprintf("Anthropic models list exceeded maximum of %d pages", MaxModelListPages))
		}
		afterID = nextCursor
	}

	return nil, NewParseError(fmt.Sprintf("Anthropic models list exceeded maximum of %d pages", MaxModelListPages))
}

// anthropicPageModels reads the models of one page of the models list.
func anthropicPageModels(val map[string]any) ([]ModelInfo, error) {
	items, ok := jsonSlice(val, "data")
	if !ok {
		return nil, NewParseError("Anthropic models response missing 'data' array")
	}
	models := make([]ModelInfo, 0, len(items))
	for _, item := range items {
		model, err := anthropicModelInfo(item)
		if err != nil {
			return nil, err
		}
		models = append(models, model)
	}
	return models, nil
}

// anthropicModelInfo reads one entry of the models list, with only what Anthropic publishes.
func anthropicModelInfo(item any) (ModelInfo, error) {
	obj, ok := item.(map[string]any)
	if !ok {
		return ModelInfo{}, NewParseError("Anthropic models entry must be an object")
	}
	id, ok := jsonString(obj, "id")
	if !ok || id == "" {
		return ModelInfo{}, NewParseError("Anthropic models entry missing non-empty 'id'")
	}
	capabilities, _ := jsonMap(obj, "capabilities")
	serverTools, _ := jsonMap(capabilities, "server_tools")
	return ModelInfo{
		ID:                id,
		DisplayName:       nonEmptyString(obj, "display_name"),
		ContextWindow:     tokenCount(obj, "max_input_tokens"),
		MaxOutput:         tokenCount(obj, "max_tokens"),
		InputModalities:   publishedInput(capabilities),
		ReasoningEfforts:  publishedEfforts(capabilities),
		StructuredOutputs: capabilitySupported(capabilities, "structured_outputs"),
		WebSearch:         capabilitySupported(serverTools, "web_search"),
		CodeExecution:     capabilitySupported(serverTools, "code_execution"),
	}, nil
}

// anthropicMediaBlock is an image or a document as one block.
func anthropicMediaBlock(block ContentBlock) (map[string]any, error) {
	switch b := block.(type) {
	case ImageBlock:
		source, err := anthropicMediaSource(b.Source)
		if err != nil {
			return nil, err
		}
		return map[string]any{"type": "image", "source": source}, nil
	case DocumentBlock:
		source, err := anthropicMediaSource(b.Source)
		if err != nil {
			return nil, err
		}
		document := map[string]any{"type": "document", "source": source}
		if b.Filename != nil {
			document["title"] = *b.Filename
		}
		return document, nil
	case TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable media block %T", block))
}

func anthropicMediaSource(source MediaSource) (map[string]any, error) {
	switch s := source.(type) {
	case Base64Source:
		return map[string]any{"type": "base64", "media_type": s.MediaType, "data": s.Data}, nil
	case URLSource:
		return map[string]any{"type": "url", "url": s.URL}, nil
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable media source %T", source))
}

// continuesPausedAnswer reports whether an answer can be the last message: with a provider tool in
// it, Anthropic goes on with it (spec §7).
func continuesPausedAnswer(msg Message) bool {
	return msg.Role == RoleAssistant && slices.ContainsFunc(msg.Content, func(block ContentBlock) bool {
		tool, ok := block.(ProviderToolBlock)
		return ok && tool.Provider == ProviderKindAnthropic && isAnthropicMessageBlock(tool.Data)
	})
}

// isAnthropicMessageBlock tells a block of a message from the container of an answer, which is none
// and so is not sent back (spec §7): it has no type, which every block has.
func isAnthropicMessageBlock(data map[string]any) bool {
	_, isBlock := data["type"]
	return isBlock
}

// anthropicBlock names a block of an answer in an error.
const anthropicBlock = "an Anthropic block"

// anthropicCitations gives back the citations Anthropic gave, which it wants with their text.
func anthropicCitations(citations []Citation) []any {
	var wire []any
	for _, c := range citations {
		if c.Encrypted == nil {
			continue
		}
		citedText := ""
		if c.CitedText != nil {
			citedText = *c.CitedText
		}
		wire = append(wire, map[string]any{
			"type":            "web_search_result_location",
			"cited_text":      citedText,
			"url":             c.URL,
			"title":           c.Title,
			"encrypted_index": *c.Encrypted,
		})
	}
	return wire
}

// anthropicProviderTool is the entries of tools for one provider tool; a container and MCP servers go
// to the top of body.
func anthropicProviderTool(tool ProviderTool, body map[string]any) ([]any, error) {
	wire := map[string]any{}
	switch t := tool.(type) {
	case WebSearchTool:
		wire["type"], wire["name"] = "web_search_20250305", "web_search"
	case WebFetchTool:
		wire["type"], wire["name"] = "web_fetch_20250910", "web_fetch"
	case CodeExecutionTool:
		wire["type"], wire["name"] = "code_execution_20250825", "code_execution"
		if t.Container != nil {
			body["container"] = *t.Container
		}
	case FileSearchTool:
		// Refused pre-flight (spec §2.5 step 5): Anthropic has no such tool.
		return nil, NewCapabilityUnsupportedError(CapabilityFileSearch)
	case MCPTool:
		return anthropicMCPToolsets(t, body), nil
	case ToolSearchTool:
		// The BM25 variant takes a query in words, as OpenAI's search does (spec §7).
		wire["type"], wire["name"] = "tool_search_tool_bm25_20251119", "tool_search_tool_bm25"
	}
	setToolOptions(wire, tool, "blocked_domains")
	return []any{wire}, nil
}

// anthropicMCPToolsets is one mcp_toolset per server, with the servers in the top-level mcp_servers.
func anthropicMCPToolsets(tool MCPTool, body map[string]any) []any {
	servers := make([]any, 0, len(tool.Servers))
	toolsets := make([]any, 0, len(tool.Servers))
	for _, server := range tool.Servers {
		wire := map[string]any{"type": "url", "url": server.URL, "name": server.Name}
		if server.Authorization != nil {
			wire["authorization_token"] = mcpToken{credential: server.Authorization}
		}
		servers = append(servers, wire)
		toolset := map[string]any{"type": "mcp_toolset", "mcp_server_name": server.Name}
		defaultConfig := map[string]any{}
		if server.AllowedTools != nil {
			defaultConfig["enabled"] = false
		}
		// The tools of configs take the default's defer_loading (spec §7).
		if isTrue(server.DeferLoading) {
			defaultConfig["defer_loading"] = true
		}
		if len(defaultConfig) > 0 {
			toolset["default_config"] = defaultConfig
		}
		if server.AllowedTools != nil {
			configs := make(map[string]any, len(server.AllowedTools))
			for _, name := range server.AllowedTools {
				configs[name] = map[string]any{"enabled": true}
			}
			toolset["configs"] = configs
		}
		toolsets = append(toolsets, toolset)
	}
	body["mcp_servers"] = servers
	return toolsets
}

// hasMCP reports whether the request has MCP servers, which take a beta header on Anthropic and
// includeServerSideToolInvocations on Gemini.
func hasMCP(req LlmRequest) bool {
	for _, tool := range req.ProviderTools {
		if _, ok := tool.(MCPTool); ok {
			return true
		}
	}
	return false
}

// toolsetOf is the toolset a tool_use block belongs to, nil when Anthropic names none.
func toolsetOf(block map[string]any) *string {
	if name, ok := jsonString(block, "toolset_name"); ok && name != "" {
		return &name
	}
	return nil
}

// setToolset puts a call's toolset in Anthropic's field; another provider's mark is left out.
func setToolset(wire map[string]any, toolset string) {
	if toolset == "computer" || toolset == "browser" {
		wire["toolset_name"] = toolset
	}
}

// withData is the content of a result with the caller's own block after its text and media.
func withData(content any, result ToolResultBlock) []any {
	parts, isList := content.([]any)
	if !isList && result.Output != "" {
		parts = []any{map[string]any{"type": "text", "text": result.Output}}
	}
	return append(parts, result.Data)
}

func anthropicComputerUse(use ComputerUse) (map[string]any, error) {
	wire := map[string]any{}
	switch use.Environment {
	case ComputerEnvironmentBrowser:
		wire["type"] = "browser_toolset_20260801"
	case ComputerEnvironmentDesktop:
		wire["type"] = "computer_toolset_20260801"
	case ComputerEnvironmentMobile:
		// Refused pre-flight (spec §2.5 step 11).
		return nil, NewConfigurationError("Anthropic's computer use has a desktop and a browser, no mobile")
	}
	if len(use.ExcludedActions) > 0 {
		configs := make(map[string]any, len(use.ExcludedActions))
		for _, action := range use.ExcludedActions {
			configs[action] = map[string]any{"enabled": false}
		}
		wire["configs"] = configs
	}
	return wire, nil
}

func buildAnthropicBody(req LlmRequest, stream bool) (map[string]any, error) {
	opening, conversation, err := splitOpeningSystem(req.Messages)
	if err != nil {
		return nil, err
	}
	if err := checkAnthropicEnd(conversation); err != nil {
		return nil, err
	}
	messages, err := anthropicMessages(conversation, toolsetsByID(req.Messages))
	if err != nil {
		return nil, err
	}

	body := map[string]any{
		"model":      req.Model,
		"max_tokens": req.MaxTokens,
		"messages":   messages,
	}
	if len(opening) > 0 {
		body["system"] = anthropicSystem(opening)
	}
	if stream {
		body["stream"] = true
	}
	if req.PromptCaching {
		body["cache_control"] = map[string]any{"type": "ephemeral"}
	}
	if len(req.Tools) > 0 || len(req.ProviderTools) > 0 || req.ComputerUse != nil {
		tools, err := anthropicTools(req, body)
		if err != nil {
			return nil, err
		}
		body["tools"] = tools
	}
	if req.ToolChoice != nil {
		body["tool_choice"] = anthropicToolChoice(req.ToolChoice)
	}
	outputConfig := map[string]any{}
	switch rf := req.ResponseFormat.(type) {
	case nil, ResponseFormatAuto:
	case ResponseFormatJSONSchema:
		outputConfig["format"] = map[string]any{
			"type":   "json_schema",
			"schema": rf.Schema,
		}
	}
	if req.Reasoning != nil {
		thinking, effort := anthropicThinking(*req.Reasoning)
		if thinking != nil {
			body["thinking"] = thinking
		}
		if effort != "" {
			outputConfig["effort"] = effort
		}
	}
	if len(outputConfig) > 0 {
		body["output_config"] = outputConfig
	}
	return withProviderOptions(body, req.ProviderOptions)
}

// anthropicSystem is the opening system messages of a request: the text of a single one, a text block for each of
// several.
func anthropicSystem(opening []string) any {
	if len(opening) == 1 {
		return opening[0]
	}
	blocks := make([]any, len(opening))
	for i, text := range opening {
		blocks[i] = map[string]any{"type": "text", "text": text}
	}
	return blocks
}

// checkAnthropicEnd refuses a conversation that ends, but for its system messages, on neither a user turn nor an
// answer Anthropic paused.
func checkAnthropicEnd(conversation []Message) error {
	end := len(conversation) - 1
	for end >= 0 && conversation[end].Role == RoleSystem {
		end--
	}
	if end < 0 || (conversation[end].Role != RoleUser && !continuesPausedAnswer(conversation[end])) {
		return NewConfigurationError("Anthropic conversation must end on a user turn or a paused answer")
	}
	return nil
}

// anthropicMessages is the messages of a request; a tool result goes in the toolset of its call.
func anthropicMessages(conversation []Message, toolsets map[string]string) ([]any, error) {
	messages := make([]any, 0, len(conversation))
	for _, msg := range conversation {
		blocks, err := anthropicMessageContent(msg, toolsets)
		if err != nil {
			return nil, err
		}
		messages = append(messages, map[string]any{"role": string(msg.Role), "content": blocks})
	}
	return messages, nil
}

// anthropicMessageContent is the content of one message as Anthropic's blocks.
func anthropicMessageContent(msg Message, toolsets map[string]string) ([]any, error) {
	blocks := make([]any, 0, len(msg.Content))
	for _, block := range msg.Content {
		switch b := block.(type) {
		case TextBlock:
			if b.Text == "" && b.Signature != nil {
				continue
			}
			blocks = append(blocks, anthropicText(b, msg.Role))
		case ProviderToolBlock:
			if b.Provider == ProviderKindAnthropic && isAnthropicMessageBlock(b.Data) {
				blocks = append(blocks, b.Data)
			}
		case ImageBlock, DocumentBlock:
			wire, err := anthropicMediaBlock(block)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, wire)
		case ToolUseBlock:
			blocks = append(blocks, anthropicToolUse(b))
		case ToolResultBlock:
			wire, err := anthropicToolResult(b, toolsets[b.ToolUseID])
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, wire)
		case ThinkingBlock:
			// Anthropic signs all its thinking and refuses a block without a signature.
			if b.Provider != ProviderKindAnthropic || b.Signature == nil || *b.Signature == "" {
				continue
			}
			blocks = append(blocks, map[string]any{
				"type":      "thinking",
				"thinking":  b.Text,
				"signature": *b.Signature,
			})
		case RedactedThinkingBlock:
			blocks = append(blocks, map[string]any{
				"type": "redacted_thinking",
				"data": b.Data,
			})
		}
	}
	return blocks, nil
}

// anthropicText is a text of a message of role as a text block, with its citations in an answer.
func anthropicText(b TextBlock, role Role) map[string]any {
	wire := map[string]any{"type": "text", "text": b.Text}
	// Anthropic refuses citations in a user message (spec §7).
	if citations := anthropicCitations(b.Citations); role == RoleAssistant && len(citations) > 0 {
		wire["citations"] = citations
	}
	return wire
}

// anthropicID is the id of a call as Anthropic takes it: it refuses every other character (spec §7).
func anthropicID(id string) string {
	return strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			return r
		}
		return '_'
	}, id)
}

// anthropicToolUse is a call of a caller's tool as a tool_use block; a call without input has an empty one.
func anthropicToolUse(b ToolUseBlock) map[string]any {
	inp := b.Input
	if inp == nil {
		inp = map[string]any{}
	}
	wire := map[string]any{
		"type":  "tool_use",
		"id":    anthropicID(b.ID),
		"name":  b.Name,
		"input": inp,
	}
	if b.Toolset != nil {
		setToolset(wire, *b.Toolset)
	}
	return wire
}

// anthropicToolResult is the result of a call as a tool_result block, in the toolset of its call.
func anthropicToolResult(b ToolResultBlock, toolset string) (map[string]any, error) {
	content, err := textAndMedia(b.Output, "text", b.Media, anthropicMediaBlock)
	if err != nil {
		return nil, err
	}
	if b.Data != nil {
		content = withData(content, b)
	}
	wire := map[string]any{
		"type":        "tool_result",
		"tool_use_id": anthropicID(b.ToolUseID),
		"content":     content,
		"is_error":    b.IsError,
	}
	setToolset(wire, toolset)
	return wire, nil
}

// anthropicTools is the tools of a request: the caller's own, then the provider tools, then computer use.
func anthropicTools(req LlmRequest, body map[string]any) ([]any, error) {
	tools := make([]any, 0, len(req.Tools)+len(req.ProviderTools))
	for _, t := range req.Tools {
		tool := map[string]any{
			"name":         t.Name,
			"description":  t.Description,
			"input_schema": t.InputSchema,
		}
		if t.Strict != nil {
			tool["strict"] = *t.Strict
		}
		if isTrue(t.DeferLoading) {
			tool["defer_loading"] = true
		}
		tools = append(tools, tool)
	}
	for _, t := range req.ProviderTools {
		wire, err := anthropicProviderTool(t, body)
		if err != nil {
			return nil, err
		}
		tools = append(tools, wire...)
	}
	if req.ComputerUse != nil {
		wire, err := anthropicComputerUse(*req.ComputerUse)
		if err != nil {
			return nil, err
		}
		tools = append(tools, wire)
	}
	return tools, nil
}

// anthropicToolChoice is the tool_choice of a request.
func anthropicToolChoice(choice ToolChoice) map[string]any {
	switch tc := choice.(type) {
	case ToolChoiceAuto:
		return map[string]any{"type": "auto"}
	case ToolChoiceNone:
		return map[string]any{"type": "none"}
	case ToolChoiceRequired:
		return map[string]any{"type": "any"}
	case ToolChoiceTool:
		return map[string]any{"type": "tool", "name": tc.Name}
	}
	return nil
}

// anthropicThinking is the thinking of a request and the effort that goes with it in output_config, empty
// when there is none. Budget-free controls: budget_tokens is deprecated on Claude 4.6 and rejected from 4.7.
func anthropicThinking(level ReasoningEffort) (thinking map[string]any, effort string) {
	adaptive := map[string]any{"type": "adaptive"}
	switch level {
	case ReasoningNone:
		return map[string]any{"type": "disabled"}, ""
	case ReasoningMinimal, ReasoningLow:
		return adaptive, "low"
	case ReasoningMedium:
		return adaptive, "medium"
	case ReasoningHigh:
		return adaptive, "high"
	case ReasoningXhigh:
		return adaptive, "xhigh"
	case ReasoningMax:
		return adaptive, "max"
	}
	return nil, ""
}

var anthropicUsage = usageForm{counts: anthropicUsageCounts, named: map[string][]string{
	"input_tokens":                nil,
	"output_tokens":               nil,
	"cache_creation_input_tokens": nil,
	"cache_read_input_tokens":     nil,
	"service_tier":                nil,
	"server_tool_use":             {"web_search_requests"},
}}

// readAnthropicCounts is the counts of a unary answer.
func readAnthropicCounts(answer map[string]any) *TokenUsage {
	usage, _ := jsonMap(answer, "usage")
	return anthropicUsageCounts(usage)
}

func anthropicUsageCounts(usageVal map[string]any) *TokenUsage {
	searches, _ := jsonMap(usageVal, "server_tool_use")
	return reportedUsage(TokenUsage{
		InputTokens: tokenCountSum(
			usageVal, "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"),
		OutputTokens:      tokenCount(usageVal, "output_tokens"),
		CachedTokens:      tokenCount(usageVal, "cache_read_input_tokens"),
		CacheWriteTokens:  tokenCount(usageVal, "cache_creation_input_tokens"),
		WebSearchRequests: tokenCount(searches, "web_search_requests"),
	})
}

// parseAnthropicCitation reads a search result that backs a text; other kinds of location have no URL.
func parseAnthropicCitation(location map[string]any) (Citation, bool) {
	url := nonEmptyString(location, "url")
	if ty, _ := jsonString(location, "type"); ty != "web_search_result_location" || url == nil {
		return Citation{}, false
	}
	return Citation{
		URL:       url,
		Title:     nonEmptyString(location, "title"),
		CitedText: nonEmptyString(location, "cited_text"),
		Encrypted: nonEmptyString(location, "encrypted_index"),
	}, true
}

func mapAnthropicStopReason(stopReason string, stopDetails map[string]any) FinishReason {
	switch stopReason {
	case "end_turn":
		return FinishReasonEndTurn{}
	case "max_tokens", "model_context_window_exceeded":
		return FinishReasonMaxTokens{}
	case "stop_sequence":
		return FinishReasonStopSequence{}
	case "tool_use":
		return FinishReasonToolUse{}
	case "pause_turn":
		return FinishReasonPaused{}
	case "schema_enforcement_failed":
		return FinishReasonMalformedOutput{}
	case "refusal":
		cat, named := jsonString(stopDetails, "category")
		var reason SafetyCategory
		switch cat {
		case "cyber":
			reason = SafetyCategoryCyber{}
		case "bio":
			reason = SafetyCategoryBio{}
		case "frontier_llm":
			reason = SafetyCategoryFrontierLLM{}
		case "general_harms":
			reason = SafetyCategoryGeneralHarms{}
		default:
			reason = SafetyCategorySafety{}
			if named {
				reason = SafetyCategoryOther{Reason: cat}
			}
		}
		return FinishReasonFiltered{Reason: reason}
	default:
		return FinishReasonFiltered{Reason: SafetyCategoryOther{Reason: stopReason}}
	}
}

func parseAnthropicBody(val map[string]any, fallbackModel string) (*LlmResponse, error) {
	if err := refuseUpstreamError(ProviderKindAnthropic, val, func(r errorResponse) *LlmProviderError {
		return classifyAnthropicError(r, fallbackModel)
	}); err != nil {
		return nil, err
	}
	content := []ContentBlock{}
	blocks, ok := jsonSlice(val, "content")
	if !ok {
		return nil, noAnswer("Anthropic", "content")
	}
	for _, rawBlock := range blocks {
		block, err := parseAnthropicContentBlock(rawBlock)
		if err != nil {
			return nil, err
		}
		if block != nil {
			content = append(content, block)
		}
	}

	stopReason := nonEmptyString(val, "stop_reason")
	if stopReason == nil {
		return nil, noAnswer("Anthropic", "stop_reason")
	}
	stopDetails, _ := jsonMap(val, "stop_details")
	finishReason := mapAnthropicStopReason(*stopReason, stopDetails)
	// As the stream aggregator does (spec §4.2).
	called := slices.ContainsFunc(content, func(block ContentBlock) bool {
		_, ok := block.(ToolUseBlock)
		return ok
	})
	if _, ended := finishReason.(FinishReasonEndTurn); ended && called {
		finishReason = FinishReasonToolUse{}
	}

	// A call cut off by the token limit: a stream never closes its block (spec §7).
	if _, cut := finishReason.(FinishReasonMaxTokens); cut && endsInAnthropicCall(blocks) {
		content = content[:len(content)-1]
	}
	if container, ok := jsonMap(val, "container"); ok {
		content = append(content, ProviderToolBlock{
			Provider: ProviderKindAnthropic, Data: map[string]any{"container": container},
		})
	}

	modelID, ok := jsonString(val, "model")
	if !ok || modelID == "" {
		modelID = fallbackModel
	}
	usage, _ := jsonMap(val, "usage")
	return &LlmResponse{
		Content:      content,
		FinishReason: finishReason,
		Usage:        anthropicUsage.readUsage(usage),
		ModelID:      modelID,
		ServiceTier:  nonEmptyString(usage, "service_tier"),
	}, nil
}

// parseAnthropicContentBlock reads one block of an answer's content, nil for one that holds nothing.
func parseAnthropicContentBlock(raw any) (ContentBlock, error) {
	b, ty, err := typedEntry(raw, anthropicBlock)
	if err != nil {
		return nil, err
	}
	switch ty {
	case "text":
		t, ok := jsonString(b, "text")
		if !ok {
			return nil, NewParseError("an Anthropic text block has no string text")
		}
		if t != "" {
			return TextBlock{
				Text:      t,
				Citations: citationsIn(b, "citations", parseAnthropicCitation),
			}, nil
		}
	case "thinking":
		text, _ := jsonString(b, "thinking")
		signature := nonEmptyString(b, "signature")
		if text == "" && signature == nil {
			return nil, nil
		}
		if signature == nil {
			return ThinkingBlock{Text: text}, nil
		}
		return ThinkingBlock{Text: text, Signature: signature, Provider: ProviderKindAnthropic}, nil
	case "redacted_thinking":
		if data, ok := jsonString(b, "data"); ok {
			return RedactedThinkingBlock{Data: data}, nil
		}
	case "tool_use":
		return parseAnthropicToolUse(b)
	default:
		// Every other block is kept whole, whatever its type is (spec §7).
		return ProviderToolBlock{Provider: ProviderKindAnthropic, Data: b}, nil
	}
	return nil, nil
}

// anthropicToolInput is the input of a tool_use block: an object, or nothing for an empty one.
func anthropicToolInput(b map[string]any) (map[string]any, error) {
	value := b["input"]
	if value == nil {
		return map[string]any{}, nil
	}
	input, ok := value.(map[string]any)
	if !ok {
		return nil, NewParseError("Anthropic tool_use.input must be a JSON object")
	}
	return input, nil
}

// parseAnthropicToolUse reads a call of a caller's tool; a call without input has an empty one.
func parseAnthropicToolUse(b map[string]any) (ContentBlock, error) {
	id, _ := jsonString(b, "id")
	name, _ := jsonString(b, "name")
	input, err := anthropicToolInput(b)
	if err != nil {
		return nil, err
	}
	return ToolUseBlock{
		ID:      id,
		Name:    name,
		Input:   input,
		Toolset: toolsetOf(b),
	}, nil
}

// endsInAnthropicCall says whether the last block of an answer is a call: the caller's own, or one of a tool
// Anthropic runs, which has an input.
func endsInAnthropicCall(blocks []any) bool {
	if len(blocks) == 0 {
		return false
	}
	last, _ := blocks[len(blocks)-1].(map[string]any)
	switch last["type"] {
	case "text", "thinking", "redacted_thinking":
		return false
	case "tool_use":
		return true
	}
	_, hasInput := last["input"]
	return hasInput
}

// anthropicOpenBlock is an open tool_use block, or one that is kept whole: as it started, and the joined pieces of
// its input.
type anthropicOpenBlock struct {
	kind  string
	block map[string]any
	input strings.Builder
}

func (c *anthropicOpenBlock) isToolUse() bool { return c.kind == "tool_use" }

// add puts a delta into a block that is kept whole. One it has no place for fails the call: the block would not
// be what a unary answer gives (spec §7).
func (c *anthropicOpenBlock) add(delta map[string]any) error {
	kind, _ := jsonString(delta, "type")
	switch {
	case kind == "input_json_delta":
		partial, err := toolArguments(delta, "partial_json")
		c.input.WriteString(partial)
		return err
	case kind == "compaction_delta" && c.kind == "compaction":
		for _, name := range []string{"content", "encrypted_content"} {
			if value := delta[name]; value != nil {
				c.block[name] = value
			}
		}
		return nil
	case kind == "":
		kind = "(none)"
	}
	return NewParseError(fmt.Sprintf(
		"a delta of type %s for an Anthropic block of type %s, which has no place for it", kind, c.kind))
}

// end is the chunks that end the block: the stop of a call, or a block that is kept whole.
func (c *anthropicOpenBlock) end() ([]StreamingChunk, error) {
	if !c.isToolUse() {
		if c.input.Len() > 0 {
			input, err := decodeJSONMap([]byte(c.input.String()))
			if err != nil {
				return nil, NewParseError("the input of an Anthropic block must be a JSON object")
			}
			c.block["input"] = input
		}
		return []StreamingChunk{ProviderToolChunk{Provider: ProviderKindAnthropic, Data: c.block}}, nil
	}
	// Without a piece the input is the one the block started with.
	started, _ := jsonMap(c.block, "input")
	if c.input.Len() > 0 || len(started) == 0 {
		return []StreamingChunk{ToolUseStopChunk{}}, nil
	}
	args, err := jsonInString(started)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("serialize tool input: %v", err))
	}
	return []StreamingChunk{ToolUseDeltaChunk{PartialArgs: string(args)}, ToolUseStopChunk{}}, nil
}

// anthropicHeldCitation is a citation of the text block at idx.
type anthropicHeldCitation struct {
	idx      uint64
	citation Citation
}

type anthropicStreamTranslator struct {
	model string
	// usageSoFar holds what message_start and message_delta have said.
	usageSoFar streamUsage
	// open holds the open calls and the open blocks that are kept whole, by the index of their block.
	open   map[uint64]*anthropicOpenBlock
	blocks streamBlocks
	// citations are those not sent yet: they arrive before the text they follow.
	citations []anthropicHeldCitation
}

func (t *anthropicStreamTranslator) usage() *TokenUsage { return t.usageSoFar.stated(anthropicUsage) }

func (t *anthropicStreamTranslator) addUsage(usage map[string]any) {
	t.usageSoFar.add(usage)
	t.usageSoFar.nameTier(nonEmptyString(usage, "service_tier"))
}

func (t *anthropicStreamTranslator) translate(ev SSEEvent) ([]StreamingChunk, error) {
	data := strings.TrimSpace(ev.Data)
	if data == "" {
		return nil, nil
	}
	val, err := decodeJSONMap([]byte(data))
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Anthropic SSE JSON: %v", err))
	}
	if err := refuseUpstreamError(ProviderKindAnthropic, val, t.classify); err != nil {
		return nil, err
	}
	ty, ok := jsonString(val, "type")
	if !ok && ev.Event != nil {
		ty = *ev.Event
	}
	chunks, err := t.translateEvent(ty, val)
	block, _ := jsonUint64(val, "index")
	return t.blocks.after(chunks, block), err
}

func (t *anthropicStreamTranslator) classify(r errorResponse) *LlmProviderError {
	return classifyAnthropicError(r, t.model)
}

func (t *anthropicStreamTranslator) translateEvent(ty string, val map[string]any) ([]StreamingChunk, error) {
	switch ty {
	case "message_start":
		return t.messageStart(val), nil
	case "content_block_start":
		return t.contentBlockStart(val)
	case "content_block_delta":
		return t.contentBlockDelta(val)
	case "content_block_stop":
		return t.contentBlockStop(val)
	case "message_delta":
		return t.messageDelta(val), nil
	case "error":
		return nil, errorAfterHead(ProviderKindAnthropic, nil, t.classify)
	}
	return nil, nil
}

// messageStart tells the model and takes the first counts.
func (t *anthropicStreamTranslator) messageStart(val map[string]any) []StreamingChunk {
	msg, ok := jsonMap(val, "message")
	if !ok {
		return nil
	}
	var chunks []StreamingChunk
	if m, ok := jsonString(msg, "model"); ok && m != "" {
		chunks = append(chunks, ModelIDChunk{Model: m})
	}
	usageMap, _ := jsonMap(msg, "usage")
	t.addUsage(usageMap)
	return chunks
}

// contentBlockStart opens a block, with what it already has.
func (t *anthropicStreamTranslator) contentBlockStart(val map[string]any) ([]StreamingChunk, error) {
	idx, _ := jsonUint64(val, "index")
	cb, kind, err := typedEntry(val["content_block"], anthropicBlock)
	if err != nil {
		return nil, err
	}
	chunks := t.sendCitations(nil)
	switch kind {
	// What the start already has comes before the deltas (spec §7).
	case "text":
		for _, citation := range citationsIn(cb, "citations", parseAnthropicCitation) {
			t.citations = append(t.citations, anthropicHeldCitation{idx, citation})
		}
		if text := nonEmptyString(cb, "text"); text != nil {
			chunks = t.blocks.push(chunks, textBlockKey{idx}, *text)
		}
	case "thinking":
		if text := nonEmptyString(cb, "thinking"); text != nil {
			chunks = append(chunks, ThinkingDeltaChunk{Text: *text})
		}
		if signature := nonEmptyString(cb, "signature"); signature != nil {
			chunks = append(chunks, ThinkingSignatureChunk{Provider: ProviderKindAnthropic, Signature: *signature})
		}
	case "tool_use":
		if _, err := anthropicToolInput(cb); err != nil {
			return nil, err
		}
		t.open[idx] = &anthropicOpenBlock{kind: kind, block: cb}
		id, _ := jsonString(cb, "id")
		name, _ := jsonString(cb, "name")
		chunks = append(chunks, ToolUseStartChunk{ID: id, Name: name, Toolset: toolsetOf(cb)})
	case "redacted_thinking":
		if d, ok := jsonString(cb, "data"); ok {
			chunks = append(chunks, RedactedThinkingChunk{Data: d})
		}
	default:
		// Every other block is kept whole, whatever its type is (spec §7).
		t.open[idx] = &anthropicOpenBlock{kind: kind, block: cb}
	}
	return chunks, nil
}

// contentBlockDelta adds to the open block: text, a citation of it, thinking, its signature, or a fragment
// of a call's input.
func (t *anthropicStreamTranslator) contentBlockDelta(val map[string]any) ([]StreamingChunk, error) {
	idx, _ := jsonUint64(val, "index")
	delta, _ := jsonMap(val, "delta")
	if block, open := t.open[idx]; open && !block.isToolUse() {
		return nil, block.add(delta)
	}
	dt, _ := jsonString(delta, "type")
	switch dt {
	case "text_delta":
		if text, ok := jsonString(delta, "text"); ok && text != "" {
			return t.blocks.push(nil, textBlockKey{idx}, text), nil
		}
	case "citations_delta":
		location, _ := jsonMap(delta, "citation")
		if citation, ok := parseAnthropicCitation(location); ok {
			t.citations = append(t.citations, anthropicHeldCitation{idx, citation})
		}
	case "thinking_delta":
		if text, ok := jsonString(delta, "thinking"); ok && text != "" {
			return []StreamingChunk{ThinkingDeltaChunk{Text: text}}, nil
		}
	case "signature_delta":
		if sig, ok := jsonString(delta, "signature"); ok && sig != "" {
			return []StreamingChunk{ThinkingSignatureChunk{Provider: ProviderKindAnthropic, Signature: sig}}, nil
		}
	case "input_json_delta":
		return t.inputJSONDelta(idx, delta)
	}
	return nil, nil
}

// inputJSONDelta is a piece of the input of the open call at idx.
func (t *anthropicStreamTranslator) inputJSONDelta(idx uint64, delta map[string]any) ([]StreamingChunk, error) {
	partial, err := toolArguments(delta, "partial_json")
	if err != nil || partial == "" {
		return nil, err
	}
	call, open := t.open[idx]
	if !open {
		return nil, noOpenCall()
	}
	call.input.WriteString(partial)
	return []StreamingChunk{ToolUseDeltaChunk{PartialArgs: partial}}, nil
}

// contentBlockStop closes a block: the one with its index ends, or a text block gives its citations.
func (t *anthropicStreamTranslator) contentBlockStop(val map[string]any) ([]StreamingChunk, error) {
	idx, _ := jsonUint64(val, "index")
	chunks := t.sendCitations(nil)
	t.citations = slices.DeleteFunc(t.citations, func(held anthropicHeldCitation) bool { return held.idx == idx })
	if block, open := t.open[idx]; open {
		delete(t.open, idx)
		ended, err := block.end()
		if err != nil {
			return nil, err
		}
		chunks = append(chunks, ended...)
	}
	return chunks, nil
}

// sendCitations adds the citations of the text that is still open, before a block that starts or ends closes it.
func (t *anthropicStreamTranslator) sendCitations(chunks []StreamingChunk) []StreamingChunk {
	t.citations = slices.DeleteFunc(t.citations, func(held anthropicHeldCitation) bool {
		open := t.blocks.isOpen(textBlockKey{held.idx})
		if open {
			chunks = append(chunks, CitationChunk{Citation: held.citation})
		}
		return open
	})
	return chunks
}

// messageDelta tells the container, why the answer ended, and the counts so far.
func (t *anthropicStreamTranslator) messageDelta(val map[string]any) []StreamingChunk {
	var chunks []StreamingChunk
	delta, _ := jsonMap(val, "delta")
	if container, ok := jsonMap(delta, "container"); ok {
		chunks = append(chunks, ProviderToolChunk{
			Provider: ProviderKindAnthropic, Data: map[string]any{"container": container},
		})
	}
	var finishReason FinishReason
	if sr, ok := jsonString(delta, "stop_reason"); ok && sr != "" {
		stopDetails, _ := jsonMap(delta, "stop_details")
		finishReason = mapAnthropicStopReason(sr, stopDetails)
	}
	uMap, _ := jsonMap(val, "usage")
	// Without a new count those of message_start stand (spec §7).
	t.addUsage(uMap)
	return append(chunks, MessageDeltaChunk{
		FinishReason: finishReason,
		Usage:        t.usageSoFar.read(anthropicUsage),
		ServiceTier:  t.usageSoFar.serviceTier(),
	})
}

func isAnthropicContextOverflow(msg string) bool {
	lower := strings.ToLower(msg)
	return strings.HasPrefix(lower, "prompt is too long") ||
		strings.HasPrefix(lower, "input is too long") ||
		strings.HasPrefix(lower, "input length and `max_tokens` exceed context limit")
}

func classifyAnthropicError(r errorResponse, model string) *LlmProviderError {
	status := r.status
	raw := string(r.body)
	if val, err := decodeJSONMap(r.body); err == nil {
		if errObj, ok := jsonMap(val, "error"); ok {
			ty, _ := jsonString(errObj, "type")
			msg, hasMsg := jsonString(errObj, "message")
			if !hasMsg {
				msg = raw
			}
			if status == 400 &&
				ty == "invalid_request_error" &&
				isAnthropicContextOverflow(msg) {
				return NewContextExceededError(model)
			}
			if ty != "" {
				return classifyGenericStatus(r, fmt.Sprintf("%s: %s", ty, msg))
			}
			return classifyGenericStatus(r, msg)
		}
	}
	return classifyGenericStatus(r, raw)
}

// capabilitySupported reads {name}.supported, nil when it is not a boolean.
func capabilitySupported(capabilities map[string]any, name string) *bool {
	capability, _ := jsonMap(capabilities, name)
	if supported, ok := jsonBool(capability, "supported"); ok {
		return &supported
	}
	return nil
}

// publishedInput lists the input kinds Anthropic publishes (spec §7.1): text, which every model
// takes, and two flags.
func publishedInput(capabilities map[string]any) []string {
	image := capabilitySupported(capabilities, "image_input")
	document := capabilitySupported(capabilities, "pdf_input")
	if image == nil || document == nil {
		return nil
	}
	kinds := []string{"text"}
	if *image {
		kinds = append(kinds, "image")
	}
	if *document {
		kinds = append(kinds, "document")
	}
	return kinds
}

// publishedEfforts lists the levels a request can set (spec §7.1). A level goes out together with
// adaptive thinking, so it needs both.
func publishedEfforts(capabilities map[string]any) []ReasoningEffort {
	effort, hasEffort := jsonMap(capabilities, "effort")
	thinking, _ := jsonMap(capabilities, "thinking")
	types, hasTypes := jsonMap(thinking, "types")
	if !hasEffort || !hasTypes {
		return nil
	}
	accepted := func(m map[string]any, name string) bool {
		supported := capabilitySupported(m, name)
		return supported != nil && *supported
	}
	efforts := []ReasoningEffort{}
	if accepted(types, "disabled") {
		efforts = append(efforts, ReasoningNone)
	}
	if accepted(types, "adaptive") {
		for _, level := range []ReasoningEffort{ReasoningLow, ReasoningMedium, ReasoningHigh, ReasoningXhigh, ReasoningMax} {
			if accepted(effort, string(level)) {
				efforts = append(efforts, level)
			}
		}
	}
	return efforts
}

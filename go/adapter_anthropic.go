package llmclient

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	AnthropicDefaultBaseURL = "https://api.anthropic.com"
	AnthropicVersion        = "2023-06-01"
	AnthropicOAuthBeta      = "oauth-2025-04-20"
	// AnthropicMCPBeta is the beta of Anthropic's MCP connector, sent when a request has MCP servers
	// (spec §7).
	AnthropicMCPBeta = "mcp-client-2026-11-21"
)

// AnthropicProvider implements the Anthropic Messages API (/v1/messages).
type AnthropicProvider struct {
	ChatOnly
	profile        *ProviderProfile
	authMode       ProviderAuthMode
	authHeaderName string
	mu             sync.RWMutex
	authHeaderVal  *secretBytes
	closed         bool
	sendOAuthBeta  bool
	egress         *httpEgress
	capabilities   CapabilitySet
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
	if cred == nil {
		return nil, NewConfigurationError("anthropic provider requires a credential")
	}

	var authHeaderName string
	var authHeaderVal []byte
	sendOAuthBeta := false

	if keyBytes, ok := cred.exposeAPIKey(); ok {
		defer clear(keyBytes)
		authHeaderName = "x-api-key"
		authHeaderVal = make([]byte, len(keyBytes))
		copy(authHeaderVal, keyBytes)
	} else if tokBytes, ok := cred.exposeOAuthBearer(); ok {
		defer clear(tokBytes)
		authHeaderName = "Authorization"
		authHeaderVal = make([]byte, 0, len("Bearer ")+len(tokBytes))
		authHeaderVal = append(authHeaderVal, "Bearer "...)
		authHeaderVal = append(authHeaderVal, tokBytes...)
		sendOAuthBeta = true
	} else {
		return nil, NewConfigurationError(fmt.Sprintf(
			"anthropic provider rejects credential auth mode %q",
			cred.AuthMode(),
		))
	}

	caps := options.CapabilitiesOverride.Clone()
	if caps == nil {
		caps = NewCapabilitySet(
			CapabilityBasicCompletion,
			CapabilityStreaming,
			CapabilityToolUse,
			CapabilityStructuredOutputs,
			CapabilityMultiTurnReasoning,
			CapabilityPromptCaching,
			CapabilityWebSearch,
			CapabilityWebFetch,
			CapabilityCodeExecution,
			CapabilityMCP,
			CapabilityToolSearch,
			CapabilityComputerUse,
		)
	}

	return &AnthropicProvider{
		profile:        profile,
		authMode:       cred.AuthMode(),
		authHeaderName: authHeaderName,
		authHeaderVal:  newSecretBytes(authHeaderVal),
		sendOAuthBeta:  sendOAuthBeta,
		egress:         newHTTPEgress(options, profile),
		capabilities:   caps,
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

func (p *AnthropicProvider) Name() string                { return p.profile.ID() }
func (p *AnthropicProvider) Kind() ProviderKind          { return ProviderKindAnthropic }
func (p *AnthropicProvider) AuthMode() ProviderAuthMode  { return p.authMode }
func (p *AnthropicProvider) Capabilities() CapabilitySet { return p.capabilities.Clone() }
func (p *AnthropicProvider) MinOutputTokens() uint32     { return 1 }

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
	base := AnthropicDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/messages"
}

func (p *AnthropicProvider) modelsURL(afterID string) string {
	base := AnthropicDefaultBaseURL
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
		return NewConfigurationError("provider has been closed")
	}
	return nil
}

func (p *AnthropicProvider) applyAuthAndVersionHeaders(req *http.Request, mcp bool) error {
	p.mu.RLock()
	if p.closed || p.authHeaderVal == nil {
		p.mu.RUnlock()
		return NewConfigurationError("provider has been closed")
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
	req.Header.Set("Content-Type", "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return nil
}

func (p *AnthropicProvider) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, p, req, false); err != nil {
		return nil, err
	}
	bodyMap, err := buildAnthropicBody(req, false)
	if err != nil {
		return nil, err
	}
	mcp := hasMCP(req)

	return unaryCall(p.egress, ctx, dispatchCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			// Built at each attempt, once admitted: the text checked, an MCP server's token read (spec §6.2.1).
			if err := requireWellFormed(req); err != nil {
				return nil, err
			}
			endpoint := p.endpointURL()
			bodyBytes, err := attemptBody(bodyMap, "Anthropic request")
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyHeaders(httpReq, false, mcp); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyAnthropicError(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := decodeJSONMap(rawBody)
			if err != nil {
				return nil, NewParseError(fmt.Sprintf("invalid Anthropic JSON: %v", err))
			}
			return parseAnthropicBody(val, req.Model)
		},
		responseUsage,
	)
}

func (p *AnthropicProvider) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, p, req, true); err != nil {
		return nil, err
	}
	bodyMap, err := buildAnthropicBody(req, true)
	if err != nil {
		return nil, err
	}
	mcp := hasMCP(req)

	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			// Built at each attempt, once admitted: the text checked, an MCP server's token read (spec §6.2.1).
			if err := requireWellFormed(req); err != nil {
				return nil, err
			}
			endpoint := p.endpointURL()
			bodyBytes, err := attemptBody(bodyMap, "Anthropic stream request")
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyHeaders(httpReq, true, mcp); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyAnthropicError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &anthropicStreamTranslator{
		model:      req.Model,
		usage:      make(map[string]any),
		blockKinds: make(map[uint64]string),
	}
	return p.egress.spawnSSEStream(ctx, head, initial, translator.translate), nil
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

	for page := 1; page <= MaxModelListPages; page++ {
		pageBody, err := unaryCall(p.egress, ctx, call,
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
			func(r errorResponse) *LlmProviderError { return classifyAnthropicError(r, "") },
			parseModelsPage("Anthropic"),
			noUsage[modelsPage],
		)
		if err != nil {
			return nil, err
		}
		val, rawBody := pageBody.val, pageBody.raw
		items, ok := jsonSlice(val, "data")
		if !ok {
			return nil, NewParseError("Anthropic models response missing 'data' array")
		}

		for _, item := range items {
			obj, ok := item.(map[string]any)
			if !ok {
				return nil, NewParseError("Anthropic models entry must be an object")
			}
			id, ok := jsonString(obj, "id")
			if !ok || id == "" {
				return nil, NewParseError("Anthropic models entry missing non-empty 'id'")
			}
			var displayName *string
			if dn, ok := jsonString(obj, "display_name"); ok && dn != "" {
				d := dn
				displayName = &d
			}
			capabilities, _ := jsonMap(obj, "capabilities")
			serverTools, _ := jsonMap(capabilities, "server_tools")
			models = append(models, ModelInfo{
				ID:                id,
				DisplayName:       displayName,
				ContextWindow:     publishedLimit(obj, "max_input_tokens"),
				MaxOutput:         publishedLimit(obj, "max_tokens"),
				InputModalities:   publishedInput(capabilities),
				ReasoningEfforts:  publishedEfforts(capabilities),
				StructuredOutputs: capabilitySupported(capabilities, "structured_outputs"),
				WebSearch:         capabilitySupported(serverTools, "web_search"),
				CodeExecution:     capabilitySupported(serverTools, "code_execution"),
			})
		}

		hasMore, _ := jsonBool(val, "has_more")
		if !hasMore {
			return models, nil
		}

		nextCursor, ok := jsonString(val, "last_id")
		if !ok || nextCursor == "" {
			return nil, NewParseError("Anthropic models response set has_more=true without non-empty last_id")
		}
		if !rawJSONWellFormed(rawBody) && strings.ContainsRune(nextCursor, utf8.RuneError) {
			return nil, NewParseError("Anthropic models list last_id cursor is not well-formed Unicode")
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
// and so is not sent back (spec §7).
func isAnthropicMessageBlock(data map[string]any) bool {
	_, isContainer := data["container"]
	return !isContainer
}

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
		// Refused pre-flight (spec §2.5 step 12).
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
	systemText, err := extractSingleSystemText(req.Messages)
	if err != nil {
		return nil, err
	}
	nonSystem := make([]Message, 0, len(req.Messages))
	for _, m := range req.Messages {
		if m.Role != RoleSystem {
			nonSystem = append(nonSystem, m)
		}
	}
	if len(nonSystem) == 0 ||
		(nonSystem[len(nonSystem)-1].Role != RoleUser && !continuesPausedAnswer(nonSystem[len(nonSystem)-1])) {
		return nil, NewInternalError("Anthropic conversation must end on a user turn or a paused answer")
	}

	toolsets := toolsetsByID(req.Messages)
	messages := make([]any, 0, len(nonSystem))
	for _, msg := range nonSystem {
		role := "user"
		if msg.Role == RoleAssistant {
			role = "assistant"
		}
		blocks := make([]any, 0, len(msg.Content))
		for _, block := range msg.Content {
			switch b := block.(type) {
			case TextBlock:
				wire := map[string]any{"type": "text", "text": b.Text}
				if citations := anthropicCitations(b.Citations); len(citations) > 0 {
					wire["citations"] = citations
				}
				blocks = append(blocks, wire)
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
				inp := b.Input
				if inp == nil {
					inp = map[string]any{}
				}
				wire := map[string]any{
					"type":  "tool_use",
					"id":    b.ID,
					"name":  b.Name,
					"input": inp,
				}
				if b.Toolset != nil {
					setToolset(wire, *b.Toolset)
				}
				blocks = append(blocks, wire)
			case ToolResultBlock:
				content, err := textAndMedia(b.Output, "text", b.Media, anthropicMediaBlock)
				if err != nil {
					return nil, err
				}
				if b.Data != nil {
					content = withData(content, b)
				}
				wire := map[string]any{
					"type":        "tool_result",
					"tool_use_id": b.ToolUseID,
					"content":     content,
					"is_error":    b.IsError,
				}
				setToolset(wire, toolsets[b.ToolUseID])
				blocks = append(blocks, wire)
			case ThinkingBlock:
				if b.Signature == nil || *b.Signature == "" {
					return nil, NewConfigurationError("replayed Anthropic thinking block requires a non-empty signature")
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
		messages = append(messages, map[string]any{"role": role, "content": blocks})
	}

	body := map[string]any{
		"model":      req.Model,
		"max_tokens": req.MaxTokens,
		"messages":   messages,
	}
	if systemText != nil {
		body["system"] = *systemText
	}
	if stream {
		body["stream"] = true
	}
	if req.PromptCaching {
		body["cache_control"] = map[string]any{"type": "ephemeral"}
	}
	if len(req.Tools) > 0 || len(req.ProviderTools) > 0 || req.ComputerUse != nil {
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
		body["tools"] = tools
	}
	if req.ToolChoice != nil {
		switch tc := req.ToolChoice.(type) {
		case ToolChoiceAuto:
			body["tool_choice"] = map[string]any{"type": "auto"}
		case ToolChoiceNone:
			body["tool_choice"] = map[string]any{"type": "none"}
		case ToolChoiceRequired:
			body["tool_choice"] = map[string]any{"type": "any"}
		case ToolChoiceTool:
			body["tool_choice"] = map[string]any{"type": "tool", "name": tc.Name}
		}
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
		// Budget-free controls: budget_tokens is deprecated on Claude 4.6 and rejected from 4.7.
		switch *req.Reasoning {
		case ReasoningNone:
			body["thinking"] = map[string]any{"type": "disabled"}
		case ReasoningMinimal, ReasoningLow:
			body["thinking"] = map[string]any{"type": "adaptive"}
			outputConfig["effort"] = "low"
		case ReasoningMedium:
			body["thinking"] = map[string]any{"type": "adaptive"}
			outputConfig["effort"] = "medium"
		case ReasoningHigh:
			body["thinking"] = map[string]any{"type": "adaptive"}
			outputConfig["effort"] = "high"
		case ReasoningXhigh:
			body["thinking"] = map[string]any{"type": "adaptive"}
			outputConfig["effort"] = "xhigh"
		case ReasoningMax:
			body["thinking"] = map[string]any{"type": "adaptive"}
			outputConfig["effort"] = "max"
		}
	}
	if len(outputConfig) > 0 {
		body["output_config"] = outputConfig
	}
	if req.Sampling.Temperature != nil {
		body["temperature"] = *req.Sampling.Temperature
	}
	if req.Sampling.TopP != nil {
		body["top_p"] = *req.Sampling.TopP
	}
	if req.Sampling.TopK != nil {
		body["top_k"] = *req.Sampling.TopK
	}
	return withProviderOptions(body, req.ProviderOptions)
}

func parseAnthropicUsage(usageVal map[string]any) TokenUsage {
	if usageVal == nil {
		return TokenUsage{}
	}
	baseIn, _ := jsonTokenCount(usageVal, "input_tokens")
	cacheCreate, _ := jsonTokenCount(usageVal, "cache_creation_input_tokens")
	cacheRead, _ := jsonTokenCount(usageVal, "cache_read_input_tokens")
	outputTokens, _ := jsonTokenCount(usageVal, "output_tokens")
	return TokenUsage{
		InputTokens:       sumTokenCounts(baseIn, cacheCreate, cacheRead),
		OutputTokens:      outputTokens,
		CachedTokens:      cacheRead,
		WebSearchRequests: anthropicWebSearches(usageVal),
	}
}

func anthropicWebSearches(usageVal map[string]any) *uint64 {
	calls, _ := jsonMap(usageVal, "server_tool_use")
	if n, ok := jsonTokenCount(calls, "web_search_requests"); ok {
		return &n
	}
	return nil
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

// isAnthropicProviderTool reports whether a block is of a tool Anthropic runs itself, which is kept
// whole.
func isAnthropicProviderTool(blockType string) bool {
	switch blockType {
	case "server_tool_use", "web_search_tool_result", "web_fetch_tool_result",
		"bash_code_execution_tool_result", "text_editor_code_execution_tool_result",
		"mcp_tool_listing", "mcp_tool_use", "mcp_tool_result", "tool_search_tool_result":
		return true
	}
	return false
}

func mapAnthropicStopReason(stopReason string, hasReason bool, stopDetails map[string]any) FinishReason {
	if !hasReason || stopReason == "end_turn" {
		return FinishReasonEndTurn{}
	}
	switch stopReason {
	case "max_tokens", "model_context_window_exceeded":
		return FinishReasonMaxTokens{}
	case "stop_sequence":
		return FinishReasonStopSequence{}
	case "tool_use":
		return FinishReasonToolUse{}
	case "pause_turn":
		return FinishReasonPaused{}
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
	content := []ContentBlock{}
	if blocks, ok := jsonSlice(val, "content"); ok {
		for _, rawBlock := range blocks {
			b, ok := rawBlock.(map[string]any)
			if !ok {
				continue
			}
			ty, _ := jsonString(b, "type")
			switch ty {
			case "text":
				if t, ok := jsonString(b, "text"); ok && t != "" {
					content = append(content, TextBlock{
						Text:      t,
						Citations: citationsIn(b, "citations", parseAnthropicCitation),
					})
				}
			case "thinking":
				text, _ := jsonString(b, "thinking")
				var sig *string
				if s, ok := jsonString(b, "signature"); ok && s != "" {
					cp := s
					sig = &cp
				}
				content = append(content, ThinkingBlock{
					Text:      text,
					Signature: sig,
				})
			case "redacted_thinking":
				if data, ok := jsonString(b, "data"); ok {
					content = append(content, RedactedThinkingBlock{Data: data})
				}
			case "tool_use":
				id, _ := jsonString(b, "id")
				name, _ := jsonString(b, "name")
				var input map[string]any
				if inpVal, exists := b["input"]; !exists || inpVal == nil {
					input = map[string]any{}
				} else if m, ok := inpVal.(map[string]any); ok {
					input = m
				} else {
					return nil, NewParseError("Anthropic tool_use.input must be a JSON object")
				}
				content = append(content, ToolUseBlock{
					ID:      id,
					Name:    name,
					Input:   input,
					Toolset: toolsetOf(b),
				})
			default:
				if isAnthropicProviderTool(ty) {
					content = append(content, ProviderToolBlock{Provider: ProviderKindAnthropic, Data: b})
				}
			}
		}
	}

	stopReason, hasSR := jsonString(val, "stop_reason")
	stopDetails, _ := jsonMap(val, "stop_details")
	finishReason := mapAnthropicStopReason(stopReason, hasSR, stopDetails)

	// A call cut off by the token limit: a stream never closes its block (spec §7).
	if _, cut := finishReason.(FinishReasonMaxTokens); cut && len(content) > 0 {
		last := content[len(content)-1]
		_, ownCall := last.(ToolUseBlock)
		if tool, ok := last.(ProviderToolBlock); ownCall || ok && (tool.Data["type"] == "server_tool_use" || tool.Data["type"] == "mcp_tool_use") {
			content = content[:len(content)-1]
		}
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
	usageMap, _ := jsonMap(val, "usage")

	return &LlmResponse{
		Content:      content,
		FinishReason: finishReason,
		Usage:        parseAnthropicUsage(usageMap),
		ModelID:      modelID,
	}, nil
}

type anthropicStreamTranslator struct {
	model string
	// usage holds the counts so far: those of message_delta replace those before them.
	usage      map[string]any
	blockKinds map[uint64]string
	text       textBlocks
	// citations are those of the open text block, which arrive before its text.
	citations []Citation
	// providerTool is the open provider tool block, and providerToolInput the fragments of its input.
	providerTool      map[string]any
	providerToolInput strings.Builder
}

// addUsage takes over the counts next reports; one that is no token count is unreported.
func (t *anthropicStreamTranslator) addUsage(next map[string]any) {
	for name, value := range next {
		_, reported := jsonTokenCount(next, name)
		if name == "server_tool_use" {
			reported = anthropicWebSearches(next) != nil
		}
		if reported {
			t.usage[name] = value
		}
	}
}

func (t *anthropicStreamTranslator) closeProviderTool(chunks []StreamingChunk) ([]StreamingChunk, error) {
	data := t.providerTool
	if data == nil {
		return chunks, nil
	}
	t.providerTool = nil
	if t.providerToolInput.Len() > 0 {
		input, err := decodeJSONMap([]byte(t.providerToolInput.String()))
		if err != nil {
			return nil, NewParseError("the input of an Anthropic server tool call must be a JSON object")
		}
		data["input"] = input
	}
	return append(chunks, ProviderToolChunk{Provider: ProviderKindAnthropic, Data: data}), nil
}

func (t *anthropicStreamTranslator) translate(ev SSEEvent) ([]StreamingChunk, error) {
	chunks, err := t.translateEvent(ev)
	t.text.after(chunks)
	return chunks, err
}

func (t *anthropicStreamTranslator) translateEvent(ev SSEEvent) ([]StreamingChunk, error) {
	data := strings.TrimSpace(ev.Data)
	if data == "" {
		return nil, nil
	}
	val, err := decodeJSONMap([]byte(data))
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Anthropic SSE JSON: %v", err))
	}
	ty, _ := jsonString(val, "type")
	if ty == "" && ev.Event != nil {
		ty = *ev.Event
	}

	var chunks []StreamingChunk
	switch ty {
	case "message_start":
		if msg, ok := jsonMap(val, "message"); ok {
			if m, ok := jsonString(msg, "model"); ok && m != "" {
				chunks = append(chunks, ModelIDChunk{Model: m})
			}
			usageMap, _ := jsonMap(msg, "usage")
			t.addUsage(usageMap)
		}
	case "content_block_start":
		idx, _ := jsonUint64(val, "index")
		if cb, ok := jsonMap(val, "content_block"); ok {
			kind, _ := jsonString(cb, "type")
			t.blockKinds[idx] = kind
			switch kind {
			case "tool_use":
				id, _ := jsonString(cb, "id")
				name, _ := jsonString(cb, "name")
				chunks = append(chunks, ToolUseStartChunk{ID: id, Name: name, Toolset: toolsetOf(cb)})
			case "redacted_thinking":
				if d, ok := jsonString(cb, "data"); ok {
					chunks = append(chunks, RedactedThinkingChunk{Data: d})
				}
			default:
				if isAnthropicProviderTool(kind) {
					t.providerTool = cb
					t.providerToolInput.Reset()
				}
			}
		}
	case "content_block_delta":
		if delta, ok := jsonMap(val, "delta"); ok {
			dt, _ := jsonString(delta, "type")
			switch dt {
			case "text_delta":
				if text, ok := jsonString(delta, "text"); ok && text != "" {
					idx, _ := jsonUint64(val, "index")
					chunks = t.text.push(chunks, textBlockKey{idx}, text)
				}
			case "citations_delta":
				location, _ := jsonMap(delta, "citation")
				if citation, ok := parseAnthropicCitation(location); ok {
					t.citations = append(t.citations, citation)
				}
			case "thinking_delta":
				if text, ok := jsonString(delta, "thinking"); ok && text != "" {
					chunks = append(chunks, ThinkingDeltaChunk{Text: text})
				}
			case "signature_delta":
				if sig, ok := jsonString(delta, "signature"); ok && sig != "" {
					chunks = append(chunks, ThinkingSignatureChunk{Signature: sig})
				}
			case "input_json_delta":
				if partial, ok := jsonString(delta, "partial_json"); ok && partial != "" {
					if t.providerTool != nil {
						t.providerToolInput.WriteString(partial)
					} else {
						chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: partial})
					}
				}
			}
		}
	case "content_block_stop":
		idx, _ := jsonUint64(val, "index")
		if kind, exists := t.blockKinds[idx]; exists {
			delete(t.blockKinds, idx)
			if kind == "tool_use" {
				chunks = append(chunks, ToolUseStopChunk{})
			}
		}
		if t.text.isOpen(textBlockKey{idx}) {
			for _, citation := range t.citations {
				chunks = append(chunks, CitationChunk{Citation: citation})
			}
		}
		t.citations = nil
		return t.closeProviderTool(chunks)
	case "message_delta":
		delta, _ := jsonMap(val, "delta")
		if container, ok := jsonMap(delta, "container"); ok {
			chunks = append(chunks, ProviderToolChunk{
				Provider: ProviderKindAnthropic, Data: map[string]any{"container": container},
			})
		}
		var finishReason FinishReason
		if sr, ok := jsonString(delta, "stop_reason"); ok && sr != "" {
			stopDetails, _ := jsonMap(delta, "stop_details")
			finishReason = mapAnthropicStopReason(sr, true, stopDetails)
		}
		var usage *TokenUsage
		if uMap, ok := jsonMap(val, "usage"); ok {
			t.addUsage(uMap)
			combined := parseAnthropicUsage(t.usage)
			usage = &combined
		}
		chunks = append(chunks, MessageDeltaChunk{
			FinishReason: finishReason,
			Usage:        usage,
		})
	case "error":
		errObj, _ := jsonMap(val, "error")
		errType, _ := jsonString(errObj, "type")
		msg, _ := jsonString(errObj, "message")
		if msg == "" {
			msg = data
		}
		switch errType {
		case "overloaded_error":
			return nil, NewTransientError(529, fmt.Sprintf("%s: %s", errType, msg))
		case "api_error":
			return nil, NewTransientError(500, fmt.Sprintf("%s: %s", errType, msg))
		case "rate_limit_error":
			return nil, NewRateLimitedErrorWithReason(RateLimitReasonFor(ProviderKindAnthropic, []byte(data)), nil)
		case "invalid_request_error":
			if isAnthropicContextOverflow(msg) {
				return nil, NewContextExceededError(t.model, nil, nil)
			}
			return nil, NewStatusError(400, fmt.Sprintf("%s: %s", errType, msg))
		default:
			if errType != "" {
				return nil, NewStatusError(400, fmt.Sprintf("%s: %s", errType, msg))
			}
			return nil, NewStatusError(400, msg)
		}
	}
	return chunks, nil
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
				return NewContextExceededError(model, nil, nil)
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

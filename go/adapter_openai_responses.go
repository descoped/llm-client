package llmclient

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"sync"
)

const OpenAIDefaultBaseURL = "https://api.openai.com"

// OpenAIResponsesProvider implements the vendor OpenAI Responses API (/v1/responses).
type OpenAIResponsesProvider struct {
	profile      *ProviderProfile
	authMode     ProviderAuthMode
	mu           sync.RWMutex
	authHeader   *secretBytes
	closed       bool
	egress       *httpEgress
	capabilities CapabilitySet
}

func NewOpenAIResponsesProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (*OpenAIResponsesProvider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if profile == nil || profile.Kind() != ProviderKindOpenAI {
		return nil, NewConfigurationError("OpenAIResponsesProvider requires ProviderKindOpenAI")
	}
	if cred == nil {
		return nil, NewConfigurationError("openai provider requires an api_key credential")
	}
	keyBytes, ok := cred.exposeAPIKey()
	if !ok {
		return nil, NewConfigurationError(fmt.Sprintf(
			"openai provider requires api_key credential, got %s",
			cred.AuthMode(),
		))
	}
	defer clear(keyBytes)

	authHeader := bearerAuthorization(keyBytes)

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
			CapabilityCodeExecution,
			CapabilityMCP,
			CapabilityToolSearch,
			CapabilityComputerUse,
			CapabilityFileSearch,
		)
	}

	return &OpenAIResponsesProvider{
		profile:      profile,
		authMode:     cred.AuthMode(),
		authHeader:   newSecretBytes(authHeader),
		egress:       newHTTPEgress(options, profile),
		capabilities: caps,
	}, nil
}

// Close zeroes secret header bytes held by this provider and closes idle connections.
func (p *OpenAIResponsesProvider) Close() error {
	p.mu.Lock()
	p.closed = true
	if p.authHeader != nil {
		clear(p.authHeader.b)
		p.authHeader = nil
	}
	p.mu.Unlock()
	p.egress.Close()
	return nil
}

func (p *OpenAIResponsesProvider) Name() string                { return p.profile.ID() }
func (p *OpenAIResponsesProvider) Kind() ProviderKind          { return ProviderKindOpenAI }
func (p *OpenAIResponsesProvider) AuthMode() ProviderAuthMode  { return p.authMode }
func (p *OpenAIResponsesProvider) Capabilities() CapabilitySet { return p.capabilities.Clone() }
func (p *OpenAIResponsesProvider) MinOutputTokens() uint32     { return 16 }

func (p *OpenAIResponsesProvider) String() string {
	if p == nil {
		return "<provider nil>"
	}
	return formatProviderSummary(p.profile, ProviderKindOpenAI, p.authMode)
}

func (p *OpenAIResponsesProvider) GoString() string {
	return p.String()
}

func (p *OpenAIResponsesProvider) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(p.String()))
}

func (p *OpenAIResponsesProvider) LogValue() slog.Value {
	return slog.StringValue(p.String())
}

func (p *OpenAIResponsesProvider) MarshalJSON() ([]byte, error) {
	return nil, errors.New("OpenAIResponsesProvider cannot be serialized to JSON")
}

func (p *OpenAIResponsesProvider) MarshalText() ([]byte, error) {
	return nil, errors.New("OpenAIResponsesProvider cannot be serialized to text")
}

func (p *OpenAIResponsesProvider) endpointURL() string {
	base := OpenAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/responses"
}

func (p *OpenAIResponsesProvider) modelsURL() string {
	base := OpenAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/models"
}

func (p *OpenAIResponsesProvider) transcriptionsURL(string) (string, error) {
	base := OpenAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/audio/transcriptions", nil
}

func (p *OpenAIResponsesProvider) imageURL(req ImageRequest) (string, error) {
	base := OpenAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	if len(req.Images) > 0 {
		return base + "/v1/images/edits", nil
	}
	return base + "/v1/images/generations", nil
}

func (p *OpenAIResponsesProvider) embeddingsURL(string) (string, error) {
	base := OpenAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/embeddings", nil
}

func (p *OpenAIResponsesProvider) checkOpen(ctx context.Context) error {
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

func (p *OpenAIResponsesProvider) authHeaderString() (string, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.closed || p.authHeader == nil {
		return "", NewConfigurationError(errProviderClosed)
	}
	return string(p.authHeader.b), nil
}

func (p *OpenAIResponsesProvider) applyHeaders(req *http.Request, stream bool) error {
	authVal, err := p.authHeaderString()
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", authVal)
	req.Header.Set(headerContentType, "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return nil
}

func (p *OpenAIResponsesProvider) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, p, req, false); err != nil {
		return nil, err
	}
	bodyMap, err := buildResponsesBody(req, false)
	if err != nil {
		return nil, err
	}

	return unaryCall(p.egress, ctx, dispatchCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			// Built at each attempt, once admitted: the text checked, an MCP server's token read (spec §6.2.1).
			if err := requireWellFormed(req); err != nil {
				return nil, err
			}
			url := p.endpointURL()
			bodyBytes, err := attemptBody(bodyMap, "Responses request")
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyHeaders(httpReq, false); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyOpenAIError(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := decodeJSONMap(rawBody)
			if err != nil {
				return nil, NewParseError(fmt.Sprintf("invalid Responses JSON: %v", err))
			}
			return parseResponsesBody(val, req.Model)
		},
		responseUsage,
	)
}

func (p *OpenAIResponsesProvider) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, p, req, true); err != nil {
		return nil, err
	}
	bodyMap, err := buildResponsesBody(req, true)
	if err != nil {
		return nil, err
	}

	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			// Built at each attempt, once admitted: the text checked, an MCP server's token read (spec §6.2.1).
			if err := requireWellFormed(req); err != nil {
				return nil, err
			}
			url := p.endpointURL()
			bodyBytes, err := attemptBody(bodyMap, "Responses stream request")
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyHeaders(httpReq, true); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyOpenAIError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &responsesStreamTranslator{
		model:     req.Model,
		openItems: make(map[uint64]string),
		callArgs:  make(map[uint64]*strings.Builder),
	}
	return p.egress.spawnSSEStream(ctx, head, initial, translator.translate), nil
}

func (p *OpenAIResponsesProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return unaryCall(p.egress, ctx, listModelsCall(),
		func(reqCtx context.Context) (*http.Request, error) {
			endpoint := p.modelsURL()
			authVal, err := p.authHeaderString()
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodGet, endpoint, nil)
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			httpReq.Header.Set("Authorization", authVal)
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyOpenAIError(r, "") },
		func(rawBody []byte) ([]ModelInfo, error) { return parseOpenAIModelsList(rawBody, false) },
		noUsage[[]ModelInfo],
	)
}

func (p *OpenAIResponsesProvider) Embedder() (Embedder, bool) {
	return &httpEmbedder{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           p.embeddingsURL,
		body:          func(req EmbeddingRequest) (map[string]any, error) { return openAIEmbeddingBody(req, "base64", nil) },
		applyHeaders:  p.applyHeaders,
		textTooLong:   openAITextTooLong,
		classifyError: classifyOpenAIError,
		read: func(raw []byte, req EmbeddingRequest) (*EmbeddingResponse, error) {
			return parseOpenAIEmbeddings(raw, req, false)
		},
	}, true
}

func (p *OpenAIResponsesProvider) Transcriber() (Transcriber, bool) {
	return &httpTranscriber{
		kind:      p.Kind(),
		egress:    p.egress,
		checkOpen: p.checkOpen,
		url:       p.transcriptionsURL,
		body: func(req TranscriptionRequest, audio recording) (callBody, error) {
			return openAITranscriptionBody(req, audio, "languages[]")
		},
		applyHeaders:  p.applyHeaders,
		classifyError: classifyOpenAIError,
		read: func(raw []byte, model string) (*TranscriptionResponse, error) {
			return parseOpenAITranscript(raw, model, false)
		},
	}, true
}

// SpeechGenerator reports none: OpenAI's own speech models are deprecated (spec §7.5).
func (p *OpenAIResponsesProvider) SpeechGenerator() (SpeechGenerator, bool) { return nil, false }

func (p *OpenAIResponsesProvider) ImageGenerator() (ImageGenerator, bool) {
	return &httpImageGenerator{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           p.imageURL,
		body:          openAIImageBody,
		applyHeaders:  p.applyHeaders,
		classifyError: classifyImageError(classifyOpenAIError),
		read: func(raw []byte, model string) (*ImageResponse, error) {
			return parseOpenAIImages(raw, model, false)
		},
	}, true
}

// classifyOpenAIError classifies a non-2xx OpenAI-family answer.
func classifyOpenAIError(r errorResponse, model string) *LlmProviderError {
	if classified, msg, ok := parseOpenAIError(r.status, r.body, model); ok {
		return classified
	} else {
		return classifyGenericStatus(r, msg)
	}
}

func responsesWebSearch(tool WebSearchTool) map[string]any {
	wire := map[string]any{"type": "web_search"}
	filters := map[string]any{}
	if tool.AllowedDomains != nil {
		filters["allowed_domains"] = tool.AllowedDomains
	}
	if tool.BlockedDomains != nil {
		filters["blocked_domains"] = tool.BlockedDomains
	}
	if len(filters) > 0 {
		wire["filters"] = filters
	}
	setWireLocation(wire, tool.UserLocation)
	return wire
}

func parseResponsesAnnotation(annotation map[string]any) (Citation, bool) {
	citation := Citation{FileID: nonEmptyString(annotation, "file_id"), Title: nonEmptyString(annotation, "filename")}
	switch ty, _ := jsonString(annotation, "type"); ty {
	case "url_citation":
		return urlCitation(annotation)
	case "file_citation":
		return citation, citation.FileID != nil
	case "container_file_citation":
		citation.ContainerID = nonEmptyString(annotation, "container_id")
		citation.Start, citation.End = citationSpan(annotation)
		return citation, citation.FileID != nil
	}
	return Citation{}, false
}

// isResponsesProviderTool reports whether an output item is a call of a tool OpenAI runs itself, which
// is kept whole.
func isResponsesProviderTool(itemType string) bool {
	switch itemType {
	case "web_search_call", "code_interpreter_call", "file_search_call", "mcp_list_tools", "mcp_call",
		"tool_search_call", "tool_search_output":
		return true
	}
	return false
}

// responsesMCPServers is one tools entry per MCP server. Naming the server is the caller's consent,
// so OpenAI asks no approval (spec §7).
func responsesMCPServers(tool MCPTool) []any {
	entries := make([]any, 0, len(tool.Servers))
	for _, server := range tool.Servers {
		wire := map[string]any{
			"type":             "mcp",
			"server_label":     server.Name,
			"server_url":       server.URL,
			"require_approval": "never",
		}
		if server.Authorization != nil {
			wire["authorization"] = mcpToken{credential: server.Authorization}
		}
		if server.AllowedTools != nil {
			wire["allowed_tools"] = server.AllowedTools
		}
		if isTrue(server.DeferLoading) {
			wire["defer_loading"] = true
		}
		entries = append(entries, wire)
	}
	return entries
}

func responsesFileSearch(tool FileSearchTool) map[string]any {
	wire := map[string]any{"type": "file_search", "vector_store_ids": tool.Stores}
	if tool.MaxResults != nil {
		wire["max_num_results"] = *tool.MaxResults
	}
	if tool.Filter != nil {
		wire["filters"] = tool.Filter
	}
	return wire
}

// responsesMediaPart is an image or a document as one content part.
func responsesMediaPart(block ContentBlock) (map[string]any, error) {
	switch b := block.(type) {
	case ImageBlock:
		url, err := mediaURL(b.Source)
		if err != nil {
			return nil, err
		}
		return map[string]any{"type": "input_image", "image_url": url}, nil
	case DocumentBlock:
		url, err := mediaURL(b.Source)
		if err != nil {
			return nil, err
		}
		// The API refuses a filename next to file_url, and file data without one.
		if _, byURL := b.Source.(URLSource); byURL {
			return map[string]any{"type": "input_file", "file_url": url}, nil
		}
		filename := defaultDocumentName
		if b.Filename != nil {
			filename = *b.Filename
		}
		return map[string]any{"type": "input_file", "filename": filename, "file_data": url}, nil
	case TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable media block %T", block))
}

// computerCallStart is the start of a computer call, which has no name on the wire.
func computerCallStart(item map[string]any) ToolUseStartChunk {
	id, _ := jsonString(item, "call_id")
	toolset := openAIComputerCall
	return ToolUseStartChunk{ID: id, Name: "computer", Toolset: &toolset}
}

// computerInput is what a computer_call item asks for; false when it was cut off.
func computerInput(item map[string]any) (map[string]any, bool) {
	if status, _ := jsonString(item, "status"); status == "incomplete" {
		return nil, false
	}
	// OpenAI sends a finished call without actions at times, and refuses it back without the list.
	input := map[string]any{"actions": []any{}}
	for _, key := range []string{"actions", "pending_safety_checks"} {
		if value := item[key]; value != nil {
			input[key] = value
		}
	}
	return input, true
}

// computerScreenshot is the answer to a computer call; pre-flight has checked that it is one image.
func computerScreenshot(media []MediaBlock) (map[string]any, error) {
	if len(media) == 1 {
		if image, ok := media[0].(ImageBlock); ok {
			url, err := mediaURL(image.Source)
			if err != nil {
				return nil, err
			}
			return map[string]any{"type": "computer_screenshot", "image_url": url}, nil
		}
	}
	return nil, NewInternalError("the result of a computer call is not one image")
}

func buildResponsesBody(req LlmRequest, stream bool) (map[string]any, error) {
	instructions, err := extractSingleSystemText(req.Messages)
	if err != nil {
		return nil, err
	}

	toolsets := toolsetsByID(req.Messages)
	inputItems := make([]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		if msg.Role == RoleSystem {
			continue
		}
		roleStr := "user"
		textPartType := "input_text"
		if msg.Role == RoleAssistant {
			roleStr = "assistant"
			textPartType = "output_text"
		}
		var pendingParts []any
		flushParts := func() {
			if len(pendingParts) > 0 {
				inputItems = append(inputItems, map[string]any{
					"type":    "message",
					"role":    roleStr,
					"content": pendingParts,
				})
				pendingParts = nil
			}
		}
		for _, block := range msg.Content {
			switch b := block.(type) {
			case TextBlock:
				pendingParts = append(pendingParts, map[string]any{
					"type": textPartType,
					"text": b.Text,
				})
			case ImageBlock, DocumentBlock:
				part, err := responsesMediaPart(block)
				if err != nil {
					return nil, err
				}
				pendingParts = append(pendingParts, part)
			case ToolUseBlock:
				flushParts()
				if b.Toolset != nil && *b.Toolset == openAIComputerCall {
					item := startingWith(b.Input)
					item["type"] = openAIComputerCall
					item["call_id"] = b.ID
					inputItems = append(inputItems, item)
					continue
				}
				inp := b.Input
				if inp == nil {
					inp = map[string]any{}
				}
				argsBytes, err := jsonInString(inp)
				if err != nil {
					return nil, NewInternalError(fmt.Sprintf("serialize tool args: %v", err))
				}
				call := map[string]any{
					"type":      "function_call",
					"call_id":   b.ID,
					"name":      b.Name,
					"arguments": string(argsBytes),
				}
				// OpenAI refuses a loaded tool's call without its namespace (spec §7).
				if b.Namespace != nil {
					call["namespace"] = *b.Namespace
				}
				inputItems = append(inputItems, call)
			case ToolResultBlock:
				flushParts()
				item := startingWith(b.Data)
				item["call_id"] = b.ToolUseID
				if toolsets[b.ToolUseID] == openAIComputerCall {
					item["type"] = "computer_call_output"
					item["output"], err = computerScreenshot(b.Media)
				} else {
					item["type"] = "function_call_output"
					item["output"], err = toolResultOutput(b, "input_text", responsesMediaPart)
				}
				if err != nil {
					return nil, err
				}
				inputItems = append(inputItems, item)
			case ThinkingBlock:
				flushParts()
				if b.Text == "" && b.Encrypted == nil {
					continue
				}
				summary := []any{}
				if b.Text != "" {
					summary = []any{map[string]any{"type": "summary_text", "text": b.Text}}
				}
				item := map[string]any{
					"type":    "reasoning",
					"summary": summary,
				}
				if b.Encrypted != nil {
					item["encrypted_content"] = *b.Encrypted
				}
				inputItems = append(inputItems, item)
			case ProviderToolBlock:
				if b.Provider == ProviderKindOpenAI {
					flushParts()
					inputItems = append(inputItems, b.Data)
				}
			case RedactedThinkingBlock:
			}
		}
		flushParts()
	}

	body := map[string]any{
		"model":             req.Model,
		"input":             inputItems,
		"max_output_tokens": req.MaxTokens,
		"store":             false,
		"stream":            stream,
	}
	if instructions != nil {
		body["instructions"] = *instructions
	}
	if len(req.Tools) > 0 || len(req.ProviderTools) > 0 || req.ComputerUse != nil {
		tools := make([]any, 0, len(req.Tools)+len(req.ProviderTools))
		for _, t := range req.Tools {
			function := map[string]any{
				"type":        "function",
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.InputSchema,
				"strict":      strictTool(t),
			}
			if isTrue(t.DeferLoading) {
				function["defer_loading"] = true
			}
			tools = append(tools, function)
		}
		var include []string // what OpenAI adds to its answer only when asked: what the tool found
		for _, t := range req.ProviderTools {
			switch tool := t.(type) {
			case WebSearchTool:
				tools = append(tools, responsesWebSearch(tool))
				// OpenAI limits the calls of all its tools together; pre-flight keeps search the only one.
				if tool.MaxUses != nil {
					body["max_tool_calls"] = *tool.MaxUses
				}
			case WebFetchTool:
				// Refused pre-flight (spec §2.5 step 5): OpenAI has no such tool.
				return nil, NewCapabilityUnsupportedError(CapabilityWebFetch)
			case CodeExecutionTool:
				var container any = map[string]any{"type": "auto"}
				if tool.Container != nil {
					container = *tool.Container
				}
				tools = append(tools, map[string]any{"type": "code_interpreter", "container": container})
				include = append(include, "code_interpreter_call.outputs")
			case FileSearchTool:
				tools = append(tools, responsesFileSearch(tool))
				include = append(include, "file_search_call.results")
			case MCPTool:
				tools = append(tools, responsesMCPServers(tool)...)
			case ToolSearchTool:
				tools = append(tools, map[string]any{"type": "tool_search"})
			}
		}
		if req.ComputerUse != nil {
			tools = append(tools, map[string]any{"type": "computer"})
		}
		body["tools"] = tools
		if len(include) > 0 {
			body["include"] = include
		}
	}
	if req.ToolChoice != nil {
		switch tc := req.ToolChoice.(type) {
		case ToolChoiceAuto:
			body["tool_choice"] = "auto"
		case ToolChoiceNone:
			body["tool_choice"] = "none"
		case ToolChoiceRequired:
			body["tool_choice"] = "required"
		case ToolChoiceTool:
			body["tool_choice"] = map[string]any{"type": "function", "name": tc.Name}
		}
	}
	switch rf := req.ResponseFormat.(type) {
	case nil, ResponseFormatAuto:
	case ResponseFormatJSONSchema:
		body["text"] = map[string]any{
			"format": map[string]any{
				"type":   "json_schema",
				"name":   rf.Name,
				"schema": rf.Schema,
				"strict": true,
			},
		}
	}
	if req.Sampling.Temperature != nil {
		body["temperature"] = *req.Sampling.Temperature
	}
	if req.Sampling.TopP != nil {
		body["top_p"] = *req.Sampling.TopP
	}
	if req.Reasoning != nil {
		body["reasoning"] = map[string]any{"effort": string(*req.Reasoning)}
	}
	return withProviderOptions(body, req.ProviderOptions)
}

func parseResponsesUsage(usageVal map[string]any) TokenUsage {
	if usageVal == nil {
		return TokenUsage{}
	}
	// OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
	inputTokens, _ := jsonTokenCount(usageVal, "input_tokens")
	outputTokens, _ := jsonTokenCount(usageVal, "output_tokens")
	var cachedTokens uint64
	if details, ok := jsonMap(usageVal, "input_tokens_details"); ok {
		cachedTokens, _ = jsonTokenCount(details, "cached_tokens")
	}
	return TokenUsage{
		InputTokens:  inputTokens,
		OutputTokens: outputTokens,
		CachedTokens: cachedTokens,
	}
}

func parseResponsesBody(val map[string]any, fallbackModel string) (*LlmResponse, error) {
	content := []ContentBlock{}
	sawRefusal := false
	sawToolCall := false
	// A function_call cut off (incomplete, or arguments not an object): the stream leaves it open.
	sawCutCall := false
	statusStr, _ := jsonString(val, "status")
	if statusStr == "failed" {
		return nil, failedResponseError(val, fallbackModel)
	}

	if outputs, ok := jsonSlice(val, "output"); ok {
		for _, rawItem := range outputs {
			item, ok := rawItem.(map[string]any)
			if !ok {
				continue
			}
			ty, _ := jsonString(item, "type")
			switch ty {
			case "message":
				if parts, ok := jsonSlice(item, "content"); ok {
					for _, rawPart := range parts {
						p, ok := rawPart.(map[string]any)
						if !ok {
							continue
						}
						pt, _ := jsonString(p, "type")
						switch pt {
						case "output_text":
							if t, ok := jsonString(p, "text"); ok && t != "" {
								content = append(content, TextBlock{
									Text:      t,
									Citations: citationsIn(p, "annotations", parseResponsesAnnotation),
								})
							}
						case "refusal":
							sawRefusal = true
							if t, ok := jsonString(p, "refusal"); ok && t != "" {
								content = append(content, TextBlock{Text: t})
							}
						}
					}
				}
			case "reasoning":
				var summaryParts []string
				if arr, ok := jsonSlice(item, "summary"); ok {
					for _, rawS := range arr {
						if sm, ok := rawS.(map[string]any); ok {
							if t, ok := jsonString(sm, "text"); ok {
								summaryParts = append(summaryParts, t)
							}
						}
					}
				}
				summaryText := strings.Join(summaryParts, "\n")
				var encrypted *string
				if enc, ok := jsonString(item, "encrypted_content"); ok && enc != "" {
					e := enc
					encrypted = &e
				}
				if summaryText != "" || encrypted != nil {
					content = append(content, ThinkingBlock{
						Text:      summaryText,
						Encrypted: encrypted,
					})
				}
			case "function_call":
				// A cut-off call can only be the last one: the stream fails a later start as
				// overlapping_tool_use_start (spec §7).
				if sawCutCall {
					return nil, NewParseError("OpenAI function_call item after a cut-off function_call")
				}
				id, ok := jsonString(item, "call_id")
				if !ok || id == "" {
					id, _ = jsonString(item, "id")
				}
				name, _ := jsonString(item, "name")
				argsStr, _ := jsonString(item, "arguments")
				input, complete := toolArgsObject(argsStr)
				if itemStatus, _ := jsonString(item, "status"); itemStatus == "incomplete" || !complete {
					sawCutCall = true
					continue
				}
				sawToolCall = true
				content = append(content, ToolUseBlock{
					ID:        id,
					Name:      name,
					Input:     input,
					Namespace: nonEmptyString(item, "namespace"),
				})
			case openAIComputerCall:
				if sawCutCall {
					return nil, NewParseError("OpenAI computer_call item after a cut-off call")
				}
				input, complete := computerInput(item)
				if !complete {
					sawCutCall = true
					continue
				}
				sawToolCall = true
				call := computerCallStart(item)
				content = append(content, ToolUseBlock{
					ID:      call.ID,
					Name:    call.Name,
					Input:   input,
					Toolset: call.Toolset,
				})
			case "refusal":
				sawRefusal = true
				if t, ok := jsonString(item, "refusal"); ok && t != "" {
					content = append(content, TextBlock{Text: t})
				}
			default:
				if isResponsesProviderTool(ty) {
					content = append(content, ProviderToolBlock{Provider: ProviderKindOpenAI, Data: item})
				}
			}
		}
	}

	var finishReason FinishReason
	switch {
	case sawRefusal:
		finishReason = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	case statusStr == "incomplete":
		var reason string
		if details, ok := jsonMap(val, "incomplete_details"); ok {
			reason, _ = jsonString(details, "reason")
		}
		finishReason = mapIncompleteReason(reason)
	case sawToolCall:
		finishReason = FinishReasonToolUse{}
	default:
		finishReason = FinishReasonEndTurn{}
	}
	// As the aggregator does with a call still open: dropped under max_tokens or filtered, refused
	// otherwise, since a completed response with a cut-off call contradicts itself (spec §7).
	if sawCutCall {
		switch finishReason.(type) {
		case FinishReasonMaxTokens, FinishReasonFiltered:
		case FinishReasonEndTurn, FinishReasonToolUse, FinishReasonStopSequence, FinishReasonPaused:
			return nil, NewParseError("OpenAI function_call cut off in a completed response")
		}
	}

	modelID, ok := jsonString(val, "model")
	if !ok || modelID == "" {
		modelID = fallbackModel
	}
	usageMap, _ := jsonMap(val, "usage")

	return &LlmResponse{
		Content:      content,
		FinishReason: finishReason,
		Usage:        parseResponsesUsage(usageMap),
		ModelID:      modelID,
	}, nil
}

func mapIncompleteReason(reason string) FinishReason {
	switch reason {
	case "max_output_tokens", "":
		return FinishReasonMaxTokens{}
	case "content_filter":
		return FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	default:
		return FinishReasonFiltered{Reason: SafetyCategoryOther{Reason: reason}}
	}
}

// eventResponseFailed is the stream event of a failed response, and the message of its error when the response
// names none.
const eventResponseFailed = "response.failed"

// failedResponseError is the error a failed response names: it is never an answer (spec §7).
func failedResponseError(response map[string]any, model string) *LlmProviderError {
	if errObj, ok := jsonMap(response, "error"); ok {
		return classifyErrorObject(errObj, model)
	}
	return NewTransientError(500, eventResponseFailed)
}

// classifyErrorObject is the error an OpenAI error object gives outside an error response: a
// stream's error event, or the error of a failed response (spec §7).
func classifyErrorObject(errObj map[string]any, model string) *LlmProviderError {
	code, _ := jsonString(errObj, "code")
	ty, _ := jsonString(errObj, "type")
	if ty == "error" {
		// The event's own type, not an error type.
		ty = ""
	}
	msg, ok := jsonString(errObj, "message")
	if !ok {
		msg = "upstream stream error"
	}
	if isOpenAIContextOverflow(code, ty, msg) {
		return NewContextExceededError(model, nil, nil)
	}
	if quota := isOpenAIQuotaCode(code); quota || code == "rate_limit_exceeded" || ty == "rate_limit_error" {
		return NewRateLimitedErrorWithReason(quotaOrRate(quota), nil)
	}
	if ty == "server_error" || ty == "api_error" || ty == "overloaded_error" || code == "server_error" || code == "overloaded" {
		status := uint16(500)
		if ty == "overloaded_error" || code == "overloaded" {
			status = 529
		}
		// The detail names the error's code (else its type), then its message; the status is a
		// field of its own.
		name := code
		if name == "" {
			name = ty
		}
		if name != "" {
			return NewTransientError(status, fmt.Sprintf("%s: %s", name, msg))
		}
		return NewTransientError(status, msg)
	}
	if code != "" {
		return NewStatusError(400, fmt.Sprintf("%s: %s", code, msg))
	}
	return NewStatusError(400, msg)
}

type responsesStreamTranslator struct {
	model     string
	openItems map[uint64]string
	// callArgs holds the joined argument deltas of each open function_call, by output index.
	callArgs    map[uint64]*strings.Builder
	sawRefusal  bool
	sawToolCall bool
	text        textBlocks
}

// responsesPart names the part an event is about.
func responsesPart(event map[string]any) textBlockKey {
	output, _ := jsonUint64(event, "output_index")
	content, _ := jsonUint64(event, "content_index")
	return textBlockKey{output, content}
}

// toolArgsObject parses tool arguments as the aggregator does: empty arguments and null are an
// empty object, and false means they are not a JSON object.
func toolArgsObject(args string) (map[string]any, bool) {
	if args == "" || strings.Trim(args, " \t\r\n") == "null" {
		return map[string]any{}, true
	}
	input, err := decodeJSONMap([]byte(args))
	return input, err == nil
}

func (t *responsesStreamTranslator) translate(ev SSEEvent) ([]StreamingChunk, error) {
	chunks, err := t.translateEvent(ev)
	t.text.after(chunks)
	return chunks, err
}

func (t *responsesStreamTranslator) translateEvent(ev SSEEvent) ([]StreamingChunk, error) {
	if strings.TrimSpace(ev.Data) == "" {
		return nil, nil
	}
	val, err := decodeJSONMap([]byte(ev.Data))
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Responses SSE JSON: %v", err))
	}
	var eventName string
	if ev.Event != nil && *ev.Event != "" {
		eventName = *ev.Event
	} else {
		eventName, _ = jsonString(val, "type")
	}
	if eventName == "" {
		return nil, nil
	}

	var chunks []StreamingChunk
	switch eventName {
	case "error":
		errObj, ok := jsonMap(val, "error")
		if !ok {
			errObj = val
		}
		return nil, classifyErrorObject(errObj, t.model)
	case "response.created":
		if resp, ok := jsonMap(val, "response"); ok {
			if m, ok := jsonString(resp, "model"); ok && m != "" {
				chunks = append(chunks, ModelIDChunk{Model: m})
			}
		}
	case "response.output_item.added":
		idx, _ := jsonUint64(val, "output_index")
		if item, ok := jsonMap(val, "item"); ok {
			ty, _ := jsonString(item, "type")
			t.openItems[idx] = ty
			if ty == "function_call" {
				id, ok := jsonString(item, "call_id")
				if !ok || id == "" {
					id, _ = jsonString(item, "id")
				}
				if id == "" {
					id = "openai-call:" + mintUUIDv7()
				}
				name, _ := jsonString(item, "name")
				t.callArgs[idx] = &strings.Builder{}
				chunks = append(chunks, ToolUseStartChunk{ID: id, Name: name, Namespace: nonEmptyString(item, "namespace")})
			}
		}
	case "response.output_item.done":
		idx, _ := jsonUint64(val, "output_index")
		if ty, exists := t.openItems[idx]; exists {
			delete(t.openItems, idx)
			if ty == "function_call" {
				itemStatus := ""
				if item, ok := jsonMap(val, "item"); ok {
					itemStatus, _ = jsonString(item, "status")
				}
				args := ""
				if b, open := t.callArgs[idx]; open {
					args = b.String()
				}
				delete(t.callArgs, idx)
				// An incomplete or cut-off call stays open: the aggregator discards it under
				// max_tokens or filtered and fails closed otherwise (spec §7).
				if _, complete := toolArgsObject(args); itemStatus != "incomplete" && complete {
					t.sawToolCall = true
					chunks = append(chunks, ToolUseStopChunk{})
				}
			} else if item, ok := jsonMap(val, "item"); ok && ty == openAIComputerCall {
				chunks = append(chunks, computerCallStart(item))
				if input, complete := computerInput(item); complete {
					args, err := jsonInString(input)
					if err != nil {
						return nil, NewInternalError(fmt.Sprintf("serialize computer call: %v", err))
					}
					t.sawToolCall = true
					chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: string(args)}, ToolUseStopChunk{})
				}
			} else if ty == "reasoning" {
				if item, ok := jsonMap(val, "item"); ok {
					if enc, ok := jsonString(item, "encrypted_content"); ok && enc != "" {
						chunks = append(chunks, ThinkingEncryptedChunk{Encrypted: enc})
					}
				}
			} else if item, ok := jsonMap(val, "item"); ok {
				if ty, _ := jsonString(item, "type"); isResponsesProviderTool(ty) {
					chunks = append(chunks, ProviderToolChunk{Provider: ProviderKindOpenAI, Data: item})
				}
			}
		}
	case "response.output_text.delta":
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			chunks = t.text.push(chunks, responsesPart(val), delta)
		}
	case "response.output_text.annotation.added":
		if annotation, ok := jsonMap(val, "annotation"); ok && t.text.isOpen(responsesPart(val)) {
			if citation, ok := parseResponsesAnnotation(annotation); ok {
				chunks = append(chunks, CitationChunk{Citation: citation})
			}
		}
	case "response.refusal.delta":
		t.sawRefusal = true
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			chunks = t.text.push(chunks, responsesPart(val), delta)
		}
	case "response.function_call_arguments.delta":
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			idx, _ := jsonUint64(val, "output_index")
			if b, open := t.callArgs[idx]; open {
				b.WriteString(delta)
			}
			chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: delta})
		}
	case "response.reasoning_summary_part.added":
		// Unary joins the parts of a summary with a line break; so does the stream (spec §7).
		if index, _ := jsonUint64(val, "summary_index"); index > 0 {
			chunks = append(chunks, ThinkingDeltaChunk{Text: "\n"})
		}
	case "response.reasoning_summary_text.delta":
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			chunks = append(chunks, ThinkingDeltaChunk{Text: delta})
		}
	case "response.completed", "response.incomplete", eventResponseFailed:
		resp, ok := jsonMap(val, "response")
		if !ok {
			resp = val
		}
		status, _ := jsonString(resp, "status")
		if status == "failed" || eventName == eventResponseFailed {
			return nil, failedResponseError(resp, t.model)
		}
		if m, ok := jsonString(resp, "model"); ok && m != "" {
			chunks = append(chunks, ModelIDChunk{Model: m})
		}
		incomplete := status == "incomplete" || eventName == "response.incomplete"
		var finishReason FinishReason
		switch {
		case t.sawRefusal:
			finishReason = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
		case incomplete:
			var reason string
			if details, ok := jsonMap(resp, "incomplete_details"); ok {
				reason, _ = jsonString(details, "reason")
			}
			finishReason = mapIncompleteReason(reason)
		case t.sawToolCall && status == "completed":
			finishReason = FinishReasonToolUse{}
		default:
			finishReason = FinishReasonEndTurn{}
		}
		var usage *TokenUsage
		if uMap, ok := jsonMap(resp, "usage"); ok {
			u := parseResponsesUsage(uMap)
			usage = &u
		}
		chunks = append(chunks, MessageDeltaChunk{
			FinishReason: finishReason,
			Usage:        usage,
		})
	}
	return chunks, nil
}

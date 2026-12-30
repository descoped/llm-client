package llmclient

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"strings"
	"sync"
)

const openAIDefaultBaseURL = "https://api.openai.com"

// OpenAIResponsesProvider implements the vendor OpenAI Responses API (/v1/responses).
type OpenAIResponsesProvider struct {
	profile          *ProviderProfile
	authMode         ProviderAuthMode
	mu               sync.RWMutex
	authHeader       *secretBytes
	closed           bool
	egress           *httpEgress
	chatCapabilities ChatCapabilitySet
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
	transport, err := newTransport(options, profile)
	if err != nil {
		return nil, err
	}
	authHeader, err := apiKeyBearer(cred, "openai provider")
	if err != nil {
		return nil, err
	}

	caps := advertisedCapabilities(options,
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityPromptCaching,
		CapabilityWebSearch,
		CapabilityCodeExecution,
		CapabilityMCP,
		CapabilityToolSearch,
		CapabilityComputerUse,
		CapabilityFileSearch,
		CapabilityMultipleOpeningSystemMessages,
		CapabilityLaterSystemMessage,
	)

	return &OpenAIResponsesProvider{
		profile:          profile,
		authMode:         cred.AuthMode(),
		authHeader:       newSecretBytes(authHeader),
		egress:           newHTTPEgress(options, profile, cred, transport),
		chatCapabilities: caps,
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

func (p *OpenAIResponsesProvider) Name() string               { return p.profile.ID() }
func (p *OpenAIResponsesProvider) Kind() ProviderKind         { return ProviderKindOpenAI }
func (p *OpenAIResponsesProvider) AuthMode() ProviderAuthMode { return p.authMode }

// Chat returns the provider's chat, over the Responses API; it always has one.
func (p *OpenAIResponsesProvider) Chat() (Chat, bool) { return responsesChat{p}, true }

// responsesChat is what OpenAIResponsesProvider.Chat gives out: its calls go through the provider's connection.
type responsesChat struct{ p *OpenAIResponsesProvider }

func (c responsesChat) Capabilities() ChatCapabilitySet { return c.p.chatCapabilities.Clone() }
func (c responsesChat) MinOutputTokens() uint32         { return 16 }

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
	base := openAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/responses"
}

func (p *OpenAIResponsesProvider) modelsURL() string {
	base := openAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/models"
}

func (p *OpenAIResponsesProvider) transcriptionsURL(string) (string, error) {
	base := openAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/audio/transcriptions", nil
}

func (p *OpenAIResponsesProvider) imageURL(req ImageRequest) (string, error) {
	base := openAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	if len(req.Images) > 0 {
		return base + "/v1/images/edits", nil
	}
	return base + "/v1/images/generations", nil
}

func (p *OpenAIResponsesProvider) embeddingsURL(string) (string, error) {
	base := openAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/embeddings", nil
}

func (p *OpenAIResponsesProvider) decisionsURL() (string, error) {
	base := openAIDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + "/v1/decisions", nil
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

func (c responsesChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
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
	bodyMap, err := buildResponsesBody(req, false)
	if err != nil {
		return nil, err
	}

	return unaryCall(p.egress, ctx, dispatchCall(req.Model, readResponsesCounts).withMCPTokens(req),
		p.attemptRequest(req, bodyMap, false),
		func(r errorResponse) *LlmProviderError { return classifyOpenAIDialect(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := readAnswer(rawBody, "Responses")
			if err != nil {
				return nil, err
			}
			return parseResponsesBody(val, req.Model)
		},
		responseUsage,
	)
}

// attemptRequest builds the request of a dispatch, streamed or not, at each attempt (spec §6.2.1).
func (p *OpenAIResponsesProvider) attemptRequest(req LlmRequest, body map[string]any, stream bool) func(context.Context) (*http.Request, error) {
	what := "Responses request"
	if stream {
		what = "Responses stream request"
	}
	return attemptPost{
		request: req,
		url:     func() (string, error) { return p.endpointURL(), nil },
		encode:  func() ([]byte, error) { return attemptBody(body, what) },
		headers: func(r *http.Request) error { return p.applyHeaders(r, stream) },
	}.build
}

func (c responsesChat) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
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
	bodyMap, err := buildResponsesBody(req, true)
	if err != nil {
		return nil, err
	}

	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model).withMCPTokens(req),
		p.attemptRequest(req, bodyMap, true),
		func(r errorResponse) *LlmProviderError { return classifyOpenAIDialect(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &responsesStreamTranslator{
		model:     req.Model,
		openItems: make(map[uint64]string),
		phases:    make(map[uint64]*string),
		callArgs:  make(map[uint64]*strings.Builder),
	}
	return p.egress.spawnSSEStream(ctx, head, initial, translator), nil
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
		func(r errorResponse) *LlmProviderError { return classifyOpenAIDialect(r, "") },
		func(rawBody []byte) ([]ModelInfo, error) { return parseOpenAIModelsList(ProviderKindOpenAI, rawBody) },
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
		classifyError: classifyOpenAIEmbeddingError,
		read: func(raw []byte, req EmbeddingRequest) (*EmbeddingResponse, error) {
			return parseOpenAIEmbeddings(ProviderKindOpenAI, raw, req)
		},
		readUsage: readOpenAIEmbeddingUsage,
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
		classifyError: classifyOpenAIDialect,
		read: func(raw []byte, model string) (*TranscriptionResponse, error) {
			return parseOpenAITranscript(ProviderKindOpenAI, raw, model)
		},
		readUsage: readOpenAITranscriptUsage,
	}, true
}

// SpeechGenerator reports none: OpenAI's own speech models are deprecated (spec §7.5).
func (p *OpenAIResponsesProvider) SpeechGenerator() (SpeechGenerator, bool) { return nil, false }

// Decider returns OpenAI's decision route (spec §7.6, OpenAI); the provider always has one.
func (p *OpenAIResponsesProvider) Decider() (Decider, bool) { return openAIDecider{p}, true }

func (p *OpenAIResponsesProvider) ImageGenerator() (ImageGenerator, bool) {
	return &httpImageGenerator{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           p.imageURL,
		body:          openAIImageBody,
		applyHeaders:  p.applyHeaders,
		classifyError: classifyOpenAIDialect,
		read: func(raw []byte, model string) (*ImageResponse, error) {
			return parseOpenAIImages(ProviderKindOpenAI, raw, model)
		},
		readUsage: readOpenAIImageUsage,
	}, true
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
	toolset := openAIComputerCall
	return ToolUseStartChunk{ID: responsesCallID(item), Name: "computer", Toolset: &toolset}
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
	opening, _, err := splitOpeningSystem(req.Messages)
	if err != nil {
		return nil, err
	}
	// instructions takes one text: every further opening message starts the input.
	inputItems, err := responsesInputItems(req.Messages[min(1, len(opening)):])
	if err != nil {
		return nil, err
	}

	body := map[string]any{
		"model":             req.Model,
		"input":             inputItems,
		"max_output_tokens": req.MaxTokens,
		"store":             false,
		"stream":            stream,
	}
	if len(opening) > 0 {
		body["instructions"] = opening[0]
	}
	if err := responsesTools(body, req); err != nil {
		return nil, err
	}
	switch tc := req.ToolChoice.(type) {
	case nil:
	case ToolChoiceAuto:
		body["tool_choice"] = "auto"
	case ToolChoiceNone:
		body["tool_choice"] = "none"
	case ToolChoiceRequired:
		body["tool_choice"] = "required"
	case ToolChoiceTool:
		body["tool_choice"] = map[string]any{"type": "function", "name": tc.Name}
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

// responsesInputItems is the input of a Responses request: the items of every message after the
// opening system message, which goes in instructions.
func responsesInputItems(messages []Message) ([]any, error) {
	toolsets := toolsetsByID(messages)
	inputItems := make([]any, 0, len(messages))
	for _, msg := range messages {
		items, err := responsesMessageItems(msg, toolsets)
		if err != nil {
			return nil, err
		}
		inputItems = append(inputItems, items...)
	}
	return inputItems, nil
}

// responsesMessageItems is the input items of one message, in order: its text and media in message
// items, broken by an item of its own for each tool call, tool result, reasoning and OpenAI tool
// block.
func responsesMessageItems(msg Message, toolsets map[string]string) ([]any, error) {
	input := responsesInput{role: msg.Role}
	for _, block := range msg.Content {
		switch b := block.(type) {
		case TextBlock:
			// Only Gemini reads a signature, and without a text nothing else is there.
			if b.Text == "" && b.Signature != nil {
				continue
			}
			input.addText(b)
		case ImageBlock, DocumentBlock:
			part, err := responsesMediaPart(block)
			if err != nil {
				return nil, err
			}
			input.parts = append(input.parts, part)
		case ToolUseBlock:
			call, err := responsesToolCallItem(b)
			if err != nil {
				return nil, err
			}
			input.addItem(call)
		case ToolResultBlock:
			result, err := responsesToolResultItem(b, toolsets)
			if err != nil {
				return nil, err
			}
			input.addItem(result)
		case ThinkingBlock:
			if reasoning, ok := responsesReasoningItem(b); ok {
				input.addItem(reasoning)
			}
		case ProviderToolBlock:
			if b.Provider == ProviderKindOpenAI {
				input.addItem(b.Data)
			}
		case RedactedThinkingBlock:
		}
	}
	input.endMessage()
	return input.items, nil
}

// responsesInput collects the input items of one message. parts is the content of the message item that is still
// open, and phase its phase.
type responsesInput struct {
	role  Role
	items []any
	parts []any
	phase *string
}

// endMessage adds the open message item, when it has any content.
func (in *responsesInput) endMessage() {
	if len(in.parts) == 0 {
		return
	}
	item := map[string]any{
		"type":    "message",
		"role":    string(in.role),
		"content": in.parts,
	}
	if in.phase != nil {
		item["phase"] = *in.phase
	}
	in.items = append(in.items, item)
	in.parts = nil
}

// addItem adds an item of its own after the open message item.
func (in *responsesInput) addItem(item any) {
	in.endMessage()
	in.items = append(in.items, item)
}

// addText adds a text to the open message item, or to a new one when the phase changes.
func (in *responsesInput) addText(b TextBlock) {
	partType := "input_text"
	if in.role == RoleAssistant {
		partType = "output_text"
		// OpenAI asks for the phase of every assistant message back (spec §7).
		if !equalStrings(b.Phase, in.phase) {
			in.endMessage()
			in.phase = b.Phase
		}
	}
	in.parts = append(in.parts, map[string]any{"type": partType, "text": b.Text})
}

// responsesToolCallItem is the input item of a tool call: a computer_call as it came, else a
// function_call.
func responsesToolCallItem(b ToolUseBlock) (map[string]any, error) {
	if b.Toolset != nil && *b.Toolset == openAIComputerCall {
		item := startingWith(b.Input)
		item["type"] = openAIComputerCall
		item["call_id"] = b.ID
		return item, nil
	}
	args, err := openAIToolCallArguments(b.Input)
	if err != nil {
		return nil, err
	}
	call := map[string]any{
		"type":      "function_call",
		"call_id":   b.ID,
		"name":      b.Name,
		"arguments": args,
	}
	// OpenAI refuses a loaded tool's call without its namespace (spec §7).
	if b.Namespace != nil {
		call["namespace"] = *b.Namespace
	}
	return call, nil
}

// responsesToolResultItem is the input item of a tool result: the screenshot of a computer call,
// else a function_call_output.
func responsesToolResultItem(b ToolResultBlock, toolsets map[string]string) (map[string]any, error) {
	item := startingWith(b.Data)
	item["call_id"] = b.ToolUseID
	var err error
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
	return item, nil
}

// responsesReasoningItem is the reasoning item of a thinking block: its summary and encrypted
// value; false for a block with neither or of another provider.
func responsesReasoningItem(b ThinkingBlock) (map[string]any, bool) {
	isForeign := b.Provider != "" && b.Provider != ProviderKindOpenAI
	if isForeign || (b.Text == "" && b.Encrypted == nil) {
		return nil, false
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
	return item, true
}

// responsesTools puts the tools of a request in body: the functions, OpenAI's tools and the
// computer, with include for what a tool found and max_tool_calls for a web search's limit.
func responsesTools(body map[string]any, req LlmRequest) error {
	if len(req.Tools) == 0 && len(req.ProviderTools) == 0 && req.ComputerUse == nil {
		return nil
	}
	tools := make([]any, 0, len(req.Tools)+len(req.ProviderTools))
	for _, t := range req.Tools {
		tools = append(tools, responsesFunctionTool(t))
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
			return NewCapabilityUnsupportedError(CapabilityWebFetch)
		case CodeExecutionTool:
			tools = append(tools, responsesCodeInterpreter(tool))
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
	return nil
}

// responsesFunctionTool is a function tool, deferred when it is loaded through tool search.
func responsesFunctionTool(t ToolDefinition) map[string]any {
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
	return function
}

// responsesCodeInterpreter is the code interpreter in the given container, else in a new one.
func responsesCodeInterpreter(tool CodeExecutionTool) map[string]any {
	var container any = map[string]any{"type": "auto"}
	if tool.Container != nil {
		container = *tool.Container
	}
	return map[string]any{"type": "code_interpreter", "container": container}
}

var responsesUsage = usageForm{counts: responsesUsageCounts, named: map[string][]string{
	"input_tokens":         nil,
	"output_tokens":        nil,
	"input_tokens_details": {"cached_tokens", "cache_write_tokens"},
}}

// readResponsesCounts is the counts of a response object.
func readResponsesCounts(response map[string]any) *TokenUsage {
	usage, _ := jsonMap(response, "usage")
	return responsesUsageCounts(usage)
}

func responsesUsageCounts(usageVal map[string]any) *TokenUsage {
	details, _ := jsonMap(usageVal, "input_tokens_details")
	return reportedUsage(TokenUsage{
		InputTokens: tokenCount(usageVal, "input_tokens"),
		// OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
		OutputTokens:     tokenCount(usageVal, "output_tokens"),
		CachedTokens:     tokenCount(details, "cached_tokens"),
		CacheWriteTokens: tokenCount(details, "cache_write_tokens"),
	})
}

// checkResponseEnded refuses a response that has not ended, such as a queued or a cancelled one; one without
// a status has (spec §7).
func checkResponseEnded(status string) error {
	switch status {
	case "", "completed", "incomplete":
		return nil
	}
	return NewParseError("the Responses answer is not final: its status is " + status)
}

func parseResponsesBody(val map[string]any, fallbackModel string) (*LlmResponse, error) {
	statusStr, _ := jsonString(val, "status")
	if statusStr == "failed" {
		return nil, failedResponseError(val, fallbackModel)
	}

	if errObj, ok := jsonMap(val, "error"); ok {
		return nil, openAIErrorObject(errObj, fallbackModel)
	}
	if err := checkResponseEnded(statusStr); err != nil {
		return nil, err
	}

	output := responsesOutput{content: []ContentBlock{}}
	items, ok := jsonSlice(val, "output")
	if !ok {
		return nil, noAnswer("Responses", "output")
	}
	for _, rawItem := range items {
		if err := output.addItem(rawItem); err != nil {
			return nil, err
		}
	}
	finishReason, err := output.finishReason(val, statusStr)
	if err != nil {
		return nil, err
	}

	modelID, ok := jsonString(val, "model")
	if !ok || modelID == "" {
		modelID = fallbackModel
	}

	usage, _ := jsonMap(val, "usage")
	return &LlmResponse{
		Content:      output.content,
		FinishReason: finishReason,
		Usage:        responsesUsage.readUsage(usage),
		ModelID:      modelID,
		ServiceTier:  nonEmptyString(val, "service_tier"),
	}, nil
}

// responsesOutput is the content of a Responses answer, read one output item at a time, with what
// decides its finish reason.
type responsesOutput struct {
	content []ContentBlock
	refused bool
	called  bool
	// cutCall is set by a call cut off (incomplete, or arguments not an object): the stream leaves it open.
	cutCall bool
}

// responsesItem names an output item in an error.
const responsesItem = "an OpenAI output item"

// addItem adds one output item by its type.
func (o *responsesOutput) addItem(rawItem any) error {
	item, ty, err := typedEntry(rawItem, responsesItem)
	if err != nil {
		return err
	}
	switch ty {
	case "message":
		return o.addMessage(item)
	case "reasoning":
		o.addReasoning(item)
	case "function_call":
		return o.addFunctionCall(item)
	case openAIComputerCall:
		return o.addComputerCall(item)
	case "refusal":
		o.addRefusal(item, nil)
	default:
		// Every other item is kept whole, whatever its type is (spec §7).
		o.content = append(o.content, ProviderToolBlock{Provider: ProviderKindOpenAI, Data: item})
	}
	return nil
}

// addMessage adds a message item's text and refusal parts. A part of another type cannot go back on its own, so
// it fails the call (spec §7).
func (o *responsesOutput) addMessage(item map[string]any) error {
	phase := nonEmptyString(item, "phase")
	parts, _ := jsonSlice(item, "content")
	for _, rawPart := range parts {
		p, pt, err := typedEntry(rawPart, "a part of an OpenAI message")
		if err != nil {
			return err
		}
		switch pt {
		case "output_text":
			t, ok := jsonString(p, "text")
			if !ok {
				return NewParseError("an OpenAI output_text part has no string text")
			}
			if t != "" {
				o.content = append(o.content, TextBlock{
					Text:      t,
					Citations: citationsIn(p, "annotations", parseResponsesAnnotation),
					Phase:     phase,
				})
			}
		case "refusal":
			o.addRefusal(p, phase)
		default:
			return NewParseError(fmt.Sprintf(
				"an OpenAI message has a part of type %s, which the client does not know", pt))
		}
	}
	return nil
}

// addRefusal adds a refusal, an item or a message part; it makes the answer filtered even when its
// text is empty.
func (o *responsesOutput) addRefusal(refusal map[string]any, phase *string) {
	o.refused = true
	if t, ok := jsonString(refusal, "refusal"); ok && t != "" {
		o.content = append(o.content, TextBlock{Text: t, Phase: phase})
	}
}

// joinedParts is the text of an item's parts in a field, joined by a line break.
func joinedParts(item map[string]any, field string) string {
	var texts []string
	parts, _ := jsonSlice(item, field)
	for _, raw := range parts {
		part, _ := raw.(map[string]any)
		if t, ok := jsonString(part, "text"); ok {
			texts = append(texts, t)
		}
	}
	return strings.Join(texts, "\n")
}

// addReasoning adds a reasoning item: its text, which is its content, or its summary when that has none
// (spec §7), with its encrypted value; nothing when it has neither.
func (o *responsesOutput) addReasoning(item map[string]any) {
	text := joinedParts(item, "content")
	if text == "" {
		text = joinedParts(item, "summary")
	}
	encrypted := nonEmptyString(item, "encrypted_content")
	if text != "" || encrypted != nil {
		block := ThinkingBlock{Text: text}
		if encrypted != nil {
			block.Encrypted, block.Provider = encrypted, ProviderKindOpenAI
		}
		o.content = append(o.content, block)
	}
}

// addFunctionCall adds a function_call item, unless it was cut off.
func (o *responsesOutput) addFunctionCall(item map[string]any) error {
	// A cut-off call can only be the last one: the stream fails a later start as
	// overlapping_tool_use_start (spec §7).
	if o.cutCall {
		return NewParseError("OpenAI function_call item after a cut-off function_call")
	}
	argsStr, err := toolArguments(item, "arguments")
	if err != nil {
		return err
	}
	input, complete := toolArgsObject(argsStr)
	if itemStatus, _ := jsonString(item, "status"); itemStatus == "incomplete" || !complete {
		o.cutCall = true
		return nil
	}
	name, _ := jsonString(item, "name")
	o.called = true
	o.content = append(o.content, ToolUseBlock{
		ID:        responsesCallID(item),
		Name:      name,
		Input:     input,
		Namespace: nonEmptyString(item, "namespace"),
	})
	return nil
}

// addComputerCall adds a computer_call item, unless it was cut off.
func (o *responsesOutput) addComputerCall(item map[string]any) error {
	if o.cutCall {
		return NewParseError("OpenAI computer_call item after a cut-off call")
	}
	input, complete := computerInput(item)
	if !complete {
		o.cutCall = true
		return nil
	}
	o.called = true
	call := computerCallStart(item)
	o.content = append(o.content, ToolUseBlock{
		ID:      call.ID,
		Name:    call.Name,
		Input:   input,
		Toolset: call.Toolset,
	})
	return nil
}

// finishReason is the answer's finish reason. As the aggregator does with a call still open, a
// cut-off call is dropped under max_tokens or filtered and refused otherwise, since a completed
// response with a cut-off call contradicts itself (spec §7).
func (o *responsesOutput) finishReason(val map[string]any, statusStr string) (FinishReason, error) {
	var finishReason FinishReason
	switch {
	case o.refused:
		finishReason = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	case statusStr == "incomplete":
		finishReason = responsesIncompleteReason(val)
	case o.called:
		finishReason = FinishReasonToolUse{}
	default:
		finishReason = FinishReasonEndTurn{}
	}
	if !o.cutCall {
		return finishReason, nil
	}
	switch finishReason.(type) {
	case FinishReasonMaxTokens, FinishReasonFiltered:
	case FinishReasonEndTurn, FinishReasonToolUse, FinishReasonStopSequence, FinishReasonPaused, FinishReasonMalformedOutput:
		return nil, NewParseError("OpenAI function_call cut off in a completed response")
	}
	return finishReason, nil
}

// responsesCallID is the id of a call's item: its call_id, else its id, else a minted one (spec §7).
func responsesCallID(item map[string]any) string {
	if id, ok := jsonString(item, "call_id"); ok && id != "" {
		return id
	}
	if id, ok := jsonString(item, "id"); ok && id != "" {
		return id
	}
	return "openai-call:" + mintUUIDv7()
}

// responsesIncompleteReason is the finish reason of an incomplete response, by its
// incomplete_details.reason.
func responsesIncompleteReason(response map[string]any) FinishReason {
	details, _ := jsonMap(response, "incomplete_details")
	reason, _ := jsonString(details, "reason")
	return mapIncompleteReason(reason)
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
		return openAIErrorObject(errObj, model)
	}
	return NewTransientError(0, eventResponseFailed)
}

// openAIErrorObject is the error of an OpenAI error object after a 2xx head: the error of an answer or of a
// failed response, or a stream's error event (spec §7).
func openAIErrorObject(errObj map[string]any, model string) *LlmProviderError {
	return errorAfterHead(ProviderKindOpenAI, errObj, func(r errorResponse) *LlmProviderError {
		return classifyOpenAIDialect(r, model)
	})
}

// thinkingForm is one of the two forms of a reasoning item's text, by the name of its field.
type thinkingForm string

const (
	// thinkingContent is the model's own text.
	thinkingContent thinkingForm = "content"
	// thinkingSummary is a summary of it.
	thinkingSummary thinkingForm = "summary"
)

type responsesStreamTranslator struct {
	model     string
	openItems map[uint64]string
	// phases holds the phase of each open message, by output index.
	phases map[uint64]*string
	// callArgs holds the joined argument deltas of each open function_call, by output index.
	callArgs map[uint64]*strings.Builder
	// streamed holds the output indexes of the open items whose text came in deltas.
	streamed map[uint64]bool
	// thinkingForms holds the form of each open reasoning item's first delta, by output index: the other is
	// not read.
	thinkingForms map[uint64]thinkingForm
	// heldBreaks holds back the line breaks between the parts of a reasoning text, by output index: they go
	// before the next delta of the item, and are dropped when no delta came (spec §7).
	heldBreaks  map[uint64][]StreamingChunk
	sawRefusal  bool
	sawToolCall bool
	blocks      streamBlocks
	// stated is the usage of the event that ended the answer.
	stated *TokenUsage
}

func (t *responsesStreamTranslator) usage() *TokenUsage { return t.stated }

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
	// OpenRouter ends a stream with [DONE], after the event that ends the answer (spec §7).
	if data := strings.TrimSpace(ev.Data); data == "" || data == "[DONE]" {
		return nil, nil
	}
	val, err := decodeJSONMap([]byte(ev.Data))
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Responses SSE JSON: %v", err))
	}
	if err := refuseOpenAIDialectError(ProviderKindOpenAI, val, t.model); err != nil {
		return nil, err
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
	chunks, err := t.translateEvent(eventName, val)
	block, _ := jsonUint64(val, "output_index")
	return t.blocks.after(chunks, block), err
}

func (t *responsesStreamTranslator) translateEvent(eventName string, val map[string]any) ([]StreamingChunk, error) {
	switch eventName {
	case "error":
		// The event is the error object; its own type is no error type.
		errObj := maps.Clone(val)
		delete(errObj, "type")
		return nil, openAIErrorObject(errObj, t.model)
	case "response.created":
		resp, _ := jsonMap(val, "response")
		return responsesModelChunks(resp), nil
	case "response.output_item.added":
		return t.outputItemAdded(val)
	case "response.output_item.done":
		return t.outputItemDone(val)
	case "response.output_text.delta":
		return t.textDelta(val), nil
	case "response.output_text.annotation.added":
		return t.annotationAdded(val), nil
	case "response.refusal.delta":
		t.sawRefusal = true
		return t.textDelta(val), nil
	case "response.function_call_arguments.delta":
		return t.functionCallArgumentsDelta(val)
	case "response.function_call_arguments.done":
		return t.functionCallArgumentsDone(val)
	case "response.content_part.added":
		part, _ := jsonMap(val, "part")
		if ty, _ := jsonString(part, "type"); ty == "reasoning_text" {
			t.thinkingPart(val, "content_index", thinkingContent)
		}
	case "response.reasoning_text.delta":
		return t.thinkingDelta(val, thinkingContent), nil
	case "response.reasoning_summary_part.added":
		t.thinkingPart(val, "summary_index", thinkingSummary)
	case "response.reasoning_summary_text.delta":
		return t.thinkingDelta(val, thinkingSummary), nil
	case "response.completed", "response.incomplete", eventResponseFailed:
		return t.responseFinished(eventName, val)
	}
	return nil, nil
}

// thinkingPart begins the next part of a reasoning text. Unary joins the parts with a line break; so does
// the stream (spec §7).
func (t *responsesStreamTranslator) thinkingPart(val map[string]any, indexKey string, form thinkingForm) {
	idx, _ := jsonUint64(val, "output_index")
	if known, ok := t.thinkingForms[idx]; ok && known != form {
		return
	}
	if index, _ := jsonUint64(val, indexKey); index > 0 {
		if t.heldBreaks == nil {
			t.heldBreaks = map[uint64][]StreamingChunk{}
		}
		t.heldBreaks[idx] = append(t.heldBreaks[idx], ThinkingDeltaChunk{Text: "\n"})
	}
}

// thinkingDelta is a piece of a reasoning text.
func (t *responsesStreamTranslator) thinkingDelta(val map[string]any, form thinkingForm) []StreamingChunk {
	idx, _ := jsonUint64(val, "output_index")
	delta, ok := responsesEventDelta(val)
	if known, seen := t.thinkingForms[idx]; !ok || seen && known != form {
		return nil
	}
	if t.thinkingForms == nil {
		t.thinkingForms = map[uint64]thinkingForm{}
	}
	t.thinkingForms[idx] = form
	t.markStreamed(val)
	breaks := t.heldBreaks[idx]
	delete(t.heldBreaks, idx)
	return append(breaks, ThinkingDeltaChunk{Text: delta})
}

// responsesEventDelta is an event's delta; false when it is empty.
func responsesEventDelta(event map[string]any) (string, bool) {
	delta, _ := jsonString(event, "delta")
	return delta, delta != ""
}

// responsesModelChunks is the model chunk of a response that names its model, else none.
func responsesModelChunks(response map[string]any) []StreamingChunk {
	if m, ok := jsonString(response, "model"); ok && m != "" {
		return []StreamingChunk{ModelIDChunk{Model: m}}
	}
	return nil
}

// outputItemAdded opens an output item; a function_call starts a tool call.
func (t *responsesStreamTranslator) outputItemAdded(val map[string]any) ([]StreamingChunk, error) {
	idx, _ := jsonUint64(val, "output_index")
	item, ok := jsonMap(val, "item")
	if !ok {
		return nil, nil
	}
	ty, _ := jsonString(item, "type")
	t.openItems[idx] = ty
	t.phases[idx] = nonEmptyString(item, "phase")
	if ty != "function_call" {
		return nil, nil
	}
	if _, err := toolArguments(item, "arguments"); err != nil {
		return nil, err
	}
	t.callArgs[idx] = &strings.Builder{}
	return []StreamingChunk{functionCallStart(item)}, nil
}

// functionCallStart is the start of a function_call item's tool call.
func functionCallStart(item map[string]any) StreamingChunk {
	name, _ := jsonString(item, "name")
	return ToolUseStartChunk{ID: responsesCallID(item), Name: name, Namespace: nonEmptyString(item, "namespace")}
}

// markStreamed notes that the text or the summary of an event's item comes in deltas.
func (t *responsesStreamTranslator) markStreamed(val map[string]any) {
	idx, _ := jsonUint64(val, "output_index")
	if t.streamed == nil {
		t.streamed = map[uint64]bool{}
	}
	t.streamed[idx] = true
}

// outputItemDone ends an output item, which is whole here, by its type. What no delta brought is read from
// it, also when no added came before it (spec §7).
func (t *responsesStreamTranslator) outputItemDone(val map[string]any) ([]StreamingChunk, error) {
	idx, _ := jsonUint64(val, "output_index")
	item, err := jsonEntry(val["item"], responsesItem)
	if err != nil {
		return nil, err
	}
	ty := t.openItems[idx]
	if ty == "" {
		ty, _ = jsonString(item, "type")
	}
	streamed := t.streamed[idx]
	delete(t.openItems, idx)
	delete(t.phases, idx)
	delete(t.streamed, idx)
	delete(t.thinkingForms, idx)
	var breaks []StreamingChunk
	if streamed {
		breaks = t.heldBreaks[idx]
	}
	delete(t.heldBreaks, idx)
	var whole responsesOutput
	switch ty {
	case "function_call":
		return t.functionCallDone(idx, item)
	case openAIComputerCall:
		return t.computerCallDone(item)
	case "message":
		if err := whole.addMessage(item); err != nil {
			return nil, err
		}
	case "refusal":
		whole.addRefusal(item, nil)
	case "reasoning":
		whole.addReasoning(item)
	default:
		// Every other item is kept whole, whatever its type is (spec §7).
		if _, _, err := typedEntry(item, responsesItem); err != nil {
			return nil, err
		}
		return []StreamingChunk{ProviderToolChunk{Provider: ProviderKindOpenAI, Data: item}}, nil
	}
	t.sawRefusal = t.sawRefusal || whole.refused
	return append(breaks, t.contentDone(idx, whole.content, streamed)...), nil
}

// contentDone is what an item's blocks add at its end: the text and the summary when no delta came, and the
// encrypted value.
func (t *responsesStreamTranslator) contentDone(idx uint64, content []ContentBlock, streamed bool) []StreamingChunk {
	var chunks []StreamingChunk
	part := uint64(0)
	for _, block := range content {
		if text, ok := block.(TextBlock); ok && !streamed {
			chunks = t.wholeText(chunks, textBlockKey{idx, part}, text)
		}
		if thinking, ok := block.(ThinkingBlock); ok {
			if thinking.Text != "" && !streamed {
				chunks = append(chunks, ThinkingDeltaChunk{Text: thinking.Text})
			}
			if thinking.Encrypted != nil {
				chunks = append(chunks, ThinkingEncryptedChunk{Provider: ProviderKindOpenAI, Encrypted: *thinking.Encrypted})
			}
		}
		part++
	}
	return chunks
}

// wholeText adds a text that came without a delta, and its citations.
func (t *responsesStreamTranslator) wholeText(
	chunks []StreamingChunk, key textBlockKey, text TextBlock,
) []StreamingChunk {
	chunks = t.blocks.pushInPhase(chunks, key, text.Text, text.Phase)
	for _, citation := range text.Citations {
		chunks = append(chunks, CitationChunk{Citation: citation})
	}
	return chunks
}

// functionCallDone ends a function_call's tool call, with the arguments of its item when no delta brought
// any. An incomplete or cut-off call stays open: the aggregator discards it under max_tokens or filtered and
// fails closed otherwise (spec §7).
func (t *responsesStreamTranslator) functionCallDone(idx uint64, item map[string]any) ([]StreamingChunk, error) {
	whole, err := toolArguments(item, "arguments")
	if err != nil {
		return nil, err
	}
	var chunks []StreamingChunk
	args := ""
	if b, open := t.callArgs[idx]; open {
		args = b.String()
	} else {
		chunks = append(chunks, functionCallStart(item))
	}
	delete(t.callArgs, idx)
	if args == "" && whole != "" {
		args = whole
		chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: whole})
	}
	itemStatus, _ := jsonString(item, "status")
	if _, complete := toolArgsObject(args); itemStatus != "incomplete" && complete {
		t.sawToolCall = true
		chunks = append(chunks, ToolUseStopChunk{})
	}
	return chunks, nil
}

// computerCallDone is a computer_call's tool call, which comes whole: its start, then, unless it was
// cut off, its input and its end.
func (t *responsesStreamTranslator) computerCallDone(item map[string]any) ([]StreamingChunk, error) {
	chunks := []StreamingChunk{computerCallStart(item)}
	input, complete := computerInput(item)
	if !complete {
		return chunks, nil
	}
	args, err := jsonInString(input)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("serialize computer call: %v", err))
	}
	t.sawToolCall = true
	return append(chunks, ToolUseDeltaChunk{PartialArgs: string(args)}, ToolUseStopChunk{}), nil
}

// textDelta is the text of an output_text or refusal delta, in its part's text block.
func (t *responsesStreamTranslator) textDelta(val map[string]any) []StreamingChunk {
	delta, ok := responsesEventDelta(val)
	if !ok {
		return nil
	}
	t.markStreamed(val)
	idx, _ := jsonUint64(val, "output_index")
	return t.blocks.pushInPhase(nil, responsesPart(val), delta, t.phases[idx])
}

// annotationAdded is the citation of an annotation on a text part that is still open.
func (t *responsesStreamTranslator) annotationAdded(val map[string]any) []StreamingChunk {
	annotation, ok := jsonMap(val, "annotation")
	if !ok || !t.blocks.isOpen(responsesPart(val)) {
		return nil
	}
	citation, ok := parseResponsesAnnotation(annotation)
	if !ok {
		return nil
	}
	return []StreamingChunk{CitationChunk{Citation: citation}}
}

// functionCallArgumentsDelta passes on a piece of a function_call's arguments and joins it to the call's.
func (t *responsesStreamTranslator) functionCallArgumentsDelta(val map[string]any) ([]StreamingChunk, error) {
	delta, err := toolArguments(val, "delta")
	if err != nil || delta == "" {
		return nil, err
	}
	args, err := t.openCall(val)
	if err != nil {
		return nil, err
	}
	args.WriteString(delta)
	return []StreamingChunk{ToolUseDeltaChunk{PartialArgs: delta}}, nil
}

// functionCallArgumentsDone passes on the whole arguments of a function_call when no delta was sent.
func (t *responsesStreamTranslator) functionCallArgumentsDone(val map[string]any) ([]StreamingChunk, error) {
	whole, err := toolArguments(val, "arguments")
	if err != nil || whole == "" {
		return nil, err
	}
	args, err := t.openCall(val)
	if err != nil || args.Len() > 0 {
		return nil, err
	}
	args.WriteString(whole)
	return []StreamingChunk{ToolUseDeltaChunk{PartialArgs: whole}}, nil
}

// openCall is the arguments so far of the open function_call an event is about.
func (t *responsesStreamTranslator) openCall(val map[string]any) (*strings.Builder, error) {
	idx, _ := jsonUint64(val, "output_index")
	args, open := t.callArgs[idx]
	if !open {
		return nil, noOpenCall()
	}
	return args, nil
}

// responseFinished ends the answer at response.completed or response.incomplete with its model,
// finish reason and usage; a failed response is its error (spec §7).
func (t *responsesStreamTranslator) responseFinished(eventName string, val map[string]any) ([]StreamingChunk, error) {
	resp, ok := jsonMap(val, "response")
	if !ok {
		resp = val
	}
	t.stated = readResponsesCounts(resp)
	status, _ := jsonString(resp, "status")
	if status == "failed" || eventName == eventResponseFailed {
		return nil, failedResponseError(resp, t.model)
	}
	if err := checkResponseEnded(status); err != nil {
		return nil, err
	}
	chunks := responsesModelChunks(resp)
	incomplete := status == "incomplete" || eventName == "response.incomplete"
	var finishReason FinishReason
	switch {
	case t.sawRefusal:
		finishReason = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	case incomplete:
		finishReason = responsesIncompleteReason(resp)
	case t.sawToolCall:
		finishReason = FinishReasonToolUse{}
	default:
		finishReason = FinishReasonEndTurn{}
	}
	usage, _ := jsonMap(resp, "usage")
	return append(chunks, MessageDeltaChunk{
		FinishReason: finishReason,
		Usage:        responsesUsage.readUsage(usage),
		ServiceTier:  nonEmptyString(resp, "service_tier"),
	}), nil
}

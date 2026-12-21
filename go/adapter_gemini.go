package llmclient

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"unicode/utf8"
)

const GeminiDefaultBaseURL = "https://generativelanguage.googleapis.com"

// GeminiProvider implements Google Gemini Developer API and Vertex AI (gcp_adc).
type GeminiProvider struct {
	profile        *ProviderProfile
	authMode       ProviderAuthMode
	authHeaderName string
	mu             sync.RWMutex
	authHeaderVal  *secretBytes
	closed         bool
	isVertex       bool
	vertexProject  string
	vertexLocation string
	egress         *httpEgress
	capabilities   CapabilitySet
}

func NewGeminiProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (*GeminiProvider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if profile == nil || profile.Kind() != ProviderKindGemini {
		return nil, NewConfigurationError("GeminiProvider requires ProviderKindGemini")
	}
	if cred == nil {
		return nil, NewConfigurationError("gemini provider requires a credential")
	}

	var authHeaderName string
	var authHeaderVal []byte
	isVertex := false
	var vertexProject, vertexLocation string

	if keyBytes, ok := cred.exposeAPIKey(); ok {
		defer clear(keyBytes)
		authHeaderName = "x-goog-api-key"
		authHeaderVal = make([]byte, len(keyBytes))
		copy(authHeaderVal, keyBytes)
	} else if tokBytes, ok := cred.exposeOAuthBearer(); ok {
		defer clear(tokBytes)
		authHeaderName = "Authorization"
		authHeaderVal = make([]byte, 0, len("Bearer ")+len(tokBytes))
		authHeaderVal = append(authHeaderVal, "Bearer "...)
		authHeaderVal = append(authHeaderVal, tokBytes...)
	} else if proj, loc, tokBytes, hasTok, ok := cred.exposeGCPADC(); ok {
		if !hasTok {
			return nil, NewConfigurationError("gcp_adc credential requires an access_token")
		}
		defer clear(tokBytes)
		isVertex = true
		vertexProject = proj
		vertexLocation = loc
		authHeaderName = "Authorization"
		authHeaderVal = make([]byte, 0, len("Bearer ")+len(tokBytes))
		authHeaderVal = append(authHeaderVal, "Bearer "...)
		authHeaderVal = append(authHeaderVal, tokBytes...)
	} else {
		return nil, NewConfigurationError("gemini provider requires a valid credential")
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
			CapabilityComputerUse,
			CapabilityFileSearch,
		)
	}

	return &GeminiProvider{
		profile:        profile,
		authMode:       cred.AuthMode(),
		authHeaderName: authHeaderName,
		authHeaderVal:  newSecretBytes(authHeaderVal),
		isVertex:       isVertex,
		vertexProject:  vertexProject,
		vertexLocation: vertexLocation,
		egress:         newHTTPEgress(options, profile),
		capabilities:   caps,
	}, nil
}

// Close zeroes secret header bytes held by this provider and closes idle connections.
func (p *GeminiProvider) Close() error {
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

func (p *GeminiProvider) Name() string                { return p.profile.ID() }
func (p *GeminiProvider) Kind() ProviderKind          { return ProviderKindGemini }
func (p *GeminiProvider) AuthMode() ProviderAuthMode  { return p.authMode }
func (p *GeminiProvider) Capabilities() CapabilitySet { return p.capabilities.Clone() }
func (p *GeminiProvider) MinOutputTokens() uint32     { return 1 }

func (p *GeminiProvider) String() string {
	if p == nil {
		return "<provider nil>"
	}
	return formatProviderSummary(p.profile, ProviderKindGemini, p.authMode)
}

func (p *GeminiProvider) GoString() string {
	return p.String()
}

func (p *GeminiProvider) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(p.String()))
}

func (p *GeminiProvider) LogValue() slog.Value {
	return slog.StringValue(p.String())
}

func (p *GeminiProvider) MarshalJSON() ([]byte, error) {
	return nil, errors.New("GeminiProvider cannot be serialized to JSON")
}

func (p *GeminiProvider) MarshalText() ([]byte, error) {
	return nil, errors.New("GeminiProvider cannot be serialized to text")
}

func (p *GeminiProvider) endpointURL(model string, stream bool) string {
	action := "generateContent"
	if stream {
		action = "streamGenerateContent?alt=sse"
	}
	encodedModel := encodePathSegment(model)
	if p.isVertex {
		base := fmt.Sprintf("https://%s-aiplatform.googleapis.com", p.vertexLocation)
		if p.vertexLocation == "global" {
			base = "https://aiplatform.googleapis.com"
		}
		if p.profile.BaseURL() != nil {
			base = *p.profile.BaseURL()
		}
		return fmt.Sprintf(
			"%s/v1/projects/%s/locations/%s/publishers/google/models/%s:%s",
			base, p.vertexProject, p.vertexLocation, encodedModel, action,
		)
	}
	base := GeminiDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return fmt.Sprintf("%s/v1beta/models/%s:%s", base, encodedModel, action)
}

func (p *GeminiProvider) embeddingsURL(model string) (string, error) {
	base := GeminiDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return fmt.Sprintf("%s/v1beta/models/%s:batchEmbedContents", base, encodePathSegment(model)), nil
}

func (p *GeminiProvider) modelsURL(pageToken string) string {
	base := GeminiDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	if pageToken == "" {
		return base + "/v1beta/models?pageSize=1000"
	}
	return fmt.Sprintf("%s/v1beta/models?pageSize=1000&pageToken=%s", base, url.QueryEscape(pageToken))
}

func (p *GeminiProvider) checkOpen(ctx context.Context) error {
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

func (p *GeminiProvider) applyAuthHeader(req *http.Request) error {
	p.mu.RLock()
	if p.closed || p.authHeaderVal == nil {
		p.mu.RUnlock()
		return NewConfigurationError("provider has been closed")
	}
	val := string(p.authHeaderVal.b)
	p.mu.RUnlock()
	req.Header.Set(p.authHeaderName, val)
	return nil
}

func (p *GeminiProvider) applyHeaders(req *http.Request, stream bool) error {
	if err := p.applyAuthHeader(req); err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return nil
}

func (p *GeminiProvider) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, p, req, false); err != nil {
		return nil, err
	}
	bodyMap, err := buildGeminiBody(req)
	if err != nil {
		return nil, err
	}

	return unaryCall(p.egress, ctx, dispatchCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			// Built at each attempt, once admitted: the text checked, an MCP server's token read (spec §6.2.1).
			if err := requireWellFormed(req); err != nil {
				return nil, err
			}
			endpoint := p.endpointURL(req.Model, false)
			bodyBytes, err := attemptBody(bodyMap, "Gemini request")
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyHeaders(httpReq, false); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyGeminiError(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := decodeJSONMap(rawBody)
			if err != nil {
				return nil, NewParseError(fmt.Sprintf("invalid Gemini JSON: %v", err))
			}
			return parseGeminiBody(val, req.Model)
		},
		responseUsage,
	)
}

func (p *GeminiProvider) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := PreflightCheck(ctx, p, req, true); err != nil {
		return nil, err
	}
	bodyMap, err := buildGeminiBody(req)
	if err != nil {
		return nil, err
	}

	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			// Built at each attempt, once admitted: the text checked, an MCP server's token read (spec §6.2.1).
			if err := requireWellFormed(req); err != nil {
				return nil, err
			}
			endpoint := p.endpointURL(req.Model, true)
			bodyBytes, err := attemptBody(bodyMap, "Gemini stream request")
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyHeaders(httpReq, true); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return classifyGeminiError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &geminiStreamTranslator{model: req.Model}
	return p.egress.spawnSSEStream(ctx, head, initial, translator.translate), nil
}

// Embedder returns false when the credential is gcp_adc (spec §7.2).
func (p *GeminiProvider) Embedder() (Embedder, bool) {
	if p.isVertex {
		return nil, false
	}
	return &httpEmbedder{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           p.embeddingsURL,
		body:          geminiEmbeddingBody,
		applyHeaders:  p.applyHeaders,
		textTooLong:   geminiTextTooLong,
		classifyError: classifyGeminiError,
		read:          parseGeminiEmbeddings,
	}, true
}

// Transcriber returns false when the credential is gcp_adc (spec §7.3).
func (p *GeminiProvider) Transcriber() (Transcriber, bool) {
	if p.isVertex {
		return nil, false
	}
	return &httpTranscriber{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           func(model string) (string, error) { return p.endpointURL(model, false), nil },
		body:          geminiTranscriptionBody,
		applyHeaders:  p.applyHeaders,
		classifyError: classifyGeminiError,
		read:          parseGeminiTranscript,
	}, true
}

// ImageGenerator returns false when the credential is gcp_adc (spec §7.4).
func (p *GeminiProvider) ImageGenerator() (ImageGenerator, bool) {
	if p.isVertex {
		return nil, false
	}
	return &httpImageGenerator{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           func(req ImageRequest) (string, error) { return p.endpointURL(req.Model, false), nil },
		body:          geminiImageBody,
		applyHeaders:  p.applyHeaders,
		classifyError: classifyGeminiError,
		read:          parseGeminiImages,
	}, true
}

// SpeechGenerator returns false when the credential is gcp_adc (spec §7.5).
func (p *GeminiProvider) SpeechGenerator() (SpeechGenerator, bool) {
	if p.isVertex {
		return nil, false
	}
	return &httpSpeechGenerator{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           func(req SpeechRequest) (string, error) { return p.endpointURL(req.Model, false), nil },
		body:          geminiSpeechBody,
		applyHeaders:  p.applyHeaders,
		classifyError: classifyGeminiError,
		read: func(_ string, raw []byte, _ SpeechRequest) (*SpeechResponse, error) {
			return parseGeminiSpeech(raw)
		},
		streamURL:     func(req SpeechRequest) (string, error) { return p.endpointURL(req.Model, true), nil },
		streamEvents:  true,
		streamDecoder: newGeminiSpeechDecoder,
	}, true
}

func (p *GeminiProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if p.isVertex {
		return nil, NewConfigurationError("ListModels is not supported for Gemini Vertex (gcp_adc)")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	models := []ModelInfo{}
	seenTokens := make(map[string]struct{})
	pageToken := ""
	call := listModelsCall()

	for page := 1; page <= MaxModelListPages; page++ {
		pageBody, err := unaryCall(p.egress, ctx, call,
			func(reqCtx context.Context) (*http.Request, error) {
				endpoint := p.modelsURL(pageToken)
				httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodGet, endpoint, nil)
				if err != nil {
					return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
				}
				if err := p.applyAuthHeader(httpReq); err != nil {
					return nil, err
				}
				return httpReq, nil
			},
			func(r errorResponse) *LlmProviderError { return classifyGeminiError(r, "") },
			parseModelsPage("Gemini"),
			noUsage[modelsPage],
		)
		if err != nil {
			return nil, err
		}
		val, rawBody := pageBody.val, pageBody.raw
		items, ok := jsonSlice(val, "models")
		if !ok {
			return nil, NewParseError("Gemini models response missing 'models' array")
		}

		for _, item := range items {
			obj, ok := item.(map[string]any)
			if !ok {
				return nil, NewParseError("Gemini models entry must be an object")
			}
			rawName, ok := jsonString(obj, "name")
			if !ok || rawName == "" {
				return nil, NewParseError("Gemini models entry missing non-empty 'name'")
			}
			id := strings.TrimPrefix(rawName, "models/")
			if id == "" {
				return nil, NewParseError("Gemini models entry 'name' resolves to empty id")
			}
			var displayName *string
			if dn, ok := jsonString(obj, "displayName"); ok && dn != "" {
				d := dn
				displayName = &d
			}
			models = append(models, ModelInfo{
				ID:            id,
				DisplayName:   displayName,
				ContextWindow: publishedLimit(obj, "inputTokenLimit"),
				MaxOutput:     publishedLimit(obj, "outputTokenLimit"),
			})
		}

		next, ok := jsonString(val, "nextPageToken")
		if !ok || next == "" {
			return models, nil
		}
		if !rawJSONWellFormed(rawBody) && strings.ContainsRune(next, utf8.RuneError) {
			return nil, NewParseError("Gemini models list nextPageToken is not well-formed Unicode")
		}
		if _, dup := seenTokens[next]; dup {
			return nil, NewParseError("Gemini models list repeated nextPageToken")
		}
		seenTokens[next] = struct{}{}
		if page >= MaxModelListPages {
			return nil, NewParseError(fmt.Sprintf("Gemini models list exceeded maximum of %d pages", MaxModelListPages))
		}
		pageToken = next
	}

	return nil, NewParseError(fmt.Sprintf("Gemini models list exceeded maximum of %d pages", MaxModelListPages))
}

// isMintedGeminiID reports whether id has the minted shape gemini:<name>:<uuid>. The name may itself contain colons
// and a UUID never does, so the UUID is the text after the last colon.
func isMintedGeminiID(id string) bool {
	rest, ok := strings.CutPrefix(id, "gemini:")
	if !ok {
		return false
	}
	last := strings.LastIndex(rest, ":")
	return last > 0 && isValidUUID(rest[last+1:])
}

func outboundCallID(id string) (string, bool) {
	if id == "" || isMintedGeminiID(id) {
		return "", false
	}
	return id, true
}

// geminiBlockMedia is an image or a document as one part.
func geminiBlockMedia(block ContentBlock) (map[string]any, error) {
	switch b := block.(type) {
	case ImageBlock:
		return geminiMediaPart(b.Source, "")
	case DocumentBlock:
		return geminiMediaPart(b.Source, "application/pdf")
	case TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable media block %T", block))
}

// geminiMediaPart is a source as one part. urlType is the media type sent with a URL, "" when the
// block does not tell it.
func geminiMediaPart(source MediaSource, urlType string) (map[string]any, error) {
	switch s := source.(type) {
	case Base64Source:
		return map[string]any{"inlineData": map[string]any{"mimeType": s.MediaType, "data": s.Data}}, nil
	case URLSource:
		file := map[string]any{"fileUri": s.URL}
		if urlType != "" {
			file["mimeType"] = urlType
		}
		return map[string]any{"fileData": file}, nil
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable media source %T", source))
}

func geminiComputerUse(use ComputerUse) map[string]any {
	wire := map[string]any{}
	switch use.Environment {
	case ComputerEnvironmentBrowser:
		wire["environment"] = "ENVIRONMENT_BROWSER"
	case ComputerEnvironmentMobile:
		wire["environment"] = "ENVIRONMENT_MOBILE"
	case ComputerEnvironmentDesktop:
		wire["environment"] = "ENVIRONMENT_DESKTOP"
	}
	if len(use.ExcludedActions) > 0 {
		wire["excludedPredefinedFunctions"] = use.ExcludedActions
	}
	return wire
}

func buildGeminiBody(req LlmRequest) (map[string]any, error) {
	systemText, err := extractSingleSystemText(req.Messages)
	if err != nil {
		return nil, err
	}

	idToName := make(map[string]string)
	for _, msg := range req.Messages {
		for _, block := range msg.Content {
			if tu, ok := block.(ToolUseBlock); ok {
				idToName[tu.ID] = tu.Name
			}
		}
	}

	contents := make([]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		if msg.Role == RoleSystem {
			continue
		}
		role := "user"
		if msg.Role == RoleAssistant {
			role = "model"
		}
		parts := make([]any, 0, len(msg.Content))
		for _, block := range msg.Content {
			switch b := block.(type) {
			case TextBlock:
				parts = append(parts, map[string]any{"text": b.Text})
			case ImageBlock, DocumentBlock:
				part, err := geminiBlockMedia(block)
				if err != nil {
					return nil, err
				}
				parts = append(parts, part)
			case ThinkingBlock:
				p := map[string]any{
					"thought": true,
					"text":    b.Text,
				}
				if b.Signature != nil && *b.Signature != "" {
					p["thoughtSignature"] = *b.Signature
				}
				parts = append(parts, p)
			case ToolUseBlock:
				fc := map[string]any{
					"name": b.Name,
					"args": b.Input,
				}
				if b.Input == nil {
					fc["args"] = map[string]any{}
				}
				if realID, ok := outboundCallID(b.ID); ok {
					fc["id"] = realID
				}
				p := map[string]any{"functionCall": fc}
				if b.Signature != nil && *b.Signature != "" {
					p["thoughtSignature"] = *b.Signature
				}
				parts = append(parts, p)
			case ToolResultBlock:
				name, ok := idToName[b.ToolUseID]
				if !ok {
					return nil, NewInternalError(fmt.Sprintf("unknown tool_use_id %q in tool_result", b.ToolUseID))
				}
				fr := map[string]any{"name": name}
				if realID, ok := outboundCallID(b.ToolUseID); ok {
					fr["id"] = realID
				}
				response := startingWith(b.Data)
				response["name"] = name
				if b.IsError {
					response["error"] = b.Output
				} else {
					response["content"] = b.Output
				}
				fr["response"] = response
				if len(b.Media) > 0 {
					files, err := mediaParts(b.Media, geminiBlockMedia)
					if err != nil {
						return nil, err
					}
					fr["parts"] = files
				}
				parts = append(parts, map[string]any{"functionResponse": fr})
			case ProviderToolBlock:
				// The metadata of an answer is not a part, and Gemini refuses an MCP call back (spec §7),
				// so neither is sent.
				if b.Provider == ProviderKindGemini && isGeminiProviderToolPart(b.Data) && !isUntypedGeminiToolPart(b.Data) {
					parts = append(parts, b.Data)
				}
			case RedactedThinkingBlock:
			}
		}
		contents = append(contents, map[string]any{"role": role, "parts": parts})
	}

	genCfg := map[string]any{
		"maxOutputTokens": req.MaxTokens,
	}
	if req.Sampling.Temperature != nil {
		genCfg["temperature"] = *req.Sampling.Temperature
	}
	if req.Sampling.TopP != nil {
		genCfg["topP"] = *req.Sampling.TopP
	}
	if req.Sampling.TopK != nil {
		genCfg["topK"] = *req.Sampling.TopK
	}
	if req.Reasoning != nil {
		switch *req.Reasoning {
		case ReasoningNone:
			// Refused pre-flight (spec §2.5 step 8): no Gemini level turns thinking off.
			return nil, NewConfigurationError("reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
		case ReasoningMinimal:
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": "MINIMAL"}
		case ReasoningLow:
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": "LOW"}
		case ReasoningMedium:
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": "MEDIUM"}
		case ReasoningHigh:
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": "HIGH"}
		case ReasoningXhigh:
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": "XHIGH"}
		case ReasoningMax:
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": "MAX"}
		}
	}
	switch rf := req.ResponseFormat.(type) {
	case nil, ResponseFormatAuto:
	case ResponseFormatJSONSchema:
		genCfg["responseMimeType"] = "application/json"
		genCfg["responseJsonSchema"] = rf.Schema
	}

	body := map[string]any{
		"contents":         contents,
		"generationConfig": genCfg,
	}
	if systemText != nil {
		body["systemInstruction"] = map[string]any{
			"parts": []any{map[string]any{"text": *systemText}},
		}
	}
	var tools []any
	toolConfig := map[string]any{}
	if len(req.Tools) > 0 {
		decls := make([]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			decls = append(decls, map[string]any{
				"name":                 t.Name,
				"description":          t.Description,
				"parametersJsonSchema": t.InputSchema,
			})
		}
		tools = append(tools, map[string]any{"functionDeclarations": decls})
	}
	for _, t := range req.ProviderTools {
		switch tool := t.(type) {
		case WebSearchTool:
			tools = append(tools, map[string]any{"googleSearch": map[string]any{}})
		case WebFetchTool:
			tools = append(tools, map[string]any{"urlContext": map[string]any{}})
		case CodeExecutionTool:
			tools = append(tools, map[string]any{"codeExecution": map[string]any{}})
		case FileSearchTool:
			search := map[string]any{"fileSearchStoreNames": tool.Stores}
			if tool.MaxResults != nil {
				search["topK"] = *tool.MaxResults
			}
			if tool.Filter != nil {
				search["metadataFilter"] = tool.Filter
			}
			tools = append(tools, map[string]any{"fileSearch": search})
		case MCPTool:
			tools = append(tools, geminiMCPServers(tool))
		case ToolSearchTool:
			// Refused pre-flight (spec §2.5 step 5): generateContent has no tool search.
			return nil, NewCapabilityUnsupportedError(CapabilityToolSearch)
		}
	}
	if req.ComputerUse != nil {
		tools = append(tools, map[string]any{"computerUse": geminiComputerUse(*req.ComputerUse)})
	}
	if len(req.ProviderTools) > 0 && len(tools) > len(req.ProviderTools) || hasMCP(req) {
		// Without it Gemini answers 400 to its own tools beside those the caller runs, and answers an
		// MCP server's calls with text alone, without a record of them.
		toolConfig["includeServerSideToolInvocations"] = true
	}
	if len(tools) > 0 {
		body["tools"] = tools
	}
	if req.ToolChoice != nil {
		var cfg map[string]any
		switch tc := req.ToolChoice.(type) {
		case ToolChoiceAuto:
			cfg = map[string]any{"mode": "AUTO"}
		case ToolChoiceNone:
			cfg = map[string]any{"mode": "NONE"}
		case ToolChoiceRequired:
			cfg = map[string]any{"mode": "ANY"}
		case ToolChoiceTool:
			cfg = map[string]any{"mode": "ANY", "allowedFunctionNames": []string{tc.Name}}
		}
		toolConfig["functionCallingConfig"] = cfg
	}
	if len(toolConfig) > 0 {
		body["toolConfig"] = toolConfig
	}
	return withProviderOptions(body, req.ProviderOptions)
}

func mapGeminiFinishReason(raw string, hasRaw bool) FinishReason {
	if !hasRaw || raw == "STOP" {
		return FinishReasonEndTurn{}
	}
	switch raw {
	case "MAX_TOKENS", "CONTINUATION":
		return FinishReasonMaxTokens{}
	case "SAFETY":
		return FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	case "RECITATION":
		return FinishReasonFiltered{Reason: SafetyCategoryRecitation{}}
	case "BLOCKLIST":
		return FinishReasonFiltered{Reason: SafetyCategoryBlocklist{}}
	case "PROHIBITED_CONTENT":
		return FinishReasonFiltered{Reason: SafetyCategoryProhibitedContent{}}
	case "SPII":
		return FinishReasonFiltered{Reason: SafetyCategorySensitivePII{}}
	case "MALFORMED_FUNCTION_CALL":
		return FinishReasonFiltered{Reason: SafetyCategoryMalformedToolCall{}}
	default:
		return FinishReasonFiltered{Reason: SafetyCategoryOther{Reason: raw}}
	}
}

func parseGeminiUsage(usageVal map[string]any) TokenUsage {
	if usageVal == nil {
		return TokenUsage{}
	}
	prompt, _ := jsonTokenCount(usageVal, "promptTokenCount")
	toolUsePrompt, _ := jsonTokenCount(usageVal, "toolUsePromptTokenCount")
	cand, _ := jsonTokenCount(usageVal, "candidatesTokenCount")
	thoughts, _ := jsonTokenCount(usageVal, "thoughtsTokenCount")
	cachedTokens, _ := jsonTokenCount(usageVal, "cachedContentTokenCount")
	return TokenUsage{
		InputTokens:  sumTokenCounts(prompt, toolUsePrompt),
		OutputTokens: sumTokenCounts(cand, thoughts),
		CachedTokens: cachedTokens,
	}
}

// geminiMCPServers is one tools entry with every MCP server, the token as a bearer header (spec §7).
func geminiMCPServers(tool MCPTool) map[string]any {
	servers := make([]any, 0, len(tool.Servers))
	for _, server := range tool.Servers {
		transport := map[string]any{"url": server.URL}
		if server.Authorization != nil {
			transport["headers"] = map[string]any{"Authorization": mcpToken{credential: server.Authorization, prefix: "Bearer "}}
		}
		servers = append(servers, map[string]any{"name": server.Name, "streamableHttpTransport": transport})
	}
	return map[string]any{"mcpServers": servers}
}

// isUntypedGeminiToolPart reports whether part is a toolCall or toolResponse without a toolType: a
// call of an MCP server's tool.
func isUntypedGeminiToolPart(part map[string]any) bool {
	for _, name := range []string{"toolCall", "toolResponse"} {
		if call, ok := part[name]; ok {
			typed, isObject := call.(map[string]any)
			if _, hasType := typed["toolType"]; !isObject || !hasType {
				return true
			}
		}
	}
	return false
}

// isGeminiProviderToolPart reports whether Gemini tells in part of a call of its own tools, of the
// answer to one, or of a file one made.
func isGeminiProviderToolPart(part map[string]any) bool {
	for _, name := range []string{"toolCall", "toolResponse", "executableCode", "codeExecutionResult", "inlineData"} {
		if _, ok := part[name]; ok {
			return true
		}
	}
	return false
}

func parseGeminiBody(val map[string]any, fallbackModel string) (*LlmResponse, error) {
	modelID, ok := jsonString(val, "modelVersion")
	if !ok || modelID == "" {
		modelID = fallbackModel
	}
	usageMap, _ := jsonMap(val, "usageMetadata")
	usage := parseGeminiUsage(usageMap)

	var cand map[string]any
	if cands, ok := jsonSlice(val, "candidates"); ok && len(cands) > 0 {
		cand, _ = cands[0].(map[string]any)
	}
	if cand == nil {
		var fr FinishReason = FinishReasonEndTurn{}
		if pf, ok := jsonMap(val, "promptFeedback"); ok {
			if reason, ok := jsonString(pf, "blockReason"); ok && reason != "" {
				fr = mapGeminiFinishReason(reason, true)
			}
		}
		return &LlmResponse{
			Content:      []ContentBlock{},
			FinishReason: fr,
			Usage:        usage,
			ModelID:      modelID,
		}, nil
	}

	content := []ContentBlock{}
	var grounding geminiGrounding
	sawToolCall := false

	if contentObj, ok := jsonMap(cand, "content"); ok {
		if parts, ok := jsonSlice(contentObj, "parts"); ok {
			for _, rawPart := range parts {
				p, ok := rawPart.(map[string]any)
				if !ok {
					continue
				}
				var sig *string
				if s, ok := jsonString(p, "thoughtSignature"); ok && s != "" {
					cp := s
					sig = &cp
				}
				if isThought, ok := jsonBool(p, "thought"); ok && isThought {
					text, _ := jsonString(p, "text")
					if text != "" || sig != nil {
						content = append(content, ThinkingBlock{
							Text:      text,
							Signature: sig,
						})
					}
				} else if fc, ok := jsonMap(p, "functionCall"); ok {
					sawToolCall = true
					name, _ := jsonString(fc, "name")
					id, _ := jsonString(fc, "id")
					if id == "" {
						id = fmt.Sprintf("gemini:%s:%s", name, mintUUIDv7())
					}
					var input map[string]any
					if argsVal, exists := fc["args"]; !exists || argsVal == nil {
						input = map[string]any{}
					} else if m, ok := argsVal.(map[string]any); ok {
						input = m
					} else {
						return nil, NewParseError("Gemini functionCall.args must be a JSON object")
					}
					content = append(content, ToolUseBlock{
						ID:        id,
						Name:      name,
						Input:     input,
						Signature: sig,
					})
				} else if text, ok := jsonString(p, "text"); ok && text != "" {
					grounding.closeText()
					grounding.addText(text)
					content = append(content, TextBlock{Text: text})
				} else if isGeminiProviderToolPart(p) {
					content = append(content, ProviderToolBlock{Provider: ProviderKindGemini, Data: p})
				}
			}
		}
	}
	grounding.add(cand)
	for _, citation := range grounding.citations() {
		citeLastText(content, citation)
	}
	if data := grounding.takeMetadata(); data != nil {
		content = append(content, ProviderToolBlock{Provider: ProviderKindGemini, Data: data})
	}

	frRaw, hasFR := jsonString(cand, "finishReason")
	finishReason := mapGeminiFinishReason(frRaw, hasFR)
	if sawToolCall {
		if _, isEndTurn := finishReason.(FinishReasonEndTurn); isEndTurn {
			finishReason = FinishReasonToolUse{}
		}
	}

	return &LlmResponse{
		Content:      content,
		FinishReason: finishReason,
		Usage:        usage,
		ModelID:      modelID,
	}, nil
}

// geminiStreamError is an error event after the 2xx head: it ends the stream as that body would end a non-2xx
// response whose status is its code (spec §7), without a delay hint; nothing is retried.
func geminiStreamError(errObj map[string]any, data, model string) *LlmProviderError {
	status := http.StatusInternalServerError
	if code, ok := jsonUint64(errObj, "code"); ok && code >= 400 && code <= 599 {
		status = int(code)
	}
	return classifyGeminiError(errorResponse{status: status, body: []byte(data), kind: ProviderKindGemini}, model)
}

type geminiStreamTranslator struct {
	model     string
	grounding geminiGrounding
}

func (t *geminiStreamTranslator) translate(ev SSEEvent) ([]StreamingChunk, error) {
	data := strings.TrimSpace(ev.Data)
	if data == "" {
		return nil, nil
	}
	val, err := decodeJSONMap([]byte(data))
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Gemini SSE JSON: %v", err))
	}

	// An error after the 2xx head ends the stream as that body would end a non-2xx response whose status
	// is its code (spec §7), without a delay hint; nothing is retried.
	if errObj, ok := jsonMap(val, "error"); ok {
		return nil, geminiStreamError(errObj, data, t.model)
	}

	var chunks []StreamingChunk
	if mv, ok := jsonString(val, "modelVersion"); ok && mv != "" {
		chunks = append(chunks, ModelIDChunk{Model: mv})
	}

	var finishReason FinishReason
	if cands, ok := jsonSlice(val, "candidates"); ok && len(cands) > 0 {
		if cand, ok := cands[0].(map[string]any); ok {
			if contentObj, ok := jsonMap(cand, "content"); ok {
				if parts, ok := jsonSlice(contentObj, "parts"); ok {
					for _, rawPart := range parts {
						p, ok := rawPart.(map[string]any)
						if !ok {
							continue
						}
						sig, hasSig := jsonString(p, "thoughtSignature")
						if sig == "" {
							hasSig = false
						}
						if isThought, ok := jsonBool(p, "thought"); ok && isThought {
							text, _ := jsonString(p, "text")
							if text != "" {
								chunks = append(chunks, ThinkingDeltaChunk{Text: text})
							}
							if text != "" || hasSig {
								t.grounding.closeText()
							}
							if hasSig {
								chunks = append(chunks, ThinkingSignatureChunk{Signature: sig})
							}
						} else if fc, ok := jsonMap(p, "functionCall"); ok {
							name, _ := jsonString(fc, "name")
							id, _ := jsonString(fc, "id")
							if id == "" {
								id = fmt.Sprintf("gemini:%s:%s", name, mintUUIDv7())
							}
							argsStr := "{}"
							if argsVal, exists := fc["args"]; exists && argsVal != nil {
								b, err := jsonInString(argsVal)
								if err != nil {
									return nil, NewParseError(fmt.Sprintf("serialize Gemini args: %v", err))
								}
								argsStr = string(b)
							}
							t.grounding.closeText()
							chunks = append(chunks, ToolUseStartChunk{ID: id, Name: name})
							chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: argsStr})
							if hasSig {
								chunks = append(chunks, ToolUseSignatureChunk{Signature: sig})
							}
							chunks = append(chunks, ToolUseStopChunk{})
						} else if text, ok := jsonString(p, "text"); ok && text != "" {
							t.grounding.addText(text)
							chunks = append(chunks, TextDeltaChunk{Text: text})
						} else if isGeminiProviderToolPart(p) {
							t.grounding.closeText()
							chunks = append(chunks, ProviderToolChunk{Provider: ProviderKindGemini, Data: p})
						}
					}
				}
			}
			t.grounding.add(cand)
			if frStr, ok := jsonString(cand, "finishReason"); ok && frStr != "" {
				for _, citation := range t.grounding.citations() {
					chunks = append(chunks, CitationChunk{Citation: citation})
				}
				if data := t.grounding.takeMetadata(); data != nil {
					chunks = append(chunks, ProviderToolChunk{Provider: ProviderKindGemini, Data: data})
				}
				finishReason = mapGeminiFinishReason(frStr, true)
			}
		}
	} else if pf, ok := jsonMap(val, "promptFeedback"); ok {
		if reason, ok := jsonString(pf, "blockReason"); ok && reason != "" {
			finishReason = mapGeminiFinishReason(reason, true)
		}
	}

	var usage *TokenUsage
	if uMap, ok := jsonMap(val, "usageMetadata"); ok {
		u := parseGeminiUsage(uMap)
		usage = &u
	}

	if finishReason != nil || usage != nil {
		chunks = append(chunks, MessageDeltaChunk{
			FinishReason: finishReason,
			Usage:        usage,
		})
	}
	return chunks, nil
}

func classifyGeminiError(r errorResponse, model string) *LlmProviderError {
	status := r.status
	raw := string(r.body)
	if val, err := decodeJSONMap(r.body); err == nil {
		if errObj, ok := jsonMap(val, "error"); ok {
			errStatus, _ := jsonString(errObj, "status")
			msg, hasMsg := jsonString(errObj, "message")
			if !hasMsg {
				msg = raw
			}
			lower := strings.ToLower(msg)
			if status == 400 &&
				errStatus == "INVALID_ARGUMENT" &&
				strings.Contains(lower, "input token count") &&
				strings.Contains(lower, "exceeds the maximum number of tokens") {
				return NewContextExceededError(model, nil, nil)
			}
			if errStatus != "" {
				return classifyGenericStatus(r, errStatus+": "+msg)
			}
			return classifyGenericStatus(r, msg)
		}
	}
	return classifyGenericStatus(r, raw)
}

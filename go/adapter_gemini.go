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

const geminiDefaultBaseURL = "https://generativelanguage.googleapis.com"

// GeminiProvider implements Google Gemini Developer API and Vertex AI (gcp_adc).
type GeminiProvider struct {
	profile          *ProviderProfile
	authMode         ProviderAuthMode
	authHeaderName   string
	mu               sync.RWMutex
	authHeaderVal    *secretBytes
	closed           bool
	isVertex         bool
	vertexProject    string
	vertexLocation   string
	egress           *httpEgress
	chatCapabilities ChatCapabilitySet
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
	transport, err := newTransport(options, profile)
	if err != nil {
		return nil, err
	}
	if cred == nil {
		return nil, NewConfigurationError("gemini provider requires a credential")
	}

	var authHeaderName string
	var authHeaderVal []byte
	isVertex := false
	var vertexProject, vertexLocation string

	if name, value, _, ok := vendorKeyOrBearer(cred, "x-goog-api-key"); ok {
		authHeaderName, authHeaderVal = name, value
	} else if proj, loc, tokBytes, hasTok, ok := cred.exposeGCPADC(); ok {
		if !hasTok {
			return nil, NewConfigurationError("gcp_adc credential requires an access_token")
		}
		defer clear(tokBytes)
		isVertex = true
		vertexProject = proj
		vertexLocation = loc
		authHeaderName = "Authorization"
		authHeaderVal = bearerAuthorization(tokBytes)
	} else {
		return nil, NewConfigurationError("gemini provider requires a valid credential")
	}

	defaults := []ChatCapability{
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityPromptCaching,
		CapabilityWebSearch,
		CapabilityWebFetch,
		CapabilityCodeExecution,
		CapabilityComputerUse,
		CapabilityFileSearch,
		CapabilityMultipleOpeningSystemMessages,
	}
	// Vertex AI has no MCP servers in generateContent (spec §2.5).
	if !isVertex {
		defaults = append(defaults, CapabilityMCP)
	}

	return &GeminiProvider{
		profile:          profile,
		authMode:         cred.AuthMode(),
		authHeaderName:   authHeaderName,
		authHeaderVal:    newSecretBytes(authHeaderVal),
		isVertex:         isVertex,
		vertexProject:    vertexProject,
		vertexLocation:   vertexLocation,
		egress:           newHTTPEgress(options, profile, cred, transport),
		chatCapabilities: advertisedCapabilities(options, defaults...),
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

func (p *GeminiProvider) Name() string               { return p.profile.ID() }
func (p *GeminiProvider) Kind() ProviderKind         { return ProviderKindGemini }
func (p *GeminiProvider) AuthMode() ProviderAuthMode { return p.authMode }

// Chat returns the provider's chat, over generateContent; it always has one.
func (p *GeminiProvider) Chat() (Chat, bool) { return geminiChat{p}, true }

// geminiChat is what GeminiProvider.Chat gives out: its calls go through the provider's connection.
type geminiChat struct{ p *GeminiProvider }

func (c geminiChat) Capabilities() ChatCapabilitySet { return c.p.chatCapabilities.Clone() }
func (c geminiChat) MinOutputTokens() uint32         { return 1 }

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
	base := geminiDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return fmt.Sprintf("%s/v1beta/models/%s:%s", base, encodedModel, action)
}

func (p *GeminiProvider) embeddingsURL(model string) (string, error) {
	base := geminiDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return fmt.Sprintf("%s/v1beta/models/%s:batchEmbedContents", base, encodePathSegment(model)), nil
}

func (p *GeminiProvider) modelsURL(pageToken string) string {
	base := geminiDefaultBaseURL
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
		return NewConfigurationError(errProviderClosed)
	}
	return nil
}

func (p *GeminiProvider) applyAuthHeader(req *http.Request) error {
	p.mu.RLock()
	if p.closed || p.authHeaderVal == nil {
		p.mu.RUnlock()
		return NewConfigurationError(errProviderClosed)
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
	req.Header.Set(headerContentType, "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return nil
}

func (c geminiChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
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
	bodyMap, err := buildGeminiBody(req)
	if err != nil {
		return nil, err
	}

	return unaryCall(p.egress, ctx, dispatchCall(req.Model, readGeminiCounts).withMCPTokens(req),
		p.attemptRequest(req, bodyMap, false),
		func(r errorResponse) *LlmProviderError { return classifyGeminiError(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := readGeminiAnswer(rawBody, "Gemini", req.Model)
			if err != nil {
				return nil, err
			}
			return parseGeminiBody(val, req.Model)
		},
		responseUsage,
	)
}

// attemptRequest builds the request of a dispatch, streamed or not, at each attempt (spec §6.2.1).
func (p *GeminiProvider) attemptRequest(req LlmRequest, body map[string]any, stream bool) func(context.Context) (*http.Request, error) {
	what := "Gemini request"
	if stream {
		what = "Gemini stream request"
	}
	return attemptPost{
		request: req,
		url:     func() (string, error) { return p.endpointURL(req.Model, stream), nil },
		encode:  func() ([]byte, error) { return attemptBody(body, what) },
		headers: func(r *http.Request) error { return p.applyHeaders(r, stream) },
	}.build
}

func (c geminiChat) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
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
	bodyMap, err := buildGeminiBody(req)
	if err != nil {
		return nil, err
	}

	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model).withMCPTokens(req),
		p.attemptRequest(req, bodyMap, true),
		func(r errorResponse) *LlmProviderError { return classifyGeminiError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &geminiStreamTranslator{model: req.Model}
	return p.egress.spawnSSEStream(ctx, head, initial, translator), nil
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
		classifyError: classifyGeminiEmbeddingError,
		read:          parseGeminiEmbeddings,
		readUsage:     readGeminiEmbeddingUsage,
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
		readUsage:     readGeminiTokenCounts,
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
		readUsage:     readGeminiTokenCounts,
	}, true
}

// Decider reports none: only system_one, openrouter and openai have decisions (spec §7.6).
func (p *GeminiProvider) Decider() (Decider, bool) { return nil, false }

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
		read: func(_ string, raw []byte, req SpeechRequest) (*SpeechResponse, error) {
			return parseGeminiSpeech(raw, req.Model)
		},
		readUsage:     readGeminiTokenCounts,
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
	classify := func(r errorResponse) *LlmProviderError { return classifyGeminiError(r, "") }

	for page := 1; page <= MaxModelListPages; page++ {
		val, err := unaryCall(p.egress, ctx, call,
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
			classify,
			parseModelsPage(ProviderKindGemini, "Gemini", classify),
			noUsage[map[string]any],
		)
		if err != nil {
			return nil, err
		}
		pageModels, err := geminiPageModels(val)
		if err != nil {
			return nil, err
		}
		models = append(models, pageModels...)

		next, ok := jsonString(val, "nextPageToken")
		if !ok || next == "" {
			return models, nil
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

// geminiPageModels reads the models of one page of the models list.
func geminiPageModels(val map[string]any) ([]ModelInfo, error) {
	items, ok := jsonSlice(val, "models")
	if !ok {
		return nil, NewParseError("Gemini models response missing 'models' array")
	}
	models := make([]ModelInfo, 0, len(items))
	for _, item := range items {
		model, err := geminiModelInfo(item)
		if err != nil {
			return nil, err
		}
		models = append(models, model)
	}
	return models, nil
}

// geminiModelInfo reads one entry of the models list, with only what Gemini publishes; its id is the name
// without the models/ prefix.
func geminiModelInfo(item any) (ModelInfo, error) {
	obj, ok := item.(map[string]any)
	if !ok {
		return ModelInfo{}, NewParseError("Gemini models entry must be an object")
	}
	rawName, ok := jsonString(obj, "name")
	if !ok || rawName == "" {
		return ModelInfo{}, NewParseError("Gemini models entry missing non-empty 'name'")
	}
	id := strings.TrimPrefix(rawName, "models/")
	if id == "" {
		return ModelInfo{}, NewParseError("Gemini models entry 'name' resolves to empty id")
	}
	return ModelInfo{
		ID:            id,
		DisplayName:   nonEmptyString(obj, "displayName"),
		ContextWindow: tokenCount(obj, "inputTokenLimit"),
		MaxOutput:     tokenCount(obj, "outputTokenLimit"),
	}, nil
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
	opening, conversation, err := splitOpeningSystem(req.Messages)
	if err != nil {
		return nil, err
	}
	contents, err := geminiContents(conversation)
	if err != nil {
		return nil, err
	}
	genCfg, err := geminiGenerationConfig(req)
	if err != nil {
		return nil, err
	}

	body := map[string]any{
		"contents":         contents,
		"generationConfig": genCfg,
	}
	if len(opening) > 0 {
		parts := make([]any, len(opening))
		for i, text := range opening {
			parts[i] = map[string]any{"text": text}
		}
		body["systemInstruction"] = map[string]any{"parts": parts}
	}
	tools, err := geminiTools(req)
	if err != nil {
		return nil, err
	}
	toolConfig := map[string]any{}
	if len(req.ProviderTools) > 0 && len(tools) > len(req.ProviderTools) || hasMCP(req) {
		// Without it Gemini answers 400 to its own tools beside those the caller runs, and answers an
		// MCP server's calls with text alone, without a record of them.
		toolConfig["includeServerSideToolInvocations"] = true
	}
	if len(tools) > 0 {
		body["tools"] = tools
	}
	if req.ToolChoice != nil {
		toolConfig["functionCallingConfig"] = geminiFunctionCallingConfig(req.ToolChoice)
	}
	if len(toolConfig) > 0 {
		body["toolConfig"] = toolConfig
	}
	return withProviderOptions(body, req.ProviderOptions)
}

// geminiContents is the contents of a request: every message after the opening system message, an answer in the
// role model. A later system message has no role there and is refused.
func geminiContents(messages []Message) ([]any, error) {
	idToName := geminiCallNames(messages)
	contents := make([]any, 0, len(messages))
	for _, msg := range messages {
		if msg.Role == RoleSystem {
			// Refused pre-flight (spec §2.5 step 5): contents has no role for a later one.
			return nil, NewCapabilityUnsupportedError(CapabilityLaterSystemMessage)
		}
		role := "user"
		if msg.Role == RoleAssistant {
			role = "model"
		}
		parts, err := geminiMessageParts(msg, idToName)
		if err != nil {
			return nil, err
		}
		contents = append(contents, map[string]any{"role": role, "parts": parts})
	}
	return contents, nil
}

// geminiCallNames maps the id of every call in a conversation to the name of its tool, which a
// functionResponse names.
func geminiCallNames(messages []Message) map[string]string {
	idToName := make(map[string]string)
	for _, msg := range messages {
		for _, block := range msg.Content {
			if tu, ok := block.(ToolUseBlock); ok {
				idToName[tu.ID] = tu.Name
			}
		}
	}
	return idToName
}

// geminiForeignCallSignature is the thoughtSignature that Google documents for a call Gemini did not make
// (spec §7). Gemini refuses a conversation whose first call of an answer has none.
const geminiForeignCallSignature = "skip_thought_signature_validator"

// geminiMessageParts is the content of one message as Gemini's parts.
func geminiMessageParts(msg Message, idToName map[string]string) ([]any, error) {
	parts := make([]any, 0, len(msg.Content))
	called := false
	for _, block := range msg.Content {
		switch b := block.(type) {
		case TextBlock:
			parts = append(parts, withGeminiThoughtSignature(map[string]any{"text": b.Text}, b.Signature))
		case ImageBlock, DocumentBlock:
			part, err := geminiBlockMedia(block)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case ThinkingBlock:
			if b.Provider != "" && b.Provider != ProviderKindGemini {
				continue
			}
			parts = append(parts, withGeminiThoughtSignature(map[string]any{
				"thought": true,
				"text":    b.Text,
			}, b.Signature))
		case ToolUseBlock:
			part := geminiFunctionCallPart(b)
			if _, signed := part["thoughtSignature"]; !signed && !called {
				part["thoughtSignature"] = geminiForeignCallSignature
			}
			called = true
			parts = append(parts, part)
		case ToolResultBlock:
			part, err := geminiFunctionResponsePart(b, idToName)
			if err != nil {
				return nil, err
			}
			parts = append(parts, part)
		case ProviderToolBlock:
			// The metadata of an answer is not a part, and Gemini refuses an MCP call back (spec §7),
			// so neither is sent.
			if b.Provider == ProviderKindGemini && !isGeminiMetadata(b.Data) && !isUntypedGeminiToolPart(b.Data) {
				parts = append(parts, b.Data)
			}
		case RedactedThinkingBlock:
		}
	}
	return parts, nil
}

// withGeminiThoughtSignature adds the thought signature a part came with, when it has one.
func withGeminiThoughtSignature(part map[string]any, signature *string) map[string]any {
	if signature != nil && *signature != "" {
		part["thoughtSignature"] = *signature
	}
	return part
}

// geminiFunctionCallPart is a call of a caller's tool as a functionCall part; a minted id is not sent.
func geminiFunctionCallPart(b ToolUseBlock) map[string]any {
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
	return withGeminiThoughtSignature(map[string]any{"functionCall": fc}, b.Signature)
}

// geminiFunctionResponsePart is the result of a call as a functionResponse part, which names the tool of
// its call.
func geminiFunctionResponsePart(b ToolResultBlock, idToName map[string]string) (map[string]any, error) {
	name, ok := idToName[b.ToolUseID]
	if !ok {
		return nil, NewConfigurationError(fmt.Sprintf("unknown tool_use_id %q in tool_result", b.ToolUseID))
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
	return map[string]any{"functionResponse": fr}, nil
}

// geminiGenerationConfig is the generationConfig of a request: the output limit, sampling, thinking and
// the response format.
func geminiGenerationConfig(req LlmRequest) (map[string]any, error) {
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
		level, err := geminiThinkingLevel(*req.Reasoning)
		if err != nil {
			return nil, err
		}
		if level != "" {
			genCfg["thinkingConfig"] = map[string]any{"includeThoughts": true, "thinkingLevel": level}
		}
	}
	switch rf := req.ResponseFormat.(type) {
	case nil, ResponseFormatAuto:
	case ResponseFormatJSONSchema:
		genCfg["responseMimeType"] = "application/json"
		genCfg["responseJsonSchema"] = rf.Schema
	}
	return genCfg, nil
}

// geminiThinkingLevel is the thinkingLevel of a reasoning level.
func geminiThinkingLevel(level ReasoningEffort) (string, error) {
	switch level {
	case ReasoningNone:
		// Refused pre-flight (spec §2.5 step 7): no Gemini level turns thinking off.
		return "", NewConfigurationError("reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
	case ReasoningMinimal:
		return "MINIMAL", nil
	case ReasoningLow:
		return "LOW", nil
	case ReasoningMedium:
		return "MEDIUM", nil
	case ReasoningHigh:
		return "HIGH", nil
	case ReasoningXhigh:
		return "XHIGH", nil
	case ReasoningMax:
		return "MAX", nil
	}
	return "", nil
}

// geminiTools is the tools of a request: the declarations of the caller's own, then the provider tools,
// then computer use.
func geminiTools(req LlmRequest) ([]any, error) {
	var tools []any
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
		tool, err := geminiProviderTool(t)
		if err != nil {
			return nil, err
		}
		if tool != nil {
			tools = append(tools, tool)
		}
	}
	if req.ComputerUse != nil {
		tools = append(tools, map[string]any{"computerUse": geminiComputerUse(*req.ComputerUse)})
	}
	return tools, nil
}

// geminiProviderTool is one tools entry for a tool Gemini runs itself.
func geminiProviderTool(t ProviderTool) (map[string]any, error) {
	switch tool := t.(type) {
	case WebSearchTool:
		search := map[string]any{}
		if r := tool.TimeRange; r != nil {
			search["timeRangeFilter"] = map[string]any{"startTime": r.Start, "endTime": r.End}
		}
		return map[string]any{"googleSearch": search}, nil
	case WebFetchTool:
		return map[string]any{"urlContext": map[string]any{}}, nil
	case CodeExecutionTool:
		return map[string]any{"codeExecution": map[string]any{}}, nil
	case FileSearchTool:
		search := map[string]any{"fileSearchStoreNames": tool.Stores}
		if tool.MaxResults != nil {
			search["topK"] = *tool.MaxResults
		}
		if tool.Filter != nil {
			search["metadataFilter"] = tool.Filter
		}
		return map[string]any{"fileSearch": search}, nil
	case MCPTool:
		return geminiMCPServers(tool), nil
	case ToolSearchTool:
		// Refused pre-flight (spec §2.5 step 5): generateContent has no tool search.
		return nil, NewCapabilityUnsupportedError(CapabilityToolSearch)
	}
	return nil, nil
}

// geminiFunctionCallingConfig is the functionCallingConfig of a tool choice.
func geminiFunctionCallingConfig(choice ToolChoice) map[string]any {
	switch tc := choice.(type) {
	case ToolChoiceAuto:
		return map[string]any{"mode": "AUTO"}
	case ToolChoiceNone:
		return map[string]any{"mode": "NONE"}
	case ToolChoiceRequired:
		return map[string]any{"mode": "ANY"}
	case ToolChoiceTool:
		return map[string]any{"mode": "ANY", "allowedFunctionNames": []string{tc.Name}}
	}
	return nil
}

func mapGeminiFinishReason(raw string) FinishReason {
	switch raw {
	case "STOP":
		return FinishReasonEndTurn{}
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
	case "MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "MALFORMED_RESPONSE":
		return FinishReasonMalformedOutput{}
	default:
		return FinishReasonFiltered{Reason: SafetyCategoryOther{Reason: raw}}
	}
}

// geminiUsage keeps toolUsePromptTokenCount and thoughtsTokenCount in Vendor: the totals do not show them.
var geminiUsage = usageForm{counts: geminiUsageCounts, named: map[string][]string{
	"promptTokenCount":        nil,
	"candidatesTokenCount":    nil,
	"cachedContentTokenCount": nil,
	"serviceTier":             nil,
}}

// readGeminiCounts is the counts of a unary answer.
func readGeminiCounts(answer map[string]any) *TokenUsage {
	usage, _ := jsonMap(answer, "usageMetadata")
	return geminiUsageCounts(usage)
}

func geminiUsageCounts(usage map[string]any) *TokenUsage {
	inputTokens, outputTokens := geminiMetadataCounts(usage)
	return reportedUsage(TokenUsage{
		InputTokens:  inputTokens,
		OutputTokens: outputTokens,
		CachedTokens: tokenCount(usage, "cachedContentTokenCount"),
	})
}

// geminiMCPServers is one tools entry with every MCP server, the token as a bearer header (spec §7).
func geminiMCPServers(tool MCPTool) map[string]any {
	servers := make([]any, 0, len(tool.Servers))
	for _, server := range tool.Servers {
		transport := map[string]any{"url": server.URL}
		if server.Authorization != nil {
			transport["headers"] = map[string]any{"Authorization": mcpToken{credential: server.Authorization, prefix: bearerScheme}}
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

// isGeminiMetadata reports whether the data of a provider_tool block is the metadata of an answer, which is no part
// of it (spec §7).
func isGeminiMetadata(data map[string]any) bool {
	for name := range data {
		if name != "groundingMetadata" && name != "urlContextMetadata" {
			return false
		}
	}
	return true
}

// geminiPartForm is what a part of an answer is (spec §7).
type geminiPartForm int

const (
	geminiThought geminiPartForm = iota
	geminiCall
	geminiText
	// geminiWhole is a part that no other kind of block holds: it is kept whole.
	geminiWhole
	geminiEmpty
)

// geminiFormOf reads what p is. A field that is null counts as absent, and a part with no field but the marks of
// a thought holds nothing.
func geminiFormOf(p map[string]any) geminiPartForm {
	_, hasText := jsonString(p, "text")
	_, hasCall := jsonMap(p, "functionCall")
	isThought, _ := jsonBool(p, "thought")
	holdsMore := false
	for name, value := range p {
		holdsMore = holdsMore || value != nil && name != "thought" && name != "thoughtSignature"
	}
	switch {
	case isThought && (hasText || !holdsMore):
		return geminiThought
	case !isThought && hasCall:
		return geminiCall
	case !isThought && hasText:
		return geminiText
	case holdsMore:
		return geminiWhole
	}
	return geminiEmpty
}

func parseGeminiBody(val map[string]any, fallbackModel string) (*LlmResponse, error) {
	_, hasCandidates := jsonSlice(val, "candidates")
	if _, hasFeedback := jsonMap(val, "promptFeedback"); !hasCandidates && !hasFeedback {
		return nil, noAnswer("Gemini", "candidates")
	}
	modelID, ok := jsonString(val, "modelVersion")
	if !ok || modelID == "" {
		modelID = fallbackModel
	}
	metadata, _ := jsonMap(val, "usageMetadata")
	usage := geminiUsage.readUsage(metadata)
	serviceTier := nonEmptyString(metadata, "serviceTier")

	cand, _ := geminiFirstCandidate(val)
	if cand == nil {
		fr := geminiBlockReason(val)
		if fr == nil {
			return nil, noAnswer("Gemini", "candidate or blockReason")
		}
		return &LlmResponse{
			Content:      []ContentBlock{},
			FinishReason: fr,
			Usage:        usage,
			ModelID:      modelID,
			ServiceTier:  serviceTier,
		}, nil
	}

	content, err := geminiCandidateContent(cand)
	if err != nil {
		return nil, err
	}
	frRaw := nonEmptyString(cand, "finishReason")
	if frRaw == nil {
		return nil, noAnswer("Gemini", "finishReason")
	}
	finishReason := mapGeminiFinishReason(*frRaw)
	if _, isEndTurn := finishReason.(FinishReasonEndTurn); isEndTurn && slices.ContainsFunc(content, isToolUse) {
		finishReason = FinishReasonToolUse{}
	}

	return &LlmResponse{
		Content:      content,
		FinishReason: finishReason,
		Usage:        usage,
		ModelID:      modelID,
		ServiceTier:  serviceTier,
	}, nil
}

// geminiCandidateContent is the blocks of a candidate's parts, the citations of its grounding on the last text, and
// the grounding's metadata after them.
func geminiCandidateContent(cand map[string]any) ([]ContentBlock, error) {
	content := []ContentBlock{}
	var grounding geminiGrounding
	parts, err := geminiCandidateParts(cand)
	if err != nil {
		return nil, err
	}
	for _, p := range parts {
		block, err := parseGeminiPart(p, &grounding)
		if err != nil {
			return nil, err
		}
		if block != nil {
			content = addGeminiPiece(content, block, &grounding)
		}
	}
	grounding.add(cand)
	for _, citation := range grounding.citations() {
		citeLastText(content, citation)
	}
	if data := grounding.takeMetadata(); data != nil {
		content = append(content, ProviderToolBlock{Provider: ProviderKindGemini, Data: data})
	}
	return content, nil
}

func isToolUse(block ContentBlock) bool {
	_, isCall := block.(ToolUseBlock)
	return isCall
}

// geminiFirstCandidate is the first candidate of an answer, nil when it is no object; listed reports
// whether the answer has any candidate.
func geminiFirstCandidate(val map[string]any) (cand map[string]any, listed bool) {
	cands, ok := jsonSlice(val, "candidates")
	if !ok || len(cands) == 0 {
		return nil, false
	}
	cand, _ = cands[0].(map[string]any)
	return cand, true
}

// geminiBlockReason is why Gemini blocked a prompt it gave no candidate for, nil when it tells none.
func geminiBlockReason(val map[string]any) FinishReason {
	pf, _ := jsonMap(val, "promptFeedback")
	if reason, ok := jsonString(pf, "blockReason"); ok && reason != "" {
		return mapGeminiFinishReason(reason)
	}
	return nil
}

// geminiCandidateParts is the parts of a candidate's content.
func geminiCandidateParts(cand map[string]any) ([]map[string]any, error) {
	contentObj, _ := jsonMap(cand, "content")
	rawParts, _ := jsonSlice(contentObj, "parts")
	parts := make([]map[string]any, 0, len(rawParts))
	for _, rawPart := range rawParts {
		p, err := jsonEntry(rawPart, "a Gemini part")
		if err != nil {
			return nil, err
		}
		parts = append(parts, p)
	}
	return parts, nil
}

// geminiCallIdentity is the id and the tool name of a functionCall; a call without an id gets a minted
// gemini:<name>:<uuid> one.
func geminiCallIdentity(fc map[string]any) (id, name string) {
	name, _ = jsonString(fc, "name")
	id, _ = jsonString(fc, "id")
	if id == "" {
		id = fmt.Sprintf("gemini:%s:%s", name, mintUUIDv7())
	}
	return id, name
}

// parseGeminiPart reads one part of a candidate, nil for one that holds nothing; the grounding follows the text.
func parseGeminiPart(p map[string]any, grounding *geminiGrounding) (ContentBlock, error) {
	sig := nonEmptyString(p, "thoughtSignature")
	text, _ := jsonString(p, "text")
	switch geminiFormOf(p) {
	case geminiThought:
		if text == "" && sig == nil {
			return nil, nil
		}
		if sig == nil {
			return ThinkingBlock{Text: text}, nil
		}
		return ThinkingBlock{Text: text, Signature: sig, Provider: ProviderKindGemini}, nil
	case geminiCall:
		call, _ := jsonMap(p, "functionCall")
		return parseGeminiFunctionCall(call, sig)
	case geminiText:
		if text == "" && sig == nil {
			return nil, nil
		}
		grounding.addText(text)
		// A signature ends the block, as in a thought.
		if sig != nil {
			grounding.closeText()
		}
		return TextBlock{Text: text, Signature: sig}, nil
	case geminiWhole:
		return ProviderToolBlock{Provider: ProviderKindGemini, Data: p}, nil
	case geminiEmpty:
	}
	return nil, nil
}

// addGeminiPiece adds the block of one part: parts are pieces, so a text joins a text, and a thought a
// thought, without a signature.
func addGeminiPiece(content []ContentBlock, block ContentBlock, grounding *geminiGrounding) []ContentBlock {
	var last ContentBlock
	if len(content) > 0 {
		last = content[len(content)-1]
	}
	if text, ok := block.(TextBlock); ok {
		if open, ok := last.(TextBlock); ok && open.Signature == nil {
			text.Text = open.Text + text.Text
			content[len(content)-1] = text
			return content
		}
		return append(content, block)
	}
	if thought, ok := block.(ThinkingBlock); ok {
		if open, ok := last.(ThinkingBlock); ok && open.Signature == nil {
			thought.Text = open.Text + thought.Text
			content[len(content)-1] = thought
			return content
		}
	}
	grounding.closeText()
	return append(content, block)
}

// geminiCallArgs is the args of a functionCall: an object, or nothing for an empty one.
func geminiCallArgs(fc map[string]any) (map[string]any, error) {
	if fc["args"] == nil {
		return map[string]any{}, nil
	}
	args, ok := jsonMap(fc, "args")
	if !ok {
		return nil, NewParseError("Gemini functionCall.args must be a JSON object")
	}
	return args, nil
}

// parseGeminiFunctionCall reads a call of a caller's tool; a call without args has empty input.
func parseGeminiFunctionCall(fc map[string]any, sig *string) (ContentBlock, error) {
	id, name := geminiCallIdentity(fc)
	input, err := geminiCallArgs(fc)
	if err != nil {
		return nil, err
	}
	return ToolUseBlock{
		ID:        id,
		Name:      name,
		Input:     input,
		Signature: sig,
	}, nil
}

// readGeminiAnswer is the JSON object of a unary 2xx body about what, or the error its error object is.
func readGeminiAnswer(raw []byte, what, model string) (map[string]any, error) {
	answer, err := readAnswer(raw, what)
	if err != nil {
		return nil, err
	}
	if err := refuseGeminiError(answer, model); err != nil {
		return nil, err
	}
	return answer, nil
}

// refuseGeminiError refuses an answer or an event that is an error object (spec §7).
func refuseGeminiError(answer map[string]any, model string) error {
	return refuseUpstreamError(ProviderKindGemini, answer, func(r errorResponse) *LlmProviderError {
		return classifyGeminiError(r, model)
	})
}

type geminiStreamTranslator struct {
	model     string
	grounding geminiGrounding
	blocks    streamBlocks
	// signatures is how many signatures the thoughts had: each ends a thinking block.
	signatures uint64
	// textSigned is whether the last block is a text that its signature ended.
	textSigned bool
	// usageSoFar holds what the usageMetadata of the events have said.
	usageSoFar streamUsage
}

func (t *geminiStreamTranslator) usage() *TokenUsage {
	return t.usageSoFar.stated(geminiUsage)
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
	// Before anything that can fail: an event that fails states its usage too (spec §6.5).
	var usage *TokenUsage
	if metadata, ok := jsonMap(val, "usageMetadata"); ok {
		t.usageSoFar.add(metadata)
		t.usageSoFar.nameTier(nonEmptyString(metadata, "serviceTier"))
		usage = t.usageSoFar.read(geminiUsage)
	}

	if err := refuseGeminiError(val, t.model); err != nil {
		return nil, err
	}

	var chunks []StreamingChunk
	if mv, ok := jsonString(val, "modelVersion"); ok && mv != "" {
		chunks = append(chunks, ModelIDChunk{Model: mv})
	}

	var finishReason FinishReason
	cand, listed := geminiFirstCandidate(val)
	if cand != nil {
		chunks, finishReason, err = t.candidateChunks(chunks, cand)
		if err != nil {
			return nil, err
		}
	} else if !listed {
		finishReason = geminiBlockReason(val)
	}

	if finishReason != nil || usage != nil {
		chunks = append(chunks, MessageDeltaChunk{
			FinishReason: finishReason,
			Usage:        usage,
			ServiceTier:  t.usageSoFar.serviceTier(),
		})
	}
	return chunks, nil
}

// candidateChunks is the chunks of the first candidate: its parts, then, once it ends, the citations and
// the metadata of its grounding and why it ended.
func (t *geminiStreamTranslator) candidateChunks(
	chunks []StreamingChunk, cand map[string]any,
) ([]StreamingChunk, FinishReason, error) {
	parts, err := geminiCandidateParts(cand)
	if err != nil {
		return nil, nil, err
	}
	for _, p := range parts {
		part, err := t.partChunks(nil, p)
		if err != nil {
			return nil, nil, err
		}
		chunks = append(chunks, t.withStops(part)...)
	}
	t.grounding.add(cand)
	frStr, ok := jsonString(cand, "finishReason")
	if !ok || frStr == "" {
		return chunks, nil, nil
	}
	for _, citation := range t.grounding.citations() {
		chunks = append(chunks, CitationChunk{Citation: citation})
	}
	if data := t.grounding.takeMetadata(); data != nil {
		chunks = append(chunks, ProviderToolChunk{Provider: ProviderKindGemini, Data: data})
	}
	return chunks, mapGeminiFinishReason(frStr), nil
}

// withStops is the chunks of one part with the stops of the blocks they end: a signature closes the text and the
// thought before it.
func (t *geminiStreamTranslator) withStops(part []StreamingChunk) []StreamingChunk {
	if len(part) > 0 {
		if t.textSigned && isTextPiece(part[0]) {
			part = slices.Insert(part, 0, StreamingChunk(TextStopChunk{}))
		}
		_, t.textSigned = part[len(part)-1].(TextSignatureChunk)
	}
	part = t.blocks.after(part, t.signatures)
	if len(part) > 0 {
		if _, signed := part[len(part)-1].(ThinkingSignatureChunk); signed {
			t.signatures++
		}
	}
	return part
}

// isTextPiece is true for a chunk that adds to a text block.
func isTextPiece(chunk StreamingChunk) bool {
	_, isText := chunk.(TextDeltaChunk)
	_, isSignature := chunk.(TextSignatureChunk)
	return isText || isSignature
}

// partChunks is the chunks of one part of a candidate.
func (t *geminiStreamTranslator) partChunks(chunks []StreamingChunk, p map[string]any) ([]StreamingChunk, error) {
	sig := nonEmptyString(p, "thoughtSignature")
	switch geminiFormOf(p) {
	case geminiThought:
		return t.thoughtChunks(chunks, p, sig), nil
	case geminiCall:
		call, _ := jsonMap(p, "functionCall")
		return t.functionCallChunks(chunks, call, sig)
	case geminiText:
		return t.textChunks(chunks, p, sig), nil
	case geminiWhole:
		t.grounding.closeText()
		return append(chunks, ProviderToolChunk{Provider: ProviderKindGemini, Data: p}), nil
	case geminiEmpty:
	}
	return chunks, nil
}

// textChunks is a text and its signature, each when present; the grounding follows the text.
func (t *geminiStreamTranslator) textChunks(chunks []StreamingChunk, p map[string]any, sig *string) []StreamingChunk {
	text, _ := jsonString(p, "text")
	if text == "" && sig == nil {
		return chunks
	}
	t.grounding.addText(text)
	if text != "" {
		chunks = append(chunks, TextDeltaChunk{Text: text})
	}
	if sig != nil {
		t.grounding.closeText()
		chunks = append(chunks, TextSignatureChunk{Signature: *sig})
	}
	return chunks
}

// thoughtChunks is the text and the signature of a thought, which ends the text before it.
func (t *geminiStreamTranslator) thoughtChunks(chunks []StreamingChunk, p map[string]any, sig *string) []StreamingChunk {
	text, _ := jsonString(p, "text")
	if text != "" {
		chunks = append(chunks, ThinkingDeltaChunk{Text: text})
	}
	if text != "" || sig != nil {
		t.grounding.closeText()
	}
	if sig != nil {
		chunks = append(chunks, ThinkingSignatureChunk{Provider: ProviderKindGemini, Signature: *sig})
	}
	return chunks
}

// functionCallChunks is a whole call of a caller's tool, which Gemini sends in one part: its start, its
// args, its signature and its stop.
func (t *geminiStreamTranslator) functionCallChunks(
	chunks []StreamingChunk, fc map[string]any, sig *string,
) ([]StreamingChunk, error) {
	id, name := geminiCallIdentity(fc)
	input, err := geminiCallArgs(fc)
	if err != nil {
		return nil, err
	}
	args, err := jsonInString(input)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("serialize Gemini args: %v", err))
	}
	t.grounding.closeText()
	chunks = append(chunks, ToolUseStartChunk{ID: id, Name: name}, ToolUseDeltaChunk{PartialArgs: string(args)})
	if sig != nil {
		chunks = append(chunks, ToolUseSignatureChunk{Signature: *sig})
	}
	return append(chunks, ToolUseStopChunk{}), nil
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
				return NewContextExceededError(model)
			}
			if errStatus != "" {
				return classifyGenericStatus(r, errStatus+": "+msg)
			}
			return classifyGenericStatus(r, msg)
		}
	}
	return classifyGenericStatus(r, raw)
}

package llmclient

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

const OpenRouterDefaultBaseURL = "https://openrouter.ai/api/v1"

type chatDialect uint8

const (
	chatDialectGenericCompat chatDialect = iota
	chatDialectAzure
	chatDialectOpenRouter
)

// errUnknownChatDialect is the error for a chatDialect outside the closed set above.
const errUnknownChatDialect = "unknown chat dialect"

// OpenAIChatProvider implements openai_compatible (Chat Completions / Azure / loopback) and openrouter.
type OpenAIChatProvider struct {
	profile          *ProviderProfile
	authMode         ProviderAuthMode
	mu               sync.RWMutex
	authHeader       *secretBytes
	hasAuth          bool
	closed           bool
	dialect          chatDialect
	egress           *httpEgress
	chatCapabilities ChatCapabilitySet
}

func NewOpenAICompatibleProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (*OpenAIChatProvider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if profile == nil || profile.Kind() != ProviderKindOpenAICompatible {
		return nil, NewConfigurationError("NewOpenAICompatibleProvider requires ProviderKindOpenAICompatible")
	}
	client, err := newHTTPClient(options, profile)
	if err != nil {
		return nil, err
	}
	dialect := chatDialectGenericCompat
	if profile.IsAzure() {
		dialect = chatDialectAzure
	}
	if cred == nil && !profile.AllowsAuthless() {
		return nil, NewConfigurationError("profile requires a credential")
	}

	authMode := AuthModeUnspecified
	var authHeader []byte
	hasAuth := false
	if cred != nil {
		keyBytes, ok := cred.exposeAPIKey()
		if !ok {
			return nil, NewConfigurationError(fmt.Sprintf(
				"openai_compatible requires api_key credential, got %s",
				cred.AuthMode(),
			))
		}
		defer clear(keyBytes)
		authMode = cred.AuthMode()
		hasAuth = true
		if dialect == chatDialectAzure {
			authHeader = make([]byte, len(keyBytes))
			copy(authHeader, keyBytes)
		} else {
			authHeader = bearerAuthorization(keyBytes)
		}
	}

	caps := advertisedCapabilities(options,
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
	)

	return &OpenAIChatProvider{
		profile:          profile,
		authMode:         authMode,
		authHeader:       newSecretBytes(authHeader),
		hasAuth:          hasAuth,
		dialect:          dialect,
		egress:           newHTTPEgress(options, profile, cred, client),
		chatCapabilities: caps,
	}, nil
}

func NewOpenRouterProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (*OpenAIChatProvider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if profile == nil || profile.Kind() != ProviderKindOpenRouter {
		return nil, NewConfigurationError("NewOpenRouterProvider requires ProviderKindOpenRouter")
	}
	client, err := newHTTPClient(options, profile)
	if err != nil {
		return nil, err
	}
	authHeader, err := apiKeyBearer(cred, "openrouter")
	if err != nil {
		return nil, err
	}

	caps := advertisedCapabilities(options,
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityWebSearch,
		CapabilityWebFetch,
	)

	return &OpenAIChatProvider{
		profile:          profile,
		authMode:         cred.AuthMode(),
		authHeader:       newSecretBytes(authHeader),
		hasAuth:          true,
		dialect:          chatDialectOpenRouter,
		egress:           newHTTPEgress(options, profile, cred, client),
		chatCapabilities: caps,
	}, nil
}

// Close zeroes secret header bytes held by this provider and closes idle connections.
func (p *OpenAIChatProvider) Close() error {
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

func (p *OpenAIChatProvider) Name() string               { return p.profile.ID() }
func (p *OpenAIChatProvider) Kind() ProviderKind         { return p.profile.Kind() }
func (p *OpenAIChatProvider) AuthMode() ProviderAuthMode { return p.authMode }

// Chat returns the provider's chat, over Chat Completions; it always has one.
func (p *OpenAIChatProvider) Chat() (Chat, bool) { return chatCompletionsChat{p}, true }

// chatCompletionsChat is what OpenAIChatProvider.Chat gives out: its calls go through the provider's connection.
type chatCompletionsChat struct{ p *OpenAIChatProvider }

func (c chatCompletionsChat) Capabilities() ChatCapabilitySet { return c.p.chatCapabilities.Clone() }
func (c chatCompletionsChat) MinOutputTokens() uint32         { return 1 }

func (p *OpenAIChatProvider) String() string {
	if p == nil {
		return "<provider nil>"
	}
	return formatProviderSummary(p.profile, p.Kind(), p.authMode)
}

func (p *OpenAIChatProvider) GoString() string {
	return p.String()
}

func (p *OpenAIChatProvider) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(p.String()))
}

func (p *OpenAIChatProvider) LogValue() slog.Value {
	return slog.StringValue(p.String())
}

func (p *OpenAIChatProvider) MarshalJSON() ([]byte, error) {
	return nil, errors.New("OpenAIChatProvider cannot be serialized to JSON")
}

func (p *OpenAIChatProvider) MarshalText() ([]byte, error) {
	return nil, errors.New("OpenAIChatProvider cannot be serialized to text")
}

func (p *OpenAIChatProvider) endpointURL(operation string) (string, error) {
	switch p.dialect {
	case chatDialectAzure:
		if p.profile.BaseURL() == nil {
			return "", NewConfigurationError("missing Azure base_url")
		}
		if p.profile.Deployment() == nil {
			return "", NewConfigurationError("missing Azure deployment")
		}
		if p.profile.APIVersion() == nil {
			return "", NewConfigurationError("missing Azure api_version")
		}
		base := *p.profile.BaseURL()
		if !utf8.ValidString(*p.profile.Deployment()) || !utf8.ValidString(*p.profile.APIVersion()) {
			return "", NewConfigurationError(errNotWellFormed)
		}
		deployment := encodePathSegment(*p.profile.Deployment())
		apiVersion := url.QueryEscape(*p.profile.APIVersion())
		return fmt.Sprintf("%s/openai/deployments/%s/%s?api-version=%s", base, deployment, operation, apiVersion), nil
	case chatDialectGenericCompat:
		if p.profile.BaseURL() == nil {
			return "", NewConfigurationError("missing openai_compatible base_url")
		}
		return *p.profile.BaseURL() + "/v1/" + operation, nil
	case chatDialectOpenRouter:
		base := OpenRouterDefaultBaseURL
		if p.profile.BaseURL() != nil {
			base = *p.profile.BaseURL()
		}
		return base + "/" + operation, nil
	default:
		return "", NewConfigurationError(errUnknownChatDialect)
	}
}

func (p *OpenAIChatProvider) modelsURL() (string, error) {
	switch p.dialect {
	case chatDialectAzure:
		if p.profile.BaseURL() == nil {
			return "", NewConfigurationError("missing Azure base_url")
		}
		if p.profile.APIVersion() == nil {
			return "", NewConfigurationError("missing Azure api_version")
		}
		base := *p.profile.BaseURL()
		if !utf8.ValidString(*p.profile.APIVersion()) {
			return "", NewConfigurationError(errNotWellFormed)
		}
		apiVersion := url.QueryEscape(*p.profile.APIVersion())
		return fmt.Sprintf("%s/openai/models?api-version=%s", base, apiVersion), nil
	case chatDialectGenericCompat:
		if p.profile.BaseURL() == nil {
			return "", NewConfigurationError("missing openai_compatible base_url")
		}
		return *p.profile.BaseURL() + "/v1/models", nil
	case chatDialectOpenRouter:
		base := OpenRouterDefaultBaseURL
		if p.profile.BaseURL() != nil {
			base = *p.profile.BaseURL()
		}
		return base + "/models", nil
	default:
		return "", NewConfigurationError(errUnknownChatDialect)
	}
}

func (p *OpenAIChatProvider) checkOpen(ctx context.Context) error {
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

func (p *OpenAIChatProvider) applyAuthAndVendorHeaders(req *http.Request) error {
	p.mu.RLock()
	if p.closed {
		p.mu.RUnlock()
		return NewConfigurationError(errProviderClosed)
	}
	var authVal string
	if p.hasAuth {
		if p.authHeader == nil {
			p.mu.RUnlock()
			return NewConfigurationError(errProviderClosed)
		}
		authVal = string(p.authHeader.b)
	}
	p.mu.RUnlock()

	if p.hasAuth {
		switch p.dialect {
		case chatDialectAzure:
			req.Header.Set("api-key", authVal)
		case chatDialectGenericCompat, chatDialectOpenRouter:
			req.Header.Set("Authorization", authVal)
		}
	}
	if p.dialect == chatDialectOpenRouter {
		opts := p.egress.Options()
		if opts.OpenRouterReferer != nil {
			req.Header.Set("HTTP-Referer", *opts.OpenRouterReferer)
		}
		if opts.OpenRouterTitle != nil {
			req.Header.Set("X-Title", *opts.OpenRouterTitle)
		}
	}
	return nil
}

func (p *OpenAIChatProvider) applyHeaders(req *http.Request, stream bool) error {
	if err := p.applyAuthAndVendorHeaders(req); err != nil {
		return err
	}
	req.Header.Set(headerContentType, "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	}
	return nil
}

func (p *OpenAIChatProvider) classifyError(r errorResponse, model string) *LlmProviderError {
	if p.dialect == chatDialectOpenRouter {
		r.body = withProviderMessage(r.body)
		if err := classifyOpenRouterError(r, model); err != nil {
			return err
		}
	}
	return classifyOpenAIError(r, model)
}

func (c chatCompletionsChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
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
	bodyMap, err := buildChatBody(req, false, p.dialect, p.profile.ReasoningField(), p.egress.Options())
	if err != nil {
		return nil, err
	}

	return unaryCall(p.egress, ctx, dispatchCall(req.Model),
		p.chatRequest(req, bodyMap, false),
		func(r errorResponse) *LlmProviderError { return p.classifyError(r, req.Model) },
		func(rawBody []byte) (*LlmResponse, error) {
			val, err := readAnswer(rawBody, "Chat Completions")
			if err != nil {
				return nil, err
			}
			// A 2xx body can carry a top-level error instead of a completion (OpenRouter sends one when the
			// upstream provider fails after the headers went out); it is classified like the same error in a
			// stream chunk.
			if errObj, ok := jsonMap(val, "error"); ok {
				return nil, classifyChatStreamError(errObj, req.Model, p.dialect == chatDialectOpenRouter)
			}
			// A provider that failed after part of the answer: OpenRouter puts the error on the choice.
			if choices, _ := jsonSlice(val, "choices"); p.dialect == chatDialectOpenRouter && len(choices) > 0 {
				choice, _ := choices[0].(map[string]any)
				if errObj, ok := jsonMap(choice, "error"); ok {
					return nil, classifyChatStreamError(errObj, req.Model, true)
				}
			}
			return parseChatBody(val, req.Model, p.dialect == chatDialectOpenRouter)
		},
		responseUsage,
	)
}

func (c chatCompletionsChat) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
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
	bodyMap, err := buildChatBody(req, true, p.dialect, p.profile.ReasoningField(), p.egress.Options())
	if err != nil {
		return nil, err
	}

	head, err := p.egress.stream(ctx, dispatchStreamCall(req.Model),
		p.chatRequest(req, bodyMap, true),
		func(r errorResponse) *LlmProviderError { return p.classifyError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &chatStreamTranslator{
		isOpenRouter: p.dialect == chatDialectOpenRouter,
		model:        req.Model,
	}
	return p.egress.spawnSSEStream(ctx, head, initial, translator.translate), nil
}

// chatRequest builds the request of a dispatch at each attempt, once it is admitted (spec §6.2.1): its text
// checked, its URL written and its body encoded.
func (p *OpenAIChatProvider) chatRequest(req LlmRequest, body map[string]any, stream bool) func(context.Context) (*http.Request, error) {
	return attemptPost{
		request: req,
		url:     func() (string, error) { return p.endpointURL("chat/completions") },
		encode:  func() ([]byte, error) { return attemptBody(body, "Chat Completions request") },
		headers: func(r *http.Request) error { return p.applyHeaders(r, stream) },
	}.build
}

// openRouterPreferences is the provider object of OpenRouter's request bodies, or nil.
func (p *OpenAIChatProvider) openRouterPreferences() any {
	if preferences := p.egress.Options().OpenRouterProviderPreferences; preferences != nil {
		return wellFormedJSON{preferences}
	}
	return nil
}

func (p *OpenAIChatProvider) embeddingBody(req EmbeddingRequest) (map[string]any, error) {
	switch p.dialect {
	case chatDialectOpenRouter:
		return openAIEmbeddingBody(req, "base64", p.openRouterPreferences())
	case chatDialectAzure, chatDialectGenericCompat:
		return openAIEmbeddingBody(req, "float", nil)
	}
	return nil, NewInternalError(errUnknownChatDialect)
}

func (p *OpenAIChatProvider) Embedder() (Embedder, bool) {
	return &httpEmbedder{
		kind:         p.Kind(),
		egress:       p.egress,
		checkOpen:    p.checkOpen,
		url:          func(string) (string, error) { return p.endpointURL("embeddings") },
		body:         p.embeddingBody,
		applyHeaders: p.applyHeaders,
		textTooLong: func(r errorResponse, model string) *LlmProviderError {
			if p.dialect == chatDialectOpenRouter {
				r.body = withProviderMessage(r.body)
			}
			return openAITextTooLong(r, model)
		},
		classifyError: p.classifyError,
		read: func(raw []byte, req EmbeddingRequest) (*EmbeddingResponse, error) {
			return parseOpenAIEmbeddings(raw, req, p.dialect == chatDialectOpenRouter)
		},
	}, true
}

func (p *OpenAIChatProvider) transcriptionBody(req TranscriptionRequest, audio recording) (callBody, error) {
	switch p.dialect {
	case chatDialectOpenRouter:
		return openRouterTranscriptionBody(req, audio, p.openRouterPreferences())
	case chatDialectAzure, chatDialectGenericCompat:
		return openAITranscriptionBody(req, audio, "language")
	}
	return callBody{}, NewInternalError(errUnknownChatDialect)
}

func (p *OpenAIChatProvider) Transcriber() (Transcriber, bool) {
	return &httpTranscriber{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           func(string) (string, error) { return p.endpointURL("audio/transcriptions") },
		body:          p.transcriptionBody,
		applyHeaders:  p.applyHeaders,
		classifyError: p.classifyError,
		read: func(raw []byte, model string) (*TranscriptionResponse, error) {
			return parseOpenAITranscript(raw, model, p.dialect == chatDialectOpenRouter)
		},
	}, true
}

func (p *OpenAIChatProvider) imageURL(req ImageRequest) (string, error) {
	if p.dialect == chatDialectOpenRouter {
		return p.endpointURL("images")
	}
	if len(req.Images) > 0 {
		return p.endpointURL("images/edits")
	}
	return p.endpointURL("images/generations")
}

func (p *OpenAIChatProvider) imageBody(req ImageRequest) (callBody, error) {
	switch p.dialect {
	case chatDialectOpenRouter:
		return openRouterImageBody(req, p.openRouterPreferences())
	case chatDialectAzure:
		return compatImageBody(req, false)
	case chatDialectGenericCompat:
		return compatImageBody(req, true)
	}
	return callBody{}, NewInternalError(errUnknownChatDialect)
}

func (p *OpenAIChatProvider) ImageGenerator() (ImageGenerator, bool) {
	return &httpImageGenerator{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           p.imageURL,
		body:          p.imageBody,
		applyHeaders:  p.applyHeaders,
		classifyError: classifyImageError(p.classifyError),
		read: func(raw []byte, model string) (*ImageResponse, error) {
			return parseOpenAIImages(raw, model, p.dialect == chatDialectOpenRouter)
		},
	}, true
}

// Decider returns OpenRouter's decision route (spec §7.6, OpenRouter); Chat Completions has none.
func (p *OpenAIChatProvider) Decider() (Decider, bool) {
	switch p.dialect {
	case chatDialectOpenRouter:
		return openRouterDecider{p}, true
	case chatDialectGenericCompat, chatDialectAzure:
	}
	return nil, false
}

// openRouterDecider is what an openrouter provider's Decider gives out: OpenRouter's decision route, which
// speaks the System One protocol, through the provider's connection.
type openRouterDecider struct{ p *OpenAIChatProvider }

// Capabilities is System One's: every question type, with definitions, JSON states and refusals.
func (openRouterDecider) Capabilities() DecisionCapabilities { return systemOneCapabilities() }

func (d openRouterDecider) Decide(ctx context.Context, req DecisionRequest) (*DecisionResponse, error) {
	p := d.p
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := CheckDecisionRequest(req, d.Capabilities()); err != nil {
		return nil, err
	}
	body, err := systemOneBody(req, p.openRouterPreferences())
	if err != nil {
		return nil, err
	}
	return unaryCall(p.egress, ctx, decideCall(req.Model),
		// Built at each attempt, once admitted (spec §6.2.1).
		attemptPost{
			request: req,
			url:     func() (string, error) { return p.endpointURL("decisions") },
			encode:  func() ([]byte, error) { return attemptBody(body, "System One request") },
			headers: func(r *http.Request) error { return p.applyHeaders(r, false) },
		}.build,
		func(r errorResponse) *LlmProviderError {
			if err := overContext(r.status, openRouterErrorMessage(r.body), req.Model); err != nil {
				return err
			}
			return p.classifyError(r, req.Model)
		},
		func(raw []byte) (*DecisionResponse, error) { return parseOpenRouterDecision(req, raw) },
		decideCallUsage,
	)
}

// parseOpenRouterDecision is the answer to req in the body of a 2xx answer from OpenRouter's decision route:
// System One's, with the cost and the receipt in UpstreamRoute as on its chat.
func parseOpenRouterDecision(req DecisionRequest, raw []byte) (*DecisionResponse, error) {
	body, err := readSystemOneBody(raw)
	if err != nil {
		return nil, err
	}
	route, err := parseOpenRouterRoute(body)
	if err != nil {
		return nil, err
	}
	resp, err := readSystemOneDecision(req, body)
	if err != nil {
		return nil, err
	}
	resp.UpstreamRoute = route
	return resp, nil
}

// openRouterErrorMessage is the message of an OpenRouter error body: error.message with the provider's text
// after it, or the body's own text when it has no error.message string.
func openRouterErrorMessage(body []byte) string {
	named := withProviderMessage(body)
	val, _ := decodeJSONMap(named)
	errObj, _ := jsonMap(val, "error")
	if message, ok := jsonString(errObj, "message"); ok {
		return message
	}
	return string(named)
}

func (p *OpenAIChatProvider) SpeechGenerator() (SpeechGenerator, bool) {
	var preferences any
	if p.dialect == chatDialectOpenRouter {
		preferences = p.openRouterPreferences()
	}
	return &httpSpeechGenerator{
		kind:          p.Kind(),
		egress:        p.egress,
		checkOpen:     p.checkOpen,
		url:           func(SpeechRequest) (string, error) { return p.endpointURL("audio/speech") },
		body:          func(req SpeechRequest) (callBody, error) { return openAISpeechBody(req, preferences) },
		applyHeaders:  p.applyHeaders,
		classifyError: p.classifyError,
		read: func(contentType string, raw []byte, req SpeechRequest) (*SpeechResponse, error) {
			return readAudio(contentType, raw, req, p.dialect == chatDialectOpenRouter)
		},
		streamURL:     func(SpeechRequest) (string, error) { return p.endpointURL("audio/speech") },
		streamDecoder: openAIAudioDecoder,
	}, true
}

func (p *OpenAIChatProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return unaryCall(p.egress, ctx, listModelsCall(),
		func(reqCtx context.Context) (*http.Request, error) {
			endpoint, err := p.modelsURL()
			if err != nil {
				return nil, err
			}
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodGet, endpoint, nil)
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyAuthAndVendorHeaders(httpReq); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return p.classifyError(r, "") },
		func(rawBody []byte) ([]ModelInfo, error) {
			return parseOpenAIModelsList(rawBody, p.dialect == chatDialectOpenRouter)
		},
		noUsage[[]ModelInfo],
	)
}

// withProviderMessage returns the error body with the provider's own message after OpenRouter's (spec §7,
// Provider errors), or the body as it came when it states none.
func withProviderMessage(body []byte) []byte {
	val, err := decodeJSONMap(body)
	if err != nil {
		return body
	}
	errObj, _ := jsonMap(val, "error")
	meta, _ := jsonMap(errObj, "metadata")
	message, hasMessage := jsonString(errObj, "message")
	raw, hasRaw := jsonString(meta, "raw")
	if !hasMessage || !hasRaw {
		return body
	}
	text := raw
	if payload, err := decodeJSONMap([]byte(raw)); err == nil {
		inner, _ := jsonMap(payload, "error")
		if nested, ok := jsonString(inner, "message"); ok {
			text = nested
		} else if top, ok := jsonString(payload, "message"); ok {
			text = top
		}
	}
	errObj["message"] = message + ": " + text
	named, err := marshalJSONNoEscape(val)
	if err != nil {
		return body
	}
	return named
}

func classifyOpenRouterError(r errorResponse, model string) *LlmProviderError {
	raw := string(r.body)
	val, _ := decodeJSONMap(r.body)
	errObj, _ := jsonMap(val, "error")
	msg, ok := jsonString(errObj, "message")
	if !ok {
		msg = raw
	}
	meta, _ := jsonMap(errObj, "metadata")
	errorType, _ := jsonString(meta, "error_type")
	if errorType == "context_length_exceeded" {
		return NewContextExceededError(model)
	}

	switch r.status {
	case 402:
		if source, _ := jsonString(meta, "limit_source"); source == "openrouter_in_flight_budget" {
			// The account's other calls hold its budget for now: the credit is not spent (spec §7).
			return NewRateLimitedErrorWithReason(RateLimitReasonRate, r.retryAfterSeconds())
		}
		return NewConfigurationError(msg)
	case 403:
		if meta["reasons"] != nil || errorType == "content_policy_violation" || errorType == "refusal" {
			return NewFilteredError(SafetyCategorySafety{})
		}
		return nil
	case 408:
		return NewTransientError(408, msg)
	default:
		return nil
	}
}

// chatMediaPart is an image or a document as one content part.
func chatMediaPart(block ContentBlock, dialect chatDialect) (map[string]any, error) {
	switch b := block.(type) {
	case ImageBlock:
		url, err := mediaURL(b.Source)
		if err != nil {
			return nil, err
		}
		return map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}}, nil
	case DocumentBlock:
		return chatFilePart(b, dialect)
	case TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable media block %T", block))
}

// chatFilePart is a document as a Chat content part. OpenAI refuses file data without a filename;
// OpenRouter does not need one.
func chatFilePart(b DocumentBlock, dialect chatDialect) (map[string]any, error) {
	url, err := mediaURL(b.Source)
	if err != nil {
		return nil, err
	}
	file := map[string]any{"file_data": url}
	if b.Filename != nil {
		file["filename"] = *b.Filename
	} else {
		switch dialect {
		case chatDialectGenericCompat, chatDialectAzure:
			file["filename"] = defaultDocumentName
		case chatDialectOpenRouter:
		}
	}
	return map[string]any{"type": "file", "file": file}, nil
}

// openRouterTool is a tool OpenRouter runs; no other Chat Completions provider advertises one
// (spec §7). OpenRouter ignores a parameter it does not know, and names the blocked domains of its
// search differently.
func openRouterTool(tool ProviderTool) (map[string]any, error) {
	blockedName := "blocked_domains"
	switch tool.(type) {
	case WebSearchTool:
		blockedName = "excluded_domains"
	case WebFetchTool:
	case CodeExecutionTool, FileSearchTool, MCPTool, ToolSearchTool:
		// Refused pre-flight (spec §2.5 step 5): OpenRouter has none of these here.
		return nil, NewCapabilityUnsupportedError(providerToolCapability(tool))
	}
	parameters := map[string]any{}
	setToolOptions(parameters, tool, blockedName)
	wire := map[string]any{"type": "openrouter:" + tool.ProviderToolKind()}
	if len(parameters) > 0 {
		wire["parameters"] = parameters
	}
	return wire, nil
}

// parseChatAnnotation reads one of the annotations of a message or a delta.
func parseChatAnnotation(annotation map[string]any) (Citation, bool) {
	if ty, _ := jsonString(annotation, "type"); ty != "url_citation" {
		return Citation{}, false
	}
	source, _ := jsonMap(annotation, "url_citation")
	return urlCitation(source)
}

// buildChatBody builds the wire request. reasoningField is the profile's: the message field that takes
// reasoning text back, or nil to send none. OpenRouter's is its own.
func buildChatBody(
	req LlmRequest,
	stream bool,
	dialect chatDialect,
	reasoningField *ReasoningField,
	opts ClientOptions,
) (map[string]any, error) {
	wireMessages, err := chatWireMessages(req.Messages, dialect, reasoningField)
	if err != nil {
		return nil, err
	}
	body := map[string]any{
		"model":    req.Model,
		"messages": wireMessages,
		"stream":   stream,
	}
	switch dialect {
	case chatDialectAzure:
		body["max_completion_tokens"] = req.MaxTokens
	case chatDialectGenericCompat, chatDialectOpenRouter:
		body["max_tokens"] = req.MaxTokens
	}
	if stream {
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	if len(req.Tools) > 0 || len(req.ProviderTools) > 0 {
		tools, err := chatWireTools(req.Tools, req.ProviderTools)
		if err != nil {
			return nil, err
		}
		body["tools"] = tools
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
		body["tool_choice"] = map[string]any{
			"type":     "function",
			"function": map[string]any{"name": tc.Name},
		}
	}
	switch rf := req.ResponseFormat.(type) {
	case nil, ResponseFormatAuto:
	case ResponseFormatJSONSchema:
		body["response_format"] = map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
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
	if req.Sampling.TopK != nil {
		body["top_k"] = *req.Sampling.TopK
	}
	if req.Reasoning != nil {
		switch dialect {
		case chatDialectOpenRouter:
			body["reasoning"] = map[string]any{"effort": string(*req.Reasoning)}
		case chatDialectAzure, chatDialectGenericCompat:
			body["reasoning_effort"] = string(*req.Reasoning)
		}
	}
	if dialect == chatDialectOpenRouter && opts.OpenRouterProviderPreferences != nil {
		body["provider"] = wellFormedJSON{opts.OpenRouterProviderPreferences}
	}
	return withProviderOptions(body, req.ProviderOptions)
}

// chatWireMessages is the messages of a Chat Completions request, one or more per message: a tool
// result is a message of its own.
func chatWireMessages(messages []Message, dialect chatDialect, reasoningField *ReasoningField) ([]any, error) {
	wireMessages := make([]any, 0, len(messages))
	for _, msg := range messages {
		switch msg.Role {
		case RoleSystem:
			system, err := chatSystemMessage(msg)
			if err != nil {
				return nil, err
			}
			wireMessages = append(wireMessages, system)
		case RoleUser:
			user, err := chatUserMessages(msg, dialect)
			if err != nil {
				return nil, err
			}
			wireMessages = append(wireMessages, user...)
		case RoleAssistant:
			assistant, err := chatAssistantMessage(msg, dialect, reasoningField)
			if err != nil {
				return nil, err
			}
			wireMessages = append(wireMessages, assistant)
		}
	}
	return wireMessages, nil
}

// chatSystemMessage is a system message: its text blocks joined.
func chatSystemMessage(msg Message) (map[string]any, error) {
	var text strings.Builder
	for _, block := range msg.Content {
		switch b := block.(type) {
		case TextBlock:
			text.WriteString(b.Text)
			continue
		case ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
			return nil, NewInternalError("system message may contain only text content blocks")
		}
		return nil, NewInternalError(fmt.Sprintf("unreachable content block %T", block))
	}
	return map[string]any{
		"role":    "system",
		"content": text.String(),
	}, nil
}

// chatUserMessages is a user message: a tool message per tool result, in order, then the user
// message itself, as parts when it holds media, else as its joined text, and left out when it has
// none.
func chatUserMessages(msg Message, dialect chatDialect) ([]any, error) {
	var wireMessages []any
	var textParts strings.Builder
	var parts []any
	hasMedia := false
	for _, block := range msg.Content {
		switch b := block.(type) {
		case ToolResultBlock:
			content, err := toolResultOutput(b, "text", func(item ContentBlock) (map[string]any, error) {
				return chatMediaPart(item, dialect)
			})
			if err != nil {
				return nil, err
			}
			wireMessages = append(wireMessages, map[string]any{
				"role":         "tool",
				"tool_call_id": b.ToolUseID,
				"content":      content,
			})
			continue
		case TextBlock:
			textParts.WriteString(b.Text)
			parts = append(parts, map[string]any{"type": "text", "text": b.Text})
			continue
		case ImageBlock, DocumentBlock:
			part, err := chatMediaPart(block, dialect)
			if err != nil {
				return nil, err
			}
			hasMedia = true
			parts = append(parts, part)
			continue
		case ToolUseBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
			return nil, NewInternalError("user message may contain only text, image, document or tool_result blocks")
		}
		return nil, NewInternalError(fmt.Sprintf("unreachable content block %T", block))
	}
	if hasMedia {
		wireMessages = append(wireMessages, map[string]any{
			"role":    "user",
			"content": parts,
		})
	} else if textParts.Len() > 0 {
		wireMessages = append(wireMessages, map[string]any{
			"role":    "user",
			"content": textParts.String(),
		})
	}
	return wireMessages, nil
}

// chatAssistantMessage is an assistant message: its text, its tool calls, and its reasoning where
// the dialect takes it back.
func chatAssistantMessage(msg Message, dialect chatDialect, reasoningField *ReasoningField) (map[string]any, error) {
	var textParts strings.Builder
	var toolCalls []any
	var reasoning strings.Builder
	var details []any
	for _, block := range msg.Content {
		switch b := block.(type) {
		case TextBlock:
			textParts.WriteString(b.Text)
			continue
		case ToolUseBlock:
			args, err := openAIToolCallArguments(b.Input)
			if err != nil {
				return nil, err
			}
			toolCalls = append(toolCalls, map[string]any{
				"id":   b.ID,
				"type": "function",
				"function": map[string]any{
					"name":      b.Name,
					"arguments": args,
				},
			})
			continue
		case ThinkingBlock:
			// Never into the visible content. What another provider signed or encrypted is left out.
			switch {
			case b.Encrypted != nil && b.Provider == ProviderKindOpenRouter:
				details = append(details, parseReasoningDetails(*b.Encrypted)...)
			case b.Encrypted == nil && b.Signature == nil:
				reasoning.WriteString(b.Text)
			}
			continue
		case RedactedThinkingBlock, ProviderToolBlock:
			// Chat Completions has no block of its own for a provider's tools.
			continue
		case ImageBlock, DocumentBlock, ToolResultBlock:
			return nil, NewInternalError("assistant message cannot contain image, document or tool_result blocks")
		}
		return nil, NewInternalError(fmt.Sprintf("unreachable content block %T", block))
	}
	obj := map[string]any{"role": "assistant"}
	if textParts.Len() > 0 || len(toolCalls) == 0 {
		obj["content"] = textParts.String()
	}
	if len(toolCalls) > 0 {
		obj["tool_calls"] = toolCalls
	}
	chatAssistantReasoning(obj, dialect, reasoningField, reasoning.String(), details)
	return obj, nil
}

// chatAssistantReasoning puts an assistant message's reasoning where the dialect takes it back:
// OpenRouter's reasoning_details, else its reasoning text; elsewhere the text, in the configured
// field only.
func chatAssistantReasoning(obj map[string]any, dialect chatDialect, reasoningField *ReasoningField, reasoning string, details []any) {
	switch dialect {
	case chatDialectOpenRouter:
		if len(details) > 0 {
			obj["reasoning_details"] = details
		} else if reasoning != "" {
			obj["reasoning"] = reasoning
		}
	case chatDialectGenericCompat, chatDialectAzure:
		if reasoningField != nil && reasoning != "" {
			obj[string(*reasoningField)] = reasoning
		}
	}
}

// openAIToolCallArguments is a tool call's input as the arguments string OpenAI takes back: no
// input is an empty object.
func openAIToolCallArguments(input map[string]any) (string, error) {
	if input == nil {
		input = map[string]any{}
	}
	args, err := jsonInString(input)
	if err != nil {
		return "", NewInternalError(fmt.Sprintf("serialize tool args: %v", err))
	}
	return string(args), nil
}

// chatWireTools is the tools of a Chat Completions request: the functions, then the provider's
// tools.
func chatWireTools(functions []ToolDefinition, providerTools []ProviderTool) ([]any, error) {
	tools := make([]any, 0, len(functions)+len(providerTools))
	for _, t := range functions {
		tools = append(tools, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.InputSchema,
				"strict":      strictTool(t),
			},
		})
	}
	for _, t := range providerTools {
		wire, err := openRouterTool(t)
		if err != nil {
			return nil, err
		}
		tools = append(tools, wire)
	}
	return tools, nil
}

// parseReasoningDetails returns OpenRouter's reasoning_details items as this adapter put them in a
// thinking block's encrypted value, or nil for another vendor's value. Numbers stay json.Number, so
// they go back as they are written.
func parseReasoningDetails(encrypted string) []any {
	if !rawJSONWellFormed([]byte(encrypted)) {
		return nil
	}
	dec := json.NewDecoder(strings.NewReader(encrypted))
	dec.UseNumber()
	var items []any
	if err := dec.Decode(&items); err != nil {
		return nil
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil
	}
	for _, item := range items {
		if _, ok := item.(map[string]any); !ok {
			return nil
		}
	}
	if checkFiniteNumbers(items) != nil {
		return nil
	}
	return items
}

// chatReasoningText is the reasoning text of a message or a delta: reasoning_content (DeepSeek), or
// else reasoning (OpenRouter, vLLM). It is empty when there is none.
func chatReasoningText(obj map[string]any) string {
	if text, _ := jsonString(obj, "reasoning_content"); text != "" {
		return text
	}
	text, _ := jsonString(obj, "reasoning")
	return text
}

// reasoningDetailItems returns the reasoning_details objects of a message or a delta as they came.
func reasoningDetailItems(obj map[string]any) []map[string]any {
	details, _ := jsonSlice(obj, "reasoning_details")
	items := make([]map[string]any, 0, len(details))
	for _, raw := range details {
		if item, ok := raw.(map[string]any); ok {
			items = append(items, item)
		}
	}
	return items
}

// reasoningDetails collects OpenRouter's reasoning_details (spec §7). It takes over the decoded
// items it is given.
type reasoningDetails struct {
	items []map[string]any
}

// addDelta collects the items of one delta: the pieces of one item are joined, and every other item
// and field is kept as it came.
func (d *reasoningDetails) addDelta(delta map[string]any) {
	for _, item := range reasoningDetailItems(delta) {
		textKey := ""
		switch ty, _ := jsonString(item, "type"); ty {
		case "reasoning.text":
			textKey = "text"
		case "reasoning.summary":
			textKey = "summary"
		}
		if textKey != "" && len(d.items) > 0 {
			last := d.items[len(d.items)-1]
			if sameField(last, item, "type") && sameField(last, item, "index") {
				joinReasoningDetail(last, item, textKey)
				continue
			}
		}
		d.items = append(d.items, item)
	}
}

// joinReasoningDetail continues an item with the next piece of it. A joined text is held as a
// *strings.Builder until take, so a long one is not copied again for every delta.
func joinReasoningDetail(item, piece map[string]any, textKey string) {
	for key, value := range piece {
		if value == nil {
			continue
		}
		if more, ok := value.(string); ok && key == textKey {
			switch text := item[key].(type) {
			case *strings.Builder:
				text.WriteString(more)
				continue
			case string:
				joined := new(strings.Builder)
				joined.WriteString(text)
				joined.WriteString(more)
				item[key] = joined
				continue
			}
		}
		item[key] = value
	}
}

// take returns the opaque value that replays the collected items and empties the collector; ok is
// false when there are none.
func (d *reasoningDetails) take() (encrypted string, ok bool, err error) {
	if len(d.items) == 0 {
		return "", false, nil
	}
	items := make([]any, 0, len(d.items))
	for _, item := range d.items {
		for key, value := range item {
			if text, ok := value.(*strings.Builder); ok {
				item[key] = text.String()
			}
		}
		items = append(items, item)
	}
	encrypted, err = JcsCanonicalize(items)
	*d = reasoningDetails{}
	return encrypted, err == nil, err
}

// sameField reports whether both objects have the same value for key, or neither has the key.
func sameField(a, b map[string]any, key string) bool {
	va, inA := a[key]
	vb, inB := b[key]
	return inA == inB && reflect.DeepEqual(va, vb)
}

func parseChatUsage(usageVal map[string]any) TokenUsage {
	if usageVal == nil {
		return TokenUsage{}
	}
	inputTokens, _ := jsonTokenCount(usageVal, "prompt_tokens")
	outputTokens, _ := jsonTokenCount(usageVal, "completion_tokens")
	var cachedTokens uint64
	if details, ok := jsonMap(usageVal, "prompt_tokens_details"); ok {
		cachedTokens, _ = jsonTokenCount(details, "cached_tokens")
	}
	var webSearches *uint64
	if calls, ok := jsonMap(usageVal, "server_tool_use_details"); ok {
		webSearches = publishedLimit(calls, "web_search_requests")
	}
	return TokenUsage{
		InputTokens:       inputTokens,
		OutputTokens:      outputTokens,
		CachedTokens:      cachedTokens,
		WebSearchRequests: webSearches,
	}
}

func parseOpenRouterRoute(val map[string]any) (*UpstreamRoute, error) {
	var settledCost *string
	if usage, ok := jsonMap(val, "usage"); ok {
		if cost, exists := usage["cost"]; exists && cost != nil {
			switch c := cost.(type) {
			case string:
				if c != "" {
					s := c
					settledCost = &s
				}
			case json.Number:
				f, err := c.Float64()
				if err != nil {
					return nil, NewParseError("OpenRouter usage.cost is not a finite number")
				}
				s := strconv.FormatFloat(f, 'f', -1, 64)
				settledCost = &s
			case float64:
				s := strconv.FormatFloat(c, 'f', -1, 64)
				settledCost = &s
			}
		}
	}
	var receipt *string
	if id, ok := jsonString(val, "id"); ok && id != "" {
		s := id
		receipt = &s
	}
	if settledCost == nil && receipt == nil {
		return nil, nil
	}
	return &UpstreamRoute{
		SettledCostUSD:  settledCost,
		ProviderReceipt: receipt,
	}, nil
}

// endsMidCall reports whether an answer with this finish reason may stop in the middle of a tool call:
// at the token limit, or where a content filter cut it (spec §7).
func endsMidCall(finishReason string) bool {
	return finishReason == "length" || finishReason == "content_filter"
}

func mapChatFinishReason(raw string) FinishReason {
	switch raw {
	case "", "stop":
		return FinishReasonEndTurn{}
	case "length":
		return FinishReasonMaxTokens{}
	case "tool_calls", "function_call":
		return FinishReasonToolUse{}
	case "content_filter":
		return FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	default:
		return FinishReasonFiltered{Reason: SafetyCategoryOther{Reason: raw}}
	}
}

func parseChatBody(val map[string]any, fallbackModel string, isOpenRouter bool) (*LlmResponse, error) {
	if _, ok := jsonSlice(val, "choices"); !ok {
		return nil, noAnswer("Chat Completions", "choices")
	}
	firstChoice := chatFirstChoice(val)
	frRaw, _ := jsonString(firstChoice, "finish_reason")

	content := []ContentBlock{}
	sawRefusal := false
	sawToolCall := false
	if msg, ok := jsonMap(firstChoice, "message"); ok {
		var err error
		content, sawRefusal, sawToolCall, err = parseChatMessage(msg, frRaw, isOpenRouter)
		if err != nil {
			return nil, err
		}
	}

	var finishReason FinishReason
	if sawRefusal {
		finishReason = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	} else {
		finishReason = mapChatFinishReason(frRaw)
	}
	// As the stream aggregator does (spec §4.2): only end_turn becomes tool_use.
	if _, endTurn := finishReason.(FinishReasonEndTurn); endTurn && sawToolCall {
		finishReason = FinishReasonToolUse{}
	}

	modelID, ok := jsonString(val, "model")
	if !ok || modelID == "" {
		modelID = fallbackModel
	}
	usageMap, _ := jsonMap(val, "usage")

	var route *UpstreamRoute
	if isOpenRouter {
		var err error
		if route, err = parseOpenRouterRoute(val); err != nil {
			return nil, err
		}
	}

	return &LlmResponse{
		Content:       content,
		FinishReason:  finishReason,
		Usage:         parseChatUsage(usageMap),
		ModelID:       modelID,
		UpstreamRoute: route,
	}, nil
}

// chatFirstChoice is the first of an answer's or a chunk's choices, or nil when it has none.
func chatFirstChoice(val map[string]any) map[string]any {
	choices, _ := jsonSlice(val, "choices")
	if len(choices) == 0 {
		return nil
	}
	choice, _ := choices[0].(map[string]any)
	return choice
}

// isNamedChatCall reports whether an entry of tool_calls names a tool: one that does not is no call (spec §7).
func isNamedChatCall(rawTC any) bool {
	tc, _ := rawTC.(map[string]any)
	fn, _ := jsonMap(tc, "function")
	return nonEmptyString(fn, "name") != nil
}

// parseChatMessage is the content of an answer's message: its reasoning, then a refusal, or else its
// text and tool calls, then OpenRouter's reasoning_details. refused and called say whether it held a
// refusal or a tool call that was not cut off.
func parseChatMessage(msg map[string]any, frRaw string, isOpenRouter bool) (content []ContentBlock, refused, called bool, err error) {
	content = []ContentBlock{}
	if text := chatReasoningText(msg); text != "" {
		content = append(content, ThinkingBlock{Text: text})
	}
	if refusal, ok := jsonString(msg, "refusal"); ok && refusal != "" {
		refused = true
		content = append(content, TextBlock{Text: refusal})
	}
	if text, ok := jsonString(msg, "content"); ok && text != "" {
		content = append(content, TextBlock{
			Text:      text,
			Citations: citationsIn(msg, "annotations", parseChatAnnotation),
		})
	}
	calls, err := parseChatToolCalls(msg, frRaw)
	if err != nil {
		return nil, false, false, err
	}
	called = len(calls) > 0
	content = append(content, calls...)
	if isOpenRouter {
		details := reasoningDetails{items: reasoningDetailItems(msg)}
		encrypted, ok, err := details.take()
		if err != nil {
			return nil, false, false, err
		}
		if ok {
			toolCalls, _ := jsonSlice(msg, "tool_calls")
			content = appendEncryptedReasoning(content, encrypted, slices.ContainsFunc(toolCalls, isNamedChatCall))
		}
	}
	return content, refused, called, nil
}

// mintedChatCallID is the id of a call the server gave none (spec §7).
func mintedChatCallID() string {
	return "chat-call:" + mintUUIDv7()
}

// parseChatToolCalls is the tool calls of an answer's message, without a last call cut off.
func parseChatToolCalls(msg map[string]any, frRaw string) ([]ContentBlock, error) {
	tcs, _ := jsonSlice(msg, "tool_calls")
	var calls []ContentBlock
	for i, rawTC := range tcs {
		tc, ok := rawTC.(map[string]any)
		if !ok {
			continue
		}
		// Only the last call can be cut off (spec §7).
		cutOff := endsMidCall(frRaw) && i == len(tcs)-1
		id, _ := jsonString(tc, "id")
		fn, _ := jsonMap(tc, "function")
		name, _ := jsonString(fn, "name")
		argsStr, err := toolArguments(fn, "arguments")
		if err != nil {
			return nil, err
		}
		if name == "" {
			if argsStr != "" {
				return nil, noOpenCall()
			}
			continue
		}
		input, kept, err := chatToolCallInput(argsStr, cutOff)
		if err != nil {
			return nil, err
		}
		if !kept {
			continue
		}
		if id == "" {
			id = mintedChatCallID()
		}
		calls = append(calls, ToolUseBlock{
			ID:    id,
			Name:  name,
			Input: input,
		})
	}
	return calls, nil
}

// chatToolCallInput is a tool call's input from its arguments: empty arguments, and null when the
// call was not cut off, are no arguments (spec §7). A cut-off call whose arguments are empty or not
// an object is left out (false); a call that was not cut off must have an object.
func chatToolCallInput(argsStr string, cutOff bool) (map[string]any, bool, error) {
	if argsStr == "" {
		return map[string]any{}, !cutOff, nil
	}
	if strings.Trim(argsStr, " \t\r\n") == "null" && !cutOff {
		return map[string]any{}, true, nil
	}
	input, err := decodeJSONMap([]byte(argsStr))
	if err != nil {
		if cutOff {
			return nil, false, nil
		}
		return nil, false, NewParseError("Chat Completions tool arguments must be a JSON object")
	}
	return input, true, nil
}

// appendEncryptedReasoning puts an encrypted value last in content as the stream aggregator does: on
// the thinking block it directly follows, otherwise in a block of its own. A tool call ends the
// thinking block even when it was left out of content as truncated, so called says whether the
// message had any.
func appendEncryptedReasoning(content []ContentBlock, encrypted string, called bool) []ContentBlock {
	if last := len(content) - 1; !called && last >= 0 {
		if thinking, ok := content[last].(ThinkingBlock); ok {
			thinking.Encrypted, thinking.Provider = &encrypted, ProviderKindOpenRouter
			content[last] = thinking
			return content
		}
	}
	return append(content, ThinkingBlock{Encrypted: &encrypted, Provider: ProviderKindOpenRouter})
}

// classifyChatStreamError is the error an error object after a 2xx head gives, of a unary answer or a
// stream (spec §7). A code that is no error status counts as absent.
func classifyChatStreamError(errObj map[string]any, model string, isOpenRouter bool) *LlmProviderError {
	rawBytes := errorBody(errObj)
	status := 400
	if codeNum, ok := jsonUint64(errObj, "code"); ok && codeNum >= 400 && codeNum <= 599 {
		status = int(codeNum)
	}
	if isOpenRouter {
		rawBytes = withProviderMessage(rawBytes)
		if err := classifyOpenRouterError(errorResponse{status: status, body: rawBytes}, model); err != nil {
			return err
		}
	}
	classified, msg, ok := parseOpenAIError(status, rawBytes, model)
	if ok {
		return classified
	}
	ty, _ := jsonString(errObj, "type")
	code, _ := jsonString(errObj, "code")
	quota := !isOpenRouter && isOpenAIQuotaCode(code)
	if quota || code == "rate_limit_exceeded" || ty == "rate_limit_error" || status == 429 {
		return NewRateLimitedErrorWithReason(quotaOrRate(quota), nil)
	}
	// The detail names the error's code, or else its type; the status is a field of its own.
	detail := msg
	if code == "" && ty != "" {
		detail = fmt.Sprintf("%s: %s", ty, msg)
	}
	if status >= 500 {
		return NewTransientError(uint16(status), detail)
	}
	if serverSide := openAITransientStatus(code, ty); serverSide != 0 {
		return NewTransientError(serverSide, detail)
	}
	return NewStatusError(uint16(status), msg)
}

type chatStreamTranslator struct {
	isOpenRouter  bool
	model         string
	hasOpenTool   bool
	openToolIndex uint64
	openToolID    string
	openToolArgs  strings.Builder
	// earlyIDs holds the last id of each call that has no name yet, by index.
	earlyIDs         map[uint64]string
	sawRefusal       bool
	finishEmitted    bool
	reasoningDetails reasoningDetails
	// blocks keeps apart the refusal (0) and the content (1) of the message.
	blocks streamBlocks
	// usage holds the counts of usage so far.
	usage map[string]any
}

// appendReasoningDetails appends the collected reasoning_details, once the answer's last block has
// ended.
func (t *chatStreamTranslator) appendReasoningDetails(chunks []StreamingChunk) ([]StreamingChunk, error) {
	encrypted, ok, err := t.reasoningDetails.take()
	if err != nil {
		return nil, err
	}
	if ok {
		chunks = append(chunks, ThinkingEncryptedChunk{Provider: ProviderKindOpenRouter, Encrypted: encrypted})
	}
	return chunks, nil
}

func (t *chatStreamTranslator) translate(ev SSEEvent) ([]StreamingChunk, error) {
	data := strings.TrimSpace(ev.Data)
	if data == "" {
		return nil, nil
	}
	if data == "[DONE]" {
		return t.translateDone()
	}

	val, err := decodeJSONMap([]byte(data))
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Chat SSE JSON: %v", err))
	}

	if errObj, ok := jsonMap(val, "error"); ok {
		return nil, classifyChatStreamError(errObj, t.model, t.isOpenRouter)
	}

	var chunks []StreamingChunk
	if m, ok := jsonString(val, "model"); ok && m != "" {
		chunks = append(chunks, ModelIDChunk{Model: m})
	}
	if t.isOpenRouter {
		route, err := parseOpenRouterRoute(val)
		if err != nil {
			return nil, err
		}
		if route != nil {
			chunks = append(chunks, UpstreamRouteChunk{Route: *route})
		}
	}

	if choice := chatFirstChoice(val); choice != nil {
		if chunks, err = t.translateChoice(chunks, choice); err != nil {
			return nil, err
		}
	}

	if uMap, ok := jsonMap(val, "usage"); ok {
		t.usage = mergeCounts(t.usage, uMap)
		u := parseChatUsage(t.usage)
		chunks = append(chunks, MessageDeltaChunk{Usage: &u})
	}

	return chunks, nil
}

// translateDone ends the stream at [DONE]: it ends the tool call still open, adds the collected
// reasoning_details, and the finish reason when no choice gave one.
func (t *chatStreamTranslator) translateDone() ([]StreamingChunk, error) {
	var chunks []StreamingChunk
	if _, open := t.takeOpenTool(); open {
		chunks = append(chunks, ToolUseStopChunk{})
	}
	chunks, err := t.appendReasoningDetails(chunks)
	if err != nil {
		return nil, err
	}
	if !t.finishEmitted {
		t.finishEmitted = true
		var fr FinishReason = FinishReasonEndTurn{}
		if t.sawRefusal {
			fr = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
		}
		chunks = append(chunks, MessageDeltaChunk{FinishReason: fr})
	}
	return chunks, nil
}

// translateChoice translates a chunk's first choice: its delta, then its finish reason.
func (t *chatStreamTranslator) translateChoice(chunks []StreamingChunk, choice map[string]any) ([]StreamingChunk, error) {
	if delta, ok := jsonMap(choice, "delta"); ok {
		var err error
		if chunks, err = t.translateDelta(chunks, delta); err != nil {
			return nil, err
		}
	}
	frStr, ok := jsonString(choice, "finish_reason")
	if !ok || frStr == "" {
		return chunks, nil
	}
	return t.translateFinish(chunks, frStr)
}

// translateDelta translates a choice's delta: reasoning, a refusal, text, citations and tool calls.
func (t *chatStreamTranslator) translateDelta(chunks []StreamingChunk, delta map[string]any) ([]StreamingChunk, error) {
	if text := chatReasoningText(delta); text != "" {
		chunks = append(chunks, ThinkingDeltaChunk{Text: text})
	}
	if t.isOpenRouter && !t.finishEmitted {
		t.reasoningDetails.addDelta(delta)
	}
	if refusal, ok := jsonString(delta, "refusal"); ok && refusal != "" {
		t.sawRefusal = true
		chunks = t.blocks.push(chunks, textBlockKey{0}, refusal)
	}
	if text, ok := jsonString(delta, "content"); ok && text != "" {
		chunks = t.blocks.push(chunks, textBlockKey{1}, text)
	}
	for _, citation := range citationsIn(delta, "annotations", parseChatAnnotation) {
		chunks = append(chunks, CitationChunk{Citation: citation})
	}
	tcs, _ := jsonSlice(delta, "tool_calls")
	for _, rawTC := range tcs {
		if tc, ok := rawTC.(map[string]any); ok {
			var err error
			if chunks, err = t.translateToolCallDelta(chunks, tc); err != nil {
				return nil, err
			}
		}
	}
	return t.blocks.after(chunks, 0), nil
}

// translateToolCallDelta translates one tool call of a delta: a name with a new index or id starts a
// call, ending the one still open, with the last id its index had; the open call's arguments go on.
func (t *chatStreamTranslator) translateToolCallDelta(
	chunks []StreamingChunk, tc map[string]any,
) ([]StreamingChunk, error) {
	idx, _ := jsonUint64(tc, "index")
	id, _ := jsonString(tc, "id")
	fn, _ := jsonMap(tc, "function")
	name, _ := jsonString(fn, "name")

	sameOpenTool := t.hasOpenTool && t.openToolIndex == idx && (id == "" || id == t.openToolID)
	if !sameOpenTool && name != "" {
		if t.hasOpenTool {
			chunks = append(chunks, ToolUseStopChunk{})
		}
		toolID := id
		if toolID == "" {
			toolID = t.earlyIDs[idx]
		}
		if toolID == "" {
			toolID = mintedChatCallID()
		}
		delete(t.earlyIDs, idx)
		t.hasOpenTool = true
		t.openToolIndex = idx
		t.openToolID = toolID
		t.openToolArgs.Reset()
		chunks = append(chunks, ToolUseStartChunk{ID: toolID, Name: name})
	}
	args, err := toolArguments(fn, "arguments")
	if err != nil {
		return nil, err
	}
	if !t.hasOpenTool || t.openToolIndex != idx {
		if args != "" {
			return nil, noOpenCall()
		}
		if id != "" {
			if t.earlyIDs == nil {
				t.earlyIDs = map[uint64]string{}
			}
			t.earlyIDs[idx] = id
		}
		return chunks, nil
	}
	if args != "" {
		t.openToolArgs.WriteString(args)
		chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: args})
	}
	return chunks, nil
}

// translateFinish translates a choice's finish reason: it ends the tool call still open, adds the
// collected reasoning_details, then the finish reason.
func (t *chatStreamTranslator) translateFinish(chunks []StreamingChunk, frStr string) ([]StreamingChunk, error) {
	if args, open := t.takeOpenTool(); open && chatOpenToolEnds(frStr, args) {
		chunks = append(chunks, ToolUseStopChunk{})
	}
	chunks, err := t.appendReasoningDetails(chunks)
	if err != nil {
		return nil, err
	}
	t.finishEmitted = true
	fr := mapChatFinishReason(frStr)
	if t.sawRefusal {
		fr = FinishReasonFiltered{Reason: SafetyCategorySafety{}}
	}
	return append(chunks, MessageDeltaChunk{FinishReason: fr}), nil
}

// takeOpenTool closes the tool call still open and returns its joined arguments; false when none is
// open.
func (t *chatStreamTranslator) takeOpenTool() (string, bool) {
	if !t.hasOpenTool {
		return "", false
	}
	t.hasOpenTool = false
	t.openToolID = ""
	args := t.openToolArgs.String()
	t.openToolArgs.Reset()
	return args, true
}

// chatOpenToolEnds reports whether the tool call still open at a finish reason ends: always, unless
// the answer may stop in the middle of a call (spec §7); then only when its arguments are a whole
// JSON object, else the aggregator discards it.
func chatOpenToolEnds(finishReason, args string) bool {
	if !endsMidCall(finishReason) {
		return true
	}
	if args == "" {
		return false
	}
	_, err := decodeJSONMap([]byte(args))
	return err == nil
}

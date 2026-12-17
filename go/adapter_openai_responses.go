package llmclient

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"slices"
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

	authHeader := make([]byte, 0, len("Bearer ")+len(keyBytes))
	authHeader = append(authHeader, "Bearer "...)
	authHeader = append(authHeader, keyBytes...)

	caps := options.CapabilitiesOverride.Clone()
	if caps == nil {
		caps = NewCapabilitySet(
			CapabilityBasicCompletion,
			CapabilityStreaming,
			CapabilityToolUse,
			CapabilityStructuredOutputs,
			CapabilityMultiTurnReasoning,
			CapabilityPromptCaching,
		)
	}

	return &OpenAIResponsesProvider{
		profile:      profile,
		authMode:     cred.AuthMode(),
		authHeader:   newSecretBytes(authHeader),
		egress:       newHTTPEgress(options),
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
func (p *OpenAIResponsesProvider) CapabilitiesFor(_ string) CapabilitySet {
	return p.capabilities.Clone()
}
func (p *OpenAIResponsesProvider) MinOutputTokens() uint32 { return 16 }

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

func (p *OpenAIResponsesProvider) checkOpen(ctx context.Context) error {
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

func (p *OpenAIResponsesProvider) authHeaderString() (string, error) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.closed || p.authHeader == nil {
		return "", NewConfigurationError("provider has been closed")
	}
	return string(p.authHeader.b), nil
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
	bodyBytes, err := marshalJSONNoEscape(bodyMap)
	if err != nil {
		return nil, NewInternalError(fmt.Sprintf("marshal Responses request: %v", err))
	}
	url := p.endpointURL()

	status, headers, rawBody, err := p.egress.sendUnaryWithRetry(ctx, func(reqCtx context.Context) (*http.Request, error) {
		authVal, err := p.authHeaderString()
		if err != nil {
			return nil, err
		}
		httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
		}
		httpReq.Header.Set("Authorization", authVal)
		httpReq.Header.Set("Content-Type", "application/json")
		return httpReq, nil
	})
	if err != nil {
		return nil, err
	}

	if status < 200 || status >= 300 {
		if classified, msg, ok := parseOpenAIError(status, rawBody, req.Model); ok {
			return nil, classified
		} else {
			return nil, classifyGenericStatus(status, headers, msg, p.egress.Options().MaxRetryAfter)
		}
	}

	val, err := decodeJSONMap(rawBody)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid Responses JSON: %v", err))
	}
	return parseResponsesBody(val, req.Model)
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
	bodyBytes, err := marshalJSONNoEscape(bodyMap)
	if err != nil {
		return nil, NewInternalError(fmt.Sprintf("marshal Responses stream request: %v", err))
	}
	url := p.endpointURL()

	resp, cancelReq, err := p.egress.sendStreamWithRetry(ctx, func(reqCtx context.Context) (*http.Request, error) {
		authVal, err := p.authHeaderString()
		if err != nil {
			return nil, err
		}
		httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(bodyBytes))
		if err != nil {
			return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
		}
		httpReq.Header.Set("Authorization", authVal)
		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("Accept", "text/event-stream")
		return httpReq, nil
	})
	if err != nil {
		return nil, err
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		headers := resp.Header.Clone()
		rawBody, readErr := p.egress.readErrorBody(ctx, resp, cancelReq)
		if readErr != nil {
			return nil, readErr
		}
		if classified, msg, ok := parseOpenAIError(resp.StatusCode, rawBody, req.Model); ok {
			return nil, classified
		} else {
			return nil, classifyGenericStatus(resp.StatusCode, headers, msg, p.egress.Options().MaxRetryAfter)
		}
	}

	initial := []StreamingChunk{ModelIDChunk{Model: req.Model}}
	translator := &responsesStreamTranslator{
		model:        req.Model,
		openItems:    make(map[uint64]string),
		pendingCalls: make(map[uint64]*pendingCall),
	}
	return p.egress.spawnSSEStream(ctx, resp, cancelReq, initial, translator.translate), nil
}

func (p *OpenAIResponsesProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	endpoint := p.modelsURL()
	status, headers, rawBody, err := p.egress.sendUnaryWithRetry(ctx, func(reqCtx context.Context) (*http.Request, error) {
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
	})
	if err != nil {
		return nil, err
	}
	if status < 200 || status >= 300 {
		if classified, msg, ok := parseOpenAIError(status, rawBody, ""); ok {
			return nil, classified
		} else {
			return nil, classifyGenericStatus(status, headers, msg, p.egress.Options().MaxRetryAfter)
		}
	}
	return parseOpenAIModelsList(p, rawBody, false)
}

func buildResponsesBody(req LlmRequest, stream bool) (map[string]any, error) {
	instructions, err := extractSingleSystemText(req.Messages)
	if err != nil {
		return nil, err
	}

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
			case ToolUseBlock:
				flushParts()
				inp := b.Input
				if inp == nil {
					inp = map[string]any{}
				}
				argsBytes, err := marshalJSONNoEscape(inp)
				if err != nil {
					return nil, NewInternalError(fmt.Sprintf("serialize tool args: %v", err))
				}
				inputItems = append(inputItems, map[string]any{
					"type":      "function_call",
					"call_id":   b.ID,
					"name":      b.Name,
					"arguments": string(argsBytes),
				})
			case ToolResultBlock:
				flushParts()
				wireOut := b.Output
				if b.IsError {
					wrapped, err := marshalJSONNoEscape(map[string]any{"error": b.Output})
					if err != nil {
						return nil, NewInternalError(fmt.Sprintf("serialize tool error: %v", err))
					}
					wireOut = string(wrapped)
				}
				inputItems = append(inputItems, map[string]any{
					"type":    "function_call_output",
					"call_id": b.ToolUseID,
					"output":  wireOut,
				})
			case ThinkingBlock:
				flushParts()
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
	if len(req.Tools) > 0 {
		tools := make([]any, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, map[string]any{
				"type":        "function",
				"name":        t.Name,
				"description": t.Description,
				"parameters":  t.InputSchema,
				"strict":      IsStrictConformant(t.InputSchema),
			})
		}
		body["tools"] = tools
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
	return body, nil
}

func parseResponsesUsage(usageVal map[string]any) TokenUsage {
	if usageVal == nil {
		return TokenUsage{}
	}
	// OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count!
	inputTokens, _ := jsonUint64(usageVal, "input_tokens")
	outputTokens, _ := jsonUint64(usageVal, "output_tokens")
	var cachedTokens uint64
	if details, ok := jsonMap(usageVal, "input_tokens_details"); ok {
		cachedTokens, _ = jsonUint64(details, "cached_tokens")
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
	statusStr, _ := jsonString(val, "status")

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
								content = append(content, TextBlock{Text: t})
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
				if itemStatus, _ := jsonString(item, "status"); itemStatus == "incomplete" {
					continue
				}
				id, ok := jsonString(item, "call_id")
				if !ok || id == "" {
					id, _ = jsonString(item, "id")
				}
				name, _ := jsonString(item, "name")
				argsStr, _ := jsonString(item, "arguments")
				var input map[string]any
				if argsStr == "" {
					if statusStr == "incomplete" {
						continue
					}
					input = map[string]any{}
				} else {
					m, err := decodeJSONMap([]byte(argsStr))
					if err != nil {
						if statusStr == "incomplete" {
							continue
						}
						return nil, NewParseError(fmt.Sprintf("invalid OpenAI function_call arguments JSON: %v", err))
					}
					input = m
				}
				sawToolCall = true
				content = append(content, ToolUseBlock{
					ID:    id,
					Name:  name,
					Input: input,
				})
			case "refusal":
				sawRefusal = true
				if t, ok := jsonString(item, "refusal"); ok && t != "" {
					content = append(content, TextBlock{Text: t})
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

func classifyResponsesStreamError(val map[string]any, model string) *LlmProviderError {
	errObj := val
	if nested, ok := jsonMap(val, "error"); ok {
		errObj = nested
	}
	code, _ := jsonString(errObj, "code")
	ty, _ := jsonString(errObj, "type")
	if ty == "error" {
		// The event's own type, not an error type.
		ty = ""
	}
	msg, _ := jsonString(errObj, "message")
	if msg == "" {
		msg = "upstream stream error"
	}
	if isOpenAIContextOverflow(code, ty, msg) {
		return NewContextExceededError(model, nil, nil)
	}
	if code == "rate_limit_exceeded" || ty == "rate_limit_error" {
		return NewRateLimitedError(nil)
	}
	if ty == "server_error" || code == "server_error" {
		return NewTransientError(500, fmt.Sprintf("500: %s", msg))
	}
	if code != "" {
		return NewStatusError(400, fmt.Sprintf("%s: %s", code, msg))
	}
	return NewStatusError(400, msg)
}

type responsesStreamTranslator struct {
	model     string
	openItems map[uint64]string
	// pendingCalls holds function_call items until response.output_item.done, so an incomplete
	// call is dropped as unary drops it (spec §7).
	pendingCalls map[uint64]*pendingCall
	sawRefusal   bool
	sawToolCall  bool
}

type pendingCall struct {
	id     string
	name   string
	deltas []string
}

// argsComplete reports whether the arguments are empty or a whole JSON object, as the aggregator
// requires at tool_use_stop.
func (c *pendingCall) argsComplete() bool {
	args := strings.Join(c.deltas, "")
	if args == "" {
		return true
	}
	_, err := decodeJSONMap([]byte(args))
	return err == nil
}

// chunks returns the call's tool_use_start and argument deltas, then tool_use_stop when stop.
func (c *pendingCall) chunks(stop bool) []StreamingChunk {
	out := []StreamingChunk{ToolUseStartChunk{ID: c.id, Name: c.name}}
	for _, d := range c.deltas {
		out = append(out, ToolUseDeltaChunk{PartialArgs: d})
	}
	if stop {
		out = append(out, ToolUseStopChunk{})
	}
	return out
}

func (t *responsesStreamTranslator) translate(ev SSEEvent) ([]StreamingChunk, error) {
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
		return nil, classifyResponsesStreamError(val, t.model)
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
				t.pendingCalls[idx] = &pendingCall{id: id, name: name}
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
				call, pending := t.pendingCalls[idx]
				delete(t.pendingCalls, idx)
				if pending && itemStatus != "incomplete" {
					if call.argsComplete() {
						t.sawToolCall = true
						chunks = append(chunks, call.chunks(true)...)
					} else {
						// Truncated arguments: held to the terminal event, which drops the call
						// on an incomplete response.
						t.pendingCalls[idx] = call
					}
				}
			} else if ty == "reasoning" {
				if item, ok := jsonMap(val, "item"); ok {
					if enc, ok := jsonString(item, "encrypted_content"); ok && enc != "" {
						chunks = append(chunks, ThinkingEncryptedChunk{Encrypted: enc})
					}
				}
			}
		}
	case "response.output_text.delta":
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			chunks = append(chunks, TextDeltaChunk{Text: delta})
		}
	case "response.refusal.delta":
		t.sawRefusal = true
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			chunks = append(chunks, TextDeltaChunk{Text: delta})
		}
	case "response.function_call_arguments.delta":
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			idx, _ := jsonUint64(val, "output_index")
			if call, pending := t.pendingCalls[idx]; pending {
				call.deltas = append(call.deltas, delta)
			} else {
				// No open call: the aggregator refuses the stray delta.
				chunks = append(chunks, ToolUseDeltaChunk{PartialArgs: delta})
			}
		}
	case "response.reasoning_summary_text.delta":
		if delta, ok := jsonString(val, "delta"); ok && delta != "" {
			chunks = append(chunks, ThinkingDeltaChunk{Text: delta})
		}
	case "response.completed", "response.incomplete", "response.failed":
		resp, ok := jsonMap(val, "response")
		if !ok {
			resp = val
		}
		if m, ok := jsonString(resp, "model"); ok && m != "" {
			chunks = append(chunks, ModelIDChunk{Model: m})
		}
		status, _ := jsonString(resp, "status")
		incomplete := status == "incomplete" || eventName == "response.incomplete"
		// A call never finished is dropped on an incomplete response, as unary drops it;
		// otherwise it stays open so the aggregator fails closed.
		for _, idx := range slices.Sorted(maps.Keys(t.pendingCalls)) {
			if !incomplete {
				chunks = append(chunks, t.pendingCalls[idx].chunks(false)...)
			}
		}
		clear(t.pendingCalls)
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
		case eventName == "response.failed":
			finishReason = FinishReasonFiltered{Reason: SafetyCategoryOther{Reason: "response.failed"}}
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

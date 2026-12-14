package llmclient

import (
	"bytes"
	"context"
	"encoding"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestJcsCanonicalizeEdgeCases(t *testing.T) {
	// RFC 8785: HTML characters MUST NOT be escaped.
	got, err := JcsCanonicalize(map[string]any{"expr": "a < b & c > d"})
	if err != nil {
		t.Fatalf("JcsCanonicalize: %v", err)
	}
	if got != `{"expr":"a < b & c > d"}` {
		t.Fatalf("HTML characters escaped unexpectedly: %s", got)
	}

	// ECMAScript exponent thresholds: 1e-6 fixed, 1e-7 exponential, 1e20 fixed, 1e21 exponential.
	cases := []struct {
		val  float64
		want string
	}{
		{0.0, "0"},
		{math.Copysign(0, -1), "0"},
		{1.0, "1"},
		{1e-6, "0.000001"},
		{1e-7, "1e-7"},
		{1e20, "100000000000000000000"},
		{1e21, "1e+21"},
		{-0.000125, "-0.000125"},
	}
	for _, tc := range cases {
		s, err := JcsCanonicalize(tc.val)
		if err != nil {
			t.Fatalf("JcsCanonicalize(%v): %v", tc.val, err)
		}
		if s != tc.want {
			t.Fatalf("JcsCanonicalize(%v) = %q, want %q", tc.val, s, tc.want)
		}
	}

	// Non-finite floats fail closed.
	if _, err := JcsCanonicalize(math.NaN()); err == nil {
		t.Fatal("expected error for NaN")
	}
	if _, err := JcsCanonicalize(math.Inf(1)); err == nil {
		t.Fatal("expected error for +Inf")
	}
}

func TestStrictNullAndServesValidation(t *testing.T) {
	// Required string field set to null fails closed.
	var req LlmRequest
	if err := json.Unmarshal([]byte(`{"model":null,"messages":[],"max_tokens":16}`), &req); err == nil {
		t.Fatal("expected error when model is null")
	}
	if err := json.Unmarshal([]byte(`{"model":"m","messages":[],"max_tokens":null}`), &req); err == nil {
		t.Fatal("expected error when max_tokens is null")
	}

	// Null element inside serves fails closed.
	if _, err := ParseProviderProfileJSON([]byte(`{
		"id": "p1",
		"kind": "openai",
		"credential_ref": "c1",
		"serves": ["gpt-6.2-sol", null]
	}`)); err == nil {
		t.Fatal("expected error for null entry in serves")
	}

	// Duplicate serves normalized while preserving order.
	prof, err := ParseProviderProfileJSON([]byte(`{
		"id": "p1",
		"kind": "openai",
		"credential_ref": "c1",
		"serves": ["b", "a", "b"]
	}`))
	if err != nil {
		t.Fatalf("ParseProviderProfileJSON: %v", err)
	}
	gotServes := prof.Serves()
	if len(gotServes) != 2 || gotServes[0] != "b" || gotServes[1] != "a" {
		t.Fatalf("expected deduplicated serves [b a], got %v", gotServes)
	}
}

func TestStreamingErrorBodyCapAndTimeout(t *testing.T) {
	// 1. Oversized non-2xx streaming error body is capped at MaxErrorBodyBytes (1 MiB).
	bigSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		chunk := strings.Repeat("x", 64*1024)
		for i := 0; i < 24; i++ { // 1.5 MiB
			_, _ = w.Write([]byte(chunk))
		}
	}))
	defer bigSrv.Close()

	cred, _ := NewAPIKeyCredential("sk-test")
	defer cred.Close()
	credRef := "k"
	baseURL := bigSrv.URL
	prof, err := NewProviderProfile(ProviderProfileParams{
		ID:            "openai-err-cap",
		Kind:          ProviderKindOpenAI,
		CredentialRef: &credRef,
		BaseURL:       &baseURL,
	})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	prov, err := CreateProvider(prof, cred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	defer prov.Close()

	_, err = prov.DispatchStream(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindStatus || pe.Status != 400 {
		t.Fatalf("expected Status(400), got %v", err)
	}
	if len(pe.Message) > MaxErrorBodyBytes {
		t.Fatalf("error body exceeded 1 MiB cap: %d", len(pe.Message))
	}

	// 2. Stalled non-2xx streaming error body times out as awaiting_response.
	stallDone := make(chan struct{})
	stallSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		if fl, ok := w.(http.Flusher); ok {
			fl.Flush()
		}
		select {
		case <-stallDone:
		case <-r.Context().Done():
		}
	}))
	defer func() {
		close(stallDone)
		stallSrv.Close()
	}()

	stallURL := stallSrv.URL
	stallProf, _ := NewProviderProfile(ProviderProfileParams{
		ID:            "openai-err-stall",
		Kind:          ProviderKindOpenAI,
		CredentialRef: &credRef,
		BaseURL:       &stallURL,
	})
	opts := DefaultClientOptions()
	opts.AwaitingResponse = 120 * time.Millisecond
	stallProv, _ := CreateProvider(stallProf, cred, opts)
	defer stallProv.Close()

	_, err = stallProv.DispatchStream(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	if !errors.As(err, &pe) || pe.Kind != ErrKindUpstreamTimeout || pe.Phase != TimeoutPhaseAwaitingResponse {
		t.Fatalf("expected UpstreamTimeout(awaiting_response), got %v", err)
	}
}

func TestOpenAIChatParallelToolCallsAndDone(t *testing.T) {
	tr := &chatStreamTranslator{}
	agg := NewStreamAggregator()
	if err := agg.Push(ModelIDChunk{Model: "gpt-6-luna"}); err != nil {
		t.Fatal(err)
	}

	frames := []string{
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"alpha","arguments":"{\"a\":"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"beta","arguments":"{\"b\":2}"}}]}}]}`,
		`[DONE]`,
	}
	for _, f := range frames {
		chunks, err := tr.translate(SSEEvent{Data: f})
		if err != nil {
			t.Fatalf("translate %s: %v", f, err)
		}
		for _, ch := range chunks {
			if err := agg.Push(ch); err != nil {
				t.Fatalf("agg.Push: %v", err)
			}
		}
	}
	resp, err := agg.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	if len(resp.Content) != 2 {
		t.Fatalf("expected 2 tool_use blocks, got %d", len(resp.Content))
	}
	if _, ok := resp.FinishReason.(FinishReasonToolUse); !ok {
		t.Fatalf("expected FinishReasonToolUse, got %T", resp.FinishReason)
	}
}

func TestGeminiVertexAndMintedIDHandling(t *testing.T) {
	tok := "ya29.test-token"
	cred, err := NewGCPADCCredential("my-project-1", "europe-west4", &tok)
	if err != nil {
		t.Fatalf("NewGCPADCCredential: %v", err)
	}
	defer cred.Close()
	credRef := "vertex-adc"
	prof, err := NewProviderProfile(ProviderProfileParams{
		ID:            "vertex-eu",
		Kind:          ProviderKindGemini,
		CredentialRef: &credRef,
	})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	gp, err := NewGeminiProvider(prof, cred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewGeminiProvider: %v", err)
	}
	defer gp.Close()

	gotURL := gp.endpointURL("gemini/3.8:flash", true)
	wantURL := "https://europe-west4-aiplatform.googleapis.com/v1/projects/my-project-1/locations/europe-west4/publishers/google/models/gemini%2F3.8%3Aflash:streamGenerateContent?alt=sse"
	if gotURL != wantURL {
		t.Fatalf("Vertex URL mismatch:\ngot:  %s\nwant: %s", gotURL, wantURL)
	}

	// Minted Gemini ID is stripped on outbound replay.
	minted := "gemini:lookup:" + mintUUIDv7()
	if !isMintedGeminiID(minted) {
		t.Fatalf("expected %q to be recognized as minted Gemini ID", minted)
	}
	if _, ok := outboundCallID(minted); ok {
		t.Fatalf("expected minted ID %q to be stripped outbound", minted)
	}

	// Context overflow 400 INVALID_ARGUMENT classification.
	overflow := classifyGeminiError(
		400,
		http.Header{},
		[]byte(`{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (2000000) exceeds the maximum number of tokens allowed (1048576)."}}`),
		"gemini-3.8-flash",
		60*time.Second,
	)
	if overflow.Kind != ErrKindContextExceeded || overflow.Model != "gemini-3.8-flash" {
		t.Fatalf("expected ContextExceeded, got %+v", overflow)
	}

	// Prompt feedback block with zero candidates.
	blocked, err := parseGeminiBody(map[string]any{
		"modelVersion":   "gemini-3.8-flash",
		"promptFeedback": map[string]any{"blockReason": "PROHIBITED_CONTENT"},
	}, "gemini-3.8-flash")
	if err != nil {
		t.Fatalf("parseGeminiBody: %v", err)
	}
	fr, ok := blocked.FinishReason.(FinishReasonFiltered)
	if !ok {
		t.Fatalf("expected FinishReasonFiltered, got %T", blocked.FinishReason)
	}
	if _, ok := fr.Reason.(SafetyCategoryProhibitedContent); !ok {
		t.Fatalf("expected ProhibitedContent, got %T", fr.Reason)
	}
}

func TestAnthropicValidationAndErrorClassification(t *testing.T) {
	// Missing signature on replayed thinking block fails closed as configuration.
	_, err := buildAnthropicBody(LlmRequest{
		Model: "claude-sonnet-4-5",
		Messages: []Message{
			UserMessage("Hi"),
			{Role: RoleAssistant, Content: []ContentBlock{ThinkingBlock{Text: "unsigned"}}},
			UserMessage("Continue"),
		},
		MaxTokens: 64,
	}, false)
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("expected Configuration error for unsigned thinking, got %v", err)
	}

	// Conversation ending on assistant turn fails closed as internal.
	_, err = buildAnthropicBody(LlmRequest{
		Model: "claude-sonnet-4-5",
		Messages: []Message{
			UserMessage("Hi"),
			AssistantMessage("Hello"),
		},
		MaxTokens: 64,
	}, false)
	if !errors.As(err, &pe) || pe.Kind != ErrKindInternal {
		t.Fatalf("expected Internal error for non-user final turn, got %v", err)
	}

	// 400 invalid_request_error prompt too long classifies as context_exceeded.
	ce := classifyAnthropicError(
		400,
		http.Header{},
		[]byte(`{"error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}`),
		"claude-sonnet-4-5",
		60*time.Second,
	)
	if ce.Kind != ErrKindContextExceeded || ce.Model != "claude-sonnet-4-5" {
		t.Fatalf("expected ContextExceeded, got %+v", ce)
	}
}

type burstReadCloser struct {
	chunks [][]byte
	idx    int
	closed atomic.Bool
}

func (b *burstReadCloser) Read(p []byte) (int, error) {
	if b.closed.Load() {
		return 0, io.ErrClosedPipe
	}
	if b.idx >= len(b.chunks) {
		return 0, io.EOF
	}
	n := copy(p, b.chunks[b.idx])
	b.idx++
	return n, nil
}

func (b *burstReadCloser) Close() error {
	b.closed.Store(true)
	return nil
}

func TestSpawnSSEStreamEarlyParseErrorNoDeadlock(t *testing.T) {
	egress := newHTTPEgress(DefaultClientOptions())
	defer egress.Close()

	// Supply 4 immediate chunks so the reader goroutine fills rawCh (cap 1) and blocks
	// trying to enqueue chunk 3 while the parser/translator exits early on chunk 1.
	body := &burstReadCloser{
		chunks: [][]byte{
			[]byte("data: {bad-json\n\n"),
			[]byte("data: {\"ok\":1}\n\n"),
			[]byte("data: {\"ok\":2}\n\n"),
			[]byte("data: {\"ok\":3}\n\n"),
		},
	}
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       body,
	}
	reqCtx, cancelReq := context.WithCancel(context.Background())
	defer cancelReq()

	translator := &chatStreamTranslator{model: "test-model"}
	stream := egress.spawnSSEStream(reqCtx, resp, cancelReq, nil, translator.translate)

	done := make(chan error, 1)
	go func() {
		_, ok, err := stream.Next()
		if ok || err == nil {
			done <- fmt.Errorf("expected parse error from stream.Next(), got ok=%v err=%v", ok, err)
			return
		}
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.Kind != ErrKindParse {
			done <- fmt.Errorf("expected ErrKindParse, got %v", err)
			return
		}
		// Drain to EOF to prove producer goroutine finished and closed outCh cleanly.
		_, ok2, err2 := stream.Next()
		if ok2 || err2 != nil {
			done <- fmt.Errorf("expected clean EOF after error, got ok=%v err=%v", ok2, err2)
			return
		}
		done <- nil
	}()

	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("deadlock: spawnSSEStream hung when exiting early on parse error with full rawCh")
	}
	if !body.closed.Load() {
		t.Fatal("expected resp.Body to be closed after early stream error")
	}
}

func TestProviderRedactionCanary(t *testing.T) {
	ref := "cred-canary"
	compatURL := "https://example.com"

	openaiCred, _ := NewAPIKeyCredential("sk-canary-openai-secret-999")
	defer openaiCred.Close()
	openaiProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-openai", Kind: ProviderKindOpenAI, CredentialRef: &ref})
	openaiProv, err := NewOpenAIResponsesProvider(openaiProf, openaiCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewOpenAIResponsesProvider: %v", err)
	}
	defer openaiProv.Close()

	chatCred, _ := NewAPIKeyCredential("sk-canary-chat-secret-888")
	defer chatCred.Close()
	chatProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-chat", Kind: ProviderKindOpenAICompatible, CredentialRef: &ref, BaseURL: &compatURL})
	chatProv, err := NewOpenAICompatibleProvider(chatProf, chatCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewOpenAICompatibleProvider: %v", err)
	}
	defer chatProv.Close()

	gemCred, _ := NewAPIKeyCredential("AIza-canary-gemini-secret-777")
	defer gemCred.Close()
	gemProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-gemini", Kind: ProviderKindGemini, CredentialRef: &ref})
	gemProv, err := NewGeminiProvider(gemProf, gemCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewGeminiProvider: %v", err)
	}
	defer gemProv.Close()

	anthCred, _ := NewAPIKeyCredential("sk-ant-canary-secret-666")
	defer anthCred.Close()
	anthProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-anth", Kind: ProviderKindAnthropic, CredentialRef: &ref})
	anthProv, err := NewAnthropicProvider(anthProf, anthCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewAnthropicProvider: %v", err)
	}
	defer anthProv.Close()

	cases := []struct {
		name   string
		prov   any
		secret string
		want   string
	}{
		{"openai", openaiProv, "sk-canary-openai-secret-999", "<provider id=p-openai kind=openai auth_mode=api_key>"},
		{"chat", chatProv, "sk-canary-chat-secret-888", "<provider id=p-chat kind=openai_compatible auth_mode=api_key>"},
		{"gemini", gemProv, "AIza-canary-gemini-secret-777", "<provider id=p-gemini kind=gemini auth_mode=api_key>"},
		{"anthropic", anthProv, "sk-ant-canary-secret-666", "<provider id=p-anth kind=anthropic auth_mode=api_key>"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, verb := range []string{"%s", "%v", "%+v", "%#v"} {
				got := fmt.Sprintf(verb, tc.prov)
				if got != tc.want {
					t.Fatalf("fmt.Sprintf(%q) = %q, want %q", verb, got, tc.want)
				}
				if strings.Contains(got, tc.secret) {
					t.Fatalf("secret leaked via %s: %s", verb, got)
				}
			}
			var logBuf bytes.Buffer
			logger := slog.New(slog.NewTextHandler(&logBuf, nil))
			logger.Info("provider check", "provider", tc.prov)
			if !strings.Contains(logBuf.String(), tc.want) || strings.Contains(logBuf.String(), tc.secret) {
				t.Fatalf("slog leaked or misformatted provider: %s", logBuf.String())
			}
			if _, err := json.Marshal(tc.prov); err == nil {
				t.Fatal("expected json.Marshal on provider to fail closed")
			}
			tm, ok := tc.prov.(encoding.TextMarshaler)
			if !ok {
				t.Fatalf("expected %T to implement encoding.TextMarshaler", tc.prov)
			}
			if _, err := tm.MarshalText(); err == nil {
				t.Fatal("expected MarshalText on provider to fail closed")
			}
		})
	}
}

func TestStrictJSONProfileCassetteAndDuplicateKeys(t *testing.T) {
	// 1. ProviderProfile implements json.Unmarshaler strictly.
	var prof ProviderProfile
	if err := json.Unmarshal([]byte(`{"id":"p1","kind":"openai","credential_ref":"k1","base_url":"https://api.openai.com/"}`), &prof); err != nil {
		t.Fatalf("ProviderProfile json.Unmarshal: %v", err)
	}
	if prof.ID() != "p1" || prof.Kind() != ProviderKindOpenAI || prof.BaseURL() == nil || *prof.BaseURL() != "https://api.openai.com" {
		t.Fatalf("unexpected unmarshaled profile: id=%q kind=%q base=%v", prof.ID(), prof.Kind(), prof.BaseURL())
	}
	var badProf ProviderProfile
	if err := json.Unmarshal([]byte(`{"id":"p1","kind":"openai","credential_ref":"k1","extra":1}`), &badProf); err == nil {
		t.Fatal("expected error for unknown field on ProviderProfile json.Unmarshal")
	}

	// 2. Duplicate JSON key refusal on LlmRequest.
	var req LlmRequest
	if err := json.Unmarshal([]byte(`{"model":"a","model":"b","messages":[],"max_tokens":16}`), &req); err == nil || !strings.Contains(err.Error(), "duplicate field") {
		t.Fatalf("expected duplicate field error on LlmRequest, got: %v", err)
	}

	// 3. Case-insensitive "KIND" rejected on tagged unions.
	if _, err := UnmarshalToolChoice([]byte(`{"KIND":"auto"}`)); err == nil {
		t.Fatal("expected error for uppercase KIND in ToolChoice")
	}
	if _, err := UnmarshalContentBlock([]byte(`{"KIND":"text","text":"hi"}`)); err == nil {
		t.Fatal("expected error for uppercase KIND in ContentBlock")
	}

	// 4. Null rejection on LlmResponse.content, CapabilitySet, ModelSpec.aliases elements, TokenUsage fields.
	var resp LlmResponse
	if err := json.Unmarshal([]byte(`{"content":null,"finish_reason":{"kind":"end_turn"},"usage":{"input_tokens":1,"output_tokens":1,"cached_tokens":0},"model_id":"m"}`), &resp); err == nil {
		t.Fatal("expected error for null LlmResponse.content")
	}
	var caps CapabilitySet
	if err := json.Unmarshal([]byte(`null`), &caps); err == nil {
		t.Fatal("expected error for null CapabilitySet")
	}
	var ms ModelSpec
	if err := json.Unmarshal([]byte(`{"provider":"openai","id":"m1","aliases":["a",null],"context_window":1000,"max_output":100,"capabilities":["basic_completion"]}`), &ms); err == nil {
		t.Fatal("expected error for null element in ModelSpec.aliases")
	}
	var tu TokenUsage
	if err := json.Unmarshal([]byte(`{"input_tokens":1,"output_tokens":2}`), &tu); err == nil {
		t.Fatal("expected error for missing cached_tokens in TokenUsage")
	}
	if err := json.Unmarshal([]byte(`{"input_tokens":null,"output_tokens":2,"cached_tokens":0}`), &tu); err == nil {
		t.Fatal("expected error for null input_tokens in TokenUsage")
	}

	// 5. Strict LlmCassette and CassetteEntry unmarshaling.
	var cas LlmCassette
	if err := json.Unmarshal([]byte(`{"scenario":"s","capabilities":["basic_completion"],"entries":[],"extra":true}`), &cas); err == nil {
		t.Fatal("expected error for unknown field on LlmCassette")
	}
	if err := json.Unmarshal([]byte(`{"scenario":"s","capabilities":null,"entries":[]}`), &cas); err == nil {
		t.Fatal("expected error for null capabilities on LlmCassette")
	}
	if err := json.Unmarshal([]byte(`{"scenario":"s","capabilities":["basic_completion"],"entries":[{"request_digest":"abc","request_digest":"def","response":{"content":[],"finish_reason":{"kind":"end_turn"},"usage":{"input_tokens":0,"output_tokens":0,"cached_tokens":0},"model_id":"m"}}]}`), &cas); err == nil {
		t.Fatal("expected error for duplicate key in CassetteEntry")
	}

	// 6. Trailing tokens rejected by JSON map helpers.
	if _, err := decodeJSONMap([]byte(`{"a":1} {"b":2}`)); err == nil {
		t.Fatal("expected trailing token error in decodeJSONMap")
	}
	if _, err := decodeJSONObjectMap(json.RawMessage(`{"a":1} true`)); err == nil {
		t.Fatal("expected trailing token error in decodeJSONObjectMap")
	}
	if _, err := decodeAnyPreserveNumbers(json.RawMessage(`{"a":1} 42`)); err == nil {
		t.Fatal("expected trailing token error in decodeAnyPreserveNumbers")
	}
}

func TestSchemaGoNativeSlicesAndIntTypes(t *testing.T) {
	schema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"name", "value", "tags"},
		"properties": map[string]any{
			"name": map[string]any{"type": "string"},
			"value": map[string]any{
				"anyOf": []map[string]any{
					{"type": "string"},
					{"type": "integer"},
				},
			},
			"tags": map[string]any{
				"type":     "array",
				"minItems": int32(1),
				"items":    map[string]any{"type": "string"},
			},
		},
	}

	if v := ValidateDialect(schema); v != nil {
		t.Fatalf("expected valid dialect for Go-native []string/[]map[string]any/int32 schema, got %v", v)
	}
	if !IsStrictConformant(schema) {
		t.Fatal("expected IsStrictConformant=true for Go-native []string/[]map[string]any schema")
	}

	// Optional property with []string required makes IsStrictConformant false.
	optSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"name"},
		"properties": map[string]any{
			"name":  map[string]any{"type": "string"},
			"extra": map[string]any{"type": "string"},
		},
	}
	if IsStrictConformant(optSchema) {
		t.Fatal("expected IsStrictConformant=false when a property is missing from []string required")
	}

	// Recursive $ref inside []map[string]any anyOf is caught by collectRefs.
	cyclicSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"$defs": map[string]any{
			"Node": map[string]any{
				"anyOf": []map[string]any{
					{"type": "null"},
					{"$ref": "#/$defs/Node"},
				},
			},
		},
		"properties": map[string]any{
			"root": map[string]any{"$ref": "#/$defs/Node"},
		},
	}
	if v := ValidateDialect(cyclicSchema); v == nil {
		t.Fatal("expected cycle violation for $ref inside []map[string]any anyOf")
	}

	// uint and uint32 accepted in asNonNegInt.
	if n, ok := asNonNegInt(uint(1)); !ok || n != 1 {
		t.Fatalf("asNonNegInt(uint(1)) = (%d, %v)", n, ok)
	}
	if n, ok := asNonNegInt(uint32(1)); !ok || n != 1 {
		t.Fatalf("asNonNegInt(uint32(1)) = (%d, %v)", n, ok)
	}
}

func TestParseRetryAfterSubSecondAndZeroCaps(t *testing.T) {
	now := time.Date(2026, 12, 14, 12, 0, 0, 0, time.UTC)
	cases := []struct {
		header string
		cap    time.Duration
		wantD  time.Duration
		wantOK bool
	}{
		{"0", 500 * time.Millisecond, 0, true},
		{"1", 500 * time.Millisecond, 500 * time.Millisecond, true},
		{"1", 1500 * time.Millisecond, 1 * time.Second, true},
		{"2", 1500 * time.Millisecond, 1500 * time.Millisecond, true},
		{"5", 0, 0, true},
		{"5", -1 * time.Second, 0, true},
		{"not-valid", 0, 0, false},
		{now.Add(10 * time.Second).Format(http.TimeFormat), 0, 0, true},
	}
	for _, tc := range cases {
		gotD, gotOK := ParseRetryAfter(tc.header, now, tc.cap)
		if gotOK != tc.wantOK || gotD != tc.wantD {
			t.Fatalf("ParseRetryAfter(%q, cap=%v) = (%v, %v), want (%v, %v)", tc.header, tc.cap, gotD, gotOK, tc.wantD, tc.wantOK)
		}
	}
}

func TestClientOptionsLoggerAndNoGlobalSlog(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Request-Id", "req-log-42")
		w.Header().Set("Authorization", "Bearer should-never-log")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"bad"}}`))
	}))
	defer srv.Close()

	cred, _ := NewAPIKeyCredential("sk-log-test")
	defer cred.Close()
	ref := "k"
	base := srv.URL
	prof, _ := NewProviderProfile(ProviderProfileParams{
		ID:            "openai-log",
		Kind:          ProviderKindOpenAI,
		CredentialRef: &ref,
		BaseURL:       &base,
	})

	// 1. Non-nil Logger receives safe diagnostic headers at Debug level.
	var customBuf bytes.Buffer
	opts := DefaultClientOptions()
	opts.Logger = slog.New(slog.NewTextHandler(&customBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	prov, err := CreateProvider(prof, cred, opts)
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	defer prov.Close()
	_, _ = prov.Dispatch(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	logged := customBuf.String()
	if !strings.Contains(logged, "req-log-42") {
		t.Fatalf("expected safe header x-request-id in custom logger output, got: %s", logged)
	}
	if strings.Contains(logged, "should-never-log") || strings.Contains(logged, "sk-log-test") {
		t.Fatalf("secret leaked in logger output: %s", logged)
	}

	// 2. Nil Logger must NOT touch slog.Default().
	var defaultBuf bytes.Buffer
	origDefault := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&defaultBuf, &slog.HandlerOptions{Level: slog.LevelDebug})))
	defer slog.SetDefault(origDefault)

	nilOpts := DefaultClientOptions()
	nilOpts.Logger = nil
	prov2, _ := CreateProvider(prof, cred, nilOpts)
	defer prov2.Close()
	_, _ = prov2.Dispatch(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	if defaultBuf.Len() != 0 {
		t.Fatalf("expected nil Logger not to write to slog.Default(), got: %s", defaultBuf.String())
	}
}

func TestHardeningAdapterAndEgressEdgeCases(t *testing.T) {
	// 1. encodePathSegment encodes dot segments.
	if got := encodePathSegment("."); got != "%2E" {
		t.Fatalf("encodePathSegment(\".\") = %q, want %%2E", got)
	}
	if got := encodePathSegment(".."); got != "%2E%2E" {
		t.Fatalf("encodePathSegment(\"..\") = %q, want %%2E%%2E", got)
	}

	// 2. Gemini Vertex location == "global" defaults to https://aiplatform.googleapis.com.
	tok := "ya29.global"
	cred, err := NewGCPADCCredential("my-proj", "global", &tok)
	if err != nil {
		t.Fatalf("NewGCPADCCredential: %v", err)
	}
	defer cred.Close()
	ref := "adc"
	prof, _ := NewProviderProfile(ProviderProfileParams{ID: "vertex-global", Kind: ProviderKindGemini, CredentialRef: &ref})
	gp, err := NewGeminiProvider(prof, cred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewGeminiProvider: %v", err)
	}
	defer gp.Close()
	gotURL := gp.endpointURL("gemini-3.8-flash", false)
	wantURL := "https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/publishers/google/models/gemini-3.8-flash:generateContent"
	if gotURL != wantURL {
		t.Fatalf("Vertex global URL mismatch:\ngot:  %s\nwant: %s", gotURL, wantURL)
	}

	// 3. OpenAIResponsesProvider.Close() during 429 retry sleep fails closed immediately on retry.
	var attempts atomic.Int32
	var provToClose *OpenAIResponsesProvider
	retrySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if attempts.Add(1) == 1 {
			w.Header().Set("Retry-After", "0")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"slow down"}}`))
			if provToClose != nil {
				_ = provToClose.Close()
			}
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer retrySrv.Close()

	oCred, _ := NewAPIKeyCredential("sk-close-during-retry")
	defer oCred.Close()
	rBase := retrySrv.URL
	rProf, _ := NewProviderProfile(ProviderProfileParams{ID: "o-retry", Kind: ProviderKindOpenAI, CredentialRef: &ref, BaseURL: &rBase})
	rOpts := DefaultClientOptions()
	rOpts.RetryBackoffBase = 5 * time.Millisecond
	rOpts.RetryBackoffBaseSet = true
	provToClose, err = NewOpenAIResponsesProvider(rProf, oCred, rOpts)
	if err != nil {
		t.Fatalf("NewOpenAIResponsesProvider: %v", err)
	}
	_, err = provToClose.Dispatch(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("expected ErrKindConfiguration after Close() during 429 retry, got %v", err)
	}
	if attempts.Load() != 1 {
		t.Fatalf("expected no second HTTP attempt after Close(), got %d", attempts.Load())
	}

	// 4. OpenAI Chat: new id on same index closes prior tool first; truncated tool on finish_reason=length dropped.
	tr := &chatStreamTranslator{model: "gpt-6-luna"}
	agg := NewStreamAggregator()
	_ = agg.Push(ModelIDChunk{Model: "gpt-6-luna"})
	for _, f := range []string{
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"a","arguments":"{\"x\":1}"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"b","arguments":"{\"y\":"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}`,
		`[DONE]`,
	} {
		chunks, err := tr.translate(SSEEvent{Data: f})
		if err != nil {
			t.Fatalf("chat translate: %v", err)
		}
		for _, ch := range chunks {
			if err := agg.Push(ch); err != nil {
				t.Fatalf("agg.Push: %v", err)
			}
		}
	}
	chatResp, err := agg.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	if len(chatResp.Content) != 1 {
		t.Fatalf("expected 1 completed tool and 1 dropped truncated tool, got %d", len(chatResp.Content))
	}
	if _, ok := chatResp.FinishReason.(FinishReasonMaxTokens); !ok {
		t.Fatalf("expected FinishReasonMaxTokens, got %T", chatResp.FinishReason)
	}

	// 5. OpenAI Responses SSE falls back to JSON "type" when event: is absent and maps mid-stream error.
	rtr := &responsesStreamTranslator{model: "gpt-6.2-sol", openItems: make(map[uint64]string)}
	chks, err := rtr.translate(SSEEvent{Data: `{"type":"response.output_text.delta","delta":"hello"}`})
	if err != nil || len(chks) != 1 {
		t.Fatalf("expected fallback to JSON type, got chunks=%v err=%v", chks, err)
	}
	_, err = rtr.translate(SSEEvent{Data: `{"type":"error","code":"server_error","message":"boom"}`})
	if !errors.As(err, &pe) || pe.Kind != ErrKindTransient || pe.Status != 500 {
		t.Fatalf("expected Transient(500) on Responses mid-stream server_error, got %v", err)
	}
}

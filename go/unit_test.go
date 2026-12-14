package llmclient

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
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
	if closer, ok := prov.(interface{ Close() error }); ok {
		defer closer.Close()
	}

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
	if closer, ok := stallProv.(interface{ Close() error }); ok {
		defer closer.Close()
	}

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

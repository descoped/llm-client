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
	"reflect"
	"strings"
	"sync"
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
		"serves": ["gpt-6.2-sol", null]
	}`)); err == nil {
		t.Fatal("expected error for null entry in serves")
	}

	// Duplicate serves normalized while preserving order.
	prof, err := ParseProviderProfileJSON([]byte(`{
		"id": "p1",
		"kind": "openai",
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

func TestUnknownReasoningFieldIsRefused(t *testing.T) {
	baseURL := "https://api.example.com"
	unknown := ReasoningField("thinking")
	_, paramsErr := NewProviderProfile(ProviderProfileParams{
		ID:             "p1",
		Kind:           ProviderKindOpenAICompatible,
		BaseURL:        &baseURL,
		ReasoningField: &unknown,
	})
	_, jsonErr := ParseProviderProfileJSON([]byte(
		`{"id":"p1","kind":"openai_compatible","base_url":"https://api.example.com","reasoning_field":"thinking"}`))
	for name, err := range map[string]error{"params": paramsErr, "json": jsonErr} {
		var pe *ProfileError
		if !errors.As(err, &pe) || pe.Kind != ProfileErrInvalidID || pe.Detail != "invalid reasoning_field" {
			t.Errorf("%s: got %v", name, err)
		}
	}
}

func TestStreamingErrorBodyCapAndTimeout(t *testing.T) {
	// 1. Oversized non-2xx streaming error body is capped at maxErrorBodyBytes (1 MiB).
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
	baseURL := bigSrv.URL
	prof, err := NewProviderProfile(ProviderProfileParams{
		ID:      "openai-err-cap",
		Kind:    ProviderKindOpenAI,
		BaseURL: &baseURL,
	})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	prov, err := CreateProvider(prof, cred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	defer prov.Close()

	_, err = chatOf(t, prov).DispatchStream(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindStatus || pe.Status != 400 {
		t.Fatalf("expected Status(400), got %v", err)
	}
	if len(pe.Message) > maxErrorBodyBytes {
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
		ID:      "openai-err-stall",
		Kind:    ProviderKindOpenAI,
		BaseURL: &stallURL,
	})
	opts := DefaultClientOptions()
	opts.AwaitingResponse = 120 * time.Millisecond
	stallProv, _ := CreateProvider(stallProf, cred, opts)
	defer stallProv.Close()

	_, err = chatOf(t, stallProv).DispatchStream(context.Background(), LlmRequest{
		Model:     "gpt-6.2-sol",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 32,
	})
	if !errors.As(err, &pe) || pe.Kind != ErrKindStatus || pe.Status != http.StatusBadRequest {
		t.Fatalf("expected status 400 once awaiting_response ended the read of its body, got %v", err)
	}
}

func TestOpenAIChatParallelToolCallsAndDone(t *testing.T) {
	tr := &chatStreamTranslator{kind: ProviderKindOpenAICompatible}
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
	resp := chatStreamFramesResponse(t, tr, agg, frames)
	if len(resp.Content) != 2 {
		t.Fatalf("expected 2 tool_use blocks, got %d", len(resp.Content))
	}
	if _, ok := resp.FinishReason.(FinishReasonToolUse); !ok {
		t.Fatalf("expected FinishReasonToolUse, got %T", resp.FinishReason)
	}
}

// chatStreamFramesResponse translates each SSE data frame with tr, pushes the chunks into agg and returns the
// finalized reply.
func chatStreamFramesResponse(t *testing.T, tr *chatStreamTranslator, agg *StreamAggregator, frames []string) *LlmResponse {
	t.Helper()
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
	return resp
}

// openRouterReasoningFrames are the SSE frames of a streamed OpenRouter answer: one per delta, the finish reason, a
// reasoning item after the finish reason, and [DONE].
func openRouterReasoningFrames(deltas []string, finish string) []string {
	frames := []string{}
	for _, delta := range deltas {
		frames = append(frames, `{"choices":[{"delta":`+delta+`}]}`)
	}
	return append(frames, `{"choices":[{"delta":{},"finish_reason":"`+finish+`"}]}`,
		`{"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.later"}]}}]}`, `[DONE]`)
}

// The unary form and the streamed form of one OpenRouter answer give the same content: the pieces of
// a streamed item are joined, items after the finish reason are ignored, and unknown items and
// fields, numbers included, come back on replay.
func TestOpenRouterReasoningDetailsUnaryAndStream(t *testing.T) {
	const first = `{"type":"reasoning.summary","summary":"Look ","index":0}`
	const second = `{"type":"reasoning.summary","summary":"it up.","index":0,"id":null,"weight":0.25}`
	const third = `{"type":"reasoning.later","index":0,"n":9007199254740991,"x":[1,null]}`
	const joined = `{"index":0,"summary":"Look it up.","type":"reasoning.summary","weight":0.25}`
	const want = `[` + joined + `,{"index":0,"n":9007199254740991,"type":"reasoning.later","x":[1,null]}]`

	for _, tc := range []struct {
		name, finish, message string
		deltas                []string
		blocks                int
	}{
		{
			name:    "value on the thinking block",
			finish:  "stop",
			message: `{"reasoning":"Look it up.","reasoning_details":[` + joined + `,` + third + `]}`,
			deltas: []string{
				`{"reasoning":"Look ","reasoning_details":[` + first + `]}`,
				`{"reasoning":"it up.","reasoning_details":[` + second + `,` + third + `]}`,
			},
			blocks: 1,
		},
		{
			name:   "tool call cut off by the token limit",
			finish: "length",
			message: `{"reasoning":"Look it up.","reasoning_details":[` + joined + `,` + third + `],` +
				`"tool_calls":[{"id":"c1","index":0,"function":{"name":"f","arguments":"{\"a"}}]}`,
			deltas: []string{
				`{"reasoning":"Look ","reasoning_details":[` + first + `]}`,
				`{"reasoning":"it up.","reasoning_details":[` + second + `,` + third + `]}`,
				`{"tool_calls":[{"id":"c1","index":0,"function":{"name":"f","arguments":"{\"a"}}]}`,
			},
			blocks: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body, err := decodeJSONMap([]byte(`{"choices":[{"finish_reason":"` + tc.finish + `","message":` + tc.message + `}]}`))
			if err != nil {
				t.Fatal(err)
			}
			unary, err := parseChatBody(body, "m", ProviderKindOpenRouter)
			if err != nil {
				t.Fatal(err)
			}

			tr := &chatStreamTranslator{kind: ProviderKindOpenRouter, model: "m"}
			streamed := chatStreamFramesResponse(t, tr, NewStreamAggregator(), openRouterReasoningFrames(tc.deltas, tc.finish))
			if !reflect.DeepEqual(unary.Content, streamed.Content) {
				t.Fatalf("unary %#v, streamed %#v", unary.Content, streamed.Content)
			}
			if len(unary.Content) != tc.blocks {
				t.Fatalf("expected %d blocks, got %#v", tc.blocks, unary.Content)
			}
			last, ok := unary.Content[tc.blocks-1].(ThinkingBlock)
			if !ok || last.Encrypted == nil || *last.Encrypted != want {
				t.Fatalf("expected %s last, got %#v", want, unary.Content[tc.blocks-1])
			}

			replay, err := buildChatBody(LlmRequest{
				Model:    "m",
				Messages: []Message{unary.ToAssistantMessage()},
			}, false, chatDialectOpenRouter, nil, DefaultClientOptions())
			if err != nil {
				t.Fatal(err)
			}
			message := replay["messages"].([]any)[0].(map[string]any)
			sent, err := marshalJSONNoEscape(message["reasoning_details"])
			if err != nil {
				t.Fatal(err)
			}
			if string(sent) != want {
				t.Fatalf("replayed %s, want %s", sent, want)
			}
		})
	}
}

// A unary answer keeps every item as it came, also two that a stream would join.
func TestOpenRouterUnaryReasoningDetailsAreNotJoined(t *testing.T) {
	const items = `[{"index":0,"text":"a","type":"reasoning.text"},{"index":0,"signature":null,"text":"b","type":"reasoning.text"}]`
	body, err := decodeJSONMap([]byte(`{"choices":[{"finish_reason":"stop","message":{"reasoning_details":` + items + `}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := parseChatBody(body, "m", ProviderKindOpenRouter)
	if err != nil {
		t.Fatal(err)
	}
	encrypted := items
	if want := []ContentBlock{ThinkingBlock{Encrypted: &encrypted, Provider: ProviderKindOpenRouter}}; !reflect.DeepEqual(resp.Content, want) {
		t.Fatalf("got %#v, want the items %s", resp.Content, items)
	}
}

func TestParseReasoningDetailsRefusesOtherValues(t *testing.T) {
	for _, value := range []string{
		``, `gAAAAother`, `null`, `{}`, `["a"]`, `[null]`, `[{}] x`, `[{"n":1e400}]`, `[{"data":"\ud800"}]`,
	} {
		if items := parseReasoningDetails(value); len(items) != 0 {
			t.Errorf("%s: got %v", value, items)
		}
	}
}

func TestGeminiVertexAndMintedIDHandling(t *testing.T) {
	tok := "ya29.test-token"
	cred, err := NewGCPADCCredential("my-project-1", "europe-west4", &tok)
	if err != nil {
		t.Fatalf("NewGCPADCCredential: %v", err)
	}
	defer cred.Close()
	prof, err := NewProviderProfile(ProviderProfileParams{
		ID:   "vertex-eu",
		Kind: ProviderKindGemini,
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
	overflow := classifyGeminiError(errorResponse{
		status: 400,
		body:   []byte(`{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (2000000) exceeds the maximum number of tokens allowed (1048576)."}}`),
		kind:   ProviderKindGemini,
	}, "gemini-3.8-flash")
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
	var pe *LlmProviderError
	// Conversation ending on assistant turn is the caller's mistake.
	_, err := buildAnthropicBody(LlmRequest{
		Model: "claude-sonnet-4-5",
		Messages: []Message{
			UserMessage("Hi"),
			AssistantMessage("Hello"),
		},
		MaxTokens: 64,
	}, false)
	if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("expected a configuration error for a non-user final turn, got %v", err)
	}

	// 400 invalid_request_error prompt too long classifies as context_exceeded.
	ce := classifyAnthropicError(errorResponse{
		status: 400,
		body:   []byte(`{"error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}`),
		kind:   ProviderKindAnthropic,
	}, "claude-sonnet-4-5")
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
	loopback := "http://127.0.0.1:1"
	profile, err := NewProviderProfile(ProviderProfileParams{ID: "sse", Kind: ProviderKindOpenAICompatible, BaseURL: &loopback})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	transport, err := newTransport(DefaultClientOptions(), profile)
	if err != nil {
		t.Fatalf("newTransport: %v", err)
	}
	egress := newHTTPEgress(DefaultClientOptions(), profile, nil, transport)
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
	// The stream is given the caller's context, as the adapters do; cancelReq stands in for the request's cancel.
	callerCtx := context.Background()
	_, cancelReq := context.WithCancel(callerCtx)
	defer cancelReq()

	translator := &chatStreamTranslator{kind: ProviderKindOpenAICompatible, model: "test-model"}
	head := &streamHead{resp: resp, cancelReq: cancelReq, secrets: newSentSecrets(nil), end: func() {}}
	stream := egress.spawnSSEStream(callerCtx, head, nil, translator)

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
		// Next stops at the error (the stream is done), so read the producer's channel itself until it is
		// closed: that proves the producer goroutine finished instead of blocking on a full rawCh.
		for range stream.r.ch {
			// discard: only the channel closing matters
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
	compatURL := "https://example.com"

	openaiCred, _ := NewAPIKeyCredential("sk-canary-openai-secret-999")
	defer openaiCred.Close()
	openaiProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-openai", Kind: ProviderKindOpenAI})
	openaiProv, err := NewOpenAIResponsesProvider(openaiProf, openaiCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewOpenAIResponsesProvider: %v", err)
	}
	defer openaiProv.Close()

	chatCred, _ := NewAPIKeyCredential("sk-canary-chat-secret-888")
	defer chatCred.Close()
	chatProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-chat", Kind: ProviderKindOpenAICompatible, BaseURL: &compatURL})
	chatProv, err := NewOpenAICompatibleProvider(chatProf, chatCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewOpenAICompatibleProvider: %v", err)
	}
	defer chatProv.Close()

	gemCred, _ := NewAPIKeyCredential("AIza-canary-gemini-secret-777")
	defer gemCred.Close()
	gemProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-gemini", Kind: ProviderKindGemini})
	gemProv, err := NewGeminiProvider(gemProf, gemCred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewGeminiProvider: %v", err)
	}
	defer gemProv.Close()

	anthCred, _ := NewAPIKeyCredential("sk-ant-canary-secret-666")
	defer anthCred.Close()
	anthProf, _ := NewProviderProfile(ProviderProfileParams{ID: "p-anth", Kind: ProviderKindAnthropic})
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
		t.Run(tc.name, func(t *testing.T) { assertProviderOwnFormatRedacted(t, tc.prov, tc.secret, tc.want) })
	}

	// fmt cannot call String or Format on a value reached through an unexported field, so it
	// formats what it finds there by reflection. A provider wrapped by the observer or by
	// NewRecordingProvider, and a caller struct holding a provider or a credential in an
	// unexported field, must still never print the secret, as text, decimal or hex bytes.
	const key = "sk-fmt-canary-31337"
	opts := DefaultClientOptions()
	opts.Observer = &recordingObserver{}
	observed := func(name string, build func(...DirectOption) (Provider, error)) holderCase {
		prov, err := build(WithClientOptions(opts))
		if err != nil {
			t.Fatalf("%s with observer: %v", name, err)
		}
		t.Cleanup(func() { _ = prov.Close() })
		return holderCase{name + "+observer", prov}
	}
	createCred, _ := NewAPIKeyCredential(key)
	defer createCred.Close()
	created, err := CreateProvider(anthProf, createCred, opts)
	if err != nil {
		t.Fatalf("CreateProvider with observer: %v", err)
	}
	defer created.Close()
	plain, _ := Anthropic(key)
	defer plain.Close()
	holderCred, _ := NewAPIKeyCredential(key)
	defer holderCred.Close()
	type callerWithProvider struct{ prov Provider }
	type callerWithCredential struct{ cred *ProviderCredential }
	holders := []holderCase{
		observed("OpenAI", func(o ...DirectOption) (Provider, error) { return OpenAI(key, o...) }),
		observed("Gemini", func(o ...DirectOption) (Provider, error) { return Gemini(key, o...) }),
		observed("GeminiVertex", func(o ...DirectOption) (Provider, error) {
			return GeminiVertex("demo-proj", "europe-west4", key, o...)
		}),
		observed("Anthropic", func(o ...DirectOption) (Provider, error) { return Anthropic(key, o...) }),
		observed("OpenRouter", func(o ...DirectOption) (Provider, error) { return OpenRouter(key, o...) }),
		observed("OpenAICompatible", func(o ...DirectOption) (Provider, error) {
			return OpenAICompatible("https://compat.example.com", key, o...)
		}),
		observed("AzureOpenAI", func(o ...DirectOption) (Provider, error) {
			return AzureOpenAI("https://example.openai.azure.com", "dep", "2024-10-21", key, o...)
		}),
		{"CreateProvider+observer", created},
		{"RecordingProvider", NewRecordingProvider(plain)},
		{"caller struct with provider", callerWithProvider{plain}},
		{"caller struct with credential", callerWithCredential{holderCred}},
	}
	renderings := []string{key, strings.Trim(fmt.Sprint([]byte(key)), "[]"), fmt.Sprintf("%x", key)}
	verbs := []string{"%s", "%q", "%v", "%+v", "%#v", "%d", "%x"}
	for _, verb := range verbs {
		if got := fmt.Sprintf(verb, &secretBytes{b: []byte(key)}); got != "<redacted>" {
			t.Errorf("secret holder: fmt %s = %q, want <redacted>", verb, got)
		}
	}
	for _, h := range holders {
		for _, verb := range verbs {
			got := fmt.Sprintf(verb, h.value)
			for _, r := range renderings {
				if strings.Contains(got, r) {
					t.Errorf("%s: fmt %s prints the secret (%q): %s", h.name, verb, r, got)
				}
			}
		}
	}
}

// assertProviderOwnFormatRedacted checks the provider's own renderings: every fmt verb and slog give want and never
// the secret, and JSON and text marshaling fail closed.
func assertProviderOwnFormatRedacted(t *testing.T, prov any, secret, want string) {
	t.Helper()
	for _, verb := range []string{"%s", "%v", "%+v", "%#v"} {
		got := fmt.Sprintf(verb, prov)
		if got != want {
			t.Fatalf("fmt.Sprintf(%q) = %q, want %q", verb, got, want)
		}
		if strings.Contains(got, secret) {
			t.Fatalf("secret leaked via %s: %s", verb, got)
		}
	}
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, nil))
	logger.Info("provider check", "provider", prov)
	if !strings.Contains(logBuf.String(), want) || strings.Contains(logBuf.String(), secret) {
		t.Fatalf("slog leaked or misformatted provider: %s", logBuf.String())
	}
	if _, err := json.Marshal(prov); err == nil {
		t.Fatal("expected json.Marshal on provider to fail closed")
	}
	tm, ok := prov.(encoding.TextMarshaler)
	if !ok {
		t.Fatalf("expected %T to implement encoding.TextMarshaler", prov)
	}
	if _, err := tm.MarshalText(); err == nil {
		t.Fatal("expected MarshalText on provider to fail closed")
	}
}

type holderCase struct {
	name  string
	value any
}

func TestStrictJSONProfileCassetteAndDuplicateKeys(t *testing.T) {
	// 1. ProviderProfile implements json.Unmarshaler strictly.
	var prof ProviderProfile
	if err := json.Unmarshal([]byte(`{"id":"p1","kind":"openai","base_url":"https://api.openai.com/"}`), &prof); err != nil {
		t.Fatalf("ProviderProfile json.Unmarshal: %v", err)
	}
	if prof.ID() != "p1" || prof.Kind() != ProviderKindOpenAI || prof.BaseURL() == nil || *prof.BaseURL() != "https://api.openai.com" {
		t.Fatalf("unexpected unmarshaled profile: id=%q kind=%q base=%v", prof.ID(), prof.Kind(), prof.BaseURL())
	}
	var badProf ProviderProfile
	if err := json.Unmarshal([]byte(`{"id":"p1","kind":"openai","extra":1}`), &badProf); err == nil {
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

	// 4. Null rejection on LlmResponse.content, ChatCapabilitySet, ModelSpec.aliases elements.
	var resp LlmResponse
	if err := json.Unmarshal([]byte(`{"content":null,"finish_reason":{"kind":"end_turn"},"usage":{"input_tokens":1,"output_tokens":1,"cached_tokens":0},"model_id":"m"}`), &resp); err == nil {
		t.Fatal("expected error for null LlmResponse.content")
	}
	var caps ChatCapabilitySet
	if err := json.Unmarshal([]byte(`null`), &caps); err == nil {
		t.Fatal("expected error for null ChatCapabilitySet")
	}
	var ms ModelSpec
	if err := json.Unmarshal([]byte(`{"provider":"openai","id":"m1","aliases":["a",null],"context_window":1000,"max_output":100,"capabilities":["streaming"]}`), &ms); err == nil {
		t.Fatal("expected error for null element in ModelSpec.aliases")
	}
	// A count left out or null is absent, and a 0 stays one.
	var tu TokenUsage
	if err := json.Unmarshal([]byte(`{"input_tokens":null,"output_tokens":0}`), &tu); err != nil {
		t.Fatal(err)
	}
	if tu.InputTokens != nil || tu.OutputTokens == nil || *tu.OutputTokens != 0 || tu.CachedTokens != nil {
		t.Fatalf("%+v", tu)
	}

	// 5. Strict LlmCassette and CassetteEntry unmarshaling.
	var cas LlmCassette
	if err := json.Unmarshal([]byte(`{"scenario":"s","capabilities":["streaming"],"entries":[],"extra":true}`), &cas); err == nil {
		t.Fatal("expected error for unknown field on LlmCassette")
	}
	if err := json.Unmarshal([]byte(`{"scenario":"s","capabilities":null,"entries":[]}`), &cas); err == nil {
		t.Fatal("expected error for null capabilities on LlmCassette")
	}
	if err := json.Unmarshal([]byte(`{"scenario":"s","capabilities":["streaming"],"entries":[{"request_digest":"abc","request_digest":"def","response":{"content":[],"finish_reason":{"kind":"end_turn"},"usage":{"input_tokens":0,"output_tokens":0,"cached_tokens":0},"model_id":"m"}}]}`), &cas); err == nil {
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
	if ValidateDialect(cyclicSchema) == nil {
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

// ValidateDialect and IsStrictConformant judge the JSON the adapters send, whatever Go
// types spell the schema.
func TestSchemaJudgedByWireForm(t *testing.T) {
	roundTrip := func(t *testing.T, schema any) any {
		t.Helper()
		b, err := json.Marshal(schema)
		if err != nil {
			t.Fatal(err)
		}
		v, err := decodeAnyPreserveNumbers(b)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	path := func(v *DialectViolation) string {
		if v == nil {
			return "<valid>"
		}
		return v.Path
	}

	typedMinimum := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"a"},
		"properties": map[string]map[string]any{
			"a": {"type": "integer", "minimum": 1},
		},
	}
	typedOpenObject := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"a"},
		"properties":           map[string]map[string]any{"a": {"type": "object"}},
	}
	typedOptional := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"properties":           map[string]map[string]any{"a": {"type": "string"}},
	}
	typedDefs := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"tag"},
		"properties":           map[string]any{"tag": map[string]any{"$ref": "#/$defs/Tag"}},
		"$defs":                map[string]map[string]any{"Tag": {"type": "string"}},
	}
	rawRoot := json.RawMessage(`{"type":"object","additionalProperties":false,"required":["a"],"properties":{"a":{"type":"string"}}}`)

	for name, schema := range map[string]any{
		"typed properties with a minimum":   typedMinimum,
		"typed properties with open object": typedOpenObject,
		"typed properties, none required":   typedOptional,
		"typed $defs":                       typedDefs,
		"json.RawMessage root":              rawRoot,
	} {
		wire := roundTrip(t, schema)
		if got, want := path(ValidateDialect(schema)), path(ValidateDialect(wire)); got != want {
			t.Errorf("%s: ValidateDialect = %s, its JSON form gives %s", name, got, want)
		}
		if got, want := IsStrictConformant(schema), IsStrictConformant(wire); got != want {
			t.Errorf("%s: IsStrictConformant = %v, its JSON form gives %v", name, got, want)
		}
	}

	if v := ValidateDialect(typedMinimum); v == nil || v.Path != "/properties/a" {
		t.Fatalf("typed properties with a minimum: got %v, want a violation at /properties/a", v)
	}
	if IsStrictConformant(typedOptional) {
		t.Fatal("typed properties with an optional field must not be strict")
	}
	if v := ValidateDialect(rawRoot); v != nil {
		t.Fatalf("json.RawMessage root: got %v, want valid", v)
	}
	if v := ValidateDialect(func() {}); v == nil || v.Path != "" {
		t.Fatalf("a schema that does not marshal: got %v, want a violation at the root", v)
	}
	if IsStrictConformant(func() {}) {
		t.Fatal("a schema that does not marshal must not be strict")
	}
}

type recordingObserver struct {
	mu       sync.Mutex
	attempts []AttemptEndEvent
	calls    []CallEndEvent
}

func (r *recordingObserver) OnAttemptEnd(_ context.Context, e AttemptEndEvent) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.attempts = append(r.attempts, e)
}

func (r *recordingObserver) OnCallEnd(_ context.Context, e CallEndEvent) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.calls = append(r.calls, e)
}

// endObserver is told when a call ends.
type endObserver func(CallEndEvent)

func (endObserver) OnAttemptEnd(context.Context, AttemptEndEvent)     {}
func (o endObserver) OnCallEnd(_ context.Context, event CallEndEvent) { o(event) }

// streamEnd is one way a stream ends: with its body, or with a cancel after it, and the outcome that is reported.
type streamEnd struct {
	body    string
	cancel  bool
	outcome CallOutcome
}

// checkTornDownBeforeReport reads a stream that ends as end says: at the one report of its call, none is open.
func checkTornDownBeforeReport(t *testing.T, name string, read func(*ChunkStream), end streamEnd) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, end.body)
	}))
	defer server.Close()
	var egress *httpEgress
	ended := 0
	options := DefaultClientOptions()
	options.Observer = endObserver(func(event CallEndEvent) {
		ended++
		egress.mu.Lock()
		defer egress.mu.Unlock()
		if event.Outcome != end.outcome || egress.running != 0 {
			t.Errorf("%s: %s with %d streams open, want %s", name, event.Outcome, egress.running, end.outcome)
		}
	})
	provider := keyedLoopback(t, server.URL, options)
	egress = provider.(*observedProvider).inner.(*OpenAIChatProvider).egress
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stream, err := chatOf(t, provider).DispatchStream(ctx, pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	if end.cancel {
		cancel()
	}
	read(stream)
	_ = stream.Close()
	if ended != 1 {
		t.Errorf("%s: %d reports", name, ended)
	}
}

// Whatever ends a stream, it is torn down before its call is reported (spec §6.5).
func TestAStreamIsTornDownBeforeItsCallIsReported(t *testing.T) {
	reads := map[string]func(*ChunkStream){
		"Next": func(stream *ChunkStream) {
			for {
				if _, ok, err := stream.Next(); !ok || err != nil {
					return
				}
			}
		},
		"All": func(stream *ChunkStream) {
			for range stream.All() {
				// Only the end of the stream matters.
			}
		},
	}
	for name, read := range reads {
		for _, end := range []streamEnd{
			{openChunk + "data: [DONE]\n\n", false, CallOutcomeOK},
			{openChunk + "data: {\n\n", false, CallOutcomeError},
			{openChunk, true, CallOutcomeError},
		} {
			checkTornDownBeforeReport(t, name, read, end)
		}
	}
}

type panickingObserver struct{}

func (panickingObserver) OnAttemptEnd(context.Context, AttemptEndEvent) { panic("faulty observer") }
func (panickingObserver) OnCallEnd(context.Context, CallEndEvent)       { panic("faulty observer") }

func TestObserverReportsSafeHeadersAndContainsFaults(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Request-Id", "req-log-42")
		w.Header().Set("Set-Cookie", "should-never-log")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"bad"}}`))
	}))
	defer srv.Close()

	cred, _ := NewAPIKeyCredential("sk-log-test")
	defer cred.Close()
	base := srv.URL
	prof, _ := NewProviderProfile(ProviderProfileParams{
		ID:      "openai-log",
		Kind:    ProviderKindOpenAI,
		BaseURL: &base,
	})
	req := LlmRequest{Model: "gpt-6.2-sol", Messages: []Message{UserMessage("hi")}, MaxTokens: 32}

	rec := &recordingObserver{}
	opts := DefaultClientOptions()
	opts.Observer = rec
	prov, err := CreateProvider(prof, cred, opts)
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	defer prov.Close()
	_, wantErr := chatOf(t, prov).Dispatch(context.Background(), req)
	if wantErr == nil || len(rec.attempts) != 1 || len(rec.calls) != 1 {
		t.Fatalf("want one error, one attempt, one call; got err=%v attempts=%d calls=%d", wantErr, len(rec.attempts), len(rec.calls))
	}
	if got := rec.attempts[0].SafeHeaders; got["x-request-id"] != "req-log-42" || len(got) != 1 {
		t.Fatalf("safe headers = %v, want only x-request-id", got)
	}
	if call := rec.calls[0]; call.Outcome != CallOutcomeError || call.ErrorKind != ErrKindStatus || call.Attempts != 1 {
		t.Fatalf("unexpected call event: %+v", call)
	}

	// A panicking observer changes nothing about the result.
	faulty := DefaultClientOptions()
	faulty.Observer = panickingObserver{}
	prov2, err := CreateProvider(prof, cred, faulty)
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	defer prov2.Close()
	_, gotErr := chatOf(t, prov2).Dispatch(context.Background(), req)
	if gotErr == nil || gotErr.Error() != wantErr.Error() {
		t.Fatalf("faulty observer changed the result: got %v, want %v", gotErr, wantErr)
	}
}

type contextObserver struct {
	mu   sync.Mutex
	seen []any
}

type requestIDKey struct{}

func (o *contextObserver) add(ctx context.Context) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.seen = append(o.seen, ctx.Value(requestIDKey{}))
}

func (o *contextObserver) OnAttemptEnd(ctx context.Context, _ AttemptEndEvent) { o.add(ctx) }
func (o *contextObserver) OnCallEnd(ctx context.Context, _ CallEndEvent)       { o.add(ctx) }

func TestObserverGetsTheCallersContext(t *testing.T) {
	var requests atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if requests.Add(1) == 1 {
			w.Header().Set("Retry-After-Ms", "1")
			w.WriteHeader(http.StatusTooManyRequests)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"))
	}))
	defer srv.Close()

	observer := &contextObserver{}
	prov, err := OpenAICompatible(srv.URL, "", WithClientOptions(ClientOptions{Observer: observer}))
	if err != nil {
		t.Fatalf("OpenAICompatible: %v", err)
	}
	defer prov.Close()
	ctx := context.WithValue(context.Background(), requestIDKey{}, "req-7")
	stream, err := chatOf(t, prov).DispatchStream(ctx, LlmRequest{Model: "m", Messages: []Message{UserMessage("hi")}, MaxTokens: 16})
	if err != nil {
		t.Fatalf("DispatchStream: %v", err)
	}
	if _, err := CollectStream(stream, nil); err != nil {
		t.Fatalf("CollectStream: %v", err)
	}
	if want := []any{"req-7", "req-7", "req-7"}; !reflect.DeepEqual(observer.seen, want) {
		t.Fatalf("contexts = %v, want %v", observer.seen, want)
	}
}

func TestConcreteConstructorRefusesAnObserver(t *testing.T) {
	cred, _ := NewAPIKeyCredential("sk-observer-refusal")
	defer cred.Close()
	base := "http://127.0.0.1:1"
	prof, _ := NewProviderProfile(ProviderProfileParams{
		ID:      "openai-refusal",
		Kind:    ProviderKindOpenAI,
		BaseURL: &base,
	})
	opts := DefaultClientOptions()
	opts.Observer = &recordingObserver{}
	prov, err := NewOpenAIResponsesProvider(prof, cred, opts)
	var le *LlmProviderError
	if !errors.As(err, &le) || le.KindStr() != "configuration" || prov != nil {
		t.Fatalf("concrete constructor must refuse an observer with configuration, got %v", err)
	}
	viaFactory, ferr := CreateProvider(prof, cred, opts)
	if ferr != nil {
		t.Fatalf("CreateProvider with an observer must work: %v", ferr)
	}
	viaFactory.Close()
}

func TestHardeningAdapterAndEgressEdgeCases(t *testing.T) {
	t.Run("encodePathSegment encodes dot segments", hardeningEncodePathSegmentDots)
	t.Run("Vertex global location", hardeningVertexGlobalEndpoint)
	t.Run("Close during a 429 retry sleep", hardeningCloseDuringRetrySleep)
	t.Run("Chat tool index reused and truncated tool", hardeningChatToolIndexReuse)
	t.Run("Responses SSE type fallback and mid-stream error", hardeningResponsesTypeFallback)
}

// hardeningEncodePathSegmentDots: encodePathSegment encodes dot segments.
func hardeningEncodePathSegmentDots(t *testing.T) {
	if got := encodePathSegment("."); got != "%2E" {
		t.Fatalf("encodePathSegment(\".\") = %q, want %%2E", got)
	}
	if got := encodePathSegment(".."); got != "%2E%2E" {
		t.Fatalf("encodePathSegment(\"..\") = %q, want %%2E%%2E", got)
	}
}

// hardeningVertexGlobalEndpoint: Gemini Vertex location == "global" defaults to https://aiplatform.googleapis.com.
func hardeningVertexGlobalEndpoint(t *testing.T) {
	tok := "ya29.global"
	cred, err := NewGCPADCCredential("my-proj", "global", &tok)
	if err != nil {
		t.Fatalf("NewGCPADCCredential: %v", err)
	}
	defer cred.Close()
	prof, _ := NewProviderProfile(ProviderProfileParams{ID: "vertex-global", Kind: ProviderKindGemini})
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
}

// hardeningCloseDuringRetrySleep: OpenAIResponsesProvider.Close() during 429 retry sleep fails closed immediately on
// retry.
func hardeningCloseDuringRetrySleep(t *testing.T) {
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
	rProf, _ := NewProviderProfile(ProviderProfileParams{ID: "o-retry", Kind: ProviderKindOpenAI, BaseURL: &rBase})
	rOpts := DefaultClientOptions()
	var err error
	provToClose, err = NewOpenAIResponsesProvider(rProf, oCred, rOpts)
	if err != nil {
		t.Fatalf("NewOpenAIResponsesProvider: %v", err)
	}
	_, err = chatOf(t, provToClose).Dispatch(context.Background(), LlmRequest{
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
}

// hardeningChatToolIndexReuse: OpenAI Chat: new id on same index closes prior tool first; truncated tool on
// finish_reason=length dropped.
func hardeningChatToolIndexReuse(t *testing.T) {
	tr := &chatStreamTranslator{kind: ProviderKindOpenAICompatible, model: "gpt-6-luna"}
	agg := NewStreamAggregator()
	_ = agg.Push(ModelIDChunk{Model: "gpt-6-luna"})
	chatResp := chatStreamFramesResponse(t, tr, agg, []string{
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"a","arguments":"{\"x\":1}"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"b","arguments":"{\"y\":"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}`,
		`[DONE]`,
	})
	if len(chatResp.Content) != 1 {
		t.Fatalf("expected 1 completed tool and 1 dropped truncated tool, got %d", len(chatResp.Content))
	}
	if _, ok := chatResp.FinishReason.(FinishReasonMaxTokens); !ok {
		t.Fatalf("expected FinishReasonMaxTokens, got %T", chatResp.FinishReason)
	}
}

// hardeningResponsesTypeFallback: OpenAI Responses SSE falls back to JSON "type" when event: is absent and maps
// mid-stream error.
func hardeningResponsesTypeFallback(t *testing.T) {
	rtr := &responsesStreamTranslator{model: "gpt-6.2-sol", openItems: make(map[uint64]string)}
	chks, err := rtr.translate(SSEEvent{Data: `{"type":"response.output_text.delta","delta":"hello"}`})
	if err != nil || len(chks) != 1 {
		t.Fatalf("expected fallback to JSON type, got chunks=%v err=%v", chks, err)
	}
	_, err = rtr.translate(SSEEvent{Data: `{"type":"error","code":"server_error","message":"boom"}`})
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindTransient || pe.Status != 0 {
		t.Fatalf("expected Transient without a status on Responses mid-stream server_error, got %v", err)
	}
}

func TestDirectVendorFactoriesAndSecretZeroing(t *testing.T) {
	// 1. All 7 factories succeed with valid arguments and support WithClientOptions (WithBaseURL on the five with a vendor default).
	var customOpts ClientOptions = DefaultClientOptions()
	// An empty override is set: a chat with no capabilities, not the adapter's defaults.
	customOpts.ChatCapabilitiesOverride = NewChatCapabilitySet()

	openaiProv, err := OpenAI("sk-openai-direct-secret", WithBaseURL("http://127.0.0.1:9999"), WithClientOptions(customOpts))
	if err != nil {
		t.Fatalf("OpenAI factory failed: %v", err)
	}
	openaiChat := chatOf(t, openaiProv)
	if openaiProv.Kind() != ProviderKindOpenAI || openaiProv.AuthMode() != AuthModeAPIKey || openaiChat.MinOutputTokens() != 16 {
		t.Fatalf("unexpected OpenAI provider metadata: kind=%s auth=%s min=%d", openaiProv.Kind(), openaiProv.AuthMode(), openaiChat.MinOutputTokens())
	}
	if caps := openaiChat.Capabilities(); len(caps) != 0 {
		t.Fatalf("expected the empty ChatCapabilitiesOverride to apply on OpenAI factory, got %v", caps.Sorted())
	}
	closeAndAssertSecretWiped(t, "OpenAI", openaiProv, openaiProv.(*OpenAIResponsesProvider).authHeader.b)

	geminiProv, err := Gemini("AIza-direct-secret")
	if err != nil {
		t.Fatalf("Gemini factory failed: %v", err)
	}
	assertDirectFactoryMode(t, "Gemini", geminiProv, ProviderKindGemini, AuthModeAPIKey)
	closeAndAssertSecretWiped(t, "Gemini", geminiProv, geminiProv.(*GeminiProvider).authHeaderVal.b)

	vertexProv, err := GeminiVertex("my-gcp-project", "europe-west4", "ya29.direct-vertex-token")
	if err != nil {
		t.Fatalf("GeminiVertex factory failed: %v", err)
	}
	assertDirectFactoryMode(t, "GeminiVertex", vertexProv, ProviderKindGemini, AuthModeGCPADC)
	closeAndAssertSecretWiped(t, "GeminiVertex", vertexProv, vertexProv.(*GeminiProvider).authHeaderVal.b)

	anthProv, err := Anthropic("sk-ant-direct-secret")
	if err != nil {
		t.Fatalf("Anthropic factory failed: %v", err)
	}
	assertDirectFactoryMode(t, "Anthropic", anthProv, ProviderKindAnthropic, AuthModeAPIKey)
	closeAndAssertSecretWiped(t, "Anthropic", anthProv, anthProv.(*AnthropicProvider).authHeaderVal.b)

	orProv, err := OpenRouter("sk-or-direct-secret")
	if err != nil {
		t.Fatalf("OpenRouter factory failed: %v", err)
	}
	assertDirectFactoryMode(t, "OpenRouter", orProv, ProviderKindOpenRouter, AuthModeAPIKey)
	closeAndAssertSecretWiped(t, "OpenRouter", orProv, orProv.(*OpenAIChatProvider).authHeader.b)

	// OpenAICompatible: keyless loopback succeeds, authenticated remote succeeds.
	localProv, err := OpenAICompatible("http://127.0.0.1:11434", "")
	if err != nil {
		t.Fatalf("OpenAICompatible keyless loopback failed: %v", err)
	}
	assertDirectFactoryMode(t, "keyless loopback", localProv, ProviderKindOpenAICompatible, AuthModeUnspecified)
	_ = localProv.Close()

	remoteCompat, err := OpenAICompatible("https://inference.example.com", "sk-compat-secret")
	if err != nil {
		t.Fatalf("OpenAICompatible authenticated remote failed: %v", err)
	}
	if remoteCompat.AuthMode() != AuthModeAPIKey {
		t.Fatalf("expected AuthModeAPIKey, got %s", remoteCompat.AuthMode())
	}
	closeAndAssertSecretWiped(t, "OpenAICompatible", remoteCompat, remoteCompat.(*OpenAIChatProvider).authHeader.b)

	azureProv, err := AzureOpenAI("https://my-res.openai.azure.com", "gpt-6-luna", "2024-10-21", "az-direct-secret")
	if err != nil {
		t.Fatalf("AzureOpenAI factory failed: %v", err)
	}
	assertDirectFactoryMode(t, "AzureOpenAI", azureProv, ProviderKindOpenAICompatible, AuthModeAPIKey)
	closeAndAssertSecretWiped(t, "AzureOpenAI", azureProv, azureProv.(*OpenAIChatProvider).authHeader.b)

	// 2. Fail-closed checks across direct factories.
	assertConfigErr := func(name string, err error) {
		t.Helper()
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
			t.Fatalf("%s: expected ErrKindConfiguration, got %v", name, err)
		}
	}

	_, err = OpenAI("")
	assertConfigErr("OpenAI empty key", err)
	_, err = OpenAI("sk-bad\r\nkey")
	assertConfigErr("OpenAI CRLF key", err)
	_, err = OpenAI("sk-ok", WithBaseURL("http://api.example.com"))
	assertConfigErr("OpenAI insecure non-loopback http", err)
	_, err = Gemini("   ")
	assertConfigErr("Gemini blank key", err)
	_, err = GeminiVertex("my-proj", "europe-west4", "")
	assertConfigErr("GeminiVertex empty access_token", err)
	_, err = GeminiVertex("my-proj", "europe-west4", "   ")
	assertConfigErr("GeminiVertex whitespace access_token", err)
	_, err = GeminiVertex("../evil", "europe-west4", "ya29.tok")
	assertConfigErr("GeminiVertex invalid project", err)
	_, err = Anthropic("")
	assertConfigErr("Anthropic empty key", err)
	_, err = OpenRouter("")
	assertConfigErr("OpenRouter empty key", err)
	_, err = OpenAICompatible("https://remote.example.com", "")
	assertConfigErr("OpenAICompatible remote without key", err)
	_, err = OpenAICompatible("http://127.0.0.1:11434", "   ")
	assertConfigErr("OpenAICompatible whitespace key", err)
	_, err = OpenAICompatible("http://remote.example.com", "sk-ok")
	assertConfigErr("OpenAICompatible non-loopback http", err)
	_, err = AzureOpenAI("https://my-res.openai.azure.com", "..", "2024-10-21", "az-key")
	assertConfigErr("AzureOpenAI dot-segment deployment", err)
	_, err = AzureOpenAI("https://my-res.openai.azure.com", "dep", "", "az-key")
	assertConfigErr("AzureOpenAI empty api_version", err)
}

// closeAndAssertSecretWiped closes the provider and checks that every byte of its secret, backing, is zero.
func closeAndAssertSecretWiped(t *testing.T, label string, prov Provider, backing []byte) {
	t.Helper()
	_ = prov.Close()
	for i, b := range backing {
		if b != 0 {
			t.Fatalf("expected %s secret byte %d zeroed on Close(), got %d", label, i, b)
		}
	}
}

// assertDirectFactoryMode checks the kind and the auth mode of a provider a direct factory made.
func assertDirectFactoryMode(t *testing.T, label string, prov Provider, kind ProviderKind, auth ProviderAuthMode) {
	t.Helper()
	if prov.Kind() != kind || prov.AuthMode() != auth {
		t.Fatalf("unexpected %s metadata: kind=%s auth=%s", label, prov.Kind(), prov.AuthMode())
	}
}

func TestClosedProviderOrderAcrossAllProviders(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	openaiProv, err := OpenAI("sk-closed-oai", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatalf("OpenAI: %v", err)
	}
	chatKeyless, err := OpenAICompatible(srv.URL, "")
	if err != nil {
		t.Fatalf("OpenAICompatible: %v", err)
	}
	geminiProv, err := Gemini("gem-closed", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatalf("Gemini: %v", err)
	}
	anthProv, err := Anthropic("ant-closed", WithBaseURL(srv.URL))
	if err != nil {
		t.Fatalf("Anthropic: %v", err)
	}
	replayProv := NewReplayProvider(ProviderKindOpenAI, LlmCassette{
		Scenario:     "closed-test",
		Capabilities: NewChatCapabilitySet(),
		Entries:      []CassetteEntry{},
	})

	providers := []struct {
		name string
		prov Provider
	}{
		{"openai", openaiProv},
		{"openai_compatible_keyless", chatKeyless},
		{"gemini", geminiProv},
		{"anthropic", anthProv},
		{"replay", replayProv},
	}

	// Request that would fail pre-flight (empty model, 0 max_tokens, streaming/tools) if pre-flight ran first.
	invalidReq := LlmRequest{
		Model:     "",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 0,
	}

	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()

	for _, tc := range providers {
		assertClosedProviderOrder(t, cancelledCtx, tc.name, tc.prov, invalidReq)
	}

	if hits.Load() != 0 {
		t.Fatalf("expected 0 HTTP requests from closed providers, got %d", hits.Load())
	}
}

// assertClosedProviderOrder closes the provider, then checks that a cancelled context beats closed and that closed
// beats pre-flight, on Dispatch, DispatchStream and ListModels.
func assertClosedProviderOrder(t *testing.T, cancelledCtx context.Context, name string, prov Provider, invalidReq LlmRequest) {
	t.Helper()
	if err := prov.Close(); err != nil {
		t.Fatalf("%s Close: %v", name, err)
	}

	// Cancelled beats closed on Dispatch, DispatchStream, ListModels.
	var pe *LlmProviderError
	if _, err := chatOf(t, prov).Dispatch(cancelledCtx, invalidReq); !errors.As(err, &pe) || pe.Kind != ErrKindCancelled {
		t.Fatalf("%s Dispatch(cancelled after close): expected cancelled, got %v", name, err)
	}
	if _, err := chatOf(t, prov).DispatchStream(cancelledCtx, invalidReq); !errors.As(err, &pe) || pe.Kind != ErrKindCancelled {
		t.Fatalf("%s DispatchStream(cancelled after close): expected cancelled, got %v", name, err)
	}
	if _, err := prov.ListModels(cancelledCtx); !errors.As(err, &pe) || pe.Kind != ErrKindCancelled {
		t.Fatalf("%s ListModels(cancelled after close): expected cancelled, got %v", name, err)
	}

	// Closed beats pre-flight on Dispatch, DispatchStream, and fails closed on ListModels.
	if _, err := chatOf(t, prov).Dispatch(context.Background(), invalidReq); !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration || !strings.Contains(pe.Message, "closed") {
		t.Fatalf("%s Dispatch(closed): expected configuration('closed'), got %v", name, err)
	}
	if _, err := chatOf(t, prov).DispatchStream(context.Background(), invalidReq); !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration || !strings.Contains(pe.Message, "closed") {
		t.Fatalf("%s DispatchStream(closed): expected configuration('closed'), got %v", name, err)
	}
	if _, err := prov.ListModels(context.Background()); !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration || !strings.Contains(pe.Message, "closed") {
		t.Fatalf("%s ListModels(closed): expected configuration('closed'), got %v", name, err)
	}
}

// channelStream is a ChunkStream of the items on ch, whose Close calls closeFn: a test sees that it was closed.
func channelStream(ch <-chan chunkItem[StreamingChunk], closeFn func()) *ChunkStream {
	return &ChunkStream{r: newChunkReader(context.Background(), ch, closeFn, isOutputChunk)}
}

func TestCollectStreamContract(t *testing.T) {
	t.Run("nil stream fails closed", collectStreamContractNilStream)
	t.Run("nil callback closes and finalizes", collectStreamContractNilCallback)
	t.Run("push before callback", collectStreamContractPushBeforeCallback)
	t.Run("finalize error", collectStreamContractFinalizeError)
	t.Run("stream error", collectStreamContractStreamError)
	t.Run("panic in onChunk", collectStreamContractCallbackPanic)
}

// collectStreamContractNilStream: a nil stream fails closed with configuration error.
func collectStreamContractNilStream(t *testing.T) {
	if _, err := CollectStream(nil, nil); err == nil {
		t.Fatal("expected error for nil stream")
	} else {
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
			t.Fatalf("expected ErrKindConfiguration for nil stream, got %v", err)
		}
	}
}

// collectStreamContractNilCallback: normal collection with nil callback closes stream and returns finalized response.
func collectStreamContractNilCallback(t *testing.T) {
	var closed atomic.Bool
	ch1 := make(chan chunkItem[StreamingChunk], 4)
	ch1 <- chunkItem[StreamingChunk]{chunk: ModelIDChunk{Model: "gpt-6-luna"}}
	ch1 <- chunkItem[StreamingChunk]{chunk: TextDeltaChunk{Text: "Hello "}}
	ch1 <- chunkItem[StreamingChunk]{chunk: TextDeltaChunk{Text: "world"}}
	ch1 <- chunkItem[StreamingChunk]{chunk: MessageDeltaChunk{FinishReason: FinishReasonEndTurn{}, Usage: &TokenUsage{InputTokens: new(uint64(2)), OutputTokens: new(uint64(3))}}}
	close(ch1)
	s1 := channelStream(ch1, func() { closed.Store(true) })

	resp, err := CollectStream(s1, nil)
	if err != nil {
		t.Fatalf("CollectStream(nil callback): %v", err)
	}
	if !closed.Load() {
		t.Fatal("expected stream.Close() to be called")
	}
	if resp.Text() != "Hello world" || resp.ModelID != "gpt-6-luna" {
		t.Fatalf("unexpected CollectStream response: %+v", resp)
	}
}

// collectStreamContractPushBeforeCallback: an invalid chunk returns ErrKindParse, does NOT invoke onChunk for the bad
// chunk, and closes stream.
func collectStreamContractPushBeforeCallback(t *testing.T) {
	var closed atomic.Bool
	ch2 := make(chan chunkItem[StreamingChunk], 3)
	ch2 <- chunkItem[StreamingChunk]{chunk: TextDeltaChunk{Text: "ok"}}
	ch2 <- chunkItem[StreamingChunk]{chunk: ToolUseDeltaChunk{PartialArgs: "{}"}} // unstarted_tool_use_delta
	ch2 <- chunkItem[StreamingChunk]{chunk: MessageDeltaChunk{FinishReason: FinishReasonEndTurn{}}}
	close(ch2)
	s2 := channelStream(ch2, func() { closed.Store(true) })

	var seenKinds []string
	_, err := CollectStream(s2, func(c StreamingChunk) {
		seenKinds = append(seenKinds, c.StreamingChunkKind())
	})
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindParse {
		t.Fatalf("expected ErrKindParse on invalid chunk, got %v", err)
	}
	if !closed.Load() {
		t.Fatal("expected stream.Close() on aggregator push error")
	}
	if len(seenKinds) != 1 || seenKinds[0] != "text_delta" {
		t.Fatalf("expected onChunk only for valid chunk prior to push error, got %v", seenKinds)
	}
}

// collectStreamContractFinalizeError: a finalize error (missing_finish_reason) maps to ErrKindParse and closes stream.
func collectStreamContractFinalizeError(t *testing.T) {
	var closed atomic.Bool
	ch3 := make(chan chunkItem[StreamingChunk], 1)
	ch3 <- chunkItem[StreamingChunk]{chunk: TextDeltaChunk{Text: "no finish"}}
	close(ch3)
	s3 := channelStream(ch3, func() { closed.Store(true) })
	_, err := CollectStream(s3, nil)
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindParse {
		t.Fatalf("expected ErrKindParse on missing finish reason, got %v", err)
	}
	if !closed.Load() {
		t.Fatal("expected stream.Close() on finalize error")
	}
}

// collectStreamContractStreamError: a stream error propagates and closes stream.
func collectStreamContractStreamError(t *testing.T) {
	var closed atomic.Bool
	ch4 := make(chan chunkItem[StreamingChunk], 1)
	ch4 <- chunkItem[StreamingChunk]{err: NewUpstreamTimeoutError(TimeoutPhaseStreamIdle)}
	close(ch4)
	s4 := channelStream(ch4, func() { closed.Store(true) })
	_, err := CollectStream(s4, nil)
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindUpstreamTimeout || pe.Phase != TimeoutPhaseStreamIdle {
		t.Fatalf("expected stream_idle timeout, got %v", err)
	}
	if !closed.Load() {
		t.Fatal("expected stream.Close() on stream error")
	}
}

// collectStreamContractCallbackPanic: a panic inside onChunk still guarantees stream.Close().
func collectStreamContractCallbackPanic(t *testing.T) {
	var closed atomic.Bool
	ch5 := make(chan chunkItem[StreamingChunk], 2)
	ch5 <- chunkItem[StreamingChunk]{chunk: TextDeltaChunk{Text: "boom"}}
	close(ch5)
	s5 := channelStream(ch5, func() { closed.Store(true) })
	var recovered any
	func() {
		defer func() { recovered = recover() }()
		_, _ = CollectStream(s5, func(StreamingChunk) {
			panic("callback panic")
		})
	}()
	if recovered != "callback panic" {
		t.Fatalf("expected panic to propagate, got %v", recovered)
	}
	if !closed.Load() {
		t.Fatal("expected stream.Close() even when onChunk panics")
	}
}

func TestListModelsMalformedAndRecordingDelegation(t *testing.T) {
	// Malformed JSON / missing array / empty id fail closed with ErrKindParse.
	bodies := []struct {
		name string
		kind ProviderKind
		body string
	}{
		{"openai_not_json", ProviderKindOpenAI, "not-json"},
		{"openai_missing_data", ProviderKindOpenAI, `{}`},
		{"openai_empty_id", ProviderKindOpenAI, `{"data":[{"id":""}]}`},
		{"gemini_missing_models", ProviderKindGemini, `{}`},
		{"gemini_prefix_only_name", ProviderKindGemini, `{"models":[{"name":"models/"}]}`},
		{"anthropic_missing_data", ProviderKindAnthropic, `{}`},
		{"anthropic_empty_id", ProviderKindAnthropic, `{"data":[{"id":""}]}`},
	}

	for _, tc := range bodies {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(tc.body))
		}))
		var prov Provider
		var err error
		switch tc.kind {
		case ProviderKindOpenAI:
			prov, err = OpenAI("sk-test", WithBaseURL(srv.URL))
		case ProviderKindGemini:
			prov, err = Gemini("gem-test", WithBaseURL(srv.URL))
		case ProviderKindAnthropic:
			prov, err = Anthropic("ant-test", WithBaseURL(srv.URL))
		}
		if err != nil {
			srv.Close()
			t.Fatalf("%s create provider: %v", tc.name, err)
		}
		_, listErr := prov.ListModels(context.Background())
		_ = prov.Close()
		srv.Close()
		if !providerErrorIsKind(listErr, ErrKindParse) {
			t.Fatalf("%s: expected ErrKindParse, got %v", tc.name, listErr)
		}
	}

	// RecordingProvider delegates ListModels to inner.
	okSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"gpt-6-luna"}]}`))
	}))
	defer okSrv.Close()

	inner, err := OpenAI("sk-rec-test", WithBaseURL(okSrv.URL))
	if err != nil {
		t.Fatalf("OpenAI: %v", err)
	}
	rec := NewRecordingProvider(inner)
	defer rec.Close()

	models, err := rec.ListModels(context.Background())
	if err != nil || len(models) != 1 || models[0].ID != "gpt-6-luna" {
		t.Fatalf("expected RecordingProvider.ListModels delegation, got models=%+v err=%v", models, err)
	}

	// It gives out those of inner, which end with it.
	embedder, ok := rec.Embedder()
	if !ok {
		t.Fatal("RecordingProvider gives out no embedder")
	}
	transcriber, ok := rec.Transcriber()
	if !ok {
		t.Fatal("RecordingProvider gives out no transcriber")
	}
	generator, ok := rec.ImageGenerator()
	if !ok {
		t.Fatal("RecordingProvider gives out no image generator")
	}
	// OpenAI has none, and the recorder gives out what its inner provider has.
	if _, ok := rec.SpeechGenerator(); ok {
		t.Fatal("RecordingProvider gives out a speech generator its inner provider lacks")
	}
	_ = rec.Close()
	_, err = embedder.Embed(context.Background(), EmbeddingRequest{Model: "m", Inputs: []string{"hi"}})
	if !providerErrorIsKind(err, ErrKindConfiguration) {
		t.Fatalf("expected configuration after close, got %v", err)
	}
	audio := Base64Source{MediaType: "audio/wav", Data: "UklGRg=="}
	_, err = transcriber.Transcribe(context.Background(), TranscriptionRequest{Model: "m", Audio: audio})
	if !providerErrorIsKind(err, ErrKindConfiguration) {
		t.Fatalf("expected configuration after close, got %v", err)
	}
	_, err = generator.GenerateImage(context.Background(), ImageRequest{Model: "m", Prompt: "a circle"})
	if !providerErrorIsKind(err, ErrKindConfiguration) {
		t.Fatalf("expected configuration after close, got %v", err)
	}
}

// providerErrorIsKind reports whether err is an LlmProviderError of the kind.
func providerErrorIsKind(err error, kind LlmProviderErrorKind) bool {
	var pe *LlmProviderError
	return errors.As(err, &pe) && pe.Kind == kind
}

func TestResponseAndMessageHelperEdgeCases(t *testing.T) {
	// ToAssistantMessage returns a copy of Content slice (mutating it does not mutate resp.Content).
	resp := LlmResponse{
		Content:      []ContentBlock{TextBlock{Text: "hello"}},
		FinishReason: FinishReasonEndTurn{},
		ModelID:      "gpt-6-luna",
	}
	msg := resp.ToAssistantMessage()
	msg.Content[0] = TextBlock{Text: "mutated"}
	if resp.Text() != "hello" {
		t.Fatalf("ToAssistantMessage aliased response content slice")
	}

	// ToolUses returns non-nil empty slice when none exist.
	if uses := resp.ToolUses(); uses == nil || len(uses) != 0 {
		t.Fatalf("expected non-nil empty slice from ToolUses(), got %#v", uses)
	}

	// DecodeJSON rejects trailing garbage with ErrKindParse.
	trailing := LlmResponse{
		Content:      []ContentBlock{TextBlock{Text: `{"ok":true} extra`}},
		FinishReason: FinishReasonEndTurn{},
		ModelID:      "gpt-6-luna",
	}
	var dst map[string]any
	err := trailing.DecodeJSON(&dst)
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindParse {
		t.Fatalf("expected ErrKindParse on trailing JSON tokens, got %v", err)
	}

	// OpenAICompatible and AzureOpenAI refuse WithBaseURL fail-closed.
	if _, err := OpenAICompatible("http://127.0.0.1:11434", "", WithBaseURL("https://other.example.com")); !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("expected ErrKindConfiguration when WithBaseURL passed to OpenAICompatible, got %v", err)
	}
	if _, err := AzureOpenAI("https://example.openai.azure.com", "gpt-6-luna", "2024-10-21", "az-key", WithBaseURL("https://other.example.com")); !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("expected ErrKindConfiguration when WithBaseURL passed to AzureOpenAI, got %v", err)
	}
}

func TestProviderCredentialRequirement(t *testing.T) {
	str := func(s string) *string { return &s }
	cases := []struct {
		name    string
		params  ProviderProfileParams
		wantErr bool
	}{
		{"hosted openai", ProviderProfileParams{ID: "a", Kind: ProviderKindOpenAI}, true},
		{"hosted gemini", ProviderProfileParams{ID: "a", Kind: ProviderKindGemini}, true},
		{"hosted anthropic", ProviderProfileParams{ID: "a", Kind: ProviderKindAnthropic}, true},
		{"hosted openrouter", ProviderProfileParams{ID: "a", Kind: ProviderKindOpenRouter}, true},
		{"remote compatible", ProviderProfileParams{ID: "a", Kind: ProviderKindOpenAICompatible, BaseURL: str("https://llm.example.com")}, true},
		{"loopback compatible", ProviderProfileParams{ID: "a", Kind: ProviderKindOpenAICompatible, BaseURL: str("http://127.0.0.1:11434")}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			prof, err := NewProviderProfile(c.params)
			if err != nil {
				t.Fatalf("NewProviderProfile: %v", err)
			}
			prov, err := CreateProvider(prof, nil, DefaultClientOptions())
			if !c.wantErr {
				if err != nil {
					t.Fatalf("expected a keyless provider, got %v", err)
				}
				_ = prov.Close()
				return
			}
			var pe *LlmProviderError
			if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
				t.Fatalf("expected configuration error, got %v", err)
			}
		})
	}
}

func TestOneCredentialBuildsManyProviders(t *testing.T) {
	cred, err := NewAPIKeyCredential("sk-shared")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cred.Close() }()
	for _, id := range []string{"or-claude", "or-cheap"} {
		prof, err := NewProviderProfile(ProviderProfileParams{ID: id, Kind: ProviderKindOpenRouter})
		if err != nil {
			t.Fatal(err)
		}
		prov, err := CreateProvider(prof, cred, DefaultClientOptions())
		if err != nil {
			t.Fatalf("%s: %v", id, err)
		}
		_ = prov.Close()
	}
}

// A pointer to a variant of a closed type satisfies its interface but matches no adapter case, so it
// would be silently ignored (&ToolChoiceNone{} would not forbid tools). Requests that carry one, or a
// nil content block, fail closed before any network call; a stream that carries one is a parse error,
// not a panic.
// A non-finite sampling value is refused pre-flight (spec §2.5 step 6): JSON cannot carry it, and
// json.Marshal would otherwise fail when the request is sent.
func TestNonFiniteSamplingFailsPreflight(t *testing.T) {
	prov, err := OpenAICompatible("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatalf("OpenAICompatible: %v", err)
	}
	defer prov.Close()
	nan, inf, negInf := math.NaN(), math.Inf(1), math.Inf(-1)
	for name, sampling := range map[string]Sampling{
		"NaN temperature":      {Temperature: &nan},
		"infinite temperature": {Temperature: &inf},
		"-infinite top_p":      {TopP: &negInf},
		"NaN top_p":            {TopP: &nan},
	} {
		req := LlmRequest{Model: "m", MaxTokens: 16, Messages: []Message{UserMessage("hi")}, Sampling: sampling}
		err := PreflightCheck(context.Background(), chatOf(t, prov), prov.Kind(), prov.AuthMode(), req, false)
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.KindStr() != "configuration" {
			t.Errorf("%s: expected a configuration error, got %v", name, err)
		}
	}
	temp, topP := 0.7, 1.0
	req := LlmRequest{Model: "m", MaxTokens: 16, Messages: []Message{UserMessage("hi")}, Sampling: Sampling{Temperature: &temp, TopP: &topP}}
	if err := PreflightCheck(context.Background(), chatOf(t, prov), prov.Kind(), prov.AuthMode(), req, false); err != nil {
		t.Errorf("finite sampling values must pass: %v", err)
	}
}

func TestPointerVariantsOfClosedTypesFailClosed(t *testing.T) {
	cred, err := NewAPIKeyCredential("sk-ant-pointer-variants-1")
	if err != nil {
		t.Fatalf("NewAPIKeyCredential: %v", err)
	}
	defer cred.Close()
	prof, err := NewProviderProfile(ProviderProfileParams{ID: "p-ptr", Kind: ProviderKindAnthropic})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	prov, err := NewAnthropicProvider(prof, cred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("NewAnthropicProvider: %v", err)
	}
	defer prov.Close()

	base := func() LlmRequest {
		return LlmRequest{Model: "claude-test", MaxTokens: 64, Messages: []Message{UserMessage("hi")}}
	}
	cases := map[string]func(*LlmRequest){
		"pointer tool choice":     func(r *LlmRequest) { r.ToolChoice = &ToolChoiceNone{} },
		"nil provider tool":       func(r *LlmRequest) { r.ProviderTools = []ProviderTool{nil} },
		"pointer provider tool":   func(r *LlmRequest) { r.ProviderTools = []ProviderTool{&WebSearchTool{}} },
		"pointer response format": func(r *LlmRequest) { r.ResponseFormat = &ResponseFormatAuto{} },
		"pointer content block": func(r *LlmRequest) {
			r.Messages = []Message{{Role: RoleUser, Content: []ContentBlock{&TextBlock{Text: "hi"}}}}
		},
		"image without a source": func(r *LlmRequest) {
			r.Messages = []Message{{Role: RoleUser, Content: []ContentBlock{ImageBlock{}}}}
		},
		"pointer document source": func(r *LlmRequest) {
			source := &URLSource{URL: "https://example.com/a.pdf"}
			r.Messages = []Message{{Role: RoleUser, Content: []ContentBlock{DocumentBlock{Source: source}}}}
		},
		"nil content block": func(r *LlmRequest) { r.Messages = []Message{{Role: RoleUser, Content: []ContentBlock{nil}}} },
		"unknown role": func(r *LlmRequest) {
			r.Messages = append(r.Messages, Message{Role: Role("tool"), Content: []ContentBlock{TextBlock{Text: "x"}}})
		},
		"empty role": func(r *LlmRequest) {
			r.Messages = append(r.Messages, Message{Content: []ContentBlock{TextBlock{Text: "and tomorrow?"}}})
		},
		"unknown reasoning": func(r *LlmRequest) {
			effort := ReasoningEffort("ultra")
			r.Reasoning = &effort
		},
	}
	for name, mutate := range cases {
		req := base()
		mutate(&req)
		err := PreflightCheck(context.Background(), chatOf(t, prov), prov.Kind(), prov.AuthMode(), req, false)
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.KindStr() != "configuration" {
			t.Errorf("%s: expected a configuration error, got %v", name, err)
		}
	}
	if err := PreflightCheck(context.Background(), chatOf(t, prov), prov.Kind(), prov.AuthMode(), base(), false); err != nil {
		t.Errorf("a plain value request must pass: %v", err)
	}

	agg := NewStreamAggregator()
	for name, chunk := range map[string]StreamingChunk{"nil": nil, "pointer": &TextDeltaChunk{Text: "x"}} {
		if err := agg.Push(chunk); err == nil {
			t.Errorf("%s chunk: expected an error", name)
		}
	}
	// Through CollectStream the same stream surfaces as a parse error.
	items := make(chan chunkItem[StreamingChunk], 1)
	items <- chunkItem[StreamingChunk]{chunk: &TextDeltaChunk{Text: "x"}}
	close(items)
	stream := channelStream(items, func() {})
	if _, err := CollectStream(stream, nil); err == nil {
		t.Error("CollectStream: expected an error for a pointer chunk")
	} else {
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.KindStr() != "parse" {
			t.Errorf("CollectStream: expected a parse error, got %v", err)
		}
	}
}

// A finish reason in a message_delta chunk is held to the same rule as the chunk: a pointer to a variant would pass
// Finalize's value switch, so an open tool call would be dropped and the answer reported ok, where spec §4.2 says
// unterminated_tool_use.
func TestPointerFinishReasonFailsClosed(t *testing.T) {
	for name, reason := range map[string]FinishReason{
		"pointer":       &FinishReasonEndTurn{},
		"nil pointer":   (*FinishReasonEndTurn)(nil),
		"pointer other": &FinishReasonFiltered{},
	} {
		agg := NewStreamAggregator()
		if err := agg.Push(ToolUseStartChunk{ID: "c1", Name: "lookup"}); err != nil {
			t.Fatalf("%s: tool_use_start: %v", name, err)
		}
		if err := agg.Push(MessageDeltaChunk{FinishReason: reason}); err == nil {
			resp, finalizeErr := agg.Finalize()
			t.Errorf("%s: Push accepted %T; Finalize gave %v, %v", name, reason, resp, finalizeErr)
		}
	}

	// A value is accepted, and a delta without a finish reason only states usage.
	agg := NewStreamAggregator()
	for _, chunk := range []StreamingChunk{
		TextDeltaChunk{Text: "hi"},
		MessageDeltaChunk{FinishReason: FinishReasonEndTurn{}},
		MessageDeltaChunk{Usage: &TokenUsage{InputTokens: new(uint64(1)), OutputTokens: new(uint64(1))}},
	} {
		if err := agg.Push(chunk); err != nil {
			t.Fatalf("Push(%T): %v", chunk, err)
		}
	}
	resp, err := agg.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	if _, ok := resp.FinishReason.(FinishReasonEndTurn); !ok || resp.Text() != "hi" {
		t.Errorf("unexpected response: %+v", resp)
	}
}

// ClientOptions validation (spec §6.1): negative values and bad OpenRouter headers fail closed before any
// provider exists; the zero value of a duration means "use the default".
func TestClientOptionsValidation(t *testing.T) {
	blank, multiline, nonASCII := "   ", "a\nb", "café"
	for name, mutate := range map[string]func(*ClientOptions){
		"negative connect":  func(o *ClientOptions) { o.ConnectTimeout = -time.Second },
		"negative unary":    func(o *ClientOptions) { o.UnaryDeadline = -time.Second },
		"negative awaiting": func(o *ClientOptions) { o.AwaitingResponse = -time.Second },
		"negative idle":     func(o *ClientOptions) { o.StreamIdle = -time.Second },
		"blank referer":     func(o *ClientOptions) { o.OpenRouterReferer = &blank },
		"multiline title":   func(o *ClientOptions) { o.OpenRouterTitle = &multiline },
		"non-ascii title":   func(o *ClientOptions) { o.OpenRouterTitle = &nonASCII },
	} {
		opts := DefaultClientOptions()
		mutate(&opts)
		if err := opts.validate(); err == nil || err.KindStr() != "configuration" {
			t.Errorf("%s: expected a configuration error, got %v", name, err)
		}
	}
	okReferer := "https://example.test/app"
	opts := DefaultClientOptions()
	opts.OpenRouterReferer = &okReferer
	if err := opts.validate(); err != nil {
		t.Errorf("valid options refused: %v", err)
	}
	if err := (ClientOptions{}).validate(); err != nil {
		t.Errorf("zero ClientOptions must be accepted (it selects defaults): %v", err)
	}
}

// Error text must never echo caller-supplied URLs or identifiers (user:password@ userinfo, a key pasted into a
// reference field) and must refuse header secrets with an edge space.
func TestErrorTextNeverEchoesCallerInput(t *testing.T) {
	const canary = "pw-canary-4711"
	for _, raw := range []string{
		"https://user:" + canary + "@host:99999",
		"https://user:" + canary + "@",
		"https://user:" + canary + "@exa mple.com",
	} {
		baseURL := raw
		_, err := NewProviderProfile(ProviderProfileParams{
			ID:      "p",
			Kind:    ProviderKindOpenAICompatible,
			BaseURL: &baseURL,
		})
		if err == nil {
			t.Fatalf("expected %q to be refused", raw)
		}
		if strings.Contains(err.Error(), canary) || strings.Contains(fmt.Sprintf("%#v %+v", err, err), canary) {
			t.Fatalf("error leaked the URL: %v", err)
		}
	}

	bad := "sk-" + canary + " "
	if _, err := NewProviderProfile(ProviderProfileParams{ID: bad, Kind: ProviderKindOpenAI}); err == nil ||
		strings.Contains(err.Error(), canary) {
		t.Fatalf("invalid id must be refused without echo, got %v", err)
	}
	for _, key := range []string{"sk-" + canary + " ", " sk-" + canary} {
		_, err := NewAPIKeyCredential(key)
		if err == nil || strings.Contains(err.Error(), canary) {
			t.Fatalf("edge-space key must be refused without echo, got %v", err)
		}
	}
}

// TestCassetteResponsesAreCopies: a change a caller makes to a response it was given never reaches a recorded entry,
// the recorder's cassette or the cassette a replay was built from (docs/guide/cassettes.md).
func TestCassetteResponsesAreCopies(t *testing.T) {
	ctx := context.Background()
	req := LlmRequest{
		Model:          "gpt-test",
		Messages:       []Message{UserMessage("weather")},
		MaxTokens:      32,
		Tools:          []ToolDefinition{},
		ResponseFormat: ResponseFormatAuto{},
	}
	digest, err := RequestDigest(req)
	if err != nil {
		t.Fatalf("RequestDigest: %v", err)
	}
	sig, textSig, cost := "sig", "text-sig", "0.01"
	source := LlmCassette{
		Scenario:     "copies",
		Capabilities: NewChatCapabilitySet(),
		Entries: []CassetteEntry{{RequestDigest: digest, Response: LlmResponse{
			Content: []ContentBlock{ToolUseBlock{
				ID: "t1", Name: "get_weather", Signature: &sig,
				Input: map[string]any{"city": "Oslo", "days": []any{"mon"}},
			}, TextBlock{Text: "done", Signature: &textSig}},
			FinishReason:  FinishReasonToolUse{},
			ModelID:       "gpt-test",
			UpstreamRoute: &UpstreamRoute{SettledCostUSD: &cost},
		}}},
	}
	rec := NewRecordingProvider(NewReplayProvider(ProviderKindOpenAI, source))
	resp, err := chatOf(t, rec).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}

	got := resp.Content[0].(ToolUseBlock)
	got.Input["city"] = "Bergen"
	got.Input["days"].([]any)[0] = "tue"
	*got.Signature = "changed"
	*resp.Content[1].(TextBlock).Signature = "changed"
	*resp.UpstreamRoute.SettledCostUSD = "9.99"

	check := func(where string, r LlmResponse) {
		t.Helper()
		b := r.Content[0].(ToolUseBlock)
		if signature := *r.Content[1].(TextBlock).Signature; signature != "text-sig" {
			t.Fatalf("%s changed with the caller's response: %s", where, signature)
		}
		if b.Input["city"] != "Oslo" || b.Input["days"].([]any)[0] != "mon" || *b.Signature != "sig" ||
			*r.UpstreamRoute.SettledCostUSD != "0.01" {
			t.Fatalf("%s changed with the caller's response: %+v %+v %s %s",
				where, b.Input, b.Input["days"], *b.Signature, *r.UpstreamRoute.SettledCostUSD)
		}
	}
	check("the source cassette", source.Entries[0].Response)
	cassette := rec.IntoCassette("copies")
	check("the recorded cassette", cassette.Entries[0].Response)
	cassette.Entries[0].Response.Content[0].(ToolUseBlock).Input["city"] = "Tromsø"
	check("the recorder after a change to its cassette", rec.IntoCassette("copies").Entries[0].Response)
}

// An error object's message is kept as it is, an empty one too; only a missing one gets a text.
func TestErrorObjectMessageIsReplacedOnlyWhenMissing(t *testing.T) {
	for _, tc := range []struct {
		errObj map[string]any
		want   string
	}{
		{map[string]any{"code": "invalid_prompt", "message": ""}, "invalid_prompt: "},
		{map[string]any{"code": "invalid_prompt"}, "invalid_prompt: upstream stream error"},
	} {
		if got := openAIErrorObject(tc.errObj, "m").Message; got != tc.want {
			t.Errorf("openAIErrorObject(%v) message = %q, want %q", tc.errObj, got, tc.want)
		}
	}
}

func TestPointerFileFilterIsRefused(t *testing.T) {
	filter := FileFilterExpression("a = 1")
	err := checkFileSearch(ProviderKindGemini, FileSearchTool{Stores: []string{"s"}, Filter: &filter})
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("want a configuration error, got %v", err)
	}
}

// chatOf is the chat of provider, which every adapter gives out.
func chatOf(t testing.TB, provider Provider) Chat {
	t.Helper()
	chat, ok := provider.Chat()
	if !ok {
		t.Fatalf("%s has no chat", provider.Name())
	}
	return chat
}

// The reason is all a filtered error knows, so its text names it.
func TestErrorWithoutAStatusPrintsNoNumber(t *testing.T) {
	for _, c := range []struct {
		err  *LlmProviderError
		text string
		json string
	}{
		{NewStatusError(0, "boom"), "upstream error: boom", `{"kind":"status","message":"boom"}`},
		{NewTransientError(0, "busy"), "transient upstream error: busy", `{"detail":"busy","kind":"transient"}`},
		{NewStatusError(503, "boom"), "unexpected HTTP status 503: boom", `{"kind":"status","message":"boom","status":503}`},
		{NewTransientError(503, "busy"), "transient upstream error (503): busy",
			`{"detail":"busy","kind":"transient","status":503}`},
	} {
		if got := c.err.Error(); got != c.text {
			t.Fatalf("got %q, want %q", got, c.text)
		}
		if got, err := json.Marshal(c.err); err != nil || string(got) != c.json {
			t.Fatalf("got %s, %v, want %s", got, err, c.json)
		}
	}
}

func TestFilteredErrorTextNamesTheReason(t *testing.T) {
	for _, tc := range []struct {
		reason SafetyCategory
		want   string
	}{
		{SafetyCategorySafety{}, "request filtered: safety"},
		{SafetyCategoryRecitation{}, "request filtered: recitation"},
		{SafetyCategorySensitivePII{}, "request filtered: sensitive_pii"},
		{SafetyCategoryOther{Reason: "NO_IMAGE"}, "request filtered: other (NO_IMAGE)"},
		{nil, "request filtered"},
	} {
		if got := NewFilteredError(tc.reason).Error(); got != tc.want {
			t.Errorf("got %q, want %q", got, tc.want)
		}
	}
}

func TestAnthropicEventTypeIsReadFromItsData(t *testing.T) {
	event := "content_block_start"
	tr := &anthropicStreamTranslator{open: map[uint64]*anthropicOpenBlock{}}
	// The name of the event stands in for a type that is not there, not for one that is empty.
	chunks, err := tr.translate(SSEEvent{Event: &event, Data: `{"type":"","index":0,"content_block":{"type":"tool_use","id":"t","name":"f"}}`})
	if err != nil || len(chunks) != 0 {
		t.Errorf("an empty type: %v, %v", chunks, err)
	}
	chunks, err = tr.translate(SSEEvent{Event: &event, Data: `{"index":0,"content_block":{"type":"tool_use","id":"t","name":"f"}}`})
	if err != nil || len(chunks) != 1 {
		t.Errorf("no type: %v, %v", chunks, err)
	}
}

// The project and the location of a gcp_adc credential are no secret: they are read, also after a close, and no other
// kind has them.
func TestACredentialSaysItsProjectItsLocationAndWhetherItIsClosed(t *testing.T) {
	token := "t"
	adc, err := NewGCPADCCredential("project-1", "europe-west4", &token)
	if err != nil {
		t.Fatal(err)
	}
	for _, closed := range []bool{false, true} {
		project, hasProject := adc.GCPProject()
		location, hasLocation := adc.GCPLocation()
		if project != "project-1" || !hasProject || location != "europe-west4" || !hasLocation || adc.IsClosed() != closed {
			t.Errorf("closed %v: %q %q %v", closed, project, location, adc.IsClosed())
		}
		_ = adc.Close()
	}
	key, err := NewAPIKeyCredential("k")
	if err != nil {
		t.Fatal(err)
	}
	if _, has := key.GCPProject(); has {
		t.Error("an api_key has a project")
	}
	if _, has := key.GCPLocation(); has {
		t.Error("an api_key has a location")
	}
}

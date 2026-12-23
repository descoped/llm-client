package llmclient

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// spec §7, "Well-formed text": a string that is not valid UTF-8 is refused with configuration
// before the network, never sent with U+FFFD in its place. Every provider points at a closed
// loopback port, so a request that got through would fail as transport. A list-models cursor from
// the vendor that is not well-formed fails with parse.

const closedPort = "http://127.0.0.1:1"

func errorKind(t *testing.T, err error) LlmProviderErrorKind {
	t.Helper()
	var pe *LlmProviderError
	if !errors.As(err, &pe) {
		t.Fatalf("expected *LlmProviderError, got %T: %v", err, err)
	}
	return pe.Kind
}

func mustProvider(t *testing.T) func(Provider, error) Provider {
	return func(p Provider, err error) Provider {
		t.Helper()
		if err != nil {
			t.Fatalf("provider: %v", err)
		}
		t.Cleanup(func() { _ = p.Close() })
		return p
	}
}

func wellFormedRequest(model string, messages ...Message) LlmRequest {
	return LlmRequest{Model: model, Messages: messages, MaxTokens: 16}
}

func TestWellFormedTextRefusesInvalidUTF8(t *testing.T) {
	ctx := context.Background()
	must := mustProvider(t)

	compat := must(OpenAICompatible(closedPort, ""))
	bad := wellFormedRequest("m", UserMessage("a\xffb"))
	if _, err := chatOf(t, compat).Dispatch(ctx, bad); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("body: got %v", err)
	}
	if _, err := chatOf(t, compat).DispatchStream(ctx, bad); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("streamed body: got %v", err)
	}

	responses := must(OpenAI("sk-test", WithBaseURL(closedPort)))
	call := ToolUseBlock{ID: "c1", Name: "t", Input: map[string]any{"k": "\xed\xa0\x80"}}
	replay := wellFormedRequest("m",
		UserMessage("hi"),
		Message{Role: RoleAssistant, Content: []ContentBlock{call}},
		ToolResultMessage(call.ID, "ok"),
	)
	if _, err := chatOf(t, responses).Dispatch(ctx, replay); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("replayed tool arguments: got %v", err)
	}

	embedder, _ := compat.Embedder()
	texts := EmbeddingRequest{Model: "m", Inputs: []string{"ok", "a\xffb"}}
	if _, err := embedder.Embed(ctx, texts); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("text to embed: got %v", err)
	}

	transcriber, _ := compat.Transcriber()
	prompt := "a\xffb"
	recording := TranscriptionRequest{Model: "m", Audio: Base64Source{MediaType: "audio/wav", Data: "UklGRg=="}, Prompt: &prompt}
	if _, err := transcriber.Transcribe(ctx, recording); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("prompt of a recording: got %v", err)
	}

	generator, _ := compat.ImageGenerator()
	if _, err := generator.GenerateImage(ctx, ImageRequest{Model: "m", Prompt: prompt}); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("prompt of an image: got %v", err)
	}

	speaker, _ := compat.SpeechGenerator()
	if _, err := speaker.GenerateSpeech(ctx, SpeechRequest{Model: "m", Input: prompt, Format: SpeechFormatWAV}); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("text of speech: got %v", err)
	}

	gemini := must(Gemini("key", WithBaseURL(closedPort)))
	if _, err := chatOf(t, gemini).Dispatch(ctx, wellFormedRequest("g-\xff", UserMessage("hi"))); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("path segment: got %v", err)
	}

	azure := must(AzureOpenAI(closedPort, "dep", "2024-\xff", "key"))
	if _, err := chatOf(t, azure).Dispatch(ctx, wellFormedRequest("m", UserMessage("hi"))); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("query value: got %v", err)
	}
	if _, err := azure.ListModels(ctx); errorKind(t, err) != ErrKindConfiguration {
		t.Fatalf("query value, list models: got %v", err)
	}
}

func TestWellFormedTextThatLooksLikeAnEscapeIsSent(t *testing.T) {
	compat := mustProvider(t)(OpenAICompatible(closedPort, ""))
	for _, text := range []string{`back\ud800slash`, `\\ud800`, "pair 😀 \U0001F600"} {
		_, err := chatOf(t, compat).Dispatch(context.Background(), wellFormedRequest("m", UserMessage(text)))
		if errorKind(t, err) == ErrKindConfiguration {
			t.Fatalf("%q was refused: %v", text, err)
		}
	}
}

// pagesServer answers the first request with first and every later one with last, so a client
// that followed the cursor would list models and pass.
func pagesServer(t *testing.T, first, last string) string {
	t.Helper()
	var answered atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("content-type", "application/json")
		if answered.Swap(true) {
			_, _ = w.Write([]byte(last))
			return
		}
		_, _ = w.Write([]byte(first))
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func TestWellFormedCursors(t *testing.T) {
	ctx := context.Background()
	must := mustProvider(t)
	cases := []struct {
		name        string
		first, last string
		make        func(base string) (Provider, error)
	}{
		{
			"anthropic lone surrogate escape",
			`{"data":[{"id":"claude-m","type":"model"}],"has_more":true,"last_id":"x\ud800"}`,
			`{"data":[{"id":"claude-n","type":"model"}],"has_more":false}`,
			func(base string) (Provider, error) { return Anthropic("sk-ant-test", WithBaseURL(base)) },
		},
		{
			"anthropic invalid UTF-8",
			"{\"data\":[{\"id\":\"claude-m\",\"type\":\"model\"}],\"has_more\":true,\"last_id\":\"x\xff\"}",
			`{"data":[{"id":"claude-n","type":"model"}],"has_more":false}`,
			func(base string) (Provider, error) { return Anthropic("sk-ant-test", WithBaseURL(base)) },
		},
		{
			"gemini lone low surrogate escape",
			`{"models":[{"name":"models/gemini-m"}],"nextPageToken":"x\udfff"}`,
			`{"models":[{"name":"models/gemini-n"}]}`,
			func(base string) (Provider, error) { return Gemini("key", WithBaseURL(base)) },
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			provider := must(tc.make(pagesServer(t, tc.first, tc.last)))
			if _, err := provider.ListModels(ctx); errorKind(t, err) != ErrKindParse {
				t.Fatalf("got %v", err)
			}
		})
	}
}

func TestRawJSONWellFormed(t *testing.T) {
	for text, want := range map[string]bool{
		`"plain"`:                true,
		`"pair 😀"`:               true,
		`"escaped \\ud800 text"`: true,
		`"lone \ud800"`:          false,
		`"lone \ud800A"`:         false,
		`"low \udc00"`:           false,
		"\"bytes \xff\"":         false,
		`"cut \ud8`:              true,
		`"end \\"`:               true,
		`"upper 😀 ok"`:           true,
	} {
		if got := rawJSONWellFormed([]byte(text)); got != want {
			t.Errorf("rawJSONWellFormed(%q) = %v, want %v", text, got, want)
		}
	}
}

// A tool schema that contains itself is refused with an error, as encoding/json reports it, and does
// not overflow the stack.
func TestCyclicToolSchemaIsAnError(t *testing.T) {
	node := map[string]any{"type": "object"}
	node["properties"] = map[string]any{"children": map[string]any{"type": "array", "items": node}}
	req := wellFormedRequest("m", UserMessage("hi"))
	req.Tools = []ToolDefinition{{Name: "tree", InputSchema: node}}
	providers := map[string]Provider{}
	must := mustProvider(t)
	providers["compatible"] = must(OpenAICompatible(closedPort, ""))
	providers["openai"] = must(OpenAI("sk-test", WithBaseURL(closedPort)))
	providers["anthropic"] = must(Anthropic("sk-test", WithBaseURL(closedPort)))
	providers["gemini"] = must(Gemini("sk-test", WithBaseURL(closedPort)))
	for name, p := range providers {
		if _, err := chatOf(t, p).Dispatch(context.Background(), req); errorKind(t, err) != ErrKindConfiguration {
			t.Errorf("%s: want configuration, got %v", name, err)
		}
	}
}

// The integers of a request are bounded alike in every language (spec §2.4), also when code sets them; the shared
// cases read them from JSON.
func TestPreflightRefusesACountAboveTheBound(t *testing.T) {
	above := uint32(maxCount + 1)
	must := mustProvider(t)
	anthropic := must(Anthropic("sk-test", WithBaseURL(closedPort)))
	openrouter := must(OpenRouter("sk-test", WithBaseURL(closedPort)))
	for name, set := range map[string]func(*LlmRequest){
		"max_tokens":         func(r *LlmRequest) { r.MaxTokens = above },
		"top_k":              func(r *LlmRequest) { r.Sampling.TopK = &above },
		"search max_uses":    func(r *LlmRequest) { r.ProviderTools = []ProviderTool{WebSearchTool{MaxUses: &above}} },
		"fetch max_uses":     func(r *LlmRequest) { r.ProviderTools = []ProviderTool{WebFetchTool{MaxUses: &above}} },
		"max_content_tokens": func(r *LlmRequest) { r.ProviderTools = []ProviderTool{WebFetchTool{MaxContentTokens: &above}} },
	} {
		req := wellFormedRequest("m", UserMessage("hi"))
		set(&req)
		provider := anthropic
		if name == "top_k" { // Anthropic has none
			provider = openrouter
		}
		if _, err := chatOf(t, provider).Dispatch(context.Background(), req); errorKind(t, err) != ErrKindConfiguration {
			t.Errorf("%s: got %v", name, err)
		}
	}
}

func TestAnIntegerOfACitationAnEmbeddingOrAnImageOutsideItsRangeIsRefused(t *testing.T) {
	ctx := context.Background()
	// Nothing listens there, so a request that passes the checks ends in a transport error.
	provider := mustProvider(t)(OpenAICompatible(closedPort, ""))
	embedder, _ := provider.Embedder()
	generator, _ := provider.ImageGenerator()
	cited := func(citation Citation) error {
		text := TextBlock{Text: "hi", Citations: []Citation{citation}}
		answer := Message{Role: RoleAssistant, Content: []ContentBlock{text}}
		_, err := chatOf(t, provider).Dispatch(ctx, wellFormedRequest("m", UserMessage("hi"), answer))
		return err
	}
	image := func(set func(*ImageRequest)) error {
		req := ImageRequest{Model: "m", Prompt: "a circle"}
		set(&req)
		_, err := generator.GenerateImage(ctx, req)
		return err
	}
	for name, call := range map[string]func(above uint32) error{
		"page":  func(above uint32) error { n := maxInteger + uint64(above); return cited(Citation{Page: &n}) },
		"start": func(above uint32) error { n := maxInteger + uint64(above); return cited(Citation{Start: &n}) },
		"end":   func(above uint32) error { n := maxInteger + uint64(above); return cited(Citation{End: &n}) },
		"dimensions": func(above uint32) error {
			n := maxCount + above
			_, err := embedder.Embed(ctx, EmbeddingRequest{Model: "m", Inputs: []string{"hi"}, Dimensions: &n})
			return err
		},
		"count": func(above uint32) error { n := maxCount + above; return image(func(r *ImageRequest) { r.Count = &n }) },
		"width": func(above uint32) error {
			return image(func(r *ImageRequest) { r.Size = &ImageSize{maxCount + above, 1} })
		},
		"height": func(above uint32) error {
			return image(func(r *ImageRequest) { r.Size = &ImageSize{1, maxCount + above} })
		},
		"seed": func(above uint32) error {
			n := maxInteger + uint64(above)
			return image(func(r *ImageRequest) { r.Seed = &n })
		},
	} {
		if err := call(0); errorKind(t, err) == ErrKindConfiguration {
			t.Errorf("%s at its limit: got %v", name, err)
		}
		if err := call(1); errorKind(t, err) != ErrKindConfiguration {
			t.Errorf("%s above its limit: got %v", name, err)
		}
	}
}

// Arguments nested too deep are an error, never an overflow of the stack (spec §4.2).
func TestDeeplyNestedToolArgsAreInvalid(t *testing.T) {
	const depth = 1_000_000
	args := `{"a":` + strings.Repeat("[", depth) + strings.Repeat("]", depth) + `}`
	var refused *AggregatorError
	if _, err := decodeStreamedToolInput(args); !errors.As(err, &refused) || refused.Kind != AggErrInvalidToolArgs {
		t.Fatalf("got %v", err)
	}
}

// A json.RawMessage is JSON text, which encoding/json copies into the body as it is: what is not well-formed in it is
// refused like any other text, and OpenRouter's preferences like the text of the request.
func TestWellFormedTextCoversRawJSONAndPreferences(t *testing.T) {
	ctx := context.Background()
	for name, raw := range map[string]string{
		"lone surrogate escape": `{"type":"object","title":"a\ud800b"}`,
		"invalid UTF-8":         "{\"type\":\"object\",\"title\":\"a\xffb\"}",
	} {
		req := wellFormedRequest("m", UserMessage("hi"))
		req.Tools = []ToolDefinition{{Name: "t", InputSchema: json.RawMessage(raw)}}
		if _, err := chatOf(t, mustProvider(t)(OpenAICompatible(closedPort, ""))).Dispatch(ctx, req); errorKind(t, err) != ErrKindConfiguration {
			t.Errorf("schema with %s: got %v", name, err)
		}
	}

	for name, preferences := range map[string]any{
		"a map":           map[string]any{"order": []any{"a\xffb"}},
		"raw JSON":        json.RawMessage(`{"order":["a\ud800b"]}`),
		"a caller's type": struct{ Order []string }{[]string{"a\xffb"}},
	} {
		opts := DefaultClientOptions()
		opts.OpenRouterProviderPreferences = preferences
		provider := mustProvider(t)(OpenRouter("sk-test", WithBaseURL(closedPort), WithClientOptions(opts)))
		embedder, _ := provider.Embedder()
		transcriber, _ := provider.Transcriber()
		generator, _ := provider.ImageGenerator()
		speaker, _ := provider.SpeechGenerator()
		decider, _ := provider.Decider()
		for operation, call := range map[string]func() error{
			"dispatch": func() error {
				_, err := chatOf(t, provider).Dispatch(ctx, wellFormedRequest("m", UserMessage("hi")))
				return err
			},
			"dispatch_stream": func() error {
				_, err := chatOf(t, provider).DispatchStream(ctx, wellFormedRequest("m", UserMessage("hi")))
				return err
			},
			"embed": func() error {
				_, err := embedder.Embed(ctx, EmbeddingRequest{Model: "m", Inputs: []string{"ok"}})
				return err
			},
			"transcribe": func() error {
				_, err := transcriber.Transcribe(ctx, TranscriptionRequest{Model: "m", Audio: Base64Source{MediaType: "audio/wav", Data: "UklGRg=="}})
				return err
			},
			"generate_image": func() error {
				_, err := generator.GenerateImage(ctx, ImageRequest{Model: "m", Prompt: "a cat"})
				return err
			},
			"generate_speech": func() error {
				_, err := speaker.GenerateSpeech(ctx, SpeechRequest{Model: "m", Input: "hi", Format: SpeechFormatMP3})
				return err
			},
			"decide": func() error {
				_, err := decider.Decide(ctx, textDecision(YesNoQuestion{ID: "q", Instructions: "is it?"}))
				return err
			},
		} {
			if err := call(); errorKind(t, err) != ErrKindConfiguration || !strings.Contains(err.Error(), errNotWellFormed) {
				t.Errorf("preferences as %s, %s: got %v", name, operation, err)
			}
		}
	}
}

// encoding/json reads a lone surrogate escape, or a byte that is not UTF-8, as U+FFFD: a request in JSON that holds one
// is refused, never read as other text than it was given.
func TestARequestInJSONIsRefusedWhenItsTextIsNotWellFormed(t *testing.T) {
	for _, text := range []string{`a\ud800b`, "a\xffb"} {
		for name, target := range map[string]struct {
			json string
			into any
		}{
			"chat":          {`{"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"kind":"text","text":"%"}]}]}`, &LlmRequest{}},
			"embedding":     {`{"model":"m","inputs":["%"]}`, &EmbeddingRequest{}},
			"transcription": {`{"model":"m","audio":{"kind":"base64","media_type":"audio/wav","data":"UklGRg=="},"prompt":"%"}`, &TranscriptionRequest{}},
			"image":         {`{"model":"m","prompt":"%"}`, &ImageRequest{}},
			"speech":        {`{"model":"m","input":"%","format":"mp3"}`, &SpeechRequest{}},
		} {
			err := json.Unmarshal([]byte(strings.ReplaceAll(target.json, "%", text)), target.into)
			if err == nil || errorKind(t, err) != ErrKindConfiguration || !strings.Contains(err.Error(), "well-formed") {
				t.Errorf("%s: got %v", name, err)
			}
		}
	}
}

// The digest of a request JSON cannot carry cannot be written: the recorder leaves the refusal to the provider it
// wraps.
func TestARecorderRefusesWithTheErrorOfItsProvider(t *testing.T) {
	recorder := NewRecordingProvider(mustProvider(t)(OpenAICompatible(closedPort, "")))
	notANumber := math.NaN()
	hot := wellFormedRequest("m", UserMessage("hi"))
	hot.Sampling.Temperature = &notANumber
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	for name, req := range map[string]LlmRequest{"NaN": hot, "ill-formed text": wellFormedRequest("m", UserMessage("a\xffb"))} {
		if _, err := chatOf(t, recorder).Dispatch(context.Background(), req); errorKind(t, err) != ErrKindConfiguration {
			t.Errorf("%s: got %v", name, err)
		}
		if digest, err := RequestDigest(req); errorKind(t, err) != ErrKindInternal {
			t.Errorf("%s: a digest %q, got %v", name, digest, err)
		}
		if _, err := chatOf(t, recorder).Dispatch(cancelled, req); errorKind(t, err) != ErrKindCancelled {
			t.Errorf("%s, cancelled: got %v", name, err)
		}
	}
}

func TestARecorderDigestsTheRequestAsItWasWhenTheCallBegan(t *testing.T) {
	req := wellFormedRequest("m", UserMessage("hi"))
	digest, err := RequestDigest(req)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		req.Messages[0] = UserMessage("the next question")
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"model":"m","choices":[{"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()
	recorder := NewRecordingProvider(mustProvider(t)(OpenAICompatible(server.URL, "")))
	if _, err := chatOf(t, recorder).Dispatch(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if entries := recorder.IntoCassette("s").Entries; len(entries) != 1 || entries[0].RequestDigest != digest {
		t.Errorf("recorded %+v, want the digest %s", entries, digest)
	}
}

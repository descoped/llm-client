package llmclient

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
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
		if _, err := chatOf(t, p).Dispatch(context.Background(), req); errorKind(t, err) != ErrKindInternal {
			t.Errorf("%s: want internal, got %v", name, err)
		}
	}
}

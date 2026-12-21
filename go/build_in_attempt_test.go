package llmclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
)

// spec §6.2.1, step 2, and §7, "Well-formed text": a request is built, its body encoded, only once
// the attempt is admitted. A request holding text that is not well-formed therefore gets the same
// answer whichever operation it came through: the limiter's refusal when it refuses, configuration
// with nothing sent when it admits, and the permit back with that error.

// admittingLimiter admits every attempt and records the outcome each permit is released with.
type admittingLimiter struct {
	mu       sync.Mutex
	acquired int
	released []AttemptOutcome
}

func (l *admittingLimiter) Acquire(context.Context, CallInfo) (Permit, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.acquired++
	return admittedPermit{limiter: l}, nil
}

type admittedPermit struct{ limiter *admittingLimiter }

func (p admittedPermit) Release(outcome AttemptOutcome) {
	p.limiter.mu.Lock()
	defer p.limiter.mu.Unlock()
	p.limiter.released = append(p.limiter.released, outcome)
}

// illFormedCalls are the calls of an openai_compatible provider, each with text that is not UTF-8.
func illFormedCalls(provider LlmProvider) map[string]func(context.Context) error {
	const bad = "a\xffb"
	embedder, _ := provider.Embedder()
	images, _ := provider.ImageGenerator()
	return map[string]func(context.Context) error{
		"dispatch": func(ctx context.Context) error {
			_, err := provider.Dispatch(ctx, wellFormedRequest("m", UserMessage(bad)))
			return err
		},
		"dispatch_stream": func(ctx context.Context) error {
			_, err := provider.DispatchStream(ctx, wellFormedRequest("m", UserMessage(bad)))
			return err
		},
		"embed": func(ctx context.Context) error {
			_, err := embedder.Embed(ctx, EmbeddingRequest{Model: "m", Inputs: []string{bad}})
			return err
		},
		"generate_image": func(ctx context.Context) error {
			_, err := images.GenerateImage(ctx, ImageRequest{Model: "m", Prompt: bad})
			return err
		},
	}
}

func countingServer(t *testing.T) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var hits atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	t.Cleanup(server.Close)
	return server, &hits
}

func TestIllFormedTextWaitsForTheLimitersRefusal(t *testing.T) {
	server, hits := countingServer(t)
	opts := DefaultClientOptions()
	opts.Limiter = refusingLimiter{}
	provider := loopbackProvider(t, server.URL, opts)
	for name, call := range illFormedCalls(provider) {
		err := call(context.Background())
		if errorKind(t, err) != ErrKindRateLimited {
			t.Errorf("%s: want rate_limited from the limiter, got %v", name, err)
			continue
		}
		if pe := asProviderError(err); pe.RateLimitReason != RateLimitReasonLimiter {
			t.Errorf("%s: want reason limiter, got %v", name, err)
		}
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("want nothing sent, got %d requests", n)
	}
}

func TestIllFormedTextFailsInTheAdmittedAttempt(t *testing.T) {
	server, hits := countingServer(t)
	for _, name := range []string{"dispatch", "dispatch_stream", "embed", "generate_image"} {
		limiter := &admittingLimiter{}
		opts := DefaultClientOptions()
		opts.Limiter = limiter
		err := illFormedCalls(loopbackProvider(t, server.URL, opts))[name](context.Background())
		if errorKind(t, err) != ErrKindConfiguration {
			t.Errorf("%s: want configuration, got %v", name, err)
			continue
		}
		limiter.mu.Lock()
		acquired, released := limiter.acquired, limiter.released
		limiter.mu.Unlock()
		if acquired != 1 || len(released) != 1 {
			t.Errorf("%s: want one permit acquired and released, got %d and %d", name, acquired, len(released))
			continue
		}
		if outcome := released[0].Error; outcome == nil || outcome.Kind != ErrKindConfiguration {
			t.Errorf("%s: want the permit released with configuration, got %v", name, outcome)
		}
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("want nothing sent, got %d requests", n)
	}
}

// countingRefusal refuses every attempt and counts the attempts it was asked about.
type countingRefusal struct{ acquired atomic.Int32 }

func (l *countingRefusal) Acquire(context.Context, CallInfo) (Permit, error) {
	l.acquired.Add(1)
	return nil, NewRateLimitedErrorWithReason(RateLimitReasonLimiter, nil)
}

// spec §2.5, step 13: ProviderOptions that cannot be merged into the body are refused pre-flight,
// before any attempt is admitted, so a limiter that would refuse is never asked. An MCP server in
// the request changes nothing.
func TestProviderOptionsRefusalComesBeforeAdmission(t *testing.T) {
	ctx := context.Background()
	limiter := &countingRefusal{}
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	with := []DirectOption{WithBaseURL(closedPort), WithClientOptions(opts)}
	kinds := []struct {
		name, field string
		make        func() (LlmProvider, error)
	}{
		{"openai", "model", func() (LlmProvider, error) { return OpenAI("sk-test", with...) }},
		{"anthropic", "model", func() (LlmProvider, error) { return Anthropic("sk-ant-test", with...) }},
		{"gemini", "contents", func() (LlmProvider, error) { return Gemini("key", with...) }},
		{"openai_compatible", "model", func() (LlmProvider, error) {
			return OpenAICompatible(closedPort, "", WithClientOptions(opts))
		}},
	}
	token, err := NewOAuthBearerCredential("mcp-token")
	if err != nil {
		t.Fatal(err)
	}
	mcp := []ProviderTool{MCPTool{Servers: []MCPServer{{
		Name: "docs", URL: "https://mcp.example.com/mcp", Authorization: token,
	}}}}
	for _, kind := range kinds {
		provider := mustProvider(t)(kind.make())
		tools := [][]ProviderTool{nil}
		if kind.name != "openai_compatible" {
			tools = append(tools, mcp)
		}
		for _, providerTools := range tools {
			req := wellFormedRequest("m", UserMessage("hi"))
			req.ProviderOptions = map[string]any{kind.field: "taken"}
			req.ProviderTools = providerTools
			if _, err := provider.Dispatch(ctx, req); errorKind(t, err) != ErrKindConfiguration {
				t.Errorf("%s, %d provider tools: got %v", kind.name, len(providerTools), err)
			}
			if _, err := provider.DispatchStream(ctx, req); errorKind(t, err) != ErrKindConfiguration {
				t.Errorf("%s, %d provider tools, streamed: got %v", kind.name, len(providerTools), err)
			}
		}
	}
	if n := limiter.acquired.Load(); n != 0 {
		t.Fatalf("the limiter was asked %d times", n)
	}
}

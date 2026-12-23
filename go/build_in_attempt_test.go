package llmclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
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

// illFormedCall is one operation of one provider kind, called with text that is not UTF-8. Every operation that
// builds its request in the attempt is here: dispatch and dispatch_stream of each adapter, and each other operation.
type illFormedCall struct {
	name     string
	provider func(t *testing.T, baseURL string, opts ClientOptions) Provider
	call     func(context.Context, Provider) error
}

const illFormed = "a\xffb"

// directProvider is a provider of a direct factory that sends to baseURL.
func directProvider(
	factory func(string, ...DirectOption) (Provider, error), key string,
) func(*testing.T, string, ClientOptions) Provider {
	return func(t *testing.T, baseURL string, opts ClientOptions) Provider {
		t.Helper()
		provider := mustProvider(t)(factory(key, WithBaseURL(baseURL), WithClientOptions(opts)))
		t.Cleanup(func() { _ = provider.Close() })
		return provider
	}
}

func illFormedDispatch(ctx context.Context, provider Provider) error {
	chat, _ := provider.Chat()
	_, err := chat.Dispatch(ctx, wellFormedRequest("m", UserMessage(illFormed)))
	return err
}

func illFormedDispatchStream(ctx context.Context, provider Provider) error {
	chat, _ := provider.Chat()
	_, err := chat.DispatchStream(ctx, wellFormedRequest("m", UserMessage(illFormed)))
	return err
}

func illFormedDecide(ctx context.Context, provider Provider) error {
	decider, _ := provider.Decider()
	_, err := decider.Decide(ctx, textDecision(YesNoQuestion{ID: "q", Instructions: illFormed}))
	return err
}

func illFormedCalls() []illFormedCall {
	compatible := loopbackProvider
	calls := []illFormedCall{}
	for _, kind := range []struct {
		name     string
		provider func(*testing.T, string, ClientOptions) Provider
	}{
		{"openai_compatible", compatible},
		{"openai", directProvider(OpenAI, "sk-test")},
		{"anthropic", directProvider(Anthropic, "sk-ant-test")},
		{"gemini", directProvider(Gemini, "key")},
	} {
		calls = append(calls,
			illFormedCall{kind.name + " dispatch", kind.provider, illFormedDispatch},
			illFormedCall{kind.name + " dispatch_stream", kind.provider, illFormedDispatchStream},
		)
	}
	for _, kind := range []struct {
		name     string
		provider func(*testing.T, string, ClientOptions) Provider
	}{
		{"system_one", directProvider(SystemOne, "key")},
		{"openai", directProvider(OpenAI, "sk-test")},
		{"openrouter", directProvider(OpenRouter, "sk-or-test")},
	} {
		calls = append(calls, illFormedCall{kind.name + " decide", kind.provider, illFormedDecide})
	}
	picture := Base64Source{MediaType: "image/png", Data: "iVBORw0KGgo="}
	recording := Base64Source{MediaType: "audio/wav", Data: "UklGRg=="}
	prompt := illFormed
	return append(calls,
		illFormedCall{"embed", compatible, func(ctx context.Context, provider Provider) error {
			embedder, _ := provider.Embedder()
			_, err := embedder.Embed(ctx, EmbeddingRequest{Model: "m", Inputs: []string{illFormed}})
			return err
		}},
		illFormedCall{"generate_image", compatible, func(ctx context.Context, provider Provider) error {
			images, _ := provider.ImageGenerator()
			_, err := images.GenerateImage(ctx, ImageRequest{Model: "m", Prompt: illFormed})
			return err
		}},
		illFormedCall{"edit_image", compatible, func(ctx context.Context, provider Provider) error {
			images, _ := provider.ImageGenerator()
			_, err := images.GenerateImage(ctx, ImageRequest{Model: "m", Prompt: illFormed, Images: []MediaSource{picture}})
			return err
		}},
		illFormedCall{"transcribe", compatible, func(ctx context.Context, provider Provider) error {
			transcriber, _ := provider.Transcriber()
			_, err := transcriber.Transcribe(ctx, TranscriptionRequest{Model: "m", Audio: recording, Prompt: &prompt})
			return err
		}},
		illFormedCall{"generate_speech", compatible, func(ctx context.Context, provider Provider) error {
			speech, _ := provider.SpeechGenerator()
			_, err := speech.GenerateSpeech(ctx, SpeechRequest{Model: "m", Input: illFormed, Format: SpeechFormatMP3})
			return err
		}},
		illFormedCall{"generate_speech_stream", compatible, func(ctx context.Context, provider Provider) error {
			speech, _ := provider.SpeechGenerator()
			_, err := speech.GenerateSpeechStream(ctx, SpeechRequest{Model: "m", Input: illFormed, Format: SpeechFormatMP3})
			return err
		}},
	)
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
	for _, c := range illFormedCalls() {
		err := c.call(context.Background(), c.provider(t, server.URL, opts))
		if errorKind(t, err) != ErrKindRateLimited {
			t.Errorf("%s: want rate_limited from the limiter, got %v", c.name, err)
			continue
		}
		if pe := asProviderError(err); pe.RateLimitReason != RateLimitReasonLimiter {
			t.Errorf("%s: want reason limiter, got %v", c.name, err)
		}
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("want nothing sent, got %d requests", n)
	}
}

func TestIllFormedTextFailsInTheAdmittedAttempt(t *testing.T) {
	server, hits := countingServer(t)
	for _, c := range illFormedCalls() {
		name := c.name
		limiter := &admittingLimiter{}
		opts := DefaultClientOptions()
		opts.Limiter = limiter
		err := c.call(context.Background(), c.provider(t, server.URL, opts))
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

// spec §2.5, step 12: ProviderOptions that cannot be merged into the body are refused pre-flight,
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
		make        func() (Provider, error)
	}{
		{"openai", "model", func() (Provider, error) { return OpenAI("sk-test", with...) }},
		{"anthropic", "model", func() (Provider, error) { return Anthropic("sk-ant-test", with...) }},
		{"gemini", "contents", func() (Provider, error) { return Gemini("key", with...) }},
		{"openai_compatible", "model", func() (Provider, error) {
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
			if _, err := chatOf(t, provider).Dispatch(ctx, req); errorKind(t, err) != ErrKindConfiguration {
				t.Errorf("%s, %d provider tools: got %v", kind.name, len(providerTools), err)
			}
			if _, err := chatOf(t, provider).DispatchStream(ctx, req); errorKind(t, err) != ErrKindConfiguration {
				t.Errorf("%s, %d provider tools, streamed: got %v", kind.name, len(providerTools), err)
			}
		}
	}
	if n := limiter.acquired.Load(); n != 0 {
		t.Fatalf("the limiter was asked %d times", n)
	}
}

// attemptPost stops at its first failure: a URL it cannot write before the body is encoded, and a URL that
// net/http cannot parse as configuration before any header is set.
func TestAttemptPostStopsAtItsFirstFailure(t *testing.T) {
	var encoded, headed bool
	post := attemptPost{
		request: wellFormedRequest("m", UserMessage("hi")),
		encode: func() ([]byte, error) {
			encoded = true
			return []byte("{}"), nil
		},
		headers: func(*http.Request) error {
			headed = true
			return nil
		},
	}
	post.url = func() (string, error) { return "", NewConfigurationError("no URL") }
	if _, err := post.build(context.Background()); errorKind(t, err) != ErrKindConfiguration || encoded {
		t.Fatalf("a URL that cannot be written: want configuration before the body, got %v (encoded %v)", err, encoded)
	}
	post.url = func() (string, error) { return "http://[::1", nil }
	_, err := post.build(context.Background())
	if errorKind(t, err) != ErrKindConfiguration || !strings.HasPrefix(asProviderError(err).Message, "build HTTP request") {
		t.Fatalf("an unparsable URL: want configuration, got %v", err)
	}
	if !encoded || headed {
		t.Fatalf("an unparsable URL: want the body encoded and no header set, got %v and %v", encoded, headed)
	}
}

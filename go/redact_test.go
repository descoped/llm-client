package llmclient

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"
)

// A secret the vendor repeats is kept out of the call's error (spec §2.6). The TCK pins one key in each error the
// vendor can send in wire/openai-chat/err-*repeats-the-key; here is what it cannot reach.

const (
	redactTestKey = "vendor-key-0817"
	openChunk     = `data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}` + "\n\n"
)

func secretsOfCredentials(t *testing.T, credentials ...*ProviderCredential) *sentSecrets {
	t.Helper()
	var secrets []sentSecret
	for _, credential := range credentials {
		secrets = append(secrets, sentSecret{newSecretBytes(credential.exposeSecret()), credential.RedactedString()})
	}
	return newSentSecrets(secrets)
}

func TestRedactReplacesTheLongerSecretFirstAndNeverSearchesAReplacement(t *testing.T) {
	key, err := NewAPIKeyCredential("api")
	if err != nil {
		t.Fatal(err)
	}
	token, err := NewOAuthBearerCredential("api-token")
	if err != nil {
		t.Fatal(err)
	}
	secrets := secretsOfCredentials(t, key, token)
	got := secrets.redact("api-token, api; café")
	if want := "<redacted:oauth_bearer>, <redacted:api_key>; café"; got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
	if got := secrets.redact("no secret"); got != "no secret" {
		t.Fatalf("got %q", got)
	}
	if shown := fmt.Sprintf("%v %+v %#v", secrets, secrets, secrets); strings.Contains(shown, "api-token") {
		t.Fatalf("formatting shows a secret: %s", shown)
	}
}

func TestCleanCoversEveryErrorWithText(t *testing.T) {
	key, err := NewAPIKeyCredential(redactTestKey)
	if err != nil {
		t.Fatal(err)
	}
	secrets := secretsOfCredentials(t, key)
	withText := map[LlmProviderErrorKind]bool{
		ErrKindConfiguration: true, ErrKindTransient: true, ErrKindStatus: true,
		ErrKindParse: true, ErrKindHTTP: true, ErrKindInternal: true,
	}
	for _, kind := range AllLlmProviderErrorKinds() {
		sent := &LlmProviderError{Kind: kind, Status: 401}
		if withText[kind] {
			sent.Message = "key " + redactTestKey
		}
		cleaned := secrets.clean(sent)
		if cleaned.Kind != kind || cleaned.Status != 401 {
			t.Fatalf("%s: clean changed the error: %+v", kind, cleaned)
		}
		if withText[kind] && cleaned.Message != "key <redacted:api_key>" {
			t.Fatalf("%s: got %q", kind, cleaned.Message)
		}
	}
}

func TestWipeZeroesTheCallsCopyOnly(t *testing.T) {
	key, err := NewAPIKeyCredential(redactTestKey)
	if err != nil {
		t.Fatal(err)
	}
	secrets := secretsOfCredentials(t, key)
	held := secrets.longestFirst[0].secret.b
	secrets.wipe()
	if strings.Trim(string(held), "\x00") != "" {
		t.Fatal("the call's copy is not wiped")
	}
	if string(key.exposeSecret()) != redactTestKey {
		t.Fatal("the credential's own bytes changed")
	}
}

// requireCleaned fails unless err is a provider error with exactly the given text, and nothing wrapped in it.
func requireCleaned(t *testing.T, err error, want string) {
	t.Helper()
	var pe *LlmProviderError
	if !errors.As(err, &pe) {
		t.Fatalf("not an LlmProviderError: %v", err)
	}
	if pe.Message != want {
		t.Fatalf("got %q, want %q", pe.Message, want)
	}
	if errors.Unwrap(err) != nil {
		t.Fatalf("the error wraps %v", errors.Unwrap(err))
	}
}

// repeatingServer answers every request with status and an error object whose message is text.
func repeatingServer(t *testing.T, status int, text string) string {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = fmt.Fprintf(w, `{"error":{"message":%q}}`, text)
	}))
	t.Cleanup(server.Close)
	return server.URL
}

func TestAnMCPTokenTheVendorRepeatsIsRedacted(t *testing.T) {
	url := repeatingServer(t, http.StatusBadRequest, "server docs refused "+mcpTestToken+" for "+redactTestKey)
	provider := directProvider(Anthropic, redactTestKey)(t, url, DefaultClientOptions())
	req := mcpTestRequest(t, mcpTestToken)
	want := "server docs refused <redacted:oauth_bearer> for <redacted:api_key>"
	_, err := chatOf(t, provider).Dispatch(context.Background(), req)
	requireCleaned(t, err, want)
	_, err = chatOf(t, provider).DispatchStream(context.Background(), req)
	requireCleaned(t, err, want)
}

// keyedLoopback is an openai_compatible provider at baseURL that sends redactTestKey.
func keyedLoopback(t *testing.T, baseURL string, opts ClientOptions) Provider {
	t.Helper()
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID: "loopback", Kind: ProviderKindOpenAICompatible, BaseURL: &baseURL,
	})
	if err != nil {
		t.Fatal(err)
	}
	credential, err := NewAPIKeyCredential(redactTestKey)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = credential.Close() }()
	provider := mustProvider(t)(CreateProvider(profile, credential, opts))
	t.Cleanup(func() { _ = provider.Close() })
	return provider
}

// lateErrorServer streams one chunk, then, once released, an error event that repeats text.
func lateErrorServer(t *testing.T, chunk, text string) (url string, release chan struct{}) {
	t.Helper()
	release = make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(chunk))
		w.(http.Flusher).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		_, _ = fmt.Fprintf(w, "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":%q,\"code\":401}}\n\n", text)
	}))
	t.Cleanup(server.Close)
	return server.URL, release
}

// streamError reads stream to its error.
func streamError(t *testing.T, stream *ChunkStream) error {
	t.Helper()
	for {
		if _, more, err := stream.Next(); err != nil {
			return err
		} else if !more {
			t.Fatal("the stream ended without an error")
		}
	}
}

func TestAStreamOutlivesItsProviderAndStillRedacts(t *testing.T) {
	url, release := lateErrorServer(t, openChunk, "refused "+redactTestKey)
	limiter := &admittingLimiter{}
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	provider := keyedLoopback(t, url, opts)
	stream, err := chatOf(t, provider).DispatchStream(context.Background(), pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()
	_ = provider.Close()
	close(release)
	const want = "refused <redacted:api_key>"
	requireCleaned(t, streamError(t, stream), want)
	limiter.mu.Lock()
	defer limiter.mu.Unlock()
	if len(limiter.released) != 1 {
		t.Fatalf("want one release, got %d", len(limiter.released))
	}
	requireCleaned(t, limiter.released[0].Error, want)
}

func TestAStreamOutlivesItsMCPCredentialAndStillRedacts(t *testing.T) {
	start := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"m\"," +
		"\"usage\":{\"input_tokens\":1}}}\n\n"
	url, release := lateErrorServer(t, start, "refused "+mcpTestToken)
	provider := directProvider(Anthropic, redactTestKey)(t, url, DefaultClientOptions())
	req := mcpTestRequest(t, mcpTestToken)
	stream, err := chatOf(t, provider).DispatchStream(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stream.Close() }()
	_ = req.ProviderTools[0].(MCPTool).Servers[0].Authorization.Close()
	close(release)
	requireCleaned(t, streamError(t, stream), "refused <redacted:oauth_bearer>")
}

// recordingPolicy keeps the error it is asked about, and stops.
type recordingPolicy struct{ asked *LlmProviderError }

func (p *recordingPolicy) Decide(rc RetryContext) RetryDecision {
	p.asked = rc.Error
	return RetryDecisionStop{}
}

func TestTheLimiterAndThePolicyGetTheCleanedError(t *testing.T) {
	limiter, policy := &admittingLimiter{}, &recordingPolicy{}
	opts := DefaultClientOptions()
	opts.Limiter, opts.RetryPolicy = limiter, policy
	provider := keyedLoopback(t, repeatingServer(t, http.StatusInternalServerError, "sent "+redactTestKey), opts)
	_, err := chatOf(t, provider).Dispatch(context.Background(), pingRequest())
	const want = "sent <redacted:api_key>"
	requireCleaned(t, err, want)
	requireCleaned(t, policy.asked, want)
	if len(limiter.released) != 1 {
		t.Fatalf("want one release, got %d", len(limiter.released))
	}
	requireCleaned(t, limiter.released[0].Error, want)
}

// The error of a refused stream, read from a 2xx body that is not audio, is cleaned as well.
func TestARefusedStreamRedacts(t *testing.T) {
	url := repeatingServer(t, http.StatusOK, "sent "+redactTestKey)
	limiter := &admittingLimiter{}
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	provider := keyedLoopback(t, url, opts)
	generator, ok := provider.SpeechGenerator()
	if !ok {
		t.Fatal("no speech generator")
	}
	_, err := generator.GenerateSpeechStream(context.Background(),
		SpeechRequest{Model: "m", Input: "hi", Format: SpeechFormatPCM})
	if err == nil {
		t.Fatal("want an error")
	}
	if strings.Contains(err.Error(), redactTestKey) || !strings.Contains(err.Error(), "<redacted:api_key>") {
		t.Fatalf("not redacted: %v", err)
	}
	if released := limiter.released[0].Error; strings.Contains(released.Error(), redactTestKey) {
		t.Fatalf("the limiter saw the key: %v", released)
	}
}

// The call's copy of the secret is wiped however its stream ends; reading the chunk channel to its end, or Close,
// waits for the producer, which has wiped it by then.
func TestAStreamWipesItsSecretsHoweverItEnds(t *testing.T) {
	ends := map[string]func(stream *ChunkStream, cancel func(), release chan struct{}){
		"closed": func(stream *ChunkStream, _ func(), _ chan struct{}) { _ = stream.Close() },
		"cancelled": func(stream *ChunkStream, cancel func(), _ chan struct{}) {
			cancel()
			_ = stream.Close()
		},
		"failed": func(stream *ChunkStream, _ func(), release chan struct{}) {
			close(release)
			_ = streamError(t, stream)
		},
	}
	for name, end := range ends {
		t.Run(name, func(t *testing.T) {
			url, release := lateErrorServer(t, openChunk, "late")
			egress := keyedLoopback(t, url, DefaultClientOptions()).(*OpenAIChatProvider).egress
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			head, err := egress.stream(ctx, dispatchStreamCall("m"),
				func(ctx context.Context) (*http.Request, error) {
					return http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
				}, nil)
			if err != nil {
				t.Fatal(err)
			}
			held := head.secrets.longestFirst[0].secret.b
			if string(held) != redactTestKey {
				t.Fatalf("the call holds %d bytes, not the key", len(held))
			}
			stream := egress.spawnSSEStream(ctx, head, nil, translatorFunc(func(event SSEEvent) ([]StreamingChunk, error) {
				if strings.Contains(event.Data, "late") {
					return nil, NewParseError("late")
				}
				return []StreamingChunk{ModelIDChunk{Model: "m"}}, nil
			}))
			end(stream, cancel, release)
			if strings.Trim(string(held), "\x00") != "" {
				t.Fatal("the call's copy is not wiped")
			}
		})
	}
}

// A stream that nobody can read or close any more ends with the garbage collection, whatever its server still sends.
// A dropped stream reports no end of its call: the collector finds it at no set time (spec §6.5).
func TestAStreamDroppedBeforeItsFirstReadClosesItsConnection(t *testing.T) {
	gone := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(gone)
		w.Header().Set("Content-Type", "text/event-stream")
		for r.Context().Err() == nil {
			_, _ = io.WriteString(w, openChunk)
			w.(http.Flusher).Flush()
			time.Sleep(time.Millisecond)
		}
	}))
	defer server.Close()
	released := make(chan struct{})
	options := DefaultClientOptions()
	options.Limiter = releaseLimiter(func(AttemptOutcome) { close(released) })
	options.Observer = endObserver(func(event CallEndEvent) { t.Errorf("reported %+v", event) })
	provider := keyedLoopback(t, server.URL, options)
	func() {
		chat, _ := provider.Chat()
		request := LlmRequest{Model: "m", MaxTokens: 16, Messages: []Message{UserMessage("a")}}
		if _, err := chat.DispatchStream(context.Background(), request); err != nil {
			t.Fatal(err)
		}
	}()
	deadline := time.After(5 * time.Second)
	for open := []chan struct{}{gone, released}; len(open) > 0; {
		runtime.GC()
		select {
		case <-open[0]:
			open = open[1:]
		case <-time.After(20 * time.Millisecond):
		case <-deadline:
			server.CloseClientConnections()
			t.Fatal("the dropped stream holds its connection or its permit")
		}
	}
}

// releaseLimiter admits every attempt and is told each release.
type releaseLimiter func(AttemptOutcome)

func (l releaseLimiter) Acquire(context.Context, CallInfo) (Permit, error) { return l, nil }
func (l releaseLimiter) Release(outcome AttemptOutcome)                    { l(outcome) }

// translatorFunc is a translator of a stream that states no usage.
type translatorFunc func(SSEEvent) ([]StreamingChunk, error)

func (f translatorFunc) translate(ev SSEEvent) ([]StreamingChunk, error) { return f(ev) }
func (translatorFunc) usage() *TokenUsage                                { return nil }

// A read that fails because the request timed out is still cancelled once the caller has cancelled (spec §1.7).
func TestACancellationWinsOverTheTimeoutOfARefusedStreamsBody(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	request, cancelRequest := context.WithCancel(ctx)
	defer cancelRequest()
	body := readerFunc(func([]byte) (int, error) {
		<-request.Done() // stream_idle has run out
		cancel()
		return 0, request.Err()
	})
	_, err := readStreamBody(ctx, &http.Response{Body: io.NopCloser(body)}, cancelRequest, time.Millisecond, 1)
	if err == nil || err.Kind != ErrKindCancelled {
		t.Fatalf("got %v, want cancelled", err)
	}
}

type readerFunc func([]byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }

// encoding/json names at most the character it stopped at, never the rest of a token: a piece of a key would not be
// found by a search for the whole key.
func TestAnAnswerThatIsNotJSONLeavesNoPieceOfTheKey(t *testing.T) {
	readers := map[string]func([]byte) error{
		"answer":     func(raw []byte) error { _, err := readAnswer(raw, "test"); return err },
		"decision":   func(raw []byte) error { _, err := readSystemOneBody(raw); return err },
		"embeddings": func(raw []byte) error { _, _, err := readEmbeddingAnswer(raw, "data"); return err },
	}
	bodies := []string{
		redactTestKey, `{"a":` + redactTestKey + `}`, `{"a":1}` + redactTestKey, `{` + redactTestKey + `:1}`,
		`{"a":"` + redactTestKey, `{"a":"\` + redactTestKey + `"}`, `{"a":0817}`, `{"a":true` + redactTestKey + `}`,
		`["` + redactTestKey + `"]`, `"` + redactTestKey + `"`,
	}
	check := func(name, body string, err error) {
		if err == nil {
			t.Fatalf("%s took %s", name, body)
		}
		for _, piece := range []string{"vend", "key-", "17"} {
			if strings.Contains(err.Error(), piece) {
				t.Errorf("%s of %s quotes the key: %v", name, body, err)
			}
		}
	}
	for name, read := range readers {
		for _, body := range bodies {
			check(name, body, read([]byte(body)))
		}
	}
	twice := `{"` + redactTestKey + `":1,"` + redactTestKey + `":2}`
	check("decision", twice, readers["decision"]([]byte(twice)))
}

// The aggregator knows no secret, so its error quotes nothing of the arguments (spec §4.2).
func TestAnErrorAboutToolArgumentsQuotesNoneOfThem(t *testing.T) {
	for _, args := range []string{
		`"` + redactTestKey + `"`, `["` + redactTestKey + `"]`, redactTestKey, `{"a":` + redactTestKey + `}`,
		`{"a":"` + redactTestKey, `{}` + redactTestKey, "4717", `{"a":4717e678901}`,
	} {
		aggregator := NewStreamAggregator()
		for _, chunk := range []StreamingChunk{
			ToolUseStartChunk{ID: "t", Name: "f"}, ToolUseDeltaChunk{PartialArgs: args},
		} {
			if err := aggregator.Push(chunk); err != nil {
				t.Fatal(err)
			}
		}
		err := aggregator.Push(ToolUseStopChunk{})
		if err == nil {
			t.Fatalf("took %s", args)
		}
		for _, piece := range []string{"vend", "key-", "17"} {
			if strings.Contains(err.Error(), piece) {
				t.Errorf("%s is quoted: %v", args, err)
			}
		}
	}
}

package llmclient

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// A streamed and a unary answer of a chat server.
const (
	transportStreamAnswer = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
	transportUnaryAnswer  = `{"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},` +
		`"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`
)

func mustTLSFile(t *testing.T, name string) string {
	t.Helper()
	text, err := tlsFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return text
}

func ecIdentity(t *testing.T) *ClientIdentity {
	t.Helper()
	identity, err := NewClientIdentity(mustTLSFile(t, "client-ec.pem"), mustTLSFile(t, "client-ec.pkcs8.key"))
	if err != nil {
		t.Fatal(err)
	}
	return identity
}

// clientCertificateServer serves handler to clients with a certificate from the test authority. configure, which may
// be nil, changes the server before it starts.
func clientCertificateServer(t *testing.T, handler http.HandlerFunc, configure func(*httptest.Server)) *httptest.Server {
	t.Helper()
	certificate, err := tls.X509KeyPair([]byte(mustTLSFile(t, "server.pem")), []byte(mustTLSFile(t, "server.key")))
	if err != nil {
		t.Fatal(err)
	}
	authority := x509.NewCertPool()
	if !authority.AppendCertsFromPEM([]byte(mustTLSFile(t, "authority.pem"))) {
		t.Fatal("no authority")
	}
	server := httptest.NewUnstartedServer(handler)
	server.TLS = &tls.Config{
		MinVersion:   tls.VersionTLS12,
		Certificates: []tls.Certificate{certificate},
		ClientCAs:    authority,
		ClientAuth:   tls.RequireAndVerifyClientCert,
	}
	if configure != nil {
		configure(server)
	}
	server.StartTLS()
	t.Cleanup(server.Close)
	return server
}

func requireConfiguration(t *testing.T, err error, texts ...string) {
	t.Helper()
	if !isConfiguration(err) {
		t.Fatalf("got %v, want configuration", err)
	}
	for _, text := range texts {
		if !strings.Contains(err.Error(), text) {
			t.Fatalf("%q does not name %s", err, text)
		}
	}
}

func TestClientIdentityMayBeClosedOnceTheProviderIsBuilt(t *testing.T) {
	server := clientCertificateServer(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(transportUnaryAnswer))
	}, nil)
	authority := mustTLSFile(t, "authority.pem")
	identity := ecIdentity(t)
	key := identity.privateKeyPEM.b
	provider, err := OpenAICompatible(server.URL, "k",
		WithClientOptions(ClientOptions{TrustAnchorsPEM: &authority, ClientIdentity: identity}))
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	_ = identity.Close()
	_ = identity.Close()
	if !bytes.Equal(key, make([]byte, len(key))) {
		t.Fatal("Close leaves the key")
	}
	response, err := chatOf(t, provider).Dispatch(context.Background(), pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	if response.Text() != "hi" {
		t.Fatalf("answer %q", response.Text())
	}
}

func TestClosedClientIdentityIsConfiguration(t *testing.T) {
	closed := ecIdentity(t)
	_ = closed.Close()
	for name, identity := range map[string]*ClientIdentity{"closed": closed, "zero": {}} {
		_, err := OpenAICompatible("https://127.0.0.1:1", "k", WithClientOptions(ClientOptions{ClientIdentity: identity}))
		if err == nil {
			t.Fatalf("%s: the provider was built", name)
		}
		requireConfiguration(t, err, "ClientOptions.ClientIdentity")
	}
}

// Each adapter has its own constructor: every one takes both options into its transport, the anchors in place of the
// system's roots, and keeps neither.
func TestOptionsOfAProviderHoldNoTLSMaterial(t *testing.T) {
	authority := mustTLSFile(t, "authority.pem")
	identity := ecIdentity(t)
	defer identity.Close()
	option := WithClientOptions(ClientOptions{TrustAnchorsPEM: &authority, ClientIdentity: identity})
	onlyAuthority := x509.NewCertPool()
	if !onlyAuthority.AppendCertsFromPEM([]byte(authority)) {
		t.Fatal("no authority")
	}
	for name, build := range everyFactory(option) {
		provider, err := build()
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		egress := egressOf(t, provider)
		if options := egress.Options(); options.TrustAnchorsPEM != nil || options.ClientIdentity != nil {
			t.Errorf("%s: the options hold TLS material", name)
		}
		config := egress.transport.TLSClientConfig
		if config == nil || config.GetClientCertificate == nil || config.InsecureSkipVerify {
			t.Errorf("%s: the transport has not got both options", name)
		} else if !onlyAuthority.Equal(config.RootCAs) {
			t.Errorf("%s: the transport trusts other roots than the anchor", name)
		}
		_ = provider.Close()
	}
	broken := "no PEM"
	for name, build := range everyFactory(WithClientOptions(ClientOptions{TrustAnchorsPEM: &broken})) {
		if _, err := build(); !isConfiguration(err) {
			t.Errorf("%s: unusable trust anchors gave %v", name, err)
		}
	}
}

func everyFactory(option DirectOption) map[string]func() (Provider, error) {
	return map[string]func() (Provider, error){
		"openai":            func() (Provider, error) { return OpenAI("k", option) },
		"openai_compatible": func() (Provider, error) { return OpenAICompatible("https://127.0.0.1:1", "k", option) },
		"openrouter":        func() (Provider, error) { return OpenRouter("k", option) },
		"gemini":            func() (Provider, error) { return Gemini("k", option) },
		"anthropic":         func() (Provider, error) { return Anthropic("k", option) },
		"system_one":        func() (Provider, error) { return SystemOne("k", option) },
	}
}

func egressOf(t *testing.T, provider Provider) *httpEgress {
	t.Helper()
	switch p := provider.(type) {
	case *OpenAIResponsesProvider:
		return p.egress
	case *OpenAIChatProvider:
		return p.egress
	case *GeminiProvider:
		return p.egress
	case *AnthropicProvider:
		return p.egress
	case *SystemOneProvider:
		return p.egress
	}
	t.Fatalf("no egress in %T", provider)
	return nil
}

// Close must not wait for the call whose callback closes the provider, and nothing is sent once it is closed.
func TestTraceContextCallbackMayCloseTheProvider(t *testing.T) {
	var requests atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { requests.Add(1) }))
	defer server.Close()
	limiter := &recordingLimiter{}
	var provider Provider
	provider, err := OpenAICompatible(server.URL, "k", WithClientOptions(ClientOptions{
		Limiter: limiter,
		TraceContext: func(context.Context) *TraceContext {
			_ = provider.Close()
			return nil
		},
	}))
	if err != nil {
		t.Fatal(err)
	}
	ended := make(chan error, 1)
	go func() {
		_, err := chatOf(t, provider).Dispatch(context.Background(), pingRequest())
		ended <- err
	}()
	select {
	case err := <-ended:
		requireConfiguration(t, err, errProviderClosed)
	case <-time.After(10 * time.Second):
		t.Fatal("the callback cannot close the provider")
	}
	if n := requests.Load(); n != 0 {
		t.Fatalf("%d requests were sent after the close", n)
	}
	limiter.mu.Lock()
	defer limiter.mu.Unlock()
	if text := fmt.Sprint(limiter.events); strings.Count(text, "release") != 1 {
		t.Fatalf("the permit was not released once: %s", text)
	}
}

func TestTraceContextCallbackGetsTheCallersContext(t *testing.T) {
	var requests atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if requests.Add(1)%2 == 1 {
			w.Header().Set("Retry-After-Ms", "1")
			w.WriteHeader(http.StatusTooManyRequests)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(transportStreamAnswer))
	}))
	defer server.Close()
	for name, observer := range map[string]LlmObserver{"unobserved": nil, "observed": &recordingObserver{}} {
		var seen []context.Context
		provider, err := OpenAICompatible(server.URL, "k", WithClientOptions(ClientOptions{
			Observer: observer,
			TraceContext: func(ctx context.Context) *TraceContext {
				seen = append(seen, ctx)
				return nil
			},
		}))
		if err != nil {
			t.Fatal(err)
		}
		ctx := context.WithValue(context.Background(), requestIDKey{}, "req-7")
		stream, err := chatOf(t, provider).DispatchStream(ctx, pingRequest())
		if err != nil {
			t.Fatal(err)
		}
		if _, err := CollectStream(stream, nil); err != nil {
			t.Fatal(err)
		}
		// The very context, not one derived from it that carries the client's own values.
		if !slices.Equal(seen, []context.Context{ctx, ctx}) {
			t.Fatalf("%s: contexts %v, want the caller's for each of 2 attempts", name, seen)
		}
		_ = provider.Close()
	}
}

// callingLimiter makes a call of its own with the context it gets, as one that asks another service does.
type callingLimiter struct{ call func(context.Context) error }

type freePermit struct{}

func (freePermit) Release(AttemptOutcome) {}

func (l callingLimiter) Acquire(ctx context.Context, _ CallInfo) (Permit, error) {
	return freePermit{}, l.call(ctx)
}

// A call a limiter makes to another provider, with the context it got, is no part of the call it admits.
func TestACallOfALimiterIsNoAttemptOfTheCallItAdmits(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(transportUnaryAnswer))
	}))
	defer server.Close()
	inner, err := OpenAICompatible(server.URL, "k")
	if err != nil {
		t.Fatal(err)
	}
	defer inner.Close()
	observer := &recordingObserver{}
	outer, err := OpenAICompatible(server.URL, "k", WithClientOptions(ClientOptions{
		Observer: observer,
		Limiter: callingLimiter{func(ctx context.Context) error {
			_, err := chatOf(t, inner).Dispatch(ctx, pingRequest())
			return err
		}},
	}))
	if err != nil {
		t.Fatal(err)
	}
	defer outer.Close()
	if _, err := chatOf(t, outer).Dispatch(context.Background(), pingRequest()); err != nil {
		t.Fatal(err)
	}
	observer.mu.Lock()
	defer observer.mu.Unlock()
	if len(observer.attempts) != 1 {
		t.Fatalf("%d attempts reported, want the one of the observed call", len(observer.attempts))
	}
}

// callingObserver makes a call of its own, once, with the context it got when an attempt ends.
type callingObserver struct {
	recordingObserver
	once sync.Once
	call func(context.Context)
}

func (o *callingObserver) OnAttemptEnd(ctx context.Context, e AttemptEndEvent) {
	o.recordingObserver.OnAttemptEnd(ctx, e)
	o.once.Do(func() { o.call(ctx) })
}

// A call an observer makes to another provider, with the context it got, is no part of the call it reports.
func TestACallOfAnObserverIsNoAttemptOfTheCallItReports(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(transportUnaryAnswer))
	}))
	defer server.Close()
	inner, err := OpenAICompatible(server.URL, "k")
	if err != nil {
		t.Fatal(err)
	}
	defer inner.Close()
	observer := &callingObserver{call: func(ctx context.Context) {
		if _, err := chatOf(t, inner).Dispatch(ctx, pingRequest()); err != nil {
			t.Error(err)
		}
	}}
	outer, err := OpenAICompatible(server.URL, "k", WithClientOptions(ClientOptions{Observer: observer}))
	if err != nil {
		t.Fatal(err)
	}
	defer outer.Close()
	if _, err := chatOf(t, outer).Dispatch(context.Background(), pingRequest()); err != nil {
		t.Fatal(err)
	}
	if len(observer.attempts) != 1 {
		t.Fatalf("%d attempts reported, want the one of the observed call", len(observer.attempts))
	}
}

// The connection of a provider with TLS options is HTTP/2 where the server speaks it, stays open for a stream that
// runs when the provider is closed, and goes with it.
func TestTLSOptionsKeepHTTP2AndLeaveNoIdleConnection(t *testing.T) {
	closed := make(chan struct{})
	finish := make(chan struct{})
	server := clientCertificateServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.ProtoMajor != 2 {
			t.Errorf("protocol %s", r.Proto)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.(http.Flusher).Flush()
		<-finish
		_, _ = w.Write([]byte(transportStreamAnswer))
	}, func(server *httptest.Server) {
		server.EnableHTTP2 = true
		server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
			if state == http.StateClosed {
				close(closed) // a second connection would close it twice
			}
		}
	})
	authority := mustTLSFile(t, "authority.pem")
	identity := ecIdentity(t)
	defer identity.Close()
	provider, err := OpenAICompatible(server.URL, "k",
		WithClientOptions(ClientOptions{TrustAnchorsPEM: &authority, ClientIdentity: identity}))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := chatOf(t, provider).DispatchStream(context.Background(), pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	_ = provider.Close()
	close(finish)
	response, err := CollectStream(stream, nil)
	if err != nil {
		t.Fatalf("the close cut the stream off: %v", err)
	}
	if response.Text() != "hi" {
		t.Fatalf("answer %q", response.Text())
	}
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("the connection outlived the provider")
	}
}

// A POST that an HTTP/2 server refuses before it processes it is not sent again inside its attempt (spec §6.1). The
// shared server speaks no HTTP/2.
func TestAPostIsSentOncePerAttemptOverHTTP2(t *testing.T) {
	const refusedStream = 0x7
	refusals := map[string]func(stream []byte) []byte{
		"REFUSED_STREAM": func(stream []byte) []byte { return http2Frame(0x3, 0, stream, []byte{0, 0, 0, refusedStream}) },
		"GOAWAY":         func([]byte) []byte { return http2Frame(0x7, 0, make([]byte, 4), make([]byte, 8)) },
	}
	for name, refuse := range refusals {
		t.Run(name, func(t *testing.T) {
			var posts atomic.Int32
			server := httptest.NewUnstartedServer(nil)
			server.TLS = &tls.Config{MinVersion: tls.VersionTLS12, NextProtos: []string{"h2"}}
			server.Config.TLSNextProto = map[string]func(*http.Server, *tls.Conn, http.Handler){
				"h2": func(_ *http.Server, conn *tls.Conn, _ http.Handler) { refusePosts(conn, &posts, refuse) },
			}
			server.StartTLS()
			t.Cleanup(server.Close)
			authority := string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: server.Certificate().Raw}))
			provider, err := OpenAICompatible(server.URL, "k",
				WithClientOptions(ClientOptions{TrustAnchorsPEM: &authority, RetryPolicy: NoRetry{}}))
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = provider.Close() }()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_, err = chatOf(t, provider).Dispatch(ctx, pingRequest())
			var failure *LlmProviderError
			if !errors.As(err, &failure) || failure.Kind != ErrKindHTTP {
				t.Errorf("got %v, want http", err)
			}
			if sent := posts.Load(); sent != 1 {
				t.Errorf("the POST was sent %d times", sent)
			}
		})
	}
}

// refusePosts counts the complete requests on an HTTP/2 connection (RFC 9113) and answers each with refuse of its
// stream.
func refusePosts(conn *tls.Conn, posts *atomic.Int32, refuse func(stream []byte) []byte) {
	const dataFrame, settingsFrame, endStream = 0x0, 0x4, 0x1
	defer func() { _ = conn.Close() }()
	_, _ = conn.Write(http2Frame(settingsFrame, 0, make([]byte, 4), nil))
	if _, err := io.CopyN(io.Discard, conn, int64(len("PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"))); err != nil {
		return
	}
	head := make([]byte, 9)
	for {
		if _, err := io.ReadFull(conn, head); err != nil {
			return
		}
		length := int64(head[0])<<16 | int64(head[1])<<8 | int64(head[2])
		if _, err := io.CopyN(io.Discard, conn, length); err != nil {
			return
		}
		if head[3] == dataFrame && head[4]&endStream != 0 {
			posts.Add(1)
			_, _ = conn.Write(refuse(slices.Clone(head[5:])))
		}
	}
}

func http2Frame(kind, flags byte, stream, payload []byte) []byte {
	return slices.Concat([]byte{0, 0, byte(len(payload)), kind, flags}, stream, payload)
}

func TestClientIdentityHasNoSerializedFormAndPrintsRedacted(t *testing.T) {
	identity := ecIdentity(t)
	defer identity.Close()
	if _, err := json.Marshal(identity); err == nil {
		t.Error("the identity has a JSON form")
	}
	if _, err := identity.MarshalText(); err == nil {
		t.Error("the identity has a text form")
	}
	secret := strings.Split(mustTLSFile(t, "client-ec.pkcs8.key"), "\n")[1]
	renderings := []string{secret, strings.Trim(fmt.Sprint([]byte(secret)), "[]"), fmt.Sprintf("%x", secret)}
	for _, verb := range []string{"%s", "%q", "%v", "%+v", "%#v", "%d", "%x"} {
		if got := fmt.Sprintf(verb, identity); got != "<redacted:client_identity>" {
			t.Errorf("%s = %q", verb, got)
		}
		held := fmt.Sprintf(verb, struct{ identity *ClientIdentity }{identity})
		for _, rendering := range renderings {
			if strings.Contains(held, rendering) {
				t.Errorf("%s of a struct that holds the identity shows the key", verb)
			}
		}
	}
}

// What the shared cases do not have: a key that signs nothing, a key under the label of another form, and
// certificates joined without a line break between them, which pem.Decode passes over beside one it reads.
func TestUnusableTLSMaterialIsRefusedByName(t *testing.T) {
	chain := mustTLSFile(t, "client-ec.pem")
	key := mustTLSFile(t, "client-ec.pkcs8.key")
	const x25519 = "-----BEGIN PRIVATE KEY-----\n" +
		"MC4CAQAwBQYDK2VuBCIEIHcHbQpzGKV9PBbBclGyZkXfTC+H68CZKrF3+6UduSwq\n-----END PRIVATE KEY-----\n"
	joined := chain + strings.TrimSpace(chain) + chain
	for name, c := range map[string]struct{ chain, key, option string }{
		"x25519":       {chain, x25519, "privateKeyPEM is a key of a type"},
		"other label":  {chain, strings.ReplaceAll(key, "PRIVATE KEY", "RSA PRIVATE KEY"), "privateKeyPEM"},
		"joined chain": {joined, key, "certificateChainPEM"},
	} {
		t.Run(name, func(t *testing.T) {
			identity, err := NewClientIdentity(c.chain, c.key)
			if identity != nil {
				t.Error("an identity beside the error")
			}
			requireConfiguration(t, err, "ClientIdentity", c.option)
		})
	}
	authority := mustTLSFile(t, "authority.pem")
	anchors := authority + strings.TrimSpace(authority) + mustTLSFile(t, "other-authority.pem")
	_, err := OpenAICompatible("https://127.0.0.1:1", "k", WithClientOptions(ClientOptions{TrustAnchorsPEM: &anchors}))
	requireConfiguration(t, err, "ClientOptions.TrustAnchorsPEM")
}

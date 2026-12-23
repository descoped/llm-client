package llmclient

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func runClientTLSVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "client-tls.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkClientTLSCase(c), passed, failed)
	}
}

// checkClientTLSCase builds a provider with the case's trust anchors and client identity: it is built when the case
// expects ok, else refused as expected. No text form of the identity and the options holds the secret.
func checkClientTLSCase(c map[string]any) error {
	exp, _ := jsonMap(c, "expected")
	wantOK, _ := jsonBool(exp, "ok")
	provider, err := clientTLSCaseProvider(c, exp)
	if !wantOK {
		if err == nil {
			_ = provider.Close()
			return fmt.Errorf("provider created, expected a refusal")
		}
		return checkCredentialRefusal(err, exp)
	}
	if err != nil {
		return fmt.Errorf("expected ok: %w", err)
	}
	return provider.Close()
}

func clientTLSCaseProvider(c, exp map[string]any) (Provider, error) {
	opts := DefaultClientOptions()
	opts.TrustAnchorsPEM = optJSONString(c, "trust_anchors_pem")
	if pem, has := jsonMap(c, "client_identity"); has {
		chain, _ := jsonString(pem, "certificate_chain_pem")
		key, _ := jsonString(pem, "private_key_pem")
		identity, err := NewClientIdentity(chain, key)
		if err != nil {
			return nil, err
		}
		defer identity.Close()
		opts.ClientIdentity = identity
		if err := checkIdentityRedaction(identity, opts, exp); err != nil {
			return nil, err
		}
	}
	return OpenAICompatible(*optJSONString(c, "base_url"), "key", WithClientOptions(opts))
}

// checkIdentityRedaction checks that every text form of an identity is exactly the redacted string, when the case
// states one, and that neither they nor the options with it hold the secret.
func checkIdentityRedaction(identity *ClientIdentity, opts ClientOptions, exp map[string]any) error {
	forms := []string{
		identity.String(), identity.GoString(), identity.LogValue().String(),
		fmt.Sprintf("%v", identity), fmt.Sprintf("%+v", identity), fmt.Sprintf("%#v", identity),
	}
	if want, stated := jsonString(exp, "redacted_string"); stated {
		for _, form := range forms {
			if form != want {
				return fmt.Errorf("a text form of the identity is not %q", want)
			}
		}
	}
	if secret, stated := jsonString(exp, "must_not_contain"); stated {
		for _, form := range append(forms, fmt.Sprintf("%v", opts), fmt.Sprintf("%+v", opts), fmt.Sprintf("%#v", opts)) {
			if strings.Contains(form, secret) {
				return fmt.Errorf("the secret shows")
			}
		}
	}
	return nil
}

// tlsFile is the text of a file of tck/tls.
func tlsFile(name string) (string, error) {
	text, err := os.ReadFile(filepath.Join("..", "tck", "tls", name))
	return string(text), err
}

// applyTransportOptions sets what a scenario's client_options states of trust_anchors, client_identity and
// trace_context (spec §8.2). It returns the scripted callback, nil when the scenario has none.
func applyTransportOptions(co map[string]any, opts *ClientOptions) (*scriptedTraceContext, error) {
	if names, ok := jsonSlice(co, "trust_anchors"); ok {
		var anchors strings.Builder
		for _, name := range names {
			text, err := tlsFile(name.(string))
			if err != nil {
				return nil, err
			}
			anchors.WriteString(text)
		}
		joined := anchors.String()
		opts.TrustAnchorsPEM = &joined
	}
	if files, ok := jsonMap(co, "client_identity"); ok {
		chainName, _ := jsonString(files, "certificate_chain")
		keyName, _ := jsonString(files, "private_key")
		chain, err := tlsFile(chainName)
		if err != nil {
			return nil, err
		}
		key, err := tlsFile(keyName)
		if err != nil {
			return nil, err
		}
		if opts.ClientIdentity, err = NewClientIdentity(chain, key); err != nil {
			return nil, fmt.Errorf("client_identity: %w", err)
		}
	}
	answers, ok := jsonSlice(co, "trace_context")
	if !ok {
		return nil, nil
	}
	scripted := &scriptedTraceContext{answers: answers}
	opts.TraceContext = scripted.traceContext
	return scripted, nil
}

// scriptedTraceContext answers the trace_context callback from the scenario, one item for each attempt (spec §6.7).
type scriptedTraceContext struct {
	mu      sync.Mutex
	answers []any
	extra   int
}

func (s *scriptedTraceContext) traceContext(context.Context) *TraceContext {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.answers) == 0 {
		s.extra++
		return nil
	}
	answer := s.answers[0]
	s.answers = s.answers[1:]
	switch a := answer.(type) {
	case nil:
		return nil
	case map[string]any:
		traceparent, _ := jsonString(a, "traceparent")
		tracestate, _ := jsonString(a, "tracestate")
		return &TraceContext{Traceparent: traceparent, Tracestate: tracestate}
	}
	panic("the scenario makes the callback fail")
}

// check: the callback is asked once for each attempt, no more and no less.
func (s *scriptedTraceContext) check() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.answers)+s.extra != 0 {
		return fmt.Errorf("trace_context: %d answers left, %d calls too many", len(s.answers), s.extra)
	}
	return nil
}

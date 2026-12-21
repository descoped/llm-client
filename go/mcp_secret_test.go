package llmclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

// An MCP server's Authorization is a secret inside a request (spec §1.6, §2.4): it prints redacted,
// the JSON form leaves it out, and so the request_digest does not hold it. The TCK pins the same in
// vectors/cassette/jcs-mcp-request-with-authorization and wire/preflight/err-mcp-authorization-closed.

const mcpTestToken = "mcp-secret-token-0451"

func mcpTestRequest(t *testing.T, token string) LlmRequest {
	t.Helper()
	server := MCPServer{Name: "docs", URL: "https://mcp.example.com/mcp"}
	if token != "" {
		credential, err := NewOAuthBearerCredential(token)
		if err != nil {
			t.Fatalf("NewOAuthBearerCredential: %v", err)
		}
		t.Cleanup(func() { _ = credential.Close() })
		server.Authorization = credential
	}
	return LlmRequest{
		Model:         "claude-haiku-5-5",
		Messages:      []Message{UserMessage("Hi")},
		MaxTokens:     64,
		ProviderTools: []ProviderTool{MCPTool{Servers: []MCPServer{server}}},
	}
}

func TestMCPFormattingShowsTheTokenRedacted(t *testing.T) {
	req := mcpTestRequest(t, mcpTestToken)
	server := req.ProviderTools[0].(MCPTool).Servers[0]
	values := map[string]any{"request": req, "request pointer": &req, "server": server, "server pointer": &server}
	for name, value := range values {
		for _, verb := range []string{"%v", "%+v", "%#v", "%s"} {
			shown := fmt.Sprintf(verb, value)
			if strings.Contains(shown, mcpTestToken) {
				t.Fatalf("%s with %s shows the token: %s", name, verb, shown)
			}
			if !strings.Contains(shown, "<redacted:oauth_bearer>") {
				t.Fatalf("%s with %s does not show <redacted:oauth_bearer>: %s", name, verb, shown)
			}
		}
	}
	var logged bytes.Buffer
	slog.New(slog.NewTextHandler(&logged, nil)).Info("call", "request", req, "server", server)
	slog.New(slog.NewJSONHandler(&logged, nil)).Info("call", "request", req, "server", server)
	if strings.Contains(logged.String(), mcpTestToken) {
		t.Fatalf("slog shows the token: %s", logged.String())
	}
}

func TestMCPJSONFormLeavesTheTokenOut(t *testing.T) {
	encoded, err := json.Marshal(mcpTestRequest(t, mcpTestToken))
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if strings.Contains(string(encoded), mcpTestToken) || strings.Contains(string(encoded), "authorization") {
		t.Fatalf("the JSON form holds the authorization: %s", encoded)
	}
}

func TestMCPDigestIsTheSameWithAndWithoutAToken(t *testing.T) {
	with, err := RequestDigest(mcpTestRequest(t, mcpTestToken))
	if err != nil {
		t.Fatalf("RequestDigest: %v", err)
	}
	without, err := RequestDigest(mcpTestRequest(t, ""))
	if err != nil {
		t.Fatalf("RequestDigest: %v", err)
	}
	if with != without {
		t.Fatalf("digests differ: %s and %s", with, without)
	}
}

func TestMCPClosedAuthorizationIsRefusedPreflight(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	factories := map[string]func(string, ...DirectOption) (Provider, error){
		"anthropic": Anthropic, "openai": OpenAI, "gemini": Gemini,
	}
	for name, factory := range factories {
		provider, err := factory("key-mcp-closed", WithBaseURL(srv.URL))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		req := mcpTestRequest(t, mcpTestToken)
		_ = req.ProviderTools[0].(MCPTool).Servers[0].Authorization.Close()
		_, unaryErr := chatOf(t, provider).Dispatch(context.Background(), req)
		_, streamErr := chatOf(t, provider).DispatchStream(context.Background(), req)
		for _, err := range []error{unaryErr, streamErr} {
			var pe *LlmProviderError
			if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
				t.Fatalf("%s: expected configuration error for a closed authorization, got %v", name, err)
			}
		}
		_ = provider.Close()
	}
	if n := hits.Load(); n != 0 {
		t.Fatalf("expected zero HTTP calls, got %d", n)
	}
}

func TestMCPURLCheck(t *testing.T) {
	for url, ok := range map[string]bool{
		"https://mcp.example.com/mcp":    true,
		"HTTPS://mcp.example.com":        true,
		"HtTpS://h?x":                    true,
		"http://mcp.example.com/mcp":     false,
		"https:///mcp":                   false,
		"https://?q":                     false,
		"https://#f":                     false,
		"https:/mcp.example.com":         false,
		"httpſ://mcp.example.com":        false, // only ASCII case folds
		"https://mcp.example.com/a b":    false,
		"https://mcp.example.com/\u0085": false,
		"https://mcp.example.com\x7f":    false,
		"":                               false,
	} {
		if got := isHTTPSURL(url); got != ok {
			t.Errorf("isHTTPSURL(%q) = %v, want %v", url, got, ok)
		}
	}
}

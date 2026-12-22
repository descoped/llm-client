package llmclient

import (
	"bufio"
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
)

// A plain http:// request (loopback only) goes direct, never through an environment proxy
// (spec §6.1). http.ProxyFromEnvironment reads the environment once per process, so the request
// is made by a child test process started with the proxy variables pointing at a recording
// listener here.
func TestLoopbackHTTPBypassesEnvironmentProxy(t *testing.T) {
	if os.Getenv("LLMC_LOOPBACK_PROXY_CHILD") == "1" {
		loopbackProxyChild(t)
		return
	}
	proxy, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer proxy.Close()
	var proxied atomic.Int32
	go func() {
		for {
			conn, err := proxy.Accept()
			if err != nil {
				return
			}
			proxied.Add(1)
			conn.Close()
		}
	}()
	proxyURL := "http://" + proxy.Addr().String()
	cmd := exec.Command(os.Args[0], "-test.run=^TestLoopbackHTTPBypassesEnvironmentProxy$", "-test.v")
	cmd.Env = append(os.Environ(),
		"LLMC_LOOPBACK_PROXY_CHILD=1",
		"HTTP_PROXY="+proxyURL, "http_proxy="+proxyURL,
		"ALL_PROXY="+proxyURL, "all_proxy="+proxyURL,
		"NO_PROXY=", "no_proxy=",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("child: %v\n%s", err, out)
	}
	if n := proxied.Load(); n != 0 {
		t.Fatalf("the loopback request reached the proxy (%d connections)\n%s", n, out)
	}
}

// loopbackProxyChild dispatches to http://LOCALHOST:<port>, a spelling the profile accepts as
// loopback, and requires that the loopback server got the request.
func loopbackProxyChild(t *testing.T) {
	var seen atomic.Value
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen.Store(r.Method + " " + r.URL.Path)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()
	baseURL := "http://LOCALHOST:" + server.URL[strings.LastIndex(server.URL, ":")+1:]
	prov, err := OpenAICompatible(baseURL, "sk-canary-proxy")
	if err != nil {
		t.Fatalf("OpenAICompatible: %v", err)
	}
	defer prov.Close()
	_, err = chatOf(t, prov).Dispatch(context.Background(), LlmRequest{
		Model:     "m",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 16,
	})
	if err == nil {
		t.Fatal("expected an error from the 500 answer")
	}
	if got, _ := seen.Load().(string); got != "POST /v1/chat/completions" {
		t.Fatalf("the loopback server got %q (dispatch error: %v)", got, err)
	}
}

// Without a base URL every provider kind calls its own vendor's host (spec §7). A loopback proxy records the host each
// call asks for and refuses the tunnel, so nothing leaves the machine. The calls are made by a child test process, as
// above.
func TestDefaultHosts(t *testing.T) {
	if os.Getenv("LLMC_DEFAULT_HOSTS_CHILD") == "1" {
		defaultHostsChild(t)
		return
	}
	proxy, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer proxy.Close()
	lines := make(chan string, 64)
	go func() {
		for {
			conn, err := proxy.Accept()
			if err != nil {
				close(lines)
				return
			}
			if r, err := http.ReadRequest(bufio.NewReader(conn)); err == nil {
				lines <- r.Method + " " + r.Host
			}
			_, _ = conn.Write([]byte("HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"))
			conn.Close()
		}
	}()
	proxyURL := "http://" + proxy.Addr().String()
	cmd := exec.Command(os.Args[0], "-test.run=^TestDefaultHosts$", "-test.v")
	cmd.Env = append(os.Environ(),
		"LLMC_DEFAULT_HOSTS_CHILD=1",
		"HTTPS_PROXY="+proxyURL, "https_proxy="+proxyURL,
		"NO_PROXY=", "no_proxy=",
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("child: %v\n%s", err, out)
	}
	proxy.Close()
	var got []string
	for line := range lines {
		got = append(got, line)
	}
	var want []string
	for _, host := range []string{
		"api.openai.com", "generativelanguage.googleapis.com", "api.anthropic.com", "openrouter.ai",
	} {
		want = append(want, "CONNECT "+host+":443", "CONNECT "+host+":443") // Dispatch, then ListModels.
	}
	want = append(want, "CONNECT api.typesafe.ai:443",
		"CONNECT europe-west4-aiplatform.googleapis.com:443", "CONNECT aiplatform.googleapis.com:443")
	if !slices.Equal(got, want) {
		t.Fatalf("hosts:\ngot:  %q\nwant: %q", got, want)
	}
	if OpenRouterDefaultBaseURL != "https://openrouter.ai/api/v1" {
		t.Fatalf("OpenRouterDefaultBaseURL = %q", OpenRouterDefaultBaseURL)
	}
}

// defaultHostsChild makes a chat call and a model listing with every provider kind that has them.
func defaultHostsChild(t *testing.T) {
	ctx := context.Background()
	for _, create := range []func() (Provider, error){
		func() (Provider, error) { return OpenAI("sk-canary") },
		func() (Provider, error) { return Gemini("canary") },
		func() (Provider, error) { return Anthropic("sk-ant-canary") },
		func() (Provider, error) { return OpenRouter("sk-or-canary") },
		func() (Provider, error) { return SystemOne("ts-canary") },
		func() (Provider, error) { return GeminiVertex("p", "europe-west4", "ya29.canary") },
		func() (Provider, error) { return GeminiVertex("p", "global", "ya29.canary") },
	} {
		prov, err := create()
		if err != nil {
			t.Fatal(err)
		}
		if chat, ok := prov.Chat(); ok {
			req := LlmRequest{Model: "m", Messages: []Message{UserMessage("hi")}, MaxTokens: 16}
			if _, err := chat.Dispatch(ctx, req); err == nil {
				t.Error("the refused tunnel gave no error")
			}
		}
		// On Vertex this is refused before the network.
		if _, err := prov.ListModels(ctx); err == nil {
			t.Error("the refused tunnel gave no error")
		}
		prov.Close()
	}
}

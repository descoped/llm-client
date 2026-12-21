package llmclient

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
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

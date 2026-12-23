package llmclient

import (
	"context"
	"crypto/tls"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// The calls a closed provider had sent share one HTTP/2 connection, which goes with the last of them: closing idle
// connections at the close alone would leave it to the idle timeout. The TCK does not see connections.
func TestAClosedProvidersConnectionGoesWithItsLastStream(t *testing.T) {
	closed := make(chan struct{})
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(openChunk))
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	server.EnableHTTP2 = true
	server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateClosed {
			close(closed) // a second connection would close it twice
		}
	}
	server.StartTLS()
	t.Cleanup(server.Close)

	provider := keyedLoopback(t, server.URL, DefaultClientOptions())
	transport := provider.(*OpenAIChatProvider).egress.client.Transport.(*http.Transport)
	trusted := server.Client().Transport.(*http.Transport).TLSClientConfig.RootCAs
	transport.TLSClientConfig = &tls.Config{RootCAs: trusted, MinVersion: tls.VersionTLS13}
	open := func() *ChunkStream {
		stream, err := chatOf(t, provider).DispatchStream(context.Background(), pingRequest())
		if err != nil {
			t.Fatal(err)
		}
		return stream
	}
	first, second := open(), open()
	_ = provider.Close()
	_ = first.Close()
	if _, more, err := second.Next(); err != nil || !more {
		t.Fatalf("the second stream ended with the first: %v", err)
	}
	select {
	case <-closed:
		t.Fatal("the connection closed under a stream")
	case <-time.After(50 * time.Millisecond):
	}
	_ = second.Close()
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("the connection outlived the last stream")
	}
}

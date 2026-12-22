package llmclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

type callEnds struct {
	mu   sync.Mutex
	ends []CallEndEvent
}

func (*callEnds) OnAttemptEnd(context.Context, AttemptEndEvent) {}

func (c *callEnds) OnCallEnd(_ context.Context, event CallEndEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ends = append(c.ends, event)
}

// A Next that waits when another goroutine closes the stream fails as cancelled: the answer was cut off, which is
// not its end. The call is reported as abandoned, and a Next after the close has nothing more to give.
func TestCloseEndsAWaitingNextAsCancelled(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n"))
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer server.Close()
	observer := &callEnds{}
	opts := DefaultClientOptions()
	opts.Observer = observer
	stream, err := chatOf(t, loopbackProvider(t, server.URL, opts)).DispatchStream(context.Background(), pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	ended := make(chan error, 1)
	go func() {
		for {
			if _, more, err := stream.Next(); err != nil || !more {
				ended <- err
				return
			}
		}
	}()
	time.Sleep(100 * time.Millisecond)
	_ = stream.Close()
	select {
	case err := <-ended:
		if err == nil || asProviderError(err).Kind != ErrKindCancelled {
			t.Fatalf("want cancelled, got %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Next still waits")
	}
	if _, more, err := stream.Next(); err != nil || more {
		t.Fatalf("want the end after a close, got more=%v err=%v", more, err)
	}
	observer.mu.Lock()
	defer observer.mu.Unlock()
	if len(observer.ends) != 1 || observer.ends[0].Outcome != CallOutcomeAbandoned {
		t.Fatalf("want one abandoned call, got %+v", observer.ends)
	}
}

// Chunks that arrived before a close are not handed over after it.
func TestNextAfterCloseGivesNoBufferedChunk(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n"))
	}))
	defer server.Close()
	stream, err := chatOf(t, loopbackProvider(t, server.URL, DefaultClientOptions())).DispatchStream(context.Background(), pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(100 * time.Millisecond) // the chunks arrive
	_ = stream.Close()
	if chunk, more, err := stream.Next(); err != nil || more {
		t.Fatalf("want the end, got %v more=%v err=%v", chunk, more, err)
	}
}

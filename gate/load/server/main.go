// The server of the load check: a Chat Completions endpoint on loopback that answers, breaks and counts.
//
// The path of a call is /<client>/<scenario>/... and GET /stats on the plain port gives the counts per client and
// scenario. A scenario named with a number on the command line holds its requests, all but the first, until that many are
// open at once. Two TLS ports serve the same: one offers HTTP/2 with a limit of streams per connection, one HTTP/1.1 only.
package main

import (
	"crypto/tls"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	chunk  = `data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}` + "\n\n"
	finish = `data: {"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
	answer = `{"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"a"},"finish_reason":"stop"}]}`

	// maxStreams is below the calls the check makes at once: a client has to open a second connection or wait.
	maxStreams = 100

	holdLimit = 15 * time.Second
)

// count is what the server saw of one scenario of one client.
type count struct {
	Requests int    `json:"requests"`
	Open     int    `json:"open"`
	Peak     int    `json:"peak"`
	Protocol string `json:"protocol"`

	first   bool
	reached bool
	full    chan struct{}
}

type server struct {
	mu     sync.Mutex
	counts map[string]*count
	atOnce map[string]int
}

func (s *server) begin(key, scenario, protocol string) *count {
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.counts[key]
	if c == nil {
		c = &count{first: true, full: make(chan struct{})}
		s.counts[key] = c
	} else {
		c.first = false
	}
	c.Requests++
	c.Open++
	c.Peak = max(c.Peak, c.Open)
	c.Protocol = protocol
	if n := s.atOnce[scenario]; n > 0 && c.Open == n && !c.reached {
		c.reached = true
		close(c.full)
	}
	return c
}

// hold waits until as many requests are open as the scenario asks for. The first request comes alone and never waits.
func (s *server) hold(c *count, scenario string) {
	s.mu.Lock()
	first := c.first
	s.mu.Unlock()
	if first || s.atOnce[scenario] == 0 {
		return
	}
	select {
	case <-c.full:
	case <-time.After(holdLimit):
	}
}

func (s *server) end(c *count) {
	s.mu.Lock()
	defer s.mu.Unlock()
	c.Open--
}

func (s *server) stats(w http.ResponseWriter, _ *http.Request) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = json.NewEncoder(w).Encode(s.counts)
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := strings.SplitN(strings.TrimPrefix(r.URL.Path, "/"), "/", 3)
	if len(path) < 3 {
		http.NotFound(w, r)
		return
	}
	_, _ = io.Copy(io.Discard, r.Body)
	scenario := path[1]
	c := s.begin(path[0]+"/"+scenario, scenario, r.Proto)
	defer s.end(c)

	switch scenario {
	case "unary":
		s.hold(c, scenario)
		w.Header().Set("content-type", "application/json")
		_, _ = io.WriteString(w, answer)
	case "sequential":
		w.Header().Set("content-type", "application/json")
		if r.ProtoMajor == 1 {
			w.Header().Set("connection", "close") // no connection can be used again
		}
		_, _ = io.WriteString(w, answer)
	case "refused":
		time.Sleep(20 * time.Millisecond)
		panic(http.ErrAbortHandler) // the connection drops before the head of the answer
	case "stream", "close", "cancel", "cut":
		s.stream(w, r, scenario, c)
	default:
		http.NotFound(w, r)
	}
}

func (s *server) stream(w http.ResponseWriter, r *http.Request, scenario string, c *count) {
	w.Header().Set("content-type", "text/event-stream")
	write := func(text string) {
		_, _ = io.WriteString(w, text)
		_ = http.NewResponseController(w).Flush()
	}
	write(chunk)
	switch scenario {
	case "cut":
		time.Sleep(20 * time.Millisecond)
		panic(http.ErrAbortHandler) // the connection drops inside the stream
	case "stream":
		s.hold(c, scenario)
		for range 20 {
			time.Sleep(20 * time.Millisecond)
			write(chunk)
		}
		write(finish)
	default:
		<-r.Context().Done() // the stream stays open until the client lets go of it
	}
}

func main() {
	if len(os.Args) < 2 {
		log.Fatal("usage: server <directory with server.pem and server.key> [scenario:requests at once ...]")
	}
	atOnce := map[string]int{}
	for _, item := range os.Args[2:] {
		scenario, number, _ := strings.Cut(item, ":")
		n, err := strconv.Atoi(number)
		if err != nil {
			log.Fatal(err)
		}
		atOnce[scenario] = n
	}
	pair, err := tls.LoadX509KeyPair(filepath.Join(os.Args[1], "server.pem"), filepath.Join(os.Args[1], "server.key"))
	if err != nil {
		log.Fatal(err)
	}
	s := &server{counts: map[string]*count{}, atOnce: atOnce}
	quiet := log.New(io.Discard, "", 0) // dropped connections are the point here
	http2, http1 := &http.Protocols{}, &http.Protocols{}
	http2.SetHTTP1(true)
	http2.SetHTTP2(true)
	http1.SetHTTP1(true)
	ports := map[string]int{}
	for name, protocols := range map[string]*http.Protocols{"http2": http2, "http1": http1} {
		srv := &http.Server{
			Handler:   s,
			ErrorLog:  quiet,
			Protocols: protocols,
			HTTP2:     &http.HTTP2Config{MaxConcurrentStreams: maxStreams},
			TLSConfig: &tls.Config{Certificates: []tls.Certificate{pair}},
		}
		l := listen(ports, name)
		go func() { log.Fatal(srv.ServeTLS(l, "", "")) }()
	}
	control := listen(ports, "stats")
	_ = json.NewEncoder(os.Stdout).Encode(ports)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /stats", s.stats)
	log.Fatal(http.Serve(control, mux))
}

func listen(ports map[string]int, name string) net.Listener {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		log.Fatal(err)
	}
	ports[name] = l.Addr().(*net.TCPAddr).Port
	return l
}

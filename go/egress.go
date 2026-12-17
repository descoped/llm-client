package llmclient

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// MaxErrorBodyBytes caps error response body reads (1 MiB) so oversized error bodies never exhaust memory.
const MaxErrorBodyBytes = 1_048_576

// MaxResponseBodyBytes caps a unary response body (32 MiB, spec §6.1); a larger one fails closed as parse.
const MaxResponseBodyBytes = 33_554_432

// ExponentialBackoff computes deterministic min(base * 2^attempt, ceiling) (spec §6.2).
func ExponentialBackoff(attempt int, base, ceiling time.Duration) time.Duration {
	if attempt < 0 {
		attempt = 0
	}
	if base <= 0 || ceiling <= 0 {
		return 0
	}
	if attempt > 62 {
		return ceiling
	}
	factor := uint64(1) << uint(attempt)
	baseNs := uint64(base)
	ceilNs := uint64(ceiling)
	if baseNs > ceilNs/factor {
		return ceiling
	}
	scaled := baseNs * factor
	if scaled > ceilNs {
		return ceiling
	}
	if scaled > uint64(math.MaxInt64) {
		return ceiling
	}
	return time.Duration(scaled)
}

// ParseRetryAfter parses Retry-After as trimmed unsigned integer delta-seconds or RFC 9110 HTTP-date,
// capping at maxRetryAfter. Past HTTP-dates yield (0, true). Invalid values yield (0, false).
func ParseRetryAfter(headerValue string, now time.Time, maxRetryAfter time.Duration) (time.Duration, bool) {
	// Only ASCII space and tab are trimmed (RFC 9110 OWS), never Unicode whitespace.
	trimmed := strings.Trim(headerValue, " \t")
	if trimmed == "" {
		return 0, false
	}
	allDigits := true
	for i := 0; i < len(trimmed); i++ {
		if trimmed[i] < '0' || trimmed[i] > '9' {
			allDigits = false
			break
		}
	}
	if allDigits {
		secs, err := strconv.ParseUint(trimmed, 10, 64)
		if err != nil {
			// Overflow on a huge digit string -> cap at maxRetryAfter.
			if errors.Is(err, strconv.ErrRange) {
				if maxRetryAfter <= 0 {
					return 0, true
				}
				return maxRetryAfter, true
			}
			return 0, false
		}
		if maxRetryAfter <= 0 {
			return 0, true
		}
		maxSecs := uint64(maxRetryAfter / time.Second)
		if secs > maxSecs {
			return maxRetryAfter, true
		}
		d := time.Duration(secs) * time.Second
		if d > maxRetryAfter {
			d = maxRetryAfter
		}
		return d, true
	}

	target, err := http.ParseTime(trimmed)
	if err == nil {
		if maxRetryAfter <= 0 {
			return 0, true
		}
		delta := target.Sub(now)
		if delta < 0 {
			delta = 0
		}
		if delta > maxRetryAfter {
			delta = maxRetryAfter
		}
		return delta, true
	}
	return 0, false
}

// transportErrorText is the text of a transport failure without the request URL that net/http wraps
// around it: the URL holds the caller's base_url path and, on list_models, a page token.
func transportErrorText(err error) string {
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		return urlErr.Err.Error()
	}
	return err.Error()
}

// CaptureSafeHeaders extracts only the 6-item safe diagnostic header allowlist (spec §6.3).
// A header sent more than once is reported once, its values joined with ", " in the order
// received. A value with any character outside 0x20..0x7E and HTAB renders as "<non-ascii>".
// All secret headers are omitted completely.
func CaptureSafeHeaders(headers http.Header) map[string]string {
	grouped := make(map[string][]string)
	for _, name := range slices.Sorted(maps.Keys(headers)) {
		lower := strings.ToLower(name)
		allowed := lower == "retry-after" ||
			lower == "request-id" ||
			lower == "anthropic-request-id" ||
			lower == "x-request-id" ||
			strings.HasPrefix(lower, "x-ratelimit") ||
			strings.HasPrefix(lower, "anthropic-ratelimit")
		if allowed && len(headers[name]) > 0 {
			grouped[lower] = append(grouped[lower], headers[name]...)
		}
	}
	safe := make(map[string]string, len(grouped))
	for lower, values := range grouped {
		joined := strings.Join(values, ", ")
		if !isSafeASCIIHeaderValue(joined) {
			joined = "<non-ascii>"
		}
		safe[lower] = joined
	}
	return safe
}

func isSafeASCIIHeaderValue(s string) bool {
	for i := 0; i < len(s); i++ {
		b := s[i]
		if (b < 0x20 && b != '\t') || b >= 0x7f {
			return false
		}
	}
	return true
}

type httpEgress struct {
	client  *http.Client
	options ClientOptions
}

// proxyUnlessPlainHTTP sends a plain http:// request, which can only reach a loopback host
// (spec §2.3), direct; it never goes through a proxy, whatever HTTP_PROXY, ALL_PROXY or NO_PROXY
// say (spec §6.1). https:// requests keep http.ProxyFromEnvironment.
func proxyUnlessPlainHTTP(r *http.Request) (*url.URL, error) {
	if r.URL.Scheme == "http" {
		return nil, nil
	}
	return http.ProxyFromEnvironment(r)
}

func newHTTPEgress(options ClientOptions) *httpEgress {
	opts := options.withDefaults()
	dialer := &net.Dialer{
		Timeout:   opts.ConnectTimeout,
		KeepAlive: 30 * time.Second,
	}
	transport := &http.Transport{
		Proxy:                 proxyUnlessPlainHTTP,
		DialContext:           dialer.DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   opts.ConnectTimeout,
		ExpectContinueTimeout: 1 * time.Second,
	}
	return &httpEgress{
		client: &http.Client{
			Transport: transport,
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
		options: opts,
	}
}

func (e *httpEgress) Options() ClientOptions {
	return e.options
}

func (e *httpEgress) Close() {
	if e != nil && e.client != nil {
		e.client.CloseIdleConnections()
	}
}

type reqBuilder func(ctx context.Context) (*http.Request, error)

// sendUnaryWithRetry executes a unary request with 429-only RateLimitRetry,
// total unary_deadline covering retries + body read, and biased cancellation.
func (e *httpEgress) sendUnaryWithRetry(
	ctx context.Context,
	build reqBuilder,
) (int, http.Header, []byte, error) {
	if ctx.Err() != nil {
		return 0, nil, nil, NewCancelledError()
	}
	deadline := time.Now().Add(e.options.UnaryDeadline)
	resp, cancelReq, err := e.retry429(ctx, &deadline, TimeoutPhaseRequestDeadline, build)
	if err != nil {
		return 0, nil, nil, err
	}
	defer func() {
		_ = resp.Body.Close()
		cancelReq()
	}()

	if ctx.Err() != nil {
		return 0, nil, nil, NewCancelledError()
	}
	rem := time.Until(deadline)
	if rem <= 0 {
		return 0, nil, nil, NewUpstreamTimeoutError(TimeoutPhaseRequestDeadline)
	}

	var timedOut atomic.Bool
	timer := time.AfterFunc(rem, func() {
		timedOut.Store(true)
		cancelReq()
	})
	defer timer.Stop()

	reader := io.LimitReader(resp.Body, MaxResponseBodyBytes+1)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		reader = io.LimitReader(resp.Body, MaxErrorBodyBytes)
	}
	body, readErr := io.ReadAll(reader)
	stoppedBeforeFire := timer.Stop()
	if ctx.Err() != nil {
		return 0, nil, nil, NewCancelledError()
	}
	if readErr != nil {
		if !stoppedBeforeFire || timedOut.Load() || isTimeoutError(readErr) {
			return 0, nil, nil, NewUpstreamTimeoutError(TimeoutPhaseRequestDeadline)
		}
		return 0, nil, nil, NewHTTPError(transportErrorText(readErr))
	}
	if len(body) > MaxResponseBodyBytes {
		return 0, nil, nil, NewParseError(fmt.Sprintf("response body exceeds %d bytes", MaxResponseBodyBytes))
	}
	return resp.StatusCode, resp.Header.Clone(), body, nil
}

// sendStreamWithRetry executes a streaming request with 429-only RateLimitRetry,
// per-attempt awaiting_response header timeout, and biased cancellation.
// Caller owns closing resp.Body and calling the returned cancelReq.
func (e *httpEgress) sendStreamWithRetry(
	ctx context.Context,
	build reqBuilder,
) (*http.Response, context.CancelFunc, error) {
	// Stream idle is measured on raw wire bytes, so the body must not be content-encoded: an explicit
	// Accept-Encoding also stops net/http from transparently decompressing.
	resp, cancelReq, err := e.retry429(ctx, nil, TimeoutPhaseAwaitingResponse, func(ctx context.Context) (*http.Request, error) {
		req, err := build(ctx)
		if err == nil && req.Header.Get("Accept-Encoding") == "" {
			req.Header.Set("Accept-Encoding", "identity")
		}
		return req, err
	})
	if err != nil {
		return resp, cancelReq, err
	}
	// A server that ignores identity would feed compressed bytes to the SSE parser: refuse.
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		for _, value := range resp.Header.Values("Content-Encoding") {
			for _, token := range strings.Split(value, ",") {
				if token = strings.TrimSpace(token); token != "" && !strings.EqualFold(token, "identity") {
					_ = resp.Body.Close()
					cancelReq()
					return nil, nil, NewParseError("streaming response is content-encoded although identity was requested")
				}
			}
		}
	}
	return resp, cancelReq, nil
}

func (e *httpEgress) retry429(
	ctx context.Context,
	overallDeadline *time.Time,
	timeoutPhase UpstreamTimeoutPhase,
	build reqBuilder,
) (*http.Response, context.CancelFunc, error) {
	attempt := 0
	for {
		if ctx.Err() != nil {
			return nil, nil, NewCancelledError()
		}

		var stepTimeout time.Duration
		if overallDeadline != nil {
			rem := time.Until(*overallDeadline)
			if rem <= 0 {
				return nil, nil, NewUpstreamTimeoutError(timeoutPhase)
			}
			stepTimeout = rem
		} else {
			stepTimeout = e.options.AwaitingResponse
		}

		reqCtx, cancelReq := context.WithCancel(ctx)
		req, err := build(reqCtx)
		if err != nil {
			cancelReq()
			return nil, nil, err
		}

		var timedOut atomic.Bool
		timer := time.AfterFunc(stepTimeout, func() {
			timedOut.Store(true)
			cancelReq()
		})

		sentAt := time.Now()
		resp, doErr := e.client.Do(req)
		stoppedBeforeFire := timer.Stop()

		if ctx.Err() != nil {
			if resp != nil {
				_ = resp.Body.Close()
			}
			cancelReq()
			reportAttempt(ctx, 0, nil, sentAt, nil)
			return nil, nil, NewCancelledError()
		}
		if doErr != nil {
			cancelReq()
			reportAttempt(ctx, 0, nil, sentAt, nil)
			if !stoppedBeforeFire || timedOut.Load() || isTimeoutError(doErr) {
				return nil, nil, NewUpstreamTimeoutError(timeoutPhase)
			}
			return nil, nil, NewHTTPError(transportErrorText(doErr))
		}
		if !stoppedBeforeFire {
			_ = resp.Body.Close()
			cancelReq()
			reportAttempt(ctx, 0, nil, sentAt, nil)
			return nil, nil, NewUpstreamTimeoutError(timeoutPhase)
		}

		if resp.StatusCode != http.StatusTooManyRequests || attempt >= e.options.MaxRateLimitRetries {
			reportAttempt(ctx, resp.StatusCode, resp.Header, sentAt, nil)
			return resp, cancelReq, nil
		}

		// Compute retry delay before closing this 429 response.
		delay := ExponentialBackoff(attempt, e.options.RetryBackoffBase, e.options.RetryBackoffCeiling)
		source := RetrySourceBackoff
		if ra := resp.Header.Get("Retry-After"); ra != "" {
			if parsed, ok := ParseRetryAfter(ra, time.Now(), e.options.MaxRetryAfter); ok {
				delay = parsed
				source = RetrySourceRetryAfter
			}
		}
		reportAttempt(ctx, resp.StatusCode, resp.Header, sentAt, &RetryWait{DelayMs: millis(delay), Source: source})
		_ = resp.Body.Close()
		cancelReq()
		attempt++

		if delay > 0 {
			if overallDeadline != nil {
				rem := time.Until(*overallDeadline)
				if rem <= 0 {
					return nil, nil, NewUpstreamTimeoutError(timeoutPhase)
				}
				if delay >= rem {
					t := time.NewTimer(rem)
					select {
					case <-ctx.Done():
						t.Stop()
						return nil, nil, NewCancelledError()
					case <-t.C:
						if ctx.Err() != nil {
							return nil, nil, NewCancelledError()
						}
						return nil, nil, NewUpstreamTimeoutError(timeoutPhase)
					}
				}
			}
			t := time.NewTimer(delay)
			select {
			case <-ctx.Done():
				t.Stop()
				return nil, nil, NewCancelledError()
			case <-t.C:
				if ctx.Err() != nil {
					return nil, nil, NewCancelledError()
				}
			}
		}
	}
}

// readErrorBody reads a non-2xx streaming error body bounded by ctx cancellation,
// awaiting_response timeout, and MaxErrorBodyBytes (1 MiB).
func (e *httpEgress) readErrorBody(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
) ([]byte, error) {
	defer func() {
		_ = resp.Body.Close()
		cancelReq()
	}()
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	var timedOut atomic.Bool
	timer := time.AfterFunc(e.options.AwaitingResponse, func() {
		timedOut.Store(true)
		cancelReq()
	})
	defer timer.Stop()

	body, err := io.ReadAll(io.LimitReader(resp.Body, MaxErrorBodyBytes))
	stoppedBeforeFire := timer.Stop()
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	if err != nil {
		if !stoppedBeforeFire || timedOut.Load() || isTimeoutError(err) {
			return nil, NewUpstreamTimeoutError(TimeoutPhaseAwaitingResponse)
		}
		return nil, NewHTTPError(transportErrorText(err))
	}
	return body, nil
}

type rawReadResult struct {
	data []byte
	err  error
}

// spawnSSEStream drives an HTTP SSE response stream with raw-byte stream_idle liveness,
// biased cancellation, and prompt teardown when the consumer calls Close().
func (e *httpEgress) spawnSSEStream(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
	initialChunks []StreamingChunk,
	translate func(SSEEvent) ([]StreamingChunk, error),
) *ChunkStream {
	idle := e.options.StreamIdle
	outCh := make(chan streamItem, 32)
	consumerDone := make(chan struct{})

	closeFn := func() {
		close(consumerDone)
		cancelReq()
	}

	go func() {
		defer func() {
			cancelReq()
			_ = resp.Body.Close()
			close(outCh)
		}()

		sendItem := func(item streamItem) bool {
			// Biased check for consumer close or caller cancellation.
			select {
			case <-consumerDone:
				return false
			default:
			}
			if item.err == nil && ctx.Err() != nil {
				select {
				case outCh <- streamItem{err: NewCancelledError()}:
				case <-consumerDone:
				}
				return false
			}
			select {
			case <-consumerDone:
				return false
			case <-ctx.Done():
				if item.err != nil {
					if pe, ok := item.err.(*LlmProviderError); ok && pe.Kind == ErrKindCancelled {
						select {
						case outCh <- item:
						case <-consumerDone:
						}
						return false
					}
				}
				select {
				case outCh <- streamItem{err: NewCancelledError()}:
				case <-consumerDone:
				}
				return false
			case outCh <- item:
				return true
			}
		}

		for _, chunk := range initialChunks {
			if !sendItem(streamItem{chunk: chunk}) {
				return
			}
		}

		rawCh := make(chan rawReadResult, 1)
		readerDone := make(chan struct{})
		stopReader := make(chan struct{})
		go func() {
			defer close(readerDone)
			for {
				buf := make([]byte, 8192)
				n, err := resp.Body.Read(buf)
				var data []byte
				if n > 0 {
					data = buf[:n]
				}
				select {
				case rawCh <- rawReadResult{data: data, err: err}:
				case <-stopReader:
					return
				case <-consumerDone:
					return
				case <-ctx.Done():
					return
				}
				if err != nil {
					return
				}
			}
		}()

		defer func() {
			close(stopReader)
			cancelReq()
			_ = resp.Body.Close()
			<-readerDone
		}()

		parser := NewSSEParser()
		idleTimer := time.NewTimer(idle)
		defer idleTimer.Stop()

		for {
			if ctx.Err() != nil {
				select {
				case outCh <- streamItem{err: NewCancelledError()}:
				case <-consumerDone:
				}
				return
			}
			select {
			case <-consumerDone:
				return
			default:
			}

			select {
			case <-ctx.Done():
				select {
				case outCh <- streamItem{err: NewCancelledError()}:
				case <-consumerDone:
				}
				return
			case <-consumerDone:
				return
			case <-idleTimer.C:
				if ctx.Err() != nil {
					select {
					case outCh <- streamItem{err: NewCancelledError()}:
					case <-consumerDone:
					}
					return
				}
				select {
				case outCh <- streamItem{err: NewUpstreamTimeoutError(TimeoutPhaseStreamIdle)}:
				case <-consumerDone:
				}
				return
			case res := <-rawCh:
				if ctx.Err() != nil {
					select {
					case outCh <- streamItem{err: NewCancelledError()}:
					case <-consumerDone:
					}
					return
				}
				if len(res.data) > 0 {
					events, parseErr := parser.PushBytes(res.data)
					if parseErr != nil {
						_ = sendItem(streamItem{err: sseErrorToProviderError(parseErr)})
						return
					}
					for _, ev := range events {
						chunks, trErr := translate(ev)
						if trErr != nil {
							_ = sendItem(streamItem{err: trErr})
							return
						}
						for _, c := range chunks {
							if !sendItem(streamItem{chunk: c}) {
								return
							}
						}
					}
					// Reset the raw-byte idle timer on any bytes read (including : keepalive comments), after
					// their chunks were handed over: time the consumer takes is not silence on the wire (§6.1).
					if !idleTimer.Stop() {
						select {
						case <-idleTimer.C:
						default:
						}
					}
					idleTimer.Reset(idle)
				}

				if res.err != nil {
					if errors.Is(res.err, io.EOF) {
						events, parseErr := parser.Finish()
						if parseErr != nil {
							_ = sendItem(streamItem{err: sseErrorToProviderError(parseErr)})
							return
						}
						for _, ev := range events {
							chunks, trErr := translate(ev)
							if trErr != nil {
								_ = sendItem(streamItem{err: trErr})
								return
							}
							for _, c := range chunks {
								if !sendItem(streamItem{chunk: c}) {
									return
								}
							}
						}
						return
					}
					if ctx.Err() != nil {
						select {
						case outCh <- streamItem{err: NewCancelledError()}:
						case <-consumerDone:
						}
						return
					}
					var errOut error
					if isTimeoutError(res.err) {
						errOut = NewUpstreamTimeoutError(TimeoutPhaseStreamIdle)
					} else {
						errOut = NewHTTPError(transportErrorText(res.err))
					}
					select {
					case outCh <- streamItem{err: errOut}:
					case <-consumerDone:
					}
					return
				}
			}
		}
	}()

	return newChunkStream(ctx, outCh, closeFn)
}

func isTimeoutError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	return false
}

// classifyGenericStatus classifies non-2xx HTTP status codes after provider-specific checks.
func classifyGenericStatus(
	status int,
	headers http.Header,
	message string,
	maxRetryAfter time.Duration,
) *LlmProviderError {
	if status == http.StatusTooManyRequests {
		var retryAfterSecs *uint64
		if ra := headers.Get("Retry-After"); ra != "" {
			if d, ok := ParseRetryAfter(ra, time.Now(), maxRetryAfter); ok {
				s := uint64(d / time.Second)
				retryAfterSecs = &s
			}
		}
		return NewRateLimitedError(retryAfterSecs)
	}
	if status >= 500 && status <= 599 {
		return NewTransientError(uint16(status), fmt.Sprintf("%d: %s", status, message))
	}
	return NewStatusError(uint16(status), message)
}

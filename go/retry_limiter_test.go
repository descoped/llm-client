package llmclient

import (
	"context"
	"errors"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
	"time"
)

// The retry policy and limiter paths the TCK does not reach (spec §6.2): containment of a panicking
// policy or limiter, an invalid delay, transport-error retries, deadlines, a stream's permit, and
// AimdLimiter's queue under the runtime's timers.

// unreachableProvider fails every attempt as a transport error: nothing listens on port 1.
func unreachableProvider(t *testing.T, opts ClientOptions) Provider {
	t.Helper()
	return loopbackProvider(t, "http://127.0.0.1:1", opts)
}

func loopbackProvider(t *testing.T, baseURL string, opts ClientOptions) Provider {
	t.Helper()
	profile, err := NewProviderProfile(ProviderProfileParams{ID: "loopback", Kind: ProviderKindOpenAICompatible, BaseURL: &baseURL})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	provider, err := CreateProvider(profile, nil, opts)
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	t.Cleanup(func() { _ = provider.Close() })
	return provider
}

func pingRequest() LlmRequest {
	return LlmRequest{Model: "m", Messages: []Message{UserMessage("ping")}, MaxTokens: 16}
}

func dispatchObserved(t *testing.T, opts ClientOptions) (*LlmProviderError, []AttemptEndEvent) {
	t.Helper()
	observer := &recordingObserver{}
	opts.Observer = observer
	_, err := chatOf(t, unreachableProvider(t, opts)).Dispatch(context.Background(), pingRequest())
	var pe *LlmProviderError
	if err != nil && !errors.As(err, &pe) {
		t.Fatalf("not an LlmProviderError: %v", err)
	}
	observer.mu.Lock()
	defer observer.mu.Unlock()
	return pe, append([]AttemptEndEvent(nil), observer.attempts...)
}

type panickingPolicy struct{}

func (panickingPolicy) Decide(RetryContext) RetryDecision { panic("policy panics") }

func TestPanickingPolicyStopsWithTheAttemptsError(t *testing.T) {
	opts := DefaultClientOptions()
	opts.RetryPolicy = panickingPolicy{}
	err, attempts := dispatchObserved(t, opts)
	if err == nil || err.Kind != ErrKindHTTP {
		t.Fatalf("want http, got %v", err)
	}
	if len(attempts) != 1 || attempts[0].Retry != nil {
		t.Fatalf("want one attempt without a retry, got %+v", attempts)
	}
}

// panickingRecorder retries nothing and panics on every success.
type panickingRecorder struct{ NoRetry }

func (panickingRecorder) OnSuccess(CallInfo) { panic("on_success panics") }

// A panic inside OnSuccess is recovered and ignored: the call succeeds (spec §6.2.2).
func TestPanickingOnSuccessIsIgnored(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`))
	}))
	defer server.Close()
	opts := DefaultClientOptions()
	opts.RetryPolicy = panickingRecorder{}
	resp, err := chatOf(t, loopbackProvider(t, server.URL, opts)).Dispatch(context.Background(), pingRequest())
	if err != nil {
		t.Fatalf("want the call to succeed, got %v", err)
	}
	if resp.Text() != "pong" {
		t.Fatalf("want pong, got %q", resp.Text())
	}
}

// Refilling a budget near the largest int neither wraps nor exceeds Capacity (spec §6.2.3).
func TestResilientRetryBudgetRefillDoesNotOverflow(t *testing.T) {
	params := DefaultRetryParams()
	budget := RetryBudgetParams{Capacity: math.MaxInt, RetryCost: 5, SuccessCredit: math.MaxInt}
	policy, err := NewResilientRetry(params, DefaultMaxElapsed, budget)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := policy.Decide(RetryContext{Attempt: 1, Error: NewTransientError(503, "")}).(RetryDecisionRetry); !ok {
		t.Fatal("want a retry")
	}
	policy.OnSuccess(CallInfo{})
	if policy.BudgetTokens() != math.MaxInt {
		t.Fatalf("want a full budget, got %d", policy.BudgetTokens())
	}
}

// The zero value never retries and has an empty budget; none of its methods panics.
func TestZeroResilientRetryStops(t *testing.T) {
	policy := &ResilientRetry{}
	if _, ok := policy.Decide(RetryContext{Attempt: 1, Error: NewTransientError(503, "")}).(RetryDecisionStop); !ok {
		t.Fatal("want a stop")
	}
	policy.OnSuccess(CallInfo{})
	if policy.BudgetTokens() != 0 || policy.BudgetParams() != (RetryBudgetParams{}) {
		t.Fatalf("want an empty budget, got %d of %+v", policy.BudgetTokens(), policy.BudgetParams())
	}
}

// Concurrent decisions never take more than the budget holds, and a copy of the policy value shares the
// budget rather than splitting it (spec §6.2.3).
func TestResilientRetryBudgetIsSharedAndAtomic(t *testing.T) {
	params := DefaultRetryParams()
	params.Random = func() float64 { return 0 }
	budget := RetryBudgetParams{Capacity: 50, RetryCost: 5, SuccessCredit: 1}
	policy, err := NewResilientRetry(params, DefaultMaxElapsed, budget)
	if err != nil {
		t.Fatal(err)
	}
	transient := RetryContext{Attempt: 1, Error: NewTransientError(503, "")}
	var retries sync.WaitGroup
	var mu sync.Mutex
	granted := 0
	for range 64 {
		retries.Add(1)
		go func() {
			defer retries.Done()
			if _, ok := policy.Decide(transient).(RetryDecisionRetry); ok {
				mu.Lock()
				granted++
				mu.Unlock()
			}
		}()
	}
	retries.Wait()
	if granted != 10 || policy.BudgetTokens() != 0 {
		t.Fatalf("want 10 retries and an empty budget, got %d retries and %d tokens", granted, policy.BudgetTokens())
	}
	copied := *policy
	for range 5 {
		copied.OnSuccess(CallInfo{})
	}
	if policy.BudgetTokens() != 5 {
		t.Fatalf("a copy must share the budget: want 5 tokens, got %d", policy.BudgetTokens())
	}
}

type fixedPolicy struct{ decision RetryDecision }

func (p fixedPolicy) Decide(RetryContext) RetryDecision { return p.decision }

// A caller type that embeds a shipped decision satisfies RetryDecision but is neither of its variants.
type embeddedStop struct{ RetryDecisionStop }
type embeddedRetry struct{ RetryDecisionRetry }

// A decision that is neither stop nor a valid retry ends the call as internal after one attempt: never
// read as stop, never as a retry without a wait (spec §6.2.2).
func TestInvalidDecisionEndsAsInternal(t *testing.T) {
	for name, decision := range map[string]RetryDecision{
		"fractional delay": RetryDecisionRetry{Delay: 1500 * time.Microsecond, Source: RetrySourceBackoff},
		"negative delay":   RetryDecisionRetry{Delay: -time.Millisecond, Source: RetrySourceBackoff},
		"nil decision":     nil,
		"embedded stop":    embeddedStop{},
		"embedded retry":   embeddedRetry{RetryDecisionRetry{Source: RetrySourceBackoff}},
		"invalid source":   RetryDecisionRetry{Source: "later"},
		"empty source":     RetryDecisionRetry{},
	} {
		opts := DefaultClientOptions()
		opts.RetryPolicy = fixedPolicy{decision: decision}
		err, attempts := dispatchObserved(t, opts)
		if err == nil || err.Kind != ErrKindInternal {
			t.Fatalf("%s: want internal, got %v", name, err)
		}
		if len(attempts) != 1 {
			t.Fatalf("%s: want one attempt, got %d", name, len(attempts))
		}
	}
}

func TestResilientRetryRetriesATransportErrorBeforeAnyHead(t *testing.T) {
	params := DefaultRetryParams()
	params.MaxRetries = 2
	params.BackoffBase = 0
	params.BackoffCeiling = 0
	policy, err := NewResilientRetry(params, DefaultMaxElapsed, DefaultRetryBudgetParams())
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultClientOptions()
	opts.RetryPolicy = policy
	callErr, attempts := dispatchObserved(t, opts)
	if callErr == nil || callErr.Kind != ErrKindHTTP {
		t.Fatalf("want http, got %v", callErr)
	}
	if len(attempts) != 3 || attempts[0].Retry == nil || attempts[1].Retry == nil || attempts[2].Retry != nil {
		t.Fatalf("want two retried attempts and a last one, got %+v", attempts)
	}
}

func TestNilRetryPolicySelectsRateLimitRetryDefaults(t *testing.T) {
	opts := ClientOptions{}.withDefaults()
	policy, ok := opts.RetryPolicy.(*RateLimitRetry)
	if !ok {
		t.Fatalf("want *RateLimitRetry, got %T", opts.RetryPolicy)
	}
	p := policy.Params()
	if p.MaxRetries != DefaultMaxRetries || p.BackoffBase != DefaultBackoffBase ||
		p.BackoffCeiling != DefaultBackoffCeiling || p.MaxRetryAfter != DefaultMaxRetryAfter || p.Random == nil {
		t.Fatalf("want the defaults, got %+v", p)
	}
	if opts.Limiter != nil {
		t.Fatalf("a nil Limiter must stay unset")
	}
	if _, ok := DefaultClientOptions().RetryPolicy.(*RateLimitRetry); !ok {
		t.Fatalf("DefaultClientOptions must carry RateLimitRetry")
	}
}

func TestShippedPoliciesRefuseNegativeParameters(t *testing.T) {
	for name, mutate := range map[string]func(*RetryParams){
		"negative retries": func(p *RetryParams) { p.MaxRetries = -1 },
		"negative base":    func(p *RetryParams) { p.BackoffBase = -time.Millisecond },
		"negative max":     func(p *RetryParams) { p.MaxRetryAfter = -time.Millisecond },
	} {
		params := DefaultRetryParams()
		mutate(&params)
		if _, err := NewRateLimitRetry(params); constructionOutcome(err) != "configuration" {
			t.Errorf("%s: want configuration, got %v", name, err)
		}
	}
	if _, err := NewResilientRetry(DefaultRetryParams(), -time.Second, DefaultRetryBudgetParams()); constructionOutcome(err) != "configuration" {
		t.Errorf("negative max elapsed: want configuration, got %v", err)
	}
	for name, mutate := range map[string]func(*RetryBudgetParams){
		"negative capacity":       func(b *RetryBudgetParams) { b.Capacity = -1 },
		"negative retry cost":     func(b *RetryBudgetParams) { b.RetryCost = -1 },
		"negative success credit": func(b *RetryBudgetParams) { b.SuccessCredit = -1 },
	} {
		budget := DefaultRetryBudgetParams()
		mutate(&budget)
		if _, err := NewResilientRetry(DefaultRetryParams(), DefaultMaxElapsed, budget); constructionOutcome(err) != "configuration" {
			t.Errorf("%s: want configuration, got %v", name, err)
		}
	}
	params := DefaultAimdParams()
	params.MaxQueueWait = -time.Second
	if _, err := NewAimdLimiter(params); constructionOutcome(err) != "configuration" {
		t.Errorf("negative max queue wait: want configuration, got %v", err)
	}
	params = DefaultAimdParams()
	params.Key = ""
	if _, err := NewAimdCore(params); constructionOutcome(err) != "configuration" {
		t.Errorf("empty key: want configuration, got %v", err)
	}
}

type refusingLimiter struct{}

func (refusingLimiter) Acquire(context.Context, CallInfo) (Permit, error) {
	secs := uint64(2)
	return nil, NewRateLimitedErrorWithReason(RateLimitReasonLimiter, &secs)
}

type panickingLimiter struct{}

func (panickingLimiter) Acquire(context.Context, CallInfo) (Permit, error) { panic("limiter panics") }

func TestLimiterRefusalEndsTheCallWithoutAnAttempt(t *testing.T) {
	opts := DefaultClientOptions()
	opts.Limiter = refusingLimiter{}
	err, attempts := dispatchObserved(t, opts)
	if err == nil || err.Kind != ErrKindRateLimited || err.RateLimitReason != RateLimitReasonLimiter ||
		err.RetryAfterSeconds == nil || *err.RetryAfterSeconds != 2 {
		t.Fatalf("want the limiter's refusal, got %v", err)
	}
	if len(attempts) != 0 {
		t.Fatalf("want no attempt, got %d", len(attempts))
	}
}

func TestPanickingLimiterEndsTheCallAsInternal(t *testing.T) {
	opts := DefaultClientOptions()
	opts.Limiter = panickingLimiter{}
	err, attempts := dispatchObserved(t, opts)
	if err == nil || err.Kind != ErrKindInternal {
		t.Fatalf("want internal, got %v", err)
	}
	if len(attempts) != 0 {
		t.Fatalf("want no attempt, got %d", len(attempts))
	}
}

func dispatchCallInfo(model string) CallInfo {
	return CallInfo{Operation: OperationDispatch, Provider: "loopback", ProviderKind: ProviderKindOpenAICompatible, Model: model}
}

func TestAdmittedAttemptReportsItsQueueTimeAndReleasesItsPlace(t *testing.T) {
	limiter, err := NewAimdLimiter(DefaultAimdParams())
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	callErr, attempts := dispatchObserved(t, opts)
	if callErr == nil || callErr.Kind != ErrKindHTTP {
		t.Fatalf("want http, got %v", callErr)
	}
	if len(attempts) != 1 || attempts[0].QueuedMs == nil {
		t.Fatalf("want one attempt with queued_ms, got %+v", attempts)
	}
	if snap := limiter.Snapshot(dispatchCallInfo("m")); snap.InFlight != 0 {
		t.Fatalf("want the place given back, got %+v", snap)
	}
}

// A limiter whose admission outlasts the unary deadline ends the call as upstream_timeout.
func TestLimiterWaitIsBoundedByTheUnaryDeadline(t *testing.T) {
	params := DefaultAimdParams()
	params.InitialLimit, params.MinLimit = 1, 1
	limiter, err := NewAimdLimiter(params)
	if err != nil {
		t.Fatal(err)
	}
	held, err := limiter.Acquire(context.Background(), dispatchCallInfo("m"))
	if err != nil {
		t.Fatal(err)
	}
	defer held.Release(AttemptOutcome{})
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	opts.UnaryDeadline = 50 * time.Millisecond
	callErr, attempts := dispatchObserved(t, opts)
	if callErr == nil || callErr.Kind != ErrKindUpstreamTimeout || callErr.Phase != TimeoutPhaseRequestDeadline {
		t.Fatalf("want upstream_timeout request_deadline, got %v", callErr)
	}
	if len(attempts) != 0 {
		t.Fatalf("want no attempt, got %d", len(attempts))
	}
	if snap := limiter.Snapshot(dispatchCallInfo("m")); snap.Waiting != 0 || snap.InFlight != 1 {
		t.Fatalf("want the timed-out waiter gone, got %+v", snap)
	}
}

type outcomeLimiter struct {
	mu       sync.Mutex
	outcomes []AttemptOutcome
}

func (l *outcomeLimiter) Acquire(context.Context, CallInfo) (Permit, error) {
	return outcomePermit{l}, nil
}

type outcomePermit struct{ l *outcomeLimiter }

func (p outcomePermit) Release(o AttemptOutcome) {
	p.l.mu.Lock()
	p.l.outcomes = append(p.l.outcomes, o)
	p.l.mu.Unlock()
}

// A stream closed before it ended is released once, as cancelled, with the 2xx status it started with.
func TestClosedStreamReleasesItsPermitAsCancelled(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Request-Id", "r-1")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n"))
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer server.Close()
	limiter := &outcomeLimiter{}
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	stream, err := chatOf(t, loopbackProvider(t, server.URL, opts)).DispatchStream(context.Background(), pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	for range 2 { // model_id, then the text delta
		if _, more, err := stream.Next(); err != nil || !more {
			t.Fatalf("stream ended early: %v", err)
		}
	}
	// Close returns once the permit is released: no wait is needed to see it.
	_ = stream.Close()
	limiter.mu.Lock()
	defer limiter.mu.Unlock()
	if len(limiter.outcomes) != 1 {
		t.Fatalf("want exactly one release, got %d", len(limiter.outcomes))
	}
	o := limiter.outcomes[0]
	if o.Error == nil || o.Error.Kind != ErrKindCancelled || o.HTTPStatus == nil || *o.HTTPStatus != 200 ||
		o.SafeHeaders["x-request-id"] != "r-1" {
		t.Fatalf("want cancelled with status 200 and safe headers, got %+v", o)
	}
}

// A stream the caller ends by its context alone, with more chunks waiting than the channel holds, still gives its
// place back (spec 6.2.1 step 4).
func TestCancelledStreamWithABacklogReleasesItsPermit(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		for range 100 {
			_, _ = w.Write([]byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n"))
		}
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer server.Close()
	limiter := &outcomeLimiter{}
	opts := DefaultClientOptions()
	opts.Limiter = limiter
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stream, err := chatOf(t, loopbackProvider(t, server.URL, opts)).DispatchStream(ctx, pingRequest())
	if err != nil {
		t.Fatal(err)
	}
	if _, more, err := stream.Next(); err != nil || !more {
		t.Fatalf("stream ended early: %v", err)
	}
	// The producer fills the channel, and has more to hand over.
	full := time.Now().Add(5 * time.Second)
	for len(stream.r.ch) < cap(stream.r.ch) {
		if time.Now().After(full) {
			t.Fatalf("the channel holds %d of %d chunks", len(stream.r.ch), cap(stream.r.ch))
		}
		time.Sleep(time.Millisecond)
	}
	cancel()
	deadline := time.Now().Add(2 * time.Second)
	for {
		limiter.mu.Lock()
		n := len(limiter.outcomes)
		limiter.mu.Unlock()
		if n == 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("want one release after the cancel, got %d", n)
		}
		time.Sleep(5 * time.Millisecond)
	}
	_ = stream.Close()
}

func onePlace(t *testing.T, maxQueueWait time.Duration) *AimdLimiter {
	t.Helper()
	params := DefaultAimdParams()
	params.InitialLimit, params.MinLimit = 1, 1
	params.MaxQueueWait = maxQueueWait
	limiter, err := NewAimdLimiter(params)
	if err != nil {
		t.Fatal(err)
	}
	return limiter
}

func waitForWaiting(t *testing.T, limiter *AimdLimiter, want int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for limiter.Snapshot(dispatchCallInfo("m")).Waiting != want {
		if time.Now().After(deadline) {
			t.Fatalf("want %d waiting, got %+v", want, limiter.Snapshot(dispatchCallInfo("m")))
		}
		time.Sleep(time.Millisecond)
	}
}

func TestWaitingAttemptIsAdmittedWhenAPlaceIsReleased(t *testing.T) {
	limiter := onePlace(t, 5*time.Second)
	first, err := limiter.Acquire(context.Background(), dispatchCallInfo("m"))
	if err != nil {
		t.Fatal(err)
	}
	waiter := make(chan error, 1)
	go func() {
		_, err := limiter.Acquire(context.Background(), dispatchCallInfo("m"))
		waiter <- err
	}()
	waitForWaiting(t, limiter, 1)
	status := 200
	first.Release(AttemptOutcome{HTTPStatus: &status})
	if err := <-waiter; err != nil {
		t.Fatalf("want admitted, got %v", err)
	}
}

func TestWaitingAttemptIsRefusedAfterMaxQueueWait(t *testing.T) {
	limiter := onePlace(t, 50*time.Millisecond)
	if _, err := limiter.Acquire(context.Background(), dispatchCallInfo("m")); err != nil {
		t.Fatal(err)
	}
	_, err := limiter.Acquire(context.Background(), dispatchCallInfo("m"))
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindRateLimited || pe.RateLimitReason != RateLimitReasonLimiter || pe.RetryAfterSeconds != nil {
		t.Fatalf("want a limiter refusal without a hint, got %v", err)
	}
	if snap := limiter.Snapshot(dispatchCallInfo("m")); snap.Waiting != 0 {
		t.Fatalf("want the queue empty, got %+v", snap)
	}
}

func TestCancelledWaiterLeavesTheQueue(t *testing.T) {
	limiter := onePlace(t, 5*time.Second)
	held, err := limiter.Acquire(context.Background(), dispatchCallInfo("m"))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	waiter := make(chan error, 1)
	go func() {
		_, err := limiter.Acquire(ctx, dispatchCallInfo("m"))
		waiter <- err
	}()
	waitForWaiting(t, limiter, 1)
	cancel()
	var pe *LlmProviderError
	if err := <-waiter; !errors.As(err, &pe) || pe.Kind != ErrKindCancelled {
		t.Fatalf("want cancelled, got %v", err)
	}
	if snap := limiter.Snapshot(dispatchCallInfo("m")); snap.Waiting != 0 {
		t.Fatalf("want the queue empty, got %+v", snap)
	}
	status := 200
	held.Release(AttemptOutcome{HTTPStatus: &status})
	if snap := limiter.Snapshot(dispatchCallInfo("m")); snap.InFlight != 0 || snap.Waiting != 0 {
		t.Fatalf("want nothing in flight or waiting, got %+v", snap)
	}
}

// Many goroutines share one limiter: every place is given back and the queue drains.
func TestAimdLimiterUnderConcurrency(t *testing.T) {
	limiter := onePlace(t, 5*time.Second)
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			permit, err := limiter.Acquire(context.Background(), dispatchCallInfo("m"))
			if err != nil {
				t.Errorf("acquire: %v", err)
				return
			}
			status := 200
			permit.Release(AttemptOutcome{HTTPStatus: &status})
		}()
	}
	wg.Wait()
	if snap := limiter.Snapshot(dispatchCallInfo("m")); snap.InFlight != 0 || snap.Waiting != 0 {
		t.Fatalf("want nothing in flight or waiting, got %+v", snap)
	}
}

// A random value outside [0, 1), or NaN, is taken as r = 0: the first backoff is half its cap (spec §6.2.3).
func TestRandomOutsideTheUnitIntervalIsZero(t *testing.T) {
	for _, r := range []float64{1, -0.5, math.NaN(), math.Inf(1)} {
		params := DefaultRetryParams()
		params.Random = func() float64 { return r }
		policy, err := NewRateLimitRetry(params)
		if err != nil {
			t.Fatal(err)
		}
		got := policy.Decide(RetryContext{Attempt: 1, Error: NewRateLimitedError(nil)})
		want := RetryDecisionRetry{Delay: 250 * time.Millisecond, Source: RetrySourceBackoff}
		if got != want {
			t.Fatalf("r = %v: got %+v, want %+v", r, got, want)
		}
	}
}

// A pause set while an attempt waits admits it when the pause ends, not at MaxQueueWait (spec §6.2.6).
func TestAimdLimiterAdmitsAWaiterWhenALaterPauseEnds(t *testing.T) {
	params := DefaultAimdParams()
	params.InitialLimit, params.MinLimit = 1, 1
	params.MaxQueueWait = 3 * time.Second
	limiter, err := NewAimdLimiter(params)
	if err != nil {
		t.Fatal(err)
	}
	info := CallInfo{Operation: OperationDispatch, Provider: "p", ProviderKind: ProviderKindOpenAI}
	held, err := limiter.Acquire(context.Background(), info)
	if err != nil {
		t.Fatal(err)
	}
	admitted := make(chan error, 1)
	go func() {
		_, err := limiter.Acquire(context.Background(), info)
		admitted <- err
	}()
	for limiter.Snapshot(info).Waiting == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	// Let the waiter reach its timer before the pause is set.
	time.Sleep(20 * time.Millisecond)
	started := time.Now()
	hint := 200 * time.Millisecond
	held.Release(AttemptOutcome{Error: NewRateLimitedError(nil), RetryAfter: &hint})
	if err := <-admitted; err != nil {
		t.Fatal(err)
	}
	if waited := time.Since(started); waited < 190*time.Millisecond || waited > 1500*time.Millisecond {
		t.Fatalf("want admission when the 200 ms pause ends, waited %v", waited)
	}
}

// What the shared cases leave out of the HTTP-date rule (spec §6.2.4), the same rows in every language.
func TestAnHTTPDateIsReadByItsDateAndStrictly(t *testing.T) {
	hint := func(date string) (time.Duration, bool) {
		return ParseDelayHint(http.Header{"Retry-After": {date}}, time.Unix(784111770, 0))
	}
	for _, date := range []string{
		"Mon, 06 Nov 1994 08:49:37 GMT",
		"Sunday, 06-Nov-94 08:49:37 GMT",
		"Sun Nov  6 08:49:37 1994",
	} {
		if got, ok := hint(date); !ok || got != 7*time.Second {
			t.Errorf("%s: got %v, %v", date, got, ok)
		}
	}
	for _, date := range []string{
		"Thu, 31 Nov 1994 08:49:37 GMT",
		"Mon, 29 Feb 2100 08:49:37 GMT",
		"Sun, 00 Nov 1994 08:49:37 GMT",
		"Sun, 06 Nov 1994 24:00:00 GMT",
		"Sun, 06 Nov 1994 08:60:37 GMT",
		"Sun, 06 Nov 1994 08:49:61 GMT",
		"Mon, 06 Nov 1899 08:49:37 GMT",
		"sun, 06 Nov 1994 08:49:37 GMT",
		"Sun, 06 nov 1994 08:49:37 GMT",
		"Sun, 06 Nov 1994 08:49:37 gmt",
		"Sun, 06 Nov 1994 08:49:37.5 GMT",
		"Sunday, 06 Nov 1994 08:49:37 GMT",
		"Sun, 06-Nov-94 08:49:37 GMT",
		"Sun Nov 6 08:49:37 1994",
	} {
		if got, ok := hint(date); ok {
			t.Errorf("%s: got %v, want no hint", date, got)
		}
	}
}

// A server that takes the connection and never answers the TLS handshake: ConnectTimeout ends the call, long before
// the deadline, as the phase of a unary call and of a stream (spec §6.1).
func TestConnectTimeoutEndsAStalledHandshake(t *testing.T) {
	server, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer server.Close()
	opts := DefaultClientOptions()
	opts.ConnectTimeout = 100 * time.Millisecond
	baseURL := "https://" + server.Addr().String()
	provider, err := OpenAICompatible(baseURL, "k", WithClientOptions(opts))
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	_, unary := chatOf(t, provider).Dispatch(t.Context(), pingRequest())
	_, stream := chatOf(t, provider).DispatchStream(t.Context(), pingRequest())
	for phase, got := range map[UpstreamTimeoutPhase]error{
		TimeoutPhaseRequestDeadline:  unary,
		TimeoutPhaseAwaitingResponse: stream,
	} {
		var pe *LlmProviderError
		if !errors.As(got, &pe) || pe.Kind != ErrKindUpstreamTimeout || pe.Phase != phase {
			t.Errorf("got %v, want upstream_timeout %s", got, phase)
		}
	}
}

// CallID counts the calls of one provider from 1; a second provider on the same observer starts at 1 again
// (spec §6.5).
func TestCallIDsCountFromOneForEachProvider(t *testing.T) {
	observer := &recordingObserver{}
	opts := DefaultClientOptions()
	opts.Observer = observer
	for range 2 {
		chat := chatOf(t, unreachableProvider(t, opts))
		for range 2 {
			if _, err := chat.Dispatch(t.Context(), pingRequest()); err == nil {
				t.Fatal("nothing listens on port 1")
			}
		}
	}
	var ids []uint64
	for _, event := range observer.attempts {
		ids = append(ids, uint64(event.CallID))
	}
	if want := []uint64{1, 2, 1, 2}; !slices.Equal(ids, want) {
		t.Fatalf("call ids %v, want %v", ids, want)
	}
}

// The tokens of a retry that never runs, here because the call was cancelled in its wait, stay taken (spec §6.2.3).
func TestCancelledRetryKeepsTheTokensItTook(t *testing.T) {
	params := DefaultRetryParams()
	params.BackoffBase, params.BackoffCeiling = time.Hour, time.Hour
	policy, err := NewResilientRetry(params, 10*time.Hour, RetryBudgetParams{Capacity: 10, RetryCost: 4})
	if err != nil {
		t.Fatal(err)
	}
	opts := DefaultClientOptions()
	opts.RetryPolicy, opts.UnaryDeadline = policy, 10*time.Hour
	chat := chatOf(t, unreachableProvider(t, opts))
	ctx, cancel := context.WithCancel(t.Context())
	go func() {
		for policy.BudgetTokens() == 10 {
			time.Sleep(5 * time.Millisecond)
		}
		cancel()
	}()
	_, err = chat.Dispatch(ctx, pingRequest())
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindCancelled || policy.BudgetTokens() != 6 {
		t.Fatalf("got %v with %d tokens left, want cancelled with 6", err, policy.BudgetTokens())
	}
}

func TestTheParametersOfAPolicyAndALimiterAreReadBack(t *testing.T) {
	shared := RetryParams{
		MaxRetries: 2, BackoffBase: 100 * time.Millisecond, BackoffCeiling: time.Second,
		MaxRetryAfter: 30 * time.Second, Random: func() float64 { return 0.25 },
	}
	rate, err := NewRateLimitRetry(shared)
	if err != nil {
		t.Fatal(err)
	}
	budget := RetryBudgetParams{Capacity: 50, RetryCost: 10, SuccessCredit: 2}
	resilient, err := NewResilientRetry(shared, 20*time.Second, budget)
	if err != nil {
		t.Fatal(err)
	}
	for name, got := range map[string]RetryParams{"RateLimitRetry": rate.Params(), "ResilientRetry": resilient.Params()} {
		if got.MaxRetries != 2 || got.BackoffBase != 100*time.Millisecond || got.BackoffCeiling != time.Second ||
			got.MaxRetryAfter != 30*time.Second || got.Random == nil || got.Random() != 0.25 {
			t.Errorf("%s: %+v", name, got)
		}
	}
	if resilient.MaxElapsed() != 20*time.Second || resilient.BudgetParams() != budget {
		t.Errorf("max elapsed %v, budget %+v", resilient.MaxElapsed(), resilient.BudgetParams())
	}
	params := DefaultAimdParams()
	params.InitialLimit = 3
	core, err := NewAimdCore(params)
	if err != nil {
		t.Fatal(err)
	}
	limiter, err := NewAimdLimiter(params)
	if err != nil {
		t.Fatal(err)
	}
	if core.Params() != params || limiter.Params() != params {
		t.Errorf("core %+v, limiter %+v, want %+v", core.Params(), limiter.Params(), params)
	}
}

func TestRateLimitPrintsTheTextOfTheProvider(t *testing.T) {
	err := NewRateLimitedErrorWithReason(RateLimitReasonQuota, nil)
	if got := err.Error(); got != "rate limited (quota)" {
		t.Errorf("without a text: %q", got)
	}
	err.Message = "Insufficient credits"
	if got := err.Error(); got != "rate limited (quota): Insufficient credits" {
		t.Errorf("with a text: %q", got)
	}
	if got, _ := err.MarshalJSON(); string(got) != `{"kind":"rate_limited","message":"Insufficient credits","reason":"quota"}` {
		t.Errorf("as JSON: %s", got)
	}
}

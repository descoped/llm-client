package llmclient

import (
	"math"
	"math/rand/v2"
	"sync/atomic"
	"time"
)

// The parameters of the shipped retry policies (spec §6.2.3).
const (
	DefaultMaxRetries     = 6
	DefaultBackoffBase    = 500 * time.Millisecond
	DefaultBackoffCeiling = 8 * time.Second
	DefaultMaxRetryAfter  = 60 * time.Second
	DefaultMaxElapsed     = 120 * time.Second

	DefaultBudgetCapacity      = 500
	DefaultBudgetRetryCost     = 5
	DefaultBudgetSuccessCredit = 1
)

// RetryPolicy decides whether a failed attempt is retried (spec §6.2.2). Decide is synchronous, must
// not block, and is called concurrently from many calls. A panic inside it is recovered and counts as
// RetryDecisionStop: the call returns the attempt's own error. An answer whose x-should-retry header is false
// ends the call without asking the policy (spec §6.2.1).
//
// A policy that keeps state across calls also implements SuccessRecorder.
type RetryPolicy interface {
	Decide(RetryContext) RetryDecision
}

// SuccessRecorder is the optional success hook of a RetryPolicy (spec §6.2.2, on_success). When the
// policy in ClientOptions.RetryPolicy implements it, the egress calls OnSuccess once for each attempt
// that receives a 2xx response head, unary or stream, whatever follows the head, with the attempt's
// CallInfo. A policy that keeps no state across calls does not implement it, which is the spec's
// default: nothing happens. OnSuccess is synchronous, must not block, and is called concurrently from
// many calls; a panic inside it is recovered and ignored.
type SuccessRecorder interface {
	OnSuccess(CallInfo)
}

// RetryContext is what a policy sees of one failed attempt.
type RetryContext struct {
	Operation Operation
	// Provider is the profile id.
	Provider     string
	ProviderKind ProviderKind
	// Model is empty for list_models.
	Model string
	// Attempt is the 1-based number of the attempt that failed.
	Attempt int
	// Elapsed is the time since the call started, waits included (spec elapsed_ms).
	Elapsed time.Duration
	// Error is exactly what the call returns if the policy stops.
	Error *LlmProviderError
	// RetryAfter is the attempt's delay hint (spec §6.2.4), uncapped and in whole milliseconds; nil
	// when the response gave none.
	RetryAfter *time.Duration
}

// RetrySource says whether a retry's delay came from the vendor's delay hint or from the backoff curve.
type RetrySource string

const (
	RetrySourceRetryAfter RetrySource = "retry_after"
	RetrySourceBackoff    RetrySource = "backoff"
)

// AllRetrySources returns every closed variant of RetrySource.
func AllRetrySources() []RetrySource {
	return []RetrySource{RetrySourceRetryAfter, RetrySourceBackoff}
}

// IsValid reports whether s is a valid closed RetrySource variant.
func (s RetrySource) IsValid() bool {
	switch s {
	case RetrySourceRetryAfter, RetrySourceBackoff:
		return true
	}
	return false
}

// RetryDecision is a policy's answer: RetryDecisionStop or RetryDecisionRetry.
type RetryDecision interface {
	isRetryDecision()
}

// RetryDecisionStop ends the call with the attempt's error.
type RetryDecisionStop struct{}

// RetryDecisionRetry waits Delay, then starts the next attempt. A Delay that is negative or not a whole
// number of milliseconds ends the call with an internal error (spec §6.2.2).
type RetryDecisionRetry struct {
	Delay  time.Duration
	Source RetrySource
}

func (RetryDecisionStop) isRetryDecision()  { /* seals the RetryDecision union */ }
func (RetryDecisionRetry) isRetryDecision() { /* seals the RetryDecision union */ }

// DefaultRandom is the ordinary non-cryptographic generator of math/rand/v2: a number in [0, 1).
func DefaultRandom() float64 {
	return rand.Float64()
}

// RetryParams are the parameters both shipped retrying policies share (spec §6.2.3).
//
// Unlike ClientOptions, a zero field is a real value here, not "use the default": MaxRetries 0 makes
// exactly one attempt, BackoffBase 0 retries without a wait, and MaxRetryAfter 0 stops on every vendor
// delay hint above 0. Start from DefaultRetryParams() and change the fields you need:
//
//	params := llmclient.DefaultRetryParams()
//	params.MaxRetries = 2
//	policy, err := llmclient.NewRateLimitRetry(params)
type RetryParams struct {
	// MaxRetries is the number of retries after the first attempt: 6 makes at most 7 attempts, 0 one.
	MaxRetries     int
	BackoffBase    time.Duration
	BackoffCeiling time.Duration
	// MaxRetryAfter is the longest delay hint the policy waits for; a longer one stops the call at once.
	MaxRetryAfter time.Duration
	// Random returns a number in [0, 1) for the equal jitter; nil selects DefaultRandom. A parameter so
	// that tests can fix it. A value outside [0, 1), or NaN, is taken as 0.
	Random func() float64
}

// DefaultRetryParams returns the normative defaults: 6 retries, 500 ms to 8 s backoff, hints up to 60 s.
func DefaultRetryParams() RetryParams {
	return RetryParams{
		MaxRetries:     DefaultMaxRetries,
		BackoffBase:    DefaultBackoffBase,
		BackoffCeiling: DefaultBackoffCeiling,
		MaxRetryAfter:  DefaultMaxRetryAfter,
		Random:         DefaultRandom,
	}
}

func (p RetryParams) validated(policy string) (RetryParams, error) {
	if p.MaxRetries < 0 {
		return p, NewConfigurationError(policy + ".MaxRetries must not be negative")
	}
	for _, d := range []struct {
		name  string
		value time.Duration
	}{
		{"BackoffBase", p.BackoffBase},
		{"BackoffCeiling", p.BackoffCeiling},
		{"MaxRetryAfter", p.MaxRetryAfter},
	} {
		if d.value < 0 {
			return p, NewConfigurationError(policy + "." + d.name + " must not be negative")
		}
	}
	if p.BackoffCeiling < p.BackoffBase {
		return p, NewConfigurationError(policy + ".BackoffCeiling must not be below BackoffBase")
	}
	if p.Random == nil {
		p.Random = DefaultRandom
	}
	return p, nil
}

// delay is steps 2 and 3 of spec §6.2.3: the attempt budget, then the delay. ok is false when the
// budget is spent or the vendor asks for a longer wait than MaxRetryAfter.
func (p RetryParams) delay(c RetryContext) (time.Duration, RetrySource, bool) {
	if c.Attempt > p.MaxRetries {
		return 0, "", false
	}
	if c.RetryAfter != nil {
		return *c.RetryAfter, RetrySourceRetryAfter, *c.RetryAfter <= p.MaxRetryAfter
	}
	return p.equalJitter(c.Attempt), RetrySourceBackoff, true
}

// equalJitter is cap = min(base * 2^(attempt - 1), ceiling) and delay = floor(cap / 2 + r * cap / 2), in ms.
func (p RetryParams) equalJitter(attempt int) time.Duration {
	baseMs := float64(p.BackoffBase) / float64(time.Millisecond)
	ceilingMs := float64(p.BackoffCeiling) / float64(time.Millisecond)
	exponent := min(max(attempt-1, 0), 1023)
	capMs := math.Min(baseMs*math.Pow(2, float64(exponent)), ceilingMs)
	r := p.Random()
	if !(r >= 0 && r < 1) {
		r = 0
	}
	delayMs := math.Floor(capMs/2 + r*capMs/2)
	return time.Duration(delayMs) * time.Millisecond
}

// RateLimitRetry is the default policy: it retries rate_limited with reason rate only.
type RateLimitRetry struct {
	params RetryParams
}

// NewRateLimitRetry validates params; bad parameters fail with configuration.
func NewRateLimitRetry(params RetryParams) (*RateLimitRetry, error) {
	validated, err := params.validated("RateLimitRetry")
	if err != nil {
		return nil, err
	}
	return &RateLimitRetry{params: validated}, nil
}

// Params returns the policy's parameters.
func (p *RateLimitRetry) Params() RetryParams { return p.params }

func (p *RateLimitRetry) Decide(c RetryContext) RetryDecision {
	if !retriedBy(c.Error, false) {
		return RetryDecisionStop{}
	}
	delay, source, ok := p.params.delay(c)
	if !ok {
		return RetryDecisionStop{}
	}
	return RetryDecisionRetry{Delay: delay, Source: source}
}

// RetryBudgetParams are the parameters of ResilientRetry's retry budget (spec §6.2.3): a count of
// tokens that each retry of transient or http takes and each success refills, so that a vendor's outage
// makes calls fail at once instead of multiplying the load.
//
// As in RetryParams, a zero field is a real value: RetryCost 0 turns the budget off, Capacity 0 leaves
// no retry of transient or http while it is on, and SuccessCredit 0 never refills it. Start from
// DefaultRetryBudgetParams() and change the fields you need.
type RetryBudgetParams struct {
	// Capacity is the number of tokens the budget starts with and never exceeds.
	Capacity int
	// RetryCost is the number of tokens a retry of transient or http takes; 0 turns the budget off.
	RetryCost int
	// SuccessCredit is the number of tokens each success adds.
	SuccessCredit int
}

// DefaultRetryBudgetParams returns the normative defaults: 500 tokens, 5 a retry, 1 a success. The
// budget then holds steady while at most one attempt in six fails, and an outage pays for 100 retries.
func DefaultRetryBudgetParams() RetryBudgetParams {
	return RetryBudgetParams{
		Capacity:      DefaultBudgetCapacity,
		RetryCost:     DefaultBudgetRetryCost,
		SuccessCredit: DefaultBudgetSuccessCredit,
	}
}

func (p RetryBudgetParams) validate(policy string) error {
	for _, f := range []struct {
		name  string
		value int
	}{
		{"Capacity", p.Capacity},
		{"RetryCost", p.RetryCost},
		{"SuccessCredit", p.SuccessCredit},
	} {
		if f.value < 0 {
			return NewConfigurationError(policy + ".Budget." + f.name + " must not be negative")
		}
	}
	return nil
}

// retryBudget holds the tokens of one ResilientRetry, shared by every call that uses it.
type retryBudget struct {
	params RetryBudgetParams
	tokens atomic.Int64
}

func newRetryBudget(params RetryBudgetParams) *retryBudget {
	b := &retryBudget{params: params}
	b.tokens.Store(int64(params.Capacity))
	return b
}

// take takes RetryCost tokens if there are that many. It is a compare-and-swap loop, so concurrent
// decisions never take more than the budget holds and the count never goes negative.
func (b *retryBudget) take() bool {
	cost := int64(b.params.RetryCost)
	if cost == 0 {
		return true
	}
	for {
		held := b.tokens.Load()
		if held < cost {
			return false
		}
		if b.tokens.CompareAndSwap(held, held-cost) {
			return true
		}
	}
}

// credit adds SuccessCredit tokens, up to Capacity. It compares with the room left, so a sum past the
// largest int64 cannot wrap.
func (b *retryBudget) credit() {
	capacity, credit := int64(b.params.Capacity), int64(b.params.SuccessCredit)
	for {
		held := b.tokens.Load()
		add := min(credit, capacity-held)
		if add == 0 || b.tokens.CompareAndSwap(held, held+add) {
			return
		}
	}
}

// ResilientRetry retries rate_limited with reason rate, transient and http before any 2xx head, while
// the call's elapsed time plus the next delay stays within MaxElapsed. The retries of transient and
// http are paid from a retry budget that successes refill (it implements SuccessRecorder); a retry of a
// 429 rate limit takes nothing. The budget belongs to the policy value NewResilientRetry returns and is
// shared by every call and every provider that uses it. The zero value never retries and has an empty
// budget; create a policy with NewResilientRetry.
type ResilientRetry struct {
	params     RetryParams
	maxElapsed time.Duration
	// budget is behind a pointer so that a copy of the struct shares it rather than splitting it.
	budget *retryBudget
}

// NewResilientRetry validates params, maxElapsed (DefaultMaxElapsed is the default) and budget
// (DefaultRetryBudgetParams() is the default); bad parameters fail with configuration. The budget starts
// full.
func NewResilientRetry(params RetryParams, maxElapsed time.Duration, budget RetryBudgetParams) (*ResilientRetry, error) {
	validated, err := params.validated("ResilientRetry")
	if err != nil {
		return nil, err
	}
	if maxElapsed < 0 {
		return nil, NewConfigurationError("ResilientRetry.MaxElapsed must not be negative")
	}
	if err := budget.validate("ResilientRetry"); err != nil {
		return nil, err
	}
	return &ResilientRetry{params: validated, maxElapsed: maxElapsed, budget: newRetryBudget(budget)}, nil
}

// Params returns the policy's parameters.
func (p *ResilientRetry) Params() RetryParams { return p.params }

// MaxElapsed returns the bound on elapsed time plus the next delay.
func (p *ResilientRetry) MaxElapsed() time.Duration { return p.maxElapsed }

// BudgetParams returns the retry budget's parameters.
func (p *ResilientRetry) BudgetParams() RetryBudgetParams {
	if p.budget == nil {
		return RetryBudgetParams{}
	}
	return p.budget.params
}

// BudgetTokens returns the number of tokens the retry budget holds now.
func (p *ResilientRetry) BudgetTokens() int {
	if p.budget == nil {
		return 0
	}
	return int(p.budget.tokens.Load())
}

func (p *ResilientRetry) Decide(c RetryContext) RetryDecision {
	if !retriedBy(c.Error, true) {
		return RetryDecisionStop{}
	}
	delay, source, ok := p.params.delay(c)
	if !ok {
		return RetryDecisionStop{}
	}
	if c.Elapsed.Milliseconds()+delay.Milliseconds() > p.maxElapsed.Milliseconds() {
		return RetryDecisionStop{}
	}
	if budgeted(c.Error) && !p.budget.take() {
		return RetryDecisionStop{}
	}
	return RetryDecisionRetry{Delay: delay, Source: source}
}

// OnSuccess adds the budget's SuccessCredit, up to its Capacity.
func (p *ResilientRetry) OnSuccess(CallInfo) {
	if p.budget != nil {
		p.budget.credit()
	}
}

// budgeted reports whether ResilientRetry pays a retry of err from its budget: transient and http only.
func budgeted(err *LlmProviderError) bool {
	switch err.Kind {
	case ErrKindTransient, ErrKindHTTP:
		return true
	case ErrKindRateLimited, ErrKindCancelled, ErrKindConfiguration, ErrKindCapabilityUnsupported,
		ErrKindContextExceeded, ErrKindFiltered, ErrKindUpstreamTimeout, ErrKindStatus, ErrKindParse,
		ErrKindInternal:
		return false
	}
	return false
}

// NoRetry never retries: for a caller that paces its own calls.
type NoRetry struct{}

func (NoRetry) Decide(RetryContext) RetryDecision { return RetryDecisionStop{} }

// retriedBy reports whether a shipped retrying policy retries this error: rate_limited with reason rate
// always; transient and http only when resilient.
func retriedBy(err *LlmProviderError, resilient bool) bool {
	if err == nil {
		return false
	}
	switch err.Kind {
	case ErrKindRateLimited:
		switch err.RateLimitReason {
		case RateLimitReasonRate:
			return true
		case RateLimitReasonQuota, RateLimitReasonLimiter:
			return false
		}
		return false
	case ErrKindTransient, ErrKindHTTP:
		return resilient
	case ErrKindCancelled, ErrKindConfiguration, ErrKindCapabilityUnsupported, ErrKindContextExceeded,
		ErrKindFiltered, ErrKindUpstreamTimeout, ErrKindStatus, ErrKindParse, ErrKindInternal:
		return false
	}
	return false
}

// defaultRetryPolicy is what a nil ClientOptions.RetryPolicy selects: RateLimitRetry with its defaults.
func defaultRetryPolicy() RetryPolicy {
	return &RateLimitRetry{params: DefaultRetryParams()}
}

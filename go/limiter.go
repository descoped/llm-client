package llmclient

import (
	"cmp"
	"context"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

// The parameters of AimdCore and AimdLimiter (spec §6.2.6).
const (
	// DefaultInitialLimit is DefaultMaxLimit: the limit stays open until a vendor says it is busy. It
	// does not follow a MaxLimit the caller sets.
	DefaultInitialLimit         = DefaultMaxLimit
	DefaultMinLimit             = 2
	DefaultMaxLimit             = 64
	DefaultDecreaseFactor       = 0.7
	DefaultHintedDecreaseFactor = 0.5
	DefaultMaxPause             = 60 * time.Second
	DefaultMaxQueueWait         = 60 * time.Second
)

// Limiter admits each attempt (spec §6.2.5). Acquire may wait; it must return at once with a cancelled
// error when ctx is done, and it may refuse with a rate_limited error whose RateLimitReason is
// RateLimitReasonLimiter, which ends the call. One Limiter may be shared by several providers, so an
// implementation must be safe for concurrent use. A panic inside Acquire ends the call as internal.
type Limiter interface {
	Acquire(ctx context.Context, info CallInfo) (Permit, error)
}

// Permit is an admitted attempt's place. The egress releases it exactly once, on every path; a panic
// inside Release is recovered and ignored.
type Permit interface {
	Release(AttemptOutcome)
}

// CallInfo is the call an attempt belongs to.
type CallInfo struct {
	Operation Operation
	// Provider is the profile id.
	Provider     string
	ProviderKind ProviderKind
	// Model is empty for list_models.
	Model string
}

// AttemptOutcome is how an admitted attempt ended.
type AttemptOutcome struct {
	// HTTPStatus is nil when no response head arrived.
	HTTPStatus *int
	// Error is nil when the attempt succeeded.
	Error *LlmProviderError
	// RetryAfter is the delay hint (spec §6.2.4), in whole milliseconds.
	RetryAfter *time.Duration
	// SafeHeaders are the response headers filtered through spec §6.3.
	SafeHeaders map[string]string
	// Usage is stated in the attempt's 2xx answer, with or without an error; it is read as CallEndEvent.Usage is.
	Usage *TokenUsage
}

// AimdKey is what AimdCore keys its limits on.
type AimdKey string

const (
	// AimdKeyProviderModel keys on the profile id and the model; list_models uses the profile id alone.
	AimdKeyProviderModel AimdKey = "provider_model"
	// AimdKeyProvider keys on the profile id.
	AimdKeyProvider AimdKey = "provider"
)

// AllAimdKeys returns every closed variant of AimdKey.
func AllAimdKeys() []AimdKey {
	return []AimdKey{AimdKeyProviderModel, AimdKeyProvider}
}

// IsValid reports whether k is a valid closed AimdKey variant.
func (k AimdKey) IsValid() bool {
	switch k {
	case AimdKeyProviderModel, AimdKeyProvider:
		return true
	}
	return false
}

// AimdParams are the parameters of AimdCore and AimdLimiter (spec §6.2.6). Start from
// DefaultAimdParams: every field is used as given.
type AimdParams struct {
	Key          AimdKey
	InitialLimit int
	MinLimit     int
	MaxLimit     int
	// DecreaseFactor is applied to a busy answer without a delay hint; in (0, 1).
	DecreaseFactor float64
	// HintedDecreaseFactor is applied to a busy answer with a delay hint; in (0, 1).
	HintedDecreaseFactor float64
	// MaxPause caps the pause a delay hint sets.
	MaxPause time.Duration
	// MaxQueueWait is the longest an attempt waits for admission.
	MaxQueueWait time.Duration
}

// DefaultAimdParams returns the normative defaults.
func DefaultAimdParams() AimdParams {
	return AimdParams{
		Key:                  AimdKeyProviderModel,
		InitialLimit:         DefaultInitialLimit,
		MinLimit:             DefaultMinLimit,
		MaxLimit:             DefaultMaxLimit,
		DecreaseFactor:       DefaultDecreaseFactor,
		HintedDecreaseFactor: DefaultHintedDecreaseFactor,
		MaxPause:             DefaultMaxPause,
		MaxQueueWait:         DefaultMaxQueueWait,
	}
}

func (p AimdParams) validate() error {
	refuse := func(rule string) error { return NewConfigurationError("AimdParams: " + rule) }
	if !p.Key.IsValid() {
		return refuse("Key must be provider_model or provider")
	}
	if p.MinLimit < 1 {
		return refuse("MinLimit must be at least 1")
	}
	if p.MaxLimit < p.MinLimit {
		return refuse("MaxLimit must not be below MinLimit")
	}
	if p.InitialLimit < p.MinLimit || p.InitialLimit > p.MaxLimit {
		return refuse("InitialLimit must lie between MinLimit and MaxLimit; the default does not follow a lower MaxLimit")
	}
	for _, f := range []struct {
		name  string
		value float64
	}{
		{"DecreaseFactor", p.DecreaseFactor},
		{"HintedDecreaseFactor", p.HintedDecreaseFactor},
	} {
		if !(f.value > 0 && f.value < 1) {
			return refuse(f.name + " must lie in (0, 1)")
		}
	}
	if p.MaxPause < 0 {
		return refuse("MaxPause must not be negative")
	}
	if p.MaxQueueWait < 0 {
		return refuse("MaxQueueWait must not be negative")
	}
	return nil
}

// Admission is the answer of AimdCore.TryAcquire: AdmissionAdmitted, AdmissionQueued or AdmissionRefused.
type Admission interface {
	isAdmission()
}

// AdmissionAdmitted: the attempt holds a place.
type AdmissionAdmitted struct{}

// AdmissionQueued: the attempt waits; a later Step admits or refuses it.
type AdmissionQueued struct{}

// AdmissionRefused: the key's pause ends more than MaxQueueWait from now.
type AdmissionRefused struct {
	RetryAfterSeconds *uint64
}

func (AdmissionAdmitted) isAdmission() { /* seals the Admission union */ }
func (AdmissionQueued) isAdmission()   { /* seals the Admission union */ }
func (AdmissionRefused) isAdmission()  { /* seals the Admission union */ }

// Refusal is a waiting attempt that was refused.
type Refusal struct {
	ID                uint64
	RetryAfterSeconds *uint64
}

// Step is what a Release, Advance or Withdraw decided for waiting attempts, in the order it happened.
type Step struct {
	Admitted []uint64
	Refused  []Refusal
}

// AimdSnapshot is one key's state as AimdCore.Snapshot reports it.
type AimdSnapshot struct {
	Limit         float64
	InFlight      int
	Waiting       int
	PausedUntilMs *uint64
}

type aimdKeyID struct {
	provider string
	model    string // empty when the key has no model
}

func compareAimdKeys(a, b aimdKeyID) int {
	// Go compares strings byte-wise, which for UTF-8 is code point order.
	return cmp.Or(cmp.Compare(a.provider, b.provider), cmp.Compare(a.model, b.model))
}

type aimdWaiter struct {
	id       uint64
	queuedAt uint64
}

type aimdKeyState struct {
	limit       float64
	inFlight    int
	good        int
	pausedUntil *uint64
	epoch       uint64
	waiting     []aimdWaiter // in arrival order
}

func (s *aimdKeyState) pausedAt(nowMs uint64) (uint64, bool) {
	if s.pausedUntil != nil && *s.pausedUntil > nowMs {
		return *s.pausedUntil, true
	}
	return 0, false
}

func (s *aimdKeyState) places() int {
	// limit lies between MinLimit >= 1 and MaxLimit, so it fits.
	return int(math.Floor(s.limit))
}

func (s *aimdKeyState) hasRoom(nowMs uint64) bool {
	_, paused := s.pausedAt(nowMs)
	return !paused && s.inFlight < s.places()
}

type aimdAdmitted struct {
	key   aimdKeyID
	epoch uint64
}

// AimdCore is the additive-increase, multiplicative-decrease concurrency limit per key as a pure state
// machine on a caller-given clock in integer milliseconds (spec §6.2.6). It is not safe for concurrent
// use: AimdLimiter drives it under a lock.
type AimdCore struct {
	params         AimdParams
	maxPauseMs     uint64
	maxQueueWaitMs uint64
	keys           map[aimdKeyID]*aimdKeyState
	admitted       map[uint64]aimdAdmitted
}

func durationMs(d time.Duration) uint64 {
	if d <= 0 {
		return 0
	}
	return uint64(d / time.Millisecond)
}

// addMsSaturating adds two millisecond times, saturating at the clock's end instead of wrapping.
func addMsSaturating(a, b uint64) uint64 {
	sum := a + b
	if sum < a {
		return math.MaxUint64
	}
	return sum
}

func ceilSeconds(ms uint64) uint64 {
	return ms/1000 + min(ms%1000, 1)
}

// NewAimdCore validates params; bad parameters fail with configuration.
func NewAimdCore(params AimdParams) (*AimdCore, error) {
	if err := params.validate(); err != nil {
		return nil, err
	}
	return &AimdCore{
		params:         params,
		maxPauseMs:     durationMs(params.MaxPause),
		maxQueueWaitMs: durationMs(params.MaxQueueWait),
		keys:           make(map[aimdKeyID]*aimdKeyState),
		admitted:       make(map[uint64]aimdAdmitted),
	}, nil
}

// Params returns the core's parameters.
func (c *AimdCore) Params() AimdParams { return c.params }

func (c *AimdCore) keyOf(info CallInfo) aimdKeyID {
	model := ""
	switch c.params.Key {
	case AimdKeyProviderModel:
		switch info.Operation {
		case OperationDispatch, OperationDispatchStream, OperationEmbed, OperationTranscribe,
			OperationGenerateImage, OperationGenerateSpeech, OperationGenerateSpeechStream, OperationDecide:
			model = info.Model
		case OperationListModels:
		}
	case AimdKeyProvider:
	}
	return aimdKeyID{provider: info.Provider, model: model}
}

func (c *AimdCore) state(key aimdKeyID) *aimdKeyState {
	s, ok := c.keys[key]
	if !ok {
		s = &aimdKeyState{limit: float64(c.params.InitialLimit)}
		c.keys[key] = s
	}
	return s
}

// TryAcquire admits id at once, queues it, or refuses it when the key's pause ends more than
// MaxQueueWait after nowMs.
func (c *AimdCore) TryAcquire(info CallInfo, id, nowMs uint64) Admission {
	key := c.keyOf(info)
	s := c.state(key)
	if until, paused := s.pausedAt(nowMs); paused {
		if remaining := until - nowMs; remaining > c.maxQueueWaitMs {
			secs := ceilSeconds(remaining)
			return AdmissionRefused{RetryAfterSeconds: &secs}
		}
	}
	if len(s.waiting) == 0 && s.hasRoom(nowMs) {
		s.inFlight++
		c.admitted[id] = aimdAdmitted{key: key, epoch: s.epoch}
		return AdmissionAdmitted{}
	}
	s.waiting = append(s.waiting, aimdWaiter{id: id, queuedAt: nowMs})
	return AdmissionQueued{}
}

type aimdAnswer int

const (
	aimdGood aimdAnswer = iota
	aimdBusy
	aimdNeutral
)

// classifyAimdOutcome: a good answer is a 2xx head and no error; a busy answer is rate_limited with
// reason rate; anything else, transient included, only frees the place (spec §6.2.6): a 5xx or
// overload answer reports the vendor's shared capacity, which this caller's concurrency does not move.
func classifyAimdOutcome(o AttemptOutcome) aimdAnswer {
	if o.Error == nil {
		if o.HTTPStatus != nil && *o.HTTPStatus >= 200 && *o.HTTPStatus < 300 {
			return aimdGood
		}
		return aimdNeutral
	}
	switch o.Error.Kind {
	case ErrKindRateLimited:
		switch o.Error.RateLimitReason {
		case RateLimitReasonRate:
			return aimdBusy
		case RateLimitReasonQuota, RateLimitReasonLimiter:
			return aimdNeutral
		}
		return aimdNeutral
	case ErrKindTransient, ErrKindCancelled, ErrKindConfiguration, ErrKindCapabilityUnsupported, ErrKindContextExceeded,
		ErrKindFiltered, ErrKindUpstreamTimeout, ErrKindStatus, ErrKindParse, ErrKindHTTP, ErrKindInternal:
		return aimdNeutral
	}
	return aimdNeutral
}

// Release frees id's place and applies its outcome, then Advance(nowMs). An id that is not admitted is
// ignored.
func (c *AimdCore) Release(id uint64, outcome AttemptOutcome, nowMs uint64) Step {
	if adm, ok := c.admitted[id]; ok {
		delete(c.admitted, id)
		c.applyOutcome(adm, outcome, nowMs)
	}
	return c.Advance(nowMs)
}

// applyOutcome frees the place of an admitted attempt and applies the answer it got (spec §6.2.6).
func (c *AimdCore) applyOutcome(adm aimdAdmitted, outcome AttemptOutcome, nowMs uint64) {
	s, ok := c.keys[adm.key]
	if !ok {
		return
	}
	s.inFlight = max(s.inFlight-1, 0)
	switch classifyAimdOutcome(outcome) {
	case aimdGood:
		c.applyGoodAnswer(s)
	case aimdBusy:
		c.applyBusyAnswer(s, adm.epoch, outcome.RetryAfter, nowMs)
	case aimdNeutral:
	}
}

// applyGoodAnswer counts a good answer, whatever the epoch it was admitted in; when the count reaches
// floor(limit), the limit grows by one up to MaxLimit and the count restarts.
func (c *AimdCore) applyGoodAnswer(s *aimdKeyState) {
	s.good++
	if s.good >= s.places() {
		s.limit = math.Min(s.limit+1, float64(c.params.MaxLimit))
		s.good = 0
	}
}

// applyBusyAnswer cuts the limit, once per epoch, by the hinted or the plain decrease factor down to
// MinLimit, and with a delay hint pauses the key until now + min(hint, MaxPause), keeping a later pause
// end, whatever the epoch.
func (c *AimdCore) applyBusyAnswer(s *aimdKeyState, admittedEpoch uint64, retryAfter *time.Duration, nowMs uint64) {
	if admittedEpoch == s.epoch {
		factor := c.params.DecreaseFactor
		if retryAfter != nil {
			factor = c.params.HintedDecreaseFactor
		}
		s.limit = math.Max(s.limit*factor, float64(c.params.MinLimit))
		s.good = 0
		s.epoch++
	}
	if retryAfter == nil {
		return
	}
	until := addMsSaturating(nowMs, min(durationMs(*retryAfter), c.maxPauseMs))
	if s.pausedUntil == nil || *s.pausedUntil < until {
		s.pausedUntil = &until
	}
}

func (c *AimdCore) sortedKeys() []aimdKeyID {
	keys := make([]aimdKeyID, 0, len(c.keys))
	for k := range c.keys {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, compareAimdKeys)
	return keys
}

// Advance ends pauses that have ended, admits waiting attempts of each key in arrival order while there
// is room, then refuses each attempt that has waited MaxQueueWait or longer. Each phase takes the keys
// in ascending (profile id, model) order by code point.
func (c *AimdCore) Advance(nowMs uint64) Step {
	var step Step
	keys := c.sortedKeys()
	for _, k := range keys {
		s := c.keys[k]
		if s.pausedUntil != nil && *s.pausedUntil <= nowMs {
			s.pausedUntil = nil
		}
	}
	for _, k := range keys {
		s := c.keys[k]
		for len(s.waiting) > 0 && s.hasRoom(nowMs) {
			w := s.waiting[0]
			s.waiting = s.waiting[1:]
			s.inFlight++
			c.admitted[w.id] = aimdAdmitted{key: k, epoch: s.epoch}
			step.Admitted = append(step.Admitted, w.id)
		}
	}
	for _, k := range keys {
		step.Refused = append(step.Refused, c.keys[k].refuseOverdue(nowMs, c.maxQueueWaitMs)...)
	}
	return step
}

// refuseOverdue removes and returns, in arrival order, each waiting attempt that has waited
// maxQueueWaitMs or longer; each refusal carries the remaining pause rounded up to seconds when the key
// is paused.
func (s *aimdKeyState) refuseOverdue(nowMs, maxQueueWaitMs uint64) []Refusal {
	var retryAfter *uint64
	if until, paused := s.pausedAt(nowMs); paused {
		secs := ceilSeconds(until - nowMs)
		retryAfter = &secs
	}
	var refused []Refusal
	kept := s.waiting[:0]
	for _, w := range s.waiting {
		waited := uint64(0)
		if nowMs > w.queuedAt {
			waited = nowMs - w.queuedAt
		}
		if waited >= maxQueueWaitMs {
			refused = append(refused, Refusal{ID: w.id, RetryAfterSeconds: retryAfter})
		} else {
			kept = append(kept, w)
		}
	}
	s.waiting = kept
	return refused
}

// Withdraw removes a waiting id whose caller gave up (cancelled), then Advance(nowMs). An id that is not
// waiting is ignored.
func (c *AimdCore) Withdraw(id, nowMs uint64) Step {
	for _, s := range c.keys {
		s.waiting = slices.DeleteFunc(s.waiting, func(w aimdWaiter) bool { return w.id == id })
	}
	return c.Advance(nowMs)
}

// Snapshot returns the key's state; a key not seen yet reports its starting state.
func (c *AimdCore) Snapshot(info CallInfo) AimdSnapshot {
	s, ok := c.keys[c.keyOf(info)]
	if !ok {
		return AimdSnapshot{Limit: float64(c.params.InitialLimit)}
	}
	snap := AimdSnapshot{Limit: s.limit, InFlight: s.inFlight, Waiting: len(s.waiting)}
	if s.pausedUntil != nil {
		until := *s.pausedUntil
		snap.PausedUntilMs = &until
	}
	return snap
}

// aimdDelivery is how a waiting attempt was decided, until its Acquire picks it up.
type aimdDelivery struct {
	admitted          bool
	retryAfterSeconds *uint64
}

// AimdLimiter is AimdCore driven by the runtime's timers on a monotonic clock that starts at
// construction. It is safe for concurrent use and may be shared by several providers.
type AimdLimiter struct {
	mu        sync.Mutex
	core      *AimdCore
	delivered map[uint64]aimdDelivery
	wakers    map[uint64]chan struct{}
	started   time.Time
	nextID    atomic.Uint64
}

// NewAimdLimiter validates params; bad parameters fail with configuration.
func NewAimdLimiter(params AimdParams) (*AimdLimiter, error) {
	core, err := NewAimdCore(params)
	if err != nil {
		return nil, err
	}
	return &AimdLimiter{
		core:      core,
		delivered: make(map[uint64]aimdDelivery),
		wakers:    make(map[uint64]chan struct{}),
		started:   time.Now(),
	}, nil
}

// Params returns the limiter's parameters.
func (l *AimdLimiter) Params() AimdParams {
	// Read without the lock: the parameters are set at construction and never change.
	return l.core.Params()
}

// Snapshot returns the key's current state.
func (l *AimdLimiter) Snapshot(info CallInfo) AimdSnapshot {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.core.Snapshot(info)
}

func (l *AimdLimiter) nowMs() uint64 {
	return durationMs(time.Since(l.started))
}

// signal wakes a waiting Acquire; one that already has a wake-up pending needs no second.
func signal(wake chan struct{}) {
	select {
	case wake <- struct{}{}:
	default:
	}
}

// deliver hands each decision of step to its waiting Acquire. The caller holds l.mu.
func (l *AimdLimiter) deliver(step Step) {
	hand := func(id uint64, d aimdDelivery) {
		if wake, ok := l.wakers[id]; ok {
			l.delivered[id] = d
			signal(wake)
		}
	}
	for _, id := range step.Admitted {
		hand(id, aimdDelivery{admitted: true})
	}
	for _, r := range step.Refused {
		hand(r.ID, aimdDelivery{retryAfterSeconds: r.RetryAfterSeconds})
	}
}

func limiterRefusal(retryAfterSeconds *uint64) *LlmProviderError {
	return NewRateLimitedErrorWithReason(RateLimitReasonLimiter, retryAfterSeconds)
}

func (l *AimdLimiter) Acquire(ctx context.Context, info CallInfo) (Permit, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	id := l.nextID.Add(1)
	queuedAt := l.nowMs()
	wake := make(chan struct{}, 1)
	l.mu.Lock()
	switch a := l.core.TryAcquire(info, id, queuedAt).(type) {
	case AdmissionAdmitted:
		l.mu.Unlock()
		return &aimdPermit{limiter: l, id: id}, nil
	case AdmissionRefused:
		l.mu.Unlock()
		return nil, limiterRefusal(a.RetryAfterSeconds)
	case AdmissionQueued:
		l.wakers[id] = wake
	}
	queueEnd := addMsSaturating(queuedAt, l.core.maxQueueWaitMs)
	l.mu.Unlock()

	timer := time.NewTimer(time.Hour)
	defer timer.Stop()
	for {
		if ctx.Err() != nil {
			l.giveUp(id)
			return nil, NewCancelledError()
		}
		l.mu.Lock()
		if d, ok := l.delivered[id]; ok {
			delete(l.delivered, id)
			delete(l.wakers, id)
			l.mu.Unlock()
			if d.admitted {
				return &aimdPermit{limiter: l, id: id}, nil
			}
			return nil, limiterRefusal(d.retryAfterSeconds)
		}
		wakeMs := queueEnd
		if paused := l.core.Snapshot(info).PausedUntilMs; paused != nil && *paused < wakeMs {
			wakeMs = *paused
		}
		l.mu.Unlock()

		timer.Reset(l.timeUntil(wakeMs))
		select {
		case <-ctx.Done():
		case <-wake:
		case <-timer.C:
			now := l.nowMs()
			l.mu.Lock()
			l.deliver(l.core.Advance(now))
			l.mu.Unlock()
		}
	}
}

// timeUntil is the time left on the limiter's clock until wakeMs: zero once it has passed, and at most
// the longest time.Duration.
func (l *AimdLimiter) timeUntil(wakeMs uint64) time.Duration {
	now := l.nowMs()
	if wakeMs <= now {
		return 0
	}
	return time.Duration(min(wakeMs-now, uint64(math.MaxInt64/int64(time.Millisecond)))) * time.Millisecond
}

// giveUp withdraws a waiting attempt whose caller is gone, or releases as cancelled a place it was
// given but will not take.
func (l *AimdLimiter) giveUp(id uint64) {
	now := l.nowMs()
	l.mu.Lock()
	defer l.mu.Unlock()
	delete(l.wakers, id)
	d, decided := l.delivered[id]
	delete(l.delivered, id)
	switch {
	case !decided:
		l.deliver(l.core.Withdraw(id, now))
	case d.admitted:
		l.deliver(l.core.Release(id, AttemptOutcome{Error: NewCancelledError()}, now))
	}
}

func (l *AimdLimiter) release(id uint64, outcome AttemptOutcome) {
	now := l.nowMs()
	l.mu.Lock()
	defer l.mu.Unlock()
	l.deliver(l.core.Release(id, outcome, now))
	// A hint may have set or extended a pause: waiting attempts re-read when to wake.
	if outcome.RetryAfter != nil {
		for _, wake := range l.wakers {
			signal(wake)
		}
	}
}

type aimdPermit struct {
	limiter *AimdLimiter
	id      uint64
}

func (p *aimdPermit) Release(outcome AttemptOutcome) {
	p.limiter.release(p.id, outcome)
}

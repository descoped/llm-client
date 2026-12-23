package llmclient

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

// LlmObserver receives what only the client sees: every HTTP attempt and how each call ended
// (spec §6.5). Both methods are synchronous, must not block, and cannot fail: a panic inside one is
// recovered and never changes the call's result. Callbacks run on the goroutine performing the call, so
// an observer shared by concurrent calls must be safe for concurrent use.
//
// ctx is the context the caller passed to the call, for its values: a trace span or a request id. It may
// already be cancelled, and is never nil.
type LlmObserver interface {
	// OnAttemptEnd is called after every HTTP attempt.
	OnAttemptEnd(ctx context.Context, event AttemptEndEvent)
	// OnCallEnd is called exactly once per call, after its last attempt event.
	OnCallEnd(ctx context.Context, event CallEndEvent)
}

// Operation names the provider call an event belongs to.
type Operation string

const (
	OperationDispatch       Operation = "dispatch"
	OperationDispatchStream Operation = "dispatch_stream"
	OperationListModels     Operation = "list_models"
	OperationEmbed          Operation = "embed"
	OperationTranscribe     Operation = "transcribe"
	OperationGenerateImage  Operation = "generate_image"
	OperationGenerateSpeech Operation = "generate_speech"
	// OperationGenerateSpeechStream is SpeechGenerator.GenerateSpeechStream.
	OperationGenerateSpeechStream Operation = "generate_speech_stream"
	// OperationDecide is Decider.Decide.
	OperationDecide Operation = "decide"
)

// RetryWait is the wait the retry policy decided on after an attempt (spec §6.2).
type RetryWait struct {
	DelayMs uint64      `json:"delay_ms"`
	Source  RetrySource `json:"source"`
}

// AttemptEndEvent reports one finished HTTP attempt. A streaming attempt ends at the response head;
// what happens in the body is reported by the call event.
type AttemptEndEvent struct {
	CallID    uint64    `json:"call_id"`
	Operation Operation `json:"operation"`
	// Provider is the profile ID.
	Provider     string       `json:"provider"`
	ProviderKind ProviderKind `json:"provider_kind"`
	// Model is empty for list_models.
	Model   string `json:"model,omitempty"`
	Attempt int    `json:"attempt"`
	// HTTPStatus is nil when no response head arrived (transport error, timeout, cancellation).
	HTTPStatus  *int              `json:"http_status,omitempty"`
	DurationMs  uint64            `json:"duration_ms"`
	SafeHeaders map[string]string `json:"safe_headers"`
	Retry       *RetryWait        `json:"retry,omitempty"`
	// QueuedMs is present only when a Limiter is set: what this attempt waited in Acquire (spec §6.2.5).
	QueuedMs *uint64 `json:"queued_ms,omitempty"`
}

// CallOutcome is how a call ended.
type CallOutcome string

const (
	CallOutcomeOK        CallOutcome = "ok"
	CallOutcomeError     CallOutcome = "error"
	CallOutcomeAbandoned CallOutcome = "abandoned" // a stream closed before it ended
)

// CallEndEvent reports how a call ended.
type CallEndEvent struct {
	CallID       uint64       `json:"call_id"`
	Operation    Operation    `json:"operation"`
	Provider     string       `json:"provider"`
	ProviderKind ProviderKind `json:"provider_kind"`
	// Model is empty for list_models.
	Model      string      `json:"model,omitempty"`
	Outcome    CallOutcome `json:"outcome"`
	DurationMs uint64      `json:"duration_ms"`
	// Attempts is the number of HTTP attempts made; 0 when the call was refused before any network call.
	Attempts int `json:"attempts"`
	// TTFTMs is streaming only: start of the call to the first output chunk.
	TTFTMs *uint64 `json:"ttft_ms,omitempty"`
	// Usage is the usage of the response the call produced; for embed, its input tokens; for decide, its counts,
	// one it does not report as 0. Present only when Outcome is ok, never for list_models, nor for another call
	// that is no chat when its provider reports no tokens.
	Usage *TokenUsage `json:"usage,omitempty"`
	// AudioSeconds is transcribe only: the length of the recording, nil when the provider does not report it.
	AudioSeconds *float64             `json:"audio_seconds,omitempty"`
	ErrorKind    LlmProviderErrorKind `json:"error_kind,omitempty"`
	TimeoutPhase UpstreamTimeoutPhase `json:"timeout_phase,omitempty"`
}

func contain(f func()) {
	// A panicking observer must never change the call: swallow it.
	defer func() { _ = recover() }()
	f()
}

func millis(d time.Duration) uint64 {
	if d < 0 {
		return 0
	}
	return uint64(d / time.Millisecond)
}

// observedCall is one call in flight. It travels in the context so the shared retry loop can report
// attempts without any signature change.
type observedCall struct {
	ctx          context.Context // the caller's own, handed to the observer
	observer     LlmObserver
	callID       uint64
	operation    Operation
	provider     string
	providerKind ProviderKind
	model        string
	started      time.Time
	attempts     atomic.Int64
}

type observedCallKey struct{}

func callFromContext(ctx context.Context) *observedCall {
	if ctx == nil {
		return nil
	}
	call, _ := ctx.Value(observedCallKey{}).(*observedCall)
	return call
}

// callerContext is the context the caller passed to the call ctx belongs to.
func callerContext(ctx context.Context) context.Context {
	if call := callFromContext(ctx); call != nil {
		return call.ctx
	}
	return ctx
}

// reportAttempt reports one finished HTTP attempt of the observed call in ctx; it does nothing outside
// one. status is 0 when no response head arrived; queued is nil when no Limiter is set.
func reportAttempt(ctx context.Context, status int, headers http.Header, duration time.Duration, retry *RetryWait, queued *time.Duration) {
	call := callFromContext(ctx)
	if call == nil {
		return
	}
	event := AttemptEndEvent{
		CallID:       call.callID,
		Operation:    call.operation,
		Provider:     call.provider,
		ProviderKind: call.providerKind,
		Model:        call.model,
		Attempt:      int(call.attempts.Add(1)),
		DurationMs:   millis(duration),
		SafeHeaders:  map[string]string{},
		Retry:        retry,
	}
	if queued != nil {
		ms := millis(*queued)
		event.QueuedMs = &ms
	}
	if status != 0 {
		event.HTTPStatus = &status
		event.SafeHeaders = CaptureSafeHeaders(headers)
	}
	contain(func() { call.observer.OnAttemptEnd(call.ctx, event) })
}

func (c *observedCall) finish(outcome CallOutcome, err error, ttft *time.Duration, usage *TokenUsage) {
	c.report(CallEndEvent{Outcome: outcome, Usage: usage}, err, ttft)
}

// report fills event with what every call has and hands it to the observer.
func (c *observedCall) report(event CallEndEvent, err error, ttft *time.Duration) {
	event.CallID = c.callID
	event.Operation = c.operation
	event.Provider = c.provider
	event.ProviderKind = c.providerKind
	event.Model = c.model
	event.DurationMs = millis(time.Since(c.started))
	event.Attempts = int(c.attempts.Load())
	if ttft != nil {
		ms := millis(*ttft)
		event.TTFTMs = &ms
	}
	if err != nil {
		var perr *LlmProviderError
		if errors.As(err, &perr) {
			event.ErrorKind = perr.Kind
			if perr.Kind == ErrKindUpstreamTimeout {
				event.TimeoutPhase = perr.Phase
			}
		} else {
			event.ErrorKind = ErrKindInternal
		}
	}
	contain(func() { c.observer.OnCallEnd(c.ctx, event) })
}

func (c *observedCall) finishResult(err error, usage *TokenUsage) {
	if err != nil {
		c.finish(CallOutcomeError, err, nil, nil)
		return
	}
	c.finish(CallOutcomeOK, nil, nil, usage)
}

// streamWatch reports a stream's call exactly once: when it ends, fails, or is closed early.
type streamWatch struct {
	call        *observedCall
	mu          sync.Mutex
	finished    bool
	firstOutput *time.Duration
	// usage is the latest usage a chunk stated: for dispatch_stream the latest non-null usage of a message_delta
	// chunk, what StreamAggregator keeps.
	usage *TokenUsage
}

// saw notes a chunk the caller received: whether it is output, and the usage it states (nil for none).
func (w *streamWatch) saw(output bool, usage *TokenUsage) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if usage != nil {
		w.usage = usage
	}
	if output && w.firstOutput == nil && !w.finished {
		elapsed := time.Since(w.call.started)
		w.firstOutput = &elapsed
	}
}

func (w *streamWatch) finish(outcome CallOutcome, err error) {
	w.mu.Lock()
	if w.finished {
		w.mu.Unlock()
		return
	}
	w.finished = true
	ttft := w.firstOutput
	var usage *TokenUsage
	if outcome == CallOutcomeOK && w.usage != nil {
		u := *w.usage
		usage = &u
	}
	w.mu.Unlock()
	w.call.finish(outcome, err, ttft, usage)
}

// isOutputChunk is true for the chunks a caller sees as output. The synthetic model_id chunk that every
// stream starts with is not output.
func isOutputChunk(chunk StreamingChunk) bool {
	switch chunk.(type) {
	case TextDeltaChunk, ThinkingDeltaChunk, ToolUseStartChunk, RedactedThinkingChunk, ProviderToolChunk:
		return true
	case TextSignatureChunk, TextStopChunk, ThinkingStopChunk, CitationChunk, ThinkingSignatureChunk, ThinkingEncryptedChunk,
		ToolUseDeltaChunk, ToolUseSignatureChunk, ToolUseStopChunk, MessageDeltaChunk, ModelIDChunk, UpstreamRouteChunk:
		return false
	}
	return false
}

// observedProvider reports its calls, and those of the call interfaces it gives out, to an observer.
// CreateProvider installs it only when ClientOptions.Observer is set, so an unobserved provider pays nothing.
type observedProvider struct {
	inner    Provider
	observer LlmObserver
	nextCall atomic.Uint64
}

func observeProvider(inner Provider, observer LlmObserver) Provider {
	return &observedProvider{inner: inner, observer: observer}
}

func (p *observedProvider) begin(ctx context.Context, op Operation, model string) (context.Context, *observedCall) {
	if ctx == nil {
		ctx = context.Background()
	}
	call := &observedCall{
		ctx:          ctx,
		observer:     p.observer,
		callID:       p.nextCall.Add(1),
		operation:    op,
		provider:     p.inner.Name(),
		providerKind: p.inner.Kind(),
		model:        model,
		started:      time.Now(),
	}
	return context.WithValue(ctx, observedCallKey{}, call), call
}

func (p *observedProvider) Close() error               { return p.inner.Close() }
func (p *observedProvider) Name() string               { return p.inner.Name() }
func (p *observedProvider) Kind() ProviderKind         { return p.inner.Kind() }
func (p *observedProvider) AuthMode() ProviderAuthMode { return p.inner.AuthMode() }

func (p *observedProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	ctx, call := p.begin(ctx, OperationListModels, "")
	models, err := p.inner.ListModels(ctx)
	call.finishResult(err, nil)
	return models, err
}

func (p *observedProvider) Chat() (Chat, bool) {
	inner, ok := p.inner.Chat()
	if !ok {
		return nil, false
	}
	return &observedChat{inner: inner, provider: p}, true
}

// observedChat reports the calls of inner with the ids of its provider.
type observedChat struct {
	inner    Chat
	provider *observedProvider
}

func (c *observedChat) Capabilities() ChatCapabilitySet { return c.inner.Capabilities() }
func (c *observedChat) MinOutputTokens() uint32         { return c.inner.MinOutputTokens() }

func (c *observedChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	ctx, call := c.provider.begin(ctx, OperationDispatch, req.Model)
	resp, err := c.inner.Dispatch(ctx, req)
	var usage *TokenUsage
	if err == nil {
		u := resp.Usage
		usage = &u
	}
	call.finishResult(err, usage)
	return resp, err
}

func (c *observedChat) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
	ctx, call := c.provider.begin(ctx, OperationDispatchStream, req.Model)
	stream, err := c.inner.DispatchStream(ctx, req)
	if err != nil {
		call.finish(CallOutcomeError, err, nil, nil)
		return stream, err
	}
	stream.r.observe(call)
	return stream, nil
}

func (p *observedProvider) Embedder() (Embedder, bool) {
	inner, ok := p.inner.Embedder()
	if !ok {
		return nil, false
	}
	return &observedEmbedder{inner: inner, provider: p}, true
}

// observedEmbedder reports the calls of inner with the ids of its provider.
type observedEmbedder struct {
	inner    Embedder
	provider *observedProvider
}

func (e *observedEmbedder) Embed(ctx context.Context, req EmbeddingRequest) (*EmbeddingResponse, error) {
	ctx, call := e.provider.begin(ctx, OperationEmbed, req.Model)
	resp, err := e.inner.Embed(ctx, req)
	var usage *TokenUsage
	if err == nil {
		usage = embedCallUsage(resp)
	}
	call.finishResult(err, usage)
	return resp, err
}

func (p *observedProvider) Transcriber() (Transcriber, bool) {
	inner, ok := p.inner.Transcriber()
	if !ok {
		return nil, false
	}
	return &observedTranscriber{inner: inner, provider: p}, true
}

// observedTranscriber reports the calls of inner with the ids of its provider.
type observedTranscriber struct {
	inner    Transcriber
	provider *observedProvider
}

func (t *observedTranscriber) Transcribe(ctx context.Context, req TranscriptionRequest) (*TranscriptionResponse, error) {
	ctx, call := t.provider.begin(ctx, OperationTranscribe, req.Model)
	resp, err := t.inner.Transcribe(ctx, req)
	if err != nil {
		call.finishResult(err, nil)
		return nil, err
	}
	event := CallEndEvent{Outcome: CallOutcomeOK, Usage: transcribeCallUsage(resp)}
	if resp.Usage != nil {
		event.AudioSeconds = resp.Usage.AudioSeconds
	}
	call.report(event, nil, nil)
	return resp, nil
}

func (p *observedProvider) SpeechGenerator() (SpeechGenerator, bool) {
	inner, ok := p.inner.SpeechGenerator()
	if !ok {
		return nil, false
	}
	return &observedSpeechGenerator{inner: inner, provider: p}, true
}

// observedSpeechGenerator reports the calls of inner with the ids of its provider.
type observedSpeechGenerator struct {
	inner    SpeechGenerator
	provider *observedProvider
}

func (g *observedSpeechGenerator) GenerateSpeech(ctx context.Context, req SpeechRequest) (*SpeechResponse, error) {
	ctx, call := g.provider.begin(ctx, OperationGenerateSpeech, req.Model)
	resp, err := g.inner.GenerateSpeech(ctx, req)
	if err != nil {
		call.finishResult(err, nil)
		return nil, err
	}
	call.finishResult(nil, speechCallUsage(resp))
	return resp, nil
}

func (g *observedSpeechGenerator) GenerateSpeechStream(ctx context.Context, req SpeechRequest) (*SpeechStream, error) {
	ctx, call := g.provider.begin(ctx, OperationGenerateSpeechStream, req.Model)
	stream, err := g.inner.GenerateSpeechStream(ctx, req)
	if err != nil {
		call.finish(CallOutcomeError, err, nil, nil)
		return nil, err
	}
	stream.r.observe(call)
	return stream, nil
}

func (p *observedProvider) Decider() (Decider, bool) {
	inner, ok := p.inner.Decider()
	if !ok {
		return nil, false
	}
	return &observedDecider{inner: inner, provider: p}, true
}

// observedDecider reports the calls of inner with the ids of its provider.
type observedDecider struct {
	inner    Decider
	provider *observedProvider
}

func (d *observedDecider) Capabilities() DecisionCapabilities { return d.inner.Capabilities() }

func (d *observedDecider) Decide(ctx context.Context, req DecisionRequest) (*DecisionResponse, error) {
	ctx, call := d.provider.begin(ctx, OperationDecide, req.Model)
	resp, err := d.inner.Decide(ctx, req)
	if err != nil {
		call.finishResult(err, nil)
		return nil, err
	}
	call.finishResult(nil, decideCallUsage(resp))
	return resp, nil
}

func (p *observedProvider) ImageGenerator() (ImageGenerator, bool) {
	inner, ok := p.inner.ImageGenerator()
	if !ok {
		return nil, false
	}
	return &observedImageGenerator{inner: inner, provider: p}, true
}

// observedImageGenerator reports the calls of inner with the ids of its provider.
type observedImageGenerator struct {
	inner    ImageGenerator
	provider *observedProvider
}

func (g *observedImageGenerator) GenerateImage(ctx context.Context, req ImageRequest) (*ImageResponse, error) {
	ctx, call := g.provider.begin(ctx, OperationGenerateImage, req.Model)
	resp, err := g.inner.GenerateImage(ctx, req)
	if err != nil {
		call.finishResult(err, nil)
		return nil, err
	}
	call.finishResult(nil, imageCallUsage(resp))
	return resp, nil
}

package llmclient

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"math"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	DefaultConnectTimeout   = 30 * time.Second
	DefaultUnaryDeadline    = 600 * time.Second
	DefaultAwaitingResponse = 600 * time.Second
	DefaultStreamIdle       = 600 * time.Second
	MaxModelListPages       = 20
)

// ClientOptions configures timeouts, the retry policy and limiter, and optional provider settings.
type ClientOptions struct {
	ConnectTimeout   time.Duration
	UnaryDeadline    time.Duration
	AwaitingResponse time.Duration
	StreamIdle       time.Duration
	// RetryPolicy decides whether a failed attempt is retried (spec §6.2); nil selects RateLimitRetry
	// with its defaults. A policy that also implements SuccessRecorder is told of every attempt that
	// gets a 2xx head.
	RetryPolicy RetryPolicy
	// Limiter, when set, admits each attempt (spec §6.2.5); nil means no admission step.
	Limiter Limiter
	// ChatCapabilitiesOverride, when non-nil, replaces the capabilities the adapter's Chat advertises (spec
	// §2.5). An empty, non-nil set is a chat with no capabilities; nil keeps the adapter's defaults. It changes
	// nothing else the provider gives out.
	ChatCapabilitiesOverride      ChatCapabilitySet
	OpenRouterReferer             *string
	OpenRouterTitle               *string
	OpenRouterProviderPreferences any
	// Observer, when set, receives every HTTP attempt and the end of every call (spec §6.5).
	Observer LlmObserver
	// TrustAnchorsPEM, when set, is PEM text with one or more certificates: the only authorities the provider
	// trusts, in place of the system's (spec §6.6). An empty text is refused.
	TrustAnchorsPEM *string
	// ClientIdentity, when set, is presented to a server that asks for a client certificate (spec §6.6).
	ClientIdentity *ClientIdentity
	// TraceContext, when set, gives each HTTP attempt its traceparent and tracestate headers (spec §6.7). It gets
	// the context the caller passed to the call and returns nil for neither header. It must not block, must be safe
	// for concurrent use when calls are concurrent, and a panic inside it only leaves the headers out.
	TraceContext func(ctx context.Context) *TraceContext
}

// DefaultClientOptions returns a ClientOptions populated with normative defaults.
func DefaultClientOptions() ClientOptions {
	return ClientOptions{
		ConnectTimeout:   DefaultConnectTimeout,
		UnaryDeadline:    DefaultUnaryDeadline,
		AwaitingResponse: DefaultAwaitingResponse,
		StreamIdle:       DefaultStreamIdle,
		RetryPolicy:      defaultRetryPolicy(),
	}
}

// validate refuses unusable options before any provider or network exists (spec §6.1). In Go the zero
// value of a duration means "use the default" (see withDefaults), so only negative values are refused;
// referer and title must be non-blank single-line printable ASCII. The shipped retry policies and
// limiter validate their own parameters when they are constructed.
func (o ClientOptions) validate() *LlmProviderError {
	if o.Observer != nil {
		return NewConfigurationError("ClientOptions.Observer is honoured by CreateProvider and the direct factories, not by a concrete adapter constructor")
	}
	for _, d := range []struct {
		name  string
		value time.Duration
	}{
		{"ConnectTimeout", o.ConnectTimeout},
		{"UnaryDeadline", o.UnaryDeadline},
		{"AwaitingResponse", o.AwaitingResponse},
		{"StreamIdle", o.StreamIdle},
	} {
		if d.value < 0 {
			return NewConfigurationError("ClientOptions." + d.name + " must not be negative")
		}
	}
	for _, h := range []struct {
		name  string
		value *string
	}{
		{"OpenRouterReferer", o.OpenRouterReferer},
		{"OpenRouterTitle", o.OpenRouterTitle},
	} {
		if h.value == nil {
			continue
		}
		// A header value has no space at either end (RFC 9110 §5.5).
		if v := *h.value; v == "" || v != strings.TrimSpace(v) || !isPrintableASCIILine(v) {
			return NewConfigurationError("ClientOptions." + h.name + " must be non-blank single-line printable ASCII with no space at either end")
		}
	}
	return nil
}

// isPrintableASCIILine reports whether every byte of v is printable ASCII, so v is one line with no
// control character.
func isPrintableASCIILine(v string) bool {
	for i := 0; i < len(v); i++ {
		if v[i] < 0x20 || v[i] >= 0x7f {
			return false
		}
	}
	return true
}

func (o ClientOptions) withDefaults() ClientOptions {
	o.OpenRouterReferer, o.OpenRouterTitle = copyOf(o.OpenRouterReferer), copyOf(o.OpenRouterTitle)
	if o.ConnectTimeout <= 0 {
		o.ConnectTimeout = DefaultConnectTimeout
	}
	if o.UnaryDeadline <= 0 {
		o.UnaryDeadline = DefaultUnaryDeadline
	}
	if o.AwaitingResponse <= 0 {
		o.AwaitingResponse = DefaultAwaitingResponse
	}
	if o.StreamIdle <= 0 {
		o.StreamIdle = DefaultStreamIdle
	}
	if o.RetryPolicy == nil {
		o.RetryPolicy = defaultRetryPolicy()
	}
	return o
}

// chunkItem is what a stream's channel carries: a chunk, or the error that ends the stream.
type chunkItem[C any] struct {
	chunk C
	err   error
	// usage is what the provider's answer had stated by then, nil when it had stated none.
	usage *TokenUsage
	// panicked is what a caller's sequence panicked with (NewChunkStream, NewSpeechStream): the consumer panics
	// with it again, as iter.Pull2's next does.
	panicked any
}

// chunkReader is the consumer's side of a stream: what ChunkStream and SpeechStream share.
type chunkReader[C any] struct {
	ctx       context.Context // the caller's: once done, nothing but cancelled is delivered
	done      bool            // the stream ended (EOF, an error or cancelled)
	closed    atomic.Bool     // Close was called, by any goroutine
	ch        <-chan chunkItem[C]
	closeOnce sync.Once
	closeFn   func()
	// isOutput is whether a chunk is output, for the time to the first one.
	isOutput func(C) bool
	// stated is told the usage of each item the consumer took, nil when it has none. Nil for a caller's own sequence.
	stated func(*TokenUsage)
	// settle is told what the consumer read last, before it gets it: the error, or nil for the end. Nil for a caller's
	// own sequence.
	settle func(error)
	watch  *streamWatch // set only by an observed provider
}

func newChunkReader[C any](ctx context.Context, ch <-chan chunkItem[C], closeFn func(), isOutput func(C) bool) *chunkReader[C] {
	if ctx == nil {
		ctx = context.Background()
	}
	return &chunkReader[C]{ctx: ctx, ch: ch, closeFn: closeFn, isOutput: isOutput}
}

// sequenceReader reads a caller's sequence of chunks: the sequence runs in a goroutine of its own and hands over
// one item at a time, so it never runs ahead of the consumer. Its yield returns false once the stream is closed or
// ctx is done, and after an error. Close waits for the sequence to return, as the stop function of iter.Pull2 does.
func sequenceReader[C any](ctx context.Context, seq iter.Seq2[C, error], isOutput func(C) bool) *chunkReader[C] {
	if ctx == nil {
		ctx = context.Background()
	}
	ch := make(chan chunkItem[C])
	stop := make(chan struct{})
	returned := make(chan struct{})
	// Written by the goroutine before it closes returned, read by Close after it: a panic of the sequence that no
	// Next or All has raised again yet is raised by Close, as iter.Pull2's stop does.
	var panicked any
	var delivered bool
	go func() {
		defer close(returned)
		defer close(ch)
		defer func() {
			if p := recover(); p != nil {
				panicked = p
				select {
				case ch <- chunkItem[C]{panicked: p}:
					delivered = true
				case <-stop:
				case <-ctx.Done():
				}
			}
		}()
		for chunk, err := range seq {
			select {
			case ch <- chunkItem[C]{chunk: chunk, err: err}:
			case <-stop:
				return
			case <-ctx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()
	return newChunkReader(ctx, ch, func() {
		close(stop)
		<-returned
		if panicked != nil && !delivered {
			panic(panicked)
		}
	}, isOutput)
}

// noStream is the error of every method of a stream that was not made by its constructor.
func noStream(name string) *LlmProviderError {
	return NewConfigurationError(fmt.Sprintf("%s has no chunks to read: make it with New%s", name, name))
}

// failedSeq is the sequence of a stream that was not made by its constructor: the one error.
func failedSeq[C any](err error) iter.Seq2[C, error] {
	return func(yield func(C, error) bool) {
		var none C
		yield(none, err)
	}
}

// observe reports the stream's call to call's observer: once, when it ends, fails, or is closed early.
func (s *chunkReader[C]) observe(call *observedCall) {
	s.watch = &streamWatch{call: call}
}

// receive takes the next item, biased towards the caller's cancellation: once the caller's context is done, it
// returns cancelled instead of a chunk already buffered or another error (spec §1.7). After the end it stays ended.
// A close while it waits cuts the answer off, which is not its end: that is cancelled too.
func (s *chunkReader[C]) receive() (chunkItem[C], bool) {
	if s.done || s.closed.Load() {
		return chunkItem[C]{}, false
	}
	item, ok := s.take()
	if s.stated != nil {
		s.stated(item.usage)
	}
	if s.done && s.settle != nil {
		s.settle(item.err)
	}
	return item, ok
}

// take is receive for a stream that has not ended; it sets done at what ends it.
func (s *chunkReader[C]) take() (chunkItem[C], bool) {
	cancelled := chunkItem[C]{err: NewCancelledError()}
	if s.ctx.Err() != nil {
		s.done = true
		return cancelled, true
	}
	select {
	case item, ok := <-s.ch:
		if item.panicked != nil {
			s.done = true
			panic(item.panicked)
		}
		s.done = !ok || item.err != nil
		if s.ctx.Err() != nil || s.closed.Load() {
			s.done = true
			return cancelled, true
		}
		return item, ok
	case <-s.ctx.Done():
		s.done = true
		return cancelled, true
	}
}

func (s *chunkReader[C]) next() (C, bool, error) {
	var none C
	item, ok := s.receive()
	if !ok {
		s.ended(CallOutcomeOK, nil)
		return none, false, nil
	}
	if item.err != nil {
		s.failed(item.err)
		return none, false, item.err
	}
	s.sawChunk(item.chunk)
	return item.chunk, true, nil
}

func (s *chunkReader[C]) sawChunk(chunk C) {
	if s.watch != nil {
		s.watch.saw(s.isOutput(chunk))
	}
}

// ended reports the end of an observed stream's call; the first report wins, so a Close() after the
// stream ended does not turn it into an abandoned one. Once closed, only close reports.
func (s *chunkReader[C]) ended(outcome CallOutcome, err error) {
	if s.watch != nil && (outcome == CallOutcomeAbandoned || !s.closed.Load()) {
		s.watch.finish(outcome, err)
	}
}

// failed tears the stream down and then reports the error that ended its call (spec §6.5).
func (s *chunkReader[C]) failed(err error) {
	closed := s.closed.Load()
	s.teardown()
	if s.watch != nil && !closed {
		s.watch.finish(CallOutcomeError, err)
	}
}

func (s *chunkReader[C]) all() iter.Seq2[C, error] {
	return func(yield func(C, error) bool) {
		defer func() { _ = s.close() }()
		for {
			item, ok := s.receive()
			if !ok {
				break
			}
			if item.err != nil {
				s.failed(item.err)
				var none C
				yield(none, item.err)
				return
			}
			s.sawChunk(item.chunk)
			if !yield(item.chunk, nil) {
				return
			}
		}
		s.ended(CallOutcomeOK, nil)
	}
}

func (s *chunkReader[C]) close() error {
	s.teardown()
	s.ended(CallOutcomeAbandoned, nil)
	return nil
}

func (s *chunkReader[C]) teardown() {
	s.closeOnce.Do(func() {
		s.closed.Store(true)
		if s.closeFn != nil {
			s.closeFn()
		}
	})
}

// ChunkStream is a typed streaming iterator with Close() and range-over-func support. The library's providers
// make it, and a provider of your own makes it with NewChunkStream. A ChunkStream that neither made, such as the
// zero value, fails every call with configuration.
type ChunkStream struct {
	r *chunkReader[StreamingChunk]
}

// NewChunkStream makes the ChunkStream of a provider of your own from chunks, such as a test double's fixed list
// or another stream's All with its chunks changed. The stream reads it as it reads the library's own:
//
//   - chunks runs in a goroutine of its own and hands over one chunk at a time, when the consumer asks for it;
//   - an error ends the stream after the chunks before it, and the end of chunks ends it cleanly;
//   - once ctx is done, Next gives cancelled instead of a chunk, and yield returns false;
//   - Close makes yield return false and waits for chunks to return, as the stop function of iter.Pull2 does;
//   - a panic in chunks is raised again by the Next or All that waits for the chunk, or else by Close, as
//     iter.Pull2 does.
//
// So chunks returns when yield returns false, and a wait of its own ends when ctx is done. Read the stream to its
// end or Close it: until then, or until ctx is done, the goroutine running chunks waits. A nil chunks gives a
// stream that fails every call with configuration.
func NewChunkStream(ctx context.Context, chunks iter.Seq2[StreamingChunk, error]) *ChunkStream {
	if chunks == nil {
		return &ChunkStream{}
	}
	return &ChunkStream{r: sequenceReader(ctx, chunks, isOutputChunk)}
}

// Next pulls the next StreamingChunk from the stream.
// Returns (nil, false, nil) on clean EOF, or (nil, false, err) on stream error.
func (s *ChunkStream) Next() (StreamingChunk, bool, error) {
	if s == nil || s.r == nil {
		return nil, false, noStream("ChunkStream")
	}
	return s.r.next()
}

// All returns an iter.Seq2[StreamingChunk, error] suitable for Go range-over-func iteration.
func (s *ChunkStream) All() iter.Seq2[StreamingChunk, error] {
	if s == nil || s.r == nil {
		return failedSeq[StreamingChunk](noStream("ChunkStream"))
	}
	return s.r.all()
}

// Close promptly terminates the underlying stream and releases resources.
func (s *ChunkStream) Close() error {
	if s == nil || s.r == nil {
		return noStream("ChunkStream")
	}
	return s.r.close()
}

// Provider is the connection to one provider instance: its profile, its credential and the egress (spec §2.5).
// Apart from ListModels it makes no call of its own. Each kind of call goes through a call interface it gives out,
// which shares its credential, limiter, retry policy, timeouts and observer, and has no Close of its own: closing
// the provider ends it. A false second value means the provider does not offer that kind of call.
//
// Every wire adapter implements Provider, and so can a provider of your own, such as a test double: it embeds
// NoCalls and defines beside it the call interfaces it has, such as Chat.
type Provider interface {
	io.Closer
	Name() string
	Kind() ProviderKind
	AuthMode() ProviderAuthMode
	// ListModels performs live model discovery (spec §7.1).
	ListModels(ctx context.Context) ([]ModelInfo, error)
	// Chat returns the provider's chat (spec §2.5), or false when it has none.
	Chat() (Chat, bool)
	// Embedder returns the provider's embeddings (spec §7.2), or false when it has none.
	Embedder() (Embedder, bool)
	// Transcriber returns the provider's speech to text (spec §7.3), or false when it has none.
	Transcriber() (Transcriber, bool)
	// ImageGenerator returns the provider's image models (spec §7.4), or false when it has none.
	ImageGenerator() (ImageGenerator, bool)
	// SpeechGenerator returns the provider's text to speech (spec §7.5), or false when it has none.
	SpeechGenerator() (SpeechGenerator, bool)
	// Decider returns the provider's decisions (spec §7.6): system_one, openrouter and openai give them
	// out; false when it has none.
	Decider() (Decider, bool)
}

// Chat sends a conversation and returns the model's answer, with the provider's credential, limiter, retry
// policy and observer (spec §2.5). Provider.Chat gives it out; closing the provider ends it. A chat of your own
// returns from DispatchStream a stream made with NewChunkStream.
type Chat interface {
	// Capabilities is what the adapter can send, the same for every model. It says nothing about a model.
	Capabilities() ChatCapabilitySet
	// MinOutputTokens is the smallest MaxTokens a request may ask for.
	MinOutputTokens() uint32
	// Dispatch sends one unary request and returns the typed response.
	Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error)
	// DispatchStream opens a streaming request and yields typed chunks.
	DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error)
}

// NoCalls is embedded in a caller's own Provider: it has none of the call interfaces, and the provider defines
// beside it the ones it has.
type NoCalls struct{}

// Chat reports that the provider has none.
func (NoCalls) Chat() (Chat, bool) { return nil, false }

// Embedder reports that the provider has none.
func (NoCalls) Embedder() (Embedder, bool) { return nil, false }

// Transcriber reports that the provider has none.
func (NoCalls) Transcriber() (Transcriber, bool) { return nil, false }

// ImageGenerator reports that the provider has none.
func (NoCalls) ImageGenerator() (ImageGenerator, bool) { return nil, false }

// SpeechGenerator reports that the provider has none.
func (NoCalls) SpeechGenerator() (SpeechGenerator, bool) { return nil, false }

// Decider reports that the provider has none.
func (NoCalls) Decider() (Decider, bool) { return nil, false }

// PreflightCheck runs the normative pre-flight guards in exact spec §2.5 order before any HTTP call, for a
// request to chat, which a provider of kind with a credential of authMode gave out. Step 2, the closed
// provider, is each adapter's own; the Go-only refusal of values outside the closed types runs last.
func PreflightCheck(ctx context.Context, chat Chat, kind ProviderKind, authMode ProviderAuthMode, req LlmRequest, streaming bool) error {
	if ctx != nil && ctx.Err() != nil {
		return NewCancelledError()
	}
	if kind == ProviderKindSystemOne {
		return NewConfigurationError("a system_one provider has no chat")
	}
	if err := preflightModelAndBudget(chat, req); err != nil {
		return err
	}
	if err := preflightToolDefinitions(req); err != nil {
		return err
	}
	if err := preflightCapabilities(chat, kind, authMode, req, streaming); err != nil {
		return err
	}
	if err := preflightSamplingAndReasoning(kind, req); err != nil {
		return err
	}
	if err := preflightReasoningBlocks(req); err != nil {
		return err
	}
	if err := preflightMessages(kind, authMode, req); err != nil {
		return err
	}
	if err := preflightProviderTools(kind, authMode, req); err != nil {
		return err
	}
	if err := preflightStrictTools(kind, req); err != nil {
		return err
	}
	if err := checkComputerUse(kind, req); err != nil {
		return err
	}
	if err := checkResultData(kind, req); err != nil {
		return err
	}
	return refuseNonValueVariants(req)
}

// preflightModelAndBudget refuses a blank model or a max_tokens below the chat's minimum (spec §2.5,
// step 3).
func preflightModelAndBudget(chat Chat, req LlmRequest) error {
	if strings.TrimSpace(req.Model) == "" {
		return NewConfigurationError("request.model must not be empty")
	}
	minOut := chat.MinOutputTokens()
	if req.MaxTokens < minOut {
		return NewConfigurationError(fmt.Sprintf(
			"request.max_tokens (%d) is below min_output_tokens (%d)",
			req.MaxTokens, minOut,
		))
	}
	return preflightCounts(req)
}

// outsideCount says whether n is no count of 1 or more that every language can hold (spec §2.4).
func outsideCount(n uint32) bool { return n < 1 || n > maxCount }

// preflightCounts refuses an integer above the largest every language can hold (spec §2.5, step 3).
func preflightCounts(req LlmRequest) error {
	type count struct {
		field string
		value *uint32
	}
	counts := []count{{"max_tokens", &req.MaxTokens}, {"sampling.top_k", req.Sampling.TopK}}
	for _, tool := range req.ProviderTools {
		switch t := tool.(type) {
		case WebSearchTool:
			counts = append(counts, count{"max_uses", t.MaxUses})
		case WebFetchTool:
			counts = append(counts, count{"max_uses", t.MaxUses}, count{"max_content_tokens", t.MaxContentTokens})
		case FileSearchTool:
			counts = append(counts, count{"max_results", t.MaxResults})
		case CodeExecutionTool, MCPTool, ToolSearchTool:
		}
	}
	for _, c := range counts {
		if c.value != nil && *c.value > maxCount {
			return NewConfigurationError(fmt.Sprintf("request %s must not be above %d", c.field, maxCount))
		}
	}
	return preflightCitations(req.Messages)
}

// preflightCitations refuses a citation with a number above the largest every language can hold.
func preflightCitations(messages []Message) error {
	for _, message := range messages {
		for _, block := range message.Content {
			if text, ok := block.(TextBlock); ok && slices.ContainsFunc(text.Citations, hasTooLargeNumber) {
				return NewConfigurationError(fmt.Sprintf(
					"the page, start and end of a citation must not be above %d", uint64(maxInteger)))
			}
		}
	}
	return nil
}

func hasTooLargeNumber(c Citation) bool {
	return slices.ContainsFunc([]*uint64{c.Page, c.Start, c.End}, func(n *uint64) bool {
		return n != nil && *n > maxInteger
	})
}

// preflightToolDefinitions refuses a blank or repeated tool name, and two provider tools of one kind
// (spec §2.5, step 4).
func preflightToolDefinitions(req LlmRequest) error {
	seenTools := make(map[string]struct{}, len(req.Tools))
	for _, tool := range req.Tools {
		if strings.TrimSpace(tool.Name) == "" {
			return NewConfigurationError("tool name must not be empty")
		}
		if _, dup := seenTools[tool.Name]; dup {
			return NewConfigurationError(fmt.Sprintf("duplicate tool name %q", tool.Name))
		}
		seenTools[tool.Name] = struct{}{}
	}
	seenKinds := make(map[ChatCapability]struct{}, len(req.ProviderTools))
	for _, tool := range req.ProviderTools {
		// Go-only, and here because every later step reads the tool.
		if tool == nil || isPointerVariant(tool) {
			return NewConfigurationError("request.provider_tools must be ProviderTool values, not nil or pointers")
		}
		kind := providerToolCapability(tool)
		if _, dup := seenKinds[kind]; dup {
			return NewConfigurationError("each kind of provider tool may be given once")
		}
		seenKinds[kind] = struct{}{}
	}
	return nil
}

// preflightCapabilities refuses what the request asks of a capability the chat lacks, or that the wire of
// kind has no form for (spec §2.5, step 5).
func preflightCapabilities(
	chat Chat, kind ProviderKind, authMode ProviderAuthMode, req LlmRequest, streaming bool,
) error {
	caps := chat.Capabilities()
	type need struct {
		capability  ChatCapability
		asked       bool
		hasWireForm bool
	}
	_, isSchema := req.ResponseFormat.(ResponseFormatJSONSchema)
	needs := []need{
		{CapabilityToolUse, len(req.Tools) > 0, true},
		{CapabilityStructuredOutputs, isSchema, true},
		{CapabilityStreaming, streaming, true},
		{CapabilityPromptCaching, req.PromptCaching, true},
	}
	for _, tool := range req.ProviderTools {
		needs = append(needs, need{providerToolCapability(tool), true, hasWireForm(kind, authMode, tool)})
	}
	needs = append(needs,
		need{CapabilityComputerUse, req.ComputerUse != nil, hasComputerUse(kind)},
		need{CapabilityMultipleOpeningSystemMessages, openingSystemMessages(req.Messages) > 1, true},
		need{CapabilityLaterSystemMessage, hasLaterSystemMessage(req.Messages), takesLaterSystemMessage(kind)},
	)
	for _, n := range needs {
		if n.asked && !(n.hasWireForm && caps.Has(n.capability)) {
			return NewCapabilityUnsupportedError(n.capability)
		}
	}
	return nil
}

// openingSystemMessages is how many system messages stand before the first user or assistant message (spec §2.4).
func openingSystemMessages(messages []Message) int {
	count := 0
	for count < len(messages) && messages[count].Role == RoleSystem {
		count++
	}
	return count
}

// hasLaterSystemMessage reports whether a system message stands after the first user or assistant message
// (spec §2.4).
func hasLaterSystemMessage(messages []Message) bool {
	conversation := false
	for _, message := range messages {
		if message.Role != RoleSystem {
			conversation = true
		} else if conversation {
			return true
		}
	}
	return false
}

// takesLaterSystemMessage reports whether the provider's wire has a form for a later system message, whatever
// the caller's capabilities say. Gemini's contents has only the roles user and model.
func takesLaterSystemMessage(kind ProviderKind) bool {
	switch kind {
	case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindOpenRouter, ProviderKindAnthropic:
		return true
	case ProviderKindGemini, ProviderKindSystemOne:
		return false
	}
	return false
}

// preflightSamplingAndReasoning refuses a sampling value that is not finite, top_k on OpenAI, any
// sampling value on Anthropic and reasoning none on Gemini (spec §2.5, steps 6 and 7).
func preflightSamplingAndReasoning(kind ProviderKind, req LlmRequest) error {
	if v := req.Sampling.Temperature; v != nil && (math.IsNaN(*v) || math.IsInf(*v, 0)) {
		return NewConfigurationError("sampling.temperature must be a finite number")
	}
	if v := req.Sampling.TopP; v != nil && (math.IsNaN(*v) || math.IsInf(*v, 0)) {
		return NewConfigurationError("sampling.top_p must be a finite number")
	}
	switch kind {
	case ProviderKindOpenAI:
		if req.Sampling.TopK != nil {
			return NewConfigurationError("sampling.top_k is not supported by OpenAI")
		}
	case ProviderKindGemini:
		if req.Reasoning != nil && *req.Reasoning == ReasoningNone {
			return NewConfigurationError("reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
		}
	case ProviderKindAnthropic:
		if req.Sampling != (Sampling{}) {
			return NewConfigurationError("Anthropic's API has no temperature, top_p or top_k")
		}
	case ProviderKindOpenAICompatible, ProviderKindOpenRouter, ProviderKindSystemOne:
	}
	return nil
}

// preflightReasoningBlocks refuses a signed or encrypted thinking block that does not say who can read it
// (spec §2.5, step 7).
func preflightReasoningBlocks(req LlmRequest) error {
	for _, msg := range req.Messages {
		for _, block := range msg.Content {
			b, ok := block.(ThinkingBlock)
			if !ok || b.Provider != "" {
				continue
			}
			if (b.Signature != nil && *b.Signature != "") || (b.Encrypted != nil && *b.Encrypted != "") {
				return NewConfigurationError("a thinking block with a signature or encrypted value needs its provider")
			}
		}
	}
	return nil
}

// preflightMessages refuses an empty conversation, a block in a message of the wrong role, and an image or a
// document of any message that the provider cannot be sent (spec §2.5, step 8).
func preflightMessages(kind ProviderKind, authMode ProviderAuthMode, req LlmRequest) error {
	if len(req.Messages) == 0 {
		return NewConfigurationError("request.messages must not be empty")
	}
	for _, msg := range req.Messages {
		for _, block := range msg.Content {
			if err := checkBlockRole(msg.Role, block); err != nil {
				return err
			}
			if err := checkMedia(kind, authMode, msg.Role, block); err != nil {
				return err
			}
		}
	}
	return nil
}

// checkBlockRole refuses a block in a message of the wrong role (spec §2.5, step 8). What a system message holds is
// checked when the request is built, and an image or a document by checkMedia.
func checkBlockRole(role Role, block ContentBlock) error {
	switch block.(type) {
	case ToolResultBlock:
		if role == RoleAssistant {
			return NewConfigurationError("a tool_result block belongs in a user message")
		}
	case ToolUseBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
		if role == RoleUser {
			return NewConfigurationError(
				"tool_use, thinking, redacted_thinking and provider_tool blocks belong in assistant messages")
		}
	case TextBlock, ImageBlock, DocumentBlock:
	}
	return nil
}

// preflightProviderTools refuses a provider tool whose options the provider cannot be sent, and a
// deferred tool that nothing could load (spec §2.5, step 9).
func preflightProviderTools(kind ProviderKind, authMode ProviderAuthMode, req LlmRequest) error {
	for _, tool := range req.ProviderTools {
		if err := checkProviderTool(kind, authMode, req, tool); err != nil {
			return err
		}
	}
	return checkDeferred(req)
}

// preflightStrictTools refuses a strict tool on Gemini, which has no such field (spec §2.5, step 10).
func preflightStrictTools(kind ProviderKind, req LlmRequest) error {
	if kind != ProviderKindGemini {
		return nil
	}
	for _, tool := range req.Tools {
		if tool.Strict != nil && *tool.Strict {
			return NewConfigurationError("gemini has no strict tools: leave ToolDefinition.Strict unset")
		}
	}
	return nil
}

// providerToolCapability is the capability a chat must advertise to take tool.
func providerToolCapability(tool ProviderTool) ChatCapability {
	switch tool.(type) {
	case WebSearchTool:
		return CapabilityWebSearch
	case WebFetchTool:
		return CapabilityWebFetch
	case CodeExecutionTool:
		return CapabilityCodeExecution
	case FileSearchTool:
		return CapabilityFileSearch
	case MCPTool:
		return CapabilityMCP
	case ToolSearchTool:
		return CapabilityToolSearch
	}
	return ""
}

// hasWireForm reports whether the provider's wire has a form for the tool (spec §7), whatever the
// caller's capabilities say.
func hasWireForm(kind ProviderKind, authMode ProviderAuthMode, tool ProviderTool) bool {
	switch tool.(type) {
	case WebSearchTool:
		switch kind {
		case ProviderKindOpenAI, ProviderKindGemini, ProviderKindAnthropic, ProviderKindOpenRouter:
			return true
		case ProviderKindOpenAICompatible, ProviderKindSystemOne:
			return false
		}
	case WebFetchTool:
		switch kind {
		case ProviderKindGemini, ProviderKindAnthropic, ProviderKindOpenRouter:
			return true
		case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindSystemOne:
			return false
		}
	case CodeExecutionTool:
		switch kind {
		case ProviderKindOpenAI, ProviderKindGemini, ProviderKindAnthropic:
			return true
		case ProviderKindOpenRouter, ProviderKindOpenAICompatible, ProviderKindSystemOne:
			return false
		}
	case FileSearchTool:
		switch kind {
		case ProviderKindOpenAI, ProviderKindGemini:
			return true
		case ProviderKindAnthropic, ProviderKindOpenRouter, ProviderKindOpenAICompatible, ProviderKindSystemOne:
			return false
		}
	case MCPTool:
		switch kind {
		case ProviderKindOpenAI, ProviderKindAnthropic:
			return true
		case ProviderKindGemini:
			// Vertex AI has no MCP servers in generateContent.
			return authMode != AuthModeGCPADC
		case ProviderKindOpenRouter, ProviderKindOpenAICompatible, ProviderKindSystemOne:
			return false
		}
	case ToolSearchTool:
		switch kind {
		case ProviderKindOpenAI, ProviderKindAnthropic:
			return true
		case ProviderKindGemini, ProviderKindOpenRouter, ProviderKindOpenAICompatible, ProviderKindSystemOne:
			return false
		}
	}
	return false
}

// checkProviderTool refuses a provider tool whose options this provider cannot be sent (spec §2.5,
// step 9).
func checkProviderTool(kind ProviderKind, authMode ProviderAuthMode, req LlmRequest, tool ProviderTool) error {
	if _, none := req.ToolChoice.(ToolChoiceNone); none && kind == ProviderKindGemini {
		return NewConfigurationError("Gemini uses a provider tool even when tool_choice is none; leave the tool out")
	}
	switch t := tool.(type) {
	case WebSearchTool:
		return checkWebSearch(kind, authMode, req, t)
	case WebFetchTool:
		return checkWebTool(kind, t.AllowedDomains, t.BlockedDomains, nil, t.MaxUses != nil || t.MaxContentTokens != nil)
	case CodeExecutionTool:
		if t.Container != nil && *t.Container == "" {
			return NewConfigurationError("code_execution.container must not be empty")
		}
		if t.Container != nil && kind == ProviderKindGemini {
			return NewConfigurationError("Gemini's code execution takes no container")
		}
	case FileSearchTool:
		return checkFileSearch(kind, t)
	case MCPTool:
		return checkMCP(kind, t)
	case ToolSearchTool:
	}
	return nil
}

func checkWebSearch(kind ProviderKind, authMode ProviderAuthMode, req LlmRequest, tool WebSearchTool) error {
	if tool.TimeRange != nil && (kind != ProviderKindGemini || authMode == AuthModeGCPADC) {
		return NewConfigurationError("only the Gemini API's web search takes a time_range")
	}
	if kind == ProviderKindOpenAI && tool.MaxUses != nil && len(req.ProviderTools) > 1 {
		return NewConfigurationError("OpenAI counts the calls of all its tools together; leave max_uses out beside another provider tool")
	}
	return checkWebTool(kind, tool.AllowedDomains, tool.BlockedDomains, tool.UserLocation, tool.MaxUses != nil)
}

// checkDeferred refuses a deferred tool or MCP server without a tool search to load it (spec §2.5,
// step 9).
func checkDeferred(req LlmRequest) error {
	deferred := false
	for _, tool := range req.Tools {
		deferred = deferred || isTrue(tool.DeferLoading)
	}
	searched := false
	for _, tool := range req.ProviderTools {
		switch t := tool.(type) {
		case MCPTool:
			for _, server := range t.Servers {
				deferred = deferred || isTrue(server.DeferLoading)
			}
		case ToolSearchTool:
			searched = true
		case WebSearchTool, WebFetchTool, CodeExecutionTool, FileSearchTool:
		}
	}
	if deferred && !searched {
		return NewConfigurationError("a tool or MCP server with defer_loading needs a tool_search provider tool to load it")
	}
	return nil
}

// isTrue reports whether flag is set and true.
func isTrue(flag *bool) bool {
	return flag != nil && *flag
}

func checkMCP(kind ProviderKind, tool MCPTool) error {
	if len(tool.Servers) == 0 {
		return NewConfigurationError("mcp needs at least one server")
	}
	names := make(map[string]struct{}, len(tool.Servers))
	for _, server := range tool.Servers {
		if strings.TrimSpace(server.Name) == "" {
			return NewConfigurationError("an MCP server's name must not be empty")
		}
		if _, dup := names[server.Name]; dup {
			return NewConfigurationError(fmt.Sprintf("two MCP servers are named %q", server.Name))
		}
		names[server.Name] = struct{}{}
		if err := checkMCPServerAccess(kind, server); err != nil {
			return err
		}
	}
	return nil
}

// checkMCPServerAccess refuses an MCP server's url, allowed_tools or authorization that the provider
// cannot be sent (spec §2.5, step 9).
func checkMCPServerAccess(kind ProviderKind, server MCPServer) error {
	if !isHTTPSURL(server.URL) {
		return NewConfigurationError(fmt.Sprintf("MCP server %q needs an https:// URL with a host", server.Name))
	}
	if server.AllowedTools != nil {
		if !namesEachOnce(server.AllowedTools) {
			return NewConfigurationError(fmt.Sprintf(
				"allowed_tools of MCP server %q must name each tool once, and at least one", server.Name))
		}
		if kind == ProviderKindGemini {
			return NewConfigurationError("Gemini has no field for an MCP server's allowed tools")
		}
	}
	if auth := server.Authorization; auth != nil && (auth.AuthMode() != AuthModeOAuthBearer || auth.IsClosed()) {
		return NewConfigurationError(fmt.Sprintf(
			"the authorization of MCP server %q must be an oauth_bearer credential that is not closed", server.Name))
	}
	return nil
}

// namesEachOnce reports whether names holds at least one name, none empty and none twice.
func namesEachOnce(names []string) bool {
	seen := make(map[string]struct{}, len(names))
	for _, name := range names {
		if _, dup := seen[name]; dup || name == "" {
			return false
		}
		seen[name] = struct{}{}
	}
	return len(names) > 0
}

// isHTTPSURL reports whether url is https:// (the scheme in any ASCII case) and a non-empty
// authority, which ends at the first /, ? or #, with no whitespace or control character anywhere
// (spec §2.5, step 9).
func isHTTPSURL(url string) bool {
	if strings.IndexFunc(url, func(r rune) bool { return unicode.IsSpace(r) || unicode.IsControl(r) }) >= 0 {
		return false
	}
	scheme, rest, found := strings.Cut(url, "://")
	if !found || len(scheme) != len("https") {
		return false
	}
	for i := range len(scheme) {
		b := scheme[i]
		if b >= 'A' && b <= 'Z' {
			b += 'a' - 'A'
		}
		if b != "https"[i] {
			return false
		}
	}
	authority := rest
	if end := strings.IndexAny(rest, "/?#"); end >= 0 {
		authority = rest[:end]
	}
	return authority != ""
}

func checkFileSearch(kind ProviderKind, tool FileSearchTool) error {
	if len(tool.Stores) == 0 || slices.Contains(tool.Stores, "") {
		return NewConfigurationError("file_search needs at least one store, and none may be empty")
	}
	if isPointerVariant(tool.Filter) {
		return NewConfigurationError("file_search.filter must be a FileFilter value, not a pointer")
	}
	switch tool.Filter.(type) {
	case FileFilterExpression:
		if kind == ProviderKindOpenAI {
			return NewConfigurationError("OpenAI's file_search.filter is a JSON object")
		}
	case FileFilterObject:
		if kind == ProviderKindGemini {
			return NewConfigurationError("Gemini's file_search.filter is a string")
		}
	}
	return nil
}

func checkWebTool(kind ProviderKind, allowed, blocked []string, location *UserLocation, hasLimit bool) error {
	if allowed != nil && blocked != nil {
		return NewConfigurationError("a provider tool takes allowed_domains or blocked_domains, not both")
	}
	if (allowed != nil && len(allowed) == 0) || (blocked != nil && len(blocked) == 0) {
		return NewConfigurationError("a provider tool's domain list must not be empty")
	}
	if location != nil && *location == (UserLocation{}) {
		return NewConfigurationError("user_location needs at least one field")
	}
	switch kind {
	case ProviderKindGemini:
		if hasLimit || location != nil || allowed != nil || blocked != nil {
			return NewConfigurationError("Gemini's web search takes only a time_range, and its web fetch no option")
		}
	case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindOpenRouter, ProviderKindAnthropic,
		ProviderKindSystemOne:
	}
	return nil
}

// imageMediaType matches an image media type: image/ and a subtype in RFC 6838's characters.
var imageMediaType = regexp.MustCompile(`^image/[A-Za-z0-9!#$&^_.+-]+$`)

// checkMedia refuses an image or a document that no provider of this kind can be sent (spec §2.5,
// step 8).
func checkMedia(kind ProviderKind, authMode ProviderAuthMode, role Role, block ContentBlock) error {
	switch b := block.(type) {
	case ImageBlock:
		return checkMediaImage(authMode, role, b)
	case DocumentBlock:
		return checkMediaDocument(kind, role, b)
	case ToolResultBlock:
		for _, item := range b.Media {
			if err := checkResultMedia(kind, item, b.IsError); err != nil {
				return err
			}
			if err := checkMedia(kind, authMode, role, item); err != nil {
				return err
			}
		}
	case TextBlock, ToolUseBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
	}
	return nil
}

// checkImageType refuses the media type of an image's data that is not an image type (spec §2.5, step 8): the rule
// every image keeps, in a chat, an image request and the state of a decision.
func checkImageType(mediaType string) error {
	if !imageMediaType.MatchString(mediaType) {
		return NewConfigurationError("an image must have an image media type, such as image/png")
	}
	return nil
}

// checkMediaImage refuses an image outside a user message, of a media type that is not an image,
// or by URL through Agent Platform (spec §2.5, step 8).
func checkMediaImage(authMode ProviderAuthMode, role Role, image ImageBlock) error {
	if role != RoleUser {
		return errMediaOutsideUser()
	}
	switch s := image.Source.(type) {
	case Base64Source:
		return checkImageType(s.MediaType)
	case URLSource:
		if authMode == AuthModeGCPADC {
			return NewConfigurationError("Agent Platform needs the media type of an image by URL; send the image as base64 data")
		}
	}
	return nil
}

// checkMediaDocument refuses a document outside a user message, that is not a PDF, or by URL to Chat
// Completions (spec §2.5, step 8).
func checkMediaDocument(kind ProviderKind, role Role, document DocumentBlock) error {
	if role != RoleUser {
		return errMediaOutsideUser()
	}
	switch s := document.Source.(type) {
	case Base64Source:
		if s.MediaType != "application/pdf" {
			return NewConfigurationError("a document must have the media type application/pdf")
		}
	case URLSource:
		if kind == ProviderKindOpenAICompatible {
			return NewConfigurationError("Chat Completions takes a PDF only as base64 data, not by URL")
		}
	}
	return nil
}

// checkResultMedia refuses media that a tool result cannot carry to a provider of this kind (spec
// §2.5, step 8).
func checkResultMedia(kind ProviderKind, media MediaBlock, isError bool) error {
	switch kind {
	case ProviderKindOpenAICompatible:
		return NewConfigurationError("Chat Completions takes only text in a tool result; send the file in a user message")
	case ProviderKindOpenRouter:
		if _, document := media.(DocumentBlock); document {
			return NewConfigurationError("not every provider behind OpenRouter reads a document in a tool result; send it in a user message")
		}
	case ProviderKindAnthropic:
		if isError {
			return NewConfigurationError("Anthropic takes only text in an error result")
		}
	case ProviderKindOpenAI, ProviderKindGemini, ProviderKindSystemOne:
	}
	return nil
}

func errMediaOutsideUser() error {
	return NewConfigurationError("image and document blocks belong in user messages")
}

// visit identifies a map, slice or pointer that wellFormedText has entered.
type visit struct {
	typ    reflect.Type
	ptr    uintptr
	length int
}

// credentialPointer is the type wellFormedText does not enter.
var credentialPointer = reflect.TypeFor[*ProviderCredential]()

// rawJSON is the byte slice wellFormedText reads as JSON text.
var rawJSON = reflect.TypeFor[json.RawMessage]()

// errProviderClosed is the configuration error for any operation on a closed provider (spec §2.5, step 2).
const errProviderClosed = "provider has been closed"

// errNotWellFormed is the configuration error for text that is not well-formed Unicode.
const errNotWellFormed = "request is not encodable: a string is not well-formed Unicode"

// wellFormedText reports whether every string reachable from v is valid UTF-8 (spec §7,
// "Well-formed text"): encoding/json would send each invalid byte as U+FFFD without a word. Every
// string of a request goes through here, in one pass as the request is built for an attempt; byte slices are
// opaque values, not text, but for json.RawMessage, which is JSON text. It reads values only, never through Interface, so unexported fields
// are read too. seen holds the maps, slices and pointers already entered, so that a value that
// contains itself ends the walk; encoding/json then reports the cycle. A credential, such as an MCP
// server's authorization, is not entered: it holds a secret, not text of the request, its token is
// printable ASCII from the start, and the caller may close it while the call runs.
func wellFormedText(v reflect.Value, seen map[visit]bool) bool {
	if v.Kind() == reflect.Pointer && v.Type() == credentialPointer {
		return true
	}
	if skipsWellFormedWalk(v, seen) {
		return true
	}
	switch v.Kind() {
	case reflect.String:
		return utf8.ValidString(v.String())
	case reflect.Pointer, reflect.Interface:
		return v.IsNil() || wellFormedText(v.Elem(), seen)
	case reflect.Slice, reflect.Array:
		return wellFormedElements(v, seen)
	case reflect.Map:
		return wellFormedEntries(v, seen)
	case reflect.Struct:
		for i := range v.NumField() {
			if !wellFormedText(v.Field(i), seen) {
				return false
			}
		}
		return true
	default:
		// Numbers, booleans and the invalid zero Value hold no text.
		return true
	}
}

// skipsWellFormedWalk reports whether wellFormedText has nothing to read in v: a nil map, slice or
// pointer, or one it has entered before. It records every other map, slice and pointer in seen.
func skipsWellFormedWalk(v reflect.Value, seen map[visit]bool) bool {
	if kind := v.Kind(); kind != reflect.Map && kind != reflect.Slice && kind != reflect.Pointer {
		return false
	}
	if v.IsNil() {
		return true
	}
	at := visit{typ: v.Type(), ptr: v.Pointer()}
	if v.Kind() == reflect.Slice {
		at.length = v.Len()
	}
	if seen[at] {
		return true
	}
	seen[at] = true
	return false
}

// wellFormedElements reports whether every element of the slice or array v is well-formed text; a
// byte slice is an opaque value, not text, and a json.RawMessage is JSON text.
func wellFormedElements(v reflect.Value, seen map[visit]bool) bool {
	if v.Type() == rawJSON {
		return rawJSONWellFormed(v.Bytes())
	}
	if v.Type().Elem().Kind() == reflect.Uint8 {
		return true
	}
	for i := range v.Len() {
		if !wellFormedText(v.Index(i), seen) {
			return false
		}
	}
	return true
}

// wellFormedEntries reports whether every key and value of the map v is well-formed text.
func wellFormedEntries(v reflect.Value, seen map[visit]bool) bool {
	iter := v.MapRange()
	for iter.Next() {
		if !wellFormedText(iter.Key(), seen) || !wellFormedText(iter.Value(), seen) {
			return false
		}
	}
	return true
}

// refuseNonValueVariants fails closed on request values that satisfy a closed type but that no
// adapter matches. The sum types (ToolChoice, ResponseFormat, ContentBlock, MediaSource) are matched as values, so
// &ToolChoiceNone{} would satisfy ToolChoice, match no case, and be silently ignored. Role,
// ReasoningEffort and ComputerEnvironment are string types, so a Go literal can hold a value outside their vocabulary that
// an adapter would drop or send as another value. Go-only, so it runs after the normative guards and
// changes none of their order.
func refuseNonValueVariants(req LlmRequest) error {
	if req.Reasoning != nil && !req.Reasoning.IsValid() {
		return NewConfigurationError("request.reasoning must be a ReasoningEffort of the closed vocabulary")
	}
	if req.ComputerUse != nil && !req.ComputerUse.Environment.IsValid() {
		return NewConfigurationError("request.computer_use.environment must be a ComputerEnvironment of the closed vocabulary")
	}
	if isPointerVariant(req.ToolChoice) {
		return NewConfigurationError("request.tool_choice must be a ToolChoice value, not a pointer")
	}
	if isPointerVariant(req.ResponseFormat) {
		return NewConfigurationError("request.response_format must be a ResponseFormat value, not a pointer")
	}
	for _, msg := range req.Messages {
		if !msg.Role.IsValid() {
			return NewConfigurationError("message role must be system, user or assistant")
		}
		for _, block := range msg.Content {
			if err := refuseNonValueBlock(block); err != nil {
				return err
			}
		}
	}
	return nil
}

// refuseNonValueBlock fails closed on a content block, its media source or the media of a tool result
// that is nil or a pointer.
func refuseNonValueBlock(block ContentBlock) error {
	if block == nil || isPointerVariant(block) {
		return NewConfigurationError("message content must be ContentBlock values, not nil or pointers")
	}
	if err := checkMediaValue(block); err != nil {
		return err
	}
	result, ok := block.(ToolResultBlock)
	if !ok {
		return nil
	}
	for _, item := range result.Media {
		if item == nil || isPointerVariant(item) {
			return NewConfigurationError("the media of a tool result must be MediaBlock values, not nil or pointers")
		}
		if err := checkMediaValue(item); err != nil {
			return err
		}
	}
	return nil
}

func checkMediaValue(block ContentBlock) error {
	if source, isMedia := mediaSourceOf(block); isMedia {
		return checkSourceValue(source)
	}
	return nil
}

// checkSourceValue fails closed on a media source that is nil or a pointer.
func checkSourceValue(source MediaSource) error {
	if source == nil || isPointerVariant(source) {
		return NewConfigurationError("an image or document source must be a MediaSource value, not nil or a pointer")
	}
	return nil
}

func mediaSourceOf(block ContentBlock) (MediaSource, bool) {
	switch b := block.(type) {
	case ImageBlock:
		return b.Source, true
	case DocumentBlock:
		return b.Source, true
	case TextBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
	}
	return nil, false
}

func isPointerVariant(v any) bool {
	return v != nil && reflect.TypeOf(v).Kind() == reflect.Pointer
}

// CollectStream drains stream through the normative StreamAggregator and returns the finalized
// LlmResponse (spec §4.3). It calls StreamAggregator.Push(chunk) before invoking onChunk(chunk),
// skips onChunk when nil or when Push fails, always closes stream on return or panic, and maps
// AggregatorError values to LlmProviderError (ErrKindParse).
func CollectStream(stream *ChunkStream, onChunk func(StreamingChunk)) (*LlmResponse, error) {
	if stream == nil {
		return nil, NewConfigurationError("stream must not be nil")
	}
	defer func() { _ = stream.Close() }()

	agg := NewStreamAggregator()
	for {
		chunk, ok, err := stream.Next()
		if err != nil {
			return nil, err
		}
		if !ok {
			break
		}
		if err := agg.Push(chunk); err != nil {
			var ae *AggregatorError
			if errors.As(err, &ae) {
				return nil, ae.ToProviderError()
			}
			return nil, NewParseError(err.Error())
		}
		if onChunk != nil {
			onChunk(chunk)
		}
	}
	resp, err := agg.Finalize()
	if err != nil {
		var ae *AggregatorError
		if errors.As(err, &ae) {
			return nil, ae.ToProviderError()
		}
		return nil, NewParseError(err.Error())
	}
	return resp, nil
}

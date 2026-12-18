package llmclient

import (
	"context"
	"errors"
	"fmt"
	"io"
	"iter"
	"math"
	"reflect"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	DefaultConnectTimeout      = 30 * time.Second
	DefaultUnaryDeadline       = 120 * time.Second
	DefaultAwaitingResponse    = 600 * time.Second
	DefaultStreamIdle          = 600 * time.Second
	DefaultRetryBackoffBase    = 500 * time.Millisecond
	DefaultRetryBackoffCeiling = 8 * time.Second
	DefaultMaxRetryAfter       = 60 * time.Second
	MaxRateLimitRetries        = 6
	MaxModelListPages          = 20
)

// ClientOptions configures timeouts, retry budgets, and optional provider settings.
type ClientOptions struct {
	ConnectTimeout                time.Duration
	UnaryDeadline                 time.Duration
	AwaitingResponse              time.Duration
	StreamIdle                    time.Duration
	RetryBackoffBase              time.Duration
	RetryBackoffBaseSet           bool
	RetryBackoffCeiling           time.Duration
	MaxRetryAfter                 time.Duration
	MaxRateLimitRetries           int
	MaxRateLimitRetriesSet        bool
	CapabilitiesOverride          CapabilitySet
	OpenRouterReferer             *string
	OpenRouterTitle               *string
	OpenRouterProviderPreferences any
	// Observer, when set, receives every HTTP attempt and the end of every call (spec §6.5).
	Observer LlmObserver
}

// DefaultClientOptions returns a ClientOptions populated with normative defaults.
func DefaultClientOptions() ClientOptions {
	return ClientOptions{
		ConnectTimeout:         DefaultConnectTimeout,
		UnaryDeadline:          DefaultUnaryDeadline,
		AwaitingResponse:       DefaultAwaitingResponse,
		StreamIdle:             DefaultStreamIdle,
		RetryBackoffBase:       DefaultRetryBackoffBase,
		RetryBackoffBaseSet:    true,
		RetryBackoffCeiling:    DefaultRetryBackoffCeiling,
		MaxRetryAfter:          DefaultMaxRetryAfter,
		MaxRateLimitRetries:    MaxRateLimitRetries,
		MaxRateLimitRetriesSet: true,
	}
}

// validate refuses unusable options before any provider or network exists (spec §6.1). In Go the zero
// value of a duration or of MaxRateLimitRetries means "use the default" (see withDefaults), so only
// negative values are refused; referer and title must be non-blank single-line printable ASCII.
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
		{"RetryBackoffBase", o.RetryBackoffBase},
		{"RetryBackoffCeiling", o.RetryBackoffCeiling},
		{"MaxRetryAfter", o.MaxRetryAfter},
	} {
		if d.value < 0 {
			return NewConfigurationError("ClientOptions." + d.name + " must not be negative")
		}
	}
	if o.MaxRateLimitRetries < 0 {
		return NewConfigurationError("ClientOptions.MaxRateLimitRetries must not be negative")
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
		v := *h.value
		blank := strings.TrimSpace(v) == ""
		bad := false
		for i := 0; i < len(v); i++ {
			if v[i] < 0x20 || v[i] >= 0x7f {
				bad = true
				break
			}
		}
		if blank || bad {
			return NewConfigurationError("ClientOptions." + h.name + " must be non-blank single-line printable ASCII")
		}
	}
	return nil
}

func (o ClientOptions) withDefaults() ClientOptions {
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
	if !o.RetryBackoffBaseSet && o.RetryBackoffBase == 0 {
		o.RetryBackoffBase = DefaultRetryBackoffBase
	}
	if o.RetryBackoffCeiling <= 0 {
		o.RetryBackoffCeiling = DefaultRetryBackoffCeiling
	}
	if o.MaxRetryAfter <= 0 {
		o.MaxRetryAfter = DefaultMaxRetryAfter
	}
	if !o.MaxRateLimitRetriesSet && o.MaxRateLimitRetries == 0 {
		o.MaxRateLimitRetries = MaxRateLimitRetries
	}
	return o
}

type streamItem struct {
	chunk StreamingChunk
	err   error
}

// ChunkStream is a typed streaming iterator with Close() and range-over-func support.
type ChunkStream struct {
	ctx       context.Context // the caller's: once done, nothing but cancelled is delivered
	done      bool            // the stream ended (EOF, an error or cancelled)
	ch        <-chan streamItem
	closeOnce sync.Once
	closeFn   func()
	watch     *streamWatch // set only by an observed provider
}

func newChunkStream(ctx context.Context, ch <-chan streamItem, closeFn func()) *ChunkStream {
	if ctx == nil {
		ctx = context.Background()
	}
	return &ChunkStream{
		ctx:     ctx,
		ch:      ch,
		closeFn: closeFn,
	}
}

// receive takes the next item, biased towards the caller's cancellation: once the caller's context is done, it
// returns cancelled instead of a chunk already buffered or another error (spec §1.7). After the end it stays ended.
func (s *ChunkStream) receive() (streamItem, bool) {
	if s.done {
		return streamItem{}, false
	}
	cancelled := streamItem{err: NewCancelledError()}
	if s.ctx.Err() != nil {
		s.done = true
		return cancelled, true
	}
	select {
	case item, ok := <-s.ch:
		s.done = !ok || item.err != nil
		if s.ctx.Err() != nil {
			s.done = true
			return cancelled, true
		}
		return item, ok
	case <-s.ctx.Done():
		s.done = true
		return cancelled, true
	}
}

// Next pulls the next StreamingChunk from the stream.
// Returns (nil, false, nil) on clean EOF, or (nil, false, err) on stream error.
func (s *ChunkStream) Next() (StreamingChunk, bool, error) {
	item, ok := s.receive()
	if !ok {
		s.ended(CallOutcomeOK, nil)
		return nil, false, nil
	}
	if item.err != nil {
		s.ended(CallOutcomeError, item.err)
		_ = s.Close()
		return nil, false, item.err
	}
	s.sawChunk(item.chunk)
	return item.chunk, true, nil
}

func (s *ChunkStream) sawChunk(chunk StreamingChunk) {
	if s.watch != nil {
		s.watch.chunk(chunk)
	}
}

// ended reports the end of an observed stream's call; the first report wins, so a Close() after the
// stream ended does not turn it into an abandoned one.
func (s *ChunkStream) ended(outcome CallOutcome, err error) {
	if s.watch != nil {
		s.watch.finish(outcome, err)
	}
}

// All returns an iter.Seq2[StreamingChunk, error] suitable for Go range-over-func iteration.
func (s *ChunkStream) All() iter.Seq2[StreamingChunk, error] {
	return func(yield func(StreamingChunk, error) bool) {
		defer func() { _ = s.Close() }()
		for {
			item, ok := s.receive()
			if !ok {
				break
			}
			if item.err != nil {
				s.ended(CallOutcomeError, item.err)
				yield(nil, item.err)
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

// Close promptly terminates the underlying stream and releases resources.
func (s *ChunkStream) Close() error {
	s.closeOnce.Do(func() {
		if s.closeFn != nil {
			s.closeFn()
		}
	})
	s.ended(CallOutcomeAbandoned, nil)
	return nil
}

// LlmProvider is the uniform provider boundary implemented by all wire adapters and test doubles.
type LlmProvider interface {
	io.Closer
	Name() string
	Kind() ProviderKind
	AuthMode() ProviderAuthMode
	Capabilities() CapabilitySet
	CapabilitiesFor(model string) CapabilitySet
	MinOutputTokens() uint32
	Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error)
	DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error)
	ListModels(ctx context.Context) ([]ModelInfo, error)
}

// PreflightCheck runs the normative pre-flight guards in exact spec §2.5 order before any HTTP call.
func PreflightCheck(ctx context.Context, provider LlmProvider, req LlmRequest, streaming bool) error {
	if ctx != nil && ctx.Err() != nil {
		return NewCancelledError()
	}
	if strings.TrimSpace(req.Model) == "" {
		return NewConfigurationError("request.model must not be empty")
	}
	minOut := provider.MinOutputTokens()
	if req.MaxTokens < minOut {
		return NewConfigurationError(fmt.Sprintf(
			"request.max_tokens (%d) is below min_output_tokens (%d) for provider %q",
			req.MaxTokens, minOut, provider.Name(),
		))
	}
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
	caps := provider.CapabilitiesFor(req.Model)
	if len(req.Tools) > 0 && !caps.Has(CapabilityToolUse) {
		return NewCapabilityUnsupportedError(CapabilityToolUse)
	}
	if _, isSchema := req.ResponseFormat.(ResponseFormatJSONSchema); isSchema && !caps.Has(CapabilityStructuredOutputs) {
		return NewCapabilityUnsupportedError(CapabilityStructuredOutputs)
	}
	if streaming && !caps.Has(CapabilityStreaming) {
		return NewCapabilityUnsupportedError(CapabilityStreaming)
	}
	if req.PromptCaching && !caps.Has(CapabilityPromptCaching) {
		return NewCapabilityUnsupportedError(CapabilityPromptCaching)
	}
	if js, isSchema := req.ResponseFormat.(ResponseFormatJSONSchema); isSchema {
		if v := ValidateDialect(js.Schema); v != nil {
			return NewConfigurationError(fmt.Sprintf(
				"response_format schema violation at %q: %s",
				v.Path, v.Reason,
			))
		}
	}
	if v := req.Sampling.Temperature; v != nil && (math.IsNaN(*v) || math.IsInf(*v, 0)) {
		return NewConfigurationError("sampling.temperature must be a finite number")
	}
	if v := req.Sampling.TopP; v != nil && (math.IsNaN(*v) || math.IsInf(*v, 0)) {
		return NewConfigurationError("sampling.top_p must be a finite number")
	}
	switch provider.Kind() {
	case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindOpenRouter:
		if req.Sampling.TopK != nil {
			return NewConfigurationError("sampling.top_k is not supported by OpenAI-family providers")
		}
	case ProviderKindGemini:
		if req.Reasoning != nil && *req.Reasoning == ReasoningNone {
			return NewConfigurationError("reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
		}
	case ProviderKindAnthropic:
	}
	if err := refuseNonValueVariants(req); err != nil {
		return err
	}
	if !wellFormedText(reflect.ValueOf(req)) {
		return NewConfigurationError(errNotWellFormed)
	}
	return nil
}

// errNotWellFormed is the configuration error for text that is not well-formed Unicode.
const errNotWellFormed = "request is not encodable: a string is not well-formed Unicode"

// wellFormedText reports whether every string reachable from v is valid UTF-8 (spec §7,
// "Well-formed text"): encoding/json would send each invalid byte as U+FFFD without a word. Every
// string of a request goes through here, in one pass before any network call; byte slices are
// opaque values, not text. It reads values only, never through Interface, so unexported fields
// are read too.
func wellFormedText(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.String:
		return utf8.ValidString(v.String())
	case reflect.Pointer, reflect.Interface:
		return v.IsNil() || wellFormedText(v.Elem())
	case reflect.Slice, reflect.Array:
		if v.Type().Elem().Kind() == reflect.Uint8 {
			return true
		}
		for i := range v.Len() {
			if !wellFormedText(v.Index(i)) {
				return false
			}
		}
		return true
	case reflect.Map:
		iter := v.MapRange()
		for iter.Next() {
			if !wellFormedText(iter.Key()) || !wellFormedText(iter.Value()) {
				return false
			}
		}
		return true
	case reflect.Struct:
		for i := range v.NumField() {
			if !wellFormedText(v.Field(i)) {
				return false
			}
		}
		return true
	default:
		// Numbers, booleans and the invalid zero Value hold no text.
		return true
	}
}

// refuseNonValueVariants fails closed on request values that satisfy a closed type but that no
// adapter matches. The sum types (ToolChoice, ResponseFormat, ContentBlock) are matched as values, so
// &ToolChoiceNone{} would satisfy ToolChoice, match no case, and be silently ignored. Role and
// ReasoningEffort are string types, so a Go literal can hold a value outside their vocabulary that
// an adapter would drop or send as another value. Go-only, so it runs after the normative guards and
// changes none of their order.
func refuseNonValueVariants(req LlmRequest) error {
	if req.Reasoning != nil && !req.Reasoning.IsValid() {
		return NewConfigurationError("request.reasoning must be a ReasoningEffort of the closed vocabulary")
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
			if block == nil || isPointerVariant(block) {
				return NewConfigurationError("message content must be ContentBlock values, not nil or pointers")
			}
		}
	}
	return nil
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

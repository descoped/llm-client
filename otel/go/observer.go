// Package llmclientotel reports the calls of github.com/descoped/llm-client/go as OpenTelemetry spans and metrics. The
// names and rules are in otel/README.md of the repository.
package llmclientotel

import (
	"context"
	"maps"
	"time"

	llmclient "github.com/descoped/llm-client/go"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/trace"
)

const (
	// Version is the version of this module, reported as the version of its instrumentation scope.
	Version = "0.5.0"

	scopeName = "github.com/descoped/llm-client/otel/go"
	schemaURL = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev"
	own       = "io.descoped.llm_client."

	// unitToken is the unit of every token count; attrErrorType names the error kind of a failed call.
	unitToken     = "{token}"
	attrErrorType = "error.type"
)

// The buckets the conventions give the two metrics of embeddings.
var (
	embeddingsBuckets = []float64{0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92}
	tokenBuckets      = []float64{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864}
)

// The buckets of the GenAI conventions stop at a minute; ours go on to the client's ten.
var (
	genAIBuckets = []float64{0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60}
	ownBuckets   = append(genAIBuckets[:len(genAIBuckets):len(genAIBuckets)], 120, 300, 600)
)

// Options configures an [Observer]. The zero value uses the application's global providers.
type Options struct {
	// TracerProvider is the application's global one when nil.
	TracerProvider trace.TracerProvider
	// MeterProvider is the application's global one when nil.
	MeterProvider metric.MeterProvider
	// ProviderNames gives the gen_ai.provider.name of a profile by its ID, for an endpoint the kind alone does not name,
	// such as {"laptop": "ollama"}.
	ProviderNames map[string]string
}

// Observer is an [llmclient.LlmObserver] that reports every call as a span and as metrics. One instance serves any
// number of providers and concurrent calls.
type Observer struct {
	providerNames      map[string]string
	tracer             trace.Tracer
	duration           metric.Float64Histogram
	firstChunk         metric.Float64Histogram
	inputTokens        metric.Int64Counter
	outputTokens       metric.Int64Counter
	cachedTokens       metric.Int64Counter
	cacheWriteTokens   metric.Int64Counter
	webSearches        metric.Int64Counter
	audio              metric.Float64Counter
	embeddingsDuration metric.Float64Histogram
	embeddingsTokens   metric.Int64Histogram
	attemptDuration    metric.Float64Histogram
	retryDelay         metric.Float64Histogram
	limiterWait        metric.Float64Histogram
}

var _ llmclient.LlmObserver = (*Observer)(nil)

// NewObserver creates an observer. It fails when the meter provider refuses an instrument.
func NewObserver(options Options) (*Observer, error) {
	if options.TracerProvider == nil {
		options.TracerProvider = otel.GetTracerProvider()
	}
	if options.MeterProvider == nil {
		options.MeterProvider = otel.GetMeterProvider()
	}
	o := &Observer{
		providerNames: maps.Clone(options.ProviderNames),
		tracer: options.TracerProvider.Tracer(scopeName,
			trace.WithInstrumentationVersion(Version), trace.WithSchemaURL(schemaURL)),
	}
	meter := options.MeterProvider.Meter(scopeName,
		metric.WithInstrumentationVersion(Version), metric.WithSchemaURL(schemaURL))

	for _, h := range []struct {
		target      *metric.Float64Histogram
		name        string
		buckets     []float64
		description string
	}{
		{&o.duration, "gen_ai.client.inference.duration", genAIBuckets,
			"Duration of a call, retries and the whole stream included."},
		{&o.firstChunk, "gen_ai.client.inference.time_to_first_chunk", genAIBuckets,
			"Time from the start of a streaming call to its first output."},
		{&o.embeddingsDuration, "gen_ai.client.embeddings.duration", embeddingsBuckets,
			"Duration of an embeddings call, retries included."},
		{&o.attemptDuration, own + "attempt.duration", ownBuckets,
			"Duration of one HTTP attempt, until the response head or the failure."},
		{&o.retryDelay, own + "retry.delay", ownBuckets,
			"Wait before the next attempt, when an attempt is retried."},
		{&o.limiterWait, own + "limiter.wait", ownBuckets,
			"Time an attempt waited for the limiter."},
	} {
		var err error
		if *h.target, err = meter.Float64Histogram(h.name, metric.WithUnit("s"),
			metric.WithDescription(h.description), metric.WithExplicitBucketBoundaries(h.buckets...)); err != nil {
			return nil, err
		}
	}
	for _, c := range []struct {
		target                  *metric.Int64Counter
		name, unit, description string
	}{
		{&o.inputTokens, "gen_ai.client.inference.usage.input_tokens", unitToken,
			"Input tokens used, cached tokens included."},
		{&o.outputTokens, "gen_ai.client.inference.usage.output_tokens", unitToken,
			"Output tokens used, reasoning tokens included."},
		{&o.cachedTokens, "gen_ai.client.inference.usage.cache_read.input_tokens", unitToken,
			"Input tokens served from the provider's cache."},
		{&o.cacheWriteTokens, "gen_ai.client.inference.usage.cache_write.input_tokens", unitToken,
			"Input tokens written to the provider's cache."},
		{&o.webSearches, own + "web_searches", "{search}",
			"Web searches the provider ran."},
	} {
		var err error
		if *c.target, err = meter.Int64Counter(c.name, metric.WithUnit(c.unit),
			metric.WithDescription(c.description)); err != nil {
			return nil, err
		}
	}
	var err error
	if o.audio, err = meter.Float64Counter(own+"transcription.audio", metric.WithUnit("s"),
		metric.WithDescription("Length of the recordings transcribed.")); err != nil {
		return nil, err
	}
	if o.embeddingsTokens, err = meter.Int64Histogram("gen_ai.client.embeddings.operation.input_tokens",
		metric.WithUnit(unitToken), metric.WithDescription("Input tokens of an embeddings call."),
		metric.WithExplicitBucketBoundaries(tokenBuckets...)); err != nil {
		return nil, err
	}
	return o, nil
}

// OnAttemptEnd records the attempt's duration, its retry delay and its wait for the limiter.
func (o *Observer) OnAttemptEnd(ctx context.Context, event llmclient.AttemptEndEvent) {
	attributes := o.common(event.Operation, event.Provider, event.ProviderKind, event.Model)
	answered := attributes
	if event.HTTPStatus != nil {
		answered = with(attributes, attribute.Int("http.response.status_code", *event.HTTPStatus))
	}
	o.attemptDuration.Record(ctx, seconds(event.DurationMs), metric.WithAttributes(answered...))
	if event.Retry != nil {
		o.retryDelay.Record(ctx, seconds(event.Retry.DelayMs), metric.WithAttributes(
			with(attributes, attribute.String(own+"retry.source", string(event.Retry.Source)))...))
	}
	if event.QueuedMs != nil {
		o.limiterWait.Record(ctx, seconds(*event.QueuedMs), metric.WithAttributes(attributes...))
	}
}

// OnCallEnd makes the call's span and records its duration and tokens.
func (o *Observer) OnCallEnd(ctx context.Context, event llmclient.CallEndEvent) {
	end := time.Now()
	attributes := o.common(event.Operation, event.Provider, event.ProviderKind, event.Model)
	o.span(ctx, event, attributes, end)
	switch event.Operation {
	case llmclient.OperationDispatch, llmclient.OperationDispatchStream, llmclient.OperationTranscribe,
		llmclient.OperationGenerateImage, llmclient.OperationGenerateSpeech, llmclient.OperationGenerateSpeechStream,
		llmclient.OperationDecide:
		o.measure(ctx, event, attributes)
	case llmclient.OperationEmbed:
		o.measureEmbeddings(ctx, event, attributes)
	case llmclient.OperationListModels:
	}
}

func (o *Observer) common(operation llmclient.Operation, profile string, kind llmclient.ProviderKind,
	model string) []attribute.KeyValue {
	provider, named := o.providerNames[profile]
	if !named {
		provider = providerName(profile, kind)
	}
	attributes := []attribute.KeyValue{
		attribute.String("gen_ai.operation.name", operationName(operation, kind)),
		attribute.String("gen_ai.provider.name", provider),
		attribute.String(own+"profile", profile),
	}
	if model != "" {
		attributes = append(attributes, attribute.String("gen_ai.request.model", model))
	}
	return attributes
}

func (o *Observer) span(ctx context.Context, event llmclient.CallEndEvent, common []attribute.KeyValue,
	end time.Time) {
	attributes := with(common,
		attribute.String(own+"outcome", string(event.Outcome)),
		attribute.Int(own+"attempts", event.Attempts))
	if event.Operation == llmclient.OperationDispatchStream {
		attributes = append(attributes, attribute.Bool("gen_ai.request.stream", true))
	}
	if event.TTFTMs != nil {
		attributes = append(attributes,
			attribute.Float64("gen_ai.response.time_to_first_chunk", seconds(*event.TTFTMs)))
	}
	if event.Usage != nil {
		attributes = append(attributes, usageAttributes(event.Usage)...)
	}
	if event.AudioSeconds != nil {
		attributes = append(attributes, attribute.Float64(own+"audio_seconds", *event.AudioSeconds))
	}
	if event.ErrorKind != "" {
		attributes = append(attributes, attribute.String(attrErrorType, string(event.ErrorKind)))
	}
	if event.TimeoutPhase != "" {
		attributes = append(attributes, attribute.String(own+"timeout_phase", string(event.TimeoutPhase)))
	}
	name := operationName(event.Operation, event.ProviderKind)
	if event.Model != "" {
		name += " " + event.Model
	}
	_, span := o.tracer.Start(ctx, name,
		trace.WithSpanKind(trace.SpanKindClient),
		trace.WithTimestamp(end.Add(-time.Duration(event.DurationMs)*time.Millisecond)),
		trace.WithAttributes(attributes...))
	if event.Outcome == llmclient.CallOutcomeError {
		span.SetStatus(codes.Error, "")
	}
	span.End(trace.WithTimestamp(end))
}

// usageAttributes is the token counts of a call, without those its provider did not give.
func usageAttributes(usage *llmclient.TokenUsage) []attribute.KeyValue {
	var attributes []attribute.KeyValue
	if usage.InputTokens != nil {
		attributes = append(attributes, attribute.Int64("gen_ai.usage.input_tokens", int64(*usage.InputTokens)))
	}
	if usage.OutputTokens != nil {
		attributes = append(attributes, attribute.Int64("gen_ai.usage.output_tokens", int64(*usage.OutputTokens)))
	}
	// The conventions want these two only above 0.
	if usage.CachedTokens != nil && *usage.CachedTokens > 0 {
		attributes = append(attributes,
			attribute.Int64("gen_ai.usage.cache_read.input_tokens", int64(*usage.CachedTokens)))
	}
	if usage.CacheWriteTokens != nil && *usage.CacheWriteTokens > 0 {
		attributes = append(attributes,
			attribute.Int64("gen_ai.usage.cache_write.input_tokens", int64(*usage.CacheWriteTokens)))
	}
	return attributes
}

func (o *Observer) measureEmbeddings(ctx context.Context, event llmclient.CallEndEvent,
	attributes []attribute.KeyValue) {
	if event.ErrorKind != "" {
		attributes = with(attributes, attribute.String(attrErrorType, string(event.ErrorKind)))
	}
	var tokens int64
	if event.Usage != nil && event.Usage.InputTokens != nil {
		tokens = int64(*event.Usage.InputTokens)
	}
	o.embeddingsDuration.Record(ctx, seconds(event.DurationMs), metric.WithAttributes(attributes...))
	o.embeddingsTokens.Record(ctx, tokens, metric.WithAttributes(attributes...))
}

func (o *Observer) measure(ctx context.Context, event llmclient.CallEndEvent, attributes []attribute.KeyValue) {
	ended := attributes
	if event.ErrorKind != "" {
		ended = with(attributes, attribute.String(attrErrorType, string(event.ErrorKind)))
	}
	o.duration.Record(ctx, seconds(event.DurationMs), metric.WithAttributes(ended...))
	if event.TTFTMs != nil {
		o.firstChunk.Record(ctx, seconds(*event.TTFTMs), metric.WithAttributes(attributes...))
	}
	if event.AudioSeconds != nil && *event.AudioSeconds > 0 {
		o.audio.Add(ctx, *event.AudioSeconds, metric.WithAttributes(attributes...))
	}
	if event.Usage == nil {
		return
	}
	// A provider's count may hold image or audio tokens, and the events do not split them.
	tokens := metric.WithAttributes(with(attributes, attribute.String("gen_ai.token.modality", "unknown"))...)
	for _, u := range []struct {
		counter metric.Int64Counter
		count   *uint64
	}{
		{o.inputTokens, event.Usage.InputTokens},
		{o.outputTokens, event.Usage.OutputTokens},
		{o.cachedTokens, event.Usage.CachedTokens},
		{o.cacheWriteTokens, event.Usage.CacheWriteTokens},
	} {
		if u.count != nil && *u.count > 0 {
			u.counter.Add(ctx, int64(*u.count), tokens)
		}
	}
	if searches := event.Usage.WebSearchRequests; searches != nil && *searches > 0 {
		o.webSearches.Add(ctx, int64(*searches), metric.WithAttributes(attributes...))
	}
}

func operationName(operation llmclient.Operation, kind llmclient.ProviderKind) string {
	switch operation {
	case llmclient.OperationDispatch, llmclient.OperationDispatchStream:
		if kind == llmclient.ProviderKindGemini {
			return "generate_content"
		}
		return "chat"
	case llmclient.OperationEmbed:
		return "embeddings"
	case llmclient.OperationTranscribe:
		if kind == llmclient.ProviderKindGemini {
			return "generate_content"
		}
		return "transcription"
	case llmclient.OperationGenerateImage:
		if kind == llmclient.ProviderKindGemini {
			return "generate_content"
		}
		return "image_generation"
	case llmclient.OperationGenerateSpeech, llmclient.OperationGenerateSpeechStream:
		if kind == llmclient.ProviderKindGemini {
			return "generate_content"
		}
		return "speech_generation"
	case llmclient.OperationListModels:
		return "list_models"
	case llmclient.OperationDecide:
		return "decision"
	}
	return string(operation)
}

func providerName(profile string, kind llmclient.ProviderKind) string {
	switch kind {
	case llmclient.ProviderKindOpenAI:
		return "openai"
	case llmclient.ProviderKindOpenAICompatible:
		if profile == "azure-openai" {
			return "azure.ai.openai"
		}
		return "openai_compatible"
	case llmclient.ProviderKindGemini:
		if profile == "gemini-vertex" {
			return "gcp.vertex_ai"
		}
		return "gcp.gemini"
	case llmclient.ProviderKindAnthropic:
		return "anthropic"
	case llmclient.ProviderKindOpenRouter:
		return "openrouter"
	case llmclient.ProviderKindSystemOne:
		return "system_one"
	}
	return string(kind)
}

func seconds(ms uint64) float64 {
	return float64(ms) / 1000
}

// with returns a new slice, so that measurements never share a backing array.
func with(attributes []attribute.KeyValue, more ...attribute.KeyValue) []attribute.KeyValue {
	return append(attributes[:len(attributes):len(attributes)], more...)
}

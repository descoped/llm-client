package llmclientotel_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	llmclient "github.com/descoped/llm-client/go"
	llmclientotel "github.com/descoped/llm-client/otel/go"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/metric/noop"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

type event struct {
	AttemptEnd *llmclient.AttemptEndEvent `json:"attempt_end"`
	CallEnd    *llmclient.CallEndEvent    `json:"call_end"`
}

type span struct {
	Name            string         `json:"name"`
	Kind            string         `json:"kind"`
	Status          string         `json:"status"`
	DurationSeconds float64        `json:"duration_seconds"`
	Attributes      map[string]any `json:"attributes"`
}

type measurement struct {
	Name       string         `json:"name"`
	Instrument string         `json:"instrument"`
	Unit       string         `json:"unit"`
	Value      float64        `json:"value"`
	Attributes map[string]any `json:"attributes"`
}

// TestVectors runs otel/vectors.json: observer events in, spans and measurements out.
func TestVectors(t *testing.T) {
	raw, err := os.ReadFile("../vectors.json")
	if err != nil {
		t.Fatal(err)
	}
	var vectors struct {
		Cases []struct {
			ID            string            `json:"id"`
			ProviderNames map[string]string `json:"provider_names"`
			Events        []event           `json:"events"`
			Expected      struct {
				Spans        []span        `json:"spans"`
				Measurements []measurement `json:"measurements"`
			} `json:"expected"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &vectors); err != nil {
		t.Fatal(err)
	}
	if len(vectors.Cases) == 0 {
		t.Fatal("no cases")
	}
	for _, c := range vectors.Cases {
		t.Run(c.ID, func(t *testing.T) {
			exporter := tracetest.NewInMemoryExporter()
			meters := &recordingProvider{log: []measurement{}}
			observer, err := llmclientotel.NewObserver(llmclientotel.Options{
				TracerProvider: sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)),
				MeterProvider:  meters,
				ProviderNames:  c.ProviderNames,
			})
			if err != nil {
				t.Fatal(err)
			}
			replayEvents(t.Context(), observer, c.Events)
			spans := exportedSpans(exporter)
			if !reflect.DeepEqual(spans, c.Expected.Spans) {
				t.Errorf("spans:\n got %v\nwant %v", spans, c.Expected.Spans)
			}
			if !reflect.DeepEqual(meters.log, c.Expected.Measurements) {
				t.Errorf("measurements:\n got %v\nwant %v", meters.log, c.Expected.Measurements)
			}
		})
	}
}

// replayEvents gives the observer a vector's events in order.
func replayEvents(ctx context.Context, observer *llmclientotel.Observer, events []event) {
	for _, e := range events {
		if e.AttemptEnd != nil {
			observer.OnAttemptEnd(ctx, *e.AttemptEnd)
		} else {
			observer.OnCallEnd(ctx, *e.CallEnd)
		}
	}
}

// exportedSpans gives the exporter's spans as vectors.json writes them.
func exportedSpans(exporter *tracetest.InMemoryExporter) []span {
	spans := []span{}
	for _, s := range exporter.GetSpans() {
		spans = append(spans, span{
			Name:            s.Name,
			Kind:            s.SpanKind.String(),
			Status:          strings.ToLower(s.Status.Code.String()),
			DurationSeconds: s.EndTime.Sub(s.StartTime).Seconds(),
			Attributes:      values(s.Attributes),
		})
	}
	return spans
}

// values gives numbers as the JSON decoder does, as float64.
func values(attributes []attribute.KeyValue) map[string]any {
	m := map[string]any{}
	for _, a := range attributes {
		if a.Value.Type() == attribute.INT64 {
			m[string(a.Key)] = float64(a.Value.AsInt64())
		} else {
			m[string(a.Key)] = a.Value.AsInterface()
		}
	}
	return m
}

// recordingProvider keeps every single measurement, in order, where the SDK would add them up.
type recordingProvider struct {
	noop.MeterProvider
	log []measurement
}

func (p *recordingProvider) Meter(string, ...metric.MeterOption) metric.Meter {
	return recordingMeter{provider: p}
}

type recordingMeter struct {
	noop.Meter
	provider *recordingProvider
}

func (m recordingMeter) Float64Histogram(name string, options ...metric.Float64HistogramOption) (metric.Float64Histogram, error) {
	return histogram{provider: m.provider, name: name, unit: metric.NewFloat64HistogramConfig(options...).Unit()}, nil
}

func (m recordingMeter) Int64Histogram(name string, options ...metric.Int64HistogramOption) (metric.Int64Histogram, error) {
	return intHistogram{provider: m.provider, name: name, unit: metric.NewInt64HistogramConfig(options...).Unit()}, nil
}

func (m recordingMeter) Int64Counter(name string, options ...metric.Int64CounterOption) (metric.Int64Counter, error) {
	return counter{provider: m.provider, name: name, unit: metric.NewInt64CounterConfig(options...).Unit()}, nil
}

func (m recordingMeter) Float64Counter(name string, options ...metric.Float64CounterOption) (metric.Float64Counter, error) {
	return floatCounter{provider: m.provider, name: name, unit: metric.NewFloat64CounterConfig(options...).Unit()}, nil
}

type histogram struct {
	noop.Float64Histogram
	provider   *recordingProvider
	name, unit string
}

func (h histogram) Record(_ context.Context, value float64, options ...metric.RecordOption) {
	set := metric.NewRecordConfig(options).Attributes()
	h.provider.log = append(h.provider.log, measurement{h.name, "histogram", h.unit, value, values(set.ToSlice())})
}

type intHistogram struct {
	noop.Int64Histogram
	provider   *recordingProvider
	name, unit string
}

func (h intHistogram) Record(_ context.Context, value int64, options ...metric.RecordOption) {
	set := metric.NewRecordConfig(options).Attributes()
	h.provider.log = append(h.provider.log, measurement{h.name, "histogram", h.unit, float64(value), values(set.ToSlice())})
}

type counter struct {
	noop.Int64Counter
	provider   *recordingProvider
	name, unit string
}

func (c counter) Add(_ context.Context, value int64, options ...metric.AddOption) {
	set := metric.NewAddConfig(options).Attributes()
	c.provider.log = append(c.provider.log, measurement{c.name, "counter", c.unit, float64(value), values(set.ToSlice())})
}

type floatCounter struct {
	noop.Float64Counter
	provider   *recordingProvider
	name, unit string
}

func (c floatCounter) Add(_ context.Context, value float64, options ...metric.AddOption) {
	set := metric.NewAddConfig(options).Attributes()
	c.provider.log = append(c.provider.log, measurement{c.name, "counter", c.unit, value, values(set.ToSlice())})
}

func streamAfterA429(t *testing.T, ctx context.Context, observer llmclient.LlmObserver) string {
	t.Helper()
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if requests++; requests == 1 {
			w.Header().Set("retry-after-ms", "20")
			w.WriteHeader(http.StatusTooManyRequests)
			return
		}
		w.Header().Set("content-type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":7,"completion_tokens":3}}`+"\n\ndata: [DONE]\n\n")
	}))
	defer server.Close()
	provider, err := llmclient.OpenAICompatible(server.URL, "", llmclient.WithClientOptions(llmclient.ClientOptions{Observer: observer}))
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	chat, ok := provider.Chat()
	if !ok {
		t.Fatal("the provider has no chat")
	}
	stream, err := chat.DispatchStream(ctx, llmclient.LlmRequest{
		Model: "m", Messages: []llmclient.Message{llmclient.UserMessage("a secret prompt")}, MaxTokens: 16,
	})
	if err != nil {
		t.Fatal(err)
	}
	reply, err := llmclient.CollectStream(stream, nil)
	if err != nil {
		t.Fatal(err)
	}
	return reply.Text()
}

// TestRealProvider shows what the events alone do not: the span's parent and its length over a retry, and the buckets.
func TestRealProvider(t *testing.T) {
	exporter := tracetest.NewInMemoryExporter()
	tracers := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	reader := sdkmetric.NewManualReader()
	observer, err := llmclientotel.NewObserver(llmclientotel.Options{
		TracerProvider: tracers,
		MeterProvider:  sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)),
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, parent := tracers.Tracer("app").Start(t.Context(), "handle request")
	if text := streamAfterA429(t, ctx, observer); text != "hi" {
		t.Fatalf("got %q", text)
	}
	parent.End()

	spans := exporter.GetSpans()
	if len(spans) != 2 {
		t.Fatalf("got %d spans", len(spans))
	}
	call := spans[0]
	if call.Parent.SpanID() != parent.SpanContext().SpanID() {
		t.Error("the call's span is not a child of the caller's")
	}
	if d := call.EndTime.Sub(call.StartTime); d < 20*time.Millisecond {
		t.Errorf("the span does not cover the retry: %v", d)
	}
	if call.InstrumentationScope.Name != "github.com/descoped/llm-client/otel/go" {
		t.Errorf("scope %q", call.InstrumentationScope.Name)
	}
	if strings.Contains(fmt.Sprint(call), "secret") {
		t.Error("the span holds the prompt")
	}

	var data metricdata.ResourceMetrics
	if err := reader.Collect(t.Context(), &data); err != nil {
		t.Fatal(err)
	}
	last, statuses := histogramBucketsAndStatuses(data)
	if last["io.descoped.llm_client.attempt.duration"] != 600 || last["gen_ai.client.inference.duration"] != 60 {
		t.Errorf("buckets end at %v", last)
	}
	if len(statuses) != 2 || statuses[0]+statuses[1] != 429+200 {
		t.Errorf("statuses %v", statuses)
	}
}

// histogramBucketsAndStatuses gives the last bucket bound of each float histogram, by name, and the HTTP status of
// each of their data points that has one, in order.
func histogramBucketsAndStatuses(data metricdata.ResourceMetrics) (last map[string]float64, statuses []int64) {
	last = map[string]float64{}
	for _, scope := range data.ScopeMetrics {
		for _, m := range scope.Metrics {
			h, ok := m.Data.(metricdata.Histogram[float64])
			if !ok {
				continue
			}
			for _, p := range h.DataPoints {
				last[m.Name] = p.Bounds[len(p.Bounds)-1]
				if status, ok := p.Attributes.Value("http.response.status_code"); ok {
					statuses = append(statuses, status.AsInt64())
				}
			}
		}
	}
	return last, statuses
}

func TestWithoutAnSDKTheCallIsUntouched(t *testing.T) {
	observer, err := llmclientotel.NewObserver(llmclientotel.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if text := streamAfterA429(t, t.Context(), observer); text != "hi" {
		t.Fatalf("got %q", text)
	}
}

// A decide call has a span of its own name and the attempt measurements; its call end has none of the inference
// metrics, which otel/README.md lists for other operations.
func TestDecideHasASpanAndNoInferenceMetrics(t *testing.T) {
	exporter := tracetest.NewInMemoryExporter()
	meters := &recordingProvider{log: []measurement{}}
	observer, err := llmclientotel.NewObserver(llmclientotel.Options{
		TracerProvider: sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)),
		MeterProvider:  meters,
	})
	if err != nil {
		t.Fatal(err)
	}
	status := 200
	observer.OnAttemptEnd(t.Context(), llmclient.AttemptEndEvent{CallID: 1, Operation: llmclient.OperationDecide,
		Provider: "system-one", ProviderKind: llmclient.ProviderKindSystemOne, Model: "laya", Attempt: 1,
		HTTPStatus: &status, DurationMs: 40, SafeHeaders: map[string]string{}})
	observer.OnCallEnd(t.Context(), llmclient.CallEndEvent{CallID: 1, Operation: llmclient.OperationDecide,
		Provider: "system-one", ProviderKind: llmclient.ProviderKindSystemOne, Model: "laya",
		Outcome: llmclient.CallOutcomeOK, DurationMs: 50, Attempts: 1,
		Usage: &llmclient.TokenUsage{InputTokens: 120, OutputTokens: 3}})
	spans := exportedSpans(exporter)
	if len(spans) != 1 || spans[0].Name != "decide laya" ||
		spans[0].Attributes["gen_ai.operation.name"] != "decide" ||
		spans[0].Attributes["gen_ai.provider.name"] != "system_one" ||
		spans[0].Attributes["gen_ai.usage.input_tokens"] != float64(120) {
		t.Fatalf("spans: %v", spans)
	}
	if len(meters.log) != 1 || meters.log[0].Name != "io.descoped.llm_client.attempt.duration" {
		t.Fatalf("measurements: %v", meters.log)
	}
}

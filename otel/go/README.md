# llm-client/otel/go

OpenTelemetry traces and metrics for
[`github.com/descoped/llm-client/go`](https://github.com/descoped/llm-client/blob/main/go/README.md). One observer
reports every call as a span and as metrics: duration, time to first chunk, tokens, retries, rate limits and wait times.

The package depends only on the OpenTelemetry API. Your application configures the SDK and the exporter; without an SDK
the observer is a no-op. Prompts, model output, headers, URLs and credentials are never reported.

```sh
go get github.com/descoped/llm-client/otel/go
```

## Usage

Configure the OpenTelemetry SDK once, create one observer, and pass it to every LLM provider.

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"

	llmclient "github.com/descoped/llm-client/go"
	llmclientotel "github.com/descoped/llm-client/otel/go"
	"go.opentelemetry.io/otel/exporters/otlp/otlpmetric/otlpmetrichttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/trace"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	spans, err := otlptracehttp.New(ctx, otlptracehttp.WithInsecure())
	if err != nil {
		return err
	}
	tracers := trace.NewTracerProvider(trace.WithBatcher(spans))
	defer func() { _ = tracers.Shutdown(ctx) }()
	measurements, err := otlpmetrichttp.New(ctx, otlpmetrichttp.WithInsecure())
	if err != nil {
		return err
	}
	meters := metric.NewMeterProvider(metric.WithReader(metric.NewPeriodicReader(measurements)))
	defer func() { _ = meters.Shutdown(ctx) }()

	observer, err := llmclientotel.NewObserver(llmclientotel.Options{
		TracerProvider: tracers,
		MeterProvider:  meters,
		ProviderNames:  map[string]string{"openai-compatible": "ollama"},
	})
	if err != nil {
		return err
	}
	provider, err := llmclient.OpenAICompatible(os.Getenv("LLM_BASE_URL"), "",
		llmclient.WithClientOptions(llmclient.ClientOptions{Observer: observer}))
	if err != nil {
		return err
	}
	defer provider.Close()
	chat, ok := provider.Chat()
	if !ok {
		return errors.New("the provider has no chat")
	}
	reply, err := chat.Dispatch(ctx, llmclient.LlmRequest{
		Model: "llama3.2:1b", Messages: []llmclient.Message{llmclient.UserMessage("Ping")}, MaxTokens: 32,
	})
	if err != nil {
		return err
	}
	fmt.Println(reply.Text())
	return nil
}
```

The exporters send to `localhost:4318` by default. `OTEL_EXPORTER_OTLP_ENDPOINT` sets another collector endpoint, and
`OTEL_SERVICE_NAME` sets the service name. `WithInsecure` disables TLS for a collector that serves plain HTTP.

`TracerProvider` and `MeterProvider` default to the global providers. `ProviderNames` is optional. It sets
`gen_ai.provider.name` for a profile `id`, for an endpoint whose provider kind does not identify the provider, such as a
local server.

A call's span is a child of the span in the `context.Context` passed to the call.

## Spans and metrics

The [contract for all languages](https://github.com/descoped/llm-client/blob/main/otel/README.md) defines the span and
metric names and the rules for each value. Every measurement carries the profile `id`. If your application creates
profiles dynamically, such as one per customer, drop `io.descoped.llm_client.profile` with an OpenTelemetry view to
limit metric cardinality.

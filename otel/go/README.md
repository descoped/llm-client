# llm-client/otel/go

OpenTelemetry traces and metrics for
[`github.com/descoped/llm-client/go`](https://github.com/descoped/llm-client/blob/main/go/README.md). One observer
reports every call as a span and as metrics: duration, time to the first output, tokens, retries, rate limits and
waiting time.

The package depends on the OpenTelemetry API only. Your application chooses the SDK and where the data goes; without an
SDK the observer does nothing. Prompts, answers, headers, URLs and credentials are never reported.

```sh
go get github.com/descoped/llm-client/otel/go
```

## Use

Set up OpenTelemetry once, make one observer, and pass it to every provider you build.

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

The exporters send to `localhost:4318` unless `OTEL_EXPORTER_OTLP_ENDPOINT` names another collector, and
`OTEL_SERVICE_NAME` names your application. `WithInsecure` is for a collector without TLS.

Leave `TracerProvider` and `MeterProvider` out to use the application's global ones. `ProviderNames` is optional. It
gives the provider name of a profile by its ID, for an endpoint that its kind does not name, such as a local server.

A call's span is a child of the span in the context you pass to the call.

## What is reported

The span and metric names, and the rules for each value, are in the [contract for all
languages](https://github.com/descoped/llm-client/blob/main/otel/README.md). Every measurement carries the profile `id`.
If your application makes profiles on the fly, one per customer for example, drop `io.descoped.llm_client.profile` with
an OpenTelemetry view to keep the number of time series down.
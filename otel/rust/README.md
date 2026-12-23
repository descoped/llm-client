# descoped-llm-client-otel

OpenTelemetry traces and metrics for
[`descoped-llm-client`](https://github.com/descoped/llm-client/blob/main/rust/README.md). One observer reports every
call as a span and as metrics: duration, time to first chunk, tokens, retries, rate limits and wait times.

The package depends only on the OpenTelemetry API. Your application configures the SDK and the exporter; without an SDK
the observer is a no-op. Prompts, model output, headers, URLs and credentials are never reported.

```sh
cargo add descoped-llm-client descoped-llm-client-otel opentelemetry opentelemetry_sdk opentelemetry-otlp
cargo add tokio --features macros,rt-multi-thread
```

## Usage

Set the global tracer and meter providers once, then create one observer and pass it to every LLM provider.

```rust
use descoped_llm_client::{
    CancellationToken, ClientOptions, LlmRequest, Message, openai_compatible_with,
};
use descoped_llm_client_otel::OpenTelemetryObserver;
use opentelemetry::global;
use opentelemetry_otlp::{MetricExporter, SpanExporter};
use opentelemetry_sdk::{metrics::SdkMeterProvider, trace::SdkTracerProvider};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tracers = SdkTracerProvider::builder()
        .with_batch_exporter(SpanExporter::builder().with_http().build()?)
        .build();
    global::set_tracer_provider(tracers.clone());
    let meters = SdkMeterProvider::builder()
        .with_periodic_exporter(MetricExporter::builder().with_http().build()?)
        .build();
    global::set_meter_provider(meters.clone());

    let observer = OpenTelemetryObserver::new().with_provider_name("openai-compatible", "ollama");
    let options = ClientOptions {
        observer: Some(Arc::new(observer)),
        ..ClientOptions::default()
    };
    let provider = openai_compatible_with(std::env::var("LLM_BASE_URL")?, None, options)?;
    let request = LlmRequest::new("llama3.2:1b", vec![Message::user("Ping")], 32);
    let chat = provider.chat().ok_or("the provider has no chat")?;
    let reply = chat.dispatch(request, &CancellationToken::new()).await?;
    println!("{}", reply.text());

    tracers.shutdown()?;
    meters.shutdown()?;
    Ok(())
}
```

The exporters send to `http://localhost:4318` by default. `OTEL_EXPORTER_OTLP_ENDPOINT` sets another collector endpoint,
and `OTEL_SERVICE_NAME` sets the service name.

`with_provider_name` is optional. It sets `gen_ai.provider.name` for a profile `id`, for an endpoint whose provider kind
does not identify the provider, such as a local server. `OpenTelemetryObserver::with_providers` accepts a tracer
provider and a meter provider instead of the global ones.

A call's span is a child of the span in the OpenTelemetry context that is current while the call is polled. Attach a
context to an `async` call with `opentelemetry::trace::FutureExt::with_context`.

## Spans and metrics

The [contract for all languages](https://github.com/descoped/llm-client/blob/main/otel/README.md) defines the span and
metric names and the rules for each value. Every measurement carries the profile `id`. If your application creates
profiles dynamically, such as one per customer, drop `io.descoped.llm_client.profile` with an OpenTelemetry view to
limit metric cardinality.

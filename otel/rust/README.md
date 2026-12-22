# descoped-llm-client-otel

OpenTelemetry traces and metrics for
[`descoped-llm-client`](https://github.com/descoped/llm-client/blob/main/rust/README.md). One observer reports every
call as a span and as metrics: duration, time to the first output, tokens, retries, rate limits and waiting time.

The package depends on the OpenTelemetry API only. Your application chooses the SDK and where the data goes; without an
SDK the observer does nothing. Prompts, answers, headers, URLs and credentials are never reported.

Not on crates.io yet: until its first release there, build it from this folder of the
[repository](https://github.com/descoped/llm-client/tree/main/otel/rust). The command below is for the published
package.

```sh
cargo add descoped-llm-client descoped-llm-client-otel opentelemetry opentelemetry_sdk opentelemetry-otlp
cargo add tokio --features macros,rt-multi-thread
```

## Use

Set the global providers once, make one observer after that, and pass it to every provider you build.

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

The exporters send to `http://localhost:4318` unless `OTEL_EXPORTER_OTLP_ENDPOINT` names another collector, and
`OTEL_SERVICE_NAME` names your application.

`with_provider_name` is optional. It gives the provider name of a profile by its `id`, for an endpoint that its kind
does not name, such as a local server. `OpenTelemetryObserver::with_providers` takes a tracer and a meter provider in
place of the global ones.

A call's span is a child of the OpenTelemetry context that is current while the call is polled. Around an `async` call,
attach it with `opentelemetry::trace::FutureExt::with_context`.

## What is reported

The span and metric names, and the rules for each value, are in the [contract for all
languages](https://github.com/descoped/llm-client/blob/main/otel/README.md). Every measurement carries the profile `id`.
If your application makes profiles on the fly, one per customer for example, drop `io.descoped.llm_client.profile` with
an OpenTelemetry view to keep the number of time series down.
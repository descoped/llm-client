# descoped-llm-client-otel

OpenTelemetry traces and metrics for
[`descoped-llm-client`](https://github.com/descoped/llm-client/blob/main/python/README.md). One observer reports every
call as a span and as metrics: duration, time to first chunk, tokens, retries, rate limits and wait times.

The package depends only on the OpenTelemetry API. Your application configures the SDK and the exporter; without an SDK
the observer is a no-op. Prompts, model output, headers, URLs and credentials are never reported.

```sh
uv add descoped-llm-client-otel opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
```

## Usage

Configure the OpenTelemetry SDK once, create one observer, and pass it to every LLM provider.

```python
import asyncio
import os

from descoped_llm_client import ClientOptions, LlmRequest, Message, openai_compatible
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from descoped_llm_client_otel import OpenTelemetryObserver


async def main() -> None:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(tracer_provider)
    meter_provider = MeterProvider([PeriodicExportingMetricReader(OTLPMetricExporter())])
    metrics.set_meter_provider(meter_provider)

    observer = OpenTelemetryObserver(provider_names={"openai-compatible": "ollama"})
    options = ClientOptions(observer=observer)
    async with openai_compatible(os.environ["LLM_BASE_URL"], options=options) as provider:
        chat = provider.chat()
        if chat is None:
            raise RuntimeError("the provider has no chat")
        request = LlmRequest(model="llama3.2:1b", messages=[Message.user("Ping")], max_tokens=32)
        print((await chat.dispatch(request)).text)

    tracer_provider.shutdown()
    meter_provider.shutdown()


asyncio.run(main())
```

The exporters send to `http://localhost:4318` by default. `OTEL_EXPORTER_OTLP_ENDPOINT` sets another collector endpoint,
and `OTEL_SERVICE_NAME` sets the service name.

`provider_names` is optional. It sets `gen_ai.provider.name` for a profile `id`, for an endpoint whose provider kind
does not identify the provider, such as a local server. `tracer_provider` and `meter_provider` override the global
providers.

## Spans and metrics

The [contract for all languages](https://github.com/descoped/llm-client/blob/main/otel/README.md) defines the span and
metric names and the rules for each value. Every measurement carries the profile `id`. If your application creates
profiles dynamically, such as one per customer, drop `io.descoped.llm_client.profile` with an OpenTelemetry view to
limit metric cardinality.

# descoped-llm-client-otel

OpenTelemetry traces and metrics for
[`descoped-llm-client`](https://github.com/descoped/llm-client/blob/main/python/README.md). One observer reports every
call as a span and as metrics: duration, time to the first output, tokens, retries, rate limits and waiting time.

The package depends on the OpenTelemetry API only. Your application chooses the SDK and where the data goes; without an
SDK the observer does nothing. Prompts, answers, headers, URLs and credentials are never reported.

Not on PyPI yet: until its first release there, build it from this folder of the
[repository](https://github.com/descoped/llm-client/tree/main/otel/python). The command below is for the published
package.

```sh
uv add descoped-llm-client-otel opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
```

## Use

Set up OpenTelemetry once, make one observer, and pass it to every provider you build.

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

The exporters send to `http://localhost:4318` unless `OTEL_EXPORTER_OTLP_ENDPOINT` names another collector, and
`OTEL_SERVICE_NAME` names your application.

`provider_names` is optional. It gives the provider name of a profile by its `id`, for an endpoint that its kind does
not name, such as a local server. `tracer_provider` and `meter_provider` replace the application's global ones.

## What is reported

The span and metric names, and the rules for each value, are in the [contract for all
languages](https://github.com/descoped/llm-client/blob/main/otel/README.md). Every measurement carries the profile `id`.
If your application makes profiles on the fly, one per customer for example, drop `io.descoped.llm_client.profile` with
an OpenTelemetry view to keep the number of time series down.
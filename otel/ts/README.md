# @descoped/llm-client-otel

OpenTelemetry traces and metrics for
[`@descoped/llm-client`](https://github.com/descoped/llm-client/blob/main/ts/README.md). One observer reports every call
as a span and as metrics: duration, time to first chunk, tokens, retries, rate limits and wait times.

The package depends only on the OpenTelemetry API. Your application configures the SDK and the exporter; without an SDK
the observer is a no-op. Prompts, model output, headers, URLs and credentials are never reported.

```sh
pnpm add @descoped/llm-client-otel @descoped/llm-client @opentelemetry/api @opentelemetry/sdk-node
```

## Usage

Start the OpenTelemetry SDK once, then create one observer and pass it to every LLM provider.

```ts
import { createRequest, openaiCompatible, responseText, userMessage } from "@descoped/llm-client";
import { OpenTelemetryObserver } from "@descoped/llm-client-otel";
import { NodeSDK } from "@opentelemetry/sdk-node";

const sdk = new NodeSDK();
sdk.start();

const observer = new OpenTelemetryObserver({ providerNames: { "openai-compatible": "ollama" } });
{
  using provider = openaiCompatible(process.env.LLM_BASE_URL!, undefined, { observer });
  const chat = provider.chat;
  if (chat === undefined) {
    throw new Error("the provider has no chat");
  }
  const reply = await chat.dispatch(
    createRequest({ model: "llama3.2:1b", messages: [userMessage("Ping")], max_tokens: 32 }),
  );
  console.log(responseText(reply));
}
await sdk.shutdown();
```

The SDK reads its configuration from environment variables. `OTEL_SERVICE_NAME` sets the service name,
`OTEL_EXPORTER_OTLP_ENDPOINT` sets the collector endpoint (default `http://localhost:4318`), and
`OTEL_METRICS_EXPORTER=otlp` enables metrics export.

`providerNames` is optional. It sets `gen_ai.provider.name` for a profile `id`, for an endpoint whose provider kind does
not identify the provider, such as a local server. `tracerProvider` and `meterProvider` override the global providers.

## Spans and metrics

The [contract for all languages](https://github.com/descoped/llm-client/blob/main/otel/README.md) defines the span and
metric names and the rules for each value. Every measurement carries the profile `id`. If your application creates
profiles dynamically, such as one per customer, drop `io.descoped.llm_client.profile` with an OpenTelemetry view to
limit metric cardinality.

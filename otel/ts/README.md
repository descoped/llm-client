# @descoped/llm-client-otel

OpenTelemetry traces and metrics for
[`@descoped/llm-client`](https://github.com/descoped/llm-client/blob/main/ts/README.md). One observer reports every call
as a span and as metrics: duration, time to the first output, tokens, retries, rate limits and waiting time.

The package depends on the OpenTelemetry API only. Your application chooses the SDK and where the data goes; without an
SDK the observer does nothing. Prompts, answers, headers, URLs and credentials are never reported.

Not on npm yet: until its first release there, build it from this folder of the
[repository](https://github.com/descoped/llm-client/tree/main/otel/ts). The command below is for the published package.

```sh
pnpm add @descoped/llm-client-otel @descoped/llm-client @opentelemetry/api @opentelemetry/sdk-node
```

## Use

Start OpenTelemetry once, make one observer after that, and pass it to every provider you build.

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

The SDK reads its settings from the environment: `OTEL_SERVICE_NAME` names your application,
`OTEL_EXPORTER_OTLP_ENDPOINT` the collector (`http://localhost:4318` when unset), and `OTEL_METRICS_EXPORTER=otlp` sends
the metrics too.

`providerNames` is optional. It gives the provider name of a profile by its `id`, for an endpoint that its kind does not
name, such as a local server. `tracerProvider` and `meterProvider` replace the application's global ones.

## What is reported

The span and metric names, and the rules for each value, are in the [contract for all
languages](https://github.com/descoped/llm-client/blob/main/otel/README.md). Every measurement carries the profile `id`.
If your application makes profiles on the fly, one per customer for example, drop `io.descoped.llm_client.profile` with
an OpenTelemetry view to keep the number of time series down.
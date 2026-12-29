# llm-client-otel

OpenTelemetry traces and metrics for
[`io.descoped.llm:llm-client`](https://github.com/descoped/llm-client/blob/main/java/README.md). One observer reports
every call as a span and as metrics: duration, time to first chunk, tokens, retries, rate limits and wait times.

The package depends only on the OpenTelemetry API. Your application configures the SDK and the exporter; without an SDK
the observer is a no-op. Prompts, model output, headers, URLs and credentials are never reported.

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client-otel</artifactId>
    <version><!-- the latest release --></version>
</dependency>
```

The example also needs `io.opentelemetry:opentelemetry-sdk-extension-autoconfigure` and
`io.opentelemetry:opentelemetry-exporter-otlp`. The Java module is `io.descoped.llm.client.otel`.

Development `SNAPSHOT` builds are published to `https://maven.descoped.io/`, at the same version as those of
[`llm-client`](https://github.com/descoped/llm-client/blob/main/java/README.md). A `SNAPSHOT` of this package depends on
the `SNAPSHOT` of `llm-client` that it was built with.

## Usage

Configure the OpenTelemetry SDK once, create one observer, and pass it to every LLM provider.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.otel.OpenTelemetryObserver;
import io.opentelemetry.sdk.autoconfigure.AutoConfiguredOpenTelemetrySdk;
import java.util.List;
import java.util.Map;

void main() {
    try (var openTelemetry = AutoConfiguredOpenTelemetrySdk.initialize().getOpenTelemetrySdk()) {
        var observer =
                new OpenTelemetryObserver(openTelemetry, Map.of("openai-compatible", "ollama"));
        var options = ClientOptions.builder().observer(observer).build();
        try (var provider =
                LlmProviders.openaiCompatible(System.getenv("LLM_BASE_URL"), options)) {
            var request =
                    LlmRequest.builder("llama3.2:1b", List.of(Message.user("Ping")), 32).build();
            IO.println(provider.chat().orElseThrow().dispatch(request).text());
        }
    }
}
```

The SDK reads its configuration from environment variables. `OTEL_SERVICE_NAME` sets the service name,
`OTEL_EXPORTER_OTLP_ENDPOINT` sets the collector endpoint, and `OTEL_EXPORTER_OTLP_PROTOCOL` sets the protocol, `grpc`
or `http/protobuf`.

The second constructor argument is optional. It sets `gen_ai.provider.name` for a profile `id`, for an endpoint whose
provider kind does not identify the provider, such as a local server.

## Spans and metrics

The [contract for all languages](https://github.com/descoped/llm-client/blob/main/otel/README.md) defines the span and
metric names and the rules for each value. Every measurement carries the profile `id`. If your application creates
profiles dynamically, such as one per customer, drop `io.descoped.llm_client.profile` with an OpenTelemetry view to
limit metric cardinality.

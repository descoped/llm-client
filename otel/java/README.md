# llm-client-otel

OpenTelemetry traces and metrics for
[`io.descoped.llm:llm-client`](https://github.com/descoped/llm-client/blob/main/java/README.md). One observer reports
every call as a span and as metrics: duration, time to the first output, tokens, retries, rate limits and waiting time.

The package depends on the OpenTelemetry API only. Your application chooses the SDK and where the data goes; without an
SDK the observer does nothing. Prompts, answers, headers, URLs and credentials are never reported.

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client-otel</artifactId>
    <version><!-- the latest release --></version>
</dependency>
```

The example also needs `io.opentelemetry:opentelemetry-sdk-extension-autoconfigure` and
`io.opentelemetry:opentelemetry-exporter-otlp`. The Java module is `io.descoped.llm.client.otel`.

## Use

Set up OpenTelemetry once, make one observer, and pass it to every provider you build.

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

The SDK reads its settings from the environment: `OTEL_SERVICE_NAME` names your application,
`OTEL_EXPORTER_OTLP_ENDPOINT` the collector, and `OTEL_EXPORTER_OTLP_PROTOCOL` its protocol, `grpc` or `http/protobuf`.

The second argument is optional. It gives the provider name of a profile by its id, for an endpoint that its kind does
not name, such as a local server.

## What is reported

The span and metric names, and the rules for each value, are in the [contract for all
languages](https://github.com/descoped/llm-client/blob/main/otel/README.md). Every measurement carries the profile `id`.
If your application makes profiles on the fly, one per customer for example, drop `io.descoped.llm_client.profile` with
an OpenTelemetry view to keep the number of time series down.
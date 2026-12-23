# Grafana dashboard

[`llm-client.json`](llm-client.json) shows the llm-client calls of all applications that export to the same metrics
store. Its panels cover call volume, failures by error kind, duration, token usage, rate limits, retries and wait times
for chat, transcription, image, speech, decision and embeddings calls. Variables filter by application, provider,
profile and model.

The dashboard queries the metrics of the [OpenTelemetry packages](../README.md) from Prometheus or another
PromQL-compatible store.

## Setup

1. Enable the OTLP receiver of Prometheus by starting it with `--web.enable-otlp-receiver`.
2. Set the metrics endpoint and the service name of each application:

   ```sh
   export OTEL_SERVICE_NAME=support-desk
   export OTEL_EXPORTER_OTLP_METRICS_PROTOCOL=http/protobuf
   export OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=http://localhost:9090/api/v1/otlp/v1/metrics
   ```

   With an OpenTelemetry Collector in between, the applications export to the collector, and the collector exports to
   this endpoint.
3. In Grafana, import `llm-client.json` and select the Prometheus data source at the top of the dashboard.

The dashboard expects the default Prometheus translation of metric names, such as
`gen_ai_client_inference_duration_seconds`, and the label `job`, which Prometheus derives from the service name. With a
service namespace, `job` is `<namespace>/<name>`.

## Interpreting the panels

- A **call** is one operation invoked by the application, including its retries. An **attempt** is one HTTP request. A
  rate-limited attempt that succeeds on retry is a failed attempt within a successful call.
- Prometheus extrapolates counts from its samples, so they approximate the exact number. The first calls of a new
  application, provider or model are not counted, because there is no earlier sample to compare with.
- Failed and abandoned calls contribute the token counts the provider reported before the call ended, so the token
  panels can show less than the billed usage.
- Embeddings have a separate row. The call, duration and token panels above it exclude embeddings; the attempt,
  rate-limit and wait-time panels include them.
- The last panel shows the duration of the transcribed audio, for providers that report usage in seconds.
- Outside the embeddings row, durations and times to first chunk above 60 s appear as 60 s, the highest bucket boundary
  of the OpenTelemetry conventions. For longer calls, configure other bucket boundaries with an OpenTelemetry view.

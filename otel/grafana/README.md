# Grafana dashboard

[`llm-client.json`](llm-client.json) shows the chat, embeddings, transcription and image calls made with llm-client,
in all applications that report to the same store: how many calls, how many failed and why, how long they took, the
tokens they used, rate limits, retries and waiting time. It can be filtered by application, provider, profile and model.

It reads the metrics of the [OpenTelemetry packages](../README.md) from Prometheus, or from another store that speaks
its query language.

## Set it up

1. Let Prometheus receive OpenTelemetry metrics: start it with `--web.enable-otlp-receiver`.
2. Point each application's metrics at it and give the application a name:

   ```sh
   export OTEL_SERVICE_NAME=support-desk
   export OTEL_EXPORTER_OTLP_METRICS_PROTOCOL=http/protobuf
   export OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=http://localhost:9090/api/v1/otlp/v1/metrics
   ```

   With an OpenTelemetry collector between them, the applications report to the collector, and the collector to this
   address.
3. In Grafana, import `llm-client.json` and choose the Prometheus data source at the top of the dashboard.

The dashboard expects the metric names Prometheus gives by default, such as `gen_ai_client_inference_duration_seconds`,
and the label `job`, which Prometheus fills from the service name. With a service namespace it is
`<namespace>/<name>`.

## Reading it

- A **call** is what the application asked for, retries included. An **attempt** is one HTTP request. A rate limit that
  a retry made good is an attempt that failed in a call that did not.
- Counts are what Prometheus works out from its samples, so they are close to the exact number and not equal to it. The
  first calls of a new application, provider or model are not counted, because there is no earlier sample to compare
  with.
- Failed and abandoned calls count the tokens the provider had stated by then, so the token panels can be below what
  the provider bills.
- Embeddings have a row of their own. The call, duration and token panels above it count chat, transcription and
  image calls; those about attempts, rate limits and waiting count embeddings too.
- The last panel is the length of the recordings transcribed, for the providers that count in seconds.
- Durations over a minute count as a minute, the last limit of the buckets the OpenTelemetry conventions give. For
  longer calls, set other buckets with an OpenTelemetry view.

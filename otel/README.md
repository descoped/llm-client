# OpenTelemetry for llm-client

Optional packages that convert [observer](../docs/guide/observer.md) events into OpenTelemetry traces and metrics. The
core libraries do not depend on these packages. The packages depend only on the OpenTelemetry API, so without an SDK in
the application they are a no-op.

| Language | Package | Folder |
|---|---|---|
| Rust | `descoped-llm-client-otel` | [`rust/`](rust/README.md) |
| TypeScript | `@descoped/llm-client-otel` | [`ts/`](ts/README.md) |
| Python | `descoped-llm-client-otel` | [`python/`](python/README.md) |
| Java | `io.descoped.llm:llm-client-otel` | [`java/`](java/README.md) |
| Go | `github.com/descoped/llm-client/otel/go` | [`go/`](go/README.md) |

A package is compatible with client versions that share its minor version, and from 1.0 on its major version. Upgrade
both together. An incompatible client version fails as follows:

| Language | With an incompatible client version |
|---|---|
| Rust | Cargo resolves a second copy of the client for the package. Its types are distinct from yours, so the build fails |
| TypeScript | Peer dependency conflict: npm rejects the installation, pnpm warns |
| Python | Dependency resolution fails |
| Java | The observer constructor throws an `IllegalStateException` that names both versions |
| Go | The build fails if a field or type that the package reads has changed. Go modules cannot declare an upper version bound |

A [Grafana dashboard](grafana/README.md) visualizes the metrics.

This page is the contract every package implements. [`vectors.json`](vectors.json) holds its conformance cases, which
map observer events to the expected spans and measurements. The names follow the [OpenTelemetry semantic conventions for
generative AI](https://github.com/open-telemetry/semantic-conventions-genai), release 0.1.0. Those conventions are still
in development and their names can change, so these packages are separate from the core libraries.

## Excluded data

Spans and measurements contain only the names, numbers and error kinds of the events. They never contain prompts, model
output, headers, URLs or credentials.

## Names

`gen_ai.operation.name` depends on the operation and the provider kind:

| Operation | `gemini` | Every other kind |
|---|---|---|
| `dispatch`, `dispatch_stream` | `generate_content` | `chat` |
| `embed` | `embeddings` | `embeddings` |
| `transcribe` | `generate_content` | `transcription` |
| `generate_image` | `generate_content` | `image_generation` |
| `generate_speech`, `generate_speech_stream` | `generate_content` | `speech_generation` |
| `decide` | `decision` | `decision` |
| `list_models` | `list_models` | `list_models` |

`transcription`, `image_generation`, `speech_generation`, `decision` and `list_models` are custom values, because the
conventions define none for these operations. On `gemini`, transcription, image generation and speech generation use the
`generate_content` operation of the API.

`gen_ai.provider.name` is the first of these that applies:

1. the provider name configured on the observer for the profile `id`;
2. `azure.ai.openai` for the profile `azure-openai` of kind `openai_compatible`, and `gcp.vertex_ai` for the profile
   `gemini-vertex` of kind `gemini`, the profile IDs set by the direct factories `azure_openai` and `gemini_vertex`;
3. the default of the provider kind: `openai`, `anthropic`, `gcp.gemini`, or the custom values `openrouter`,
   `openai_compatible` and `system_one`.

Attributes and metrics that the conventions do not define are named `io.descoped.llm_client.*`.

## Span

Each call produces one span, created when the call ends. Its start time is `duration_ms` earlier, so the span covers
retries, retry delays, limiter waits and the entire stream. In-flight calls have no span.

The parent is the span that is active where the call ends. For a stream, that is where the caller reads the end of the
stream or closes it. In Go, the parent is the span in the `context.Context` passed to the call.

The span does not exist yet when the request is sent. With
[trace context propagation](../docs/guide/observer.md#trace-context-propagation), the server therefore receives the
caller's active span as the parent, and the server span is a sibling of the call's span, not its child.

The span kind is `CLIENT`. The span name is `<operation name> <model>`, or the operation name alone for `list_models`.

| Attribute | Value | Present |
|---|---|---|
| `gen_ai.operation.name`, `gen_ai.provider.name` | As above | Always |
| `gen_ai.request.model` | `model` | Except on `list_models` |
| `gen_ai.request.stream` | `true` | On `dispatch_stream` |
| `gen_ai.response.time_to_first_chunk` | `ttft_ms` in seconds | When a stream produced output |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | `input_tokens`, `output_tokens` | When present in the event, including 0 |
| `gen_ai.usage.cache_read.input_tokens` | `cached_tokens` | When above 0 |
| `gen_ai.usage.cache_creation.input_tokens` | `cache_write_tokens` | When above 0 |
| `io.descoped.llm_client.audio_seconds` | `audio_seconds` | On `transcribe`, when present in the event |
| `error.type` | `error_kind` | When `outcome` is `error` |
| `io.descoped.llm_client.profile` | `provider`, the profile `id` | Always |
| `io.descoped.llm_client.outcome` | `outcome` | Always |
| `io.descoped.llm_client.attempts` | `attempts` | Always |
| `io.descoped.llm_client.timeout_phase` | `timeout_phase` | On `upstream_timeout` |

The span status is `Error`, without a description, when `outcome` is `error`, and `Unset` otherwise. A stream closed
early by the caller is not an error. A retried attempt records no error on the span.

For failed and abandoned calls, the span and the counters carry the token counts the provider reported before the call
ended. These can be lower than the billed usage.

## Metrics

From the call event, on `dispatch`, `dispatch_stream`, `transcribe`, `generate_image`, `generate_speech`,
`generate_speech_stream` and `decide`:

| Metric | Instrument, unit | Value |
|---|---|---|
| `gen_ai.client.inference.duration` | Histogram, `s` | `duration_ms` in seconds, with `error.type` on an error |
| `gen_ai.client.inference.time_to_first_chunk` | Histogram, `s` | `ttft_ms` in seconds, when present in the event |
| `gen_ai.client.inference.usage.input_tokens` | Counter, `{token}` | `input_tokens`, when above 0 |
| `gen_ai.client.inference.usage.output_tokens` | Counter, `{token}` | `output_tokens`, when above 0 |
| `gen_ai.client.inference.usage.cache_read.input_tokens` | Counter, `{token}` | `cached_tokens`, when above 0 |
| `gen_ai.client.inference.usage.cache_creation.input_tokens` | Counter, `{token}` | `cache_write_tokens`, when above 0 |
| `io.descoped.llm_client.web_searches` | Counter, `{search}` | `web_search_requests`, when above 0 |
| `io.descoped.llm_client.transcription.audio` | Counter, `s` | `audio_seconds`, when above 0 |

From the call event, on `embed`, for which the conventions define separate metrics:

| Metric | Instrument, unit | Value |
|---|---|---|
| `gen_ai.client.embeddings.duration` | Histogram, `s` | `duration_ms` in seconds, with `error.type` on an error |
| `gen_ai.client.embeddings.operation.input_tokens` | Histogram, `{token}` | `input_tokens`, or 0 when absent from the event, with `error.type` on an error |

From the attempt event, on every operation:

| Metric | Instrument, unit | Value |
|---|---|---|
| `io.descoped.llm_client.attempt.duration` | Histogram, `s` | `duration_ms` in seconds, with `http.response.status_code` when a response was received |
| `io.descoped.llm_client.retry.delay` | Histogram, `s` | `retry.delay_ms` in seconds, with `io.descoped.llm_client.retry.source`, when the attempt is retried |
| `io.descoped.llm_client.limiter.wait` | Histogram, `s` | `queued_ms` in seconds, when present in the event |

Every measurement carries `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model` (except on
`list_models`) and `io.descoped.llm_client.profile`. The four token counters also carry `gen_ai.token.modality` with
the value `unknown`, because a provider's count can include image or audio tokens and the events do not separate them.

An unreported token count is absent from the event, so the span has no attribute for it. A reported 0 is set on the
span, except for the two cache counts, which the conventions omit when they are 0. The conventions increment token
counters only for counts above 0. They require an input token measurement for every `embed` call, so a call without a reported
count records 0.

Histogram bucket boundaries:

| Histograms | Boundaries |
|---|---|
| `gen_ai.client.inference.*` | From the conventions: `0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60` |
| `io.descoped.llm_client.*` | The same, extended with `120, 300, 600`, because a call can run for ten minutes |
| `gen_ai.client.embeddings.duration` | From the conventions: `0.01` doubled up to `81.92` |
| `gen_ai.client.embeddings.operation.input_tokens` | From the conventions: powers of four from `1` to `67108864` |

An application overrides them with an OpenTelemetry view.

## Scope

The instrumentation scope carries the package name and version, and the schema URL
`https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev`.

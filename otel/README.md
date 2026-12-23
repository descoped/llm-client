# OpenTelemetry for llm-client

Optional packages that turn the events of an [observer](../docs/guide/observer.md) into OpenTelemetry traces and
metrics. The core libraries do not depend on them, and they depend on the OpenTelemetry API only: without an SDK in the
application they do nothing.

| Language | Package | Folder |
|---|---|---|
| Rust | `descoped-llm-client-otel` | [`rust/`](rust/README.md) |
| TypeScript | `@descoped/llm-client-otel` | [`ts/`](ts/README.md) |
| Python | `descoped-llm-client-otel` | [`python/`](python/README.md) |
| Java | `io.descoped.llm:llm-client-otel` | [`java/`](java/README.md) |
| Go | `github.com/descoped/llm-client/otel/go` | [`go/`](go/README.md) |

A package works with the clients of its own minor version, and from 1.0 on of its own major version: upgrade both
together. This is what another client gives:

| Language | With another client |
|---|---|
| Rust | Cargo gives the package a second copy of the client, whose types do not fit yours: the build fails |
| TypeScript | The peer dependency does not match: npm refuses the installation, pnpm warns |
| Python | The installer finds no versions that fit |
| Java | The constructor of the observer throws an `IllegalStateException` that names both versions |
| Go | The build fails when a field or a type that the package reads has changed. Go has no upper limit for a version |

A [Grafana dashboard](grafana/README.md) shows what they report.

This page is the contract every package follows, and [`vectors.json`](vectors.json) holds the cases that check it:
observer events in, spans and measurements out. The names come from the [OpenTelemetry conventions for generative
AI](https://github.com/open-telemetry/semantic-conventions-genai), release 0.1.0. Those conventions are still in
development, so their names can change. That is why these packages stand apart from the core.

## What never leaves

Spans and measurements hold only what the events hold: names, numbers and error kinds. They never hold a prompt, an
answer, a header, a URL or a credential.

## Names

`gen_ai.operation.name` is `generate_content` for `gemini` and `chat` for every other kind, on `dispatch` and
`dispatch_stream` alike. On `embed` it is `embeddings`. On `transcribe`, `generate_image`, `generate_speech` and
`generate_speech_stream` it is `generate_content` for `gemini`, which does them all through that operation, and
`transcription`, `image_generation` and `speech_generation` (both speech calls) for every other kind. On `decide` it is
`decision`. Those four and `list_models`, the name on `list_models`, are our own, since the conventions have none.

`gen_ai.provider.name` is the first of these that applies:

1. the name the caller gives for the profile `id`, in the observer's provider names;
2. `azure.ai.openai` for the profile `azure-openai` of kind `openai_compatible`, and `gcp.vertex_ai` for the profile
   `gemini-vertex` of kind `gemini`: the ids the direct factories `azure_openai` and `gemini_vertex` set;
3. by kind: `openai`, `anthropic`, `gcp.gemini`, and our own names `openrouter`, `openai_compatible` and
   `system_one`.

The attributes and metrics the conventions do not have are named `io.descoped.llm_client.*`.

## Span

Each call gives one span, made when the call ends. It starts `duration_ms` earlier, so it covers retries, waiting and
the whole stream. Its parent is the span that is active where the call ends: for a stream, where the caller reads its
end or closes it. In Go it is the span in the context passed to the call. A call still running is not visible.

The span does not exist yet when the request is sent. A server that joins the trace through
[`trace_context`](../docs/guide/observer.md#joining-the-callers-trace) therefore gets the caller's active span as its
parent: its span stands beside the call's span, not under it.

The kind is `CLIENT`, and the name is the operation name and the model with a space between them, or the operation name
alone for `list_models`.

| Attribute | Value | Present |
|---|---|---|
| `gen_ai.operation.name`, `gen_ai.provider.name` | As above | Always |
| `gen_ai.request.model` | `model` | Except on `list_models` |
| `gen_ai.request.stream` | `true` | On `dispatch_stream` |
| `gen_ai.response.time_to_first_chunk` | `ttft_ms` in seconds | When a stream gave output |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | `input_tokens`, `output_tokens` | When the event has them, also when 0 |
| `gen_ai.usage.cache_read.input_tokens` | `cached_tokens` | When above 0 |
| `io.descoped.llm_client.audio_seconds` | `audio_seconds` | On `transcribe`, when the event has it |
| `error.type` | `error_kind` | When `outcome` is `error` |
| `io.descoped.llm_client.profile` | `provider`, the profile `id` | Always |
| `io.descoped.llm_client.outcome` | `outcome` | Always |
| `io.descoped.llm_client.attempts` | `attempts` | Always |
| `io.descoped.llm_client.timeout_phase` | `timeout_phase` | On `upstream_timeout` |

The span status is `Error` when `outcome` is `error`, without a description, and unset otherwise. A stream the caller
closed early is not an error. An attempt that was retried leaves no error on the span.

A call that failed or that the caller closed early has the token counts the provider had stated by then, on the span and
in the counters. They can be lower than those the provider bills.

## Metrics

From the call event, on `dispatch`, `dispatch_stream`, `transcribe`, `generate_image`, `generate_speech`,
`generate_speech_stream` and `decide`:

| Metric | Instrument, unit | Value |
|---|---|---|
| `gen_ai.client.inference.duration` | Histogram, `s` | `duration_ms` in seconds, with `error.type` on an error |
| `gen_ai.client.inference.time_to_first_chunk` | Histogram, `s` | `ttft_ms` in seconds, when the event has it |
| `gen_ai.client.inference.usage.input_tokens` | Counter, `{token}` | `input_tokens`, when above 0 |
| `gen_ai.client.inference.usage.output_tokens` | Counter, `{token}` | `output_tokens`, when above 0 |
| `gen_ai.client.inference.usage.cache_read.input_tokens` | Counter, `{token}` | `cached_tokens`, when above 0 |
| `io.descoped.llm_client.web_searches` | Counter, `{search}` | `web_search_requests`, when above 0 |
| `io.descoped.llm_client.transcription.audio` | Counter, `s` | `audio_seconds`, when above 0 |

From the call event, on `embed`, for which the conventions have metrics of their own:

| Metric | Instrument, unit | Value |
|---|---|---|
| `gen_ai.client.embeddings.duration` | Histogram, `s` | `duration_ms` in seconds, with `error.type` on an error |
| `gen_ai.client.embeddings.operation.input_tokens` | Histogram, `{token}` | `input_tokens`, 0 when the event has none, with `error.type` on an error |

From the attempt event, on every operation:

| Metric | Instrument, unit | Value |
|---|---|---|
| `io.descoped.llm_client.attempt.duration` | Histogram, `s` | `duration_ms` in seconds, with `http.response.status_code` when the provider answered |
| `io.descoped.llm_client.retry.delay` | Histogram, `s` | `retry.delay_ms` in seconds, with `io.descoped.llm_client.retry.source`, when the attempt is retried |
| `io.descoped.llm_client.limiter.wait` | Histogram, `s` | `queued_ms` in seconds, when the event has it |

Every measurement has `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model` (except on `list_models`)
and `io.descoped.llm_client.profile`. The three token counters also have `gen_ai.token.modality` `unknown`: a provider's
count may hold image or audio tokens, and the events do not split them.

A count that the provider does not report is not in the event, so the span has no attribute for it. A reported 0 is on
the span. The conventions leave a cache count of 0 off the span, and take only a count above 0 for a counter, so a 0 is
not there. The conventions ask for a measurement of every `embed` call, so one without a count gives a 0.

The two `gen_ai.client.inference` histograms use the buckets the conventions give: `0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30,
60`. Ours use the same and then `120, 300, 600`, because a call may run for ten minutes. The two for embeddings use
theirs: `0.01` doubled up to `81.92` for the duration, and the powers of four up to `67108864` for the tokens. An application sets its own
buckets with an OpenTelemetry view.

## Scope

The instrumentation scope is the package's name and version, with the schema URL
`https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev`.

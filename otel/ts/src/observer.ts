// Turns observer events into OpenTelemetry spans and measurements. The names and rules are in `otel/README.md`.

import type {
  AttemptEndEvent,
  CallEndEvent,
  LlmObserver,
  Operation,
  ProviderKind,
} from "@descoped/llm-client";
import {
  metrics,
  SpanKind,
  SpanStatusCode,
  trace,
  type Attributes,
  type Counter,
  type Histogram,
  type MeterProvider,
  type Tracer,
  type TracerProvider,
} from "@opentelemetry/api";

const PACKAGE = "@descoped/llm-client-otel";
/** @internal The version in `package.json`; a test keeps the two alike. */
export const VERSION = "0.4.1";
const SCHEMA_URL = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev";
const OWN = "io.descoped.llm_client.";
// The buckets of the GenAI conventions stop at a minute; ours go on to the client's ten.
const GEN_AI_BUCKETS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60];
const OWN_BUCKETS = [...GEN_AI_BUCKETS, 120, 300, 600];
// The buckets the conventions give the two metrics of embeddings.
const EMBEDDINGS_BUCKETS = [
  0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
];
const TOKEN_BUCKETS = [
  1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864,
];

export interface OpenTelemetryObserverOptions {
  /** The application's global tracer provider when unset. */
  readonly tracerProvider?: TracerProvider;
  /** The application's global meter provider when unset. */
  readonly meterProvider?: MeterProvider;
  /**
   * The `gen_ai.provider.name` of a profile by its `id`, for an endpoint the kind alone does not name, such as
   * `{ laptop: "ollama" }`.
   */
  readonly providerNames?: Readonly<Record<string, string>>;
}

/**
 * An observer that reports every call as a span and as metrics. One instance serves any number of providers and
 * concurrent calls.
 */
export class OpenTelemetryObserver implements LlmObserver {
  readonly #providerNames: ReadonlyMap<string, string>;
  readonly #tracer: Tracer;
  readonly #duration: Histogram;
  readonly #firstChunk: Histogram;
  readonly #inputTokens: Counter;
  readonly #outputTokens: Counter;
  readonly #cachedTokens: Counter;
  readonly #cacheWriteTokens: Counter;
  readonly #webSearches: Counter;
  readonly #audio: Counter;
  readonly #embeddingsDuration: Histogram;
  readonly #embeddingsTokens: Histogram;
  readonly #attemptDuration: Histogram;
  readonly #retryDelay: Histogram;
  readonly #limiterWait: Histogram;

  constructor(options: OpenTelemetryObserverOptions = {}) {
    this.#providerNames = new Map(Object.entries(options.providerNames ?? {}));
    const scope = [PACKAGE, VERSION, { schemaUrl: SCHEMA_URL }] as const;
    this.#tracer = (options.tracerProvider ?? trace.getTracerProvider()).getTracer(...scope);
    const meter = (options.meterProvider ?? metrics.getMeterProvider()).getMeter(...scope);
    const seconds = (name: string, buckets: number[], description: string): Histogram =>
      meter.createHistogram(name, {
        unit: "s",
        description,
        advice: { explicitBucketBoundaries: buckets },
      });
    const tokens = (name: string, description: string): Counter =>
      meter.createCounter(`gen_ai.client.inference.usage.${name}`, { unit: "{token}", description });
    this.#duration = seconds(
      "gen_ai.client.inference.duration",
      GEN_AI_BUCKETS,
      "Duration of a call, retries and the whole stream included.",
    );
    this.#firstChunk = seconds(
      "gen_ai.client.inference.time_to_first_chunk",
      GEN_AI_BUCKETS,
      "Time from the start of a streaming call to its first output.",
    );
    this.#inputTokens = tokens("input_tokens", "Input tokens used, cached tokens included.");
    this.#outputTokens = tokens("output_tokens", "Output tokens used, reasoning tokens included.");
    this.#cachedTokens = tokens(
      "cache_read.input_tokens",
      "Input tokens served from the provider's cache.",
    );
    this.#cacheWriteTokens = tokens(
      "cache_creation.input_tokens",
      "Input tokens written to the provider's cache.",
    );
    this.#webSearches = meter.createCounter(`${OWN}web_searches`, {
      unit: "{search}",
      description: "Web searches the provider ran.",
    });
    this.#audio = meter.createCounter(`${OWN}transcription.audio`, {
      unit: "s",
      description: "Length of the recordings transcribed.",
    });
    this.#embeddingsDuration = seconds(
      "gen_ai.client.embeddings.duration",
      EMBEDDINGS_BUCKETS,
      "Duration of an embeddings call, retries included.",
    );
    this.#embeddingsTokens = meter.createHistogram(
      "gen_ai.client.embeddings.operation.input_tokens",
      {
        unit: "{token}",
        description: "Input tokens of an embeddings call.",
        advice: { explicitBucketBoundaries: TOKEN_BUCKETS },
      },
    );
    this.#attemptDuration = seconds(
      `${OWN}attempt.duration`,
      OWN_BUCKETS,
      "Duration of one HTTP attempt, until the response head or the failure.",
    );
    this.#retryDelay = seconds(
      `${OWN}retry.delay`,
      OWN_BUCKETS,
      "Wait before the next attempt, when an attempt is retried.",
    );
    this.#limiterWait = seconds(
      `${OWN}limiter.wait`,
      OWN_BUCKETS,
      "Time an attempt waited for the limiter.",
    );
  }

  onAttemptEnd(event: AttemptEndEvent): void {
    const attributes = this.#common(event);
    this.#attemptDuration.record(event.duration_ms / 1000, {
      ...attributes,
      ...(event.http_status !== undefined ? { "http.response.status_code": event.http_status } : {}),
    });
    if (event.retry !== undefined) {
      this.#retryDelay.record(event.retry.delay_ms / 1000, {
        ...attributes,
        [`${OWN}retry.source`]: event.retry.source,
      });
    }
    if (event.queued_ms !== undefined) {
      this.#limiterWait.record(event.queued_ms / 1000, attributes);
    }
  }

  onCallEnd(event: CallEndEvent): void {
    const end = Date.now();
    const attributes = this.#common(event);
    this.#span(event, attributes, end);
    switch (event.operation) {
      case "dispatch":
      case "dispatch_stream":
      case "transcribe":
      case "generate_image":
      case "generate_speech":
      case "generate_speech_stream":
      case "decide":
        this.#measure(event, attributes);
        break;
      case "embed":
        this.#measureEmbeddings(event, attributes);
        break;
      case "list_models":
        break;
      default:
        assertNever(event.operation);
    }
  }

  #common(event: AttemptEndEvent | CallEndEvent): Attributes {
    return {
      "gen_ai.operation.name": operationName(event.operation, event.provider_kind),
      "gen_ai.provider.name":
        this.#providerNames.get(event.provider) ?? providerName(event.provider, event.provider_kind),
      [`${OWN}profile`]: event.provider,
      ...(event.model !== undefined ? { "gen_ai.request.model": event.model } : {}),
    };
  }

  #span(event: CallEndEvent, common: Attributes, end: number): void {
    const attributes: Attributes = {
      ...common,
      [`${OWN}outcome`]: event.outcome,
      [`${OWN}attempts`]: event.attempts,
    };
    if (event.operation === "dispatch_stream") {
      attributes["gen_ai.request.stream"] = true;
    }
    if (event.ttft_ms !== undefined) {
      attributes["gen_ai.response.time_to_first_chunk"] = event.ttft_ms / 1000;
    }
    if (event.usage?.input_tokens !== undefined) {
      attributes["gen_ai.usage.input_tokens"] = event.usage.input_tokens;
    }
    if (event.usage?.output_tokens !== undefined) {
      attributes["gen_ai.usage.output_tokens"] = event.usage.output_tokens;
    }
    // The conventions want these two only above 0.
    if (event.usage?.cached_tokens) {
      attributes["gen_ai.usage.cache_read.input_tokens"] = event.usage.cached_tokens;
    }
    if (event.usage?.cache_write_tokens) {
      attributes["gen_ai.usage.cache_creation.input_tokens"] = event.usage.cache_write_tokens;
    }
    if (event.audio_seconds !== undefined) {
      attributes[`${OWN}audio_seconds`] = event.audio_seconds;
    }
    if (event.error_kind !== undefined) {
      attributes["error.type"] = event.error_kind;
    }
    if (event.timeout_phase !== undefined) {
      attributes[`${OWN}timeout_phase`] = event.timeout_phase;
    }
    const operation = operationName(event.operation, event.provider_kind);
    const span = this.#tracer.startSpan(
      event.model === undefined ? operation : `${operation} ${event.model}`,
      { kind: SpanKind.CLIENT, attributes, startTime: end - event.duration_ms },
    );
    if (event.outcome === "error") {
      span.setStatus({ code: SpanStatusCode.ERROR });
    }
    span.end(end);
  }

  #measureEmbeddings(event: CallEndEvent, common: Attributes): void {
    const attributes = {
      ...common,
      ...(event.error_kind !== undefined ? { "error.type": event.error_kind } : {}),
    };
    this.#embeddingsDuration.record(event.duration_ms / 1000, attributes);
    this.#embeddingsTokens.record(event.usage?.input_tokens ?? 0, attributes);
  }

  #measure(event: CallEndEvent, attributes: Attributes): void {
    this.#duration.record(event.duration_ms / 1000, {
      ...attributes,
      ...(event.error_kind !== undefined ? { "error.type": event.error_kind } : {}),
    });
    if (event.ttft_ms !== undefined) {
      this.#firstChunk.record(event.ttft_ms / 1000, attributes);
    }
    if (event.audio_seconds) {
      this.#audio.add(event.audio_seconds, attributes);
    }
    if (event.usage === undefined) {
      return;
    }
    // A provider's count may hold image or audio tokens, and the events do not split them.
    const tokens = { ...attributes, "gen_ai.token.modality": "unknown" };
    for (const [counter, count] of [
      [this.#inputTokens, event.usage.input_tokens],
      [this.#outputTokens, event.usage.output_tokens],
      [this.#cachedTokens, event.usage.cached_tokens],
      [this.#cacheWriteTokens, event.usage.cache_write_tokens],
    ] as const) {
      if (count) {
        counter.add(count, tokens);
      }
    }
    if (event.usage.web_search_requests) {
      this.#webSearches.add(event.usage.web_search_requests, attributes);
    }
  }
}

function operationName(operation: Operation, kind: ProviderKind): string {
  switch (operation) {
    case "dispatch":
    case "dispatch_stream":
      return kind === "gemini" ? "generate_content" : "chat";
    case "embed":
      return "embeddings";
    case "transcribe":
      return kind === "gemini" ? "generate_content" : "transcription";
    case "generate_image":
      return kind === "gemini" ? "generate_content" : "image_generation";
    case "generate_speech":
    case "generate_speech_stream":
      return kind === "gemini" ? "generate_content" : "speech_generation";
    case "decide":
      return "decision";
    case "list_models":
      return "list_models";
    default:
      return assertNever(operation);
  }
}

function providerName(profile: string, kind: ProviderKind): string {
  switch (kind) {
    case "openai":
      return "openai";
    case "openai_compatible":
      return profile === "azure-openai" ? "azure.ai.openai" : "openai_compatible";
    case "gemini":
      return profile === "gemini-vertex" ? "gcp.vertex_ai" : "gcp.gemini";
    case "anthropic":
      return "anthropic";
    case "openrouter":
      return "openrouter";
    case "system_one":
      return "system_one";
    default:
      return assertNever(kind);
  }
}

function assertNever(value: never): never {
  throw new Error(`unexpected value ${String(value)}`);
}

// The observer (`spec/v0.1.md` §6.5): one optional hook for what only the client sees, every HTTP
// attempt and how each call ended. Events carry closed, secret-free data and nothing else.

import { AsyncLocalStorage } from "node:async_hooks";
import type { ProviderAuthMode } from "./credential.js";
import { LlmClientError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import type { ProviderKind } from "./profile.js";
import type {
  ChunkStream,
  Embedder,
  ImageGenerator,
  LlmProvider,
  SpeechGenerator,
  Transcriber,
} from "./provider.js";
import type { RetrySource } from "./retry.js";
import type {
  EmbeddingRequest,
  EmbeddingResponse,
  ImageRequest,
  ImageResponse,
  SpeechRequest,
  SpeechResponse,
  TranscriptionRequest,
  TranscriptionResponse,
  LlmRequest,
  LlmResponse,
  ModelInfo,
  ProviderCapability,
  StreamingChunk,
  TokenUsage,
} from "./types.js";

export type Operation =
  | "dispatch"
  | "dispatch_stream"
  | "list_models"
  | "embed"
  | "transcribe"
  | "generate_image"
  | "generate_speech";

/** The wait the retry policy decided on after an attempt (§6.2). */
export interface RetryWait {
  readonly delay_ms: number;
  readonly source: RetrySource;
}

export interface AttemptEndEvent {
  readonly call_id: number;
  readonly operation: Operation;
  /** The profile `id`. */
  readonly provider: string;
  readonly provider_kind: ProviderKind;
  /** Absent for `list_models`. */
  readonly model?: string;
  readonly attempt: number;
  /** Absent when no response head arrived (transport error, timeout, cancellation). */
  readonly http_status?: number;
  readonly duration_ms: number;
  readonly safe_headers: Readonly<Record<string, string>>;
  readonly retry?: RetryWait;
  /** Present only when a `Limiter` is set: milliseconds this attempt waited in `acquire` (§6.2.5). */
  readonly queued_ms?: number;
}

export type CallOutcome = "ok" | "error" | "abandoned";

export interface CallEndEvent {
  readonly call_id: number;
  readonly operation: Operation;
  /** The profile `id`. */
  readonly provider: string;
  readonly provider_kind: ProviderKind;
  readonly model?: string;
  readonly outcome: CallOutcome;
  readonly duration_ms: number;
  /** HTTP attempts made; 0 when the call was refused before any network call. */
  readonly attempts: number;
  /** Streaming only: start of the call to the first output chunk. */
  readonly ttft_ms?: number;
  /**
   * With outcome `ok`: the `usage` of the response the call produced; for `embed`, its input tokens. Absent for
   * `list_models`, and for the other calls that are no chat when the provider reports
   * no tokens.
   */
  readonly usage?: TokenUsage;
  /** `transcribe` only: the length of the recording, when the provider reports it. */
  readonly audio_seconds?: number;
  readonly error_kind?: string;
  readonly timeout_phase?: string;
}

/**
 * Receives attempt and call events. Both methods are synchronous, must not block, and cannot fail:
 * a throw (or a returned rejected promise) is contained and never changes the call's result.
 */
export interface LlmObserver {
  /** After every HTTP attempt. */
  onAttemptEnd(event: AttemptEndEvent): void;
  /** Exactly once per call, after its last attempt event. */
  onCallEnd(event: CallEndEvent): void;
}

interface CallState {
  readonly observer: LlmObserver;
  readonly callId: number;
  readonly operation: Operation;
  readonly provider: LlmProvider;
  readonly model: string | undefined;
  attempts: number;
}

const CALL = new AsyncLocalStorage<CallState>();

/** Runs a caller's callback so that a throw or a rejected promise never reaches the call. */
export function contain(f: () => unknown): void {
  try {
    const result = f();
    if (result !== null && typeof result === "object" && "catch" in result) {
      (result as Promise<unknown>).catch(() => {});
    }
  } catch {
    // A faulty observer must never change the call: swallow it.
  }
}

/**
 * Reports one finished HTTP attempt of the call in scope, ended `durationMs` after it was sent; a no-op
 * outside an observed call.
 */
export function reportAttemptEnd(
  status: number | undefined,
  safeHeaders: () => Record<string, string>,
  durationMs: number,
  retry: RetryWait | undefined,
  queuedMs: number | undefined,
): void {
  const call = CALL.getStore();
  if (call === undefined) {
    return;
  }
  call.attempts += 1;
  contain(() => {
    const event: AttemptEndEvent = {
      call_id: call.callId,
      operation: call.operation,
      provider: call.provider.name(),
      provider_kind: call.provider.kind(),
      ...(call.model !== undefined ? { model: call.model } : {}),
      attempt: call.attempts,
      ...(status !== undefined ? { http_status: status } : {}),
      duration_ms: Math.round(durationMs),
      safe_headers: status !== undefined ? safeHeaders() : {},
      ...(retry !== undefined ? { retry } : {}),
      ...(queuedMs !== undefined ? { queued_ms: Math.round(queuedMs) } : {}),
    };
    return call.observer.onAttemptEnd(event);
  });
}

function isOutput(chunk: StreamingChunk): boolean {
  switch (chunk.kind) {
    case "text_delta":
    case "thinking_delta":
    case "tool_use_start":
    case "redacted_thinking":
    case "provider_tool":
      return true;
    case "text_stop":
    case "citation":
    case "thinking_signature":
    case "thinking_encrypted":
    case "tool_use_delta":
    case "tool_use_signature":
    case "tool_use_stop":
    case "message_delta":
    case "model_id":
    case "upstream_route":
      return false;
    default:
      return assertNever(chunk, "unhandled StreamingChunk kind");
  }
}

/** One call in flight: its state, its clock, and what is needed to report how it ended. */
class Call {
  readonly state: CallState;
  readonly #startedMs = performance.now();

  constructor(
    observer: LlmObserver,
    callId: number,
    operation: Operation,
    provider: LlmProvider,
    model: string | undefined,
  ) {
    this.state = { observer, callId, operation, provider, model, attempts: 0 };
  }

  elapsedMs(): number {
    return performance.now() - this.#startedMs;
  }

  finish(
    outcome: CallOutcome,
    error: unknown,
    ttftMs: number | undefined,
    usage: TokenUsage | undefined,
    audioSeconds?: number,
  ): void {
    const failure = error instanceof LlmClientError ? error.error : undefined;
    const kind = error === undefined ? undefined : (failure?.kind ?? "internal");
    contain(() => {
      const event: CallEndEvent = {
        call_id: this.state.callId,
        operation: this.state.operation,
        provider: this.state.provider.name(),
        provider_kind: this.state.provider.kind(),
        ...(this.state.model !== undefined ? { model: this.state.model } : {}),
        outcome,
        duration_ms: Math.round(this.elapsedMs()),
        attempts: this.state.attempts,
        ...(ttftMs !== undefined ? { ttft_ms: Math.round(ttftMs) } : {}),
        ...(usage !== undefined ? { usage } : {}),
        ...(audioSeconds !== undefined ? { audio_seconds: audioSeconds } : {}),
        ...(kind !== undefined ? { error_kind: kind } : {}),
        ...(failure?.kind === "upstream_timeout" ? { timeout_phase: failure.phase } : {}),
      };
      return this.state.observer.onCallEnd(event);
    });
  }
}

/**
 * Wraps a provider so that its calls report to `observer`. Installed by `createProvider` only when
 * `ClientOptions.observer` is set, so an unobserved provider pays nothing.
 */
export function observed(inner: LlmProvider, observer: LlmObserver): LlmProvider {
  return new ObservedProvider(inner, observer);
}

class ObservedProvider implements LlmProvider {
  readonly #inner: LlmProvider;
  readonly #observer: LlmObserver;
  readonly embedder?: Embedder;
  readonly transcriber?: Transcriber;
  readonly imageGenerator?: ImageGenerator;
  readonly speechGenerator?: SpeechGenerator;
  #nextCallId = 1;

  constructor(inner: LlmProvider, observer: LlmObserver) {
    this.#inner = inner;
    this.#observer = observer;
    const embedder = inner.embedder;
    if (embedder !== undefined) {
      this.embedder = { embed: (request, signal) => this.#embed(embedder, request, signal) };
    }
    const transcriber = inner.transcriber;
    if (transcriber !== undefined) {
      this.transcriber = {
        transcribe: (request, signal) => this.#transcribe(transcriber, request, signal),
      };
    }
    const generator = inner.imageGenerator;
    if (generator !== undefined) {
      this.imageGenerator = {
        generateImage: (request, signal) => this.#generateImage(generator, request, signal),
      };
    }
    const speech = inner.speechGenerator;
    if (speech !== undefined) {
      this.speechGenerator = {
        generateSpeech: (request, signal) => this.#generateSpeech(speech, request, signal),
      };
    }
  }

  name(): string {
    return this.#inner.name();
  }

  kind(): ProviderKind {
    return this.#inner.kind();
  }

  authMode(): ProviderAuthMode {
    return this.#inner.authMode();
  }

  capabilities(): ReadonlySet<ProviderCapability> {
    return this.#inner.capabilities();
  }

  minOutputTokens(): number {
    return this.#inner.minOutputTokens();
  }

  #begin(operation: Operation, model: string | undefined): Call {
    return new Call(this.#observer, this.#nextCallId++, operation, this.#inner, model);
  }

  async dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse> {
    const call = this.#begin("dispatch", request.model);
    try {
      const response = await CALL.run(call.state, () => this.#inner.dispatch(request, signal));
      call.finish("ok", undefined, undefined, response.usage);
      return response;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  async dispatchStream(request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream> {
    const call = this.#begin("dispatch_stream", request.model);
    let inner: ChunkStream;
    try {
      inner = await CALL.run(call.state, () => this.#inner.dispatchStream(request, signal));
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
    return observedStream(inner, call);
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    const call = this.#begin("list_models", undefined);
    try {
      const models = await CALL.run(call.state, () => this.#inner.listModels(signal));
      call.finish("ok", undefined, undefined, undefined);
      return models;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  async #embed(
    embedder: Embedder,
    request: EmbeddingRequest,
    signal: AbortSignal | undefined,
  ): Promise<EmbeddingResponse> {
    const call = this.#begin("embed", request.model);
    try {
      const response = await CALL.run(call.state, () => embedder.embed(request, signal));
      call.finish("ok", undefined, undefined, callUsage(response.usage));
      return response;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  async #transcribe(
    transcriber: Transcriber,
    request: TranscriptionRequest,
    signal: AbortSignal | undefined,
  ): Promise<TranscriptionResponse> {
    const call = this.#begin("transcribe", request.model);
    try {
      const response = await CALL.run(call.state, () => transcriber.transcribe(request, signal));
      const { usage } = response;
      call.finish("ok", undefined, undefined, countedTokens(usage), usage?.audio_seconds);
      return response;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  async #generateImage(
    generator: ImageGenerator,
    request: ImageRequest,
    signal: AbortSignal | undefined,
  ): Promise<ImageResponse> {
    const call = this.#begin("generate_image", request.model);
    try {
      const response = await CALL.run(call.state, () => generator.generateImage(request, signal));
      call.finish("ok", undefined, undefined, countedTokens(response.usage));
      return response;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  async #generateSpeech(
    generator: SpeechGenerator,
    request: SpeechRequest,
    signal: AbortSignal | undefined,
  ): Promise<SpeechResponse> {
    const call = this.#begin("generate_speech", request.model);
    try {
      const response = await CALL.run(call.state, () => generator.generateSpeech(request, signal));
      call.finish("ok", undefined, undefined, countedTokens(response.usage));
      return response;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  close(): void {
    this.#inner.close();
  }

  [Symbol.dispose](): void {
    this.#inner[Symbol.dispose]();
  }
}

/** The tokens of an `embed` call as an event and a limiter get them: it has no output. */
export function callUsage(usage: EmbeddingResponse["usage"]): TokenUsage | undefined {
  return usage === undefined
    ? undefined
    : { input_tokens: usage.input_tokens, output_tokens: 0, cached_tokens: 0 };
}

/** The counted tokens as an event and a limiter get them; absent when the provider reports none. */
export function countedTokens(
  usage: TranscriptionResponse["usage"] | ImageResponse["usage"] | SpeechResponse["usage"],
): TokenUsage | undefined {
  return usage?.input_tokens === undefined && usage?.output_tokens === undefined
    ? undefined
    : {
        input_tokens: usage.input_tokens ?? 0,
        output_tokens: usage.output_tokens ?? 0,
        cached_tokens: 0,
      };
}

/**
 * Passes chunks through, notes the first output chunk, and reports the call exactly once: when the
 * stream ends, fails, or is closed early (`return()`, which `for await` calls on `break`).
 */
function observedStream(inner: ChunkStream, call: Call): ChunkStream {
  return {
    [Symbol.asyncIterator](): AsyncIterator<StreamingChunk> {
      const it = inner[Symbol.asyncIterator]();
      let finished = false;
      let firstOutputMs: number | undefined;
      // The latest non-null `usage` of a `message_delta` chunk: what `StreamAggregator` keeps.
      let usage: TokenUsage = { input_tokens: 0, output_tokens: 0, cached_tokens: 0 };
      const settle = (outcome: CallOutcome, error: unknown): void => {
        if (!finished) {
          finished = true;
          call.finish(outcome, error, firstOutputMs, outcome === "ok" ? usage : undefined);
        }
      };
      return {
        async next(): Promise<IteratorResult<StreamingChunk>> {
          try {
            const result = await it.next();
            if (result.done === true) {
              settle("ok", undefined);
            } else {
              const chunk = result.value;
              if (firstOutputMs === undefined && isOutput(chunk)) {
                firstOutputMs = call.elapsedMs();
              }
              if (chunk.kind === "message_delta" && chunk.usage !== undefined) {
                usage = chunk.usage;
              }
            }
            return result;
          } catch (err) {
            settle("error", err);
            throw err;
          }
        },
        async return(value?: unknown): Promise<IteratorResult<StreamingChunk>> {
          try {
            if (it.return !== undefined) {
              return await it.return(value);
            }
            return { done: true, value: undefined };
          } finally {
            settle("abandoned", undefined);
          }
        },
      };
    },
  };
}

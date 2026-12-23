// The observer (`spec/v0.3.md` §6.5): one optional hook for what only the client sees, every HTTP
// attempt and how each call ended. Events carry closed, secret-free data and nothing else.

import { AsyncLocalStorage } from "node:async_hooks";
import type { ProviderAuthMode } from "./credential.js";
import { LlmClientError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import type { ProviderKind } from "./profile.js";
import type { DecisionRequest, DecisionResponse } from "./decision.js";
import type {
  Chat,
  ChunkStream,
  Decider,
  Embedder,
  ImageGenerator,
  Provider,
  SpeechGenerator,
  SpeechStream,
  Transcriber,
} from "./provider.js";
import type { RetrySource } from "./retry.js";
import type {
  EmbeddingRequest,
  EmbeddingResponse,
  ImageRequest,
  ImageResponse,
  SpeechChunk,
  SpeechRequest,
  SpeechResponse,
  TranscriptionRequest,
  TranscriptionResponse,
  LlmRequest,
  LlmResponse,
  ModelInfo,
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
  | "generate_speech"
  | "generate_speech_stream"
  | "decide";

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
  readonly provider: Provider;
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

/** Whether a callback that must answer at once gave a promise instead. */
export function isThenable(value: unknown): value is PromiseLike<unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { then?: unknown }).then === "function"
  );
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

/** What the egress and the observer read of a stream's chunks, whatever the stream carries. */
export interface ChunkReading<C> {
  /** The usage of a stream before any chunk has stated one. */
  readonly noUsage: TokenUsage | undefined;
  /** Whether the chunk is output, for the time to the first one. */
  isOutput(chunk: C): boolean;
  /** The usage the chunk states; the last one stated is the stream's. */
  usage(chunk: C): TokenUsage | undefined;
}

/** The chunks of `dispatch_stream`: the latest non-null `usage` of a `message_delta` is what `StreamAggregator` keeps. */
export const CHAT_CHUNKS: ChunkReading<StreamingChunk> = {
  noUsage: { input_tokens: 0, output_tokens: 0, cached_tokens: 0 },
  isOutput: isChatOutput,
  usage: (chunk) => (chunk.kind === "message_delta" ? chunk.usage : undefined),
};

/** The chunks of `generate_speech_stream`: audio is output, and the `end` chunk has the usage. */
export const SPEECH_CHUNKS: ChunkReading<SpeechChunk> = {
  noUsage: undefined,
  isOutput: (chunk) => {
    switch (chunk.type) {
      case "audio":
        return true;
      case "end":
        return false;
      default:
        return assertNever(chunk, "unhandled SpeechChunk type");
    }
  },
  usage: (chunk) => {
    switch (chunk.type) {
      case "audio":
        return undefined;
      case "end":
        return countedTokens(chunk.usage);
      default:
        return assertNever(chunk, "unhandled SpeechChunk type");
    }
  },
};

function isChatOutput(chunk: StreamingChunk): boolean {
  switch (chunk.kind) {
    case "text_delta":
    case "thinking_delta":
    case "tool_use_start":
    case "redacted_thinking":
    case "provider_tool":
      return true;
    case "text_signature":
    case "text_stop":
    case "citation":
    case "thinking_signature":
    case "thinking_encrypted":
    case "thinking_stop":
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
    provider: Provider,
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
 * Wraps a provider so that its calls, and those of the call interfaces it gives out, report to `observer`. Installed by `createProvider` only when
 * `ClientOptions.observer` is set, so an unobserved provider pays nothing.
 */
export function observed(inner: Provider, observer: LlmObserver): Provider {
  return new ObservedProvider(inner, observer);
}

class ObservedProvider implements Provider {
  readonly #inner: Provider;
  readonly #observer: LlmObserver;
  readonly chat?: Chat;
  readonly embedder?: Embedder;
  readonly transcriber?: Transcriber;
  readonly imageGenerator?: ImageGenerator;
  readonly speechGenerator?: SpeechGenerator;
  readonly decider?: Decider;
  #nextCallId = 1;

  constructor(inner: Provider, observer: LlmObserver) {
    this.#inner = inner;
    this.#observer = observer;
    const chat = inner.chat;
    if (chat !== undefined) {
      this.chat = {
        capabilities: () => chat.capabilities(),
        minOutputTokens: () => chat.minOutputTokens(),
        dispatch: (request, signal) => this.#dispatch(chat, request, signal),
        dispatchStream: (request, signal) => this.#dispatchStream(chat, request, signal),
      };
    }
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
        generateSpeechStream: (request, signal) =>
          this.#generateSpeechStream(speech, request, signal),
      };
    }
    const decider = inner.decider;
    if (decider !== undefined) {
      this.decider = {
        capabilities: () => decider.capabilities(),
        decide: (request, signal) => this.#decide(decider, request, signal),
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

  #begin(operation: Operation, model: string | undefined): Call {
    return new Call(this.#observer, this.#nextCallId++, operation, this.#inner, model);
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

  async #dispatch(
    chat: Chat,
    request: LlmRequest,
    signal: AbortSignal | undefined,
  ): Promise<LlmResponse> {
    const call = this.#begin("dispatch", request.model);
    try {
      const response = await CALL.run(call.state, () => chat.dispatch(request, signal));
      call.finish("ok", undefined, undefined, response.usage);
      return response;
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
  }

  async #dispatchStream(
    chat: Chat,
    request: LlmRequest,
    signal: AbortSignal | undefined,
  ): Promise<ChunkStream> {
    const call = this.#begin("dispatch_stream", request.model);
    let inner: ChunkStream;
    try {
      inner = await CALL.run(call.state, () => chat.dispatchStream(request, signal));
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
    return observedStream(inner, call, CHAT_CHUNKS);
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

  async #generateSpeechStream(
    generator: SpeechGenerator,
    request: SpeechRequest,
    signal: AbortSignal | undefined,
  ): Promise<SpeechStream> {
    const call = this.#begin("generate_speech_stream", request.model);
    let inner: SpeechStream;
    try {
      inner = await CALL.run(call.state, () => generator.generateSpeechStream(request, signal));
    } catch (err) {
      call.finish("error", err, undefined, undefined);
      throw err;
    }
    return observedStream(inner, call, SPEECH_CHUNKS);
  }

  async #decide(
    decider: Decider,
    request: DecisionRequest,
    signal: AbortSignal | undefined,
  ): Promise<DecisionResponse> {
    const call = this.#begin("decide", request.model);
    try {
      const response = await CALL.run(call.state, () => decider.decide(request, signal));
      call.finish("ok", undefined, undefined, decisionTokens(response.usage));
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

/** The tokens of a `decide` call as an event and a limiter get them: a count it does not have is `0` there. */
export function decisionTokens(usage: DecisionResponse["usage"]): TokenUsage | undefined {
  return usage === undefined
    ? undefined
    : {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens ?? 0,
        cached_tokens: usage.cached_input_tokens ?? 0,
      };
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
function observedStream<C>(
  inner: AsyncIterable<C>,
  call: Call,
  reading: ChunkReading<C>,
): AsyncIterable<C> {
  return {
    [Symbol.asyncIterator](): AsyncIterator<C> {
      const it = inner[Symbol.asyncIterator]();
      let finished = false;
      let closed = false;
      let firstOutputMs: number | undefined;
      // The latest usage a chunk stated: for `dispatch_stream` what `StreamAggregator` keeps.
      let usage = reading.noUsage;
      const settle = (outcome: CallOutcome, error: unknown): void => {
        if (!finished) {
          finished = true;
          call.finish(outcome, error, firstOutputMs, outcome === "ok" ? usage : undefined);
        }
      };
      return {
        async next(): Promise<IteratorResult<C>> {
          try {
            const result = await it.next();
            if (result.done === true) {
              // The end a read finds because the stream is being closed is not the answer's.
              if (!closed) {
                settle("ok", undefined);
              }
            } else {
              const chunk = result.value;
              if (firstOutputMs === undefined && reading.isOutput(chunk)) {
                firstOutputMs = call.elapsedMs();
              }
              usage = reading.usage(chunk) ?? usage;
            }
            return result;
          } catch (err) {
            // A read that the close ended is no error of the call.
            if (!closed) {
              settle("error", err);
            }
            throw err;
          }
        },
        async return(value?: unknown): Promise<IteratorResult<C>> {
          closed = true;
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

// The speech generator of every adapter that has one (`spec/v0.3.md` §7.5): the pre-flight, the request bodies
// and the answer, whole and as a stream.

import {
  CallSpec,
  type ErrorResponse,
  type HttpEgress,
  type ReadUsage,
  firstHeader,
  type OutboundRequest,
  type Stated,
  type StreamDecoder,
} from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { countedTokens } from "../observer.js";
import type { ProviderKind } from "../profile.js";
import { isBlank, refuseCancelledOrClosed, type SpeechGenerator, type SpeechStream } from "../provider.js";
import { SseParser, type SseEvent } from "../sse.js";
import {
  defined,
  parseSpeechRequest,
  type FinishReason,
  type JsonValue,
  type SpeechChunk,
  type SpeechFormat,
  type SpeechRequest,
  type SpeechResponse,
  type SpeechUsage,
  type TokenUsage,
} from "../types.js";
import { jsonCallBody, type CallBody } from "./call_body.js";
import { openAiDialectError, refuseUpstreamError } from "./errors.js";
import {
  asNonEmptyString,
  asRecord,
  entries,
  finishedGeminiCandidate,
  noAnswer,
  readGeminiCandidate,
  geminiTokenCounts,
  mergeCounts,
  parseVendorBody,
  parseVendorJson,
  strictBase64,
} from "./shared.js";

/** What the speech generator uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface SpeechConnection {
  readonly kind: ProviderKind;
  readonly egress: HttpEgress;
  isClosed(): boolean;
  url(request: SpeechRequest, stream: boolean): string;
  /** The headers without `content-type`, which the body decides. */
  headers(stream: boolean): Record<string, string>;
  body(request: SpeechRequest): CallBody;
  classifyError(resp: ErrorResponse, model: string): LlmClientError;
  read(raw: Uint8Array, contentType: string | null, request: SpeechRequest): SpeechResponse;
  /** The usage in the JSON of an answer. */
  readonly usage: ReadUsage;
  /**
   * The reader of a stream's body, given the `Content-Type` of its `2xx` head; `undefined` when the head says
   * the answer is not audio, which `read` then refuses whole.
   */
  decoder(contentType: string | null, request: SpeechRequest): StreamDecoder<SpeechChunk> | undefined;
}

export class HttpSpeechGenerator implements SpeechGenerator {
  readonly #connection: SpeechConnection;

  constructor(connection: SpeechConnection) {
    this.#connection = connection;
  }

  async generateSpeech(unchecked: SpeechRequest, signal?: AbortSignal): Promise<SpeechResponse> {
    const connection = this.#connection;
    const request = preflight(connection, unchecked, signal);
    return connection.egress.unary(
      signal,
      CallSpec.generateSpeech(request.model, connection.usage),
      requestBuilder(connection, request, false),
      (resp) => connection.classifyError(resp, request.model),
      (raw, type) => connection.read(raw, type, request),
      (response) => countedTokens(response.usage),
    );
  }

  async generateSpeechStream(unchecked: SpeechRequest, signal?: AbortSignal): Promise<SpeechStream> {
    const connection = this.#connection;
    const request = preflightStream(connection, unchecked, signal);
    const egress = connection.egress;
    const call = CallSpec.generateSpeechStream(request.model);
    const head = await egress.stream(
      signal,
      call,
      requestBuilder(connection, request, true),
      (resp) => connection.classifyError(resp, request.model),
    );
    const contentType = firstHeader(head.response.headers, "content-type");
    const decoder = connection.decoder(contentType, request);
    if (decoder === undefined) {
      throw await egress.refuseStream(signal, call, head, (raw) => {
        try {
          connection.read(raw, contentType, request);
        } catch (err) {
          return err instanceof LlmClientError ? err : LlmClientError.internal("reading the answer failed");
        }
        return LlmClientError.parse("the answer is not audio");
      });
    }
    return egress.createStream(head, [], signal, decoder);
  }
}

/**
 * Writes the request of a call at each attempt, once it is admitted (spec §6.2.1, step 2); the body is made and
 * checked before the first.
 */
function requestBuilder(
  connection: SpeechConnection,
  request: SpeechRequest,
  stream: boolean,
): () => OutboundRequest {
  const body = connection.body(request);
  return () => ({
    url: connection.url(request, stream),
    method: "POST",
    headers: { ...connection.headers(stream), "content-type": body.contentType },
    body: body.encode(),
  });
}

/**
 * The checks of `generateSpeechStream` before any HTTP call: those of `generateSpeech`, and wav on Gemini, whose
 * pieces do not join into one file.
 */
function preflightStream(
  connection: SpeechConnection,
  unchecked: SpeechRequest,
  signal: AbortSignal | undefined,
): SpeechRequest {
  const request = preflight(connection, unchecked, signal);
  if (connection.kind === "gemini" && request.format === "wav") {
    throw LlmClientError.configuration(
      "this provider cannot stream wav: the first piece of its stream is a whole WAV file and every later " +
        "piece raw samples; ask for pcm or mp3",
    );
  }
  return request;
}

/** The checks before any HTTP call, in the spec's order. */
function preflight(
  connection: SpeechConnection,
  unchecked: SpeechRequest,
  signal: AbortSignal | undefined,
): SpeechRequest {
  refuseCancelledOrClosed(signal, connection.isClosed());
  // A caller without types may pass anything.
  const request = parseSpeechRequest(unchecked);
  const { model, input, voice, instructions, speed } = request;
  if (isBlank(model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  if (input === "") {
    throw LlmClientError.configuration("request.input must not be empty");
  }
  if (voice === "") {
    throw LlmClientError.configuration("request.voice must not be empty");
  }
  if (instructions === "") {
    throw LlmClientError.configuration("request.instructions must not be empty");
  }
  if (speed !== undefined && !(Number.isFinite(speed) && speed > 0)) {
    throw LlmClientError.configuration("request.speed must be a finite number above 0");
  }
  if (speed !== undefined && connection.kind === "gemini") {
    throw LlmClientError.configuration(
      "this provider has no field for request.speed; ask for a pace in request.instructions",
    );
  }
  return request;
}

/** The body of `openai_compatible` and OpenRouter; `preferences` is OpenRouter's `provider` object. */
export function openAiSpeechBody(
  request: SpeechRequest,
  preferences: JsonValue | undefined,
): CallBody {
  const body = {
    model: request.model,
    input: request.input,
    response_format: request.format,
    ...defined("voice", request.voice),
    ...defined("instructions", request.instructions),
    ...defined("speed", request.speed),
    ...defined("provider", preferences),
  };
  return jsonCallBody(body, request);
}

export function geminiSpeechBody(request: SpeechRequest): CallBody {
  const { voice, instructions } = request;
  const part = {
    text: request.input,
    ...(instructions !== undefined ? { speechMetadata: { style: instructions } } : {}),
  };
  const body = {
    contents: [{ role: "user", parts: [part] }],
    generationConfig: {
      responseModalities: ["AUDIO"],
      ...(voice !== undefined
        ? { speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice } } } }
        : {}),
      responseFormat: { audio: { mimeType: geminiFormat(request.format) } },
    },
  };
  return jsonCallBody(body, request);
}

/** Gemini's name of an audio format; it has none for every format. */
function geminiFormat(format: SpeechFormat): string {
  switch (format) {
    case "wav":
      return "AUDIO_WAV";
    case "pcm":
      return "AUDIO_L16";
    case "mp3":
      return "AUDIO_MP3";
    case "opus":
    case "aac":
    case "flac":
      throw LlmClientError.configuration(
        `this provider cannot make ${format}; ask for wav, pcm or mp3`,
      );
    default:
      return assertNever(format, "unhandled SpeechFormat");
  }
}

/** The media type of a format, for an answer that does not state one. */
function formatType(format: SpeechFormat): string {
  switch (format) {
    case "wav":
      return "audio/wav";
    case "pcm":
      return "audio/pcm";
    case "mp3":
      return "audio/mpeg";
    case "opus":
      return "audio/ogg";
    case "aac":
      return "audio/aac";
    case "flac":
      return "audio/flac";
    default:
      return assertNever(format, "unhandled SpeechFormat");
  }
}

/** The type and subtype of a stated media type, in lower case (RFC 9110 §8.3.1). */
function essence(stated: string | undefined): string | undefined {
  return stated?.split(";")[0]?.trim().toLowerCase();
}

/** The `Content-Type` of an answer, or `undefined` when it states none. */
function statedType(contentType: string | null): string | undefined {
  return contentType?.trim() || undefined;
}

/**
 * The media type the head of an answer of OpenAI's dialect gives the audio, or `undefined` when the head says
 * the answer is not audio.
 */
export function audioType(contentType: string | null, format: SpeechFormat): string | undefined {
  const stated = statedType(contentType);
  const type = essence(stated);
  // RFC 9110 §8.3: what a recipient assumes without a type.
  if (type === undefined || type === "application/octet-stream") {
    return formatType(format);
  }
  return type.startsWith("audio/") ? stated : undefined;
}

/**
 * Reads an answer of OpenAI's dialect: the body is the audio, and its `Content-Type` says what it is. A
 * body not stated as audio that is a JSON object with a top-level `error` object is the upstream failure
 * of spec §7, classified as on every other call of the dialect.
 */
export function readAudio(
  raw: Uint8Array,
  contentType: string | null,
  { format, model }: SpeechRequest,
  kind: ProviderKind,
): SpeechResponse {
  const type = essence(statedType(contentType));
  if (type?.startsWith("audio/") !== true) {
    refuseUpstreamError(kind, jsonObjectOrUndefined(raw)?.["error"], (resp) => openAiDialectError(resp, model));
  }
  const mediaType = audioType(contentType, format);
  if (mediaType === undefined) {
    throw LlmClientError.parse(`the answer is ${type ?? ""}, not audio`);
  }
  if (raw.length === 0) {
    throw LlmClientError.parse("the answer has no audio");
  }
  // A copy: the egress may hand out a view of memory that others share.
  return { audio: new Uint8Array(raw), media_type: mediaType };
}

/** The body as a JSON object, or `undefined` when it is not one. */
function jsonObjectOrUndefined(raw: Uint8Array): Record<string, unknown> | undefined {
  try {
    return asRecord(parseVendorBody(raw, "speech"));
  } catch {
    return undefined;
  }
}

/** Reads an answer of Gemini; `finishReason` maps its reasons (spec §7). */
export function readGeminiSpeech(
  root: Record<string, unknown>,
  finishReason: (reason: string) => FinishReason,
): SpeechResponse {
  const candidate = finishedGeminiCandidate(root, "speech", finishReason);
  const files = inlineData(candidate);
  const [file] = files;
  if (file === undefined || files.length > 1) {
    throw LlmClientError.parse(`the answer has ${files.length} parts with audio, not one`);
  }
  const { mediaType, audio } = readAudioPart(file);
  return {
    audio,
    media_type: mediaType,
    ...defined("model", asNonEmptyString(root["modelVersion"])),
    ...defined("usage", speechUsage(root)),
  };
}

/** The `inlineData` of each part of a Gemini candidate. */
function inlineData(candidate: Record<string, unknown>): Array<Record<string, unknown>> {
  return entries(asRecord(candidate["content"])?.["parts"])
    .map((part) => asRecord(part["inlineData"]))
    .filter((file) => file !== undefined);
}

/** The media type and the bytes of one Gemini `inlineData` part. */
function readAudioPart(file: Record<string, unknown>): { mediaType: string; audio: Uint8Array } {
  const mediaType = asNonEmptyString(file["mimeType"]);
  if (mediaType === undefined) {
    throw LlmClientError.parse("the answer does not say what type the audio is");
  }
  const data = file["data"];
  const audio = typeof data === "string" ? strictBase64(data) : undefined;
  if (audio === undefined) {
    throw LlmClientError.parse("the audio of the answer is missing, empty or not base64");
  }
  return { mediaType, audio: new Uint8Array(audio) };
}

/** The tokens of a Gemini answer, `undefined` when it counts none. */
function speechUsage(root: Record<string, unknown>): SpeechUsage | undefined {
  const [inputTokens, outputTokens] = geminiTokenCounts(root);
  const usage = {
    ...defined("input_tokens", inputTokens),
    ...defined("output_tokens", outputTokens),
  };
  return Object.keys(usage).length > 0 ? usage : undefined;
}

/** Reads the body of an answer of OpenAI's dialect as audio of one media type. */
export class AudioDecoder implements StreamDecoder<SpeechChunk> {
  readonly #mediaType: string;
  #heard = false;

  constructor(mediaType: string) {
    this.#mediaType = mediaType;
  }

  push(bytes: Uint8Array, out: Stated<SpeechChunk>[]): void {
    if (bytes.length === 0) {
      return;
    }
    this.#heard = true;
    // A copy: the egress may hand out a view of memory that others share.
    const chunk = { kind: "audio", data: new Uint8Array(bytes), media_type: this.#mediaType } as const;
    out.push({ chunk, usage: undefined });
  }

  finish(out: Stated<SpeechChunk>[]): void {
    if (!this.#heard) {
      throw LlmClientError.parse("the answer has no audio");
    }
    out.push({ chunk: { kind: "end" }, usage: undefined });
  }

  /** Audio states no usage. */
  usage(): undefined {
    return undefined;
  }
}

/**
 * Reads Gemini's `streamGenerateContent` events: each `inlineData` part is a piece of the audio. An `error`
 * is refused by `refuseError`; `finishReason` maps Gemini's reasons (spec §7).
 */
export class GeminiSpeechDecoder implements StreamDecoder<SpeechChunk> {
  readonly #parser = new SseParser();
  readonly #finishReason: (reason: string) => FinishReason;
  readonly #refuseError: (error: unknown) => void;
  #model: string | undefined;
  /** The counts of `usageMetadata` so far. */
  #usage: Record<string, unknown> = {};
  #heard = false;
  #finished = false;

  constructor(
    finishReason: (reason: string) => FinishReason,
    refuseError: (error: unknown) => void,
  ) {
    this.#finishReason = finishReason;
    this.#refuseError = refuseError;
  }

  push(bytes: Uint8Array, out: Stated<SpeechChunk>[]): void {
    this.#events(this.#parser.pushBytes(bytes), out);
  }

  finish(out: Stated<SpeechChunk>[]): void {
    this.#events(this.#parser.finish(), out);
    if (!this.#heard) {
      throw LlmClientError.parse("the answer has no audio");
    }
    if (!this.#finished) {
      throw noAnswer("speech", "finishReason");
    }
    const chunk = {
      kind: "end",
      ...defined("model", this.#model),
      ...defined("usage", speechUsage({ usageMetadata: this.#usage })),
    } as const;
    out.push({ chunk, usage: this.usage() });
  }

  usage(): TokenUsage | undefined {
    return countedTokens(speechUsage({ usageMetadata: this.#usage }));
  }

  #events(events: readonly SseEvent[], out: Stated<SpeechChunk>[]): void {
    for (const event of events) {
      const data = event.data.trim();
      if (data.length > 0) {
        this.#event(data, out);
      }
    }
  }

  /** One event's JSON: an error ends the stream; else its model, usage and audio are taken. */
  #event(data: string, out: Stated<SpeechChunk>[]): void {
    const val = parseVendorJson(data, "Gemini SSE");
    const root = asRecord(val);
    if (root === undefined) {
      throw LlmClientError.parse("a Gemini SSE event is not a JSON object");
    }
    // Before anything that can fail: an event that fails states its usage too (spec §6.5).
    this.#usage = mergeCounts(this.#usage, asRecord(root["usageMetadata"]) ?? {});
    this.#refuseError(root["error"]);
    this.#model = asNonEmptyString(root["modelVersion"]) ?? this.#model;
    if (root["candidates"] === undefined && root["promptFeedback"] === undefined) {
      return;
    }
    const { candidate, finished } = readGeminiCandidate(root, "speech", this.#finishReason);
    // An event that fails gives none of its audio (spec §7).
    const files = inlineData(candidate).map(readAudioPart);
    this.#finished ||= finished;
    this.#heard ||= files.length > 0;
    const usage = this.usage();
    for (const { mediaType, audio } of files) {
      out.push({ chunk: { kind: "audio", data: audio, media_type: mediaType }, usage });
    }
  }
}

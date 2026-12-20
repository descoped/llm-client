// The speech generator of every adapter that has one (`spec/v0.1.md` §7.5): the pre-flight, the request bodies
// and the answer.

import { CallSpec, type ErrorResponse, type HttpEgress } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { countedTokens } from "../observer.js";
import type { ProviderKind } from "../profile.js";
import { isBlank, type SpeechGenerator } from "../provider.js";
import {
  parseSpeechRequest,
  type FinishReason,
  type JsonValue,
  type SpeechFormat,
  type SpeechRequest,
  type SpeechResponse,
} from "../types.js";
import { jsonCallBody, type CallBody } from "./call_body.js";
import {
  asNonEmptyString,
  asRecord,
  defined,
  entries,
  finishedGeminiCandidate,
  geminiTokenCounts,
  jsonAnswer,
  strictBase64,
} from "./shared.js";

/** What the speech generator uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface SpeechConnection {
  readonly kind: ProviderKind;
  readonly egress: HttpEgress;
  isClosed(): boolean;
  url(request: SpeechRequest): string;
  /** The headers without `content-type`, which the body decides. */
  headers(): Record<string, string>;
  body(request: SpeechRequest): CallBody;
  classifyError(resp: ErrorResponse, model: string): LlmClientError;
  read(raw: Uint8Array, contentType: string | null, request: SpeechRequest): SpeechResponse;
}

export class HttpSpeechGenerator implements SpeechGenerator {
  readonly #connection: SpeechConnection;

  constructor(connection: SpeechConnection) {
    this.#connection = connection;
  }

  async generateSpeech(unchecked: SpeechRequest, signal?: AbortSignal): Promise<SpeechResponse> {
    const connection = this.#connection;
    const request = preflight(connection, unchecked, signal);
    const { contentType, body } = connection.body(request);
    const url = connection.url(request);
    return connection.egress.unary(
      signal,
      CallSpec.generateSpeech(request.model),
      () => ({
        url,
        method: "POST",
        headers: { ...connection.headers(), "content-type": contentType },
        body,
      }),
      (resp) => connection.classifyError(resp, request.model),
      (raw, type) => connection.read(raw, type, request),
      (response) => countedTokens(response.usage),
    );
  }
}

/** The checks before any HTTP call, in the spec's order. */
function preflight(
  connection: SpeechConnection,
  unchecked: SpeechRequest,
  signal: AbortSignal | undefined,
): SpeechRequest {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }
  if (connection.isClosed()) {
    throw LlmClientError.configuration("provider has been closed");
  }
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

function geminiFormat(format: SpeechFormat): string {
  switch (format) {
    case "wav":
      return "AUDIO_WAV";
    case "pcm":
      return "AUDIO_L16";
    case "mp3":
      return "AUDIO_MP3";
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
    default:
      return assertNever(format, "unhandled SpeechFormat");
  }
}

/**
 * Reads an answer of OpenAI's dialect: the body is the audio, and its `Content-Type` says what it is. A
 * body not stated as audio that is a JSON object with a top-level `error` object is the upstream failure
 * of spec §7, which `upstreamError` classifies as on every other call of the dialect.
 */
export function readAudio(
  raw: Uint8Array,
  contentType: string | null,
  format: SpeechFormat,
  upstreamError: (error: Record<string, unknown>) => LlmClientError,
): SpeechResponse {
  const stated = contentType?.trim() || undefined;
  const essence = stated?.split(";")[0]?.trim().toLowerCase();
  if (essence?.startsWith("audio/") !== true) {
    const error = asRecord(jsonObjectOrUndefined(raw)?.["error"]);
    if (error !== undefined) {
      throw upstreamError(error);
    }
  }
  let mediaType: string;
  // RFC 9110 §8.3: what a recipient assumes without a type.
  if (essence === undefined || essence === "application/octet-stream") {
    mediaType = formatType(format);
  } else if (essence.startsWith("audio/") && stated !== undefined) {
    mediaType = stated;
  } else {
    throw LlmClientError.parse(`the answer is ${essence}, not audio`);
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
    return asRecord(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw)) as unknown);
  } catch {
    return undefined;
  }
}

/** Reads an answer of Gemini; `finishReason` maps its reasons (spec §7). */
export function readGeminiSpeech(
  raw: Uint8Array,
  finishReason: (reason: string | undefined) => FinishReason,
): SpeechResponse {
  const root = jsonAnswer(raw, "speech");
  const candidate = finishedGeminiCandidate(root, "speech", finishReason);
  const files = entries(asRecord(candidate["content"])?.["parts"])
    .map((part) => asRecord(part["inlineData"]))
    .filter((file) => file !== undefined);
  const [file] = files;
  if (file === undefined || files.length > 1) {
    throw LlmClientError.parse(`the answer has ${files.length} parts with audio, not one`);
  }
  const mediaType = asNonEmptyString(file["mimeType"]);
  if (mediaType === undefined) {
    throw LlmClientError.parse("the answer does not say what type the audio is");
  }
  const data = file["data"];
  const audio = typeof data === "string" ? strictBase64(data) : undefined;
  if (audio === undefined) {
    throw LlmClientError.parse("the audio of the answer is missing, empty or not base64");
  }
  const [inputTokens, outputTokens] = geminiTokenCounts(root);
  const usage = {
    ...defined("input_tokens", inputTokens),
    ...defined("output_tokens", outputTokens),
  };
  return {
    audio: new Uint8Array(audio),
    media_type: mediaType,
    ...defined("model", asNonEmptyString(root["modelVersion"])),
    ...(Object.keys(usage).length > 0 ? { usage } : {}),
  };
}

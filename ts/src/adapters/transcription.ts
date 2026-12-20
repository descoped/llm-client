// The transcriber of every adapter that has one (`spec/v0.1.md` §7.3): the pre-flight, the request bodies
// and the answer.

import { randomBytes } from "node:crypto";
import { CallSpec, type ErrorResponse, type HttpEgress } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { transcriptionTokens } from "../observer.js";
import type { ProviderKind } from "../profile.js";
import { isBlank, type Transcriber } from "../provider.js";
import {
  parseTranscriptionRequest,
  parseWireJson,
  type FinishReason,
  type JsonValue,
  type TranscriptionRequest,
  type TranscriptionResponse,
  type TranscriptSegment,
  type TranscriptWord,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  decodeUtf8Lossy,
  jsonBody,
  nonNegIntField,
  parseProtoSeconds,
  requireWellFormed,
  sumTokenCounts,
} from "./shared.js";

/** The recording after the pre-flight. */
export type Audio =
  | { readonly kind: "data"; readonly mediaType: string; readonly base64: string; readonly bytes: Buffer }
  | { readonly kind: "url"; readonly url: string };

export interface TranscriptionBody {
  readonly contentType: string;
  readonly body: string | Buffer;
}

/** What the transcriber uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface TranscriptionConnection {
  readonly kind: ProviderKind;
  readonly egress: HttpEgress;
  isClosed(): boolean;
  url(model: string): string;
  /** The headers without `content-type`, which the body decides. */
  headers(): Record<string, string>;
  body(request: TranscriptionRequest, audio: Audio): TranscriptionBody;
  classifyError(resp: ErrorResponse, model: string): LlmClientError;
  read(raw: Uint8Array, request: TranscriptionRequest): TranscriptionResponse;
}

export class HttpTranscriber implements Transcriber {
  readonly #connection: TranscriptionConnection;

  constructor(connection: TranscriptionConnection) {
    this.#connection = connection;
  }

  async transcribe(
    request: TranscriptionRequest,
    signal?: AbortSignal,
  ): Promise<TranscriptionResponse> {
    const connection = this.#connection;
    const audio = preflight(connection, request, signal);
    const { contentType, body } = connection.body(request, audio);
    const url = connection.url(request.model);
    return connection.egress.unary(
      signal,
      CallSpec.transcribe(request.model),
      () => ({
        url,
        method: "POST",
        headers: { ...connection.headers(), "content-type": contentType },
        body,
      }),
      (resp) => connection.classifyError(resp, request.model),
      (raw) => complete(request, connection.read(raw, request)),
      (response) => transcriptionTokens(response.usage),
    );
  }
}

/** The fields a provider takes; a request with another one is refused. */
interface Fields {
  readonly url: boolean;
  readonly oneLanguage: boolean;
  readonly vocabulary: boolean;
  readonly prompt: boolean;
  readonly speakers: boolean;
}

function fieldsOf(kind: ProviderKind): Fields {
  switch (kind) {
    case "openai":
      return { url: false, oneLanguage: false, vocabulary: true, prompt: true, speakers: false };
    case "openai_compatible":
      return { url: false, oneLanguage: true, vocabulary: false, prompt: true, speakers: false };
    case "openrouter":
      return { url: true, oneLanguage: true, vocabulary: true, prompt: true, speakers: true };
    case "gemini":
      return { url: true, oneLanguage: false, vocabulary: true, prompt: false, speakers: true };
    case "anthropic":
      throw LlmClientError.configuration("anthropic has no speech to text");
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

const AUDIO_TYPE = /^audio\/[A-Za-z0-9!#$&\-^_.+]+$/i;

/** The checks before any HTTP call, in the spec's order. */
function preflight(
  connection: TranscriptionConnection,
  request: TranscriptionRequest,
  signal: AbortSignal | undefined,
): Audio {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }
  if (connection.isClosed()) {
    throw LlmClientError.configuration("provider has been closed");
  }
  // A caller without types may pass anything.
  const { model, audio, languages = [], vocabulary = [], prompt, speakers } = parseTranscriptionRequest(request);
  if (isBlank(model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  if (languages.includes("")) {
    throw LlmClientError.configuration("request.languages must not hold an empty code");
  }
  if (vocabulary.includes("")) {
    throw LlmClientError.configuration("request.vocabulary must not hold an empty word");
  }
  if (prompt === "") {
    throw LlmClientError.configuration("request.prompt must not be empty");
  }
  const fields = fieldsOf(connection.kind);
  if (fields.oneLanguage && languages.length > 1) {
    throw LlmClientError.configuration("this provider takes one language");
  }
  if (!fields.vocabulary && vocabulary.length > 0) {
    throw LlmClientError.configuration("this provider has no field for request.vocabulary");
  }
  if (!fields.prompt && prompt !== undefined) {
    throw LlmClientError.configuration("this provider has no field for request.prompt");
  }
  if (!fields.speakers && speakers) {
    throw LlmClientError.configuration("this provider has no field for request.speakers");
  }
  switch (audio.kind) {
    case "url":
      if (!fields.url) {
        throw LlmClientError.configuration(
          "this provider takes a recording only as base64 data, not by URL",
        );
      }
      if (isBlank(audio.url)) {
        throw LlmClientError.configuration("the url of a recording must not be empty");
      }
      return { kind: "url", url: audio.url };
    case "base64": {
      if (!AUDIO_TYPE.test(audio.media_type)) {
        throw LlmClientError.configuration(
          "a recording must have an audio media type, such as audio/wav",
        );
      }
      if (connection.kind !== "gemini" && audioFormat(audio.media_type) === undefined) {
        throw LlmClientError.configuration(
          "this provider reads the format from the file name, and the recording's media type has none",
        );
      }
      const bytes = Buffer.from(audio.data, "base64");
      // `Buffer.from` skips what is not base64, so the bytes are written back to compare.
      if (bytes.length === 0 || bytes.toString("base64") !== audio.data) {
        throw LlmClientError.configuration("the data of a recording must be base64 and not empty");
      }
      return { kind: "data", mediaType: audio.media_type, base64: audio.data, bytes };
    }
    default:
      return assertNever(audio, "unhandled MediaSource");
  }
}

/** The ending of a file of this media type, which is also OpenRouter's `format`. */
function audioFormat(mediaType: string): string | undefined {
  switch (mediaType.toLowerCase()) {
    case "audio/mpeg":
    case "audio/mp3":
      return "mp3";
    case "audio/wav":
    case "audio/x-wav":
    case "audio/wave":
    case "audio/vnd.wave":
      return "wav";
    case "audio/flac":
    case "audio/x-flac":
      return "flac";
    case "audio/ogg":
      return "ogg";
    case "audio/webm":
      return "webm";
    case "audio/mp4":
    case "audio/m4a":
    case "audio/x-m4a":
      return "m4a";
    default:
      return undefined;
  }
}

/** The `multipart/form-data` body (RFC 7578) of OpenAI's dialect. */
export function openAiTranscriptionBody(
  request: TranscriptionRequest,
  audio: Audio,
  languageField: "language" | "languages[]",
): TranscriptionBody {
  if (audio.kind === "url") {
    throw LlmClientError.configuration(
      "this provider takes a recording only as base64 data, not by URL",
    );
  }
  const fields: Array<readonly [string, string]> = [["model", request.model]];
  if (request.prompt !== undefined) {
    fields.push(["prompt", request.prompt]);
  }
  for (const language of request.languages ?? []) {
    fields.push([languageField, language]);
  }
  for (const word of request.vocabulary ?? []) {
    fields.push(["keywords[]", word]);
  }
  if (request.word_timestamps) {
    fields.push(["response_format", "verbose_json"], ["timestamp_granularities[]", "word"]);
  }
  const boundary = randomBytes(32).toString("hex");
  const head = fields
    .map(
      ([name, value]) =>
        `--${boundary}\r\nContent-Disposition: form-data; name="${name}"\r\n\r\n${requireWellFormed(value)}\r\n`,
    )
    .join("");
  const file =
    `--${boundary}\r\nContent-Disposition: form-data; name="file"; ` +
    `filename="audio.${audioFormat(audio.mediaType)}"\r\nContent-Type: ${audio.mediaType}\r\n\r\n`;
  return {
    contentType: `multipart/form-data; boundary=${boundary}`,
    body: Buffer.concat([
      Buffer.from(head + file),
      audio.bytes,
      Buffer.from(`\r\n--${boundary}--\r\n`),
    ]),
  };
}

/** `preferences` is OpenRouter's `provider` object. */
export function openRouterTranscriptionBody(
  request: TranscriptionRequest,
  audio: Audio,
  preferences: JsonValue | undefined,
): TranscriptionBody {
  const { languages = [], vocabulary = [], prompt } = request;
  return json({
    model: request.model,
    input_audio:
      audio.kind === "url"
        ? { url: audio.url }
        : { data: audio.base64, format: audioFormat(audio.mediaType) },
    ...(languages.length > 0 ? { language: languages[0] } : {}),
    ...(vocabulary.length > 0 ? { keyterms: vocabulary } : {}),
    ...(prompt !== undefined ? { prompt } : {}),
    ...(request.word_timestamps || request.speakers ? { response_format: "verbose_json" } : {}),
    ...(request.word_timestamps ? { timestamp_granularities: ["word"] } : {}),
    ...(request.speakers ? { diarize: true } : {}),
    ...(preferences !== undefined ? { provider: preferences } : {}),
  });
}

export function geminiTranscriptionBody(
  request: TranscriptionRequest,
  audio: Audio,
): TranscriptionBody {
  const { languages = [], vocabulary = [] } = request;
  const part =
    audio.kind === "url"
      ? { fileData: { fileUri: audio.url } }
      : { inlineData: { mimeType: audio.mediaType, data: audio.base64 } };
  return json({
    contents: [{ role: "user", parts: [part] }],
    generationConfig: {
      audioTranscriptionConfig: {
        ...(languages.length > 0 ? { languageCodes: languages } : {}),
        ...(vocabulary.length > 0 ? { customVocabulary: vocabulary } : {}),
        ...(request.word_timestamps ? { wordTimestamp: true } : {}),
        ...(request.speakers ? { diarization: true } : {}),
      },
    },
  });
}

function json(body: Record<string, unknown>): TranscriptionBody {
  return { contentType: "application/json", body: jsonBody(body) };
}

/** The answer's JSON object. */
export function transcriptionAnswer(raw: Uint8Array): Record<string, unknown> {
  let val: unknown;
  try {
    val = parseWireJson(decodeUtf8Lossy(raw));
  } catch (err) {
    throw LlmClientError.parse(
      `invalid transcription JSON: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  const root = asRecord(val);
  if (root === undefined) {
    throw LlmClientError.parse("the transcription answer is not a JSON object");
  }
  return root;
}

/** The transcript in an answer of OpenAI's dialect; the caller has handled an error object. */
export function readOpenAiTranscript(root: Record<string, unknown>): TranscriptionResponse {
  const text = root["text"];
  if (typeof text !== "string") {
    throw LlmClientError.parse("the transcription answer has no text");
  }
  const codes = entries(root["languages"]).map((l) => asNonEmptyString(l["code"]));
  const languages = codes.filter((code) => code !== undefined);
  const language = asNonEmptyString(root["language"]);
  if (languages.length === 0 && language !== undefined) {
    languages.push(language);
  }
  const segments = entries(root["segments"]).map((s): TranscriptSegment => {
    if (typeof s["text"] !== "string") {
      throw LlmClientError.parse("a segment has no text");
    }
    return {
      text: s["text"],
      ...defined("start", seconds(s["start"])),
      ...defined("end", seconds(s["end"])),
      ...defined("speaker", speakerOf(s)),
    };
  });
  const words = entries(root["words"]).map((w) =>
    word(w, seconds(w["start"]), seconds(w["end"]), speakerOf(w)),
  );
  const counts = asRecord(root["usage"]);
  const audioSeconds = counts?.["seconds"];
  return {
    text,
    languages,
    segments,
    words,
    ...defined("model", asNonEmptyString(root["model"])),
    ...usage(
      typeof audioSeconds === "number" && audioSeconds >= 0 ? audioSeconds : undefined,
      nonNegIntField(counts, "input_tokens"),
      nonNegIntField(counts, "output_tokens"),
    ),
  };
}

/** The transcript in an answer of Gemini; `finishReason` maps its reasons (spec §7). */
export function parseGeminiTranscript(
  raw: Uint8Array,
  finishReason: (reason: string | undefined) => FinishReason,
): TranscriptionResponse {
  const root = transcriptionAnswer(raw);
  const candidate = entries(root["candidates"])[0];
  const blocked = asNonEmptyString(asRecord(root["promptFeedback"])?.["blockReason"]);
  if (candidate === undefined && blocked === undefined) {
    throw LlmClientError.parse("the transcription answer has no candidate");
  }
  const finish = finishReason(
    candidate === undefined ? blocked : asNonEmptyString(candidate["finishReason"]),
  );
  if (finish.kind === "filtered") {
    throw LlmClientError.filtered(finish.reason);
  }
  if (finish.kind === "max_tokens") {
    throw LlmClientError.parse("the transcript is cut off at the model's output limit");
  }
  const segments: TranscriptSegment[] = [];
  const words: TranscriptWord[] = [];
  for (const part of entries(asRecord(candidate?.["content"])?.["parts"])) {
    const heard = asRecord(part["audioTranscription"]);
    if (heard === undefined) {
      if (asNonEmptyString(part["text"]) !== undefined) {
        throw LlmClientError.parse(
          "the model answered with text instead of a transcript: it does not transcribe",
        );
      }
      continue;
    }
    const speaker = asNonEmptyString(heard["speakerLabel"]);
    segments.push({
      text: asNonEmptyString(heard["text"]) ?? "",
      ...defined("speaker", speaker),
      ...defined("language", asNonEmptyString(heard["languageCode"])),
    });
    for (const w of entries(heard["words"])) {
      words.push(word(w, parseProtoSeconds(w["startOffset"]), parseProtoSeconds(w["endOffset"]), speaker));
    }
  }
  const languages = segments.map((s) => s.language).filter((l) => l !== undefined);
  const metadata = asRecord(root["usageMetadata"]);
  return {
    text: segments
      .map((s) => s.text)
      .filter((t) => t !== "")
      .join(" "),
    languages: [...new Set(languages)],
    segments,
    words,
    ...defined("model", asNonEmptyString(root["modelVersion"])),
    ...usage(
      undefined,
      sumOf(metadata, "promptTokenCount", "toolUsePromptTokenCount"),
      sumOf(metadata, "candidatesTokenCount", "thoughtsTokenCount"),
    ),
  };
}

/** Refuses a transcript without what was asked for: a server may ignore a field it does not know. */
function complete(
  request: TranscriptionRequest,
  response: TranscriptionResponse,
): TranscriptionResponse {
  const { text, segments, words } = response;
  if (text !== "" && request.word_timestamps && words.length === 0) {
    throw LlmClientError.parse("the transcript has no word times, which were asked for");
  }
  if (text !== "" && request.speakers && ![...segments, ...words].some((s) => s.speaker !== undefined)) {
    throw LlmClientError.parse("the transcript names no speaker, which was asked for");
  }
  return response;
}

/** The objects of a list; another entry is an object without fields, so what it lacks is refused. */
function entries(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value) ? value.map((entry) => asRecord(entry) ?? {}) : [];
}

function defined<K extends string, V>(key: K, value: V | undefined): { readonly [P in K]?: V } {
  return (value === undefined ? {} : { [key]: value }) as { readonly [P in K]?: V };
}

/** Seconds as a JSON number; absent when there is none. */
function seconds(value: unknown): number | undefined {
  if (value === undefined || value === null) {
    return undefined;
  }
  if (typeof value !== "number" || !(value >= 0)) {
    throw LlmClientError.parse("a time of the transcript is no time");
  }
  return value;
}

function word(
  entry: Record<string, unknown>,
  start: number | undefined,
  end: number | undefined,
  speaker: string | undefined,
): TranscriptWord {
  const text = asNonEmptyString(entry["word"]);
  if (text === undefined || start === undefined || end === undefined) {
    throw LlmClientError.parse("a word of the transcript lacks its text or a time");
  }
  return { text, start, end, ...defined("speaker", speaker) };
}

/** The provider's label, or else its number for the speaker. */
function speakerOf(entry: Record<string, unknown>): string | undefined {
  return (
    asNonEmptyString(entry["speaker_label"]) ??
    asNonEmptyString(entry["speaker"]) ??
    nonNegIntField(entry, "speaker")?.toString()
  );
}

/** The sum of the named counts, or `undefined` when there is none of them. */
function sumOf(
  counts: Record<string, unknown> | undefined,
  ...names: readonly string[]
): number | undefined {
  const found = names.map((name) => nonNegIntField(counts, name)).filter((n) => n !== undefined);
  return found.length > 0 ? sumTokenCounts(...found) : undefined;
}

function usage(
  audioSeconds: number | undefined,
  inputTokens: number | undefined,
  outputTokens: number | undefined,
): Pick<TranscriptionResponse, "usage"> {
  const counts = {
    ...defined("audio_seconds", audioSeconds),
    ...defined("input_tokens", inputTokens),
    ...defined("output_tokens", outputTokens),
  };
  return Object.keys(counts).length > 0 ? { usage: counts } : {};
}

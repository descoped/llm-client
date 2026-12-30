// The JSON form of the types a caller sends and receives (`spec/v0.3.md` §1.5): the writers, and the readers of the
// responses and `ModelInfo`. The readers of the requests and the chunks are beside their types.

import type {
  Answer,
  ChoiceProbability,
  DecisionRequest,
  DecisionResponse,
  DecisionState,
  DecisionUsage,
  Question,
  StatePart,
} from "./decision.js";
import { LlmClientError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import {
  ALL_CHAT_CAPABILITIES,
  assertObject,
  defined,
  optionalArray,
  optionalBoolean,
  optionalField,
  optionalFiniteNumber,
  optionalNonNegInt,
  optionalString,
  parseReasoningEffort,
  parseStrings,
  parseUpstreamRoute,
  rejectUnknownKeys,
  requireFiniteNumber,
  requireJsonObject,
  requireNonNegInt,
  requireString,
  type Citation,
  type ComputerUse,
  type ContentBlock,
  type EmbeddingRequest,
  type EmbeddingResponse,
  type FinishReason,
  type GeneratedImage,
  type ImageRequest,
  type ImageResponse,
  type ImageUsage,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type MediaSource,
  type ModelInfo,
  type ModelSpec,
  type ProviderTool,
  type ResponseFormat,
  type SafetyCategory,
  type Sampling,
  type SpeechChunk,
  type SpeechRequest,
  type SpeechResponse,
  type SpeechUsage,
  type StreamingChunk,
  type TokenUsage,
  type ToolChoice,
  type TranscriptionRequest,
  type TranscriptionResponse,
  type TranscriptSegment,
  type TranscriptWord,
  type UpstreamRoute,
} from "./types.js";

// ---------------------------------------------------------------------------
// Writers
// ---------------------------------------------------------------------------

/** The entry of a list whose default is `[]`, which is left out. */
function nonEmptyList<K extends string, T>(
  key: K,
  list: readonly T[] | undefined,
): { readonly [P in K]?: readonly T[] } {
  return defined(key, list !== undefined && list.length > 0 ? list : undefined);
}

/** The entry of an object whose default is `{}`, which is left out. */
function nonEmptyObject<K extends string>(key: K, object: JsonObject | undefined): { readonly [P in K]?: JsonObject } {
  return defined(key, object !== undefined && Object.keys(object).length > 0 ? object : undefined);
}

/** The entry of a flag whose default is `false`, which is left out. */
function flag<K extends string>(key: K, on: boolean | undefined): { readonly [P in K]?: boolean } {
  return defined(key, on === true ? on : undefined);
}

function serializeMediaSource(source: MediaSource): JsonObject {
  switch (source.kind) {
    case "base64":
      return { kind: "base64", media_type: source.media_type, data: source.data };
    case "url":
      return { kind: "url", url: source.url };
    default:
      return assertNever(source, "unhandled MediaSource");
  }
}

function serializeCitation(citation: Citation): JsonObject {
  return {
    ...defined("url", citation.url),
    ...defined("file_id", citation.file_id),
    ...defined("container_id", citation.container_id),
    ...defined("title", citation.title),
    ...defined("cited_text", citation.cited_text),
    ...defined("page", citation.page),
    ...defined("start", citation.start),
    ...defined("end", citation.end),
    ...defined("encrypted", citation.encrypted),
  };
}

function serializeContentBlock(block: ContentBlock): JsonObject {
  switch (block.kind) {
    case "text":
      return {
        kind: "text",
        text: block.text,
        ...nonEmptyList("citations", block.citations?.map(serializeCitation)),
        ...defined("phase", block.phase),
        ...defined("signature", block.signature),
      };
    case "image":
      return { kind: "image", source: serializeMediaSource(block.source) };
    case "document":
      return {
        kind: "document",
        source: serializeMediaSource(block.source),
        ...defined("filename", block.filename),
      };
    case "tool_use":
      return {
        kind: "tool_use",
        id: block.id,
        name: block.name,
        input: block.input,
        ...defined("toolset", block.toolset),
        ...defined("signature", block.signature),
        ...defined("namespace", block.namespace),
      };
    case "tool_result":
      return {
        kind: "tool_result",
        tool_use_id: block.tool_use_id,
        output: block.output,
        is_error: block.is_error,
        ...nonEmptyList("media", block.media?.map(serializeContentBlock)),
        ...defined("data", block.data),
      };
    case "thinking":
      return {
        kind: "thinking",
        text: block.text,
        ...defined("signature", block.signature),
        ...defined("encrypted", block.encrypted),
        ...defined("provider", block.provider),
      };
    case "redacted_thinking":
      return { kind: "redacted_thinking", data: block.data };
    case "provider_tool":
      return { kind: "provider_tool", provider: block.provider, data: block.data };
    default:
      return assertNever(block, "unhandled ContentBlock");
  }
}

function serializeComputerUse(computerUse: ComputerUse): JsonObject {
  return {
    environment: computerUse.environment,
    ...nonEmptyList("excluded_actions", computerUse.excluded_actions),
  };
}

function serializeProviderTool(tool: ProviderTool): JsonObject {
  switch (tool.kind) {
    case "web_search":
    case "web_fetch":
      return serializeWebTool(tool);
    case "code_execution":
      return { kind: tool.kind, ...defined("container", tool.container) };
    case "file_search":
      return {
        kind: tool.kind,
        stores: tool.stores,
        ...defined("max_results", tool.max_results),
        ...defined("filter", tool.filter),
      };
    case "mcp":
      // An `authorization` is a secret and never part of the JSON form (spec §1.6, §2.4).
      return {
        kind: tool.kind,
        servers: tool.servers.map((server) => ({
          name: server.name,
          url: server.url,
          ...defined("allowed_tools", server.allowed_tools),
          ...defined("defer_loading", server.defer_loading),
        })),
      };
    case "tool_search":
      return { kind: tool.kind };
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

function serializeWebTool(
  tool: Extract<ProviderTool, { kind: "web_search" | "web_fetch" }>,
): JsonObject {
  const common = {
    kind: tool.kind,
    ...defined("max_uses", tool.max_uses),
    ...defined("allowed_domains", tool.allowed_domains),
    ...defined("blocked_domains", tool.blocked_domains),
  };
  switch (tool.kind) {
    case "web_search": {
      const place = tool.user_location;
      return {
        ...common,
        ...(place !== undefined
          ? {
              user_location: {
                ...defined("city", place.city),
                ...defined("region", place.region),
                ...defined("country", place.country),
                ...defined("timezone", place.timezone),
              },
            }
          : {}),
        ...(tool.time_range !== undefined
          ? { time_range: { start: tool.time_range.start, end: tool.time_range.end } }
          : {}),
      };
    }
    case "web_fetch":
      return { ...common, ...defined("max_content_tokens", tool.max_content_tokens) };
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

function serializeToolChoice(tc: ToolChoice): JsonObject {
  switch (tc.kind) {
    case "auto":
    case "none":
    case "required":
      return { kind: tc.kind };
    case "tool":
      return { kind: "tool", name: tc.name };
    default:
      return assertNever(tc, "unhandled ToolChoice");
  }
}

function serializeResponseFormat(rf: ResponseFormat): JsonObject {
  switch (rf.kind) {
    case "auto":
      return { kind: "auto" };
    case "json_schema":
      return { kind: "json_schema", name: rf.name, schema: rf.schema };
    default:
      return assertNever(rf, "unhandled ResponseFormat");
  }
}

function serializeSampling(sampling: Sampling): JsonObject {
  return {
    ...defined("temperature", sampling.temperature),
    ...defined("top_p", sampling.top_p),
    ...defined("top_k", sampling.top_k),
  };
}

/** The JSON form of an `LlmRequest`, which its digest is taken over. */
export function requestToJson(request: LlmRequest): JsonObject {
  return {
    model: request.model,
    messages: request.messages.map((m) => ({
      role: m.role,
      content: m.content.map(serializeContentBlock),
    })),
    max_tokens: request.max_tokens,
    tools: request.tools.map((t) => ({
      name: t.name,
      description: t.description,
      input_schema: t.input_schema,
      ...(t.strict !== undefined ? { strict: t.strict } : {}),
      ...(t.defer_loading !== undefined ? { defer_loading: t.defer_loading } : {}),
    })),
    ...nonEmptyList("provider_tools", request.provider_tools?.map(serializeProviderTool)),
    ...(request.computer_use !== undefined
      ? { computer_use: serializeComputerUse(request.computer_use) }
      : {}),
    ...(request.tool_choice !== undefined
      ? { tool_choice: serializeToolChoice(request.tool_choice) }
      : {}),
    response_format: serializeResponseFormat(request.response_format),
    sampling: serializeSampling(request.sampling),
    ...(request.reasoning !== undefined ? { reasoning: request.reasoning } : {}),
    ...flag("prompt_caching", request.prompt_caching),
    ...nonEmptyObject("provider_options", request.provider_options),
  };
}

/** The entries of `fields` that `value` has, in that order; each is written as it is. */
function present<T extends object, K extends keyof T & string>(
  value: T,
  ...fields: readonly K[]
): { readonly [P in K]?: T[P] } {
  const out: { [P in K]?: T[P] } = {};
  for (const field of fields) {
    if (value[field] !== undefined) {
      out[field] = value[field];
    }
  }
  return out;
}

function serializeUpstreamRoute(route: UpstreamRoute): JsonObject {
  return present(route, "settled_cost_usd", "provider_receipt");
}

function serializeTokenUsage(usage: TokenUsage): JsonObject {
  return {
    ...present(usage, "input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "web_search_requests"),
    ...nonEmptyObject("vendor", usage.vendor),
  };
}

function serializeSafetyCategory(category: SafetyCategory): JsonObject {
  switch (category.kind) {
    case "safety":
    case "recitation":
    case "blocklist":
    case "prohibited_content":
    case "sensitive_pii":
    case "cyber":
    case "bio":
    case "frontier_llm":
    case "general_harms":
      return { kind: category.kind };
    case "other":
      return { kind: "other", reason: category.reason };
    default:
      return assertNever(category, "unhandled SafetyCategory");
  }
}

function serializeFinishReason(reason: FinishReason): JsonObject {
  switch (reason.kind) {
    case "end_turn":
    case "max_tokens":
    case "stop_sequence":
    case "tool_use":
    case "paused":
    case "malformed_output":
      return { kind: reason.kind };
    case "filtered":
      return { kind: "filtered", reason: serializeSafetyCategory(reason.reason) };
    default:
      return assertNever(reason, "unhandled FinishReason");
  }
}

/** The JSON form of an `LlmResponse`; `parseLlmResponse` reads it. */
export function responseToJson(response: LlmResponse): JsonObject {
  return {
    content: response.content.map(serializeContentBlock),
    finish_reason: serializeFinishReason(response.finish_reason),
    ...defined("usage", response.usage && serializeTokenUsage(response.usage)),
    model_id: response.model_id,
    ...defined("service_tier", response.service_tier),
    ...defined("upstream_route", response.upstream_route && serializeUpstreamRoute(response.upstream_route)),
  };
}

/** The JSON form of a `StreamingChunk`; `parseStreamingChunk` reads it. */
export function streamingChunkToJson(chunk: StreamingChunk): JsonObject {
  switch (chunk.kind) {
    case "text_delta":
      return { kind: chunk.kind, text: chunk.text, ...defined("phase", chunk.phase) };
    case "text_signature":
    case "tool_use_signature":
      return { kind: chunk.kind, signature: chunk.signature };
    case "text_stop":
    case "thinking_stop":
    case "tool_use_stop":
      return { kind: chunk.kind };
    case "citation":
      return { kind: chunk.kind, citation: serializeCitation(chunk.citation) };
    case "thinking_delta":
      return { kind: chunk.kind, text: chunk.text };
    case "thinking_signature":
      return { kind: chunk.kind, provider: chunk.provider, signature: chunk.signature };
    case "thinking_encrypted":
      return { kind: chunk.kind, provider: chunk.provider, encrypted: chunk.encrypted };
    case "redacted_thinking":
      return { kind: chunk.kind, data: chunk.data };
    case "provider_tool":
      return { kind: chunk.kind, provider: chunk.provider, data: chunk.data };
    case "tool_use_start":
      return { kind: chunk.kind, id: chunk.id, name: chunk.name, ...present(chunk, "toolset", "namespace") };
    case "tool_use_delta":
      return { kind: chunk.kind, partial_args: chunk.partial_args };
    case "message_delta":
      return {
        kind: chunk.kind,
        ...defined("finish_reason", chunk.finish_reason && serializeFinishReason(chunk.finish_reason)),
        ...defined("usage", chunk.usage && serializeTokenUsage(chunk.usage)),
        ...defined("service_tier", chunk.service_tier),
      };
    case "model_id":
      return { kind: chunk.kind, model: chunk.model };
    case "upstream_route":
      return { kind: chunk.kind, route: serializeUpstreamRoute(chunk.route) };
    default:
      return assertNever(chunk, "unhandled StreamingChunk");
  }
}

/** The JSON form of an `EmbeddingRequest`; `parseEmbeddingRequest` reads it. */
export function embeddingRequestToJson(request: EmbeddingRequest): JsonObject {
  return {
    model: request.model,
    inputs: request.inputs,
    ...present(request, "dimensions", "input_type"),
    ...nonEmptyObject("provider_options", request.provider_options),
  };
}

/**
 * A binary32 value as the number that JSON writes with the fewest digits: `0.1`, not `0.10000000149011612`. No value
 * needs more than nine. Below a power of two the values lie closer together than above it, so the nearest decimal can
 * miss where the next one up does not.
 */
function shortestFloat32(value: number): number {
  for (let digits = 1; digits < 9; digits++) {
    const nearest = value.toExponential(digits - 1);
    if (Math.fround(Number(nearest)) === value) {
      return Number(nearest);
    }
    const [mantissa = "", exponent = ""] = nearest.split("e");
    const up = Number(mantissa.replace(".", "")) + Math.sign(value);
    const next = Number(`${up}e${Number(exponent) - digits + 1}`);
    if (Math.fround(next) === value) {
      return next;
    }
  }
  return Number(value.toPrecision(9));
}

/** The JSON form of an `EmbeddingResponse`; `parseEmbeddingResponse` reads it. */
export function embeddingResponseToJson(response: EmbeddingResponse): JsonObject {
  return {
    embeddings: response.embeddings.map((vector) => Array.from(vector, shortestFloat32)),
    ...defined("model", response.model),
    ...defined("usage", response.usage && { input_tokens: response.usage.input_tokens }),
    ...defined("upstream_route", response.upstream_route && serializeUpstreamRoute(response.upstream_route)),
  };
}

/** The JSON form of a `TranscriptionRequest`; `parseTranscriptionRequest` reads it. */
export function transcriptionRequestToJson(request: TranscriptionRequest): JsonObject {
  return {
    model: request.model,
    audio: serializeMediaSource(request.audio),
    ...nonEmptyList("languages", request.languages),
    ...nonEmptyList("vocabulary", request.vocabulary),
    ...defined("prompt", request.prompt),
    ...flag("word_timestamps", request.word_timestamps),
    ...flag("speakers", request.speakers),
    ...nonEmptyObject("provider_options", request.provider_options),
  };
}

/** The JSON form of a `TranscriptionResponse`; `parseTranscriptionResponse` reads it. */
export function transcriptionResponseToJson(response: TranscriptionResponse): JsonObject {
  return {
    text: response.text,
    languages: response.languages,
    segments: response.segments.map((segment) => ({
      text: segment.text,
      ...present(segment, "start", "end", "speaker", "language"),
    })),
    words: response.words.map((word) => ({
      text: word.text,
      start: word.start,
      end: word.end,
      ...defined("speaker", word.speaker),
    })),
    ...defined("model", response.model),
    ...defined("usage", response.usage && present(response.usage, "audio_seconds", "input_tokens", "output_tokens")),
    ...defined("upstream_route", response.upstream_route && serializeUpstreamRoute(response.upstream_route)),
  };
}

/** The JSON form of an `ImageRequest`; `parseImageRequest` reads it. */
export function imageRequestToJson(request: ImageRequest): JsonObject {
  return {
    model: request.model,
    prompt: request.prompt,
    ...nonEmptyList("images", request.images?.map(serializeMediaSource)),
    ...defined("size", request.size && { width: request.size.width, height: request.size.height }),
    ...present(request, "aspect_ratio", "resolution", "quality", "background", "output_format", "count", "seed"),
    ...nonEmptyObject("provider_options", request.provider_options),
  };
}

function bytesToBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
}

/** The JSON form of an `ImageResponse`, the bytes as base64; `parseImageResponse` reads it. */
export function imageResponseToJson(response: ImageResponse): JsonObject {
  return {
    images: response.images.map((image) => ({ media_type: image.media_type, data: bytesToBase64(image.data) })),
    ...defined("model", response.model),
    ...defined("usage", response.usage && present(response.usage, "input_tokens", "output_tokens")),
    ...defined("upstream_route", response.upstream_route && serializeUpstreamRoute(response.upstream_route)),
  };
}

/** The JSON form of a `SpeechRequest`; `parseSpeechRequest` reads it. */
export function speechRequestToJson(request: SpeechRequest): JsonObject {
  return {
    model: request.model,
    input: request.input,
    format: request.format,
    ...present(request, "voice", "instructions", "speed"),
    ...nonEmptyObject("provider_options", request.provider_options),
  };
}

/** The JSON form of a `SpeechResponse`, the audio as base64; `parseSpeechResponse` reads it. */
export function speechResponseToJson(response: SpeechResponse): JsonObject {
  return {
    audio: bytesToBase64(response.audio),
    media_type: response.media_type,
    ...defined("model", response.model),
    ...defined("usage", response.usage && present(response.usage, "input_tokens", "output_tokens")),
  };
}

/** The JSON form of a `SpeechChunk`, the audio as base64; `parseSpeechChunk` reads it. */
export function speechChunkToJson(chunk: SpeechChunk): JsonObject {
  switch (chunk.kind) {
    case "audio":
      return { kind: chunk.kind, data: bytesToBase64(chunk.data), media_type: chunk.media_type };
    case "end":
      return {
        kind: chunk.kind,
        ...defined("model", chunk.model),
        ...defined("usage", chunk.usage && present(chunk.usage, "input_tokens", "output_tokens")),
      };
    default:
      return assertNever(chunk, "unhandled SpeechChunk");
  }
}

function serializeStatePart(part: StatePart): JsonObject {
  switch (part.kind) {
    case "text":
      return { kind: part.kind, text: part.text };
    case "json":
      return { kind: part.kind, value: part.value };
    case "image":
      return { kind: part.kind, source: serializeMediaSource(part.source) };
    default:
      return assertNever(part, "unhandled StatePart");
  }
}

function serializeDecisionState(state: DecisionState): JsonObject {
  switch (state.kind) {
    case "text":
    case "json":
      return serializeStatePart(state);
    case "parts":
      return { kind: state.kind, parts: state.parts.map(serializeStatePart) };
    default:
      return assertNever(state, "unhandled DecisionState");
  }
}

function serializeQuestion(question: Question): JsonObject {
  const common = { kind: question.kind, id: question.id, instructions: question.instructions };
  switch (question.kind) {
    case "yes_no":
      return { ...common, ...present(question, "true_means", "false_means") };
    case "choice":
      return {
        ...common,
        options: question.options.map((option) => ({
          name: option.name,
          ...defined("description", option.description),
        })),
      };
    case "score":
      return { ...common, levels: question.levels };
    default:
      return assertNever(question, "unhandled Question");
  }
}

/** The JSON form of a `DecisionRequest`; `parseDecisionRequest` reads it. */
export function decisionRequestToJson(request: DecisionRequest): JsonObject {
  return {
    model: request.model,
    state: serializeDecisionState(request.state),
    questions: request.questions.map(serializeQuestion),
    ...nonEmptyObject("provider_options", request.provider_options),
  };
}

function serializeAnswer(answer: Answer): JsonObject {
  const vendor = nonEmptyObject("vendor", answer.vendor);
  switch (answer.kind) {
    case "yes_no":
      return { kind: answer.kind, id: answer.id, ...present(answer, "probability", "confidence"), ...vendor };
    case "choice":
      return {
        kind: answer.kind,
        id: answer.id,
        ...defined("choice", answer.choice),
        ...defined(
          "probabilities",
          answer.probabilities?.map((option) => ({ name: option.name, probability: option.probability })),
        ),
        ...defined("confidence", answer.confidence),
        ...vendor,
      };
    case "score":
      return {
        kind: answer.kind,
        id: answer.id,
        ...present(answer, "score", "probabilities", "confidence"),
        ...vendor,
      };
    case "refused":
      return { kind: answer.kind, id: answer.id, ...vendor };
    default:
      return assertNever(answer, "unhandled Answer");
  }
}

/** The JSON form of a `DecisionResponse`; `parseDecisionResponse` reads it. */
export function decisionResponseToJson(response: DecisionResponse): JsonObject {
  const usage = response.usage;
  return {
    ...defined("model", response.model),
    answers: response.answers.map(serializeAnswer),
    ...defined(
      "usage",
      usage && {
        input_tokens: usage.input_tokens,
        ...present(usage, "output_tokens", "cached_input_tokens"),
        ...nonEmptyObject("vendor", usage.vendor),
      },
    ),
    ...defined("upstream_route", response.upstream_route && serializeUpstreamRoute(response.upstream_route)),
    ...nonEmptyObject("vendor", response.vendor),
  };
}

/** The JSON form of a `ModelSpec`, its capabilities as a list; `parseModelSpec` reads it. */
export function modelSpecToJson(spec: ModelSpec): JsonObject {
  return {
    provider: spec.provider,
    id: spec.id,
    aliases: spec.aliases,
    ...defined("display_name", spec.display_name),
    context_window: spec.context_window,
    max_output: spec.max_output,
    capabilities: ALL_CHAT_CAPABILITIES.filter((capability) => spec.capabilities.has(capability)),
    supported_reasoning: spec.supported_reasoning,
  };
}

/** The JSON form of a `ModelInfo`; `parseModelInfo` reads it. */
export function modelInfoToJson(info: ModelInfo): JsonObject {
  return {
    id: info.id,
    ...present(info, "display_name", "context_window", "max_output"),
    ...present(info, "input_modalities", "output_modalities", "reasoning_efforts"),
    ...present(info, "tool_use", "structured_outputs", "web_search", "code_execution"),
  };
}

// ---------------------------------------------------------------------------
// Strict readers
// ---------------------------------------------------------------------------

const EMBEDDING_RESPONSE_KEYS = new Set(["embeddings", "model", "usage", "upstream_route"]);
const EMBEDDING_USAGE_KEYS = new Set(["input_tokens"]);
const TRANSCRIPTION_RESPONSE_KEYS = new Set([
  "text",
  "languages",
  "segments",
  "words",
  "model",
  "usage",
  "upstream_route",
]);
const SEGMENT_KEYS = new Set(["text", "start", "end", "speaker", "language"]);
const WORD_KEYS = new Set(["text", "start", "end", "speaker"]);
const TRANSCRIPTION_USAGE_KEYS = new Set(["audio_seconds", "input_tokens", "output_tokens"]);
const IMAGE_RESPONSE_KEYS = new Set(["images", "model", "usage", "upstream_route"]);
const IMAGE_KEYS = new Set(["media_type", "data"]);
const INPUT_OUTPUT_USAGE_KEYS = new Set(["input_tokens", "output_tokens"]);
const SPEECH_RESPONSE_KEYS = new Set(["audio", "media_type", "model", "usage"]);
const SPEECH_AUDIO_KEYS = new Set(["kind", "data", "media_type"]);
const SPEECH_END_KEYS = new Set(["kind", "model", "usage"]);
const DECISION_RESPONSE_KEYS = new Set(["model", "answers", "usage", "upstream_route", "vendor"]);
const DECISION_USAGE_KEYS = new Set(["input_tokens", "output_tokens", "cached_input_tokens", "vendor"]);
const YES_NO_KEYS = new Set(["kind", "id", "probability", "confidence", "vendor"]);
const CHOICE_KEYS = new Set(["kind", "id", "choice", "probabilities", "confidence", "vendor"]);
const SCORE_KEYS = new Set(["kind", "id", "score", "probabilities", "confidence", "vendor"]);
const REFUSED_KEYS = new Set(["kind", "id", "vendor"]);
const PROBABILITY_KEYS = new Set(["name", "probability"]);
const MODEL_INFO_KEYS = new Set([
  "id",
  "display_name",
  "context_window",
  "max_output",
  "input_modalities",
  "output_modalities",
  "reasoning_efforts",
  "tool_use",
  "structured_outputs",
  "web_search",
  "code_execution",
]);

function readObject(value: unknown, known: ReadonlySet<string>, label: string): Record<string, unknown> {
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, known, label);
  return obj;
}

function requireArray(obj: Record<string, unknown>, field: string, label: string): readonly unknown[] {
  const list = optionalArray(obj, field, label);
  if (list === undefined) {
    throw LlmClientError.configuration(`${label}.${field} must be an array`);
  }
  return list;
}

function requireBytes(obj: Record<string, unknown>, field: string, label: string): Uint8Array {
  const text = requireString(obj, field, label);
  const bytes = Buffer.from(text, "base64");
  // `Buffer.from` skips what is not base64, so the bytes are written back to compare.
  if (bytes.toString("base64") !== text) {
    throw LlmClientError.configuration(`${label}.${field} must be base64 with padding`);
  }
  return new Uint8Array(bytes);
}

/** A usage has a count: one without any is refused. */
function withACount<T extends object>(usage: T, label: string): T {
  if (Object.keys(usage).length === 0) {
    throw LlmClientError.configuration(`${label} must have a count`);
  }
  return usage;
}

function readInputOutputUsage(value: unknown, label: string): ImageUsage & SpeechUsage {
  const obj = readObject(value, INPUT_OUTPUT_USAGE_KEYS, label);
  return withACount(
    {
      ...defined("input_tokens", optionalNonNegInt(obj, "input_tokens", label)),
      ...defined("output_tokens", optionalNonNegInt(obj, "output_tokens", label)),
    },
    label,
  );
}

function readVector(value: unknown, index: number): Float32Array {
  const label = `EmbeddingResponse.embeddings[${index}]`;
  if (!Array.isArray(value)) {
    throw LlmClientError.configuration(`${label} must be an array`);
  }
  return Float32Array.from(value, (item: unknown) => {
    const number = typeof item === "number" ? Math.fround(item) : Number.NaN;
    if (!Number.isFinite(number)) {
      throw LlmClientError.configuration(`${label} must hold finite binary32 numbers`);
    }
    return number;
  });
}

/** Reads the JSON form of an `EmbeddingResponse`; what does not fit is `configuration`. */
export function parseEmbeddingResponse(value: unknown): EmbeddingResponse {
  const label = "EmbeddingResponse";
  const obj = readObject(value, EMBEDDING_RESPONSE_KEYS, label);
  return {
    embeddings: requireArray(obj, "embeddings", label).map((vector, index) => readVector(vector, index)),
    ...defined("model", optionalString(obj, "model", label)),
    ...defined(
      "usage",
      optionalField(obj, "usage", (usage) => {
        const counts = readObject(usage, EMBEDDING_USAGE_KEYS, `${label}.usage`);
        return { input_tokens: requireNonNegInt(counts, "input_tokens", `${label}.usage`) };
      }),
    ),
    ...defined("upstream_route", optionalField(obj, "upstream_route", parseUpstreamRoute)),
  };
}

function readSegment(value: unknown): TranscriptSegment {
  const label = "TranscriptSegment";
  const obj = readObject(value, SEGMENT_KEYS, label);
  return {
    text: requireString(obj, "text", label),
    ...defined("start", optionalFiniteNumber(obj, "start", label)),
    ...defined("end", optionalFiniteNumber(obj, "end", label)),
    ...defined("speaker", optionalString(obj, "speaker", label)),
    ...defined("language", optionalString(obj, "language", label)),
  };
}

function readWord(value: unknown): TranscriptWord {
  const label = "TranscriptWord";
  const obj = readObject(value, WORD_KEYS, label);
  return {
    text: requireString(obj, "text", label),
    start: requireFiniteNumber(obj, "start", label),
    end: requireFiniteNumber(obj, "end", label),
    ...defined("speaker", optionalString(obj, "speaker", label)),
  };
}

/** Reads the JSON form of a `TranscriptionResponse`; what does not fit is `configuration`. */
export function parseTranscriptionResponse(value: unknown): TranscriptionResponse {
  const label = "TranscriptionResponse";
  const obj = readObject(value, TRANSCRIPTION_RESPONSE_KEYS, label);
  const usage = optionalField(obj, "usage", (given) => {
    const counts = readObject(given, TRANSCRIPTION_USAGE_KEYS, `${label}.usage`);
    return withACount(
      {
        ...defined("audio_seconds", optionalFiniteNumber(counts, "audio_seconds", `${label}.usage`)),
        ...defined("input_tokens", optionalNonNegInt(counts, "input_tokens", `${label}.usage`)),
        ...defined("output_tokens", optionalNonNegInt(counts, "output_tokens", `${label}.usage`)),
      },
      `${label}.usage`,
    );
  });
  return {
    text: requireString(obj, "text", label),
    languages: parseStrings(obj, "languages", label) ?? [],
    segments: (optionalArray(obj, "segments", label) ?? []).map(readSegment),
    words: (optionalArray(obj, "words", label) ?? []).map(readWord),
    ...defined("model", optionalString(obj, "model", label)),
    ...defined("usage", usage),
    ...defined("upstream_route", optionalField(obj, "upstream_route", parseUpstreamRoute)),
  };
}

function readImage(value: unknown): GeneratedImage {
  const label = "GeneratedImage";
  const obj = readObject(value, IMAGE_KEYS, label);
  return { media_type: requireString(obj, "media_type", label), data: requireBytes(obj, "data", label) };
}

/** Reads the JSON form of an `ImageResponse`; what does not fit is `configuration`. */
export function parseImageResponse(value: unknown): ImageResponse {
  const label = "ImageResponse";
  const obj = readObject(value, IMAGE_RESPONSE_KEYS, label);
  return {
    images: requireArray(obj, "images", label).map(readImage),
    ...defined("model", optionalString(obj, "model", label)),
    ...defined("usage", optionalField(obj, "usage", (usage) => readInputOutputUsage(usage, `${label}.usage`))),
    ...defined("upstream_route", optionalField(obj, "upstream_route", parseUpstreamRoute)),
  };
}

/** Reads the JSON form of a `SpeechResponse`; what does not fit is `configuration`. */
export function parseSpeechResponse(value: unknown): SpeechResponse {
  const label = "SpeechResponse";
  const obj = readObject(value, SPEECH_RESPONSE_KEYS, label);
  return {
    audio: requireBytes(obj, "audio", label),
    media_type: requireString(obj, "media_type", label),
    ...defined("model", optionalString(obj, "model", label)),
    ...defined("usage", optionalField(obj, "usage", (usage) => readInputOutputUsage(usage, `${label}.usage`))),
  };
}

/** Reads the JSON form of a `SpeechChunk`; what does not fit is `configuration`. */
export function parseSpeechChunk(value: unknown): SpeechChunk {
  const label = "SpeechChunk";
  const obj = assertObject(value, label);
  const kind = requireString(obj, "kind", label);
  switch (kind) {
    case "audio":
      rejectUnknownKeys(obj, SPEECH_AUDIO_KEYS, `${label}.audio`);
      return { kind, data: requireBytes(obj, "data", label), media_type: requireString(obj, "media_type", label) };
    case "end":
      rejectUnknownKeys(obj, SPEECH_END_KEYS, `${label}.end`);
      return {
        kind,
        ...defined("model", optionalString(obj, "model", label)),
        ...defined("usage", optionalField(obj, "usage", (usage) => readInputOutputUsage(usage, `${label}.usage`))),
      };
    default:
      throw LlmClientError.configuration(`unknown SpeechChunk kind '${kind}'`);
  }
}

/** `vendor` as a JSON object; absent, `null` and an empty one are none. */
function readVendor(obj: Record<string, unknown>, label: string): { readonly vendor?: JsonObject } {
  return nonEmptyObject("vendor", optionalField(obj, "vendor", () => requireJsonObject(obj, "vendor", label)));
}

function readProbability(value: unknown): ChoiceProbability {
  const label = "ChoiceProbability";
  const obj = readObject(value, PROBABILITY_KEYS, label);
  return { name: requireString(obj, "name", label), probability: requireFiniteNumber(obj, "probability", label) };
}

function readAnswer(value: unknown, index: number): Answer {
  const label = `DecisionResponse.answers[${index}]`;
  const obj = assertObject(value, label);
  const kind = obj["kind"];
  const id = requireString(obj, "id", label);
  switch (kind) {
    case "yes_no":
      rejectUnknownKeys(obj, YES_NO_KEYS, label);
      return {
        kind,
        id,
        ...defined("probability", optionalFiniteNumber(obj, "probability", label)),
        ...defined("confidence", optionalFiniteNumber(obj, "confidence", label)),
        ...readVendor(obj, label),
      };
    case "choice":
      rejectUnknownKeys(obj, CHOICE_KEYS, label);
      return {
        kind,
        id,
        ...defined("choice", optionalString(obj, "choice", label)),
        ...defined("probabilities", optionalArray(obj, "probabilities", label)?.map(readProbability)),
        ...defined("confidence", optionalFiniteNumber(obj, "confidence", label)),
        ...readVendor(obj, label),
      };
    case "score": {
      rejectUnknownKeys(obj, SCORE_KEYS, label);
      const probabilities = optionalArray(obj, "probabilities", label)?.map((probability) => {
        if (typeof probability !== "number" || !Number.isFinite(probability)) {
          throw LlmClientError.configuration(`${label}.probabilities must hold finite numbers`);
        }
        return probability;
      });
      return {
        kind,
        id,
        ...defined("score", optionalFiniteNumber(obj, "score", label)),
        ...defined("probabilities", probabilities),
        ...defined("confidence", optionalFiniteNumber(obj, "confidence", label)),
        ...readVendor(obj, label),
      };
    }
    case "refused":
      rejectUnknownKeys(obj, REFUSED_KEYS, label);
      return { kind, id, ...readVendor(obj, label) };
    default:
      throw LlmClientError.configuration(`${label}.kind must be yes_no, choice, score or refused`);
  }
}

function readDecisionUsage(value: unknown): DecisionUsage {
  const label = "DecisionUsage";
  const obj = readObject(value, DECISION_USAGE_KEYS, label);
  return {
    input_tokens: requireNonNegInt(obj, "input_tokens", label),
    ...defined("output_tokens", optionalNonNegInt(obj, "output_tokens", label)),
    ...defined("cached_input_tokens", optionalNonNegInt(obj, "cached_input_tokens", label)),
    ...readVendor(obj, label),
  };
}

/** Reads the JSON form of a `DecisionResponse`; what does not fit is `configuration`. */
export function parseDecisionResponse(value: unknown): DecisionResponse {
  const label = "DecisionResponse";
  const obj = readObject(value, DECISION_RESPONSE_KEYS, label);
  return {
    ...defined("model", optionalString(obj, "model", label)),
    answers: requireArray(obj, "answers", label).map((answer, index) => readAnswer(answer, index)),
    ...defined("usage", optionalField(obj, "usage", readDecisionUsage)),
    ...defined("upstream_route", optionalField(obj, "upstream_route", parseUpstreamRoute)),
    ...readVendor(obj, label),
  };
}

/** Reads the JSON form of a `ModelInfo`; what does not fit is `configuration`. */
export function parseModelInfo(value: unknown): ModelInfo {
  const label = "ModelInfo";
  const obj = readObject(value, MODEL_INFO_KEYS, label);
  return {
    id: requireString(obj, "id", label),
    ...defined("display_name", optionalString(obj, "display_name", label)),
    ...defined("context_window", optionalNonNegInt(obj, "context_window", label)),
    ...defined("max_output", optionalNonNegInt(obj, "max_output", label)),
    ...defined("input_modalities", parseStrings(obj, "input_modalities", label)),
    ...defined("output_modalities", parseStrings(obj, "output_modalities", label)),
    ...defined("reasoning_efforts", optionalArray(obj, "reasoning_efforts", label)?.map(parseReasoningEffort)),
    ...defined("tool_use", optionalBoolean(obj, "tool_use", label)),
    ...defined("structured_outputs", optionalBoolean(obj, "structured_outputs", label)),
    ...defined("web_search", optionalBoolean(obj, "web_search", label)),
    ...defined("code_execution", optionalBoolean(obj, "code_execution", label)),
  };
}

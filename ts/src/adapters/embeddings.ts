// `embed` for every adapter that has it (`spec/v0.1.md` §7.2): the pre-flight, the request bodies and
// the vectors of the answer.

import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { isBlank, type LlmProvider } from "../provider.js";
import {
  parseWireJson,
  type EmbeddingRequest,
  type EmbeddingResponse,
  type JsonValue,
} from "../types.js";
import { asRecord, decodeUtf8Lossy, nonNegIntField } from "./shared.js";

/** The checks before any HTTP call, in the spec's order. `agentPlatform`: the credential is `gcp_adc`. */
export function preflightEmbed(
  provider: LlmProvider,
  closed: boolean,
  request: EmbeddingRequest,
  agentPlatform: boolean,
  signal?: AbortSignal,
): void {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }
  if (closed) {
    throw LlmClientError.configuration("provider has been closed");
  }
  if (isBlank(request.model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  const { hasApi, hasInputType } = support(provider);
  if (!hasApi || !provider.capabilities().has("embeddings")) {
    throw LlmClientError.capabilityUnsupported("embeddings");
  }
  if (agentPlatform) {
    throw LlmClientError.configuration("embed is not supported with a gcp_adc credential");
  }
  if (request.inputs.length === 0) {
    throw LlmClientError.configuration("request.inputs must not be empty");
  }
  if (request.inputs.some((text) => text === "")) {
    throw LlmClientError.configuration("request.inputs must not hold an empty text");
  }
  const { dimensions, input_type: inputType } = request;
  if (dimensions !== undefined && !(Number.isInteger(dimensions) && dimensions >= 1)) {
    throw LlmClientError.configuration("request.dimensions must be an integer of at least 1");
  }
  if (inputType !== undefined && !hasInputType) {
    throw LlmClientError.configuration("this provider has no field for request.input_type");
  }
  if (inputType === "") {
    throw LlmClientError.configuration("request.input_type must not be empty");
  }
}

function support(provider: LlmProvider): { hasApi: boolean; hasInputType: boolean } {
  const kind = provider.kind();
  switch (kind) {
    case "openai":
    case "openai_compatible":
      return { hasApi: true, hasInputType: false };
    case "openrouter":
    case "gemini":
      return { hasApi: true, hasInputType: true };
    case "anthropic":
      return { hasApi: false, hasInputType: false };
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/** The body of OpenAI's dialect; `preferences` is OpenRouter's `provider` object. */
export function openAiEmbeddingBody(
  request: EmbeddingRequest,
  encodingFormat: "base64" | "float",
  preferences?: JsonValue,
): Record<string, unknown> {
  return {
    model: request.model,
    input: request.inputs,
    encoding_format: encodingFormat,
    ...(request.dimensions !== undefined ? { dimensions: request.dimensions } : {}),
    ...(request.input_type !== undefined ? { input_type: request.input_type } : {}),
    ...(preferences !== undefined ? { provider: preferences } : {}),
  };
}

/** One entry per text: several texts as parts of one `content` come back as one vector. */
export function geminiEmbeddingBody(request: EmbeddingRequest): Record<string, unknown> {
  return {
    requests: request.inputs.map((text) => ({
      model: `models/${request.model}`,
      content: { parts: [{ text }] },
      embedContentConfig: { autoTruncate: false },
      // Marked deprecated by Google, but the only place that every embedding model reads.
      ...(request.input_type !== undefined ? { taskType: request.input_type } : {}),
      ...(request.dimensions !== undefined ? { outputDimensionality: request.dimensions } : {}),
    })),
  };
}

/** The answer's JSON object. */
export function embeddingAnswer(raw: Uint8Array): Record<string, unknown> {
  let val: unknown;
  try {
    val = parseWireJson(decodeUtf8Lossy(raw));
  } catch (err) {
    throw LlmClientError.parse(
      `invalid embeddings JSON: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  const root = asRecord(val);
  if (root === undefined) {
    throw LlmClientError.parse("the embeddings answer is not a JSON object");
  }
  return root;
}

export function parseGeminiEmbeddings(
  raw: Uint8Array,
  request: EmbeddingRequest,
): EmbeddingResponse {
  const root = embeddingAnswer(raw);
  return {
    embeddings: vectorsInOrder(root["embeddings"], "values", request),
    ...embeddingUsage(asRecord(root["usageMetadata"]), "promptTokenCount"),
  };
}

/** The `usage` of a response, or nothing when the provider reports no count. */
export function embeddingUsage(
  counts: Record<string, unknown> | undefined,
  key: string,
): Pick<EmbeddingResponse, "usage"> {
  const inputTokens = nonNegIntField(counts, key);
  return inputTokens !== undefined ? { usage: { input_tokens: inputTokens } } : {};
}

/** The vectors in the order of the texts, or `parse`: a wrong vector cannot be told from a right one. */
export function vectorsInOrder(
  list: unknown,
  vectorKey: "embedding" | "values",
  request: EmbeddingRequest,
): Float32Array[] {
  if (!Array.isArray(list)) {
    throw LlmClientError.parse("the embeddings answer has no list of vectors");
  }
  const count = request.inputs.length;
  if (list.length !== count) {
    throw LlmClientError.parse(`${list.length} vectors for ${count} texts`);
  }
  const entries = list.map((entry: unknown) => {
    const obj = asRecord(entry);
    if (obj === undefined) {
      throw LlmClientError.parse("an entry of the embeddings answer is not an object");
    }
    return obj;
  });
  const indexed = entries.some((e) => e["index"] !== undefined && e["index"] !== null);
  const ordered = new Map<number, Float32Array>();
  entries.forEach((entry, position) => {
    const place = indexed ? nonNegIntField(entry, "index") : position;
    if (place === undefined || place >= count || ordered.has(place)) {
      throw LlmClientError.parse("the index values of the vectors are not one for each text");
    }
    ordered.set(place, readVector(entry[vectorKey]));
  });
  const vectors = request.inputs.map((_, i) => ordered.get(i)!);
  const length = request.dimensions ?? vectors[0]!.length;
  if (length === 0 || vectors.some((v) => v.length !== length)) {
    throw LlmClientError.parse(
      request.dimensions !== undefined
        ? `a vector does not have the ${request.dimensions} dimensions asked for`
        : "the vectors are empty or of unequal length",
    );
  }
  return vectors;
}

/** One vector: a list of numbers, or base64 of little-endian 32-bit floats. */
function readVector(value: unknown): Float32Array {
  const vector = typeof value === "string" ? fromBase64(value) : fromNumbers(value);
  if (!vector.every(Number.isFinite)) {
    throw LlmClientError.parse("a vector holds a value that is not finite");
  }
  return vector;
}

function fromNumbers(value: unknown): Float32Array {
  if (!Array.isArray(value) || !value.every((n) => typeof n === "number")) {
    throw LlmClientError.parse("a vector is neither a list of numbers nor a base64 string");
  }
  return Float32Array.from(value);
}

function fromBase64(text: string): Float32Array {
  // `Buffer.from` skips what is not base64, so the text is checked first.
  if (text.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(text)) {
    throw LlmClientError.parse("a vector is not valid base64");
  }
  const bytes = Buffer.from(text, "base64");
  if (bytes.length % 4 !== 0) {
    throw LlmClientError.parse("a base64 vector does not hold whole 32-bit floats");
  }
  const vector = new Float32Array(bytes.length / 4);
  for (let i = 0; i < vector.length; i++) {
    vector[i] = bytes.readFloatLE(i * 4);
  }
  return vector;
}

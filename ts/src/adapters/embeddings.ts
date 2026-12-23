// The embedder of every adapter that has one (`spec/v0.3.md` §7.2): the pre-flight, the request bodies, the
// refusal of a text that is too long, and the vectors of the answer.

import { CallSpec, type ErrorResponse, type HttpEgress, type ReadUsage } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { callUsage } from "../observer.js";
import type { ProviderKind } from "../profile.js";
import { isBlank, refuseCancelledOrClosed, type Embedder } from "../provider.js";
import {
  parseEmbeddingRequest,
  parseWireJson,
  type EmbeddingRequest,
  type EmbeddingResponse,
  type JsonValue,
  type TokenUsage,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  asString,
  decodeUtf8Lossy,
  jsonBody,
  nonNegIntField,
  strictBase64,
} from "./shared.js";
import { openAiDialectError, withProviderMessage } from "./errors.js";
import { withOptions } from "./provider_options.js";

/** What the embedder uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface EmbeddingConnection {
  readonly kind: ProviderKind;
  readonly egress: HttpEgress;
  isClosed(): boolean;
  url(model: string): string;
  headers(): Record<string, string>;
  body(request: EmbeddingRequest): Record<string, unknown>;
  classifyError(resp: ErrorResponse, model: string): LlmClientError;
  read(raw: Uint8Array, request: EmbeddingRequest): EmbeddingResponse;
  /** The usage in the JSON of an answer. */
  readonly usage: ReadUsage;
}

export class HttpEmbedder implements Embedder {
  readonly #connection: EmbeddingConnection;

  constructor(connection: EmbeddingConnection) {
    this.#connection = connection;
  }

  async embed(unchecked: EmbeddingRequest, signal?: AbortSignal): Promise<EmbeddingResponse> {
    const connection = this.#connection;
    const request = preflight(connection, unchecked, signal);
    const body = connection.body(request);
    return connection.egress.unary(
      signal,
      CallSpec.embed(request.model, connection.usage),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: connection.url(request.model),
        method: "POST",
        headers: connection.headers(),
        body: jsonBody(body),
      }),
      (resp) => connection.classifyError(resp, request.model),
      (raw) => connection.read(raw, request),
      (response) => callUsage(response.usage),
    );
  }
}

/** The checks before any HTTP call, in the spec's order. */
function preflight(
  connection: EmbeddingConnection,
  unchecked: EmbeddingRequest,
  signal: AbortSignal | undefined,
): EmbeddingRequest {
  refuseCancelledOrClosed(signal, connection.isClosed());
  // A caller without types may pass anything.
  const request = parseEmbeddingRequest(unchecked);
  if (isBlank(request.model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  if (request.inputs.length === 0) {
    throw LlmClientError.configuration("request.inputs must not be empty");
  }
  if (request.inputs.includes("")) {
    throw LlmClientError.configuration("request.inputs must not hold an empty text");
  }
  const { dimensions, input_type: inputType } = request;
  // The decoder has made it a non-negative integer; an embedding has at least one dimension.
  if (dimensions !== undefined && dimensions < 1) {
    throw LlmClientError.configuration("request.dimensions must be an integer of at least 1");
  }
  if (inputType !== undefined && !hasInputType(connection.kind)) {
    throw LlmClientError.configuration("this provider has no field for request.input_type");
  }
  if (inputType === "") {
    throw LlmClientError.configuration("request.input_type must not be empty");
  }
  return request;
}

function hasInputType(kind: ProviderKind): boolean {
  switch (kind) {
    case "openrouter":
    case "gemini":
      return true;
    case "openai":
    case "openai_compatible":
    case "anthropic":
    case "system_one":
      return false;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/**
 * The error of an embeddings answer in OpenAI's dialect: a text that is too long, then the errors of every other
 * operation of it.
 */
export function openAiEmbeddingError(resp: ErrorResponse, model: string): LlmClientError {
  return openAiTextTooLong(resp, model) ?? openAiDialectError(resp, model);
}

/**
 * A text too long for the model, refused in OpenAI's dialect. `type` is absent (OpenRouter) or names only a bad
 * request, and `code` is absent or the number of the status (OpenRouter), so the message decides, OpenRouter's with
 * the provider's.
 */
function openAiTextTooLong(resp: ErrorResponse, model: string): LlmClientError | undefined {
  const stated = errorObject(resp);
  const error = stated && resp.kind === "openrouter" ? withProviderMessage(stated) : stated;
  const type = asNonEmptyString(error?.["type"]);
  const message = asString(error?.["message"])?.toLowerCase() ?? "";
  return resp.status === 400 &&
    asNonEmptyString(error?.["code"]) === undefined &&
    (type === undefined || type === "invalid_request_error") &&
    (message.includes("maximum input length") || message.includes("maximum context length"))
    ? LlmClientError.contextExceeded(model)
    : undefined;
}

/** A text too long for a Gemini model that was told not to cut it. */
export function geminiTextTooLong(resp: ErrorResponse, model: string): LlmClientError | undefined {
  const error = errorObject(resp);
  const message = asString(error?.["message"])?.toLowerCase() ?? "";
  return resp.status === 400 &&
    error?.["status"] === "INVALID_ARGUMENT" &&
    message.includes("exceeds the maximum number of tokens")
    ? LlmClientError.contextExceeded(model)
    : undefined;
}

function errorObject(resp: ErrorResponse): Record<string, unknown> | undefined {
  try {
    return asRecord(asRecord(parseWireJson(decodeUtf8Lossy(resp.body)))?.["error"]);
  } catch {
    return undefined;
  }
}

/** The body of OpenAI's dialect; `preferences` is OpenRouter's `provider` object. */
export function openAiEmbeddingBody(
  request: EmbeddingRequest,
  encodingFormat: "base64" | "float",
  preferences?: JsonValue,
): Record<string, unknown> {
  return withOptions(
    {
      model: request.model,
      input: request.inputs,
      encoding_format: encodingFormat,
      ...(request.dimensions !== undefined ? { dimensions: request.dimensions } : {}),
      ...(request.input_type !== undefined ? { input_type: request.input_type } : {}),
      ...(preferences !== undefined ? { provider: preferences } : {}),
    },
    request,
  );
}

/** One entry per text: several texts as parts of one `content` come back as one vector. */
export function geminiEmbeddingBody(request: EmbeddingRequest): Record<string, unknown> {
  return {
    requests: request.inputs.map((text) =>
      withOptions(
        {
          model: `models/${request.model}`,
          content: { parts: [{ text }] },
          embedContentConfig: { autoTruncate: false },
          // Marked deprecated by Google, but the only place that every embedding model reads.
          ...(request.input_type !== undefined ? { taskType: request.input_type } : {}),
          ...(request.dimensions !== undefined ? { outputDimensionality: request.dimensions } : {}),
        },
        request,
      ),
    ),
  };
}

export function parseGeminiEmbeddings(
  root: Record<string, unknown>,
  request: EmbeddingRequest,
): EmbeddingResponse {
  return {
    embeddings: vectorsInOrder(root["embeddings"], "values", request),
    ...embeddingUsage(asRecord(root["usageMetadata"]), "promptTokenCount"),
  };
}

/** The input tokens of an answer of OpenAI's dialect. */
export function openAiEmbeddingUsage(root: Record<string, unknown>): TokenUsage | undefined {
  return callUsage(embeddingUsage(asRecord(root["usage"]), "prompt_tokens").usage);
}

/** The input tokens of an answer of Gemini. */
export function geminiEmbeddingUsage(root: Record<string, unknown>): TokenUsage | undefined {
  return callUsage(embeddingUsage(asRecord(root["usageMetadata"]), "promptTokenCount").usage);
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
  const bytes = strictBase64(text);
  if (bytes === undefined || bytes.length % 4 !== 0) {
    throw LlmClientError.parse("a vector is not base64 that holds whole 32-bit floats");
  }
  const vector = new Float32Array(bytes.length / 4);
  for (let i = 0; i < vector.length; i++) {
    vector[i] = bytes.readFloatLE(i * 4);
  }
  return vector;
}

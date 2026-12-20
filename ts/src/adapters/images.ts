// The image generator of every adapter that has one (`spec/v0.1.md` §7.4): the pre-flight, the request bodies
// and the answer.

import { CallSpec, type ErrorResponse, type HttpEgress } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { countedTokens } from "../observer.js";
import type { ProviderKind } from "../profile.js";
import { IMAGE_TYPE, isBlank, type ImageGenerator } from "../provider.js";
import {
  parseImageRequest,
  parseWireJson,
  type FinishReason,
  type GeneratedImage,
  type ImageRequest,
  type ImageResponse,
  type JsonValue,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  decodeUtf8Lossy,
  defined,
  entries,
  finishedGeminiCandidate,
  geminiTokenCounts,
  jsonBody,
  mediaUrl,
  nonNegIntField,
} from "./shared.js";
import { withOptions } from "./provider_options.js";

/** What the image generator uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface ImageConnection {
  readonly kind: ProviderKind;
  readonly egress: HttpEgress;
  isClosed(): boolean;
  url(request: ImageRequest): string;
  headers(): Record<string, string>;
  body(request: ImageRequest): Record<string, unknown>;
  classifyError(resp: ErrorResponse, model: string): LlmClientError;
  read(raw: Uint8Array, request: ImageRequest): ImageResponse;
}

export class HttpImageGenerator implements ImageGenerator {
  readonly #connection: ImageConnection;

  constructor(connection: ImageConnection) {
    this.#connection = connection;
  }

  async generateImage(unchecked: ImageRequest, signal?: AbortSignal): Promise<ImageResponse> {
    const connection = this.#connection;
    const request = preflight(connection, unchecked, signal);
    const body = jsonBody(withOptions(connection.body(request), request));
    const url = connection.url(request);
    return connection.egress.unary(
      signal,
      CallSpec.generateImage(request.model),
      () => ({
        url,
        method: "POST",
        headers: { ...connection.headers(), "content-type": "application/json" },
        body,
      }),
      (resp) => connection.classifyError(resp, request.model),
      (raw) => connection.read(raw, request),
      (response) => countedTokens(response.usage),
    );
  }
}

type Field = "images" | "size" | "aspect_ratio" | "resolution" | "quality" | "count";

/** What a provider has no field for; a request with one of them is refused. */
function missingFields(kind: ProviderKind): readonly Field[] {
  switch (kind) {
    case "openai":
      return ["aspect_ratio", "resolution"];
    case "openai_compatible":
      return ["images", "aspect_ratio", "resolution"];
    case "openrouter":
      return [];
    case "gemini":
      return ["size", "quality", "count"];
    case "anthropic":
      throw LlmClientError.configuration("anthropic makes no images");
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/** The checks before any HTTP call, in the spec's order. */
function preflight(
  connection: ImageConnection,
  unchecked: ImageRequest,
  signal: AbortSignal | undefined,
): ImageRequest {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }
  if (connection.isClosed()) {
    throw LlmClientError.configuration("provider has been closed");
  }
  // A caller without types may pass anything.
  const request = parseImageRequest(unchecked);
  const { model, prompt, images = [], size, count, output_format } = request;
  if (isBlank(model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  if (prompt === "") {
    throw LlmClientError.configuration("request.prompt must not be empty");
  }
  if (size !== undefined && (size.width < 1 || size.height < 1)) {
    throw LlmClientError.configuration("request.size must be at least 1 pixel each way");
  }
  for (const field of ["aspect_ratio", "resolution", "quality"] as const) {
    if (request[field] === "") {
      throw LlmClientError.configuration(`request.${field} must not be empty`);
    }
  }
  if (count !== undefined && count < 1) {
    throw LlmClientError.configuration("request.count must be at least 1");
  }
  for (const field of missingFields(connection.kind)) {
    if (field === "images" ? images.length > 0 : request[field] !== undefined) {
      throw LlmClientError.configuration(`this provider has no field for request.${field}`);
    }
  }
  if (connection.kind === "gemini" && output_format === "webp") {
    throw LlmClientError.configuration("gemini makes no webp");
  }
  for (const image of images) {
    switch (image.kind) {
      case "url":
        if (isBlank(image.url)) {
          throw LlmClientError.configuration("the url of an image must not be empty");
        }
        break;
      case "base64":
        if (!IMAGE_TYPE.test(image.media_type)) {
          throw LlmClientError.configuration(
            "an image must have an image media type, such as image/png",
          );
        }
        if (decode(image.data) === undefined) {
          throw LlmClientError.configuration("the data of an image must be base64 and not empty");
        }
        break;
      default:
        assertNever(image, "unhandled MediaSource");
    }
  }
  return request;
}

/** The bytes, or `undefined` when there are none or the text is not base64. */
function decode(data: string): Buffer | undefined {
  const bytes = Buffer.from(data, "base64");
  // `Buffer.from` skips what is not base64, so the bytes are written back to compare.
  return bytes.length > 0 && bytes.toString("base64") === data ? bytes : undefined;
}

function commonBody(request: ImageRequest): Record<string, unknown> {
  const { size } = request;
  return {
    model: request.model,
    prompt: request.prompt,
    ...defined("size", size && `${size.width}x${size.height}`),
    ...defined("quality", request.quality),
    ...defined("background", request.background),
    ...defined("output_format", request.output_format),
    ...defined("n", request.count),
  };
}

/** The body for OpenAI's own API; with images it goes to `images/edits`. */
export function openAiImageBody(request: ImageRequest): Record<string, unknown> {
  const { images = [] } = request;
  return {
    ...commonBody(request),
    ...(images.length > 0 ? { images: images.map((i) => ({ image_url: mediaUrl(i) })) } : {}),
  };
}

/** `responseFormat` asks a server for the image instead of its URL; Azure's models refuse the field. */
export function compatImageBody(
  request: ImageRequest,
  responseFormat: boolean,
): Record<string, unknown> {
  return { ...commonBody(request), ...(responseFormat ? { response_format: "b64_json" } : {}) };
}

/** `preferences` is OpenRouter's `provider` object. */
export function openRouterImageBody(
  request: ImageRequest,
  preferences: JsonValue | undefined,
): Record<string, unknown> {
  const { images = [] } = request;
  const references = images.map((i) => ({ type: "image_url", image_url: { url: mediaUrl(i) } }));
  return {
    ...commonBody(request),
    ...defined("aspect_ratio", request.aspect_ratio),
    ...defined("resolution", request.resolution),
    ...(references.length > 0 ? { input_references: references } : {}),
    ...defined("provider", preferences),
  };
}

export function geminiImageBody(request: ImageRequest): Record<string, unknown> {
  const images = (request.images ?? []).map((image) =>
    image.kind === "url"
      ? { fileData: { fileUri: image.url } }
      : { inlineData: { mimeType: image.media_type, data: image.data } },
  );
  const imageConfig = {
    ...defined("aspectRatio", request.aspect_ratio),
    ...defined("imageSize", request.resolution),
    ...defined("background", request.background?.toUpperCase()),
  };
  const format = request.output_format;
  return {
    contents: [{ role: "user", parts: [{ text: request.prompt }, ...images] }],
    generationConfig: {
      // With TEXT beside it, a model that makes no image answers with a sentence and STOP.
      responseModalities: ["IMAGE"],
      ...(Object.keys(imageConfig).length > 0 ? { imageConfig } : {}),
      ...(format !== undefined
        ? { responseFormat: { image: { mimeType: `IMAGE_${format.toUpperCase()}` } } }
        : {}),
    },
  };
}

/** The error of a prompt that OpenAI or Azure refuses, whatever the HTTP status. */
export function refusedPrompt(error: unknown): LlmClientError | undefined {
  const code = asRecord(error)?.["code"];
  return code === "moderation_blocked" ||
    code === "content_policy_violation" ||
    code === "contentFilter"
    ? LlmClientError.filtered({ kind: "safety" })
    : undefined;
}

/** `refusedPrompt` of a body that may be no JSON. */
export function refusedPromptIn(body: Uint8Array): LlmClientError | undefined {
  try {
    return refusedPrompt(asRecord(parseWireJson(decodeUtf8Lossy(body)))?.["error"]);
  } catch {
    return undefined;
  }
}

/** The images in an answer of OpenAI's dialect; the caller has handled an error object. */
export function readOpenAiImages(root: Record<string, unknown>): ImageResponse {
  const format = root["output_format"];
  const stated =
    format === "png" || format === "jpeg" || format === "webp" ? `image/${format}` : undefined;
  const images = entries(root["data"]).map((entry) =>
    generatedImage(entry["b64_json"], asNonEmptyString(entry["media_type"]) ?? stated),
  );
  const counts = asRecord(root["usage"]);
  return imageResponse(
    images,
    root["model"],
    nonNegIntField(counts, "input_tokens") ?? nonNegIntField(counts, "prompt_tokens"),
    nonNegIntField(counts, "output_tokens") ?? nonNegIntField(counts, "completion_tokens"),
  );
}

/** The images in an answer of Gemini; `finishReason` maps its reasons (spec §7). */
export function readGeminiImages(
  root: Record<string, unknown>,
  finishReason: (reason: string | undefined) => FinishReason,
): ImageResponse {
  const candidate = finishedGeminiCandidate(root, "image", finishReason);
  const images = entries(asRecord(candidate["content"])?.["parts"])
    // A thought is a draft.
    .filter((part) => part["thought"] !== true)
    .map((part) => asRecord(part["inlineData"]))
    .filter((file) => file !== undefined)
    .map((file) => generatedImage(file["data"], asNonEmptyString(file["mimeType"])));
  return imageResponse(images, root["modelVersion"], ...geminiTokenCounts(root));
}

function imageResponse(
  images: readonly GeneratedImage[],
  model: unknown,
  inputTokens: number | undefined,
  outputTokens: number | undefined,
): ImageResponse {
  if (images.length === 0) {
    throw LlmClientError.parse("the answer has no image");
  }
  const usage = { ...defined("input_tokens", inputTokens), ...defined("output_tokens", outputTokens) };
  return {
    images,
    ...defined("model", asNonEmptyString(model)),
    ...(Object.keys(usage).length > 0 ? { usage } : {}),
  };
}

/** An image of the type the provider states, or else of the type its first bytes show. */
function generatedImage(data: unknown, stated: string | undefined): GeneratedImage {
  const bytes = typeof data === "string" ? decode(data) : undefined;
  if (bytes === undefined) {
    throw LlmClientError.parse("an image of the answer is missing, empty or not base64");
  }
  const mediaType = stated ?? sniff(bytes);
  if (mediaType === undefined) {
    throw LlmClientError.parse("the answer does not say what type an image is");
  }
  // A copy: the bytes of a small `Buffer` lie in memory that others share.
  return { media_type: mediaType, data: new Uint8Array(bytes) };
}

/** The image type patterns of the WHATWG MIME Sniffing Standard, for the formats a request can name. */
function sniff(bytes: Buffer): string | undefined {
  const text = bytes.toString("latin1", 0, 14);
  if (text.startsWith("\x89PNG\r\n\x1a\n")) {
    return "image/png";
  }
  if (text.startsWith("\xff\xd8\xff")) {
    return "image/jpeg";
  }
  return text.startsWith("RIFF") && text.slice(8) === "WEBPVP" ? "image/webp" : undefined;
}

// The image generator of every adapter that has one (`spec/v0.3.md` §7.4): the pre-flight, the request bodies
// and the answer.

import { CallSpec, type ErrorResponse, type HttpEgress } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { countedTokens } from "../observer.js";
import type { ProviderKind } from "../profile.js";
import { IMAGE_TYPE, isBlank, refuseCancelledOrClosed, type ImageGenerator } from "../provider.js";
import {
  defined,
  parseImageRequest,
  parseWireJson,
  type FinishReason,
  type GeneratedImage,
  type ImageRequest,
  type ImageResponse,
  type JsonValue,
  type MediaSource,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  decodeUtf8Lossy,
  entries,
  finishedGeminiCandidate,
  geminiTokenCounts,
  mediaUrl,
  nonNegIntField,
  strictBase64,
} from "./shared.js";
import { formCallBody, jsonCallBody, type CallBody } from "./call_body.js";

/** What the image generator uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface ImageConnection {
  readonly kind: ProviderKind;
  readonly egress: HttpEgress;
  isClosed(): boolean;
  url(request: ImageRequest): string;
  /** The headers without `content-type`, which the body decides. */
  headers(): Record<string, string>;
  body(request: ImageRequest): CallBody;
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
    const body = connection.body(request);
    return connection.egress.unary(
      signal,
      CallSpec.generateImage(request.model),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: connection.url(request),
        method: "POST",
        headers: { ...connection.headers(), "content-type": body.contentType },
        body: body.encode(),
      }),
      (resp) => connection.classifyError(resp, request.model),
      (raw) => connection.read(raw, request),
      (response) => countedTokens(response.usage),
    );
  }
}

type Field = "size" | "aspect_ratio" | "resolution" | "quality" | "count" | "seed";

/** What a provider has no field for; a request with one of them is refused. */
function missingFields(kind: ProviderKind): readonly Field[] {
  switch (kind) {
    case "openai":
      return ["aspect_ratio", "resolution", "seed"];
    case "openai_compatible":
      return ["aspect_ratio", "resolution"];
    case "openrouter":
      return [];
    case "gemini":
      return ["size", "quality", "count", "seed"];
    case "anthropic":
      throw LlmClientError.configuration("anthropic makes no images");
    case "system_one":
      throw LlmClientError.configuration("system_one makes no images");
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
  refuseCancelledOrClosed(signal, connection.isClosed());
  // A caller without types may pass anything.
  const request = parseImageRequest(unchecked);
  const { model, prompt, images = [], size, count, seed } = request;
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
  if (seed !== undefined && !Number.isSafeInteger(seed)) {
    throw LlmClientError.configuration(
      `request.seed must be from 0 to ${Number.MAX_SAFE_INTEGER}`,
    );
  }
  checkProviderFields(connection.kind, request);
  for (const image of images) {
    checkImage(connection.kind, image);
  }
  return request;
}

/** Every field the provider's table refuses: one it has no field for, and webp on Gemini. */
function checkProviderFields(kind: ProviderKind, request: ImageRequest): void {
  for (const field of missingFields(kind)) {
    if (request[field] !== undefined) {
      throw LlmClientError.configuration(`this provider has no field for request.${field}`);
    }
  }
  if (kind === "gemini" && request.output_format === "webp") {
    throw LlmClientError.configuration("gemini makes no webp");
  }
}

/**
 * An image to change: base64 data of an image type, or a URL that is not blank where the provider
 * takes one.
 */
function checkImage(kind: ProviderKind, image: MediaSource): void {
  switch (image.kind) {
    case "url":
      if (kind === "openai_compatible") {
        throw byUrl();
      }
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
      if (strictBase64(image.data) === undefined) {
        throw LlmClientError.configuration("the data of an image must be base64 and not empty");
      }
      break;
    default:
      assertNever(image, "unhandled MediaSource");
  }
}

function byUrl(): LlmClientError {
  return LlmClientError.configuration(
    "this provider takes an image only as base64 data, not by URL",
  );
}

/** The fields of OpenAI's dialect, in the order a form has them. */
function commonBody(request: ImageRequest): Record<string, string | number> {
  const { size } = request;
  return {
    model: request.model,
    prompt: request.prompt,
    ...defined("size", size && `${size.width}x${size.height}`),
    ...defined("quality", request.quality),
    ...defined("background", request.background),
    ...defined("output_format", request.output_format),
    ...defined("n", request.count),
    ...defined("seed", request.seed),
  };
}

/** The body for OpenAI's own API; with images it goes to `images/edits`. */
export function openAiImageBody(request: ImageRequest): CallBody {
  const { images = [] } = request;
  const body = {
    ...commonBody(request),
    ...(images.length > 0 ? { images: images.map((i) => ({ image_url: mediaUrl(i) })) } : {}),
  };
  return jsonCallBody(body, request);
}

/**
 * The body for another server of OpenAI's dialect: JSON, or a form when it holds images. `responseFormat` asks
 * the server for the image instead of its URL; Azure's models refuse the field.
 */
export function compatImageBody(request: ImageRequest, responseFormat: boolean): CallBody {
  const fields = {
    ...commonBody(request),
    ...(responseFormat ? { response_format: "b64_json" } : {}),
  };
  const { images = [] } = request;
  if (images.length === 0) {
    return jsonCallBody(fields, request);
  }
  const name = images.length === 1 ? "image" : "image[]";
  const files = images.map((image) => {
    if (image.kind === "url") {
      throw byUrl();
    }
    const { media_type: mediaType, data } = image;
    const filename = mediaType.toLowerCase().replace("/", ".");
    return { name, filename, mediaType, bytes: Buffer.from(data, "base64") };
  });
  const texts = Object.entries(fields).map(([field, value]) => [field, String(value)] as const);
  return formCallBody(texts, files, request);
}

/** `preferences` is OpenRouter's `provider` object. */
export function openRouterImageBody(
  request: ImageRequest,
  preferences: JsonValue | undefined,
): CallBody {
  const { images = [] } = request;
  const references = images.map((i) => ({ type: "image_url", image_url: { url: mediaUrl(i) } }));
  const body = {
    ...commonBody(request),
    ...defined("aspect_ratio", request.aspect_ratio),
    ...defined("resolution", request.resolution),
    ...(references.length > 0 ? { input_references: references } : {}),
    ...defined("provider", preferences),
  };
  return jsonCallBody(body, request);
}

export function geminiImageBody(request: ImageRequest): CallBody {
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
  const body = {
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
  return jsonCallBody(body, request);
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
  const bytes = typeof data === "string" ? strictBase64(data) : undefined;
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

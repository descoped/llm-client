import { randomUUID } from "node:crypto";
import { jcsCanonicalize } from "../cassette.js";
import {
  cloneCredential,
  exposeCredential,
  type ProviderAuthMode,
  type ProviderCredential,
} from "../credential.js";
import {
  checkDecisionRequest,
  parseDecisionRequest,
  type DecisionRequest,
  type DecisionResponse,
} from "../decision.js";
import {
  CallSpec,
  classifyGenericStatus,
  HttpEgress,
  retryAfterSeconds,
  type EgressOptions,
  type ErrorResponse,
} from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { decisionTokens } from "../observer.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  refuseCancelledOrClosed,
  resolveClientOptions,
  type ChunkStream,
  type ClientOptions,
  type Decider,
  type Embedder,
  type ImageGenerator,
  type SpeechGenerator,
  type Transcriber,
  type Chat,
  type Provider,
  type ResolvedClientOptions,
} from "../provider.js";
import { isStrictConformant } from "../schema.js";
import type { SseEvent } from "../sse.js";
import {
  type EmbeddingRequest,
  type EmbeddingResponse,
  type ImageRequest,
  type ImageResponse,
  type TranscriptionRequest,
  type TranscriptionResponse,
  isPlainObject,
  citedText,
  type Citation,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
  type Message,
  type ModelInfo,
  type ChatCapability,
  type ProviderTool,
  type StreamingChunk,
  type TokenUsage,
  type ToolChoice,
  type UpstreamRoute,
  parseJson,
  parseWireJson,
  type MediaBlock,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  asString,
  decodeUtf8Lossy,
  eventObject,
  encodePathSegment,
  encodeQueryValue,
  isOpenAiContextOverflow,
  isOpenAiQuotaCode,
  openAiTransientStatus,
  jsonBody,
  jsonInString,
  nonNegIntField,
  noAnswer,
  NO_ERROR_MESSAGE,
  parseOpenAiError,
  parseOpenAiModelsList,
  DEFAULT_DOCUMENT_NAME,
  mediaUrl,
  toolResultOutput,
  citationsIn,
  setOptions,
  urlCitation,
  wireLocation,
  jsonAnswer,
  noOpenCall,
  toolArguments,
  StreamBlocks,
  mergeCounts,
  requireWellFormed,
} from "./shared.js";
import { chatCapabilities, HttpChat } from "./chat.js";
import {
  readDecision,
  readDecisionBody,
  systemOneBody,
  systemOneCapabilities,
  systemOneContextExceeded,
} from "./system_one.js";
import { withOptions } from "./provider_options.js";
import {
  embeddingUsage,
  openAiEmbeddingBody,
  HttpEmbedder,
  openAiTextTooLong,
  vectorsInOrder,
} from "./embeddings.js";
import {
  compatImageBody,
  HttpImageGenerator,
  openRouterImageBody,
  readOpenAiImages,
  refusedPrompt,
  refusedPromptIn,
} from "./images.js";
import {
  AudioDecoder,
  audioType,
  HttpSpeechGenerator,
  openAiSpeechBody,
  readAudio,
} from "./speech.js";
import type { CallBody } from "./call_body.js";
import {
  HttpTranscriber,
  openAiTranscriptionBody,
  openRouterTranscriptionBody,
  readOpenAiTranscript,
  type Audio,
} from "./transcription.js";

export const OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1";

type ChatDialect = "generic_compat" | "azure" | "openrouter";

const DEFAULT_CHAT_CAPABILITIES: readonly ChatCapability[] = [
  "streaming",
  "tool_use",
  "structured_outputs",
];

const OPENROUTER_CAPABILITIES: readonly ChatCapability[] = [
  ...DEFAULT_CHAT_CAPABILITIES,
  "web_search",
  "web_fetch",
];

export class OpenAiChatProvider implements Provider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential | undefined;
  readonly #authMode: ProviderAuthMode;
  readonly #dialect: ChatDialect;
  readonly #egress: HttpEgress;
  readonly chat: Chat;
  readonly embedder: Embedder;
  readonly transcriber: Transcriber;
  readonly imageGenerator: ImageGenerator;
  readonly speechGenerator: SpeechGenerator;
  /** OpenRouter's decision route (`spec/v0.3.md` §7.6, OpenRouter); Chat Completions has none. */
  readonly decider?: Decider;
  #closed = false;

  private constructor(
    profile: ProviderProfile,
    credential: ProviderCredential | undefined,
    authMode: ProviderAuthMode,
    dialect: ChatDialect,
    options: ResolvedClientOptions,
  ) {
    // The egress refuses an observer; build it before the secret is copied, so a refusal leaves no copy.
    this.#egress = new HttpEgress(options, profile, () => this.#credential);
    this.#profile = profile;
    this.#credential = credential === undefined ? undefined : cloneCredential(credential);
    this.#authMode = authMode;
    this.#dialect = dialect;
    this.chat = new HttpChat({
      kind: profile.kind,
      authMode,
      capabilities: chatCapabilities(
        options,
        dialect === "openrouter" ? OPENROUTER_CAPABILITIES : DEFAULT_CHAT_CAPABILITIES,
      ),
      minOutputTokens: 1,
      isClosed: () => this.#closed,
      send: (request, signal) => this.#send(request, signal),
      sendStream: (request, signal) => this.#sendStream(request, signal),
    });
    this.embedder = new HttpEmbedder({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: () => this.#endpointUrl("embeddings"),
      headers: () => this.#buildHeaders(false),
      body: (request) => this.#embeddingBody(request),
      textTooLong: (resp, model) =>
        openAiTextTooLong(resp, model, dialect === "openrouter" ? withProviderMessage : undefined),
      classifyError: (resp, model) => this.#classifyError(resp, model),
      read: (raw, request) => parseOpenAiEmbeddings(raw, request, dialect === "openrouter"),
    });
    this.transcriber = new HttpTranscriber({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: () => this.#endpointUrl("audio/transcriptions"),
      headers: () => this.#buildAuthAndVendorHeaders(),
      body: (request, audio) => this.#transcriptionBody(request, audio),
      classifyError: (resp, model) => this.#classifyError(resp, model),
      read: (raw, { model }) => parseOpenAiTranscript(raw, model, dialect === "openrouter"),
    });
    this.imageGenerator = new HttpImageGenerator({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: (request) => this.#imageUrl(request),
      headers: () => this.#buildAuthAndVendorHeaders(),
      body: (request) => this.#imageBody(request),
      classifyError: (resp, model) => refusedPromptIn(resp.body) ?? this.#classifyError(resp, model),
      read: (raw, { model }) => parseOpenAiImages(raw, model, dialect === "openrouter"),
    });
    this.speechGenerator = new HttpSpeechGenerator({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: () => this.#endpointUrl("audio/speech"),
      headers: () => this.#buildAuthAndVendorHeaders(),
      body: (request) =>
        openAiSpeechBody(
          request,
          dialect === "openrouter" ? this.#egress.options.openrouterProviderPreferences : undefined,
        ),
      classifyError: (resp, model) => this.#classifyError(resp, model),
      read: (raw, contentType, { format, model }) =>
        readAudio(raw, contentType, format, (error) =>
          classifyChatErrorObject(error, model, dialect === "openrouter"),
        ),
      decoder: (contentType, { format }) => {
        const mediaType = audioType(contentType, format);
        return mediaType === undefined ? undefined : new AudioDecoder(mediaType);
      },
    });
    switch (dialect) {
      case "openrouter":
        this.decider = {
          capabilities: systemOneCapabilities,
          decide: (request, signal) => this.#decide(request, signal),
        };
        break;
      case "azure":
      case "generic_compat":
        break;
      default:
        assertNever(dialect, "unhandled ChatDialect");
    }
  }

  static newCompatible(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ): OpenAiChatProvider {
    if (profile.kind !== "openai_compatible") {
      throw LlmClientError.configuration(
        "newCompatible requires ProviderKind 'openai_compatible'",
      );
    }
    const dialect: ChatDialect = profile.isAzure() ? "azure" : "generic_compat";
    if ((credential === null || credential === undefined) && !profile.allowsAuthless) {
      throw LlmClientError.configuration("profile requires a credential");
    }
    let authMode: ProviderAuthMode = "unspecified";
    if (credential !== null && credential !== undefined) {
      if (credential.isClosed) {
        throw LlmClientError.configuration("credential has been closed");
      }
      if (credential.kind !== "api_key") {
        throw LlmClientError.configuration(
          `openai_compatible requires api_key credential, got ${credential.authMode()}`,
        );
      }
      authMode = credential.authMode();
    }
    const resolved = resolveClientOptions(options);
    return new OpenAiChatProvider(profile, credential ?? undefined, authMode, dialect, resolved);
  }

  static newOpenRouter(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ): OpenAiChatProvider {
    if (profile.kind !== "openrouter") {
      throw LlmClientError.configuration("newOpenRouter requires ProviderKind 'openrouter'");
    }
    if (credential === null || credential === undefined) {
      throw LlmClientError.configuration("openrouter requires an api_key credential");
    }
    if (credential.isClosed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    if (credential.kind !== "api_key") {
      throw LlmClientError.configuration(
        `openrouter requires api_key credential, got ${credential.authMode()}`,
      );
    }
    const resolved = resolveClientOptions(options);
    return new OpenAiChatProvider(
      profile,
      credential,
      credential.authMode(),
      "openrouter",
      resolved,
    );
  }

  name(): string {
    return this.#profile.id;
  }

  kind(): ProviderKind {
    return this.#profile.kind;
  }

  authMode(): ProviderAuthMode {
    return this.#authMode;
  }

  /** One unary chat request, after the chat's pre-flight. */
  async #send(request: LlmRequest, signal: AbortSignal | undefined): Promise<LlmResponse> {
    const body = buildChatBody(request, false, this.#dialect, this.#profile, this.#egress.options);

    const isOpenRouter = this.#dialect === "openrouter";
    return this.#egress.unary(
      signal,
      CallSpec.dispatch(request),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl("chat/completions"),
        method: "POST",
        headers: this.#buildHeaders(false),
        body: jsonBody(body),
      }),
      (resp) => this.#classifyError(resp, request.model),
      (raw) => {
        const root = jsonAnswer(raw, "Chat Completions");
        const choices = root["choices"];
        // A provider that failed after part of the answer: OpenRouter puts the error on the choice.
        const choiceErr =
          isOpenRouter && Array.isArray(choices) ? asRecord(asRecord(choices[0])?.["error"]) : undefined;
        const bodyErr = asRecord(root["error"]);
        if (bodyErr !== undefined) {
          throw classifyChatErrorObject(bodyErr, request.model, isOpenRouter);
        }
        if (choiceErr !== undefined) {
          throw classifyChatErrorObject(choiceErr, request.model, isOpenRouter);
        }
        return parseChatBody(root, request.model, isOpenRouter);
      },
      (response) => response.usage,
    );
  }

  /** One streaming chat request, after the chat's pre-flight. */
  async #sendStream(request: LlmRequest, signal: AbortSignal | undefined): Promise<ChunkStream> {
    const body = buildChatBody(request, true, this.#dialect, this.#profile, this.#egress.options);

    const head = await this.#egress.stream(
      signal,
      CallSpec.dispatchStream(request),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl("chat/completions"),
        method: "POST",
        headers: this.#buildHeaders(true),
        body: jsonBody(body),
      }),
      (resp) => this.#classifyError(resp, request.model),
    );

    const initial: StreamingChunk[] = [{ kind: "model_id", model: request.model }];
    const translator = new ChatStreamTranslator(this.#dialect === "openrouter", request.model);
    return this.#egress.createSseStream(head, initial, signal, (ev) => translator.translate(ev));
  }

  /**
   * One decision over OpenRouter's `POST {base}/decisions`, which speaks the System One protocol: System One's
   * body with the provider preferences, its reading of the answer with `upstream_route`, and OpenRouter's errors
   * after System One's over-context phrases.
   */
  async #decide(unchecked: DecisionRequest, signal: AbortSignal | undefined): Promise<DecisionResponse> {
    refuseCancelledOrClosed(signal, this.#closed);
    // A caller without types may pass anything.
    const request = parseDecisionRequest(unchecked);
    checkDecisionRequest(request, systemOneCapabilities());
    const body = systemOneBody(request, this.#egress.options.openrouterProviderPreferences);
    return this.#egress.unary(
      signal,
      CallSpec.decide(request.model),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl("decisions"),
        method: "POST",
        headers: this.#buildHeaders(false),
        body,
      }),
      (resp) =>
        systemOneContextExceeded(resp.status, openRouterErrorMessage(resp.body), request.model) ??
        this.#classifyError(resp, request.model),
      (raw) => parseOpenRouterDecision(request, raw),
      (response) => decisionTokens(response.usage),
    );
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    refuseCancelledOrClosed(signal, this.#closed);
    return this.#egress.unary(
      signal,
      CallSpec.listModels(),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#modelsUrl(),
        method: "GET",
        headers: this.#buildAuthAndVendorHeaders(),
      }),
      (resp) => this.#classifyError(resp, ""),
      (raw) => parseOpenAiModelsList(raw, this.#dialect === "openrouter"),
      () => undefined,
    );
  }

  close(): void {
    this.#closed = true;
    this.#egress.close();
    this.#credential?.close();
  }

  [Symbol.dispose](): void {
    this.close();
  }

  #embeddingBody(request: EmbeddingRequest): Record<string, unknown> {
    switch (this.#dialect) {
      case "openrouter":
        return openAiEmbeddingBody(
          request,
          "base64",
          this.#egress.options.openrouterProviderPreferences,
        );
      case "azure":
      case "generic_compat":
        return openAiEmbeddingBody(request, "float");
      default:
        return assertNever(this.#dialect, "unhandled ChatDialect");
    }
  }

  #transcriptionBody(request: TranscriptionRequest, audio: Audio): CallBody {
    switch (this.#dialect) {
      case "openrouter":
        return openRouterTranscriptionBody(
          request,
          audio,
          this.#egress.options.openrouterProviderPreferences,
        );
      case "azure":
      case "generic_compat":
        return openAiTranscriptionBody(request, audio, "language");
      default:
        return assertNever(this.#dialect, "unhandled ChatDialect");
    }
  }

  #imageUrl({ images = [] }: ImageRequest): string {
    if (this.#dialect === "openrouter") {
      return this.#endpointUrl("images");
    }
    return this.#endpointUrl(images.length > 0 ? "images/edits" : "images/generations");
  }

  #imageBody(request: ImageRequest): CallBody {
    switch (this.#dialect) {
      case "openrouter":
        return openRouterImageBody(request, this.#egress.options.openrouterProviderPreferences);
      case "azure":
        return compatImageBody(request, false);
      case "generic_compat":
        return compatImageBody(request, true);
      default:
        return assertNever(this.#dialect, "unhandled ChatDialect");
    }
  }

  #endpointUrl(
    operation:
      | "chat/completions"
      | "embeddings"
      | "audio/transcriptions"
      | "images"
      | "images/generations"
      | "images/edits"
      | "audio/speech"
      | "decisions",
  ): string {
    switch (this.#dialect) {
      case "azure": {
        const base = this.#profile.baseUrl;
        const deployment = this.#profile.deployment;
        const apiVersion = this.#profile.apiVersion;
        if (base === undefined) {
          throw LlmClientError.configuration("missing Azure base_url");
        }
        if (deployment === undefined) {
          throw LlmClientError.configuration("missing Azure deployment");
        }
        if (apiVersion === undefined) {
          throw LlmClientError.configuration("missing Azure api_version");
        }
        const encodedDeployment = encodePathSegment(deployment);
        const encodedVersion = encodeQueryValue(apiVersion);
        return `${base}/openai/deployments/${encodedDeployment}/${operation}?api-version=${encodedVersion}`;
      }
      case "generic_compat": {
        const base = this.#profile.baseUrl;
        if (base === undefined) {
          throw LlmClientError.configuration("missing openai_compatible base_url");
        }
        return `${base}/v1/${operation}`;
      }
      case "openrouter": {
        const base = this.#profile.baseUrl ?? OPENROUTER_DEFAULT_BASE_URL;
        return `${base}/${operation}`;
      }
      default:
        return assertNever(this.#dialect, "unhandled ChatDialect");
    }
  }

  #modelsUrl(): string {
    switch (this.#dialect) {
      case "azure": {
        const base = this.#profile.baseUrl;
        const apiVersion = this.#profile.apiVersion;
        if (base === undefined) {
          throw LlmClientError.configuration("missing Azure base_url");
        }
        if (apiVersion === undefined) {
          throw LlmClientError.configuration("missing Azure api_version");
        }
        const encodedVersion = encodeQueryValue(apiVersion);
        return `${base}/openai/models?api-version=${encodedVersion}`;
      }
      case "generic_compat": {
        const base = this.#profile.baseUrl;
        if (base === undefined) {
          throw LlmClientError.configuration("missing openai_compatible base_url");
        }
        return `${base}/v1/models`;
      }
      case "openrouter": {
        const base = this.#profile.baseUrl ?? OPENROUTER_DEFAULT_BASE_URL;
        return `${base}/models`;
      }
      default:
        return assertNever(this.#dialect, "unhandled ChatDialect");
    }
  }

  #buildAuthAndVendorHeaders(): Record<string, string> {
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    const headers: Record<string, string> = {};
    if (this.#credential !== undefined) {
      const exposed = exposeCredential(this.#credential);
      if (exposed.kind !== "api_key") {
        throw LlmClientError.configuration("chat completions provider requires api_key credential");
      }
      switch (this.#dialect) {
        case "azure":
          headers["api-key"] = exposed.key;
          break;
        case "generic_compat":
        case "openrouter":
          headers["authorization"] = `Bearer ${exposed.key}`;
          break;
        default:
          assertNever(this.#dialect, "unhandled ChatDialect");
      }
    }
    if (this.#dialect === "openrouter") {
      if (this.#egress.options.openrouterReferer !== undefined) {
        headers["http-referer"] = this.#egress.options.openrouterReferer;
      }
      if (this.#egress.options.openrouterTitle !== undefined) {
        headers["x-title"] = this.#egress.options.openrouterTitle;
      }
    }
    return headers;
  }

  #buildHeaders(stream: boolean): Record<string, string> {
    const headers = this.#buildAuthAndVendorHeaders();
    headers["content-type"] = "application/json";
    if (stream) {
      headers["accept"] = "text/event-stream";
    }
    return headers;
  }

  #classifyError(resp: ErrorResponse, model: string): LlmClientError {
    let body = resp.body;
    if (this.#dialect === "openrouter") {
      const raw = decodeUtf8Lossy(resp.body);
      let errObj: Record<string, unknown> | undefined;
      try {
        errObj = asRecord(asRecord(parseWireJson(raw))?.["error"]);
      } catch {
        errObj = undefined;
      }
      const named = errObj === undefined ? undefined : withProviderMessage(errObj);
      const message = asString(named?.["message"]) ?? raw;
      const orErr = classifyOpenRouterErrorObject(resp.status, named, message, retryAfterSeconds(resp), model);
      if (orErr !== undefined) {
        return orErr;
      }
      if (named !== errObj) {
        body = new TextEncoder().encode(JSON.stringify({ error: named }));
      }
    }
    const parsed = parseOpenAiError(resp.status, body, model);
    if (parsed.kind === "classified") {
      return parsed.error;
    }
    return classifyGenericStatus(resp, parsed.message);
  }
}

/**
 * The answer to `request` in the body of a `2xx` answer from OpenRouter's decision route: System One's, with the
 * cost and the receipt in `upstream_route` as on its chat (`spec/v0.3.md` §7.6, OpenRouter).
 */
export function parseOpenRouterDecision(request: DecisionRequest, raw: Uint8Array): DecisionResponse {
  const body = readDecisionBody(raw);
  const upstreamRoute = parseOpenRouterRoute(body);
  const { vendor, ...read } = readDecision(request, body);
  return {
    ...read,
    ...(upstreamRoute !== undefined ? { upstream_route: upstreamRoute } : {}),
    ...(vendor !== undefined ? { vendor } : {}),
  };
}

/**
 * The message of an OpenRouter error body: `error.message` with the provider's text after it, or the body's own
 * text when it has no `error.message` string.
 */
export function openRouterErrorMessage(body: Uint8Array): string {
  const raw = decodeUtf8Lossy(body);
  let errObj: Record<string, unknown> | undefined;
  try {
    errObj = asRecord(asRecord(parseWireJson(raw))?.["error"]);
  } catch {
    errObj = undefined;
  }
  return asString(errObj === undefined ? undefined : withProviderMessage(errObj)["message"]) ?? raw;
}

/** OpenRouter's error with the provider's own message after its own (spec §7, Provider errors). */
function withProviderMessage(errObj: Record<string, unknown>): Record<string, unknown> {
  const message = asString(errObj["message"]);
  const raw = asString(asRecord(errObj["metadata"])?.["raw"]);
  if (message === undefined || raw === undefined) {
    return errObj;
  }
  let payload: Record<string, unknown> | undefined;
  try {
    payload = asRecord(parseWireJson(raw));
  } catch {
    payload = undefined;
  }
  const text =
    asString(asRecord(payload?.["error"])?.["message"]) ?? asString(payload?.["message"]) ?? raw;
  return { ...errObj, message: `${message}: ${text}` };
}

function classifyOpenRouterErrorObject(
  status: number | undefined,
  errObj: Record<string, unknown> | undefined,
  msg: string,
  retryAfter: number | undefined,
  model: string,
): LlmClientError | undefined {
  const meta = asRecord(errObj?.["metadata"]);
  const errorType = asString(meta?.["error_type"]);
  if (errorType === "context_length_exceeded") {
    return LlmClientError.contextExceeded(model);
  }

  switch (status) {
    case 402:
      // The account's other calls hold its budget for now: the credit is not spent (spec §7).
      return meta?.["limit_source"] === "openrouter_in_flight_budget"
        ? LlmClientError.rateLimited("rate", retryAfter)
        : LlmClientError.configuration(msg);
    case 403:
      if (
        (meta?.["reasons"] !== undefined && meta["reasons"] !== null) ||
        errorType === "content_policy_violation" ||
        errorType === "refusal"
      ) {
        return LlmClientError.filtered({ kind: "safety" });
      }
      return undefined;
    case 408:
      return LlmClientError.transient(status, msg);
    default:
      return undefined;
  }
}

/** A tool OpenRouter runs; no other Chat Completions provider advertises one (spec §7). */
function openRouterTool(tool: ProviderTool): Record<string, unknown> {
  let parameters: Record<string, unknown>;
  switch (tool.kind) {
    case "web_search":
      parameters = setOptions({
        max_uses: tool.max_uses,
        allowed_domains: tool.allowed_domains,
        // OpenRouter ignores a parameter it does not know, and this is its name for search.
        excluded_domains: tool.blocked_domains,
        user_location: wireLocation(tool.user_location),
      });
      break;
    case "web_fetch":
      parameters = setOptions({
        max_uses: tool.max_uses,
        allowed_domains: tool.allowed_domains,
        blocked_domains: tool.blocked_domains,
        max_content_tokens: tool.max_content_tokens,
      });
      break;
    case "code_execution":
    case "file_search":
    case "mcp":
    case "tool_search":
      // Refused pre-flight (spec §2.5 step 5): OpenRouter has none of these here.
      throw LlmClientError.capabilityUnsupported(tool.kind);
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
  return {
    type: `openrouter:${tool.kind}`,
    ...(Object.keys(parameters).length > 0 ? { parameters } : {}),
  };
}

/** The URL citations in a message's or a delta's `annotations`. */
function annotationCitations(obj: Record<string, unknown>): Citation[] {
  return citationsIn(obj["annotations"], (annotation) => {
    const cited = asRecord(annotation["url_citation"]);
    return annotation["type"] === "url_citation" && cited !== undefined
      ? urlCitation(cited)
      : undefined;
  });
}

/** An image or a document as one content part. */
function mediaPart(block: MediaBlock, dialect: ChatDialect): Record<string, unknown> {
  if (block.kind === "image") {
    return { type: "image_url", image_url: { url: mediaUrl(block.source) } };
  }
  const filename =
    block.filename ?? (dialect === "openrouter" ? undefined : DEFAULT_DOCUMENT_NAME);
  return {
    type: "file",
    file: {
      ...(filename !== undefined ? { filename } : {}),
      file_data: mediaUrl(block.source),
    },
  };
}

/**
 * The wire messages of one message: a user message's tool results go first, each a `tool`
 * message of its own.
 */
function chatMessages(
  msg: Message,
  dialect: ChatDialect,
  profile: ProviderProfile,
): Record<string, unknown>[] {
  switch (msg.role) {
    case "system":
      return [systemMessage(msg.content)];
    case "user":
      return userMessages(msg.content, dialect);
    case "assistant":
      return [assistantMessage(msg.content, dialect, profile)];
    default:
      return assertNever(msg.role, "unhandled Role");
  }
}

/** A system message: its text blocks joined into one string. */
function systemMessage(content: readonly ContentBlock[]): Record<string, unknown> {
  let text = "";
  for (const block of content) {
    switch (block.kind) {
      case "text":
        text += block.text;
        break;
      case "image":
      case "document":
      case "tool_use":
      case "tool_result":
      case "thinking":
      case "redacted_thinking":
      case "provider_tool":
        throw LlmClientError.internal("system message may contain only text content blocks");
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return { role: "system", content: text };
}

/**
 * A user message: each tool result as a `tool` message, then the text as one string, or as parts
 * when there is an image or a document; no user message without either.
 */
function userMessages(
  content: readonly ContentBlock[],
  dialect: ChatDialect,
): Record<string, unknown>[] {
  const wireMessages: Record<string, unknown>[] = [];
  let textParts = "";
  const parts: unknown[] = [];
  let hasMedia = false;
  for (const block of content) {
    switch (block.kind) {
      case "tool_result":
        wireMessages.push({
          role: "tool",
          tool_call_id: block.tool_use_id,
          content: toolResultOutput(block, "text", (item) => mediaPart(item, dialect)),
        });
        break;
      case "text":
        textParts += block.text;
        parts.push({ type: "text", text: block.text });
        break;
      case "image":
      case "document":
        hasMedia = true;
        parts.push(mediaPart(block, dialect));
        break;
      case "tool_use":
      case "thinking":
      case "redacted_thinking":
      case "provider_tool":
        throw LlmClientError.internal(
          "user message may contain only text, image, document or tool_result blocks",
        );
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  if (hasMedia) {
    wireMessages.push({ role: "user", content: parts });
  } else if (textParts.length > 0) {
    wireMessages.push({ role: "user", content: textParts });
  }
  return wireMessages;
}

/** An assistant message: its text, its tool calls, and its reasoning where the dialect takes it back. */
function assistantMessage(
  content: readonly ContentBlock[],
  dialect: ChatDialect,
  profile: ProviderProfile,
): Record<string, unknown> {
  let textParts = "";
  const toolCalls: unknown[] = [];
  let reasoning = "";
  const reasoningDetails: unknown[] = [];
  for (const block of content) {
    switch (block.kind) {
      case "text":
        textParts += block.text;
        break;
      case "tool_use":
        toolCalls.push({
          id: block.id,
          type: "function",
          function: { name: block.name, arguments: jsonInString(block.input) },
        });
        break;
      // Never into the visible `content`. What another provider signed or encrypted is left out.
      case "thinking":
        if (block.encrypted !== undefined && block.provider === "openrouter") {
          reasoningDetails.push(...parseReasoningDetails(block.encrypted));
        } else if (block.encrypted === undefined && block.signature === undefined) {
          reasoning += block.text;
        }
        break;
      case "redacted_thinking":
        break;
      // Chat Completions has no block of its own for a provider's tools.
      case "provider_tool":
        break;
      case "image":
      case "document":
      case "tool_result":
        throw LlmClientError.internal(
          "assistant message cannot contain image, document or tool_result blocks",
        );
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  const obj: Record<string, unknown> = { role: "assistant" };
  if (textParts.length > 0 || toolCalls.length === 0) {
    obj["content"] = textParts;
  }
  if (toolCalls.length > 0) {
    obj["tool_calls"] = toolCalls;
  }
  replayReasoning(obj, dialect, profile, reasoning, reasoningDetails);
  return obj;
}

/**
 * Sets the reasoning an assistant message replays, in the dialect's own field: OpenRouter's
 * `reasoning_details` (else `reasoning`), a compatible server's configured field.
 */
function replayReasoning(
  obj: Record<string, unknown>,
  dialect: ChatDialect,
  profile: ProviderProfile,
  reasoning: string,
  reasoningDetails: unknown[],
): void {
  switch (dialect) {
    case "openrouter":
      if (reasoningDetails.length > 0) {
        obj["reasoning_details"] = reasoningDetails;
      } else if (reasoning.length > 0) {
        obj["reasoning"] = reasoning;
      }
      break;
    case "generic_compat":
    case "azure":
      // Never set on an Azure profile, so Azure is sent none.
      if (profile.reasoningField !== undefined && reasoning.length > 0) {
        obj[profile.reasoningField] = reasoning;
      }
      break;
    default:
      assertNever(dialect, "unhandled ChatDialect");
  }
}

/** The `tool_choice` value of a Chat Completions request. */
function chatToolChoice(tc: ToolChoice): unknown {
  switch (tc.kind) {
    case "auto":
      return "auto";
    case "none":
      return "none";
    case "required":
      return "required";
    case "tool":
      return { type: "function", function: { name: tc.name } };
    default:
      return assertNever(tc, "unhandled ToolChoice");
  }
}

function buildChatBody(
  request: LlmRequest,
  stream: boolean,
  dialect: ChatDialect,
  profile: ProviderProfile,
  options: EgressOptions,
): Record<string, unknown> {
  const body: Record<string, unknown> = {
    model: request.model,
    messages: request.messages.flatMap((msg) => chatMessages(msg, dialect, profile)),
  };

  switch (dialect) {
    case "azure":
      body["max_completion_tokens"] = request.max_tokens;
      break;
    case "generic_compat":
    case "openrouter":
      body["max_tokens"] = request.max_tokens;
      break;
    default:
      assertNever(dialect, "unhandled ChatDialect");
  }

  body["stream"] = stream;
  if (stream) {
    body["stream_options"] = { include_usage: true };
  }

  const tools = [
    ...request.tools.map((t) => ({
      type: "function",
      function: {
        name: t.name,
        description: t.description,
        parameters: t.input_schema,
        strict: t.strict ?? isStrictConformant(t.input_schema),
      },
    })),
    ...(request.provider_tools ?? []).map(openRouterTool),
  ];
  if (tools.length > 0) {
    body["tools"] = tools;
  }

  if (request.tool_choice !== undefined) {
    body["tool_choice"] = chatToolChoice(request.tool_choice);
  }

  switch (request.response_format.kind) {
    case "auto":
      break;
    case "json_schema":
      body["response_format"] = {
        type: "json_schema",
        json_schema: {
          name: request.response_format.name,
          schema: request.response_format.schema,
          strict: true,
        },
      };
      break;
    default:
      assertNever(request.response_format, "unhandled ResponseFormat");
  }

  if (request.sampling.temperature !== undefined) {
    body["temperature"] = request.sampling.temperature;
  }
  if (request.sampling.top_p !== undefined) {
    body["top_p"] = request.sampling.top_p;
  }
  if (request.sampling.top_k !== undefined) {
    body["top_k"] = request.sampling.top_k;
  }

  if (request.reasoning !== undefined) {
    switch (dialect) {
      case "openrouter":
        body["reasoning"] = { effort: request.reasoning };
        break;
      case "azure":
      case "generic_compat":
        body["reasoning_effort"] = request.reasoning;
        break;
      default:
        assertNever(dialect, "unhandled ChatDialect");
    }
  }

  if (dialect === "openrouter" && options.openrouterProviderPreferences !== undefined) {
    body["provider"] = options.openrouterProviderPreferences;
  }

  return withOptions(body, request);
}

/**
 * OpenRouter's `reasoning_details` as this adapter returned them in a thinking block's `encrypted`
 * value; empty for another vendor's value.
 */
function parseReasoningDetails(encrypted: string): readonly Record<string, unknown>[] {
  requireWellFormed(encrypted);
  let items: unknown;
  try {
    items = parseJson(encrypted);
  } catch {
    return [];
  }
  return Array.isArray(items) && items.every(isPlainObject) ? items : [];
}

/**
 * The reasoning text of a message or a delta: `reasoning_content` (DeepSeek) or `reasoning`
 * (OpenRouter, vLLM).
 */
function reasoningText(obj: Record<string, unknown>): string | undefined {
  return asNonEmptyString(obj["reasoning_content"]) ?? asNonEmptyString(obj["reasoning"]);
}

/** The field of a `reasoning_details` item that a stream sends in pieces, if its type has one. */
function reasoningTextKey(item: Record<string, unknown>): "text" | "summary" | undefined {
  switch (item["type"]) {
    case "reasoning.text":
      return "text";
    case "reasoning.summary":
      return "summary";
    default:
      return undefined;
  }
}

/** The `reasoning_details` items of an OpenRouter message or delta. */
function reasoningDetailItems(obj: Record<string, unknown>): Record<string, unknown>[] {
  const details = obj["reasoning_details"];
  return Array.isArray(details) ? details.filter(isPlainObject) : [];
}

/** The opaque value that replays the items, or `undefined` when there are none. */
function encodeReasoningDetails(items: Record<string, unknown>[]): string | undefined {
  // Parsed from JSON, so every value in the items is a JSON value.
  return items.length > 0 ? jcsCanonicalize(items as JsonValue) : undefined;
}

/**
 * Collects the `reasoning_details` of a stream's deltas (spec §7): pieces of one item are joined,
 * every other item and field is kept as it came.
 */
class StreamedReasoningDetails {
  #items: Record<string, unknown>[] = [];

  add(delta: Record<string, unknown>): void {
    for (const item of reasoningDetailItems(delta)) {
      const textKey = reasoningTextKey(item);
      const last = this.#items.at(-1);
      if (
        textKey === undefined ||
        last === undefined ||
        last["type"] !== item["type"] ||
        last["index"] !== item["index"]
      ) {
        this.#items.push(item);
        continue;
      }
      const joined: Record<string, unknown> = {
        ...last,
        ...Object.fromEntries(Object.entries(item).filter(([, value]) => value !== null)),
      };
      const text = last[textKey];
      const more = item[textKey];
      if (typeof text === "string" && typeof more === "string") {
        joined[textKey] = text + more;
      }
      this.#items[this.#items.length - 1] = joined;
    }
  }

  /** The encoded items collected so far, which are then forgotten. */
  take(): string | undefined {
    const items = this.#items;
    this.#items = [];
    return encodeReasoningDetails(items);
  }
}

function parseChatUsage(usageVal: unknown): TokenUsage {
  const u = asRecord(usageVal);
  if (u === undefined) {
    return { input_tokens: 0, output_tokens: 0, cached_tokens: 0 };
  }
  const input_tokens = nonNegIntField(u, "prompt_tokens") ?? 0;
  const output_tokens = nonNegIntField(u, "completion_tokens") ?? 0;
  const details = asRecord(u["prompt_tokens_details"]);
  const cached_tokens = nonNegIntField(details, "cached_tokens") ?? 0;
  const searches = nonNegIntField(asRecord(u["server_tool_use_details"]), "web_search_requests");
  return {
    input_tokens,
    output_tokens,
    cached_tokens,
    ...(searches !== undefined ? { web_search_requests: searches } : {}),
  };
}

/**
 * Writes a finite number as a plain decimal: the shortest digits that read back as the same double (as `String`
 * gives them), never in exponent form, with no trailing fractional zeros.
 */
function plainDecimal(n: number): string {
  const text = String(n);
  const e = text.indexOf("e");
  if (e === -1) {
    return text;
  }
  const sign = text.startsWith("-") ? "-" : "";
  const [whole = "", fraction = ""] = text.slice(sign.length, e).split(".");
  const digits = whole + fraction;
  const point = whole.length + Number(text.slice(e + 1));
  if (point <= 0) {
    return `${sign}0.${"0".repeat(-point)}${digits}`;
  }
  if (point >= digits.length) {
    return `${sign}${digits}${"0".repeat(point - digits.length)}`;
  }
  return `${sign}${digits.slice(0, point)}.${digits.slice(point)}`;
}

function parseOpenRouterRoute(root: Record<string, unknown>): UpstreamRoute | undefined {
  const usage = asRecord(root["usage"]);
  const rawCost = usage?.["cost"];
  let settledCostUsd: string | undefined;
  if (typeof rawCost === "string") {
    settledCostUsd = asNonEmptyString(rawCost);
  } else if (typeof rawCost === "number") {
    if (!Number.isFinite(rawCost)) {
      throw LlmClientError.parse("OpenRouter usage.cost is not a finite number");
    }
    settledCostUsd = plainDecimal(rawCost);
  }
  const providerReceipt = asNonEmptyString(root["id"]);
  if (settledCostUsd !== undefined || providerReceipt !== undefined) {
    return {
      ...(settledCostUsd !== undefined ? { settled_cost_usd: settledCostUsd } : {}),
      ...(providerReceipt !== undefined ? { provider_receipt: providerReceipt } : {}),
    };
  }
  return undefined;
}

/**
 * Whether an answer with this finish reason may stop in the middle of a tool call: at the token limit, or
 * where a content filter cut it (spec §7).
 */
function endsMidCall(finishReason: string | undefined): boolean {
  return finishReason === "length" || finishReason === "content_filter";
}

function mapChatFinishReason(raw: string | undefined): FinishReason {
  switch (raw) {
    case undefined:
    case "stop":
      return { kind: "end_turn" };
    case "length":
      return { kind: "max_tokens" };
    case "tool_calls":
    case "function_call":
      return { kind: "tool_use" };
    case "content_filter":
      return { kind: "filtered", reason: { kind: "safety" } };
    default:
      return { kind: "filtered", reason: { kind: "other", reason: raw } };
  }
}

function isCompleteJsonObject(raw: string): boolean {
  try {
    return isPlainObject(parseJson(raw));
  } catch {
    return false;
  }
}

function parseChatBody(
  root: Record<string, unknown>,
  fallbackModel: string,
  isOpenRouter: boolean,
): LlmResponse {
  const choices = root["choices"];
  if (!Array.isArray(choices)) {
    throw noAnswer("Chat Completions", "choices");
  }
  const choice = asRecord(choices[0]);
  const rawFinishReason = asNonEmptyString(choice?.["finish_reason"]);
  const msg = asRecord(choice?.["message"]);
  const content = msg === undefined ? [] : chatMessageContent(msg, rawFinishReason, isOpenRouter);
  const sawRefusal = msg !== undefined && asNonEmptyString(msg["refusal"]) !== undefined;
  const sawToolCall = content.some((block) => block.kind === "tool_use");

  let finishReason: FinishReason = sawRefusal
    ? { kind: "filtered", reason: { kind: "safety" } }
    : mapChatFinishReason(rawFinishReason);
  // As the stream aggregator does (spec §4.2): only end_turn becomes tool_use.
  if (sawToolCall && finishReason.kind === "end_turn") {
    finishReason = { kind: "tool_use" };
  }

  const modelId = asNonEmptyString(root["model"]) ?? fallbackModel;
  const upstreamRoute = isOpenRouter ? parseOpenRouterRoute(root) : undefined;

  return {
    content,
    finish_reason: finishReason,
    usage: parseChatUsage(root["usage"]),
    model_id: modelId,
    ...(upstreamRoute !== undefined ? { upstream_route: upstreamRoute } : {}),
  };
}

/** The content of an answer's message: its reasoning, then its refusal, or else its text and tool calls. */
function chatMessageContent(
  msg: Record<string, unknown>,
  rawFinishReason: string | undefined,
  isOpenRouter: boolean,
): ContentBlock[] {
  const content: ContentBlock[] = [];
  const reasoning = reasoningText(msg);
  if (reasoning !== undefined) {
    content.push({ kind: "thinking", text: reasoning });
  }
  const refusal = asNonEmptyString(msg["refusal"]);
  if (refusal !== undefined) {
    content.push({ kind: "text", text: refusal });
  }
  const text = asNonEmptyString(msg["content"]);
  if (text !== undefined) {
    content.push(citedText(text, annotationCitations(msg)));
  }
  content.push(...chatToolCalls(msg["tool_calls"], rawFinishReason));
  if (isOpenRouter) {
    addReasoningDetails(content, msg);
  }
  return content;
}

/** The id of a call the server gave none (spec §7). */
function mintedCallId(): string {
  return `chat-call:${randomUUID()}`;
}

/** The tool calls of an answer's message, without a last call that was cut off (spec §7). */
function chatToolCalls(tcs: unknown, rawFinishReason: string | undefined): ContentBlock[] {
  if (!Array.isArray(tcs)) {
    return [];
  }
  const calls: ContentBlock[] = [];
  for (const [i, rawTc] of tcs.entries()) {
    const tc = asRecord(rawTc);
    if (tc === undefined) {
      continue;
    }
    // Only the last call can be cut off (spec §7).
    const cutOff = endsMidCall(rawFinishReason) && i === tcs.length - 1;
    const func = asRecord(tc["function"]);
    const name = asString(func?.["name"]) ?? "";
    const args = toolArguments(func?.["arguments"]);
    if (name === "" && args !== "") {
      throw noOpenCall();
    }
    const input = name === "" ? undefined : toolCallInput(args, cutOff);
    if (input === undefined) {
      continue;
    }
    const id = asNonEmptyString(tc["id"]) ?? mintedCallId();
    calls.push({ kind: "tool_use", id, name, input });
  }
  return calls;
}

/**
 * A tool call's arguments as an object, or `undefined` for a cut-off call whose arguments are not
 * one, which is dropped; a call that was not cut off must have them.
 */
function toolCallInput(argsStr: string, cutOff: boolean): JsonObject | undefined {
  if (argsStr === "" && !cutOff) {
    return {};
  }
  let parsed: unknown;
  try {
    parsed = parseJson(argsStr);
  } catch {
    if (cutOff) {
      return undefined;
    }
    throw LlmClientError.parse("Chat Completions tool arguments must be a JSON object");
  }
  if (parsed === null && !cutOff) {
    // A tool without arguments (spec §7).
    parsed = {};
  }
  if (!isPlainObject(parsed)) {
    if (cutOff) {
      return undefined;
    }
    throw LlmClientError.parse("Chat Completions tool arguments must be a JSON object");
  }
  return parsed as JsonObject;
}

/** Whether an entry of `tool_calls` names a tool: one that does not is no call (spec §7). */
function isNamedCall(tc: unknown): boolean {
  return asNonEmptyString(asRecord(asRecord(tc)?.["function"])?.["name"]) !== undefined;
}

/** Adds an OpenRouter message's `reasoning_details` as the encrypted value of a thinking block. */
function addReasoningDetails(content: ContentBlock[], msg: Record<string, unknown>): void {
  const encrypted = encodeReasoningDetails(reasoningDetailItems(msg));
  if (encrypted === undefined) {
    return;
  }
  // As the stream aggregator does (spec §4.2): the value joins the thinking block it follows,
  // and a tool call ends that block even when it is dropped as truncated.
  const toolCalls = msg["tool_calls"];
  const called = Array.isArray(toolCalls) && toolCalls.some(isNamedCall);
  const last = content.at(-1);
  if (last?.kind === "thinking" && !called) {
    content[content.length - 1] = { ...last, encrypted, provider: "openrouter" };
  } else {
    content.push({ kind: "thinking", text: "", encrypted, provider: "openrouter" });
  }
}

/** Reads a `transcribe` answer of OpenAI's dialect (spec §7.3). */
export function parseOpenAiTranscript(
  raw: Uint8Array,
  model: string,
  isOpenRouter: boolean,
): TranscriptionResponse {
  const root = jsonAnswer(raw, "transcription");
  const error = asRecord(root["error"]);
  if (error !== undefined) {
    throw classifyChatErrorObject(error, model, isOpenRouter);
  }
  const route = isOpenRouter ? parseOpenRouterRoute(root) : undefined;
  return {
    ...readOpenAiTranscript(root),
    ...(route !== undefined ? { upstream_route: route } : {}),
  };
}

/** Reads a `generate_image` answer of OpenAI's dialect (spec §7.4). */
export function parseOpenAiImages(
  raw: Uint8Array,
  model: string,
  isOpenRouter: boolean,
): ImageResponse {
  const root = jsonAnswer(raw, "image");
  const error = asRecord(root["error"]);
  if (error !== undefined) {
    throw refusedPrompt(error) ?? classifyChatErrorObject(error, model, isOpenRouter);
  }
  const route = isOpenRouter ? parseOpenRouterRoute(root) : undefined;
  return {
    ...readOpenAiImages(root),
    ...(route !== undefined ? { upstream_route: route } : {}),
  };
}

/** Reads an `embed` answer of OpenAI's dialect (spec §7.2). */
export function parseOpenAiEmbeddings(
  raw: Uint8Array,
  request: EmbeddingRequest,
  isOpenRouter: boolean,
): EmbeddingResponse {
  const root = jsonAnswer(raw, "embeddings");
  const error = asRecord(root["error"]);
  if (error !== undefined) {
    throw classifyChatErrorObject(error, request.model, isOpenRouter);
  }
  const model = asNonEmptyString(root["model"]);
  const route = isOpenRouter ? parseOpenRouterRoute(root) : undefined;
  return {
    embeddings: vectorsInOrder(root["data"], "embedding", request),
    ...(model !== undefined ? { model } : {}),
    ...embeddingUsage(asRecord(root["usage"]), "prompt_tokens"),
    ...(route !== undefined ? { upstream_route: route } : {}),
  };
}

/**
 * Classifies a top-level `error` object sent in place of a completion: a mid-stream error chunk, or a unary `2xx`
 * body (OpenRouter sends one when the upstream provider fails after the headers went out). Both forms of one failure
 * get one kind (spec §7, Chat Completions).
 */
function classifyChatErrorObject(
  wireErr: Record<string, unknown>,
  model: string,
  isOpenRouter: boolean,
): LlmClientError {
  const stated: Record<string, unknown> = { ...wireErr, message: asString(wireErr["message"]) ?? NO_ERROR_MESSAGE };
  const errObj = isOpenRouter ? withProviderMessage(stated) : stated;
  // An empty code or type counts as absent (spec §7).
  const code = asNonEmptyString(errObj["code"]);
  const ty = asNonEmptyString(errObj["type"]);
  const msg = asString(errObj["message"]) ?? NO_ERROR_MESSAGE;
  // A numeric code that is an error status is the status; a `status` field is not read.
  const number = nonNegIntField(errObj, "code");
  const statusNum = number !== undefined && number >= 400 && number <= 599 ? number : undefined;
  if (isOpenRouter) {
    const orErr = classifyOpenRouterErrorObject(statusNum, errObj, msg, undefined, model);
    if (orErr !== undefined) {
      return orErr;
    }
  }
  if ((statusNum ?? 400) === 400 && isOpenAiContextOverflow(code, ty, msg)) {
    return LlmClientError.contextExceeded(model);
  }
  const quota = !isOpenRouter && isOpenAiQuotaCode(code);
  if (
    quota ||
    ty === "rate_limit_error" ||
    code === "rate_limit_exceeded" ||
    statusNum === 429
  ) {
    return LlmClientError.rateLimited(quota ? "quota" : "rate");
  }
  const failure = serverFailure(statusNum, code, ty, msg);
  if (failure !== undefined) {
    return failure;
  }
  const formatted = code !== undefined ? `${code}: ${msg}` : msg;
  return LlmClientError.status(statusNum ?? 400, formatted);
}

/** A failure on the provider's side, as a `5xx` code or the vendor's server error type, is transient. */
function serverFailure(
  statusNum: number | undefined,
  code: string | undefined,
  ty: string | undefined,
  msg: string,
): LlmClientError | undefined {
  // The detail names the vendor's code, or else its type, never the HTTP status (spec §2.6 and §7).
  const name = code ?? ty;
  const detail = name !== undefined ? `${name}: ${msg}` : msg;
  if (statusNum !== undefined && statusNum >= 500) {
    return LlmClientError.transient(statusNum, detail);
  }
  const status = openAiTransientStatus(code, ty);
  return status !== undefined ? LlmClientError.transient(status, detail) : undefined;
}

class ChatStreamTranslator {
  readonly #isOpenRouter: boolean;
  readonly #model: string;
  #openTool: { index: number; id: string; args: string } | undefined;
  /** The last id of each call that has no name yet, by index. */
  readonly #earlyIds = new Map<number, string>();
  #sawRefusal = false;
  #finishEmitted = false;
  readonly #reasoningDetails = new StreamedReasoningDetails();
  /** The refusal and the content of the message, a text block each. */
  readonly #blocks = new StreamBlocks();
  /** The counts of `usage` so far. */
  #usage: Record<string, unknown> = {};

  constructor(isOpenRouter: boolean, model: string) {
    this.#isOpenRouter = isOpenRouter;
    this.#model = model;
  }

  translate(ev: SseEvent): StreamingChunk[] {
    const data = ev.data.trim();
    if (data.length === 0) {
      return [];
    }
    if (data === "[DONE]") {
      return this.#done();
    }

    const root = eventObject(data, "Chat");

    const errObj = asRecord(root["error"]);
    if (errObj !== undefined) {
      throw classifyChatErrorObject(errObj, this.#model, this.#isOpenRouter);
    }

    const chunks: StreamingChunk[] = [];
    const m = asNonEmptyString(root["model"]);
    if (m !== undefined) {
      chunks.push({ kind: "model_id", model: m });
    }
    const route = this.#isOpenRouter ? parseOpenRouterRoute(root) : undefined;
    if (route !== undefined) {
      chunks.push({ kind: "upstream_route", route });
    }

    const choices = root["choices"];
    const choice = Array.isArray(choices) ? asRecord(choices[0]) : undefined;
    if (choice !== undefined) {
      this.#choice(choice, chunks);
    }

    const usage = asRecord(root["usage"]);
    if (usage !== undefined) {
      this.#usage = mergeCounts(this.#usage, usage);
      chunks.push({ kind: "message_delta", usage: parseChatUsage(this.#usage) });
    }

    return chunks;
  }

  /** The `[DONE]` sentinel: closes an open tool call, and ends the answer unless a finish reason did. */
  #done(): StreamingChunk[] {
    const chunks: StreamingChunk[] = [];
    if (this.#openTool !== undefined) {
      this.#openTool = undefined;
      chunks.push({ kind: "tool_use_stop" });
    }
    this.#pushReasoningDetails(chunks);
    if (!this.#finishEmitted) {
      this.#finishEmitted = true;
      chunks.push({
        kind: "message_delta",
        finish_reason: this.#sawRefusal
          ? { kind: "filtered", reason: { kind: "safety" } }
          : { kind: "end_turn" },
      });
    }
    return chunks;
  }

  /** A chunk's first choice: its delta, then its finish reason. */
  #choice(choice: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const delta = asRecord(choice["delta"]);
    if (delta !== undefined) {
      this.#delta(delta, chunks);
    }
    const frStr = asNonEmptyString(choice["finish_reason"]);
    if (frStr !== undefined) {
      this.#finish(frStr, chunks);
    }
  }

  /** A choice's delta: reasoning, refusal, text, citations and pieces of tool calls. */
  #delta(delta: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const reasoning = reasoningText(delta);
    if (reasoning !== undefined) {
      chunks.push({ kind: "thinking_delta", text: reasoning });
    }
    if (this.#isOpenRouter && !this.#finishEmitted) {
      this.#reasoningDetails.add(delta);
    }
    const refusal = asNonEmptyString(delta["refusal"]);
    if (refusal !== undefined) {
      this.#sawRefusal = true;
      this.#blocks.push(chunks, "refusal", refusal);
    }
    const text = asNonEmptyString(delta["content"]);
    if (text !== undefined) {
      this.#blocks.push(chunks, "content", text);
    }
    for (const found of annotationCitations(delta)) {
      chunks.push({ kind: "citation", citation: found });
    }
    const tcs = delta["tool_calls"];
    if (Array.isArray(tcs)) {
      for (const rawTc of tcs) {
        const tc = asRecord(rawTc);
        if (tc !== undefined) {
          this.#toolCallDelta(tc, chunks);
        }
      }
    }
    this.#blocks.after(chunks, 0);
  }

  /**
   * One piece of a streamed tool call: a name opens a call (and ends the open one) unless the
   * piece belongs to the open call, with the last id its index had; arguments extend the open call,
   * which must have the same index.
   */
  #toolCallDelta(tc: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(tc, "index") ?? 0;
    const rawId = asNonEmptyString(tc["id"]);
    const func = asRecord(tc["function"]);
    const name = asNonEmptyString(func?.["name"]);
    const isSameOpenTool =
      this.#openTool !== undefined &&
      this.#openTool.index === idx &&
      (rawId === undefined || rawId === this.#openTool.id);

    if (!isSameOpenTool && name !== undefined) {
      if (this.#openTool !== undefined) {
        chunks.push({ kind: "tool_use_stop" });
        this.#openTool = undefined;
      }
      const id = rawId ?? this.#earlyIds.get(idx) ?? mintedCallId();
      this.#earlyIds.delete(idx);
      this.#openTool = { index: idx, id, args: "" };
      chunks.push({ kind: "tool_use_start", id, name });
    } else if (rawId !== undefined && this.#openTool?.index !== idx) {
      this.#earlyIds.set(idx, rawId);
    }
    const args = toolArguments(func?.["arguments"]);
    if (args !== "") {
      if (this.#openTool?.index !== idx) {
        throw noOpenCall();
      }
      this.#openTool.args += args;
      chunks.push({ kind: "tool_use_delta", partial_args: args });
    }
  }

  /** A choice's finish reason: ends the open tool call unless it was cut off, then the answer. */
  #finish(frStr: string, chunks: StreamingChunk[]): void {
    if (this.#openTool !== undefined) {
      const cutOff = endsMidCall(frStr) && !isCompleteJsonObject(this.#openTool.args);
      this.#openTool = undefined;
      if (!cutOff) {
        chunks.push({ kind: "tool_use_stop" });
      }
    }
    this.#pushReasoningDetails(chunks);
    this.#finishEmitted = true;
    chunks.push({
      kind: "message_delta",
      finish_reason: this.#sawRefusal
        ? { kind: "filtered", reason: { kind: "safety" } }
        : mapChatFinishReason(frStr),
    });
  }

  /** The collected `reasoning_details`, once the answer's last block has ended. */
  #pushReasoningDetails(chunks: StreamingChunk[]): void {
    const encrypted = this.#reasoningDetails.take();
    if (encrypted !== undefined) {
      chunks.push({ kind: "thinking_encrypted", provider: "openrouter", encrypted });
    }
  }
}

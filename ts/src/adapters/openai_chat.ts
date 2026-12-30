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
  HttpEgress,
  type EgressOptions,
  type ErrorResponse,
  type Translator,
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
  defined,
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
  type MediaBlock,
} from "../types.js";
import {
  reportedUsage,
  asNonEmptyString,
  asRecord,
  asString,
  eventObject,
  encodePathSegment,
  encodeQueryValue,
  jsonBody,
  jsonInString,
  nonNegIntField,
  noAnswer,
  parseOpenAiModelsList,
  DEFAULT_DOCUMENT_NAME,
  mediaUrl,
  toolResultOutput,
  citationsIn,
  setOptions,
  urlCitation,
  wireLocation,
  jsonAnswer,
  jsonEntry,
  providerToolBlock,
  typedEntry,
  noOpenCall,
  toolArguments,
  StreamBlocks,
  readUsageObject,
  StreamUsage,
  type UsageForm,
  requireWellFormed,
  systemMessageText,
} from "./shared.js";
import { chatCapabilities, HttpChat } from "./chat.js";
import { openAiDialectError, openRouterErrorMessage, refuseUpstreamError } from "./errors.js";
import {
  decisionAnswerUsage,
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
  openAiEmbeddingError,
  openAiEmbeddingUsage,
  vectorsInOrder,
} from "./embeddings.js";
import {
  compatImageBody,
  HttpImageGenerator,
  openAiImageUsage,
  openRouterImageBody,
  readOpenAiImages,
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
  openAiTranscriptUsage,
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
  "multiple_opening_system_messages",
  "later_system_message",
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
      classifyError: openAiEmbeddingError,
      read: (raw, request) => parseOpenAiEmbeddings(profile.kind, raw, request),
      usage: openAiEmbeddingUsage,
    });
    this.transcriber = new HttpTranscriber({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: () => this.#endpointUrl("audio/transcriptions"),
      headers: () => this.#buildAuthAndVendorHeaders(),
      body: (request, audio) => this.#transcriptionBody(request, audio),
      classifyError: openAiDialectError,
      read: (raw, { model }) => parseOpenAiTranscript(profile.kind, raw, model),
      usage: openAiTranscriptUsage,
    });
    this.imageGenerator = new HttpImageGenerator({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: (request) => this.#imageUrl(request),
      headers: () => this.#buildAuthAndVendorHeaders(),
      body: (request) => this.#imageBody(request),
      classifyError: openAiDialectError,
      read: (raw, { model }) => parseOpenAiImages(profile.kind, raw, model),
      usage: openAiImageUsage,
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
      classifyError: openAiDialectError,
      read: (raw, contentType, request) => readAudio(raw, contentType, request, profile.kind),
      // The dialect's speech answers state no usage.
      usage: () => undefined,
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
      CallSpec.dispatch(request, readCounts),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl("chat/completions"),
        method: "POST",
        headers: this.#buildHeaders(false),
        body: jsonBody(body),
      }),
      (resp) => openAiDialectError(resp, request.model),
      (raw) => {
        const root = jsonAnswer(raw, "Chat Completions");
        const refuse = (error: unknown): void =>
          refuseUpstreamError(this.#profile.kind, error, (resp) => openAiDialectError(resp, request.model));
        refuse(root["error"]);
        const choices = root["choices"];
        // A provider that failed after part of the answer: OpenRouter puts the error on the choice.
        if (isOpenRouter && Array.isArray(choices)) {
          refuse(asRecord(choices[0])?.["error"]);
        }
        return parseChatBody(root, request.model, this.#profile.kind);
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
      (resp) => openAiDialectError(resp, request.model),
    );

    const initial: StreamingChunk[] = [{ kind: "model_id", model: request.model }];
    const translator = new ChatStreamTranslator(this.#profile.kind, request.model);
    return this.#egress.createSseStream(head, initial, signal, translator);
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
      CallSpec.decide(request.model, decisionAnswerUsage),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl("decisions"),
        method: "POST",
        headers: this.#buildHeaders(false),
        body: body(),
      }),
      (resp) => openRouterDecisionError(resp, request.model),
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
      (resp) => openAiDialectError(resp, ""),
      (raw) => parseOpenAiModelsList(this.#profile.kind, raw),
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
}

/** The error of OpenRouter's decision route: System One's phrases, then the mapping of its chat. */
function openRouterDecisionError(resp: ErrorResponse, model: string): LlmClientError {
  return (
    systemOneContextExceeded(resp.status, openRouterErrorMessage(resp.body), model) ??
    openAiDialectError(resp, model)
  );
}

/**
 * The answer to `request` in the body of a `2xx` answer from OpenRouter's decision route: System One's, with the
 * cost and the receipt in `upstream_route` as on its chat (`spec/v0.3.md` §7.6, OpenRouter).
 */
export function parseOpenRouterDecision(request: DecisionRequest, raw: Uint8Array): DecisionResponse {
  const body = readDecisionBody(raw);
  refuseUpstreamError("openrouter", body["error"], (resp) => openRouterDecisionError(resp, request.model));
  const upstreamRoute = parseOpenRouterRoute(body);
  const { vendor, ...read } = readDecision(request, body);
  return {
    ...read,
    ...(upstreamRoute !== undefined ? { upstream_route: upstreamRoute } : {}),
    ...(vendor !== undefined ? { vendor } : {}),
  };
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
      return [{ role: "system", content: systemMessageText(msg) }];
    case "user":
      return userMessages(msg.content, dialect);
    case "assistant":
      return [assistantMessage(msg.content, dialect, profile)];
    default:
      return assertNever(msg.role, "unhandled Role");
  }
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
          "a user message with a block of another role passed the pre-flight",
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

/** A `thinking` part of an assistant message's `content`. */
function thinkingPart(text: string, signature: string | undefined): Record<string, unknown> {
  return {
    type: "thinking",
    thinking: text === "" ? [] : [{ type: "text", text }],
    ...(signature !== undefined ? { signature } : {}),
  };
}

/** What a `thinking` block sends back: its part of the `content`, and the text a reasoning field holds in its place. */
interface ThinkingInput {
  readonly part: Record<string, unknown>;
  /** Whether the `content` must be a list of parts for it. */
  readonly needsParts: boolean;
  readonly reasoning: string;
}

/** A `thinking` block for the profile's provider; `undefined` for what another provider signed or encrypted. */
function thinkingInput(
  block: Extract<ContentBlock, { kind: "thinking" }>,
  profile: ProviderProfile,
): ThinkingInput | undefined {
  if (block.signature !== undefined && block.provider === profile.kind) {
    return { part: thinkingPart(block.text, block.signature), needsParts: true, reasoning: "" };
  }
  if (block.encrypted === undefined && block.signature === undefined && block.text !== "") {
    return {
      part: thinkingPart(block.text, undefined),
      needsParts: profile.reasoningField === "content",
      reasoning: block.text,
    };
  }
  return undefined;
}

/** The entries of `reasoning_details` that OpenRouter gave in a `thinking` block. */
function openRouterDetails(block: Extract<ContentBlock, { kind: "thinking" }>): readonly unknown[] {
  return block.encrypted !== undefined && block.provider === "openrouter"
    ? parseReasoningDetails(block.encrypted)
    : [];
}

/**
 * An assistant message: its text, its tool calls, and its reasoning where the dialect takes it back. The `content`
 * is a list of parts when a block of this provider kind goes back only as a part, or when the profile's
 * `reasoning_field` is `content` and the message has reasoning to send (spec §7).
 */
function assistantMessage(
  content: readonly ContentBlock[],
  dialect: ChatDialect,
  profile: ProviderProfile,
): Record<string, unknown> {
  let textParts = "";
  const parts: unknown[] = [];
  let needsParts = false;
  const toolCalls: unknown[] = [];
  let reasoning = "";
  const reasoningDetails: unknown[] = [];
  for (const block of content) {
    switch (block.kind) {
      case "text":
        textParts += block.text;
        if (block.text !== "") {
          parts.push({ type: "text", text: block.text });
        }
        break;
      case "tool_use":
        toolCalls.push({
          id: block.id,
          type: "function",
          function: { name: block.name, arguments: jsonInString(block.input) },
        });
        break;
      case "thinking": {
        const input = thinkingInput(block, profile);
        if (input !== undefined) {
          needsParts ||= input.needsParts;
          reasoning += input.reasoning;
          parts.push(input.part);
        }
        reasoningDetails.push(...openRouterDetails(block));
        break;
      }
      case "redacted_thinking":
        break;
      case "provider_tool":
        if (block.provider === profile.kind) {
          needsParts = true;
          parts.push(block.data);
        }
        break;
      case "image":
      case "document":
      case "tool_result":
        throw LlmClientError.internal(
          "an assistant message with a block of another role passed the pre-flight",
        );
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  const obj: Record<string, unknown> = { role: "assistant" };
  if (needsParts) {
    obj["content"] = parts;
    // The parts hold it.
    reasoning = "";
  } else if (textParts.length > 0 || toolCalls.length === 0) {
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

/** The counts of a unary answer. */
function readCounts(root: Record<string, unknown>): TokenUsage | undefined {
  return usageCounts(asRecord(root["usage"]));
}

const USAGE: UsageForm = {
  counts: usageCounts,
  named: new Map([
    ["prompt_tokens", []],
    ["completion_tokens", []],
    ["prompt_tokens_details", ["cached_tokens", "cache_write_tokens"]],
    ["server_tool_use_details", ["web_search_requests"]],
  ]),
};

function usageCounts(counts: Record<string, unknown> | undefined): TokenUsage | undefined {
  const details = asRecord(counts?.["prompt_tokens_details"]);
  return reportedUsage({
    input_tokens: nonNegIntField(counts, "prompt_tokens"),
    output_tokens: nonNegIntField(counts, "completion_tokens"),
    cached_tokens: nonNegIntField(details, "cached_tokens"),
    cache_write_tokens: nonNegIntField(details, "cache_write_tokens"),
    web_search_requests: nonNegIntField(asRecord(counts?.["server_tool_use_details"]), "web_search_requests"),
  });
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
  kind: ProviderKind,
): LlmResponse {
  const choices = root["choices"];
  if (!Array.isArray(choices) || choices.length === 0) {
    throw noAnswer("Chat Completions", "choices");
  }
  const choice = asRecord(choices[0]);
  const rawFinishReason = asNonEmptyString(choice?.["finish_reason"]);
  const msg = asRecord(choice?.["message"]);
  if (msg === undefined) {
    throw noAnswer("Chat Completions", "message");
  }
  const content = chatMessageContent(msg, rawFinishReason, kind);
  const sawRefusal = asNonEmptyString(msg["refusal"]) !== undefined;
  const sawToolCall = content.some((block) => block.kind === "tool_use");

  let finishReason: FinishReason = sawRefusal
    ? { kind: "filtered", reason: { kind: "safety" } }
    : mapChatFinishReason(rawFinishReason);
  // As the stream aggregator does (spec §4.2): only end_turn becomes tool_use.
  if (sawToolCall && finishReason.kind === "end_turn") {
    finishReason = { kind: "tool_use" };
  }

  const modelId = asNonEmptyString(root["model"]) ?? fallbackModel;
  const upstreamRoute = kind === "openrouter" ? parseOpenRouterRoute(root) : undefined;

  return {
    content,
    finish_reason: finishReason,
    ...defined("usage", readUsageObject(USAGE, root["usage"])),
    model_id: modelId,
    ...defined("service_tier", asNonEmptyString(root["service_tier"])),
    ...(upstreamRoute !== undefined ? { upstream_route: upstreamRoute } : {}),
  };
}

/** The content of an answer's message: its reasoning, then its refusal, or else its text and tool calls. */
function chatMessageContent(
  msg: Record<string, unknown>,
  rawFinishReason: string | undefined,
  kind: ProviderKind,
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
  pushContent(content, messageContent(msg), kind, annotationCitations(msg));
  content.push(...chatToolCalls(msg["tool_calls"], rawFinishReason));
  if (kind === "openrouter") {
    addReasoningDetails(content, msg);
  }
  return content;
}

/** The id of a call the server gave none (spec §7). */
function mintedCallId(): string {
  return `chat-call:${randomUUID()}`;
}

/** A piece of the `content` of a message or a delta; `other` is a part without a kind of its own. */
type ContentPiece =
  | { readonly kind: "text"; readonly text: string }
  | { readonly kind: "thinking"; readonly text: string; readonly signature: string | undefined }
  | { readonly kind: "other"; readonly data: Record<string, unknown> };

/**
 * The `content` of a message or a delta: a string, a list of typed parts, or `null` or absent when there is none
 * (spec §7).
 */
function messageContent(message: Record<string, unknown>): ContentPiece[] {
  const content = message["content"] ?? "";
  if (typeof content === "string") {
    return content === "" ? [] : [{ kind: "text", text: content }];
  }
  if (!Array.isArray(content)) {
    throw LlmClientError.parse("the content of a Chat Completions message is neither a string nor a list");
  }
  return content
    .map(contentPart)
    .filter(
      (piece) =>
        piece.kind === "other" ||
        piece.text !== "" ||
        (piece.kind === "thinking" && piece.signature !== undefined),
    );
}

/** One part of a `content` list. */
function contentPart(raw: unknown): ContentPiece {
  const [part, type] = typedEntry(raw, "a Chat Completions content part");
  if (type === "text") {
    const text = asString(part["text"]);
    if (text === undefined) {
      throw LlmClientError.parse("a Chat Completions text part has no string text");
    }
    return { kind: "text", text };
  }
  const text = type === "thinking" ? thinkingText(part["thinking"]) : undefined;
  return text === undefined
    ? { kind: "other", data: part }
    : { kind: "thinking", text, signature: asNonEmptyString(part["signature"]) };
}

/** The joined text of a `thinking` part, or `undefined` when it holds anything but text entries. */
function thinkingText(entries: unknown): string | undefined {
  if (!Array.isArray(entries)) {
    return undefined;
  }
  let joined = "";
  for (const raw of entries) {
    const entry = asRecord(raw);
    const text = asString(entry?.["text"]);
    if (entry?.["type"] !== "text" || text === undefined) {
      return undefined;
    }
    joined += text;
  }
  return joined;
}

/**
 * Adds the pieces of a message's `content` to its blocks as the aggregator does (spec §4.2), the `citations` to the
 * last text among them.
 */
function pushContent(
  content: ContentBlock[],
  pieces: readonly ContentPiece[],
  provider: ProviderKind,
  citations: readonly Citation[],
): void {
  // A refusal before the content is a text block of its own.
  const start = content.length;
  for (const piece of pieces) {
    pushPiece(content, piece, provider, start);
  }
  const at = content.findLastIndex((block) => block.kind === "text");
  const cited = content[at];
  if (at >= start && cited?.kind === "text") {
    content[at] = citedText(cited.text, citations);
  }
}

/**
 * Adds one piece to the blocks: a text goes on with the text before it, from `start` on, and a thought with the
 * thought before it, without a signature.
 */
function pushPiece(content: ContentBlock[], piece: ContentPiece, provider: ProviderKind, start: number): void {
  const last = content.at(-1);
  switch (piece.kind) {
    case "text":
      if (last?.kind === "text" && content.length > start) {
        content[content.length - 1] = { ...last, text: last.text + piece.text };
      } else {
        content.push({ kind: "text", text: piece.text });
      }
      break;
    case "thinking": {
      const signed = piece.signature !== undefined ? { signature: piece.signature, provider } : {};
      if (last?.kind === "thinking" && last.signature === undefined) {
        content[content.length - 1] = { ...last, text: last.text + piece.text, ...signed };
      } else {
        content.push({ kind: "thinking", text: piece.text, ...signed });
      }
      break;
    }
    case "other":
      content.push(providerToolBlock(provider, piece.data));
      break;
    default:
      assertNever(piece, "unhandled ContentPiece");
  }
}

/** The `function` of an entry of `tool_calls`, which must be a function call (spec §7). */
function calledFunction(call: Record<string, unknown>): Record<string, unknown> | undefined {
  const type = asNonEmptyString(call["type"]) ?? "function";
  if (type !== "function") {
    throw LlmClientError.parse(
      `a Chat Completions tool call has the type ${type}, which the client does not know`,
    );
  }
  const called = call["function"] ?? undefined;
  const func = asRecord(called);
  if (called !== undefined && func === undefined) {
    throw LlmClientError.parse("the function of a Chat Completions tool call is not a JSON object");
  }
  return func;
}

/** The tool calls of an answer's message, without a last call that was cut off (spec §7). */
function chatToolCalls(tcs: unknown, rawFinishReason: string | undefined): ContentBlock[] {
  if (!Array.isArray(tcs)) {
    return [];
  }
  const calls: ContentBlock[] = [];
  for (const [i, rawTc] of tcs.entries()) {
    const tc = jsonEntry(rawTc, "a Chat Completions tool call");
    // Only the last call can be cut off (spec §7).
    const cutOff = endsMidCall(rawFinishReason) && i === tcs.length - 1;
    const func = calledFunction(tc);
    if (func === undefined) {
      throw LlmClientError.parse("a Chat Completions tool call has no function");
    }
    const name = asString(func["name"]) ?? "";
    const args = toolArguments(func["arguments"]);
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
  kind: ProviderKind,
  raw: Uint8Array,
  model: string,
): TranscriptionResponse {
  const root = jsonAnswer(raw, "transcription");
  refuseUpstreamError(kind, root["error"], (resp) => openAiDialectError(resp, model));
  const route = kind === "openrouter" ? parseOpenRouterRoute(root) : undefined;
  return {
    ...readOpenAiTranscript(root),
    ...(route !== undefined ? { upstream_route: route } : {}),
  };
}

/** Reads a `generate_image` answer of OpenAI's dialect (spec §7.4). */
export function parseOpenAiImages(
  kind: ProviderKind,
  raw: Uint8Array,
  model: string,
): ImageResponse {
  const root = jsonAnswer(raw, "image");
  refuseUpstreamError(kind, root["error"], (resp) => openAiDialectError(resp, model));
  const route = kind === "openrouter" ? parseOpenRouterRoute(root) : undefined;
  return {
    ...readOpenAiImages(root),
    ...(route !== undefined ? { upstream_route: route } : {}),
  };
}

/** Reads an `embed` answer of OpenAI's dialect (spec §7.2). */
export function parseOpenAiEmbeddings(
  kind: ProviderKind,
  raw: Uint8Array,
  request: EmbeddingRequest,
): EmbeddingResponse {
  const root = jsonAnswer(raw, "embeddings");
  refuseUpstreamError(kind, root["error"], (resp) => openAiEmbeddingError(resp, request.model));
  const model = asNonEmptyString(root["model"]);
  const route = kind === "openrouter" ? parseOpenRouterRoute(root) : undefined;
  return {
    embeddings: vectorsInOrder(root["data"], "embedding", request),
    ...(model !== undefined ? { model } : {}),
    ...embeddingUsage(asRecord(root["usage"]), "prompt_tokens"),
    ...(route !== undefined ? { upstream_route: route } : {}),
  };
}

class ChatStreamTranslator implements Translator<StreamingChunk> {
  readonly #kind: ProviderKind;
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
  /** What the events have said of the usage and the tier so far. */
  readonly #usage = new StreamUsage(USAGE);

  constructor(kind: ProviderKind, model: string) {
    this.#kind = kind;
    this.#isOpenRouter = kind === "openrouter";
    this.#model = model;
  }

  usage(): TokenUsage | undefined {
    return this.#usage.counts();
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
    // Before anything that can fail: an event that fails states its usage too (spec §6.5).
    const stated = asRecord(root["usage"]);
    if (stated !== undefined) {
      this.#usage.add(stated);
    }
    this.#usage.nameTier(root["service_tier"]);

    refuseUpstreamError(this.#kind, root["error"], (resp) => openAiDialectError(resp, this.#model));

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

    const usage = stated !== undefined ? this.#usage.read() : undefined;
    if (usage !== undefined) {
      chunks.push({ kind: "message_delta", usage, ...defined("service_tier", this.#usage.serviceTier) });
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
        ...defined("service_tier", this.#usage.serviceTier),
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
    for (const piece of messageContent(delta)) {
      this.#contentPiece(piece, chunks);
    }
    for (const found of annotationCitations(delta)) {
      chunks.push({ kind: "citation", citation: found });
    }
    const tcs = delta["tool_calls"];
    if (Array.isArray(tcs)) {
      for (const rawTc of tcs) {
        this.#toolCallDelta(jsonEntry(rawTc, "a Chat Completions tool call"), chunks);
      }
    }
    this.#blocks.after(chunks, 0);
  }

  #contentPiece(piece: ContentPiece, chunks: StreamingChunk[]): void {
    switch (piece.kind) {
      case "text":
        this.#blocks.push(chunks, "content", piece.text);
        break;
      case "thinking":
        chunks.push({ kind: "thinking_delta", text: piece.text });
        if (piece.signature !== undefined) {
          chunks.push({ kind: "thinking_signature", provider: this.#kind, signature: piece.signature });
        }
        break;
      case "other":
        chunks.push(providerToolBlock(this.#kind, piece.data));
        break;
      default:
        assertNever(piece, "unhandled ContentPiece");
    }
  }

  /**
   * One piece of a streamed tool call: a name opens a call (and ends the open one) unless the
   * piece belongs to the open call, with the last id its index had; arguments extend the open call,
   * which must have the same index.
   */
  #toolCallDelta(tc: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(tc, "index") ?? 0;
    const rawId = asNonEmptyString(tc["id"]);
    const func = calledFunction(tc);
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
      ...defined("service_tier", this.#usage.serviceTier),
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

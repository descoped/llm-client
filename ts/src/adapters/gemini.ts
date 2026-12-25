import { citeLastText } from "../aggregator.js";
import { randomUUID } from "node:crypto";
import {
  cloneCredential,
  exposeCredential,
  hasGcpAccessToken,
  type ProviderAuthMode,
  type ProviderCredential,
} from "../credential.js";
import { CallSpec, classifyGenericStatus, HttpEgress, type ErrorResponse, type Translator } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  MAX_MODEL_LIST_PAGES,
  refuseCancelledOrClosed,
  resolveClientOptions,
  type ChunkStream,
  type ClientOptions,
  type Embedder,
  type ImageGenerator,
  type SpeechGenerator,
  type Transcriber,
  type Chat,
  type Provider,
} from "../provider.js";
import type { SseEvent } from "../sse.js";
import {
  defined,
  isPlainObject,
  type Citation,
  type ComputerEnvironment,
  type ComputerUse,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type McpServer,
  type Message,
  type ModelInfo,
  type ChatCapability,
  type ProviderTool,
  type ReasoningEffort,
  type ResponseFormat,
  type Role,
  type StreamingChunk,
  type TokenUsage,
  type ToolChoice,
  parseWireJson,
  type MediaBlock,
  type MediaSource,
  citedText,
} from "../types.js";
import {
  geminiTokenCounts,
  reportedUsage,
  asNonEmptyString,
  asRecord,
  asString,
  decodeUtf8Lossy,
  encodePathSegment,
  encodeQueryValue,
  splitOpeningSystem,
  jsonBody,
  answerInString,
  nonNegIntField,
  parseVendorBody,
  eventObject,
  noAnswer,
  publishedFacts,
  StreamBlocks,
  citation,
  citationsIn,
  mcpToken,
  setOptions,
  providerToolBlock,
  jsonAnswer,
  geminiMetadataCounts,
  readUsageObject,
  StreamUsage,
  type UsageForm,
  jsonEntry,
} from "./shared.js";
import { chatCapabilities, HttpChat } from "./chat.js";
import { refuseUpstreamError } from "./errors.js";
import { withOptions } from "./provider_options.js";
import {
  geminiEmbeddingBody,
  geminiEmbeddingUsage,
  geminiTextTooLong,
  HttpEmbedder,
  parseGeminiEmbeddings,
} from "./embeddings.js";
import { geminiImageBody, HttpImageGenerator, readGeminiImages } from "./images.js";
import {
  GeminiSpeechDecoder,
  geminiSpeechBody,
  HttpSpeechGenerator,
  readGeminiSpeech,
} from "./speech.js";
import { geminiTranscriptionBody, HttpTranscriber, parseGeminiTranscript } from "./transcription.js";

const utf8Encoder = new TextEncoder();

export const GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com";

/** Vertex AI (`gcp_adc`) has no MCP servers in `generateContent` (spec §2.5). */
const DEFAULT_VERTEX_CAPABILITIES: readonly ChatCapability[] = [
  "streaming",
  "tool_use",
  "structured_outputs",
  "prompt_caching",
  "web_search",
  "web_fetch",
  "code_execution",
  "computer_use",
  "file_search",
  "multiple_opening_system_messages",
];

const DEFAULT_GEMINI_CAPABILITIES: readonly ChatCapability[] = [...DEFAULT_VERTEX_CAPABILITIES, "mcp"];

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export class GeminiProvider implements Provider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential;
  readonly #egress: HttpEgress;
  readonly chat: Chat;
  /** Absent when the credential is `gcp_adc` (spec §7.2). */
  readonly embedder?: Embedder;
  /** Absent when the credential is `gcp_adc` (spec §7.3). */
  readonly transcriber?: Transcriber;
  /** Absent when the credential is `gcp_adc` (spec §7.4). */
  readonly imageGenerator?: ImageGenerator;
  /** Absent when the credential is `gcp_adc` (spec §7.5). */
  readonly speechGenerator?: SpeechGenerator;
  #closed = false;

  constructor(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ) {
    if (profile.kind !== "gemini") {
      throw LlmClientError.configuration("GeminiProvider requires ProviderKind 'gemini'");
    }
    if (credential === null || credential === undefined) {
      throw LlmClientError.configuration("gemini provider requires a credential");
    }
    if (credential.isClosed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    const credKind = credential.kind;
    switch (credKind) {
      case "api_key":
      case "oauth_bearer":
        break;
      case "gcp_adc":
        if (!hasGcpAccessToken(credential)) {
          throw LlmClientError.configuration("gcp_adc credential requires an access_token");
        }
        break;
      default:
        assertNever(credKind, "unhandled ProviderCredentialKind");
    }

    const resolved = resolveClientOptions(options);
    // The egress refuses an observer; build it before the secret is copied, so a refusal leaves no copy.
    this.#egress = new HttpEgress(resolved, profile, () => this.#credential);
    this.#profile = profile;
    this.#credential = cloneCredential(credential);
    this.chat = new HttpChat({
      kind: "gemini",
      authMode: credential.authMode(),
      capabilities: chatCapabilities(
        resolved,
        credKind === "gcp_adc" ? DEFAULT_VERTEX_CAPABILITIES : DEFAULT_GEMINI_CAPABILITIES,
      ),
      minOutputTokens: 1,
      isClosed: () => this.#closed,
      send: (request, signal) => this.#send(request, signal),
      sendStream: (request, signal) => this.#sendStream(request, signal),
    });
    if (credKind !== "gcp_adc") {
      this.embedder = new HttpEmbedder({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: (model) => this.#embeddingsUrl(model),
        headers: () => this.#buildHeaders(false),
        body: geminiEmbeddingBody,
        classifyError: classifyEmbeddingError,
        read: (raw, request) =>
          parseGeminiEmbeddings(
            geminiAnswer(raw, "embeddings", request.model, classifyEmbeddingError),
            request,
          ),
        usage: geminiEmbeddingUsage,
      });
      this.transcriber = new HttpTranscriber({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: (model) => this.#endpointUrl(model, false),
        headers: () => this.#buildAuthHeaders(),
        body: geminiTranscriptionBody,
        classifyError: classifyGeminiError,
        read: (raw, { model }) =>
          parseGeminiTranscript(geminiAnswer(raw, "transcription", model), mapGeminiFinishReason),
        usage: geminiTokens,
      });
      this.imageGenerator = new HttpImageGenerator({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: ({ model }) => this.#endpointUrl(model, false),
        headers: () => this.#buildAuthHeaders(),
        body: geminiImageBody,
        classifyError: classifyGeminiError,
        read: (raw, { model }) =>
          readGeminiImages(geminiAnswer(raw, "image", model), mapGeminiFinishReason),
        usage: geminiTokens,
      });
      this.speechGenerator = new HttpSpeechGenerator({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: ({ model }, stream) => this.#endpointUrl(model, stream),
        headers: (stream) => this.#buildSpeechHeaders(stream),
        body: geminiSpeechBody,
        classifyError: classifyGeminiError,
        read: (raw, _contentType, { model }) =>
          readGeminiSpeech(geminiAnswer(raw, "speech", model), mapGeminiFinishReason),
        usage: geminiTokens,
        decoder: (_contentType, { model }) =>
          new GeminiSpeechDecoder(mapGeminiFinishReason, (error) =>
            refuseUpstreamError("gemini", error, (resp) => classifyGeminiError(resp, model)),
          ),
      });
    }
  }

  name(): string {
    return this.#profile.id;
  }

  kind(): ProviderKind {
    return "gemini";
  }

  authMode(): ProviderAuthMode {
    return this.#credential.authMode();
  }

  /** One unary chat request, after the chat's pre-flight. */
  async #send(request: LlmRequest, signal: AbortSignal | undefined): Promise<LlmResponse> {
    const body = buildGeminiBody(request);

    return this.#egress.unary(
      signal,
      CallSpec.dispatch(request, readCounts),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(request.model, false),
        method: "POST",
        headers: this.#buildHeaders(false),
        body: jsonBody(body),
      }),
      (resp) => classifyGeminiError(resp, request.model),
      (raw) => parseGeminiBody(geminiAnswer(raw, "Gemini", request.model), request.model),
      (response) => response.usage,
    );
  }

  /** One streaming chat request, after the chat's pre-flight. */
  async #sendStream(request: LlmRequest, signal: AbortSignal | undefined): Promise<ChunkStream> {
    const body = buildGeminiBody(request);

    const head = await this.#egress.stream(
      signal,
      CallSpec.dispatchStream(request),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(request.model, true),
        method: "POST",
        headers: this.#buildHeaders(true),
        body: jsonBody(body),
      }),
      (resp) => classifyGeminiError(resp, request.model),
    );

    const initial: StreamingChunk[] = [{ kind: "model_id", model: request.model }];
    const translator = new GeminiStreamTranslator(request.model);
    return this.#egress.createSseStream(head, initial, signal, translator);
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    refuseCancelledOrClosed(signal, this.#closed);
    if (this.#credential.kind === "gcp_adc") {
      throw LlmClientError.configuration(
        "listModels is not supported for Gemini Vertex (gcp_adc)",
      );
    }

    const models: ModelInfo[] = [];
    const seenTokens = new Set<string>();
    let pageToken: string | undefined;
    const call = CallSpec.listModels();

    for (let page = 1; page <= MAX_MODEL_LIST_PAGES; page++) {
      const root = await this.#fetchModelsPage(signal, call, pageToken);
      const items = root?.["models"];
      if (!Array.isArray(items)) {
        throw LlmClientError.parse("Gemini models response missing 'models' array");
      }
      for (const item of items) {
        models.push(parseModelEntry(item));
      }

      const nextToken = asNonEmptyString(root?.["nextPageToken"]);
      if (nextToken === undefined) {
        return models;
      }
      checkPageToken(nextToken, seenTokens);
      if (page >= MAX_MODEL_LIST_PAGES) {
        throw LlmClientError.parse(
          `Gemini models list exceeded maximum of ${MAX_MODEL_LIST_PAGES} pages`,
        );
      }
      pageToken = nextToken;
    }

    throw LlmClientError.parse(
      `Gemini models list exceeded maximum of ${MAX_MODEL_LIST_PAGES} pages`,
    );
  }

  /** One page of `GET /v1beta/models`, at `pageToken`: the JSON root, `undefined` when it is not an object. */
  async #fetchModelsPage(
    signal: AbortSignal | undefined,
    call: CallSpec,
    pageToken: string | undefined,
  ): Promise<Record<string, unknown> | undefined> {
    return this.#egress.unary(
      signal,
      call,
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#modelsUrl(pageToken),
        method: "GET",
        headers: this.#buildAuthHeaders(),
      }),
      (resp) => classifyGeminiError(resp, ""),
      (raw) => {
        const page = asRecord(parseVendorBody(raw, "Gemini models"));
        refuseUpstreamError("gemini", page?.["error"], (resp) => classifyGeminiError(resp, ""));
        return page;
      },
      () => undefined,
    );
  }

  close(): void {
    this.#closed = true;
    this.#egress.close();
    this.#credential.close();
  }

  [Symbol.dispose](): void {
    this.close();
  }

  #endpointUrl(model: string, stream: boolean): string {
    const action = stream ? "streamGenerateContent?alt=sse" : "generateContent";
    const encodedModel = encodePathSegment(model);
    if (this.#credential.kind === "gcp_adc") {
      const project = this.#credential.gcpProject ?? "";
      const location = this.#credential.gcpLocation ?? "";
      const defaultVertex =
        location === "global"
          ? "https://aiplatform.googleapis.com"
          : `https://${location}-aiplatform.googleapis.com`;
      const base = this.#profile.baseUrl ?? defaultVertex;
      return `${base}/v1/projects/${project}/locations/${location}/publishers/google/models/${encodedModel}:${action}`;
    }
    const base = this.#profile.baseUrl ?? GEMINI_DEFAULT_BASE_URL;
    return `${base}/v1beta/models/${encodedModel}:${action}`;
  }

  #embeddingsUrl(model: string): string {
    const base = this.#profile.baseUrl ?? GEMINI_DEFAULT_BASE_URL;
    return `${base}/v1beta/models/${encodePathSegment(model)}:batchEmbedContents`;
  }

  #modelsUrl(pageToken?: string): string {
    const base = this.#profile.baseUrl ?? GEMINI_DEFAULT_BASE_URL;
    if (pageToken !== undefined) {
      return `${base}/v1beta/models?pageSize=1000&pageToken=${encodeQueryValue(pageToken)}`;
    }
    return `${base}/v1beta/models?pageSize=1000`;
  }

  #buildAuthHeaders(): Record<string, string> {
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    const headers: Record<string, string> = {};
    const exposed = exposeCredential(this.#credential);
    switch (exposed.kind) {
      case "api_key":
        headers["x-goog-api-key"] = exposed.key;
        break;
      case "oauth_bearer":
        headers["authorization"] = `Bearer ${exposed.token}`;
        break;
      case "gcp_adc":
        if (exposed.accessToken === undefined) {
          throw LlmClientError.configuration("gcp_adc credential requires an access_token");
        }
        headers["authorization"] = `Bearer ${exposed.accessToken}`;
        break;
      default:
        assertNever(exposed, "unhandled ExposedCredential");
    }
    return headers;
  }

  /** The headers of a speech call, without `content-type`, which its body decides. */
  #buildSpeechHeaders(stream: boolean): Record<string, string> {
    const headers = this.#buildAuthHeaders();
    if (stream) {
      headers["accept"] = "text/event-stream";
    }
    return headers;
  }

  #buildHeaders(stream: boolean): Record<string, string> {
    const headers = this.#buildAuthHeaders();
    headers["content-type"] = "application/json";
    if (stream) {
      headers["accept"] = "text/event-stream";
    }
    return headers;
  }
}

/** One entry of the models list, its id without the `models/` prefix (spec §7.1). */
function parseModelEntry(item: unknown): ModelInfo {
  const obj = asRecord(item);
  if (obj === undefined) {
    throw LlmClientError.parse("Gemini models entry must be an object");
  }
  const rawName = asNonEmptyString(obj["name"]);
  if (rawName === undefined) {
    throw LlmClientError.parse("Gemini models entry missing non-empty 'name'");
  }
  const id = rawName.startsWith("models/") ? rawName.slice("models/".length) : rawName;
  if (id.length === 0) {
    throw LlmClientError.parse("Gemini models entry 'name' resolves to empty id");
  }
  const displayName = asNonEmptyString(obj["displayName"]);
  return {
    id,
    ...publishedFacts({
      display_name: displayName,
      context_window: nonNegIntField(obj, "inputTokenLimit"),
      max_output: nonNegIntField(obj, "outputTokenLimit"),
    }),
  };
}

/** Refuses a `nextPageToken` that was seen before, then holds it as seen. */
function checkPageToken(nextToken: string, seenTokens: Set<string>): void {
  if (seenTokens.has(nextToken)) {
    throw LlmClientError.parse("Gemini models list repeated nextPageToken");
  }
  seenTokens.add(nextToken);
}

/**
 * A minted id is `gemini:<name>:<uuid>`. The name may itself contain colons and a UUID never does, so the UUID is
 * the text after the last colon.
 */
function isMintedGeminiId(id: string): boolean {
  const prefix = "gemini:";
  if (!id.startsWith(prefix)) {
    return false;
  }
  const lastColon = id.lastIndexOf(":");
  return lastColon > prefix.length && UUID_RE.test(id.slice(lastColon + 1));
}

function outboundCallId(id: string): string | undefined {
  if (id.length === 0 || isMintedGeminiId(id)) {
    return undefined;
  }
  return id;
}

/** A source as one part. `urlType` is the media type sent with a URL, when the block tells it. */
function mediaPart(source: MediaSource, urlType?: string): Record<string, unknown> {
  switch (source.kind) {
    case "base64":
      return { inlineData: { mimeType: source.media_type, data: source.data } };
    case "url":
      return {
        fileData: {
          ...(urlType !== undefined ? { mimeType: urlType } : {}),
          fileUri: source.url,
        },
      };
    default:
      return assertNever(source, "unhandled MediaSource");
  }
}

/** An image or a document as one part. */
function blockMedia(block: MediaBlock): Record<string, unknown> {
  return mediaPart(block.source, block.kind === "document" ? "application/pdf" : undefined);
}

function buildGeminiBody(request: LlmRequest): Record<string, unknown> {
  const { opening, conversation } = splitOpeningSystem(request.messages);
  const idToName = toolNamesById(request.messages);

  const contents: unknown[] = [];
  for (const msg of conversation) {
    contents.push({ role: wireRole(msg.role), parts: wireParts(msg.content, idToName) });
  }

  const body: Record<string, unknown> = {
    contents,
    generationConfig: generationConfig(request),
  };
  if (opening.length > 0) {
    body["systemInstruction"] = { parts: opening.map((text) => ({ text })) };
  }
  const tools = wireTools(request);
  const toolConfig = wireToolConfig(request, tools);
  if (tools.length > 0) {
    body["tools"] = tools;
  }
  if (Object.keys(toolConfig).length > 0) {
    body["toolConfig"] = toolConfig;
  }

  return withOptions(body, request);
}

/** The name of each tool call by its id, which a `functionResponse` names again. */
function toolNamesById(messages: readonly Message[]): ReadonlyMap<string, string> {
  const idToName = new Map<string, string>();
  for (const msg of messages) {
    for (const block of msg.content) {
      if (block.kind === "tool_use") {
        idToName.set(block.id, block.name);
      }
    }
  }
  return idToName;
}

function wireRole(role: Role): "user" | "model" {
  switch (role) {
    case "user":
      return "user";
    case "assistant":
      return "model";
    case "system":
      // Refused pre-flight (spec §2.5 step 5): `contents` has no role for a later one.
      throw LlmClientError.capabilityUnsupported("later_system_message");
    default:
      return assertNever(role, "unhandled Role");
  }
}

/**
 * The `thoughtSignature` that Google documents for a call Gemini did not make (spec §7). Gemini refuses a
 * conversation whose first call of an answer has none.
 */
const FOREIGN_CALL_SIGNATURE = "skip_thought_signature_validator";

/** The parts of one message, in order; a block Gemini does not take back is left out. */
function wireParts(
  content: readonly ContentBlock[],
  idToName: ReadonlyMap<string, string>,
): unknown[] {
  const parts: unknown[] = [];
  let called = false;
  for (const block of content) {
    const part = wirePart(block, idToName);
    if (part === undefined) {
      continue;
    }
    if (block.kind === "tool_use" && !called) {
      called = true;
      part["thoughtSignature"] ??= FOREIGN_CALL_SIGNATURE;
    }
    parts.push(part);
  }
  return parts;
}

function wirePart(
  block: ContentBlock,
  idToName: ReadonlyMap<string, string>,
): Record<string, unknown> | undefined {
  switch (block.kind) {
    case "text":
      return { text: block.text, ...thoughtSignature(block.signature) };
    case "image":
    case "document":
      return blockMedia(block);
    case "thinking":
      return block.provider === undefined || block.provider === "gemini"
        ? { thought: true, text: block.text, ...thoughtSignature(block.signature) }
        : undefined;
    case "tool_use":
      return { functionCall: wireFunctionCall(block), ...thoughtSignature(block.signature) };
    case "tool_result":
      return { functionResponse: wireFunctionResponse(block, idToName) };
    case "redacted_thinking":
      return undefined;
    case "provider_tool":
      // The metadata of an answer is not a part, and Gemini refuses an MCP call back
      // (spec §7), so neither is sent.
      return block.provider === "gemini" &&
        !isMetadata(block.data) &&
        !isUntypedToolPart(block.data)
        ? block.data
        : undefined;
    default:
      return assertNever(block, "unhandled ContentBlock");
  }
}

/** The `thoughtSignature` of a part, when the block has a non-empty one. */
function thoughtSignature(signature: string | undefined): { thoughtSignature?: string } {
  return signature !== undefined && signature.length > 0 ? { thoughtSignature: signature } : {};
}

/** A call as `functionCall`, with its id unless llm-client minted it. */
function wireFunctionCall(block: Extract<ContentBlock, { kind: "tool_use" }>): Record<string, unknown> {
  const realId = outboundCallId(block.id);
  return {
    ...(realId !== undefined ? { id: realId } : {}),
    name: block.name,
    args: block.input,
  };
}

/** A result as `functionResponse`, named after its call, with its media as parts. */
function wireFunctionResponse(
  block: Extract<ContentBlock, { kind: "tool_result" }>,
  idToName: ReadonlyMap<string, string>,
): Record<string, unknown> {
  const name = idToName.get(block.tool_use_id);
  if (name === undefined) {
    throw LlmClientError.configuration(`unknown tool_use_id '${block.tool_use_id}' in tool_result`);
  }
  const fr: Record<string, unknown> = {};
  const realId = outboundCallId(block.tool_use_id);
  if (realId !== undefined) {
    fr["id"] = realId;
  }
  fr["name"] = name;
  fr["response"] = {
    ...block.data,
    name,
    [block.is_error ? "error" : "content"]: block.output,
  };
  if (block.media !== undefined && block.media.length > 0) {
    fr["parts"] = block.media.map(blockMedia);
  }
  return fr;
}

/** The `generationConfig`: the token limit, sampling, the thinking level and the response format. */
function generationConfig(request: LlmRequest): Record<string, unknown> {
  return {
    maxOutputTokens: request.max_tokens,
    ...setOptions({
      temperature: request.sampling.temperature,
      topP: request.sampling.top_p,
      topK: request.sampling.top_k,
      thinkingConfig: request.reasoning === undefined ? undefined : thinkingConfig(request.reasoning),
    }),
    ...responseFormatConfig(request.response_format),
  };
}

const THINKING_LEVELS: Readonly<Record<Exclude<ReasoningEffort, "none">, string>> = {
  minimal: "MINIMAL",
  low: "LOW",
  medium: "MEDIUM",
  high: "HIGH",
  xhigh: "XHIGH",
  max: "MAX",
};

function thinkingConfig(reasoning: ReasoningEffort): Record<string, unknown> {
  if (reasoning === "none") {
    // Refused pre-flight (spec §2.5 step 7): Gemini has no level that turns thinking off.
    throw LlmClientError.configuration(
      "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off",
    );
  }
  return { includeThoughts: true, thinkingLevel: THINKING_LEVELS[reasoning] };
}

function responseFormatConfig(format: ResponseFormat): Record<string, unknown> {
  switch (format.kind) {
    case "auto":
      return {};
    case "json_schema":
      return { responseMimeType: "application/json", responseJsonSchema: format.schema };
    default:
      return assertNever(format, "unhandled ResponseFormat");
  }
}

/** The entries of `tools`: the caller's functions, then the provider tools, then computer use. */
function wireTools(request: LlmRequest): unknown[] {
  const providerTools = (request.provider_tools ?? []).map(wireProviderTool);
  return [
    ...(request.tools.length > 0
      ? [
          {
            functionDeclarations: request.tools.map((t) => ({
              name: t.name,
              description: t.description,
              parametersJsonSchema: t.input_schema,
            })),
          },
        ]
      : []),
    ...providerTools,
    ...(request.computer_use !== undefined
      ? [{ computerUse: wireComputerUse(request.computer_use) }]
      : []),
  ];
}

/** The `toolConfig`: whether Gemini reports its own tools' calls, and the tool choice. */
function wireToolConfig(request: LlmRequest, tools: readonly unknown[]): Record<string, unknown> {
  const providerTools = request.provider_tools ?? [];
  const toolConfig: Record<string, unknown> = {};
  if (
    (tools.length > providerTools.length && providerTools.length > 0) ||
    providerTools.some((tool) => tool.kind === "mcp")
  ) {
    // Without it Gemini answers 400 to its own tools beside those the caller runs, and answers
    // an MCP server's calls with text alone, without a record of them.
    toolConfig["includeServerSideToolInvocations"] = true;
  }
  if (request.tool_choice !== undefined) {
    toolConfig["functionCallingConfig"] = functionCallingConfig(request.tool_choice);
  }
  return toolConfig;
}

function functionCallingConfig(tc: ToolChoice): Record<string, unknown> {
  switch (tc.kind) {
    case "auto":
      return { mode: "AUTO" };
    case "none":
      return { mode: "NONE" };
    case "required":
      return { mode: "ANY" };
    case "tool":
      return { mode: "ANY", allowedFunctionNames: [tc.name] };
    default:
      return assertNever(tc, "unhandled ToolChoice");
  }
}

const ENVIRONMENTS: Readonly<Record<ComputerEnvironment, string>> = {
  browser: "ENVIRONMENT_BROWSER",
  mobile: "ENVIRONMENT_MOBILE",
  desktop: "ENVIRONMENT_DESKTOP",
};

function wireComputerUse(computerUse: ComputerUse): Record<string, unknown> {
  const excluded = computerUse.excluded_actions ?? [];
  return {
    environment: ENVIRONMENTS[computerUse.environment],
    ...(excluded.length > 0 ? { excludedPredefinedFunctions: excluded } : {}),
  };
}

function wireProviderTool(tool: ProviderTool): Record<string, unknown> {
  switch (tool.kind) {
    case "web_search":
      return {
        googleSearch:
          tool.time_range === undefined
            ? {}
            : {
                timeRangeFilter: { startTime: tool.time_range.start, endTime: tool.time_range.end },
              },
      };
    case "web_fetch":
      return { urlContext: {} };
    case "code_execution":
      return { codeExecution: {} };
    case "file_search":
      return {
        fileSearch: setOptions({
          fileSearchStoreNames: tool.stores,
          topK: tool.max_results,
          metadataFilter: tool.filter,
        }),
      };
    case "mcp":
      return { mcpServers: tool.servers.map(wireMcpServer) };
    case "tool_search":
      // Refused pre-flight (spec §2.5 step 5): generateContent has no tool search.
      throw LlmClientError.capabilityUnsupported(tool.kind);
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

/** One MCP server, its token as a bearer header (spec §7). */
function wireMcpServer(server: McpServer): Record<string, unknown> {
  const authorization = server.authorization;
  return {
    name: server.name,
    streamableHttpTransport: {
      url: server.url,
      ...(authorization !== undefined
        ? { headers: { Authorization: mcpToken(authorization, "Bearer ") } }
        : {}),
    },
  };
}

/** A `toolCall` or `toolResponse` part without a `toolType`: a call of an MCP server's tool. */
function isUntypedToolPart(part: Record<string, unknown>): boolean {
  return ["toolCall", "toolResponse"].some((name) => {
    if (!(name in part)) {
      return false;
    }
    const call = asRecord(part[name]);
    return call === undefined || !("toolType" in call);
  });
}

/** Whether the data of a `provider_tool` block is the metadata of an answer, which is no part of it (spec §7). */
function isMetadata(data: object): boolean {
  return Object.keys(data).every(
    (name) => name === "groundingMetadata" || name === "urlContextMetadata",
  );
}

/** The source a grounding chunk names, a web page or text of a stored file, at `span`. */
function chunkSource(
  chunk: Record<string, unknown>,
  span: { start: number; end: number } | undefined,
): Citation | undefined {
  const web = asRecord(chunk["web"]);
  if (web !== undefined) {
    const url = asNonEmptyString(web["uri"]);
    return url === undefined
      ? undefined
      : citation({ url, title: asNonEmptyString(web["title"]), ...span });
  }
  const retrieved = asRecord(chunk["retrievedContext"]);
  return citation({
    url: asNonEmptyString(retrieved?.["uri"]),
    title: asNonEmptyString(retrieved?.["title"]),
    cited_text: asNonEmptyString(retrieved?.["text"]),
    page: nonNegIntField(retrieved, "pageNumber"),
    ...span,
  });
}

const byteDecoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

/** The number of code points in `bytes`, or `undefined` when they cut a character. */
function codePoints(bytes: Uint8Array): { count: number; text: string } | undefined {
  try {
    const text = byteDecoder.decode(bytes);
    return { count: Array.from(text).length, text };
  } catch {
    return undefined;
  }
}

/**
 * What a candidate says about its sources (spec §7), collected over the events of a stream, and
 * the answer's text, which the places in it refer to.
 */
class Grounding {
  #metadata: Record<string, Record<string, unknown>> = {};
  #text = "";
  /** Where the last text block begins in `#text`. */
  #blockStart = 0;
  #blockOpen = false;

  addText(text: string): void {
    if (!this.#blockOpen) {
      this.#blockStart = this.#text.length;
      this.#blockOpen = true;
    }
    this.#text += text;
  }

  closeText(): void {
    this.#blockOpen = false;
  }

  /** Joins the lists and lets any other later value replace the earlier one. */
  add(candidate: Record<string, unknown>): void {
    for (const name of ["groundingMetadata", "urlContextMetadata"]) {
      const later = asRecord(candidate[name]);
      if (later === undefined) {
        continue;
      }
      const held = (this.#metadata[name] ??= {});
      for (const [key, value] of Object.entries(later)) {
        const list = held[key];
        held[key] = Array.isArray(list) && Array.isArray(value) ? [...list, ...value] : value;
      }
    }
  }

  /** The metadata collected so far, which is then forgotten. */
  takeMetadata(): Record<string, unknown> | undefined {
    const metadata = this.#metadata;
    this.#metadata = {};
    return Object.keys(metadata).length > 0 ? metadata : undefined;
  }

  citations(): Citation[] {
    const metadata = this.#metadata["groundingMetadata"];
    const supports = metadata?.["groundingSupports"];
    const chunks = metadata?.["groundingChunks"];
    if (!Array.isArray(supports) || !Array.isArray(chunks)) {
      return [];
    }
    const answer = utf8Encoder.encode(this.#text);
    const blockStart = utf8Encoder.encode(this.#text.slice(0, this.#blockStart)).length;
    return supports.flatMap((raw) => {
      const support = asRecord(raw);
      const indices = support?.["groundingChunkIndices"];
      if (!Array.isArray(indices)) {
        return [];
      }
      const segment = asRecord(support?.["segment"]);
      const span = segment && segmentSpan(segment, answer, blockStart);
      const sources = indices.map((i) => (typeof i === "number" ? chunks[i] : undefined));
      return citationsIn(sources, (chunk) => chunkSource(chunk, span));
    });
  }
}

/** A segment's bytes of the answer as code points of the last text block. */
function segmentSpan(
  segment: Record<string, unknown>,
  answer: Uint8Array,
  blockStart: number,
): { start: number; end: number } | undefined {
  const rawStart = segment["startIndex"];
  const start =
    rawStart === undefined || rawStart === null ? 0 : nonNegIntField(segment, "startIndex");
  const end = nonNegIntField(segment, "endIndex");
  if (start === undefined || end === undefined) {
    return undefined;
  }
  if (start < blockStart || end <= start || end > answer.length) {
    return undefined;
  }
  const before = codePoints(answer.subarray(blockStart, start));
  const cited = codePoints(answer.subarray(start, end));
  const stated = segment["text"];
  if (
    before === undefined ||
    cited === undefined ||
    (typeof stated === "string" && stated !== cited.text)
  ) {
    return undefined;
  }
  return { start: before.count, end: before.count + cited.count };
}

function mapGeminiFinishReason(raw: string): FinishReason {
  switch (raw) {
    case "STOP":
      return { kind: "end_turn" };
    case "MAX_TOKENS":
    case "CONTINUATION":
      return { kind: "max_tokens" };
    case "SAFETY":
      return { kind: "filtered", reason: { kind: "safety" } };
    case "RECITATION":
      return { kind: "filtered", reason: { kind: "recitation" } };
    case "BLOCKLIST":
      return { kind: "filtered", reason: { kind: "blocklist" } };
    case "PROHIBITED_CONTENT":
      return { kind: "filtered", reason: { kind: "prohibited_content" } };
    case "SPII":
      return { kind: "filtered", reason: { kind: "sensitive_pii" } };
    case "MALFORMED_FUNCTION_CALL":
    case "UNEXPECTED_TOOL_CALL":
    case "MALFORMED_RESPONSE":
      return { kind: "malformed_output" };
    default:
      return { kind: "filtered", reason: { kind: "other", reason: raw } };
  }
}

/** The input and output tokens of an answer that is an image, speech or a transcript. */
function geminiTokens(root: Record<string, unknown>): TokenUsage | undefined {
  const [input_tokens, output_tokens] = geminiTokenCounts(root);
  return reportedUsage({ input_tokens, output_tokens });
}

/** The counts of a unary answer. */
function readCounts(root: Record<string, unknown>): TokenUsage | undefined {
  return usageCounts(asRecord(root["usageMetadata"]));
}

/** `toolUsePromptTokenCount` and `thoughtsTokenCount` stay in `vendor`: the totals do not show them. */
const USAGE: UsageForm = {
  counts: usageCounts,
  named: new Map([
    ["promptTokenCount", []],
    ["candidatesTokenCount", []],
    ["cachedContentTokenCount", []],
    ["serviceTier", []],
  ]),
};

function usageCounts(metadata: Record<string, unknown> | undefined): TokenUsage | undefined {
  const [input_tokens, output_tokens] = geminiMetadataCounts(metadata);
  return reportedUsage({
    input_tokens,
    output_tokens,
    cached_tokens: nonNegIntField(metadata, "cachedContentTokenCount"),
  });
}

/** The finish reason of a prompt Gemini blocked, from `promptFeedback.blockReason`. */
function promptBlockReason(root: Record<string, unknown>): FinishReason | undefined {
  const blockReason = asNonEmptyString(asRecord(root["promptFeedback"])?.["blockReason"]);
  return blockReason !== undefined ? mapGeminiFinishReason(blockReason) : undefined;
}

/** The first candidate of an answer, which is the one llm-client reads. */
function firstCandidate(root: Record<string, unknown>): Record<string, unknown> | undefined {
  const candidates = root["candidates"];
  return Array.isArray(candidates) ? asRecord(candidates[0]) : undefined;
}

/** The parts of a candidate's content. */
function candidateParts(cand: Record<string, unknown>): Record<string, unknown>[] {
  const parts = asRecord(cand["content"])?.["parts"];
  return Array.isArray(parts) ? parts.map((part) => jsonEntry(part, "a Gemini part")) : [];
}

/** What a part of an answer is (spec §7); `whole` is one that no other kind of block holds. */
type PartForm =
  | { readonly kind: "thought"; readonly text: string }
  | { readonly kind: "call"; readonly call: Record<string, unknown> }
  | { readonly kind: "text"; readonly text: string }
  | { readonly kind: "whole" }
  | { readonly kind: "empty" };

/**
 * Reads what `part` is. A field that is `null` counts as absent, and a part with no field but the marks of
 * a thought holds nothing.
 */
function partForm(part: Record<string, unknown>): PartForm {
  const text = asString(part["text"]);
  const holdsMore = Object.entries(part).some(
    ([name, value]) => value !== null && name !== "thought" && name !== "thoughtSignature",
  );
  if (part["thought"] === true) {
    if (text !== undefined || !holdsMore) {
      return { kind: "thought", text: text ?? "" };
    }
    return { kind: "whole" };
  }
  const call = asRecord(part["functionCall"]);
  if (call !== undefined) {
    return { kind: "call", call };
  }
  if (text !== undefined) {
    return { kind: "text", text };
  }
  return { kind: holdsMore ? "whole" : "empty" };
}

/** A call's id: Gemini's when it gave one, else `gemini:<name>:<uuid>`, minted here. */
function callId(fc: Record<string, unknown>, name: string): string {
  return asNonEmptyString(fc["id"]) ?? `gemini:${name}:${randomUUID()}`;
}

/** The `args` of a `functionCall`: an object, or nothing for an empty one. */
function callArgs(fc: Record<string, unknown>): JsonObject {
  const args = fc["args"] ?? {};
  if (!isPlainObject(args)) {
    throw LlmClientError.parse("Gemini functionCall.args must be a JSON object");
  }
  return args as JsonObject;
}

/** A `functionCall` part as a call, whose `args` is an object or absent. */
function parseFunctionCall(fc: Record<string, unknown>, sig: string | undefined): ContentBlock {
  const name = asString(fc["name"]) ?? "";
  const id = callId(fc, name);
  const input = callArgs(fc);
  return {
    kind: "tool_use",
    id,
    name,
    input,
    ...(sig !== undefined ? { signature: sig } : {}),
  };
}

/** One part as a content block, or `undefined` for one that holds nothing; `grounding` keeps the place of a text. */
function parsePart(p: Record<string, unknown>, grounding: Grounding): ContentBlock | undefined {
  const sig = asNonEmptyString(p["thoughtSignature"]);
  const form = partForm(p);
  switch (form.kind) {
    case "thought":
      if (form.text === "" && sig === undefined) {
        return undefined;
      }
      return {
        kind: "thinking",
        text: form.text,
        ...(sig !== undefined ? { signature: sig, provider: "gemini" } : {}),
      };
    case "call":
      return parseFunctionCall(form.call, sig);
    case "text":
      if (form.text === "" && sig === undefined) {
        return undefined;
      }
      grounding.addText(form.text);
      // A signature ends the block, as in a thought.
      if (sig !== undefined) {
        grounding.closeText();
      }
      return citedText(form.text, [], undefined, sig);
    case "whole":
      return providerToolBlock("gemini", p);
    case "empty":
      return undefined;
    default:
      return assertNever(form, "unhandled PartForm");
  }
}

/** Adds the block of one part: parts are pieces, so a text joins a text, and a thought a thought, without a signature. */
function addPiece(content: ContentBlock[], block: ContentBlock, grounding: Grounding): void {
  const open = content.at(-1);
  if (block.kind === "text" && open?.kind === "text" && open.signature === undefined) {
    content[content.length - 1] = { ...block, text: open.text + block.text };
    return;
  }
  if (block.kind === "thinking" && open?.kind === "thinking" && open.signature === undefined) {
    content[content.length - 1] = { ...block, text: open.text + block.text };
    return;
  }
  if (block.kind !== "text") {
    grounding.closeText();
  }
  content.push(block);
}

function parseGeminiBody(root: Record<string, unknown>, fallbackModel: string): LlmResponse {
  if (!Array.isArray(root["candidates"]) && asRecord(root["promptFeedback"]) === undefined) {
    throw noAnswer("Gemini", "candidates");
  }

  const modelId = asNonEmptyString(root["modelVersion"]) ?? fallbackModel;
  const usage = readUsageObject(USAGE, root["usageMetadata"]);
  const serviceTier = asNonEmptyString(asRecord(root["usageMetadata"])?.["serviceTier"]);

  const cand = firstCandidate(root);
  if (cand === undefined) {
    const blocked = promptBlockReason(root);
    if (blocked === undefined) {
      throw noAnswer("Gemini", "candidate or blockReason");
    }
    return {
      content: [],
      finish_reason: blocked,
      ...defined("usage", usage),
      model_id: modelId,
      ...defined("service_tier", serviceTier),
    };
  }

  const content: ContentBlock[] = [];
  const grounding = new Grounding();
  for (const p of candidateParts(cand)) {
    const block = parsePart(p, grounding);
    if (block !== undefined) {
      addPiece(content, block, grounding);
    }
  }
  grounding.add(cand);
  for (const found of grounding.citations()) {
    citeLastText(content, found);
  }
  const metadata = grounding.takeMetadata();
  if (metadata !== undefined) {
    content.push(providerToolBlock("gemini", metadata));
  }

  const rawFinishReason = asNonEmptyString(cand["finishReason"]);
  if (rawFinishReason === undefined) {
    throw noAnswer("Gemini", "finishReason");
  }
  let finishReason = mapGeminiFinishReason(rawFinishReason);
  const sawToolCall = content.some((block) => block.kind === "tool_use");
  if (sawToolCall && finishReason.kind === "end_turn") {
    finishReason = { kind: "tool_use" };
  }

  return {
    content,
    finish_reason: finishReason,
    ...defined("usage", usage),
    model_id: modelId,
    ...defined("service_tier", serviceTier),
  };
}

/** The `message_delta` of an event that reports a finish reason or counts; none for any other event. */
function messageDelta(
  finishReason: FinishReason | undefined,
  usage: TokenUsage | undefined,
  serviceTier: string | undefined,
): StreamingChunk[] {
  if (finishReason === undefined && usage === undefined) {
    return [];
  }
  return [
    {
      kind: "message_delta",
      ...(finishReason !== undefined ? { finish_reason: finishReason } : {}),
      ...(usage !== undefined ? { usage } : {}),
      ...defined("service_tier", serviceTier),
    },
  ];
}

class GeminiStreamTranslator implements Translator<StreamingChunk> {
  readonly #model: string;
  readonly #grounding = new Grounding();
  readonly #blocks = new StreamBlocks();
  /** How many signatures the thoughts had: each ends a thinking block. */
  #signatures = 0;
  /** Whether the last block is a text that its signature ended. */
  #textSigned = false;
  /** What the `usageMetadata` of the events have said so far. */
  readonly #usage = new StreamUsage(USAGE);

  constructor(model: string) {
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
    const root = eventObject(data, "Gemini");
    // Before anything that can fail: an event that fails states its usage too (spec §6.5).
    const metadata = asRecord(root["usageMetadata"]);
    if (metadata !== undefined) {
      this.#usage.add(metadata);
      this.#usage.nameTier(metadata["serviceTier"]);
    }

    refuseUpstreamError("gemini", root["error"], (resp) => classifyGeminiError(resp, this.#model));

    const chunks: StreamingChunk[] = [];
    const mv = asNonEmptyString(root["modelVersion"]);
    if (mv !== undefined) {
      chunks.push({ kind: "model_id", model: mv });
    }

    const cand = firstCandidate(root);
    const finishReason =
      cand !== undefined ? this.#candidate(cand, chunks) : promptBlockReason(root);

    const usage = metadata !== undefined ? this.#usage.read() : undefined;
    chunks.push(...messageDelta(finishReason, usage, this.#usage.serviceTier));
    return chunks;
  }

  /**
   * The parts of a candidate, then its sources; when it has a finish reason, the citations and the
   * metadata held so far come before it, and it is returned.
   */
  #candidate(cand: Record<string, unknown>, chunks: StreamingChunk[]): FinishReason | undefined {
    for (const p of candidateParts(cand)) {
      const part: StreamingChunk[] = [];
      this.#part(p, part);
      const first = part[0]?.kind;
      if (this.#textSigned && (first === "text_delta" || first === "text_signature")) {
        part.unshift({ kind: "text_stop" });
      }
      if (part.length > 0) {
        this.#textSigned = part.at(-1)?.kind === "text_signature";
      }
      this.#blocks.after(part, this.#signatures);
      if (part.at(-1)?.kind === "thinking_signature") {
        this.#signatures += 1;
      }
      chunks.push(...part);
    }
    this.#grounding.add(cand);
    const fr = asNonEmptyString(cand["finishReason"]);
    if (fr === undefined) {
      return undefined;
    }
    for (const found of this.#grounding.citations()) {
      chunks.push({ kind: "citation", citation: found });
    }
    const metadata = this.#grounding.takeMetadata();
    if (metadata !== undefined) {
      chunks.push(providerToolBlock("gemini", metadata));
    }
    return mapGeminiFinishReason(fr);
  }

  /** One part as chunks. */
  #part(p: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const sig = asNonEmptyString(p["thoughtSignature"]);
    const form = partForm(p);
    switch (form.kind) {
      case "thought":
        this.#thought(form.text, sig, chunks);
        break;
      case "call":
        this.#functionCall(form.call, sig, chunks);
        break;
      case "text":
        this.#text(form.text, sig, chunks);
        break;
      case "whole":
        this.#grounding.closeText();
        chunks.push(providerToolBlock("gemini", p));
        break;
      case "empty":
        break;
      default:
        assertNever(form, "unhandled PartForm");
    }
  }

  /** A text part: its text and its signature, each when present. */
  #text(text: string, sig: string | undefined, chunks: StreamingChunk[]): void {
    if (text === "" && sig === undefined) {
      return;
    }
    this.#grounding.addText(text);
    if (text !== "") {
      chunks.push({ kind: "text_delta", text });
    }
    if (sig !== undefined) {
      this.#grounding.closeText();
      chunks.push({ kind: "text_signature", signature: sig });
    }
  }

  /** A thought part: its text and its signature, each when present. */
  #thought(text: string, sig: string | undefined, chunks: StreamingChunk[]): void {
    if (text !== "") {
      this.#grounding.closeText();
      chunks.push({ kind: "thinking_delta", text });
    }
    if (sig !== undefined) {
      this.#grounding.closeText();
      chunks.push({ kind: "thinking_signature", provider: "gemini", signature: sig });
    }
  }

  /** A `functionCall` part, which Gemini sends whole: start, all its arguments, signature, stop. */
  #functionCall(fc: Record<string, unknown>, sig: string | undefined, chunks: StreamingChunk[]): void {
    const name = asString(fc["name"]) ?? "";
    const id = callId(fc, name);
    const argsStr = answerInString(callArgs(fc));
    this.#grounding.closeText();
    chunks.push(
      { kind: "tool_use_start", id, name },
      { kind: "tool_use_delta", partial_args: argsStr },
      ...(sig !== undefined ? [{ kind: "tool_use_signature", signature: sig } as const] : []),
      { kind: "tool_use_stop" },
    );
  }
}

/** The JSON object of a unary `2xx` body, or the error its `error` object is; `what` names the answer. */
function geminiAnswer(
  raw: Uint8Array,
  what: string,
  model: string,
  classify: (resp: ErrorResponse, model: string) => LlmClientError = classifyGeminiError,
): Record<string, unknown> {
  const root = jsonAnswer(raw, what);
  refuseUpstreamError("gemini", root["error"], (resp) => classify(resp, model));
  return root;
}

/** The error of an embeddings answer: a text that is too long, then the errors of every other operation. */
function classifyEmbeddingError(resp: ErrorResponse, model: string): LlmClientError {
  return geminiTextTooLong(resp, model) ?? classifyGeminiError(resp, model);
}

function classifyGeminiError(resp: ErrorResponse, model: string): LlmClientError {
  const raw = decodeUtf8Lossy(resp.body);
  let val: unknown;
  try {
    val = parseWireJson(raw);
  } catch {
    val = undefined;
  }
  const err = asRecord(asRecord(val)?.["error"]);
  if (err !== undefined) {
    const errStatus = asString(err["status"]) ?? "";
    const msg = asString(err["message"]) ?? raw;
    const lower = msg.toLowerCase();
    if (
      resp.status === 400 &&
      errStatus === "INVALID_ARGUMENT" &&
      lower.includes("input token count") &&
      lower.includes("exceeds the maximum number of tokens")
    ) {
      return LlmClientError.contextExceeded(model);
    }
    const formatted = errStatus === "" ? msg : `${errStatus}: ${msg}`;
    return classifyGenericStatus(resp, formatted);
  }
  return classifyGenericStatus(resp, raw);
}

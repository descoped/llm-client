import { citeLastText } from "../aggregator.js";
import { randomUUID } from "node:crypto";
import {
  cloneCredential,
  exposeCredential,
  hasGcpAccessToken,
  type ProviderAuthMode,
  type ProviderCredential,
} from "../credential.js";
import { CallSpec, classifyGenericStatus, HttpEgress, type ErrorResponse } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  MAX_MODEL_LIST_PAGES,
  preflightCheck,
  resolveClientOptions,
  type ChunkStream,
  type ClientOptions,
  type Embedder,
  type ImageGenerator,
  type SpeechGenerator,
  type Transcriber,
  type LlmProvider,
} from "../provider.js";
import type { SseEvent } from "../sse.js";
import {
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
  type ModelInfo,
  type ProviderCapability,
  type ProviderTool,
  type StreamingChunk,
  type TokenUsage,
  parseWireJson,
  type MediaBlock,
  type MediaSource,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  asString,
  decodeUtf8Lossy,
  decodeUtf8Strict,
  encodePathSegment,
  encodeQueryValue,
  extractSingleSystemText,
  jsonBody,
  jsonInString,
  nonNegIntField,
  publishedFacts,
  sumTokenCounts,
  citation,
  citationsIn,
  mcpToken,
  setOptions,
  providerToolBlock,
  jsonAnswer,
} from "./shared.js";
import { withOptions } from "./provider_options.js";
import { geminiEmbeddingBody, geminiTextTooLong, HttpEmbedder, parseGeminiEmbeddings } from "./embeddings.js";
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

const DEFAULT_GEMINI_CAPABILITIES: readonly ProviderCapability[] = [
  "basic_completion",
  "streaming",
  "tool_use",
  "structured_outputs",
  "multi_turn_reasoning",
  "prompt_caching",
  "web_search",
  "web_fetch",
  "code_execution",
  "mcp",
  "computer_use",
  "file_search",
];

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export class GeminiProvider implements LlmProvider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential;
  readonly #egress: HttpEgress;
  readonly #capabilities: ReadonlySet<ProviderCapability>;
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
    this.#egress = new HttpEgress(resolved, profile);
    this.#profile = profile;
    this.#credential = cloneCredential(credential);
    this.#capabilities =
      resolved.capabilitiesOverride !== undefined
        ? new Set(resolved.capabilitiesOverride)
        : new Set(DEFAULT_GEMINI_CAPABILITIES);
    if (credKind !== "gcp_adc") {
      this.embedder = new HttpEmbedder({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: (model) => this.#embeddingsUrl(model),
        headers: () => this.#buildHeaders(false),
        body: geminiEmbeddingBody,
        textTooLong: geminiTextTooLong,
        classifyError: classifyGeminiError,
        read: parseGeminiEmbeddings,
      });
      this.transcriber = new HttpTranscriber({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: (model) => this.#endpointUrl(model, false),
        headers: () => this.#buildAuthHeaders(),
        body: geminiTranscriptionBody,
        classifyError: classifyGeminiError,
        read: (raw) => parseGeminiTranscript(raw, mapGeminiFinishReason),
      });
      this.imageGenerator = new HttpImageGenerator({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: ({ model }) => this.#endpointUrl(model, false),
        headers: () => this.#buildAuthHeaders(),
        body: geminiImageBody,
        classifyError: classifyGeminiError,
        read: (raw) => readGeminiImages(jsonAnswer(raw, "image"), mapGeminiFinishReason),
      });
      this.speechGenerator = new HttpSpeechGenerator({
        kind: profile.kind,
        egress: this.#egress,
        isClosed: () => this.#closed,
        url: ({ model }, stream) => this.#endpointUrl(model, stream),
        headers: (stream) => this.#buildSpeechHeaders(stream),
        body: geminiSpeechBody,
        classifyError: classifyGeminiError,
        read: (raw) => readGeminiSpeech(raw, mapGeminiFinishReason),
        decoder: (_contentType, { model }) =>
          new GeminiSpeechDecoder(mapGeminiFinishReason, (error, data) =>
            geminiStreamError(error, data, model),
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

  capabilities(): ReadonlySet<ProviderCapability> {
    return new Set(this.#capabilities);
  }

  minOutputTokens(): number {
    return 1;
  }

  async dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse> {
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    preflightCheck(this, request, false, signal);
    const body = buildGeminiBody(request);

    return this.#egress.unary(
      signal,
      CallSpec.dispatch(request.model),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(request.model, false),
        method: "POST",
        headers: this.#buildHeaders(false),
        body: jsonBody(body),
      }),
      (resp) => classifyGeminiError(resp, request.model),
      (raw) => {
        let val: unknown;
        try {
          val = parseWireJson(decodeUtf8Lossy(raw));
        } catch (err) {
          throw LlmClientError.parse(
            `invalid Gemini JSON: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        return parseGeminiBody(val, request.model);
      },
      (response) => response.usage,
    );
  }

  async dispatchStream(request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream> {
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    preflightCheck(this, request, true, signal);
    const body = buildGeminiBody(request);

    const head = await this.#egress.stream(
      signal,
      CallSpec.dispatchStream(request.model),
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
    return this.#egress.createSseStream(head, initial, signal, (ev) => translator.translate(ev));
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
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
      const cursor = pageToken;
      const val = await this.#egress.unary(
        signal,
        call,
        // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
        () => ({
          url: this.#modelsUrl(cursor),
          method: "GET",
          headers: this.#buildAuthHeaders(),
        }),
        (resp) => classifyGeminiError(resp, ""),
        (raw): unknown => {
          try {
            return parseWireJson(decodeUtf8Strict(raw));
          } catch (err) {
            throw LlmClientError.parse(
              `invalid Gemini models JSON: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        },
        () => undefined,
      );
      const root = asRecord(val);
      const items = root?.["models"];
      if (!Array.isArray(items)) {
        throw LlmClientError.parse("Gemini models response missing 'models' array");
      }

      for (const item of items) {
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
        models.push({
          id,
          ...publishedFacts({
            display_name: displayName,
            context_window: nonNegIntField(obj, "inputTokenLimit"),
            max_output: nonNegIntField(obj, "outputTokenLimit"),
          }),
        });
      }

      const nextToken = asNonEmptyString(root?.["nextPageToken"]);
      if (nextToken === undefined) {
        return models;
      }
      if (!nextToken.isWellFormed()) {
        throw LlmClientError.parse("Gemini models list nextPageToken is not well-formed Unicode");
      }
      if (seenTokens.has(nextToken)) {
        throw LlmClientError.parse("Gemini models list repeated nextPageToken");
      }
      seenTokens.add(nextToken);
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

  close(): void {
    this.#closed = true;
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
  const systemText = extractSingleSystemText(request.messages);

  const idToName = new Map<string, string>();
  for (const msg of request.messages) {
    for (const block of msg.content) {
      if (block.kind === "tool_use") {
        idToName.set(block.id, block.name);
      }
    }
  }

  const contents: unknown[] = [];
  for (const msg of request.messages) {
    if (msg.role === "system") {
      continue;
    }
    let role: "user" | "model";
    switch (msg.role) {
      case "user":
        role = "user";
        break;
      case "assistant":
        role = "model";
        break;
      default:
        assertNever(msg.role, "unhandled non-system Role");
    }

    const parts: unknown[] = [];
    for (const block of msg.content) {
      switch (block.kind) {
        case "text":
          parts.push({ text: block.text });
          break;
        case "image":
        case "document":
          parts.push(blockMedia(block));
          break;
        case "thinking": {
          const p: Record<string, unknown> = { thought: true, text: block.text };
          if (block.signature !== undefined && block.signature.length > 0) {
            p["thoughtSignature"] = block.signature;
          }
          parts.push(p);
          break;
        }
        case "tool_use": {
          const fc: Record<string, unknown> = {};
          const realId = outboundCallId(block.id);
          if (realId !== undefined) {
            fc["id"] = realId;
          }
          fc["name"] = block.name;
          fc["args"] = block.input;
          const p: Record<string, unknown> = { functionCall: fc };
          if (block.signature !== undefined && block.signature.length > 0) {
            p["thoughtSignature"] = block.signature;
          }
          parts.push(p);
          break;
        }
        case "tool_result": {
          const name = idToName.get(block.tool_use_id);
          if (name === undefined) {
            throw LlmClientError.internal(
              `unknown tool_use_id '${block.tool_use_id}' in tool_result`,
            );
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
          parts.push({ functionResponse: fr });
          break;
        }
        case "redacted_thinking":
          break;
        case "provider_tool":
          // The metadata of an answer is not a part, and Gemini refuses an MCP call back
          // (spec §7), so neither is sent.
          if (
            block.provider === "gemini" &&
            isProviderToolPart(block.data) &&
            !isUntypedToolPart(block.data)
          ) {
            parts.push(block.data);
          }
          break;
        default:
          assertNever(block, "unhandled ContentBlock");
      }
    }
    contents.push({ role, parts });
  }

  const genCfg: Record<string, unknown> = {
    maxOutputTokens: request.max_tokens,
  };
  if (request.sampling.temperature !== undefined) {
    genCfg["temperature"] = request.sampling.temperature;
  }
  if (request.sampling.top_p !== undefined) {
    genCfg["topP"] = request.sampling.top_p;
  }
  if (request.sampling.top_k !== undefined) {
    genCfg["topK"] = request.sampling.top_k;
  }
  if (request.reasoning !== undefined) {
    switch (request.reasoning) {
      case "none":
        // Refused pre-flight (spec §2.5 step 8): Gemini has no level that turns thinking off.
        throw LlmClientError.configuration(
          "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off",
        );
      case "minimal":
        genCfg["thinkingConfig"] = { includeThoughts: true, thinkingLevel: "MINIMAL" };
        break;
      case "low":
        genCfg["thinkingConfig"] = { includeThoughts: true, thinkingLevel: "LOW" };
        break;
      case "medium":
        genCfg["thinkingConfig"] = { includeThoughts: true, thinkingLevel: "MEDIUM" };
        break;
      case "high":
        genCfg["thinkingConfig"] = { includeThoughts: true, thinkingLevel: "HIGH" };
        break;
      case "xhigh":
        genCfg["thinkingConfig"] = { includeThoughts: true, thinkingLevel: "XHIGH" };
        break;
      case "max":
        genCfg["thinkingConfig"] = { includeThoughts: true, thinkingLevel: "MAX" };
        break;
      default:
        assertNever(request.reasoning, "unhandled ReasoningEffort");
    }
  }

  switch (request.response_format.kind) {
    case "auto":
      break;
    case "json_schema":
      genCfg["responseMimeType"] = "application/json";
      genCfg["responseJsonSchema"] = request.response_format.schema;
      break;
    default:
      assertNever(request.response_format, "unhandled ResponseFormat");
  }

  const body: Record<string, unknown> = {
    contents,
    generationConfig: genCfg,
  };
  if (systemText !== undefined) {
    body["systemInstruction"] = { parts: [{ text: systemText }] };
  }
  const providerTools = request.provider_tools ?? [];
  const tools: unknown[] = providerTools.map(wireProviderTool);
  const toolConfig: Record<string, unknown> = {};
  if (request.tools.length > 0) {
    tools.unshift({
      functionDeclarations: request.tools.map((t) => ({
        name: t.name,
        description: t.description,
        parametersJsonSchema: t.input_schema,
      })),
    });
  }
  if (request.computer_use !== undefined) {
    tools.push({ computerUse: wireComputerUse(request.computer_use) });
  }
  if (
    (tools.length > providerTools.length && providerTools.length > 0) ||
    providerTools.some((tool) => tool.kind === "mcp")
  ) {
    // Without it Gemini answers 400 to its own tools beside those the caller runs, and answers
    // an MCP server's calls with text alone, without a record of them.
    toolConfig["includeServerSideToolInvocations"] = true;
  }
  if (tools.length > 0) {
    body["tools"] = tools;
  }
  if (request.tool_choice !== undefined) {
    const tc = request.tool_choice;
    let cfg: Record<string, unknown>;
    switch (tc.kind) {
      case "auto":
        cfg = { mode: "AUTO" };
        break;
      case "none":
        cfg = { mode: "NONE" };
        break;
      case "required":
        cfg = { mode: "ANY" };
        break;
      case "tool":
        cfg = { mode: "ANY", allowedFunctionNames: [tc.name] };
        break;
      default:
        assertNever(tc, "unhandled ToolChoice");
    }
    toolConfig["functionCallingConfig"] = cfg;
  }
  if (Object.keys(toolConfig).length > 0) {
    body["toolConfig"] = toolConfig;
  }

  return withOptions(body, request);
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
      return { googleSearch: {} };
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

const PROVIDER_TOOL_PARTS = [
  "toolCall",
  "toolResponse",
  "executableCode",
  "codeExecutionResult",
  "inlineData",
];

/** A part in which Gemini reports a call of its own tools, the answer to one, or a file one made. */
function isProviderToolPart(part: object): boolean {
  return PROVIDER_TOOL_PARTS.some((name) => name in part);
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

function mapGeminiFinishReason(raw: string | undefined): FinishReason {
  switch (raw) {
    case undefined:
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
      return { kind: "filtered", reason: { kind: "malformed_tool_call" } };
    default:
      return { kind: "filtered", reason: { kind: "other", reason: raw } };
  }
}

function parseGeminiUsage(usageVal: unknown): TokenUsage {
  const u = asRecord(usageVal);
  if (u === undefined) {
    return { input_tokens: 0, output_tokens: 0, cached_tokens: 0 };
  }
  const prompt = nonNegIntField(u, "promptTokenCount") ?? 0;
  const toolUsePrompt = nonNegIntField(u, "toolUsePromptTokenCount") ?? 0;
  const cand = nonNegIntField(u, "candidatesTokenCount") ?? 0;
  const thoughts = nonNegIntField(u, "thoughtsTokenCount") ?? 0;
  const cached_tokens = nonNegIntField(u, "cachedContentTokenCount") ?? 0;
  return {
    input_tokens: sumTokenCounts(prompt, toolUsePrompt),
    output_tokens: sumTokenCounts(cand, thoughts),
    cached_tokens,
  };
}

function parseGeminiBody(val: unknown, fallbackModel: string): LlmResponse {
  const root = asRecord(val);
  if (root === undefined) {
    throw LlmClientError.parse("Gemini response body must be a JSON object");
  }

  const modelId = asNonEmptyString(root["modelVersion"]) ?? fallbackModel;
  const usage = parseGeminiUsage(root["usageMetadata"]);

  const candidates = root["candidates"];
  const cand = Array.isArray(candidates) ? asRecord(candidates[0]) : undefined;
  if (cand === undefined) {
    const blockReason = asString(asRecord(root["promptFeedback"])?.["blockReason"]);
    const finishReason: FinishReason =
      blockReason !== undefined ? mapGeminiFinishReason(blockReason) : { kind: "end_turn" };
    return {
      content: [],
      finish_reason: finishReason,
      usage,
      model_id: modelId,
    };
  }

  const content: ContentBlock[] = [];
  const grounding = new Grounding();
  let sawToolCall = false;

  const parts = asRecord(cand["content"])?.["parts"];
  if (Array.isArray(parts)) {
    for (const rawPart of parts) {
      const p = asRecord(rawPart);
      if (p === undefined) {
        continue;
      }
      const sig = asNonEmptyString(p["thoughtSignature"]);
      if (p["thought"] === true) {
        const text = asString(p["text"]) ?? "";
        if (text.length > 0 || sig !== undefined) {
          content.push({
            kind: "thinking",
            text,
            ...(sig !== undefined ? { signature: sig } : {}),
          });
        }
      } else {
        const fc = asRecord(p["functionCall"]);
        if (fc !== undefined) {
          sawToolCall = true;
          const name = asString(fc["name"]) ?? "";
          const id = asNonEmptyString(fc["id"]) ?? `gemini:${name}:${randomUUID()}`;
          const rawArgs = fc["args"];
          let input: JsonObject;
          if (rawArgs === undefined || rawArgs === null) {
            input = {};
          } else if (isPlainObject(rawArgs)) {
            input = rawArgs as JsonObject;
          } else {
            throw LlmClientError.parse("Gemini functionCall.args must be a JSON object");
          }
          content.push({
            kind: "tool_use",
            id,
            name,
            input,
            ...(sig !== undefined ? { signature: sig } : {}),
          });
        } else {
          const text = asNonEmptyString(p["text"]);
          if (text !== undefined) {
            grounding.closeText();
            grounding.addText(text);
            content.push({ kind: "text", text });
          } else if (isProviderToolPart(p)) {
            content.push(providerToolBlock("gemini", p));
          }
        }
      }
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

  let finishReason = mapGeminiFinishReason(asString(cand["finishReason"]));
  if (sawToolCall && finishReason.kind === "end_turn") {
    finishReason = { kind: "tool_use" };
  }

  return {
    content,
    finish_reason: finishReason,
    usage,
    model_id: modelId,
  };
}

class GeminiStreamTranslator {
  readonly #model: string;
  readonly #grounding = new Grounding();

  constructor(model: string) {
    this.#model = model;
  }

  translate(ev: SseEvent): StreamingChunk[] {
    const data = ev.data.trim();
    if (data.length === 0) {
      return [];
    }
    let val: unknown;
    try {
      val = parseWireJson(data);
    } catch (err) {
      throw LlmClientError.parse(
        `invalid Gemini SSE JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const root = asRecord(val);
    if (root === undefined) {
      return [];
    }

    const err = asRecord(root["error"]);
    if (err !== undefined) {
      throw geminiStreamError(err, data, this.#model);
    }

    const chunks: StreamingChunk[] = [];
    const mv = asNonEmptyString(root["modelVersion"]);
    if (mv !== undefined) {
      chunks.push({ kind: "model_id", model: mv });
    }

    let finishReason: FinishReason | undefined;
    const candidates = root["candidates"];
    const cand = Array.isArray(candidates) ? asRecord(candidates[0]) : undefined;
    if (cand !== undefined) {
      const parts = asRecord(cand["content"])?.["parts"];
      if (Array.isArray(parts)) {
        for (const rawPart of parts) {
          const p = asRecord(rawPart);
          if (p === undefined) {
            continue;
          }
          const sig = asNonEmptyString(p["thoughtSignature"]);
          if (p["thought"] === true) {
            const text = asNonEmptyString(p["text"]);
            if (text !== undefined) {
              this.#grounding.closeText();
              chunks.push({ kind: "thinking_delta", text });
            }
            if (sig !== undefined) {
              this.#grounding.closeText();
              chunks.push({ kind: "thinking_signature", signature: sig });
            }
          } else {
            const fc = asRecord(p["functionCall"]);
            if (fc !== undefined) {
              const name = asString(fc["name"]) ?? "";
              const id = asNonEmptyString(fc["id"]) ?? `gemini:${name}:${randomUUID()}`;
              const rawArgs = fc["args"];
              const argsStr =
                rawArgs === undefined || rawArgs === null ? "{}" : jsonInString(rawArgs);
              this.#grounding.closeText();
              chunks.push({ kind: "tool_use_start", id, name });
              chunks.push({ kind: "tool_use_delta", partial_args: argsStr });
              if (sig !== undefined) {
                chunks.push({ kind: "tool_use_signature", signature: sig });
              }
              chunks.push({ kind: "tool_use_stop" });
            } else {
              const text = asNonEmptyString(p["text"]);
              if (text !== undefined) {
                this.#grounding.addText(text);
                chunks.push({ kind: "text_delta", text });
              } else if (isProviderToolPart(p)) {
                this.#grounding.closeText();
                chunks.push(providerToolBlock("gemini", p));
              }
            }
          }
        }
      }
      this.#grounding.add(cand);
      const fr = asString(cand["finishReason"]);
      if (fr !== undefined) {
        for (const found of this.#grounding.citations()) {
          chunks.push({ kind: "citation", citation: found });
        }
        const metadata = this.#grounding.takeMetadata();
        if (metadata !== undefined) {
          chunks.push(providerToolBlock("gemini", metadata));
        }
        finishReason = mapGeminiFinishReason(fr);
      }
    } else {
      const blockReason = asString(asRecord(root["promptFeedback"])?.["blockReason"]);
      if (blockReason !== undefined) {
        finishReason = mapGeminiFinishReason(blockReason);
      }
    }

    const usage =
      root["usageMetadata"] !== undefined && root["usageMetadata"] !== null
        ? parseGeminiUsage(root["usageMetadata"])
        : undefined;

    if (finishReason !== undefined || usage !== undefined) {
      chunks.push({
        kind: "message_delta",
        ...(finishReason !== undefined ? { finish_reason: finishReason } : {}),
        ...(usage !== undefined ? { usage } : {}),
      });
    }

    return chunks;
  }
}

/**
 * An `error` event after the `2xx` head: it ends the stream as that body would end a non-`2xx` response whose
 * status is its code (spec §7), without a delay hint; nothing is retried.
 */
function geminiStreamError(err: Record<string, unknown>, data: string, model: string): LlmClientError {
  const code = nonNegIntField(err, "code");
  const status = code !== undefined && code >= 400 && code <= 599 ? code : 500;
  return classifyGeminiError(
    { status, body: utf8Encoder.encode(data), retryAfterMs: undefined, kind: "gemini" },
    model,
  );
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

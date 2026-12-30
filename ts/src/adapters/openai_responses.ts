import { randomUUID } from "node:crypto";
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
import { CallSpec, HttpEgress, type Translator } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { decisionTokens } from "../observer.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  OPENAI_COMPUTER_CALL,
  refuseCancelledOrClosed,
  resolveClientOptions,
  toolsetsById,
  type ChunkStream,
  type ClientOptions,
  type Decider,
  type Embedder,
  type ImageGenerator,
  type Transcriber,
  type Chat,
  type Provider,
} from "../provider.js";
import { isStrictConformant } from "../schema.js";
import type { SseEvent } from "../sse.js";
import {
  defined,
  isPlainObject,
  citedText,
  type Citation,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
  type ModelInfo,
  type ChatCapability,
  type ProviderTool,
  type Role,
  type StreamingChunk,
  type TokenUsage,
  type ToolChoice,
  parseJson,
  type MediaBlock,
} from "../types.js";
import {
  readUsageObject,
  reportedUsage,
  type UsageForm,
  asNonEmptyString,
  asRecord,
  asString,
  eventObject,
  splitOpeningSystem,
  jsonAnswer,
  jsonBody,
  answerInString,
  jsonInString,
  nonNegIntField,
  noAnswer,
  parseOpenAiModelsList,
  DEFAULT_DOCUMENT_NAME,
  mediaUrl,
  toolResultOutput,
  citation,
  citationsIn,
  providerToolBlock,
  mcpToken,
  setOptions,
  StreamBlocks,
  noOpenCall,
  toolArguments,
  urlCitation,
  wireLocation,
  jsonEntry,
  typedEntry,
} from "./shared.js";
import { chatCapabilities, HttpChat } from "./chat.js";
import { errorAfterHead, openAiDialectError, refuseUpstreamError } from "./errors.js";
import { withOptions } from "./provider_options.js";
import { HttpEmbedder, openAiEmbeddingBody, openAiEmbeddingError, openAiEmbeddingUsage } from "./embeddings.js";
import { HttpImageGenerator, openAiImageBody, openAiImageUsage } from "./images.js";
import { parseOpenAiEmbeddings, parseOpenAiImages, parseOpenAiTranscript } from "./openai_chat.js";
import {
  checkOpenAiState,
  openAiDecisionBody,
  openAiDecisionCapabilities,
  openAiDecisionError,
  parseOpenAiDecision,
} from "./openai_decisions.js";
import { HttpTranscriber, openAiTranscriptionBody, openAiTranscriptUsage } from "./transcription.js";
import { decisionAnswerUsage } from "./system_one.js";

export const OPENAI_DEFAULT_BASE_URL = "https://api.openai.com";

const DEFAULT_OPENAI_CAPABILITIES: readonly ChatCapability[] = [
  "streaming",
  "tool_use",
  "structured_outputs",
  "prompt_caching",
  "web_search",
  "code_execution",
  "mcp",
  "tool_search",
  "computer_use",
  "file_search",
  "multiple_opening_system_messages",
  "later_system_message",
];

export class OpenAiResponsesProvider implements Provider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential;
  readonly #authMode: ProviderAuthMode;
  readonly #egress: HttpEgress;
  readonly chat: Chat;
  readonly embedder: Embedder;
  readonly transcriber: Transcriber;
  readonly imageGenerator: ImageGenerator;
  readonly decider: Decider;
  #closed = false;

  constructor(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ) {
    if (profile.kind !== "openai") {
      throw LlmClientError.configuration("OpenAiResponsesProvider requires ProviderKind 'openai'");
    }
    if (credential === null || credential === undefined) {
      throw LlmClientError.configuration("openai provider requires an api_key credential");
    }
    if (credential.isClosed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    if (credential.kind !== "api_key") {
      throw LlmClientError.configuration(
        `openai provider requires api_key credential, got ${credential.authMode()}`,
      );
    }
    const resolved = resolveClientOptions(options);
    // The egress refuses an observer; build it before the secret is copied, so a refusal leaves no copy.
    this.#egress = new HttpEgress(resolved, profile, () => this.#credential);
    const ownedCredential = cloneCredential(credential);
    this.#profile = profile;
    this.#credential = ownedCredential;
    this.#authMode = ownedCredential.authMode();
    this.chat = new HttpChat({
      kind: "openai",
      authMode: this.#authMode,
      capabilities: chatCapabilities(resolved, DEFAULT_OPENAI_CAPABILITIES),
      minOutputTokens: 16,
      isClosed: () => this.#closed,
      send: (request, signal) => this.#send(request, signal),
      sendStream: (request, signal) => this.#sendStream(request, signal),
    });
    this.embedder = new HttpEmbedder({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: () => `${profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL}/v1/embeddings`,
      headers: () => ({
        authorization: this.#buildAuthHeader(),
        "content-type": "application/json",
      }),
      body: (request) => openAiEmbeddingBody(request, "base64"),
      classifyError: openAiEmbeddingError,
      read: (raw, request) => parseOpenAiEmbeddings("openai", raw, request),
      usage: openAiEmbeddingUsage,
    });
    this.transcriber = new HttpTranscriber({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: () => `${profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL}/v1/audio/transcriptions`,
      headers: () => ({ authorization: this.#buildAuthHeader() }),
      body: (request, audio) => openAiTranscriptionBody(request, audio, "languages[]"),
      classifyError: openAiDialectError,
      read: (raw, { model }) => parseOpenAiTranscript("openai", raw, model),
      usage: openAiTranscriptUsage,
    });
    this.imageGenerator = new HttpImageGenerator({
      kind: profile.kind,
      egress: this.#egress,
      isClosed: () => this.#closed,
      url: ({ images = [] }) =>
        `${profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL}/v1/images/${images.length > 0 ? "edits" : "generations"}`,
      headers: () => ({ authorization: this.#buildAuthHeader() }),
      body: openAiImageBody,
      classifyError: openAiDialectError,
      read: (raw, { model }) => parseOpenAiImages("openai", raw, model),
      usage: openAiImageUsage,
    });
    this.decider = {
      capabilities: openAiDecisionCapabilities,
      decide: (request, signal) => this.#decide(request, signal),
    };
  }

  name(): string {
    return this.#profile.id;
  }

  kind(): ProviderKind {
    return "openai";
  }

  authMode(): ProviderAuthMode {
    return this.#authMode;
  }

  /** One unary chat request, after the chat's pre-flight. */
  async #send(request: LlmRequest, signal: AbortSignal | undefined): Promise<LlmResponse> {
    const body = buildResponsesBody(request, false);

    return this.#egress.unary(
      signal,
      CallSpec.dispatch(request, readCounts),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(),
        method: "POST",
        headers: {
          authorization: this.#buildAuthHeader(),
          "content-type": "application/json",
        },
        body: jsonBody(body),
      }),
      (resp) => openAiDialectError(resp, request.model),
      (raw) => parseResponsesBody(jsonAnswer(raw, "Responses"), request.model),
      (response) => response.usage,
    );
  }

  /** One streaming chat request, after the chat's pre-flight. */
  async #sendStream(request: LlmRequest, signal: AbortSignal | undefined): Promise<ChunkStream> {
    const body = buildResponsesBody(request, true);

    const head = await this.#egress.stream(
      signal,
      CallSpec.dispatchStream(request),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(),
        method: "POST",
        headers: {
          authorization: this.#buildAuthHeader(),
          "content-type": "application/json",
          accept: "text/event-stream",
        },
        body: jsonBody(body),
      }),
      (resp) => openAiDialectError(resp, request.model),
    );

    const initial: StreamingChunk[] = [{ kind: "model_id", model: request.model }];
    const translator = new ResponsesStreamTranslator(request.model);
    return this.#egress.createSseStream(head, initial, signal, translator);
  }

  /** One decision over OpenAI's `POST {base}/v1/decisions` (`spec/v0.3.md` §7.6, OpenAI). */
  async #decide(unchecked: DecisionRequest, signal: AbortSignal | undefined): Promise<DecisionResponse> {
    refuseCancelledOrClosed(signal, this.#closed);
    // A caller without types may pass anything.
    const request = parseDecisionRequest(unchecked);
    checkDecisionRequest(request, openAiDecisionCapabilities());
    checkOpenAiState(request.state);
    const body = openAiDecisionBody(request);
    return this.#egress.unary(
      signal,
      CallSpec.decide(request.model, decisionAnswerUsage),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#decisionsUrl(),
        method: "POST",
        headers: {
          authorization: this.#buildAuthHeader(),
          "content-type": "application/json",
        },
        body: jsonBody(body),
      }),
      (resp) => openAiDecisionError(resp, request.model),
      (raw) => parseOpenAiDecision(request, raw),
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
        headers: {
          authorization: this.#buildAuthHeader(),
        },
      }),
      (resp) => openAiDialectError(resp, ""),
      (raw) => parseOpenAiModelsList("openai", raw),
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

  #endpointUrl(): string {
    const base = this.#profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL;
    return `${base}/v1/responses`;
  }

  #decisionsUrl(): string {
    const base = this.#profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL;
    return `${base}/v1/decisions`;
  }

  #modelsUrl(): string {
    const base = this.#profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL;
    return `${base}/v1/models`;
  }

  #buildAuthHeader(): string {
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    const exposed = exposeCredential(this.#credential);
    if (exposed.kind !== "api_key") {
      throw LlmClientError.configuration("openai provider requires api_key credential");
    }
    return `Bearer ${exposed.key}`;
  }
}

/** The entries of `tools` for one provider tool: one per MCP server, one for any other. */
function wireProviderTool(tool: ProviderTool): Record<string, unknown>[] {
  switch (tool.kind) {
    case "mcp":
      return tool.servers.map((server) =>
        setOptions({
          type: "mcp",
          server_label: server.name,
          server_url: server.url,
          authorization:
            server.authorization !== undefined ? mcpToken(server.authorization) : undefined,
          allowed_tools: server.allowed_tools,
          defer_loading: server.defer_loading === true ? true : undefined,
          // Naming the server is the caller's consent (spec §7).
          require_approval: "never",
        }),
      );
    case "web_search":
    case "web_fetch":
    case "code_execution":
    case "file_search":
    case "tool_search":
      return [wireSingleTool(tool)];
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

function wireSingleTool(tool: Exclude<ProviderTool, { kind: "mcp" }>): Record<string, unknown> {
  switch (tool.kind) {
    case "web_search": {
      const filters = setOptions({
        allowed_domains: tool.allowed_domains,
        blocked_domains: tool.blocked_domains,
      });
      return setOptions({
        type: "web_search",
        filters: Object.keys(filters).length > 0 ? filters : undefined,
        user_location: wireLocation(tool.user_location),
      });
    }
    case "web_fetch":
      // Refused pre-flight (spec §2.5 step 5): OpenAI has no such tool.
      throw LlmClientError.capabilityUnsupported("web_fetch");
    case "code_execution":
      return { type: "code_interpreter", container: tool.container ?? { type: "auto" } };
    case "file_search":
      return setOptions({
        type: "file_search",
        vector_store_ids: tool.stores,
        max_num_results: tool.max_results,
        filters: tool.filter,
      });
    case "tool_search":
      return { type: "tool_search" };
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

function parseAnnotation(annotation: Record<string, unknown>): Citation | undefined {
  switch (annotation["type"]) {
    case "url_citation":
      return urlCitation(annotation);
    case "file_citation":
      return fileCitation(annotation, {});
    case "container_file_citation":
      return fileCitation(annotation, {
        container_id: asNonEmptyString(annotation["container_id"]),
        start: nonNegIntField(annotation, "start_index"),
        end: nonNegIntField(annotation, "end_index"),
      });
    default:
      return undefined;
  }
}

/** A file OpenAI names by its id, or `undefined` without one. */
function fileCitation(
  annotation: Record<string, unknown>,
  fields: Parameters<typeof citation>[0],
): Citation | undefined {
  const file_id = asNonEmptyString(annotation["file_id"]);
  return file_id === undefined
    ? undefined
    : citation({ ...fields, file_id, title: asNonEmptyString(annotation["filename"]) });
}

/** What OpenAI adds to its answer only when asked: what the tool found. */
function includeOf(tool: ProviderTool): string[] {
  switch (tool.kind) {
    case "code_execution":
      return ["code_interpreter_call.outputs"];
    case "file_search":
      return ["file_search_call.results"];
    case "web_search":
    case "web_fetch":
    case "mcp":
    case "tool_search":
      return [];
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

/** An image or a document as one content part. */
function mediaPart(block: MediaBlock): Record<string, unknown> {
  if (block.kind === "image") {
    return { type: "input_image", image_url: mediaUrl(block.source) };
  }
  // The API refuses a filename next to `file_url`, and file data without one.
  return block.source.kind === "url"
    ? { type: "input_file", file_url: block.source.url }
    : {
        type: "input_file",
        filename: block.filename ?? DEFAULT_DOCUMENT_NAME,
        file_data: mediaUrl(block.source),
      };
}

/** Collects the input items of one message, with its text and media in the message item that is still open. */
class MessageItems {
  readonly #role: Role;
  readonly #items: unknown[] = [];
  #parts: unknown[] = [];
  #phase: string | undefined;

  constructor(role: Role) {
    this.#role = role;
  }

  /** Adds a text to the open message item, or to a new one when the phase changes. */
  addText(block: Extract<ContentBlock, { kind: "text" }>): void {
    const isAnswer = this.#role === "assistant";
    // OpenAI asks for the phase of every assistant message back (spec §7).
    const phase = isAnswer ? block.phase : undefined;
    if (phase !== this.#phase) {
      this.#endMessage();
      this.#phase = phase;
    }
    this.addPart({ type: isAnswer ? "output_text" : "input_text", text: block.text });
  }

  /** Adds a part to the open message item. */
  addPart(part: Record<string, unknown>): void {
    this.#parts.push(part);
  }

  /** Adds an item of its own after the open message item. */
  addItem(item: Record<string, unknown>): void {
    this.#endMessage();
    this.#items.push(item);
  }

  /** The items, the open message item too. */
  finish(): unknown[] {
    this.#endMessage();
    return this.#items;
  }

  #endMessage(): void {
    if (this.#parts.length > 0) {
      this.#items.push({
        type: "message",
        role: this.#role,
        content: this.#parts,
        ...(this.#phase !== undefined ? { phase: this.#phase } : {}),
      });
      this.#parts = [];
    }
  }
}

/**
 * The input items of one message: its text and media as message items, split
 * where a call, a result, reasoning or a provider's tool item comes between them.
 */
function messageItems(
  role: Role,
  content: readonly ContentBlock[],
  toolsets: ReadonlyMap<string, string>,
): unknown[] {
  const items = new MessageItems(role);
  for (const block of content) {
    switch (block.kind) {
      case "text":
        // Only Gemini reads a signature, and without a text nothing else is there.
        if (block.text !== "" || block.signature === undefined) {
          items.addText(block);
        }
        break;
      case "image":
      case "document":
        items.addPart(mediaPart(block));
        break;
      case "tool_use":
        items.addItem(callItem(block));
        break;
      case "tool_result":
        items.addItem(callOutputItem(block, toolsets));
        break;
      case "thinking": {
        const item = reasoningItem(block);
        if (item !== undefined) {
          items.addItem(item);
        }
        break;
      }
      case "redacted_thinking":
        break;
      case "provider_tool":
        if (block.provider === "openai") {
          items.addItem(block.data);
        }
        break;
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return items.finish();
}

/** A tool call as a `computer_call` item, or as a `function_call` item. */
function callItem(block: Extract<ContentBlock, { kind: "tool_use" }>): Record<string, unknown> {
  if (block.toolset === OPENAI_COMPUTER_CALL) {
    return { ...block.input, type: OPENAI_COMPUTER_CALL, call_id: block.id };
  }
  return {
    type: "function_call",
    call_id: block.id,
    name: block.name,
    arguments: jsonInString(block.input),
    // OpenAI refuses a loaded tool's call without its namespace (spec §7).
    ...(block.namespace !== undefined ? { namespace: block.namespace } : {}),
  };
}

/** A tool result as the output item of the call it answers: a computer call's or a function call's. */
function callOutputItem(
  block: Extract<ContentBlock, { kind: "tool_result" }>,
  toolsets: ReadonlyMap<string, string>,
): Record<string, unknown> {
  if (toolsets.get(block.tool_use_id) === OPENAI_COMPUTER_CALL) {
    return {
      ...block.data,
      type: "computer_call_output",
      call_id: block.tool_use_id,
      output: computerScreenshot(block.media ?? []),
    };
  }
  return {
    ...block.data,
    type: "function_call_output",
    call_id: block.tool_use_id,
    output: toolResultOutput(block, "input_text", mediaPart),
  };
}

/** A thinking block as a `reasoning` item, or `undefined` when it has neither text nor an encrypted value or is another provider's. */
function reasoningItem(
  block: Extract<ContentBlock, { kind: "thinking" }>,
): Record<string, unknown> | undefined {
  const isForeign = block.provider !== undefined && block.provider !== "openai";
  if (isForeign || (block.text.length === 0 && block.encrypted === undefined)) {
    return undefined;
  }
  const item: Record<string, unknown> = {
    type: "reasoning",
    summary: block.text.length > 0 ? [{ type: "summary_text", text: block.text }] : [],
  };
  if (block.encrypted !== undefined) {
    item["encrypted_content"] = block.encrypted;
  }
  return item;
}

/** The `tools` of a Responses request: the caller's functions, OpenAI's own tools, then computer use. */
function responsesTools(request: LlmRequest, providerTools: readonly ProviderTool[]): unknown[] {
  return [
    ...request.tools.map((t) => ({
      type: "function",
      name: t.name,
      description: t.description,
      parameters: t.input_schema,
      strict: t.strict ?? isStrictConformant(t.input_schema),
      ...(t.defer_loading === true ? { defer_loading: true } : {}),
    })),
    ...providerTools.flatMap(wireProviderTool),
    ...(request.computer_use !== undefined ? [{ type: "computer" }] : []),
  ];
}

/** The `tool_choice` value of a Responses request. */
function responsesToolChoice(tc: ToolChoice): unknown {
  switch (tc.kind) {
    case "auto":
      return "auto";
    case "none":
      return "none";
    case "required":
      return "required";
    case "tool":
      return { type: "function", name: tc.name };
    default:
      return assertNever(tc, "unhandled ToolChoice");
  }
}

function buildResponsesBody(request: LlmRequest, stream: boolean): Record<string, unknown> {
  const { opening, conversation } = splitOpeningSystem(request.messages);
  const instructions = opening[0];
  // `instructions` takes one text: every further opening message starts the input.
  const further = request.messages.slice(1, Math.max(1, opening.length));
  const toolsets = toolsetsById(request.messages);
  const inputItems = [...further, ...conversation].flatMap((msg) => messageItems(msg.role, msg.content, toolsets));

  const body: Record<string, unknown> = {
    model: request.model,
    input: inputItems,
    max_output_tokens: request.max_tokens,
    store: false,
    stream,
  };

  if (instructions !== undefined) {
    body["instructions"] = instructions;
  }

  const providerTools = request.provider_tools ?? [];
  if (request.tools.length > 0 || providerTools.length > 0 || request.computer_use !== undefined) {
    body["tools"] = responsesTools(request, providerTools);
  }
  for (const tool of providerTools) {
    // OpenAI limits the calls of all its tools together; pre-flight keeps search the only one.
    if (tool.kind === "web_search" && tool.max_uses !== undefined) {
      body["max_tool_calls"] = tool.max_uses;
    }
  }
  const include = providerTools.flatMap(includeOf);
  if (include.length > 0) {
    body["include"] = include;
  }

  if (request.tool_choice !== undefined) {
    body["tool_choice"] = responsesToolChoice(request.tool_choice);
  }

  switch (request.response_format.kind) {
    case "auto":
      break;
    case "json_schema":
      body["text"] = {
        format: {
          type: "json_schema",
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
  if (request.reasoning !== undefined) {
    body["reasoning"] = { effort: request.reasoning };
  }

  return withOptions(body, request);
}

/** The counts of a response object. */
function readCounts(response: Record<string, unknown>): TokenUsage | undefined {
  return usageCounts(asRecord(response["usage"]));
}

const USAGE: UsageForm = {
  counts: usageCounts,
  named: new Map([
    ["input_tokens", []],
    ["output_tokens", []],
    ["input_tokens_details", ["cached_tokens", "cache_write_tokens"]],
  ]),
};

function usageCounts(counts: Record<string, unknown> | undefined): TokenUsage | undefined {
  const details = asRecord(counts?.["input_tokens_details"]);
  return reportedUsage({
    input_tokens: nonNegIntField(counts, "input_tokens"),
    // OpenAI's output_tokens already include reasoning_tokens: never add them.
    output_tokens: nonNegIntField(counts, "output_tokens"),
    cached_tokens: nonNegIntField(details, "cached_tokens"),
    cache_write_tokens: nonNegIntField(details, "cache_write_tokens"),
  });
}

/**
 * The error of an OpenAI error object after a `2xx` head: the `error` of an answer or of a failed response, or a
 * stream's `error` event.
 */
function errorObject(error: Record<string, unknown>, model: string): LlmClientError {
  return errorAfterHead("openai", error, (resp) => openAiDialectError(resp, model));
}

/** A failed response is the error it names, never an answer (spec §7). */
function failedResponseError(response: Record<string, unknown>, model: string): LlmClientError {
  const error = asRecord(response["error"]);
  return error !== undefined
    ? errorObject(error, model)
    : LlmClientError.transient(undefined, "response.failed");
}

function mapIncompleteReason(reason: string | undefined): FinishReason {
  if (reason === "max_output_tokens") {
    return { kind: "max_tokens" };
  }
  if (reason === "content_filter") {
    return { kind: "filtered", reason: { kind: "safety" } };
  }
  if (reason !== undefined && reason.length > 0) {
    return { kind: "filtered", reason: { kind: "other", reason } };
  }
  return { kind: "max_tokens" };
}

/** The name of a computer call, which has none on the wire. */
const COMPUTER = "computer";

/** The id of a call's item: its `call_id`, else its `id`, else a minted one (spec §7). */
function callId(item: Record<string, unknown>): string {
  return (
    asNonEmptyString(item["call_id"]) ??
    asNonEmptyString(item["id"]) ??
    `openai-call:${randomUUID()}`
  );
}

/** What a `computer_call` item asks for, or `undefined` when it was cut off. */
function computerInput(item: Record<string, unknown>): JsonObject | undefined {
  if (item["status"] === "incomplete") {
    return undefined;
  }
  const checks = item["pending_safety_checks"] ?? undefined;
  return {
    // OpenAI sends a finished call without actions at times, and refuses it back without the list.
    actions: (item["actions"] ?? []) as JsonValue,
    ...(checks !== undefined ? { pending_safety_checks: checks as JsonValue } : {}),
  };
}

/** The answer to a computer call; pre-flight has checked that it is one image. */
function computerScreenshot(media: readonly MediaBlock[]): Record<string, unknown> {
  const [screenshot] = media;
  if (screenshot === undefined) {
    throw LlmClientError.internal("the result of a computer call is not one image");
  }
  return { type: "computer_screenshot", image_url: mediaUrl(screenshot.source) };
}

/** A response's output items read in order, one method per item type; an item of another type is kept whole. */
class ResponsesOutput {
  readonly content: ContentBlock[] = [];
  sawRefusal = false;
  sawToolCall = false;
  // A function_call cut off (incomplete, or arguments not an object): the stream leaves it open.
  sawCutCall = false;

  add(rawItem: unknown): void {
    const [item, type] = typedEntry(rawItem, "an OpenAI output item");
    switch (type) {
      case "message":
        this.#message(item);
        break;
      case "reasoning":
        this.#reasoning(item);
        break;
      case "function_call":
        this.#functionCall(item);
        break;
      case OPENAI_COMPUTER_CALL:
        this.#computerCall(item);
        break;
      case "refusal":
        this.#refusal(item);
        break;
      // Every other item is kept whole, whatever its type is (spec §7).
      default:
        this.content.push(providerToolBlock("openai", item));
    }
  }

  /**
   * A `message` item: its output text with citations, and its refusals. A part of another type cannot go
   * back on its own, so it fails the call (spec §7).
   */
  #message(item: Record<string, unknown>): void {
    const parts = item["content"];
    if (!Array.isArray(parts)) {
      return;
    }
    const phase = asNonEmptyString(item["phase"]);
    for (const rawPart of parts) {
      const [p, type] = typedEntry(rawPart, "a part of an OpenAI message");
      if (type === "output_text") {
        const t = asString(p["text"]);
        if (t === undefined) {
          throw LlmClientError.parse("an OpenAI output_text part has no string text");
        }
        if (t !== "") {
          this.content.push(citedText(t, citationsIn(p["annotations"], parseAnnotation), phase));
        }
      } else if (type === "refusal") {
        this.#refusal(p, phase);
      } else {
        throw LlmClientError.parse(
          `an OpenAI message has a part of type ${type}, which the client does not know`,
        );
      }
    }
  }

  /** A refusal, as an item or a message part: its text, and the answer counts as refused. */
  #refusal(obj: Record<string, unknown>, phase?: string): void {
    this.sawRefusal = true;
    const t = asNonEmptyString(obj["refusal"]);
    if (t !== undefined) {
      this.content.push(citedText(t, [], phase));
    }
  }

  /**
   * A `reasoning` item: its text, which is its `content`, or its `summary` when that has none
   * (spec §7), and its encrypted value.
   */
  #reasoning(item: Record<string, unknown>): void {
    const text = joinedParts(item["content"]) || joinedParts(item["summary"]);
    const encrypted = asNonEmptyString(item["encrypted_content"]);
    if (text.length > 0 || encrypted !== undefined) {
      this.content.push({
        kind: "thinking",
        text,
        ...(encrypted !== undefined ? { encrypted, provider: "openai" } : {}),
      });
    }
  }

  /** A `function_call` item, unless it was cut off. */
  #functionCall(item: Record<string, unknown>): void {
    // A cut-off call can only be the last one: the stream fails a later start as
    // overlapping_tool_use_start (spec §7).
    if (this.sawCutCall) {
      throw LlmClientError.parse("OpenAI function_call item after a cut-off function_call");
    }
    const id = callId(item);
    const name = asString(item["name"]) ?? "";
    const argsStr = toolArguments(item["arguments"]);
    const input = toolArgsObject(argsStr);
    if (asString(item["status"]) === "incomplete" || input === undefined) {
      this.sawCutCall = true;
      return;
    }
    this.sawToolCall = true;
    const namespace = asNonEmptyString(item["namespace"]);
    this.content.push({
      kind: "tool_use",
      id,
      name,
      input,
      ...(namespace !== undefined ? { namespace } : {}),
    });
  }

  /** A `computer_call` item, unless it was cut off. */
  #computerCall(item: Record<string, unknown>): void {
    if (this.sawCutCall) {
      throw LlmClientError.parse("OpenAI computer_call item after a cut-off call");
    }
    const input = computerInput(item);
    if (input === undefined) {
      this.sawCutCall = true;
      return;
    }
    this.sawToolCall = true;
    this.content.push({
      kind: "tool_use",
      id: callId(item),
      name: COMPUTER,
      input,
      toolset: OPENAI_COMPUTER_CALL,
    });
  }
}

/**
 * Refuses a cut-off call under a finish reason that cannot leave one, as the aggregator does with a
 * call still open: dropped under max_tokens or filtered, refused otherwise, since a completed
 * response with a cut-off call contradicts itself (spec §7).
 */
function checkCutCall(finishReason: FinishReason): void {
  switch (finishReason.kind) {
    case "max_tokens":
    case "filtered":
      break;
    case "end_turn":
    case "tool_use":
    case "stop_sequence":
    case "paused":
    case "malformed_output":
      throw LlmClientError.parse("OpenAI function_call cut off in a completed response");
    default:
      assertNever(finishReason, "unhandled FinishReason");
  }
}

/** Refuses a response that has not ended, such as a queued or a cancelled one; one without a status has (spec §7). */
function checkEnded(status: string | undefined): void {
  if (status && status !== "completed" && status !== "incomplete") {
    throw LlmClientError.parse(`the Responses answer is not final: its status is ${status}`);
  }
}

function parseResponsesBody(root: Record<string, unknown>, fallbackModel: string): LlmResponse {
  const respStatus = asString(root["status"]);
  if (respStatus === "failed") {
    throw failedResponseError(root, fallbackModel);
  }
  const error = asRecord(root["error"]);
  if (error !== undefined) {
    throw errorObject(error, fallbackModel);
  }
  checkEnded(respStatus);

  const output = new ResponsesOutput();
  const outputs = root["output"];
  if (!Array.isArray(outputs)) {
    throw noAnswer("Responses", "output");
  }
  for (const rawItem of outputs) {
    output.add(rawItem);
  }

  let finishReason: FinishReason;
  if (output.sawRefusal) {
    finishReason = { kind: "filtered", reason: { kind: "safety" } };
  } else if (respStatus === "incomplete") {
    const details = asRecord(root["incomplete_details"]);
    finishReason = mapIncompleteReason(asString(details?.["reason"]));
  } else if (output.sawToolCall) {
    finishReason = { kind: "tool_use" };
  } else {
    finishReason = { kind: "end_turn" };
  }
  if (output.sawCutCall) {
    checkCutCall(finishReason);
  }

  const modelId = asNonEmptyString(root["model"]) ?? fallbackModel;

  return {
    content: output.content,
    finish_reason: finishReason,
    ...defined("usage", readUsageObject(USAGE, root["usage"])),
    model_id: modelId,
    ...defined("service_tier", asNonEmptyString(root["service_tier"])),
  };
}

/** Tool arguments parsed as the aggregator parses them: empty or `null` is `{}`; undefined if not a JSON object. */
function toolArgsObject(raw: string): JsonObject | undefined {
  if (raw === "") {
    return {};
  }
  try {
    const parsed = parseJson(raw) ?? {};
    return isPlainObject(parsed) ? (parsed as JsonObject) : undefined;
  } catch {
    return undefined;
  }
}

/** The output and content index of the part an event is about. */
function partKey(event: Record<string, unknown>): string {
  const index = (name: string): number => nonNegIntField(event, name) ?? 0;
  return `${index("output_index")}/${index("content_index")}`;
}

/** The start of a `function_call` item's tool call. */
function functionCallStart(item: Record<string, unknown>): StreamingChunk {
  const namespace = asNonEmptyString(item["namespace"]);
  return {
    kind: "tool_use_start",
    id: callId(item),
    name: asString(item["name"]) ?? "",
    ...(namespace !== undefined ? { namespace } : {}),
  };
}

/** The parts of a `reasoning` item's text, joined with a line break. */
function joinedParts(parts: unknown): string {
  return Array.isArray(parts)
    ? parts
        .map((part) => asString(asRecord(part)?.["text"]))
        .filter((text) => text !== undefined)
        .join("\n")
    : "";
}

/** The two forms of a `reasoning` item's text: the model's own, and a summary of it. */
type ThinkingForm = "content" | "summary";

class ResponsesStreamTranslator implements Translator<StreamingChunk> {
  readonly #model: string;
  /** The counts of the event that ended the answer. */
  #usage: TokenUsage | undefined;
  readonly #openItems = new Map<number, { kind: string; args: string; phase: string | undefined }>();
  /** The output indexes of the open items whose text came in deltas. */
  readonly #streamed = new Set<number>();
  /** The form of each open `reasoning` item's first delta, by output index: the other is not read. */
  readonly #thinkingForms = new Map<number, ThinkingForm>();
  /**
   * How many line breaks between the parts of a reasoning text are held back, by output index: they go before the
   * next delta of the item, and are dropped when no delta came (spec §7).
   */
  readonly #heldBreaks = new Map<number, number>();
  #sawRefusal = false;
  #sawToolCall = false;
  readonly #blocks = new StreamBlocks();

  constructor(model: string) {
    this.#model = model;
  }

  usage(): TokenUsage | undefined {
    return this.#usage;
  }

  translate(ev: SseEvent): StreamingChunk[] {
    const data = ev.data.trim();
    // OpenRouter ends a stream with `[DONE]`, after the event that ends the answer (spec §7).
    if (data.length === 0 || data === "[DONE]") {
      return [];
    }
    const root = eventObject(data, "Responses");
    refuseUpstreamError("openai", root["error"], (resp) => openAiDialectError(resp, this.#model));

    const eventName = ev.event ?? asString(root["type"]);
    if (eventName === undefined) {
      return [];
    }

    const chunks: StreamingChunk[] = [];
    switch (eventName) {
      case "response.created":
        this.#modelId(asRecord(root["response"]), chunks);
        break;
      case "response.output_item.added":
        this.#outputItemAdded(root, chunks);
        break;
      case "response.output_item.done":
        this.#outputItemDone(root, chunks);
        break;
      case "response.output_text.delta":
        this.#textDelta(root, chunks);
        break;
      case "response.output_text.annotation.added":
        this.#annotationAdded(root, chunks);
        break;
      case "response.refusal.delta":
        this.#sawRefusal = true;
        this.#textDelta(root, chunks);
        break;
      case "response.function_call_arguments.delta":
        this.#argumentsDelta(root, chunks);
        break;
      case "response.function_call_arguments.done":
        this.#argumentsDone(root, chunks);
        break;
      case "response.content_part.added":
        if (asRecord(root["part"])?.["type"] === "reasoning_text") {
          this.#thinkingPart(root, "content_index", "content");
        }
        break;
      case "response.reasoning_text.delta":
        this.#thinkingDelta(root, "content", chunks);
        break;
      case "response.reasoning_summary_part.added":
        this.#thinkingPart(root, "summary_index", "summary");
        break;
      case "response.reasoning_summary_text.delta":
        this.#thinkingDelta(root, "summary", chunks);
        break;
      case "response.completed":
      case "response.incomplete":
      case "response.failed":
        this.#responseEnded(eventName, root, chunks);
        break;
      case "error": {
        // The event is the error object, and its own type is no error type.
        const { type: _event, ...stated } = root;
        throw errorObject(stated, this.#model);
      }
      default:
        break;
    }

    this.#blocks.after(chunks, nonNegIntField(root, "output_index") ?? 0);
    return chunks;
  }

  /** The model a response names, when it names one. */
  #modelId(resp: Record<string, unknown> | undefined, chunks: StreamingChunk[]): void {
    const m = asNonEmptyString(resp?.["model"]);
    if (m !== undefined) {
      chunks.push({ kind: "model_id", model: m });
    }
  }

  /** `response.output_item.added`: a function call starts; every item is held open by its index. */
  #outputItemAdded(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(root, "output_index") ?? 0;
    const item = asRecord(root["item"]);
    if (item === undefined) {
      return;
    }
    const ty = asString(item["type"]) ?? "";
    if (ty === "function_call") {
      toolArguments(item["arguments"]);
      chunks.push(functionCallStart(item));
    }
    this.#openItems.set(idx, { kind: ty, args: "", phase: asNonEmptyString(item["phase"]) });
  }

  /**
   * `response.output_item.done`: an output item ends, whole, by its type. What no delta brought is read
   * from it, also when no `added` came before it (spec §7).
   */
  #outputItemDone(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(root, "output_index") ?? 0;
    const open = this.#openItems.get(idx);
    this.#openItems.delete(idx);
    const isStreamed = this.#streamed.delete(idx);
    this.#thinkingForms.delete(idx);
    if (isStreamed) {
      this.#sendBreaks(idx, chunks);
    }
    this.#heldBreaks.delete(idx);
    const item = jsonEntry(root["item"], "an OpenAI output item");
    const kind = asNonEmptyString(open?.kind) ?? asString(item["type"]);
    switch (kind) {
      case "function_call":
        this.#functionCallDone(item, open?.args, chunks);
        break;
      case OPENAI_COMPUTER_CALL:
        this.#computerCallDone(item, chunks);
        break;
      case "message":
      case "refusal":
      case "reasoning":
        this.#contentDone(idx, { ...item, type: kind }, isStreamed, chunks);
        break;
      // Every other item is kept whole, whatever its type is (spec §7).
      default:
        chunks.push(providerToolBlock("openai", typedEntry(item, "an OpenAI output item")[0]));
    }
  }

  /**
   * A finished function call, with the arguments of its item when no delta brought any. An incomplete or
   * cut-off call stays open: the aggregator discards it under max_tokens or filtered and fails closed
   * otherwise (spec §7).
   */
  #functionCallDone(
    item: Record<string, unknown>,
    streamed: string | undefined,
    chunks: StreamingChunk[],
  ): void {
    const whole = toolArguments(item["arguments"]);
    if (streamed === undefined) {
      chunks.push(functionCallStart(item));
    }
    if (!streamed && whole !== "") {
      chunks.push({ kind: "tool_use_delta", partial_args: whole });
    }
    if (item["status"] !== "incomplete" && toolArgsObject(streamed || whole) !== undefined) {
      this.#sawToolCall = true;
      chunks.push({ kind: "tool_use_stop" });
    }
  }

  /** A finished `message`, `refusal` or `reasoning` item: its text when no delta came, and its encrypted value. */
  #contentDone(
    idx: number,
    item: Record<string, unknown>,
    isStreamed: boolean,
    chunks: StreamingChunk[],
  ): void {
    const whole = new ResponsesOutput();
    whole.add(item);
    this.#sawRefusal ||= whole.sawRefusal;
    for (const [part, block] of whole.content.entries()) {
      if (block.kind === "text" && !isStreamed) {
        this.#blocks.push(chunks, `${idx}/${part}`, block.text, block.phase);
        for (const found of block.citations ?? []) {
          chunks.push({ kind: "citation", citation: found });
        }
      } else if (block.kind === "thinking") {
        if (block.text !== "" && !isStreamed) {
          chunks.push({ kind: "thinking_delta", text: block.text });
        }
        if (block.encrypted !== undefined) {
          chunks.push({ kind: "thinking_encrypted", provider: "openai", encrypted: block.encrypted });
        }
      }
    }
  }

  /** A finished computer call: its start, then what it asks for and its end, unless it was cut off. */
  #computerCallDone(item: Record<string, unknown>, chunks: StreamingChunk[]): void {
    chunks.push({
      kind: "tool_use_start",
      id: callId(item),
      name: COMPUTER,
      toolset: OPENAI_COMPUTER_CALL,
    });
    const input = computerInput(item);
    if (input !== undefined) {
      this.#sawToolCall = true;
      chunks.push(
        { kind: "tool_use_delta", partial_args: answerInString(input) },
        { kind: "tool_use_stop" },
      );
    }
  }

  /** A piece of output text or of a refusal, into the text block of its part. */
  #textDelta(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const delta = asNonEmptyString(root["delta"]);
    if (delta !== undefined) {
      this.#streamed.add(nonNegIntField(root, "output_index") ?? 0);
      const phase = this.#openItems.get(nonNegIntField(root, "output_index") ?? 0)?.phase;
      this.#blocks.push(chunks, partKey(root), delta, phase);
    }
  }

  /** `response.output_text.annotation.added`: a citation of the text block still open for its part. */
  #annotationAdded(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    if (!this.#blocks.isOpen(partKey(root))) {
      return;
    }
    for (const found of citationsIn([root["annotation"]], parseAnnotation)) {
      chunks.push({ kind: "citation", citation: found });
    }
  }

  /** `response.function_call_arguments.delta`: a piece of a function call's arguments. */
  #argumentsDelta(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const delta = toolArguments(root["delta"]);
    if (delta !== "") {
      this.#openCall(root).args += delta;
      chunks.push({ kind: "tool_use_delta", partial_args: delta });
    }
  }

  /** `response.function_call_arguments.done`: the whole arguments, sent when no delta was. */
  #argumentsDone(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const whole = toolArguments(root["arguments"]);
    if (whole === "") {
      return;
    }
    const open = this.#openCall(root);
    if (open.args === "") {
      open.args = whole;
      chunks.push({ kind: "tool_use_delta", partial_args: whole });
    }
  }

  /** The open function call an event is about. */
  #openCall(root: Record<string, unknown>): { args: string } {
    const open = this.#openItems.get(nonNegIntField(root, "output_index") ?? 0);
    if (open?.kind !== "function_call") {
      throw noOpenCall();
    }
    return open;
  }

  /**
   * The next part of a reasoning text begins. Unary joins the parts with a line break; so does the
   * stream (spec §7).
   */
  #thinkingPart(root: Record<string, unknown>, index: string, form: ThinkingForm): void {
    const idx = nonNegIntField(root, "output_index") ?? 0;
    if ((this.#thinkingForms.get(idx) ?? form) === form && (nonNegIntField(root, index) ?? 0) > 0) {
      this.#heldBreaks.set(idx, (this.#heldBreaks.get(idx) ?? 0) + 1);
    }
  }

  /** A piece of a reasoning text. */
  #thinkingDelta(root: Record<string, unknown>, form: ThinkingForm, chunks: StreamingChunk[]): void {
    const delta = asNonEmptyString(root["delta"]);
    const idx = nonNegIntField(root, "output_index") ?? 0;
    if (delta !== undefined && (this.#thinkingForms.get(idx) ?? form) === form) {
      this.#thinkingForms.set(idx, form);
      this.#streamed.add(idx);
      this.#sendBreaks(idx, chunks);
      chunks.push({ kind: "thinking_delta", text: delta });
    }
  }

  /** Sends the line breaks held back for an item. */
  #sendBreaks(idx: number, chunks: StreamingChunk[]): void {
    for (let held = this.#heldBreaks.get(idx) ?? 0; held > 0; held--) {
      chunks.push({ kind: "thinking_delta", text: "\n" });
    }
    this.#heldBreaks.delete(idx);
  }

  /**
   * `response.completed`, `response.incomplete` or `response.failed`: a failed response is its
   * error; any other ends the answer with its model, finish reason and usage.
   */
  #responseEnded(eventName: string, root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const resp = asRecord(root["response"]) ?? root;
    this.#usage = readCounts(resp);
    const status = asString(resp["status"]) ?? "";
    if (status === "failed" || eventName === "response.failed") {
      throw failedResponseError(resp, this.#model);
    }
    checkEnded(status);
    this.#modelId(resp, chunks);
    const incomplete = status === "incomplete" || eventName === "response.incomplete";
    let finishReason: FinishReason;
    if (this.#sawRefusal) {
      finishReason = { kind: "filtered", reason: { kind: "safety" } };
    } else if (incomplete) {
      const details = asRecord(resp["incomplete_details"]);
      finishReason = mapIncompleteReason(asString(details?.["reason"]));
    } else if (this.#sawToolCall) {
      finishReason = { kind: "tool_use" };
    } else {
      finishReason = { kind: "end_turn" };
    }
    chunks.push({
      kind: "message_delta",
      finish_reason: finishReason,
      ...defined("usage", readUsageObject(USAGE, resp["usage"])),
      ...defined("service_tier", asNonEmptyString(resp["service_tier"])),
    });
  }
}

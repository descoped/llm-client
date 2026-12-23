import {
  cloneCredential,
  exposeCredential,
  type ProviderAuthMode,
  type ProviderCredential,
} from "../credential.js";
import { CallSpec, classifyGenericStatus, HttpEgress, type ErrorResponse } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  MAX_MODEL_LIST_PAGES,
  refuseCancelledOrClosed,
  resolveClientOptions,
  toolsetsById,
  type ChunkStream,
  type ClientOptions,
  type Chat,
  type Provider,
} from "../provider.js";
import type { SseEvent } from "../sse.js";
import {
  isPlainObject,
  citedText,
  type Citation,
  type ComputerUse,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModelInfo,
  type ChatCapability,
  type Message,
  type ProviderTool,
  type ReasoningEffort,
  type ResponseFormat,
  type Role,
  type SafetyCategory,
  type StreamingChunk,
  type TokenUsage,
  type ToolChoice,
  parseWireJson,
  type MediaBlock,
  type MediaSource,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  asString,
  citation,
  citationsIn,
  decodeUtf8Lossy,
  encodeQueryValue,
  extractSingleSystemText,
  jsonBody,
  nonNegIntField,
  parseVendorBody,
  eventObject,
  jsonAnswer,
  noOpenCall,
  noAnswer,
  NO_ERROR_MESSAGE,
  mcpToken,
  providerToolBlock,
  publishedFacts,
  rateLimitReason,
  setOptions,
  sumTokenCounts,
  StreamBlocks,
  wireLocation,
  textAndMedia,
  jsonInString,
  toolArguments,
  mergeCounts,
  typedEntry,
} from "./shared.js";
import { chatCapabilities, HttpChat } from "./chat.js";
import { withOptions } from "./provider_options.js";

const utf8Encoder = new TextEncoder();

export const ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com";
export const ANTHROPIC_VERSION = "2026-10-21";
export const ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20";
/** The beta of Anthropic's MCP connector, sent when a request has MCP servers (spec §7). */
export const ANTHROPIC_MCP_BETA = "mcp-client-2026-11-21";

const DEFAULT_ANTHROPIC_CAPABILITIES: readonly ChatCapability[] = [
  "streaming",
  "tool_use",
  "structured_outputs",
  "prompt_caching",
  "web_search",
  "web_fetch",
  "code_execution",
  "mcp",
  "tool_search",
  "computer_use",
];

export class AnthropicProvider implements Provider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential;
  readonly #authMode: ProviderAuthMode;
  readonly #egress: HttpEgress;
  readonly chat: Chat;
  #closed = false;

  constructor(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ) {
    if (profile.kind !== "anthropic") {
      throw LlmClientError.configuration("AnthropicProvider requires ProviderKind 'anthropic'");
    }
    if (credential === null || credential === undefined) {
      throw LlmClientError.configuration("anthropic provider requires a credential");
    }
    if (credential.isClosed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    const authMode = credential.authMode();
    const credKind = credential.kind;
    switch (credKind) {
      case "api_key":
      case "oauth_bearer":
        break;
      case "gcp_adc":
        throw LlmClientError.configuration(
          `anthropic provider rejects credential auth mode '${authMode}'`,
        );
      default:
        assertNever(credKind, "unhandled ProviderCredentialKind");
    }

    const resolved = resolveClientOptions(options);
    // The egress refuses an observer; build it before the secret is copied, so a refusal leaves no copy.
    this.#egress = new HttpEgress(resolved, profile, () => this.#credential);
    this.#profile = profile;
    this.#credential = cloneCredential(credential);
    this.#authMode = authMode;
    this.chat = new HttpChat({
      kind: "anthropic",
      authMode,
      capabilities: chatCapabilities(resolved, DEFAULT_ANTHROPIC_CAPABILITIES),
      minOutputTokens: 1,
      isClosed: () => this.#closed,
      send: (request, signal) => this.#send(request, signal),
      sendStream: (request, signal) => this.#sendStream(request, signal),
    });
  }

  name(): string {
    return this.#profile.id;
  }

  kind(): ProviderKind {
    return "anthropic";
  }

  authMode(): ProviderAuthMode {
    return this.#authMode;
  }

  /** One unary chat request, after the chat's pre-flight. */
  async #send(request: LlmRequest, signal: AbortSignal | undefined): Promise<LlmResponse> {
    const body = buildAnthropicBody(request, false);

    return this.#egress.unary(
      signal,
      CallSpec.dispatch(request),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(),
        method: "POST",
        headers: this.#buildHeaders(false, hasMcp(request)),
        body: jsonBody(body),
      }),
      (resp) => classifyAnthropicError(resp, request.model),
      (raw) => parseAnthropicBody(jsonAnswer(raw, "Anthropic"), request.model),
      (response) => response.usage,
    );
  }

  /** One streaming chat request, after the chat's pre-flight. */
  async #sendStream(request: LlmRequest, signal: AbortSignal | undefined): Promise<ChunkStream> {
    const body = buildAnthropicBody(request, true);

    const head = await this.#egress.stream(
      signal,
      CallSpec.dispatchStream(request),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(),
        method: "POST",
        headers: this.#buildHeaders(true, hasMcp(request)),
        body: jsonBody(body),
      }),
      (resp) => classifyAnthropicError(resp, request.model),
    );

    const initial: StreamingChunk[] = [{ kind: "model_id", model: request.model }];
    const translator = new AnthropicStreamTranslator(request.model);
    return this.#egress.createSseStream(head, initial, signal, (ev) => translator.translate(ev));
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    refuseCancelledOrClosed(signal, this.#closed);

    const models: ModelInfo[] = [];
    const seenCursors = new Set<string>();
    let afterId: string | undefined;
    const call = CallSpec.listModels();

    for (let page = 1; page <= MAX_MODEL_LIST_PAGES; page++) {
      const root = await this.#fetchModelsPage(signal, call, afterId);
      const items = root?.["data"];
      if (!Array.isArray(items)) {
        throw LlmClientError.parse("Anthropic models response missing 'data' array");
      }
      for (const item of items) {
        models.push(parseModelEntry(item));
      }

      const hasMore = root?.["has_more"] === true;
      if (!hasMore) {
        return models;
      }

      const nextCursor = nextPageCursor(root, seenCursors);
      if (page >= MAX_MODEL_LIST_PAGES) {
        throw LlmClientError.parse(
          `Anthropic models list exceeded maximum of ${MAX_MODEL_LIST_PAGES} pages`,
        );
      }
      afterId = nextCursor;
    }

    throw LlmClientError.parse(
      `Anthropic models list exceeded maximum of ${MAX_MODEL_LIST_PAGES} pages`,
    );
  }

  /** One page of `GET /v1/models`, from `afterId` on: the JSON root, `undefined` when it is not an object. */
  async #fetchModelsPage(
    signal: AbortSignal | undefined,
    call: CallSpec,
    afterId: string | undefined,
  ): Promise<Record<string, unknown> | undefined> {
    const val = await this.#egress.unary(
      signal,
      call,
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#modelsUrl(afterId),
        method: "GET",
        headers: this.#buildAuthAndVersionHeaders(false),
      }),
      (resp) => classifyAnthropicError(resp, ""),
      (raw) => parseVendorBody(raw, "Anthropic models"),
      () => undefined,
    );
    return asRecord(val);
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
    const base = this.#profile.baseUrl ?? ANTHROPIC_DEFAULT_BASE_URL;
    return `${base}/v1/messages`;
  }

  #modelsUrl(afterId?: string): string {
    const base = this.#profile.baseUrl ?? ANTHROPIC_DEFAULT_BASE_URL;
    if (afterId !== undefined) {
      return `${base}/v1/models?limit=1000&after_id=${encodeQueryValue(afterId)}`;
    }
    return `${base}/v1/models?limit=1000`;
  }

  #buildAuthAndVersionHeaders(mcp: boolean): Record<string, string> {
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    const headers: Record<string, string> = {
      "anthropic-version": ANTHROPIC_VERSION,
    };
    const betas: string[] = [];
    const exposed = exposeCredential(this.#credential);
    switch (exposed.kind) {
      case "api_key":
        headers["x-api-key"] = exposed.key;
        break;
      case "oauth_bearer":
        headers["authorization"] = `Bearer ${exposed.token}`;
        betas.push(ANTHROPIC_OAUTH_BETA);
        break;
      case "gcp_adc":
        throw LlmClientError.configuration("anthropic provider rejects gcp_adc credential");
      default:
        assertNever(exposed, "unhandled ExposedCredential");
    }
    if (mcp) {
      betas.push(ANTHROPIC_MCP_BETA);
    }
    if (betas.length > 0) {
      headers["anthropic-beta"] = betas.join(",");
    }
    return headers;
  }

  #buildHeaders(stream: boolean, mcp: boolean): Record<string, string> {
    const headers = this.#buildAuthAndVersionHeaders(mcp);
    headers["content-type"] = "application/json";
    if (stream) {
      headers["accept"] = "text/event-stream";
    }
    return headers;
  }
}

/** One entry of the models list, with only the facts Anthropic publishes (spec §7.1). */
function parseModelEntry(item: unknown): ModelInfo {
  const obj = asRecord(item);
  if (obj === undefined) {
    throw LlmClientError.parse("Anthropic models entry must be an object");
  }
  const id = asNonEmptyString(obj["id"]);
  if (id === undefined) {
    throw LlmClientError.parse("Anthropic models entry missing non-empty 'id'");
  }
  const displayName = asNonEmptyString(obj["display_name"]);
  return {
    id,
    ...publishedFacts({
      display_name: displayName,
      context_window: nonNegIntField(obj, "max_input_tokens"),
      max_output: nonNegIntField(obj, "max_tokens"),
      ...capabilityFacts(asRecord(obj["capabilities"])),
    }),
  };
}

/** The `last_id` that asks for the next page: present and not seen before, then held as seen. */
function nextPageCursor(root: Record<string, unknown> | undefined, seenCursors: Set<string>): string {
  const nextCursor = asNonEmptyString(root?.["last_id"]);
  if (nextCursor === undefined) {
    throw LlmClientError.parse(
      "Anthropic models response set has_more=true without non-empty last_id",
    );
  }
  if (seenCursors.has(nextCursor)) {
    throw LlmClientError.parse("Anthropic models list repeated last_id cursor");
  }
  seenCursors.add(nextCursor);
  return nextCursor;
}

/** An image or a document as one block. */
function mediaBlock(block: MediaBlock): Record<string, unknown> {
  return {
    type: block.kind,
    source: mediaSource(block.source),
    ...(block.kind === "document" && block.filename !== undefined ? { title: block.filename } : {}),
  };
}

function mediaSource(source: MediaSource): Record<string, unknown> {
  switch (source.kind) {
    case "base64":
      return { type: "base64", media_type: source.media_type, data: source.data };
    case "url":
      return { type: "url", url: source.url };
    default:
      return assertNever(source, "unhandled MediaSource");
  }
}

/** An answer with a provider tool can be the last message: Anthropic goes on with it (spec §7). */
function continuesPausedAnswer(message: Message): boolean {
  return (
    message.role === "assistant" &&
    message.content.some(
      (block) =>
        block.kind === "provider_tool" &&
        block.provider === "anthropic" &&
        isMessageBlock(block.data),
    )
  );
}

/** The `container` of an answer is no block of its message, so it is not sent back as one (spec §7). It has no `type`, which every block has. */
function isMessageBlock(data: JsonObject): boolean {
  return "type" in data;
}

/** The citations Anthropic gave, which it wants back with their text. */
function wireCitations(citations: readonly Citation[]): unknown[] {
  return citations
    .filter((c) => c.encrypted !== undefined)
    .map((c) => ({
      type: "web_search_result_location",
      cited_text: c.cited_text ?? "",
      url: c.url,
      title: c.title ?? null,
      encrypted_index: c.encrypted,
    }));
}

/** Whether the request has MCP servers, which take a beta header. */
function hasMcp(request: LlmRequest): boolean {
  return (request.provider_tools ?? []).some((tool) => tool.kind === "mcp");
}

/** One `mcp_toolset` per server; the servers themselves go to the top-level `mcp_servers`. */
function mcpToolsets(tool: Extract<ProviderTool, { kind: "mcp" }>): Record<string, unknown>[] {
  return tool.servers.map((server) => {
    const allowed = server.allowed_tools;
    const defaultConfig = {
      ...(allowed !== undefined ? { enabled: false } : {}),
      // The tools of `configs` take the default's `defer_loading` (spec §7).
      ...(server.defer_loading === true ? { defer_loading: true } : {}),
    };
    return {
      type: "mcp_toolset",
      mcp_server_name: server.name,
      ...(Object.keys(defaultConfig).length > 0 ? { default_config: defaultConfig } : {}),
      ...(allowed !== undefined
        ? { configs: Object.fromEntries(allowed.map((name) => [name, { enabled: true }])) }
        : {}),
    };
  });
}

/** The servers of `mcp_servers`, each with its token when it has one. */
function mcpServers(tool: Extract<ProviderTool, { kind: "mcp" }>): Record<string, unknown>[] {
  return tool.servers.map((server) =>
    setOptions({
      type: "url",
      url: server.url,
      name: server.name,
      authorization_token:
        server.authorization !== undefined ? mcpToken(server.authorization) : undefined,
    }),
  );
}

/** The entries of `tools` for one provider tool: one per MCP server, one for any other. */
function wireProviderTool(tool: ProviderTool): Record<string, unknown>[] {
  switch (tool.kind) {
    case "mcp":
      return mcpToolsets(tool);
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
    case "web_search":
      return setOptions({
        type: "web_search_20250305",
        name: "web_search",
        max_uses: tool.max_uses,
        allowed_domains: tool.allowed_domains,
        blocked_domains: tool.blocked_domains,
        user_location: wireLocation(tool.user_location),
      });
    case "web_fetch":
      return setOptions({
        type: "web_fetch_20250910",
        name: "web_fetch",
        max_uses: tool.max_uses,
        allowed_domains: tool.allowed_domains,
        blocked_domains: tool.blocked_domains,
        max_content_tokens: tool.max_content_tokens,
      });
    case "code_execution":
      return { type: "code_execution_20250825", name: "code_execution" };
    case "file_search":
      // Refused pre-flight (spec §2.5 step 5): Anthropic has no such tool.
      throw LlmClientError.capabilityUnsupported("file_search");
    case "tool_search":
      // The BM25 variant takes a query in words, as OpenAI's search does (spec §7).
      return { type: "tool_search_tool_bm25_20251119", name: "tool_search_tool_bm25" };
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

/** The toolset of a call as Anthropic's field; another provider's mark is left out. */
function toolsetName(toolset: string | undefined): { toolset_name?: string } {
  return toolset === "computer" || toolset === "browser" ? { toolset_name: toolset } : {};
}

function wireComputerUse(computerUse: ComputerUse): Record<string, unknown> {
  const excluded = computerUse.excluded_actions ?? [];
  const configs = Object.fromEntries(excluded.map((action) => [action, { enabled: false }]));
  const options = excluded.length > 0 ? { configs } : {};
  switch (computerUse.environment) {
    case "browser":
      return { type: "browser_toolset_20260801", ...options };
    case "desktop":
      return { type: "computer_toolset_20260801", ...options };
    case "mobile":
      // Refused pre-flight (spec §2.5 step 11).
      throw LlmClientError.configuration(
        "Anthropic's computer use has a desktop and a browser, no mobile",
      );
    default:
      return assertNever(computerUse.environment, "unhandled ComputerEnvironment");
  }
}

function buildAnthropicBody(request: LlmRequest, stream: boolean): Record<string, unknown> {
  const systemText = extractSingleSystemText(request.messages);
  const nonSystem = request.messages.filter((m) => m.role !== "system");
  const lastMsg = nonSystem.at(-1);
  if (lastMsg === undefined || (lastMsg.role !== "user" && !continuesPausedAnswer(lastMsg))) {
    throw LlmClientError.internal(
      "Anthropic conversation must end on a user turn or a paused answer",
    );
  }

  const toolsets = toolsetsById(request.messages);
  const body: Record<string, unknown> = {
    model: request.model,
    max_tokens: request.max_tokens,
    messages: nonSystem.map((msg) => wireMessage(msg, toolsets)),
  };
  if (systemText !== undefined) {
    body["system"] = systemText;
  }
  if (stream) {
    body["stream"] = true;
  }
  if (request.prompt_caching === true) {
    body["cache_control"] = { type: "ephemeral" };
  }
  const tools = wireTools(request);
  if (tools.length > 0) {
    body["tools"] = tools;
  }
  Object.assign(body, providerToolFields(request.provider_tools ?? []));
  if (request.tool_choice !== undefined) {
    body["tool_choice"] = wireToolChoice(request.tool_choice);
  }
  const reasoning = request.reasoning === undefined ? undefined : wireReasoning(request.reasoning);
  if (reasoning !== undefined) {
    body["thinking"] = reasoning.thinking;
  }
  const outputConfig = setOptions({
    format: outputFormat(request.response_format),
    effort: reasoning?.effort,
  });
  if (Object.keys(outputConfig).length > 0) {
    body["output_config"] = outputConfig;
  }

  return withOptions(body, request);
}

/** One message of `messages`, its blocks in order; a block Anthropic does not take back is left out. */
function wireMessage(msg: Message, toolsets: ReadonlyMap<string, string>): Record<string, unknown> {
  const role = wireRole(msg.role);
  const blocks: unknown[] = [];
  for (const block of msg.content) {
    const wire = wireContentBlock(role, block, toolsets);
    if (wire !== undefined) {
      blocks.push(wire);
    }
  }
  return { role, content: blocks };
}

function wireRole(role: Role): "user" | "assistant" {
  switch (role) {
    case "user":
      return "user";
    case "assistant":
      return "assistant";
    case "system":
      throw LlmClientError.internal("unexpected system message in non-system slice");
    default:
      return assertNever(role, "unhandled Role");
  }
}

/** The id of a call as Anthropic takes it: it refuses every character but these (spec §7). */
function wireId(id: string): string {
  return id.replaceAll(/[^a-zA-Z0-9_-]/gu, "_");
}

/** One content block as Anthropic's block, or `undefined` for one that only another provider reads or an answer's `container`. */
function wireContentBlock(
  role: "user" | "assistant",
  block: ContentBlock,
  toolsets: ReadonlyMap<string, string>,
): Record<string, unknown> | undefined {
  switch (block.kind) {
    case "text": {
      if (block.text === "" && block.signature !== undefined) {
        return undefined;
      }
      // Anthropic refuses citations in a user message (spec §7).
      const citations = role === "assistant" ? wireCitations(block.citations ?? []) : [];
      return {
        type: "text",
        text: block.text,
        ...(citations.length > 0 ? { citations } : {}),
      };
    }
    case "provider_tool":
      return block.provider === "anthropic" && isMessageBlock(block.data) ? block.data : undefined;
    case "image":
    case "document":
      return mediaBlock(block);
    case "tool_use":
      return {
        type: "tool_use",
        id: wireId(block.id),
        name: block.name,
        input: block.input,
        ...toolsetName(block.toolset),
      };
    case "tool_result":
      return {
        type: "tool_result",
        tool_use_id: wireId(block.tool_use_id),
        content: textAndMedia(block.output, "text", [
          ...(block.media ?? []).map(mediaBlock),
          ...(block.data !== undefined ? [block.data] : []),
        ]),
        is_error: block.is_error,
        ...toolsetName(toolsets.get(block.tool_use_id)),
      };
    case "thinking": {
      // Anthropic signs all its thinking and refuses a block without a signature.
      if (block.provider !== "anthropic" || (block.signature ?? "") === "") {
        return undefined;
      }
      return {
        type: "thinking",
        thinking: block.text,
        signature: block.signature,
      };
    }
    case "redacted_thinking":
      return {
        type: "redacted_thinking",
        data: block.data,
      };
    default:
      return assertNever(block, "unhandled ContentBlock");
  }
}

/** The entries of `tools`: the caller's tools, then the provider tools, then computer use. */
function wireTools(request: LlmRequest): unknown[] {
  return [
    ...request.tools.map((t) => ({
      name: t.name,
      description: t.description,
      input_schema: t.input_schema,
      ...(t.strict !== undefined ? { strict: t.strict } : {}),
      ...(t.defer_loading === true ? { defer_loading: true } : {}),
    })),
    ...(request.provider_tools ?? []).flatMap(wireProviderTool),
    ...(request.computer_use !== undefined ? [wireComputerUse(request.computer_use)] : []),
  ];
}

/** The top-level fields provider tools bring beside `tools`: a code execution's `container`, the `mcp_servers`. */
function providerToolFields(tools: readonly ProviderTool[]): Record<string, unknown> {
  const fields: Record<string, unknown> = {};
  for (const tool of tools) {
    if (tool.kind === "code_execution" && tool.container !== undefined) {
      fields["container"] = tool.container;
    }
    if (tool.kind === "mcp") {
      fields["mcp_servers"] = mcpServers(tool);
    }
  }
  return fields;
}

function wireToolChoice(tc: ToolChoice): Record<string, unknown> {
  switch (tc.kind) {
    case "auto":
      return { type: "auto" };
    case "none":
      return { type: "none" };
    case "required":
      return { type: "any" };
    case "tool":
      return { type: "tool", name: tc.name };
    default:
      return assertNever(tc, "unhandled ToolChoice");
  }
}

/** The `format` of `output_config` for a response format; none for `auto`. */
function outputFormat(format: ResponseFormat): Record<string, unknown> | undefined {
  switch (format.kind) {
    case "auto":
      return undefined;
    case "json_schema":
      return { type: "json_schema", schema: format.schema };
    default:
      return assertNever(format, "unhandled ResponseFormat");
  }
}

/** A reasoning level as `thinking` and the `effort` of `output_config`. */
function wireReasoning(reasoning: ReasoningEffort): {
  readonly thinking: Record<string, unknown>;
  readonly effort?: string;
} {
  // Budget-free controls: `budget_tokens` is deprecated on Claude 4.6 and rejected from 4.7.
  switch (reasoning) {
    case "none":
      return { thinking: { type: "disabled" } };
    case "minimal":
    case "low":
      return { thinking: { type: "adaptive" }, effort: "low" };
    case "medium":
    case "high":
    case "xhigh":
    case "max":
      return { thinking: { type: "adaptive" }, effort: reasoning };
    default:
      return assertNever(reasoning, "unhandled ReasoningEffort");
  }
}

/** The counts of a `usage` object, each `undefined` when it is not reported. */
interface AnthropicCounts {
  readonly input?: number | undefined;
  readonly cacheCreation?: number | undefined;
  readonly cacheRead?: number | undefined;
  readonly output?: number | undefined;
  readonly searches?: number | undefined;
}

function readCounts(usageVal: unknown): AnthropicCounts {
  const u = asRecord(usageVal);
  return {
    input: nonNegIntField(u, "input_tokens"),
    cacheCreation: nonNegIntField(u, "cache_creation_input_tokens"),
    cacheRead: nonNegIntField(u, "cache_read_input_tokens"),
    output: nonNegIntField(u, "output_tokens"),
    searches: nonNegIntField(asRecord(u?.["server_tool_use"]), "web_search_requests"),
  };
}

function tokenUsage(counts: AnthropicCounts): TokenUsage {
  const cacheRead = counts.cacheRead ?? 0;
  return {
    input_tokens: sumTokenCounts(counts.input ?? 0, counts.cacheCreation ?? 0, cacheRead),
    output_tokens: counts.output ?? 0,
    cached_tokens: cacheRead,
    ...(counts.searches !== undefined ? { web_search_requests: counts.searches } : {}),
  };
}

/** A search result that backs a text; other kinds of location have no URL. */
function parseCitation(location: Record<string, unknown>): Citation | undefined {
  const url = asNonEmptyString(location["url"]);
  return location["type"] === "web_search_result_location" && url !== undefined
    ? citation({
        url,
        title: asNonEmptyString(location["title"]),
        cited_text: asNonEmptyString(location["cited_text"]),
        encrypted: asNonEmptyString(location["encrypted_index"]),
      })
    : undefined;
}

function mapAnthropicStopReason(
  stopReason: string,
  stopDetails: unknown,
): FinishReason {
  switch (stopReason) {
    case "end_turn":
      return { kind: "end_turn" };
    case "max_tokens":
    case "model_context_window_exceeded":
      return { kind: "max_tokens" };
    case "stop_sequence":
      return { kind: "stop_sequence" };
    case "tool_use":
      return { kind: "tool_use" };
    case "pause_turn":
      return { kind: "paused" };
    case "schema_enforcement_failed":
      return { kind: "malformed_output" };
    case "refusal": {
      const rawCat = asString(asRecord(stopDetails)?.["category"]);
      let category: SafetyCategory;
      switch (rawCat) {
        case "cyber":
          category = { kind: "cyber" };
          break;
        case "bio":
          category = { kind: "bio" };
          break;
        case "frontier_llm":
          category = { kind: "frontier_llm" };
          break;
        case "general_harms":
          category = { kind: "general_harms" };
          break;
        case undefined:
          category = { kind: "safety" };
          break;
        default:
          category = { kind: "other", reason: rawCat };
          break;
      }
      return { kind: "filtered", reason: category };
    }
    default:
      return { kind: "filtered", reason: { kind: "other", reason: stopReason } };
  }
}

/** One block of `content`, or `undefined` for one that holds nothing. */
function parseContentBlock(raw: unknown): ContentBlock | undefined {
  const [b, type] = typedEntry(raw, "an Anthropic block");
  switch (type) {
    case "text": {
      const t = asNonEmptyString(b["text"]);
      return t === undefined ? undefined : citedText(t, citationsIn(b["citations"], parseCitation));
    }
    case "thinking": {
      const text = asString(b["thinking"]) ?? "";
      const signature = asNonEmptyString(b["signature"]);
      if (text.length === 0 && signature === undefined) {
        return undefined;
      }
      return {
        kind: "thinking",
        text,
        ...(signature !== undefined ? { signature, provider: "anthropic" } : {}),
      };
    }
    case "redacted_thinking": {
      const data = asString(b["data"]);
      return data === undefined ? undefined : { kind: "redacted_thinking", data };
    }
    case "tool_use":
      return parseToolUse(b);
    // Every other block is kept whole, whatever its type is (spec §7).
    default:
      return providerToolBlock("anthropic", b);
  }
}

/** A `tool_use` block, whose `input` is an object or absent. */
function parseToolUse(b: Record<string, unknown>): Extract<ContentBlock, { kind: "tool_use" }> {
  const id = asString(b["id"]) ?? "";
  const name = asString(b["name"]) ?? "";
  const rawInput = b["input"];
  let input: JsonObject;
  if (rawInput === undefined || rawInput === null) {
    input = {};
  } else if (isPlainObject(rawInput)) {
    input = rawInput as JsonObject;
  } else {
    throw LlmClientError.parse("Anthropic tool_use.input must be a JSON object");
  }
  const toolset = asNonEmptyString(b["toolset_name"]);
  return {
    kind: "tool_use",
    id,
    name,
    input,
    ...(toolset !== undefined ? { toolset } : {}),
  };
}

function parseAnthropicBody(root: Record<string, unknown>, fallbackModel: string): LlmResponse {
  if (asRecord(root["error"]) !== undefined) {
    throw anthropicStreamError(root, fallbackModel);
  }

  const content: ContentBlock[] = [];
  const blocks = root["content"];
  if (!Array.isArray(blocks)) {
    throw noAnswer("Anthropic", "content");
  }
  for (const rawBlock of blocks) {
    const block = parseContentBlock(rawBlock);
    if (block !== undefined) {
      content.push(block);
    }
  }

  const stopReason = asNonEmptyString(root["stop_reason"]);
  if (stopReason === undefined) {
    throw noAnswer("Anthropic", "stop_reason");
  }
  let finishReason = mapAnthropicStopReason(stopReason, root["stop_details"]);
  // As the stream aggregator does (spec §4.2).
  if (finishReason.kind === "end_turn" && content.some((block) => block.kind === "tool_use")) {
    finishReason = { kind: "tool_use" };
  }
  // A call cut off by the token limit: a stream never closes its block (spec §7).
  const last = asRecord(blocks.at(-1)) ?? {};
  if (finishReason.kind === "max_tokens" && (last["type"] === "tool_use" || "input" in last)) {
    content.pop();
  }
  const container = asRecord(root["container"]);
  if (container !== undefined) {
    content.push(providerToolBlock("anthropic", { container }));
  }
  const modelId = asNonEmptyString(root["model"]) ?? fallbackModel;

  return {
    content,
    finish_reason: finishReason,
    usage: tokenUsage(readCounts(root["usage"])),
    model_id: modelId,
  };
}

function blockInput(json: string): JsonObject {
  let input: unknown;
  try {
    input = parseWireJson(json);
  } catch {
    input = undefined;
  }
  if (!isPlainObject(input)) {
    throw LlmClientError.parse("the input of an Anthropic block must be a JSON object");
  }
  return input as JsonObject;
}

/** An open `tool_use` block, or one that is kept whole: as it started, and the joined pieces of its input. */
interface OpenBlock {
  block: Record<string, unknown>;
  readonly type: string;
  input: string;
}

/**
 * Puts a delta into a block that is kept whole. One it has no place for fails the call: the block would not
 * be what `dispatch` gives (spec §7).
 */
function addToWhole(open: OpenBlock, delta: Record<string, unknown>): void {
  const type = asNonEmptyString(delta["type"]);
  if (type === "input_json_delta") {
    open.input += toolArguments(delta["partial_json"]);
  } else if (type === "compaction_delta" && open.type === "compaction") {
    for (const name of ["content", "encrypted_content"]) {
      const value = delta[name];
      if (value !== undefined && value !== null) {
        open.block = { ...open.block, [name]: value };
      }
    }
  } else {
    throw LlmClientError.parse(
      `a delta of type ${type ?? "(none)"} for an Anthropic block of type ${open.type}, which has no place for it`,
    );
  }
}

class AnthropicStreamTranslator {
  readonly #model: string;
  /** The counts of `usage` so far. */
  #counts: Record<string, unknown> = {};
  readonly #blocks = new StreamBlocks();
  /** The citations not sent yet, by the index of their text block: they arrive before the text they follow. */
  #citations: { readonly idx: number; readonly citation: Citation }[] = [];
  /** The open calls and the open blocks that are kept whole, by the index of their block. */
  readonly #open = new Map<number, OpenBlock>();

  constructor(model: string) {
    this.#model = model;
  }

  translate(ev: SseEvent): StreamingChunk[] {
    const data = ev.data.trim();
    if (data.length === 0) {
      return [];
    }
    const root = eventObject(data, "Anthropic");

    const ty = asString(root["type"]) ?? ev.event ?? "";
    const chunks: StreamingChunk[] = [];

    switch (ty) {
      case "message_start":
        this.#messageStart(root, chunks);
        break;
      case "content_block_start":
        this.#contentBlockStart(root, chunks);
        break;
      case "content_block_delta":
        this.#contentBlockDelta(root, chunks);
        break;
      case "content_block_stop":
        this.#contentBlockStop(root, chunks);
        break;
      case "message_delta":
        this.#messageDelta(root, chunks);
        break;
      case "error":
        throw anthropicStreamError(root, this.#model);
      default:
        break;
    }

    this.#blocks.after(chunks, nonNegIntField(root, "index") ?? 0);
    return chunks;
  }

  /** `message_start`: the model that answers and the first counts. */
  #messageStart(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const msg = asRecord(root["message"]);
    if (msg === undefined) {
      return;
    }
    const m = asNonEmptyString(msg["model"]);
    if (m !== undefined) {
      chunks.push({ kind: "model_id", model: m });
    }
    this.#counts = mergeCounts(this.#counts, asRecord(msg["usage"]) ?? {});
  }

  /** `content_block_start`: a block opens, with what it already has. */
  #contentBlockStart(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(root, "index") ?? 0;
    const [cb, kind] = typedEntry(root["content_block"], "an Anthropic block");
    this.#sendCitations(chunks);
    // What the start already has comes before the deltas (spec §7).
    if (kind === "text") {
      this.#holdCitations(idx, cb["citations"]);
      this.#blockDelta(idx, { type: "text_delta", text: cb["text"] }, chunks);
    } else if (kind === "thinking") {
      this.#blockDelta(idx, { type: "thinking_delta", thinking: cb["thinking"] }, chunks);
      this.#blockDelta(idx, { type: "signature_delta", signature: cb["signature"] }, chunks);
    } else if (kind === "tool_use") {
      const { id, name, toolset } = parseToolUse(cb);
      this.#open.set(idx, { block: cb, type: kind, input: "" });
      chunks.push({
        kind: "tool_use_start",
        id,
        name,
        ...(toolset !== undefined ? { toolset } : {}),
      });
    } else if (kind === "redacted_thinking") {
      const d = asString(cb["data"]);
      if (d !== undefined) {
        chunks.push({ kind: "redacted_thinking", data: d });
      }
    } else {
      // Every other block is kept whole, whatever its type is (spec §7).
      this.#open.set(idx, { block: cb, type: kind, input: "" });
    }
  }

  /** `content_block_delta`: a fragment of text, a citation, thinking, a signature or a call's input. */
  #contentBlockDelta(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(root, "index") ?? 0;
    const delta = asRecord(root["delta"]) ?? {};
    const open = this.#open.get(idx);
    if (open !== undefined && open.type !== "tool_use") {
      addToWhole(open, delta);
    } else {
      this.#blockDelta(idx, delta, chunks);
    }
  }

  /** One delta of the block at `idx`, by its type. */
  #blockDelta(idx: number, delta: Record<string, unknown>, chunks: StreamingChunk[]): void {
    switch (asString(delta["type"])) {
      case "text_delta": {
        const t = asNonEmptyString(delta["text"]);
        if (t !== undefined) {
          this.#blocks.push(chunks, String(idx), t);
        }
        break;
      }
      case "citations_delta":
        this.#holdCitations(idx, [delta["citation"]]);
        break;
      case "thinking_delta": {
        const t = asNonEmptyString(delta["thinking"]);
        if (t !== undefined) {
          chunks.push({ kind: "thinking_delta", text: t });
        }
        break;
      }
      case "signature_delta": {
        const s = asNonEmptyString(delta["signature"]);
        if (s !== undefined) {
          chunks.push({ kind: "thinking_signature", provider: "anthropic", signature: s });
        }
        break;
      }
      case "input_json_delta":
        this.#inputJsonDelta(idx, toolArguments(delta["partial_json"]), chunks);
        break;
      default:
        break;
    }
  }

  /** A piece of the input of the open call at `idx`. */
  #inputJsonDelta(idx: number, partial: string, chunks: StreamingChunk[]): void {
    if (partial === "") {
      return;
    }
    const call = this.#open.get(idx);
    if (call === undefined) {
      throw noOpenCall();
    }
    call.input += partial;
    chunks.push({ kind: "tool_use_delta", partial_args: partial });
  }

  /** The end of an open block: the stop of a call, or a block that is kept whole. */
  #closeBlock({ block, type, input }: OpenBlock, chunks: StreamingChunk[]): void {
    if (type !== "tool_use") {
      chunks.push(
        providerToolBlock(
          "anthropic",
          input.length > 0 ? { ...block, input: blockInput(input) } : block,
        ),
      );
      return;
    }
    // Without a piece the input is the one the block started with.
    const started = parseToolUse(block).input;
    if (input === "" && Object.keys(started).length > 0) {
      chunks.push({ kind: "tool_use_delta", partial_args: jsonInString(started) });
    }
    chunks.push({ kind: "tool_use_stop" });
  }

  /** `content_block_stop`: the block with its index ends, or a text block's citations follow it. */
  #contentBlockStop(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const idx = nonNegIntField(root, "index") ?? 0;
    this.#sendCitations(chunks);
    this.#citations = this.#citations.filter((held) => held.idx !== idx);
    const open = this.#open.get(idx);
    if (open !== undefined) {
      this.#open.delete(idx);
      this.#closeBlock(open, chunks);
    }
  }

  #holdCitations(idx: number, citations: unknown): void {
    for (const citation of citationsIn(citations, parseCitation)) {
      this.#citations.push({ idx, citation });
    }
  }

  /** Sends the citations of the text that is still open, before a block that starts or ends closes it. */
  #sendCitations(chunks: StreamingChunk[]): void {
    this.#citations = this.#citations.filter(({ idx, citation }) => {
      const open = this.#blocks.isOpen(String(idx));
      if (open) {
        chunks.push({ kind: "citation", citation });
      }
      return !open;
    });
  }

  /** `message_delta`: the container, the stop reason and the counts so far. */
  #messageDelta(root: Record<string, unknown>, chunks: StreamingChunk[]): void {
    const delta = asRecord(root["delta"]);
    const container = asRecord(delta?.["container"]);
    if (container !== undefined) {
      chunks.push(providerToolBlock("anthropic", { container }));
    }
    const stopReason = asNonEmptyString(delta?.["stop_reason"]);
    const stopDetails = delta?.["stop_details"];
    const finishReason =
      stopReason !== undefined ? mapAnthropicStopReason(stopReason, stopDetails) : undefined;
    const rawUsage = asRecord(root["usage"]);
    this.#counts = mergeCounts(this.#counts, rawUsage ?? {});
    // Without a new count those of `message_start` stand (spec §7).
    const held = Object.keys(this.#counts).length > 0;
    const usage =
      rawUsage !== undefined || held ? tokenUsage(readCounts(this.#counts)) : undefined;
    chunks.push({
      kind: "message_delta",
      ...(finishReason !== undefined ? { finish_reason: finishReason } : {}),
      ...(usage !== undefined ? { usage } : {}),
    });
  }
}

/** An `error` event, or a unary `2xx` body with an `error` object, as the error its type names (spec §7). */
function anthropicStreamError(root: Record<string, unknown>, model: string): LlmClientError {
  const errObj = asRecord(root["error"]);
  const errType = asString(errObj?.["type"]) ?? "";
  const msg = asString(errObj?.["message"]) ?? NO_ERROR_MESSAGE;
  const formatted = errType.length === 0 ? msg : `${errType}: ${msg}`;
  if (errType === "overloaded_error") {
    return LlmClientError.transient(529, formatted);
  }
  if (errType === "api_error") {
    return LlmClientError.transient(500, formatted);
  }
  if (errType === "timeout_error") {
    return LlmClientError.transient(504, formatted);
  }
  if (errType === "rate_limit_error") {
    return LlmClientError.rateLimited(rateLimitReason("anthropic", utf8Encoder.encode(JSON.stringify(root))));
  }
  if (isContextExceeded(errType, msg)) {
    return LlmClientError.contextExceeded(model);
  }
  return LlmClientError.status(400, formatted);
}

/** An `invalid_request_error` that says the input does not fit the model's context window. */
function isContextExceeded(errType: string, msg: string): boolean {
  const lower = msg.toLowerCase();
  return (
    errType === "invalid_request_error" &&
    (lower.startsWith("prompt is too long") ||
      lower.startsWith("input is too long") ||
      lower.startsWith("input length and `max_tokens` exceed context limit"))
  );
}

function classifyAnthropicError(resp: ErrorResponse, model: string): LlmClientError {
  const raw = decodeUtf8Lossy(resp.body);
  let val: unknown;
  try {
    val = parseWireJson(raw);
  } catch {
    val = undefined;
  }
  const err = asRecord(asRecord(val)?.["error"]);
  if (err !== undefined) {
    const ty = asString(err["type"]) ?? "";
    const msg = asString(err["message"]) ?? raw;
    if (resp.status === 400 && isContextExceeded(ty, msg)) {
      return LlmClientError.contextExceeded(model);
    }
    const formatted = ty.length === 0 ? msg : `${ty}: ${msg}`;
    return classifyGenericStatus(resp, formatted);
  }
  return classifyGenericStatus(resp, raw);
}

function isSupported(capability: unknown): boolean | undefined {
  const supported = asRecord(capability)?.["supported"];
  return typeof supported === "boolean" ? supported : undefined;
}

/**
 * The facts in Anthropic's `capabilities` object (spec §7.1). Every model takes text; image and
 * document come from two flags. A reasoning level goes out with adaptive thinking, so it needs both.
 */
function capabilityFacts(
  capabilities: Record<string, unknown> | undefined,
): Pick<
  { [K in keyof ModelInfo]: ModelInfo[K] | undefined },
  "input_modalities" | "reasoning_efforts" | "structured_outputs" | "web_search" | "code_execution"
> {
  const serverTools = asRecord(capabilities?.["server_tools"]);
  const image = isSupported(capabilities?.["image_input"]);
  const document = isSupported(capabilities?.["pdf_input"]);
  const effort = asRecord(capabilities?.["effort"]);
  const types = asRecord(asRecord(capabilities?.["thinking"])?.["types"]);
  const adaptive = isSupported(types?.["adaptive"]) === true;
  const levels = ["low", "medium", "high", "xhigh", "max"] as const;
  return {
    input_modalities:
      image === undefined || document === undefined
        ? undefined
        : ["text", ...(image ? ["image"] : []), ...(document ? ["document"] : [])],
    reasoning_efforts:
      effort === undefined || types === undefined
        ? undefined
        : [
            ...(isSupported(types["disabled"]) === true ? (["none"] as const) : []),
            ...levels.filter((level) => adaptive && isSupported(effort[level]) === true),
          ],
    structured_outputs: isSupported(capabilities?.["structured_outputs"]),
    web_search: isSupported(serverTools?.["web_search"]),
    code_execution: isSupported(serverTools?.["code_execution"]),
  };
}

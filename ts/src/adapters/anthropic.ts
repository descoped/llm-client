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
  preflightCheck,
  resolveClientOptions,
  toolsetsById,
  type ChunkStream,
  type ClientOptions,
  type LlmProvider,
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
  type ProviderCapability,
  type Message,
  type ProviderTool,
  type SafetyCategory,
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
  citation,
  citationsIn,
  decodeUtf8Lossy,
  decodeUtf8Strict,
  encodeQueryValue,
  extractSingleSystemText,
  jsonBody,
  nonNegIntField,
  mcpToken,
  providerToolBlock,
  publishedFacts,
  rateLimitReason,
  setOptions,
  sumTokenCounts,
  TextBlocks,
  wireLocation,
  textAndMedia,
} from "./shared.js";
import { withOptions } from "./provider_options.js";

const utf8Encoder = new TextEncoder();

export const ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com";
export const ANTHROPIC_VERSION = "2023-06-01";
export const ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20";
/** The beta of Anthropic's MCP connector, sent when a request has MCP servers (spec §7). */
export const ANTHROPIC_MCP_BETA = "mcp-client-2026-11-21";

const DEFAULT_ANTHROPIC_CAPABILITIES: readonly ProviderCapability[] = [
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
  "tool_search",
  "computer_use",
];

export class AnthropicProvider implements LlmProvider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential;
  readonly #authMode: ProviderAuthMode;
  readonly #egress: HttpEgress;
  readonly #capabilities: ReadonlySet<ProviderCapability>;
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
    this.#egress = new HttpEgress(resolved, profile);
    this.#profile = profile;
    this.#credential = cloneCredential(credential);
    this.#authMode = authMode;
    this.#capabilities =
      resolved.capabilitiesOverride !== undefined
        ? new Set(resolved.capabilitiesOverride)
        : new Set(DEFAULT_ANTHROPIC_CAPABILITIES);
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
    const body = buildAnthropicBody(request, false);

    return this.#egress.unary(
      signal,
      CallSpec.dispatch(request.model),
      // Written at each attempt, once it is admitted, an MCP server's token included (spec §6.2.1, step 2).
      () => ({
        url: this.#endpointUrl(),
        method: "POST",
        headers: this.#buildHeaders(false, hasMcp(request)),
        body: jsonBody(body),
      }),
      (resp) => classifyAnthropicError(resp, request.model),
      (raw) => {
        let val: unknown;
        try {
          val = parseWireJson(decodeUtf8Lossy(raw));
        } catch (err) {
          throw LlmClientError.parse(
            `invalid Anthropic JSON: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        return parseAnthropicBody(val, request.model);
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
    const body = buildAnthropicBody(request, true);

    const head = await this.#egress.stream(
      signal,
      CallSpec.dispatchStream(request.model),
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
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }

    const models: ModelInfo[] = [];
    const seenCursors = new Set<string>();
    let afterId: string | undefined;
    const call = CallSpec.listModels();

    for (let page = 1; page <= MAX_MODEL_LIST_PAGES; page++) {
      const cursor = afterId;
      const val = await this.#egress.unary(
        signal,
        call,
        // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
        () => ({
          url: this.#modelsUrl(cursor),
          method: "GET",
          headers: this.#buildAuthAndVersionHeaders(false),
        }),
        (resp) => classifyAnthropicError(resp, ""),
        (raw): unknown => {
          try {
            return parseWireJson(decodeUtf8Strict(raw));
          } catch (err) {
            throw LlmClientError.parse(
              `invalid Anthropic models JSON: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        },
        () => undefined,
      );
      const root = asRecord(val);
      const items = root?.["data"];
      if (!Array.isArray(items)) {
        throw LlmClientError.parse("Anthropic models response missing 'data' array");
      }

      for (const item of items) {
        const obj = asRecord(item);
        if (obj === undefined) {
          throw LlmClientError.parse("Anthropic models entry must be an object");
        }
        const id = asNonEmptyString(obj["id"]);
        if (id === undefined) {
          throw LlmClientError.parse("Anthropic models entry missing non-empty 'id'");
        }
        const displayName = asNonEmptyString(obj["display_name"]);
        models.push({
          id,
          ...publishedFacts({
            display_name: displayName,
            context_window: nonNegIntField(obj, "max_input_tokens"),
            max_output: nonNegIntField(obj, "max_tokens"),
            ...capabilityFacts(asRecord(obj["capabilities"])),
          }),
        });
      }

      const hasMore = root?.["has_more"] === true;
      if (!hasMore) {
        return models;
      }

      const nextCursor = asNonEmptyString(root?.["last_id"]);
      if (nextCursor === undefined) {
        throw LlmClientError.parse(
          "Anthropic models response set has_more=true without non-empty last_id",
        );
      }
      if (!nextCursor.isWellFormed()) {
        throw LlmClientError.parse("Anthropic models list last_id cursor is not well-formed Unicode");
      }
      if (seenCursors.has(nextCursor)) {
        throw LlmClientError.parse("Anthropic models list repeated last_id cursor");
      }
      seenCursors.add(nextCursor);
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

  close(): void {
    this.#closed = true;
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

/** The `container` of an answer is no block of its message, so it is not sent back as one (spec §7). */
function isMessageBlock(data: JsonObject): boolean {
  return !("container" in data);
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
      // Refused pre-flight (spec §2.5 step 12).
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
  const lastMsg = nonSystem[nonSystem.length - 1];
  if (lastMsg === undefined || (lastMsg.role !== "user" && !continuesPausedAnswer(lastMsg))) {
    throw LlmClientError.internal(
      "Anthropic conversation must end on a user turn or a paused answer",
    );
  }

  const toolsets = toolsetsById(request.messages);
  const messages: unknown[] = [];
  for (const msg of nonSystem) {
    let role: "user" | "assistant";
    switch (msg.role) {
      case "user":
        role = "user";
        break;
      case "assistant":
        role = "assistant";
        break;
      case "system":
        throw LlmClientError.internal("unexpected system message in non-system slice");
      default:
        assertNever(msg.role, "unhandled Role");
    }

    const blocks: unknown[] = [];
    for (const block of msg.content) {
      switch (block.kind) {
        case "text": {
          const citations = wireCitations(block.citations ?? []);
          blocks.push({
            type: "text",
            text: block.text,
            ...(citations.length > 0 ? { citations } : {}),
          });
          break;
        }
        case "provider_tool":
          if (block.provider === "anthropic" && isMessageBlock(block.data)) {
            blocks.push(block.data);
          }
          break;
        case "image":
        case "document":
          blocks.push(mediaBlock(block));
          break;
        case "tool_use":
          blocks.push({
            type: "tool_use",
            id: block.id,
            name: block.name,
            input: block.input,
            ...toolsetName(block.toolset),
          });
          break;
        case "tool_result":
          blocks.push({
            type: "tool_result",
            tool_use_id: block.tool_use_id,
            content: textAndMedia(block.output, "text", [
              ...(block.media ?? []).map(mediaBlock),
              ...(block.data !== undefined ? [block.data] : []),
            ]),
            is_error: block.is_error,
            ...toolsetName(toolsets.get(block.tool_use_id)),
          });
          break;
        case "thinking": {
          if (block.signature === undefined || block.signature.length === 0) {
            throw LlmClientError.configuration(
              "replayed Anthropic thinking block requires a non-empty signature",
            );
          }
          blocks.push({
            type: "thinking",
            thinking: block.text,
            signature: block.signature,
          });
          break;
        }
        case "redacted_thinking":
          blocks.push({
            type: "redacted_thinking",
            data: block.data,
          });
          break;
        default:
          assertNever(block, "unhandled ContentBlock");
      }
    }
    messages.push({ role, content: blocks });
  }

  const body: Record<string, unknown> = {
    model: request.model,
    max_tokens: request.max_tokens,
    messages,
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
  const tools = [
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
  if (tools.length > 0) {
    body["tools"] = tools;
  }
  for (const tool of request.provider_tools ?? []) {
    if (tool.kind === "code_execution" && tool.container !== undefined) {
      body["container"] = tool.container;
    }
    if (tool.kind === "mcp") {
      body["mcp_servers"] = mcpServers(tool);
    }
  }
  if (request.tool_choice !== undefined) {
    const tc = request.tool_choice;
    switch (tc.kind) {
      case "auto":
        body["tool_choice"] = { type: "auto" };
        break;
      case "none":
        body["tool_choice"] = { type: "none" };
        break;
      case "required":
        body["tool_choice"] = { type: "any" };
        break;
      case "tool":
        body["tool_choice"] = { type: "tool", name: tc.name };
        break;
      default:
        assertNever(tc, "unhandled ToolChoice");
    }
  }
  const outputConfig: Record<string, unknown> = {};
  switch (request.response_format.kind) {
    case "auto":
      break;
    case "json_schema":
      outputConfig["format"] = { type: "json_schema", schema: request.response_format.schema };
      break;
    default:
      assertNever(request.response_format, "unhandled ResponseFormat");
  }
  if (request.reasoning !== undefined) {
    // Budget-free controls: `budget_tokens` is deprecated on Claude 4.6 and rejected from 4.7.
    switch (request.reasoning) {
      case "none":
        body["thinking"] = { type: "disabled" };
        break;
      case "minimal":
      case "low":
        body["thinking"] = { type: "adaptive" };
        outputConfig["effort"] = "low";
        break;
      case "medium":
        body["thinking"] = { type: "adaptive" };
        outputConfig["effort"] = "medium";
        break;
      case "high":
        body["thinking"] = { type: "adaptive" };
        outputConfig["effort"] = "high";
        break;
      case "xhigh":
        body["thinking"] = { type: "adaptive" };
        outputConfig["effort"] = "xhigh";
        break;
      case "max":
        body["thinking"] = { type: "adaptive" };
        outputConfig["effort"] = "max";
        break;
      default:
        assertNever(request.reasoning, "unhandled ReasoningEffort");
    }
  }
  if (Object.keys(outputConfig).length > 0) {
    body["output_config"] = outputConfig;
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

  return withOptions(body, request);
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

/** The counts of `message_delta` in place of those of `message_start`, where it reports them. */
function updateCounts(held: AnthropicCounts, later: AnthropicCounts): AnthropicCounts {
  return {
    input: later.input ?? held.input,
    cacheCreation: later.cacheCreation ?? held.cacheCreation,
    cacheRead: later.cacheRead ?? held.cacheRead,
    output: later.output ?? held.output,
    searches: later.searches ?? held.searches,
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

/** Blocks of the tools Anthropic runs itself, kept whole. */
const PROVIDER_TOOL_BLOCKS: ReadonlySet<string | undefined> = new Set([
  "server_tool_use",
  "web_search_tool_result",
  "web_fetch_tool_result",
  "bash_code_execution_tool_result",
  "text_editor_code_execution_tool_result",
  "mcp_tool_listing",
  "mcp_tool_use",
  "mcp_tool_result",
  "tool_search_tool_result",
]);

/** The blocks of a call of Anthropic's tools, whose `input` comes in `input_json_delta` fragments. */
const SERVER_CALL_BLOCKS: ReadonlySet<unknown> = new Set(["server_tool_use", "mcp_tool_use"]);

function mapAnthropicStopReason(
  stopReason: string | undefined,
  stopDetails: unknown,
): FinishReason {
  switch (stopReason) {
    case undefined:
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

function parseAnthropicBody(val: unknown, fallbackModel: string): LlmResponse {
  const root = asRecord(val);
  if (root === undefined) {
    throw LlmClientError.parse("Anthropic response body must be a JSON object");
  }

  const content: ContentBlock[] = [];
  const blocks = root["content"];
  if (Array.isArray(blocks)) {
    for (const rawBlock of blocks) {
      const b = asRecord(rawBlock);
      if (b === undefined) {
        continue;
      }
      const bType = asString(b["type"]);
      if (bType === "text") {
        const t = asNonEmptyString(b["text"]);
        if (t !== undefined) {
          content.push(citedText(t, citationsIn(b["citations"], parseCitation)));
        }
      } else if (bType === "thinking") {
        const text = asString(b["thinking"]) ?? "";
        const signature = asNonEmptyString(b["signature"]);
        content.push({
          kind: "thinking",
          text,
          ...(signature !== undefined ? { signature } : {}),
        });
      } else if (bType === "redacted_thinking") {
        const data = asString(b["data"]);
        if (data !== undefined) {
          content.push({ kind: "redacted_thinking", data });
        }
      } else if (bType === "tool_use") {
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
        content.push({
          kind: "tool_use",
          id,
          name,
          input,
          ...(toolset !== undefined ? { toolset } : {}),
        });
      } else if (PROVIDER_TOOL_BLOCKS.has(bType)) {
        content.push(providerToolBlock("anthropic", b));
      }
    }
  }

  const finishReason = mapAnthropicStopReason(
    asString(root["stop_reason"]),
    root["stop_details"],
  );
  // A call cut off by the token limit: a stream never closes its block (spec §7).
  const last = content.at(-1);
  if (
    finishReason.kind === "max_tokens" &&
    (last?.kind === "tool_use" ||
      (last?.kind === "provider_tool" && SERVER_CALL_BLOCKS.has(last.data["type"])))
  ) {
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

function serverToolInput(json: string): JsonObject {
  let input: unknown;
  try {
    input = parseWireJson(json);
  } catch {
    input = undefined;
  }
  if (!isPlainObject(input)) {
    throw LlmClientError.parse(
      "the input of an Anthropic server tool call must be a JSON object",
    );
  }
  return input as JsonObject;
}

class AnthropicStreamTranslator {
  readonly #model: string;
  #counts: AnthropicCounts = {};
  readonly #text = new TextBlocks();
  /** The citations of the open text block, which arrive before its text. */
  #citations: Citation[] = [];
  /** The open provider tool block and the joined fragments of its input. */
  #providerTool: { readonly data: Record<string, unknown>; input: string } | undefined;
  readonly #blockKinds = new Map<number, string>();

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
        `invalid Anthropic SSE JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const root = asRecord(val);
    if (root === undefined) {
      return [];
    }

    const ty = asString(root["type"]) ?? ev.event ?? "";
    const chunks: StreamingChunk[] = [];

    switch (ty) {
      case "message_start": {
        const msg = asRecord(root["message"]);
        if (msg !== undefined) {
          const m = asNonEmptyString(msg["model"]);
          if (m !== undefined) {
            chunks.push({ kind: "model_id", model: m });
          }
          this.#counts = readCounts(msg["usage"]);
        }
        break;
      }
      case "content_block_start": {
        const idx = nonNegIntField(root, "index") ?? 0;
        const cb = asRecord(root["content_block"]);
        if (cb !== undefined) {
          const kind = asString(cb["type"]) ?? "";
          this.#blockKinds.set(idx, kind);
          if (kind === "tool_use") {
            const id = asString(cb["id"]) ?? "";
            const name = asString(cb["name"]) ?? "";
            const toolset = asNonEmptyString(cb["toolset_name"]);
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
          } else if (PROVIDER_TOOL_BLOCKS.has(kind)) {
            this.#providerTool = { data: cb, input: "" };
          }
        }
        break;
      }
      case "content_block_delta": {
        const delta = asRecord(root["delta"]);
        if (delta !== undefined) {
          const dType = asString(delta["type"]);
          if (dType === "text_delta") {
            const t = asNonEmptyString(delta["text"]);
            if (t !== undefined) {
              this.#text.push(chunks, String(nonNegIntField(root, "index") ?? 0), t);
            }
          } else if (dType === "citations_delta") {
            this.#citations.push(...citationsIn([delta["citation"]], parseCitation));
          } else if (dType === "thinking_delta") {
            const t = asNonEmptyString(delta["thinking"]);
            if (t !== undefined) {
              chunks.push({ kind: "thinking_delta", text: t });
            }
          } else if (dType === "signature_delta") {
            const s = asNonEmptyString(delta["signature"]);
            if (s !== undefined) {
              chunks.push({ kind: "thinking_signature", signature: s });
            }
          } else if (dType === "input_json_delta") {
            const p = asNonEmptyString(delta["partial_json"]);
            if (p !== undefined && this.#providerTool !== undefined) {
              this.#providerTool.input += p;
            } else if (p !== undefined) {
              chunks.push({ kind: "tool_use_delta", partial_args: p });
            }
          }
        }
        break;
      }
      case "content_block_stop": {
        const idx = nonNegIntField(root, "index") ?? 0;
        const kind = this.#blockKinds.get(idx);
        this.#blockKinds.delete(idx);
        if (kind === "tool_use") {
          chunks.push({ kind: "tool_use_stop" });
        }
        if (this.#text.isOpen(String(idx))) {
          for (const held of this.#citations) {
            chunks.push({ kind: "citation", citation: held });
          }
        }
        this.#citations = [];
        if (this.#providerTool !== undefined) {
          const { data: block, input } = this.#providerTool;
          this.#providerTool = undefined;
          chunks.push(
            providerToolBlock(
              "anthropic",
              input.length > 0 ? { ...block, input: serverToolInput(input) } : block,
            ),
          );
        }
        break;
      }
      case "message_delta": {
        const delta = asRecord(root["delta"]);
        const container = asRecord(delta?.["container"]);
        if (container !== undefined) {
          chunks.push(providerToolBlock("anthropic", { container }));
        }
        const stopReason = asString(delta?.["stop_reason"]);
        const stopDetails = delta?.["stop_details"];
        const finishReason =
          stopReason !== undefined ? mapAnthropicStopReason(stopReason, stopDetails) : undefined;
        let usage: TokenUsage | undefined;
        const rawUsage = asRecord(root["usage"]);
        if (rawUsage !== undefined) {
          this.#counts = updateCounts(this.#counts, readCounts(rawUsage));
          usage = tokenUsage(this.#counts);
        }
        chunks.push({
          kind: "message_delta",
          ...(finishReason !== undefined ? { finish_reason: finishReason } : {}),
          ...(usage !== undefined ? { usage } : {}),
        });
        break;
      }
      case "error": {
        const errObj = asRecord(root["error"]) ?? root;
        const errType = asString(errObj["type"]) ?? "";
        const msg = asString(errObj["message"]) ?? "upstream stream error";
        const formatted = errType.length === 0 ? msg : `${errType}: ${msg}`;
        if (errType === "overloaded_error") {
          throw LlmClientError.transient(529, formatted);
        }
        if (errType === "api_error") {
          throw LlmClientError.transient(500, formatted);
        }
        if (errType === "rate_limit_error") {
          throw LlmClientError.rateLimited(rateLimitReason("anthropic", utf8Encoder.encode(data)));
        }
        const lower = msg.toLowerCase();
        if (
          errType === "invalid_request_error" &&
          (lower.startsWith("prompt is too long") ||
            lower.startsWith("input is too long") ||
            lower.startsWith("input length and `max_tokens` exceed context limit"))
        ) {
          throw LlmClientError.contextExceeded(this.#model);
        }
        throw LlmClientError.status(400, formatted);
      }
      default:
        break;
    }

    this.#text.after(chunks);
    return chunks;
  }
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
    const lower = msg.toLowerCase();
    if (
      resp.status === 400 &&
      ty === "invalid_request_error" &&
      (lower.startsWith("prompt is too long") ||
        lower.startsWith("input is too long") ||
        lower.startsWith("input length and `max_tokens` exceed context limit"))
    ) {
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

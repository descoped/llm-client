import type { ProviderCredential } from "./credential.js";
import { LlmClientError, walkJson } from "./error.js";
import { allOf, assertNever } from "./exhaustive.js";
import { isProviderKind, type ProviderKind } from "./profile.js";

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonObject | JsonArray;
export interface JsonObject {
  readonly [key: string]: JsonValue;
}
export type JsonArray = readonly JsonValue[];

export type Role = "system" | "user" | "assistant";

export const ALL_ROLES = allOf<Role>({ system: true, user: true, assistant: true });

/**
 * Where the bytes of an image or a document come from: the bytes in standard base64 with padding
 * (RFC 4648 §4) and their IANA media type, or a public address that the provider fetches.
 */
export type MediaSource =
  | { readonly kind: "base64"; readonly media_type: string; readonly data: string }
  | { readonly kind: "url"; readonly url: string };

/** One source of a `text` block in a response (`spec/v0.3.md` §2.4). */
export interface Citation {
  readonly url?: string;
  /** The provider's id of the file that is the source, or of a file the model made. */
  readonly file_id?: string;
  /** The container that holds the file, when it is there. */
  readonly container_id?: string;
  readonly title?: string;
  /** Text of the source. */
  readonly cited_text?: string;
  /** Page of the source, as the provider counts it. */
  readonly page?: number;
  /**
   * Where the cited part of the block's text begins, counted in Unicode code points: in
   * `[...text]`, not in `text`, whose indices are UTF-16 code units.
   */
  readonly start?: number;
  /** Where it ends, exclusive. Absent, as `start`, when the provider names no part. */
  readonly end?: number;
  /** Anthropic's opaque reference to the source, sent back with the block. */
  readonly encrypted?: string;
}

/** A file for the model to read, in a `user` message or in the `media` of a `tool_result`. */
export type MediaBlock =
  /** An image. */
  | { readonly kind: "image"; readonly source: MediaSource }
  /** A PDF. */
  | { readonly kind: "document"; readonly source: MediaSource; readonly filename?: string };

export type ContentBlock =
  | {
      readonly kind: "text";
      readonly text: string;
      /** The sources a provider gives for this text. */
      readonly citations?: readonly Citation[];
      /** What OpenAI says the text is, as it names it: `commentary`, a remark on the way to the answer, or `final_answer`. */
      readonly phase?: string;
      /** Gemini's opaque signature of the text, which Google recommends to send back. */
      readonly signature?: string;
    }
  | MediaBlock
  | {
      readonly kind: "tool_use";
      readonly id: string;
      readonly name: string;
      readonly input: JsonObject;
      /** The provider's own mark of a call that belongs to its computer use, not to `tools`. */
      readonly toolset?: string;
      readonly signature?: string;
      /**
       * OpenAI's namespace of a call to a tool that tool search loaded, which OpenAI requires back
       * with the call.
       */
      readonly namespace?: string;
    }
  | {
      readonly kind: "tool_result";
      readonly tool_use_id: string;
      readonly output: string;
      readonly is_error: boolean;
      /** The images and documents the tool gave besides its text, such as a screenshot. */
      readonly media?: readonly MediaBlock[];
      /**
       * What the provider takes with a result in a form of its own, such as the open tabs of a
       * browser or a confirmed safety check.
       */
      readonly data?: JsonObject;
    }
  | {
      readonly kind: "thinking";
      readonly text: string;
      readonly signature?: string;
      readonly encrypted?: string;
      /** Whose `signature` or `encrypted` it is; there whenever one of them is. */
      readonly provider?: ProviderKind;
    }
  | { readonly kind: "redacted_thinking"; readonly data: string }
  /**
   * A piece of an answer in the provider's own JSON: what it did with a tool it runs itself, or a
   * block that has no other kind here. Send it back unchanged; only the same provider reads it.
   */
  | {
      readonly kind: "provider_tool";
      readonly provider: ProviderKind;
      readonly data: JsonObject;
    };

export interface Message {
  readonly role: Role;
  readonly content: readonly ContentBlock[];
}

export function textBlock(text: string): ContentBlock {
  return { kind: "text", text };
}

/** A text block with its sources, its phase and its signature; a field without a value is left out. */
export function citedText(
  text: string,
  citations: readonly Citation[],
  phase?: string,
  signature?: string,
): Extract<ContentBlock, { kind: "text" }> {
  return {
    kind: "text",
    text,
    ...(citations.length > 0 ? { citations } : {}),
    ...(phase !== undefined ? { phase } : {}),
    ...(signature !== undefined ? { signature } : {}),
  };
}

export function imageBlock(source: MediaSource): MediaBlock {
  return { kind: "image", source };
}

export function documentBlock(source: MediaSource, filename?: string): MediaBlock {
  return { kind: "document", source, ...(filename !== undefined ? { filename } : {}) };
}

export function systemMessage(text: string): Message {
  return { role: "system", content: [textBlock(text)] };
}

export function userMessage(text: string): Message {
  return { role: "user", content: [textBlock(text)] };
}

export function assistantMessage(text: string): Message {
  return { role: "assistant", content: [textBlock(text)] };
}

export function toolResultBlock(
  idOrCall: string | Extract<ContentBlock, { kind: "tool_use" }>,
  output: string,
  isError = false,
  media: readonly MediaBlock[] = [],
  data?: JsonObject,
): Extract<ContentBlock, { kind: "tool_result" }> {
  const toolUseId = typeof idOrCall === "string" ? idOrCall : idOrCall.id;
  return {
    kind: "tool_result",
    tool_use_id: toolUseId,
    output,
    is_error: isError,
    ...(media.length > 0 ? { media } : {}),
    ...(data !== undefined ? { data } : {}),
  };
}

export function toolResultMessage(
  idOrCall: string | Extract<ContentBlock, { kind: "tool_use" }>,
  output: string,
  isError = false,
): Message {
  return {
    role: "user",
    content: [toolResultBlock(idOrCall, output, isError)],
  };
}

export function toolErrorMessage(
  idOrCall: string | Extract<ContentBlock, { kind: "tool_use" }>,
  error: string,
): Message {
  return {
    role: "user",
    content: [toolResultBlock(idOrCall, error, true)],
  };
}

export function toolResultsMessage(
  blocks: readonly Extract<ContentBlock, { kind: "tool_result" }>[],
): Message {
  if (!Array.isArray(blocks) || blocks.length === 0) {
    throw LlmClientError.configuration(
      "toolResultsMessage requires at least one tool_result block",
    );
  }
  for (let i = 0; i < blocks.length; i++) {
    const block: unknown = blocks[i];
    if (!isPlainObject(block) || block["kind"] !== "tool_result") {
      throw LlmClientError.configuration(
        `toolResultsMessage block[${i}] must have kind 'tool_result'`,
      );
    }
  }
  return {
    role: "user",
    content: [...blocks],
  };
}

export interface ToolDefinition {
  readonly name: string;
  readonly description: string;
  readonly input_schema: JsonValue;
  /** Whether the provider must hold the arguments to the schema; unset leaves the choice to the adapter. */
  readonly strict?: boolean;
  /**
   * `true` keeps the tool out of the model's context until a `tool_search` provider tool finds it.
   */
  readonly defer_loading?: boolean;
}

/** An approximate place to search from. */
export interface UserLocation {
  readonly city?: string;
  readonly region?: string;
  /** ISO 3166-1 alpha-2 code. */
  readonly country?: string;
  /** IANA time zone name. */
  readonly timezone?: string;
}

/**
 * The time a web search is limited to: from `start` on and before `end`, each an RFC 3339 date and
 * time with its offset, such as `2026-12-01T00:00:00Z`.
 */
export interface TimeRange {
  readonly start: string;
  readonly end: string;
}

/**
 * One remote MCP server the provider reaches over HTTPS (`spec/v0.3.md` §2.4).
 *
 * `authorization` is a secret: it formats as `<redacted:oauth_bearer>` and is never part of the
 * JSON form of a request (`requestToJson`), so the `request_digest` and a cassette do not hold
 * it, and decoding refuses the key. The credential stays the caller's: the provider reads it each
 * time it writes the request, at every attempt, and one closed before an attempt ends the call with
 * `configuration`.
 */
export interface McpServer {
  /** The caller's name for the server, unique in the request. */
  readonly name: string;
  /** The server's absolute `https://` URL. */
  readonly url: string;
  /** The OAuth access token the server takes, of kind `oauth_bearer`. */
  readonly authorization?: ProviderCredential;
  /** The only tools of the server the model may call; all when absent. */
  readonly allowed_tools?: readonly string[];
  /**
   * `true` keeps the server's tools out of the model's context until a `tool_search` provider
   * tool finds them.
   */
  readonly defer_loading?: boolean;
}

/**
 * A tool the provider runs itself (`spec/v0.3.md` §2.4): a search of the web, reading pages by
 * their address, running code the model writes, a search of files the caller has given the
 * provider, the tools of remote MCP servers, or a search of the caller's deferred tools. A provider
 * refuses an option it has no field for. A tool takes `allowed_domains` or `blocked_domains`, not
 * both.
 */
export type ProviderTool =
  | {
      readonly kind: "web_search";
      readonly max_uses?: number;
      readonly allowed_domains?: readonly string[];
      readonly blocked_domains?: readonly string[];
      readonly user_location?: UserLocation;
      /** Only pages of this time. Only the Gemini API takes it. */
      readonly time_range?: TimeRange;
    }
  | {
      readonly kind: "web_fetch";
      readonly max_uses?: number;
      readonly allowed_domains?: readonly string[];
      readonly blocked_domains?: readonly string[];
      /** Most tokens of a page the model gets to read. */
      readonly max_content_tokens?: number;
    }
  | {
      readonly kind: "code_execution";
      /** The id of an earlier container, whose files are still there: `responseContainerId`. */
      readonly container?: string;
    }
  | {
      readonly kind: "file_search";
      /** The provider's ids or names of the places that hold the files. */
      readonly stores: readonly string[];
      readonly max_results?: number;
      /** Limits the files, in the provider's own form: an object on `openai`, a string on `gemini`. */
      readonly filter?: string | JsonObject;
    }
  | {
      readonly kind: "mcp";
      /** The servers the provider connects to, lists the tools of and calls itself. */
      readonly servers: readonly McpServer[];
    }
  | {
      /**
       * The model searches the deferred tools and MCP servers (`defer_loading`) and loads the
       * ones it needs.
       */
      readonly kind: "tool_search";
    };

/** The screen the caller has for the model. */
export type ComputerEnvironment = "browser" | "mobile" | "desktop";

export const ALL_COMPUTER_ENVIRONMENTS = allOf<ComputerEnvironment>({ browser: true, mobile: true, desktop: true });

/** Gives the model the provider's own actions on a screen. The caller carries them out. */
export interface ComputerUse {
  readonly environment: ComputerEnvironment;
  /** Actions the model may not take, by the provider's own names. */
  readonly excluded_actions?: readonly string[];
}

export type ToolChoice =
  | { readonly kind: "auto" }
  | { readonly kind: "none" }
  | { readonly kind: "required" }
  | { readonly kind: "tool"; readonly name: string };

export type ResponseFormat =
  | { readonly kind: "auto" }
  | { readonly kind: "json_schema"; readonly name: string; readonly schema: JsonValue };

export interface Sampling {
  readonly temperature?: number;
  readonly top_p?: number;
  readonly top_k?: number;
}

export type ReasoningEffort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

export const ALL_REASONING_EFFORTS = allOf<ReasoningEffort>({
  none: true,
  minimal: true,
  low: true,
  medium: true,
  high: true,
  xhigh: true,
  max: true,
});

export interface LlmRequest {
  readonly model: string;
  readonly messages: readonly Message[];
  readonly max_tokens: number;
  readonly tools: readonly ToolDefinition[];
  /** Tools the provider runs itself; omitted from the JSON form when empty. */
  readonly provider_tools?: readonly ProviderTool[];
  readonly computer_use?: ComputerUse;
  readonly tool_choice?: ToolChoice;
  readonly response_format: ResponseFormat;
  readonly sampling: Sampling;
  readonly reasoning?: ReasoningEffort;
  /** Ask the provider to cache the prompt; omitted from the JSON form when `false`. */
  readonly prompt_caching?: boolean;
  /** Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7). */
  readonly provider_options?: JsonObject;
}

export interface LlmRequestInput {
  readonly model: string;
  readonly messages: readonly Message[];
  readonly max_tokens: number;
  readonly tools?: readonly ToolDefinition[];
  readonly provider_tools?: readonly ProviderTool[];
  readonly computer_use?: ComputerUse;
  readonly tool_choice?: ToolChoice;
  readonly response_format?: ResponseFormat;
  readonly sampling?: Sampling;
  readonly reasoning?: ReasoningEffort;
  readonly prompt_caching?: boolean;
  readonly provider_options?: JsonObject;
}

export function createRequest(input: LlmRequestInput): LlmRequest {
  return {
    model: input.model,
    messages: input.messages,
    max_tokens: input.max_tokens,
    tools: input.tools ?? [],
    ...(input.provider_tools !== undefined && input.provider_tools.length > 0
      ? { provider_tools: input.provider_tools }
      : {}),
    ...(input.computer_use !== undefined ? { computer_use: input.computer_use } : {}),
    ...(input.tool_choice !== undefined ? { tool_choice: input.tool_choice } : {}),
    response_format: input.response_format ?? { kind: "auto" },
    sampling: input.sampling ?? {},
    ...(input.reasoning !== undefined ? { reasoning: input.reasoning } : {}),
    ...(input.prompt_caching === true ? { prompt_caching: true } : {}),
    ...providerOptions(input, "LlmRequest"),
  };
}

export type SafetyCategory =
  | { readonly kind: "safety" }
  | { readonly kind: "recitation" }
  | { readonly kind: "blocklist" }
  | { readonly kind: "prohibited_content" }
  | { readonly kind: "sensitive_pii" }
  | { readonly kind: "cyber" }
  | { readonly kind: "bio" }
  | { readonly kind: "frontier_llm" }
  | { readonly kind: "general_harms" }
  | { readonly kind: "other"; readonly reason: string };

export type FinishReason =
  | { readonly kind: "end_turn" }
  | { readonly kind: "max_tokens" }
  | { readonly kind: "stop_sequence" }
  | { readonly kind: "tool_use" }
  /**
   * The provider stopped in the middle of its own tool calls. Send the answer back as the last
   * message to continue it.
   */
  | { readonly kind: "paused" }
  /**
   * The provider says that the output broke the form it had to have: the schema of the request, or that
   * of a tool call. Discard the answer and run none of its tool calls (spec §2.4).
   */
  | { readonly kind: "malformed_output" }
  | { readonly kind: "filtered"; readonly reason: SafetyCategory };

/** What the provider counted for one call; a count it does not report is absent, never 0 (spec §2.4). */
export interface TokenUsage {
  readonly input_tokens?: number;
  readonly output_tokens?: number;
  /** The part of `input_tokens` read from the provider's cache. */
  readonly cached_tokens?: number;
  /** The part of `input_tokens` written to the provider's cache, which `cached_tokens` does not include. */
  readonly cache_write_tokens?: number;
  /** Searches the provider reports. */
  readonly web_search_requests?: number;
  /**
   * What else the provider's usage says, as received, by the provider's own names. Absent when there is
   * nothing, and always in the events of an observer or a limiter.
   */
  readonly vendor?: JsonObject;
}

export interface UpstreamRoute {
  readonly settled_cost_usd?: string;
  readonly provider_receipt?: string;
}

export interface LlmResponse {
  readonly content: readonly ContentBlock[];
  readonly finish_reason: FinishReason;
  /** Absent when the provider reports no count. */
  readonly usage?: TokenUsage;
  readonly model_id: string;
  /** The service tier the provider says served the call, in its own word; absent when it names none. */
  readonly service_tier?: string;
  readonly upstream_route?: UpstreamRoute;
}

/** Concatenates all `text` content blocks in wire arrival order (`""` if none). */
export function responseText(resp: LlmResponse): string {
  let out = "";
  for (const block of resp.content) {
    switch (block.kind) {
      case "text":
        out += block.text;
        break;
      case "image":
      case "document":
      case "tool_use":
      case "tool_result":
      case "thinking":
      case "redacted_thinking":
      case "provider_tool":
        break;
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return out;
}

/** Concatenates all `thinking` block texts in wire arrival order (excludes `redacted_thinking`). */
export function responseThinking(resp: LlmResponse): string {
  let out = "";
  for (const block of resp.content) {
    switch (block.kind) {
      case "thinking":
        out += block.text;
        break;
      case "text":
      case "image":
      case "document":
      case "tool_use":
      case "tool_result":
      case "redacted_thinking":
      case "provider_tool":
        break;
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return out;
}

/** Returns all `tool_use` blocks in wire arrival order. */
export function responseToolUses(
  resp: LlmResponse,
): readonly Extract<ContentBlock, { kind: "tool_use" }>[] {
  const out: Extract<ContentBlock, { kind: "tool_use" }>[] = [];
  for (const block of resp.content) {
    switch (block.kind) {
      case "tool_use":
        out.push(block);
        break;
      case "text":
      case "image":
      case "document":
      case "tool_result":
      case "thinking":
      case "redacted_thinking":
      case "provider_tool":
        break;
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return out;
}

/**
 * The id of the container the provider ran code in, from the last block that names one. Send it as
 * the `container` of `code_execution` to go on with the same files.
 */
export function responseContainerId(resp: LlmResponse): string | undefined {
  return resp.content.map(blockContainerId).findLast((id) => id !== undefined);
}

function blockContainerId(block: ContentBlock): string | undefined {
  if (block.kind !== "provider_tool") {
    return undefined;
  }
  const { provider, data } = block;
  let id: JsonValue | undefined;
  switch (provider) {
    case "anthropic": {
      const container = data["container"];
      id = isPlainObject(container) ? (container as JsonObject)["id"] : undefined;
      break;
    }
    case "openai":
      id = data["container_id"];
      break;
    case "gemini":
    case "openrouter":
    case "openai_compatible":
    case "system_one":
      return undefined;
    default:
      return assertNever(provider, "unhandled ProviderKind");
  }
  return typeof id === "string" ? id : undefined;
}

/** Projects an `LlmResponse` into a verbatim `assistant` `Message` preserving signatures/encrypted payloads. */
export function toAssistantMessage(resp: LlmResponse): Message {
  return {
    role: "assistant",
    content: [...resp.content],
  };
}

/**
 * Each escape of JSON text, read from the left: a backslash and what it escapes, so an escaped backslash is passed
 * whole and never starts a `\u`, and a surrogate pair is passed whole. Group 1 is the hex digits of a lone surrogate.
 */
export const JSON_ESCAPES =
  /\\(?:u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|u([dD][89a-fA-F][0-9a-fA-F]{2})|[^])/g;

/** Whether JSON text writes a lone surrogate as an escape in a string or key. */
export function hasLoneSurrogate(json: string): boolean {
  // Almost no text holds an escape of a surrogate, and this test is much cheaper than the scan.
  if (!/\\u[dD][89a-fA-F]/.test(json)) {
    return false;
  }
  for (const [, hex] of json.matchAll(JSON_ESCAPES)) {
    if (hex !== undefined) {
      return true;
    }
  }
  return false;
}

/** Refuses JSON text with a lone surrogate, which no UTF-8 text can hold (spec §7, "Text in vendor JSON"). */
function requireNoLoneSurrogate(json: string): void {
  if (!json.isWellFormed() || hasLoneSurrogate(json)) {
    throw new SyntaxError("JSON string with a lone surrogate");
  }
}

/**
 * Parses JSON that is the caller's data: tool arguments, or the response text `responseParseJson`
 * reads. A number no finite double can hold (`1e400`, which `JSON.parse` turns into `Infinity`)
 * and a string or key with a lone surrogate throw, so callers fail them as malformed JSON (spec §7,
 * common response rules).
 */
export function parseJson(text: string): unknown {
  requireNoLoneSurrogate(text);
  return JSON.parse(text, (_key: string, value: unknown): unknown => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new SyntaxError("JSON number out of range for a double");
    }
    return value;
  });
}

/**
 * What `parseJson` and `parseWireJson` refused, in words. The message of a `SyntaxError` quotes a piece of the text,
 * which can be a part of a key the vendor repeats (spec §2.6): it is left out.
 */
export function jsonProblem(err: unknown): string {
  if (err instanceof SyntaxError) {
    return "the text is not valid JSON";
  }
  return err instanceof Error ? err.message : String(err);
}

/**
 * Parses a vendor body or an SSE event's data like `parseJson`, and also records each whole number
 * written with a fraction or an exponent (`12.0`, `1e2`), so `writtenAsInteger` can refuse it as a
 * count (spec §7).
 */
export function parseWireJson(text: string): unknown {
  requireNoLoneSurrogate(text);
  return JSON.parse(
    text,
    function (this: unknown, key: string, value: unknown, context?: { source?: string }): unknown {
      if (typeof value === "number") {
        if (!Number.isFinite(value)) {
          throw new SyntaxError("JSON number out of range for a double");
        }
        // Only a whole number can pass for an integer; any other number is refused by its value.
        if (Number.isInteger(value) && /[.eE]/.test(context?.source ?? "") && isObject(this)) {
          let keys = NON_INTEGER_LEXEMES.get(this);
          if (keys === undefined) {
            keys = new Set();
            NON_INTEGER_LEXEMES.set(this, keys);
          }
          keys.add(key);
        }
      }
      return value;
    },
  );
}

/**
 * The keys whose number `parseWireJson` read from a fraction or an exponent (`12.0`, `1e2`), by the
 * object or array holding them: `JSON.parse` gives `12.0` the same value as `12`, and only the
 * written form says it is not an integer (spec §7).
 */
const NON_INTEGER_LEXEMES = new WeakMap<object, Set<string>>();

let sourceTextAccess: boolean | undefined;

/**
 * Fails with `configuration` on a runtime whose `JSON.parse` does not expose the written form of
 * a number (source text access, Node.js 24 and later): there `parseWireJson` would read `12.0` as an
 * integer, unlike every other language. Every provider that reads a vendor body checks it when it
 * is built, before any request; the answer is kept after the first check.
 */
export function requireSourceTextAccess(): void {
  sourceTextAccess ??=
    JSON.parse(
      "1.0",
      (_key: string, _value: unknown, context?: { source?: string }): unknown => context?.source,
    ) === "1.0";
  if (!sourceTextAccess) {
    throw LlmClientError.configuration(
      "@descoped/llm-client needs JSON.parse source text access (Node.js 24 or later)",
    );
  }
}

function isObject(value: unknown): value is object {
  return typeof value === "object" && value !== null;
}

/** False when `parseWireJson` read `holder[key]` from a number written with a fraction or an exponent. */
export function writtenAsInteger(holder: object, key: string): boolean {
  return NON_INTEGER_LEXEMES.get(holder)?.has(key) !== true;
}

/**
 * The text of the final answer: without what a model wrote between the calls of a provider's tools before it
 * (`spec/v0.3.md` §4.3).
 */
function finalText(resp: LlmResponse): string {
  let out = "";
  let afterTool = false;
  for (const block of resp.content) {
    switch (block.kind) {
      case "text":
        if (block.phase !== "commentary") {
          out = afterTool ? block.text : out + block.text;
          afterTool = false;
        }
        break;
      case "provider_tool":
        afterTool = true;
        break;
      case "image":
      case "document":
      case "tool_use":
      case "tool_result":
      case "thinking":
      case "redacted_thinking":
        break;
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return out;
}

/**
 * Strictly parses the text of the final answer as JSON (NO markdown-fence stripping).
 * Throws `LlmClientError.parse(...)` on empty, fenced, or invalid JSON, and on an answer that ended as
 * `malformed_output`, whatever its text is.
 */
export function responseParseJson(resp: LlmResponse): JsonValue {
  if (resp.finish_reason.kind === "malformed_output") {
    throw LlmClientError.parse("the provider says that the output is malformed");
  }
  const raw = finalText(resp);
  if (raw.trim().length === 0) {
    throw LlmClientError.parse("response contains no JSON text");
  }
  try {
    return parseJson(raw) as JsonValue;
  } catch (err) {
    throw LlmClientError.parse(`invalid JSON in response text: ${jsonProblem(err)}`);
  }
}

/**
 * What a provider's `Chat` can send, the same for every model (`spec/v0.3.md` §2.5). A plain completion needs no
 * capability: a provider that has a `chat` can do one.
 */
export type ChatCapability =
  | "streaming"
  | "tool_use"
  | "structured_outputs"
  | "prompt_caching"
  | "web_search"
  | "web_fetch"
  | "code_execution"
  | "file_search"
  | "mcp"
  | "tool_search"
  | "computer_use"
  | "multiple_opening_system_messages"
  | "later_system_message";

export const ALL_CHAT_CAPABILITIES = allOf<ChatCapability>({
  streaming: true,
  tool_use: true,
  structured_outputs: true,
  prompt_caching: true,
  web_search: true,
  web_fetch: true,
  code_execution: true,
  file_search: true,
  mcp: true,
  tool_search: true,
  computer_use: true,
  multiple_opening_system_messages: true,
  later_system_message: true,
});

export interface ModelSpec {
  readonly provider: string;
  readonly id: string;
  readonly aliases: readonly string[];
  readonly display_name?: string;
  readonly context_window: number;
  readonly max_output: number;
  readonly capabilities: ReadonlySet<ChatCapability>;
  readonly supported_reasoning: readonly ReasoningEffort[];
}

/**
 * One model as its provider publishes it in the model list (`spec/v0.3.md` §2.5). An absent field
 * means the provider does not publish the fact, never that the model lacks it.
 */
export interface ModelInfo {
  readonly id: string;
  readonly display_name?: string;
  readonly context_window?: number;
  readonly max_output?: number;
  /**
   * Kinds of data the model takes: `text`, `image`, `audio`, `video`, `document`, or the provider's
   * own name for anything else.
   */
  readonly input_modalities?: readonly string[];
  /** Kinds of data the model gives, named as in `input_modalities`. */
  readonly output_modalities?: readonly string[];
  /** Published levels that `LlmRequest.reasoning` can set on this model. */
  readonly reasoning_efforts?: readonly ReasoningEffort[];
  readonly tool_use?: boolean;
  readonly structured_outputs?: boolean;
  /** Whether the model takes the `web_search` provider tool. */
  readonly web_search?: boolean;
  /** Whether the model takes the `code_execution` provider tool. */
  readonly code_execution?: boolean;
}

export type StreamingChunk =
  /** A piece of answer text, with the `phase` of its block. */
  | { readonly kind: "text_delta"; readonly text: string; readonly phase?: string }
  /** The opaque signature of the current text block, which closes it (Gemini). */
  | { readonly kind: "text_signature"; readonly signature: string }
  /** Closes the current text block; sent only when another one follows directly. */
  | { readonly kind: "text_stop" }
  /** A source of the current text block, or of the last one when none is open. */
  | { readonly kind: "citation"; readonly citation: Citation }
  | { readonly kind: "thinking_delta"; readonly text: string }
  | {
      readonly kind: "thinking_signature";
      readonly provider: ProviderKind;
      readonly signature: string;
    }
  | {
      readonly kind: "thinking_encrypted";
      readonly provider: ProviderKind;
      readonly encrypted: string;
    }
  /** Closes the current reasoning block; sent only when another one follows directly. */
  | { readonly kind: "thinking_stop" }
  | { readonly kind: "redacted_thinking"; readonly data: string }
  /** A whole `provider_tool` block. */
  | {
      readonly kind: "provider_tool";
      readonly provider: ProviderKind;
      readonly data: JsonObject;
    }
  | {
      readonly kind: "tool_use_start";
      readonly id: string;
      readonly name: string;
      readonly toolset?: string;
      readonly namespace?: string;
    }
  | { readonly kind: "tool_use_delta"; readonly partial_args: string }
  | { readonly kind: "tool_use_signature"; readonly signature: string }
  | { readonly kind: "tool_use_stop" }
  | {
      readonly kind: "message_delta";
      readonly finish_reason?: FinishReason;
      readonly usage?: TokenUsage;
      readonly service_tier?: string;
    }
  | { readonly kind: "model_id"; readonly model: string }
  | { readonly kind: "upstream_route"; readonly route: UpstreamRoute };

// ---------------------------------------------------------------------------
// Strict runtime JSON/plain-object validators (fail closed on unknown keys)
// ---------------------------------------------------------------------------

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The entry for an object literal, or nothing when there is no value. */
export function defined<K extends string, V>(key: K, value: V | undefined): { readonly [P in K]?: V } {
  return (value === undefined ? {} : { [key]: value }) as { readonly [P in K]?: V };
}

export function assertObject(value: unknown, label: string): Record<string, unknown> {
  if (!isPlainObject(value)) {
    throw LlmClientError.configuration(`${label} must be a JSON object`);
  }
  return value;
}

export function rejectUnknownKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  label: string,
): void {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw LlmClientError.configuration(`unknown field '${key}' on ${label}`);
    }
  }
}

export function requireString(obj: Record<string, unknown>, field: string, label: string): string {
  const v = obj[field];
  if (typeof v !== "string") {
    throw LlmClientError.configuration(`${label}.${field} must be a string`);
  }
  return v;
}

export function optionalString(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): string | undefined {
  const v = obj[field];
  if (v === undefined || v === null) {
    return undefined;
  }
  if (typeof v !== "string") {
    throw LlmClientError.configuration(`${label}.${field} must be a string`);
  }
  return v;
}

function requireBoolean(obj: Record<string, unknown>, field: string, label: string): boolean {
  const v = obj[field];
  if (typeof v !== "boolean") {
    throw LlmClientError.configuration(`${label}.${field} must be a boolean`);
  }
  return v;
}

export function optionalBoolean(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): boolean | undefined {
  return optionalField(obj, field, () => requireBoolean(obj, field, label));
}

/** The largest value of a count a caller sets, the same in every language (spec §2.4). */
export const MAX_COUNT = 2_147_483_647;

/** An integer from 0 to `max`; without one, to the largest that every JSON reader holds exactly (spec §1.5). */
export function requireNonNegInt(
  obj: Record<string, unknown>,
  field: string,
  label: string,
  max: number = Number.MAX_SAFE_INTEGER,
): number {
  const v = obj[field];
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0 || v > max) {
    throw LlmClientError.configuration(`${label}.${field} must be an integer from 0 to ${max}`);
  }
  return v;
}

export function optionalNonNegInt(
  obj: Record<string, unknown>,
  field: string,
  label: string,
  max?: number,
): number | undefined {
  return optionalField(obj, field, () => requireNonNegInt(obj, field, label, max));
}

/** A count a caller sets, `undefined` when it is unset: at most `MAX_COUNT`. */
function optionalCount(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): number | undefined {
  return optionalNonNegInt(obj, field, label, MAX_COUNT);
}

export function optionalFiniteNumber(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): number | undefined {
  const v = obj[field];
  if (v === undefined || v === null) {
    return undefined;
  }
  if (typeof v !== "number" || !Number.isFinite(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be a finite number`);
  }
  return v;
}

export function requireFiniteNumber(obj: Record<string, unknown>, field: string, label: string): number {
  const v = optionalFiniteNumber(obj, field, label);
  if (v === undefined) {
    throw LlmClientError.configuration(`${label}.${field} must be a finite number`);
  }
  return v;
}

export function optionalArray(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): readonly unknown[] | undefined {
  const v = obj[field];
  if (v === undefined || v === null) {
    return undefined;
  }
  if (!Array.isArray(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be an array`);
  }
  return v;
}

/** A field that may be absent or `null`, parsed when it is given. */
export function optionalField<T>(
  obj: Record<string, unknown>,
  field: string,
  parse: (value: unknown) => T,
): T | undefined {
  const v = obj[field];
  return v === undefined || v === null ? undefined : parse(v);
}

function isJsonValue(value: unknown): value is JsonValue {
  return walkJson("configuration", () => isJson(value));
}

function isJson(value: unknown): boolean {
  if (
    value === null ||
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value))
  ) {
    return true;
  }
  if (Array.isArray(value)) {
    return value.every(isJson);
  }
  if (isPlainObject(value)) {
    return Object.values(value).every(isJson);
  }
  return false;
}

export function requireJsonObject(obj: Record<string, unknown>, field: string, label: string): JsonObject {
  const v = obj[field];
  if (!isPlainObject(v) || !isJsonValue(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be a JSON object`);
  }
  return v;
}

/** `provider_options` as a JSON object; absent or `null` is none. */
export function readProviderOptions(obj: object, label: string): JsonObject | undefined {
  const fields = obj as Record<string, unknown>;
  const given = fields["provider_options"] ?? undefined;
  return given === undefined ? undefined : requireJsonObject(fields, "provider_options", label);
}

/** The field for an object literal; empty options count as none. */
export function providerOptions(obj: object, label: string): { provider_options?: JsonObject } {
  const options = readProviderOptions(obj, label);
  return options !== undefined && Object.keys(options).length > 0
    ? { provider_options: options }
    : {};
}

function requireJsonValue(obj: Record<string, unknown>, field: string, label: string): JsonValue {
  const v = obj[field];
  if (!isJsonValue(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be a valid JSON value`);
  }
  return v;
}

/** A JSON Schema: a JSON object (spec §2.4). */
function requireSchema(obj: Record<string, unknown>, field: string, label: string): JsonValue {
  const v = requireJsonValue(obj, field, label);
  if (!isPlainObject(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be a JSON object`);
  }
  return v;
}

const ROLE_SET: ReadonlySet<string> = new Set(ALL_ROLES);
const REASONING_SET: ReadonlySet<string> = new Set(ALL_REASONING_EFFORTS);
const CAPABILITY_SET: ReadonlySet<string> = new Set(ALL_CHAT_CAPABILITIES);

export function isReasoningEffort(value: unknown): value is ReasoningEffort {
  return typeof value === "string" && REASONING_SET.has(value);
}

export function isChatCapability(value: unknown): value is ChatCapability {
  return typeof value === "string" && CAPABILITY_SET.has(value);
}

export function parseRole(value: unknown): Role {
  if (typeof value === "string" && ROLE_SET.has(value)) {
    return value as Role;
  }
  throw LlmClientError.configuration(`invalid role '${String(value)}'`);
}

export function parseReasoningEffort(value: unknown): ReasoningEffort {
  if (isReasoningEffort(value)) {
    return value;
  }
  throw LlmClientError.configuration(`invalid reasoning effort '${String(value)}'`);
}

export function parseChatCapability(value: unknown): ChatCapability {
  if (isChatCapability(value)) {
    return value;
  }
  throw LlmClientError.configuration(`invalid capability '${String(value)}'`);
}

const CONTENT_TEXT_KEYS = new Set(["kind", "text", "citations", "phase", "signature"]);
const CONTENT_PROVIDER_TOOL_KEYS = new Set(["kind", "provider", "data"]);
const CITATION_KEYS = new Set([
  "url",
  "file_id",
  "container_id",
  "title",
  "cited_text",
  "page",
  "start",
  "end",
  "encrypted",
]);
const CONTENT_IMAGE_KEYS = new Set(["kind", "source"]);
const CONTENT_DOCUMENT_KEYS = new Set(["kind", "source", "filename"]);
const SOURCE_BASE64_KEYS = new Set(["kind", "media_type", "data"]);
const SOURCE_URL_KEYS = new Set(["kind", "url"]);
const CONTENT_TOOL_USE_KEYS = new Set([
  "kind",
  "id",
  "name",
  "input",
  "toolset",
  "signature",
  "namespace",
]);
const CONTENT_TOOL_RESULT_KEYS = new Set([
  "kind",
  "tool_use_id",
  "output",
  "is_error",
  "media",
  "data",
]);
const CONTENT_THINKING_KEYS = new Set(["kind", "text", "signature", "encrypted", "provider"]);
const CONTENT_REDACTED_KEYS = new Set(["kind", "data"]);

export function parseMediaSource(value: unknown): MediaSource {
  const obj = assertObject(value, "MediaSource");
  const kind = requireString(obj, "kind", "MediaSource");
  switch (kind) {
    case "base64":
      rejectUnknownKeys(obj, SOURCE_BASE64_KEYS, "MediaSource.base64");
      return {
        kind: "base64",
        media_type: requireString(obj, "media_type", "MediaSource.base64"),
        data: requireString(obj, "data", "MediaSource.base64"),
      };
    case "url":
      rejectUnknownKeys(obj, SOURCE_URL_KEYS, "MediaSource.url");
      return { kind: "url", url: requireString(obj, "url", "MediaSource.url") };
    default:
      throw LlmClientError.configuration(`unknown MediaSource kind '${kind}'`);
  }
}

function parseProviderKind(value: unknown): ProviderKind {
  if (isProviderKind(value)) {
    return value;
  }
  throw LlmClientError.configuration(`invalid provider kind '${String(value)}'`);
}

export function parseCitation(value: unknown): Citation {
  const obj = assertObject(value, "Citation");
  rejectUnknownKeys(obj, CITATION_KEYS, "Citation");
  const url = optionalString(obj, "url", "Citation");
  const file_id = optionalString(obj, "file_id", "Citation");
  const container_id = optionalString(obj, "container_id", "Citation");
  const title = optionalString(obj, "title", "Citation");
  const cited_text = optionalString(obj, "cited_text", "Citation");
  const page = optionalNonNegInt(obj, "page", "Citation");
  const start = optionalNonNegInt(obj, "start", "Citation");
  const end = optionalNonNegInt(obj, "end", "Citation");
  const encrypted = optionalString(obj, "encrypted", "Citation");
  return {
    ...(url !== undefined ? { url } : {}),
    ...(file_id !== undefined ? { file_id } : {}),
    ...(container_id !== undefined ? { container_id } : {}),
    ...(title !== undefined ? { title } : {}),
    ...(cited_text !== undefined ? { cited_text } : {}),
    ...(page !== undefined ? { page } : {}),
    ...(start !== undefined ? { start } : {}),
    ...(end !== undefined ? { end } : {}),
    ...(encrypted !== undefined ? { encrypted } : {}),
  };
}

function parseMediaBlock(value: unknown): MediaBlock {
  const block = parseContentBlock(value);
  if (block.kind !== "image" && block.kind !== "document") {
    throw LlmClientError.configuration(
      "the media of a tool result holds only image and document blocks",
    );
  }
  return block;
}

export function parseContentBlock(value: unknown): ContentBlock {
  const obj = assertObject(value, "ContentBlock");
  const kind = requireString(obj, "kind", "ContentBlock");
  switch (kind) {
    case "text":
      rejectUnknownKeys(obj, CONTENT_TEXT_KEYS, "ContentBlock.text");
      return citedText(
        requireString(obj, "text", "ContentBlock.text"),
        (optionalArray(obj, "citations", "ContentBlock.text") ?? []).map(parseCitation),
        optionalString(obj, "phase", "ContentBlock.text"),
        optionalString(obj, "signature", "ContentBlock.text"),
      );
    case "image":
      rejectUnknownKeys(obj, CONTENT_IMAGE_KEYS, "ContentBlock.image");
      return { kind: "image", source: parseMediaSource(obj["source"]) };
    case "document":
      rejectUnknownKeys(obj, CONTENT_DOCUMENT_KEYS, "ContentBlock.document");
      return documentBlock(
        parseMediaSource(obj["source"]),
        optionalString(obj, "filename", "ContentBlock.document"),
      );
    case "tool_use": {
      rejectUnknownKeys(obj, CONTENT_TOOL_USE_KEYS, "ContentBlock.tool_use");
      const sig = optionalString(obj, "signature", "ContentBlock.tool_use");
      const toolset = optionalString(obj, "toolset", "ContentBlock.tool_use");
      const namespace = optionalString(obj, "namespace", "ContentBlock.tool_use");
      return {
        kind: "tool_use",
        id: requireString(obj, "id", "ContentBlock.tool_use"),
        name: requireString(obj, "name", "ContentBlock.tool_use"),
        input: requireJsonObject(obj, "input", "ContentBlock.tool_use"),
        ...(toolset !== undefined ? { toolset } : {}),
        ...(sig !== undefined ? { signature: sig } : {}),
        ...(namespace !== undefined ? { namespace } : {}),
      };
    }
    case "tool_result":
      rejectUnknownKeys(obj, CONTENT_TOOL_RESULT_KEYS, "ContentBlock.tool_result");
      return toolResultBlock(
        requireString(obj, "tool_use_id", "ContentBlock.tool_result"),
        requireString(obj, "output", "ContentBlock.tool_result"),
        requireBoolean(obj, "is_error", "ContentBlock.tool_result"),
        (optionalArray(obj, "media", "ContentBlock.tool_result") ?? []).map(parseMediaBlock),
        obj["data"] === undefined || obj["data"] === null
          ? undefined
          : requireJsonObject(obj, "data", "ContentBlock.tool_result"),
      );
    case "thinking": {
      rejectUnknownKeys(obj, CONTENT_THINKING_KEYS, "ContentBlock.thinking");
      const sig = optionalString(obj, "signature", "ContentBlock.thinking");
      const enc = optionalString(obj, "encrypted", "ContentBlock.thinking");
      const provider = obj["provider"] ?? undefined;
      return {
        kind: "thinking",
        text: requireString(obj, "text", "ContentBlock.thinking"),
        ...(sig !== undefined ? { signature: sig } : {}),
        ...(enc !== undefined ? { encrypted: enc } : {}),
        ...(provider !== undefined ? { provider: parseProviderKind(provider) } : {}),
      };
    }
    case "redacted_thinking":
      rejectUnknownKeys(obj, CONTENT_REDACTED_KEYS, "ContentBlock.redacted_thinking");
      return {
        kind: "redacted_thinking",
        data: requireString(obj, "data", "ContentBlock.redacted_thinking"),
      };
    case "provider_tool":
      rejectUnknownKeys(obj, CONTENT_PROVIDER_TOOL_KEYS, "ContentBlock.provider_tool");
      return {
        kind: "provider_tool",
        provider: parseProviderKind(obj["provider"]),
        data: requireJsonObject(obj, "data", "ContentBlock.provider_tool"),
      };
    default:
      throw LlmClientError.configuration(`unknown ContentBlock kind '${kind}'`);
  }
}

const MESSAGE_KEYS = new Set(["role", "content"]);

export function parseMessage(value: unknown): Message {
  const obj = assertObject(value, "Message");
  rejectUnknownKeys(obj, MESSAGE_KEYS, "Message");
  const role = parseRole(obj["role"]);
  const rawContent = obj["content"];
  if (!Array.isArray(rawContent)) {
    throw LlmClientError.configuration("Message.content must be an array");
  }
  return { role, content: rawContent.map(parseContentBlock) };
}

const TOOL_DEF_KEYS = new Set(["name", "description", "input_schema", "strict", "defer_loading"]);

export function parseToolDefinition(value: unknown): ToolDefinition {
  const obj = assertObject(value, "ToolDefinition");
  rejectUnknownKeys(obj, TOOL_DEF_KEYS, "ToolDefinition");
  return {
    name: requireString(obj, "name", "ToolDefinition"),
    description: requireString(obj, "description", "ToolDefinition"),
    input_schema: requireSchema(obj, "input_schema", "ToolDefinition"),
    ...(obj["strict"] !== undefined && obj["strict"] !== null
      ? { strict: requireBoolean(obj, "strict", "ToolDefinition") }
      : {}),
    ...(obj["defer_loading"] !== undefined && obj["defer_loading"] !== null
      ? { defer_loading: requireBoolean(obj, "defer_loading", "ToolDefinition") }
      : {}),
  };
}

const CODE_EXECUTION_KEYS = new Set(["kind", "container"]);
const FILE_SEARCH_KEYS = new Set(["kind", "stores", "max_results", "filter"]);
const MCP_KEYS = new Set(["kind", "servers"]);
/** No `authorization`: the token is never part of the JSON form, so decoding refuses the key. */
const MCP_SERVER_KEYS = new Set(["name", "url", "allowed_tools", "defer_loading"]);
const TOOL_SEARCH_KEYS = new Set(["kind"]);
const WEB_SEARCH_KEYS = new Set([
  "kind",
  "max_uses",
  "allowed_domains",
  "blocked_domains",
  "user_location",
  "time_range",
]);
const WEB_FETCH_KEYS = new Set([
  "kind",
  "max_uses",
  "allowed_domains",
  "blocked_domains",
  "max_content_tokens",
]);
const USER_LOCATION_KEYS = new Set(["city", "region", "country", "timezone"]);
const TIME_RANGE_KEYS = new Set(["start", "end"]);

function parseTimeRange(value: unknown): TimeRange {
  const obj = assertObject(value, "TimeRange");
  rejectUnknownKeys(obj, TIME_RANGE_KEYS, "TimeRange");
  return {
    start: requireString(obj, "start", "TimeRange"),
    end: requireString(obj, "end", "TimeRange"),
  };
}

function parseUserLocation(value: unknown): UserLocation {
  const obj = assertObject(value, "UserLocation");
  rejectUnknownKeys(obj, USER_LOCATION_KEYS, "UserLocation");
  const city = optionalString(obj, "city", "UserLocation");
  const region = optionalString(obj, "region", "UserLocation");
  const country = optionalString(obj, "country", "UserLocation");
  const timezone = optionalString(obj, "timezone", "UserLocation");
  return {
    ...(city !== undefined ? { city } : {}),
    ...(region !== undefined ? { region } : {}),
    ...(country !== undefined ? { country } : {}),
    ...(timezone !== undefined ? { timezone } : {}),
  };
}

export function parseStrings(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): readonly string[] | undefined {
  return optionalArray(obj, field, label)?.map((domain) => {
    if (typeof domain !== "string") {
      throw LlmClientError.configuration(`${label}.${field} must be an array of strings`);
    }
    return domain;
  });
}

function parseFileFilter(value: unknown): string | JsonObject | undefined {
  if (value === undefined || value === null || typeof value === "string") {
    return value ?? undefined;
  }
  return requireJsonObject({ filter: value }, "filter", "ProviderTool.file_search");
}

function parseMcpServer(value: unknown): McpServer {
  const label = "McpServer";
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, MCP_SERVER_KEYS, label);
  const allowed_tools = parseStrings(obj, "allowed_tools", label);
  return {
    name: requireString(obj, "name", label),
    url: requireString(obj, "url", label),
    ...(allowed_tools !== undefined ? { allowed_tools } : {}),
    ...(obj["defer_loading"] !== undefined && obj["defer_loading"] !== null
      ? { defer_loading: requireBoolean(obj, "defer_loading", label) }
      : {}),
  };
}

export function parseProviderTool(value: unknown): ProviderTool {
  const obj = assertObject(value, "ProviderTool");
  const kind = requireString(obj, "kind", "ProviderTool");
  const label = `ProviderTool.${kind}`;
  const common = (): Omit<Extract<ProviderTool, { kind: "web_search" }>, "kind"> => {
    const max_uses = optionalCount(obj, "max_uses", label);
    const allowed_domains = parseStrings(obj, "allowed_domains", label);
    const blocked_domains = parseStrings(obj, "blocked_domains", label);
    return {
      ...defined("max_uses", max_uses),
      ...defined("allowed_domains", allowed_domains),
      ...defined("blocked_domains", blocked_domains),
    };
  };
  switch (kind) {
    case "web_search": {
      rejectUnknownKeys(obj, WEB_SEARCH_KEYS, label);
      const location = obj["user_location"];
      const range = obj["time_range"];
      return {
        kind,
        ...common(),
        ...(location !== undefined && location !== null
          ? { user_location: parseUserLocation(location) }
          : {}),
        ...(range !== undefined && range !== null ? { time_range: parseTimeRange(range) } : {}),
      };
    }
    case "web_fetch": {
      rejectUnknownKeys(obj, WEB_FETCH_KEYS, label);
      const max_content_tokens = optionalCount(obj, "max_content_tokens", label);
      return { kind, ...common(), ...defined("max_content_tokens", max_content_tokens) };
    }
    case "code_execution": {
      rejectUnknownKeys(obj, CODE_EXECUTION_KEYS, label);
      const container = optionalString(obj, "container", label);
      return { kind, ...defined("container", container) };
    }
    case "file_search": {
      rejectUnknownKeys(obj, FILE_SEARCH_KEYS, label);
      const stores = parseStrings(obj, "stores", label);
      if (stores === undefined) {
        throw LlmClientError.configuration(`${label}.stores is required`);
      }
      const max_results = optionalCount(obj, "max_results", label);
      const filter = parseFileFilter(obj["filter"]);
      return {
        kind,
        stores,
        ...defined("max_results", max_results),
        ...defined("filter", filter),
      };
    }
    case "mcp": {
      rejectUnknownKeys(obj, MCP_KEYS, label);
      const servers = optionalArray(obj, "servers", label);
      if (servers === undefined) {
        throw LlmClientError.configuration(`${label}.servers is required`);
      }
      return { kind, servers: servers.map(parseMcpServer) };
    }
    case "tool_search":
      rejectUnknownKeys(obj, TOOL_SEARCH_KEYS, label);
      return { kind };
    default:
      throw LlmClientError.configuration(`unknown ProviderTool kind '${kind}'`);
  }
}

const COMPUTER_USE_KEYS = new Set(["environment", "excluded_actions"]);

export function parseComputerUse(value: unknown): ComputerUse {
  const obj = assertObject(value, "ComputerUse");
  rejectUnknownKeys(obj, COMPUTER_USE_KEYS, "ComputerUse");
  const name = requireString(obj, "environment", "ComputerUse");
  const environment = ALL_COMPUTER_ENVIRONMENTS.find((known) => known === name);
  if (environment === undefined) {
    throw LlmClientError.configuration(`unknown ComputerUse environment '${name}'`);
  }
  const excluded = parseStrings(obj, "excluded_actions", "ComputerUse") ?? [];
  return { environment, ...(excluded.length > 0 ? { excluded_actions: excluded } : {}) };
}

const TOOL_CHOICE_SIMPLE_KEYS = new Set(["kind"]);
const TOOL_CHOICE_TOOL_KEYS = new Set(["kind", "name"]);

export function parseToolChoice(value: unknown): ToolChoice {
  const obj = assertObject(value, "ToolChoice");
  const kind = requireString(obj, "kind", "ToolChoice");
  switch (kind) {
    case "auto":
    case "none":
    case "required":
      rejectUnknownKeys(obj, TOOL_CHOICE_SIMPLE_KEYS, `ToolChoice.${kind}`);
      return { kind };
    case "tool":
      rejectUnknownKeys(obj, TOOL_CHOICE_TOOL_KEYS, "ToolChoice.tool");
      return { kind: "tool", name: requireString(obj, "name", "ToolChoice.tool") };
    default:
      throw LlmClientError.configuration(`unknown ToolChoice kind '${kind}'`);
  }
}

const RESPONSE_FORMAT_AUTO_KEYS = new Set(["kind"]);
const RESPONSE_FORMAT_SCHEMA_KEYS = new Set(["kind", "name", "schema"]);

export function parseResponseFormat(value: unknown): ResponseFormat {
  const obj = assertObject(value, "ResponseFormat");
  const kind = requireString(obj, "kind", "ResponseFormat");
  switch (kind) {
    case "auto":
      rejectUnknownKeys(obj, RESPONSE_FORMAT_AUTO_KEYS, "ResponseFormat.auto");
      return { kind: "auto" };
    case "json_schema":
      rejectUnknownKeys(obj, RESPONSE_FORMAT_SCHEMA_KEYS, "ResponseFormat.json_schema");
      return {
        kind: "json_schema",
        name: requireString(obj, "name", "ResponseFormat.json_schema"),
        schema: requireSchema(obj, "schema", "ResponseFormat.json_schema"),
      };
    default:
      throw LlmClientError.configuration(`unknown ResponseFormat kind '${kind}'`);
  }
}

const SAMPLING_KEYS = new Set(["temperature", "top_p", "top_k"]);

export function parseSampling(value: unknown): Sampling {
  const obj = assertObject(value, "Sampling");
  rejectUnknownKeys(obj, SAMPLING_KEYS, "Sampling");
  const temperature = optionalFiniteNumber(obj, "temperature", "Sampling");
  const top_p = optionalFiniteNumber(obj, "top_p", "Sampling");
  const top_k = optionalCount(obj, "top_k", "Sampling");
  return {
    ...(temperature !== undefined ? { temperature } : {}),
    ...(top_p !== undefined ? { top_p } : {}),
    ...(top_k !== undefined ? { top_k } : {}),
  };
}

const REQUEST_KEYS = new Set([
  "model",
  "messages",
  "max_tokens",
  "tools",
  "provider_tools",
  "computer_use",
  "tool_choice",
  "response_format",
  "sampling",
  "reasoning",
  "prompt_caching",
  "provider_options",
]);

export function parseLlmRequest(value: unknown): LlmRequest {
  const obj = assertObject(value, "LlmRequest");
  rejectUnknownKeys(obj, REQUEST_KEYS, "LlmRequest");
  const model = requireString(obj, "model", "LlmRequest");
  const rawMessages = obj["messages"];
  if (!Array.isArray(rawMessages)) {
    throw LlmClientError.configuration("LlmRequest.messages must be an array");
  }
  const messages = rawMessages.map(parseMessage);
  const max_tokens = requireNonNegInt(obj, "max_tokens", "LlmRequest", MAX_COUNT);

  const tools: readonly ToolDefinition[] = (optionalArray(obj, "tools", "LlmRequest") ?? []).map(
    parseToolDefinition,
  );
  const provider_tools = (optionalArray(obj, "provider_tools", "LlmRequest") ?? []).map(
    parseProviderTool,
  );
  const computer_use = optionalField(obj, "computer_use", parseComputerUse);
  const tool_choice = optionalField(obj, "tool_choice", parseToolChoice);
  const response_format: ResponseFormat =
    optionalField(obj, "response_format", parseResponseFormat) ?? { kind: "auto" };
  const sampling: Sampling = optionalField(obj, "sampling", parseSampling) ?? {};
  const reasoning = optionalField(obj, "reasoning", parseReasoningEffort);
  const prompt_caching =
    optionalBoolean(obj, "prompt_caching", "LlmRequest") ?? false;

  return {
    model,
    messages,
    max_tokens,
    tools,
    ...(provider_tools.length > 0 ? { provider_tools } : {}),
    ...defined("computer_use", computer_use),
    ...defined("tool_choice", tool_choice),
    response_format,
    sampling,
    ...defined("reasoning", reasoning),
    ...(prompt_caching ? { prompt_caching } : {}),
    ...providerOptions(obj, "LlmRequest"),
  };
}

/** Texts to turn into vectors with `Embedder.embed` (`spec/v0.3.md` §7.2). */
export interface EmbeddingRequest {
  readonly model: string;
  /** The texts, one vector each. Nothing is split: the provider limits how many one call takes. */
  readonly inputs: readonly string[];
  /** Length of the vectors, for a model that can shorten them. */
  readonly dimensions?: number;
  /**
   * What the texts are for, in the provider's own words (Gemini `RETRIEVAL_QUERY`, Cohere through
   * OpenRouter `search_query`). Refused by providers without a field for it.
   */
  readonly input_type?: string;
  /** Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7). */
  readonly provider_options?: JsonObject;
}

export interface EmbeddingResponse {
  /** One vector per text: `embeddings[i]` belongs to `inputs[i]`. */
  readonly embeddings: readonly Float32Array[];
  /** The model the provider names in its answer; absent when it names none. */
  readonly model?: string;
  /** One count for the whole call; absent when the provider reports none. */
  readonly usage?: { readonly input_tokens: number };
  readonly upstream_route?: UpstreamRoute;
}

/** A recording to turn into text with `Transcriber.transcribe` (`spec/v0.3.md` §7.3). */
export interface TranscriptionRequest {
  readonly model: string;
  /** The recording: base64 data of an `audio/*` type, or a URL where the provider fetches one. */
  readonly audio: MediaSource;
  /** The languages that may be spoken, as the provider names them (`en`). Most providers take one. */
  readonly languages?: readonly string[];
  /** Names and terms to expect. */
  readonly vocabulary?: readonly string[];
  /** What the recording is about, in plain text. */
  readonly prompt?: string;
  /** Asks for the start and end of every word. */
  readonly word_timestamps?: boolean;
  /** Asks who says what. */
  readonly speakers?: boolean;
  /** Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7). */
  readonly provider_options?: JsonObject;
}

/** A part of a transcript, as the provider divides it. Times are seconds from the start. */
export interface TranscriptSegment {
  readonly text: string;
  readonly start?: number;
  readonly end?: number;
  /** The provider's label for who speaks. */
  readonly speaker?: string;
  readonly language?: string;
}

/** One word and when it is said, in seconds from the start of the recording. */
export interface TranscriptWord {
  readonly text: string;
  readonly start: number;
  readonly end: number;
  readonly speaker?: string;
}

/** What the provider counted for one `transcribe` call, in seconds or in tokens. */
export interface TranscriptionUsage {
  readonly audio_seconds?: number;
  readonly input_tokens?: number;
  readonly output_tokens?: number;
}

export interface TranscriptionResponse {
  /** The whole transcript; empty when nothing is said. */
  readonly text: string;
  /** The languages the provider found, as it names them. */
  readonly languages: readonly string[];
  /** The parts the provider divides the transcript into; empty when it gives none. */
  readonly segments: readonly TranscriptSegment[];
  /** The words with their times; empty when none were asked for or given. */
  readonly words: readonly TranscriptWord[];
  /** The model the provider names in its answer; absent when it names none. */
  readonly model?: string;
  /** Absent when the provider reports no count. */
  readonly usage?: TranscriptionUsage;
  readonly upstream_route?: UpstreamRoute;
}

const TRANSCRIPTION_REQUEST_KEYS = new Set([
  "model",
  "audio",
  "languages",
  "vocabulary",
  "prompt",
  "word_timestamps",
  "speakers",
  "provider_options",
]);

export function parseTranscriptionRequest(value: unknown): TranscriptionRequest {
  const label = "TranscriptionRequest";
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, TRANSCRIPTION_REQUEST_KEYS, label);
  const texts = (field: "languages" | "vocabulary"): Partial<TranscriptionRequest> => {
    const list = parseStrings(obj, field, label) ?? [];
    return list.length > 0 ? { [field]: list } : {};
  };
  const flag = (field: "word_timestamps" | "speakers"): Partial<TranscriptionRequest> =>
    optionalBoolean(obj, field, label) === true ? { [field]: true } : {};
  const prompt = optionalString(obj, "prompt", label);
  return {
    model: requireString(obj, "model", label),
    audio: parseMediaSource(obj["audio"]),
    ...texts("languages"),
    ...texts("vocabulary"),
    ...(prompt !== undefined ? { prompt } : {}),
    ...flag("word_timestamps"),
    ...flag("speakers"),
    ...providerOptions(obj, label),
  };
}

export interface ImageSize {
  readonly width: number;
  readonly height: number;
}

export type ImageBackground = "opaque" | "transparent";

export const ALL_IMAGE_BACKGROUNDS = allOf<ImageBackground>({ opaque: true, transparent: true });

export type ImageFormat = "png" | "jpeg" | "webp";

export const ALL_IMAGE_FORMATS = allOf<ImageFormat>({ png: true, jpeg: true, webp: true });

/** An image to make or to change with `ImageGenerator.generateImage` (`spec/v0.3.md` §7.4). */
export interface ImageRequest {
  readonly model: string;
  /** What the image shows, or what to change. */
  readonly prompt: string;
  /** Images to edit or to work from. */
  readonly images?: readonly MediaSource[];
  /** The size in pixels. Gemini takes `aspect_ratio` and `resolution` instead. */
  readonly size?: ImageSize;
  /** The shape, such as `16:9`. */
  readonly aspect_ratio?: string;
  /** The size class that goes with a shape, such as `2K`. */
  readonly resolution?: string;
  /** In the provider's own words, such as `low` or `high`. */
  readonly quality?: string;
  readonly background?: ImageBackground;
  readonly output_format?: ImageFormat;
  /** How many images to make; the provider decides when it is left out. */
  readonly count?: number;
  /** Asks for the same image again, where the server honours it. From 0 to `Number.MAX_SAFE_INTEGER`. */
  readonly seed?: number;
  /** Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7). */
  readonly provider_options?: JsonObject;
}

export interface GeneratedImage {
  readonly media_type: string;
  readonly data: Uint8Array;
}

/** What the provider counted for one `generateImage` call. */
export interface ImageUsage {
  readonly input_tokens?: number;
  readonly output_tokens?: number;
}

export interface ImageResponse {
  /** At least one. */
  readonly images: readonly GeneratedImage[];
  /** The model the provider names in its answer; absent when it names none. */
  readonly model?: string;
  /** Absent when the provider reports no count. */
  readonly usage?: ImageUsage;
  readonly upstream_route?: UpstreamRoute;
}

const IMAGE_REQUEST_KEYS = new Set([
  "model",
  "prompt",
  "images",
  "size",
  "aspect_ratio",
  "resolution",
  "quality",
  "background",
  "output_format",
  "count",
  "seed",
  "provider_options",
]);
const IMAGE_SIZE_KEYS = new Set(["width", "height"]);

function parseImageSize(value: unknown): ImageSize {
  const label = "ImageSize";
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, IMAGE_SIZE_KEYS, label);
  const width = optionalCount(obj, "width", label);
  const height = optionalCount(obj, "height", label);
  if (width === undefined || height === undefined) {
    throw LlmClientError.configuration("ImageSize needs a width and a height");
  }
  return { width, height };
}

export function parseImageRequest(value: unknown): ImageRequest {
  const label = "ImageRequest";
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, IMAGE_REQUEST_KEYS, label);
  const text = (field: "aspect_ratio" | "resolution" | "quality"): Partial<ImageRequest> => {
    const found = optionalString(obj, field, label);
    return found === undefined ? {} : { [field]: found };
  };
  const oneOf = <T extends string>(field: string, values: readonly T[]): T | undefined => {
    const found = optionalString(obj, field, label);
    const match = values.find((value) => value === found);
    if (found !== undefined && match === undefined) {
      throw LlmClientError.configuration(`${label}.${field} must be one of ${values.join(", ")}`);
    }
    return match;
  };
  const images = (optionalArray(obj, "images", label) ?? []).map(parseMediaSource);
  const size = obj["size"] ?? undefined;
  const background = oneOf("background", ALL_IMAGE_BACKGROUNDS);
  const output_format = oneOf("output_format", ALL_IMAGE_FORMATS);
  const count = optionalCount(obj, "count", label);
  const seed = optionalNonNegInt(obj, "seed", label);
  return {
    model: requireString(obj, "model", label),
    prompt: requireString(obj, "prompt", label),
    ...(images.length > 0 ? { images } : {}),
    ...(size !== undefined ? { size: parseImageSize(size) } : {}),
    ...text("aspect_ratio"),
    ...text("resolution"),
    ...text("quality"),
    ...(background !== undefined ? { background } : {}),
    ...(output_format !== undefined ? { output_format } : {}),
    ...(count !== undefined ? { count } : {}),
    ...(seed !== undefined ? { seed } : {}),
    ...providerOptions(obj, label),
  };
}

/** The audio format of a speech request; `pcm` is 16-bit samples without a header, `opus` is Opus in Ogg. */
export type SpeechFormat = "wav" | "pcm" | "mp3" | "opus" | "aac" | "flac";

export const ALL_SPEECH_FORMATS = allOf<SpeechFormat>({
  wav: true,
  pcm: true,
  mp3: true,
  opus: true,
  aac: true,
  flac: true,
});

/** A text to read aloud with `SpeechGenerator.generateSpeech` (`spec/v0.3.md` §7.5). */
export interface SpeechRequest {
  readonly model: string;
  /** The text to read. */
  readonly input: string;
  /** Required: the providers' defaults differ. */
  readonly format: SpeechFormat;
  /** The provider's name for a voice. */
  readonly voice?: string;
  /** How to speak: tone, pace, accent. */
  readonly instructions?: string;
  /** How fast, `1` being the model's own pace. */
  readonly speed?: number;
  /** Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7). */
  readonly provider_options?: JsonObject;
}

/** What the provider counted for one `generateSpeech` call. */
export interface SpeechUsage {
  readonly input_tokens?: number;
  readonly output_tokens?: number;
}

export interface SpeechResponse {
  /** Never empty. */
  readonly audio: Uint8Array;
  /** As the provider states it, with its parameters, such as `audio/pcm;rate=24000`. */
  readonly media_type: string;
  /** The model the provider names in its answer; absent when it names none. */
  readonly model?: string;
  /** Absent when the provider reports no count. */
  readonly usage?: SpeechUsage;
}

/** A chunk of `SpeechGenerator.generateSpeechStream` (`spec/v0.3.md` §7.5). */
export type SpeechChunk =
  /** A piece of the audio, never empty; the pieces joined in order are the audio. */
  | {
      readonly kind: "audio";
      readonly data: Uint8Array;
      /** As the provider states it for this piece, with its parameters. */
      readonly media_type: string;
    }
  /** The last chunk of a stream that ended well, after at least one `audio` chunk. */
  | {
      readonly kind: "end";
      /** The model the provider names in its answer; absent when it names none. */
      readonly model?: string;
      /** Absent when the provider reports no count. */
      readonly usage?: SpeechUsage;
    };

const SPEECH_REQUEST_KEYS = new Set([
  "model",
  "input",
  "format",
  "voice",
  "instructions",
  "speed",
  "provider_options",
]);

export function parseSpeechRequest(value: unknown): SpeechRequest {
  const label = "SpeechRequest";
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, SPEECH_REQUEST_KEYS, label);
  const found = requireString(obj, "format", label);
  const format = ALL_SPEECH_FORMATS.find((name) => name === found);
  if (format === undefined) {
    throw LlmClientError.configuration(`${label}.format must be one of ${ALL_SPEECH_FORMATS.join(", ")}`);
  }
  const voice = optionalString(obj, "voice", label);
  const instructions = optionalString(obj, "instructions", label);
  const speed = optionalFiniteNumber(obj, "speed", label);
  return {
    model: requireString(obj, "model", label),
    input: requireString(obj, "input", label),
    format,
    ...(voice !== undefined ? { voice } : {}),
    ...(instructions !== undefined ? { instructions } : {}),
    ...(speed !== undefined ? { speed } : {}),
    ...providerOptions(obj, label),
  };
}

const EMBEDDING_REQUEST_KEYS = new Set([
  "model",
  "inputs",
  "dimensions",
  "input_type",
  "provider_options",
]);

export function parseEmbeddingRequest(value: unknown): EmbeddingRequest {
  const obj = assertObject(value, "EmbeddingRequest");
  rejectUnknownKeys(obj, EMBEDDING_REQUEST_KEYS, "EmbeddingRequest");
  const inputs = obj["inputs"];
  if (!Array.isArray(inputs) || !inputs.every((text) => typeof text === "string")) {
    throw LlmClientError.configuration("EmbeddingRequest.inputs must be an array of strings");
  }
  const dimensions = optionalCount(obj, "dimensions", "EmbeddingRequest");
  const input_type = optionalString(obj, "input_type", "EmbeddingRequest");
  return {
    model: requireString(obj, "model", "EmbeddingRequest"),
    inputs,
    ...(dimensions !== undefined ? { dimensions } : {}),
    ...(input_type !== undefined ? { input_type } : {}),
    ...providerOptions(obj, "EmbeddingRequest"),
  };
}

const SAFETY_SIMPLE_KEYS = new Set(["kind"]);
const SAFETY_OTHER_KEYS = new Set(["kind", "reason"]);

export function parseSafetyCategory(value: unknown): SafetyCategory {
  const obj = assertObject(value, "SafetyCategory");
  const kind = requireString(obj, "kind", "SafetyCategory");
  switch (kind) {
    case "safety":
    case "recitation":
    case "blocklist":
    case "prohibited_content":
    case "sensitive_pii":
    case "cyber":
    case "bio":
    case "frontier_llm":
    case "general_harms":
      rejectUnknownKeys(obj, SAFETY_SIMPLE_KEYS, `SafetyCategory.${kind}`);
      return { kind };
    case "other":
      rejectUnknownKeys(obj, SAFETY_OTHER_KEYS, "SafetyCategory.other");
      return { kind: "other", reason: requireString(obj, "reason", "SafetyCategory.other") };
    default:
      throw LlmClientError.configuration(`unknown SafetyCategory kind '${kind}'`);
  }
}

const FINISH_SIMPLE_KEYS = new Set(["kind"]);
const FINISH_FILTERED_KEYS = new Set(["kind", "reason"]);

export function parseFinishReason(value: unknown): FinishReason {
  const obj = assertObject(value, "FinishReason");
  const kind = requireString(obj, "kind", "FinishReason");
  switch (kind) {
    case "end_turn":
    case "max_tokens":
    case "stop_sequence":
    case "tool_use":
    case "paused":
    case "malformed_output":
      rejectUnknownKeys(obj, FINISH_SIMPLE_KEYS, `FinishReason.${kind}`);
      return { kind };
    case "filtered":
      rejectUnknownKeys(obj, FINISH_FILTERED_KEYS, "FinishReason.filtered");
      return { kind: "filtered", reason: parseSafetyCategory(obj["reason"]) };
    default:
      throw LlmClientError.configuration(`unknown FinishReason kind '${kind}'`);
  }
}

const TOKEN_USAGE_KEYS = new Set([
  "input_tokens",
  "output_tokens",
  "cached_tokens",
  "cache_write_tokens",
  "web_search_requests",
  "vendor",
]);

export function parseTokenUsage(value: unknown): TokenUsage {
  const obj = assertObject(value, "TokenUsage");
  rejectUnknownKeys(obj, TOKEN_USAGE_KEYS, "TokenUsage");
  const usage: TokenUsage = {
    ...defined("input_tokens", optionalNonNegInt(obj, "input_tokens", "TokenUsage")),
    ...defined("output_tokens", optionalNonNegInt(obj, "output_tokens", "TokenUsage")),
    ...defined("cached_tokens", optionalNonNegInt(obj, "cached_tokens", "TokenUsage")),
    ...defined("cache_write_tokens", optionalNonNegInt(obj, "cache_write_tokens", "TokenUsage")),
    ...defined("web_search_requests", optionalNonNegInt(obj, "web_search_requests", "TokenUsage")),
  };
  if (Object.keys(usage).length === 0) {
    throw LlmClientError.configuration("TokenUsage must have a count");
  }
  const vendor = optionalField(obj, "vendor", () => requireJsonObject(obj, "vendor", "TokenUsage"));
  return vendor !== undefined && Object.keys(vendor).length > 0 ? { ...usage, vendor } : usage;
}

const UPSTREAM_ROUTE_KEYS = new Set(["settled_cost_usd", "provider_receipt"]);

export function parseUpstreamRoute(value: unknown): UpstreamRoute {
  const obj = assertObject(value, "UpstreamRoute");
  rejectUnknownKeys(obj, UPSTREAM_ROUTE_KEYS, "UpstreamRoute");
  const settled_cost_usd = optionalString(obj, "settled_cost_usd", "UpstreamRoute");
  const provider_receipt = optionalString(obj, "provider_receipt", "UpstreamRoute");
  return {
    ...(settled_cost_usd !== undefined ? { settled_cost_usd } : {}),
    ...(provider_receipt !== undefined ? { provider_receipt } : {}),
  };
}

const RESPONSE_KEYS = new Set([
  "content",
  "finish_reason",
  "usage",
  "model_id",
  "service_tier",
  "upstream_route",
]);

export function parseLlmResponse(value: unknown): LlmResponse {
  const obj = assertObject(value, "LlmResponse");
  rejectUnknownKeys(obj, RESPONSE_KEYS, "LlmResponse");
  const rawContent = obj["content"];
  if (!Array.isArray(rawContent)) {
    throw LlmClientError.configuration("LlmResponse.content must be an array");
  }
  const upstream_route =
    obj["upstream_route"] !== undefined && obj["upstream_route"] !== null
      ? parseUpstreamRoute(obj["upstream_route"])
      : undefined;
  const usage =
    obj["usage"] !== undefined && obj["usage"] !== null ? parseTokenUsage(obj["usage"]) : undefined;
  return {
    content: rawContent.map(parseContentBlock),
    finish_reason: parseFinishReason(obj["finish_reason"]),
    ...(usage !== undefined ? { usage } : {}),
    model_id: requireString(obj, "model_id", "LlmResponse"),
    ...defined("service_tier", optionalString(obj, "service_tier", "LlmResponse")),
    ...(upstream_route !== undefined ? { upstream_route } : {}),
  };
}

const MODEL_SPEC_KEYS = new Set([
  "provider",
  "id",
  "aliases",
  "display_name",
  "context_window",
  "max_output",
  "capabilities",
  "supported_reasoning",
]);

export function parseModelSpec(value: unknown): ModelSpec {
  const obj = assertObject(value, "ModelSpec");
  rejectUnknownKeys(obj, MODEL_SPEC_KEYS, "ModelSpec");
  const provider = requireString(obj, "provider", "ModelSpec");
  const id = requireString(obj, "id", "ModelSpec");
  let aliases: readonly string[] = [];
  if (obj["aliases"] !== undefined && obj["aliases"] !== null) {
    if (!Array.isArray(obj["aliases"]) || !obj["aliases"].every((x) => typeof x === "string")) {
      throw LlmClientError.configuration("ModelSpec.aliases must be an array of strings");
    }
    aliases = [...obj["aliases"]];
  }
  const display_name = optionalString(obj, "display_name", "ModelSpec");
  const context_window = requireNonNegInt(obj, "context_window", "ModelSpec");
  const max_output = requireNonNegInt(obj, "max_output", "ModelSpec");
  const rawCaps = obj["capabilities"];
  if (!Array.isArray(rawCaps)) {
    throw LlmClientError.configuration("ModelSpec.capabilities must be an array");
  }
  const capabilities = new Set<ChatCapability>(rawCaps.map(parseChatCapability));
  let supported_reasoning: readonly ReasoningEffort[] = [];
  if (obj["supported_reasoning"] !== undefined && obj["supported_reasoning"] !== null) {
    if (!Array.isArray(obj["supported_reasoning"])) {
      throw LlmClientError.configuration("ModelSpec.supported_reasoning must be an array");
    }
    supported_reasoning = obj["supported_reasoning"].map(parseReasoningEffort);
  }
  return {
    provider,
    id,
    aliases,
    ...(display_name !== undefined ? { display_name } : {}),
    context_window,
    max_output,
    capabilities,
    supported_reasoning,
  };
}

/** A `text_delta` chunk; without a phase, the field is left out. */
export function textDelta(text: string, phase?: string): StreamingChunk {
  return { kind: "text_delta", text, ...(phase !== undefined ? { phase } : {}) };
}

const CHUNK_TEXT_KEYS = new Set(["kind", "text"]);
const CHUNK_TEXT_DELTA_KEYS = new Set(["kind", "text", "phase"]);
const CHUNK_SIG_KEYS = new Set(["kind", "signature"]);
const CHUNK_THINKING_SIG_KEYS = new Set(["kind", "provider", "signature"]);
const CHUNK_ENC_KEYS = new Set(["kind", "provider", "encrypted"]);
const CHUNK_DATA_KEYS = new Set(["kind", "data"]);
const CHUNK_TU_START_KEYS = new Set(["kind", "id", "name", "toolset", "namespace"]);
const CHUNK_TU_DELTA_KEYS = new Set(["kind", "partial_args"]);
const CHUNK_STOP_KEYS = new Set(["kind"]);
const CHUNK_CITATION_KEYS = new Set(["kind", "citation"]);
const CHUNK_MSG_DELTA_KEYS = new Set(["kind", "finish_reason", "usage", "service_tier"]);
const CHUNK_MODEL_KEYS = new Set(["kind", "model"]);
const CHUNK_ROUTE_KEYS = new Set(["kind", "route"]);

export function parseStreamingChunk(value: unknown): StreamingChunk {
  const obj = assertObject(value, "StreamingChunk");
  const kind = requireString(obj, "kind", "StreamingChunk");
  switch (kind) {
    case "text_delta":
      rejectUnknownKeys(obj, CHUNK_TEXT_DELTA_KEYS, "StreamingChunk.text_delta");
      return textDelta(
        requireString(obj, "text", "StreamingChunk.text_delta"),
        optionalString(obj, "phase", "StreamingChunk.text_delta"),
      );
    case "text_signature":
      rejectUnknownKeys(obj, CHUNK_SIG_KEYS, "StreamingChunk.text_signature");
      return {
        kind: "text_signature",
        signature: requireString(obj, "signature", "StreamingChunk.text_signature"),
      };
    case "text_stop":
      rejectUnknownKeys(obj, CHUNK_STOP_KEYS, "StreamingChunk.text_stop");
      return { kind: "text_stop" };
    case "thinking_stop":
      rejectUnknownKeys(obj, CHUNK_STOP_KEYS, "StreamingChunk.thinking_stop");
      return { kind: "thinking_stop" };
    case "citation":
      rejectUnknownKeys(obj, CHUNK_CITATION_KEYS, "StreamingChunk.citation");
      return { kind: "citation", citation: parseCitation(obj["citation"]) };
    case "thinking_delta":
      rejectUnknownKeys(obj, CHUNK_TEXT_KEYS, "StreamingChunk.thinking_delta");
      return {
        kind: "thinking_delta",
        text: requireString(obj, "text", "StreamingChunk.thinking_delta"),
      };
    case "thinking_signature":
      rejectUnknownKeys(obj, CHUNK_THINKING_SIG_KEYS, "StreamingChunk.thinking_signature");
      return {
        kind: "thinking_signature",
        provider: parseProviderKind(obj["provider"]),
        signature: requireString(obj, "signature", "StreamingChunk.thinking_signature"),
      };
    case "thinking_encrypted":
      rejectUnknownKeys(obj, CHUNK_ENC_KEYS, "StreamingChunk.thinking_encrypted");
      return {
        kind: "thinking_encrypted",
        provider: parseProviderKind(obj["provider"]),
        encrypted: requireString(obj, "encrypted", "StreamingChunk.thinking_encrypted"),
      };
    case "redacted_thinking":
      rejectUnknownKeys(obj, CHUNK_DATA_KEYS, "StreamingChunk.redacted_thinking");
      return {
        kind: "redacted_thinking",
        data: requireString(obj, "data", "StreamingChunk.redacted_thinking"),
      };
    case "provider_tool":
      rejectUnknownKeys(obj, CONTENT_PROVIDER_TOOL_KEYS, "StreamingChunk.provider_tool");
      return {
        kind: "provider_tool",
        provider: parseProviderKind(obj["provider"]),
        data: requireJsonObject(obj, "data", "StreamingChunk.provider_tool"),
      };
    case "tool_use_start": {
      rejectUnknownKeys(obj, CHUNK_TU_START_KEYS, "StreamingChunk.tool_use_start");
      const toolset = optionalString(obj, "toolset", "StreamingChunk.tool_use_start");
      const namespace = optionalString(obj, "namespace", "StreamingChunk.tool_use_start");
      return {
        kind: "tool_use_start",
        id: requireString(obj, "id", "StreamingChunk.tool_use_start"),
        name: requireString(obj, "name", "StreamingChunk.tool_use_start"),
        ...(toolset !== undefined ? { toolset } : {}),
        ...(namespace !== undefined ? { namespace } : {}),
      };
    }
    case "tool_use_delta":
      rejectUnknownKeys(obj, CHUNK_TU_DELTA_KEYS, "StreamingChunk.tool_use_delta");
      return {
        kind: "tool_use_delta",
        partial_args: requireString(obj, "partial_args", "StreamingChunk.tool_use_delta"),
      };
    case "tool_use_signature":
      rejectUnknownKeys(obj, CHUNK_SIG_KEYS, "StreamingChunk.tool_use_signature");
      return {
        kind: "tool_use_signature",
        signature: requireString(obj, "signature", "StreamingChunk.tool_use_signature"),
      };
    case "tool_use_stop":
      rejectUnknownKeys(obj, CHUNK_STOP_KEYS, "StreamingChunk.tool_use_stop");
      return { kind: "tool_use_stop" };
    case "message_delta": {
      rejectUnknownKeys(obj, CHUNK_MSG_DELTA_KEYS, "StreamingChunk.message_delta");
      const finish_reason =
        obj["finish_reason"] !== undefined && obj["finish_reason"] !== null
          ? parseFinishReason(obj["finish_reason"])
          : undefined;
      const usage =
        obj["usage"] !== undefined && obj["usage"] !== null
          ? parseTokenUsage(obj["usage"])
          : undefined;
      return {
        kind: "message_delta",
        ...(finish_reason !== undefined ? { finish_reason } : {}),
        ...(usage !== undefined ? { usage } : {}),
        ...defined("service_tier", optionalString(obj, "service_tier", "StreamingChunk.message_delta")),
      };
    }
    case "model_id":
      rejectUnknownKeys(obj, CHUNK_MODEL_KEYS, "StreamingChunk.model_id");
      return { kind: "model_id", model: requireString(obj, "model", "StreamingChunk.model_id") };
    case "upstream_route":
      rejectUnknownKeys(obj, CHUNK_ROUTE_KEYS, "StreamingChunk.upstream_route");
      return { kind: "upstream_route", route: parseUpstreamRoute(obj["route"]) };
    default:
      throw LlmClientError.configuration(`unknown StreamingChunk kind '${kind}'`);
  }
}

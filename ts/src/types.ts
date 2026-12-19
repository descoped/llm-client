import { LlmClientError } from "./error.js";
import { assertNever } from "./exhaustive.js";

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonObject | JsonArray;
export interface JsonObject {
  readonly [key: string]: JsonValue;
}
export type JsonArray = readonly JsonValue[];

export type Role = "system" | "user" | "assistant";

export const ALL_ROLES: readonly Role[] = ["system", "user", "assistant"] as const;

/**
 * Where the bytes of an image or a document come from: the bytes in standard base64 with padding
 * (RFC 4648 §4) and their IANA media type, or a public address that the provider fetches.
 */
export type MediaSource =
  | { readonly kind: "base64"; readonly media_type: string; readonly data: string }
  | { readonly kind: "url"; readonly url: string };

export type ContentBlock =
  | { readonly kind: "text"; readonly text: string }
  /** An image for the model to read, in a `user` message. */
  | { readonly kind: "image"; readonly source: MediaSource }
  /** A PDF for the model to read, in a `user` message. */
  | { readonly kind: "document"; readonly source: MediaSource; readonly filename?: string }
  | {
      readonly kind: "tool_use";
      readonly id: string;
      readonly name: string;
      readonly input: JsonObject;
      readonly signature?: string;
    }
  | {
      readonly kind: "tool_result";
      readonly tool_use_id: string;
      readonly output: string;
      readonly is_error: boolean;
    }
  | {
      readonly kind: "thinking";
      readonly text: string;
      readonly signature?: string;
      readonly encrypted?: string;
    }
  | { readonly kind: "redacted_thinking"; readonly data: string };

export interface Message {
  readonly role: Role;
  readonly content: readonly ContentBlock[];
}

export function textBlock(text: string): ContentBlock {
  return { kind: "text", text };
}

export function imageBlock(source: MediaSource): ContentBlock {
  return { kind: "image", source };
}

export function documentBlock(source: MediaSource, filename?: string): ContentBlock {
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
): Extract<ContentBlock, { kind: "tool_result" }> {
  const toolUseId = typeof idOrCall === "string" ? idOrCall : idOrCall.id;
  return { kind: "tool_result", tool_use_id: toolUseId, output, is_error: isError };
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

export const ALL_REASONING_EFFORTS: readonly ReasoningEffort[] = [
  "none",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
] as const;

export interface LlmRequest {
  readonly model: string;
  readonly messages: readonly Message[];
  readonly max_tokens: number;
  readonly tools: readonly ToolDefinition[];
  readonly tool_choice?: ToolChoice;
  readonly response_format: ResponseFormat;
  readonly sampling: Sampling;
  readonly reasoning?: ReasoningEffort;
  /** Ask the provider to cache the prompt; omitted from the JSON form when `false`. */
  readonly prompt_caching?: boolean;
}

export interface LlmRequestInput {
  readonly model: string;
  readonly messages: readonly Message[];
  readonly max_tokens: number;
  readonly tools?: readonly ToolDefinition[];
  readonly tool_choice?: ToolChoice;
  readonly response_format?: ResponseFormat;
  readonly sampling?: Sampling;
  readonly reasoning?: ReasoningEffort;
  readonly prompt_caching?: boolean;
}

export function createRequest(input: LlmRequestInput): LlmRequest {
  return {
    model: input.model,
    messages: input.messages,
    max_tokens: input.max_tokens,
    tools: input.tools ?? [],
    ...(input.tool_choice !== undefined ? { tool_choice: input.tool_choice } : {}),
    response_format: input.response_format ?? { kind: "auto" },
    sampling: input.sampling ?? {},
    ...(input.reasoning !== undefined ? { reasoning: input.reasoning } : {}),
    ...(input.prompt_caching === true ? { prompt_caching: true } : {}),
  };
}

export type SafetyCategory =
  | { readonly kind: "safety" }
  | { readonly kind: "recitation" }
  | { readonly kind: "blocklist" }
  | { readonly kind: "prohibited_content" }
  | { readonly kind: "sensitive_pii" }
  | { readonly kind: "malformed_tool_call" }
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
  | { readonly kind: "filtered"; readonly reason: SafetyCategory };

export interface TokenUsage {
  readonly input_tokens: number;
  readonly output_tokens: number;
  readonly cached_tokens: number;
}

export interface UpstreamRoute {
  readonly settled_cost_usd?: string;
  readonly provider_receipt?: string;
}

export interface LlmResponse {
  readonly content: readonly ContentBlock[];
  readonly finish_reason: FinishReason;
  readonly usage: TokenUsage;
  readonly model_id: string;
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
        break;
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return out;
}

/** Projects an `LlmResponse` into a verbatim `assistant` `Message` preserving signatures/encrypted payloads. */
export function toAssistantMessage(resp: LlmResponse): Message {
  return {
    role: "assistant",
    content: [...resp.content],
  };
}

/**
 * Parses JSON that is the caller's data: tool arguments, or the response text `responseParseJson`
 * reads. A number no finite double can hold (`1e400`, which `JSON.parse` turns into `Infinity`)
 * throws, so callers fail it as malformed JSON (spec §7, common response rules).
 */
export function parseJson(text: string): unknown {
  return JSON.parse(text, (_key: string, value: unknown): unknown => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new SyntaxError("JSON number out of range for a double");
    }
    return value;
  });
}

/**
 * Parses a vendor body or an SSE event's data like `parseJson`, and also records each whole number
 * written with a fraction or an exponent (`12.0`, `1e2`), so `writtenAsInteger` can refuse it as a
 * count (spec §7).
 */
export function parseWireJson(text: string): unknown {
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
 * Strictly parses `responseText(resp)` as JSON (NO markdown-fence stripping).
 * Throws `LlmClientError.parse(...)` on empty, fenced, or invalid JSON.
 */
export function responseParseJson(resp: LlmResponse): JsonValue {
  const raw = responseText(resp);
  if (raw.trim().length === 0) {
    throw LlmClientError.parse("response contains no JSON text");
  }
  try {
    return parseJson(raw) as JsonValue;
  } catch (err) {
    throw LlmClientError.parse(
      `invalid JSON in response text: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
}

export type ProviderCapability =
  | "basic_completion"
  | "streaming"
  | "tool_use"
  | "structured_outputs"
  | "multi_turn_reasoning"
  | "prompt_caching";

export const ALL_PROVIDER_CAPABILITIES: readonly ProviderCapability[] = [
  "basic_completion",
  "streaming",
  "tool_use",
  "structured_outputs",
  "multi_turn_reasoning",
  "prompt_caching",
] as const;

export interface ModelSpec {
  readonly provider: string;
  readonly id: string;
  readonly aliases: readonly string[];
  readonly display_name?: string;
  readonly context_window: number;
  readonly max_output: number;
  readonly capabilities: ReadonlySet<ProviderCapability>;
  readonly supported_reasoning: readonly ReasoningEffort[];
}

/**
 * One model as its provider publishes it in the model list (`spec/v0.1.md` §2.5). An absent field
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
}

export type StreamingChunk =
  | { readonly kind: "text_delta"; readonly text: string }
  | { readonly kind: "thinking_delta"; readonly text: string }
  | { readonly kind: "thinking_signature"; readonly signature: string }
  | { readonly kind: "thinking_encrypted"; readonly encrypted: string }
  | { readonly kind: "redacted_thinking"; readonly data: string }
  | { readonly kind: "tool_use_start"; readonly id: string; readonly name: string }
  | { readonly kind: "tool_use_delta"; readonly partial_args: string }
  | { readonly kind: "tool_use_signature"; readonly signature: string }
  | { readonly kind: "tool_use_stop" }
  | {
      readonly kind: "message_delta";
      readonly finish_reason?: FinishReason;
      readonly usage?: TokenUsage;
    }
  | { readonly kind: "model_id"; readonly model: string }
  | { readonly kind: "upstream_route"; readonly route: UpstreamRoute };

// ---------------------------------------------------------------------------
// Strict runtime JSON/plain-object validators (fail closed on unknown keys)
// ---------------------------------------------------------------------------

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function assertObject(value: unknown, label: string): Record<string, unknown> {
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

function requireString(obj: Record<string, unknown>, field: string, label: string): string {
  const v = obj[field];
  if (typeof v !== "string") {
    throw LlmClientError.configuration(`${label}.${field} must be a string`);
  }
  return v;
}

function optionalString(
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

function requireNonNegInt(obj: Record<string, unknown>, field: string, label: string): number {
  const v = obj[field];
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0) {
    throw LlmClientError.configuration(`${label}.${field} must be a non-negative integer`);
  }
  return v;
}

function optionalFiniteNumber(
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

function optionalNonNegInt(
  obj: Record<string, unknown>,
  field: string,
  label: string,
): number | undefined {
  const v = obj[field];
  if (v === undefined || v === null) {
    return undefined;
  }
  if (typeof v !== "number" || !Number.isInteger(v) || v < 0) {
    throw LlmClientError.configuration(`${label}.${field} must be a non-negative integer`);
  }
  return v;
}

function isJsonValue(value: unknown): value is JsonValue {
  if (
    value === null ||
    typeof value === "string" ||
    typeof value === "boolean" ||
    (typeof value === "number" && Number.isFinite(value))
  ) {
    return true;
  }
  if (Array.isArray(value)) {
    return value.every(isJsonValue);
  }
  if (isPlainObject(value)) {
    return Object.values(value).every(isJsonValue);
  }
  return false;
}

function requireJsonObject(obj: Record<string, unknown>, field: string, label: string): JsonObject {
  const v = obj[field];
  if (!isPlainObject(v) || !isJsonValue(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be a JSON object`);
  }
  return v;
}

function requireJsonValue(obj: Record<string, unknown>, field: string, label: string): JsonValue {
  const v = obj[field];
  if (!isJsonValue(v)) {
    throw LlmClientError.configuration(`${label}.${field} must be a valid JSON value`);
  }
  return v;
}

const ROLE_SET: ReadonlySet<string> = new Set(ALL_ROLES);
const REASONING_SET: ReadonlySet<string> = new Set(ALL_REASONING_EFFORTS);
const CAPABILITY_SET: ReadonlySet<string> = new Set(ALL_PROVIDER_CAPABILITIES);

export function isReasoningEffort(value: unknown): value is ReasoningEffort {
  return typeof value === "string" && REASONING_SET.has(value);
}

export function isProviderCapability(value: unknown): value is ProviderCapability {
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

export function parseProviderCapability(value: unknown): ProviderCapability {
  if (isProviderCapability(value)) {
    return value;
  }
  throw LlmClientError.configuration(`invalid capability '${String(value)}'`);
}

const CONTENT_TEXT_KEYS = new Set(["kind", "text"]);
const CONTENT_IMAGE_KEYS = new Set(["kind", "source"]);
const CONTENT_DOCUMENT_KEYS = new Set(["kind", "source", "filename"]);
const SOURCE_BASE64_KEYS = new Set(["kind", "media_type", "data"]);
const SOURCE_URL_KEYS = new Set(["kind", "url"]);
const CONTENT_TOOL_USE_KEYS = new Set(["kind", "id", "name", "input", "signature"]);
const CONTENT_TOOL_RESULT_KEYS = new Set(["kind", "tool_use_id", "output", "is_error"]);
const CONTENT_THINKING_KEYS = new Set(["kind", "text", "signature", "encrypted"]);
const CONTENT_REDACTED_KEYS = new Set(["kind", "data"]);

function parseMediaSource(value: unknown): MediaSource {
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

export function parseContentBlock(value: unknown): ContentBlock {
  const obj = assertObject(value, "ContentBlock");
  const kind = requireString(obj, "kind", "ContentBlock");
  switch (kind) {
    case "text":
      rejectUnknownKeys(obj, CONTENT_TEXT_KEYS, "ContentBlock.text");
      return { kind: "text", text: requireString(obj, "text", "ContentBlock.text") };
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
      return {
        kind: "tool_use",
        id: requireString(obj, "id", "ContentBlock.tool_use"),
        name: requireString(obj, "name", "ContentBlock.tool_use"),
        input: requireJsonObject(obj, "input", "ContentBlock.tool_use"),
        ...(sig !== undefined ? { signature: sig } : {}),
      };
    }
    case "tool_result":
      rejectUnknownKeys(obj, CONTENT_TOOL_RESULT_KEYS, "ContentBlock.tool_result");
      return {
        kind: "tool_result",
        tool_use_id: requireString(obj, "tool_use_id", "ContentBlock.tool_result"),
        output: requireString(obj, "output", "ContentBlock.tool_result"),
        is_error: requireBoolean(obj, "is_error", "ContentBlock.tool_result"),
      };
    case "thinking": {
      rejectUnknownKeys(obj, CONTENT_THINKING_KEYS, "ContentBlock.thinking");
      const sig = optionalString(obj, "signature", "ContentBlock.thinking");
      const enc = optionalString(obj, "encrypted", "ContentBlock.thinking");
      return {
        kind: "thinking",
        text: requireString(obj, "text", "ContentBlock.thinking"),
        ...(sig !== undefined ? { signature: sig } : {}),
        ...(enc !== undefined ? { encrypted: enc } : {}),
      };
    }
    case "redacted_thinking":
      rejectUnknownKeys(obj, CONTENT_REDACTED_KEYS, "ContentBlock.redacted_thinking");
      return {
        kind: "redacted_thinking",
        data: requireString(obj, "data", "ContentBlock.redacted_thinking"),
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

const TOOL_DEF_KEYS = new Set(["name", "description", "input_schema"]);

export function parseToolDefinition(value: unknown): ToolDefinition {
  const obj = assertObject(value, "ToolDefinition");
  rejectUnknownKeys(obj, TOOL_DEF_KEYS, "ToolDefinition");
  return {
    name: requireString(obj, "name", "ToolDefinition"),
    description: requireString(obj, "description", "ToolDefinition"),
    input_schema: requireJsonValue(obj, "input_schema", "ToolDefinition"),
  };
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
        schema: requireJsonValue(obj, "schema", "ResponseFormat.json_schema"),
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
  const top_k = optionalNonNegInt(obj, "top_k", "Sampling");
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
  "tool_choice",
  "response_format",
  "sampling",
  "reasoning",
  "prompt_caching",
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
  const max_tokens = requireNonNegInt(obj, "max_tokens", "LlmRequest");

  let tools: readonly ToolDefinition[] = [];
  if (obj["tools"] !== undefined && obj["tools"] !== null) {
    if (!Array.isArray(obj["tools"])) {
      throw LlmClientError.configuration("LlmRequest.tools must be an array");
    }
    tools = obj["tools"].map(parseToolDefinition);
  }

  let tool_choice: ToolChoice | undefined;
  if (obj["tool_choice"] !== undefined && obj["tool_choice"] !== null) {
    tool_choice = parseToolChoice(obj["tool_choice"]);
  }

  let response_format: ResponseFormat = { kind: "auto" };
  if (obj["response_format"] !== undefined && obj["response_format"] !== null) {
    response_format = parseResponseFormat(obj["response_format"]);
  }

  let sampling: Sampling = {};
  if (obj["sampling"] !== undefined && obj["sampling"] !== null) {
    sampling = parseSampling(obj["sampling"]);
  }

  let reasoning: ReasoningEffort | undefined;
  if (obj["reasoning"] !== undefined && obj["reasoning"] !== null) {
    reasoning = parseReasoningEffort(obj["reasoning"]);
  }

  let prompt_caching = false;
  if (obj["prompt_caching"] !== undefined && obj["prompt_caching"] !== null) {
    prompt_caching = requireBoolean(obj, "prompt_caching", "LlmRequest");
  }

  return {
    model,
    messages,
    max_tokens,
    tools,
    ...(tool_choice !== undefined ? { tool_choice } : {}),
    response_format,
    sampling,
    ...(reasoning !== undefined ? { reasoning } : {}),
    ...(prompt_caching ? { prompt_caching } : {}),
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
    case "malformed_tool_call":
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
      rejectUnknownKeys(obj, FINISH_SIMPLE_KEYS, `FinishReason.${kind}`);
      return { kind };
    case "filtered":
      rejectUnknownKeys(obj, FINISH_FILTERED_KEYS, "FinishReason.filtered");
      return { kind: "filtered", reason: parseSafetyCategory(obj["reason"]) };
    default:
      throw LlmClientError.configuration(`unknown FinishReason kind '${kind}'`);
  }
}

const TOKEN_USAGE_KEYS = new Set(["input_tokens", "output_tokens", "cached_tokens"]);

export function parseTokenUsage(value: unknown): TokenUsage {
  const obj = assertObject(value, "TokenUsage");
  rejectUnknownKeys(obj, TOKEN_USAGE_KEYS, "TokenUsage");
  return {
    input_tokens: requireNonNegInt(obj, "input_tokens", "TokenUsage"),
    output_tokens: requireNonNegInt(obj, "output_tokens", "TokenUsage"),
    cached_tokens: requireNonNegInt(obj, "cached_tokens", "TokenUsage"),
  };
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
  return {
    content: rawContent.map(parseContentBlock),
    finish_reason: parseFinishReason(obj["finish_reason"]),
    usage: parseTokenUsage(obj["usage"]),
    model_id: requireString(obj, "model_id", "LlmResponse"),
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
  const capabilities = new Set<ProviderCapability>(rawCaps.map(parseProviderCapability));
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

const CHUNK_TEXT_KEYS = new Set(["kind", "text"]);
const CHUNK_SIG_KEYS = new Set(["kind", "signature"]);
const CHUNK_ENC_KEYS = new Set(["kind", "encrypted"]);
const CHUNK_DATA_KEYS = new Set(["kind", "data"]);
const CHUNK_TU_START_KEYS = new Set(["kind", "id", "name"]);
const CHUNK_TU_DELTA_KEYS = new Set(["kind", "partial_args"]);
const CHUNK_TU_STOP_KEYS = new Set(["kind"]);
const CHUNK_MSG_DELTA_KEYS = new Set(["kind", "finish_reason", "usage"]);
const CHUNK_MODEL_KEYS = new Set(["kind", "model"]);
const CHUNK_ROUTE_KEYS = new Set(["kind", "route"]);

export function parseStreamingChunk(value: unknown): StreamingChunk {
  const obj = assertObject(value, "StreamingChunk");
  const kind = requireString(obj, "kind", "StreamingChunk");
  switch (kind) {
    case "text_delta":
      rejectUnknownKeys(obj, CHUNK_TEXT_KEYS, "StreamingChunk.text_delta");
      return { kind: "text_delta", text: requireString(obj, "text", "StreamingChunk.text_delta") };
    case "thinking_delta":
      rejectUnknownKeys(obj, CHUNK_TEXT_KEYS, "StreamingChunk.thinking_delta");
      return {
        kind: "thinking_delta",
        text: requireString(obj, "text", "StreamingChunk.thinking_delta"),
      };
    case "thinking_signature":
      rejectUnknownKeys(obj, CHUNK_SIG_KEYS, "StreamingChunk.thinking_signature");
      return {
        kind: "thinking_signature",
        signature: requireString(obj, "signature", "StreamingChunk.thinking_signature"),
      };
    case "thinking_encrypted":
      rejectUnknownKeys(obj, CHUNK_ENC_KEYS, "StreamingChunk.thinking_encrypted");
      return {
        kind: "thinking_encrypted",
        encrypted: requireString(obj, "encrypted", "StreamingChunk.thinking_encrypted"),
      };
    case "redacted_thinking":
      rejectUnknownKeys(obj, CHUNK_DATA_KEYS, "StreamingChunk.redacted_thinking");
      return {
        kind: "redacted_thinking",
        data: requireString(obj, "data", "StreamingChunk.redacted_thinking"),
      };
    case "tool_use_start":
      rejectUnknownKeys(obj, CHUNK_TU_START_KEYS, "StreamingChunk.tool_use_start");
      return {
        kind: "tool_use_start",
        id: requireString(obj, "id", "StreamingChunk.tool_use_start"),
        name: requireString(obj, "name", "StreamingChunk.tool_use_start"),
      };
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
      rejectUnknownKeys(obj, CHUNK_TU_STOP_KEYS, "StreamingChunk.tool_use_stop");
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

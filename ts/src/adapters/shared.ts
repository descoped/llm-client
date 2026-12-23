import { exposeCredential, type ProviderCredential } from "../credential.js";
import { parseUnsignedMs } from "../egress.js";
import { LlmClientError, type RateLimitReason } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind } from "../profile.js";
import { compareCodePoints } from "../routing.js";
import {
  isReasoningEffort,
  isPlainObject,
  type Citation,
  type JsonObject,
  type Message,
  type ModelInfo,
  hasLoneSurrogate,
  JSON_ESCAPES,
  jsonProblem,
  parseWireJson,
  type StreamingChunk,
  textDelta,
  type UserLocation,
  writtenAsInteger,
  type ContentBlock,
  type MediaBlock,
  type MediaSource,
  type FinishReason,
} from "../types.js";

const lossyDecoder = new TextDecoder("utf-8", { fatal: false, ignoreBOM: true });
const strictDecoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

const NOT_WELL_FORMED = "request is not encodable: a string is not well-formed Unicode";

/** Refuses JSON text that holds a string with a lone surrogate (spec §7, "Well-formed text"). */
export function requireWellFormedJson(text: string): string {
  if (hasLoneSurrogate(text)) {
    throw LlmClientError.configuration(NOT_WELL_FORMED);
  }
  return text;
}

/** The request body as JSON text; a string in it that is not well-formed is `configuration`. */
export function jsonBody(body: Record<string, unknown>): string {
  return requireWellFormedJson(JSON.stringify(body));
}

/** A query value written into a request URL; one that is not well-formed is `configuration`. */
export function encodeQueryValue(value: string): string {
  return encodeURIComponent(requireWellFormed(value));
}

/** The text itself; one that is not well-formed is `configuration`. */
export function requireWellFormed(text: string): string {
  if (!text.isWellFormed()) {
    throw LlmClientError.configuration(NOT_WELL_FORMED);
  }
  return text;
}

/**
 * JSON written into a string value of a vendor's wire (spec §7, "JSON inside a string"): no
 * whitespace, object keys sorted by code point at every level, non-ASCII text as itself. A lone
 * surrogate is written as itself too, so the body that holds it is refused when it is encoded for
 * an attempt (spec §6.2.1, step 2), never sent as an escape.
 */
export function jsonInString(value: unknown): string {
  return writeInString(value).replace(JSON_ESCAPES, (escape, hex: string | undefined) =>
    hex === undefined ? escape : String.fromCodePoint(Number.parseInt(hex, 16)),
  );
}

function writeInString(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(writeInString).join(",")}]`;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value).sort(compareCodePoints);
    const members = keys.map((k) => `${JSON.stringify(k)}:${writeInString(value[k])}`);
    return `{${members.join(",")}}`;
  }
  const text: string | undefined = JSON.stringify(value);
  if (text === undefined) {
    // undefined, a function or a symbol: not JSON. The request validation refuses these before
    // a request is built, so only a caller that casts around the types reaches here.
    throw LlmClientError.configuration("request is not encodable: a value is not JSON");
  }
  return text;
}

/** An error body with the bytes that are not UTF-8 replaced (spec §7, "Encoding of vendor JSON"). */
export function readableBody(body: Uint8Array): Uint8Array {
  return utf8Encoder.encode(decodeUtf8Lossy(body));
}

export function decodeUtf8Lossy(bytes: Uint8Array): string {
  return lossyDecoder.decode(bytes);
}

export function asRecord(val: unknown): Record<string, unknown> | undefined {
  return isPlainObject(val) ? val : undefined;
}

export function asString(val: unknown): string | undefined {
  return typeof val === "string" ? val : undefined;
}

export function asNonEmptyString(val: unknown): string | undefined {
  return typeof val === "string" && val.length > 0 ? val : undefined;
}

/**
 * Tool arguments as a vendor sends them, JSON inside a string: `null` or nothing is empty, and anything
 * else is `parse` (spec §7).
 */
export function toolArguments(val: unknown): string {
  if (val === undefined || val === null) {
    return "";
  }
  if (typeof val !== "string") {
    throw LlmClientError.parse("tool arguments must be a string");
  }
  return val;
}

/** A piece of tool arguments for a call that has ended or never started (spec §7). */
export function noOpenCall(): LlmClientError {
  return LlmClientError.parse("a piece of tool arguments for a call that is not open");
}

/**
 * `obj[key]` as a non-negative safe integer, or `undefined` for anything else: a negative or
 * fractional number, or one written with a fraction or an exponent (`12.0`, `1e2`), is not an
 * integer (spec §7).
 */
export function nonNegIntField(obj: object | undefined, key: string): number | undefined {
  if (obj === undefined || !writtenAsInteger(obj, key)) {
    return undefined;
  }
  const val: unknown = (obj as Record<string, unknown>)[key];
  if (typeof val === "number" && Number.isSafeInteger(val) && val >= 0) {
    return val;
  }
  return undefined;
}

/** The largest token count every language reads exactly: 2^53 - 1, the I-JSON range (RFC 7493 §2.2). */
const MAX_TOKEN_COUNT = Number.MAX_SAFE_INTEGER;

/** A total of vendor usage counts, at most `MAX_TOKEN_COUNT` (spec §7). */
export function sumTokenCounts(...counts: number[]): number {
  return Math.min(
    counts.reduce((sum, n) => sum + n, 0),
    MAX_TOKEN_COUNT,
  );
}

/**
 * The JSON of the body of a `2xx` answer: bytes that are not UTF-8, or that start with a byte order mark, fail as
 * `parse`, as text that is not JSON does (spec §7, "Encoding of vendor JSON"). `what` names the answer.
 */
export function parseVendorBody(raw: Uint8Array, what: string): unknown {
  return parseVendorJson(vendorText(raw, what), what);
}

/** The text of the body of a `2xx` answer; bytes that are not UTF-8 fail as `parse`. */
export function vendorText(raw: Uint8Array, what: string): string {
  try {
    return strictDecoder.decode(raw);
  } catch (err) {
    throw invalidJson(what, err);
  }
}

/**
 * The JSON of a vendor's answer, page or stream event, read by `parseWireJson` (spec §7, common response rules): text
 * that is not JSON fails as `parse`, its message naming `what` was read.
 */
export function parseVendorJson(text: string, what: string): unknown {
  try {
    return parseWireJson(text);
  } catch (err) {
    throw invalidJson(what, err);
  }
}

function invalidJson(what: string, err: unknown): LlmClientError {
  return LlmClientError.parse(`invalid ${what} JSON: ${jsonProblem(err)}`);
}

/** Parses OpenAI / OpenAI-compatible / Azure / OpenRouter `{ data: [{ id, ... }] }` model lists. */
export function parseOpenAiModelsList(
  rawBody: Uint8Array,
  includeOpenRouterFields: boolean,
): ModelInfo[] {
  const val = parseVendorBody(rawBody, "models list");
  const root = asRecord(val);
  const data = root?.["data"];
  if (!Array.isArray(data)) {
    throw LlmClientError.parse("models list response missing 'data' array");
  }
  const models: ModelInfo[] = [];
  for (const item of data) {
    const obj = asRecord(item);
    if (obj === undefined) {
      throw LlmClientError.parse("models list entry must be an object");
    }
    const id = asNonEmptyString(obj["id"]);
    if (id === undefined) {
      throw LlmClientError.parse("models list entry missing non-empty 'id'");
    }
    models.push({ id, ...(includeOpenRouterFields ? openRouterFacts(obj) : {}) });
  }
  return models;
}

/** The facts OpenRouter publishes about a model (spec §7.1). */
function openRouterFacts(obj: Record<string, unknown>): Omit<ModelInfo, "id"> {
  const architecture = asRecord(obj["architecture"]);
  const levels = asRecord(obj["reasoning"])?.["supported_efforts"];
  const parameters = obj["supported_parameters"];
  return publishedFacts({
    display_name: asNonEmptyString(obj["name"]),
    context_window: nonNegIntField(obj, "context_length"),
    max_output: nonNegIntField(asRecord(obj["top_provider"]), "max_completion_tokens"),
    input_modalities: openRouterModalities(architecture?.["input_modalities"]),
    output_modalities: openRouterModalities(architecture?.["output_modalities"]),
    reasoning_efforts: Array.isArray(levels) ? levels.filter(isReasoningEffort) : undefined,
    tool_use: Array.isArray(parameters) ? parameters.includes("tools") : undefined,
    structured_outputs: Array.isArray(parameters)
      ? parameters.includes("structured_outputs")
      : undefined,
  });
}

/** OpenRouter's kinds of data under their standard names, in its order. */
function openRouterModalities(value: unknown): string[] | undefined {
  return Array.isArray(value)
    ? value.filter((v) => typeof v === "string").map((v) => (v === "file" ? "document" : v))
    : undefined;
}

/** The facts that are published: a field without a value is left out, not set to `undefined`. */
export function publishedFacts(facts: {
  [K in keyof Omit<ModelInfo, "id">]: ModelInfo[K] | undefined;
}): Omit<ModelInfo, "id"> {
  return Object.fromEntries(Object.entries(facts).filter(([, value]) => value !== undefined));
}

/** The filename OpenAI is sent for a document that has none: it refuses file data without one. */
export const DEFAULT_DOCUMENT_NAME = "document.pdf";

/** A source as the one string the OpenAI wires take: a data URL, or the URL itself. */
export function mediaUrl(source: MediaSource): string {
  switch (source.kind) {
    case "base64":
      return `data:${source.media_type};base64,${source.data}`;
    case "url":
      return source.url;
    default:
      return assertNever(source, "unhandled MediaSource");
  }
}

/**
 * The output of a tool result in an OpenAI dialect: the text, wrapped when it is an error, and the
 * media after it (spec §7, "Images and documents in a tool result").
 */
export function toolResultOutput(
  block: Extract<ContentBlock, { kind: "tool_result" }>,
  textType: string,
  mediaPart: (block: MediaBlock) => unknown,
): unknown {
  const text = block.is_error ? jsonInString({ error: block.output }) : block.output;
  return textAndMedia(text, textType, (block.media ?? []).map(mediaPart));
}

/** `text` alone without media, otherwise a list: the text, when there is any, then the media. */
export function textAndMedia(text: string, textType: string, media: readonly unknown[]): unknown {
  if (media.length === 0) {
    return text;
  }
  return [...(text.length > 0 ? [{ type: textType, text }] : []), ...media];
}

/** The options that are set, under the provider's names for them. */
export function setOptions(options: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(options).filter(([, value]) => value !== undefined));
}

/**
 * The place of an MCP server's token in a request body, `prefix` before it: it holds the
 * credential, not the token. `jsonBody` reads the token when it encodes the body for an attempt,
 * so a credential closed by then fails as `configuration` and nothing is sent (spec §2.4, §6.2.1).
 */
export class McpToken {
  readonly #credential: ProviderCredential;
  readonly #prefix: string;

  constructor(credential: ProviderCredential, prefix: string) {
    this.#credential = credential;
    this.#prefix = prefix;
  }

  toJSON(): string {
    const exposed = exposeCredential(this.#credential);
    if (exposed.kind !== "oauth_bearer") {
      throw LlmClientError.configuration(
        "an MCP server's authorization must be an oauth_bearer credential",
      );
    }
    return this.#prefix + exposed.token;
  }
}

/**
 * The place of an MCP server's token in a body, `prefix` before it; pre-flight has checked the
 * `authorization` is an open `oauth_bearer` credential (spec §2.5, step 9).
 */
export function mcpToken(credential: ProviderCredential, prefix = ""): McpToken {
  return new McpToken(credential, prefix);
}

/** A location as Anthropic, OpenAI and OpenRouter take it. */
export function wireLocation(
  location: UserLocation | undefined,
): Record<string, unknown> | undefined {
  return location === undefined
    ? undefined
    : setOptions({
        type: "approximate",
        city: location.city,
        region: location.region,
        country: location.country,
        timezone: location.timezone,
      });
}

/** The citation with the fields that have a value, or `undefined` without a source (spec §7). */
export function citation(
  fields: { readonly [K in keyof Citation]?: Citation[K] | undefined },
): Citation | undefined {
  const { url, file_id, container_id, title, cited_text, page, start, end, encrypted } = fields;
  if (url === undefined && file_id === undefined && title === undefined) {
    return undefined;
  }
  return {
    ...(url !== undefined ? { url } : {}),
    ...(file_id !== undefined ? { file_id } : {}),
    ...(container_id !== undefined ? { container_id } : {}),
    ...(title !== undefined ? { title } : {}),
    ...(cited_text !== undefined ? { cited_text } : {}),
    ...(page !== undefined ? { page } : {}),
    ...(start !== undefined && end !== undefined && start < end ? { start, end } : {}),
    ...(encrypted !== undefined ? { encrypted } : {}),
  };
}

/** A `url_citation` object of the OpenAI wires (spec §7). */
export function urlCitation(obj: Record<string, unknown>): Citation | undefined {
  const url = asNonEmptyString(obj["url"]);
  if (url === undefined) {
    return undefined;
  }
  return citation({
    url,
    title: asNonEmptyString(obj["title"]),
    cited_text: asNonEmptyString(obj["content"]),
    start: nonNegIntField(obj, "start_index"),
    end: nonNegIntField(obj, "end_index"),
  });
}

/** Every item of `list` that `read` finds a citation in; `list` may be anything. */
export function citationsIn(
  list: unknown,
  read: (item: Record<string, unknown>) => Citation | undefined,
): Citation[] {
  return Array.isArray(list)
    ? list.flatMap((raw) => {
        const item = asRecord(raw);
        const found = item === undefined ? undefined : read(item);
        return found === undefined ? [] : [found];
      })
    : [];
}

/** A `provider_tool` chunk or block: the two have the same form. */
export function providerToolBlock(
  provider: ProviderKind,
  data: Record<string, unknown>,
): { readonly kind: "provider_tool"; readonly provider: ProviderKind; readonly data: JsonObject } {
  return { kind: "provider_tool", provider, data: data as JsonObject };
}

/**
 * The token counts of two `usage` objects of one stream: a count that `next`, the later one, leaves out, or
 * that is no token count, keeps its earlier value (spec §7).
 */
export function mergeCounts(
  held: Readonly<Record<string, unknown>>,
  next: Record<string, unknown>,
): Record<string, unknown> {
  const counts: Record<string, unknown> = { ...held };
  for (const [name, value] of Object.entries(next)) {
    const nested = asRecord(value);
    const count =
      nested === undefined
        ? nonNegIntField(next, name)
        : mergeCounts(asRecord(held[name]) ?? {}, nested);
    if (count !== undefined) {
      counts[name] = count;
    }
  }
  return counts;
}

/**
 * Keeps apart the text blocks of a stream that follow each other directly, and its thinking blocks: it
 * knows which block the last text or thinking came from, until another kind ends it (spec §7).
 */
export class StreamBlocks {
  #text: string | undefined;
  #thinking: number | undefined;

  /** Adds text of the block `key`, with its `phase`, after a `text_stop` when another text block is still open. */
  push(chunks: StreamingChunk[], key: string, text: string, phase?: string): void {
    this.#closeText(chunks);
    if (this.#text !== undefined && this.#text !== key) {
      chunks.push({ kind: "text_stop" });
    }
    this.#text = key;
    chunks.push(textDelta(text, phase));
  }

  isOpen(key: string): boolean {
    return this.#text === key;
  }

  /** Leaves no text open when a chunk of another kind follows the last text among the event's `chunks`. */
  #closeText(chunks: readonly StreamingChunk[]): void {
    for (const chunk of chunks.toReversed()) {
      switch (chunk.kind) {
        case "text_delta":
          return;
        case "thinking_delta":
        case "thinking_signature":
        case "thinking_encrypted":
        case "redacted_thinking":
        case "provider_tool":
        case "tool_use_start":
          this.#text = undefined;
          return;
        case "text_signature":
        case "text_stop":
        case "thinking_stop":
        case "citation":
        case "tool_use_delta":
        case "tool_use_signature":
        case "tool_use_stop":
        case "message_delta":
        case "model_id":
        case "upstream_route":
          break;
        default:
          assertNever(chunk, "unhandled StreamingChunk");
      }
    }
  }

  /**
   * Looks at the chunks of one event, whose thinking is of the block `thinking`: a `thinking_stop` goes
   * before it when another thinking block is still open, and a chunk of another kind leaves no block open.
   */
  after(chunks: StreamingChunk[], thinking: number): void {
    this.#closeText(chunks);
    let stopAt: number | undefined;
    for (const [at, chunk] of chunks.entries()) {
      switch (chunk.kind) {
        case "thinking_delta":
        case "thinking_signature":
        case "thinking_encrypted":
          if (this.#thinking !== undefined && this.#thinking !== thinking) {
            stopAt = at;
          }
          this.#thinking = thinking;
          break;
        case "redacted_thinking":
        case "provider_tool":
        case "tool_use_start":
        case "text_delta":
          this.#thinking = undefined;
          break;
        case "text_signature":
        case "text_stop":
        case "thinking_stop":
        case "citation":
        case "tool_use_delta":
        case "tool_use_signature":
        case "tool_use_stop":
        case "message_delta":
        case "model_id":
        case "upstream_route":
          break;
        default:
          assertNever(chunk, "unhandled StreamingChunk");
      }
    }
    if (stopAt !== undefined) {
      chunks.splice(stopAt, 0, { kind: "thinking_stop" });
    }
  }
}

/** Extracts at most one text-only `system` message (`spec/v0.3.md` §7). */
export function extractSingleSystemText(messages: readonly Message[]): string | undefined {
  let found: string | undefined;
  for (const msg of messages) {
    if (msg.role !== "system") {
      continue;
    }
    if (found !== undefined) {
      throw LlmClientError.internal("at most one system message is allowed");
    }
    let buf = "";
    for (const block of msg.content) {
      switch (block.kind) {
        case "text":
          buf += block.text;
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
    found = buf;
  }
  return found;
}

const utf8Encoder = new TextEncoder();

/**
 * Percent-encodes a single URL path segment per RFC 3986 unreserved characters so
 * caller-controlled model/deployment names cannot inject path traversal or query delimiters.
 */
export function encodePathSegment(segment: string): string {
  if (!segment.isWellFormed()) {
    throw LlmClientError.configuration(NOT_WELL_FORMED);
  }
  if (segment === ".") {
    return "%2E";
  }
  if (segment === "..") {
    return "%2E%2E";
  }
  const bytes = utf8Encoder.encode(segment);
  let out = "";
  for (const byte of bytes) {
    const isUnreserved =
      (byte >= 0x41 && byte <= 0x5a) || // A-Z
      (byte >= 0x61 && byte <= 0x7a) || // a-z
      (byte >= 0x30 && byte <= 0x39) || // 0-9
      byte === 0x2d || // -
      byte === 0x2e || // .
      byte === 0x5f || // _
      byte === 0x7e; // ~
    if (isUnreserved) {
      out += String.fromCodePoint(byte);
    } else {
      out += `%${byte.toString(16).toUpperCase().padStart(2, "0")}`;
    }
  }
  return out;
}

/** The OpenAI-family `error.code` values that say the account's quota or spend limit is reached. */
const OPENAI_QUOTA_CODES: ReadonlySet<string> = new Set([
  "insufficient_quota",
  "billing_not_active",
  "credit_balance_exhausted",
  "project_spend_limit_exceeded",
  "organization_spend_limit_exceeded",
  "api_key_spend_limit_exceeded",
  "organization_usage_limit_exceeded",
]);

/**
 * The status of a server-side failure an OpenAI-family error object names by its code or its type, and
 * `undefined` for any other error (spec §7).
 */
export function openAiTransientStatus(code: string | undefined, ty: string | undefined): number | undefined {
  if (code === "overloaded" || ty === "overloaded_error") {
    return 529;
  }
  if (code === "server_is_overloaded" || ty === "service_unavailable_error") {
    return 503;
  }
  return code === "server_error" || ty === "server_error" || ty === "api_error" ? 500 : undefined;
}

/** Whether an OpenAI-family `error.code` says the account's credit or spend limit is reached. */
export function isOpenAiQuotaCode(code: unknown): boolean {
  return typeof code === "string" && OPENAI_QUOTA_CODES.has(code);
}

/**
 * The `reason` of a `429` (`spec/v0.3.md` §6.2.4): `quota` when the error body says the account's
 * credit, spend or billing limit is reached, else `rate`. A body that is not JSON, or lacks the
 * vendor's field, gives `rate`.
 */
export function rateLimitReason(kind: ProviderKind, body: Uint8Array): RateLimitReason {
  const error = (): Record<string, unknown> | undefined => {
    try {
      return asRecord(asRecord(parseWireJson(decodeUtf8Lossy(body)))?.["error"]);
    } catch {
      return undefined;
    }
  };
  let quota: boolean;
  switch (kind) {
    case "openai":
    case "openai_compatible":
      quota = isOpenAiQuotaCode(error()?.["code"]);
      break;
    case "anthropic":
      quota = asRecord(error()?.["details"])?.["error_code"] === "enforced_spend_limit_reached";
      break;
    case "gemini": {
      let root: unknown;
      try {
        root = parseWireJson(decodeUtf8Lossy(body));
      } catch {
        root = undefined;
      }
      quota = geminiQuota(root);
      break;
    }
    // No server of the protocol states a quota in its body.
    case "openrouter":
    case "system_one":
      quota = false;
      break;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
  return quota ? "quota" : "rate";
}

const GEMINI_QUOTA_FAILURE = "type.googleapis.com/google.rpc.QuotaFailure";
const GEMINI_RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo";
/** The largest protobuf `Duration`, in seconds. */
const MAX_PROTO_DURATION_SECONDS = 315_576_000_000n;
/** A protobuf JSON duration: ASCII digits of whole seconds, optionally `.` and 1–9 digits, `s`. */
const PROTO_DURATION = /^(\d+)(?:\.(\d{1,9}))?s$/;

/** The entries of a Google error body's `error.details[]` with this `@type`. */
function googleDetails(body: unknown, typeUrl: string): Record<string, unknown>[] {
  const details = asRecord(asRecord(body)?.["error"])?.["details"];
  if (!Array.isArray(details)) {
    return [];
  }
  return details
    .map(asRecord)
    .filter((d): d is Record<string, unknown> => d?.["@type"] === typeUrl);
}

/**
 * A Gemini `429` is a quota when a `QuotaFailure` violation names the daily quota (`quotaId`
 * containing `PerDay`) or a quota of `"0"` for the model on the caller's tier (spec §6.2.4).
 */
function geminiQuota(body: unknown): boolean {
  return googleDetails(body, GEMINI_QUOTA_FAILURE).some((d) => {
    const violations = d["violations"];
    return (
      Array.isArray(violations) &&
      violations.some((raw) => {
        const v = asRecord(raw);
        const quotaId = v?.["quotaId"];
        return (
          (typeof quotaId === "string" && quotaId.includes("PerDay")) || v?.["quotaValue"] === "0"
        );
      })
    );
  });
}

/**
 * The delay hint, in milliseconds, a `429`'s body gives when its headers give none (spec §6.2.4): a
 * Gemini `RetryInfo.retryDelay` on a rate limit, rounded up to whole milliseconds, or the time until
 * a per-minute limit of OpenRouter resets. Everything else gives none.
 */
export function bodyDelayHint(
  kind: ProviderKind,
  body: Uint8Array,
  nowEpochMs: number,
): number | undefined {
  switch (kind) {
    case "gemini": {
      let root: unknown;
      try {
        root = parseWireJson(decodeUtf8Lossy(body));
      } catch {
        return undefined;
      }
      if (geminiQuota(root)) {
        return undefined;
      }
      const delay = googleDetails(root, GEMINI_RETRY_INFO)[0]?.["retryDelay"];
      return typeof delay === "string" ? parseProtoDuration(delay) : undefined;
    }
    case "openrouter": {
      let root: unknown;
      try {
        root = parseWireJson(decodeUtf8Lossy(body));
      } catch {
        return undefined;
      }
      const metadata = asRecord(asRecord(asRecord(root)?.["error"])?.["metadata"]);
      const reset = asRecord(metadata?.["headers"])?.["X-RateLimit-Reset"];
      if (!OPENROUTER_MINUTE_LIMITS.has(metadata?.["limit_source"]) || typeof reset !== "string") {
        return undefined;
      }
      const wait = (parseUnsignedMs(reset, 1n) ?? 0) - nowEpochMs;
      return wait > 0 ? wait : undefined;
    }
    case "openai":
    case "openai_compatible":
    case "anthropic":
    case "system_one":
      return undefined;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/** The `limit_source`s of an OpenRouter `429` whose limit resets at the next full minute. */
const OPENROUTER_MINUTE_LIMITS: ReadonlySet<unknown> = new Set([
  "openrouter_free_tier_per_minute",
  "openrouter_new_account",
]);

/**
 * A protobuf JSON duration (`"39s"`, `"39.844676573s"`) in whole milliseconds, rounded up; at most
 * the protobuf range. Integer arithmetic keeps the largest duration exact.
 */
function parseProtoDuration(text: string): number | undefined {
  const m = PROTO_DURATION.exec(text);
  if (m === null) {
    return undefined;
  }
  // The range has 12 digits: a longer number is refused before it is parsed.
  const digits = (m[1] as string).replace(/^0+(?=\d)/, "");
  if (digits.length > 12) {
    return undefined;
  }
  const seconds = BigInt(digits);
  if (seconds > MAX_PROTO_DURATION_SECONDS) {
    return undefined;
  }
  const nanos = BigInt((m[2] ?? "").padEnd(9, "0"));
  return Number(seconds * 1000n + (nanos + 999_999n) / 1_000_000n);
}

/** The seconds of a protobuf JSON duration, as written. */
export function parseProtoSeconds(value: unknown): number | undefined {
  return typeof value === "string" && parseProtoDuration(value) !== undefined
    ? Number(value.slice(0, -1))
    : undefined;
}

export type OpenAiErrorParseResult =
  | { readonly kind: "classified"; readonly error: LlmClientError }
  | { readonly kind: "message"; readonly message: string };

const OPENAI_OVERFLOW_PHRASES = [
  "exceeds the available context size",
  "maximum context length",
  "maximum model length",
  "longer than the model's context length",
  "context window",
  "n_ctx",
] as const;

/**
 * The spec's context-overflow rule of OpenAI's dialect, for an error body and a stream's error event.
 * `BadRequestError` is vLLM's type for every `400`, `invalid_request_error` older llama.cpp's, so there the
 * message decides.
 */
export function isOpenAiContextOverflow(
  code: string | undefined,
  type: string | undefined,
  message: string,
): boolean {
  const lower = message.toLowerCase();
  return (
    code === "context_length_exceeded" ||
    type === "exceed_context_size_error" ||
    (code === undefined &&
      (type === undefined || type === "BadRequestError" || type === "invalid_request_error") &&
      OPENAI_OVERFLOW_PHRASES.some((phrase) => lower.includes(phrase)))
  );
}

/** Classifies OpenAI-family `{ error: { code, type, message } }` error bodies. */
export function parseOpenAiError(
  status: number,
  body: Uint8Array,
  model: string,
): OpenAiErrorParseResult {
  const raw = decodeUtf8Lossy(body);
  const fields = openAiErrorFields(body);
  if (fields === undefined) {
    return { kind: "message", message: raw };
  }
  const { code, type, message = raw } = fields;

  if (status === 400 && isOpenAiContextOverflow(code, type, message)) {
    return { kind: "classified", error: LlmClientError.contextExceeded(model) };
  }

  const formatted = code !== undefined ? `${code}: ${message}` : message;
  return { kind: "message", message: formatted };
}

/**
 * What OpenAI's `error` object says; an empty code or type counts as absent (spec §7), as all do without one.
 * `undefined` for a body that is not a JSON object: its text is no error message to match a rule against.
 */
export function openAiErrorFields(body: Uint8Array):
  | {
      readonly code: string | undefined;
      readonly type: string | undefined;
      readonly message: string | undefined;
    }
  | undefined {
  let val: unknown;
  try {
    val = parseWireJson(decodeUtf8Lossy(body));
  } catch {
    return undefined;
  }
  const root = asRecord(val);
  if (root === undefined) {
    return undefined;
  }
  const error = asRecord(root["error"]);
  return {
    code: asNonEmptyString(error?.["code"]),
    type: asNonEmptyString(error?.["type"]),
    message: asString(error?.["message"]),
  };
}

/** The objects of a list; another entry is an object without fields, so what it lacks is refused. */
export function entries(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value) ? value.map((entry) => asRecord(entry) ?? {}) : [];
}

/** The sum of the named counts, or `undefined` when there is none of them. */
function sumOf(
  counts: Record<string, unknown> | undefined,
  ...names: readonly string[]
): number | undefined {
  const found = names.map((name) => nonNegIntField(counts, name)).filter((n) => n !== undefined);
  return found.length > 0 ? sumTokenCounts(...found) : undefined;
}

/** The input and output tokens of a Gemini answer (spec §8). */
export function geminiTokenCounts(
  root: Record<string, unknown>,
): readonly [input: number | undefined, output: number | undefined] {
  const counts = asRecord(root["usageMetadata"]);
  return [
    sumOf(counts, "promptTokenCount", "toolUsePromptTokenCount"),
    sumOf(counts, "candidatesTokenCount", "thoughtsTokenCount"),
  ];
}

/**
 * The first candidate of a Gemini answer or of a stream's event, and whether it says that it is finished; or
 * the error that says why there is none. `what` names the answer; `finishReason` maps Gemini's reasons (spec §7).
 */
export function readGeminiCandidate(
  root: Record<string, unknown>,
  what: string,
  finishReason: (reason: string) => FinishReason,
): { candidate: Record<string, unknown>; finished: boolean } {
  const candidate = entries(root["candidates"])[0];
  const reason = asNonEmptyString(
    candidate === undefined
      ? asRecord(root["promptFeedback"])?.["blockReason"]
      : candidate["finishReason"],
  );
  const finish = reason === undefined ? undefined : finishReason(reason);
  if (finish?.kind === "filtered") {
    throw LlmClientError.filtered(finish.reason);
  }
  if (finish?.kind === "max_tokens") {
    throw LlmClientError.parse(`the ${what} answer is cut off at the model's output limit`);
  }
  if (finish?.kind === "malformed_output") {
    throw LlmClientError.parse(`Gemini says that the ${what} answer is malformed`);
  }
  if (candidate === undefined) {
    throw noAnswer(what, "candidate");
  }
  return { candidate, finished: finish !== undefined };
}

/** The first candidate of a complete Gemini answer; one without a `finishReason` is not finished (spec §7). */
export function finishedGeminiCandidate(
  root: Record<string, unknown>,
  what: string,
  finishReason: (reason: string) => FinishReason,
): Record<string, unknown> {
  const { candidate, finished } = readGeminiCandidate(root, what, finishReason);
  if (!finished) {
    throw noAnswer(what, "finishReason");
  }
  return candidate;
}

/** The error text of an error object after a `2xx` head that has no message (spec §7). */
export const NO_ERROR_MESSAGE = "upstream stream error";

/** An SSE event's data as the JSON object it must be (spec §7). */
export function eventObject(data: string, what: string): Record<string, unknown> {
  const root = asRecord(parseVendorJson(data, `${what} SSE`));
  if (root === undefined) {
    throw LlmClientError.parse(`a ${what} SSE event is not a JSON object`);
  }
  return root;
}

/** The error of a `2xx` answer that lacks the field its content is in (spec §7). */
export function noAnswer(what: string, field: string): LlmClientError {
  return LlmClientError.parse(`the ${what} answer has no ${field}`);
}

/** One entry of an answer's content, as `what` calls it: the object it must be (spec §7). */
export function jsonEntry(entry: unknown, what: string): Record<string, unknown> {
  const object = asRecord(entry);
  if (object === undefined) {
    throw LlmClientError.parse(`${what} is not a JSON object`);
  }
  return object;
}

/** An entry that must state its type, and that type. */
export function typedEntry(
  entry: unknown,
  what: string,
): readonly [object: Record<string, unknown>, type: string] {
  const object = jsonEntry(entry, what);
  const type = asNonEmptyString(object["type"]);
  if (type === undefined) {
    throw LlmClientError.parse(`${what} has no type`);
  }
  return [object, type];
}

/** The JSON object of an answer; `what` names the answer. */
export function jsonAnswer(raw: Uint8Array, what: string): Record<string, unknown> {
  const val = parseVendorBody(raw, what);
  const root = asRecord(val);
  if (root === undefined) {
    throw LlmClientError.parse(`the ${what} answer is not a JSON object`);
  }
  return root;
}

/** The bytes, or `undefined` when there are none or the text is not base64 (RFC 4648). */
export function strictBase64(data: string): Buffer | undefined {
  const bytes = Buffer.from(data, "base64");
  // `Buffer.from` skips what is not base64, so the bytes are written back to compare.
  return bytes.length > 0 && bytes.toString("base64") === data ? bytes : undefined;
}

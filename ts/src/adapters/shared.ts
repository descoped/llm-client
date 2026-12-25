import { exposeCredential, type ProviderCredential } from "../credential.js";
import { parseUnsignedMs } from "../egress.js";
import { LlmClientError, type RateLimitReason, walkJson } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind } from "../profile.js";
import { compareCodePoints } from "../routing.js";
import {
  defined,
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
  type TokenUsage,
  type UserLocation,
  writtenAsInteger,
  type ContentBlock,
  type MediaBlock,
  type MediaSource,
  type FinishReason,
} from "../types.js";
import { isOpenAiQuotaCode, openAiDialectError, refuseUpstreamError } from "./errors.js";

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
  return requireWellFormedJson(walkJson("configuration", () => JSON.stringify(body)));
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
  return walkJson("configuration", () => inString(value));
}

/** As `jsonInString`, for JSON that a provider sent. */
export function answerInString(value: unknown): string {
  return walkJson("parse", () => inString(value));
}

function inString(value: unknown): string {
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
export function parseOpenAiModelsList(kind: ProviderKind, rawBody: Uint8Array): ModelInfo[] {
  const val = parseVendorBody(rawBody, "models list");
  const root = asRecord(val);
  refuseUpstreamError(kind, root?.["error"], (resp) => openAiDialectError(resp, ""));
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
    models.push({ id, ...(kind === "openrouter" ? openRouterFacts(obj) : {}) });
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
 * The fields of two `usage` objects of one stream: a value of `next`, the later one, replaces the earlier one of
 * its name, `null` replaces nothing, and an object is read together with the earlier one (spec §7).
 */
function mergeFields(
  held: Readonly<Record<string, unknown>>,
  next: Record<string, unknown>,
): Record<string, unknown> {
  const fields = new Map(Object.entries(held));
  for (const [name, value] of Object.entries(next)) {
    const nested = asRecord(value);
    if (nested !== undefined) {
      fields.set(name, mergeFields(asRecord(fields.get(name)) ?? {}, nested));
    } else if (value !== null || !fields.has(name)) {
      fields.set(name, value);
    }
  }
  return Object.fromEntries(fields);
}

/** How a provider's `usage` of a chat answer is read. */
export interface UsageForm {
  readonly counts: (usage: Record<string, unknown>) => TokenUsage | undefined;
  /**
   * The fields that a count or the service tier is read from, which `vendor` leaves out (spec §2.4): a whole
   * field, or with names the ones of an object.
   */
  readonly named: ReadonlyMap<string, readonly string[]>;
}

/** The counts of `counts` with the `vendor` of `fields`; `undefined` when there is no count. */
function usageWithVendor(
  form: UsageForm,
  counts: Record<string, unknown>,
  fields: Record<string, unknown>,
): TokenUsage | undefined {
  const usage = form.counts(counts);
  if (usage === undefined) {
    return undefined;
  }
  const vendor = Object.entries(fields).flatMap(([name, value]): Array<[string, unknown]> => {
    const inner = form.named.get(name);
    if (inner === undefined) {
      return [[name, value]];
    }
    const rest =
      inner.length > 0 ? Object.entries(asRecord(value) ?? {}).filter(([key]) => !inner.includes(key)) : [];
    return rest.length > 0 ? [[name, Object.fromEntries(rest)]] : [];
  });
  return vendor.length > 0 ? { ...usage, vendor: Object.fromEntries(vendor) as JsonObject } : usage;
}

/** The usage of a unary answer's `usage` object; `undefined` when it has no count. */
export function readUsageObject(form: UsageForm, value: unknown): TokenUsage | undefined {
  const usage = asRecord(value);
  return usage === undefined ? undefined : usageWithVendor(form, usage, usage);
}

/** What the events of one chat stream have said of its usage and its service tier so far. */
export class StreamUsage {
  readonly #form: UsageForm;
  #counts: Record<string, unknown> = {};
  #fields: Record<string, unknown> = {};
  #serviceTier: string | undefined;

  constructor(form: UsageForm) {
    this.#form = form;
  }

  /** Reads a later `usage` object together with the earlier ones. */
  add(usage: Record<string, unknown>): void {
    this.#counts = mergeCounts(this.#counts, usage);
    this.#fields = mergeFields(this.#fields, usage);
  }

  /** Notes the tier an event names; an event that names none leaves the earlier one. */
  nameTier(value: unknown): void {
    this.#serviceTier = asNonEmptyString(value) ?? this.#serviceTier;
  }

  get serviceTier(): string | undefined {
    return this.#serviceTier;
  }

  counts(): TokenUsage | undefined {
    return this.#form.counts(this.#counts);
  }

  read(): TokenUsage | undefined {
    return usageWithVendor(this.#form, this.#counts, this.#fields);
  }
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

/**
 * The text of each opening `system` message, and the messages from the first `user` or `assistant` message on, which
 * hold the later `system` messages in their places (`spec/v0.3.md` §2.4). Every `system` message holds text alone.
 */
export function splitOpeningSystem(messages: readonly Message[]): {
  opening: readonly string[];
  conversation: readonly Message[];
} {
  const first = messages.findIndex((msg) => msg.role !== "system");
  const start = first === -1 ? messages.length : first;
  const conversation = messages.slice(start);
  for (const msg of conversation) {
    if (msg.role === "system") {
      systemMessageText(msg);
    }
  }
  return { opening: messages.slice(0, start).map(systemMessageText), conversation };
}

/** The text blocks of a `system` message, joined; any other block is refused. */
export function systemMessageText(msg: Message): string {
  let text = "";
  for (const block of msg.content) {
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
        throw LlmClientError.configuration("system message may contain only text content blocks");
      default:
        assertNever(block, "unhandled ContentBlock");
    }
  }
  return text;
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

/** The objects of a list; another entry is an object without fields, so what it lacks is refused. */
export function entries(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value) ? value.map((entry) => asRecord(entry) ?? {}) : [];
}

/**
 * The total of the named usage counts that are reported, at most `MAX_TOKEN_COUNT`; `undefined` when none of them
 * is (spec §2.4, §7).
 */
export function sumOf(
  counts: Record<string, unknown> | undefined,
  ...names: readonly string[]
): number | undefined {
  const found = names.map((name) => nonNegIntField(counts, name)).filter((n) => n !== undefined);
  const total = found.reduce((sum, n) => sum + n, 0);
  return found.length > 0 ? Math.min(total, MAX_TOKEN_COUNT) : undefined;
}

/** The `usage` of these counts; `undefined` when none of them is reported (spec §7). */
export function reportedUsage(counts: {
  readonly [K in keyof TokenUsage]: TokenUsage[K] | undefined;
}): TokenUsage | undefined {
  const usage: TokenUsage = {
    ...defined("input_tokens", counts.input_tokens),
    ...defined("output_tokens", counts.output_tokens),
    ...defined("cached_tokens", counts.cached_tokens),
    ...defined("cache_write_tokens", counts.cache_write_tokens),
    ...defined("web_search_requests", counts.web_search_requests),
  };
  return Object.keys(usage).length > 0 ? usage : undefined;
}

/** The input and output tokens of a Gemini answer (spec §8). */
export function geminiTokenCounts(
  root: Record<string, unknown>,
): readonly [input: number | undefined, output: number | undefined] {
  return geminiMetadataCounts(asRecord(root["usageMetadata"]));
}

/** The input and output tokens of a `usageMetadata`. */
export function geminiMetadataCounts(
  counts: Record<string, unknown> | undefined,
): readonly [input: number | undefined, output: number | undefined] {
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

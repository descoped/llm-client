import { StreamAggregator } from "./aggregator.js";
import { ProviderCredential, type ProviderAuthMode } from "./credential.js";
import type { DecisionCapabilities, DecisionRequest, DecisionResponse } from "./decision.js";
import { LlmClientError, StreamAggregatorError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import type { Limiter } from "./limiter.js";
import type { LlmObserver } from "./observer.js";
import type { ProviderKind } from "./profile.js";
import { RateLimitRetry, type RetryPolicy } from "./retry.js";
import { ClientIdentity } from "./tls.js";
import type { TraceContext } from "./trace_context.js";
import { MAX_COUNT } from "./types.js";
import type {
  EmbeddingRequest,
  EmbeddingResponse,
  ImageRequest,
  ImageResponse,
  SpeechChunk,
  SpeechRequest,
  SpeechResponse,
  TranscriptionRequest,
  TranscriptionResponse,
  JsonValue,
  LlmRequest,
  LlmResponse,
  ModelInfo,
  ChatCapability,
  ProviderTool,
  StreamingChunk,
  ContentBlock,
  MediaSource,
  Message,
  Role,
} from "./types.js";

export type ChunkStream = AsyncIterable<StreamingChunk>;

/**
 * The chunks of `SpeechGenerator.generateSpeechStream`. Leaving the iteration early (`break` in `for await`,
 * or the iterator's `return()`) ends the call, as for a `ChunkStream`.
 */
export type SpeechStream = AsyncIterable<SpeechChunk>;

export const DEFAULT_CONNECT_TIMEOUT_MS = 30_000;
export const DEFAULT_UNARY_DEADLINE_MS = 600_000;
export const DEFAULT_AWAITING_RESPONSE_MS = 600_000;
export const DEFAULT_STREAM_IDLE_MS = 600_000;
export const MAX_MODEL_LIST_PAGES = 20;

export interface ClientOptions {
  readonly connectTimeoutMs?: number;
  readonly unaryDeadlineMs?: number;
  readonly awaitingResponseMs?: number;
  readonly streamIdleMs?: number;
  /** Decides whether a failed attempt is retried (`spec/v0.3.md` §6.2); `new RateLimitRetry()` by default. */
  readonly retryPolicy?: RetryPolicy;
  /** Admits each attempt (§6.2.5); absent means no admission step and no overhead. */
  readonly limiter?: Limiter;
  /**
   * Replaces the capabilities the adapter's `Chat` advertises (`spec/v0.3.md` §2.5, §6.1); an empty set is a chat
   * with none. It changes nothing else the provider gives out.
   */
  readonly chatCapabilitiesOverride?: ReadonlySet<ChatCapability>;
  readonly openrouterReferer?: string;
  readonly openrouterTitle?: string;
  readonly openrouterProviderPreferences?: JsonValue;
  /** Receives attempt and call events (`spec/v0.3.md` §6.5); absent reports nothing. */
  readonly observer?: LlmObserver;
  /** PEM certificates of the only authorities the provider trusts, in place of Node's default roots (§6.6). */
  readonly trustAnchorsPem?: string;
  /** Presented to a server that asks for a client certificate (§6.6); it may be closed once the provider is built. */
  readonly clientIdentity?: ClientIdentity;
  /**
   * Gives each HTTP attempt its `traceparent` and `tracestate` headers (§6.7); absent sends neither. It is called in
   * the async context of the call and must not block; when it throws or returns a promise, the headers are left out.
   */
  readonly traceContext?: () => TraceContext | undefined | null;
}

export interface ResolvedClientOptions {
  readonly connectTimeoutMs: number;
  readonly unaryDeadlineMs: number;
  readonly awaitingResponseMs: number;
  readonly streamIdleMs: number;
  readonly retryPolicy: RetryPolicy;
  readonly limiter: Limiter | undefined;
  readonly chatCapabilitiesOverride: ReadonlySet<ChatCapability> | undefined;
  readonly openrouterReferer: string | undefined;
  readonly openrouterTitle: string | undefined;
  readonly openrouterProviderPreferences: JsonValue | undefined;
  readonly observer: LlmObserver | undefined;
  readonly trustAnchorsPem: string | undefined;
  readonly clientIdentity: ClientIdentity | undefined;
  readonly traceContext: (() => TraceContext | undefined | null) | undefined;
}

const KNOWN_CLIENT_OPTION_KEYS: ReadonlySet<string> = new Set([
  "connectTimeoutMs",
  "unaryDeadlineMs",
  "awaitingResponseMs",
  "streamIdleMs",
  "retryPolicy",
  "limiter",
  "chatCapabilitiesOverride",
  "openrouterReferer",
  "openrouterTitle",
  "openrouterProviderPreferences",
  "observer",
  "trustAnchorsPem",
  "clientIdentity",
  "traceContext",
]);

function validateNonNegFiniteNumber(value: unknown, defaultValue: number, field: string): number {
  if (value === undefined) {
    return defaultValue;
  }
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw LlmClientError.configuration(`ClientOptions.${field} must be a finite non-negative number`);
  }
  return value;
}

function validatePositiveFiniteNumber(
  value: unknown,
  defaultValue: number,
  field: string,
): number {
  const checked = validateNonNegFiniteNumber(value, defaultValue, field);
  if (checked === 0) {
    throw LlmClientError.configuration(`ClientOptions.${field} must be positive`);
  }
  return checked;
}

function validatePrintableAsciiHeader(
  value: unknown,
  field: string,
): string | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== "string") {
    throw LlmClientError.configuration(`ClientOptions.${field} must be a string`);
  }
  if (value.trim().length === 0) {
    throw LlmClientError.configuration(`ClientOptions.${field} must not be blank`);
  }
  if (value.startsWith(" ") || value.endsWith(" ")) {
    // A header value has none (RFC 9110 §5.5): it would not arrive as given.
    throw LlmClientError.configuration(`ClientOptions.${field} must not start or end with a space`);
  }
  for (let i = 0; i < value.length; i++) {
    const code = value.codePointAt(i)!;
    if (code < 0x20 || code > 0x7e) {
      throw LlmClientError.configuration(
        `ClientOptions.${field} must contain only single-line printable ASCII characters`,
      );
    }
  }
  return value;
}

function validateObserver(value: unknown): LlmObserver | undefined {
  if (value === undefined) {
    return undefined;
  }
  const o = value as Partial<LlmObserver> | null;
  if (
    typeof o !== "object" ||
    o === null ||
    typeof o.onAttemptEnd !== "function" ||
    typeof o.onCallEnd !== "function"
  ) {
    throw LlmClientError.configuration(
      "ClientOptions.observer must have onAttemptEnd and onCallEnd functions",
    );
  }
  return o as LlmObserver;
}

function validateRetryPolicy(value: unknown): RetryPolicy {
  if (value === undefined) {
    return new RateLimitRetry();
  }
  const p = value as Partial<RetryPolicy> | null;
  if (typeof p !== "object" || p === null || typeof p.decide !== "function") {
    throw LlmClientError.configuration("ClientOptions.retryPolicy must have a decide function");
  }
  if (p.onSuccess !== undefined && typeof p.onSuccess !== "function") {
    throw LlmClientError.configuration("ClientOptions.retryPolicy.onSuccess must be a function");
  }
  return p as RetryPolicy;
}

function validateLimiter(value: unknown): Limiter | undefined {
  if (value === undefined) {
    return undefined;
  }
  const l = value as Partial<Limiter> | null;
  if (typeof l !== "object" || l === null || typeof l.acquire !== "function") {
    throw LlmClientError.configuration("ClientOptions.limiter must have an acquire function");
  }
  return l as Limiter;
}

/** Every adapter reads the override as a `Set`; anything else, `null` included, is refused. */
function validateChatCapabilitiesOverride(value: unknown): ReadonlySet<ChatCapability> | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (!(value instanceof Set)) {
    throw LlmClientError.configuration("ClientOptions.chatCapabilitiesOverride must be a Set");
  }
  return value as ReadonlySet<ChatCapability>;
}

/** The text itself is read when the provider is built. */
function validateTrustAnchorsPem(value: unknown): string | undefined {
  if (value !== undefined && typeof value !== "string") {
    throw LlmClientError.configuration("ClientOptions.trustAnchorsPem must be a string");
  }
  return value;
}

function validateClientIdentity(value: unknown): ClientIdentity | undefined {
  if (value !== undefined && !(value instanceof ClientIdentity)) {
    throw LlmClientError.configuration("ClientOptions.clientIdentity must be a ClientIdentity");
  }
  return value;
}

function validateTraceContext(value: unknown): ResolvedClientOptions["traceContext"] {
  if (value !== undefined && typeof value !== "function") {
    throw LlmClientError.configuration("ClientOptions.traceContext must be a function");
  }
  return value as ResolvedClientOptions["traceContext"];
}

export function resolveClientOptions(options: ClientOptions = {}): ResolvedClientOptions {
  if (typeof options !== "object" || options === null || Array.isArray(options)) {
    throw LlmClientError.configuration("ClientOptions must be a plain object");
  }
  for (const key of Object.keys(options)) {
    if (!KNOWN_CLIENT_OPTION_KEYS.has(key)) {
      throw LlmClientError.configuration(`unknown ClientOptions key '${key}'`);
    }
  }
  return {
    connectTimeoutMs: validatePositiveFiniteNumber(
      options.connectTimeoutMs,
      DEFAULT_CONNECT_TIMEOUT_MS,
      "connectTimeoutMs",
    ),
    unaryDeadlineMs: validatePositiveFiniteNumber(
      options.unaryDeadlineMs,
      DEFAULT_UNARY_DEADLINE_MS,
      "unaryDeadlineMs",
    ),
    awaitingResponseMs: validatePositiveFiniteNumber(
      options.awaitingResponseMs,
      DEFAULT_AWAITING_RESPONSE_MS,
      "awaitingResponseMs",
    ),
    streamIdleMs: validatePositiveFiniteNumber(
      options.streamIdleMs,
      DEFAULT_STREAM_IDLE_MS,
      "streamIdleMs",
    ),
    retryPolicy: validateRetryPolicy(options.retryPolicy),
    limiter: validateLimiter(options.limiter),
    chatCapabilitiesOverride: validateChatCapabilitiesOverride(options.chatCapabilitiesOverride),
    openrouterReferer: validatePrintableAsciiHeader(
      options.openrouterReferer,
      "openrouterReferer",
    ),
    openrouterTitle: validatePrintableAsciiHeader(options.openrouterTitle, "openrouterTitle"),
    openrouterProviderPreferences: options.openrouterProviderPreferences,
    observer: validateObserver(options.observer),
    trustAnchorsPem: validateTrustAnchorsPem(options.trustAnchorsPem),
    clientIdentity: validateClientIdentity(options.clientIdentity),
    traceContext: validateTraceContext(options.traceContext),
  };
}

/**
 * The connection to one provider instance: its profile, its credential and the egress (`spec/v0.3.md` §2.5).
 *
 * Apart from `listModels` it makes no call of its own. Each kind of call goes through a call interface it gives
 * out, which shares its credential, limiter, retry policy, timeouts and observer; a property left out means the
 * provider does not offer that kind of call. `close()` wipes the provider's copy of the secret and ends what it
 * gave out.
 */
export interface Provider {
  name(): string;
  kind(): ProviderKind;
  authMode(): ProviderAuthMode;
  /** Live model discovery (`spec/v0.3.md` §7.1). */
  listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]>;
  /** The provider's chat (`spec/v0.3.md` §2.5); absent when it has none. */
  readonly chat?: Chat;
  /** The provider's embeddings (`spec/v0.3.md` §7.2); absent when it has none. */
  readonly embedder?: Embedder;
  /** The provider's speech to text (`spec/v0.3.md` §7.3); absent when it has none. */
  readonly transcriber?: Transcriber;
  /** The provider's image models (`spec/v0.3.md` §7.4); absent when it has none. */
  readonly imageGenerator?: ImageGenerator;
  /** The provider's text to speech (`spec/v0.3.md` §7.5); absent when it has none. */
  readonly speechGenerator?: SpeechGenerator;
  /**
   * The provider's decisions (`spec/v0.3.md` §7.6): given out by `system_one`, `openrouter` and `openai`; absent when
   * it has none.
   */
  readonly decider?: Decider;
  close(): void;
  [Symbol.dispose](): void;
}

/**
 * Sends a conversation and returns the model's answer, with the provider's credential, limiter, retry policy and
 * observer (`spec/v0.3.md` §2.5). `Provider.chat` gives it out; closing the provider ends it.
 */
export interface Chat {
  /** What the adapter can send, the same for every model. */
  capabilities(): ReadonlySet<ChatCapability>;
  /** The smallest `max_tokens` a request may ask for. */
  minOutputTokens(): number;
  dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse>;
  dispatchStream(request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream>;
}

/**
 * Turns texts into vectors, with the provider's credential, limiter, retry policy and observer
 * (`spec/v0.3.md` §7.2). `Provider.embedder` gives it out; closing the provider ends it.
 */
export interface Embedder {
  /** One vector per text, in the order of `request.inputs`. */
  embed(request: EmbeddingRequest, signal?: AbortSignal): Promise<EmbeddingResponse>;
}

/**
 * Turns a recording into text, with the provider's credential, limiter, retry policy and observer
 * (`spec/v0.3.md` §7.3). `Provider.transcriber` gives it out; closing the provider ends it.
 */
export interface Transcriber {
  transcribe(request: TranscriptionRequest, signal?: AbortSignal): Promise<TranscriptionResponse>;
}

/**
 * Makes an image from a text, or from a text and images, with the provider's credential, limiter, retry
 * policy and observer (`spec/v0.3.md` §7.4). `Provider.imageGenerator` gives it out; closing the provider
 * ends it.
 */
export interface ImageGenerator {
  generateImage(request: ImageRequest, signal?: AbortSignal): Promise<ImageResponse>;
}

/**
 * Reads a text aloud, with the provider's credential, limiter, retry policy and observer (`spec/v0.3.md` §7.5).
 * `Provider.speechGenerator` gives it out; closing the provider ends it.
 */
export interface SpeechGenerator {
  generateSpeech(request: SpeechRequest, signal?: AbortSignal): Promise<SpeechResponse>;
  /** Gives the same audio as it is made; leaving the stream early ends the call. */
  generateSpeechStream(request: SpeechRequest, signal?: AbortSignal): Promise<SpeechStream>;
}

/**
 * Answers typed questions about one state with probabilities, with the provider's credential, limiter, retry
 * policy and observer (`spec/v0.3.md` §7.6). `Provider.decider` gives it out; closing the provider ends it.
 */
export interface Decider {
  /** What the provider's wire can send, the same for every model. */
  capabilities(): DecisionCapabilities;
  /**
   * Asks every question of `request` about its state in one call, and gives one answer per question in the
   * order asked. A request that breaks a rule, or asks for what `capabilities()` lacks, is refused with
   * `configuration` before any call.
   */
  decide(request: DecisionRequest, signal?: AbortSignal): Promise<DecisionResponse>;
}

/** An image media type (RFC 6838). */
export const IMAGE_TYPE = /^image\/[A-Za-z0-9!#$&^_.+-]+$/;

/**
 * Empty or whitespace-only, where whitespace is the Unicode White_Space property (spec §2.5).
 * `String.prototype.trim` is not that set: it strips U+FEFF and keeps U+0085.
 */
export function isBlank(text: string): boolean {
  return /^\p{White_Space}*$/u.test(text);
}

/**
 * The first two pre-flight guards, in their order (`spec/v0.3.md` §2.5, §1.6): a call already cancelled fails as
 * `cancelled`, then a call on a closed provider fails as `configuration`.
 */
export function refuseCancelledOrClosed(signal: AbortSignal | undefined, closed: boolean): void {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }
  if (closed) {
    throw providerClosed();
  }
}

/** The error of a call that a closed provider does not send (`spec/v0.3.md` §1.6, §1.7). */
export function providerClosed(): LlmClientError {
  return LlmClientError.configuration("provider has been closed");
}

/**
 * Normative pre-flight guards executed before any outbound HTTP call (`spec/v0.3.md` §2.5), for a request to
 * `chat`, which a provider of `kind` with a credential of `authMode` gave out.
 */
export function preflightCheck(
  chat: Chat,
  kind: ProviderKind,
  authMode: ProviderAuthMode,
  request: LlmRequest,
  streaming: boolean,
  signal?: AbortSignal,
): void {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }
  if (kind === "system_one") {
    throw LlmClientError.configuration("a system_one provider has no chat");
  }
  if (isBlank(request.model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  const minOut = chat.minOutputTokens();
  if (!Number.isInteger(request.max_tokens) || request.max_tokens < minOut) {
    throw LlmClientError.configuration(
      `request.max_tokens (${request.max_tokens}) is below min_output_tokens (${minOut})`,
    );
  }
  checkCounts(request);
  checkToolDefinitions(request);
  checkCapabilities(chat.capabilities(), kind, authMode, request, streaming);
  checkSampling(kind, request.sampling);
  if (kind === "gemini" && request.reasoning === "none") {
    throw LlmClientError.configuration(
      "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off",
    );
  }
  checkReasoningBlocks(request);
  if (request.messages.length === 0) {
    throw LlmClientError.configuration("request.messages must not be empty");
  }
  for (const message of request.messages) {
    for (const block of message.content) {
      checkRole(message.role, block);
      checkMedia(kind, authMode, message.role, block);
    }
  }
  const providerTools = request.provider_tools ?? [];
  for (const tool of providerTools) {
    checkProviderTool(kind, authMode, request, tool);
  }
  checkDeferred(request, providerTools);
  if (kind === "gemini" && request.tools.some((tool) => tool.strict === true)) {
    throw LlmClientError.configuration(
      "gemini has no strict tools: leave ToolDefinition.strict unset",
    );
  }
  checkComputerUse(kind, request);
  checkResultData(kind, request);
}

/** Refuses a signed or encrypted `thinking` block that does not say who can read it (§2.5, step 7). */
function checkReasoningBlocks(request: LlmRequest): void {
  for (const block of request.messages.flatMap((message) => message.content)) {
    if (
      block.kind === "thinking" &&
      block.provider === undefined &&
      ((block.signature ?? "") !== "" || (block.encrypted ?? "") !== "")
    ) {
      throw LlmClientError.configuration(
        "a thinking block with a signature or encrypted value needs its provider",
      );
    }
  }
}

/** Refuses an integer that is negative, none at all, or above the largest every language can hold (§2.5, step 3). */
function checkCounts(request: LlmRequest): void {
  const counts: Array<readonly [string, number | undefined]> = [
    ["max_tokens", request.max_tokens],
    ["sampling.top_k", request.sampling.top_k],
  ];
  for (const tool of request.provider_tools ?? []) {
    switch (tool.kind) {
      case "web_search":
        counts.push(["max_uses", tool.max_uses]);
        break;
      case "web_fetch":
        counts.push(["max_uses", tool.max_uses], ["max_content_tokens", tool.max_content_tokens]);
        break;
      case "file_search":
        counts.push(["max_results", tool.max_results]);
        break;
      case "code_execution":
      case "mcp":
      case "tool_search":
        break;
      default:
        assertNever(tool, "unhandled ProviderTool");
    }
  }
  for (const [field, value] of counts) {
    if (value !== undefined && !(Number.isInteger(value) && value >= 0 && value <= MAX_COUNT)) {
      throw LlmClientError.configuration(`request ${field} must be an integer from 0 to ${MAX_COUNT}`);
    }
  }
  checkCitations(request.messages);
}

/** Refuses a citation with a number that is negative, no integer, or above the largest every language can hold. */
function checkCitations(messages: readonly Message[]): void {
  const citations = messages
    .flatMap((message) => message.content)
    .flatMap((block) => (block.kind === "text" ? (block.citations ?? []) : []));
  for (const value of citations.flatMap(({ page, start, end }) => [page, start, end])) {
    if (value !== undefined && !(Number.isSafeInteger(value) && value >= 0)) {
      throw LlmClientError.configuration(
        `the page, start and end of a citation must be integers from 0 to ${Number.MAX_SAFE_INTEGER}`,
      );
    }
  }
}

/** Refuses a blank or repeated tool name, and a kind of provider tool given twice (§2.5, step 4). */
function checkToolDefinitions(request: LlmRequest): void {
  const seenTools = new Set<string>();
  for (const tool of request.tools) {
    if (isBlank(tool.name)) {
      throw LlmClientError.configuration("tool name must not be empty");
    }
    if (seenTools.has(tool.name)) {
      throw LlmClientError.configuration(`duplicate tool name '${tool.name}'`);
    }
    seenTools.add(tool.name);
  }
  const providerTools = request.provider_tools ?? [];
  if (new Set(providerTools.map((tool) => tool.kind)).size < providerTools.length) {
    throw LlmClientError.configuration("each kind of provider tool may be given once");
  }
}

/** Refuses what the chat does not advertise, or the provider's wire has no form for (§2.5, step 5). */
function checkCapabilities(
  caps: ReadonlySet<ChatCapability>,
  kind: ProviderKind,
  authMode: ProviderAuthMode,
  request: LlmRequest,
  streaming: boolean,
): void {
  const needed: ReadonlyArray<readonly [boolean, ChatCapability]> = [
    [request.tools.length > 0, "tool_use"],
    [request.response_format.kind === "json_schema", "structured_outputs"],
    [streaming, "streaming"],
    [request.prompt_caching === true, "prompt_caching"],
  ];
  for (const [asked, capability] of needed) {
    if (asked && !caps.has(capability)) {
      throw LlmClientError.capabilityUnsupported(capability);
    }
  }
  for (const tool of request.provider_tools ?? []) {
    if (!caps.has(tool.kind) || !hasWireForm(kind, authMode, tool)) {
      throw LlmClientError.capabilityUnsupported(tool.kind);
    }
  }
  if (
    request.computer_use !== undefined &&
    !(caps.has("computer_use") && hasComputerUse(kind))
  ) {
    throw LlmClientError.capabilityUnsupported("computer_use");
  }
  if (
    openingSystemMessages(request.messages) > 1 &&
    !caps.has("multiple_opening_system_messages")
  ) {
    throw LlmClientError.capabilityUnsupported("multiple_opening_system_messages");
  }
  if (
    hasLaterSystemMessage(request.messages) &&
    !(caps.has("later_system_message") && takesLaterSystemMessage(kind))
  ) {
    throw LlmClientError.capabilityUnsupported("later_system_message");
  }
}

/** Refuses a non-finite temperature or top_p, and a sampling value the wire has no field for (§2.5, step 6). */
function checkSampling(kind: ProviderKind, sampling: LlmRequest["sampling"]): void {
  for (const field of ["temperature", "top_p"] as const) {
    const value = sampling[field];
    if (value !== undefined && !Number.isFinite(value)) {
      throw LlmClientError.configuration(`sampling.${field} must be a finite number`);
    }
  }
  switch (kind) {
    case "openai":
      if (sampling.top_k !== undefined) {
        throw LlmClientError.configuration("sampling.top_k is not supported by OpenAI");
      }
      return;
    case "anthropic":
      if (Object.values(sampling).some((value) => value !== undefined)) {
        throw LlmClientError.configuration("Anthropic's API has no temperature, top_p or top_k");
      }
      return;
    case "openai_compatible":
    case "openrouter":
    case "gemini":
    case "system_one":
      return;
    default:
      assertNever(kind, "unhandled ProviderKind");
  }
}

/** How many `system` messages stand before the first `user` or `assistant` message (`spec/v0.3.md` §2.4). */
function openingSystemMessages(messages: readonly Message[]): number {
  const start = messages.findIndex((message) => message.role !== "system");
  return start === -1 ? messages.length : start;
}

/** Whether a `system` message stands after the first `user` or `assistant` message (`spec/v0.3.md` §2.4). */
function hasLaterSystemMessage(messages: readonly Message[]): boolean {
  const start = messages.findIndex((message) => message.role !== "system");
  return start !== -1 && messages.slice(start).some((message) => message.role === "system");
}

/** Whether the provider's wire has a form for a later `system` message, whatever the caller's capabilities say. */
function takesLaterSystemMessage(kind: ProviderKind): boolean {
  switch (kind) {
    case "openai":
    case "openai_compatible":
    case "openrouter":
    case "anthropic":
      return true;
    // Gemini's `contents` has only the roles `user` and `model`.
    case "gemini":
    case "system_one":
      return false;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/** Whether the provider's wire has a form for computer use, whatever the caller's capabilities say. */
function hasComputerUse(kind: ProviderKind): boolean {
  switch (kind) {
    case "openai":
    case "gemini":
    case "anthropic":
      return true;
    case "openai_compatible":
    case "openrouter":
    case "system_one":
      return false;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/** Refuses computer use this provider cannot be sent (§2.5, step 11). */
function checkComputerUse(kind: ProviderKind, request: LlmRequest): void {
  const computerUse = request.computer_use;
  if (computerUse === undefined) {
    return;
  }
  switch (kind) {
    case "anthropic":
      if (computerUse.environment === "mobile") {
        throw LlmClientError.configuration(
          "Anthropic's computer use has a desktop and a browser, no mobile",
        );
      }
      return;
    case "openai":
      if ((computerUse.excluded_actions ?? []).length > 0) {
        throw LlmClientError.configuration("OpenAI's computer use takes no excluded_actions");
      }
      return;
    case "gemini":
      if (request.tool_choice?.kind === "none") {
        throw LlmClientError.configuration(
          "Gemini uses the computer even when tool_choice is none; leave computer_use out",
        );
      }
      return;
    case "openai_compatible":
    case "openrouter":
    case "system_one":
      return;
    default:
      assertNever(kind, "unhandled ProviderKind");
  }
}

/** Refuses a tool result whose own form this provider cannot be sent (§2.5, step 11). */
function checkResultData(kind: ProviderKind, request: LlmRequest): void {
  const toolsets = toolsetsById(request.messages);
  const results = request.messages
    .flatMap((message) => message.content)
    .filter((block) => block.kind === "tool_result");
  for (const block of results) {
    switch (kind) {
      case "openai_compatible":
      case "openrouter":
        if (block.data !== undefined) {
          throw LlmClientError.configuration(
            "this provider has no place for the data of a tool result",
          );
        }
        break;
      case "anthropic":
        if (block.data !== undefined && block.is_error) {
          throw LlmClientError.configuration("Anthropic takes only text in an error result");
        }
        break;
      case "openai":
        if (toolsets.get(block.tool_use_id) === OPENAI_COMPUTER_CALL && !isScreenshotOnly(block)) {
          throw LlmClientError.configuration(
            "the result of an OpenAI computer call is one image, with no text and no error",
          );
        }
        break;
      case "gemini":
      case "system_one":
        break;
      default:
        assertNever(kind, "unhandled ProviderKind");
    }
  }
}

/** A tool result that is exactly one image, with no text and no error: what OpenAI's computer call takes. */
function isScreenshotOnly(block: Extract<ContentBlock, { kind: "tool_result" }>): boolean {
  const media = block.media ?? [];
  return media.length === 1 && media[0]?.kind === "image" && block.output === "" && !block.is_error;
}

/** The `toolset` of a `tool_use` block for a `computer_call` of OpenAI. */
export const OPENAI_COMPUTER_CALL = "computer_call";

/** The toolset of each earlier call that has one, by the call's id. */
export function toolsetsById(messages: readonly Message[]): ReadonlyMap<string, string> {
  const toolsets = new Map<string, string>();
  for (const block of messages.flatMap((message) => message.content)) {
    if (block.kind === "tool_use" && block.toolset !== undefined) {
      toolsets.set(block.id, block.toolset);
    }
  }
  return toolsets;
}

/** Whether the provider's wire has a form for the tool (§7), whatever the caller's capabilities say. */
function hasWireForm(kind: ProviderKind, authMode: ProviderAuthMode, tool: ProviderTool): boolean {
  switch (tool.kind) {
    case "web_search":
      switch (kind) {
        case "openai":
        case "gemini":
        case "anthropic":
        case "openrouter":
          return true;
        case "openai_compatible":
        case "system_one":
          return false;
        default:
          return assertNever(kind, "unhandled ProviderKind");
      }
    case "web_fetch":
      switch (kind) {
        case "gemini":
        case "anthropic":
        case "openrouter":
          return true;
        case "openai":
        case "openai_compatible":
        case "system_one":
          return false;
        default:
          return assertNever(kind, "unhandled ProviderKind");
      }
    case "file_search":
      switch (kind) {
        case "openai":
        case "gemini":
          return true;
        case "anthropic":
        case "openrouter":
        case "openai_compatible":
        case "system_one":
          return false;
        default:
          return assertNever(kind, "unhandled ProviderKind");
      }
    case "mcp":
      switch (kind) {
        case "openai":
        case "anthropic":
          return true;
        case "gemini":
          // Vertex AI has no MCP servers in `generateContent`.
          return authMode !== "gcp_adc";
        case "openrouter":
        case "openai_compatible":
        case "system_one":
          return false;
        default:
          return assertNever(kind, "unhandled ProviderKind");
      }
    case "code_execution":
      switch (kind) {
        case "openai":
        case "gemini":
        case "anthropic":
          return true;
        case "openrouter":
        case "openai_compatible":
        case "system_one":
          return false;
        default:
          return assertNever(kind, "unhandled ProviderKind");
      }
    case "tool_search":
      switch (kind) {
        case "openai":
        case "anthropic":
          return true;
        case "gemini":
        case "openrouter":
        case "openai_compatible":
        case "system_one":
          return false;
        default:
          return assertNever(kind, "unhandled ProviderKind");
      }
    default:
      return assertNever(tool, "unhandled ProviderTool");
  }
}

/** Refuses a deferred tool or MCP server without a tool search to load it (§2.5, step 9). */
function checkDeferred(request: LlmRequest, providerTools: readonly ProviderTool[]): void {
  const deferredTool = request.tools.some((tool) => tool.defer_loading === true);
  let deferredServer = false;
  let searched = false;
  for (const tool of providerTools) {
    switch (tool.kind) {
      case "mcp":
        deferredServer ||= tool.servers.some((server) => server.defer_loading === true);
        break;
      case "tool_search":
        searched = true;
        break;
      case "web_search":
      case "web_fetch":
      case "code_execution":
      case "file_search":
        break;
      default:
        assertNever(tool, "unhandled ProviderTool");
    }
  }
  if ((deferredTool || deferredServer) && !searched) {
    throw LlmClientError.configuration(
      "a tool or MCP server with defer_loading needs a tool_search provider tool to load it",
    );
  }
}

/** Refuses a provider tool whose options this provider cannot be sent (§2.5, step 9). */
function checkProviderTool(
  kind: ProviderKind,
  authMode: ProviderAuthMode,
  request: LlmRequest,
  tool: ProviderTool,
): void {
  if (kind === "gemini" && request.tool_choice?.kind === "none") {
    throw LlmClientError.configuration(
      "Gemini uses a provider tool even when tool_choice is none; leave the tool out",
    );
  }
  switch (tool.kind) {
    case "web_search":
    case "web_fetch":
      checkWebTool(kind, authMode, request, tool);
      break;
    case "code_execution":
      checkCodeExecution(kind, tool);
      break;
    case "file_search":
      checkFileSearch(kind, tool);
      break;
    case "mcp":
      checkMcp(kind, tool);
      break;
    case "tool_search":
      break;
    default:
      assertNever(tool, "unhandled ProviderTool");
  }
}

function checkCodeExecution(
  kind: ProviderKind,
  tool: Extract<ProviderTool, { kind: "code_execution" }>,
): void {
  if (tool.container === "") {
    throw LlmClientError.configuration("code_execution.container must not be empty");
  }
  if (tool.container !== undefined && kind === "gemini") {
    throw LlmClientError.configuration("Gemini's code execution takes no container");
  }
}

function checkFileSearch(
  kind: ProviderKind,
  tool: Extract<ProviderTool, { kind: "file_search" }>,
): void {
  if (tool.stores.length === 0 || tool.stores.includes("")) {
    throw LlmClientError.configuration(
      "file_search needs at least one store, and none may be empty",
    );
  }
  if (kind === "openai" && typeof tool.filter === "string") {
    throw LlmClientError.configuration("OpenAI's file_search.filter is a JSON object");
  }
  if (kind === "gemini" && typeof tool.filter === "object") {
    throw LlmClientError.configuration("Gemini's file_search.filter is a string");
  }
}

function checkMcp(kind: ProviderKind, tool: Extract<ProviderTool, { kind: "mcp" }>): void {
  if (tool.servers.length === 0) {
    throw LlmClientError.configuration("mcp needs at least one server");
  }
  const names = new Set<string>();
  for (const server of tool.servers) {
    if (isBlank(server.name)) {
      throw LlmClientError.configuration("an MCP server's name must not be empty");
    }
    if (names.has(server.name)) {
      throw LlmClientError.configuration(`two MCP servers are named '${server.name}'`);
    }
    names.add(server.name);
    if (!isHttpsUrl(server.url)) {
      throw LlmClientError.configuration(
        `MCP server '${server.name}' needs an https:// URL with a host`,
      );
    }
    checkAllowedTools(kind, server);
    checkMcpAuthorization(server);
  }
}

type McpServer = Extract<ProviderTool, { kind: "mcp" }>["servers"][number];

/** An MCP server's `allowed_tools`: each tool once, at least one, and not on Gemini (§2.5, step 9). */
function checkAllowedTools(kind: ProviderKind, server: McpServer): void {
  const allowed = server.allowed_tools;
  if (allowed === undefined) {
    return;
  }
  if (allowed.length === 0 || allowed.includes("") || new Set(allowed).size < allowed.length) {
    throw LlmClientError.configuration(
      `allowed_tools of MCP server '${server.name}' must name each tool once, and at least one`,
    );
  }
  if (kind === "gemini") {
    throw LlmClientError.configuration(
      "Gemini has no field for an MCP server's allowed tools",
    );
  }
}

/** An MCP server's `authorization`: an `oauth_bearer` credential still open (§2.5, step 9). */
function checkMcpAuthorization(server: McpServer): void {
  const credential = server.authorization;
  if (credential === undefined) {
    return;
  }
  // A JavaScript caller can put any value here; only a credential is one.
  if (!(credential instanceof ProviderCredential) || credential.authMode() !== "oauth_bearer") {
    throw LlmClientError.configuration(
      `the authorization of MCP server '${server.name}' must be an oauth_bearer credential`,
    );
  }
  if (credential.isClosed) {
    throw LlmClientError.configuration(
      `the authorization of MCP server '${server.name}' has been closed`,
    );
  }
}

/**
 * `https://` (the scheme in any case) and a non-empty authority, which ends at the first `/`, `?`
 * or `#`, with no whitespace (Unicode White_Space) or control character anywhere (§2.5, step 9).
 */
function isHttpsUrl(url: string): boolean {
  if (/[\p{White_Space}\p{Cc}]/u.test(url)) {
    return false;
  }
  const at = url.indexOf("://");
  if (at < 0) {
    return false;
  }
  const authority = url.slice(at + 3).split(/[/?#]/, 1)[0] ?? "";
  // Without the `u` flag, `i` folds no character outside ASCII onto an ASCII one.
  return /^https$/i.test(url.slice(0, at)) && authority.length > 0;
}

function checkWebTool(
  kind: ProviderKind,
  authMode: ProviderAuthMode,
  request: LlmRequest,
  tool: Extract<ProviderTool, { kind: "web_search" | "web_fetch" }>,
): void {
  if (tool.allowed_domains !== undefined && tool.blocked_domains !== undefined) {
    throw LlmClientError.configuration(
      "a provider tool takes allowed_domains or blocked_domains, not both",
    );
  }
  if (tool.allowed_domains?.length === 0 || tool.blocked_domains?.length === 0) {
    throw LlmClientError.configuration("a provider tool's domain list must not be empty");
  }
  const options = Object.entries(tool).filter(
    ([name, value]) => name !== "kind" && name !== "time_range" && value !== undefined,
  );
  if (
    tool.kind === "web_search" &&
    tool.user_location !== undefined &&
    Object.values(tool.user_location).every((value) => value === undefined)
  ) {
    throw LlmClientError.configuration("user_location needs at least one field");
  }
  if (
    tool.kind === "web_search" &&
    tool.time_range !== undefined &&
    (kind !== "gemini" || authMode === "gcp_adc")
  ) {
    throw LlmClientError.configuration("only the Gemini API's web search takes a time_range");
  }
  switch (kind) {
    case "gemini":
      if (options.length > 0) {
        throw LlmClientError.configuration(
          "Gemini's web search takes only a time_range, and its web fetch no option",
        );
      }
      break;
    case "openai":
      if (tool.max_uses !== undefined && (request.provider_tools?.length ?? 0) > 1) {
        throw LlmClientError.configuration(
          "OpenAI counts the calls of all its tools together; leave max_uses out beside another provider tool",
        );
      }
      break;
    case "openai_compatible":
    case "openrouter":
    case "anthropic":
    case "system_one":
      break;
    default:
      assertNever(kind, "unhandled ProviderKind");
  }
}

/** Refuses media that a tool result cannot carry to a provider of this kind (§2.5, step 8). */
function checkResultMedia(kind: ProviderKind, block: ContentBlock, isError: boolean): void {
  if (block.kind !== "image" && block.kind !== "document") {
    throw LlmClientError.configuration(
      "the media of a tool result holds only image and document blocks",
    );
  }
  switch (kind) {
    case "openai_compatible":
      throw LlmClientError.configuration(
        "Chat Completions takes only text in a tool result; send the file in a user message",
      );
    case "openrouter":
      if (block.kind === "document") {
        throw LlmClientError.configuration(
          "not every provider behind OpenRouter reads a document in a tool result; send it in a user message",
        );
      }
      return;
    case "anthropic":
      if (isError) {
        throw LlmClientError.configuration("Anthropic takes only text in an error result");
      }
      return;
    case "openai":
    case "gemini":
    case "system_one":
      return;
    default:
      assertNever(kind, "unhandled ProviderKind");
  }
}

/**
 * Refuses a block in a message of the wrong role (§2.5, step 8). What a `system` message holds is checked when the
 * request is built, and an image or a document by `checkMedia`.
 */
function checkRole(role: Role, block: ContentBlock): void {
  switch (block.kind) {
    case "text":
    case "image":
    case "document":
      return;
    case "tool_result":
      if (role === "assistant") {
        throw LlmClientError.configuration("a tool_result block belongs in a user message");
      }
      return;
    case "tool_use":
    case "thinking":
    case "redacted_thinking":
    case "provider_tool":
      if (role === "user") {
        throw LlmClientError.configuration(
          "tool_use, thinking, redacted_thinking and provider_tool blocks belong in assistant messages",
        );
      }
      return;
    default:
      assertNever(block, "unhandled ContentBlock");
  }
}

/** Refuses an image or a document that no provider of this kind can be sent (§2.5, step 8). */
function checkMedia(
  kind: ProviderKind,
  authMode: ProviderAuthMode,
  role: Role,
  block: ContentBlock,
): void {
  switch (block.kind) {
    case "image":
    case "document":
      break;
    case "tool_result":
      for (const item of block.media ?? []) {
        checkResultMedia(kind, item, block.is_error);
        checkMedia(kind, authMode, role, item);
      }
      return;
    case "text":
    case "tool_use":
    case "thinking":
    case "redacted_thinking":
    case "provider_tool":
      return;
    default:
      assertNever(block, "unhandled ContentBlock");
  }
  if (role !== "user") {
    throw LlmClientError.configuration("image and document blocks belong in user messages");
  }
  checkMediaSource(kind, authMode, block);
}

/**
 * Refuses an image's data whose media type is not an image type (§2.5, step 8): the rule every image a model reads
 * keeps, in a chat and in the state of a decision.
 */
export function checkImageSource(source: MediaSource): void {
  switch (source.kind) {
    case "base64":
      if (!IMAGE_TYPE.test(source.media_type)) {
        throw LlmClientError.configuration(
          "an image must have an image media type, such as image/png",
        );
      }
      return;
    case "url":
      return;
    default:
      assertNever(source, "unhandled MediaSource");
  }
}

/** An image's or document's source: its media type as data, and whether this provider takes it by URL. */
function checkMediaSource(
  kind: ProviderKind,
  authMode: ProviderAuthMode,
  block: Extract<ContentBlock, { kind: "image" | "document" }>,
): void {
  const { source } = block;
  switch (source.kind) {
    case "base64":
      if (block.kind === "document" && source.media_type !== "application/pdf") {
        throw LlmClientError.configuration("a document must have the media type application/pdf");
      }
      if (block.kind === "image") {
        checkImageSource(source);
      }
      break;
    case "url":
      if (block.kind === "document" && kind === "openai_compatible") {
        throw LlmClientError.configuration(
          "Chat Completions takes a PDF only as base64 data, not by URL",
        );
      }
      if (block.kind === "image" && authMode === "gcp_adc") {
        throw LlmClientError.configuration(
          "Agent Platform needs the media type of an image by URL; send the image as base64 data",
        );
      }
      break;
    default:
      assertNever(source, "unhandled MediaSource");
  }
}

/**
 * Drains a `ChunkStream` through the normative `StreamAggregator` and returns the final
 * `LlmResponse` (`spec/v0.3.md` §4.3).
 *
 * Calls `StreamAggregator.push(chunk)` first and invokes `onChunk` only for chunks that
 * pushed cleanly. Always closes the async iterator, also when the stream, aggregator, or
 * `onChunk` throws; a failed close is the call's error only when nothing else failed.
 */
export async function collectStream(
  stream: ChunkStream,
  onChunk?: (chunk: StreamingChunk) => void,
): Promise<LlmResponse> {
  const agg = new StreamAggregator();
  const iterator = stream[Symbol.asyncIterator]();
  let response: LlmResponse;
  try {
    let step = await iterator.next();
    while (!step.done) {
      const chunk = step.value;
      aggregatorStep(() => agg.push(chunk));
      onChunk?.(chunk);
      step = await iterator.next();
    }
    response = aggregatorStep(() => agg.finalize());
  } catch (err) {
    // The stream's own error is the one the caller gets, even when closing fails too.
    await closeIterator(iterator).catch(() => {});
    throw err;
  }
  await closeIterator(iterator);
  return response;
}

/** Runs a `StreamAggregator` step, its `AggregatorError` as the client's `parse` error (spec §4.3). */
function aggregatorStep<T>(step: () => T): T {
  try {
    return step();
  } catch (err) {
    if (err instanceof StreamAggregatorError) {
      throw err.toLlmClientError();
    }
    throw err;
  }
}

/** Closes an iterator through its `return()`, when it has one; also after a clean end. */
async function closeIterator(iterator: AsyncIterator<StreamingChunk>): Promise<void> {
  if (typeof iterator.return === "function") {
    await iterator.return();
  }
}

import { createHash } from "node:crypto";
import type { ProviderAuthMode } from "./credential.js";
import { LlmClientError, walkJson } from "./error.js";
import { requestToJson } from "./json_form.js";
import type { ProviderKind } from "./profile.js";
import { compareCodePoints, compareCodeUnits } from "./routing.js";
import {
  refuseCancelledOrClosed,
  type Chat,
  type ChunkStream,
  type Decider,
  type Embedder,
  type ImageGenerator,
  type Provider,
  type SpeechGenerator,
  type Transcriber,
} from "./provider.js";
import {
  hasLoneSurrogate,
  isPlainObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
  type ModelInfo,
  parseLlmResponse,
  parseChatCapability,
  type ChatCapability,
  rejectUnknownKeys,
} from "./types.js";

/**
 * Serializes any JSON value according to RFC 8785 (JCS): UTF-16 code-unit key order
 * and ECMAScript `Number::toString` formatting.
 */
export function jcsCanonicalize(value: JsonValue): string {
  if (value === null) {
    return "null";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw LlmClientError.internal("non-finite floating point number not allowed in JCS");
    }
    if (Object.is(value, -0) || value === 0) {
      return "0";
    }
    // ECMAScript Number::toString is normative for RFC 8785 §3.2.2.3.
    return String(value);
  }
  if (typeof value === "string") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    const parts: string[] = [];
    for (const item of value) {
      parts.push(jcsCanonicalize(item));
    }
    return `[${parts.join(",")}]`;
  }
  // Plain object: sort keys by UTF-16 code unit order (native JS `<` / `>` comparison).
  const entries = Object.entries(value).filter(([, v]) => v !== undefined);
  entries.sort(([a], [b]) => compareCodeUnits(a, b));
  const parts: string[] = [];
  for (const [k, v] of entries) {
    parts.push(`${JSON.stringify(k)}:${jcsCanonicalize(v)}`);
  }
  return `{${parts.join(",")}}`;
}

/** Computes the deterministic cross-language RFC 8785 (JCS) SHA-256 request digest. */
export function requestDigest(request: LlmRequest): string {
  const canonical = walkJson("configuration", () => jcsCanonicalize(requestToJson(request)));
  // RFC 8785 takes I-JSON, whose text is well-formed.
  if (hasLoneSurrogate(canonical)) {
    throw LlmClientError.internal("request text is not well-formed Unicode");
  }
  return createHash("sha256").update(canonical, "utf8").digest("hex");
}

export interface CassetteEntry {
  readonly request_digest: string;
  readonly response: LlmResponse;
}

export interface LlmCassette {
  readonly scenario: string;
  readonly capabilities: readonly ChatCapability[];
  readonly entries: readonly CassetteEntry[];
}

/**
 * Wraps a provider and records the successful unary `dispatch` responses of its chat as cassette entries
 * (`spec/v0.3.md` §6.4). It gives out what the inner provider gives out; only the chat's calls are recorded.
 */
export class RecordingProvider implements Provider {
  readonly #inner: Provider;
  readonly #entries: CassetteEntry[] = [];
  /** The inner provider's chat, whose unary responses are recorded. */
  readonly chat?: Chat;
  /** The inner provider's; its calls are not recorded. */
  readonly embedder?: Embedder;
  /** The inner provider's; its calls are not recorded. */
  readonly transcriber?: Transcriber;
  /** The inner provider's; its calls are not recorded. */
  readonly imageGenerator?: ImageGenerator;
  /** The inner provider's; its calls are not recorded. */
  readonly speechGenerator?: SpeechGenerator;
  /** The inner provider's; its calls are not recorded. */
  readonly decider?: Decider;

  constructor(inner: Provider) {
    this.#inner = inner;
    if (inner.chat !== undefined) {
      this.chat = new RecordingChat(inner.chat, this.#entries);
    }
    if (inner.embedder !== undefined) {
      this.embedder = inner.embedder;
    }
    if (inner.transcriber !== undefined) {
      this.transcriber = inner.transcriber;
    }
    if (inner.imageGenerator !== undefined) {
      this.imageGenerator = inner.imageGenerator;
    }
    if (inner.speechGenerator !== undefined) {
      this.speechGenerator = inner.speechGenerator;
    }
    if (inner.decider !== undefined) {
      this.decider = inner.decider;
    }
  }

  name(): string {
    return this.#inner.name();
  }

  kind(): ProviderKind {
    return this.#inner.kind();
  }

  authMode(): ProviderAuthMode {
    return this.#inner.authMode();
  }

  listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    return this.#inner.listModels(signal);
  }

  close(): void {
    this.#inner.close();
  }

  [Symbol.dispose](): void {
    this.close();
  }

  /** The entries recorded so far, with the inner chat's capabilities; none without a chat. */
  toCassette(scenario: string): LlmCassette {
    return {
      scenario,
      capabilities: [...(this.chat?.capabilities() ?? [])].sort(compareCodePoints),
      entries: this.#entries.map((e) => ({
        request_digest: e.request_digest,
        response: structuredClone(e.response),
      })),
    };
  }
}

class RecordingChat implements Chat {
  readonly #inner: Chat;
  readonly #entries: CassetteEntry[];

  constructor(inner: Chat, entries: CassetteEntry[]) {
    this.#inner = inner;
    this.#entries = entries;
  }

  capabilities(): ReadonlySet<ChatCapability> {
    return this.#inner.capabilities();
  }

  minOutputTokens(): number {
    return this.#inner.minOutputTokens();
  }

  async dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse> {
    // Of the request as it is now. Its error waits, so that a request the provider refuses fails with the provider's.
    let digest: string | undefined;
    let noDigest: unknown;
    try {
      digest = requestDigest(request);
    } catch (err) {
      noDigest = err;
    }
    const resp = await this.#inner.dispatch(request, signal);
    if (digest === undefined) {
      throw noDigest;
    }
    this.#entries.push({
      request_digest: digest,
      response: structuredClone(resp),
    });
    return resp;
  }

  dispatchStream(request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream> {
    return this.#inner.dispatchStream(request, signal);
  }
}

const CASSETTE_KEYS: ReadonlySet<string> = new Set(["scenario", "capabilities", "entries"]);
const CASSETTE_ENTRY_KEYS: ReadonlySet<string> = new Set(["request_digest", "response"]);

/**
 * Serves a cassette's entries with no network access (`spec/v0.3.md` §6.4). Its chat replays them; it gives out
 * no other call interface.
 */
export class ReplayProvider implements Provider {
  readonly #kind: ProviderKind;
  /** Replays the cassette's entries and advertises its capabilities. */
  readonly chat: Chat;
  #closed = false;

  private constructor(
    kind: ProviderKind,
    capabilities: ReadonlySet<ChatCapability>,
    queues: Map<string, LlmResponse[]>,
  ) {
    this.#kind = kind;
    this.chat = new ReplayChat(capabilities, queues, () => this.#closed);
  }

  /**
   * Loads a cassette, typically `JSON.parse`d from a file recorded in any language. Loading is strict
   * (spec §1.5, §6.4): an unknown key, a capability or response outside the vocabulary, or a missing
   * field fails closed with `configuration`.
   */
  static fromCassette(kind: ProviderKind, cassette: LlmCassette): ReplayProvider {
    const value: unknown = cassette;
    if (!isPlainObject(value)) {
      throw LlmClientError.configuration("LlmCassette must be a JSON object");
    }
    rejectUnknownKeys(value, CASSETTE_KEYS, "LlmCassette");
    if (typeof value["scenario"] !== "string") {
      throw LlmClientError.configuration("LlmCassette.scenario must be a string");
    }
    const rawCaps = value["capabilities"];
    if (!Array.isArray(rawCaps)) {
      throw LlmClientError.configuration("LlmCassette.capabilities must be an array");
    }
    const capabilities = new Set<ChatCapability>(rawCaps.map(parseChatCapability));
    const rawEntries = value["entries"];
    if (!Array.isArray(rawEntries)) {
      throw LlmClientError.configuration("LlmCassette.entries must be an array");
    }
    const queues = new Map<string, LlmResponse[]>();
    for (const entry of rawEntries as unknown[]) {
      if (!isPlainObject(entry)) {
        throw LlmClientError.configuration("CassetteEntry must be a JSON object");
      }
      rejectUnknownKeys(entry, CASSETTE_ENTRY_KEYS, "CassetteEntry");
      const digest = entry["request_digest"];
      if (typeof digest !== "string") {
        throw LlmClientError.configuration("CassetteEntry.request_digest must be a string");
      }
      let q = queues.get(digest);
      if (q === undefined) {
        q = [];
        queues.set(digest, q);
      }
      // parseLlmResponse keeps references to the caller's tool inputs: copy, so a later change to
      // the caller's cassette object never reaches the queue.
      q.push(structuredClone(parseLlmResponse(entry["response"])));
    }
    return new ReplayProvider(kind, capabilities, queues);
  }

  name(): string {
    return "cassette-replay";
  }

  kind(): ProviderKind {
    return this.#kind;
  }

  authMode(): ProviderAuthMode {
    return "unspecified";
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    refuseCancelledOrClosed(signal, this.#closed);
    throw LlmClientError.configuration("ReplayProvider does not support listModels");
  }

  close(): void {
    this.#closed = true;
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

class ReplayChat implements Chat {
  readonly #capabilities: ReadonlySet<ChatCapability>;
  readonly #queues: Map<string, LlmResponse[]>;
  readonly #isClosed: () => boolean;

  constructor(
    capabilities: ReadonlySet<ChatCapability>,
    queues: Map<string, LlmResponse[]>,
    isClosed: () => boolean,
  ) {
    this.#capabilities = capabilities;
    this.#queues = queues;
    this.#isClosed = isClosed;
  }

  capabilities(): ReadonlySet<ChatCapability> {
    return new Set(this.#capabilities);
  }

  minOutputTokens(): number {
    return 1;
  }

  async dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse> {
    refuseCancelledOrClosed(signal, this.#isClosed());
    const digest = requestDigest(request);
    const queue = this.#queues.get(digest);
    if (queue !== undefined && queue.length > 0) {
      return structuredClone(queue.shift()!);
    }
    throw LlmClientError.internal(`cassette miss for request digest ${digest}`);
  }

  async dispatchStream(_request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream> {
    refuseCancelledOrClosed(signal, this.#isClosed());
    throw LlmClientError.capabilityUnsupported("streaming");
  }
}

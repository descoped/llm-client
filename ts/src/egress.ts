import http from "node:http";
import https from "node:https";
import { performance } from "node:perf_hooks";
import { Readable } from "node:stream";
import { urlToHttpOptions } from "node:url";
import { asRecord, bodyDelayHint, parseVendorBody, rateLimitReason, readableBody } from "./adapters/shared.js";
import {
  LlmClientError,
  type LlmProviderError,
  type UpstreamTimeoutPhase,
} from "./error.js";
import type { ProviderCredential } from "./credential.js";
import { assertNever } from "./exhaustive.js";
import type { AttemptOutcome, CallInfo, Limiter, Permit } from "./limiter.js";
import {
  contain,
  currentCall,
  outsideCall,
  isThenable,
  reportAttemptEnd,
  type CallState,
  type Operation,
  type RetryWait,
} from "./observer.js";
import type { ProviderKind, ProviderProfile } from "./profile.js";
import { providerClosed, type ChunkStream, type ResolvedClientOptions } from "./provider.js";
import { Secrets } from "./redact.js";
import type { RetryContext } from "./retry.js";
import { compareCodeUnits } from "./routing.js";
import { SseParser, SseParserError, type SseEvent } from "./sse.js";
import { defaultAgent, tlsAgent } from "./tls.js";
import { traceHeaders } from "./trace_context.js";
import {
  requireSourceTextAccess,
  type LlmRequest,
  type StreamingChunk,
  type TokenUsage,
} from "./types.js";

export const MAX_ERROR_BODY_BYTES = 1_048_576;

/** Largest unary response body that is buffered (spec §6.1); a larger one fails closed as `parse`. */
export const MAX_RESPONSE_BODY_BYTES = 33_554_432;

/**
 * The limit of an `embed` answer, whose content is data: the vectors of one full OpenAI call are 118 MiB
 * as JSON numbers.
 */
export const MAX_DATA_RESPONSE_BODY_BYTES = 268_435_456;

/**
 * Node fires a `setTimeout` delay above 2^31-1 ms after 1 ms, so every timer is capped here. About 24.8 days
 * cannot be told apart from a longer limit for an HTTP call.
 */
export const MAX_TIMER_MS = 2_147_483_647;

/**
 * The agent for plain `http://` requests, which reach only loopback (spec §2.3). It has no proxy,
 * so `HTTP_PROXY` under `NODE_USE_ENV_PROXY` never routes them (spec §6.1).
 */
const DIRECT_HTTP_AGENT = new http.Agent({ keepAlive: true });

const CANCEL_SENTINEL = Symbol("cancel");
const TIMEOUT_SENTINEL = Symbol("timeout");

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// The three forms of an RFC 9110 HTTP-date (section 5.6.7): IMF-fixdate, RFC 850 and asctime. The month is matched as
// three letters and looked up in MONTHS.
const DAY_NAME = "(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)";
const LONG_DAY_NAME = "(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day";
const MONTH = "(?<month>[A-Z][a-z]{2})";
const TIME = String.raw`(?<time>\d{2}:\d{2}:\d{2})`;
const HTTP_DATE_FORMS = [
  new RegExp(String.raw`^${DAY_NAME}, (?<day>\d{2}) ${MONTH} (?<year>\d{4}) ${TIME} GMT$`),
  new RegExp(String.raw`^${LONG_DAY_NAME}, (?<day>\d{2})-${MONTH}-(?<year>\d{2}) ${TIME} GMT$`),
  new RegExp(String.raw`^${DAY_NAME} ${MONTH} (?<day>[ \d]\d) ${TIME} (?<year>\d{4})$`),
];

/** An HTTP-date in milliseconds since the epoch. The day name is not compared with the date (spec §6.2.4). */
function parseHttpDateMs(value: string, nowEpochMs: number): number | undefined {
  const date = HTTP_DATE_FORMS.map((form) => form.exec(value)?.groups).find((groups) => groups !== undefined);
  if (date === undefined) {
    return undefined;
  }
  const month = MONTHS.indexOf(date["month"]!);
  const day = Number(date["day"]);
  const [hour, minute, second] = date["time"]!.split(":").map(Number) as [number, number, number];
  let year = Number(date["year"]);
  if (date["year"]!.length === 2) {
    const latest = new Date(nowEpochMs).getUTCFullYear() + 50;
    year = latest - ((latest - year) % 100);
  }
  // Day 0 of the next month is the last day of this one.
  const monthDays = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  if (month < 0 || year < 1900 || day < 1 || day > monthDays || hour > 23 || minute > 59 || second > 60) {
    return undefined;
  }
  return Date.UTC(year, month, day, hour, minute, second);
}

/** Trims ASCII space and horizontal tab only, never Unicode whitespace (RFC 9110 OWS). */
function trimOws(value: string): string {
  let start = 0;
  let end = value.length;
  while (start < end && (value.codePointAt(start) === 0x20 || value.codePointAt(start) === 0x09)) {
    start += 1;
  }
  while (end > start && (value.codePointAt(end - 1) === 0x20 || value.codePointAt(end - 1) === 0x09)) {
    end -= 1;
  }
  return value.slice(start, end);
}

/** The largest delay hint: beyond it a value saturates, so every hint is a safe integer. */
const MAX_HINT_MS = BigInt(Number.MAX_SAFE_INTEGER);

/** An unsigned decimal integer trimmed of OWS, times `scale`, saturating at `MAX_HINT_MS`. */
export function parseUnsignedMs(value: string, scale: bigint): number | undefined {
  const trimmed = trimOws(value);
  if (!/^\d+$/.test(trimmed)) {
    return undefined;
  }
  const ms = BigInt(trimmed) * scale;
  return Number(ms < MAX_HINT_MS ? ms : MAX_HINT_MS);
}

/** The headers of a response: `Headers`, or each name with its value or, sent more than once, its values in order. */
export type ResponseHeaders = Headers | Readonly<Record<string, string | readonly string[] | undefined>>;

/** Every header line as its lowercase name and its value, in order. */
function headerLines(headers: ResponseHeaders): Array<[string, string]> {
  if (headers instanceof Headers) {
    return [...headers];
  }
  return Object.entries(headers).flatMap(([name, value = []]) =>
    (typeof value === "string" ? [value] : value).map((v): [string, string] => [name.toLowerCase(), v]),
  );
}

/** The first value of a header, by its lowercase name; `null` when there is none. */
export function firstHeader(headers: ResponseHeaders, name: string): string | null {
  return headerLines(headers).find(([n]) => n === name)?.[1] ?? null;
}

function isAscii(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    if (value.codePointAt(i)! > 0x7f) {
      return false;
    }
  }
  return true;
}

/**
 * The delay hint of a non-`2xx` response (`spec/v0.3.md` §6.2.4), uncapped, in whole milliseconds: a
 * valid `retry-after-ms` wins over `Retry-After` (delta-seconds or HTTP-date; a past date is a `0 ms`
 * hint). Of a header sent more than once, the first value counts. A value that is absent, negative, decimal,
 * non-ASCII or unparseable is no hint. Values beyond
 * `Number.MAX_SAFE_INTEGER` milliseconds saturate.
 */
export function parseDelayHint(headers: ResponseHeaders, nowEpochMs: number): number | undefined {
  const ms = firstHeader(headers, "retry-after-ms");
  if (ms !== null && isAscii(ms)) {
    const hint = parseUnsignedMs(ms, 1n);
    if (hint !== undefined) {
      return hint;
    }
  }
  const value = firstHeader(headers, "retry-after");
  if (value === null || !isAscii(value)) {
    return undefined;
  }
  const seconds = parseUnsignedMs(value, 1000n);
  if (seconds !== undefined) {
    return seconds;
  }
  const targetMs = parseHttpDateMs(trimOws(value), nowEpochMs);
  return targetMs === undefined ? undefined : Math.max(0, targetMs - nowEpochMs);
}

/** A delay hint rounded up to whole seconds, as `rate_limited.retry_after_seconds` carries it. */
function ceilSeconds(hintMs: number): number {
  return Math.ceil(hintMs / 1000);
}

function isAsciiHeaderValue(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const code = value.codePointAt(i)!;
    if ((code < 0x20 && code !== 0x09) || code > 0x7e) {
      return false;
    }
  }
  return true;
}

/**
 * Extracts only the safe diagnostic header allowlist (`spec/v0.3.md` §6.3). A header sent more than once is
 * reported once, its values joined with `", "` in the order received.
 */
export function captureSafeHeaders(headers: ResponseHeaders): Record<string, string> {
  const joined = new Map<string, string>();
  for (const [name, value] of headerLines(headers)) {
    const earlier = joined.get(name);
    joined.set(name, earlier === undefined ? value : `${earlier}, ${value}`);
  }

  const safe: Record<string, string> = {};
  const entries: Array<[string, string]> = [];
  for (const [lower, value] of joined) {
    const allowed =
      lower === "retry-after" ||
      lower === "retry-after-ms" ||
      lower === "request-id" ||
      lower === "anthropic-request-id" ||
      lower === "x-request-id" ||
      lower === "x-typesafe-request-id" ||
      lower.startsWith("x-ratelimit") ||
      lower.startsWith("anthropic-ratelimit");
    if (allowed) {
      entries.push([lower, isAsciiHeaderValue(value) ? value : "<non-ascii>"]);
    }
  }
  entries.sort(([a], [b]) => compareCodeUnits(a, b));
  for (const [k, v] of entries) {
    safe[k] = v;
  }
  return safe;
}

/** Waits `ms`; ends at once as `cancelled` when `signal` aborts and as `configuration` when `closed` does. */
function sleepCancellable(ms: number, signal: AbortSignal | undefined, closed: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const settle = (done: () => void): void => {
      clearTimeout(timer);
      unwatch();
      done();
    };
    const timer = setTimeout(() => settle(resolve), Math.min(Math.max(ms, 0), MAX_TIMER_MS));
    const unwatch = onEnded(signal, closed, (error) => settle(() => reject(error)));
  });
}

/** The error of a wait the caller or the provider has ended: a cancellation wins over the close. */
function endedError(signal: AbortSignal | undefined, closed: AbortSignal): LlmClientError | undefined {
  if (signal?.aborted === true) {
    return LlmClientError.cancelled();
  }
  return closed.aborted ? providerClosed() : undefined;
}

/** Calls `ended` when the caller cancels or the provider closes; the returned function stops watching. */
function onEnded(
  signal: AbortSignal | undefined,
  closed: AbortSignal,
  ended: (error: LlmClientError) => void,
): () => void {
  const onAbort = (): void => ended(endedError(signal, closed)!);
  signal?.addEventListener("abort", onAbort, { once: true });
  closed.addEventListener("abort", onAbort, { once: true });
  return () => {
    signal?.removeEventListener("abort", onAbort);
    closed.removeEventListener("abort", onAbort);
  };
}

function concatUint8Arrays(chunks: readonly Uint8Array[], totalLength: number): Uint8Array {
  if (chunks.length === 0) {
    return new Uint8Array(0);
  }
  if (chunks.length === 1) {
    return chunks[0]!;
  }
  const out = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

export interface OutboundRequest {
  readonly url: string;
  readonly method: string;
  readonly headers: Record<string, string>;
  readonly body?: string | Buffer;
}

export interface RawHttpResponse {
  readonly status: number;
  readonly headers: ResponseHeaders;
  readonly body: ReadableStream<Uint8Array> | null;
}

export interface StreamResponseHandle {
  readonly response: RawHttpResponse;
  readonly controller: AbortController;
}

/**
 * Whether a response names a content coding other than `identity`. The body of such a response is never read:
 * `identity` was requested, and a small compressed body can hold any amount of data (spec §6.1).
 */
function isContentEncoded(headers: ResponseHeaders): boolean {
  return headerLines(headers)
    .filter(([name]) => name === "content-encoding")
    .flatMap(([, value]) => value.split(","))
    .map((coding) => coding.trim().toLowerCase())
    .some((coding) => coding.length > 0 && coding !== "identity");
}

function extractRawRequestTarget(rawUrl: string, parsedUrl: URL): string {
  const schemeEnd = rawUrl.indexOf("://");
  if (schemeEnd === -1) {
    return `${parsedUrl.pathname}${parsedUrl.search}`;
  }
  const afterScheme = rawUrl.slice(schemeEnd + 3);
  const pathIdx = afterScheme.indexOf("/");
  if (pathIdx === -1) {
    return `${parsedUrl.pathname}${parsedUrl.search}`;
  }
  const target = afterScheme.slice(pathIdx);
  const hashIdx = target.indexOf("#");
  return hashIdx === -1 ? target : target.slice(0, hashIdx);
}

/** A transport failure as `http`, with the thrown value's message. */
function transportFailure(err: unknown): LlmClientError {
  // When every address of a host fails, Node reports them as one AggregateError without a message.
  if (err instanceof AggregateError && err.message === "") {
    return LlmClientError.http(err.errors.map(errorMessage).join("; "));
  }
  return LlmClientError.http(errorMessage(err));
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Why a transport step failed: the caller cancelled, the step's clock fired, or the transport broke. */
function transportStepFailure(
  err: unknown,
  signal: AbortSignal | undefined,
  timedOut: boolean,
  phase: UpstreamTimeoutPhase,
): LlmClientError {
  if (signal?.aborted) {
    return LlmClientError.cancelled();
  }
  if (timedOut) {
    return LlmClientError.upstreamTimeout(phase);
  }
  return transportFailure(err);
}

function sendNodeHttpRequest(
  req: OutboundRequest,
  httpsAgent: https.Agent | undefined,
  connectTimeoutMs: number,
  stepTimeoutMs: number,
  timeoutPhase: UpstreamTimeoutPhase,
  signal: AbortSignal | undefined,
): Promise<StreamResponseHandle> {
  return new Promise<StreamResponseHandle>((resolve, reject) => {
    if (signal?.aborted) {
      reject(LlmClientError.cancelled());
      return;
    }

    let parsedUrl: URL;
    try {
      parsedUrl = new URL(req.url);
    } catch (err) {
      reject(transportFailure(err));
      return;
    }

    const isHttps = parsedUrl.protocol === "https:";
    const transport = isHttps ? https : http;
    const bodyBuf = typeof req.body === "string" ? Buffer.from(req.body, "utf8") : req.body;
    // Every request asks for a body as it is (spec §6.1).
    const headers: Record<string, string> = { ...req.headers, "accept-encoding": "identity" };
    if (bodyBuf !== undefined) {
      headers["content-length"] = String(bodyBuf.byteLength);
    }

    const controller = new AbortController();
    let settled = false;
    let timedOut = false;
    let connectTimer: ReturnType<typeof setTimeout> | undefined;
    let stepTimer: ReturnType<typeof setTimeout> | undefined;
    let activeRes: http.IncomingMessage | undefined;

    const clearTimers = (): void => {
      if (connectTimer !== undefined) {
        clearTimeout(connectTimer);
        connectTimer = undefined;
      }
      if (stepTimer !== undefined) {
        clearTimeout(stepTimer);
        stepTimer = undefined;
      }
    };

    const cleanupPreResponse = (): void => {
      clearTimers();
      signal?.removeEventListener("abort", onExternalAbort);
    };

    const agent = isHttps ? (httpsAgent ?? defaultAgent()) : DIRECT_HTTP_AGENT;
    let clientReq: http.ClientRequest;
    try {
      const httpOpts = urlToHttpOptions(parsedUrl);
      clientReq = transport.request({
        ...httpOpts,
        // Said on each request, so that NODE_TLS_REJECT_UNAUTHORIZED never turns it off (spec §6.6).
        ...(isHttps ? { agent, rejectUnauthorized: true } : { agent }),
        path: extractRawRequestTarget(req.url, parsedUrl),
        method: req.method,
        headers,
      });
    } catch (err) {
      reject(transportFailure(err));
      return;
    }

    // Called wherever the request ends: one that is destroyed while its agent still opens a proxy's tunnel emits
    // neither `error` nor `close`.
    const fail = (err: unknown): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanupPreResponse();
      reject(transportStepFailure(err, signal, timedOut, timeoutPhase));
    };

    const onExternalAbort = (): void => {
      const reason = new Error("cancelled");
      controller.abort(CANCEL_SENTINEL);
      clientReq.destroy(reason);
      fail(reason);
    };
    signal?.addEventListener("abort", onExternalAbort, { once: true });

    controller.signal.addEventListener(
      "abort",
      () => {
        clientReq.destroy();
        activeRes?.destroy();
      },
      { once: true },
    );

    const triggerTimeout = (): void => {
      const reason = new Error("timeout");
      timedOut = true;
      controller.abort(TIMEOUT_SENTINEL);
      clientReq.destroy(reason);
      fail(reason);
    };

    stepTimer = setTimeout(triggerTimeout, Math.min(stepTimeoutMs, MAX_TIMER_MS));

    const startConnectTimer = (): void => {
      connectTimer ??= setTimeout(triggerTimeout, Math.min(connectTimeoutMs, MAX_TIMER_MS));
    };
    const clearConnectTimer = (): void => {
      clearTimeout(connectTimer);
      connectTimer = undefined;
    };
    // An agent opens a proxy's tunnel, TLS included, before it hands over the socket. A request that waits for one of
    // the sockets an application allows its agent (`maxSockets`) connects nothing yet.
    if (!Object.values(agent.requests).some((waiting) => waiting?.includes(clientReq))) {
      startConnectTimer();
    }

    clientReq.on("socket", (socket) => {
      if (settled) {
        return;
      }
      if (!socket.connecting) {
        clearConnectTimer();
        return;
      }
      startConnectTimer();
      socket.once(isHttps ? "secureConnect" : "connect", clearConnectTimer);
      socket.once("close", clearConnectTimer);
      socket.once("error", clearConnectTimer);
    });

    clientReq.on("error", fail);
    // After `101 Switching Protocols` Node closes the connection and emits neither `response` nor `error`.
    clientReq.on("close", () => fail(new Error("the connection closed without an answer")));

    clientReq.on("response", (res) => {
      if (settled) {
        res.on("error", () => {});
        res.destroy();
        return;
      }
      settled = true;
      activeRes = res;
      cleanupPreResponse();

      if (signal?.aborted || controller.signal.aborted) {
        res.on("error", () => {});
        res.destroy();
        reject(
          signal?.aborted
            ? LlmClientError.cancelled()
            : LlmClientError.upstreamTimeout(timeoutPhase),
        );
        return;
      }

      try {
        const status = res.statusCode;
        if (status === undefined) {
          throw new Error("the answer has no status");
        }
        let body: ReadableStream<Uint8Array> | null = null;
        if (status === 204 || status === 205 || status === 304) {
          // No body (RFC 9110).
          res.on("error", () => {});
          res.resume();
        } else {
          body = Readable.toWeb(res) as ReadableStream<Uint8Array>;
        }
        // `headers` would drop the second line of some headers, `Retry-After` among them.
        resolve({ response: { status, headers: res.headersDistinct, body }, controller });
      } catch (err) {
        res.on("error", () => {});
        res.destroy();
        reject(transportFailure(err));
      }
    });

    try {
      if (bodyBuf !== undefined) {
        clientReq.end(bodyBuf);
      } else {
        clientReq.end();
      }
    } catch (err) {
      if (!settled) {
        settled = true;
        cleanupPreResponse();
        clientReq.destroy();
        reject(transportFailure(err));
      }
    }
  });
}

/** Reads the usage in the JSON object of a `2xx` answer, as an event and a limiter get it. */
export type ReadUsage = (root: Record<string, unknown>) => TokenUsage | undefined;

/** The call an egress request belongs to: what the retry policy and the limiter are told. */
export class CallSpec {
  readonly operation: Operation;
  readonly model: string | undefined;
  /** When the call started, on `performance.now()`. */
  readonly startedMs: number;
  /** Reads the usage of a unary answer that failed (spec §6.5). */
  readonly readUsage: ReadUsage;
  /** The credentials the call sends beside the provider's own: those of the request's MCP servers. */
  readonly mcpCredentials: readonly ProviderCredential[];

  private constructor(
    operation: Operation,
    model: string | undefined,
    readUsage: ReadUsage = () => undefined,
    mcpCredentials: readonly ProviderCredential[] = [],
  ) {
    this.operation = operation;
    this.model = model;
    this.startedMs = performance.now();
    this.readUsage = readUsage;
    this.mcpCredentials = mcpCredentials;
  }

  static dispatch(request: LlmRequest, readUsage: ReadUsage): CallSpec {
    return new CallSpec("dispatch", request.model, readUsage, mcpCredentials(request));
  }

  static dispatchStream(request: LlmRequest): CallSpec {
    return new CallSpec("dispatch_stream", request.model, undefined, mcpCredentials(request));
  }

  /** One `list_models` call; every page request of it shares the call's clock. */
  static listModels(): CallSpec {
    return new CallSpec("list_models", undefined);
  }

  static embed(model: string, readUsage: ReadUsage): CallSpec {
    return new CallSpec("embed", model, readUsage);
  }

  static transcribe(model: string, readUsage: ReadUsage): CallSpec {
    return new CallSpec("transcribe", model, readUsage);
  }

  static generateImage(model: string, readUsage: ReadUsage): CallSpec {
    return new CallSpec("generate_image", model, readUsage);
  }

  static generateSpeech(model: string, readUsage: ReadUsage): CallSpec {
    return new CallSpec("generate_speech", model, readUsage);
  }

  static generateSpeechStream(model: string): CallSpec {
    return new CallSpec("generate_speech_stream", model);
  }

  static decide(model: string, readUsage: ReadUsage): CallSpec {
    return new CallSpec("decide", model, readUsage);
  }

  /** The most bytes a `2xx` body of this call may have (spec §6.1). */
  get bodyLimit(): number {
    switch (this.operation) {
      case "dispatch":
      case "dispatch_stream":
      case "list_models":
      case "transcribe":
      case "decide":
        return MAX_RESPONSE_BODY_BYTES;
      case "embed":
      case "generate_image":
      case "generate_speech":
      case "generate_speech_stream":
        return MAX_DATA_RESPONSE_BODY_BYTES;
      default:
        return assertNever(this.operation, "unhandled Operation");
    }
  }
}

/** The usage in the body of a `2xx` answer that failed; none when the body is not JSON. */
function usageIn(body: Uint8Array, readUsage: ReadUsage): TokenUsage | undefined {
  let root: Record<string, unknown> | undefined;
  try {
    root = asRecord(parseVendorBody(body, "answer"));
  } catch {
    return undefined;
  }
  return root !== undefined ? readUsage(root) : undefined;
}

/** The `authorization` of each MCP server in a request that has one. */
function mcpCredentials(request: LlmRequest): ProviderCredential[] {
  return (request.provider_tools ?? []).flatMap((tool) => {
    switch (tool.kind) {
      case "mcp":
        return tool.servers.flatMap(({ authorization }) => (authorization !== undefined ? [authorization] : []));
      case "web_search":
      case "web_fetch":
      case "code_execution":
      case "file_search":
      case "tool_search":
        return [];
      default:
        return assertNever(tool, "unhandled ProviderTool");
    }
  });
}

/**
 * A non-`2xx` response as an adapter's classifier sees it: the adapter owns the vendor's error format
 * and the `429` reason; the egress has already read the delay hint (the headers', else a `429`'s
 * body's).
 */
export interface ErrorResponse {
  readonly status: number;
  readonly body: Uint8Array;
  readonly retryAfterMs: number | undefined;
  readonly kind: ProviderKind;
  /** Whether it is an error object after a `2xx` head, read as an answer with the status it gives. */
  readonly afterHead: boolean;
}

/** Turns a non-`2xx` response into the call's error. */
export type ClassifyError = (resp: ErrorResponse) => LlmClientError;

/** The delay hint of a response in whole seconds, as a `rate_limited` error carries it. */
export function retryAfterSeconds(resp: ErrorResponse): number | undefined {
  return resp.retryAfterMs !== undefined ? ceilSeconds(resp.retryAfterMs) : undefined;
}

/** Generic non-2xx HTTP status classification after provider-specific checks. */
export function classifyGenericStatus(resp: ErrorResponse, message: string): LlmClientError {
  const status = resp.status;
  if (status === 402 || status === 429) {
    return LlmClientError.rateLimited(
      status === 402 ? "quota" : rateLimitReason(resp.kind, resp.body),
      retryAfterSeconds(resp),
      message,
    );
  }
  if (status === 408 || (status >= 500 && status <= 599)) {
    return LlmClientError.transient(status, message);
  }
  return LlmClientError.status(status, message);
}

/** An error that is not an `LlmClientError` (a bug in a caller's callback) becomes `internal`. */
function asClientError(err: unknown, what: string): LlmClientError {
  return err instanceof LlmClientError ? err : LlmClientError.internal(what);
}

/** What a call threw, cleaned of the secrets it sent when it is an `LlmClientError` (spec §2.6). */
function cleaned(secrets: Secrets, err: unknown): unknown {
  return err instanceof LlmClientError ? secrets.clean(err) : err;
}

const CANCELLED_OUTCOME: AttemptOutcome = { error: { kind: "cancelled" }, safe_headers: {} };

/**
 * An admitted attempt's permit (spec §6.2.5). It is released exactly once: with the attempt's outcome,
 * or with `cancelled` when the call gives up on it first. A throwing `release` is contained. The usage the
 * attempt's answer states goes to the permit and to the observed call alike.
 */
export class PermitGuard {
  #permit: Permit | undefined;
  readonly #call: CallState | undefined = currentCall();
  #usage: TokenUsage | undefined;
  #httpStatus: number | undefined;
  #safeHeaders: Record<string, string> = {};

  constructor(permit: Permit | undefined) {
    this.#permit = permit;
  }

  /** The attempt's response head arrived. */
  head(status: number, headers: ResponseHeaders): void {
    if (this.#permit !== undefined) {
      this.#httpStatus = status;
      this.#safeHeaders = captureSafeHeaders(headers);
    }
  }

  /** Notes the counts the answer has stated so far, without the `vendor`; `undefined` when it has stated none. */
  stated(usage: TokenUsage | undefined): void {
    if (usage === undefined) {
      return;
    }
    const { vendor: _vendor, ...counts } = usage;
    this.#usage = counts;
    if (this.#call !== undefined) {
      this.#call.usage = counts;
    }
  }

  release(error: LlmProviderError | undefined, retryAfterMs?: number): void {
    const permit = this.#permit;
    if (permit === undefined) {
      return;
    }
    this.#permit = undefined;
    const outcome: AttemptOutcome = {
      ...(this.#httpStatus !== undefined ? { http_status: this.#httpStatus } : {}),
      ...(error !== undefined ? { error } : {}),
      ...(retryAfterMs !== undefined ? { retry_after_ms: retryAfterMs } : {}),
      safe_headers: this.#safeHeaders,
      ...(this.#usage !== undefined ? { usage: this.#usage } : {}),
    };
    contain(() => permit.release(outcome));
  }
}

/** A chunk of a stream, with the usage the answer had stated by then (spec §6.5). */
export interface Stated<C> {
  readonly chunk: C;
  readonly usage: TokenUsage | undefined;
}

/**
 * Turns the bytes of a response body into chunks. Each method adds the chunks it reads to `out` as it reads
 * them, so that the chunks before an error reach the caller before the error.
 */
export interface StreamDecoder<C> {
  /** The chunks the next bytes of the body complete. */
  push(bytes: Uint8Array, out: Stated<C>[]): void;
  /** The last chunks, once the body ended. */
  finish(out: Stated<C>[]): void;
  /** The usage the body has stated so far, also in a piece that failed. */
  usage(): TokenUsage | undefined;
}

/** Turns the events of one stream into chunks. */
export interface Translator<C> {
  translate(event: SseEvent): readonly C[];
  /** The usage the events have stated so far, the one that failed included. */
  usage(): TokenUsage | undefined;
}

/** Reads `text/event-stream`, each event through its translator. */
export class SseDecoder<C> implements StreamDecoder<C> {
  readonly #parser = new SseParser();
  readonly #translator: Translator<C>;

  constructor(translator: Translator<C>) {
    this.#translator = translator;
  }

  push(bytes: Uint8Array, out: Stated<C>[]): void {
    this.#translateAll(this.#parser.pushBytes(bytes), out);
  }

  finish(out: Stated<C>[]): void {
    this.#translateAll(this.#parser.finish(), out);
  }

  usage(): TokenUsage | undefined {
    return this.#translator.usage();
  }

  #translateAll(events: readonly SseEvent[], out: Stated<C>[]): void {
    for (const event of events) {
      const chunks = this.#translator.translate(event);
      const usage = this.#translator.usage();
      out.push(...chunks.map((chunk) => ({ chunk, usage })));
    }
  }
}

/** A response whose `2xx` head arrived, with its still-held permit. */
interface AcceptedHead extends StreamResponseHandle {
  readonly permit: PermitGuard;
}

/** A streaming response whose `2xx` head arrived, with the permit its stream releases and the secrets it wipes. */
export interface StreamHead extends AcceptedHead {
  readonly secrets: Secrets;
}

/**
 * How one kind of request bounds its attempts: unary calls by one deadline over the whole call, waits
 * and admissions included; streams by `awaitingResponseMs` per attempt.
 */
interface Bounds {
  /** On `performance.now()`; absent for streams. */
  readonly deadlineMs: number | undefined;
  readonly phase: UpstreamTimeoutPhase;
}

/** An attempt that failed before any `2xx` response head arrived. */
interface Failure {
  readonly error: LlmClientError;
  readonly status: number | undefined;
  readonly headers: ResponseHeaders | undefined;
  readonly retryAfterMs: number | undefined;
  readonly durationMs: number;
}

/** What the egress does with a policy's answer, after checking it. */
type Decided =
  | { readonly kind: "stop" }
  | { readonly kind: "retry"; readonly wait: RetryWait }
  | { readonly kind: "invalid" };

const STOP: Decided = { kind: "stop" };

/** A policy's answer, checked: a `retry` with a delay that is not a whole number of ms is `invalid`. */
function checkDecision(decision: unknown): Decided {
  if (typeof decision !== "object" || decision === null) {
    return { kind: "invalid" };
  }
  const d = decision as Record<string, unknown>;
  if (d["kind"] === "stop") {
    return STOP;
  }
  const delayMs = d["delay_ms"];
  const source = d["source"];
  if (
    d["kind"] === "retry" &&
    typeof delayMs === "number" &&
    Number.isSafeInteger(delayMs) &&
    delayMs >= 0 &&
    (source === "retry_after" || source === "backoff")
  ) {
    return { kind: "retry", wait: { delay_ms: delayMs, source } };
  }
  return { kind: "invalid" };
}

function isPermit(value: unknown): value is Permit {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { release?: unknown }).release === "function"
  );
}

/**
 * Asks `limiter` to admit an attempt. The limiter's signal aborts when the call is cancelled, the provider
 * is `closed` or a unary call's deadline passes; the wait ends at once even if the limiter ignores it, and a
 * place granted after the call gave up is released as cancelled.
 */
function acquirePermit(
  limiter: Limiter,
  info: CallInfo,
  signal: AbortSignal | undefined,
  closed: AbortSignal,
  bounds: Bounds,
): Promise<Permit> {
  const controller = new AbortController();
  return new Promise<Permit>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const finish = (): boolean => {
      if (settled) {
        return false;
      }
      settled = true;
      if (timer !== undefined) {
        clearTimeout(timer);
      }
      unwatch();
      return true;
    };
    const giveUp = (error: LlmClientError): void => {
      if (finish()) {
        controller.abort(CANCEL_SENTINEL);
        reject(error);
      }
    };
    const unwatch = onEnded(signal, closed, giveUp);
    if (bounds.deadlineMs !== undefined) {
      const remaining = Math.max(0, bounds.deadlineMs - performance.now());
      timer = setTimeout(
        () => giveUp(LlmClientError.upstreamTimeout(bounds.phase)),
        Math.min(remaining, MAX_TIMER_MS),
      );
    }
    // A synchronous throw is a rejection too, so both reach the caller alike (spec §6.2.5).
    Promise.try(() => outsideCall(() => limiter.acquire(info, controller.signal))).then(
      (permit: unknown) => {
        if (!isPermit(permit)) {
          if (finish()) {
            reject(LlmClientError.internal("limiter acquire returned no permit"));
          }
        } else if (finish()) {
          resolve(permit);
        } else {
          contain(() => permit.release(CANCELLED_OUTCOME));
        }
      },
      (err: unknown) => {
        if (finish()) {
          reject(asClientError(err, "limiter acquire failed"));
        }
      },
    );
  });
}

/** Tears down a stream that is garbage-collected before it ended. Nothing the teardown holds may hold the stream. */
const ABANDONED_STREAMS = new FinalizationRegistry<() => Promise<void>>((teardown) => void teardown());

/** Does nothing: a closure that calls it holds `_object` until it has run. */
function keepReachable(_object: object): void {
  // The reference in the call is all that is needed.
}

/**
 * The stream over `generate`, torn down when it is collected. A pending read keeps the stream reachable: `next` holds
 * it until the read ends. In a scope of its own, because closures of one scope share what they capture: `teardown`,
 * which the registry holds, must not reach the stream.
 */
function abandonable<C>(
  generate: () => AsyncGenerator<C, void, void>,
  teardown: () => Promise<void>,
): AsyncIterable<C> {
  const stream: AsyncIterable<C> = {
    [Symbol.asyncIterator](): AsyncIterator<C> {
      const inner = generate();
      return {
        next: () => inner.next().finally(() => keepReachable(stream)),
        // The generator takes a close only after the read it waits in: the teardown ends that read.
        async return(value?: unknown): Promise<IteratorResult<C>> {
          await teardown();
          return inner.return(value as undefined);
        },
        async throw(err?: unknown): Promise<IteratorResult<C>> {
          await teardown();
          return inner.throw(err);
        },
      };
    },
  };
  ABANDONED_STREAMS.register(stream, teardown);
  return stream;
}

/** The options a provider keeps: the TLS options are read once, when it is built (spec §6.6). */
export type EgressOptions = Omit<ResolvedClientOptions, "trustAnchorsPem" | "clientIdentity">;

export class HttpEgress {
  readonly #options: EgressOptions;
  /** The provider's own agent, when it has a TLS option; else its `https://` requests use the default one. */
  readonly #httpsAgent: https.Agent | undefined;
  readonly #provider: string;
  readonly #kind: ProviderKind;
  readonly #credential: () => ProviderCredential | undefined;
  readonly #closing = new AbortController();

  /**
   * An egress for a provider's profile: the retry policy and the limiter are told its id and kind. `credential`
   * gives the provider's own credential, of which each call keeps a copy to clean its errors with (spec §2.6).
   */
  constructor(
    options: ResolvedClientOptions,
    profile: ProviderProfile,
    credential: () => ProviderCredential | undefined,
  ) {
    requireSourceTextAccess();
    if (options.observer !== undefined) {
      throw LlmClientError.configuration(
        "ClientOptions.observer is honoured by createProvider and the direct factories only",
      );
    }
    const { trustAnchorsPem, clientIdentity, ...kept } = options;
    this.#httpsAgent = tlsAgent(profile, trustAnchorsPem, clientIdentity);
    this.#options = kept;
    this.#provider = profile.id;
    this.#kind = profile.kind;
    this.#credential = credential;
  }

  /** Sends nothing from now on: a call that waits to send ends as `configuration`, one already sent runs on (spec §1.7). */
  close(): void {
    this.#closing.abort();
  }

  /** The call's own copies of every secret it sends. */
  #secrets(call: CallSpec): Secrets {
    const own = this.#credential();
    return new Secrets(own !== undefined ? [own, ...call.mcpCredentials] : call.mcpCredentials);
  }

  get options(): EgressOptions {
    return this.#options;
  }

  /**
   * Runs a unary request through the attempt loop (spec §6.2.1) within one `unaryDeadlineMs`, then
   * reads and parses the `2xx` body. `classify` turns a non-`2xx` response into the call's error;
   * `parse` turns the `2xx` body into the result, whose `usage` is reported to the limiter and the observer.
   * When it fails, `call` reads the usage that is in the body.
   */
  async unary<T>(
    signal: AbortSignal | undefined,
    call: CallSpec,
    buildRequest: () => OutboundRequest,
    classify: ClassifyError,
    parse: (body: Uint8Array, contentType: string | null) => T,
    usage: (value: T) => TokenUsage | undefined,
  ): Promise<T> {
    const secrets = this.#secrets(call);
    try {
      return await this.#unary(signal, call, secrets, buildRequest, classify, parse, usage);
    } finally {
      secrets.wipe();
    }
  }

  async #unary<T>(
    signal: AbortSignal | undefined,
    call: CallSpec,
    secrets: Secrets,
    buildRequest: () => OutboundRequest,
    classify: ClassifyError,
    parse: (body: Uint8Array, contentType: string | null) => T,
    usage: (value: T) => TokenUsage | undefined,
  ): Promise<T> {
    const bounds: Bounds = {
      deadlineMs: performance.now() + this.#options.unaryDeadlineMs,
      phase: "request_deadline",
    };
    const { response, controller, permit } = await this.#attempts(
      signal,
      call,
      secrets,
      bounds,
      buildRequest,
      classify,
    );
    let answer: Uint8Array | undefined;
    try {
      if (signal?.aborted) {
        controller.abort(CANCEL_SENTINEL);
        await response.body?.cancel().catch(() => {});
        throw LlmClientError.cancelled();
      }
      const remaining = bounds.deadlineMs! - performance.now();
      if (remaining <= 0) {
        controller.abort(TIMEOUT_SENTINEL);
        await response.body?.cancel().catch(() => {});
        throw LlmClientError.upstreamTimeout(bounds.phase);
      }
      const body = await readBodyBounded(
        response,
        controller,
        signal,
        remaining,
        bounds.phase,
        call.bodyLimit + 1,
      );
      if (body.length > call.bodyLimit) {
        throw LlmClientError.parse(`response body exceeds ${call.bodyLimit} bytes`);
      }
      answer = body;
      const value = parse(body, firstHeader(response.headers, "content-type"));
      permit.stated(usage(value));
      permit.release(undefined);
      return value;
    } catch (err) {
      const error = cleaned(secrets, err);
      permit.stated(answer !== undefined ? usageIn(answer, call.readUsage) : undefined);
      permit.release(asClientError(error, "response handling failed").error);
      throw error;
    }
  }

  /**
   * Runs a streaming request through the attempt loop (spec §6.2.1), each attempt bounded by
   * `awaitingResponseMs`, until a `2xx` head arrives.
   */
  async stream(
    signal: AbortSignal | undefined,
    call: CallSpec,
    buildRequest: () => OutboundRequest,
    classify: ClassifyError,
  ): Promise<StreamHead> {
    const bounds: Bounds = { deadlineMs: undefined, phase: "awaiting_response" };
    const secrets = this.#secrets(call);
    try {
      return { ...(await this.#attempts(signal, call, secrets, bounds, buildRequest, classify)), secrets };
    } catch (err) {
      secrets.wipe();
      throw err;
    }
  }

  /** The time left before a unary call's deadline, or the per-attempt `awaitingResponseMs`. */
  #remaining(bounds: Bounds): number {
    if (bounds.deadlineMs === undefined) {
      return this.#options.awaitingResponseMs;
    }
    const remaining = bounds.deadlineMs - performance.now();
    if (remaining <= 0) {
      throw LlmClientError.upstreamTimeout(bounds.phase);
    }
    return remaining;
  }

  /** Runs the attempt loop until a `2xx` head arrives. One with a content coding ends the call as `parse`. */
  async #attempts(
    signal: AbortSignal | undefined,
    call: CallSpec,
    secrets: Secrets,
    bounds: Bounds,
    buildRequest: () => OutboundRequest,
    classify: ClassifyError,
  ): Promise<AcceptedHead> {
    const head = await this.#attemptLoop(signal, call, secrets, bounds, buildRequest, classify);
    if (isContentEncoded(head.response.headers)) {
      const error = LlmClientError.parse("response is content-encoded although identity was requested");
      head.permit.release(error.error);
      head.controller.abort(CANCEL_SENTINEL);
      await head.response.body?.cancel().catch(() => {});
      throw error;
    }
    return head;
  }

  /**
   * The attempt loop (spec §6.2.1): admit, send, classify, release, decide. Returns the first response
   * with a `2xx` head and its still-held permit, or throws the call's error. A failed attempt's error is cleaned
   * of `secrets` before anything else sees it (spec §2.6).
   */
  async #attemptLoop(
    signal: AbortSignal | undefined,
    call: CallSpec,
    secrets: Secrets,
    bounds: Bounds,
    buildRequest: () => OutboundRequest,
    classify: ClassifyError,
  ): Promise<AcceptedHead> {
    for (let attempt = 1; ; attempt++) {
      const ended = endedError(signal, this.#closing.signal);
      if (ended !== undefined) {
        throw ended;
      }
      const { permit, queuedMs } = await this.#admit(signal, call, bounds);
      let stepTimeoutMs: number;
      let req: OutboundRequest;
      try {
        stepTimeoutMs = this.#remaining(bounds);
        // Built only once admitted: a provider closed while the call waited fails here and sends nothing.
        req = this.#traced(buildRequest(), signal);
      } catch (err) {
        permit.release(asClientError(err, "building the request failed").error);
        throw err;
      }

      const sentAtMs = performance.now();
      let failure: Failure;
      try {
        const { response, controller } = await sendNodeHttpRequest(
          req,
          this.#httpsAgent,
          this.#options.connectTimeoutMs,
          stepTimeoutMs,
          bounds.phase,
          signal,
        );
        const status = response.status;
        const durationMs = performance.now() - sentAtMs;
        permit.head(status, response.headers);
        if (status >= 200 && status < 300) {
          reportAttemptEnd(
            status,
            () => captureSafeHeaders(response.headers),
            durationMs,
            undefined,
            queuedMs,
          );
          this.#onSuccess(call);
          return { response, controller, permit };
        }
        failure = await this.#errorResponseFailure(
          { response, controller },
          signal,
          bounds,
          classify,
          durationMs,
        );
      } catch (err) {
        failure = {
          error: asClientError(err, "request failed"),
          status: undefined,
          headers: undefined,
          retryAfterMs: undefined,
          durationMs: performance.now() - sentAtMs,
        };
      }
      failure = { ...failure, error: secrets.clean(failure.error) };
      permit.release(failure.error.error, failure.retryAfterMs);

      // Retryable in kind: a non-2xx, non-3xx status, a transport error or a timeout, all before any
      // 2xx head. Never a cancellation, a refused redirect, or an answer whose vendor says not to retry.
      const redirect = failure.status !== undefined && failure.status >= 300 && failure.status < 400;
      const cancelled = failure.error.kind === "cancelled";
      const refused = failure.headers !== undefined && firstHeader(failure.headers, "x-should-retry") === "false";
      const decided = redirect || cancelled || refused ? STOP : this.#decide(call, attempt, failure);
      const report = (retry: RetryWait | undefined): void => {
        const headers = failure.headers;
        reportAttemptEnd(
          failure.status,
          () => (headers !== undefined ? captureSafeHeaders(headers) : {}),
          failure.durationMs,
          retry,
          queuedMs,
        );
      };
      switch (decided.kind) {
        case "stop":
          report(undefined);
          throw failure.error;
        case "invalid":
          report(undefined);
          throw LlmClientError.internal(
            "retry policy returned a decision that is not stop or a retry with a whole, non-negative number of milliseconds",
          );
        case "retry":
          report(decided.wait);
          await this.#wait(signal, bounds, decided.wait.delay_ms);
          break;
        default:
          assertNever(decided, "unhandled retry decision");
      }
    }
  }

  /** The attempt's request with its trace context, which the caller's callback gives (spec §6.7). */
  #traced(req: OutboundRequest, signal: AbortSignal | undefined): OutboundRequest {
    const source = this.#options.traceContext;
    if (source === undefined) {
      return req;
    }
    const headers = { ...req.headers, ...traceHeaders(source) };
    // The callback may have cancelled the call or closed the provider: nothing is sent then.
    const ended = endedError(signal, this.#closing.signal);
    if (ended !== undefined) {
      throw ended;
    }
    return { ...req, headers };
  }

  /**
   * A non-`2xx` response as the attempt's failure: its bounded body read, its delay hint (the
   * headers', else a `429`'s body's, spec §6.2.4) and the adapter's classification of both. A body with a
   * content coding is not read, as if there were none.
   */
  async #errorResponseFailure(
    { response, controller }: StreamResponseHandle,
    signal: AbortSignal | undefined,
    bounds: Bounds,
    classify: ClassifyError,
    durationMs: number,
  ): Promise<Failure> {
    const status = response.status;
    let retryAfterMs = parseDelayHint(response.headers, Date.now());
    const bodyTimeoutMs =
      bounds.deadlineMs !== undefined
        ? Math.max(0, bounds.deadlineMs - performance.now())
        : // What the wait for the head left of the attempt's bound.
          Math.max(0, this.#options.awaitingResponseMs - durationMs);
    let error: LlmClientError;
    try {
      const received = await readBodyBounded(
        response,
        controller,
        signal,
        bodyTimeoutMs,
        bounds.phase,
        isContentEncoded(response.headers) ? 0 : MAX_ERROR_BODY_BYTES,
        { keepPartial: true },
      );
      const body = readableBody(received);
      // A header hint wins; a 429's body may give one (spec §6.2.4).
      if (status === 429) {
        retryAfterMs ??= bodyDelayHint(this.#kind, body, Date.now());
      }
      error = classify({ status, body, retryAfterMs, kind: this.#kind, afterHead: false });
    } catch (err) {
      error = asClientError(err, "error response handling failed");
    }
    return { error, status, headers: response.headers, retryAfterMs, durationMs };
  }

  /**
   * Asks the limiter, when one is set, to admit the attempt; returns its permit and the milliseconds
   * spent waiting. A unary call's deadline bounds the wait.
   */
  async #admit(
    signal: AbortSignal | undefined,
    call: CallSpec,
    bounds: Bounds,
  ): Promise<{ permit: PermitGuard; queuedMs: number | undefined }> {
    const limiter = this.#options.limiter;
    if (limiter === undefined) {
      return { permit: new PermitGuard(undefined), queuedMs: undefined };
    }
    const info = this.#callInfo(call);
    const startedMs = performance.now();
    const permit = await acquirePermit(limiter, info, signal, this.#closing.signal, bounds);
    return { permit: new PermitGuard(permit), queuedMs: performance.now() - startedMs };
  }

  #callInfo(call: CallSpec): CallInfo {
    return {
      operation: call.operation,
      provider: this.#provider,
      provider_kind: this.#kind,
      ...(call.model !== undefined ? { model: call.model } : {}),
    };
  }

  /**
   * Tells the retry policy an attempt got a `2xx` head; a throw or a rejected promise inside it is
   * contained and ignored (spec §6.2.2).
   */
  #onSuccess(call: CallSpec): void {
    const policy = this.#options.retryPolicy;
    const info = this.#callInfo(call);
    contain(() => policy.onSuccess?.(info));
  }

  /** Calls the retry policy; a throw counts as `stop`, and a promise is no decision (spec §6.2.2). */
  #decide(call: CallSpec, attempt: number, failure: Failure): Decided {
    const context: RetryContext = {
      ...this.#callInfo(call),
      attempt,
      elapsed_ms: Math.floor(performance.now() - call.startedMs),
      error: failure.error.error,
      ...(failure.retryAfterMs !== undefined ? { retry_after_ms: failure.retryAfterMs } : {}),
    };
    let decision: unknown;
    try {
      decision = this.#options.retryPolicy.decide(context);
    } catch {
      return STOP;
    }
    if (isThenable(decision)) {
      // Not a decision: the policy is synchronous. Its rejection must not go unhandled.
      Promise.resolve(decision).catch(() => {});
    }
    return checkDecision(decision);
  }

  /**
   * Sleeps a retry's delay; a cancellation or the provider's close ends it at once. A wait that would outlast
   * a unary call's deadline ends at the deadline as `upstream_timeout`.
   */
  async #wait(signal: AbortSignal | undefined, bounds: Bounds, delayMs: number): Promise<void> {
    const closed = this.#closing.signal;
    const ended = endedError(signal, closed);
    if (ended !== undefined) {
      throw ended;
    }
    if (delayMs === 0) {
      return;
    }
    if (bounds.deadlineMs !== undefined) {
      const remaining = this.#remaining(bounds);
      if (delayMs >= remaining) {
        await sleepCancellable(remaining, signal, closed);
        throw LlmClientError.upstreamTimeout(bounds.phase);
      }
    }
    await sleepCancellable(delayMs, signal, closed);
  }

  /**
   * Reads the whole body of a stream's `2xx` head that the call refuses, within the call's body limit and
   * `streamIdleMs`, and returns the error `refuse` makes of it. The permit is released with that error.
   */
  async refuseStream(
    signal: AbortSignal | undefined,
    call: CallSpec,
    head: StreamHead,
    refuse: (body: Uint8Array) => LlmClientError,
  ): Promise<LlmClientError> {
    const { response, controller, permit, secrets } = head;
    let error: LlmClientError;
    try {
      const body = await readBodyBounded(
        response,
        controller,
        signal,
        this.#options.streamIdleMs,
        "stream_idle",
        call.bodyLimit + 1,
        { betweenBytes: true },
      );
      error =
        body.length > call.bodyLimit
          ? LlmClientError.parse(`response body exceeds ${call.bodyLimit} bytes`)
          : refuse(body);
    } catch (err) {
      error = asClientError(err, "response handling failed");
    }
    error = secrets.clean(error);
    secrets.wipe();
    permit.release(error.error);
    return error;
  }

  /**
   * Drives an HTTP SSE response stream of `dispatch_stream`, as `createStream` drives any stream.
   */
  createSseStream(
    head: StreamHead,
    initialChunks: readonly StreamingChunk[],
    signal: AbortSignal | undefined,
    translator: Translator<StreamingChunk>,
  ): ChunkStream {
    return this.createStream(head, initialChunks, signal, new SseDecoder(translator));
  }

  /**
   * Drives an HTTP response stream whose body `decoder` reads, with raw-byte `streamIdleMs` liveness, biased
   * cancel, and prompt teardown when the consumer stops iterating. The permit is released when the stream
   * ends, fails (before the error reaches the consumer), or is closed, cancelled or garbage-collected first (as
   * `cancelled`), each with the usage stated in what the consumer took, and the call's secrets are wiped with it.
   */
  createStream<C>(
    head: StreamHead,
    initialChunks: readonly C[],
    signal: AbortSignal | undefined,
    decoder: StreamDecoder<C>,
  ): AsyncIterable<C> {
    const idleMs = this.#options.streamIdleMs;
    const { response, controller, permit, secrets } = head;

    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    let readerDone = false;
    let teardownPromise: Promise<void> | undefined;

    const onAbort = (): void => {
      void teardown();
    };

    const teardown = (): Promise<void> => {
      if (teardownPromise !== undefined) {
        return teardownPromise;
      }
      signal?.removeEventListener("abort", onAbort);
      secrets.wipe();
      permit.release({ kind: "cancelled" });
      teardownPromise = (async () => {
        if (!readerDone) {
          controller.abort(CANCEL_SENTINEL);
          if (reader !== undefined) {
            await reader.cancel().catch(() => {});
          } else {
            await response.body?.cancel().catch(() => {});
          }
        }
        if (reader !== undefined) {
          try {
            reader.releaseLock();
          } catch {
            // Already released.
          }
          reader = undefined;
        }
      })();
      return teardownPromise;
    };

    if (signal?.aborted) {
      void teardown();
    } else {
      signal?.addEventListener("abort", onAbort, { once: true });
    }

    /**
     * Yields the chunks in order, noting the usage stated by then, then throws the failure of decoding them. A
     * caller that cancelled at the last of them gets `cancelled`, not that failure (spec §1.7).
     */
    function* deliver(
      chunks: readonly Stated<C>[],
      failure: { readonly error: unknown } | undefined,
    ): Generator<C, void, void> {
      for (const { chunk, usage } of chunks) {
        if (signal?.aborted) {
          throw LlmClientError.cancelled();
        }
        permit.stated(usage);
        yield chunk;
      }
      if (signal?.aborted) {
        throw LlmClientError.cancelled();
      }
      if (failure !== undefined) {
        throw failure.error;
      }
    }

    /** Runs one step of the decoder, keeping the chunks it read before any error, which is cleaned at once. */
    function decode(step: (out: Stated<C>[]) => void): Generator<C, void, void> {
      const out: Stated<C>[] = [];
      try {
        step(out);
      } catch (err) {
        const error = err instanceof SseParserError ? err.toLlmClientError() : err;
        return deliver(out, { error: cleaned(secrets, error) });
      }
      return deliver(out, undefined);
    }

    async function* chunks(): AsyncGenerator<C, void, void> {
      if (signal?.aborted) {
        throw LlmClientError.cancelled();
      }
      if (teardownPromise !== undefined) {
        // Read again after it ended or was closed: nothing is left.
        return;
      }
      yield* deliver(
        initialChunks.map((chunk) => ({ chunk, usage: undefined })),
        undefined,
      );

      const body = response.body;
      if (body !== null) {
        reader = body.getReader();
        while (true) {
          if (signal?.aborted) {
            throw LlmClientError.cancelled();
          }
          const readResult = await readChunkWithIdleAndCancel(reader, controller, idleMs, signal);
          if (teardownPromise !== undefined) {
            // Closed or cancelled while the read waited: the answer was cut off, which is not its end, and the
            // secrets that would clean an error in it are wiped.
            throw LlmClientError.cancelled();
          }
          if (readResult.done) {
            readerDone = true;
            break;
          }
          const bytes = readResult.value;
          yield* decode((out) => decoder.push(bytes, out));
        }
      }
      yield* decode((out) => decoder.finish(out));
    }

    async function* generate(): AsyncGenerator<C, void, void> {
      try {
        yield* chunks();
        permit.stated(decoder.usage());
        permit.release(undefined);
      } catch (err) {
        const { error } = asClientError(err, "stream failed");
        // What arrived but was not read when the call was cancelled does not count (spec §6.5).
        if (error.kind !== "cancelled") {
          permit.stated(decoder.usage());
        }
        // Released before the error reaches the consumer.
        permit.release(error);
        throw err;
      } finally {
        await teardown();
      }
    }

    return abandonable(generate, teardown);
  }
}

/**
 * Reads a response body under `signal` and `timeoutMs`, keeping at most `maxBytes`: a `2xx` body is
 * read up to one byte past its cap, so that a larger one can be refused; an error body is truncated.
 */
async function readBodyBounded(
  response: RawHttpResponse,
  controller: AbortController,
  signal: AbortSignal | undefined,
  timeoutMs: number,
  timeoutPhase: UpstreamTimeoutPhase,
  maxBytes: number,
  options: {
    // `timeoutMs` bounds each wait for the next bytes, as `stream_idle` bounds the time between bytes of a
    // stream; otherwise it bounds the whole read.
    readonly betweenBytes?: boolean;
    // A read that breaks off or times out gives what had arrived: a non-2xx status has already decided the
    // error (spec §6.1). A cancellation still throws.
    readonly keepPartial?: boolean;
  } = {},
): Promise<Uint8Array> {
  if (signal?.aborted) {
    controller.abort(CANCEL_SENTINEL);
    await response.body?.cancel().catch(() => {});
    throw LlmClientError.cancelled();
  }

  const body = response.body;
  if (body === null) {
    return new Uint8Array(0);
  }

  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  let readerDone = false;
  let timedOut = false;

  const onAbort = (): void => {
    controller.abort(CANCEL_SENTINEL);
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  let deadlineMs = performance.now() + timeoutMs;

  try {
    while (total < maxBytes) {
      if (signal?.aborted) {
        throw LlmClientError.cancelled();
      }
      const remaining = deadlineMs - performance.now();
      if (remaining <= 0) {
        timedOut = true;
        throw LlmClientError.upstreamTimeout(timeoutPhase);
      }

      const result = await readChunkWithTimeout(
        reader,
        controller,
        remaining,
        timeoutPhase,
        signal,
      );
      if (result.done) {
        readerDone = true;
        break;
      }

      const slice = result.value.subarray(0, maxBytes - total);
      chunks.push(slice);
      total += slice.length;
      if (options.betweenBytes === true) {
        deadlineMs = performance.now() + timeoutMs;
      }
    }
  } catch (err) {
    const failure =
      err instanceof LlmClientError ? err : transportStepFailure(err, signal, timedOut, timeoutPhase);
    if (options.keepPartial !== true || failure.kind === "cancelled") {
      throw failure;
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
    if (!readerDone) {
      controller.abort(CANCEL_SENTINEL);
      await reader.cancel().catch(() => {});
    }
    reader.releaseLock();
  }

  return concatUint8Arrays(chunks, total);
}

type StreamReadResult = Awaited<ReturnType<ReadableStreamDefaultReader<Uint8Array>["read"]>>;

async function readChunkWithTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  controller: AbortController,
  timeoutMs: number,
  timeoutPhase: UpstreamTimeoutPhase,
  signal: AbortSignal | undefined,
): Promise<StreamReadResult> {
  if (signal?.aborted) {
    throw LlmClientError.cancelled();
  }

  let settled = false;
  let timedOut = false;

  return new Promise<StreamReadResult>((resolve, reject) => {
    const cleanup = (): void => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    };

    const onAbort = (): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      controller.abort(CANCEL_SENTINEL);
      reject(LlmClientError.cancelled());
    };

    const timer = setTimeout(() => {
      if (settled) {
        return;
      }
      settled = true;
      timedOut = true;
      cleanup();
      controller.abort(TIMEOUT_SENTINEL);
      reject(LlmClientError.upstreamTimeout(timeoutPhase));
    }, Math.min(timeoutMs, MAX_TIMER_MS));

    signal?.addEventListener("abort", onAbort, { once: true });

    const readPromise = reader.read();
    readPromise.then(
      (res) => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        if (signal?.aborted) {
          reject(LlmClientError.cancelled());
        } else {
          resolve(res);
        }
      },
      (err: unknown) => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        reject(transportStepFailure(err, signal, timedOut, timeoutPhase));
      },
    );
  });
}

function readChunkWithIdleAndCancel(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  controller: AbortController,
  idleMs: number,
  signal: AbortSignal | undefined,
): Promise<StreamReadResult> {
  return readChunkWithTimeout(reader, controller, idleMs, "stream_idle", signal);
}

import http from "node:http";
import https from "node:https";
import { performance } from "node:perf_hooks";
import { Readable, type Transform } from "node:stream";
import { urlToHttpOptions } from "node:url";
import { createBrotliDecompress, createGunzip, createInflate } from "node:zlib";
import { LlmClientError, type UpstreamTimeoutPhase } from "./error.js";
import { reportAttemptEnd } from "./observer.js";
import type { ChunkStream, ResolvedClientOptions } from "./provider.js";
import { SseParser, SseParserError, type SseEvent } from "./sse.js";
import { requireSourceTextAccess, type StreamingChunk } from "./types.js";

export const MAX_ERROR_BODY_BYTES = 1_048_576;

/** Largest unary response body that is buffered (spec §6.1); a larger one fails closed as `parse`. */
export const MAX_RESPONSE_BODY_BYTES = 33_554_432;

/**
 * Node fires a `setTimeout` delay above 2^31-1 ms after 1 ms, so every timer is capped here. About 24.8 days
 * cannot be told apart from a longer limit for an HTTP call.
 */
const MAX_TIMER_MS = 2_147_483_647;

/**
 * The agent for plain `http://` requests, which reach only loopback (spec §2.3). It has no proxy,
 * so `HTTP_PROXY` under `NODE_USE_ENV_PROXY` never routes them (spec §6.1).
 */
const DIRECT_HTTP_AGENT = new http.Agent({ keepAlive: true });

const CANCEL_SENTINEL = Symbol("cancel");
const TIMEOUT_SENTINEL = Symbol("timeout");

/** Deterministic exponential backoff curve: `min(base * 2^attempt, ceiling)` (`spec/v0.1.md` §6.2). */
export function exponentialBackoff(attempt: number, baseMs: number, ceilingMs: number): number {
  const shift = Math.min(Math.max(0, Math.trunc(attempt)), 50);
  const factor = 1n << BigInt(shift);
  const scaled = BigInt(Math.max(0, Math.trunc(baseMs))) * factor;
  const ceil = BigInt(Math.max(0, Math.trunc(ceilingMs)));
  return Number(scaled < ceil ? scaled : ceil);
}

const MONTHS: Readonly<Record<string, number>> = {
  Jan: 0,
  Feb: 1,
  Mar: 2,
  Apr: 3,
  May: 4,
  Jun: 5,
  Jul: 6,
  Aug: 7,
  Sep: 8,
  Oct: 9,
  Nov: 10,
  Dec: 11,
};

// RFC 9110 §5.6.7 HTTP-date formats: IMF-fixdate, obsolete RFC 850, and ANSI C asctime().
const IMF_FIXDATE_RE =
  /^(Mon|Tue|Wed|Thu|Fri|Sat|Sun), (\d{2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (\d{4}) (\d{2}):(\d{2}):(\d{2}) GMT$/;
const RFC850_DATE_RE =
  /^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), (\d{2})-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(\d{2}) (\d{2}):(\d{2}):(\d{2}) GMT$/;
const ASCTIME_DATE_RE =
  /^(Mon|Tue|Wed|Thu|Fri|Sat|Sun) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) ([ \d]\d) (\d{2}):(\d{2}):(\d{2}) (\d{4})$/;

function buildValidatedUtcMs(
  year: number,
  monthIdx: number,
  day: number,
  hour: number,
  minute: number,
  second: number,
): number | null {
  if (hour > 23 || minute > 59 || second > 60 || day < 1 || day > 31) {
    return null;
  }
  const clampedSecond = second === 60 ? 59 : second;
  const ms = Date.UTC(year, monthIdx, day, hour, minute, clampedSecond);
  if (!Number.isFinite(ms)) {
    return null;
  }
  const check = new Date(ms);
  if (
    check.getUTCFullYear() !== year ||
    check.getUTCMonth() !== monthIdx ||
    check.getUTCDate() !== day
  ) {
    return null;
  }
  return ms;
}

function parseHttpDateMs(trimmed: string): number | null {
  let m = IMF_FIXDATE_RE.exec(trimmed);
  if (m !== null) {
    const day = Number(m[2]);
    const monthIdx = MONTHS[m[3]!];
    const year = Number(m[4]);
    const hour = Number(m[5]);
    const minute = Number(m[6]);
    const second = Number(m[7]);
    if (monthIdx === undefined) {
      return null;
    }
    return buildValidatedUtcMs(year, monthIdx, day, hour, minute, second);
  }

  m = RFC850_DATE_RE.exec(trimmed);
  if (m !== null) {
    const day = Number(m[2]);
    const monthIdx = MONTHS[m[3]!];
    const yy = Number(m[4]);
    const year = yy >= 70 ? 1900 + yy : 2000 + yy;
    const hour = Number(m[5]);
    const minute = Number(m[6]);
    const second = Number(m[7]);
    if (monthIdx === undefined) {
      return null;
    }
    return buildValidatedUtcMs(year, monthIdx, day, hour, minute, second);
  }

  m = ASCTIME_DATE_RE.exec(trimmed);
  if (m !== null) {
    const monthIdx = MONTHS[m[2]!];
    const day = Number(m[3]!.trim());
    const hour = Number(m[4]);
    const minute = Number(m[5]);
    const second = Number(m[6]);
    const year = Number(m[7]);
    if (monthIdx === undefined) {
      return null;
    }
    return buildValidatedUtcMs(year, monthIdx, day, hour, minute, second);
  }

  return null;
}

/**
 * Parses `Retry-After` as trimmed unsigned integer delta-seconds or RFC 9110 HTTP-date,
 * capping at `maxRetryAfterMs`. Past HTTP-dates return `0`.
 * Rejects any non-ASCII code units (> 0x7F) and trims only ASCII OWS (SP / HTAB).
 */
export function parseRetryAfter(
  headerValue: string,
  nowEpochMs: number,
  maxRetryAfterMs: number,
): number | null {
  for (let i = 0; i < headerValue.length; i++) {
    if (headerValue.charCodeAt(i) > 0x7f) {
      return null;
    }
  }
  let start = 0;
  let end = headerValue.length;
  while (start < end) {
    const c = headerValue.charCodeAt(start);
    if (c === 0x20 || c === 0x09) {
      start += 1;
    } else {
      break;
    }
  }
  while (end > start) {
    const c = headerValue.charCodeAt(end - 1);
    if (c === 0x20 || c === 0x09) {
      end -= 1;
    } else {
      break;
    }
  }
  const trimmed = headerValue.slice(start, end);
  if (trimmed.length === 0) {
    return null;
  }
  if (/^[0-9]+$/.test(trimmed)) {
    const secs = BigInt(trimmed);
    const delayMs = secs * 1000n;
    const cap = BigInt(Math.max(0, Math.trunc(maxRetryAfterMs)));
    return Number(delayMs < cap ? delayMs : cap);
  }
  const targetMs = parseHttpDateMs(trimmed);
  if (targetMs !== null) {
    const delta = Math.max(0, targetMs - nowEpochMs);
    return Math.min(delta, maxRetryAfterMs);
  }
  return null;
}

function isAsciiHeaderValue(value: string): boolean {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if ((code < 0x20 && code !== 0x09) || code > 0x7e) {
      return false;
    }
  }
  return true;
}

/** Extracts only the 6-item safe diagnostic header allowlist (`spec/v0.1.md` §6.3). */
export function captureSafeHeaders(
  headers: Headers | Readonly<Record<string, string>>,
): Record<string, string> {
  const pairs: Array<[string, string]> = [];
  if (headers instanceof Headers) {
    headers.forEach((value, name) => {
      pairs.push([name, value]);
    });
  } else {
    for (const [name, value] of Object.entries(headers)) {
      pairs.push([name, value]);
    }
  }

  const safe: Record<string, string> = {};
  const entries: Array<[string, string]> = [];
  for (const [name, value] of pairs) {
    const lower = name.toLowerCase();
    const allowed =
      lower === "retry-after" ||
      lower === "request-id" ||
      lower === "anthropic-request-id" ||
      lower === "x-request-id" ||
      lower.startsWith("x-ratelimit") ||
      lower.startsWith("anthropic-ratelimit");
    if (allowed) {
      entries.push([lower, isAsciiHeaderValue(value) ? value : "<non-ascii>"]);
    }
  }
  entries.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  for (const [k, v] of entries) {
    safe[k] = v;
  }
  return safe;
}

function sleepCancellable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(LlmClientError.cancelled());
  }
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(LlmClientError.cancelled());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, Math.min(ms, MAX_TIMER_MS));
    signal?.addEventListener("abort", onAbort, { once: true });
  });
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
  readonly body?: string;
}

export interface UnaryResponse {
  readonly status: number;
  readonly headers: Headers;
  readonly body: Uint8Array;
}

export interface RawHttpResponse {
  readonly status: number;
  readonly headers: Headers;
  readonly body: ReadableStream<Uint8Array> | null;
}

export interface StreamResponseHandle {
  readonly response: RawHttpResponse;
  readonly controller: AbortController;
}

function isContentEncoded(res: http.IncomingMessage): boolean {
  const rawEnc = res.headers["content-encoding"];
  const encStr = Array.isArray(rawEnc) ? rawEnc.join(",") : (rawEnc ?? "");
  return encStr
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .some((s) => s.length > 0 && s !== "identity");
}

function createDecompressionPipeline(res: http.IncomingMessage): {
  stream: Readable;
  decompressors: Transform[];
} {
  const rawEnc = res.headers["content-encoding"];
  const encStr = Array.isArray(rawEnc) ? rawEnc.join(",") : (rawEnc ?? "");
  const tokens = encStr
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter((s) => s.length > 0 && s !== "identity");

  if (tokens.length === 0) {
    return { stream: res, decompressors: [] };
  }

  const decompressors: Transform[] = [];
  for (let i = tokens.length - 1; i >= 0; i--) {
    const enc = tokens[i];
    if (enc === "gzip" || enc === "x-gzip") {
      decompressors.push(createGunzip());
    } else if (enc === "deflate") {
      decompressors.push(createInflate());
    } else if (enc === "br") {
      decompressors.push(createBrotliDecompress());
    } else {
      for (const d of decompressors) {
        d.destroy();
      }
      return { stream: res, decompressors: [] };
    }
  }

  let current: Readable = res;
  for (const d of decompressors) {
    const upstream = current;
    upstream.on("error", (err) => {
      if (!d.destroyed) {
        d.destroy(err);
      }
    });
    d.once("close", () => {
      if (!upstream.destroyed && !upstream.readableEnded) {
        upstream.destroy();
      }
    });
    current = upstream.pipe(d);
  }

  return { stream: current, decompressors };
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

function sendNodeHttpRequest(
  req: OutboundRequest,
  connectTimeoutMs: number,
  stepTimeoutMs: number,
  timeoutPhase: UpstreamTimeoutPhase,
  signal: AbortSignal | undefined,
  isStream: boolean,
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
      reject(LlmClientError.http(err instanceof Error ? err.message : String(err)));
      return;
    }

    const isHttps = parsedUrl.protocol === "https:";
    const transport = isHttps ? https : http;
    const bodyBuf = req.body !== undefined ? Buffer.from(req.body, "utf8") : undefined;
    const headers: Record<string, string> = {
      ...req.headers,
    };
    if (bodyBuf !== undefined) {
      headers["content-length"] = String(bodyBuf.byteLength);
    }
    if (isStream && !Object.keys(headers).some((k) => k.toLowerCase() === "accept-encoding")) {
      headers["accept-encoding"] = "identity";
    }

    const controller = new AbortController();
    let settled = false;
    let timedOut = false;
    let connectTimer: ReturnType<typeof setTimeout> | undefined;
    let stepTimer: ReturnType<typeof setTimeout> | undefined;
    let activeRes: http.IncomingMessage | undefined;
    let activeDecompressors: Transform[] = [];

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

    const destroyActiveStreams = (): void => {
      activeRes?.destroy();
      for (const d of activeDecompressors) {
        d.destroy();
      }
    };

    const cleanupPreResponse = (): void => {
      clearTimers();
      signal?.removeEventListener("abort", onExternalAbort);
    };

    let clientReq: http.ClientRequest;
    try {
      const httpOpts = urlToHttpOptions(parsedUrl);
      clientReq = transport.request({
        ...httpOpts,
        ...(isHttps ? {} : { agent: DIRECT_HTTP_AGENT }),
        path: extractRawRequestTarget(req.url, parsedUrl),
        method: req.method,
        headers,
      });
    } catch (err) {
      reject(LlmClientError.http(err instanceof Error ? err.message : String(err)));
      return;
    }

    const onExternalAbort = (): void => {
      controller.abort(CANCEL_SENTINEL);
      clientReq.destroy(new Error("cancelled"));
      destroyActiveStreams();
    };
    signal?.addEventListener("abort", onExternalAbort, { once: true });

    controller.signal.addEventListener(
      "abort",
      () => {
        clientReq.destroy();
        destroyActiveStreams();
      },
      { once: true },
    );

    const triggerTimeout = (): void => {
      timedOut = true;
      controller.abort(TIMEOUT_SENTINEL);
      clientReq.destroy(new Error("timeout"));
    };

    stepTimer = setTimeout(triggerTimeout, Math.min(stepTimeoutMs, MAX_TIMER_MS));

    clientReq.on("socket", (socket) => {
      if (settled) {
        return;
      }
      if (socket.connecting) {
        const clearConnectTimer = (): void => {
          if (connectTimer !== undefined) {
            clearTimeout(connectTimer);
            connectTimer = undefined;
          }
        };
        connectTimer = setTimeout(triggerTimeout, Math.min(connectTimeoutMs, MAX_TIMER_MS));
        if (isHttps) {
          socket.once("secureConnect", clearConnectTimer);
        } else {
          socket.once("connect", clearConnectTimer);
        }
        socket.once("close", clearConnectTimer);
        socket.once("error", clearConnectTimer);
      }
    });

    clientReq.on("error", (err) => {
      if (settled) {
        return;
      }
      settled = true;
      cleanupPreResponse();
      if (signal?.aborted) {
        reject(LlmClientError.cancelled());
        return;
      }
      if (timedOut) {
        reject(LlmClientError.upstreamTimeout(timeoutPhase));
        return;
      }
      reject(LlmClientError.http(err instanceof Error ? err.message : String(err)));
    });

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
        const webHeaders = new Headers();
        for (const [k, v] of Object.entries(res.headers)) {
          if (v === undefined) {
            continue;
          }
          if (Array.isArray(v)) {
            for (const item of v) {
              webHeaders.append(k, item);
            }
          } else {
            webHeaders.set(k, v);
          }
        }

        const status = res.statusCode ?? 500;
        let webBody: ReadableStream<Uint8Array> | null;
        if (status === 204 || status === 205 || status === 304) {
          res.on("error", () => {});
          res.resume();
          webBody = null;
        } else {
          // A server that ignores `identity` would feed compressed bytes to the SSE parser: refuse.
          if (isStream && status >= 200 && status < 300 && isContentEncoded(res)) {
            res.on("error", () => {});
            res.destroy();
            reject(
              LlmClientError.parse(
                "streaming response is content-encoded although identity was requested",
              ),
            );
            return;
          }
          const { stream, decompressors } = createDecompressionPipeline(res);
          activeDecompressors = decompressors;
          webBody = Readable.toWeb(stream) as ReadableStream<Uint8Array>;
        }
        resolve({
          response: { status, headers: webHeaders, body: webBody },
          controller,
        });
      } catch (err) {
        res.on("error", () => {});
        res.destroy();
        for (const d of activeDecompressors) {
          d.on("error", () => {});
          d.destroy();
        }
        reject(LlmClientError.http(err instanceof Error ? err.message : String(err)));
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
        reject(LlmClientError.http(err instanceof Error ? err.message : String(err)));
      }
    }
  });
}

export class HttpEgress {
  readonly #options: ResolvedClientOptions;

  constructor(options: ResolvedClientOptions) {
    requireSourceTextAccess();
    if (options.observer !== undefined) {
      throw LlmClientError.configuration(
        "ClientOptions.observer is honoured by createProvider and the direct factories only",
      );
    }
    this.#options = options;
  }

  get options(): ResolvedClientOptions {
    return this.#options;
  }

  /**
   * Executes a unary request with `429`-only `RateLimitRetry`, total `unaryDeadlineMs`,
   * and biased cancellation.
   */
  async sendUnaryWithRetry(
    signal: AbortSignal | undefined,
    buildRequest: () => OutboundRequest,
  ): Promise<UnaryResponse> {
    const deadlineMs = performance.now() + this.#options.unaryDeadlineMs;
    const { response, controller } = await this.#retry429(
      signal,
      deadlineMs,
      "request_deadline",
      buildRequest,
      false,
    );

    if (signal?.aborted) {
      controller.abort(CANCEL_SENTINEL);
      await response.body?.cancel().catch(() => {});
      throw LlmClientError.cancelled();
    }

    const remaining = deadlineMs - performance.now();
    if (remaining <= 0) {
      controller.abort(TIMEOUT_SENTINEL);
      await response.body?.cancel().catch(() => {});
      throw LlmClientError.upstreamTimeout("request_deadline");
    }

    const success = response.status >= 200 && response.status < 300;
    const body = await this.#readBodyBounded(
      response,
      controller,
      signal,
      remaining,
      "request_deadline",
      success ? MAX_RESPONSE_BODY_BYTES + 1 : MAX_ERROR_BODY_BYTES,
    );
    if (success && body.length > MAX_RESPONSE_BODY_BYTES) {
      throw LlmClientError.parse(`response body exceeds ${MAX_RESPONSE_BODY_BYTES} bytes`);
    }

    return {
      status: response.status,
      headers: response.headers,
      body,
    };
  }

  /**
   * Executes a streaming request with `429`-only `RateLimitRetry`, `awaitingResponseMs`
   * header timeout, and biased cancellation.
   */
  async sendStreamWithRetry(
    signal: AbortSignal | undefined,
    buildRequest: () => OutboundRequest,
  ): Promise<StreamResponseHandle> {
    return this.#retry429(signal, undefined, "awaiting_response", buildRequest, true);
  }

  /**
   * Reads a non-2xx streaming error body bounded by cancellation, `awaitingResponseMs`,
   * and `MAX_ERROR_BODY_BYTES`.
   */
  async readErrorBody(
    handle: StreamResponseHandle,
    signal: AbortSignal | undefined,
  ): Promise<Uint8Array> {
    return this.#readBodyBounded(
      handle.response,
      handle.controller,
      signal,
      this.#options.awaitingResponseMs,
      "awaiting_response",
      MAX_ERROR_BODY_BYTES,
    );
  }

  /**
   * Drives an HTTP SSE response stream with raw-byte `streamIdleMs` liveness, biased cancel,
   * and prompt teardown when the consumer stops iterating.
   */
  createSseStream(
    handle: StreamResponseHandle,
    initialChunks: readonly StreamingChunk[],
    signal: AbortSignal | undefined,
    translate: (event: SseEvent) => readonly StreamingChunk[],
  ): ChunkStream {
    const idleMs = this.#options.streamIdleMs;
    const { response, controller } = handle;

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

    async function* generate(): AsyncGenerator<StreamingChunk, void, void> {
      try {
        if (signal?.aborted) {
          throw LlmClientError.cancelled();
        }

        for (const chunk of initialChunks) {
          if (signal?.aborted) {
            throw LlmClientError.cancelled();
          }
          yield chunk;
        }

        const body = response.body;
        const parser = new SseParser();
        if (body === null) {
          const finalEvents = parser.finish();
          for (const ev of finalEvents) {
            for (const c of translate(ev)) {
              if (signal?.aborted) {
                throw LlmClientError.cancelled();
              }
              yield c;
            }
          }
          return;
        }

        reader = body.getReader();

        while (true) {
          if (signal?.aborted) {
            throw LlmClientError.cancelled();
          }

          const readResult = await readChunkWithIdleAndCancel(reader, controller, idleMs, signal);
          if (readResult.done) {
            readerDone = true;
            break;
          }

          let events: SseEvent[];
          try {
            events = parser.pushBytes(readResult.value);
          } catch (err) {
            if (err instanceof SseParserError) {
              throw err.toLlmClientError();
            }
            throw err;
          }

          for (const ev of events) {
            for (const c of translate(ev)) {
              if (signal?.aborted) {
                throw LlmClientError.cancelled();
              }
              yield c;
            }
          }
        }

        let finalEvents: SseEvent[];
        try {
          finalEvents = parser.finish();
        } catch (err) {
          if (err instanceof SseParserError) {
            throw err.toLlmClientError();
          }
          throw err;
        }

        for (const ev of finalEvents) {
          for (const c of translate(ev)) {
            if (signal?.aborted) {
              throw LlmClientError.cancelled();
            }
            yield c;
          }
        }
      } finally {
        await teardown();
      }
    }

    return {
      [Symbol.asyncIterator](): AsyncIterator<StreamingChunk> {
        const inner = generate();
        let started = false;
        return {
          next(): Promise<IteratorResult<StreamingChunk>> {
            started = true;
            return inner.next();
          },
          async return(value?: unknown): Promise<IteratorResult<StreamingChunk>> {
            if (!started) {
              await teardown();
              return inner.return(value as undefined);
            }
            return inner.return(value as undefined);
          },
          async throw(err?: unknown): Promise<IteratorResult<StreamingChunk>> {
            if (!started) {
              await teardown();
              return inner.throw(err);
            }
            return inner.throw(err);
          },
        };
      },
    };
  }

  async #retry429(
    signal: AbortSignal | undefined,
    overallDeadlineMs: number | undefined,
    timeoutPhase: UpstreamTimeoutPhase,
    buildRequest: () => OutboundRequest,
    isStream: boolean,
  ): Promise<StreamResponseHandle> {
    let attempt = 0;
    while (true) {
      if (signal?.aborted) {
        throw LlmClientError.cancelled();
      }

      let stepTimeoutMs: number;
      if (overallDeadlineMs !== undefined) {
        stepTimeoutMs = overallDeadlineMs - performance.now();
        if (stepTimeoutMs <= 0) {
          throw LlmClientError.upstreamTimeout(timeoutPhase);
        }
      } else {
        stepTimeoutMs = this.#options.awaitingResponseMs;
      }

      const req = buildRequest();
      const sentAtMs = performance.now();
      let sent: Awaited<ReturnType<typeof sendNodeHttpRequest>>;
      try {
        sent = await sendNodeHttpRequest(
          req,
          this.#options.connectTimeoutMs,
          stepTimeoutMs,
          timeoutPhase,
          signal,
          isStream,
        );
      } catch (err) {
        reportAttemptEnd(undefined, () => ({}), sentAtMs, undefined);
        throw err;
      }
      const { response, controller } = sent;
      const safeHeaders = (): Record<string, string> => captureSafeHeaders(response.headers);

      if (signal?.aborted) {
        reportAttemptEnd(response.status, safeHeaders, sentAtMs, undefined);
        controller.abort(CANCEL_SENTINEL);
        await response.body?.cancel().catch(() => {});
        throw LlmClientError.cancelled();
      }

      if (response.status !== 429 || attempt >= this.#options.maxRateLimitRetries) {
        reportAttemptEnd(response.status, safeHeaders, sentAtMs, undefined);
        return { response, controller };
      }

      const retryAfterHeader = response.headers.get("retry-after");
      await response.body?.cancel().catch(() => {});

      const parsedDelay =
        retryAfterHeader !== null
          ? parseRetryAfter(retryAfterHeader, Date.now(), this.#options.maxRetryAfterMs)
          : null;
      const delayMs =
        parsedDelay !== null
          ? parsedDelay
          : exponentialBackoff(
              attempt,
              this.#options.retryBackoffBaseMs,
              this.#options.retryBackoffCeilingMs,
            );
      reportAttemptEnd(response.status, safeHeaders, sentAtMs, {
        delay_ms: Math.round(delayMs),
        source: parsedDelay !== null ? "retry_after" : "backoff",
      });
      attempt += 1;

      if (delayMs > 0) {
        if (overallDeadlineMs !== undefined) {
          const remaining = overallDeadlineMs - performance.now();
          if (delayMs >= remaining) {
            await sleepCancellable(Math.max(0, remaining), signal);
            throw LlmClientError.upstreamTimeout(timeoutPhase);
          }
        }
        await sleepCancellable(delayMs, signal);
      }
    }
  }

  async #readBodyBounded(
    response: RawHttpResponse,
    controller: AbortController,
    signal: AbortSignal | undefined,
    timeoutMs: number,
    timeoutPhase: UpstreamTimeoutPhase,
    maxBytes: number,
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

    const deadlineMs = performance.now() + timeoutMs;

    try {
      while (true) {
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

        const remainingBytes = maxBytes - total;
        if (remainingBytes <= 0) {
          break;
        }
        const slice =
          result.value.length > remainingBytes
            ? result.value.subarray(0, remainingBytes)
            : result.value;
        chunks.push(slice);
        total += slice.length;
        if (total >= maxBytes) {
          break;
        }
      }
    } catch (err) {
      if (err instanceof LlmClientError) {
        throw err;
      }
      if (signal?.aborted) {
        throw LlmClientError.cancelled();
      }
      if (timedOut) {
        throw LlmClientError.upstreamTimeout(timeoutPhase);
      }
      throw LlmClientError.http(err instanceof Error ? err.message : String(err));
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
        if (signal?.aborted) {
          reject(LlmClientError.cancelled());
        } else if (timedOut) {
          reject(LlmClientError.upstreamTimeout(timeoutPhase));
        } else {
          reject(LlmClientError.http(err instanceof Error ? err.message : String(err)));
        }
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

/** Generic non-2xx HTTP status classification after provider-specific checks. */
export function classifyGenericStatus(
  status: number,
  headers: Headers,
  message: string,
  maxRetryAfterMs: number,
): LlmClientError {
  if (status === 429) {
    const retryAfterVal = headers.get("retry-after");
    const parsedMs =
      retryAfterVal !== null ? parseRetryAfter(retryAfterVal, Date.now(), maxRetryAfterMs) : null;
    const retryAfterSeconds = parsedMs !== null ? Math.floor(parsedMs / 1000) : undefined;
    return LlmClientError.rateLimited(retryAfterSeconds);
  }
  if (status >= 500 && status <= 599) {
    return LlmClientError.transient(status, `${status}: ${message}`);
  }
  return LlmClientError.status(status, message);
}

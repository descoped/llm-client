// The retry policy and limiter paths the TCK does not reach (`spec/v0.3.md` §6.2): containment of a
// throwing policy or limiter, an invalid delay, transport-error retries, the permit of a stream closed
// early, and `AimdLimiter`'s queue under Node's timers.

import { AsyncLocalStorage } from "node:async_hooks";
import { createServer, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { describe, expect, it, vi } from "vitest";
import {
  AimdCore,
  AimdLimiter,
  anthropic,
  collectStream,
  createProvider,
  createRequest,
  gemini,
  LlmClientError,
  type Provider,
  openai,
  openaiCompatible,
  parseDelayHint,
  ProviderCredential,
  ProviderProfile,
  rateLimitReason,
  RateLimitRetry,
  ResilientRetry,
  type AttemptEndEvent,
  type AttemptOutcome,
  type CallInfo,
  type ClientOptions,
  type Limiter,
  type LlmProviderError,
  type Permit,
  type RetryDecision,
  type RetryPolicy,
} from "../src/index.js";

const REQUEST = createRequest({
  model: "m",
  max_tokens: 16,
  messages: [{ role: "user", content: [{ kind: "text", text: "ping" }] }],
});

/** Dispatches to a loopback port nothing listens on, so every attempt fails as a transport error. */
async function dispatchObserved(
  options: ClientOptions,
  baseUrl = "http://127.0.0.1:1",
): Promise<{ error: LlmProviderError | undefined; attempts: AttemptEndEvent[] }> {
  const attempts: AttemptEndEvent[] = [];
  const profile = ProviderProfile.create({ id: "loopback", kind: "openai_compatible", base_url: baseUrl });
  using provider = createProvider(profile, null, {
    ...options,
    observer: { onAttemptEnd: (event) => attempts.push(event), onCallEnd: () => {} },
  });
  try {
    await provider.chat!.dispatch(REQUEST);
    return { error: undefined, attempts };
  } catch (err) {
    if (!(err instanceof LlmClientError)) {
      throw err;
    }
    return { error: err.error, attempts };
  }
}

function policy(decide: () => unknown): RetryPolicy {
  return { decide: decide as () => RetryDecision };
}

describe("retry policy containment", () => {
  it("a throwing policy stops with the attempt's error", async () => {
    const { error, attempts } = await dispatchObserved({
      retryPolicy: policy(() => {
        throw new Error("policy throws");
      }),
    });
    expect(error?.kind).toBe("http");
    expect(attempts).toHaveLength(1);
    expect(attempts[0]!.retry).toBeUndefined();
  });

  it.each([
    ["resolves", () => Promise.resolve({ kind: "retry", delay_ms: 0, source: "backoff" })],
    ["rejects", () => Promise.reject(new Error("async policy"))],
  ])("a policy that returns a promise that %s ends as internal", async (_, decide) => {
    const { error, attempts } = await dispatchObserved({ retryPolicy: policy(decide) });
    expect(error?.kind).toBe("internal");
    expect(attempts).toHaveLength(1);
  });

  it.each([1.5, -1, Number.NaN, Number.POSITIVE_INFINITY])(
    "a retry delay of %s ms ends as internal",
    async (delay) => {
      const { error, attempts } = await dispatchObserved({
        retryPolicy: policy(() => ({ kind: "retry", delay_ms: delay, source: "backoff" })),
      });
      expect(error?.kind).toBe("internal");
      expect(attempts).toHaveLength(1);
      expect(attempts[0]!.retry).toBeUndefined();
    },
  );

  it.each([
    ["a bare string", "stop"],
    ["no decision", undefined],
    ["null", null],
    ["an unknown kind", { kind: "later" }],
    ["an unknown source", { kind: "retry", delay_ms: 0, source: "jitter" }],
    ["a retry without a delay", { kind: "retry", source: "backoff" }],
  ])("a decision that is neither stop nor a valid retry (%s) ends as internal", async (_name, d) => {
    const { error, attempts } = await dispatchObserved({ retryPolicy: policy(() => d) });
    expect(error?.kind).toBe("internal");
    expect(attempts).toHaveLength(1);
  });

  it("ResilientRetry retries a transport error before any head", async () => {
    const { error, attempts } = await dispatchObserved({
      retryPolicy: new ResilientRetry({ maxRetries: 2, backoffBaseMs: 0, backoffCeilingMs: 0 }),
    });
    expect(error?.kind).toBe("http");
    expect(attempts).toHaveLength(3);
    expect(attempts.slice(0, 2).every((a) => a.retry !== undefined)).toBe(true);
    expect(attempts[2]!.retry).toBeUndefined();
  });

  it("a wait that outlasts the unary deadline ends as upstream_timeout", async () => {
    const { error, attempts } = await dispatchObserved({
      unaryDeadlineMs: 50,
      retryPolicy: policy(() => ({ kind: "retry", delay_ms: 10_000, source: "backoff" })),
    });
    expect(error).toEqual({ kind: "upstream_timeout", phase: "request_deadline" });
    expect(attempts).toHaveLength(1);
    expect(attempts[0]!.retry).toEqual({ delay_ms: 10_000, source: "backoff" });
  });
});

describe("shipped policy parameters", () => {
  it.each([
    { maxRetries: -1 },
    { maxRetries: 1.5 },
    { backoffBaseMs: 0.5 },
    { backoffBaseMs: Number.POSITIVE_INFINITY },
    { maxRetryAfterMs: -1 },
    { maxElapsedMs: Number.NaN },
    { random: 0.5 },
    { budgetCapacity: -1 },
    { budgetRetryCost: 1.5 },
    { budgetSuccessCredit: "1" },
    { maxRetries: null },
    { budgetCapacity: null },
    { random: null },
    { bogus: 1 },
  ])("ResilientRetry refuses %j", (params) => {
    expect(() => new ResilientRetry(params as never)).toThrow(LlmClientError);
  });

  it.each([7, 1, -0.5, Number.NaN, "0.5", undefined])("a random of %s counts as 0", (r) => {
    const decision = new ResilientRetry({ random: () => r as number }).decide({
      operation: "dispatch",
      provider: "p",
      provider_kind: "openai",
      model: "m",
      attempt: 1,
      elapsed_ms: 0,
      error: { kind: "transient", status: 503, detail: "" },
    });
    expect(decision).toEqual({ kind: "retry", delay_ms: 250, source: "backoff" });
  });
});

it("a call an observer makes itself is no attempt of the call it reports", async () => {
  const profile = ProviderProfile.create({ id: "p", kind: "openai_compatible", base_url: "http://127.0.0.1:1" });
  using inner = createProvider(profile, null);
  const attempts: AttemptEndEvent[] = [];
  let own: Promise<unknown> | undefined;
  const observer = {
    onAttemptEnd: (event: AttemptEndEvent) => {
      attempts.push(event);
      own ??= inner.chat!.dispatch(REQUEST).catch(() => {});
    },
    onCallEnd: () => {},
  };
  using provider = createProvider(profile, null, { observer });
  await expect(provider.chat!.dispatch(REQUEST)).rejects.toThrow(LlmClientError);
  await own;
  expect(attempts).toHaveLength(1);
});

describe("limiter containment", () => {
  it("a call the limiter makes itself is no attempt of the call it admits", async () => {
    const profile = ProviderProfile.create({
      id: "inner",
      kind: "openai_compatible",
      base_url: "http://127.0.0.1:1",
    });
    using inner = createProvider(profile, null);
    const calling: Limiter = {
      acquire: async () => {
        await expect(inner.chat!.dispatch(REQUEST)).rejects.toThrow(LlmClientError);
        return { release: () => {} };
      },
    };
    const { attempts } = await dispatchObserved({ limiter: calling });
    expect(attempts).toHaveLength(1);
  });

  it("a refusal ends the call without an attempt", async () => {
    const refusing: Limiter = {
      acquire: () => Promise.reject(LlmClientError.rateLimited("limiter", 2)),
    };
    const { error, attempts } = await dispatchObserved({ limiter: refusing });
    expect(error).toEqual({ kind: "rate_limited", reason: "limiter", retry_after_seconds: 2 });
    expect(attempts).toHaveLength(0);
  });

  it("a refusal thrown synchronously ends the call as that refusal, as a rejected one does", async () => {
    const refusing = {
      acquire: () => {
        throw LlmClientError.rateLimited("limiter", 2);
      },
    } as unknown as Limiter;
    const { error, attempts } = await dispatchObserved({ limiter: refusing });
    expect(error).toEqual({ kind: "rate_limited", reason: "limiter", retry_after_seconds: 2 });
    expect(attempts).toHaveLength(0);
  });

  it.each([
    ["throws", () => {
      throw new Error("limiter throws");
    }],
    ["rejects with a plain error", () => Promise.reject(new Error("limiter rejects"))],
    ["resolves to no permit", () => Promise.resolve(undefined)],
  ])("a limiter that %s ends the call as internal", async (_name, acquire) => {
    const { error, attempts } = await dispatchObserved({
      limiter: { acquire: acquire as unknown as Limiter["acquire"] },
    });
    expect(error?.kind).toBe("internal");
    expect(attempts).toHaveLength(0);
  });

  it("a throwing release is contained", async () => {
    const limiter: Limiter = {
      acquire: async () => ({
        release: () => {
          throw new Error("release throws");
        },
      }),
    };
    const { error, attempts } = await dispatchObserved({ limiter });
    expect(error?.kind).toBe("http");
    expect(attempts).toHaveLength(1);
  });

  it("a place granted after the unary deadline is released as cancelled", async () => {
    const released: AttemptOutcome[] = [];
    let signalAborted = false;
    const late: Limiter = {
      acquire: (_info, signal) =>
        new Promise<Permit>((resolve) => {
          signal?.addEventListener("abort", () => {
            signalAborted = true;
          });
          setTimeout(() => resolve({ release: (outcome) => released.push(outcome) }), 100);
        }),
    };
    const { error, attempts } = await dispatchObserved({ unaryDeadlineMs: 20, limiter: late });
    expect(error).toEqual({ kind: "upstream_timeout", phase: "request_deadline" });
    expect(attempts).toHaveLength(0);
    expect(signalAborted).toBe(true);
    await new Promise((resolve) => setTimeout(resolve, 150));
    expect(released).toEqual([{ error: { kind: "cancelled" }, safe_headers: {} }]);
  });
});

describe("AimdLimiter through the egress", () => {
  it("an admitted attempt reports its queue time and releases its place", async () => {
    const limiter = new AimdLimiter();
    const { error, attempts } = await dispatchObserved({ limiter });
    expect(error?.kind).toBe("http");
    expect(attempts).toHaveLength(1);
    expect(attempts[0]!.queued_ms).toBeTypeOf("number");
    expect(limiter.snapshot(call("m")).in_flight).toBe(0);
  });

  it("a stream closed early releases its place as cancelled with its 2xx status", async () => {
    const outcomes: AttemptOutcome[] = [];
    const recording: Limiter = {
      acquire: async () => ({ release: (outcome) => outcomes.push(outcome) }),
    };
    await withSseServer(async (baseUrl) => {
      const profile = ProviderProfile.create({ id: "sse", kind: "openai_compatible", base_url: baseUrl });
      using provider = createProvider(profile, null, { limiter: recording });
      const stream = await provider.chat!.dispatchStream(REQUEST);
      const iterator = stream[Symbol.asyncIterator]();
      expect((await iterator.next()).done).toBe(false);
      expect(outcomes).toEqual([]);
      await iterator.return?.();
    });
    expect(outcomes).toHaveLength(1);
    expect(outcomes[0]!.http_status).toBe(200);
    expect(outcomes[0]!.error).toEqual({ kind: "cancelled" });
  });

  it("a stream that is never iterated releases its place when its signal aborts", async () => {
    const outcomes: AttemptOutcome[] = [];
    const recording: Limiter = {
      acquire: async () => ({ release: (outcome) => outcomes.push(outcome) }),
    };
    await withSseServer(async (baseUrl) => {
      const profile = ProviderProfile.create({ id: "sse", kind: "openai_compatible", base_url: baseUrl });
      using provider = createProvider(profile, null, { limiter: recording });
      const ac = new AbortController();
      await provider.chat!.dispatchStream(REQUEST, ac.signal);
      ac.abort();
    });
    expect(outcomes).toHaveLength(1);
    expect(outcomes[0]!.error).toEqual({ kind: "cancelled" });
  });
});

/** Serves one SSE chunk, then holds the stream open until the client goes away. */
async function withSseServer(fn: (baseUrl: string) => Promise<void>): Promise<void> {
  const open = new Set<ServerResponse>();
  const server = createServer((req, res) => {
    req.resume();
    open.add(res);
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.write(
      'data: {"model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n',
    );
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  try {
    await fn(`http://127.0.0.1:${port}`);
  } finally {
    for (const res of open) {
      res.destroy();
    }
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

function call(model: string): CallInfo {
  return { operation: "dispatch", provider: "p", provider_kind: "openai", model };
}

describe("observer", () => {
  it("sees the caller's async context in both callbacks", async () => {
    let requests = 0;
    const server = createServer((req, res) => {
      req.resume();
      if (++requests === 1) {
        res.writeHead(429, { "retry-after-ms": "1" }).end();
        return;
      }
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end(
        'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
      );
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const { port } = server.address() as AddressInfo;
    const requestId = new AsyncLocalStorage<string>();
    const seen: (string | undefined)[] = [];
    try {
      using provider = openaiCompatible(`http://127.0.0.1:${port}`, undefined, {
        observer: {
          onAttemptEnd: () => seen.push(requestId.getStore()),
          onCallEnd: () => seen.push(requestId.getStore()),
        },
      });
      await requestId.run("req-7", async () => collectStream(await provider.chat!.dispatchStream(REQUEST)));
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
    expect(seen).toEqual(["req-7", "req-7", "req-7"]);
  });
});

describe("retry policy onSuccess", () => {
  it("is called once at a stream's 2xx head, and a throw inside it is contained", async () => {
    const successes: CallInfo[] = [];
    const retryPolicy: RetryPolicy = {
      decide: () => ({ kind: "stop" }),
      onSuccess: (info) => {
        successes.push(info);
        throw new Error("onSuccess throws");
      },
    };
    await withSseServer(async (baseUrl) => {
      const profile = ProviderProfile.create({ id: "sse", kind: "openai_compatible", base_url: baseUrl });
      using provider = createProvider(profile, null, { retryPolicy });
      const stream = await provider.chat!.dispatchStream(REQUEST);
      const iterator = stream[Symbol.asyncIterator]();
      expect((await iterator.next()).done).toBe(false);
      await iterator.return?.();
    });
    expect(successes).toEqual([
      { operation: "dispatch_stream", provider: "sse", provider_kind: "openai_compatible", model: "m" },
    ]);
  });

  it("ResilientRetry's budget is shared by every call on one instance and refilled by successes", () => {
    const policy = new ResilientRetry({ budgetCapacity: 10, budgetRetryCost: 5, random: () => 0 });
    const context = {
      operation: "dispatch",
      provider: "p",
      provider_kind: "openai",
      model: "m",
      attempt: 1,
      elapsed_ms: 0,
      error: { kind: "http", detail: "" },
    } as const;
    expect(policy.decide(context).kind).toBe("retry");
    expect(policy.decide(context).kind).toBe("retry");
    expect(policy.budgetTokens).toBe(0);
    expect(policy.decide(context).kind).toBe("stop");
    for (let i = 0; i < 20; i++) {
      policy.onSuccess(call("m"));
    }
    expect(policy.budgetTokens).toBe(10);
  });
});

describe("AimdLimiter queue", () => {
  it.each([{ initialLimit: null }, { decreaseFactor: null }, { hintedDecreaseFactor: null }])(
    "refuses %j",
    (params) => {
      expect(() => new AimdLimiter(params as never)).toThrow(LlmClientError);
    },
  );

  it("a waiting attempt is admitted when a place is released", async () => {
    const limiter = new AimdLimiter({ initialLimit: 1, minLimit: 1, maxQueueWaitMs: 5_000 });
    const first = await limiter.acquire(call("m"));
    const waiter = limiter.acquire(call("m"));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(limiter.snapshot(call("m")).waiting).toBe(1);
    first.release({ http_status: 200, safe_headers: {} });
    await expect(waiter).resolves.toHaveProperty("release");
  });

  it("a waiting attempt is admitted when a pause set while it waits ends", async () => {
    const limiter = new AimdLimiter({ initialLimit: 1, minLimit: 1, maxQueueWaitMs: 3_000 });
    const held = await limiter.acquire(call("m"));
    const waiter = limiter.acquire(call("m"));
    const started = performance.now();
    held.release({
      http_status: 429,
      error: { kind: "rate_limited", reason: "rate", retry_after_seconds: 1 },
      retry_after_ms: 200,
      safe_headers: {},
    });
    await waiter;
    const waited = performance.now() - started;
    expect(waited).toBeGreaterThanOrEqual(190);
    expect(waited).toBeLessThan(1_500);
  });

  it("a waiting attempt is refused after maxQueueWaitMs", async () => {
    const limiter = new AimdLimiter({ initialLimit: 1, minLimit: 1, maxQueueWaitMs: 50 });
    await limiter.acquire(call("m"));
    await expect(limiter.acquire(call("m"))).rejects.toMatchObject({
      error: { kind: "rate_limited", reason: "limiter" },
    });
    expect(limiter.snapshot(call("m")).waiting).toBe(0);
  });

  it("a cancelled waiter leaves the queue", async () => {
    const limiter = new AimdLimiter({ initialLimit: 1, minLimit: 1, maxQueueWaitMs: 5_000 });
    const held = await limiter.acquire(call("m"));
    const ac = new AbortController();
    const cancelled = limiter.acquire(call("m"), ac.signal);
    await new Promise((resolve) => setTimeout(resolve, 20));
    ac.abort();
    await expect(cancelled).rejects.toMatchObject({ error: { kind: "cancelled" } });
    expect(limiter.snapshot(call("m")).waiting).toBe(0);
    held.release({ http_status: 200, safe_headers: {} });
    held.release({ http_status: 200, safe_headers: {} });
    const snapshot = limiter.snapshot(call("m"));
    expect([snapshot.in_flight, snapshot.waiting]).toEqual([0, 0]);
  });

  it("a unary deadline cuts a queued admission short and withdraws it", async () => {
    const limiter = new AimdLimiter({ initialLimit: 1, minLimit: 1, maxQueueWaitMs: 5_000 });
    const held = await limiter.acquire({ ...call("m"), provider: "loopback" });
    const { error, attempts } = await dispatchObserved({ unaryDeadlineMs: 30, limiter });
    expect(error).toEqual({ kind: "upstream_timeout", phase: "request_deadline" });
    expect(attempts).toHaveLength(0);
    expect(limiter.snapshot({ ...call("m"), provider: "loopback" }).waiting).toBe(0);
    held.release({ http_status: 200, safe_headers: {} });
  });
});

describe("AimdLimiter timers", () => {
  it("cap a queue wait beyond Node's timer range instead of busy-looping", async () => {
    const delays: number[] = [];
    const realSetTimeout = globalThis.setTimeout;
    const spy = vi
      .spyOn(globalThis, "setTimeout")
      .mockImplementation(((fn: () => void, ms?: number) => {
        delays.push(ms ?? 0);
        return realSetTimeout(fn, ms);
      }) as typeof setTimeout);
    const limiter = new AimdLimiter({ initialLimit: 1, minLimit: 1, maxQueueWaitMs: 40 * 24 * 3_600_000 });
    const held = await limiter.acquire(call("m"));
    const ac = new AbortController();
    const waiter = limiter.acquire(call("m"), ac.signal);
    try {
      await new Promise((resolve) => realSetTimeout(resolve, 30));
      expect(delays).toEqual([2_147_483_647]);
      expect(limiter.snapshot(call("m")).waiting).toBe(1);
    } finally {
      spy.mockRestore();
      ac.abort();
      await waiter.catch(() => {});
      held.release({ http_status: 200, safe_headers: {} });
    }
  });
});

describe("rate limit reason", () => {
  it("reads the vendor's quota field and defaults to rate", () => {
    const body = (text: string): Uint8Array => new TextEncoder().encode(text);
    expect(rateLimitReason("openai", body('{"error":{"code":"insufficient_quota"}}'))).toBe("quota");
    expect(rateLimitReason("openrouter", body('{"error":{"code":"insufficient_quota"}}'))).toBe(
      "rate",
    );
    expect(rateLimitReason("anthropic", body("not json"))).toBe("rate");
  });

  it("is part of the error text", () => {
    expect(LlmClientError.rateLimited("quota", 3).message).toBe(
      "rate limited (quota, retry after 3s)",
    );
    expect(LlmClientError.rateLimited("quota", undefined, "Insufficient credits").message).toBe(
      "rate limited (quota): Insufficient credits",
    );
  });
});

// spec §2.5, step 12: `provider_options` that cannot be merged into the body are refused pre-flight,
// before any attempt is admitted, so a limiter that would refuse is never asked. An MCP server in the
// request changes nothing.
describe("a provider_options refusal comes before admission", () => {
  const CLOSED = "http://127.0.0.1:1";
  const kinds: ReadonlyArray<readonly [string, string, (o: ClientOptions) => Provider]> = [
    ["openai", "model", (o) => openai("sk-test", { base_url: CLOSED, ...o })],
    ["anthropic", "model", (o) => anthropic("sk-ant-test", { base_url: CLOSED, ...o })],
    ["gemini", "contents", (o) => gemini("key", { base_url: CLOSED, ...o })],
    ["openai_compatible", "model", (o) => openaiCompatible(CLOSED, undefined, o)],
  ];

  it.each(kinds)("%s", async (kind, field, make) => {
    let acquired = 0;
    const refusing: Limiter = {
      acquire: () => {
        acquired += 1;
        return Promise.reject(LlmClientError.rateLimited("limiter"));
      },
    };
    using provider = make({ limiter: refusing });
    const mcp =
      kind === "openai_compatible"
        ? {}
        : {
            provider_tools: [
              {
                kind: "mcp" as const,
                servers: [
                  {
                    name: "docs",
                    url: "https://mcp.example.com/mcp",
                    authorization: ProviderCredential.oauthBearer("mcp-token"),
                  },
                ],
              },
            ],
          };
    for (const extra of [{}, mcp]) {
      const request = createRequest({
        model: "m",
        max_tokens: 16,
        messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        provider_options: { [field]: "taken" },
        ...extra,
      });
      await expect(provider.chat!.dispatch(request)).rejects.toMatchObject({ kind: "configuration" });
      const streamed = async () => {
        for await (const chunk of await provider.chat!.dispatchStream(request)) {
          return chunk;
        }
        return undefined;
      };
      await expect(streamed()).rejects.toMatchObject({ kind: "configuration" });
    }
    expect(acquired).toBe(0);
  });
});

// What the shared cases leave out of the HTTP-date rule (spec §6.2.4), the same rows in every language.
describe("a Retry-After date", () => {
  const hint = (date: string): number | undefined => parseDelayHint({ "retry-after": date }, 784111770_000);

  it.each([
    "Mon, 06 Nov 1994 08:49:37 GMT",
    "Sunday, 06-Nov-94 08:49:37 GMT",
    "Sun Nov  6 08:49:37 1994",
  ])("is read by its date: %s", (date) => {
    expect(hint(date)).toBe(7_000);
  });

  it.each([
    "Thu, 31 Nov 1994 08:49:37 GMT",
    "Mon, 29 Feb 2100 08:49:37 GMT",
    "Sun, 00 Nov 1994 08:49:37 GMT",
    "Sun, 06 Nov 1994 24:00:00 GMT",
    "Sun, 06 Nov 1994 08:60:37 GMT",
    "Sun, 06 Nov 1994 08:49:61 GMT",
    "Mon, 06 Nov 1899 08:49:37 GMT",
    "sun, 06 Nov 1994 08:49:37 GMT",
    "Sun, 06 nov 1994 08:49:37 GMT",
    "Sun, 06 Nov 1994 08:49:37 gmt",
    "Sun, 06 Nov 1994 08:49:37.5 GMT",
    "Sunday, 06 Nov 1994 08:49:37 GMT",
    "Sun, 06-Nov-94 08:49:37 GMT",
    "Sun Nov 6 08:49:37 1994",
  ])("is no hint: %s", (date) => {
    expect(hint(date)).toBeUndefined();
  });
});

describe("call ids", () => {
  it("count the calls of one provider from 1 (spec §6.5)", async () => {
    const ids: number[] = [];
    const profile = ProviderProfile.create({
      id: "loopback",
      kind: "openai_compatible",
      base_url: "http://127.0.0.1:1",
    });
    const observer = { onAttemptEnd: (e: AttemptEndEvent) => ids.push(e.call_id), onCallEnd: () => {} };
    for (let i = 0; i < 2; i += 1) {
      using provider = createProvider(profile, null, { observer });
      await expect(provider.chat!.dispatch(REQUEST)).rejects.toThrow();
      await expect(provider.chat!.dispatch(REQUEST)).rejects.toThrow();
    }
    expect(ids).toEqual([1, 2, 1, 2]);
  });
});

describe("a cancelled retry", () => {
  it("keeps the tokens it took from the budget (spec §6.2.3)", async () => {
    const hour = 3_600_000;
    const retryPolicy = new ResilientRetry({
      backoffBaseMs: hour,
      backoffCeilingMs: hour,
      maxElapsedMs: 10 * hour,
      budgetCapacity: 10,
      budgetRetryCost: 4,
    });
    using provider = openaiCompatible("http://127.0.0.1:1", undefined, { retryPolicy, unaryDeadlineMs: 10 * hour });
    const abort = new AbortController();
    const call = provider.chat!.dispatch(REQUEST, abort.signal);
    await vi.waitUntil(() => retryPolicy.budgetTokens !== 10, { interval: 5 });
    abort.abort();
    await expect(call).rejects.toMatchObject({ error: { kind: "cancelled" } });
    expect(retryPolicy.budgetTokens).toBe(6);
  });
});

it("the parameters of a policy and a limiter are read back", () => {
  const shared = {
    maxRetries: 2,
    backoffBaseMs: 100,
    backoffCeilingMs: 1_000,
    maxRetryAfterMs: 30_000,
    random: () => 0.25,
  };
  expect(new RateLimitRetry(shared).params).toEqual(shared);
  expect(new RateLimitRetry().params).toMatchObject({ maxRetries: 6, backoffBaseMs: 500, random: Math.random });
  const budget = { budgetCapacity: 50, budgetRetryCost: 10, budgetSuccessCredit: 2 };
  const resilient = { ...shared, ...budget, maxElapsedMs: 20_000 };
  expect(new ResilientRetry(resilient).params).toEqual(resilient);
  const aimd = {
    key: "provider_model",
    initialLimit: 3,
    minLimit: 2,
    maxLimit: 64,
    decreaseFactor: 0.7,
    hintedDecreaseFactor: 0.5,
    maxPauseMs: 60_000,
    maxQueueWaitMs: 60_000,
  };
  expect(new AimdCore({ initialLimit: 3 }).params).toEqual(aimd);
  expect(new AimdLimiter({ initialLimit: 3 }).params).toEqual(aimd);
});

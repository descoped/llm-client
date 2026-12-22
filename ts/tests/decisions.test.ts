import http from "node:http";
import type { AddressInfo } from "node:net";
import { describe, expect, it } from "vitest";
import {
  checkDecisionRequest,
  createProvider,
  createRequest,
  decisionAnswer,
  LlmClientError,
  openai,
  openaiCompatible,
  openrouter,
  parseDecision,
  parseDecisionRequest,
  ProviderCredential,
  ProviderProfile,
  RecordingProvider,
  ReplayProvider,
  systemOne,
  userMessage,
  type CallEndEvent,
  type DecisionCapabilities,
  type DecisionRequest,
  type LlmObserver,
  type Provider,
} from "../src/index.js";
import { errorText, systemOneBody } from "../src/adapters/system_one.js";
import { openRouterErrorMessage } from "../src/adapters/openai_chat.js";

/** What a `system_one` or an `openrouter` decider can send. */
const SYSTEM_ONE: DecisionCapabilities = {
  question_types: new Set(["yes_no", "choice", "score"]),
  yes_no_definitions: true,
  state_json: true,
  state_parts: false,
  refusal: true,
};

const REQUEST: DecisionRequest = {
  model: "m",
  state: { kind: "text", text: "state" },
  questions: [
    { kind: "score", id: "10", instructions: "x", levels: ["low", "high"] },
    {
      kind: "choice",
      id: "b",
      instructions: "x",
      options: [{ name: "10" }, { name: "2", description: "two" }, { name: "__proto__" }],
    },
    { kind: "yes_no", id: "2", instructions: "x", true_means: "yes" },
  ],
};

/** Written as text: in an object literal, `__proto__` would set the prototype, not a key. */
const ANSWER_TEXT =
  '{"model":"m-2","answers":{' +
  '"2":{"type":"noul","noul":0.25},' +
  '"b":{"type":"choice","choice":"__proto__","probabilities":{"10":0.5,"2":0.25,"__proto__":0.25}},' +
  '"10":{"type":"score","score":1,"probabilities":{"0":0.5,"1":0.5},"legend":{"0":"low","1":"high"}}},' +
  '"usage":{"input_tokens":7,"input_tokens_details":{"cached_tokens":2}}}';

function refusal(fn: () => unknown): LlmClientError {
  try {
    fn();
  } catch (err) {
    if (err instanceof LlmClientError) {
      return err;
    }
    throw err;
  }
  throw new Error("expected a refusal");
}

interface Seen {
  path: string | undefined;
  body: string;
  authorization: string | undefined;
}

async function withServer(
  status: number,
  body: string,
  run: (baseUrl: string, seen: Seen[]) => Promise<void>,
): Promise<void> {
  const seen: Seen[] = [];
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      seen.push({
        path: req.url,
        body: Buffer.concat(chunks).toString("utf8"),
        authorization: req.headers.authorization,
      });
      res.writeHead(status, { "content-type": "application/json" });
      res.end(body);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    await run(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, seen);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

describe("the system_one request body", () => {
  it("keeps the order of questions and options, keys that look like indexes and __proto__ included", () => {
    expect(systemOneBody(REQUEST)).toBe(
      '{"model":"m","state":"state","questions":{' +
        '"10":{"type":"score","instructions":"x","criteria":["low","high"]},' +
        '"b":{"type":"choice","instructions":"x","criteria":{"10":null,"2":"two","__proto__":null}},' +
        '"2":{"type":"noul","instructions":"x","criteria":{"true":"yes"}}}}',
    );
  });

  it("writes what provider_options add after the members the request gives", () => {
    const body = systemOneBody({
      ...REQUEST,
      provider_options: { questions: { b: { criteria: { "1": "one" } }, "0": {} }, seed: 7 },
    });
    expect(body).toContain('"criteria":{"10":null,"2":"two","__proto__":null,"1":"one"}');
    expect(body).toContain('"criteria":{"true":"yes"}},"0":{}}');
    expect(body.endsWith(',"seed":7}')).toBe(true);
  });

  it("writes OpenRouter's provider preferences after the questions, and provider_options after them", () => {
    const body = systemOneBody({ ...REQUEST, provider_options: { seed: 7 } }, { sort: "price" });
    expect(body.endsWith('"criteria":{"true":"yes"}}},"provider":{"sort":"price"},"seed":7}')).toBe(true);
  });

  it("refuses provider_options that would change what the request wrote", () => {
    expect(
      refusal(() =>
        systemOneBody({ ...REQUEST, provider_options: { questions: { b: { type: "score" } } } }),
      ).kind,
    ).toBe("configuration");
  });
});

describe("checkDecisionRequest", () => {
  const base: DecisionRequest = {
    model: "m",
    state: { kind: "json", value: {} },
    questions: [{ kind: "yes_no", id: "a", instructions: "x" }],
  };

  it("refuses a JSON state that holds a number JSON cannot carry", () => {
    for (const value of [Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(
        refusal(() => checkDecisionRequest({ ...base, state: { kind: "json", value: [value] } }, SYSTEM_ONE))
          .message,
      ).toContain("not finite");
    }
  });

  it("refuses a JSON part that holds a number JSON cannot carry", () => {
    const state: DecisionRequest["state"] = {
      kind: "parts",
      parts: [{ kind: "json", value: { a: Number.NaN } }],
    };
    expect(
      refusal(() => checkDecisionRequest({ ...base, state }, { ...SYSTEM_ONE, state_parts: true })).message,
    ).toContain("not finite");
  });

  it("checks a state of parts before it refuses it as not offered", () => {
    const check = (state: DecisionRequest["state"]): string =>
      refusal(() => checkDecisionRequest({ ...base, state }, SYSTEM_ONE)).message;
    expect(check({ kind: "parts", parts: [] })).toContain("at least one part");
    expect(check({ kind: "parts", parts: [{ kind: "text", text: "x" }] })).toContain(
      "no state made of parts",
    );
  });

  it("walks a deep state without recursion", () => {
    let deep: unknown = [];
    for (let i = 0; i < 200_000; i++) {
      deep = [deep];
    }
    const request = parseDecisionRequest({ ...base, state: { kind: "json", value: deep } });
    expect(refusal(() => checkDecisionRequest(request, SYSTEM_ONE)).message).toContain("64 levels");
  });

  it("checks the structure before the capabilities", () => {
    const none: DecisionCapabilities = { ...SYSTEM_ONE, question_types: new Set() };
    const bad = { ...base, questions: [{ kind: "yes_no" as const, id: "a b", instructions: "x" }] };
    expect(refusal(() => checkDecisionRequest(bad, none)).message).toContain("question id");
    expect(refusal(() => checkDecisionRequest(base, none)).message).toContain("no yes_no questions");
  });
});

describe("reading a system_one answer", () => {
  it("reads answers by option name and level index, __proto__ as a name of its own", () => {
    const response = parseDecision("system_one", REQUEST, new TextEncoder().encode(ANSWER_TEXT));
    expect(response.model).toBe("m-2");
    expect(response.usage).toEqual({ input_tokens: 7, cached_input_tokens: 2 });
    expect(decisionAnswer(response, "b")).toEqual({
      kind: "choice",
      id: "b",
      choice: "__proto__",
      probabilities: [
        { name: "10", probability: 0.5 },
        { name: "2", probability: 0.25 },
        { name: "__proto__", probability: 0.25 },
      ],
    });
    expect(decisionAnswer(response, "10")).toEqual({
      kind: "score",
      id: "10",
      score: 1,
      probabilities: [0.5, 0.5],
    });
    expect(decisionAnswer(response, "missing")).toBeUndefined();
  });

  it("refuses a key given twice at any depth, written plainly or as an escape", () => {
    for (const text of [
      '{"answers":{"a":{"type":"noul","noul":0.5,"noul":0.5}}}',
      '{"answers":{"a":{"type":"noul","n\\u006fu\\u006c":0.5,"noul":0.5}}}',
      '{"x":[{"k":1}],"answers":{},"answers":{}}',
    ]) {
      const request: DecisionRequest = {
        model: "m",
        state: { kind: "text", text: "s" },
        questions: [{ kind: "yes_no", id: "a", instructions: "x" }],
      };
      expect(refusal(() => parseDecision("system_one", request, new TextEncoder().encode(text))).kind).toBe(
        "parse",
      );
    }
  });

  it("refuses a body nested more than 64 levels deep, a 16 MB one included", () => {
    const levels = 8 * 1024 * 1024;
    const text = "[".repeat(levels) + "]".repeat(levels);
    const error = refusal(() => parseDecision("system_one", REQUEST, new TextEncoder().encode(text)));
    expect(error.kind).toBe("parse");
    expect(error.message).toContain("nested more than 64 levels deep");
  });

  it("refuses a body that is not JSON, a string or key cut short included", () => {
    for (const text of ['{"answers":{"a', '{"answers":{"\\x":1}}', '{"a":"\\']) {
      expect(refusal(() => parseDecision("system_one", REQUEST, new TextEncoder().encode(text))).kind).toBe(
        "parse",
      );
    }
  });

  it("refuses a body that is not UTF-8", () => {
    expect(
      refusal(() => parseDecision("system_one", REQUEST, Uint8Array.of(0x7b, 0xff, 0x7d))).kind,
    ).toBe("parse");
  });
});

describe("the text of a system_one error", () => {
  it.each([
    ['{"detail":"bad"}', "bad"],
    ['{"detail":[{"loc":["body",0],"msg":"m1"},{"loc":[],"msg":"m2"},{"msg":7}]}', "body.0: m1; m2"],
    ['{"detail":[{"loc":["body",1.0],"msg":"m"}]}', "m"],
    ['{"detail":{"code":"c","message":"m"}}', "c: m"],
    ['{"detail":{"reason":"r"}}', '{"reason":"r"}'],
    ['{"error":{"code":500,"message":"m","type":"server_error"}}', "server_error: m"],
    ['{"object":"error","message":"m","type":"","code":400}', "m"],
    ['{"error":"plain"}', "plain"],
    ['{"detail":[{"loc":["a"]}],"error":"e"}', "e"],
    ["Bad Gateway", "Bad Gateway"],
  ])("%s", (body, text) => {
    expect(errorText(new TextEncoder().encode(body))).toBe(text);
  });
});

describe("a system_one provider", () => {
  it("gives out a decider and nothing else", () => {
    using provider = systemOne(undefined, { base_url: "http://127.0.0.1:11434" });
    expect(provider.decider).toBeDefined();
    expect(provider.chat).toBeUndefined();
    expect(provider.embedder).toBeUndefined();
    expect(provider.transcriber).toBeUndefined();
    expect(provider.imageGenerator).toBeUndefined();
    expect(provider.speechGenerator).toBeUndefined();
    expect(provider.decider?.capabilities()).toEqual(SYSTEM_ONE);
  });

  it("refuses a gcp_adc credential without showing its token", () => {
    const profile = ProviderProfile.create({ id: "s1", kind: "system_one" });
    using credential = ProviderCredential.gcpAdc("p", "us-central1", "ya29.decision-canary");
    const err = refusal(() => createProvider(profile, credential));
    expect(err.kind).toBe("configuration");
    expect(`${err.message} ${JSON.stringify(err)}`).not.toContain("ya29.decision-canary");
  });

  it("sends the bytes it wrote, a bearer token, and reports decide with its usage", async () => {
    await withServer(200, ANSWER_TEXT, async (baseUrl, seen) => {
      const ends: CallEndEvent[] = [];
      const observer: LlmObserver = { onAttemptEnd: () => {}, onCallEnd: (e) => ends.push(e) };
      const profile = ProviderProfile.create({ id: "s1", kind: "system_one", base_url: baseUrl });
      using credential = ProviderCredential.oauthBearer("tok-decision");
      using provider = createProvider(profile, credential, { observer });
      const response = await provider.decider!.decide(REQUEST);
      expect(response.answers.map((a) => a.id)).toEqual(["10", "b", "2"]);
      expect(seen).toEqual([
        { path: "/v1/systemone", body: systemOneBody(REQUEST), authorization: "Bearer tok-decision" },
      ]);
      expect(ends).toMatchObject([
        {
          operation: "decide",
          provider_kind: "system_one",
          model: "m",
          outcome: "ok",
          usage: { input_tokens: 7, output_tokens: 0, cached_tokens: 2 },
        },
      ]);
    });
  });

  it("is passed through a RecordingProvider unrecorded and is absent from a ReplayProvider", async () => {
    await withServer(200, ANSWER_TEXT, async (baseUrl) => {
      using recording = new RecordingProvider(systemOne(undefined, { base_url: baseUrl }));
      await recording.decider!.decide(REQUEST);
      expect(recording.chat).toBeUndefined();
      const cassette = recording.toCassette("decisions");
      expect(cassette.entries).toEqual([]);
      using replay = ReplayProvider.fromCassette("system_one", cassette);
      const { decider }: Provider = replay;
      expect(decider).toBeUndefined();
    });
  });

  it("refuses before any call once closed, and a request that breaks a rule", async () => {
    await withServer(200, ANSWER_TEXT, async (baseUrl, seen) => {
      const provider = systemOne("ts-key-canary", { base_url: baseUrl });
      const { decider } = provider;
      const broken = { ...REQUEST, questions: [] };
      await expect(decider!.decide(broken)).rejects.toMatchObject({ kind: "configuration" });
      await expect(
        decider!.decide({ ...REQUEST, unknown: 1 } as unknown as DecisionRequest),
      ).rejects.toMatchObject({ kind: "configuration" });
      provider.close();
      const err = await decider!.decide(REQUEST).then(
        () => undefined,
        (e: unknown) => e,
      );
      expect(err).toMatchObject({ kind: "configuration" });
      expect(JSON.stringify(err)).not.toContain("ts-key-canary");
      expect(seen).toEqual([]);
    });
  });

  it("reads the models list in TypeSafe's shape", async () => {
    await withServer(200, '{"models":[{"name":"laya","description":"d"}],"data":[{"id":"x"}]}', async (baseUrl) => {
      using provider = systemOne(undefined, { base_url: baseUrl });
      expect(await provider.listModels()).toEqual([{ id: "laya" }]);
    });
  });
});

/** OpenRouter's answer (spec §7.6, OpenRouter): System One's, with the cost and the receipt. */
const OPENROUTER_ANSWER =
  '{"model":"m-1","answers":{"q":{"type":"noul","noul":0.5}},"usage":{"input_tokens":3,"cost":1.1e-7},' +
  '"id":"gen-dec-1","provider":"P","truncated":false}';

const YES_NO: DecisionRequest = {
  model: "m",
  state: { kind: "text", text: "s" },
  questions: [{ kind: "yes_no", id: "q", instructions: "Q?" }],
};

describe("an openrouter provider", () => {
  it("gives out a decider beside its chat; an openai_compatible provider gives out none", () => {
    using provider = openrouter("sk-or-canary");
    expect(provider.chat).toBeDefined();
    expect(provider.decider?.capabilities()).toEqual(SYSTEM_ONE);
    using compatible = openaiCompatible("http://127.0.0.1:8080");
    expect(compatible.chat).toBeDefined();
    expect(compatible.decider).toBeUndefined();
  });

  it("reads the cost and the receipt into upstream_route, and leaves them where they were", () => {
    const raw = new TextEncoder().encode(OPENROUTER_ANSWER);
    const response = parseDecision("openrouter", YES_NO, raw);
    expect(response.upstream_route).toEqual({ settled_cost_usd: "0.00000011", provider_receipt: "gen-dec-1" });
    expect(response.usage).toEqual({ input_tokens: 3, vendor: { cost: 1.1e-7 } });
    expect(response.vendor).toEqual({ id: "gen-dec-1", provider: "P", truncated: false });
    expect(parseDecision("system_one", YES_NO, raw).upstream_route).toBeUndefined();
  });

  it("reads the provider's text after OpenRouter's message, or the body's own text", () => {
    const raw =
      '{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":' +
      '"{\\"error\\":{\\"message\\":\\"9 prompt tokens exceed max_num_batched_tokens=8\\"}}"}}}';
    expect(openRouterErrorMessage(new TextEncoder().encode(raw))).toBe(
      "Provider returned error: 9 prompt tokens exceed max_num_batched_tokens=8",
    );
    expect(openRouterErrorMessage(new TextEncoder().encode('{"error":{"code":400}}'))).toBe(
      '{"error":{"code":400}}',
    );
    expect(openRouterErrorMessage(new TextEncoder().encode("Bad Gateway"))).toBe("Bad Gateway");
  });

  it("posts System One's body to /decisions with its bearer key, and reports decide", async () => {
    await withServer(200, OPENROUTER_ANSWER, async (baseUrl, seen) => {
      const ends: CallEndEvent[] = [];
      const observer: LlmObserver = { onAttemptEnd: () => {}, onCallEnd: (e) => ends.push(e) };
      using provider = openrouter("sk-or-decide", { base_url: baseUrl, observer });
      const response = await provider.decider!.decide(YES_NO);
      expect(response.upstream_route?.provider_receipt).toBe("gen-dec-1");
      expect(seen).toEqual([
        { path: "/decisions", body: systemOneBody(YES_NO), authorization: "Bearer sk-or-decide" },
      ]);
      expect(ends).toMatchObject([
        { operation: "decide", provider_kind: "openrouter", model: "m", outcome: "ok" },
      ]);
    });
  });

  it("reads an over-context phrase in a wrapped provider error as context_exceeded", async () => {
    const body = JSON.stringify({
      error: {
        message: `HTTP 400: ${JSON.stringify({ detail: "9 prompt tokens exceed max_num_batched_tokens=8" })}`,
        code: 400,
      },
    });
    await withServer(400, body, async (baseUrl) => {
      using provider = openrouter("sk-or-decide", { base_url: baseUrl });
      await expect(provider.decider!.decide(YES_NO)).rejects.toMatchObject({
        error: { kind: "context_exceeded", model: "m" },
      });
    });
  });

  it("refuses before any call once closed, without showing its key", async () => {
    await withServer(200, OPENROUTER_ANSWER, async (baseUrl, seen) => {
      const provider = openrouter("sk-or-canary", { base_url: baseUrl });
      const { decider } = provider;
      provider.close();
      const err = await decider!.decide(YES_NO).then(
        () => undefined,
        (e: unknown) => e,
      );
      expect(err).toMatchObject({ kind: "configuration" });
      expect(JSON.stringify(err)).not.toContain("sk-or-canary");
      expect(seen).toEqual([]);
    });
  });
});

const OPENAI_ANSWER =
  '{"model":"m-1","answers":[{"type":"predicate","name":"q","probability":0.5}],"usage":{"input_tokens":3}}';

const OVER_CONTEXT = {
  message: "Decision input exceeds the token limit.",
  type: "invalid_request_error",
  param: null,
  code: null,
};

describe("an openai provider", () => {
  it("gives out a decider beside its chat, without definitions of yes and no", () => {
    using provider = openai("sk-decide");
    expect(provider.chat).toBeDefined();
    expect(provider.decider?.capabilities()).toEqual({
      ...SYSTEM_ONE,
      yes_no_definitions: false,
      state_parts: true,
    });
  });

  it("reads an option named __proto__ as a name of its own", () => {
    const [, choice] = REQUEST.questions;
    const raw =
      '{"answers":[{"type":"choice","name":"b","choice":"__proto__","probabilities":[' +
      '{"value":"__proto__","probability":0.5},{"value":"2","probability":0.25},{"value":"10","probability":0.25}]}]}';
    const response = parseDecision(
      "openai",
      { ...REQUEST, questions: [choice!] },
      new TextEncoder().encode(raw),
    );
    expect(response.answers).toEqual([
      {
        kind: "choice",
        id: "b",
        choice: "__proto__",
        probabilities: [
          { name: "10", probability: 0.25 },
          { name: "2", probability: 0.25 },
          { name: "__proto__", probability: 0.5 },
        ],
      },
    ]);
  });

  it("reports decide with its usage", async () => {
    await withServer(200, OPENAI_ANSWER, async (baseUrl) => {
      const ends: CallEndEvent[] = [];
      const observer: LlmObserver = { onAttemptEnd: () => {}, onCallEnd: (e) => ends.push(e) };
      using provider = openai("sk-decide", { base_url: baseUrl, observer });
      await provider.decider!.decide(YES_NO);
      expect(ends).toMatchObject([
        { operation: "decide", provider_kind: "openai", model: "m", outcome: "ok", usage: { input_tokens: 3 } },
      ]);
    });
  });

  it.each([
    [400, { ...OVER_CONTEXT, code: "", type: null }, "context_exceeded"],
    [400, { ...OVER_CONTEXT, code: "other" }, "status"],
    [400, { ...OVER_CONTEXT, type: "other_error" }, "status"],
    [422, OVER_CONTEXT, "status"],
  ])("reads the over-context message by its status, code and type (%i %o)", async (status, error, kind) => {
    await withServer(status, JSON.stringify({ error }), async (baseUrl) => {
      using provider = openai("sk-decide", { base_url: baseUrl });
      await expect(provider.decider!.decide(YES_NO)).rejects.toMatchObject({ error: { kind } });
    });
  });

  it("leaves the over-context message of a decision to decisions, not to chat", async () => {
    await withServer(400, JSON.stringify({ error: OVER_CONTEXT }), async (baseUrl) => {
      using provider = openai("sk-decide", { base_url: baseUrl });
      await expect(
        provider.chat!.dispatch(createRequest({ model: "m", max_tokens: 16, messages: [userMessage("hi")] })),
      ).rejects.toMatchObject({ error: { kind: "status" } });
    });
  });

  it("refuses before any call once closed, without showing its key", async () => {
    await withServer(200, OPENAI_ANSWER, async (baseUrl, seen) => {
      const provider = openai("sk-decide-canary", { base_url: baseUrl });
      const { decider } = provider;
      provider.close();
      const err = await decider!.decide(YES_NO).then(
        () => undefined,
        (e: unknown) => e,
      );
      expect(err).toMatchObject({ kind: "configuration" });
      expect(JSON.stringify(err)).not.toContain("sk-decide-canary");
      expect(seen).toEqual([]);
    });
  });
});

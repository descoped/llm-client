import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  anthropic,
  azureOpenai,
  collectStream,
  type AttemptOutcome,
  type ClientOptions,
  createRequest,
  type DecisionRequest,
  gemini,
  type Limiter,
  LlmClientError,
  type Provider,
  type Message,
  openai,
  openaiCompatible,
  openrouter,
  parseLlmRequest,
  systemOne,
  userMessage,
} from "../src/index.js";

// spec §7, "Well-formed text": a string that is not well-formed Unicode is refused with
// `configuration` before the network, never sent replaced or as a `\ud800` escape. Every provider
// below points at a closed loopback port, so a request that got through would fail as transport.
const CLOSED = "http://127.0.0.1:1";
const LONE = "a\ud800b";

async function kindOf(call: () => Promise<unknown>): Promise<string> {
  return (await errorOf(call))?.kind ?? "ok";
}

async function errorOf(call: () => Promise<unknown>): Promise<LlmClientError | undefined> {
  try {
    await call();
  } catch (err) {
    expect(err).toBeInstanceOf(LlmClientError);
    return err as LlmClientError;
  }
  return undefined;
}

function request(model: string, messages: Message[]) {
  return createRequest({ model, messages, max_tokens: 16 });
}

describe("well-formed request text", () => {
  it("refuses a lone surrogate in the body, unary and streamed", async () => {
    const provider = openaiCompatible(CLOSED);
    const req = request("m", [userMessage(LONE)]);
    expect(await kindOf(() => provider.chat!.dispatch(req))).toBe("configuration");
    const firstChunk = async () => {
      for await (const chunk of await provider.chat!.dispatchStream(req)) {
        return chunk;
      }
      return undefined;
    };
    expect(await kindOf(firstChunk)).toBe("configuration");
  });

  it("refuses a lone surrogate in a replayed tool call's arguments", async () => {
    const provider = openai("sk-test", { base_url: CLOSED });
    const req = request("m", [
      userMessage("hi"),
      { role: "assistant", content: [{ kind: "tool_use", id: "c1", name: "t", input: { k: "\udc00" } }] },
      { role: "user", content: [{ kind: "tool_result", tool_use_id: "c1", output: "ok", is_error: false }] },
    ]);
    expect(await kindOf(() => provider.chat!.dispatch(req))).toBe("configuration");
  });

  it("refuses a lone surrogate anywhere in a form: a field, an option and the name of an option", async () => {
    const transcriber = openaiCompatible(CLOSED).transcriber!;
    const audio = { kind: "base64", media_type: "audio/mpeg", data: "UklG" } as const;
    for (const extra of [
      { prompt: LONE },
      { provider_options: { a: LONE } },
      { provider_options: { [LONE]: "a" } },
    ]) {
      const call = () => transcriber.transcribe({ model: "m", audio, ...extra });
      expect(await kindOf(call)).toBe("configuration");
    }
  });

  it("refuses a lone surrogate in a URL path segment and a query value", async () => {
    const vertexless = gemini("key", { base_url: CLOSED });
    expect(await kindOf(() => vertexless.chat!.dispatch(request(`g-${LONE}`, [userMessage("hi")])))).toBe(
      "configuration",
    );
    const azure = azureOpenai(CLOSED, "dep", `2024-${LONE}`, "key");
    expect(await kindOf(() => azure.chat!.dispatch(request("m", [userMessage("hi")])))).toBe("configuration");
    expect(await kindOf(() => azure.listModels())).toBe("configuration");
  });

  it("refuses a lone surrogate in OpenRouter's preferences on every operation", async () => {
    const provider = openrouter("sk-test", {
      base_url: CLOSED,
      openrouterProviderPreferences: { order: [LONE] },
    });
    const audio = { kind: "base64", media_type: "audio/wav", data: "UklGRg==" } as const;
    const chat = request("m", [userMessage("hi")]);
    for (const [operation, call] of Object.entries({
      dispatch: () => provider.chat!.dispatch(chat),
      dispatch_stream: () => provider.chat!.dispatchStream(chat),
      embed: () => provider.embedder!.embed({ model: "m", inputs: ["ok"] }),
      transcribe: () => provider.transcriber!.transcribe({ model: "m", audio }),
      generate_image: () => provider.imageGenerator!.generateImage({ model: "m", prompt: "a cat" }),
      generate_speech: () =>
        provider.speechGenerator!.generateSpeech({ model: "m", input: "hi", format: "mp3" }),
      decide: () =>
        provider.decider!.decide({
          model: "m",
          state: { kind: "text", text: "s" },
          questions: [{ kind: "yes_no", id: "q", instructions: "x" }],
        }),
    })) {
      expect(await kindOf(call), operation).toBe("configuration");
    }
  });

  it("refuses a request read from JSON that writes a lone surrogate as an escape", async () => {
    const chat = parseLlmRequest(
      JSON.parse('{"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"kind":"text","text":"a\\ud800b"}]}]}'),
    );
    expect(await kindOf(() => openaiCompatible(CLOSED).chat!.dispatch(chat))).toBe("configuration");
  });

  it("sends well-formed text that only looks like an escape", async () => {
    const provider = openaiCompatible(CLOSED);
    for (const text of ["back\\ud800slash", "\\\\ud800", "pair 😀 😀"]) {
      const kind = await kindOf(() => provider.chat!.dispatch(request("m", [userMessage(text)])));
      expect(kind, text).not.toBe("configuration");
    }
  });
});

describe("well-formed pagination cursors", () => {
  let server: Server;
  let base: string;
  // The first request gets `first`, every later one `last`: a client that followed the cursor
  // would list models and pass.
  let first: string | Buffer = "";
  let last = "";
  let answered = false;

  beforeAll(async () => {
    server = createServer((_req, res) => {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(answered ? last : first);
      answered = true;
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });

  afterAll(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });

  async function listKind(provider: Provider): Promise<string> {
    return kindOf(() => provider.listModels());
  }

  it("fails an Anthropic last_id that is not well-formed as parse", async () => {
    first = '{"data":[{"id":"claude-m","type":"model"}],"has_more":true,"last_id":"x\\ud800"}';
    last = '{"data":[{"id":"claude-n","type":"model"}],"has_more":false}';
    answered = false;
    expect(await listKind(anthropic("sk-ant-test", { base_url: base }))).toBe("parse");
  });

  it("fails an Anthropic last_id of bytes that are not UTF-8 as parse", async () => {
    first = Buffer.concat([
      Buffer.from('{"data":[{"id":"claude-m","type":"model"}],"has_more":true,"last_id":"x'),
      Buffer.from([0xff]),
      Buffer.from('"}'),
    ]);
    last = '{"data":[{"id":"claude-n","type":"model"}],"has_more":false}';
    answered = false;
    expect(await listKind(anthropic("sk-ant-test", { base_url: base }))).toBe("parse");
  });

  it.each([
    ["openai_compatible", () => openaiCompatible(base)],
    ["openai", () => openai("k", { base_url: base })],
    ["openrouter", () => openrouter("k", { base_url: base })],
  ])("fails a models page that is not UTF-8 as parse on %s", async (_kind, make) => {
    first = Buffer.concat([
      Buffer.from('{"data":[{"id":"m'),
      Buffer.from([0xff]),
      Buffer.from('"}]}'),
    ]);
    last = "";
    answered = false;
    expect(await listKind(make())).toBe("parse");
  });

  it("fails a Gemini nextPageToken that is not well-formed as parse", async () => {
    first = '{"models":[{"name":"models/gemini-m"}],"nextPageToken":"x\\udfff"}';
    last = '{"models":[{"name":"models/gemini-n"}]}';
    answered = false;
    expect(await listKind(gemini("key", { base_url: base }))).toBe("parse");
  });
});

// spec §6.2.1, step 2: the request is written, its URL and its encoded body included, only once the
// attempt is admitted. So the answer to text that is not well-formed is the same on every operation:
// a limiter that refuses answers first, and one that admits gets its permit back with `configuration`.
describe("well-formed text is checked once an attempt is admitted", () => {
  let server: Server;
  let base: string;
  let received = 0;

  beforeAll(async () => {
    server = createServer((_req, res) => {
      received += 1;
      res.writeHead(500).end();
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });

  afterAll(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });

  const PNG = { kind: "base64", media_type: "image/png", data: "iVBORw0KGgo=" } as const;
  const WAV = { kind: "base64", media_type: "audio/wav", data: "UklGRg==" } as const;

  const first = async (stream: AsyncIterable<unknown>) => {
    for await (const chunk of stream) {
      return chunk;
    }
    return undefined;
  };

  const compat = (options: ClientOptions) => openaiCompatible(base, undefined, options);
  const chat = request("m", [userMessage(LONE)]);
  const speech = { model: "m", input: LONE, format: "mp3" } as const;
  const replay = request("m", [
    userMessage("hi"),
    { role: "assistant", content: [{ kind: "tool_use", id: "c1", name: "t", input: { k: LONE } }] },
    { role: "user", content: [{ kind: "tool_result", tool_use_id: "c1", output: "ok", is_error: false }] },
  ]);

  const decision: DecisionRequest = {
    model: "m",
    state: { kind: "text", text: LONE },
    questions: [{ kind: "yes_no", id: "q", instructions: "Is it?" }],
  };

  // Every operation of the attempt loop, each with one string that is not well-formed.
  const operations: ReadonlyArray<readonly [string, (options: ClientOptions) => Promise<unknown>]> = [
    ["dispatch", (o) => compat(o).chat!.dispatch(chat)],
    ["dispatch_stream", async (o) => first(await compat(o).chat!.dispatchStream(chat))],
    ["embed", (o) => compat(o).embedder!.embed({ model: "m", inputs: ["ok", LONE] })],
    ["generate_image", (o) => compat(o).imageGenerator!.generateImage({ model: "m", prompt: LONE })],
    [
      "generate_image, an edit",
      (o) => compat(o).imageGenerator!.generateImage({ model: "m", prompt: LONE, images: [PNG] }),
    ],
    ["transcribe", (o) => compat(o).transcriber!.transcribe({ model: "m", audio: WAV, prompt: LONE })],
    ["generate_speech", (o) => compat(o).speechGenerator!.generateSpeech(speech)],
    ["generate_speech_stream", async (o) => first(await compat(o).speechGenerator!.generateSpeechStream(speech))],
    ["dispatch, JSON inside a string", (o) => compat(o).chat!.dispatch(replay)],
    [
      "dispatch, the model in the URL",
      (o) => gemini("key", { base_url: base, ...o }).chat!.dispatch(request(`g-${LONE}`, [userMessage("hi")])),
    ],
    ["decide, system_one", (o) => systemOne("key", { base_url: base, ...o }).decider!.decide(decision)],
    ["decide, openai", (o) => openai("key", { base_url: base, ...o }).decider!.decide(decision)],
    ["decide, openrouter", (o) => openrouter("key", { base_url: base, ...o }).decider!.decide(decision)],
  ];

  it.each(operations)("%s: a limiter that refuses answers first", async (_name, call) => {
    received = 0;
    const refusing: Limiter = { acquire: () => Promise.reject(LlmClientError.rateLimited("limiter")) };
    const error = await errorOf(() => call({ limiter: refusing }));
    expect(error?.error).toEqual({ kind: "rate_limited", reason: "limiter" });
    expect(received).toBe(0);
  });

  it.each(operations)("%s: an admitted attempt fails as configuration, sends nothing", async (_name, call) => {
    received = 0;
    const released: AttemptOutcome[] = [];
    const admitting: Limiter = {
      acquire: () => Promise.resolve({ release: (outcome: AttemptOutcome) => released.push(outcome) }),
    };
    const error = await errorOf(() => call({ limiter: admitting }));
    expect(error?.kind).toBe("configuration");
    expect(received).toBe(0);
    expect(released).toHaveLength(1);
    expect(released[0]?.error?.kind).toBe("configuration");
  });
});

// A vendor's answer may hold a lone surrogate written as an escape in a tool call's input, which no
// UTF-8 text can carry: the answer is refused, never changed (spec §7).
describe("lone surrogates in a vendor's answer", () => {
  let server: Server;
  let base: string;
  let events = "";

  beforeAll(async () => {
    server = createServer((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end(events);
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });

  afterAll(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });

  async function streamError(provider: Provider): Promise<string | undefined> {
    try {
      await collectStream(await provider.chat!.dispatchStream(request("m", [userMessage("hi")])));
      return undefined;
    } catch (err) {
      return err instanceof LlmClientError ? err.kind : String(err);
    }
  }

  it("refuses a Gemini function call's arguments", async () => {
    const answer = {
      candidates: [
        {
          content: { role: "model", parts: [{ functionCall: { name: "t", args: { k: "x\\ud800" } } }] },
          finishReason: "STOP",
        },
      ],
      usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1 },
    };
    events = `data: ${JSON.stringify(answer).replace("x\\\\ud800", "x\\ud800")}\n\n`;
    expect(await streamError(gemini("key", { base_url: base }))).toBe("parse");
  });

  it("refuses an OpenAI computer call's actions", async () => {
    const item = { id: "cu_1", type: "computer_call", call_id: "call_1" };
    const done = { ...item, status: "completed", actions: [{ type: "type", text: "x\\ud800" }] };
    const event = (type: string, body: Record<string, unknown>) =>
      `event: ${type}\ndata: ${JSON.stringify({ type, ...body }).replace("x\\\\ud800", "x\\ud800")}\n\n`;
    events =
      event("response.output_item.added", { output_index: 0, item: { ...item, status: "in_progress" } }) +
      event("response.output_item.done", { output_index: 0, item: done }) +
      event("response.completed", {
        response: {
          id: "r",
          status: "completed",
          model: "m",
          output: [done],
          usage: { input_tokens: 1, output_tokens: 1 },
        },
      });
    expect(await streamError(openai("sk-test", { base_url: base }))).toBe("parse");
  });
});

import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  anthropic,
  azureOpenai,
  type AttemptOutcome,
  type ClientOptions,
  createRequest,
  gemini,
  type Limiter,
  LlmClientError,
  type LlmProvider,
  type Message,
  openai,
  openaiCompatible,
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
    expect(await kindOf(() => provider.dispatch(req))).toBe("configuration");
    const firstChunk = async () => {
      for await (const chunk of await provider.dispatchStream(req)) {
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
    expect(await kindOf(() => provider.dispatch(req))).toBe("configuration");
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
    expect(await kindOf(() => vertexless.dispatch(request(`g-${LONE}`, [userMessage("hi")])))).toBe(
      "configuration",
    );
    const azure = azureOpenai(CLOSED, "dep", `2024-${LONE}`, "key");
    expect(await kindOf(() => azure.dispatch(request("m", [userMessage("hi")])))).toBe("configuration");
    expect(await kindOf(() => azure.listModels())).toBe("configuration");
  });

  it("sends well-formed text that only looks like an escape", async () => {
    const provider = openaiCompatible(CLOSED);
    for (const text of ["back\\ud800slash", "\\\\ud800", "pair 😀 😀"]) {
      const kind = await kindOf(() => provider.dispatch(request("m", [userMessage(text)])));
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

  async function listKind(provider: LlmProvider): Promise<string> {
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

  // Every operation of the attempt loop, each with one string that is not well-formed.
  const operations: ReadonlyArray<readonly [string, (options: ClientOptions) => Promise<unknown>]> = [
    ["dispatch", (o) => compat(o).dispatch(chat)],
    ["dispatch_stream", async (o) => first(await compat(o).dispatchStream(chat))],
    ["embed", (o) => compat(o).embedder!.embed({ model: "m", inputs: ["ok", LONE] })],
    ["generate_image", (o) => compat(o).imageGenerator!.generateImage({ model: "m", prompt: LONE })],
    [
      "generate_image, an edit",
      (o) => compat(o).imageGenerator!.generateImage({ model: "m", prompt: LONE, images: [PNG] }),
    ],
    ["transcribe", (o) => compat(o).transcriber!.transcribe({ model: "m", audio: WAV, prompt: LONE })],
    ["generate_speech", (o) => compat(o).speechGenerator!.generateSpeech(speech)],
    ["generate_speech_stream", async (o) => first(await compat(o).speechGenerator!.generateSpeechStream(speech))],
    ["dispatch, JSON inside a string", (o) => compat(o).dispatch(replay)],
    [
      "dispatch, the model in the URL",
      (o) => gemini("key", { base_url: base, ...o }).dispatch(request(`g-${LONE}`, [userMessage("hi")])),
    ],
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

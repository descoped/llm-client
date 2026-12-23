import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { describe, expect, it } from "vitest";
import {
  anthropic,
  type Citation,
  createRequest,
  type ImageRequest,
  LlmClientError,
  type LlmRequest,
  type MediaBlock,
  type Message,
  openaiCompatible,
  openrouter,
  preflightCheck,
  type Provider,
  RecordingProvider,
  requestDigest,
  type Sampling,
  toolResultBlock,
  userMessage,
} from "../src/index.js";

/** The pre-flight of the provider's chat. */
function preflightFor(provider: Provider, request: LlmRequest, streaming: boolean): void {
  preflightCheck(provider.chat!, provider.kind(), provider.authMode(), request, streaming);
}

// A non-finite sampling value is refused pre-flight (spec §2.5 step 6): JSON cannot carry it, and
// JSON.stringify would otherwise send it as null.
describe("pre-flight sampling values", () => {
  const providers = [
    ["openai_compatible", openaiCompatible("http://127.0.0.1:1")],
    ["openrouter", openrouter("sk-or-preflight-test")],
  ] as const;
  const invalid: Sampling[] = [
    { temperature: Number.NaN },
    { temperature: Number.POSITIVE_INFINITY },
    { top_p: Number.NEGATIVE_INFINITY },
    { top_p: Number.NaN },
  ];

  it.each(providers)("%s refuses a non-finite temperature or top_p as configuration", (_, provider) => {
    for (const sampling of invalid) {
      const request = createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16, sampling });
      let caught: unknown;
      try {
        preflightFor(provider, request, false);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(LlmClientError);
      expect((caught as LlmClientError).kind).toBe("configuration");
    }
    const ok = createRequest({
      model: "m",
      messages: [userMessage("hi")],
      max_tokens: 16,
      sampling: { temperature: 0.7, top_p: 1 },
    });
    expect(() => preflightFor(provider, ok, false)).not.toThrow();
  });
});

// The types keep other blocks out of `media`; a JavaScript caller can still put one there.
it("refuses a text block in the media of a tool result as configuration", () => {
  const media = [{ kind: "text", text: "more" }] as unknown as MediaBlock[];
  const request: LlmRequest = {
    ...createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16 }),
    messages: [{ role: "user", content: [toolResultBlock("c1", "ok", false, media)] }],
  };
  let caught: unknown;
  try {
    preflightFor(anthropic("sk-ant-preflight-test"), request, false);
  } catch (err) {
    caught = err;
  }
  expect((caught as LlmClientError).kind).toBe("configuration");
});

// An MCP server's URL is checked as spec §2.5 step 9 says: `https://` in any ASCII case, a
// non-empty authority up to the first `/`, `?` or `#`, and no whitespace or control character.
describe("pre-flight MCP server URL", () => {
  const provider = anthropic("sk-ant-preflight-test");
  const check = (url: string): void =>
    preflightFor(
      provider,
      createRequest({
        model: "m",
        messages: [userMessage("hi")],
        max_tokens: 16,
        provider_tools: [{ kind: "mcp", servers: [{ name: "docs", url }] }],
      }),
      false,
    );

  it.each(["https://mcp.example.com/mcp", "HTTPS://mcp.example.com", "hTtPs://h?x#y"])(
    "takes %s",
    (url) => {
      expect(() => check(url)).not.toThrow();
    },
  );

  it.each([
    "http://mcp.example.com/mcp",
    "https:///mcp",
    "https://?q",
    "https://#f",
    "https:/mcp.example.com",
    "mcp.example.com/mcp",
    "https://mcp.example.com/a b",
    "https://mcp.example.com/\u00a0",
    "https://mcp.example.com/\u0007",
    "http\u017f://mcp.example.com",
  ])("refuses %j as configuration", (url) => {
    let caught: unknown;
    try {
      check(url);
    } catch (err) {
      caught = err;
    }
    expect((caught as LlmClientError).kind).toBe("configuration");
  });
});

// The integers of a request are bounded alike in every language (spec §2.4), also when code sets them;
// the shared cases read them from JSON.
describe("pre-flight counts", () => {
  const BOUND = 2_147_483_647;
  // Anthropic has every counted option of the provider tools, and no top_k.
  const counts: ReadonlyArray<readonly [string, (n: number) => Partial<LlmRequest>]> = [
    ["max_tokens", (max_tokens) => ({ max_tokens })],
    ["top_k", (top_k) => ({ sampling: { top_k } })],
    ["web_search.max_uses", (max_uses) => ({ provider_tools: [{ kind: "web_search", max_uses }] })],
    ["web_fetch.max_uses", (max_uses) => ({ provider_tools: [{ kind: "web_fetch", max_uses }] })],
    [
      "web_fetch.max_content_tokens",
      (max_content_tokens) => ({ provider_tools: [{ kind: "web_fetch", max_content_tokens }] }),
    ],
  ];

  it.each(counts)("%s is an integer from 0 to the bound", (name, fields) => {
    const provider = name === "top_k" ? openrouter("sk-or-preflight-test") : anthropic("sk-ant-preflight-test");
    const check = (n: number) => () =>
      preflightFor(
        provider,
        createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16, ...fields(n) }),
        false,
      );
    expect(check(BOUND)).not.toThrow();
    for (const n of [BOUND + 1, -1, 1.5, Number.NaN]) {
      expect(check(n), String(n)).toThrow(LlmClientError);
    }
  });
});

it("an integer of a citation, an embedding or an image outside its range is refused", async () => {
  const COUNT = 2_147_483_647;
  const INTEGER = Number.MAX_SAFE_INTEGER;
  // Nothing listens there, so a request that passes the checks ends in a transport error.
  using provider = openaiCompatible("http://127.0.0.1:1");
  const cited = async (citation: Citation): Promise<void> => {
    const answer: Message = { role: "assistant", content: [{ kind: "text", text: "hi", citations: [citation] }] };
    preflightFor(
      provider,
      createRequest({ model: "m", messages: [userMessage("hi"), answer], max_tokens: 16 }),
      false,
    );
  };
  const image = (fields: Partial<ImageRequest>): Promise<unknown> =>
    provider.imageGenerator!.generateImage({ model: "m", prompt: "a circle", ...fields });
  const calls: ReadonlyArray<readonly [string, number, (n: number) => Promise<unknown>]> = [
    ["page", INTEGER, (page) => cited({ page })],
    ["start", INTEGER, (start) => cited({ start })],
    ["end", INTEGER, (end) => cited({ end })],
    ["dimensions", COUNT, (dimensions) => provider.embedder!.embed({ model: "m", inputs: ["hi"], dimensions })],
    ["count", COUNT, (count) => image({ count })],
    ["width", COUNT, (width) => image({ size: { width, height: 1 } })],
    ["height", COUNT, (height) => image({ size: { width: 1, height } })],
    ["seed", INTEGER, (seed) => image({ seed })],
  ];
  for (const [name, bound, call] of calls) {
    const refused = (n: number): Promise<boolean> =>
      call(n).then(
        () => false,
        (err: unknown) => (err as LlmClientError).kind === "configuration",
      );
    expect(await refused(bound), name).toBe(false);
    for (const n of [bound + 1, 1e30, -1, 1.5, Number.NaN]) {
      expect(await refused(n), `${name} ${n}`).toBe(true);
    }
  }
});

// The digest of such a request cannot be written: the recorder leaves the refusal to the provider it wraps.
it("refuses through a recorder what the provider refuses, with the same error", async () => {
  using recorder = new RecordingProvider(openaiCompatible("http://127.0.0.1:1"));
  const request = { model: "m", messages: [userMessage("hi")], max_tokens: 16 };
  const lone = [userMessage("a\ud800b")];
  for (const refused of [{ sampling: { temperature: Number.NaN } }, { messages: lone }]) {
    expect(() => requestDigest(createRequest({ ...request, ...refused }))).toThrow("internal");
    const call = recorder.chat!.dispatch(createRequest({ ...request, ...refused }));
    await expect(call).rejects.toMatchObject({ kind: "configuration" });
    const cancelled = recorder.chat!.dispatch(
      createRequest({ ...request, ...refused }),
      AbortSignal.abort(),
    );
    await expect(cancelled).rejects.toMatchObject({ kind: "cancelled" });
  }
});

it("records the digest of the request as it was when the call began", async () => {
  const messages = [userMessage("hi")];
  const request = createRequest({ model: "m", messages, max_tokens: 16, provider_options: { seed: 1 } });
  const digest = requestDigest(request);
  const server = createServer((_, res) => {
    messages.push(userMessage("the next question"));
    (request as { messages: unknown }).messages = messages;
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        model: "m",
        choices: [{ message: { role: "assistant", content: "pong" }, finish_reason: "stop" }],
      }),
    );
  });
  await new Promise<void>((listening) => server.listen(0, "127.0.0.1", listening));
  try {
    using recorder = new RecordingProvider(
      openaiCompatible(`http://127.0.0.1:${(server.address() as AddressInfo).port}`),
    );
    await recorder.chat!.dispatch(request);
    expect(requestDigest(request)).not.toBe(digest);
    expect(recorder.toCassette("s").entries.map((entry) => entry.request_digest)).toEqual([digest]);
  } finally {
    server.close();
    server.closeAllConnections();
  }
});

it("names the refused key of provider_options, never its value (spec §7)", async () => {
  using provider = openaiCompatible("http://127.0.0.1:1");
  const provider_options = { messages: [{ content: "s3cret" }] };
  const request = createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16, provider_options });
  const error: unknown = await provider.chat!.dispatch(request).catch((err: unknown) => err);
  expect(error).toMatchObject({ error: { kind: "configuration", message: expect.stringContaining("messages") } });
  expect(String(error)).not.toContain("s3cret");
});

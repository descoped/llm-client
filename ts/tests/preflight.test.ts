import { describe, expect, it } from "vitest";
import {
  anthropic,
  createRequest,
  LlmClientError,
  type LlmRequest,
  type MediaBlock,
  openaiCompatible,
  preflightCheck,
  type Provider,
  type Sampling,
  toolResultBlock,
  userMessage,
} from "../src/index.js";

/** The pre-flight of the provider's chat. */
function preflightFor(provider: Provider, request: LlmRequest, streaming: boolean): void {
  preflightCheck(provider.chat!, provider.kind(), provider.authMode(), request, streaming);
}

// A non-finite sampling value is refused pre-flight (spec §2.5 step 7): JSON cannot carry it, and
// JSON.stringify would otherwise send it as null.
describe("pre-flight sampling values", () => {
  const providers = [
    ["openai_compatible", openaiCompatible("http://127.0.0.1:1")],
    ["anthropic", anthropic("sk-ant-preflight-test")],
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

// An MCP server's URL is checked as spec §2.5 step 10 says: `https://` in any ASCII case, a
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

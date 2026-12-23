import { describe, expect, it } from "vitest";
import { createRequest, LlmClientError, openaiCompatible, ProviderCredential, ProviderProfile } from "../src/index.js";

// Error text must never echo caller-supplied URLs or identifiers (`user:password@` userinfo, a key pasted into a
// reference field).
const CANARY = "pw-canary-4711";

function text(fn: () => unknown): string {
  try {
    fn();
  } catch (err) {
    return `${String(err)} ${JSON.stringify(err)} ${err instanceof Error ? err.message : ""}`;
  }
  throw new Error("expected the call to throw");
}

describe("error text never echoes caller input", () => {
  it.each([
    `https://user:${CANARY}@host:99999`,
    `https://user:${CANARY}@`,
    `https://user:${CANARY}@exa mple.com`,
  ])("malformed base_url %#", (raw) => {
    const out = text(() =>
      ProviderProfile.create({
        id: "p",
        kind: "openai_compatible",
        base_url: raw,
      }),
    );
    expect(out).not.toContain(CANARY);
  });

  it("invalid identifiers are not echoed", () => {
    const bad = `sk-${CANARY} `;
    expect(text(() => ProviderProfile.create({ id: bad, kind: "openai" }))).not.toContain(CANARY);
  });

  it.each([`sk-${CANARY} `, ` sk-${CANARY}`])("a header secret with an edge space is refused: %#", (key) => {
    expect(text(() => ProviderCredential.apiKey(key))).not.toContain(CANARY);
  });
});

describe("the text of an error", () => {
  it("an error without a status prints no number", () => {
    const text = (status: number | undefined): string[] => [
      LlmClientError.status(status, "boom").message,
      LlmClientError.transient(status, "busy").message,
    ];
    expect(text(undefined)).toEqual(["upstream error: boom", "transient upstream error: busy"]);
    expect(text(503)).toEqual(["unexpected HTTP status 503: boom", "transient upstream error (503): busy"]);
  });
});

describe("transport failures", () => {
  it("do not echo the request URL", async () => {
    // Nothing listens on port 1.
    using provider = openaiCompatible("http://127.0.0.1:1");
    const err = await provider
      .chat!.dispatch(
        createRequest({
          model: "m",
          max_tokens: 16,
          messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        }),
      )
      .then(
        () => {
          throw new Error("expected the call to fail");
        },
        (e: unknown) => e,
      );
    const out = `${String(err)} ${JSON.stringify(err)} ${err instanceof Error ? err.message : ""}`;
    expect(out).not.toContain("/v1/chat/completions");
  });

  it("name the cause when every address of a host refuses", async () => {
    // localhost has two addresses here, so Node reports an AggregateError with an empty message.
    using provider = openaiCompatible("http://localhost:1");
    const err = await provider.listModels().then(
      () => {
        throw new Error("expected the call to fail");
      },
      (e: unknown) => e,
    );
    expect(String(err)).toContain("ECONNREFUSED");
  });
});

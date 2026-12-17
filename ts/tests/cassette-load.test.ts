import { describe, expect, it } from "vitest";
import { type LlmCassette, LlmClientError, ReplayProvider, createRequest, requestDigest } from "../src/index.js";

// A cassette is a JSON file that may be recorded in another language or edited by hand: loading it validates it
// strictly (spec §1.5, §6.4) and refuses anything outside the shape with `configuration`.
const request = createRequest({
  model: "m",
  messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
  max_tokens: 16,
});

function cassette(): Record<string, unknown> {
  return {
    scenario: "load",
    capabilities: ["basic_completion"],
    entries: [
      {
        request_digest: requestDigest(request),
        response: {
          content: [{ kind: "text", text: "ok" }],
          finish_reason: { kind: "end_turn" },
          usage: { input_tokens: 1, output_tokens: 1, cached_tokens: 0 },
          model_id: "m",
        },
      },
    ],
  };
}

function load(value: unknown): ReplayProvider {
  return ReplayProvider.fromCassette("openai", value as LlmCassette);
}

function entry(c: Record<string, unknown>): Record<string, unknown> {
  return (c["entries"] as Record<string, unknown>[])[0]!;
}

function response(c: Record<string, unknown>): Record<string, unknown> {
  return entry(c)["response"] as Record<string, unknown>;
}

describe("ReplayProvider.fromCassette", () => {
  it("replays a valid cassette loaded from JSON", async () => {
    const replayer = load(JSON.parse(JSON.stringify(cassette())));
    expect([...replayer.capabilities()]).toEqual(["basic_completion"]);
    const resp = await replayer.dispatch(request);
    expect(resp.content).toEqual([{ kind: "text", text: "ok" }]);
  });

  it.each<[string, (c: Record<string, unknown>) => unknown]>([
    ["not an object", () => null],
    ["unknown cassette key", (c) => ({ ...c, extra_top: 1 })],
    ["missing scenario", ({ scenario: _, ...rest }) => rest],
    ["missing entries", ({ entries: _, ...rest }) => rest],
    ["capabilities not an array", (c) => ({ ...c, capabilities: "basic_completion" })],
    ["capability outside the vocabulary", (c) => ({ ...c, capabilities: ["basic_completion", "bogus_cap"] })],
    [
      "unknown entry key",
      (c) => {
        entry(c)["unknown_entry_key"] = true;
        return c;
      },
    ],
    [
      "request_digest not a string",
      (c) => {
        entry(c)["request_digest"] = 7;
        return c;
      },
    ],
    [
      "unknown response key",
      (c) => {
        response(c)["surprise"] = true;
        return c;
      },
    ],
    [
      "finish_reason outside the vocabulary",
      (c) => {
        response(c)["finish_reason"] = { kind: "nonsense" };
        return c;
      },
    ],
    [
      "invalid usage",
      (c) => {
        response(c)["usage"] = { input_tokens: -5, output_tokens: "x", cached_tokens: 0 };
        return c;
      },
    ],
  ])("refuses a cassette with %s as configuration", (_name, mutate) => {
    let caught: unknown;
    try {
      load(mutate(cassette()));
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(LlmClientError);
    expect((caught as LlmClientError).kind).toBe("configuration");
  });

  it("does not share state with the cassette object it was loaded from", async () => {
    const source = cassette();
    const replayer = load(source);
    (response(source)["content"] as { text: string }[])[0]!.text = "changed";
    const resp = await replayer.dispatch(request);
    expect(resp.content).toEqual([{ kind: "text", text: "ok" }]);
  });
});

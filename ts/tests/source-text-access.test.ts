import { afterEach, describe, expect, it, vi } from "vitest";
import { LlmClientError, openai } from "../src/index.js";

// Its own file: the answer to the source text access check is kept per module instance.
describe("JSON.parse source text access", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("refuses to build a provider with configuration on a runtime without it", () => {
    const parse = JSON.parse;
    // A runtime that calls the reviver without the source text, as engines before it do.
    vi.spyOn(JSON, "parse").mockImplementation(
      (text: string, reviver?: (this: unknown, key: string, value: unknown) => unknown) =>
        reviver === undefined
          ? parse(text)
          : parse(text, function (this: unknown, key: string, value: unknown) {
              return reviver.call(this, key, value);
            }),
    );
    let caught: unknown;
    try {
      openai("sk-source-text-test");
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(LlmClientError);
    expect((caught as LlmClientError).kind).toBe("configuration");
    expect((caught as LlmClientError).message).toContain("source text access");
  });
});

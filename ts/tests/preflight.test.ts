import { describe, expect, it } from "vitest";
import {
  anthropic,
  createRequest,
  LlmClientError,
  openaiCompatible,
  preflightCheck,
  type Sampling,
  userMessage,
} from "../src/index.js";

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
        preflightCheck(provider, request, false);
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
    expect(() => preflightCheck(provider, ok, false)).not.toThrow();
  });
});

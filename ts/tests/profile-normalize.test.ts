import { describe, expect, it } from "vitest";
import { ProfileValidationError, ProviderProfile } from "../src/index.js";

// A long run of whitespace inside a deployment, or of `/` inside a base URL, once took time quadratic in its
// length: a regex that strips the end of a string backtracks over every inner run. Each is now found from the
// ends in one pass.
// Linear work on this length takes milliseconds and quadratic work takes seconds, so the budget holds on a slow runner.
const LONG_RUN = 100_000;
const BUDGET_MS = 1_000;

function azure(deployment: string, baseUrl = "https://example.openai.azure.com"): ProviderProfile {
  return ProviderProfile.create({
    id: "azure",
    kind: "openai_compatible",
    base_url: baseUrl,
    api_version: "2024-10-21",
    deployment,
  });
}

describe("profile normalization", () => {
  it("refuses a dot segment between Unicode White_Space as a deployment", () => {
    for (const deployment of ["\u3000..\u0085", " .\u00a0"]) {
      expect(() => azure(deployment)).toThrow(ProfileValidationError);
      try {
        azure(deployment);
      } catch (err) {
        expect((err as ProfileValidationError).error.kind).toBe("invalid_azure_config");
      }
    }
  });

  it("keeps a deployment whose dots are not the whole of it", () => {
    expect(azure(" ..a ").deployment).toBe(" ..a ");
  });

  it("drops every trailing slash of a base URL and keeps the inner ones", () => {
    expect(azure("dep", "https://example.com/a//b///").baseUrl).toBe("https://example.com/a//b");
  });

  it("validates a long inner run of whitespace or slashes in linear time", () => {
    const started = performance.now();
    expect(azure(`a${" ".repeat(LONG_RUN)}a`).deployment).toHaveLength(LONG_RUN + 2);
    const baseUrl = `https://example.com/${"/".repeat(LONG_RUN)}v1`;
    expect(azure("dep", baseUrl).baseUrl).toBe(baseUrl);
    expect(performance.now() - started).toBeLessThan(BUDGET_MS);
  });
});

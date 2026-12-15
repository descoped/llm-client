import { describe, expect, it } from "vitest";
import { LlmClientError, resolveClientOptions } from "../src/index.js";

// ClientOptions validation (spec §6.1): unusable options fail closed before any provider exists.
describe("resolveClientOptions", () => {
  it.each([
    { connectTimeoutMs: 0 },
    { unaryDeadlineMs: 0 },
    { awaitingResponseMs: -1 },
    { streamIdleMs: Number.POSITIVE_INFINITY },
    { streamIdleMs: Number.NaN },
    { retryBackoffBaseMs: -1 },
    { retryBackoffCeilingMs: -1 },
    { maxRetryAfterMs: -1 },
    { maxRateLimitRetries: -1 },
    { maxRateLimitRetries: 1.5 },
    { openrouterReferer: "" },
    { openrouterReferer: "   " },
    { openrouterTitle: "a\nb" },
    { openrouterTitle: "café" },
  ])("refuses %j", (options) => {
    expect(() => resolveClientOptions(options)).toThrow(LlmClientError);
  });

  it("accepts defaults and a zero backoff", () => {
    resolveClientOptions({});
    resolveClientOptions({
      retryBackoffBaseMs: 0,
      maxRateLimitRetries: 0,
      openrouterReferer: "https://example.test/app",
      openrouterTitle: "My App",
    });
  });
});

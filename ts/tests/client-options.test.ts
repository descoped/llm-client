import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  AnthropicProvider,
  GeminiProvider,
  LlmClientError,
  OpenAiChatProvider,
  OpenAiResponsesProvider,
  ProviderCredential,
  ProviderProfile,
  createProvider,
  resolveClientOptions,
} from "../src/index.js";

// Records every provider-owned copy of a credential, so a test can see whether it was wiped.
const clones = vi.hoisted(() => [] as ProviderCredential[]);
vi.mock("../src/credential.js", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/credential.js")>();
  return {
    ...actual,
    cloneCredential: (credential: ProviderCredential): ProviderCredential => {
      const copy = actual.cloneCredential(credential);
      clones.push(copy);
      return copy;
    },
  };
});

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

// Spec §6.5: only the provider factory attaches an observer; a concrete adapter refuses one.
describe("observer on a concrete adapter", () => {
  it("fails closed with configuration", () => {
    const profile = ProviderProfile.create({ id: "a", kind: "anthropic" });
    const observer = { onAttemptEnd() {}, onCallEnd() {} };
    let error: unknown;
    try {
      new AnthropicProvider(profile, ProviderCredential.apiKey("sk-test-key"), { observer });
    } catch (e) {
      error = e;
    }
    expect(error).toBeInstanceOf(LlmClientError);
    expect((error as LlmClientError).error.kind).toBe("configuration");
  });

  describe("leaves no unwiped copy of the secret", () => {
    beforeEach(() => {
      clones.length = 0;
    });
    const observer = { onAttemptEnd() {}, onCallEnd() {} };
    const compat = ProviderProfile.create({
      id: "c",
      kind: "openai_compatible",
      base_url: "https://example.com",
    });
    it.each([
      [
        "AnthropicProvider",
        (cred: ProviderCredential) =>
          new AnthropicProvider(ProviderProfile.create({ id: "a", kind: "anthropic" }), cred, {
            observer,
          }),
      ],
      [
        "GeminiProvider",
        (cred: ProviderCredential) =>
          new GeminiProvider(ProviderProfile.create({ id: "g", kind: "gemini" }), cred, {
            observer,
          }),
      ],
      [
        "OpenAiResponsesProvider",
        (cred: ProviderCredential) =>
          new OpenAiResponsesProvider(ProviderProfile.create({ id: "o", kind: "openai" }), cred, {
            observer,
          }),
      ],
      [
        "OpenAiChatProvider.newCompatible",
        (cred: ProviderCredential) => OpenAiChatProvider.newCompatible(compat, cred, { observer }),
      ],
      [
        "OpenAiChatProvider.newOpenRouter",
        (cred: ProviderCredential) =>
          OpenAiChatProvider.newOpenRouter(
            ProviderProfile.create({ id: "r", kind: "openrouter" }),
            cred,
            { observer },
          ),
      ],
    ])("%s", (_name, build) => {
      using cred = ProviderCredential.apiKey("sk-observer-refusal-canary");
      let error: unknown;
      try {
        build(cred);
      } catch (e) {
        error = e;
      }
      expect((error as LlmClientError).error.kind).toBe("configuration");
      expect(clones.every((copy) => copy.isClosed)).toBe(true);
    });

    it("records the copy a provider without an observer makes", () => {
      using cred = ProviderCredential.apiKey("sk-observer-refusal-canary");
      using _provider = new AnthropicProvider(
        ProviderProfile.create({ id: "a", kind: "anthropic" }),
        cred,
      );
      expect(clones.length).toBe(1);
    });
  });

  it("is accepted by createProvider", () => {
    const profile = ProviderProfile.create({ id: "a", kind: "anthropic" });
    const observer = { onAttemptEnd() {}, onCallEnd() {} };
    expect(() =>
      createProvider(profile, ProviderCredential.apiKey("sk-test-key"), { observer }),
    ).not.toThrow();
  });
});

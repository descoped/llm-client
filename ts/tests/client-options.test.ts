import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  AnthropicProvider,
  GeminiProvider,
  AimdLimiter,
  LlmClientError,
  NoRetry,
  OpenAiChatProvider,
  OpenAiResponsesProvider,
  ProviderCredential,
  ProviderProfile,
  RateLimitRetry,
  createProvider,
  resolveClientOptions,
  type ClientOptions,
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
    { retryPolicy: {} } as unknown as ClientOptions,
    { retryPolicy: null } as unknown as ClientOptions,
    { retryPolicy: { decide: () => ({ kind: "stop" }), onSuccess: 1 } } as unknown as ClientOptions,
    { limiter: { acquire: 1 } } as unknown as ClientOptions,
    // The four retry fields the retry policy replaced are unknown keys now.
    { maxRateLimitRetries: 0 } as unknown as ClientOptions,
    { retryBackoffBaseMs: 0 } as unknown as ClientOptions,
    { openrouterReferer: "" },
    { openrouterReferer: "   " },
    { openrouterTitle: "a\nb" },
    { openrouterTitle: "café" },
  ])("refuses %j", (options) => {
    expect(() => resolveClientOptions(options)).toThrow(LlmClientError);
  });

  it("accepts defaults, a retry policy and a limiter", () => {
    expect(resolveClientOptions({}).retryPolicy).toBeInstanceOf(RateLimitRetry);
    expect(resolveClientOptions({}).limiter).toBeUndefined();
    expect(resolveClientOptions({}).unaryDeadlineMs).toBe(600_000);
    const call = { operation: "dispatch", provider: "p", provider_kind: "openai", model: "m" } as const;
    expect(new AimdLimiter().snapshot(call).limit).toBe(64);
    const limiter = new AimdLimiter();
    const resolved = resolveClientOptions({
      retryPolicy: new NoRetry(),
      limiter,
      openrouterReferer: "https://example.test/app",
      openrouterTitle: "My App",
    });
    expect(resolved.retryPolicy).toBeInstanceOf(NoRetry);
    expect(resolved.limiter).toBe(limiter);
  });

  // Untyped code may pass anything; every adapter reads the override as a Set, so nothing else is taken.
  it.each([
    ["null", null],
    ["a plain array", ["streaming"]],
  ])("refuses a chatCapabilitiesOverride that is %s, on every kind of provider", (_name, value) => {
    const options = { chatCapabilitiesOverride: value } as unknown as ClientOptions;
    const kinds = ["openai", "openai_compatible", "gemini", "anthropic", "openrouter"] as const;
    for (const kind of [undefined, ...kinds]) {
      let error: unknown;
      try {
        if (kind === undefined) {
          resolveClientOptions(options);
        } else {
          const profile = ProviderProfile.create({
            id: "p",
            kind,
            ...(kind === "openai_compatible" ? { base_url: "http://127.0.0.1:1/v1" } : {}),
          });
          createProvider(profile, ProviderCredential.apiKey("sk-test-key"), options);
        }
      } catch (e) {
        error = e;
      }
      expect(error).toBeInstanceOf(LlmClientError);
      expect((error as LlmClientError).error.kind).toBe("configuration");
      expect((error as LlmClientError).message).toContain("chatCapabilitiesOverride");
    }
  });

  it("takes a Set as chatCapabilitiesOverride", () => {
    const capabilities = new Set(["streaming"] as const);
    expect(resolveClientOptions({ chatCapabilitiesOverride: capabilities }).chatCapabilitiesOverride).toBe(
      capabilities,
    );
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
      expect(clones).toHaveLength(1);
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

// What the chat of each kind advertises when the caller says nothing (spec §2.5).
it.each([
  [
    "openai",
    "api_key",
    [
      "prompt_caching",
      "web_search",
      "code_execution",
      "file_search",
      "mcp",
      "tool_search",
      "computer_use",
      "later_system_message",
    ],
  ],
  ["openai_compatible", "api_key", ["later_system_message"]],
  [
    "gemini",
    "api_key",
    [
      "prompt_caching",
      "web_search",
      "web_fetch",
      "code_execution",
      "file_search",
      "mcp",
      "computer_use",
    ],
  ],
  ["gemini", "gcp_adc", ["prompt_caching", "web_search", "web_fetch", "code_execution", "file_search", "computer_use"]],
  [
    "anthropic",
    "api_key",
    [
      "prompt_caching",
      "web_search",
      "web_fetch",
      "code_execution",
      "mcp",
      "tool_search",
      "computer_use",
      "later_system_message",
    ],
  ],
  ["openrouter", "api_key", ["web_search", "web_fetch", "later_system_message"]],
] as const)("%s advertises its own capabilities", (kind, auth, more) => {
  const base_url = kind === "openai_compatible" ? { base_url: "http://127.0.0.1:1" } : {};
  using credential =
    auth === "gcp_adc" ? ProviderCredential.gcpAdc("project", "global", "token") : ProviderCredential.apiKey("k");
  using provider = createProvider(ProviderProfile.create({ id: "p", kind, ...base_url }), credential);
  const every = ["streaming", "tool_use", "structured_outputs", "multiple_opening_system_messages"];
  expect([...provider.chat!.capabilities()].sort()).toEqual([...every, ...more].sort());
});

// The refusal of a plain http:// address names the address as the caller wrote it (spec §2.3).
it("names an insecure base_url in its error", () => {
  const base_url = "http://Models.example.com/v1/";
  expect(() => ProviderProfile.create({ id: "p", kind: "openai_compatible", base_url })).toThrow(
    expect.objectContaining({ error: { kind: "insecure_base_url", url: base_url } }),
  );
});

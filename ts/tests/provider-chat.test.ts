// A provider gives out its chat (spec §2.5): every adapter has one, a provider that wraps another gives out
// exactly what the inner one does, and `chatCapabilitiesOverride` changes only what the chat advertises.
import { describe, expect, it } from "vitest";
import {
  ALL_CHAT_CAPABILITIES,
  createProvider,
  ProviderCredential,
  ProviderProfile,
  RecordingProvider,
  type CallEndEvent,
  type Provider,
  type ProviderKind,
} from "../src/index.js";

const KINDS: readonly ProviderKind[] = [
  "openai",
  "openai_compatible",
  "openrouter",
  "gemini",
  "anthropic",
];

function build(kind: ProviderKind, options: Parameters<typeof createProvider>[2] = {}): Provider {
  const profile = ProviderProfile.create({
    id: `${kind}-chat`,
    kind,
    ...(kind === "openai_compatible" ? { base_url: "http://127.0.0.1:1" } : {}),
  });
  using credential = ProviderCredential.apiKey("sk-chat-test");
  return createProvider(profile, credential, options);
}

/** A caller's own provider that gives out no call interface. */
const bare: Provider = {
  name: () => "bare",
  kind: () => "openai",
  authMode: () => "unspecified",
  listModels: async () => [],
  close: () => {},
  [Symbol.dispose]: () => {},
};

describe("Provider.chat", () => {
  it.each(KINDS)("is given out by the %s adapter, also with an observer", (kind) => {
    const observer = { onAttemptEnd: () => {}, onCallEnd: (_: CallEndEvent) => {} };
    for (const provider of [build(kind), build(kind, { observer })]) {
      const chat = provider.chat;
      expect(chat).toBeDefined();
      expect(chat?.minOutputTokens()).toBe(kind === "openai" ? 16 : 1);
      expect(chat?.capabilities().has("streaming")).toBe(true);
      provider.close();
    }
  });

  it.each(KINDS)("on %s advertises no capability under an empty override", (kind) => {
    using provider = build(kind, { chatCapabilitiesOverride: new Set() });
    expect([...(provider.chat?.capabilities() ?? ALL_CHAT_CAPABILITIES)]).toEqual([]);
  });

  it("of a RecordingProvider wraps the inner chat and records its capabilities", () => {
    using recorder = new RecordingProvider(build("anthropic"));
    expect(recorder.chat?.minOutputTokens()).toBe(1);
    expect(recorder.toCassette("caps").capabilities).toEqual(
      [...(recorder.chat?.capabilities() ?? [])].sort(),
    );
  });

  it("is absent on a RecordingProvider whose inner provider has none", () => {
    const recorder = new RecordingProvider(bare);
    expect(recorder.chat).toBeUndefined();
    expect(recorder.embedder).toBeUndefined();
    expect(recorder.toCassette("none")).toEqual({ scenario: "none", capabilities: [], entries: [] });
  });
});

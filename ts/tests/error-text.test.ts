import { describe, expect, it } from "vitest";
import { CredentialRef, ProviderCredential, ProviderProfile } from "../src/index.js";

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
        credential_ref: "key",
      }),
    );
    expect(out).not.toContain(CANARY);
  });

  it("invalid identifiers are not echoed", () => {
    const bad = `sk-${CANARY} `;
    expect(text(() => ProviderProfile.create({ id: bad, kind: "openai" }))).not.toContain(CANARY);
    expect(text(() => CredentialRef.create(bad))).not.toContain(CANARY);
  });

  it.each([`sk-${CANARY} `, ` sk-${CANARY}`])("a header secret with an edge space is refused: %#", (key) => {
    expect(text(() => ProviderCredential.apiKey(key))).not.toContain(CANARY);
  });
});

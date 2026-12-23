// JSON that is nested deeper than the stack goes: `configuration` in a request, `parse` in an answer, never a
// `RangeError` (spec §2.6). How deep that is depends on the runtime, so the TCK has no case.
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { expect, it } from "vitest";
import {
  createProvider,
  createRequest,
  isStrictConformant,
  type JsonObject,
  type JsonValue,
  LlmClientError,
  type LlmRequest,
  type LlmRequestInput,
  ProviderCredential,
  ProviderProfile,
  type ProviderKind,
  requestDigest,
  userMessage,
} from "../src/index.js";
import { answerInString } from "../src/adapters/shared.js";

const LEVELS = 100_000;

function nested(wrap: (inner: JsonValue) => JsonValue): JsonObject {
  let value: JsonValue = {};
  for (let i = 0; i < LEVELS; i++) {
    value = wrap(value);
  }
  return { a: value };
}

const DEEP = nested((a) => ({ a }));
const DEEP_SCHEMA: JsonObject = {
  type: "object",
  properties: nested((items) => ({ type: "array", items })),
  required: ["a"],
  additionalProperties: false,
};

const kindOf = (err: unknown): string => (err instanceof LlmClientError ? err.kind : String(err));

function caught(call: () => unknown): string {
  try {
    call();
    return "ok";
  } catch (err) {
    return kindOf(err);
  }
}

const REQUESTS: ReadonlyArray<readonly [string, () => LlmRequest]> = [
  ["a tool's input_schema", () => requestWith({ tools: [{ name: "f", description: "", input_schema: DEEP_SCHEMA }] })],
  [
    "a call's input",
    () =>
      requestWith({
        messages: [
          { role: "assistant", content: [{ kind: "tool_use", id: "c", name: "f", input: DEEP }] },
          { role: "user", content: [{ kind: "tool_result", tool_use_id: "c", output: "", is_error: false }] },
        ],
      }),
  ],
  ["provider_options", () => requestWith({ provider_options: DEEP })],
];

function requestWith(fields: Partial<LlmRequestInput>): LlmRequest {
  return createRequest({ model: "m", max_tokens: 16, messages: [userMessage("a")], ...fields });
}

const KINDS: readonly ProviderKind[] = ["openai", "openai_compatible", "gemini", "anthropic", "openrouter"];

it.each(REQUESTS)("%s that is nested too deeply is configuration, or is sent", async (_name, build) => {
  for (const kind of KINDS) {
    const profile = ProviderProfile.create({ id: "p", kind, base_url: "http://127.0.0.1:1" });
    using credential = ProviderCredential.apiKey("sk-test");
    using provider = createProvider(profile, credential);
    const call = async (): Promise<unknown> => provider.chat!.dispatch(build());
    // What the runtime can still encode goes out, here to a port where nothing listens.
    expect(["configuration", "http"], kind).toContain(await call().then(() => "ok", kindOf));
  }
});

it("the public walks of nested JSON are configuration too", () => {
  expect(caught(() => isStrictConformant(DEEP_SCHEMA))).toBe("configuration");
  expect(caught(() => requestDigest(REQUESTS[1]![1]()))).toBe("configuration");
});

it("JSON of an answer that is nested too deeply is parse", async () => {
  expect(caught(() => answerInString(DEEP))).toBe("parse");
  const open = '{"a":'.repeat(LEVELS);
  const server = createServer((_req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(`{"error":${open}1${"}".repeat(LEVELS)}}`);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const base_url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    for (const kind of KINDS) {
      using credential = ProviderCredential.apiKey("sk-test");
      using provider = createProvider(ProviderProfile.create({ id: "p", kind, base_url }), credential);
      expect(await provider.chat!.dispatch(requestWith({})).then(() => "ok", kindOf), kind).toBe("parse");
    }
  } finally {
    server.close();
  }
});

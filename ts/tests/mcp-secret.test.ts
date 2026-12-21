// An MCP server's `authorization` is a secret inside a request (spec §1.6, §2.4): it formats
// redacted, the JSON form leaves it out, and so the `request_digest` does not hold it. A closed
// one is refused pre-flight (§2.5, step 10). The TCK pins the same in
// `vectors/cassette/jcs-mcp-request-with-authorization` and
// `wire/preflight/err-mcp-authorization-closed`.
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { inspect } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  anthropic,
  createRequest,
  gemini,
  LlmClientError,
  type Provider,
  type LlmRequest,
  openai,
  preflightCheck,
  ProviderCredential,
  requestDigest,
  requestToJson,
  userMessage,
} from "../src/index.js";

/** The pre-flight of the provider's chat. */
function preflightFor(provider: Provider, request: LlmRequest, streaming: boolean): void {
  preflightCheck(provider.chat!, provider.kind(), provider.authMode(), request, streaming);
}

const TOKEN = "mcp-secret-token-0451";

function request(authorization?: ProviderCredential): LlmRequest {
  return createRequest({
    model: "claude-haiku-5-5",
    messages: [userMessage("Hi")],
    max_tokens: 64,
    provider_tools: [
      {
        kind: "mcp",
        servers: [
          {
            name: "docs",
            url: "https://mcp.example.com/mcp",
            ...(authorization !== undefined ? { authorization } : {}),
          },
        ],
      },
    ],
  });
}

describe("an MCP server's authorization", () => {
  it("formats as <redacted:oauth_bearer> and never shows the token", () => {
    const token = ProviderCredential.oauthBearer(TOKEN);
    const req = request(token);
    for (const shown of [inspect(req, { depth: null }), JSON.stringify(req), String(token)]) {
      expect(shown).not.toContain(TOKEN);
      expect(shown).toContain("<redacted:oauth_bearer>");
    }
  });

  it("is left out of the JSON form of the request", () => {
    const json = JSON.stringify(requestToJson(request(ProviderCredential.oauthBearer(TOKEN))));
    expect(json).not.toContain(TOKEN);
    expect(json).not.toContain("authorization");
  });

  it("does not change the request digest", () => {
    expect(requestDigest(request(ProviderCredential.oauthBearer(TOKEN)))).toBe(
      requestDigest(request()),
    );
  });

  it("refuses a value that is not a credential, pre-flight as configuration", () => {
    const forged = { kind: "oauth_bearer", isClosed: false } as unknown as ProviderCredential;
    let caught: unknown;
    try {
      preflightFor(anthropic("sk-ant-mcp-test"), request(forged), false);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(LlmClientError);
    expect((caught as LlmClientError).kind).toBe("configuration");
  });

  describe("closed by the caller", () => {
    let server: Server;
    let requests = 0;
    let baseUrl = "";

    beforeAll(async () => {
      server = createServer((_req, res) => {
        requests += 1;
        res.writeHead(500).end();
      });
      await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
      baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    });

    afterAll(async () => {
      await new Promise<void>((done) => server.close(() => done()));
    });

    const providers: readonly (readonly [string, () => Provider])[] = [
      ["anthropic", () => anthropic("sk-ant-mcp-test", { base_url: baseUrl })],
      ["openai", () => openai("sk-mcp-test", { base_url: baseUrl })],
      ["gemini", () => gemini("AIza-mcp-test", { base_url: baseUrl })],
    ];

    it.each(providers)("is refused pre-flight on %s as configuration, with no HTTP call", async (_, make) => {
      const provider = make();
      const token = ProviderCredential.oauthBearer(TOKEN);
      token.close();
      for (const call of [
        () => provider.chat!.dispatch(request(token)),
        () => provider.chat!.dispatchStream(request(token)),
      ]) {
        const caught: unknown = await call().then(
          () => undefined,
          (err: unknown) => err,
        );
        expect(caught).toBeInstanceOf(LlmClientError);
        expect((caught as LlmClientError).kind).toBe("configuration");
        expect((caught as LlmClientError).message).not.toContain(TOKEN);
      }
      expect(requests).toBe(0);
      provider.close();
    });
  });
});

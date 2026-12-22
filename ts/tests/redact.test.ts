// A credential the vendor repeats in its error text is replaced before anything sees the error (spec §2.6). The TCK
// has the api key cases, `wire/openai-chat/err-*repeats-the-key`; here are the parts it does not reach.
import { createServer, type RequestListener } from "node:http";
import type { AddressInfo } from "node:net";
import { describe, expect, it } from "vitest";
import {
  anthropic,
  collectStream,
  createRequest,
  gemini,
  LlmClientError,
  NoRetry,
  openaiCompatible,
  ProviderCredential,
  responseParseJson,
  StreamAggregator,
  userMessage,
  type AttemptOutcome,
  type LlmProviderError,
  type LlmRequest,
  type LlmResponse,
  type RetryContext,
} from "../src/index.js";
import { Secrets } from "../src/redact.js";

const KEY = "local-key-0451";
const TOKEN = "mcp-token-0451";
const REQUEST = createRequest({ model: "m", max_tokens: 16, messages: [userMessage("ping")] });

function mcpRequest(authorization: ProviderCredential): LlmRequest {
  return createRequest({
    ...REQUEST,
    provider_tools: [
      { kind: "mcp", servers: [{ name: "docs", url: "https://mcp.example.com/mcp", authorization }] },
    ],
  });
}

/** Runs `use` against a loopback server that answers with `handler`. */
async function withServer(handler: RequestListener, use: (baseUrl: string) => Promise<void>): Promise<void> {
  const server = createServer((req, res) => {
    req.resume();
    req.on("end", () => handler(req, res));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  try {
    await use(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
  } finally {
    server.closeAllConnections();
    await new Promise<void>((done) => server.close(() => done()));
  }
}

function answer(status: number, body: string): RequestListener {
  return (_req, res) => void res.writeHead(status, { "content-type": "application/json" }).end(body);
}

async function failure(call: Promise<unknown>): Promise<LlmClientError> {
  const err: unknown = await call.then(
    () => undefined,
    (e: unknown) => e,
  );
  if (!(err instanceof LlmClientError)) {
    throw new Error(`expected an LlmClientError, got ${String(err)}`);
  }
  return err;
}

/** Everything an error shows: its fields, message, stack and cause. */
function shown(err: LlmClientError): string {
  return `${JSON.stringify(err.error)} ${err.message} ${err.stack} ${String(err.cause)}`;
}

describe("Secrets", () => {
  it("replaces the longer secret first and never searches a replacement", () => {
    using key = ProviderCredential.apiKey("api");
    using token = ProviderCredential.oauthBearer("api-token");
    const secrets = new Secrets([key, token]);
    expect(secrets.clean(LlmClientError.http("api-token, api; café \ud800")).error).toEqual({
      kind: "http",
      detail: "<redacted:oauth_bearer>, <redacted:api_key>; café \ud800",
    });
  });

  it("cleans the text of every kind that has one, and gives back an error without a secret", () => {
    using key = ProviderCredential.apiKey(KEY);
    const secrets = new Secrets([key]);
    const text = `bad ${KEY}`;
    for (const error of [
      LlmClientError.configuration(text),
      LlmClientError.transient(500, text),
      LlmClientError.status(400, text),
      LlmClientError.parse(text),
      LlmClientError.http(text),
      LlmClientError.internal(text),
    ]) {
      const cleaned = secrets.clean(error);
      expect(cleaned.kind).toBe(error.kind);
      expect(cleaned.message).toContain("bad <redacted:api_key>");
      expect(shown(cleaned)).not.toContain(KEY);
    }
    const other = LlmClientError.parse("no secret");
    expect(secrets.clean(other)).toBe(other);
  });

  it("keeps its own copy: a credential closed later is still replaced, until the copy is wiped", () => {
    const key = ProviderCredential.apiKey(KEY);
    const secrets = new Secrets([key]);
    key.close();
    expect(secrets.clean(LlmClientError.parse(KEY)).message).toBe("parse error: <redacted:api_key>");
    secrets.wipe();
    expect(secrets.clean(LlmClientError.parse(KEY)).message).toBe(`parse error: ${KEY}`);
  });

  it("has nothing for a closed credential or a gcp_adc without a token", () => {
    const closed = ProviderCredential.apiKey(KEY);
    closed.close();
    const secrets = new Secrets([closed, ProviderCredential.gcpAdc("project", "global")]);
    const error = LlmClientError.parse("text");
    expect(secrets.clean(error)).toBe(error);
  });
});

describe("a credential the vendor repeats", () => {
  it.each(["unary", "stream"])("an MCP server's token, closed while the call is out (%s)", async (mode) => {
    const token = ProviderCredential.oauthBearer(TOKEN);
    const body = JSON.stringify({ error: { type: "invalid_request_error", message: `${TOKEN} and ${KEY}` } });
    await withServer(
      (req, res) => {
        token.close();
        answer(400, body)(req, res);
      },
      async (base_url) => {
        using provider = anthropic(KEY, { base_url });
        const request = mcpRequest(token);
        const err = await failure(
          mode === "unary" ? provider.chat!.dispatch(request) : provider.chat!.dispatchStream(request),
        );
        expect(err.error).toEqual({
          kind: "status",
          status: 400,
          message: "invalid_request_error: <redacted:oauth_bearer> and <redacted:api_key>",
        });
        expect(shown(err)).not.toContain(TOKEN);
      },
    );
  });

  it("in an error event after the provider was closed", async () => {
    let sendError = (): void => {};
    await withServer(
      (_req, res) => {
        res.writeHead(200, { "content-type": "text/event-stream" }).flushHeaders();
        sendError = () => res.end(`data: {"error":{"message":"refused ${KEY}","code":401}}\n\n`);
      },
      async (baseUrl) => {
        const outcomes: AttemptOutcome[] = [];
        const provider = openaiCompatible(baseUrl, KEY, {
          limiter: { acquire: async () => ({ release: (outcome) => void outcomes.push(outcome) }) },
        });
        const stream = await provider.chat!.dispatchStream(REQUEST);
        provider.close();
        sendError();
        const err = await failure(collectStream(stream));
        expect(err.error).toEqual({ kind: "status", status: 401, message: "refused <redacted:api_key>" });
        expect(shown(err)).not.toContain(KEY);
        expect(outcomes.map((outcome) => outcome.error)).toEqual([err.error]);
      },
    );
  });

  it("before the limiter's permit is released and the retry policy decides", async () => {
    const seen: (LlmProviderError | undefined)[] = [];
    await withServer(answer(500, `{"error":{"message":"sent ${KEY}"}}`), async (baseUrl) => {
      using provider = openaiCompatible(baseUrl, KEY, {
        limiter: { acquire: async () => ({ release: ({ error }) => void seen.push(error) }) },
        retryPolicy: {
          decide: ({ error }: RetryContext) => {
            seen.push(error);
            return { kind: "stop" };
          },
        },
      });
      const { error } = await failure(provider.chat!.dispatch(REQUEST));
      expect(error).toEqual({ kind: "transient", status: 500, detail: "sent <redacted:api_key>" });
      expect(seen).toEqual([error, error]);
    });
  });

  it("in an error inside a 2xx body", async () => {
    const outcomes: AttemptOutcome[] = [];
    await withServer(answer(200, `{"error":{"code":400,"message":"sent ${KEY}"}}`), async (baseUrl) => {
      using provider = openaiCompatible(baseUrl, KEY, {
        limiter: { acquire: async () => ({ release: (outcome) => void outcomes.push(outcome) }) },
      });
      const { error } = await failure(provider.chat!.dispatch(REQUEST));
      expect(error).toEqual({ kind: "status", status: 400, message: "sent <redacted:api_key>" });
      expect(outcomes.map((outcome) => outcome.error)).toEqual([error]);
    });
  });

  it("in a 2xx answer that a speech stream refuses", async () => {
    await withServer(answer(200, `{"error":{"code":400,"message":"sent ${KEY}"}}`), async (baseUrl) => {
      using provider = openaiCompatible(baseUrl, KEY);
      const err = await failure(
        provider.speechGenerator!.generateSpeechStream({ model: "m", input: "hi", voice: "v", format: "mp3" }),
      );
      expect(shown(err)).not.toContain(KEY);
      expect(err.message).toContain("<redacted:api_key>");
    });
  });

  it("no piece of it from a 2xx body that is not JSON", async () => {
    await withServer(answer(200, `${KEY} is refused`), async (base_url) => {
      using provider = gemini(KEY, { base_url, retryPolicy: new NoRetry() });
      const err = await failure(provider.chat!.dispatch(REQUEST));
      expect(err.kind).toBe("parse");
      expect(shown(err)).not.toContain(KEY.slice(0, 8));
    });
  });
});

describe("text of the model that is not JSON", () => {
  // What reads these knows no secret, so its error quotes nothing of the text (spec §4.2).
  const texts = [`"${KEY}"`, `["${KEY}"]`, KEY, `{"a":${KEY}}`, `{"a":"${KEY}`, `{}${KEY}`, "0451"];
  const expectNoPiece = (read: () => unknown): void => {
    let message = "";
    try {
      read();
    } catch (err) {
      message = (err as Error).message;
    }
    expect(message).not.toBe("");
    for (const piece of ["loc", "key-", "0451"]) {
      expect(message).not.toContain(piece);
    }
  };

  it.each(texts)("is not quoted by the error about tool arguments: %s", (args) => {
    const aggregator = new StreamAggregator();
    aggregator.push({ kind: "tool_use_start", id: "t", name: "f" });
    aggregator.push({ kind: "tool_use_delta", partial_args: args });
    expectNoPiece(() => aggregator.push({ kind: "tool_use_stop" }));
  });

  it.each(texts.slice(2))("is not quoted by the error about a JSON answer: %s", (text) => {
    expectNoPiece(() =>
      responseParseJson({
        content: [{ kind: "text", text }],
        model: "m",
        finish_reason: { kind: "stop" },
      } as unknown as LlmResponse),
    );
  });
});

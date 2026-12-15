import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import net, { type AddressInfo } from "node:net";
import { inspect } from "node:util";
import { brotliCompressSync, gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import {
  createProvider,
  createRequest,
  LlmClientError,
  MAX_ERROR_BODY_BYTES,
  parseLlmRequest,
  parseRetryAfter,
  ProfileValidationError,
  ProviderCredential,
  ProviderProfile,
  resolveClientOptions,
  SchemaDialectError,
  StreamAggregator,
  toolResultMessage,
  userMessage,
  validateDialect,
  type ClientOptions,
  type JsonValue,
} from "../src/index.js";

interface CapturedRequest {
  method: string;
  url: string;
  headers: Record<string, string | string[] | undefined>;
  body: string;
}

async function withMockServer(
  handler: (req: CapturedRequest, res: ServerResponse) => void,
  fn: (baseUrl: string) => Promise<void>,
): Promise<void> {
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      handler(
        {
          method: req.method ?? "GET",
          url: req.url ?? "/",
          headers: req.headers,
          body: Buffer.concat(chunks).toString("utf8"),
        },
        res,
      );
    });
  });

  await new Promise<void>((resolveListen) => {
    server.listen(0, "127.0.0.1", () => resolveListen());
  });

  const addr = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${addr.port}`;
  try {
    await fn(baseUrl);
  } finally {
    await new Promise<void>((resolveClose) => server.close(() => resolveClose()));
  }
}

describe("adapter, egress, schema, and credential edge cases", () => {
  it("openai_compatible omits thinking on replay, encodes Azure paths, handles parallel tool switches, and rejects invalid block placements", async () => {
    let captured: CapturedRequest | undefined;
    await withMockServer(
      (req, res) => {
        captured = req;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            model: "gpt-compat",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "ok" },
                finish_reason: "stop",
              },
            ],
            usage: { prompt_tokens: 5, completion_tokens: 2 },
          }),
        );
      },
      async (baseUrl) => {
        // 1. Thinking & redacted_thinking omitted on replay
        const profile = ProviderProfile.create({
          id: "compat-local",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        const provider = createProvider(profile, null);
        await provider.dispatch(
          parseLlmRequest({
            model: "gpt-compat",
            max_tokens: 32,
            messages: [
              { role: "user", content: [{ kind: "text", text: "hi" }] },
              {
                role: "assistant",
                content: [
                  { kind: "thinking", text: "secret-thought" },
                  { kind: "redacted_thinking", data: "opaque" },
                  { kind: "text", text: "visible" },
                ],
              },
              { role: "user", content: [{ kind: "text", text: "next" }] },
            ],
          }),
        );
        const body = JSON.parse(captured!.body) as {
          messages: Array<{ role: string; content?: string }>;
        };
        expect(body.messages[1]).toEqual({ role: "assistant", content: "visible" });
        expect(captured!.body).not.toContain("secret-thought");
        expect(captured!.body).not.toContain("opaque");

        // 2. Fail closed on invalid block placements
        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "gpt-compat",
              max_tokens: 32,
              messages: [
                {
                  role: "assistant",
                  content: [
                    { kind: "tool_result", tool_use_id: "1", output: "bad", is_error: false },
                  ],
                },
              ],
            }),
          ),
        ).rejects.toSatisfy((e: unknown) => e instanceof LlmClientError && e.kind === "internal");

        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "gpt-compat",
              max_tokens: 32,
              messages: [
                {
                  role: "user",
                  content: [{ kind: "tool_use", id: "1", name: "fn", input: {} }],
                },
              ],
            }),
          ),
        ).rejects.toSatisfy((e: unknown) => e instanceof LlmClientError && e.kind === "internal");

        // 3. Azure URL-encoded deployment + api-version
        const azProfile = ProviderProfile.create({
          id: "azure-enc",
          kind: "openai_compatible",
          credential_ref: "az-key",
          base_url: baseUrl,
          deployment: "dept/with space",
          api_version: "2025-04-01+preview",
        });
        const azCred = ProviderCredential.apiKey("az-secret");
        const azProvider = createProvider(azProfile, azCred);
        await azProvider.dispatch(
          parseLlmRequest({
            model: "gpt-compat",
            max_tokens: 32,
            messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
          }),
        );
        expect(captured!.url).toBe(
          "/openai/deployments/dept%2Fwith%20space/chat/completions?api-version=2025-04-01%2Bpreview",
        );
        expect(captured!.headers["api-key"]).toBe("az-secret");
        expect(captured!.headers["authorization"]).toBeUndefined();
        azCred.close();
      },
    );

    // 4. Parallel delta.tool_calls[] switches close prior tool call before starting next
    await withMockServer(
      (_req, res) => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write(
          'data: {"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"fn_a","arguments":"{\\"x\\":"}}]}}]}\n\n',
        );
        res.write(
          'data: {"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}\n\n',
        );
        res.write(
          'data: {"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"fn_b","arguments":"{\\"y\\":2}"}}]}}]}\n\n',
        );
        res.write(
          'data: {"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        );
        res.write("data: [DONE]\n\n");
        res.end();
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "compat-par",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        const provider = createProvider(profile, null);
        const stream = await provider.dispatchStream(
          parseLlmRequest({
            model: "m",
            max_tokens: 32,
            messages: [{ role: "user", content: [{ kind: "text", text: "two tools" }] }],
          }),
        );
        const agg = new StreamAggregator();
        for await (const ch of stream) {
          agg.push(ch);
        }
        const resp = agg.finalize();
        expect(resp.finish_reason).toEqual({ kind: "tool_use" });
        expect(resp.content).toEqual([
          { kind: "tool_use", id: "c1", name: "fn_a", input: { x: 1 } },
          { kind: "tool_use", id: "c2", name: "fn_b", input: { y: 2 } },
        ]);
      },
    );
  });

  it("gemini supports Vertex gcp_adc, encodes model path, strips minted IDs, handles promptFeedback & 400 context overflow", async () => {
    let captured: CapturedRequest | undefined;
    let mode: "ok" | "blocked" | "overflow" = "ok";

    await withMockServer(
      (req, res) => {
        captured = req;
        if (mode === "ok") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              modelVersion: "gemini-3.8-flash",
              candidates: [
                {
                  content: { role: "model", parts: [{ text: "vertex ok" }] },
                  finishReason: "STOP",
                },
              ],
              usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 2 },
            }),
          );
        } else if (mode === "blocked") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              modelVersion: "gemini-3.8-flash",
              candidates: [],
              promptFeedback: { blockReason: "PROHIBITED_CONTENT" },
              usageMetadata: { promptTokenCount: 5 },
            }),
          );
        } else {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              error: {
                code: 400,
                status: "INVALID_ARGUMENT",
                message: "The input token count (2000000) exceeds the maximum number of tokens.",
              },
            }),
          );
        }
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "vertex-gem",
          kind: "gemini",
          credential_ref: "adc",
          base_url: baseUrl,
        });
        const cred = ProviderCredential.gcpAdc("my-proj-1", "europe-west1", "ya29.tok");
        const provider = createProvider(profile, cred);

        const mintedId = "gemini:get_weather:11111111-2222-3333-4444-555555555555";
        const resp = await provider.dispatch(
          parseLlmRequest({
            model: "gemini/3.8",
            max_tokens: 64,
            messages: [
              { role: "user", content: [{ kind: "text", text: "q" }] },
              {
                role: "assistant",
                content: [
                  { kind: "tool_use", id: mintedId, name: "get_weather", input: { city: "Oslo" } },
                ],
              },
              {
                role: "user",
                content: [
                  {
                    kind: "tool_result",
                    tool_use_id: mintedId,
                    output: "timeout",
                    is_error: true,
                  },
                ],
              },
            ],
          }),
        );
        expect(resp.content).toEqual([{ kind: "text", text: "vertex ok" }]);
        expect(captured!.url).toBe(
          "/v1/projects/my-proj-1/locations/europe-west1/publishers/google/models/gemini%2F3.8:generateContent",
        );
        expect(captured!.headers["authorization"]).toBe("Bearer ya29.tok");
        const body = JSON.parse(captured!.body) as {
          contents: Array<{ parts: Array<Record<string, Record<string, unknown>>> }>;
        };
        // Minted ID stripped on outbound replay; is_error wraps { name, error }
        expect(body.contents[1]!.parts[0]!["functionCall"]!["id"]).toBeUndefined();
        expect(body.contents[2]!.parts[0]!["functionResponse"]!["id"]).toBeUndefined();
        expect(body.contents[2]!.parts[0]!["functionResponse"]!["response"]).toEqual({
          name: "get_weather",
          error: "timeout",
        });

        // Unknown tool_use_id fails closed with internal error
        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "gemini-3.8-flash",
              max_tokens: 64,
              messages: [
                {
                  role: "user",
                  content: [
                    { kind: "tool_result", tool_use_id: "missing", output: "x", is_error: false },
                  ],
                },
              ],
            }),
          ),
        ).rejects.toSatisfy((e: unknown) => e instanceof LlmClientError && e.kind === "internal");

        // Zero candidates with promptFeedback.blockReason
        mode = "blocked";
        const blocked = await provider.dispatch(
          parseLlmRequest({
            model: "gemini-3.8-flash",
            max_tokens: 64,
            messages: [{ role: "user", content: [{ kind: "text", text: "blocked" }] }],
          }),
        );
        expect(blocked.finish_reason).toEqual({
          kind: "filtered",
          reason: { kind: "prohibited_content" },
        });

        // 400 INVALID_ARGUMENT context overflow
        mode = "overflow";
        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "gemini-3.8-flash",
              max_tokens: 64,
              messages: [{ role: "user", content: [{ kind: "text", text: "huge" }] }],
            }),
          ),
        ).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError &&
            e.error.kind === "context_exceeded" &&
            e.error.model === "gemini-3.8-flash",
        );

        cred.close();
      },
    );
  });

  it("anthropic enforces thinking signature, user-turn ending, and 400 context overflow", async () => {
    await withMockServer(
      (_req, res) => {
        res.writeHead(400, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            error: {
              type: "invalid_request_error",
              message: "prompt is too long: 250000 tokens > 200000 maximum",
            },
          }),
        );
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "anth-edge",
          kind: "anthropic",
          credential_ref: "k",
          base_url: baseUrl,
        });
        const cred = ProviderCredential.apiKey("sk-ant-edge");
        const provider = createProvider(profile, cred);

        // Missing signature on replayed thinking -> configuration error
        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "claude-sonnet-4-5",
              max_tokens: 64,
              messages: [
                { role: "user", content: [{ kind: "text", text: "q" }] },
                { role: "assistant", content: [{ kind: "thinking", text: "no sig" }] },
                { role: "user", content: [{ kind: "text", text: "q2" }] },
              ],
            }),
          ),
        ).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );

        // Trailing assistant turn -> internal error
        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "claude-sonnet-4-5",
              max_tokens: 64,
              messages: [
                { role: "user", content: [{ kind: "text", text: "q" }] },
                { role: "assistant", content: [{ kind: "text", text: "a" }] },
              ],
            }),
          ),
        ).rejects.toSatisfy((e: unknown) => e instanceof LlmClientError && e.kind === "internal");

        // 400 prompt is too long -> context_exceeded
        await expect(
          provider.dispatch(
            parseLlmRequest({
              model: "claude-sonnet-4-5",
              max_tokens: 64,
              messages: [{ role: "user", content: [{ kind: "text", text: "huge" }] }],
            }),
          ),
        ).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "context_exceeded",
        );

        cred.close();
      },
    );
  });

  it("openrouter maps 403 moderation, 408 timeout, and 502 without provider_name", async () => {
    let statusToSend = 403;
    let bodyToSend: unknown = {
      error: { message: "Moderated", metadata: { reasons: ["violence"] } },
    };

    await withMockServer(
      (_req, res) => {
        res.writeHead(statusToSend, { "content-type": "application/json" });
        res.end(JSON.stringify(bodyToSend));
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "or-edge",
          kind: "openrouter",
          credential_ref: "or-k",
          base_url: baseUrl,
        });
        const cred = ProviderCredential.apiKey("sk-or-edge");
        const provider = createProvider(profile, cred);
        const req = parseLlmRequest({
          model: "openai/gpt-6.2-sol",
          max_tokens: 32,
          messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        });

        // 403 with moderation metadata -> filtered
        await expect(provider.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError &&
            e.error.kind === "filtered" &&
            e.error.reason.kind === "safety",
        );

        // 403 without moderation metadata -> status
        bodyToSend = { error: { message: "Forbidden" } };
        await expect(provider.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError && e.error.kind === "status" && e.error.status === 403,
        );

        // 408 -> transient
        statusToSend = 408;
        bodyToSend = { error: { message: "Request timeout" } };
        await expect(provider.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError && e.error.kind === "transient" && e.error.status === 408,
        );

        // 502 without provider_name -> configuration
        statusToSend = 502;
        bodyToSend = { error: { message: "No route configured" } };
        await expect(provider.dispatch(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.error.kind === "configuration",
        );

        cred.close();
      },
    );
  });

  it("caps oversized non-2xx streaming error bodies at 1 MiB", async () => {
    await withMockServer(
      (_req, res) => {
        res.writeHead(500, { "content-type": "text/plain" });
        const big = Buffer.alloc(MAX_ERROR_BODY_BYTES + 65_536, 0x78); // 'x'
        res.end(big);
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "cap-err",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        const provider = createProvider(profile, null);
        const req = parseLlmRequest({
          model: "m",
          max_tokens: 32,
          messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        });
        let caught: LlmClientError | undefined;
        try {
          await provider.dispatchStream(req);
        } catch (err) {
          if (err instanceof LlmClientError) {
            caught = err;
          }
        }
        expect(caught).toBeDefined();
        expect(caught!.error.kind).toBe("transient");
        if (caught!.error.kind === "transient") {
          // "500: " + capped 1 MiB
          expect(caught!.error.detail.length).toBeLessThanOrEqual(MAX_ERROR_BODY_BYTES + 16);
        }
      },
    );
  });

  it("enforces schema dialect limits (>24 optional props, >16 anyOf branches, external $ref)", () => {
    const tooManyOptional: Record<string, JsonValue> = {};
    for (let i = 0; i < 25; i++) {
      tooManyOptional[`p${i}`] = { type: "string" };
    }
    expect(() =>
      validateDialect({
        type: "object",
        additionalProperties: false,
        properties: tooManyOptional,
      }),
    ).toThrow(SchemaDialectError);

    const tooManyAnyOf: JsonValue[] = [];
    for (let i = 0; i < 17; i++) {
      tooManyAnyOf.push({ type: "string", const: `v${i}` });
    }
    expect(() => validateDialect({ anyOf: tooManyAnyOf })).toThrow(SchemaDialectError);

    expect(() =>
      validateDialect({
        type: "object",
        additionalProperties: false,
        properties: {
          ext: { $ref: "https://example.com/schema.json" },
        },
        required: ["ext"],
      }),
    ).toThrow(SchemaDialectError);
  });

  it("supports Symbol.dispose on ProviderCredential", () => {
    let ref: ProviderCredential;
    {
      using cred = ProviderCredential.apiKey("sk-disposable-canary");
      ref = cred;
      expect(cred.isClosed).toBe(false);
    }
    expect(ref.isClosed).toBe(true);
  });

  it("enforces connectTimeoutMs on stalled TLS handshake and maps to upstream_timeout", async () => {
    const sockets = new Set<net.Socket>();
    const server = net.createServer((socket) => {
      sockets.add(socket);
      socket.on("close", () => sockets.delete(socket));
      // Intentionally never respond to TLS ClientHello so handshake stalls.
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address();
    if (addr === null || typeof addr === "string") {
      throw new Error("failed to bind TCP server");
    }

    try {
      const profile = ProviderProfile.create({
        id: "tls-stall",
        kind: "openai_compatible",
        base_url: `https://127.0.0.1:${addr.port}`,
      });
      const provider = createProvider(profile, null, {
        connectTimeoutMs: 80,
        unaryDeadlineMs: 5_000,
        awaitingResponseMs: 5_000,
      });
      const req = parseLlmRequest({
        model: "m",
        max_tokens: 32,
        messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
      });

      const t0 = Date.now();
      let unaryErr: LlmClientError | undefined;
      try {
        await provider.dispatch(req);
      } catch (err) {
        if (err instanceof LlmClientError) {
          unaryErr = err;
        }
      }
      expect(Date.now() - t0).toBeLessThan(2_000);
      expect(unaryErr?.error).toEqual({
        kind: "upstream_timeout",
        phase: "request_deadline",
      });

      const t1 = Date.now();
      let streamErr: LlmClientError | undefined;
      try {
        await provider.dispatchStream(req);
      } catch (err) {
        if (err instanceof LlmClientError) {
          streamErr = err;
        }
      }
      expect(Date.now() - t1).toBeLessThan(2_000);
      expect(streamErr?.error).toEqual({
        kind: "upstream_timeout",
        phase: "awaiting_response",
      });
    } finally {
      for (const s of sockets) {
        s.destroy();
      }
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it("transparently decompresses gzip and brotli responses and sends accept-encoding: identity on streams", async () => {
    let encodingMode: "gzip" | "br" | "stream-gzip" = "gzip";
    let capturedAcceptEncoding: string | string[] | undefined;

    await withMockServer(
      (req, res) => {
        capturedAcceptEncoding = req.headers["accept-encoding"];
        if (encodingMode === "stream-gzip") {
          const ssePayload =
            'data: {"model":"m","choices":[{"index":0,"delta":{"content":"compressed stream"}}]}\n\n' +
            'data: {"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n' +
            "data: [DONE]\n\n";
          const compressed = gzipSync(Buffer.from(ssePayload, "utf8"));
          res.writeHead(200, {
            "content-type": "text/event-stream",
            "content-encoding": "gzip",
          });
          res.end(compressed);
          return;
        }
        const jsonPayload = JSON.stringify({
          model: "m",
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: `decoded-${encodingMode}` },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 4, completion_tokens: 3 },
        });
        const buf =
          encodingMode === "gzip"
            ? gzipSync(Buffer.from(jsonPayload, "utf8"))
            : brotliCompressSync(Buffer.from(jsonPayload, "utf8"));
        res.writeHead(200, {
          "content-type": "application/json",
          "content-encoding": encodingMode,
        });
        res.end(buf);
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "compat-zlib",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        const provider = createProvider(profile, null);
        const req = createRequest({
          model: "m",
          max_tokens: 32,
          messages: [userMessage("hi")],
        });

        encodingMode = "gzip";
        const gzResp = await provider.dispatch(req);
        expect(gzResp.content).toEqual([{ kind: "text", text: "decoded-gzip" }]);

        encodingMode = "br";
        const brResp = await provider.dispatch(req);
        expect(brResp.content).toEqual([{ kind: "text", text: "decoded-br" }]);

        encodingMode = "stream-gzip";
        const stream = await provider.dispatchStream(req);
        const agg = new StreamAggregator();
        for await (const ch of stream) {
          agg.push(ch);
        }
        const streamResp = agg.finalize();
        expect(streamResp.content).toEqual([{ kind: "text", text: "compressed stream" }]);
        expect(capturedAcceptEncoding).toBe("identity");
      },
    );
  });

  it("handles HTTP 205 Reset Content without uncaught Response TypeError", async () => {
    await withMockServer(
      (_req, res) => {
        res.writeHead(205);
        res.end();
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "compat-205",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        const provider = createProvider(profile, null);
        const req = createRequest({
          model: "m",
          max_tokens: 32,
          messages: [userMessage("reset")],
        });

        // Unary 205 yields empty body -> typed parse error, never uncaught TypeError.
        await expect(provider.dispatch(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "parse",
        );

        // Stream 205 resolves cleanly with null body (yields only initial model_id chunk).
        const stream = await provider.dispatchStream(req);
        const chunks = [];
        for await (const ch of stream) {
          chunks.push(ch);
        }
        expect(chunks).toEqual([{ kind: "model_id", model: "m" }]);
      },
    );
  });

  it("tears down SSE socket on chunk-0 break and on unstarted iterator return()", async () => {
    let serverSocketClosed!: Promise<void>;
    let markClosed!: () => void;
    const openResponses = new Set<ServerResponse>();

    const server = createServer((_req: IncomingMessage, res: ServerResponse) => {
      openResponses.add(res);
      res.socket?.once("close", () => {
        openResponses.delete(res);
        markClosed();
      });
      res.writeHead(200, { "content-type": "text/event-stream", connection: "close" });
      res.flushHeaders();
      // Intentionally keep stream open indefinitely without sending SSE events.
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    try {
      const profile = ProviderProfile.create({
        id: "sse-teardown",
        kind: "openai_compatible",
        base_url: baseUrl,
      });
      const provider = createProvider(profile, null, { streamIdleMs: 30_000 });
      const req = createRequest({
        model: "m",
        max_tokens: 32,
        messages: [userMessage("open stream")],
      });

      // 1. Break on chunk 0 (initial model_id chunk) tears down socket immediately.
      serverSocketClosed = new Promise<void>((resolve) => {
        markClosed = resolve;
      });
      const stream1 = await provider.dispatchStream(req);
      let seen = 0;
      for await (const _chunk of stream1) {
        seen += 1;
        break;
      }
      expect(seen).toBe(1);
      await Promise.race([
        serverSocketClosed,
        new Promise<never>((_, rej) =>
          setTimeout(() => rej(new Error("chunk-0 break leaked SSE socket")), 1_500),
        ),
      ]);

      // 2. Calling return() before first next() tears down socket and removes abort listener.
      serverSocketClosed = new Promise<void>((resolve) => {
        markClosed = resolve;
      });
      const ac = new AbortController();
      const stream2 = await provider.dispatchStream(req, ac.signal);
      const it = stream2[Symbol.asyncIterator]();
      const ret = await it.return?.();
      expect(ret?.done).toBe(true);
      await Promise.race([
        serverSocketClosed,
        new Promise<never>((_, rej) =>
          setTimeout(() => rej(new Error("unstarted return() leaked SSE socket")), 1_500),
        ),
      ]);
    } finally {
      for (const r of openResponses) {
        r.socket?.destroy();
      }
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it("exposes no secret-access Symbol on ProviderCredential.prototype or instances", () => {
    const secret = "sk-reflection-canary-987654";
    using cred = ProviderCredential.apiKey(secret);

    const protoSyms = Object.getOwnPropertySymbols(ProviderCredential.prototype);
    const nonStandardProtoSyms = protoSyms.filter(
      (s) => s !== Symbol.dispose && s !== inspect.custom,
    );
    expect(nonStandardProtoSyms).toEqual([]);
    expect(Object.getOwnPropertySymbols(cred)).toEqual([]);

    // Invoking every non-dispose symbol on cred must never leak the secret.
    for (const sym of protoSyms) {
      if (sym === Symbol.dispose) {
        continue;
      }
      const fn = (cred as unknown as Record<symbol, unknown>)[sym];
      if (typeof fn === "function") {
        const out = String(fn.call(cred));
        expect(out).not.toContain(secret);
      }
    }
  });

  it("encodes Azure dot-segment deployments '.' and '..' to prevent path traversal", async () => {
    const urls: string[] = [];
    await withMockServer(
      (req, res) => {
        urls.push(req.url);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            model: "gpt",
            choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
            usage: { prompt_tokens: 1, completion_tokens: 1 },
          }),
        );
      },
      async (baseUrl) => {
        const req = createRequest({
          model: "gpt",
          max_tokens: 16,
          messages: [userMessage("hi")],
        });
        for (const dep of ["..", "."] as const) {
          expect(() =>
            ProviderProfile.create({
              id: "az-dot",
              kind: "openai_compatible",
              credential_ref: "az-k",
              base_url: baseUrl,
              deployment: dep,
              api_version: "2025-04-01",
            }),
          ).toThrow(ProfileValidationError);
        }
        const azProfile = ProviderProfile.create({
          id: "az-enc",
          kind: "openai_compatible",
          credential_ref: "az-k",
          base_url: baseUrl,
          deployment: "gpt/v1",
          api_version: "2025-04-01",
        });
        using cred = ProviderCredential.apiKey("az-secret");
        const provider = createProvider(azProfile, cred);
        await provider.dispatch(req);
        expect(urls[urls.length - 1]).toBe(
          "/openai/deployments/gpt%2Fv1/chat/completions?api-version=2025-04-01",
        );
      },
    );
  });

  it("refuses unknown keys, invalid timeouts, and hostile headers in resolveClientOptions, plus whitespace/control base_url and non-ASCII Retry-After", () => {
    expect(() =>
      resolveClientOptions({ bogusTimeoutMs: 500 } as unknown as ClientOptions),
    ).toThrow(LlmClientError);
    expect(() => resolveClientOptions({ unaryDeadlineMs: -1 })).toThrow(LlmClientError);
    expect(() => resolveClientOptions({ connectTimeoutMs: Number.NaN })).toThrow(LlmClientError);
    expect(() => resolveClientOptions({ maxRateLimitRetries: 1.5 })).toThrow(LlmClientError);
    expect(() =>
      resolveClientOptions({ openrouterReferer: "https://example.com\r\nX-Inject: 1" }),
    ).toThrow(LlmClientError);
    expect(() => resolveClientOptions({ openrouterTitle: "App-café" })).toThrow(LlmClientError);

    expect(() =>
      ProviderProfile.create({
        id: "ws-url",
        kind: "openai_compatible",
        base_url: " http://localhost:8080",
      }),
    ).toThrow(ProfileValidationError);
    expect(() =>
      ProviderProfile.create({
        id: "ctrl-url",
        kind: "openai_compatible",
        base_url: "http://localhost:8080/\tpath",
      }),
    ).toThrow(ProfileValidationError);

    // Non-ASCII Retry-After (e.g. NBSP) must be rejected fail-closed.
    expect(parseRetryAfter("\u00a05", 0, 60_000)).toBeNull();
    expect(parseRetryAfter("\t 5 \t", 0, 60_000)).toBe(5_000);
    expect(parseRetryAfter("5\n", 0, 60_000)).toBeNull();

    // Ergonomic helpers createRequest + toolResultMessage
    const tr = toolResultMessage("call_1", '{"ok":true}');
    expect(tr).toEqual({
      role: "user",
      content: [{ kind: "tool_result", tool_use_id: "call_1", output: '{"ok":true}', is_error: false }],
    });
    const req = createRequest({
      model: "gpt-6.2-sol",
      max_tokens: 64,
      messages: [userMessage("hi"), tr],
    });
    expect(req.tools).toEqual([]);
    expect(req.response_format).toEqual({ kind: "auto" });
    expect(req.sampling).toEqual({});
  });
});

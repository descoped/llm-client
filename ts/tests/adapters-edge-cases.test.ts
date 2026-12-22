import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import net, { type AddressInfo } from "node:net";
import { inspect } from "node:util";
import { describe, expect, it } from "vitest";
import { cloneCredential, exposeCredential } from "../src/credential.js";
import {
  createProvider,
  createRequest,
  LlmClientError,
  MAX_ERROR_BODY_BYTES,
  parseLlmRequest,
  parseDelayHint,
  ProfileValidationError,
  ProviderCredential,
  ProviderProfile,
  RecordingProvider,
  ReplayProvider,
  resolveClientOptions,
  SchemaDialectError,
  StreamAggregator,
  toolResultMessage,
  openaiCompatible,
  userMessage,
  validateDialect,
  type ClientOptions,
  type JsonValue,
  type Provider,
  type ReasoningField,
  type ImageRequest,
  type TranscriptionRequest,
  type ChunkStream,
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
  it("openai_compatible keeps reasoning out of content on replay, encodes Azure paths, handles parallel tool switches, and rejects invalid block placements", async () => {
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
        // 1. Thinking and redacted_thinking are left out: the profile names no reasoning_field
        const profile = ProviderProfile.create({
          id: "compat-local",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        using provider = createProvider(profile, null);
        await provider.chat!.dispatch(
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
          provider.chat!.dispatch(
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
          provider.chat!.dispatch(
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
          base_url: baseUrl,
          deployment: "dept/with space",
          api_version: "2025-04-01+preview",
        });
        const azCred = ProviderCredential.apiKey("az-secret");
        using azProvider = createProvider(azProfile, azCred);
        await azProvider.chat!.dispatch(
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
        using provider = createProvider(profile, null);
        const stream = await provider.chat!.dispatchStream(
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
          base_url: baseUrl,
        });
        const cred = ProviderCredential.gcpAdc("my-proj-1", "europe-west1", "ya29.tok");
        using provider = createProvider(profile, cred);

        const mintedId = "gemini:get_weather:11111111-2222-3333-4444-555555555555";
        const resp = await provider.chat!.dispatch(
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
          provider.chat!.dispatch(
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
        const blocked = await provider.chat!.dispatch(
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
          provider.chat!.dispatch(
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
          base_url: baseUrl,
        });
        const cred = ProviderCredential.apiKey("sk-ant-edge");
        using provider = createProvider(profile, cred);

        // Missing signature on replayed thinking -> configuration error
        await expect(
          provider.chat!.dispatch(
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
          provider.chat!.dispatch(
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
          provider.chat!.dispatch(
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

  it("openrouter maps 403 moderation, 408 timeout, and 502", async () => {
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
          base_url: baseUrl,
        });
        const cred = ProviderCredential.apiKey("sk-or-edge");
        using provider = createProvider(profile, cred);
        const req = parseLlmRequest({
          model: "openai/gpt-6.2-sol",
          max_tokens: 32,
          messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        });

        // 403 with moderation metadata -> filtered
        await expect(provider.chat!.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError &&
            e.error.kind === "filtered" &&
            e.error.reason.kind === "safety",
        );

        // 403 without moderation metadata -> status
        bodyToSend = { error: { message: "Forbidden" } };
        await expect(provider.chat!.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError && e.error.kind === "status" && e.error.status === 403,
        );

        // 408 -> transient
        statusToSend = 408;
        bodyToSend = { error: { message: "Request timeout" } };
        await expect(provider.chat!.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError && e.error.kind === "transient" && e.error.status === 408,
        );

        // 502 -> transient, with or without metadata
        statusToSend = 502;
        bodyToSend = { error: { message: "No route configured" } };
        await expect(provider.chat!.dispatch(req)).rejects.toSatisfy(
          (e: unknown) =>
            e instanceof LlmClientError && e.error.kind === "transient" && e.error.status === 502,
        );

        cred.close();
      },
    );
  });

  it("refuses a reasoning_field outside the closed vocabulary", () => {
    const params = {
      id: "compat",
      kind: "openai_compatible" as const,
      base_url: "https://example.com",
      reasoning_field: "thinking" as ReasoningField,
    };
    for (const build of [ProviderProfile.create, ProviderProfile.fromJson]) {
      expect(() => build(params)).toThrow("invalid reasoning_field");
    }
  });

  it("openrouter joins reasoning_details in a stream up to the finish reason and keeps unary items as they came", async () => {
    const item = (text: string) => ({ type: "reasoning.text", text });
    const usage = { prompt_tokens: 5, completion_tokens: 2 };
    await withMockServer(
      (req, res) => {
        if ((JSON.parse(req.body) as { stream: boolean }).stream) {
          const events = [
            { delta: { reasoning_details: [item("a")] } },
            { delta: { reasoning_details: [item("b")] }, finish_reason: "stop" },
            { delta: { reasoning_details: [item("late")] } },
          ].map((choice) => `data: ${JSON.stringify({ model: "m", choices: [choice], usage })}\n\n`);
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.end(`${events.join("")}data: [DONE]\n\n`);
        } else {
          const message = { role: "assistant", reasoning_details: [item("a"), item("b")] };
          const choices = [{ index: 0, message, finish_reason: "stop" }];
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ model: "m", choices, usage }));
        }
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "or-details",
          kind: "openrouter",
          base_url: baseUrl,
        });
        using cred = ProviderCredential.apiKey("sk-or-details");
        using provider = createProvider(profile, cred);
        const req = parseLlmRequest({
          model: "m",
          max_tokens: 32,
          messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        });
        expect((await provider.chat!.dispatch(req)).content).toEqual([
          {
            kind: "thinking",
            text: "",
            encrypted: '[{"text":"a","type":"reasoning.text"},{"text":"b","type":"reasoning.text"}]',
          },
        ]);
        const aggregator = new StreamAggregator();
        for await (const chunk of await provider.chat!.dispatchStream(req)) {
          aggregator.push(chunk);
        }
        expect(aggregator.finalize().content).toEqual([
          { kind: "thinking", text: "", encrypted: '[{"text":"ab","type":"reasoning.text"}]' },
        ]);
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
        using provider = createProvider(profile, null);
        const req = parseLlmRequest({
          model: "m",
          max_tokens: 32,
          messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        });
        let caught: LlmClientError | undefined;
        try {
          await provider.chat!.dispatchStream(req);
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
      using provider = createProvider(profile, null, {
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
        await provider.chat!.dispatch(req);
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
        await provider.chat!.dispatchStream(req);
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

  it("finds the end when a stream is read again after it ended or was closed", async () => {
    const server = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        const chunk = { model: "m", choices: [{ index: 0, delta: { content: "a" }, finish_reason: "stop" }] };
        res.end(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`);
      });
    });
    await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
    try {
      const { port } = server.address() as AddressInfo;
      using provider = openaiCompatible(`http://127.0.0.1:${port}`);
      const request = createRequest({ model: "m", max_tokens: 16, messages: [userMessage("hi")] });
      const readAll = async (stream: ChunkStream): Promise<number> => {
        let chunks = 0;
        for await (const _ of stream) {
          chunks += 1;
        }
        return chunks;
      };

      const ended = await provider.chat!.dispatchStream(request);
      expect(await readAll(ended)).toBeGreaterThan(0);
      expect(await readAll(ended)).toBe(0);

      const closed = await provider.chat!.dispatchStream(request);
      for await (const _ of closed) {
        break;
      }
      expect(await readAll(closed)).toBe(0);
    } finally {
      server.closeAllConnections();
      await new Promise<void>((done) => server.close(() => done()));
    }
  });

  it("ends a read that waits when the stream is closed as cancelled, and the call as abandoned", async () => {
    await withMockServer(
      (_req, res) => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write('data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n');
      },
      async (baseUrl) => {
        const outcomes: string[] = [];
        const profile = ProviderProfile.create({
          id: "local",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        using provider = createProvider(profile, null, {
          observer: { onAttemptEnd: () => {}, onCallEnd: (event) => outcomes.push(event.outcome) },
        });
        const request = createRequest({ model: "m", max_tokens: 16, messages: [userMessage("hi")] });
        const stream = await provider.chat!.dispatchStream(request);
        const iterator = stream[Symbol.asyncIterator]();
        const waiting = (async (): Promise<string> => {
          try {
            while ((await iterator.next()).done !== true) {
              // Reads until the stream ends.
            }
            return "the end";
          } catch (err) {
            return (err as LlmClientError).error.kind;
          }
        })();
        await new Promise((resolve) => setTimeout(resolve, 50));
        await iterator.return!();
        expect(await waiting).toBe("cancelled");
        expect(await iterator.next()).toEqual({ done: true, value: undefined });
        expect(outcomes).toEqual(["abandoned"]);
      },
    );
  }, 5_000);

  it("reports a stream closed while two reads wait as abandoned, once", async () => {
    await withMockServer(
      (_req, res) => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write('data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n');
      },
      async (baseUrl) => {
        const outcomes: string[] = [];
        const profile = ProviderProfile.create({
          id: "local",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        using provider = createProvider(profile, null, {
          observer: { onAttemptEnd: () => {}, onCallEnd: (event) => outcomes.push(event.outcome) },
        });
        const request = createRequest({ model: "m", max_tokens: 16, messages: [userMessage("hi")] });
        const iterator = (await provider.chat!.dispatchStream(request))[Symbol.asyncIterator]();
        for (let chunk = await iterator.next(); chunk.value?.kind !== "text_delta"; chunk = await iterator.next()) {
          // Up to the text, after which the server is silent.
        }
        const reads = Promise.allSettled([iterator.next(), iterator.next()]);
        await new Promise((resolve) => setTimeout(resolve, 50));
        await iterator.return!();
        const [first, second] = await reads;
        expect(first.status).toBe("rejected");
        expect(second).toEqual({ status: "fulfilled", value: { done: true, value: undefined } });
        expect(outcomes).toEqual(["abandoned"]);
      },
    );
  }, 5_000);

  it("reads the first of repeated headers as the delay hint", () => {
    expect(parseDelayHint({ "retry-after": ["3", "60"] }, 0)).toBe(3_000);
    expect(parseDelayHint({ "Retry-After-Ms": ["250", "9"], "Retry-After": "1" }, 0)).toBe(250);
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
        using provider = createProvider(profile, null);
        const req = createRequest({
          model: "m",
          max_tokens: 32,
          messages: [userMessage("reset")],
        });

        // Unary 205 yields empty body -> typed parse error, never uncaught TypeError.
        await expect(provider.chat!.dispatch(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "parse",
        );

        // Stream 205 resolves cleanly with null body (yields only initial model_id chunk).
        const stream = await provider.chat!.dispatchStream(req);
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
      using provider = createProvider(profile, null, { streamIdleMs: 30_000 });
      const req = createRequest({
        model: "m",
        max_tokens: 32,
        messages: [userMessage("open stream")],
      });

      // 1. Break on chunk 0 (initial model_id chunk) tears down socket immediately.
      serverSocketClosed = new Promise<void>((resolve) => {
        markClosed = resolve;
      });
      const stream1 = await provider.chat!.dispatchStream(req);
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
      const stream2 = await provider.chat!.dispatchStream(req, ac.signal);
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
              base_url: baseUrl,
              deployment: dep,
              api_version: "2025-04-01",
            }),
          ).toThrow(ProfileValidationError);
        }
        const azProfile = ProviderProfile.create({
          id: "az-enc",
          kind: "openai_compatible",
          base_url: baseUrl,
          deployment: "gpt/v1",
          api_version: "2025-04-01",
        });
        using cred = ProviderCredential.apiKey("az-secret");
        using provider = createProvider(azProfile, cred);
        await provider.chat!.dispatch(req);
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
    expect(() =>
      resolveClientOptions({ maxRateLimitRetries: 1 } as unknown as ClientOptions),
    ).toThrow(LlmClientError);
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
    expect(parseDelayHint(new Headers({ "retry-after": "\u00a05" }), 0)).toBeUndefined();
    expect(parseDelayHint(new Headers({ "retry-after": "\t 5 \t" }), 0)).toBe(5_000);
    expect(parseDelayHint(new Headers({ "retry-after-ms": "\u00a05", "retry-after": "1" }), 0)).toBe(
      1_000,
    );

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

  it("clones ProviderCredential into independent secret buffers and fails closed on closed credentials", () => {
    const apiKeySecret = "sk-clone-canary-api-key-9911";
    const oauthSecret = "oauth-clone-canary-token-8822";
    const gcpSecret = "ya29.clone-canary-gcp-7733";

    // api_key: independent lifetime between source and clone
    const srcApi = ProviderCredential.apiKey(apiKeySecret);
    const clonedApi = cloneCredential(srcApi);
    srcApi.close();
    expect(srcApi.isClosed).toBe(true);
    expect(clonedApi.isClosed).toBe(false);
    expect(exposeCredential(clonedApi)).toEqual({ kind: "api_key", key: apiKeySecret });
    clonedApi.close();
    expect(clonedApi.isClosed).toBe(true);
    expect(() => exposeCredential(clonedApi)).toThrow(LlmClientError);

    // oauth_bearer: closing clone does not close source
    using srcOauth = ProviderCredential.oauthBearer(oauthSecret);
    const clonedOauth = cloneCredential(srcOauth);
    clonedOauth.close();
    expect(clonedOauth.isClosed).toBe(true);
    expect(srcOauth.isClosed).toBe(false);
    expect(exposeCredential(srcOauth)).toEqual({ kind: "oauth_bearer", token: oauthSecret });

    // gcp_adc with access_token
    const srcGcpWithTok = ProviderCredential.gcpAdc("proj-a", "europe-west1", gcpSecret);
    using clonedGcpWithTok = cloneCredential(srcGcpWithTok);
    srcGcpWithTok.close();
    expect(exposeCredential(clonedGcpWithTok)).toEqual({
      kind: "gcp_adc",
      project: "proj-a",
      location: "europe-west1",
      accessToken: gcpSecret,
    });

    // gcp_adc without access_token
    const srcGcpNoTok = ProviderCredential.gcpAdc("proj-b", "global");
    using clonedGcpNoTok = cloneCredential(srcGcpNoTok);
    srcGcpNoTok.close();
    expect(exposeCredential(clonedGcpNoTok)).toEqual({
      kind: "gcp_adc",
      project: "proj-b",
      location: "global",
    });

    // Cloning an already-closed credential fails closed without leaking secrets
    for (const [closedCred, secret] of [
      [srcApi, apiKeySecret],
      [clonedOauth, oauthSecret],
      [srcGcpWithTok, gcpSecret],
    ] as const) {
      let caught: unknown;
      try {
        cloneCredential(closedCred);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(LlmClientError);
      const llmErr = caught as LlmClientError;
      expect(llmErr.kind).toBe("configuration");
      expect(llmErr.message).not.toContain(secret);
    }
  });

  it("refuses already-closed ProviderCredential across all provider kinds without leaking secrets", () => {
    const cases: Array<{ profile: ProviderProfile; cred: ProviderCredential; secret: string }> = [
      {
        profile: ProviderProfile.create({
          id: "closed-openai",
          kind: "openai",
        }),
        cred: ProviderCredential.apiKey("sk-closed-openai-secret-111"),
        secret: "sk-closed-openai-secret-111",
      },
      {
        profile: ProviderProfile.create({
          id: "closed-compat",
          kind: "openai_compatible",
          base_url: "https://example.com",
        }),
        cred: ProviderCredential.apiKey("sk-closed-compat-secret-222"),
        secret: "sk-closed-compat-secret-222",
      },
      {
        profile: ProviderProfile.create({
          id: "closed-or",
          kind: "openrouter",
        }),
        cred: ProviderCredential.apiKey("sk-closed-or-secret-333"),
        secret: "sk-closed-or-secret-333",
      },
      {
        profile: ProviderProfile.create({
          id: "closed-gem-key",
          kind: "gemini",
        }),
        cred: ProviderCredential.apiKey("AIza-closed-gem-secret-444"),
        secret: "AIza-closed-gem-secret-444",
      },
      {
        profile: ProviderProfile.create({
          id: "closed-gem-adc",
          kind: "gemini",
        }),
        cred: ProviderCredential.gcpAdc("proj-1", "us-central1", "ya29.closed-adc-555"),
        secret: "ya29.closed-adc-555",
      },
      {
        profile: ProviderProfile.create({
          id: "closed-anth-key",
          kind: "anthropic",
        }),
        cred: ProviderCredential.apiKey("sk-ant-closed-secret-666"),
        secret: "sk-ant-closed-secret-666",
      },
      {
        profile: ProviderProfile.create({
          id: "closed-anth-oauth",
          kind: "anthropic",
        }),
        cred: ProviderCredential.oauthBearer("oauth-ant-closed-secret-777"),
        secret: "oauth-ant-closed-secret-777",
      },
    ];

    for (const c of cases) {
      c.cred.close();
      let caught: unknown;
      try {
        using _p = createProvider(c.profile, c.cred);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(LlmClientError);
      const llmErr = caught as LlmClientError;
      expect(llmErr.kind).toBe("configuration");
      expect(llmErr.message).toContain("closed");
      expect(llmErr.message).not.toContain(c.secret);
    }
  });

  it("owns secret bytes independently of caller credential close, and fails closed after provider.close() or using disposal", async () => {
    let requestCount = 0;
    let lastHeaders: Record<string, string | string[] | undefined> = {};

    await withMockServer(
      (req, res) => {
        requestCount += 1;
        lastHeaders = req.headers;
        const isStream = req.headers["accept"] === "text/event-stream";

        if (req.url === "/v1/responses") {
          if (isStream) {
            res.writeHead(200, { "content-type": "text/event-stream" });
            res.write(
              'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok-oa"}\n\n',
            );
            res.write(
              'event: response.completed\ndata: {"type":"response.completed","response":{"model":"gpt-6","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}\n\n',
            );
            res.end();
          } else {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(
              JSON.stringify({
                model: "gpt-6",
                status: "completed",
                output: [
                  {
                    type: "message",
                    role: "assistant",
                    content: [{ type: "output_text", text: "ok-oa" }],
                  },
                ],
                usage: { input_tokens: 1, output_tokens: 1 },
              }),
            );
          }
          return;
        }

        if (req.url.includes("chat/completions")) {
          if (isStream) {
            res.writeHead(200, { "content-type": "text/event-stream" });
            res.write(
              'data: {"model":"m","choices":[{"index":0,"delta":{"content":"ok-chat"}}]}\n\n',
            );
            res.write(
              'data: {"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n',
            );
            res.write("data: [DONE]\n\n");
            res.end();
          } else {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(
              JSON.stringify({
                model: "m",
                choices: [
                  {
                    index: 0,
                    message: { role: "assistant", content: "ok-chat" },
                    finish_reason: "stop",
                  },
                ],
                usage: { prompt_tokens: 1, completion_tokens: 1 },
              }),
            );
          }
          return;
        }

        if (req.url.includes(":generateContent") || req.url.includes(":streamGenerateContent")) {
          if (isStream) {
            res.writeHead(200, { "content-type": "text/event-stream" });
            res.write(
              'data: {"modelVersion":"gemini-3","candidates":[{"content":{"role":"model","parts":[{"text":"ok-gem"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}\n\n',
            );
            res.end();
          } else {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(
              JSON.stringify({
                modelVersion: "gemini-3",
                candidates: [
                  {
                    content: { role: "model", parts: [{ text: "ok-gem" }] },
                    finishReason: "STOP",
                  },
                ],
                usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1 },
              }),
            );
          }
          return;
        }

        if (req.url === "/v1/messages") {
          if (isStream) {
            res.writeHead(200, { "content-type": "text/event-stream" });
            res.write(
              'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-4","usage":{"input_tokens":1,"output_tokens":0}}}\n\n',
            );
            res.write(
              'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
            );
            res.write(
              'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok-ant"}}\n\n',
            );
            res.write('event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n');
            res.write(
              'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n',
            );
            res.end();
          } else {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(
              JSON.stringify({
                model: "claude-4",
                content: [{ type: "text", text: "ok-ant" }],
                stop_reason: "end_turn",
                usage: { input_tokens: 1, output_tokens: 1 },
              }),
            );
          }
          return;
        }

        if (req.method === "GET") {
          if (req.url.startsWith("/v1beta/models")) {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({ models: [{ name: "models/gemini-3.5-flash-lite" }] }));
            return;
          }
          if (req.url.startsWith("/v1/models") || req.url.startsWith("/models")) {
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({ data: [{ id: "m-1" }], has_more: false }));
            return;
          }
        }

        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        const scenarios: Array<{
          label: string;
          profile: ProviderProfile;
          makeCred: () => ProviderCredential | null;
          secret: string | null;
          expectedHeader: [string, string] | null;
          expectedText: string;
        }> = [
          {
            label: "openai",
            profile: ProviderProfile.create({
              id: "own-openai",
              kind: "openai",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.apiKey("sk-own-openai-canary-1"),
            secret: "sk-own-openai-canary-1",
            expectedHeader: ["authorization", "Bearer sk-own-openai-canary-1"],
            expectedText: "ok-oa",
          },
          {
            label: "openai_compatible_key",
            profile: ProviderProfile.create({
              id: "own-compat",
              kind: "openai_compatible",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.apiKey("sk-own-compat-canary-2"),
            secret: "sk-own-compat-canary-2",
            expectedHeader: ["authorization", "Bearer sk-own-compat-canary-2"],
            expectedText: "ok-chat",
          },
          {
            label: "openai_compatible_keyless",
            profile: ProviderProfile.create({
              id: "own-compat-keyless",
              kind: "openai_compatible",
              base_url: baseUrl,
            }),
            makeCred: () => null,
            secret: null,
            expectedHeader: null,
            expectedText: "ok-chat",
          },
          {
            label: "openrouter",
            profile: ProviderProfile.create({
              id: "own-or",
              kind: "openrouter",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.apiKey("sk-own-or-canary-3"),
            secret: "sk-own-or-canary-3",
            expectedHeader: ["authorization", "Bearer sk-own-or-canary-3"],
            expectedText: "ok-chat",
          },
          {
            label: "gemini_api_key",
            profile: ProviderProfile.create({
              id: "own-gem",
              kind: "gemini",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.apiKey("AIza-own-gem-canary-4"),
            secret: "AIza-own-gem-canary-4",
            expectedHeader: ["x-goog-api-key", "AIza-own-gem-canary-4"],
            expectedText: "ok-gem",
          },
          {
            label: "gemini_gcp_adc",
            profile: ProviderProfile.create({
              id: "own-vertex",
              kind: "gemini",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.gcpAdc("proj-own", "us-central1", "ya29.own-adc-5"),
            secret: "ya29.own-adc-5",
            expectedHeader: ["authorization", "Bearer ya29.own-adc-5"],
            expectedText: "ok-gem",
          },
          {
            label: "anthropic_api_key",
            profile: ProviderProfile.create({
              id: "own-anth",
              kind: "anthropic",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.apiKey("sk-ant-own-canary-6"),
            secret: "sk-ant-own-canary-6",
            expectedHeader: ["x-api-key", "sk-ant-own-canary-6"],
            expectedText: "ok-ant",
          },
          {
            label: "anthropic_oauth",
            profile: ProviderProfile.create({
              id: "own-anth-oauth",
              kind: "anthropic",
              base_url: baseUrl,
            }),
            makeCred: () => ProviderCredential.oauthBearer("oauth-ant-own-canary-7"),
            secret: "oauth-ant-own-canary-7",
            expectedHeader: ["authorization", "Bearer oauth-ant-own-canary-7"],
            expectedText: "ok-ant",
          },
        ];

        const req = createRequest({
          model: "test-model",
          max_tokens: 32,
          messages: [userMessage("ping")],
        });

        for (const sc of scenarios) {
          // 1. Caller closes credential immediately after createProvider; provider still works.
          let providerRef!: Provider;
          {
            const callerCred = sc.makeCred();
            using provider = createProvider(sc.profile, callerCred);
            providerRef = provider;
            callerCred?.close();
            if (callerCred !== null) {
              expect(callerCred.isClosed, sc.label).toBe(true);
            }

            const unary = await provider.chat!.dispatch(req);
            expect(unary.content, `${sc.label} unary`).toEqual([
              { kind: "text", text: sc.expectedText },
            ]);
            if (sc.expectedHeader !== null) {
              expect(lastHeaders[sc.expectedHeader[0]], `${sc.label} unary header`).toBe(
                sc.expectedHeader[1],
              );
            }

            const stream = await provider.chat!.dispatchStream(req);
            const agg = new StreamAggregator();
            for await (const ch of stream) {
              agg.push(ch);
            }
            const streamed = agg.finalize();
            expect(streamed.content, `${sc.label} stream`).toEqual([
              { kind: "text", text: sc.expectedText },
            ]);
            if (sc.expectedHeader !== null) {
              expect(lastHeaders[sc.expectedHeader[0]], `${sc.label} stream header`).toBe(
                sc.expectedHeader[1],
              );
            }

            if (sc.label === "gemini_gcp_adc") {
              await expect(provider.listModels(), `${sc.label} listModels`).rejects.toSatisfy(
                (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
              );
            } else {
              const listed = await provider.listModels();
              expect(listed.length, `${sc.label} listModels`).toBe(1);
            }
          }

          // 2. Exited `using` block -> provider disposed; close() is idempotent.
          expect(() => providerRef.close()).not.toThrow();
          expect(() => providerRef.close()).not.toThrow();

          // 3. Subsequent dispatch / dispatchStream / listModels fail closed with 0 network calls.
          const countBefore = requestCount;
          for (const op of [
            () => providerRef.chat!.dispatch(req),
            () => providerRef.chat!.dispatchStream(req),
            () => providerRef.listModels(),
          ]) {
            let caught: unknown;
            try {
              await op();
            } catch (err) {
              caught = err;
            }
            expect(caught, `${sc.label} closed op`).toBeInstanceOf(LlmClientError);
            const llmErr = caught as LlmClientError;
            expect(llmErr.kind, `${sc.label} closed kind`).toBe("configuration");
            if (sc.secret !== null) {
              expect(llmErr.message, `${sc.label} no secret leak`).not.toContain(sc.secret);
            }
          }
          expect(requestCount, `${sc.label} zero network calls after close`).toBe(countBefore);

          // 4. Pre-aborted AbortSignal still yields cancelled before closed check.
          const ac = new AbortController();
          ac.abort();
          await expect(providerRef.chat!.dispatch(req, ac.signal)).rejects.toSatisfy(
            (e: unknown) => e instanceof LlmClientError && e.kind === "cancelled",
          );
          await expect(providerRef.chat!.dispatchStream(req, ac.signal)).rejects.toSatisfy(
            (e: unknown) => e instanceof LlmClientError && e.kind === "cancelled",
          );
          await expect(providerRef.listModels(ac.signal)).rejects.toSatisfy(
            (e: unknown) => e instanceof LlmClientError && e.kind === "cancelled",
          );
        }
      },
    );
  });

  it("transcribe refuses a request of the wrong types", async () => {
    const profile = ProviderProfile.create({
      id: "transcribe-types",
      kind: "openai_compatible",
      base_url: "http://127.0.0.1:1",
    });
    using provider = createProvider(profile);
    const audio = { kind: "base64", media_type: "audio/wav", data: "UklGRg==" };
    for (const fields of [
      { audio: "UklGRg==" },
      { audio: { ...audio, data: 1 } },
      { audio, languages: "en" },
      { audio, prompt: 1 },
      { audio, word_timestamps: "yes" },
    ]) {
      const request = { model: "m", ...fields } as unknown as TranscriptionRequest;
      await expect(provider.transcriber?.transcribe(request)).rejects.toMatchObject({
        kind: "configuration",
      });
    }
  });

  it("generateImage refuses a request of the wrong types", async () => {
    const profile = ProviderProfile.create({
      id: "image-types",
      kind: "openai_compatible",
      base_url: "http://127.0.0.1:1",
    });
    using provider = createProvider(profile);
    for (const fields of [
      { prompt: 1 },
      { size: "1024x1024" },
      { size: { width: 1024 } },
      { size: { width: 1.5, height: 1 } },
      { count: "2" },
      { output_format: "gif" },
      { background: 1 },
      { images: "iVBORw0KGgo=" },
    ]) {
      const request = { model: "m", prompt: "a circle", ...fields } as unknown as ImageRequest;
      await expect(provider.imageGenerator?.generateImage(request)).rejects.toMatchObject({
        kind: "configuration",
      });
    }
  });

  it("embed refuses inputs that are not texts and dimensions that are not whole", async () => {
    const profile = ProviderProfile.create({
      id: "embed-types",
      kind: "openai_compatible",
      base_url: "http://127.0.0.1:1",
    });
    using provider = createProvider(profile);
    const numbers = [1, 2] as unknown as string[];
    for (const request of [
      { model: "m", inputs: numbers },
      { model: "m", inputs: ["a"], dimensions: 2.5 },
    ]) {
      await expect(provider.embedder?.embed(request)).rejects.toMatchObject({
        kind: "configuration",
      });
    }
  });

  it("RecordingProvider.close() closes its inner provider and ReplayProvider.close() fails closed", async () => {
    let requestCount = 0;
    await withMockServer(
      (_req, res) => {
        requestCount += 1;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            model: "m",
            choices: [
              { index: 0, message: { role: "assistant", content: "recorded" }, finish_reason: "stop" },
            ],
            usage: { prompt_tokens: 2, completion_tokens: 1 },
          }),
        );
      },
      async (baseUrl) => {
        const profile = ProviderProfile.create({
          id: "rec-close",
          kind: "openai_compatible",
          base_url: baseUrl,
        });
        const req = createRequest({
          model: "m",
          max_tokens: 16,
          messages: [userMessage("hi")],
        });

        using cred = ProviderCredential.apiKey("sk-rec-close-canary");
        const inner = createProvider(profile, cred);
        let cassette;
        let embedder;
        let transcriber;
        let imageGenerator;
        {
          using recorder = new RecordingProvider(inner);
          embedder = recorder.embedder;
          expect(embedder).toBe(inner.embedder);
          transcriber = recorder.transcriber;
          expect(transcriber).toBe(inner.transcriber);
          imageGenerator = recorder.imageGenerator;
          expect(imageGenerator).toBe(inner.imageGenerator);
          const resp = await recorder.chat!.dispatch(req);
          expect(resp.content).toEqual([{ kind: "text", text: "recorded" }]);
          cassette = recorder.toCassette("close-test");
        }

        // Disposing RecordingProvider must have closed inner provider (0 new network calls).
        const countAfterClose = requestCount;
        await expect(embedder?.embed({ model: "m", inputs: ["hi"] })).rejects.toMatchObject({
          kind: "configuration",
        });
        const audio = { kind: "base64", media_type: "audio/wav", data: "UklGRg==" } as const;
        await expect(transcriber?.transcribe({ model: "m", audio })).rejects.toMatchObject({
          kind: "configuration",
        });
        await expect(
          imageGenerator?.generateImage({ model: "m", prompt: "a circle" }),
        ).rejects.toMatchObject({ kind: "configuration" });
        await expect(inner.chat!.dispatch(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );
        await expect(inner.chat!.dispatchStream(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );
        await expect(inner.listModels()).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );
        expect(requestCount).toBe(countAfterClose);

        // ReplayProvider.close() is idempotent and fails closed on subsequent ops.
        const replayer = ReplayProvider.fromCassette("openai_compatible", cassette);
        replayer.close();
        expect(() => replayer.close()).not.toThrow();
        await expect(replayer.chat.dispatch(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );
        await expect(replayer.chat.dispatchStream(req)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );
        await expect(replayer.listModels()).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "configuration",
        );
        const ac = new AbortController();
        ac.abort();
        await expect(replayer.chat.dispatch(req, ac.signal)).rejects.toSatisfy(
          (e: unknown) => e instanceof LlmClientError && e.kind === "cancelled",
        );
      },
    );
  });
});

describe("credentials are passed at provider construction", () => {
  const isConfiguration = (e: unknown): boolean =>
    e instanceof LlmClientError && e.kind === "configuration";

  it("refuses a hosted kind without a credential", () => {
    for (const kind of ["openai", "gemini", "anthropic", "openrouter"] as const) {
      const profile = ProviderProfile.create({ id: "hosted", kind });
      expect(profile.allowsAuthless).toBe(false);
      let caught: unknown;
      try {
        createProvider(profile);
      } catch (e) {
        caught = e;
      }
      expect(isConfiguration(caught)).toBe(true);
    }
  });

  it("refuses a remote openai_compatible profile without a credential", () => {
    const profile = ProviderProfile.create({
      id: "remote",
      kind: "openai_compatible",
      base_url: "https://example.com",
    });
    expect(profile.allowsAuthless).toBe(false);
    expect(() => createProvider(profile)).toThrow(/requires a credential/);
  });

  it("builds a loopback openai_compatible provider without a credential", () => {
    const profile = ProviderProfile.create({
      id: "local",
      kind: "openai_compatible",
      base_url: "http://127.0.0.1:11434",
    });
    expect(profile.allowsAuthless).toBe(true);
    const provider = createProvider(profile);
    expect(provider.authMode()).toBe("unspecified");
    provider.close();
  });

  it("builds two providers from one profile and one credential", () => {
    const profile = ProviderProfile.create({ id: "or", kind: "openrouter" });
    const credential = ProviderCredential.apiKey("sk-one-key-two-providers");
    const first = createProvider(profile, credential);
    const second = createProvider(profile, credential);
    expect(first.authMode()).toBe("api_key");
    expect(second.authMode()).toBe("api_key");
    first.close();
    second.close();
    credential.close();
  });
});

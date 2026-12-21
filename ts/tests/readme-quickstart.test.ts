import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http, { type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  anthropic,
  collectStream,
  createProvider,
  createRequest,
  decisionAnswer,
  gemini,
  openai,
  parseModelSpec,
  ProviderCredential,
  ProviderProfile,
  RecordingProvider,
  refuseAmbiguousRoutes,
  ReplayProvider,
  resolveModelRoute,
  responseParseJson,
  responseText,
  responseToolUses,
  systemMessage,
  systemOne,
  toAssistantMessage,
  toolResultBlock,
  toolResultsMessage,
  userMessage,
  type ToolDefinition,
} from "../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const README_PATH = join(__dirname, "../README.md");

async function withLoopbackServer(
  handler: (req: IncomingMessage, body: string, res: ServerResponse) => void,
  run: (baseUrl: string) => Promise<void>,
): Promise<void> {
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => {
      handler(req, Buffer.concat(chunks).toString("utf8"), res);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address() as AddressInfo;
  try {
    await run(`http://127.0.0.1:${addr.port}`);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

describe("ts/README.md quickstart snippets", () => {
  it("runs the unary quickstart snippet", async () => {
    await withLoopbackServer(
      (req, _body, res) => {
        if (req.method === "POST" && req.url === "/v1/responses") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              id: "resp_1",
              model: "gpt-6-luna",
              status: "completed",
              output: [
                {
                  type: "message",
                  role: "assistant",
                  content: [
                    {
                      type: "output_text",
                      text: "RFC 8785 defines canonical JSON serialization.",
                    },
                  ],
                },
              ],
              usage: { input_tokens: 12, output_tokens: 9 },
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        using provider = openai("sk-readme-test", { base_url: baseUrl });
        const chat = provider.chat;
        if (chat === undefined) {
          throw new Error("the provider has no chat");
        }
        const response = await chat.dispatch(
          createRequest({
            model: "gpt-6-luna",
            max_tokens: 256,
            messages: [
              systemMessage("Be concise."),
              userMessage("Explain RFC 8785 in one sentence."),
            ],
          }),
        );
        expect(responseText(response)).toBe("RFC 8785 defines canonical JSON serialization.");
        expect(response.usage).toEqual({
          input_tokens: 12,
          output_tokens: 9,
          cached_tokens: 0,
        });
      },
    );
  });

  it("runs the decisions snippet", async () => {
    await withLoopbackServer(
      (req, _body, res) => {
        if (req.method === "POST" && req.url === "/v1/systemone" && req.headers.authorization === undefined) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              model: "laya",
              answers: {
                refund: { type: "noul", noul: 0.875 },
                topic: {
                  type: "choice",
                  choice: "delivery",
                  probabilities: { delivery: 0.75, billing: 0.125, other: 0.125 },
                  confidence: 0.5,
                },
                urgency: { type: "score", score: 1.25, probabilities: { "0": 0.125, "1": 0.5, "2": 0.375 } },
              },
              usage: { input_tokens: 130, output_tokens: 0 },
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        using provider = systemOne(undefined, { base_url: baseUrl });
        const decider = provider.decider;
        if (decider === undefined) {
          throw new Error("the provider has no decider");
        }
        const response = await decider.decide({
          model: "hf.co/ggml-org/Laya-GGUF:latest",
          state: {
            kind: "text",
            text: "A customer writes: my parcel never arrived and I want my money back.",
          },
          questions: [
            { kind: "yes_no", id: "refund", instructions: "Does the customer ask for a refund?" },
            {
              kind: "choice",
              id: "topic",
              instructions: "What is the message about?",
              options: [
                { name: "delivery", description: "Shipping and delivery" },
                { name: "billing" },
                { name: "other" },
              ],
            },
            {
              kind: "score",
              id: "urgency",
              instructions: "How urgent is the message?",
              levels: ["low", "medium", "high"],
            },
          ],
        });
        const topic = decisionAnswer(response, "topic");
        expect(topic?.kind === "choice" ? topic.choice : undefined).toBe("delivery");
        expect(topic?.kind === "choice" ? topic.probabilities : undefined).toEqual([
          { name: "delivery", probability: 0.75 },
          { name: "billing", probability: 0.125 },
          { name: "other", probability: 0.125 },
        ]);
        expect(response.answers.map((answer) => answer.id)).toEqual(["refund", "topic", "urgency"]);
      },
    );
  });

  it("runs the streaming collectStream snippet", async () => {
    await withLoopbackServer(
      (req, _body, res) => {
        if (req.method === "POST" && req.url === "/v1/messages") {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.write(
            'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-sonnet-4-6","usage":{"input_tokens":8,"output_tokens":0}}}\n\n',
          );
          res.write(
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
          );
          res.write(
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Same bytes every run"}}\n\n',
          );
          res.write(
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
          );
          res.write(
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}\n\n',
          );
          res.end();
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        using provider = anthropic("sk-ant-readme-test", { base_url: baseUrl });
        const chat = provider.chat;
        if (chat === undefined) {
          throw new Error("the provider has no chat");
        }
        const controller = new AbortController();
        const stream = await chat.dispatchStream(
          createRequest({
            model: "claude-sonnet-4-6",
            max_tokens: 512,
            messages: [userMessage("Write a haiku about deterministic tests.")],
          }),
          controller.signal,
        );

        let streamedText = "";
        const finalResponse = await collectStream(stream, (chunk) => {
          if (chunk.kind === "text_delta") {
            streamedText += chunk.text;
          }
        });

        expect(streamedText).toBe("Same bytes every run");
        expect(responseText(finalResponse)).toBe("Same bytes every run");
        expect(finalResponse.finish_reason).toEqual({ kind: "end_turn" });
      },
    );
  });

  it("runs the multi-turn tool replay snippet", async () => {
    let turn = 0;
    await withLoopbackServer(
      (req, body, res) => {
        if (req.method === "POST" && req.url === "/v1/responses") {
          turn += 1;
          res.writeHead(200, { "content-type": "application/json" });
          if (turn === 1) {
            res.end(
              JSON.stringify({
                id: "resp_tool_1",
                model: "gpt-6-luna",
                status: "completed",
                output: [
                  {
                    type: "function_call",
                    call_id: "call_oslo",
                    name: "get_weather",
                    arguments: '{"city":"Oslo"}',
                  },
                ],
                usage: { input_tokens: 20, output_tokens: 10 },
              }),
            );
          } else {
            const parsed = JSON.parse(body) as { input: Array<Record<string, unknown>> };
            const hasOutput = parsed.input.some(
              (item) => item["type"] === "function_call_output" && item["call_id"] === "call_oslo",
            );
            expect(hasOutput).toBe(true);
            res.end(
              JSON.stringify({
                id: "resp_tool_2",
                model: "gpt-6-luna",
                status: "completed",
                output: [
                  {
                    type: "message",
                    role: "assistant",
                    content: [{ type: "output_text", text: "It is 4C and clear in Oslo." }],
                  },
                ],
                usage: { input_tokens: 30, output_tokens: 11 },
              }),
            );
          }
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        using provider = openai("sk-readme-tool", { base_url: baseUrl });
        const chat = provider.chat;
        if (chat === undefined) {
          throw new Error("the provider has no chat");
        }
        const getWeather: ToolDefinition = {
          name: "get_weather",
          description: "Fetch current weather for a city",
          input_schema: {
            type: "object",
            additionalProperties: false,
            required: ["city"],
            properties: {
              city: { type: "string" },
            },
          },
        };

        const prompt = userMessage("What is the weather in Oslo?");
        const firstTurn = await chat.dispatch(
          createRequest({
            model: "gpt-6-luna",
            max_tokens: 256,
            messages: [prompt],
            tools: [getWeather],
            tool_choice: { kind: "auto" },
          }),
        );

        const toolCalls = responseToolUses(firstTurn);
        expect(toolCalls).toHaveLength(1);
        const results = toolCalls.map((call) =>
          toolResultBlock(call, JSON.stringify({ temp_c: 4, condition: "clear" })),
        );
        const followUp = await chat.dispatch(
          createRequest({
            model: "gpt-6-luna",
            max_tokens: 256,
            messages: [prompt, toAssistantMessage(firstTurn), toolResultsMessage(results)],
            tools: [getWeather],
          }),
        );
        expect(responseText(followUp)).toBe("It is 4C and clear in Oslo.");
      },
    );
  });

  it("runs the structured outputs responseParseJson snippet", async () => {
    await withLoopbackServer(
      (req, _body, res) => {
        if (req.method === "POST" && req.url?.includes(":generateContent")) {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              modelVersion: "gemini-3.5-flash-lite",
              candidates: [
                {
                  content: {
                    role: "model",
                    parts: [{ text: '{"capital":"Oslo","iso2":"NO"}' }],
                  },
                  finishReason: "STOP",
                },
              ],
              usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 8 },
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        using provider = gemini("gem-readme-test", { base_url: baseUrl });
        const chat = provider.chat;
        if (chat === undefined) {
          throw new Error("the provider has no chat");
        }
        const response = await chat.dispatch(
          createRequest({
            model: "gemini-3.5-flash-lite",
            max_tokens: 256,
            messages: [userMessage("Return the capital and ISO code of Norway.")],
            response_format: {
              kind: "json_schema",
              name: "country_info",
              schema: {
                type: "object",
                additionalProperties: false,
                required: ["capital", "iso2"],
                properties: {
                  capital: { type: "string" },
                  iso2: { type: "string" },
                },
              },
            },
          }),
        );
        expect(responseParseJson(response)).toEqual({ capital: "Oslo", iso2: "NO" });
      },
    );
  });

  it("runs the cassette recording and replay snippet", async () => {
    await withLoopbackServer(
      (req, _body, res) => {
        if (req.method === "POST" && req.url === "/v1/responses") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              id: "resp_cassette",
              model: "gpt-6-luna",
              status: "completed",
              output: [
                {
                  type: "message",
                  role: "assistant",
                  content: [{ type: "output_text", text: "Hello!" }],
                },
              ],
              usage: { input_tokens: 4, output_tokens: 2 },
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        using live = openai("sk-readme-cassette", { base_url: baseUrl });
        using recorder = new RecordingProvider(live);

        const request = createRequest({
          model: "gpt-6-luna",
          max_tokens: 128,
          messages: [userMessage("Say hello.")],
        });

        const recordingChat = recorder.chat;
        if (recordingChat === undefined) {
          throw new Error("the recorded provider has no chat");
        }
        const liveResponse = await recordingChat.dispatch(request);
        const cassette = recorder.toCassette("hello-turn-1");

        using replayer = ReplayProvider.fromCassette("openai", cassette);
        const replayedResponse = await replayer.chat.dispatch(request);
        expect(responseText(liveResponse)).toBe(responseText(replayedResponse));
      },
    );
  });

  it("runs the multi-provider routing and listModels snippet", async () => {
    await withLoopbackServer(
      (req, _body, res) => {
        if (req.method === "GET" && req.url === "/v1/models?limit=1000") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              data: [{ id: "claude-sonnet-4-6", display_name: "Claude Sonnet 4.6" }],
              has_more: false,
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      },
      async (baseUrl) => {
        const profiles = [
          ProviderProfile.create({
            id: "openai-main",
            kind: "openai",
            serves: ["gpt-6-luna"],
          }),
          ProviderProfile.create({
            id: "gemini-main",
            kind: "gemini",
            serves: ["gemini-3.5-flash-lite"],
          }),
          ProviderProfile.create({
            id: "anthropic-main",
            kind: "anthropic",
            base_url: baseUrl,
            serves: ["claude-sonnet-4-6"],
          }),
        ];

        const catalog = [
          parseModelSpec({
            provider: "openai",
            id: "gpt-6-luna",
            aliases: ["luna"],
            context_window: 200_000,
            max_output: 16_384,
            capabilities: ["streaming", "tool_use", "structured_outputs"],
          }),
          parseModelSpec({
            provider: "gemini",
            id: "gemini-3.5-flash-lite",
            aliases: ["flash-lite"],
            context_window: 1_048_576,
            max_output: 65_536,
            capabilities: ["streaming", "tool_use", "structured_outputs"],
          }),
          parseModelSpec({
            provider: "anthropic",
            id: "claude-sonnet-4-6",
            aliases: ["sonnet"],
            context_window: 200_000,
            max_output: 16_384,
            capabilities: ["streaming", "tool_use", "structured_outputs"],
          }),
        ];

        refuseAmbiguousRoutes(catalog, profiles);
        const route = resolveModelRoute("sonnet", catalog, profiles);
        expect(route).toEqual({
          profile_id: "anthropic-main",
          canonical_model: "claude-sonnet-4-6",
        });

        const selected = profiles.find((p) => p.id === route.profile_id)!;
        using credential = ProviderCredential.apiKey("sk-ant-readme-route");
        using provider = createProvider(selected, credential);
        const models = await provider.listModels();
        expect(models.map((m) => m.id)).toEqual(["claude-sonnet-4-6"]);
      },
    );
  });

  it("typechecks every verbatim TypeScript code block in ts/README.md", () => {
    const readme = readFileSync(README_PATH, "utf8");
    const tsBlocks = [...readme.matchAll(/```ts\n([\s\S]*?)```/g)].map((m) => m[1] ?? "");
    expect(tsBlocks).toHaveLength(8);

    const combined = tsBlocks.join("\n");
    expect(combined).toContain('"gpt-6-luna"');
    expect(combined).toContain('"gemini-3.5-flash-lite"');
    expect(combined).toContain('"claude-sonnet-4-6"');
    expect(combined).toContain("collectStream(");
    expect(combined).toContain("responseText(");
    expect(combined).toContain("responseToolUses(");
    expect(combined).toContain("toAssistantMessage(");
    expect(combined).toContain("toolResultsMessage(");
    expect(combined).toContain("responseParseJson(");
    expect(combined).toContain("resolveModelRoute(");
    expect(combined).toContain("provider.listModels()");
    expect(combined).toContain("new ResilientRetry(");
    expect(combined).toContain("new AimdLimiter(");
    expect(combined).toContain("decider.decide(");

    const tsRoot = join(__dirname, "..");
    const tscBin = join(tsRoot, "node_modules/.bin/tsc");
    const scratch = mkdtempSync(join(tmpdir(), "llm-client-readme-check-"));
    try {
      const snippetFiles: string[] = [];
      for (let i = 0; i < tsBlocks.length; i++) {
        const snippetPath = join(scratch, `snippet-${i + 1}.mts`);
        writeFileSync(snippetPath, tsBlocks[i]!, "utf8");
        snippetFiles.push(snippetPath);
      }
      const tsconfigPath = join(scratch, "tsconfig.json");
      writeFileSync(
        tsconfigPath,
        JSON.stringify(
          {
            compilerOptions: {
              target: "ES2024",
              lib: ["ES2024", "ES2025.Promise"],
              module: "NodeNext",
              moduleResolution: "NodeNext",
              strict: true,
              noUncheckedIndexedAccess: true,
              exactOptionalPropertyTypes: true,
              verbatimModuleSyntax: true,
              skipLibCheck: true,
              noEmit: true,
              types: ["node"],
              typeRoots: [join(tsRoot, "node_modules/@types")],
              paths: {
                "@descoped/llm-client": [join(tsRoot, "src/index.ts")],
              },
            },
            files: snippetFiles,
          },
          null,
          2,
        ),
        "utf8",
      );
      try {
        execFileSync(tscBin, ["-p", tsconfigPath], { encoding: "utf8", stdio: "pipe" });
      } catch (err) {
        const e = err as { stdout?: string; stderr?: string };
        throw new Error(`README snippet typecheck failed:\n${e.stdout ?? ""}\n${e.stderr ?? ""}`);
      }
    } finally {
      rmSync(scratch, { recursive: true, force: true });
    }
  });
});

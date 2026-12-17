import { type ChildProcess, execFileSync, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { describe, expect, it, onTestFinished } from "vitest";
import {
  createProvider,
  createRequest,
  ProviderCredential,
  ProviderProfile,
  StreamAggregator,
  systemMessage,
  userMessage,
  type ClientOptions,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type LlmProvider,
  type ToolDefinition,
} from "../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../..");

const SYSTEM_PROMPT = "You are a concise test assistant.";
const ALLOWED_TEXT_FINISH_REASONS: ReadonlySet<FinishReason["kind"]> = new Set([
  "end_turn",
  "max_tokens",
  "stop_sequence",
]);

const WEATHER_TOOL: ToolDefinition = {
  name: "get_weather",
  description: "Return the current weather for a city.",
  input_schema: {
    type: "object",
    properties: {
      city: { type: "string", description: "City name" },
    },
    required: ["city"],
    additionalProperties: false,
  },
};

const WEATHER_TOOL_OUTPUT = '{"city":"Oslo","temp_c":2,"condition":"clear"}';

const SMOKE_ANSWER_SCHEMA: JsonObject = {
  type: "object",
  properties: {
    ok: { type: "boolean" },
    answer: { type: "integer" },
  },
  required: ["ok", "answer"],
  additionalProperties: false,
};

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function concatText(content: readonly ContentBlock[]): string {
  let out = "";
  for (const block of content) {
    if (block.kind === "text") {
      out += block.text;
    }
  }
  return out;
}

function envNonEmpty(name: string): string | undefined {
  const raw = process.env[name];
  if (raw === undefined) {
    return undefined;
  }
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

class TckServerGuard {
  readonly #child: ChildProcess;
  readonly baseUrl: string;

  private constructor(child: ChildProcess, baseUrl: string) {
    this.#child = child;
    this.baseUrl = baseUrl;
  }

  static async start(repoRoot: string, wireDir: string): Promise<TckServerGuard> {
    const manifest = join(repoRoot, "tck/server/Cargo.toml");
    const bin = join(repoRoot, "tck/server/target/debug/llm-client-tck-server");
    execFileSync("cargo", ["build", "--quiet", "--locked", "--manifest-path", manifest], {
      stdio: "inherit",
    });

    const child = existsSync(bin)
      ? spawn(bin, ["--wire-dir", wireDir, "--port", "0"], {
          stdio: ["ignore", "pipe", "pipe"],
        })
      : spawn(
          "cargo",
          [
            "run",
            "--quiet",
            "--locked",
            "--manifest-path",
            manifest,
            "--",
            "--wire-dir",
            wireDir,
            "--port",
            "0",
          ],
          { stdio: ["ignore", "pipe", "pipe"] },
        );

    const stdout = child.stdout;
    if (stdout === null || child.stderr === null) {
      child.kill();
      throw new Error("tck-server stdio unavailable");
    }
    // Forwarded, never inherited: an inherited stderr is the vitest worker's pipe to the vitest main process, and a
    // server that outlives a terminated worker would keep that pipe open, so the run would never end.
    child.stderr.pipe(process.stderr);

    const url = await new Promise<string>((resolveUrl, rejectUrl) => {
      const rl = createInterface({ input: stdout });
      const cleanup = (): void => {
        rl.close();
        child.off("exit", onExit);
        child.off("error", onError);
      };
      const onExit = (code: number | null): void => {
        cleanup();
        rejectUrl(new Error(`tck-server exited early with code ${String(code)}`));
      };
      const onError = (err: Error): void => {
        cleanup();
        rejectUrl(err);
      };
      child.once("exit", onExit);
      child.once("error", onError);
      rl.once("line", (line) => {
        cleanup();
        const trimmed = line.trim();
        if (!trimmed.startsWith("TCK_SERVER_URL=")) {
          rejectUrl(new Error(`unexpected tck-server startup line: ${JSON.stringify(line)}`));
          return;
        }
        resolveUrl(trimmed.slice("TCK_SERVER_URL=".length));
      });
    });

    const guard = new TckServerGuard(child, url);
    // Also when the test times out: its own `finally` never runs while it is stuck.
    onTestFinished(() => guard.stop());
    return guard;
  }

  async stop(): Promise<void> {
    if (this.#child.exitCode === null && !this.#child.killed) {
      this.#child.kill("SIGKILL");
      await new Promise<void>((res) => {
        this.#child.once("exit", () => res());
      });
    }
  }
}

export async function runSmokeTarget(
  provider: LlmProvider,
  targetName: string,
  model: string,
): Promise<void> {
  // 1. unary_text
  const pongRequest = createRequest({
    model,
    messages: [systemMessage(SYSTEM_PROMPT), userMessage("Reply with exactly the single word PONG.")],
    max_tokens: 64,
  });

  const unaryResp = await provider.dispatch(pongRequest);
  expect(unaryResp.model_id.trim().length, `${targetName} unary_text: non-empty model_id`).toBeGreaterThan(0);
  expect(concatText(unaryResp.content).trim().length, `${targetName} unary_text: non-empty text`).toBeGreaterThan(0);
  expect(unaryResp.usage.input_tokens, `${targetName} unary_text: input_tokens > 0`).toBeGreaterThan(0);
  expect(unaryResp.usage.output_tokens, `${targetName} unary_text: output_tokens > 0`).toBeGreaterThan(0);
  expect(
    ALLOWED_TEXT_FINISH_REASONS.has(unaryResp.finish_reason.kind),
    `${targetName} unary_text: finish_reason ${unaryResp.finish_reason.kind}`,
  ).toBe(true);

  // 2. stream_text
  const stream = await provider.dispatchStream(pongRequest);
  const aggregator = new StreamAggregator();
  let textDeltaCount = 0;
  for await (const chunk of stream) {
    if (chunk.kind === "text_delta") {
      textDeltaCount += 1;
    }
    aggregator.push(chunk);
  }
  const streamResp = aggregator.finalize();
  expect(textDeltaCount, `${targetName} stream_text: >= 1 text_delta chunk`).toBeGreaterThanOrEqual(1);
  expect(streamResp.model_id.trim().length, `${targetName} stream_text: non-empty model_id`).toBeGreaterThan(0);
  expect(concatText(streamResp.content).trim().length, `${targetName} stream_text: non-empty text`).toBeGreaterThan(0);
  expect(
    ALLOWED_TEXT_FINISH_REASONS.has(streamResp.finish_reason.kind),
    `${targetName} stream_text: finish_reason ${streamResp.finish_reason.kind}`,
  ).toBe(true);

  // 3. tool_roundtrip
  const toolPrompt = "Use the get_weather tool to check the weather in Oslo.";
  const turn1Req = createRequest({
    model,
    messages: [systemMessage(SYSTEM_PROMPT), userMessage(toolPrompt)],
    max_tokens: 256,
    tools: [WEATHER_TOOL],
    tool_choice: { kind: "tool", name: "get_weather" },
  });

  const turn1Resp = await provider.dispatch(turn1Req);
  const toolUseBlocks = turn1Resp.content.filter(
    (block): block is Extract<ContentBlock, { kind: "tool_use" }> => block.kind === "tool_use",
  );
  const matchingWeatherCalls = toolUseBlocks.filter(
    (block) =>
      block.id.trim().length > 0 &&
      block.name === "get_weather" &&
      isPlainObject(block.input),
  );
  expect(
    matchingWeatherCalls.length,
    `${targetName} tool_roundtrip turn 1: at least one valid get_weather tool_use block`,
  ).toBeGreaterThanOrEqual(1);

  const toolResultBlocks: ContentBlock[] = toolUseBlocks.map((block) => ({
    kind: "tool_result",
    tool_use_id: block.id,
    output: WEATHER_TOOL_OUTPUT,
    is_error: false,
  }));

  const turn2Req = createRequest({
    model,
    messages: [
      systemMessage(SYSTEM_PROMPT),
      userMessage(toolPrompt),
      { role: "assistant", content: turn1Resp.content },
      { role: "user", content: toolResultBlocks },
    ],
    max_tokens: 128,
    tools: [WEATHER_TOOL],
    tool_choice: { kind: "none" },
  });

  const turn2Resp = await provider.dispatch(turn2Req);
  expect(
    concatText(turn2Resp.content).trim().length,
    `${targetName} tool_roundtrip turn 2: non-empty text`,
  ).toBeGreaterThan(0);
  expect(
    ALLOWED_TEXT_FINISH_REASONS.has(turn2Resp.finish_reason.kind),
    `${targetName} tool_roundtrip turn 2: finish_reason ${turn2Resp.finish_reason.kind}`,
  ).toBe(true);

  // 4. structured_output
  const structuredReq = createRequest({
    model,
    messages: [
      systemMessage(SYSTEM_PROMPT),
      userMessage("Return JSON with ok set to true and answer set to 42."),
    ],
    max_tokens: 128,
    response_format: {
      kind: "json_schema",
      name: "smoke_answer",
      schema: SMOKE_ANSWER_SCHEMA,
    },
  });

  const structuredResp = await provider.dispatch(structuredReq);
  const structuredText = concatText(structuredResp.content).trim();
  let parsed: unknown;
  try {
    parsed = JSON.parse(structuredText);
  } catch (err) {
    throw new Error(
      `${targetName} structured_output: failed to parse JSON (${err instanceof Error ? err.message : String(err)}): ${structuredText}`,
    );
  }
  expect(isPlainObject(parsed), `${targetName} structured_output: JSON object`).toBe(true);
  if (isPlainObject(parsed)) {
    expect(parsed["ok"], `${targetName} structured_output: ok === true`).toBe(true);
    expect(parsed["answer"], `${targetName} structured_output: answer === 42`).toBe(42);
  }

  // 5. list_models
  const models = await provider.listModels();
  expect(models.length, `${targetName} list_models: at least one model`).toBeGreaterThan(0);
  for (const info of models) {
    expect(info.id.trim().length, `${targetName} list_models: non-empty id`).toBeGreaterThan(0);
    expect(info.capabilities.size, `${targetName} list_models: ${info.id} has capabilities`).toBeGreaterThan(0);
  }
}

interface SelftestScenario {
  readonly scenarioId: string;
  readonly targetName: string;
  readonly model: string;
  readonly build: (baseUrl: string) => {
    profile: ProviderProfile;
    credential: ProviderCredential | undefined;
  };
}

const SELFTEST_SCENARIOS: readonly SelftestScenario[] = [
  {
    scenarioId: "smoke/openai",
    targetName: "selftest:openai",
    model: "gpt-6-luna",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-openai",
        kind: "openai",
        base_url: baseUrl,
      }),
      credential: ProviderCredential.apiKey("sk-smoke-openai"),
    }),
  },
  {
    scenarioId: "smoke/gemini",
    targetName: "selftest:gemini",
    model: "gemini-3.5-flash-lite",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-gemini",
        kind: "gemini",
        base_url: baseUrl,
      }),
      credential: ProviderCredential.apiKey("AIza-smoke-gemini"),
    }),
  },
  {
    scenarioId: "smoke/anthropic",
    targetName: "selftest:anthropic",
    model: "claude-sonnet-4-6",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-anthropic",
        kind: "anthropic",
        base_url: baseUrl,
      }),
      credential: ProviderCredential.apiKey("sk-ant-smoke"),
    }),
  },
  {
    scenarioId: "smoke/openrouter",
    targetName: "selftest:openrouter",
    model: "openai/gpt-6-luna",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-openrouter",
        kind: "openrouter",
        base_url: baseUrl,
      }),
      credential: ProviderCredential.apiKey("sk-or-smoke"),
    }),
  },
  {
    scenarioId: "smoke/azure",
    targetName: "selftest:azure",
    model: "gpt-6-luna",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-azure",
        kind: "openai_compatible",
        base_url: baseUrl,
        deployment: "gpt-6-luna",
        api_version: "2025-04-01-preview",
      }),
      credential: ProviderCredential.apiKey("az-smoke-key"),
    }),
  },
  {
    scenarioId: "smoke/compat",
    targetName: "selftest:compat",
    model: "llama3.3",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-compat",
        kind: "openai_compatible",
        base_url: baseUrl,
      }),
      credential: undefined,
    }),
  },
];

interface LiveTargetConfig {
  readonly targetName: string;
  readonly model: string;
  readonly build: () => {
    profile: ProviderProfile;
    credential: ProviderCredential | undefined;
  };
}

function discoverLiveTargets(): LiveTargetConfig[] {
  const targets: LiveTargetConfig[] = [];

  // 1. openai
  const openaiKey = envNonEmpty("OPENAI_API_KEY");
  if (openaiKey !== undefined) {
    const model = envNonEmpty("SMOKE_OPENAI_MODEL") ?? "gpt-6-luna";
    const baseUrl = envNonEmpty("SMOKE_OPENAI_BASE_URL");
    targets.push({
      targetName: "live:openai",
      model,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-openai",
          kind: "openai",
          ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
        }),
        credential: ProviderCredential.apiKey(openaiKey),
      }),
    });
  }

  // 2. gemini
  const geminiKey = envNonEmpty("GEMINI_API_KEY") ?? envNonEmpty("GOOGLE_API_KEY");
  if (geminiKey !== undefined) {
    const model = envNonEmpty("SMOKE_GEMINI_MODEL") ?? "gemini-3.5-flash-lite";
    const baseUrl = envNonEmpty("SMOKE_GEMINI_BASE_URL");
    targets.push({
      targetName: "live:gemini",
      model,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-gemini",
          kind: "gemini",
          ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
        }),
        credential: ProviderCredential.apiKey(geminiKey),
      }),
    });
  }

  // 3. anthropic
  const anthropicKey = envNonEmpty("ANTHROPIC_API_KEY");
  if (anthropicKey !== undefined) {
    const model = envNonEmpty("SMOKE_ANTHROPIC_MODEL") ?? "claude-sonnet-4-6";
    const baseUrl = envNonEmpty("SMOKE_ANTHROPIC_BASE_URL");
    targets.push({
      targetName: "live:anthropic",
      model,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-anthropic",
          kind: "anthropic",
          ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
        }),
        credential: ProviderCredential.apiKey(anthropicKey),
      }),
    });
  }

  // 4. openrouter
  const openrouterKey = envNonEmpty("OPENROUTER_API_KEY");
  if (openrouterKey !== undefined) {
    const model = envNonEmpty("SMOKE_OPENROUTER_MODEL") ?? "openai/gpt-6-luna";
    const baseUrl = envNonEmpty("SMOKE_OPENROUTER_BASE_URL");
    targets.push({
      targetName: "live:openrouter",
      model,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-openrouter",
          kind: "openrouter",
          ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
        }),
        credential: ProviderCredential.apiKey(openrouterKey),
      }),
    });
  }

  // 5. azure
  const azureKey = envNonEmpty("AZURE_OPENAI_API_KEY");
  const azureEndpoint = envNonEmpty("AZURE_OPENAI_ENDPOINT");
  const azureDeployment = envNonEmpty("AZURE_OPENAI_DEPLOYMENT");
  if (azureKey !== undefined && azureEndpoint !== undefined && azureDeployment !== undefined) {
    const apiVersion = envNonEmpty("SMOKE_AZURE_API_VERSION") ?? "2025-04-01-preview";
    const model = envNonEmpty("SMOKE_AZURE_MODEL") ?? azureDeployment;
    targets.push({
      targetName: "live:azure",
      model,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-azure",
          kind: "openai_compatible",
          base_url: azureEndpoint,
          deployment: azureDeployment,
          api_version: apiVersion,
        }),
        credential: ProviderCredential.apiKey(azureKey),
      }),
    });
  }

  // 6. compat
  const compatBaseUrl = envNonEmpty("SMOKE_COMPAT_BASE_URL");
  const compatModel = envNonEmpty("SMOKE_COMPAT_MODEL");
  if (compatBaseUrl !== undefined && compatModel !== undefined) {
    const compatKey = envNonEmpty("SMOKE_COMPAT_API_KEY");
    targets.push({
      targetName: "live:compat",
      model: compatModel,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-compat",
          kind: "openai_compatible",
          base_url: compatBaseUrl,
        }),
        credential: compatKey !== undefined ? ProviderCredential.apiKey(compatKey) : undefined,
      }),
    });
  }

  return targets;
}

// Each loopback step answers in milliseconds. Bounding every call well inside the test's timeout makes a stall fail
// with the step and phase it stopped at (`upstream_timeout`, an aborted fetch), not with the bare test timeout.
const SELFTEST_STEP_MS = 5_000;
const SELFTEST_OPTIONS: ClientOptions = {
  connectTimeoutMs: SELFTEST_STEP_MS,
  awaitingResponseMs: SELFTEST_STEP_MS,
  streamIdleMs: SELFTEST_STEP_MS,
  unaryDeadlineMs: SELFTEST_STEP_MS,
};

describe("@descoped/llm-client live smoke harness", () => {
  it(
    "smoke harness loopback selftest",
    async () => {
      const server = await TckServerGuard.start(
        REPO_ROOT,
        join(REPO_ROOT, "tck/smoke-selftest"),
      );
      try {
        for (const scenario of SELFTEST_SCENARIOS) {
          const beginRes = await fetch(`${server.baseUrl}/__tck/session`, {
            method: "POST",
            signal: AbortSignal.timeout(SELFTEST_STEP_MS),
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ scenario_id: scenario.scenarioId }),
          });
          const begin = (await beginRes.json()) as { session_id?: string; base_url?: string };
          if (!begin.session_id || !begin.base_url) {
            throw new Error(
              `missing session_id/base_url for ${scenario.scenarioId}: ${JSON.stringify(begin)}`,
            );
          }

          const { profile, credential } = scenario.build(begin.base_url);
          try {
            using provider = createProvider(profile, credential, SELFTEST_OPTIONS);
            await runSmokeTarget(provider, scenario.targetName, scenario.model);
          } finally {
            credential?.close();
          }

          const verifyRes = await fetch(
            `${server.baseUrl}/__tck/session/${begin.session_id}/verify`,
            { method: "POST", signal: AbortSignal.timeout(SELFTEST_STEP_MS) },
          );
          const verify = (await verifyRes.json()) as { ok?: boolean; errors?: unknown[] };
          expect(
            verify.ok,
            `${scenario.scenarioId} wire verification: ${JSON.stringify(verify)}`,
          ).toBe(true);
          expect(verify.errors ?? [], `${scenario.scenarioId} wire errors`).toEqual([]);
        }
      } finally {
        await server.stop();
      }
    },
    30_000,
  );

  it.runIf(process.env["LLM_CLIENT_LIVE_SMOKE"] === "1")(
    "live vendor smoke",
    async () => {
      const targets = discoverLiveTargets();
      if (targets.length === 0) {
        console.info(
          [
            "No live smoke targets configured. Set one or more vendor environment variable groups:",
            "  - openai:     OPENAI_API_KEY (optional: SMOKE_OPENAI_MODEL, SMOKE_OPENAI_BASE_URL)",
            "  - gemini:     GEMINI_API_KEY or GOOGLE_API_KEY (optional: SMOKE_GEMINI_MODEL, SMOKE_GEMINI_BASE_URL)",
            "  - anthropic:  ANTHROPIC_API_KEY (optional: SMOKE_ANTHROPIC_MODEL, SMOKE_ANTHROPIC_BASE_URL)",
            "  - openrouter: OPENROUTER_API_KEY (optional: SMOKE_OPENROUTER_MODEL, SMOKE_OPENROUTER_BASE_URL)",
            "  - azure:      AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT (optional: SMOKE_AZURE_API_VERSION, SMOKE_AZURE_MODEL)",
            "  - compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (optional: SMOKE_COMPAT_API_KEY)",
          ].join("\n"),
        );
        const requireAny = envNonEmpty("SMOKE_REQUIRE_ANY")?.toLowerCase();
        if (requireAny === "1" || requireAny === "true") {
          throw new Error(
            "SMOKE_REQUIRE_ANY is enabled, but no live vendor targets are configured in environment",
          );
        }
        return;
      }

      const failures: string[] = [];
      for (const target of targets) {
        const { profile, credential } = target.build();
        try {
          using provider = createProvider(profile, credential);
          await runSmokeTarget(provider, target.targetName, target.model);
          console.info(`PASS ${target.targetName} (model=${target.model})`);
        } catch (err) {
          const msg = `${target.targetName} (model=${target.model}): ${err instanceof Error ? err.message : String(err)}`;
          console.error(`FAIL ${msg}`);
          failures.push(msg);
        } finally {
          credential?.close();
        }
      }
      if (failures.length > 0) {
        throw new Error(`live vendor smoke failures:\n${failures.join("\n")}`);
      }
    },
    600_000,
  );
});

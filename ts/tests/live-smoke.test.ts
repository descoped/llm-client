import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  assertNever,
  createProvider,
  createRequest,
  LlmClientError,
  ProviderCredential,
  ProviderProfile,
  RecordingProvider,
  ResilientRetry,
  responseContainerId,
  responseToolUses,
  StreamAggregator,
  documentBlock,
  imageBlock,
  systemMessage,
  textBlock,
  toAssistantMessage,
  toolResultBlock,
  toolResultsMessage,
  userMessage,
  type AttemptEndEvent,
  type CallEndEvent,
  type ClientOptions,
  type ContentBlock,
  type DecisionRequest,
  type DecisionState,
  type FinishReason,
  type JsonObject,
  type LlmObserver,
  type Chat,
  type Provider,
  type LlmRequest,
  type LlmResponse,
  type Message,
  type ProviderKind,
  type ReasoningEffort,
  type Sampling,
  type SpeechUsage,
  type StreamingChunk,
  type MediaSource,
  type TokenUsage,
  type TimeRange,
  type ToolDefinition,
} from "../src/index.js";
import { TckServerGuard } from "./tck-server-guard.js";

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

const NAMED_TOOL_PROMPT = "What time is it on the tracker? My ticket is number 1.";
const MAX_LOOP_ROUNDS = 6;

/** `tck/smoke-tools.json`: a tool list as an MCP server returns it, a task, and the results. */
interface SmokeTools {
  readonly task: string;
  readonly tools: readonly {
    readonly name: string;
    readonly description: string;
    readonly inputSchema: JsonObject;
  }[];
  readonly results: readonly {
    readonly name: string;
    readonly id?: number;
    readonly text: string;
    readonly isError: boolean;
  }[];
}
const SMOKE_TOOLS = JSON.parse(
  readFileSync(join(REPO_ROOT, "tck/smoke-tools.json"), "utf8"),
) as SmokeTools;
const SMOKE_TOOL_DEFINITIONS: readonly ToolDefinition[] = SMOKE_TOOLS.tools.map((tool) => ({
  name: tool.name,
  description: tool.description,
  input_schema: tool.inputSchema,
}));

/** `tck/smoke-media.json`: a question about an image and a PDF, and what the answer names. */
const SMOKE_MEDIA = JSON.parse(
  readFileSync(join(REPO_ROOT, "tck/smoke-media.json"), "utf8"),
) as {
  readonly recording: {
    readonly media_type: string;
    readonly data: string;
    readonly language: string;
    readonly term: string;
    readonly says: string;
  };
  readonly image_prompt: string;
  readonly image_edit_prompt: string;
  readonly speech_input: string;
  readonly question: string;
  readonly image: { readonly media_type: string; readonly data: string };
  readonly document: {
    readonly media_type: string;
    readonly data: string;
    readonly filename: string;
  };
  readonly answer_contains: readonly string[];
  readonly screen_question: string;
  readonly tool_question: string;
  readonly tool: ToolDefinition;
  readonly tool_answer_contains: readonly string[];
};

/** The first scripted result for the tool, with the id the call asks for if it names one. */
function scriptedResult(call: ToolUseBlock) {
  const result = SMOKE_TOOLS.results.find(
    (r) => r.name === call.name && (r.id === undefined || r.id === call.input["id"]),
  );
  return result === undefined
    ? toolResultBlock(call.id, "Unknown tool", true)
    : toolResultBlock(call.id, result.text, result.isError);
}

const WEATHER_TOOL_OUTPUT = '{"city":"Oslo","temp_c":2,"condition":"clear"}';
/** Non-ASCII text in several scripts, an emoji, and characters JSON escapes. */
const UNICODE_PROMPT =
  'Repeat this line exactly and write nothing else: Ærø Ωμέγα 日本語 مرحبا 🙂 "quoted" back\\slash';
const UNICODE_NEEDLES: readonly string[] = ["Ærø", "日本語", "🙂"];
/** What differs between the vendors that run the edge checks. */
interface EdgeVendor {
  readonly kind: ProviderKind;
  /** The profile id and the base URL variable of the provider that holds the refused key. */
  readonly badKeyProfile: string;
  readonly baseUrlEnv: string;
  readonly badKey: string;
  readonly unknownModel: string;
  /** The adapter's `min_output_tokens`: the smallest `max_tokens` a request may carry. */
  readonly minTokens: number;
  /** The sampling values refused before the network (the API has no such parameter), not sent. */
  readonly samplingPreflight: readonly string[];
  /** Reasoning `none` is refused before the network (Gemini: no level turns thinking off). */
  readonly nonePreflight: boolean;
  /** What proves that a reply's reasoning can be replayed. */
  readonly thinkingProof: ThinkingProof;
  /** The status the vendor answers a refused key with. */
  readonly badKeyStatus: number;
  /** The status the vendor answers a model it does not have with. */
  readonly unknownModelStatus: number;
  /** The adapter offers prompt caching (OpenRouter: no). */
  readonly promptCache: boolean;
  /** The provider has a web fetch of its own (OpenAI: no). */
  readonly webFetch: boolean;
  /** The provider says what its tools did in blocks of their own (OpenRouter: no). */
  readonly providerToolBlocks: boolean;
  /**
   * The prompt is cached on request (Anthropic), so a second call that reads nothing from the
   * cache fails; OpenAI and Gemini cache on their own as best effort, so it is reported as
   * `not_cached`.
   */
  readonly cacheGuaranteed: boolean;
  /**
   * The model decides whether to reason (OpenAI): one without reasoning may refuse
   * `structured_reasoning` and `thinking_replay` with a 400 (reported as refused), and a
   * `thinking_replay` turn 1 without reasoning is reported as `not_reasoned` and replayed
   * without it. Where it is false (Anthropic, Gemini), both fail.
   */
  readonly reasoningOptional: boolean;
  /** The model of the `embeddings` check (Anthropic has no embeddings). */
  readonly embeddingModel?: string;
  /** The model of the `transcription` check (Anthropic has no speech to text). */
  readonly transcriptionModel?: string;
  /** The model of the `image` check (Anthropic makes no images). */
  readonly imageModel?: string;
  /** The model and voice of the `speech` check (OpenAI and Anthropic have no text to speech). */
  readonly speech?: { readonly model: string; readonly voice: string };
  /** The model of the `decisions` check (Anthropic and Gemini have no decisions). */
  readonly decisionModel?: string;
}

/**
 * What a vendor returns with its reasoning that it checks again when the reply is replayed:
 * a thinking block's signature (Anthropic), a thinking block's encrypted content (OpenAI, and
 * OpenRouter's `reasoning_details`), or a tool call's signature (Gemini's `thoughtSignature` on the `functionCall` part).
 */
type ThinkingProof = "signature" | "encrypted" | "tool_signature";

const ANTHROPIC_EDGES: EdgeVendor = {
  kind: "anthropic",
  badKeyProfile: "smoke-anthropic-bad-key",
  baseUrlEnv: "SMOKE_ANTHROPIC_BASE_URL",
  badKey: "sk-ant-api03-not-a-real-key",
  unknownModel: "claude-no-such-model",
  minTokens: 1,
  samplingPreflight: ["temperature", "top_p", "top_k"],
  nonePreflight: false,
  thinkingProof: "signature",
  badKeyStatus: 401,
  unknownModelStatus: 404,
  promptCache: true,
  webFetch: true,
  providerToolBlocks: true,
  cacheGuaranteed: true,
  reasoningOptional: false,
};

const OPENAI_EDGES: EdgeVendor = {
  kind: "openai",
  badKeyProfile: "smoke-openai-bad-key",
  baseUrlEnv: "SMOKE_OPENAI_BASE_URL",
  badKey: "sk-proj-not-a-real-key",
  unknownModel: "gpt-no-such-model",
  minTokens: 16,
  samplingPreflight: ["top_k"],
  nonePreflight: false,
  thinkingProof: "encrypted",
  badKeyStatus: 401,
  unknownModelStatus: 404,
  promptCache: true,
  webFetch: false,
  providerToolBlocks: true,
  cacheGuaranteed: false,
  reasoningOptional: true,
  embeddingModel: "text-embedding-3-small",
  transcriptionModel: "gpt-transcribe",
  imageModel: "gpt-image-2.5-flare",
  decisionModel: "gpt-6-luna",
};

const GEMINI_EDGES: EdgeVendor = {
  kind: "gemini",
  badKeyProfile: "smoke-gemini-bad-key",
  baseUrlEnv: "SMOKE_GEMINI_BASE_URL",
  badKey: "AIza-not-a-real-key",
  unknownModel: "gemini-no-such-model",
  minTokens: 1,
  samplingPreflight: [],
  nonePreflight: true,
  thinkingProof: "tool_signature",
  // Gemini answers a key it does not know with 400 INVALID_ARGUMENT, not 401.
  badKeyStatus: 400,
  unknownModelStatus: 404,
  promptCache: true,
  webFetch: true,
  providerToolBlocks: true,
  cacheGuaranteed: false,
  reasoningOptional: false,
  embeddingModel: "gemini-embedding-2",
  transcriptionModel: "gemini-transcribe-1",
  imageModel: "gemini-3.1-flash-lite-image",
  speech: { model: "gemini-3.8-flash-lite-tts", voice: "Kore" },
};

const OPENROUTER_EDGES: EdgeVendor = {
  kind: "openrouter",
  badKeyProfile: "smoke-openrouter-bad-key",
  baseUrlEnv: "SMOKE_OPENROUTER_BASE_URL",
  badKey: "sk-or-v1-not-a-real-key",
  unknownModel: "openai/no-such-model",
  minTokens: 16,
  samplingPreflight: [],
  nonePreflight: false,
  thinkingProof: "encrypted",
  badKeyStatus: 401,
  // OpenRouter answers a model id it does not know with 400, not 404.
  unknownModelStatus: 400,
  promptCache: false,
  webFetch: true,
  providerToolBlocks: false,
  cacheGuaranteed: false,
  reasoningOptional: true,
  embeddingModel: "openai/text-embedding-3-small",
  transcriptionModel: "elevenlabs/scribe-v2",
  imageModel: "openai/gpt-image-2.5-flare",
  speech: { model: "google/gemini-3.8-flash-lite-tts", voice: "Kore" },
  // OpenRouter's alias for the newest release of the family.
  decisionModel: "~typesafe/jev-latest",
};

/** The edge checks of a provider kind, if it has them. */
function edgeVendor(kind: ProviderKind): EdgeVendor | undefined {
  switch (kind) {
    case "anthropic":
      return ANTHROPIC_EDGES;
    case "openai":
      return OPENAI_EDGES;
    case "gemini":
      return GEMINI_EDGES;
    case "openai_compatible":
    case "openrouter":
    case "system_one":
      return undefined;
  }
}

const REASONING_LEVELS: readonly ReasoningEffort[] = ["none", "minimal", "low", "medium", "high"];
const PONG_PROMPT = "Reply with exactly the single word PONG.";
/** How long `cancel_stream` waits for the stream to end as cancelled. */
const CANCEL_WAIT_MS = 30_000;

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

/** The prompt of the `prompt_cache` check: the same text in every language, longer than the vendor's minimum. */
function cachePrompt(): string {
  let text = "Reference list for the prompt cache check.\n";
  for (let i = 1; i <= 80; i++) {
    text += `Entry ${i}: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike.\n`;
  }
  return `${text}Reply with exactly the single word OK.`;
}

function reportOk(targetName: string, model: string, check: string, usage: TokenUsage): void {
  console.info(
    `[smoke] target=${targetName} model=${model} check=${check} ok input_tokens=${usage.input_tokens} output_tokens=${usage.output_tokens}`,
  );
}

export async function runSmokeTarget(
  provider: Provider,
  targetName: string,
  model: string,
  promptCache: EdgeVendor | undefined,
): Promise<void> {
  const chat = chatOf(provider);
  // 1. unary_text
  const pongRequest = createRequest({
    model,
    messages: [systemMessage(SYSTEM_PROMPT), userMessage("Reply with exactly the single word PONG.")],
    max_tokens: 1024,
  });

  const unaryResp = await chat.dispatch(pongRequest);
  expect(unaryResp.model_id.trim().length, `${targetName} unary_text: non-empty model_id`).toBeGreaterThan(0);
  expect(concatText(unaryResp.content).trim().length, `${targetName} unary_text: non-empty text`).toBeGreaterThan(0);
  expect(unaryResp.usage.input_tokens, `${targetName} unary_text: input_tokens > 0`).toBeGreaterThan(0);
  expect(unaryResp.usage.output_tokens, `${targetName} unary_text: output_tokens > 0`).toBeGreaterThan(0);
  expect(
    ALLOWED_TEXT_FINISH_REASONS.has(unaryResp.finish_reason.kind),
    `${targetName} unary_text: finish_reason ${unaryResp.finish_reason.kind}`,
  ).toBe(true);
  reportOk(targetName, model, "unary_text", unaryResp.usage);

  // 2. stream_text
  const stream = await chat.dispatchStream(pongRequest);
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
  reportOk(targetName, model, "stream_text", streamResp.usage);

  // 3. tool_roundtrip
  const toolPrompt = "Use the get_weather tool to check the weather in Oslo.";
  const turn1Req = createRequest({
    model,
    messages: [systemMessage(SYSTEM_PROMPT), userMessage(toolPrompt)],
    max_tokens: 1024,
    tools: [WEATHER_TOOL],
    // Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool choice, and the prompt asks for the tool.
    tool_choice: { kind: "auto" },
  });

  const turn1Resp = await chat.dispatch(turn1Req);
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
    max_tokens: 1024,
    tools: [WEATHER_TOOL],
    tool_choice: { kind: "none" },
  });

  const turn2Resp = await chat.dispatch(turn2Req);
  expect(
    concatText(turn2Resp.content).trim().length,
    `${targetName} tool_roundtrip turn 2: non-empty text`,
  ).toBeGreaterThan(0);
  expect(
    ALLOWED_TEXT_FINISH_REASONS.has(turn2Resp.finish_reason.kind),
    `${targetName} tool_roundtrip turn 2: finish_reason ${turn2Resp.finish_reason.kind}`,
  ).toBe(true);
  reportOk(targetName, model, "tool_roundtrip", {
    ...turn1Resp.usage,
    input_tokens: turn1Resp.usage.input_tokens + turn2Resp.usage.input_tokens,
    output_tokens: turn1Resp.usage.output_tokens + turn2Resp.usage.output_tokens,
  });

  // 4. structured_output
  const structuredReq = createRequest({
    model,
    messages: [
      systemMessage(SYSTEM_PROMPT),
      userMessage("Return JSON with ok set to true and answer set to 42."),
    ],
    max_tokens: 1024,
    response_format: {
      kind: "json_schema",
      name: "smoke_answer",
      schema: SMOKE_ANSWER_SCHEMA,
    },
  });

  const structuredResp = await chat.dispatch(structuredReq);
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
  reportOk(targetName, model, "structured_output", structuredResp.usage);

  // prompt_cache, for anthropic (whose wire the flag changes), openai and gemini (which cache a
  // long prompt on their own). The same request twice; the second reads what the first cached.
  // OpenAI and Gemini cache as best effort, so a second call that reads nothing is reported as
  // not_cached there.
  if (promptCache?.promptCache === true) {
    const cacheReq = createRequest({
      model,
      messages: [systemMessage(SYSTEM_PROMPT), userMessage(cachePrompt())],
      max_tokens: 16,
      prompt_caching: true,
    });
    const first = await chat.dispatch(cacheReq);
    const second = await chat.dispatch(cacheReq);
    const cached = second.usage.cached_tokens;
    if ((cached === 0 && promptCache.cacheGuaranteed) || cached > second.usage.input_tokens) {
      throw new Error(
        `${targetName} prompt_cache: expected 0 < cached_tokens <= input_tokens on call 2, got cached=${cached} input=${second.usage.input_tokens}`,
      );
    }
    console.info(
      `[smoke] target=${targetName} model=${model} check=prompt_cache ok input_tokens=${first.usage.input_tokens + second.usage.input_tokens} output_tokens=${first.usage.output_tokens + second.usage.output_tokens} cached_tokens=${first.usage.cached_tokens + cached}${cached === 0 ? " not_cached" : ""}`,
    );
  }

  // list_models
  const models = await provider.listModels();
  expect(models.length, `${targetName} list_models: at least one model`).toBeGreaterThan(0);
  for (const info of models) {
    expect(info.id.trim().length, `${targetName} list_models: non-empty id`).toBeGreaterThan(0);
  }
  if (["anthropic", "gemini", "openrouter"].includes(targetName)) {
    expect(
      models.some((info) => info.context_window !== undefined),
      `${targetName} list_models: a published context window`,
    ).toBe(true);
  }
  console.info(`[smoke] target=${targetName} model=${model} check=list_models ok models=${models.length}`);
}

// ---------------------------------------------------------------------------------------------
// Edge checks (Anthropic, OpenAI and Gemini): every request feature the adapter maps, run live once
// per language after the shared checks. `recorded` keeps the replies of requests built from
// fixed inputs; `direct` serves the calls whose request carries an earlier reply (or a stream),
// and `badKey` holds a credential the vendor refuses.

type ToolUseBlock = Extract<ContentBlock, { kind: "tool_use" }>;

/** Prints one line per attempt the retry policy retried, so a run shows how it rode out a busy vendor. */
function retryReporter(targetName: string): LlmObserver {
  return {
    onAttemptEnd(event: AttemptEndEvent): void {
      const status = event.http_status === undefined ? "none" : String(event.http_status);
      const retry =
        event.retry === undefined ? "" : ` delay_ms=${event.retry.delay_ms} source=${event.retry.source}`;
      console.info(
        `[smoke] attempt target=${targetName} attempt=${event.attempt} status=${status} duration_ms=${event.duration_ms}${retry}`,
      );
    },
    onCallEnd(event: CallEndEvent): void {
      console.info(
        `[smoke] call target=${targetName} operation=${event.operation} outcome=${event.outcome} attempts=${event.attempts} duration_ms=${event.duration_ms}`,
      );
    },
  };
}

/**
 * The options a smoke target runs with: `ResilientRetry`, as a caller that wants to ride out a busy
 * vendor would choose, and an observer that reports each retry, on top of `base`.
 */
function smokeOptions(targetName: string, base: ClientOptions = {}): ClientOptions {
  return { ...base, retryPolicy: new ResilientRetry(), observer: retryReporter(targetName) };
}

function badKeyProvider(
  vendor: EdgeVendor,
  baseUrl: string | undefined,
  options?: ClientOptions,
): Provider {
  const profile = ProviderProfile.create({
    id: vendor.badKeyProfile,
    kind: vendor.kind,
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  const credential = ProviderCredential.apiKey(vendor.badKey);
  try {
    return createProvider(profile, credential, options);
  } finally {
    credential.close();
  }
}

/**
 * A `400` saying the model does not accept a request feature: the vendor's choice per model,
 * reported as `refused_by_model` rather than failed.
 */
function refusedByModel(err: unknown): err is LlmClientError {
  if (!(err instanceof LlmClientError) || err.error.kind !== "status") {
    return false;
  }
  // OpenRouter, for a model none of whose hosts takes the input.
  if (err.error.status === 404) {
    return err.error.message.includes("No endpoints found that support");
  }
  if (err.error.status !== 400) {
    return false;
  }
  const m = err.error.message.toLowerCase();
  return (
    m.includes("not supported") ||
    m.includes("does not support") ||
    m.includes("deprecated") ||
    m.includes("cannot be disabled")
  );
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function report(targetName: string, model: string, check: string, usages: readonly TokenUsage[]): void {
  const input = usages.reduce((sum, u) => sum + u.input_tokens, 0);
  const output = usages.reduce((sum, u) => sum + u.output_tokens, 0);
  console.info(
    `[smoke] target=${targetName} model=${model} check=${check} ok input_tokens=${input} output_tokens=${output}`,
  );
}

/**
 * One line for a check that sends one request per parameter value: which were accepted (`:ok`),
 * refused by the model (`:refused`) or refused before the network (`:preflight`).
 */
function reportParams(
  targetName: string,
  model: string,
  check: string,
  usages: readonly TokenUsage[],
  seen: readonly string[],
): void {
  const input = usages.reduce((sum, u) => sum + u.input_tokens, 0);
  const output = usages.reduce((sum, u) => sum + u.output_tokens, 0);
  console.info(
    `[smoke] target=${targetName} model=${model} check=${check} ok input_tokens=${input} output_tokens=${output} ${seen.join(",")}`,
  );
}

function reportRefused(targetName: string, model: string, check: string, err: LlmClientError): void {
  console.info(`[smoke] target=${targetName} model=${model} check=${check} ok refused_by_model (${err.message})`);
}

function weatherRequest(
  model: string,
  prompt: string,
  maxTokens: number,
  extra: Pick<LlmRequest, "tool_choice" | "reasoning"> = {},
): LlmRequest {
  return createRequest({
    model,
    messages: [systemMessage(SYSTEM_PROMPT), userMessage(prompt)],
    max_tokens: maxTokens,
    tools: [WEATHER_TOOL],
    ...extra,
  });
}

/** Whether `resp` carries the vendor's replay proof, and the chunk kind that streams it. */
function replayProof(
  thinkingProof: ThinkingProof,
  resp: LlmResponse,
): { proof: boolean; chunk: StreamingChunk["kind"] } {
  const nonEmpty = (value: string | undefined): boolean => value !== undefined && value.length > 0;
  switch (thinkingProof) {
    case "signature":
      return {
        proof: resp.content.some((b) => b.kind === "thinking" && nonEmpty(b.signature)),
        chunk: "thinking_signature",
      };
    case "encrypted":
      return {
        proof: resp.content.some((b) => b.kind === "thinking" && nonEmpty(b.encrypted)),
        chunk: "thinking_encrypted",
      };
    case "tool_signature":
      return {
        proof: resp.content.some((b) => b.kind === "tool_use" && nonEmpty(b.signature)),
        chunk: "tool_use_signature",
      };
  }
}

/** A public MCP server that takes no token, which every provider with MCP servers can reach. */
const MCP_SERVER_URL = "https://developers.openai.com/mcp";
/** The server's name: Gemini takes no `-` in it. */
const MCP_SERVER_NAME = "openai_docs";

function hasProviderTool(resp: LlmResponse): boolean {
  return resp.content.some((block) => block.kind === "provider_tool");
}

/** Whether the answer names a source, and one without a web address or outside its text. */
function checkCitations(resp: LlmResponse): { cited: boolean; misfit: string | undefined } {
  let cited = false;
  for (const block of resp.content) {
    if (block.kind !== "text") {
      continue;
    }
    const length = Array.from(block.text).length;
    for (const citation of block.citations ?? []) {
      cited = true;
      if (!citation.url?.startsWith("http") || (citation.end ?? 0) > length) {
        return { cited, misfit: `${JSON.stringify(citation)} does not fit a text of ${length}` };
      }
    }
  }
  return { cited, misfit: undefined };
}

/** Streams `request` through the aggregator; returns the reply and the chunk kinds the checks look for. */
async function streamCollect(
  chat: Chat,
  request: LlmRequest,
): Promise<{ resp: LlmResponse; seen: StreamingChunk["kind"][] }> {
  const stream = await chat.dispatchStream(request);
  const aggregator = new StreamAggregator();
  const seen: StreamingChunk["kind"][] = [];
  for await (const chunk of stream) {
    switch (chunk.kind) {
      case "thinking_delta":
      case "thinking_signature":
      case "thinking_encrypted":
      case "tool_use_start":
      case "tool_use_delta":
      case "tool_use_signature":
        seen.push(chunk.kind);
        break;
      case "text_delta":
      case "redacted_thinking":
      case "tool_use_stop":
      case "message_delta":
      case "model_id":
      case "upstream_route":
        break;
    }
    aggregator.push(chunk);
  }
  return { resp: aggregator.finalize(), seen };
}

/** Two texts that mean the same and one that does not. */
const EMBEDDING_TEXTS: readonly string[] = [
  "The cat sleeps on the sofa.",
  "A kitten is napping on the couch.",
  "The central bank raised interest rates.",
];

function cosine(a: Float32Array, b: Float32Array): number {
  const dot = (x: Float32Array, y: Float32Array): number => x.reduce((sum, v, i) => sum + v * (y[i] ?? 0), 0);
  return dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
}

/**
 * What a server of one's own does beside chat, when its model is named. Such a server may count no tokens, and give
 * no word times.
 */
async function runCompatExtras(recorded: Provider, targetName: string, model: string): Promise<void> {
  const fail = (check: string, msg: string): Error => new Error(`${targetName}/${check} ${msg}`);

  const embeddingModel = envNonEmpty("SMOKE_COMPAT_EMBEDDING_MODEL");
  if (embeddingModel !== undefined) {
    const embedder = recorded.embedder;
    if (embedder === undefined) {
      throw fail("embeddings", "the provider gives out no embedder");
    }
    const resp = await embedder
      .embed({ model: embeddingModel, inputs: EMBEDDING_TEXTS })
      .catch((e: unknown) => {
        throw fail("embeddings", `embed failed: ${errorText(e)}`);
      });
    const [cat, kitten, bank] = resp.embeddings;
    if (cat === undefined || kitten === undefined || bank === undefined) {
      throw fail("embeddings", `${resp.embeddings.length} vectors for 3 texts`);
    }
    const near = cosine(cat, kitten);
    const far = cosine(cat, bank);
    if (!(near > far)) {
      throw fail("embeddings", `the texts that mean the same are not closer: ${near} and ${far}`);
    }
    report(targetName, model, "embeddings", []);
  }

  const transcriptionModel = envNonEmpty("SMOKE_COMPAT_TRANSCRIPTION_MODEL");
  if (transcriptionModel !== undefined) {
    const { media_type, data, language, says } = SMOKE_MEDIA.recording;
    const transcriber = recorded.transcriber;
    if (transcriber === undefined) {
      throw fail("transcription", "the provider gives out no transcriber");
    }
    const resp = await transcriber
      .transcribe({
        model: transcriptionModel,
        audio: { kind: "base64", media_type, data },
        languages: [language],
      })
      .catch((e: unknown) => {
        throw fail("transcription", `transcribe failed: ${errorText(e)}`);
      });
    if (!resp.text.toLowerCase().includes(says)) {
      throw fail("transcription", `unexpected transcript ${resp.text}`);
    }
    report(targetName, model, "transcription", []);
  }

  const speechModel = envNonEmpty("SMOKE_COMPAT_SPEECH_MODEL");
  if (speechModel !== undefined) {
    const usage = await speak(recorded, speechModel, undefined).catch((e: unknown) => {
      throw fail("speech", errorText(e));
    });
    report(targetName, model, "speech", [usage]);
    const streamed = await speakStream(recorded, speechModel, undefined).catch((e: unknown) => {
      throw fail("speech_stream", errorText(e));
    });
    report(targetName, model, "speech_stream", [streamed]);
  }
}

/** The message the `decisions` check asks about. */
const DECISION_TEXT =
  "My parcel arrived today and the screen is cracked. I want to send it back and get my money back.";
const DECISION_TEAMS: readonly string[] = ["billing", "shipping", "returns"];

/**
 * The three questions of the `decisions` check about a state, one of each kind. The yes/no question carries no
 * definitions: OpenAI refuses them.
 */
function decisionRequest(model: string, state: DecisionState): DecisionRequest {
  return {
    model,
    state,
    questions: [
      { kind: "yes_no", id: "complaint", instructions: "The customer is complaining." },
      {
        kind: "choice",
        id: "team",
        instructions: "Which team should handle this message?",
        options: DECISION_TEAMS.map((name) => ({ name })),
      },
      {
        kind: "score",
        id: "urgency",
        instructions: "How urgent is this message?",
        levels: ["low", "medium", "high"],
      },
    ],
  };
}

/**
 * One call of the `decisions` check: the three questions about `state`, and what their answers must hold. The
 * confidence, and the probabilities of a choice, may be absent. Returns the tokens, `undefined` when the provider
 * counts none.
 */
async function decide(
  provider: Provider,
  decisionModel: string,
  state: DecisionState,
): Promise<TokenUsage | undefined> {
  const decider = provider.decider;
  if (decider === undefined) {
    throw new Error("the provider gives out no decider");
  }
  const { answers, usage } = await decider
    .decide(decisionRequest(decisionModel, state))
    .catch((e: unknown) => {
      throw new Error(`decide failed: ${errorText(e)}`);
    });
  const [complaint, team, urgency] = answers;
  if (
    answers.length !== 3 ||
    complaint?.kind !== "yes_no" ||
    team?.kind !== "choice" ||
    urgency?.kind !== "score"
  ) {
    throw new Error(`not a yes/no, a choice and a score, each answered: ${JSON.stringify(answers)}`);
  }
  if (complaint.id !== "complaint" || team.id !== "team" || urgency.id !== "urgency") {
    throw new Error(`the answers are not in question order: ${complaint.id}, ${team.id}, ${urgency.id}`);
  }
  if (complaint.probability === undefined || !(complaint.probability > 0.5)) {
    throw new Error(`the complaint is not seen: yes ${complaint.probability}`);
  }
  const { choice: pick, probabilities } = team;
  if (pick === undefined || !DECISION_TEAMS.includes(pick)) {
    throw new Error(`the pick is no option: ${pick}`);
  }
  if (probabilities !== undefined) {
    const seen = JSON.stringify(probabilities);
    if (probabilities.map((p) => p.name).join() !== DECISION_TEAMS.join()) {
      throw new Error(`the probabilities are not in option order: ${seen}`);
    }
    const highest = Math.max(...probabilities.map((p) => p.probability));
    if (probabilities.find((p) => p.name === pick)?.probability !== highest) {
      throw new Error(`the pick ${pick} is not the most probable: ${seen}`);
    }
  }
  if (urgency.score === undefined || !(urgency.score >= 0 && urgency.score <= 2)) {
    throw new Error(`the score is not from 0 to 2: ${urgency.score}`);
  }
  return (
    usage && {
      input_tokens: usage.input_tokens,
      output_tokens: usage.output_tokens ?? 0,
      cached_tokens: usage.cached_input_tokens ?? 0,
    }
  );
}

/**
 * The `decisions` check of a System One server of one's own, its only check: it has no chat, and may count no tokens.
 */
async function runSystemOne(provider: Provider, targetName: string, model: string): Promise<void> {
  const usage = await decide(provider, model, { kind: "text", text: DECISION_TEXT }).catch((e: unknown) => {
    throw new Error(`${targetName}/decisions ${errorText(e)}`);
  });
  report(targetName, model, "decisions", usage === undefined ? [] : [usage]);
}

/** The provider's chat, which every adapter but `system_one` gives out. */
function chatOf(provider: Provider): Chat {
  const chat = provider.chat;
  if (chat === undefined) {
    throw new Error("the provider gives out no chat");
  }
  return chat;
}

/** The `speech` check: `smoke-media.json`'s sentence read aloud, which must come back as WAV. */
async function speak(provider: Provider, speechModel: string, voice: string | undefined): Promise<TokenUsage> {
  const generator = provider.speechGenerator;
  if (generator === undefined) {
    throw new Error("the provider gives out no speech generator");
  }
  const resp = await generator.generateSpeech({
    model: speechModel,
    input: SMOKE_MEDIA.speech_input,
    format: "wav",
    ...(voice === undefined ? {} : { voice }),
  });
  const audio = Buffer.from(resp.audio);
  if (
    !resp.media_type.toLowerCase().startsWith("audio/") ||
    audio.subarray(0, 4).toString("latin1") !== "RIFF" ||
    audio.subarray(8, 12).toString("latin1") !== "WAVE"
  ) {
    throw new Error(`not WAV: ${resp.media_type} of ${audio.length} bytes`);
  }
  const { input_tokens = 0, output_tokens = 0 } = resp.usage ?? {};
  return { input_tokens, output_tokens, cached_tokens: 0 };
}

/**
 * The `speech_stream` check: the same sentence streamed as PCM, which must come as audio chunks and then one
 * end chunk.
 */
async function speakStream(
  provider: Provider,
  speechModel: string,
  voice: string | undefined,
): Promise<TokenUsage> {
  const generator = provider.speechGenerator;
  if (generator === undefined) {
    throw new Error("the provider gives out no speech generator");
  }
  const stream = await generator
    .generateSpeechStream({
      model: speechModel,
      input: SMOKE_MEDIA.speech_input,
      format: "pcm",
      ...(voice === undefined ? {} : { voice }),
    })
    .catch((e: unknown) => {
      throw new Error(`generateSpeechStream failed: ${errorText(e)}`);
    });
  let audioBytes = 0;
  let end: { readonly usage: SpeechUsage | undefined } | undefined;
  try {
    for await (const chunk of stream) {
      switch (chunk.type) {
        case "audio":
          if (end !== undefined) {
            throw new Error("audio after the end chunk");
          }
          if (!chunk.media_type.toLowerCase().startsWith("audio/")) {
            throw new Error(`not audio: ${chunk.media_type}`);
          }
          audioBytes += chunk.data.length;
          break;
        case "end":
          end = { usage: chunk.usage };
          break;
        default:
          assertNever(chunk);
      }
    }
  } catch (e) {
    throw e instanceof LlmClientError ? new Error(`the speech stream failed: ${errorText(e)}`) : e;
  }
  if (end === undefined) {
    throw new Error("the stream has no end chunk");
  }
  if (audioBytes === 0) {
    throw new Error("the stream has no audio");
  }
  const { input_tokens = 0, output_tokens = 0 } = end.usage ?? {};
  return { input_tokens, output_tokens, cached_tokens: 0 };
}

export async function runEdges(
  vendor: EdgeVendor,
  recorded: Provider,
  direct: Provider,
  badKey: Provider,
  targetName: string,
  model: string,
): Promise<void> {
  const fail = (check: string, msg: string): Error => new Error(`${targetName}/${check} ${msg}`);
  const recordedChat = chatOf(recorded);
  const directChat = chatOf(direct);
  const pongMessages = [systemMessage(SYSTEM_PROMPT), userMessage(PONG_PROMPT)];

  // unicode: non-ASCII and escaped characters out and back.
  {
    const req = createRequest({
      model,
      messages: [systemMessage(SYSTEM_PROMPT), userMessage(UNICODE_PROMPT)],
      // Room for a model that reasons by default before it answers.
      max_tokens: 1024,
    });
    const resp = await recordedChat.dispatch(req).catch((e: unknown) => {
      throw fail("unicode", `dispatch failed: ${errorText(e)}`);
    });
    const text = concatText(resp.content);
    for (const needle of UNICODE_NEEDLES) {
      if (!text.includes(needle)) {
        throw fail("unicode", `reply lacks ${JSON.stringify(needle)}: ${JSON.stringify(text)}`);
      }
    }
    report(targetName, model, "unicode", [resp.usage]);
  }

  // reasoning: every level, one call each; `none` sends thinking disabled, so its reply holds
  // no thinking (Gemini refuses `none` before the network). A model may refuse any level.
  {
    const usages: TokenUsage[] = [];
    const seen: string[] = [];
    for (const level of REASONING_LEVELS) {
      const req = createRequest({ model, messages: pongMessages, max_tokens: 256, reasoning: level });
      if (level === "none" && vendor.nonePreflight) {
        let outcome: string;
        try {
          const resp = await recordedChat.dispatch(req);
          outcome = `a reply from ${resp.model_id}`;
        } catch (e) {
          if (e instanceof LlmClientError && e.kind === "configuration") {
            seen.push(`${level}:preflight`);
            continue;
          }
          outcome = errorText(e);
        }
        throw fail("reasoning", `${level} expected a configuration refusal, got ${outcome}`);
      }
      let resp: LlmResponse;
      try {
        resp = await recordedChat.dispatch(req);
      } catch (e) {
        if (!refusedByModel(e)) {
          throw fail("reasoning", `${level} dispatch failed: ${errorText(e)}`);
        }
        seen.push(`${level}:refused`);
        continue;
      }
      if (level === "none" && resp.content.some((b) => b.kind === "thinking")) {
        throw fail("reasoning", "none returned thinking");
      }
      seen.push(`${level}:ok`);
      usages.push(resp.usage);
    }
    reportParams(targetName, model, "reasoning", usages, seen);
  }

  // max_tokens: a reply cut at the caller's limit finishes as max_tokens.
  {
    const req = createRequest({
      model,
      messages: [systemMessage(SYSTEM_PROMPT), userMessage("Count from 1 to 50, separated by spaces.")],
      max_tokens: vendor.minTokens,
    });
    const resp = await recordedChat.dispatch(req).catch((e: unknown) => {
      throw fail("max_tokens", `dispatch failed: ${errorText(e)}`);
    });
    if (resp.finish_reason.kind !== "max_tokens") {
      throw fail("max_tokens", `expected finish_reason max_tokens, got ${JSON.stringify(resp.finish_reason)}`);
    }
    report(targetName, model, "max_tokens", [resp.usage]);
  }

  // sampling: temperature, top_p and top_k, one call each; a model may refuse any of them.
  {
    const usages: TokenUsage[] = [];
    const seen: string[] = [];
    const variants: readonly [string, Sampling][] = [
      ["temperature", { temperature: 0.5 }],
      ["top_p", { top_p: 0.9 }],
      ["top_k", { top_k: 1 }],
    ];
    for (const [name, sampling] of variants) {
      const preflight = vendor.samplingPreflight.includes(name);
      // A thinking model spends output tokens on thoughts before it answers.
      const req = createRequest({ model, messages: pongMessages, max_tokens: 1024, sampling });
      if (preflight) {
        let outcome: string;
        try {
          const resp = await recordedChat.dispatch(req);
          outcome = `a reply from ${resp.model_id}`;
        } catch (e) {
          if (e instanceof LlmClientError && e.kind === "configuration") {
            seen.push(`${name}:preflight`);
            continue;
          }
          outcome = errorText(e);
        }
        throw fail("sampling", `${name} expected a configuration refusal, got ${outcome}`);
      }
      let resp: LlmResponse;
      try {
        resp = await recordedChat.dispatch(req);
      } catch (e) {
        if (!refusedByModel(e)) {
          throw fail("sampling", `${name} dispatch failed: ${errorText(e)}`);
        }
        seen.push(`${name}:refused`);
        continue;
      }
      if (concatText(resp.content).trim().length === 0) {
        throw fail("sampling", `${name} returned empty text`);
      }
      seen.push(`${name}:ok`);
      usages.push(resp.usage);
    }
    reportParams(targetName, model, "sampling", usages, seen);
  }

  // structured_reasoning: a JSON schema together with adaptive thinking, one output_config.
  {
    const req = createRequest({
      model,
      messages: [
        systemMessage(SYSTEM_PROMPT),
        userMessage("Return JSON with ok set to true and answer set to 42."),
      ],
      max_tokens: 2048,
      reasoning: "low",
      response_format: { kind: "json_schema", name: "smoke_answer", schema: SMOKE_ANSWER_SCHEMA },
    });
    let resp: LlmResponse | undefined;
    try {
      resp = await recordedChat.dispatch(req);
    } catch (e) {
      if (!vendor.reasoningOptional || !refusedByModel(e)) {
        throw fail("structured_reasoning", `dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "structured_reasoning", e);
    }
    if (resp !== undefined) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(concatText(resp.content).trim());
      } catch (e) {
        throw fail("structured_reasoning", `reply is not JSON: ${errorText(e)}`);
      }
      if (!isPlainObject(parsed) || parsed["ok"] !== true || parsed["answer"] !== 42) {
        throw fail("structured_reasoning", `unexpected JSON ${JSON.stringify(parsed)}`);
      }
      report(targetName, model, "structured_reasoning", [resp.usage]);
    }
  }

  // tool_choice_required: the model must call a tool.
  {
    const req = weatherRequest(model, "What is the weather in Oslo right now?", 256, {
      tool_choice: { kind: "required" },
    });
    let resp: LlmResponse | undefined;
    try {
      resp = await recordedChat.dispatch(req);
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("tool_choice_required", `dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "tool_choice_required", e);
    }
    if (resp !== undefined) {
      if (responseToolUses(resp).length === 0 || resp.finish_reason.kind !== "tool_use") {
        throw fail("tool_choice_required", "returned no tool call");
      }
      report(targetName, model, "tool_choice_required", [resp.usage]);
    }
  }

  // tool_choice_named: the model must call the named tool, though the question asks for another.
  {
    const req = createRequest({
      model,
      messages: [systemMessage(SYSTEM_PROMPT), userMessage(NAMED_TOOL_PROMPT)],
      max_tokens: 1024,
      tools: SMOKE_TOOL_DEFINITIONS,
      tool_choice: { kind: "tool", name: "get-ticket" },
    });
    let resp: LlmResponse | undefined;
    try {
      resp = await recordedChat.dispatch(req);
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("tool_choice_named", `dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "tool_choice_named", e);
    }
    if (resp !== undefined) {
      const names = responseToolUses(resp).map((call) => call.name);
      if (!names.includes("get-ticket") || resp.finish_reason.kind !== "tool_use") {
        throw fail("tool_choice_named", `expected a get-ticket call, got ${names.join(", ")}`);
      }
      report(targetName, model, "tool_choice_named", [resp.usage]);
    }
  }

  // parallel_tools: two tool calls in one reply, answered in one message with one result and
  // one error result.
  {
    const turn1 = weatherRequest(
      model,
      "Get the current weather for Oslo and for Bergen. Call get_weather once for each city, both calls in this one reply.",
      512,
      { tool_choice: { kind: "auto" } },
    );
    const turn1Resp = await recordedChat.dispatch(turn1).catch((e: unknown) => {
      throw fail("parallel_tools", `turn 1 failed: ${errorText(e)}`);
    });
    const calls: readonly ToolUseBlock[] = responseToolUses(turn1Resp);
    const [first, second] = calls;
    if (first === undefined || second === undefined || first.id === second.id) {
      throw fail("parallel_tools", `expected two tool calls with distinct ids, got ${calls.length}`);
    }
    const results = [
      toolResultBlock(first.id, WEATHER_TOOL_OUTPUT),
      ...calls.slice(1).map((call) => toolResultBlock(call.id, "weather service unavailable", true)),
    ];
    const turn2 = createRequest({
      model,
      messages: [...turn1.messages, toAssistantMessage(turn1Resp), toolResultsMessage(results)],
      // Room for a model that reasons by default before it answers.
      max_tokens: 1024,
      tools: [WEATHER_TOOL],
      tool_choice: { kind: "none" },
    });
    const turn2Resp = await directChat.dispatch(turn2).catch((e: unknown) => {
      throw fail("parallel_tools", `turn 2 failed: ${errorText(e)}`);
    });
    if (
      concatText(turn2Resp.content).trim().length === 0 ||
      !ALLOWED_TEXT_FINISH_REASONS.has(turn2Resp.finish_reason.kind)
    ) {
      throw fail("parallel_tools", "turn 2 returned no final text");
    }
    report(targetName, model, "parallel_tools", [turn1Resp.usage, turn2Resp.usage]);
  }

  // stream_tool: a tool call whose arguments arrive as deltas.
  {
    const req = weatherRequest(model, "What is the weather in Oslo right now? Use the tool.", 256, {
      tool_choice: { kind: "auto" },
    });
    const { resp, seen } = await streamCollect(directChat, req).catch((e: unknown) => {
      throw fail("stream_tool", `stream failed: ${errorText(e)}`);
    });
    const city = responseToolUses(resp)[0]?.input["city"];
    if (
      !seen.includes("tool_use_start") ||
      !seen.includes("tool_use_delta") ||
      typeof city !== "string" ||
      city.length === 0
    ) {
      throw fail(
        "stream_tool",
        `expected a streamed get_weather call with a city, saw ${JSON.stringify(seen)}`,
      );
    }
    if (resp.finish_reason.kind !== "tool_use") {
      throw fail("stream_tool", `unexpected finish_reason ${JSON.stringify(resp.finish_reason)}`);
    }
    report(targetName, model, "stream_tool", [resp.usage]);
  }

  // tool_loop: streamed rounds over several tools, one of them without arguments, with a failed
  // result among them, until the model answers.
  {
    const messages = [systemMessage(SYSTEM_PROMPT), userMessage(SMOKE_TOOLS.task)];
    const called = new Set<string>();
    const usages: TokenUsage[] = [];
    let failedResults = 0;
    let answer: LlmResponse;
    for (;;) {
      if (usages.length === MAX_LOOP_ROUNDS) {
        throw fail("tool_loop", `no answer after ${MAX_LOOP_ROUNDS} rounds`);
      }
      const req = createRequest({
        model,
        messages: [...messages],
        max_tokens: 4096,
        tools: SMOKE_TOOL_DEFINITIONS,
        tool_choice: { kind: "auto" },
      });
      const { resp } = await streamCollect(directChat, req).catch((e: unknown) => {
        throw fail("tool_loop", `round ${usages.length + 1} failed: ${errorText(e)}`);
      });
      usages.push(resp.usage);
      const calls = responseToolUses(resp);
      if (calls.length === 0) {
        answer = resp;
        break;
      }
      const results = calls.map(scriptedResult);
      for (const call of calls) {
        called.add(call.name);
      }
      failedResults += results.filter((result) => result.is_error).length;
      messages.push(toAssistantMessage(resp), toolResultsMessage(results));
    }
    const advertised = SMOKE_TOOLS.tools.map((tool) => tool.name);
    if (
      called.size !== advertised.length ||
      advertised.some((name) => !called.has(name)) ||
      failedResults === 0
    ) {
      throw fail(
        "tool_loop",
        `called only ${[...called].join(", ")}, with ${failedResults} failed results`,
      );
    }
    const answerText = concatText(answer.content);
    if (!answerText.includes("4101") || answer.finish_reason.kind !== "end_turn") {
      throw fail("tool_loop", `unexpected answer ${answerText} (${answer.finish_reason.kind})`);
    }
    report(targetName, model, "tool_loop", usages);
  }

  // media_input: an image and a PDF as data, in one message with a question about both. A model
  // that takes no images refuses it.
  {
    const { image, document, question, answer_contains } = SMOKE_MEDIA;
    const req = createRequest({
      model,
      messages: [
        {
          role: "user",
          content: [
            imageBlock({ kind: "base64", media_type: image.media_type, data: image.data }),
            documentBlock(
              { kind: "base64", media_type: document.media_type, data: document.data },
              document.filename,
            ),
            textBlock(question),
          ],
        },
      ],
      max_tokens: 1024,
    });
    let resp: LlmResponse | undefined;
    try {
      resp = await directChat.dispatch(req);
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("media_input", `dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "media_input", e);
    }
    if (resp !== undefined) {
      const text = concatText(resp.content).toLowerCase();
      if (!answer_contains.every((word) => text.includes(word))) {
        throw fail("media_input", `unexpected answer ${text}`);
      }
      report(targetName, model, "media_input", [resp.usage]);
    }
  }

  // tool_media: a tool gives an image and no text. A model that takes no images refuses it.
  {
    const { image, tool, tool_question, tool_answer_contains } = SMOKE_MEDIA;
    const messages: Message[] = [userMessage(tool_question)];
    const lookRequest = (): LlmRequest =>
      createRequest({ model, messages: [...messages], tools: [tool], max_tokens: 1024 });
    let turn1: LlmResponse;
    try {
      turn1 = await directChat.dispatch(lookRequest());
    } catch (e) {
      throw fail("tool_media", `turn 1 dispatch failed: ${errorText(e)}`);
    }
    const results = responseToolUses(turn1).map((call) =>
      toolResultBlock(call, "", false, [
        imageBlock({ kind: "base64", media_type: image.media_type, data: image.data }),
      ]),
    );
    if (results.length === 0) {
      throw fail("tool_media", "turn 1 called no tool");
    }
    messages.push(toAssistantMessage(turn1), toolResultsMessage(results));
    let turn2: LlmResponse | undefined;
    try {
      turn2 = await directChat.dispatch(lookRequest());
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("tool_media", `turn 2 dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "tool_media", e);
    }
    if (turn2 !== undefined) {
      const text = concatText(turn2.content).toLowerCase();
      if (!tool_answer_contains.every((word) => text.includes(word))) {
        throw fail("tool_media", `unexpected answer ${text}`);
      }
      report(targetName, model, "tool_media", [turn1.usage, turn2.usage]);
    }
  }

  // web_search: the provider searches by itself, with a tool of the caller in the same request;
  // the streamed answer then goes back whole, so the vendor checks its own blocks.
  {
    const searchRequest = (messages: readonly Message[], time_range?: TimeRange): LlmRequest =>
      createRequest({
        model,
        messages,
        max_tokens: 4096,
        tools: [WEATHER_TOOL],
        provider_tools: [
          { kind: "web_search", ...(time_range !== undefined ? { time_range } : {}) },
        ],
      });
    const range =
      vendor.kind === "gemini"
        ? { start: "2026-10-01T00:00:00Z", end: "2026-12-01T00:00:00Z" }
        : undefined;
    const question = userMessage(
      "Search the web for the newest stable version of the Rust programming language. Answer in one sentence.",
    );
    let turn1: LlmResponse | undefined;
    try {
      turn1 = (await streamCollect(directChat, searchRequest([question], range))).resp;
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("web_search", `turn 1 stream failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "web_search", e);
    }
    if (turn1 !== undefined) {
      const { cited, misfit } = checkCitations(turn1);
      if (misfit !== undefined) {
        throw fail("web_search", misfit);
      }
      if (cited && vendor.providerToolBlocks && !hasProviderTool(turn1)) {
        throw fail("web_search", "sources without a provider_tool block");
      }
      if (concatText(turn1.content).trim().length === 0) {
        throw fail("web_search", "turn 1 returned empty text");
      }
      const messages = [
        question,
        toAssistantMessage(turn1),
        userMessage("Say that again in Norwegian."),
      ];
      const turn2 = await directChat.dispatch(searchRequest(messages)).catch((e: unknown) => {
        throw fail("web_search", `turn 2 dispatch failed: ${errorText(e)}`);
      });
      if (concatText(turn2.content).trim().length === 0) {
        throw fail("web_search", "turn 2 returned empty text");
      }
      const usages = [turn1.usage, turn2.usage];
      if (cited) {
        report(targetName, model, "web_search", usages);
      } else {
        reportParams(targetName, model, "web_search", usages, ["not_cited"]);
      }
    }
  }

  // web_fetch: the provider reads a page by its address.
  if (vendor.webFetch) {
    const req = createRequest({
      model,
      messages: [userMessage("Fetch https://example.com and quote the heading of the page.")],
      max_tokens: 4096,
      provider_tools: [{ kind: "web_fetch" }],
    });
    let resp: LlmResponse | undefined;
    try {
      resp = await directChat.dispatch(req);
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("web_fetch", `dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "web_fetch", e);
    }
    if (resp !== undefined) {
      const text = concatText(resp.content);
      if (!text.toLowerCase().includes("example domain")) {
        throw fail("web_fetch", `unexpected answer ${text}`);
      }
      if (vendor.providerToolBlocks && !hasProviderTool(resp)) {
        throw fail("web_fetch", "no provider_tool block");
      }
      report(targetName, model, "web_fetch", [resp.usage]);
    }
  }

  // code_execution: the provider runs code the model writes; the streamed answer then goes back
  // whole, with its container where the provider names one.
  if (vendor.kind !== "openrouter") {
    const question = userMessage(
      "Use code execution to add up the first 20 prime numbers. Reply with only the number.",
    );
    const codeRequest = (messages: readonly Message[], container?: string): LlmRequest =>
      createRequest({
        model,
        messages,
        max_tokens: 4096,
        provider_tools: [
          { kind: "code_execution", ...(container !== undefined ? { container } : {}) },
        ],
      });
    let turn1: LlmResponse | undefined;
    try {
      turn1 = (await streamCollect(directChat, codeRequest([question]))).resp;
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("code_execution", `turn 1 stream failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "code_execution", e);
    }
    if (turn1 !== undefined) {
      const text = concatText(turn1.content);
      if (!text.includes("639") || !hasProviderTool(turn1)) {
        throw fail("code_execution", `expected 639 and a provider_tool block, got ${text}`);
      }
      const container = responseContainerId(turn1);
      if (container === undefined && vendor.kind !== "gemini") {
        throw fail("code_execution", "no container id");
      }
      const again = [
        question,
        toAssistantMessage(turn1),
        userMessage("Now use code execution to subtract 39 from it. Reply with only the number."),
      ];
      let turn2: LlmResponse;
      try {
        turn2 = await directChat.dispatch(codeRequest(again, container));
      } catch (e) {
        throw fail("code_execution", `turn 2 dispatch failed: ${errorText(e)}`);
      }
      if (!concatText(turn2.content).includes("600")) {
        throw fail("code_execution", `expected 600, got ${concatText(turn2.content)}`);
      }
      report(targetName, model, "code_execution", [turn1.usage, turn2.usage]);
    }
  }

  // computer_use: the model asks for a screenshot by its provider's own tool, streamed; the call
  // then goes back whole with a picture as the answer. Gemini wants the page's address beside it.
  if (vendor.kind !== "openrouter") {
    const { image, screen_question, tool_answer_contains } = SMOKE_MEDIA;
    const question = userMessage(screen_question);
    const screenRequest = (messages: readonly Message[]): LlmRequest =>
      createRequest({
        model,
        messages,
        max_tokens: 2048,
        computer_use: { environment: "browser" },
      });
    let turn1: LlmResponse | undefined;
    try {
      turn1 = (await streamCollect(directChat, screenRequest([question]))).resp;
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("computer_use", `turn 1 stream failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "computer_use", e);
    }
    if (turn1 !== undefined) {
      const calls = responseToolUses(turn1);
      const gemini = vendor.kind === "gemini";
      if (calls.length === 0 || calls.some((call) => (call.toolset === undefined) !== gemini)) {
        throw fail(
          "computer_use",
          `turn 1 made no marked call: ${JSON.stringify(turn1.content)}`,
        );
      }
      const results = calls.map((call) =>
        toolResultBlock(
          call,
          "",
          false,
          [imageBlock({ kind: "base64", media_type: image.media_type, data: image.data })],
          gemini ? { url: "https://example.com/" } : undefined,
        ),
      );
      let turn2: LlmResponse;
      try {
        turn2 = await directChat.dispatch(
          screenRequest([question, toAssistantMessage(turn1), toolResultsMessage(results)]),
        );
      } catch (e) {
        throw fail("computer_use", `turn 2 dispatch failed: ${errorText(e)}`);
      }
      const text = concatText(turn2.content).toLowerCase();
      if (!tool_answer_contains.every((word) => text.includes(word))) {
        throw fail("computer_use", `unexpected answer ${text}`);
      }
      report(targetName, model, "computer_use", [turn1.usage, turn2.usage]);
    }
  }

  // mcp: the provider lists a public MCP server's tools and calls them itself; the answer then
  // goes back whole for a second turn, which the vendor must take.
  if (vendor.kind !== "openrouter") {
    const mcpRequest = (messages: readonly Message[]): LlmRequest =>
      createRequest({
        model,
        messages,
        max_tokens: 4096,
        provider_tools: [
          { kind: "mcp", servers: [{ name: MCP_SERVER_NAME, url: MCP_SERVER_URL }] },
        ],
      });
    const question = userMessage(
      "Use the docs server to find what the Responses API is. Answer in one sentence.",
    );
    let turn1: LlmResponse | undefined;
    try {
      turn1 = await directChat.dispatch(mcpRequest([question]));
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("mcp", `turn 1 dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "mcp", e);
    }
    if (turn1 !== undefined) {
      if (!hasProviderTool(turn1)) {
        throw fail("mcp", "turn 1 has no provider_tool block");
      }
      if (concatText(turn1.content).trim().length === 0) {
        throw fail("mcp", "turn 1 has no text");
      }
      let turn2: LlmResponse;
      try {
        turn2 = await directChat.dispatch(
          mcpRequest([
            question,
            toAssistantMessage(turn1),
            userMessage("Now name one built-in tool of that API, in a few words."),
          ]),
        );
      } catch (e) {
        throw fail("mcp", `turn 2 dispatch failed: ${errorText(e)}`);
      }
      if (concatText(turn2.content).trim().length === 0) {
        throw fail("mcp", "turn 2 has no text");
      }
      report(targetName, model, "mcp", [turn1.usage, turn2.usage]);
    }
  }

  // tool_search: three deferred tools behind the provider's tool search; the model must find and
  // call the weather tool, and the answer goes back whole with the result. OpenAI takes the call
  // back only with its namespace.
  if (vendor.kind === "anthropic" || vendor.kind === "openai") {
    const other = (name: string, description: string): ToolDefinition => ({
      name,
      description,
      input_schema: {
        type: "object",
        properties: { city: { type: "string" } },
        required: ["city"],
        additionalProperties: false,
      },
      defer_loading: true,
    });
    const tools: ToolDefinition[] = [
      { ...WEATHER_TOOL, defer_loading: true },
      other("get_stock_price", "Return the price of a stock."),
      other("send_email", "Send an email."),
    ];
    const searchRequest = (messages: readonly Message[]): LlmRequest =>
      createRequest({
        model,
        messages,
        max_tokens: 1024,
        tools,
        provider_tools: [{ kind: "tool_search" }],
      });
    const question = userMessage("What is the weather in Oslo? Use your tools.");
    let turn1: LlmResponse | undefined;
    try {
      turn1 = await directChat.dispatch(searchRequest([question]));
    } catch (e) {
      if (!refusedByModel(e)) {
        throw fail("tool_search", `turn 1 dispatch failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "tool_search", e);
    }
    if (turn1 !== undefined) {
      if (!hasProviderTool(turn1)) {
        throw fail("tool_search", "turn 1 has no provider_tool block");
      }
      const call = responseToolUses(turn1).find((c) => c.name === WEATHER_TOOL.name);
      if (call === undefined) {
        throw fail("tool_search", "turn 1 did not call get_weather");
      }
      let turn2: LlmResponse;
      try {
        turn2 = await directChat.dispatch(
          searchRequest([
            question,
            toAssistantMessage(turn1),
            toolResultsMessage([toolResultBlock(call.id, "Sunny, 3 C")]),
          ]),
        );
      } catch (e) {
        throw fail("tool_search", `turn 2 dispatch failed: ${errorText(e)}`);
      }
      if (concatText(turn2.content).trim().length === 0) {
        throw fail("tool_search", "turn 2 has no text");
      }
      report(targetName, model, "tool_search", [turn1.usage, turn2.usage]);
    }
  }

  // thinking_replay: streamed reasoning with its signature (Anthropic), encrypted content
  // (OpenAI) or tool call signature (Gemini), then the reply replayed verbatim with the tool
  // result; the vendor checks it. A model without reasoning refuses the level.
  {
    const turn1 = weatherRequest(
      model,
      "First count the prime numbers below 200, then call get_weather for Oslo.",
      4096,
      { tool_choice: { kind: "auto" }, reasoning: "high" },
    );
    let collected: { resp: LlmResponse; seen: StreamingChunk["kind"][] } | undefined;
    try {
      collected = await streamCollect(directChat, turn1);
    } catch (e) {
      if (!vendor.reasoningOptional || !refusedByModel(e)) {
        throw fail("thinking_replay", `turn 1 stream failed: ${errorText(e)}`);
      }
      reportRefused(targetName, model, "thinking_replay", e);
    }
    if (collected !== undefined) {
      const { resp: turn1Resp, seen } = collected;
      const { proof, chunk } = replayProof(vendor.thinkingProof, turn1Resp);
      const calls = responseToolUses(turn1Resp);
      const notReasoned = vendor.reasoningOptional && !turn1Resp.content.some((b) => b.kind === "thinking");
      if ((!notReasoned && (!proof || !seen.includes(chunk))) || calls.length === 0) {
        throw fail(
          "thinking_replay",
          `expected replayable thinking (${chunk}) and a tool call, saw ${JSON.stringify(seen)} and ${calls.length} calls`,
        );
      }
      const turn2 = createRequest({
        model,
        messages: [
          ...turn1.messages,
          toAssistantMessage(turn1Resp),
          toolResultsMessage(calls.map((call) => toolResultBlock(call.id, WEATHER_TOOL_OUTPUT))),
        ],
        max_tokens: 4096,
        tools: [WEATHER_TOOL],
        tool_choice: { kind: "auto" },
        reasoning: "high",
      });
      const turn2Resp = await directChat.dispatch(turn2).catch((e: unknown) => {
        throw fail("thinking_replay", `turn 2 failed: ${errorText(e)}`);
      });
      if (concatText(turn2Resp.content).trim().length === 0) {
        throw fail("thinking_replay", "turn 2 returned no text");
      }
      if (notReasoned) {
        reportParams(targetName, model, "thinking_replay", [turn1Resp.usage, turn2Resp.usage], ["not_reasoned"]);
      } else {
        report(targetName, model, "thinking_replay", [turn1Resp.usage, turn2Resp.usage]);
      }
    }
  }

  // cancel_stream: cancelling after the first text delta ends the stream as cancelled.
  {
    const req = createRequest({
      model,
      messages: [systemMessage(SYSTEM_PROMPT), userMessage("Write the numbers from 1 to 300, one per line.")],
      max_tokens: 1024,
    });
    const controller = new AbortController();
    const stream = await directChat.dispatchStream(req, controller.signal).catch((e: unknown) => {
      throw fail("cancel_stream", `dispatchStream failed: ${errorText(e)}`);
    });
    const consume = async (): Promise<"cancelled" | "ended"> => {
      try {
        for await (const chunk of stream) {
          if (chunk.kind === "text_delta" && !controller.signal.aborted) {
            controller.abort();
          }
        }
      } catch (e) {
        if (e instanceof LlmClientError && e.kind === "cancelled") {
          return "cancelled";
        }
        throw fail("cancel_stream", `unexpected error ${errorText(e)}`);
      }
      return "ended";
    };
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<"timeout">((resolve) => {
      timer = setTimeout(() => resolve("timeout"), CANCEL_WAIT_MS);
    });
    const consumed = consume();
    // A late rejection after the timeout has already failed the check is not unhandled.
    consumed.catch(() => {});
    let outcome: "cancelled" | "ended" | "timeout";
    try {
      outcome = await Promise.race([consumed, timeout]);
    } finally {
      clearTimeout(timer);
    }
    if (outcome === "timeout") {
      // Stop the live stream so it is not read (and billed) on after the check failed.
      controller.abort();
      throw fail("cancel_stream", "no cancelled within 30 s");
    }
    if (outcome === "ended") {
      throw fail("cancel_stream", "stream ended without cancelled");
    }
    report(targetName, model, "cancel_stream", []);
  }

  // embeddings: texts that mean the same lie closer, and a text that is too long is refused.
  if (vendor.embeddingModel !== undefined) {
    const embeddingModel = vendor.embeddingModel;
    const embedder = recorded.embedder;
    if (embedder === undefined) {
      throw fail("embeddings", "the provider gives out no embedder");
    }
    const resp = await embedder
      .embed({ model: embeddingModel, inputs: EMBEDDING_TEXTS, dimensions: 128 })
      .catch((e: unknown) => {
        throw fail("embeddings", `embed failed: ${errorText(e)}`);
      });
    const [cat, kitten, bank] = resp.embeddings;
    if (resp.embeddings.length !== 3 || cat === undefined || kitten === undefined || bank === undefined) {
      throw fail("embeddings", `${resp.embeddings.length} vectors for 3 texts`);
    }
    if (resp.embeddings.some((v) => v.length !== 128)) {
      throw fail("embeddings", "a vector is not 128 numbers");
    }
    const near = cosine(cat, kitten);
    const far = cosine(cat, bank);
    if (!(near > far)) {
      throw fail("embeddings", `the texts that mean the same are not closer: ${near} and ${far}`);
    }
    if (!resp.usage?.input_tokens) {
      throw fail("embeddings", "no token count");
    }
    const outcome = await embedder.embed({ model: embeddingModel, inputs: ["word ".repeat(10_000)] }).then(
      () => "vectors",
      (e: unknown) => (e instanceof LlmClientError ? e.kind : errorText(e)),
    );
    if (outcome !== "context_exceeded") {
      throw fail("embeddings", `expected context_exceeded for a long text, got ${outcome}`);
    }
    report(targetName, model, "embeddings", [
      { input_tokens: resp.usage.input_tokens, output_tokens: 0, cached_tokens: 0 },
    ]);
  }

  // transcription: the recording comes back as text, with word times and a speaker where the provider has them.
  if (vendor.transcriptionModel !== undefined) {
    const { media_type, data, language, term, says } = SMOKE_MEDIA.recording;
    const transcriber = recorded.transcriber;
    if (transcriber === undefined) {
      throw fail("transcription", "the provider gives out no transcriber");
    }
    const detailed = recorded.kind() !== "openai";
    const resp = await transcriber
      .transcribe({
        model: vendor.transcriptionModel,
        audio: { kind: "base64", media_type, data },
        languages: [language],
        vocabulary: [term],
        word_timestamps: detailed,
        speakers: detailed,
      })
      .catch((e: unknown) => {
        throw fail("transcription", `transcribe failed: ${errorText(e)}`);
      });
    if (!resp.text.toLowerCase().includes(says)) {
      throw fail("transcription", `unexpected transcript ${resp.text}`);
    }
    const first = resp.words[0];
    const last = resp.words.at(-1);
    if (detailed && !(first !== undefined && last !== undefined && first.start < last.end)) {
      throw fail("transcription", `the words are not in order: ${JSON.stringify(resp.words)}`);
    }
    if (resp.usage === undefined) {
      throw fail("transcription", "no usage");
    }
    const { input_tokens = 0, output_tokens = 0 } = resp.usage;
    report(targetName, model, "transcription", [{ input_tokens, output_tokens, cached_tokens: 0 }]);
  }

  // image: one image from a text, and that image changed.
  if (vendor.imageModel !== undefined) {
    const generator = recorded.imageGenerator;
    if (generator === undefined) {
      throw fail("image", "the provider gives out no image generator");
    }
    const usages: TokenUsage[] = [];
    let made: MediaSource | undefined;
    for (const prompt of [SMOKE_MEDIA.image_prompt, SMOKE_MEDIA.image_edit_prompt]) {
      const resp = await generator
        .generateImage({
          model: vendor.imageModel,
          prompt,
          images: made === undefined ? [] : [made],
          output_format: "jpeg",
          ...(recorded.kind() === "gemini" ? {} : { quality: "low" }),
        })
        .catch((e: unknown) => {
          throw fail("image", `${prompt} failed: ${errorText(e)}`);
        });
      const image = resp.images[0];
      const bytes = Buffer.from(image?.data ?? []);
      if (image?.media_type !== "image/jpeg" || !bytes.toString("hex").startsWith("ffd8ff")) {
        throw fail("image", `${prompt} gave ${bytes.length} bytes of ${image?.media_type}, not a JPEG`);
      }
      made = { kind: "base64", media_type: image.media_type, data: bytes.toString("base64") };
      if (resp.usage === undefined) {
        throw fail("image", "no usage");
      }
      const { input_tokens = 0, output_tokens = 0 } = resp.usage;
      usages.push({ input_tokens, output_tokens, cached_tokens: 0 });
    }
    report(targetName, model, "image", usages);
  }

  // speech: a sentence read aloud as WAV; speech_stream: the same as PCM while it is made.
  if (vendor.speech !== undefined) {
    const { model: speechModel, voice } = vendor.speech;
    const usage = await speak(recorded, speechModel, voice).catch((e: unknown) => {
      throw fail("speech", errorText(e));
    });
    report(targetName, model, "speech", [usage]);
    const streamed = await speakStream(recorded, speechModel, voice).catch((e: unknown) => {
      throw fail("speech_stream", errorText(e));
    });
    report(targetName, model, "speech_stream", [streamed]);
  }

  // decisions: a yes/no, a choice and a score about one text, a model the vendor does not have refused, and on OpenAI
  // the same questions about a JSON object.
  if (vendor.decisionModel !== undefined) {
    const decisionModel = vendor.decisionModel;
    const counted = async (state: DecisionState): Promise<TokenUsage> => {
      const usage = await decide(recorded, decisionModel, state).catch((e: unknown) => {
        throw fail("decisions", `${state.kind} state: ${errorText(e)}`);
      });
      if (!usage?.input_tokens) {
        throw fail("decisions", `${state.kind} state: no token count`);
      }
      return usage;
    };
    const text: DecisionState = { kind: "text", text: DECISION_TEXT };
    const usages = [await counted(text)];
    const outcome = await recorded.decider?.decide(decisionRequest(vendor.unknownModel, text)).then(
      () => "answers",
      (e: unknown) => (e instanceof LlmClientError ? e.kind : errorText(e)),
    );
    if (outcome !== "status") {
      throw fail("decisions", `expected a status error for an unknown model, got ${outcome}`);
    }
    if (vendor.kind === "openai") {
      usages.push(
        await counted({ kind: "json", value: { order: 4471, channel: "email", message: DECISION_TEXT } }),
      );
    }
    report(targetName, model, "decisions", usages);
  }

  // error_unknown_model and error_bad_key: vendor refusals surface as status errors.
  const expectStatus = async (
    check: string,
    provider: Provider,
    req: LlmRequest,
    status: number,
  ): Promise<void> => {
    let outcome: string;
    try {
      const resp = await chatOf(provider).dispatch(req);
      outcome = `a reply from ${resp.model_id}`;
    } catch (e) {
      if (e instanceof LlmClientError && e.error.kind === "status" && e.error.status === status) {
        report(targetName, model, check, []);
        return;
      }
      outcome = errorText(e);
    }
    throw fail(check, `expected status ${status}, got ${outcome}`);
  };
  await expectStatus(
    "error_unknown_model",
    direct,
    createRequest({ model: vendor.unknownModel, messages: [userMessage(PONG_PROMPT)], max_tokens: 16 }),
    vendor.unknownModelStatus,
  );
  await expectStatus(
    "error_bad_key",
    badKey,
    createRequest({ model, messages: [userMessage(PONG_PROMPT)], max_tokens: 16 }),
    vendor.badKeyStatus,
  );
}

/** Writes the target's cassette to `SMOKE_CASSETTE_DIR/ts-<target>.json` when that variable is set. */
function writeCassette(recorder: RecordingProvider, targetName: string): void {
  const dir = envNonEmpty("SMOKE_CASSETTE_DIR");
  if (dir === undefined) {
    return;
  }
  const path = join(dir, `ts-${targetName}.json`);
  writeFileSync(path, `${JSON.stringify(recorder.toCassette(`smoke/${targetName}`), null, 2)}\n`);
  console.info(`[smoke] target=${targetName} cassette=${path}`);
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
  {
    scenarioId: "smoke/system_one",
    targetName: "selftest:system_one",
    model: "laya",
    build: (baseUrl) => ({
      profile: ProviderProfile.create({
        id: "smoke-system-one",
        kind: "system_one",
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

/** The edge checks of a live target, by its name: azure, compat and system_one have none. */
function liveEdgeVendor(targetName: string): EdgeVendor | undefined {
  switch (targetName) {
    case "anthropic":
      return ANTHROPIC_EDGES;
    case "openai":
      return OPENAI_EDGES;
    case "gemini":
      return GEMINI_EDGES;
    case "openrouter":
      return OPENROUTER_EDGES;
    default:
      return undefined;
  }
}

function discoverLiveTargets(): LiveTargetConfig[] {
  const targets: LiveTargetConfig[] = [];

  // 1. openai
  const openaiKey = envNonEmpty("OPENAI_API_KEY");
  if (openaiKey !== undefined) {
    const model = envNonEmpty("SMOKE_OPENAI_MODEL") ?? "gpt-6-luna";
    const baseUrl = envNonEmpty("SMOKE_OPENAI_BASE_URL");
    targets.push({
      targetName: "openai",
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
      targetName: "gemini",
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
    const model = envNonEmpty("SMOKE_ANTHROPIC_MODEL") ?? "claude-haiku-5-5";
    const baseUrl = envNonEmpty("SMOKE_ANTHROPIC_BASE_URL");
    targets.push({
      targetName: "anthropic",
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
      targetName: "openrouter",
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
      targetName: "azure",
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
      targetName: "compat",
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

  // 7. system_one
  const systemOneBaseUrl = envNonEmpty("SMOKE_SYSTEM_ONE_BASE_URL");
  const systemOneModel = envNonEmpty("SMOKE_SYSTEM_ONE_MODEL");
  if (systemOneBaseUrl !== undefined && systemOneModel !== undefined) {
    const systemOneKey = envNonEmpty("SMOKE_SYSTEM_ONE_API_KEY");
    targets.push({
      targetName: "system_one",
      model: systemOneModel,
      build: () => ({
        profile: ProviderProfile.create({
          id: "live-system-one",
          kind: "system_one",
          base_url: systemOneBaseUrl,
        }),
        credential: systemOneKey !== undefined ? ProviderCredential.apiKey(systemOneKey) : undefined,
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
  // The smoke harness runs only on a developer machine: its self-test is skipped in CI.
  it.skipIf(process.env["CI"] !== undefined)(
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
            using provider = createProvider(
              profile,
              credential,
              smokeOptions(scenario.targetName, SELFTEST_OPTIONS),
            );
            const edges = edgeVendor(profile.kind);
            if (profile.kind === "system_one") {
              await runSystemOne(provider, scenario.targetName, scenario.model);
            } else {
              await runSmokeTarget(provider, scenario.targetName, scenario.model, edges);
            }
            if (edges !== undefined) {
              using badKey = badKeyProvider(edges, begin.base_url, SELFTEST_OPTIONS);
              await runEdges(edges, provider, provider, badKey, scenario.targetName, scenario.model);
            }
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
    60_000,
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
            "  - compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (optional: SMOKE_COMPAT_API_KEY, SMOKE_COMPAT_EMBEDDING_MODEL, SMOKE_COMPAT_TRANSCRIPTION_MODEL, SMOKE_COMPAT_SPEECH_MODEL)",
            "  - system_one: SMOKE_SYSTEM_ONE_BASE_URL + SMOKE_SYSTEM_ONE_MODEL (optional: SMOKE_SYSTEM_ONE_API_KEY)",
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
          // The recorder passes every call through and keeps the unary replies, so a passing
          // target leaves a cassette at no extra cost.
          // Closing the recorder closes `direct`, the provider it wraps.
          const direct = createProvider(profile, credential, smokeOptions(target.targetName));
          using recorder = new RecordingProvider(direct);
          if (target.targetName === "system_one") {
            // Decisions are not recorded, so this target leaves no cassette.
            await runSystemOne(direct, target.targetName, target.model);
            continue;
          }
          // azure and compat (both openai_compatible) have no edge checks.
          const edges = liveEdgeVendor(target.targetName);
          await runSmokeTarget(recorder, target.targetName, target.model, edges);
          if (edges !== undefined) {
            using badKey = badKeyProvider(edges, envNonEmpty(edges.baseUrlEnv));
            await runEdges(edges, recorder, direct, badKey, target.targetName, target.model);
          }
          if (target.targetName === "compat") {
            await runCompatExtras(recorder, target.targetName, target.model);
          }
          writeCassette(recorder, target.targetName);
        } catch (err) {
          const msg = `${target.targetName} (model=${target.model}): ${err instanceof Error ? err.message : String(err)}`;
          console.error(`[smoke] FAIL ${msg}`);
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

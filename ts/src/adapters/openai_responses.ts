import { randomUUID } from "node:crypto";
import {
  cloneCredential,
  exposeCredential,
  type ProviderAuthMode,
  type ProviderCredential,
} from "../credential.js";
import { classifyGenericStatus, HttpEgress } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  preflightCheck,
  resolveClientOptions,
  type ChunkStream,
  type ClientOptions,
  type LlmProvider,
} from "../provider.js";
import { isStrictConformant } from "../schema.js";
import type { SseEvent } from "../sse.js";
import {
  isPlainObject,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModelInfo,
  type ProviderCapability,
  type StreamingChunk,
  type TokenUsage,
  parseWireJson,
} from "../types.js";
import {
  asNonEmptyString,
  asNonNegInt,
  asRecord,
  asString,
  decodeUtf8Lossy,
  extractSingleSystemText,
  parseOpenAiError,
  parseOpenAiModelsList,
} from "./shared.js";

export const OPENAI_DEFAULT_BASE_URL = "https://api.openai.com";

const DEFAULT_OPENAI_CAPABILITIES: readonly ProviderCapability[] = [
  "basic_completion",
  "streaming",
  "tool_use",
  "structured_outputs",
  "multi_turn_reasoning",
  "prompt_caching",
];

export class OpenAiResponsesProvider implements LlmProvider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential;
  readonly #authMode: ProviderAuthMode;
  readonly #egress: HttpEgress;
  readonly #capabilities: ReadonlySet<ProviderCapability>;
  #closed = false;

  constructor(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ) {
    if (profile.kind !== "openai") {
      throw LlmClientError.configuration("OpenAiResponsesProvider requires ProviderKind 'openai'");
    }
    if (credential === null || credential === undefined) {
      throw LlmClientError.configuration("openai provider requires an api_key credential");
    }
    if (credential.isClosed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    if (credential.kind !== "api_key") {
      throw LlmClientError.configuration(
        `openai provider requires api_key credential, got ${credential.authMode()}`,
      );
    }
    const resolved = resolveClientOptions(options);
    // The egress refuses an observer; build it before the secret is copied, so a refusal leaves no copy.
    this.#egress = new HttpEgress(resolved);
    const ownedCredential = cloneCredential(credential);
    this.#profile = profile;
    this.#credential = ownedCredential;
    this.#authMode = ownedCredential.authMode();
    this.#capabilities =
      resolved.capabilitiesOverride !== undefined
        ? new Set(resolved.capabilitiesOverride)
        : new Set(DEFAULT_OPENAI_CAPABILITIES);
  }

  name(): string {
    return this.#profile.id;
  }

  kind(): ProviderKind {
    return "openai";
  }

  authMode(): ProviderAuthMode {
    return this.#authMode;
  }

  capabilities(): ReadonlySet<ProviderCapability> {
    return new Set(this.#capabilities);
  }

  capabilitiesFor(_model: string): ReadonlySet<ProviderCapability> {
    return this.capabilities();
  }

  minOutputTokens(): number {
    return 16;
  }

  async dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse> {
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    preflightCheck(this, request, false, signal);
    const body = JSON.stringify(buildResponsesBody(request, false));
    const url = this.#endpointUrl();

    const resp = await this.#egress.sendUnaryWithRetry(signal, () => ({
      url,
      method: "POST",
      headers: {
        authorization: this.#buildAuthHeader(),
        "content-type": "application/json",
      },
      body,
    }));

    if (resp.status < 200 || resp.status >= 300) {
      const parsed = parseOpenAiError(resp.status, resp.body, request.model);
      if (parsed.kind === "classified") {
        throw parsed.error;
      }
      throw classifyGenericStatus(
        resp.status,
        resp.headers,
        parsed.message,
        this.#egress.options.maxRetryAfterMs,
      );
    }

    let val: unknown;
    try {
      val = parseWireJson(decodeUtf8Lossy(resp.body));
    } catch (err) {
      throw LlmClientError.parse(
        `invalid Responses JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    return parseResponsesBody(val, request.model);
  }

  async dispatchStream(request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream> {
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    preflightCheck(this, request, true, signal);
    const body = JSON.stringify(buildResponsesBody(request, true));
    const url = this.#endpointUrl();

    const handle = await this.#egress.sendStreamWithRetry(signal, () => ({
      url,
      method: "POST",
      headers: {
        authorization: this.#buildAuthHeader(),
        "content-type": "application/json",
        accept: "text/event-stream",
      },
      body,
    }));

    const status = handle.response.status;
    if (status < 200 || status >= 300) {
      const rawBody = await this.#egress.readErrorBody(handle, signal);
      const parsed = parseOpenAiError(status, rawBody, request.model);
      if (parsed.kind === "classified") {
        throw parsed.error;
      }
      throw classifyGenericStatus(
        status,
        handle.response.headers,
        parsed.message,
        this.#egress.options.maxRetryAfterMs,
      );
    }

    const initial: StreamingChunk[] = [{ kind: "model_id", model: request.model }];
    const translator = new ResponsesStreamTranslator(request.model);
    return this.#egress.createSseStream(handle, initial, signal, (ev) => translator.translate(ev));
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    if (signal?.aborted) {
      throw LlmClientError.cancelled();
    }
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    const url = this.#modelsUrl();
    const resp = await this.#egress.sendUnaryWithRetry(signal, () => ({
      url,
      method: "GET",
      headers: {
        authorization: this.#buildAuthHeader(),
      },
    }));

    if (resp.status < 200 || resp.status >= 300) {
      const parsed = parseOpenAiError(resp.status, resp.body, "");
      if (parsed.kind === "classified") {
        throw parsed.error;
      }
      throw classifyGenericStatus(
        resp.status,
        resp.headers,
        parsed.message,
        this.#egress.options.maxRetryAfterMs,
      );
    }

    return parseOpenAiModelsList(this, resp.body, false);
  }

  close(): void {
    this.#closed = true;
    this.#credential.close();
  }

  [Symbol.dispose](): void {
    this.close();
  }

  #endpointUrl(): string {
    const base = this.#profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL;
    return `${base}/v1/responses`;
  }

  #modelsUrl(): string {
    const base = this.#profile.baseUrl ?? OPENAI_DEFAULT_BASE_URL;
    return `${base}/v1/models`;
  }

  #buildAuthHeader(): string {
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    const exposed = exposeCredential(this.#credential);
    if (exposed.kind !== "api_key") {
      throw LlmClientError.configuration("openai provider requires api_key credential");
    }
    return `Bearer ${exposed.key}`;
  }
}

function buildResponsesBody(request: LlmRequest, stream: boolean): Record<string, unknown> {
  const instructions = extractSingleSystemText(request.messages);
  const inputItems: unknown[] = [];

  for (const msg of request.messages) {
    if (msg.role === "system") {
      continue;
    }
    let roleStr: "user" | "assistant";
    switch (msg.role) {
      case "user":
        roleStr = "user";
        break;
      case "assistant":
        roleStr = "assistant";
        break;
      default:
        assertNever(msg.role, "unhandled non-system Role");
    }
    const textPartType = msg.role === "user" ? "input_text" : "output_text";
    let pendingParts: unknown[] = [];
    const flushParts = (): void => {
      if (pendingParts.length > 0) {
        inputItems.push({ type: "message", role: roleStr, content: pendingParts });
        pendingParts = [];
      }
    };

    for (const block of msg.content) {
      switch (block.kind) {
        case "text":
          pendingParts.push({ type: textPartType, text: block.text });
          break;
        case "tool_use":
          flushParts();
          inputItems.push({
            type: "function_call",
            call_id: block.id,
            name: block.name,
            arguments: JSON.stringify(block.input),
          });
          break;
        case "tool_result": {
          flushParts();
          const wireOut = block.is_error ? JSON.stringify({ error: block.output }) : block.output;
          inputItems.push({
            type: "function_call_output",
            call_id: block.tool_use_id,
            output: wireOut,
          });
          break;
        }
        case "thinking": {
          flushParts();
          const item: Record<string, unknown> = {
            type: "reasoning",
            summary:
              block.text.length > 0 ? [{ type: "summary_text", text: block.text }] : [],
          };
          if (block.encrypted !== undefined) {
            item["encrypted_content"] = block.encrypted;
          }
          inputItems.push(item);
          break;
        }
        case "redacted_thinking":
          break;
        default:
          assertNever(block, "unhandled ContentBlock");
      }
    }
    flushParts();
  }

  const body: Record<string, unknown> = {
    model: request.model,
    input: inputItems,
    max_output_tokens: request.max_tokens,
    store: false,
    stream,
  };

  if (instructions !== undefined) {
    body["instructions"] = instructions;
  }

  if (request.tools.length > 0) {
    body["tools"] = request.tools.map((t) => ({
      type: "function",
      name: t.name,
      description: t.description,
      parameters: t.input_schema,
      strict: isStrictConformant(t.input_schema),
    }));
  }

  if (request.tool_choice !== undefined) {
    const tc = request.tool_choice;
    switch (tc.kind) {
      case "auto":
        body["tool_choice"] = "auto";
        break;
      case "none":
        body["tool_choice"] = "none";
        break;
      case "required":
        body["tool_choice"] = "required";
        break;
      case "tool":
        body["tool_choice"] = { type: "function", name: tc.name };
        break;
      default:
        assertNever(tc, "unhandled ToolChoice");
    }
  }

  switch (request.response_format.kind) {
    case "auto":
      break;
    case "json_schema":
      body["text"] = {
        format: {
          type: "json_schema",
          name: request.response_format.name,
          schema: request.response_format.schema,
          strict: true,
        },
      };
      break;
    default:
      assertNever(request.response_format, "unhandled ResponseFormat");
  }

  if (request.sampling.temperature !== undefined) {
    body["temperature"] = request.sampling.temperature;
  }
  if (request.sampling.top_p !== undefined) {
    body["top_p"] = request.sampling.top_p;
  }
  if (request.reasoning !== undefined) {
    body["reasoning"] = { effort: request.reasoning };
  }

  return body;
}

function parseResponsesUsage(usageVal: unknown): TokenUsage {
  const u = asRecord(usageVal);
  if (u === undefined) {
    return { input_tokens: 0, output_tokens: 0, cached_tokens: 0 };
  }
  // OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count.
  const input_tokens = asNonNegInt(u["input_tokens"]) ?? 0;
  const output_tokens = asNonNegInt(u["output_tokens"]) ?? 0;
  const details = asRecord(u["input_tokens_details"]);
  const cached_tokens = asNonNegInt(details?.["cached_tokens"]) ?? 0;
  return { input_tokens, output_tokens, cached_tokens };
}

function mapIncompleteReason(reason: string | undefined): FinishReason {
  if (reason === "max_output_tokens") {
    return { kind: "max_tokens" };
  }
  if (reason === "content_filter") {
    return { kind: "filtered", reason: { kind: "safety" } };
  }
  if (reason !== undefined && reason.length > 0) {
    return { kind: "filtered", reason: { kind: "other", reason } };
  }
  return { kind: "max_tokens" };
}

function parseResponsesBody(val: unknown, fallbackModel: string): LlmResponse {
  const root = asRecord(val);
  if (root === undefined) {
    throw LlmClientError.parse("OpenAI Responses body must be a JSON object");
  }

  const respStatus = asString(root["status"]);
  const content: ContentBlock[] = [];
  let sawRefusal = false;
  let sawToolCall = false;

  const outputs = root["output"];
  if (Array.isArray(outputs)) {
    for (const rawItem of outputs) {
      const item = asRecord(rawItem);
      if (item === undefined) {
        continue;
      }
      const ty = asString(item["type"]) ?? "";
      if (ty === "message") {
        const parts = item["content"];
        if (Array.isArray(parts)) {
          for (const rawPart of parts) {
            const p = asRecord(rawPart);
            if (p === undefined) {
              continue;
            }
            const pType = asString(p["type"]);
            if (pType === "output_text") {
              const t = asNonEmptyString(p["text"]);
              if (t !== undefined) {
                content.push({ kind: "text", text: t });
              }
            } else if (pType === "refusal") {
              sawRefusal = true;
              const t = asNonEmptyString(p["refusal"]);
              if (t !== undefined) {
                content.push({ kind: "text", text: t });
              }
            }
          }
        }
      } else if (ty === "reasoning") {
        let summaryText = "";
        const summary = item["summary"];
        if (Array.isArray(summary)) {
          const texts: string[] = [];
          for (const s of summary) {
            const t = asString(asRecord(s)?.["text"]);
            if (t !== undefined) {
              texts.push(t);
            }
          }
          summaryText = texts.join("\n");
        }
        const encrypted = asNonEmptyString(item["encrypted_content"]);
        if (summaryText.length > 0 || encrypted !== undefined) {
          content.push({
            kind: "thinking",
            text: summaryText,
            ...(encrypted !== undefined ? { encrypted } : {}),
          });
        }
      } else if (ty === "function_call") {
        const itemStatus = asString(item["status"]);
        if (itemStatus === "incomplete") {
          continue;
        }
        const id = asString(item["call_id"]) ?? asString(item["id"]) ?? "";
        const name = asString(item["name"]) ?? "";
        const argsStr = asString(item["arguments"]) ?? "";
        let input: JsonObject;
        if (argsStr === "") {
          input = {};
        } else {
          let parsed: unknown;
          try {
            parsed = parseWireJson(argsStr);
          } catch (err) {
            if (respStatus === "incomplete") {
              continue;
            }
            throw LlmClientError.parse(
              `invalid OpenAI function_call arguments JSON: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
          if (!isPlainObject(parsed)) {
            if (respStatus === "incomplete") {
              continue;
            }
            throw LlmClientError.parse("OpenAI function_call arguments must be a JSON object");
          }
          input = parsed as JsonObject;
        }
        sawToolCall = true;
        content.push({ kind: "tool_use", id, name, input });
      } else if (ty === "refusal") {
        sawRefusal = true;
        const t = asNonEmptyString(item["refusal"]);
        if (t !== undefined) {
          content.push({ kind: "text", text: t });
        }
      }
    }
  }

  let finishReason: FinishReason;
  if (sawRefusal) {
    finishReason = { kind: "filtered", reason: { kind: "safety" } };
  } else if (respStatus === "incomplete") {
    const details = asRecord(root["incomplete_details"]);
    finishReason = mapIncompleteReason(asString(details?.["reason"]));
  } else if (sawToolCall) {
    finishReason = { kind: "tool_use" };
  } else {
    finishReason = { kind: "end_turn" };
  }

  const modelId = asNonEmptyString(root["model"]) ?? fallbackModel;

  return {
    content,
    finish_reason: finishReason,
    usage: parseResponsesUsage(root["usage"]),
    model_id: modelId,
  };
}

function isCompleteJsonObject(raw: string): boolean {
  if (raw === "") {
    return true;
  }
  try {
    return isPlainObject(parseWireJson(raw));
  } catch {
    return false;
  }
}

/**
 * A `function_call` item held until `response.output_item.done`, so an incomplete call is dropped
 * as unary drops it (spec §7).
 */
interface PendingCall {
  readonly id: string;
  readonly name: string;
  readonly deltas: string[];
}

/** The call's `tool_use_start` and argument deltas, followed by `tool_use_stop` when `stop`. */
function pendingCallChunks(call: PendingCall, stop: boolean): StreamingChunk[] {
  const chunks: StreamingChunk[] = [{ kind: "tool_use_start", id: call.id, name: call.name }];
  for (const partial_args of call.deltas) {
    chunks.push({ kind: "tool_use_delta", partial_args });
  }
  if (stop) {
    chunks.push({ kind: "tool_use_stop" });
  }
  return chunks;
}

class ResponsesStreamTranslator {
  readonly #model: string;
  #openItems = new Map<number, { kind: string; args: string; call?: PendingCall }>();
  #sawRefusal = false;
  #sawToolCall = false;

  constructor(model: string) {
    this.#model = model;
  }

  translate(ev: SseEvent): StreamingChunk[] {
    const data = ev.data.trim();
    if (data.length === 0 || data === "[DONE]") {
      return [];
    }
    let val: unknown;
    try {
      val = parseWireJson(data);
    } catch (err) {
      throw LlmClientError.parse(
        `invalid Responses SSE JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const root = asRecord(val);
    if (root === undefined) {
      return [];
    }

    const eventName = ev.event ?? asString(root["type"]);
    if (eventName === undefined) {
      return [];
    }

    const chunks: StreamingChunk[] = [];
    switch (eventName) {
      case "response.created": {
        const m = asNonEmptyString(asRecord(root["response"])?.["model"]);
        if (m !== undefined) {
          chunks.push({ kind: "model_id", model: m });
        }
        break;
      }
      case "response.output_item.added": {
        const idx = asNonNegInt(root["output_index"]) ?? 0;
        const item = asRecord(root["item"]);
        if (item !== undefined) {
          const ty = asString(item["type"]) ?? "";
          if (ty === "function_call") {
            const id =
              asNonEmptyString(item["call_id"]) ??
              asNonEmptyString(item["id"]) ??
              `openai-call:${randomUUID()}`;
            const name = asString(item["name"]) ?? "";
            this.#openItems.set(idx, { kind: ty, args: "", call: { id, name, deltas: [] } });
          } else {
            this.#openItems.set(idx, { kind: ty, args: "" });
          }
        }
        break;
      }
      case "response.output_item.done": {
        const idx = asNonNegInt(root["output_index"]) ?? 0;
        const open = this.#openItems.get(idx);
        this.#openItems.delete(idx);
        const item = asRecord(root["item"]);
        const itemStatus = asString(item?.["status"]);
        if (open?.kind === "function_call" && open.call !== undefined) {
          if (itemStatus !== "incomplete") {
            if (isCompleteJsonObject(open.args)) {
              this.#sawToolCall = true;
              chunks.push(...pendingCallChunks(open.call, true));
            } else {
              // Truncated arguments: held to the terminal event, which drops the call on an
              // incomplete response.
              this.#openItems.set(idx, open);
            }
          }
        } else if (open?.kind === "reasoning") {
          const enc = asNonEmptyString(item?.["encrypted_content"]);
          if (enc !== undefined) {
            chunks.push({ kind: "thinking_encrypted", encrypted: enc });
          }
        }
        break;
      }
      case "response.output_text.delta": {
        const delta = asNonEmptyString(root["delta"]);
        if (delta !== undefined) {
          chunks.push({ kind: "text_delta", text: delta });
        }
        break;
      }
      case "response.refusal.delta": {
        this.#sawRefusal = true;
        const delta = asNonEmptyString(root["delta"]);
        if (delta !== undefined) {
          chunks.push({ kind: "text_delta", text: delta });
        }
        break;
      }
      case "response.function_call_arguments.delta": {
        const idx = asNonNegInt(root["output_index"]) ?? 0;
        const delta = asNonEmptyString(root["delta"]);
        if (delta !== undefined) {
          const open = this.#openItems.get(idx);
          if (open?.call !== undefined) {
            open.args += delta;
            open.call.deltas.push(delta);
          } else {
            // No open call: the aggregator refuses the stray delta.
            chunks.push({ kind: "tool_use_delta", partial_args: delta });
          }
        }
        break;
      }
      case "response.reasoning_summary_text.delta": {
        const delta = asNonEmptyString(root["delta"]);
        if (delta !== undefined) {
          chunks.push({ kind: "thinking_delta", text: delta });
        }
        break;
      }
      case "response.completed":
      case "response.incomplete":
      case "response.failed": {
        const resp = asRecord(root["response"]) ?? root;
        const m = asNonEmptyString(resp["model"]);
        if (m !== undefined) {
          chunks.push({ kind: "model_id", model: m });
        }
        const status = asString(resp["status"]) ?? "";
        const incomplete = status === "incomplete" || eventName === "response.incomplete";
        // A call never finished is dropped on an incomplete response, as unary drops it;
        // otherwise it stays open so the aggregator fails closed.
        for (const open of this.#openItems.values()) {
          if (open.call !== undefined && !incomplete) {
            chunks.push(...pendingCallChunks(open.call, false));
          }
        }
        this.#openItems.clear();
        let finishReason: FinishReason;
        if (this.#sawRefusal) {
          finishReason = { kind: "filtered", reason: { kind: "safety" } };
        } else if (incomplete) {
          const details = asRecord(resp["incomplete_details"]);
          finishReason = mapIncompleteReason(asString(details?.["reason"]));
        } else if (this.#sawToolCall && status === "completed") {
          finishReason = { kind: "tool_use" };
        } else if (eventName === "response.failed") {
          finishReason = {
            kind: "filtered",
            reason: { kind: "other", reason: "response.failed" },
          };
        } else {
          finishReason = { kind: "end_turn" };
        }
        const usage =
          resp["usage"] !== undefined && resp["usage"] !== null
            ? parseResponsesUsage(resp["usage"])
            : undefined;
        chunks.push({
          kind: "message_delta",
          finish_reason: finishReason,
          ...(usage !== undefined ? { usage } : {}),
        });
        break;
      }
      case "error": {
        const errObj = asRecord(root["error"]) ?? root;
        // An empty code or type counts as absent (spec §7).
        const code = asNonEmptyString(errObj["code"]);
        const ty = asNonEmptyString(errObj["type"]);
        const msg = asString(errObj["message"]) ?? "upstream stream error";
        const lower = msg.toLowerCase();
        if (
          code === "context_length_exceeded" ||
          ty === "exceed_context_size_error" ||
          (code === undefined &&
            (ty === undefined || ty === "error") &&
            (lower.includes("exceeds the available context size") ||
              lower.includes("maximum context length") ||
              lower.includes("context window") ||
              lower.includes("n_ctx")))
        ) {
          throw LlmClientError.contextExceeded(this.#model);
        }
        if (code === "rate_limit_exceeded" || ty === "rate_limit_error") {
          throw LlmClientError.rateLimited();
        }
        if (ty === "server_error" || code === "server_error" || ty === "overloaded_error") {
          throw LlmClientError.transient(500, `500: ${msg}`);
        }
        const formatted = code !== undefined && code.length > 0 ? `${code}: ${msg}` : msg;
        throw LlmClientError.status(400, formatted);
      }
      default:
        break;
    }

    return chunks;
  }
}

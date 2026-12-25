import { StreamAggregatorError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import type { ProviderKind } from "./profile.js";
import {
  citedText,
  isPlainObject,
  jsonProblem,
  parseJson,
  defined,
  type Citation,
  type ContentBlock,
  type FinishReason,
  type JsonObject,
  type LlmResponse,
  type StreamingChunk,
  type TokenUsage,
  type UpstreamRoute,
} from "./types.js";

interface ToolUseInFlight {
  id: string;
  name: string;
  toolset: string | undefined;
  namespace: string | undefined;
  args: string;
  signature: string | undefined;
}

/** Adds `citation` to the last text block; without one it is dropped (spec §4.2). */
export function citeLastText(content: ContentBlock[], citation: Citation): void {
  const at = content.findLastIndex((block) => block.kind === "text");
  const block = content[at];
  if (block?.kind === "text") {
    content[at] = { ...block, citations: [...(block.citations ?? []), citation] };
  }
}

/**
 * A tool call's streamed arguments as its input: a JSON object, `{}` when there are none or they
 * are JSON `null` (a tool without arguments, spec §4.2).
 */
function toolInput(args: string): JsonObject {
  if (args === "") {
    return {};
  }
  let parsed: unknown;
  try {
    parsed = parseJson(args);
  } catch (err) {
    throw new StreamAggregatorError({ kind: "invalid_tool_args", detail: jsonProblem(err) });
  }
  parsed ??= {};
  if (!isPlainObject(parsed)) {
    throw new StreamAggregatorError({
      kind: "invalid_tool_args",
      detail: `tool input must be a JSON object, got ${typeof parsed}`,
    });
  }
  return parsed as JsonObject;
}

/** Normative `StreamAggregator` state machine (`spec/v0.3.md` §4.2). */
export class StreamAggregator {
  readonly #content: ContentBlock[] = [];
  #textBuf: string | undefined;
  #textPhaseBuf: string | undefined;
  #textSignatureBuf: string | undefined;
  #citationsBuf: Citation[] = [];
  #thinkingBuf: string | undefined;
  #thinkingSignatureBuf: string | undefined;
  #thinkingEncryptedBuf: string | undefined;
  #thinkingProviderBuf: ProviderKind | undefined;
  #toolUseBuf: ToolUseInFlight | undefined;
  #finishReason: FinishReason | undefined;
  #usage: TokenUsage | undefined;
  #serviceTier: string | undefined;
  #modelId: string | undefined;
  #upstreamRoute: UpstreamRoute | undefined;
  #sawToolUse = false;

  push(chunk: StreamingChunk): void {
    switch (chunk.kind) {
      case "text_delta":
        this.#flushThinking();
        // A signature closes the text before it.
        if (this.#textSignatureBuf !== undefined || chunk.phase !== this.#textPhaseBuf) {
          this.#flushText();
          this.#textPhaseBuf = chunk.phase;
        }
        this.#textBuf = (this.#textBuf ?? "") + chunk.text;
        break;
      case "text_signature":
        this.#flushThinking();
        this.#textSignatureBuf = (this.#textSignatureBuf ?? "") + chunk.signature;
        break;
      case "text_stop":
        this.#flushText();
        break;
      case "citation":
        // Of the open text block, or else of the last one in `content`.
        if (this.#textBuf !== undefined && this.#textBuf.length > 0) {
          this.#citationsBuf.push(chunk.citation);
        } else {
          citeLastText(this.#content, chunk.citation);
        }
        break;
      case "thinking_delta":
        this.#flushText();
        if (
          this.#thinkingSignatureBuf !== undefined ||
          this.#thinkingEncryptedBuf !== undefined
        ) {
          this.#flushThinking();
        }
        this.#thinkingBuf = (this.#thinkingBuf ?? "") + chunk.text;
        break;
      case "thinking_signature":
        this.#flushText();
        this.#thinkingSignatureBuf = (this.#thinkingSignatureBuf ?? "") + chunk.signature;
        this.#thinkingProviderBuf = chunk.provider;
        break;
      case "thinking_encrypted":
        this.#flushText();
        this.#thinkingEncryptedBuf = (this.#thinkingEncryptedBuf ?? "") + chunk.encrypted;
        this.#thinkingProviderBuf = chunk.provider;
        break;
      case "thinking_stop":
        this.#flushThinking();
        break;
      case "redacted_thinking":
        this.#flushText();
        this.#flushThinking();
        this.#content.push({ kind: "redacted_thinking", data: chunk.data });
        break;
      case "provider_tool":
        this.#flushText();
        this.#flushThinking();
        this.#content.push({
          kind: "provider_tool",
          provider: chunk.provider,
          data: chunk.data,
        });
        break;
      case "tool_use_start":
        this.#flushText();
        this.#flushThinking();
        if (this.#toolUseBuf !== undefined) {
          throw new StreamAggregatorError({ kind: "overlapping_tool_use_start" });
        }
        this.#toolUseBuf = {
          id: chunk.id,
          name: chunk.name,
          toolset: chunk.toolset,
          namespace: chunk.namespace,
          args: "",
          signature: undefined,
        };
        break;
      case "tool_use_delta":
        if (this.#toolUseBuf === undefined) {
          throw new StreamAggregatorError({ kind: "unstarted_tool_use_delta" });
        }
        this.#toolUseBuf.args += chunk.partial_args;
        break;
      case "tool_use_signature":
        if (this.#toolUseBuf === undefined) {
          throw new StreamAggregatorError({ kind: "unstarted_tool_use_signature" });
        }
        this.#toolUseBuf.signature = (this.#toolUseBuf.signature ?? "") + chunk.signature;
        break;
      case "tool_use_stop":
        this.#stopToolUse();
        break;
      case "message_delta":
        this.#messageDelta(chunk);
        break;
      case "model_id":
        this.#modelId = chunk.model;
        break;
      case "upstream_route":
        this.#upstreamRoute = chunk.route;
        break;
      default:
        assertNever(chunk, "unhandled StreamingChunk");
    }
  }

  /** A `message_delta`: each field it has replaces the one an earlier chunk gave. */
  #messageDelta(chunk: Extract<StreamingChunk, { kind: "message_delta" }>): void {
    if (chunk.finish_reason !== undefined) {
      this.#finishReason = chunk.finish_reason;
    }
    if (chunk.usage !== undefined) {
      this.#usage = chunk.usage;
    }
    if (chunk.service_tier !== undefined) {
      this.#serviceTier = chunk.service_tier;
    }
  }

  /** Ends the tool use in flight: its streamed arguments are the block's input. */
  #stopToolUse(): void {
    const inFlight = this.#toolUseBuf;
    if (inFlight === undefined) {
      throw new StreamAggregatorError({ kind: "unstarted_tool_use_stop" });
    }
    this.#toolUseBuf = undefined;
    this.#content.push({
      kind: "tool_use",
      id: inFlight.id,
      name: inFlight.name,
      input: toolInput(inFlight.args),
      ...defined("toolset", inFlight.toolset),
      ...defined("signature", inFlight.signature),
      ...defined("namespace", inFlight.namespace),
    });
    this.#sawToolUse = true;
  }

  finalize(): LlmResponse {
    this.#flushText();
    this.#flushThinking();

    let finishReason = this.#finishReason;
    if (finishReason === undefined) {
      throw new StreamAggregatorError({ kind: "missing_finish_reason" });
    }

    if (this.#toolUseBuf !== undefined) {
      switch (finishReason.kind) {
        case "max_tokens":
        case "stop_sequence":
        case "malformed_output":
        case "filtered":
          this.#toolUseBuf = undefined;
          break;
        case "end_turn":
        case "tool_use":
        case "paused":
          throw new StreamAggregatorError({ kind: "unterminated_tool_use" });
        default:
          assertNever(finishReason, "unhandled FinishReason");
      }
    }

    if (this.#sawToolUse && finishReason.kind === "end_turn") {
      finishReason = { kind: "tool_use" };
    }

    return {
      content: [...this.#content],
      finish_reason: finishReason,
      ...(this.#usage !== undefined ? { usage: this.#usage } : {}),
      model_id: this.#modelId ?? "",
      ...(this.#serviceTier !== undefined ? { service_tier: this.#serviceTier } : {}),
      ...(this.#upstreamRoute !== undefined ? { upstream_route: this.#upstreamRoute } : {}),
    };
  }

  #flushText(): void {
    const text = this.#textBuf ?? "";
    const citations = this.#citationsBuf;
    const phase = this.#textPhaseBuf;
    const signature = this.#textSignatureBuf;
    this.#textBuf = undefined;
    this.#citationsBuf = [];
    this.#textPhaseBuf = undefined;
    this.#textSignatureBuf = undefined;
    if (text.length > 0 || signature !== undefined) {
      this.#content.push(citedText(text, citations, phase, signature));
    }
  }

  #flushThinking(): void {
    const text = this.#thinkingBuf ?? "";
    const signature = this.#thinkingSignatureBuf;
    const encrypted = this.#thinkingEncryptedBuf;
    const provider = this.#thinkingProviderBuf;
    this.#thinkingBuf = undefined;
    this.#thinkingSignatureBuf = undefined;
    this.#thinkingEncryptedBuf = undefined;
    this.#thinkingProviderBuf = undefined;
    if (text.length > 0 || signature !== undefined || encrypted !== undefined) {
      this.#content.push({
        kind: "thinking",
        text,
        ...(signature !== undefined ? { signature } : {}),
        ...(encrypted !== undefined ? { encrypted } : {}),
        ...(provider !== undefined ? { provider } : {}),
      });
    }
  }
}

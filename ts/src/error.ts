import { allOf, assertNever } from "./exhaustive.js";
import type { ProviderKind } from "./profile.js";
import type { ChatCapability, SafetyCategory } from "./types.js";

export type UpstreamTimeoutPhase = "request_deadline" | "awaiting_response" | "stream_idle";

export const ALL_UPSTREAM_TIMEOUT_PHASES = allOf<UpstreamTimeoutPhase>({
  request_deadline: true,
  awaiting_response: true,
  stream_idle: true,
});

/** Why a call ended as `rate_limited` (`spec/v0.3.md` §2.6, §6.2.4). */
export type RateLimitReason =
  /** The vendor's rate limit answered `429`; retrying later can succeed. */
  | "rate"
  /**
   * The answer says the account's credit, spend or billing limit is reached; retrying cannot succeed until the
   * account changes.
   */
  | "quota"
  /** The caller's `Limiter` refused to admit the attempt. */
  | "limiter";

export const ALL_RATE_LIMIT_REASONS = allOf<RateLimitReason>({ rate: true, quota: true, limiter: true });

export type LlmProviderError =
  | { readonly kind: "cancelled" }
  | { readonly kind: "configuration"; readonly message: string }
  | { readonly kind: "capability_unsupported"; readonly capability: ChatCapability }
  | { readonly kind: "context_exceeded"; readonly model: string }
  | { readonly kind: "filtered"; readonly reason: SafetyCategory }
  | {
      readonly kind: "rate_limited";
      readonly reason: RateLimitReason;
      readonly retry_after_seconds?: number;
      /**
       * The provider's own error text, as a `status` error has it. Absent for `limiter` and when the provider sent
       * none.
       */
      readonly message?: string;
    }
  /** `status` is absent for an error inside a `2xx` answer or stream that states none, as in a `status` error. */
  | { readonly kind: "transient"; readonly status?: number; readonly detail: string }
  | { readonly kind: "upstream_timeout"; readonly phase: UpstreamTimeoutPhase }
  | { readonly kind: "status"; readonly status?: number; readonly message: string }
  | { readonly kind: "parse"; readonly detail: string }
  | { readonly kind: "http"; readonly detail: string }
  | { readonly kind: "internal"; readonly detail: string };

export function formatLlmProviderError(err: LlmProviderError): string {
  switch (err.kind) {
    case "cancelled":
      return "request cancelled";
    case "configuration":
      return `configuration error: ${err.message}`;
    case "capability_unsupported":
      return `capability unsupported: ${err.capability}`;
    case "context_exceeded":
      return `context window exceeded for model ${err.model}`;
    case "filtered":
      return `request filtered: ${err.reason.kind}`;
    case "rate_limited": {
      const wait = err.retry_after_seconds !== undefined ? `, retry after ${err.retry_after_seconds}s` : "";
      const text = err.message !== undefined ? `: ${err.message}` : "";
      return `rate limited (${err.reason}${wait})${text}`;
    }
    case "transient": {
      const status = err.status !== undefined ? ` (${err.status})` : "";
      return `transient upstream error${status}: ${err.detail}`;
    }
    case "upstream_timeout":
      return `upstream timeout during ${err.phase}`;
    case "status": {
      const failure = err.status !== undefined ? `unexpected HTTP status ${err.status}` : "upstream error";
      return `${failure}: ${err.message}`;
    }
    case "parse":
      return `parse error: ${err.detail}`;
    case "http":
      return `HTTP transport error: ${err.detail}`;
    case "internal":
      return `internal invariant error: ${err.detail}`;
    default:
      return assertNever(err, "unhandled LlmProviderError");
  }
}

const TOO_DEEP = "JSON is nested too deeply";

/**
 * What `walk` gives, which goes through nested JSON by recursion. JSON that the stack cannot hold is `configuration`
 * in a request and `parse` in an answer.
 */
export function walkJson<T>(kind: "configuration" | "parse", walk: () => T): T {
  try {
    return walk();
  } catch (err) {
    if (err instanceof RangeError) {
      throw kind === "parse" ? LlmClientError.parse(TOO_DEEP) : LlmClientError.configuration(TOO_DEEP);
    }
    throw err;
  }
}

export class LlmClientError extends Error {
  readonly error: LlmProviderError;

  constructor(error: LlmProviderError) {
    super(formatLlmProviderError(error));
    this.name = "LlmClientError";
    this.error = error;
  }

  get kind(): LlmProviderError["kind"] {
    return this.error.kind;
  }

  /** `JSON.stringify` writes the JSON form of the error (`spec/v0.3.md` §1.5), which nothing reads back. */
  toJSON(): LlmProviderError {
    return this.error;
  }

  static cancelled(): LlmClientError {
    return new LlmClientError({ kind: "cancelled" });
  }

  static configuration(message: string): LlmClientError {
    return new LlmClientError({ kind: "configuration", message });
  }

  static capabilityUnsupported(capability: ChatCapability): LlmClientError {
    return new LlmClientError({ kind: "capability_unsupported", capability });
  }

  static contextExceeded(model: string): LlmClientError {
    return new LlmClientError({ kind: "context_exceeded", model });
  }

  static filtered(reason: SafetyCategory): LlmClientError {
    return new LlmClientError({ kind: "filtered", reason });
  }

  /** An empty `message` counts as absent. */
  static rateLimited(reason: RateLimitReason, retry_after_seconds?: number, message = ""): LlmClientError {
    return new LlmClientError({
      kind: "rate_limited",
      reason,
      ...(retry_after_seconds !== undefined ? { retry_after_seconds } : {}),
      ...(message !== "" ? { message } : {}),
    });
  }

  static transient(status: number | undefined, detail: string): LlmClientError {
    return new LlmClientError({ kind: "transient", ...(status !== undefined ? { status } : {}), detail });
  }

  static upstreamTimeout(phase: UpstreamTimeoutPhase): LlmClientError {
    return new LlmClientError({ kind: "upstream_timeout", phase });
  }

  static status(status: number | undefined, message: string): LlmClientError {
    return new LlmClientError({ kind: "status", ...(status !== undefined ? { status } : {}), message });
  }

  static parse(detail: string): LlmClientError {
    return new LlmClientError({ kind: "parse", detail });
  }

  static http(detail: string): LlmClientError {
    return new LlmClientError({ kind: "http", detail });
  }

  static internal(detail: string): LlmClientError {
    return new LlmClientError({ kind: "internal", detail });
  }
}

export type ProfileError =
  | { readonly kind: "unknown_field"; readonly field: string }
  | { readonly kind: "invalid_id"; readonly detail: string }
  | { readonly kind: "missing_base_url"; readonly profile_id: string }
  | { readonly kind: "invalid_base_url"; readonly detail: string }
  | { readonly kind: "insecure_base_url"; readonly url: string }
  | { readonly kind: "invalid_azure_config"; readonly detail: string }
  | { readonly kind: "field_not_honoured"; readonly field: string; readonly provider_kind: ProviderKind };

export function formatProfileError(err: ProfileError): string {
  switch (err.kind) {
    case "unknown_field":
      return `unknown profile field '${err.field}'`;
    case "invalid_id":
      return `invalid profile id: ${err.detail}`;
    case "missing_base_url":
      return `profile '${err.profile_id}' requires base_url`;
    case "invalid_base_url":
      return `invalid base_url: ${err.detail}`;
    case "insecure_base_url":
      return `insecure non-loopback http base_url: ${err.url}`;
    case "invalid_azure_config":
      return `invalid Azure configuration: ${err.detail}`;
    case "field_not_honoured":
      return `field '${err.field}' is not honoured for provider kind ${err.provider_kind}`;
    default:
      return assertNever(err, "unhandled ProfileError");
  }
}

export class ProfileValidationError extends Error {
  readonly error: ProfileError;

  constructor(error: ProfileError) {
    super(formatProfileError(error));
    this.name = "ProfileValidationError";
    this.error = error;
  }

  get kind(): ProfileError["kind"] {
    return this.error.kind;
  }
}

export type ModelRouteError =
  | { readonly kind: "not_in_catalog"; readonly model: string }
  | { readonly kind: "no_configured_provider"; readonly model: string; readonly providers: readonly string[] }
  | { readonly kind: "ambiguous_provider"; readonly model: string; readonly profiles: readonly string[] };

export function formatModelRouteError(err: ModelRouteError): string {
  switch (err.kind) {
    case "not_in_catalog":
      return `model '${err.model}' not found in catalog`;
    case "no_configured_provider":
      return `no configured provider for model '${err.model}' (providers: ${err.providers.join(", ")})`;
    case "ambiguous_provider":
      return `ambiguous provider route for model '${err.model}' (profiles: ${err.profiles.join(", ")})`;
    default:
      return assertNever(err, "unhandled ModelRouteError");
  }
}

export class ModelRoutingError extends Error {
  readonly error: ModelRouteError;

  constructor(error: ModelRouteError) {
    super(formatModelRouteError(error));
    this.name = "ModelRoutingError";
    this.error = error;
  }

  get kind(): ModelRouteError["kind"] {
    return this.error.kind;
  }
}

export type AggregatorError =
  | { readonly kind: "overlapping_tool_use_start" }
  | { readonly kind: "unstarted_tool_use_delta" }
  | { readonly kind: "unstarted_tool_use_signature" }
  | { readonly kind: "unstarted_tool_use_stop" }
  | { readonly kind: "invalid_tool_args"; readonly detail: string }
  | { readonly kind: "missing_finish_reason" }
  | { readonly kind: "unterminated_tool_use" };

export function formatAggregatorError(err: AggregatorError): string {
  switch (err.kind) {
    case "overlapping_tool_use_start":
      return "overlapping tool_use_start while previous tool_use is still open";
    case "unstarted_tool_use_delta":
      return "tool_use_delta arrived without an open tool_use";
    case "unstarted_tool_use_signature":
      return "tool_use_signature arrived without an open tool_use";
    case "unstarted_tool_use_stop":
      return "tool_use_stop arrived without an open tool_use";
    case "invalid_tool_args":
      return `invalid tool arguments JSON: ${err.detail}`;
    case "missing_finish_reason":
      return "stream finalized without a finish_reason";
    case "unterminated_tool_use":
      return "stream finalized with an unterminated tool_use block";
    default:
      return assertNever(err, "unhandled AggregatorError");
  }
}

export class StreamAggregatorError extends Error {
  readonly error: AggregatorError;

  constructor(error: AggregatorError) {
    super(formatAggregatorError(error));
    this.name = "StreamAggregatorError";
    this.error = error;
  }

  get kind(): AggregatorError["kind"] {
    return this.error.kind;
  }

  toLlmClientError(): LlmClientError {
    return LlmClientError.parse(this.message);
  }
}

export type CoercionError =
  | { readonly kind: "no_tool_use_block" }
  | { readonly kind: "tool_name_mismatch"; readonly expected: string; readonly found: string }
  | { readonly kind: "malformed_output" };

export function formatCoercionError(err: CoercionError): string {
  switch (err.kind) {
    case "no_tool_use_block":
      return "response contained no tool_use block";
    case "tool_name_mismatch":
      return `expected tool '${err.expected}', found '${err.found}'`;
    case "malformed_output":
      return "the provider says that the output is malformed";
    default:
      return assertNever(err, "unhandled CoercionError");
  }
}

export class ToolCoercionError extends Error {
  readonly error: CoercionError;

  constructor(error: CoercionError) {
    super(formatCoercionError(error));
    this.name = "ToolCoercionError";
    this.error = error;
  }

  get kind(): CoercionError["kind"] {
    return this.error.kind;
  }
}

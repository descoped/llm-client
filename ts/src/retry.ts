// The retry policy (`spec/v0.3.md` §6.2.2, §6.2.3): a caller-replaceable part of the attempt loop that
// decides whether a failed attempt is tried again and after how long. It sees only typed, vendor-neutral
// data: the adapter has already read the vendor's error and delay hint.

import { LlmClientError, type LlmProviderError, type RateLimitReason } from "./error.js";
import { allOf, assertNever } from "./exhaustive.js";
import type { CallInfo } from "./limiter.js";
import type { Operation } from "./observer.js";
import type { ProviderKind } from "./profile.js";

export const DEFAULT_MAX_RETRIES = 6;
export const DEFAULT_BACKOFF_BASE_MS = 500;
export const DEFAULT_BACKOFF_CEILING_MS = 8_000;
export const DEFAULT_MAX_RETRY_AFTER_MS = 60_000;
export const DEFAULT_MAX_ELAPSED_MS = 120_000;
export const DEFAULT_BUDGET_CAPACITY = 500;
export const DEFAULT_BUDGET_RETRY_COST = 5;
export const DEFAULT_BUDGET_SUCCESS_CREDIT = 1;

/** What a policy sees of one failed attempt. */
export interface RetryContext {
  readonly operation: Operation;
  /** The profile id. */
  readonly provider: string;
  readonly provider_kind: ProviderKind;
  /** Absent for `list_models`. */
  readonly model?: string;
  /** 1-based number of the attempt that failed. */
  readonly attempt: number;
  /** Milliseconds since the call started, waits included. */
  readonly elapsed_ms: number;
  /** Exactly what the call returns if the policy stops. */
  readonly error: LlmProviderError;
  /** The attempt's delay hint (§6.2.4) in milliseconds, uncapped. */
  readonly retry_after_ms?: number;
}

/** Where a retry's delay came from. */
export type RetrySource = "retry_after" | "backoff";

export const ALL_RETRY_SOURCES = allOf<RetrySource>({ retry_after: true, backoff: true });

/**
 * A policy's answer. A `retry` whose `delay_ms` is negative, not an integer or not finite ends the
 * call with `LlmClientError` kind `internal` (spec §6.2.2).
 */
export type RetryDecision =
  | { readonly kind: "stop" }
  | { readonly kind: "retry"; readonly delay_ms: number; readonly source: RetrySource };

/**
 * Decides whether a failed attempt is retried. `decide` and `onSuccess` are synchronous, must not block,
 * and are called concurrently from many calls. A throw inside `decide` is contained and counts as `stop`.
 * A promise is not a decision: an `async` `decide` ends the call with `LlmClientError` kind `internal`.
 * A throw or a rejection inside `onSuccess` is contained and ignored. An answer whose `x-should-retry` header is
 * `false` ends the call without asking the policy (spec §6.2.1).
 */
export interface RetryPolicy {
  decide(context: RetryContext): RetryDecision;
  /**
   * Called once for each attempt that gets a `2xx` response head, whatever follows it, so a policy can
   * keep state across calls (spec §6.2.2). Optional: leaving it out does nothing.
   */
  onSuccess?(info: CallInfo): void;
}

/** The parameters both shipped retrying policies share (§6.2.3); every field is optional. */
export interface RetryParams {
  /** Retries after the first attempt: `6` makes at most 7 attempts, `0` exactly one. */
  readonly maxRetries?: number;
  readonly backoffBaseMs?: number;
  readonly backoffCeilingMs?: number;
  /** The longest delay hint the policy waits for; a longer one stops the call at once. */
  readonly maxRetryAfterMs?: number;
  /** Returns a number in `[0, 1)`; `Math.random` by default. A parameter so that tests can fix it. */
  readonly random?: () => number;
}

/**
 * `ResilientRetry`'s parameters: the shared ones, the bound on a call's elapsed time, and the retry
 * budget (§6.2.3), a count of tokens that each retry of `transient` or `http` spends and each success
 * refills. The budget parameters are integers `>= 0`.
 */
export interface ResilientRetryParams extends RetryParams {
  readonly maxElapsedMs?: number;
  /** The tokens the budget starts with and never exceeds. */
  readonly budgetCapacity?: number;
  /** The tokens a retry of `transient` or `http` takes; `0` turns the budget off. */
  readonly budgetRetryCost?: number;
  /** The tokens each `onSuccess` adds. */
  readonly budgetSuccessCredit?: number;
}

const STOP: RetryDecision = { kind: "stop" };

const RETRY_PARAM_KEYS: ReadonlySet<string> = new Set([
  "maxRetries",
  "backoffBaseMs",
  "backoffCeilingMs",
  "maxRetryAfterMs",
  "random",
]);

const RESILIENT_PARAM_KEYS: ReadonlySet<string> = new Set([
  ...RETRY_PARAM_KEYS,
  "maxElapsedMs",
  "budgetCapacity",
  "budgetRetryCost",
  "budgetSuccessCredit",
]);

/** Refuses anything but a plain object whose keys are all known. */
export function requireParamsObject(
  value: unknown,
  known: ReadonlySet<string>,
  owner: string,
): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw LlmClientError.configuration(`${owner} parameters must be a plain object`);
  }
  for (const key of Object.keys(value)) {
    if (!known.has(key)) {
      throw LlmClientError.configuration(`unknown ${owner} parameter '${key}'`);
    }
  }
  return value as Record<string, unknown>;
}

/** A duration parameter: a finite, non-negative, whole number of milliseconds. */
export function durationMsParam(
  value: unknown,
  defaultValue: number,
  owner: string,
  field: string,
): number {
  if (value === undefined) {
    return defaultValue;
  }
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw LlmClientError.configuration(
      `${owner}.${field} must be a finite non-negative whole number of milliseconds`,
    );
  }
  return value;
}

/** A count parameter: an integer `>= 0`. */
function countParam(value: unknown, defaultValue: number, owner: string, field: string): number {
  if (value === undefined) {
    return defaultValue;
  }
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw LlmClientError.configuration(`${owner}.${field} must be an integer >= 0`);
  }
  return value;
}

/** The shared parameters, checked, with their defaults. */
function sharedParams(params: Record<string, unknown>, owner: string): Required<RetryParams> {
  const duration = (field: "backoffBaseMs" | "backoffCeilingMs" | "maxRetryAfterMs", defaultValue: number): number =>
    durationMsParam(params[field], defaultValue, owner, field);
  const maxRetries = countParam(params["maxRetries"], DEFAULT_MAX_RETRIES, owner, "maxRetries");
  const backoffBaseMs = duration("backoffBaseMs", DEFAULT_BACKOFF_BASE_MS);
  const backoffCeilingMs = duration("backoffCeilingMs", DEFAULT_BACKOFF_CEILING_MS);
  const maxRetryAfterMs = duration("maxRetryAfterMs", DEFAULT_MAX_RETRY_AFTER_MS);
  if (backoffCeilingMs < backoffBaseMs) {
    throw LlmClientError.configuration(`${owner}.backoffCeilingMs must not be below backoffBaseMs`);
  }
  const random = params["random"] === undefined ? Math.random : params["random"];
  if (typeof random !== "function") {
    throw LlmClientError.configuration(`${owner}.random must be a function`);
  }
  return { maxRetries, backoffBaseMs, backoffCeilingMs, maxRetryAfterMs, random: random as () => number };
}

/** Steps 2 and 3 of §6.2.3: the attempt budget, then the delay. */
function nextDelay(
  params: Required<RetryParams>,
  context: RetryContext,
): { delayMs: number; source: RetrySource } | undefined {
  if (context.attempt > params.maxRetries) {
    return undefined;
  }
  if (context.retry_after_ms !== undefined) {
    return context.retry_after_ms > params.maxRetryAfterMs
      ? undefined
      : { delayMs: context.retry_after_ms, source: "retry_after" };
  }
  return { delayMs: equalJitter(params, context.attempt), source: "backoff" };
}

/** `cap = min(base * 2^(attempt - 1), ceiling)`, `delay = floor(cap / 2 + r * cap / 2)`. */
function equalJitter(params: Required<RetryParams>, attempt: number): number {
  const exponent = Math.min(Math.max(attempt - 1, 0), 1023);
  const cap = Math.min(params.backoffBaseMs * 2 ** exponent, params.backoffCeilingMs);
  const { random } = params;
  const drawn = random();
  // A value outside [0, 1), or not a number, is r = 0 (§6.2.3).
  const r = typeof drawn === "number" && drawn >= 0 && drawn < 1 ? drawn : 0;
  return Math.floor(cap / 2 + (r * cap) / 2);
}

/** The default policy: retries `rate_limited` with reason `rate` only. */
export class RateLimitRetry implements RetryPolicy {
  /** The parameters in use, the defaults included. */
  readonly params: Required<RetryParams>;

  constructor(params: RetryParams = {}) {
    const owner = "RateLimitRetry";
    this.params = Object.freeze(sharedParams(requireParamsObject(params, RETRY_PARAM_KEYS, owner), owner));
  }

  decide(context: RetryContext): RetryDecision {
    if (!retriedBy(context.error, false)) {
      return STOP;
    }
    const next = nextDelay(this.params, context);
    return next === undefined
      ? STOP
      : { kind: "retry", delay_ms: next.delayMs, source: next.source };
  }
}

/**
 * Retries `rate_limited` with reason `rate`, `transient` and `http`, within `maxElapsedMs`; the retries
 * of `transient` and `http` are paid from a retry budget that successes refill. The budget belongs to
 * the instance and is shared by every call that uses it.
 */
export class ResilientRetry implements RetryPolicy {
  /** The parameters in use, the defaults included. */
  readonly params: Required<ResilientRetryParams>;
  #budgetTokens: number;

  constructor(params: ResilientRetryParams = {}) {
    const owner = "ResilientRetry";
    const checked = requireParamsObject(params, RESILIENT_PARAM_KEYS, owner);
    const count = (
      field: "budgetCapacity" | "budgetRetryCost" | "budgetSuccessCredit",
      defaultValue: number,
    ): number => countParam(checked[field], defaultValue, owner, field);
    this.params = Object.freeze({
      ...sharedParams(checked, owner),
      maxElapsedMs: durationMsParam(checked["maxElapsedMs"], DEFAULT_MAX_ELAPSED_MS, owner, "maxElapsedMs"),
      budgetCapacity: count("budgetCapacity", DEFAULT_BUDGET_CAPACITY),
      budgetRetryCost: count("budgetRetryCost", DEFAULT_BUDGET_RETRY_COST),
      budgetSuccessCredit: count("budgetSuccessCredit", DEFAULT_BUDGET_SUCCESS_CREDIT),
    });
    this.#budgetTokens = this.params.budgetCapacity;
  }

  /** The tokens the retry budget holds now. */
  get budgetTokens(): number {
    return this.#budgetTokens;
  }

  decide(context: RetryContext): RetryDecision {
    if (!retriedBy(context.error, true)) {
      return STOP;
    }
    const next = nextDelay(this.params, context);
    if (next === undefined || context.elapsed_ms + next.delayMs > this.params.maxElapsedMs) {
      return STOP;
    }
    if (budgeted(context.error) && !this.#takeBudget()) {
      return STOP;
    }
    return { kind: "retry", delay_ms: next.delayMs, source: next.source };
  }

  onSuccess(_info: CallInfo): void {
    const { budgetCapacity, budgetSuccessCredit } = this.params;
    this.#budgetTokens = Math.min(this.#budgetTokens + budgetSuccessCredit, budgetCapacity);
  }

  /**
   * Takes `budgetRetryCost` tokens if there are that many. JavaScript runs `decide` to completion on
   * one thread, so concurrent calls never take more than the budget holds.
   */
  #takeBudget(): boolean {
    const cost = this.params.budgetRetryCost;
    if (cost === 0) {
      return true;
    }
    if (this.#budgetTokens < cost) {
      return false;
    }
    this.#budgetTokens -= cost;
    return true;
  }
}

/** Never retries: for a caller that paces its own calls. */
export class NoRetry implements RetryPolicy {
  decide(_context: RetryContext): RetryDecision {
    return STOP;
  }
}

/** Whether a retry of this error is paid from `ResilientRetry`'s budget: `transient` and `http` only. */
function budgeted(error: LlmProviderError): boolean {
  switch (error.kind) {
    case "transient":
    case "http":
      return true;
    case "rate_limited":
    case "cancelled":
    case "configuration":
    case "capability_unsupported":
    case "context_exceeded":
    case "filtered":
    case "upstream_timeout":
    case "status":
    case "parse":
    case "internal":
      return false;
    default:
      return assertNever(error, "unhandled LlmProviderError");
  }
}

function retriedReason(reason: RateLimitReason): boolean {
  switch (reason) {
    case "rate":
      return true;
    case "quota":
    case "limiter":
      return false;
    default:
      return assertNever(reason, "unhandled RateLimitReason");
  }
}

/**
 * Whether a shipped retrying policy retries this error kind: `rate_limited` with reason `rate` always;
 * `transient` and `http` only when `resilient`.
 */
function retriedBy(error: LlmProviderError, resilient: boolean): boolean {
  switch (error.kind) {
    case "rate_limited":
      return retriedReason(error.reason);
    case "transient":
    case "http":
      return resilient;
    case "cancelled":
    case "configuration":
    case "capability_unsupported":
    case "context_exceeded":
    case "filtered":
    case "upstream_timeout":
    case "status":
    case "parse":
    case "internal":
      return false;
    default:
      return assertNever(error, "unhandled LlmProviderError");
  }
}

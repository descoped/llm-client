// The limiter (`spec/v0.1.md` §6.2.5, §6.2.6): an optional, caller-replaceable part of the attempt loop
// that admits each attempt and is told its outcome. `AimdCore` is the shipped limiter's pure state
// machine on a caller-given clock; `AimdLimiter` drives it with the runtime's timers.

import { performance } from "node:perf_hooks";
import { MAX_TIMER_MS } from "./egress.js";
import { LlmClientError, type LlmProviderError, type RateLimitReason } from "./error.js";
import { assertNever } from "./exhaustive.js";
import type { Operation } from "./observer.js";
import type { ProviderKind } from "./profile.js";
import { durationMsParam, requireParamsObject } from "./retry.js";
import type { TokenUsage } from "./types.js";

export const DEFAULT_MIN_LIMIT = 2;
export const DEFAULT_MAX_LIMIT = 64;
/**
 * The default `maxLimit`: the limit stays open until a vendor says it is busy. It does not follow a
 * `maxLimit` the caller sets.
 */
export const DEFAULT_INITIAL_LIMIT = DEFAULT_MAX_LIMIT;
export const DEFAULT_DECREASE_FACTOR = 0.7;
export const DEFAULT_HINTED_DECREASE_FACTOR = 0.5;
export const DEFAULT_MAX_PAUSE_MS = 60_000;
export const DEFAULT_MAX_QUEUE_WAIT_MS = 60_000;

/** The call an attempt belongs to. */
export interface CallInfo {
  readonly operation: Operation;
  /** The profile id. */
  readonly provider: string;
  readonly provider_kind: ProviderKind;
  /** Absent for `list_models`. */
  readonly model?: string;
}

/** How an admitted attempt ended. */
export interface AttemptOutcome {
  /** Absent when no response head arrived. */
  readonly http_status?: number;
  /** Absent when the attempt succeeded. */
  readonly error?: LlmProviderError;
  /** The delay hint (§6.2.4) in milliseconds. */
  readonly retry_after_ms?: number;
  /** Response headers filtered through §6.3. */
  readonly safe_headers: Readonly<Record<string, string>>;
  /** Present when the attempt produced a response. */
  readonly usage?: TokenUsage;
}

/** An admitted attempt's place. The egress releases it exactly once, on every path. */
export interface Permit {
  release(outcome: AttemptOutcome): void;
}

/**
 * Admits each attempt. `acquire` may wait; it must reject with `LlmClientError` kind `cancelled` at once
 * when `signal` aborts, and may refuse by rejecting with `rate_limited` and reason `limiter`. Any other
 * throw ends the call as `internal`. One limiter may be shared by several providers.
 */
export interface Limiter {
  acquire(info: CallInfo, signal?: AbortSignal): Promise<Permit>;
}

/** What `AimdCore` keys its limits on. */
export type AimdKey =
  /** The profile id and the model; `list_models` uses the profile id alone. */
  | "provider_model"
  /** The profile id. */
  | "provider";

/** The parameters of `AimdCore` and `AimdLimiter` (§6.2.6); every field is optional. */
export interface AimdParams {
  readonly key?: AimdKey;
  readonly initialLimit?: number;
  readonly minLimit?: number;
  readonly maxLimit?: number;
  /** Applied to a busy answer without a delay hint; in `(0, 1)`. */
  readonly decreaseFactor?: number;
  /** Applied to a busy answer with a delay hint; in `(0, 1)`. */
  readonly hintedDecreaseFactor?: number;
  /** Caps the pause a delay hint sets. */
  readonly maxPauseMs?: number;
  /** The longest an attempt waits for admission. */
  readonly maxQueueWaitMs?: number;
}

/** The answer of `AimdCore.tryAcquire`. */
export type Admission =
  | { readonly kind: "admitted" }
  | { readonly kind: "queued" }
  | { readonly kind: "refused"; readonly retry_after_seconds?: number };

/** A waiting attempt that was refused. */
export interface Refusal {
  readonly id: number;
  readonly retry_after_seconds?: number;
}

/** What a `release`, `advance` or `withdraw` decided for waiting attempts, in the order it happened. */
export interface Step {
  readonly admitted: readonly number[];
  readonly refused: readonly Refusal[];
}

/** One key's state as `AimdCore.snapshot` reports it. */
export interface AimdSnapshot {
  readonly limit: number;
  readonly in_flight: number;
  readonly waiting: number;
  readonly paused_until_ms?: number;
}

const AIMD_PARAM_KEYS: ReadonlySet<string> = new Set([
  "key",
  "initialLimit",
  "minLimit",
  "maxLimit",
  "decreaseFactor",
  "hintedDecreaseFactor",
  "maxPauseMs",
  "maxQueueWaitMs",
]);

interface ResolvedAimdParams {
  readonly key: AimdKey;
  readonly initialLimit: number;
  readonly minLimit: number;
  readonly maxLimit: number;
  readonly decreaseFactor: number;
  readonly hintedDecreaseFactor: number;
  readonly maxPauseMs: number;
  readonly maxQueueWaitMs: number;
}

function refuse(rule: string): never {
  throw LlmClientError.configuration(`AimdParams: ${rule}`);
}

function limitParam(value: unknown, defaultValue: number, field: string): number {
  if (value === undefined) {
    return defaultValue;
  }
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    return refuse(`${field} must be an integer`);
  }
  return value;
}

function factorParam(value: unknown, defaultValue: number, field: string): number {
  if (value === undefined) {
    return defaultValue;
  }
  if (typeof value !== "number" || !(value > 0 && value < 1)) {
    return refuse(`${field} must lie in (0, 1)`);
  }
  return value;
}

function keyParam(value: unknown): AimdKey {
  if (value === undefined) {
    return "provider_model";
  }
  if (value === "provider_model" || value === "provider") {
    return value;
  }
  return refuse("key must be 'provider_model' or 'provider'");
}

function resolveAimdParams(params: AimdParams): ResolvedAimdParams {
  const raw = requireParamsObject(params, AIMD_PARAM_KEYS, "AimdParams");
  const minLimit = limitParam(raw["minLimit"], DEFAULT_MIN_LIMIT, "minLimit");
  const maxLimit = limitParam(raw["maxLimit"], DEFAULT_MAX_LIMIT, "maxLimit");
  const initialLimit = limitParam(raw["initialLimit"], DEFAULT_INITIAL_LIMIT, "initialLimit");
  if (minLimit < 1) {
    refuse("minLimit must be at least 1");
  }
  if (maxLimit < minLimit) {
    refuse("maxLimit must not be below minLimit");
  }
  if (initialLimit < minLimit || initialLimit > maxLimit) {
    refuse(
      "initialLimit must lie between minLimit and maxLimit; the default does not follow a lower maxLimit",
    );
  }
  return {
    key: keyParam(raw["key"]),
    initialLimit,
    minLimit,
    maxLimit,
    decreaseFactor: factorParam(raw["decreaseFactor"], DEFAULT_DECREASE_FACTOR, "decreaseFactor"),
    hintedDecreaseFactor: factorParam(
      raw["hintedDecreaseFactor"],
      DEFAULT_HINTED_DECREASE_FACTOR,
      "hintedDecreaseFactor",
    ),
    maxPauseMs: durationMsParam(raw["maxPauseMs"], DEFAULT_MAX_PAUSE_MS, "AimdParams", "maxPauseMs"),
    maxQueueWaitMs: durationMsParam(
      raw["maxQueueWaitMs"],
      DEFAULT_MAX_QUEUE_WAIT_MS,
      "AimdParams",
      "maxQueueWaitMs",
    ),
  };
}

interface KeyState {
  readonly provider: string;
  readonly model: string | undefined;
  limit: number;
  inFlight: number;
  good: number;
  pausedUntilMs: number | undefined;
  epoch: number;
  /** `(id, queued_at_ms)` in arrival order. */
  waiting: Array<{ readonly id: number; readonly queuedAtMs: number }>;
}

function pausedAt(state: KeyState, nowMs: number): number | undefined {
  return state.pausedUntilMs !== undefined && state.pausedUntilMs > nowMs
    ? state.pausedUntilMs
    : undefined;
}

function hasRoom(state: KeyState, nowMs: number): boolean {
  return pausedAt(state, nowMs) === undefined && state.inFlight < Math.floor(state.limit);
}

function ceilSeconds(ms: number): number {
  return Math.ceil(ms / 1000);
}

/** Orders two strings by Unicode code point, not by UTF-16 code unit as `<` does. */
function compareCodePoints(a: string, b: string): number {
  const ia = a[Symbol.iterator]();
  const ib = b[Symbol.iterator]();
  for (;;) {
    const ca = ia.next();
    const cb = ib.next();
    if (ca.done === true || cb.done === true) {
      return (ca.done === true ? 0 : 1) - (cb.done === true ? 0 : 1);
    }
    const d = (ca.value.codePointAt(0) ?? 0) - (cb.value.codePointAt(0) ?? 0);
    if (d !== 0) {
      return d;
    }
  }
}

/** Keys in ascending (profile id, model) order by code point; no model sorts first. */
function compareKeys(a: KeyState, b: KeyState): number {
  const byProvider = compareCodePoints(a.provider, b.provider);
  if (byProvider !== 0) {
    return byProvider;
  }
  if (a.model === undefined || b.model === undefined) {
    return (a.model === undefined ? 0 : 1) - (b.model === undefined ? 0 : 1);
  }
  return compareCodePoints(a.model, b.model);
}

type Answer = "good" | "busy" | "neutral";

/** A vendor's rate limit is a busy answer; a quota or a limiter refusal is not. */
function busyReason(reason: RateLimitReason): boolean {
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
 * A good answer is a `2xx` head and no error; a busy answer is `rate_limited` with reason `rate`;
 * anything else, `transient` included, only frees the place (spec §6.2.6): a `5xx` or overload answer
 * reports the vendor's shared capacity, which this caller's concurrency does not move.
 */
function classify(outcome: AttemptOutcome): Answer {
  const error = outcome.error;
  if (error === undefined) {
    const status = outcome.http_status;
    return status !== undefined && status >= 200 && status < 300 ? "good" : "neutral";
  }
  switch (error.kind) {
    case "rate_limited":
      return busyReason(error.reason) ? "busy" : "neutral";
    case "transient":
    case "cancelled":
    case "configuration":
    case "capability_unsupported":
    case "context_exceeded":
    case "filtered":
    case "upstream_timeout":
    case "status":
    case "parse":
    case "http":
    case "internal":
      return "neutral";
    default:
      return assertNever(error, "unhandled LlmProviderError");
  }
}

/**
 * The additive-increase, multiplicative-decrease concurrency limit per key, as a pure state machine on
 * a caller-given clock in integer milliseconds (§6.2.6).
 */
export class AimdCore {
  readonly #params: ResolvedAimdParams;
  /** Keyed by `JSON.stringify([provider, model])`. */
  readonly #keys = new Map<string, KeyState>();
  /** Admitted ids with their key and the epoch they were admitted in. */
  readonly #admitted = new Map<number, { readonly state: KeyState; readonly epoch: number }>();

  constructor(params: AimdParams = {}) {
    this.#params = resolveAimdParams(params);
  }

  /** The longest an attempt waits for admission, in milliseconds. */
  get maxQueueWaitMs(): number {
    return this.#params.maxQueueWaitMs;
  }

  #keyOf(info: CallInfo): { provider: string; model: string | undefined } {
    switch (this.#params.key) {
      case "provider_model":
        switch (info.operation) {
          case "dispatch":
          case "dispatch_stream":
          case "embed":
          case "transcribe":
          case "generate_image":
          case "generate_speech":
          case "generate_speech_stream":
            return { provider: info.provider, model: info.model };
          case "list_models":
            return { provider: info.provider, model: undefined };
          default:
            return assertNever(info.operation, "unhandled Operation");
        }
      case "provider":
        return { provider: info.provider, model: undefined };
      default:
        return assertNever(this.#params.key, "unhandled AimdKey");
    }
  }

  #find(info: CallInfo): KeyState | undefined {
    const { provider, model } = this.#keyOf(info);
    return this.#keys.get(JSON.stringify([provider, model ?? null]));
  }

  #stateOf(info: CallInfo): KeyState {
    const { provider, model } = this.#keyOf(info);
    const id = JSON.stringify([provider, model ?? null]);
    let state = this.#keys.get(id);
    if (state === undefined) {
      state = {
        provider,
        model,
        limit: this.#params.initialLimit,
        inFlight: 0,
        good: 0,
        pausedUntilMs: undefined,
        epoch: 0,
        waiting: [],
      };
      this.#keys.set(id, state);
    }
    return state;
  }

  #ordered(): KeyState[] {
    return [...this.#keys.values()].sort(compareKeys);
  }

  /**
   * Admits `id` at once, queues it, or refuses it when the key's pause ends more than `maxQueueWaitMs`
   * after `nowMs`.
   */
  tryAcquire(info: CallInfo, id: number, nowMs: number): Admission {
    const state = this.#stateOf(info);
    const until = pausedAt(state, nowMs);
    if (until !== undefined && until - nowMs > this.#params.maxQueueWaitMs) {
      return { kind: "refused", retry_after_seconds: ceilSeconds(until - nowMs) };
    }
    if (state.waiting.length === 0 && hasRoom(state, nowMs)) {
      state.inFlight += 1;
      this.#admitted.set(id, { state, epoch: state.epoch });
      return { kind: "admitted" };
    }
    state.waiting.push({ id, queuedAtMs: nowMs });
    return { kind: "queued" };
  }

  /** Frees `id`'s place and applies its outcome, then `advance(nowMs)`. An id not admitted is ignored. */
  release(id: number, outcome: AttemptOutcome, nowMs: number): Step {
    const admitted = this.#admitted.get(id);
    if (admitted !== undefined) {
      this.#admitted.delete(id);
      const state = admitted.state;
      state.inFlight = Math.max(0, state.inFlight - 1);
      const answer = classify(outcome);
      switch (answer) {
        case "good":
          state.good += 1;
          if (state.good >= Math.floor(state.limit)) {
            state.limit = Math.min(state.limit + 1, this.#params.maxLimit);
            state.good = 0;
          }
          break;
        case "busy": {
          const hint = outcome.retry_after_ms;
          if (admitted.epoch === state.epoch) {
            const factor =
              hint !== undefined ? this.#params.hintedDecreaseFactor : this.#params.decreaseFactor;
            state.limit = Math.max(state.limit * factor, this.#params.minLimit);
            state.good = 0;
            state.epoch += 1;
          }
          if (hint !== undefined) {
            const until = nowMs + Math.min(hint, this.#params.maxPauseMs);
            state.pausedUntilMs =
              state.pausedUntilMs === undefined ? until : Math.max(state.pausedUntilMs, until);
          }
          break;
        }
        case "neutral":
          break;
        default:
          assertNever(answer, "unhandled Answer");
      }
    }
    return this.advance(nowMs);
  }

  /**
   * Ends pauses that have ended, admits waiting attempts of each key in arrival order while there is
   * room, then refuses each attempt that has waited `maxQueueWaitMs` or longer. Each phase takes the
   * keys in ascending (profile id, model) order by code point.
   */
  advance(nowMs: number): Step {
    const admitted: number[] = [];
    const refused: Refusal[] = [];
    const keys = this.#ordered();
    for (const state of keys) {
      if (state.pausedUntilMs !== undefined && state.pausedUntilMs <= nowMs) {
        state.pausedUntilMs = undefined;
      }
    }
    for (const state of keys) {
      while (state.waiting.length > 0 && hasRoom(state, nowMs)) {
        const next = state.waiting.shift()!;
        state.inFlight += 1;
        this.#admitted.set(next.id, { state, epoch: state.epoch });
        admitted.push(next.id);
      }
    }
    for (const state of keys) {
      const until = pausedAt(state, nowMs);
      const retryAfterSeconds = until !== undefined ? ceilSeconds(until - nowMs) : undefined;
      state.waiting = state.waiting.filter(({ id, queuedAtMs }) => {
        if (nowMs - queuedAtMs >= this.#params.maxQueueWaitMs) {
          refused.push({
            id,
            ...(retryAfterSeconds !== undefined ? { retry_after_seconds: retryAfterSeconds } : {}),
          });
          return false;
        }
        return true;
      });
    }
    return { admitted, refused };
  }

  /** Removes a waiting `id` whose caller gave up, then `advance(nowMs)`. An id not waiting is ignored. */
  withdraw(id: number, nowMs: number): Step {
    for (const state of this.#keys.values()) {
      state.waiting = state.waiting.filter((w) => w.id !== id);
    }
    return this.advance(nowMs);
  }

  /** The key's state; a key not seen yet reports its starting state. */
  snapshot(info: CallInfo): AimdSnapshot {
    const state = this.#find(info);
    if (state === undefined) {
      return { limit: this.#params.initialLimit, in_flight: 0, waiting: 0 };
    }
    return {
      limit: state.limit,
      in_flight: state.inFlight,
      waiting: state.waiting.length,
      ...(state.pausedUntilMs !== undefined ? { paused_until_ms: state.pausedUntilMs } : {}),
    };
  }
}

function refusedError(retryAfterSeconds: number | undefined): LlmClientError {
  return LlmClientError.rateLimited("limiter", retryAfterSeconds);
}

/** A waiting `acquire`, until a step admits or refuses it, or its signal aborts. */
interface Waiter {
  admit(): void;
  refuse(retryAfterSeconds: number | undefined): void;
  /** Reads again when to wake, after a pause was set or extended. */
  reschedule(): void;
}

/**
 * `AimdCore` driven by Node's timers on a monotonic clock (`performance.now`) that starts at
 * construction. Pass one instance to several providers to share its limits.
 */
export class AimdLimiter implements Limiter {
  readonly #core: AimdCore;
  readonly #startedMs = performance.now();
  readonly #waiters = new Map<number, Waiter>();
  #nextId = 1;

  constructor(params: AimdParams = {}) {
    this.#core = new AimdCore(params);
  }

  /** The key's current state. */
  snapshot(info: CallInfo): AimdSnapshot {
    return this.#core.snapshot(info);
  }

  #nowMs(): number {
    return Math.floor(performance.now() - this.#startedMs);
  }

  #permit(id: number): Permit {
    let released = false;
    return {
      release: (outcome: AttemptOutcome): void => {
        if (released) {
          return;
        }
        released = true;
        this.#deliver(this.#core.release(id, outcome, this.#nowMs()));
        // A hint may have set or extended a pause.
        if (outcome.retry_after_ms !== undefined) {
          for (const waiter of this.#waiters.values()) {
            waiter.reschedule();
          }
        }
      },
    };
  }

  /**
   * Hands each decision to its waiter. A place granted to an attempt that is no longer waiting is
   * released as cancelled.
   */
  #deliver(step: Step): void {
    for (const id of step.admitted) {
      const waiter = this.#waiters.get(id);
      if (waiter !== undefined) {
        this.#waiters.delete(id);
        waiter.admit();
      } else {
        this.#deliver(
          this.#core.release(id, { error: { kind: "cancelled" }, safe_headers: {} }, this.#nowMs()),
        );
      }
    }
    for (const refusal of step.refused) {
      const waiter = this.#waiters.get(refusal.id);
      if (waiter !== undefined) {
        this.#waiters.delete(refusal.id);
        waiter.refuse(refusal.retry_after_seconds);
      }
    }
  }

  acquire(info: CallInfo, signal?: AbortSignal): Promise<Permit> {
    if (signal?.aborted === true) {
      return Promise.reject(LlmClientError.cancelled());
    }
    const id = this.#nextId++;
    const queuedAtMs = this.#nowMs();
    const admission = this.#core.tryAcquire(info, id, queuedAtMs);
    switch (admission.kind) {
      case "admitted":
        return Promise.resolve(this.#permit(id));
      case "refused":
        return Promise.reject(refusedError(admission.retry_after_seconds));
      case "queued":
        return this.#wait(info, id, queuedAtMs, signal);
      default:
        return assertNever(admission, "unhandled Admission");
    }
  }

  #wait(
    info: CallInfo,
    id: number,
    queuedAtMs: number,
    signal: AbortSignal | undefined,
  ): Promise<Permit> {
    const queueEndMs = queuedAtMs + this.#core.maxQueueWaitMs;
    return new Promise<Permit>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const settle = (): void => {
        if (timer !== undefined) {
          clearTimeout(timer);
          timer = undefined;
        }
        signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = (): void => {
        if (!this.#waiters.has(id)) {
          return;
        }
        this.#waiters.delete(id);
        settle();
        reject(LlmClientError.cancelled());
        this.#deliver(this.#core.withdraw(id, this.#nowMs()));
      };
      // Wakes when the key's pause ends or the attempt's queue wait is over, whichever is first. The
      // delay is capped at MAX_TIMER_MS (Node fires a longer one after 1 ms); a capped timer that
      // fires early finds the attempt still waiting and re-arms.
      const schedule = (): void => {
        clearTimeout(timer);
        const pausedUntil = this.#core.snapshot(info).paused_until_ms;
        const wakeMs = pausedUntil === undefined ? queueEndMs : Math.min(pausedUntil, queueEndMs);
        timer = setTimeout(
          () => {
            timer = undefined;
            this.#deliver(this.#core.advance(this.#nowMs()));
            if (this.#waiters.has(id)) {
              schedule();
            }
          },
          Math.min(Math.max(1, wakeMs - this.#nowMs()), MAX_TIMER_MS),
        );
      };
      this.#waiters.set(id, {
        admit: () => {
          settle();
          resolve(this.#permit(id));
        },
        refuse: (retryAfterSeconds) => {
          settle();
          reject(refusedError(retryAfterSeconds));
        },
        reschedule: schedule,
      });
      signal?.addEventListener("abort", onAbort, { once: true });
      schedule();
    });
  }
}

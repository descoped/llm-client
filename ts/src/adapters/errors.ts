/**
 * Errors as the vendors state them (`spec/v0.3.md` §7): the errors of OpenAI's dialect, and the error object of any
 * kind after a `2xx` head.
 */
import { classifyGenericStatus, retryAfterSeconds, type ClassifyError, type ErrorResponse } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderKind } from "../profile.js";
import { parseWireJson } from "../types.js";
import { asNonEmptyString, asRecord, asString, decodeUtf8Lossy, nonNegIntField } from "./shared.js";

const utf8Encoder = new TextEncoder();

/** The text of an error object that has no message. */
const NO_ERROR_MESSAGE = "upstream stream error";

/**
 * Refuses an answer, a page of a list or an event of a stream whose top-level `error` is an object: the call fails
 * with the error that object is, by the operation's own `classify`.
 */
export function refuseUpstreamError(kind: ProviderKind, error: unknown, classify: ClassifyError): void {
  const stated = asRecord(error);
  if (stated !== undefined) {
    throw errorAfterHead(kind, stated, classify);
  }
}

/**
 * The error of an error object after a `2xx` head: that of an answer with this body and the status the object
 * gives, without a delay hint.
 */
export function errorAfterHead(
  kind: ProviderKind,
  stated: Record<string, unknown>,
  classify: ClassifyError,
): LlmClientError {
  const message = asString(stated["message"]);
  const error = { ...stated, message: message ?? NO_ERROR_MESSAGE };
  // Any other number counts as absent.
  const code = nonNegIntField(error, "code");
  const status = code !== undefined && code >= 400 && code <= 599 ? code : namedStatus(kind, error);
  const classified = classify({
    status: status ?? 400,
    body: utf8Encoder.encode(JSON.stringify({ error })),
    retryAfterMs: undefined,
    kind,
    afterHead: true,
  });
  // Without a message the provider sent no text.
  return message === undefined && classified.error.kind === "rate_limited"
    ? LlmClientError.rateLimited(classified.error.reason)
    : classified;
}

/** The status that the `code` or the `type` of an error object names. */
function namedStatus(kind: ProviderKind, error: Record<string, unknown>): number | undefined {
  const { code, type, message = "" } = namedFields(error);
  switch (kind) {
    case "openai":
    case "openai_compatible":
    case "openrouter":
      if (isContextOverflow(code, type, message)) {
        return 400;
      }
      return code === "rate_limit_exceeded" || type === "rate_limit_error"
        ? 429
        : openAiTransientStatus(code, type);
    case "anthropic":
      switch (type) {
        case "rate_limit_error":
          return 429;
        case "billing_error":
          return 402;
        case "overloaded_error":
          return 529;
        case "api_error":
          return 500;
        case "timeout_error":
          return 504;
        default:
          return undefined;
      }
    case "gemini":
    case "system_one":
      return undefined;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/**
 * The status of a server-side failure an OpenAI-family error object names by its code or its type, and
 * `undefined` for any other error (spec §7).
 */
function openAiTransientStatus(code: string | undefined, type: string | undefined): number | undefined {
  if (code === "overloaded" || type === "overloaded_error") {
    return 529;
  }
  if (code === "server_is_overloaded" || type === "service_unavailable_error") {
    return 503;
  }
  return code === "server_error" || type === "server_error" || type === "api_error" ? 500 : undefined;
}

/** The OpenAI-family `error.code` values that say the account's quota or spend limit is reached. */
const OPENAI_QUOTA_CODES: ReadonlySet<string> = new Set([
  "insufficient_quota",
  "billing_not_active",
  "credit_balance_exhausted",
  "project_spend_limit_exceeded",
  "organization_spend_limit_exceeded",
  "api_key_spend_limit_exceeded",
  "organization_usage_limit_exceeded",
]);

/** Whether an OpenAI-family `error.code` says the account's credit or spend limit is reached. */
export function isOpenAiQuotaCode(code: unknown): boolean {
  return typeof code === "string" && OPENAI_QUOTA_CODES.has(code);
}

/** The `error.code` values of OpenAI's dialect that say the content policy refused the prompt. */
const REFUSED_PROMPT_CODES: ReadonlySet<string> = new Set([
  "moderation_blocked",
  "content_policy_violation",
  "image_content_policy_violation",
  "contentFilter",
  "content_filter",
]);

/** What the servers of OpenAI's dialect say when the input does not fit and no code says it. */
const OPENAI_OVERFLOW_PHRASES = [
  "exceeds the available context size",
  "maximum context length",
  "maximum model length",
  "longer than the model's context length",
  "context window",
  "n_ctx",
] as const;

/**
 * The spec's context-overflow rule of OpenAI's dialect, for an error body and a stream's error event.
 * `BadRequestError` is vLLM's type for every `400`, `invalid_request_error` older llama.cpp's, so there the
 * message decides.
 */
function isContextOverflow(code: string | undefined, type: string | undefined, message: string): boolean {
  const lower = message.toLowerCase();
  return (
    code === "context_length_exceeded" ||
    type === "exceed_context_size_error" ||
    (code === undefined &&
      (type === undefined || type === "BadRequestError" || type === "invalid_request_error") &&
      OPENAI_OVERFLOW_PHRASES.some((phrase) => lower.includes(phrase)))
  );
}

interface NamedFields {
  readonly code: string | undefined;
  readonly type: string | undefined;
  readonly message: string | undefined;
}

/** What OpenAI's `error` object says; an empty code or type counts as absent (spec §7), as all do without one. */
function namedFields(error: Record<string, unknown> | undefined): NamedFields {
  return {
    code: asNonEmptyString(error?.["code"]),
    type: asNonEmptyString(error?.["type"]),
    message: asString(error?.["message"]),
  };
}

/** A body as a JSON object, or `undefined`: its text is then no error message to match a rule against. */
function jsonObject(raw: string): Record<string, unknown> | undefined {
  try {
    return asRecord(parseWireJson(raw));
  } catch {
    return undefined;
  }
}

/** The fields of the `error` object of a body, or `undefined` for a body that is not a JSON object. */
export function openAiErrorFields(body: Uint8Array): NamedFields | undefined {
  const root = jsonObject(decodeUtf8Lossy(body));
  return root === undefined ? undefined : namedFields(asRecord(root["error"]));
}

/** The error of an answer in OpenAI's dialect, on every kind and in every operation of it. */
export function openAiDialectError(resp: ErrorResponse, model: string): LlmClientError {
  const raw = decodeUtf8Lossy(resp.body);
  const root = jsonObject(raw);
  if (root === undefined) {
    return classifyGenericStatus(resp, raw);
  }
  const isOpenRouter = resp.kind === "openrouter";
  const stated = asRecord(root["error"]) ?? {};
  const { code, type, message = raw } = namedFields(isOpenRouter ? withProviderMessage(stated) : stated);
  const text = code !== undefined ? `${code}: ${message}` : message;
  const own = isOpenRouter ? openRouterError(resp, stated, model, text) : undefined;
  if (own !== undefined) {
    return own;
  }
  if (resp.status === 400 && isContextOverflow(code, type, message)) {
    return LlmClientError.contextExceeded(model);
  }
  // Not for a refused redirect, whose body says nothing about the call.
  if (resp.status >= 400 && code !== undefined) {
    if (REFUSED_PROMPT_CODES.has(code)) {
      return LlmClientError.filtered({ kind: "safety" });
    }
    if (!isOpenRouter && isOpenAiQuotaCode(code)) {
      return LlmClientError.rateLimited("quota", retryAfterSeconds(resp), text);
    }
  }
  const err = classifyGenericStatus(resp, text);
  // Without a code the text of an error after a `2xx` head names the type (spec §2.6).
  return err.error.kind === "transient" && resp.afterHead && code === undefined && type !== undefined
    ? LlmClientError.transient(err.error.status, `${type}: ${message}`)
    : err;
}

/** What only OpenRouter says, in the `metadata` of its error object; `text` is the error's text. */
function openRouterError(
  resp: ErrorResponse,
  error: Record<string, unknown>,
  model: string,
  text: string,
): LlmClientError | undefined {
  const metadata = asRecord(error["metadata"]);
  const errorType = metadata?.["error_type"];
  if (errorType === "context_length_exceeded") {
    return LlmClientError.contextExceeded(model);
  }
  switch (resp.status) {
    case 402:
      // The account's other calls hold its budget for now: the credit is not spent (spec §6.2.4).
      return metadata?.["limit_source"] === "openrouter_in_flight_budget"
        ? LlmClientError.rateLimited("rate", retryAfterSeconds(resp), text)
        : undefined;
    case 403:
      return (metadata?.["reasons"] ?? null) !== null ||
        errorType === "content_policy_violation" ||
        errorType === "refusal"
        ? LlmClientError.filtered({ kind: "safety" })
        : undefined;
    default:
      return undefined;
  }
}

/** OpenRouter's error with the provider's own message after its own (spec §7, Provider errors). */
export function withProviderMessage(error: Record<string, unknown>): Record<string, unknown> {
  const message = asString(error["message"]);
  const raw = asString(asRecord(error["metadata"])?.["raw"]);
  if (message === undefined || raw === undefined) {
    return error;
  }
  const payload = jsonObject(raw);
  const text =
    asString(asRecord(payload?.["error"])?.["message"]) ?? asString(payload?.["message"]) ?? raw;
  return { ...error, message: `${message}: ${text}` };
}

/**
 * The message of an OpenRouter error body: `error.message` with the provider's text after it, or the body's own
 * text when it has no `error.message` string.
 */
export function openRouterErrorMessage(body: Uint8Array): string {
  const raw = decodeUtf8Lossy(body);
  const error = asRecord(jsonObject(raw)?.["error"]);
  return asString(error === undefined ? undefined : withProviderMessage(error)["message"]) ?? raw;
}

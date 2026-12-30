// TypeSafe's System One decision protocol (`spec/v0.3.md` §7.6), as TypeSafe, the hosts that serve its protocol
// and local decision servers speak it: `POST {base}/v1/systemone` for decisions and `GET {base}/v1/models` for the
// model list. A `system_one` provider gives out a `Decider` and no other call interface. OpenRouter's decision route
// speaks the same protocol, so the `openrouter` decider writes its body and reads its answer here, and the `openai`
// decider reads its answer with the readers here.

import {
  cloneCredential,
  exposeCredential,
  type ProviderAuthMode,
  type ProviderCredential,
} from "../credential.js";
import {
  ALL_QUESTION_TYPES,
  checkDecisionRequest,
  MAX_STATE_DEPTH,
  parseDecisionRequest,
  type Answer,
  type ChoiceProbability,
  type DecisionCapabilities,
  type DecisionRequest,
  type DecisionResponse,
  type DecisionState,
  type DecisionUsage,
  type Question,
} from "../decision.js";
import { CallSpec, classifyGenericStatus, HttpEgress, type ErrorResponse } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { decisionTokens } from "../observer.js";
import type { ProviderKind, ProviderProfile } from "../profile.js";
import {
  refuseCancelledOrClosed,
  resolveClientOptions,
  type ClientOptions,
  type Decider,
  type Provider,
} from "../provider.js";
import {
  isPlainObject,
  defined,
  writtenAsInteger,
  type JsonObject,
  type JsonValue,
  type ModelInfo,
  type TokenUsage,
} from "../types.js";
import {
  asNonEmptyString,
  asRecord,
  decodeUtf8Lossy,
  answerInString,
  parseVendorBody,
  nonNegIntField,
  parseVendorJson,
  requireWellFormedJson,
  vendorText,
} from "./shared.js";
import { jsonObject, refuseUpstreamError } from "./errors.js";
import { withOptions } from "./provider_options.js";

export const SYSTEM_ONE_DEFAULT_BASE_URL = "https://api.typesafe.ai";

/** How far the probabilities of one answer may add up away from 1: servers round each of them. */
const SUM_TOLERANCE = 0.02;

/**
 * The phrases of an error that says the state does not fit the model: TypeSafe's code, llama.cpp's `500`,
 * Ollama's `400` and DeepInfra's `400` for a decision model, which reads a prompt in one step. Matched on the
 * lowercased text of the error.
 */
const CONTEXT_EXCEEDED_PHRASES = [
  "max_tokens_exceeded",
  "is too large to process",
  "the prompt is longer than the context length",
  "prompt tokens exceed max_num_batched_tokens",
] as const;

export class SystemOneProvider implements Provider {
  readonly #profile: ProviderProfile;
  readonly #credential: ProviderCredential | undefined;
  readonly #authMode: ProviderAuthMode;
  readonly #egress: HttpEgress;
  readonly decider: Decider;
  #closed = false;

  constructor(
    profile: ProviderProfile,
    credential: ProviderCredential | null | undefined,
    options: ClientOptions = {},
  ) {
    if (profile.kind !== "system_one") {
      throw LlmClientError.configuration("SystemOneProvider requires ProviderKind 'system_one'");
    }
    let authMode: ProviderAuthMode = "unspecified";
    if (credential === null || credential === undefined) {
      if (!profile.allowsAuthless) {
        throw LlmClientError.configuration(
          "system_one requires an api_key or oauth_bearer credential unless its base_url is a loopback address",
        );
      }
    } else {
      if (credential.isClosed) {
        throw LlmClientError.configuration("credential has been closed");
      }
      const credKind = credential.kind;
      switch (credKind) {
        case "api_key":
        case "oauth_bearer":
          break;
        case "gcp_adc":
          throw LlmClientError.configuration(
            `system_one requires an api_key or oauth_bearer credential, got ${credential.authMode()}`,
          );
        default:
          assertNever(credKind, "unhandled ProviderCredentialKind");
      }
      authMode = credential.authMode();
    }
    const resolved = resolveClientOptions(options);
    // The egress refuses an observer; build it before the secret is copied, so a refusal leaves no copy.
    this.#egress = new HttpEgress(resolved, profile, () => this.#credential);
    this.#profile = profile;
    this.#credential =
      credential === null || credential === undefined ? undefined : cloneCredential(credential);
    this.#authMode = authMode;
    this.decider = {
      capabilities: systemOneCapabilities,
      decide: (request, signal) => this.#decide(request, signal),
    };
  }

  name(): string {
    return this.#profile.id;
  }

  kind(): ProviderKind {
    return "system_one";
  }

  authMode(): ProviderAuthMode {
    return this.#authMode;
  }

  async listModels(signal?: AbortSignal): Promise<readonly ModelInfo[]> {
    refuseCancelledOrClosed(signal, this.#closed);
    return this.#egress.unary(
      signal,
      CallSpec.listModels(),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({ url: this.#url("/v1/models"), method: "GET", headers: this.#authHeaders() }),
      (resp) => classifySystemOneError(resp, ""),
      parseSystemOneModels,
      () => undefined,
    );
  }

  async #decide(unchecked: DecisionRequest, signal: AbortSignal | undefined): Promise<DecisionResponse> {
    refuseCancelledOrClosed(signal, this.#closed);
    // A caller without types may pass anything.
    const request = parseDecisionRequest(unchecked);
    checkDecisionRequest(request, systemOneCapabilities());
    const body = systemOneBody(request);
    return this.#egress.unary(
      signal,
      CallSpec.decide(request.model, decisionAnswerUsage),
      // Written at each attempt, once it is admitted (spec §6.2.1, step 2).
      () => ({
        url: this.#url("/v1/systemone"),
        method: "POST",
        headers: { ...this.#authHeaders(), "content-type": "application/json" },
        body: body(),
      }),
      (resp) => classifySystemOneError(resp, request.model),
      (raw) => parseSystemOneAnswer(request, raw),
      (response) => decisionTokens(response.usage),
    );
  }

  close(): void {
    this.#closed = true;
    this.#egress.close();
    this.#credential?.close();
  }

  [Symbol.dispose](): void {
    this.close();
  }

  #url(path: string): string {
    return `${this.#profile.baseUrl ?? SYSTEM_ONE_DEFAULT_BASE_URL}${path}`;
  }

  /** `Authorization: Bearer` with the secret of an `api_key` or `oauth_bearer`; none on a keyless loopback. */
  #authHeaders(): Record<string, string> {
    if (this.#closed) {
      throw LlmClientError.configuration("provider has been closed");
    }
    if (this.#credential === undefined) {
      return {};
    }
    const exposed = exposeCredential(this.#credential);
    switch (exposed.kind) {
      case "api_key":
        return { authorization: `Bearer ${exposed.key}` };
      case "oauth_bearer":
        return { authorization: `Bearer ${exposed.token}` };
      case "gcp_adc":
        throw LlmClientError.configuration("system_one rejects a gcp_adc credential");
      default:
        return assertNever(exposed, "unhandled ExposedCredential");
    }
  }
}

/**
 * Every question type, definitions, JSON state and refusals: the wire has a form for each. It has none for a state
 * made of parts.
 */
export function systemOneCapabilities(): DecisionCapabilities {
  return {
    question_types: new Set(ALL_QUESTION_TYPES),
    yes_no_definitions: true,
    state_json: true,
    state_parts: false,
    refusal: true,
  };
}

/**
 * The body of `POST /v1/systemone`, with the members of `questions` and of a choice's `criteria` in the order
 * given, and any that `provider_options` adds after them. `provider` is OpenRouter's preferences object. A
 * JavaScript object puts keys that look like array indexes first, so the order is written here, not left to
 * `JSON.stringify`. The options are checked at once, and the text is written when the result is called.
 */
export function systemOneBody(request: DecisionRequest, provider?: JsonValue): () => string {
  const questions = Object.fromEntries(
    request.questions.map((question) => [question.id, wireQuestion(question)]),
  );
  const body = withOptions(
    {
      model: request.model,
      state: wireState(request.state),
      questions,
      ...(provider !== undefined ? { provider } : {}),
    },
    request,
  );
  const byId = new Map(request.questions.map((question) => [question.id, question]));
  const ids = request.questions.map((question) => question.id);
  return () => requireWellFormedJson(
    writeObject(body, [], (key, value) =>
      key === "questions" && isPlainObject(value)
        ? writeObject(value, ids, (id, fields) => writeQuestion(byId.get(id), fields))
        : JSON.stringify(value),
    ),
  );
}

/** The fields of a question on the wire as JSON text, a choice's `criteria` in the order of its options. */
function writeQuestion(question: Question | undefined, fields: unknown): string {
  if (question?.kind !== "choice" || !isPlainObject(fields)) {
    return JSON.stringify(fields);
  }
  const names = question.options.map((option) => option.name);
  return writeObject(fields, [], (field, criteria) =>
    field === "criteria" && isPlainObject(criteria)
      ? writeObject(criteria, names, (_, v) => JSON.stringify(v))
      : JSON.stringify(criteria),
  );
}

function wireState(state: DecisionState): JsonValue {
  switch (state.kind) {
    case "text":
      return state.text;
    case "json":
      return state.value;
    case "parts":
      throw LlmClientError.internal(
        "a state of parts passed the pre-flight of a wire that has no form for it",
      );
    default:
      return assertNever(state, "unhandled DecisionState");
  }
}

function wireQuestion(question: Question): Record<string, unknown> {
  switch (question.kind) {
    case "yes_no": {
      const criteria = {
        ...(question.true_means !== undefined ? { true: question.true_means } : {}),
        ...(question.false_means !== undefined ? { false: question.false_means } : {}),
      };
      return {
        type: "noul",
        instructions: question.instructions,
        ...(Object.keys(criteria).length > 0 ? { criteria } : {}),
      };
    }
    case "choice":
      return {
        type: "choice",
        instructions: question.instructions,
        // fromEntries makes each name a key of its own, `__proto__` too.
        criteria: Object.fromEntries(
          question.options.map((option) => [option.name, option.description ?? null]),
        ),
      };
    case "score":
      return { type: "score", instructions: question.instructions, criteria: question.levels };
    default:
      return assertNever(question, "unhandled Question");
  }
}

/** `map` as JSON text, the keys of `first` that it has first, in that order, then the others; `member` writes each value. */
function writeObject(
  map: Record<string, unknown>,
  first: readonly string[],
  member: (key: string, value: unknown) => string,
): string {
  const leading = new Set(first);
  const keys = [
    ...first.filter((key) => Object.hasOwn(map, key)),
    ...Object.keys(map).filter((key) => !leading.has(key)),
  ];
  const members = keys.map((key) => `${JSON.stringify(key)}:${member(key, map[key])}`);
  return `{${members.join(",")}}`;
}

/** The answer to `request` in the body of a `2xx` answer (`spec/v0.3.md` §7.6, "Reading the answer"). */
export function parseSystemOneAnswer(request: DecisionRequest, raw: Uint8Array): DecisionResponse {
  const body = readDecisionBody(raw);
  refuseUpstreamError("system_one", body["error"], (resp) => classifySystemOneError(resp, request.model));
  return readDecision(request, body);
}

/** The body of a `2xx` answer: a JSON object, each key once, nested at most `MAX_STATE_DEPTH` levels. */
export function readDecisionBody(raw: Uint8Array): Record<string, unknown> {
  const body = readUniqueKeys(raw);
  if (!isPlainObject(body)) {
    throw LlmClientError.parse("the decision answer is not a JSON object");
  }
  return body;
}

/** The answer to `request` in a body `readDecisionBody` read. */
export function readDecision(request: DecisionRequest, body: Record<string, unknown>): DecisionResponse {
  if (body["truncated"] === true) {
    throw LlmClientError.contextExceeded(request.model);
  }
  return readEnvelope(body, (answers) => readAnswers(request, answers));
}

/** The fields around the answers, which System One and OpenAI share; `read` reads the value of `answers`. */
export function readEnvelope(
  body: Record<string, unknown>,
  read: (answers: unknown) => Answer[],
): DecisionResponse {
  const fields = new Fields(body);
  const model = asNonEmptyString(fields.take("model"));
  const usage = decisionUsage(asRecord(fields.take("usage")));
  const answers = read(fields.take("answers"));
  const vendor = fields.rest();
  return {
    ...(model !== undefined ? { model } : {}),
    answers,
    ...(usage !== undefined ? { usage } : {}),
    ...(vendor !== undefined ? { vendor } : {}),
  };
}

/** The answers of an object by question id, in the order asked. */
function readAnswers(request: DecisionRequest, answers: unknown): Answer[] {
  if (!isPlainObject(answers)) {
    throw LlmClientError.parse("the decision answer has no object of answers");
  }
  const asked = new Set(request.questions.map((question) => question.id));
  const unasked = Object.keys(answers).find((id) => !asked.has(id));
  if (unasked !== undefined) {
    throw LlmClientError.parse(`an answer for ${JSON.stringify(unasked)}, which was not asked`);
  }
  return request.questions.map((question) => {
    const id = JSON.stringify(question.id);
    if (!Object.hasOwn(answers, question.id)) {
      throw LlmClientError.parse(`no answer to ${id}`);
    }
    const answer = answers[question.id];
    if (!isPlainObject(answer)) {
      throw LlmClientError.parse(`the answer to ${id} is not an object`);
    }
    return readAnswer(question, new Fields(answer), SYSTEM_ONE_ANSWER);
  });
}

/**
 * The JSON of a body whose objects each hold a key once, so that a wrong answer is not read as a right one, and that
 * is nested no more than `MAX_STATE_DEPTH` levels deep (`spec/v0.3.md` §7.6).
 */
function readUniqueKeys(raw: Uint8Array): unknown {
  const text = vendorText(raw, "decision");
  // The scan comes first, so that JSON.parse never descends into a body nested deeper than the bound.
  const fault = structureFault(text);
  if (fault !== undefined) {
    throw LlmClientError.parse(`invalid decision JSON: ${fault}`);
  }
  return parseVendorJson(text, "decision");
}

/**
 * What first breaks the structure of JSON text: a key that an object holds twice, or an object or array nested more
 * than `MAX_STATE_DEPTH` levels deep; `undefined` when neither does, or when the text is not JSON, which the parse
 * that follows refuses. A key is told from a value by the `{`, `,` or `:` before it. Walks without recursion.
 */
function structureFault(text: string): string | undefined {
  // One entry per open object or array: the keys of an object, `undefined` for an array.
  const open: Array<Set<string> | undefined> = [];
  // The keys of the object whose next string is a key, `undefined` where a string is a value.
  let keys: Set<string> | undefined;
  for (const token of structureTokens(text)) {
    switch (token) {
      case "{":
        keys = new Set();
        open.push(keys);
        break;
      case "[":
        keys = undefined;
        open.push(keys);
        break;
      case "}":
      case "]":
        keys = undefined;
        open.pop();
        break;
      case ",":
        keys = open.at(-1);
        break;
      case ":":
        keys = undefined;
        break;
      default: {
        if (keys === undefined) {
          break;
        }
        const key = readString(token);
        if (key === undefined) {
          return undefined;
        }
        if (keys.has(key)) {
          return "an object holds a key twice";
        }
        keys.add(key);
        keys = undefined;
      }
    }
    if (open.length > MAX_STATE_DEPTH) {
      return `the body is nested more than ${MAX_STATE_DEPTH} levels deep`;
    }
  }
  return undefined;
}

/**
 * The `{`, `}`, `[`, `]`, `,` and `:` of JSON text and its strings, each to its closing quote, in order; it ends at a
 * string without one.
 */
function* structureTokens(text: string): Generator<string, void, void> {
  let at = 0;
  while (at < text.length) {
    const char = text[at]!;
    const end = char === '"' ? stringEnd(text, at) : at + 1;
    if (end > text.length) {
      return;
    }
    if ('{}[],:"'.includes(char)) {
      yield text.slice(at, end);
    }
    at = end;
  }
}

/** The index after the string that starts at `start`, above the length of `text` for one without a closing quote. */
function stringEnd(text: string, start: number): number {
  let at = start + 1;
  while (at < text.length && text[at] !== '"') {
    at += text[at] === "\\" ? 2 : 1;
  }
  return at + 1;
}

/** The string of a JSON string literal, `undefined` when it is not valid. */
function readString(literal: string): string | undefined {
  try {
    return JSON.parse(literal) as string;
  } catch {
    return undefined;
  }
}

/** The fields of an object, taken one by one; the rest are the `vendor` fields. */
export class Fields {
  readonly #object: Record<string, unknown>;
  readonly #taken = new Set<string>();

  constructor(object: Record<string, unknown>) {
    this.#object = object;
  }

  /** The field, taken; one whose value is `null` is absent. */
  take(name: string): unknown {
    this.#taken.add(name);
    const value = Object.hasOwn(this.#object, name) ? this.#object[name] : undefined;
    return value === null ? undefined : value;
  }

  /** The fields not taken, as received; `undefined` when there are none. */
  rest(): JsonObject | undefined {
    const rest = Object.entries(this.#object).filter(([name]) => !this.#taken.has(name));
    return rest.length > 0 ? (Object.fromEntries(rest) as JsonObject) : undefined;
  }
}

/** The tokens of a decision answer's `usage`. */
export function decisionAnswerUsage(root: Record<string, unknown>): TokenUsage | undefined {
  return decisionTokens(decisionUsage(asRecord(root["usage"])));
}

/**
 * `usage`, read as token counts; absent without `input_tokens` (spec §7.6). Its fields that no count names are
 * its `vendor`, `input_tokens_details` among them without `cached_tokens` when anything else is left in it.
 */
function decisionUsage(usage: Record<string, unknown> | undefined): DecisionUsage | undefined {
  const inputTokens = nonNegIntField(usage, "input_tokens");
  if (usage === undefined || inputTokens === undefined) {
    return undefined;
  }
  const outputTokens = nonNegIntField(usage, "output_tokens");
  const details = asRecord(usage["input_tokens_details"]);
  const cachedTokens = nonNegIntField(details, "cached_tokens");
  const vendor = Object.entries(usage).flatMap(([name, value]): Array<[string, unknown]> => {
    switch (name) {
      case "input_tokens":
      case "output_tokens":
        return [];
      case "input_tokens_details": {
        const rest = Object.entries(details ?? {}).filter(([detail]) => detail !== "cached_tokens");
        return rest.length > 0 ? [[name, Object.fromEntries(rest)]] : [];
      }
      default:
        return [[name, value]];
    }
  });
  return {
    input_tokens: inputTokens,
    ...(outputTokens !== undefined ? { output_tokens: outputTokens } : {}),
    ...(cachedTokens !== undefined ? { cached_input_tokens: cachedTokens } : {}),
    ...(vendor.length > 0 ? { vendor: Object.fromEntries(vendor) as JsonObject } : {}),
  };
}

/** Where the answers of System One and of OpenAI differ. */
export interface AnswerWire {
  /** The `type` of the answer to a `yes_no` question. */
  readonly yesNoType: string;
  /** The field that holds the probability of yes. */
  readonly yesNoField: string;
  /** The field of a `score` answer that repeats the levels, left out also of `vendor`: the caller has them. */
  readonly levelsField?: string;
  /** Reads one probability for each of `values`, the names of the options or the indexes of the levels, in order. */
  readonly probabilities: (
    value: unknown,
    values: ReadonlyArray<string | number>,
    parse: (detail: string) => LlmClientError,
  ) => number[];
}

const SYSTEM_ONE_ANSWER: AnswerWire = {
  yesNoType: "noul",
  yesNoField: "noul",
  levelsField: "legend",
  probabilities: keyed,
};

/** One answer, of the question's type or a refusal. */
export function readAnswer(question: Question, answer: Fields, wire: AnswerWire): Answer {
  const { id } = question;
  const parse = (detail: string): LlmClientError =>
    LlmClientError.parse(`the answer to ${JSON.stringify(id)}: ${detail}`);
  const wireType = wireTypeOf(question, wire);
  const found = answer.take("type");
  if (found === "refusal") {
    return withVendor({ kind: "refused", id }, answer);
  }
  if (found !== wireType) {
    throw parse(
      `its type is ${found === undefined ? "absent" : answerInString(found)}, not ${wireType} or refusal`,
    );
  }
  const confidence = optional(answer.take("confidence"), (v) => {
    if (!isProbability(v)) {
      throw parse("confidence is not a number from 0 to 1");
    }
    return v;
  });
  switch (question.kind) {
    case "yes_no": {
      const probability = optional(answer.take(wire.yesNoField), (v) => {
        if (!isProbability(v)) {
          throw parse(`${wire.yesNoField} is not a number from 0 to 1`);
        }
        return v;
      });
      return withVendor(
        {
          kind: "yes_no",
          id,
          ...defined("probability", probability),
          ...defined("confidence", confidence),
        },
        answer,
      );
    }
    case "choice": {
      const names = question.options.map((option) => option.name);
      const choice = optional(answer.take("choice"), (v) => {
        if (typeof v !== "string" || !names.includes(v)) {
          throw parse("choice is not the name of an option");
        }
        return v;
      });
      const probabilities = optional(answer.take("probabilities"), (v) =>
        wire.probabilities(v, names, parse).map(
          (probability, i): ChoiceProbability => ({ name: names[i]!, probability }),
        ),
      );
      return withVendor(
        {
          kind: "choice",
          id,
          ...defined("choice", choice),
          ...defined("probabilities", probabilities),
          ...defined("confidence", confidence),
        },
        answer,
      );
    }
    case "score": {
      if (wire.levelsField !== undefined) {
        answer.take(wire.levelsField);
      }
      const top = question.levels.length - 1;
      const score = optional(answer.take("score"), (v) => {
        if (typeof v !== "number" || v < 0 || v > top) {
          throw parse(`score is not a number from 0 to ${top}`);
        }
        return v;
      });
      const indexes = question.levels.map((_, i) => i);
      const probabilities = optional(answer.take("probabilities"), (v) =>
        wire.probabilities(v, indexes, parse),
      );
      return withVendor(
        {
          kind: "score",
          id,
          ...defined("score", score),
          ...defined("probabilities", probabilities),
          ...defined("confidence", confidence),
        },
        answer,
      );
    }
    default:
      return assertNever(question, "unhandled Question");
  }
}

function wireTypeOf(question: Question, wire: AnswerWire): string {
  switch (question.kind) {
    case "yes_no":
      return wire.yesNoType;
    case "choice":
      return "choice";
    case "score":
      return "score";
    default:
      return assertNever(question, "unhandled Question");
  }
}

/** The answer with the fields of the wire's answer that it does not name, when there are any. */
function withVendor<A extends Answer>(answer: A, fields: Fields): A {
  const vendor = fields.rest();
  return vendor === undefined ? answer : { ...answer, vendor };
}

function optional<T>(value: unknown, read: (value: unknown) => T): T | undefined {
  return value === undefined ? undefined : read(value);
}

/** A number from 0 to 1. */
export function isProbability(value: unknown): value is number {
  return typeof value === "number" && value >= 0 && value <= 1;
}

/** The probabilities of an object whose keys are exactly `values`, in their order, adding up to 1. */
function keyed(
  value: unknown,
  values: ReadonlyArray<string | number>,
  parse: (detail: string) => LlmClientError,
): number[] {
  if (!isPlainObject(value)) {
    throw parse("probabilities is not an object");
  }
  if (Object.keys(value).length !== values.length) {
    throw parse("probabilities does not have one entry per option or level");
  }
  const read = values.map(String).map((key) => {
    if (!Object.hasOwn(value, key)) {
      throw parse(`probabilities has no entry for ${JSON.stringify(key)}`);
    }
    const p = value[key];
    if (!isProbability(p)) {
      throw parse(`the probability of ${JSON.stringify(key)} is not a number from 0 to 1`);
    }
    return p;
  });
  requireSumOfOne(read, parse);
  return read;
}

/** Refuses the probabilities of one answer that do not add up to 1 within `SUM_TOLERANCE`. */
export function requireSumOfOne(
  probabilities: readonly number[],
  parse: (detail: string) => LlmClientError,
): void {
  const sum = probabilities.reduce((total, p) => total + p, 0);
  if (Math.abs(sum - 1) > SUM_TOLERANCE) {
    throw parse(`the probabilities add up to ${sum}, not 1`);
  }
}

/** `GET /v1/models` in TypeSafe's shape: `models[].name`, read for the id alone (spec §7.1). */
export function parseSystemOneModels(raw: Uint8Array): ModelInfo[] {
  const root = asRecord(parseVendorBody(raw, "models list"));
  refuseUpstreamError("system_one", root?.["error"], (resp) => classifySystemOneError(resp, ""));
  const models = root?.["models"];
  if (!Array.isArray(models)) {
    throw LlmClientError.parse("models list response missing 'models' array");
  }
  return models.map((entry: unknown) => {
    const id = asNonEmptyString(asRecord(entry)?.["name"]);
    if (id === undefined) {
      throw LlmClientError.parse("models list entry missing non-empty 'name'");
    }
    return { id };
  });
}

/** The error of an answer (`spec/v0.3.md` §7.6, "Errors"), keyed on the protocol and never on a model name. */
export function classifySystemOneError(resp: ErrorResponse, model: string): LlmClientError {
  const text = errorText(resp.body);
  return systemOneContextExceeded(resp.status, text, model) ?? classifyGenericStatus(resp, text);
}

/**
 * `context_exceeded` when an error of `status`, `400` or above but not `402` or `429`, says in `text` that the
 * state does not fit the model (`spec/v0.3.md` §7.6, System One rule 2), whatever the status says; `undefined`
 * otherwise.
 */
export function systemOneContextExceeded(
  status: number,
  text: string,
  model: string,
): LlmClientError | undefined {
  const lower = text.toLowerCase();
  return status >= 400 &&
    status !== 402 &&
    status !== 429 &&
    CONTEXT_EXCEEDED_PHRASES.some((phrase) => lower.includes(phrase))
    ? LlmClientError.contextExceeded(model)
    : undefined;
}

/** The text of an error body, read from the shapes the servers of the protocol send. */
export function errorText(body: Uint8Array): string {
  const fields = jsonObject(decodeUtf8Lossy(body));
  if (fields === undefined) {
    return decodeUtf8Lossy(body);
  }
  const detail = fields["detail"];
  const error = fields["error"];
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    const text = validationText(detail);
    if (text !== undefined) {
      return text;
    }
  }
  if (isPlainObject(detail)) {
    const text = codedMessage(detail);
    if (text !== undefined) {
      return text;
    }
    try {
      return answerInString(detail);
    } catch {
      return decodeUtf8Lossy(body);
    }
  }
  if (isPlainObject(error)) {
    const text = codedMessage(error);
    if (text !== undefined) {
      return text;
    }
  }
  const text = codedMessage(fields);
  if (text !== undefined) {
    return text;
  }
  if (typeof error === "string") {
    return error;
  }
  return decodeUtf8Lossy(body);
}

/** FastAPI's validation entries: each `msg`, after its `loc` joined with `.` and `: `. */
function validationText(entries: readonly unknown[]): string | undefined {
  const texts = entries.flatMap((raw) => {
    const entry = asRecord(raw);
    const message = entry?.["msg"];
    if (typeof message !== "string") {
      return [];
    }
    const location = locationOf(entry?.["loc"]);
    return [location === undefined ? message : `${location}: ${message}`];
  });
  return texts.length > 0 ? texts.join("; ") : undefined;
}

/** A non-empty `loc` of strings and integers, joined with `.`; anything else is none. */
function locationOf(loc: unknown): string | undefined {
  if (!Array.isArray(loc) || loc.length === 0) {
    return undefined;
  }
  const parts: string[] = [];
  for (const [i, part] of loc.entries()) {
    if (typeof part === "string") {
      parts.push(part);
    } else if (typeof part === "number" && Number.isSafeInteger(part) && writtenAsInteger(loc, String(i))) {
      parts.push(String(part));
    } else {
      return undefined;
    }
  }
  return parts.join(".");
}

/** An object's `message` string, after its `code`, or else its `type`, and `: ` when that is a non-empty string. */
function codedMessage(object: Record<string, unknown>): string | undefined {
  const message = object["message"];
  if (typeof message !== "string") {
    return undefined;
  }
  const prefix = asNonEmptyString(object["code"]) ?? asNonEmptyString(object["type"]);
  return prefix === undefined ? message : `${prefix}: ${message}`;
}

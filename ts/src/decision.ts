// Decisions (`spec/v0.1.md` §7.6): typed questions about one state, answered with probabilities. The request and
// response types, the strict decoding of a request, and the rules a request must keep before any call.

import { LlmClientError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import { isBlank } from "./provider.js";
import {
  assertObject,
  isPlainObject,
  optionalString,
  providerOptions,
  rejectUnknownKeys,
  requireString,
  type JsonObject,
  type JsonValue,
  type UpstreamRoute,
} from "./types.js";

/** The most options of a choice question: TypeSafe's bound. */
export const MAX_CHOICE_OPTIONS = 255;
/** The most levels of a score question: TypeSafe's bound. */
export const MAX_SCORE_LEVELS = 10;
/** The deepest a JSON state may be nested: TypeSafe's bound. */
export const MAX_STATE_DEPTH = 64;
/** The longest question id, in ASCII characters. */
export const MAX_QUESTION_ID_LENGTH = 64;

/** Questions about one state, asked in one call with `Decider.decide`. */
export interface DecisionRequest {
  /** Always the caller's. */
  readonly model: string;
  readonly state: DecisionState;
  /** In the order asked; each is answered on its own, about the same state. */
  readonly questions: readonly Question[];
  /** Settings of the provider that the request has no field for, by its own names (`spec/v0.1.md` §7). */
  readonly provider_options?: JsonObject;
}

/** What the questions are about: a text, or a JSON object or array. */
export type DecisionState =
  | { readonly kind: "text"; readonly text: string }
  | { readonly kind: "json"; readonly value: JsonValue };

/**
 * One question. Its `id` is the name its answer comes back under; `instructions` is the question, or the
 * statement it asks about.
 */
export type Question =
  /** The probability that the answer is yes. `true_means` and `false_means` say what a yes and a no mean. */
  | {
      readonly kind: "yes_no";
      readonly id: string;
      readonly instructions: string;
      readonly true_means?: string;
      readonly false_means?: string;
    }
  /** Which of the options fits. Their order is kept: it can change the answer. */
  | {
      readonly kind: "choice";
      readonly id: string;
      readonly instructions: string;
      readonly options: readonly ChoiceOption[];
    }
  /** A level on a scale, lowest first, known by its index. */
  | {
      readonly kind: "score";
      readonly id: string;
      readonly instructions: string;
      readonly levels: readonly string[];
    };

/** An option of a choice question. */
export interface ChoiceOption {
  readonly name: string;
  readonly description?: string;
}

/** The kinds of `Question`. */
export type QuestionType = Question["kind"];

export const ALL_QUESTION_TYPES: readonly QuestionType[] = ["yes_no", "choice", "score"] as const;

/** What a provider's wire can send. The provider kind decides it, never a model name. */
export interface DecisionCapabilities {
  /** The kinds of question the wire has a form for. */
  readonly question_types: ReadonlySet<QuestionType>;
  /** Whether a yes/no question can carry `true_means` and `false_means`. */
  readonly yes_no_definitions: boolean;
  /** Whether a JSON state is sent as JSON; `false` means as its JSON text. */
  readonly state_json: boolean;
  /** Whether the wire can answer a question with a refusal. */
  readonly refusal: boolean;
}

/** The answers to a `DecisionRequest`, one per question in the order asked. */
export interface DecisionResponse {
  /** The model the provider names in its answer; absent when it names none. */
  readonly model?: string;
  readonly answers: readonly Answer[];
  /** Absent when the provider reports no `input_tokens`. */
  readonly usage?: DecisionUsage;
  /**
   * OpenRouter's settled cost and receipt, read as on its chat; only the `openrouter` decider fills it. The raw
   * `cost` stays in `usage.vendor` and the `id` in `vendor` too.
   */
  readonly upstream_route?: UpstreamRoute;
  /** The fields of the answer's body that no field here names, as received; absent when there are none. */
  readonly vendor?: JsonObject;
}

/** What the provider counted. A count it does not report is absent, never zero in its place. */
export interface DecisionUsage {
  readonly input_tokens: number;
  readonly output_tokens?: number;
  readonly cached_input_tokens?: number;
  /** The fields of the provider's `usage` that no count here names, as received: a cost, for one. Absent when there are none. */
  readonly vendor?: JsonObject;
}

/**
 * The provider's answer to one question, every field as sent: llm-client computes none of them. `vendor` holds
 * the fields of the answer that no field of the variant names, as received; it is absent when there are none.
 */
export type Answer =
  /** The probability of yes, from 0 to 1, and the provider's confidence. */
  | {
      readonly kind: "yes_no";
      readonly id: string;
      readonly probability?: number;
      readonly confidence?: number;
      readonly vendor?: JsonObject;
    }
  /**
   * The option the provider picks, the probability of each option in the order of the question's options, and
   * the provider's confidence.
   */
  | {
      readonly kind: "choice";
      readonly id: string;
      readonly choice?: string;
      readonly probabilities?: readonly ChoiceProbability[];
      readonly confidence?: number;
      readonly vendor?: JsonObject;
    }
  /**
   * The provider's score, from 0 to the last level's index and possibly between two levels, the probability of
   * each level in the order of the question's levels, and the provider's confidence.
   */
  | {
      readonly kind: "score";
      readonly id: string;
      readonly score?: number;
      readonly probabilities?: readonly number[];
      readonly confidence?: number;
      readonly vendor?: JsonObject;
    }
  /** The provider declined this question; the others may still be answered. */
  | { readonly kind: "refused"; readonly id: string; readonly vendor?: JsonObject };

/** The probability of one option of a choice question. */
export interface ChoiceProbability {
  readonly name: string;
  readonly probability: number;
}

/** The answer to the question `id`, or `undefined` when the response has none. */
export function decisionAnswer(response: DecisionResponse, id: string): Answer | undefined {
  return response.answers.find((answer) => answer.id === id);
}

const DECISION_REQUEST_KEYS: ReadonlySet<string> = new Set([
  "model",
  "state",
  "questions",
  "provider_options",
]);
const TEXT_STATE_KEYS: ReadonlySet<string> = new Set(["kind", "text"]);
const JSON_STATE_KEYS: ReadonlySet<string> = new Set(["kind", "value"]);
const YES_NO_KEYS: ReadonlySet<string> = new Set([
  "kind",
  "id",
  "instructions",
  "true_means",
  "false_means",
]);
const CHOICE_KEYS: ReadonlySet<string> = new Set(["kind", "id", "instructions", "options"]);
const SCORE_KEYS: ReadonlySet<string> = new Set(["kind", "id", "instructions", "levels"]);
const CHOICE_OPTION_KEYS: ReadonlySet<string> = new Set(["name", "description"]);

/**
 * Strictly decodes the JSON form of a `DecisionRequest` (`spec/v0.1.md` §7.6): an unknown key, in the state, a
 * question or an option too, or a value of the wrong type is `configuration`. The rules of the request are
 * `checkDecisionRequest`'s.
 */
export function parseDecisionRequest(value: unknown): DecisionRequest {
  const label = "DecisionRequest";
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, DECISION_REQUEST_KEYS, label);
  const questions = obj["questions"];
  if (!Array.isArray(questions)) {
    throw LlmClientError.configuration(`${label}.questions must be an array`);
  }
  return {
    model: requireString(obj, "model", label),
    state: parseDecisionState(obj["state"]),
    questions: questions.map(parseQuestion),
    ...providerOptions(obj, label),
  };
}

function parseDecisionState(value: unknown): DecisionState {
  const label = "DecisionRequest.state";
  const obj = assertObject(value, label);
  const kind = obj["kind"];
  switch (kind) {
    case "text":
      rejectUnknownKeys(obj, TEXT_STATE_KEYS, label);
      return { kind, text: requireString(obj, "text", label) };
    case "json": {
      rejectUnknownKeys(obj, JSON_STATE_KEYS, label);
      const state = obj["value"];
      // How deep it may be is a rule of the request: only what is not JSON is refused here.
      if (!Object.hasOwn(obj, "value") || jsonShape(state, MAX_STATE_DEPTH) === "not_json") {
        throw LlmClientError.configuration(`${label}.value must be a JSON value`);
      }
      return { kind, value: state as JsonValue };
    }
    default:
      throw LlmClientError.configuration(`${label}.kind must be text or json`);
  }
}

function parseQuestion(value: unknown, index: number): Question {
  const label = `DecisionRequest.questions[${index}]`;
  const obj = assertObject(value, label);
  const kind = obj["kind"];
  switch (kind) {
    case "yes_no": {
      rejectUnknownKeys(obj, YES_NO_KEYS, label);
      const trueMeans = optionalString(obj, "true_means", label);
      const falseMeans = optionalString(obj, "false_means", label);
      return {
        kind,
        id: requireString(obj, "id", label),
        instructions: requireString(obj, "instructions", label),
        ...(trueMeans !== undefined ? { true_means: trueMeans } : {}),
        ...(falseMeans !== undefined ? { false_means: falseMeans } : {}),
      };
    }
    case "choice": {
      rejectUnknownKeys(obj, CHOICE_KEYS, label);
      const options = obj["options"];
      if (!Array.isArray(options)) {
        throw LlmClientError.configuration(`${label}.options must be an array`);
      }
      return {
        kind,
        id: requireString(obj, "id", label),
        instructions: requireString(obj, "instructions", label),
        options: options.map((option, i) => parseChoiceOption(option, `${label}.options[${i}]`)),
      };
    }
    case "score": {
      rejectUnknownKeys(obj, SCORE_KEYS, label);
      const levels = obj["levels"];
      if (!Array.isArray(levels) || !levels.every((level) => typeof level === "string")) {
        throw LlmClientError.configuration(`${label}.levels must be an array of strings`);
      }
      return {
        kind,
        id: requireString(obj, "id", label),
        instructions: requireString(obj, "instructions", label),
        levels,
      };
    }
    default:
      throw LlmClientError.configuration(`${label}.kind must be yes_no, choice or score`);
  }
}

function parseChoiceOption(value: unknown, label: string): ChoiceOption {
  const obj = assertObject(value, label);
  rejectUnknownKeys(obj, CHOICE_OPTION_KEYS, label);
  const description = optionalString(obj, "description", label);
  return {
    name: requireString(obj, "name", label),
    ...(description !== undefined ? { description } : {}),
  };
}

/**
 * The rules of a decision request, steps 1 to 4 of its pre-flight (`spec/v0.1.md` §7.6): a break, or a question
 * the `capabilities` cannot send, is `configuration`. Pure: it makes no call.
 */
export function checkDecisionRequest(
  request: DecisionRequest,
  capabilities: DecisionCapabilities,
): void {
  if (isBlank(request.model)) {
    throw LlmClientError.configuration("request.model must not be empty");
  }
  checkState(request.state);
  if (request.questions.length === 0) {
    throw LlmClientError.configuration("request.questions must not be empty");
  }
  const ids = new Set<string>();
  for (const question of request.questions) {
    checkQuestion(question);
    if (ids.has(question.id)) {
      throw LlmClientError.configuration(`two questions have the id ${JSON.stringify(question.id)}`);
    }
    ids.add(question.id);
  }
  for (const question of request.questions) {
    if (!capabilities.question_types.has(question.kind)) {
      throw LlmClientError.configuration(`this decider has no ${question.kind} questions`);
    }
    if (
      question.kind === "yes_no" &&
      (question.true_means !== undefined || question.false_means !== undefined) &&
      !capabilities.yes_no_definitions
    ) {
      throw LlmClientError.configuration("this decider has no definitions for a yes/no question");
    }
  }
}

function checkState(state: DecisionState): void {
  switch (state.kind) {
    case "text":
      if (isBlank(state.text)) {
        throw LlmClientError.configuration("a text state must not be empty");
      }
      return;
    case "json": {
      const { value } = state;
      if (!isPlainObject(value) && !Array.isArray(value)) {
        throw LlmClientError.configuration("a JSON state must be an object or an array");
      }
      const shape = jsonShape(value, MAX_STATE_DEPTH);
      switch (shape) {
        case "json":
          return;
        case "not_json":
          throw LlmClientError.configuration(
            "a JSON state must hold only JSON values, and no number that is not finite",
          );
        case "too_deep":
          throw LlmClientError.configuration(
            `a JSON state must not be nested more than ${MAX_STATE_DEPTH} levels deep`,
          );
        default:
          return assertNever(shape, "unhandled JSON shape");
      }
    }
    default:
      assertNever(state, "unhandled DecisionState");
  }
}

/** The rules of one question, on its own. */
function checkQuestion(question: Question): void {
  const id = JSON.stringify(question.id);
  if (!/^[A-Za-z0-9_-]+$/.test(question.id) || question.id.length > MAX_QUESTION_ID_LENGTH) {
    throw LlmClientError.configuration(
      `question id ${id} must be 1 to ${MAX_QUESTION_ID_LENGTH} of A-Z, a-z, 0-9, _ and -`,
    );
  }
  if (isBlank(question.instructions)) {
    throw LlmClientError.configuration(`question ${id} must have instructions`);
  }
  switch (question.kind) {
    case "yes_no":
      if ([question.true_means, question.false_means].some((d) => d !== undefined && isBlank(d))) {
        throw LlmClientError.configuration(
          `question ${id}: true_means and false_means must not be empty when given`,
        );
      }
      return;
    case "choice": {
      const { options } = question;
      if (options.length < 2 || options.length > MAX_CHOICE_OPTIONS) {
        throw LlmClientError.configuration(
          `question ${id} must have 2 to ${MAX_CHOICE_OPTIONS} options`,
        );
      }
      const names = new Set<string>();
      for (const option of options) {
        if (
          isBlank(option.name) ||
          (option.description !== undefined && isBlank(option.description))
        ) {
          throw LlmClientError.configuration(
            `question ${id}: an option's name, and its description when given, must not be empty`,
          );
        }
        if (names.has(option.name)) {
          throw LlmClientError.configuration(
            `question ${id} has the option ${JSON.stringify(option.name)} twice`,
          );
        }
        names.add(option.name);
      }
      return;
    }
    case "score":
      if (question.levels.length < 2 || question.levels.length > MAX_SCORE_LEVELS) {
        throw LlmClientError.configuration(
          `question ${id} must have 2 to ${MAX_SCORE_LEVELS} levels`,
        );
      }
      if (question.levels.some(isBlank)) {
        throw LlmClientError.configuration(`question ${id}: a level must not be empty`);
      }
      return;
    default:
      assertNever(question, "unhandled Question");
  }
}

/**
 * What a value is as JSON, walked without recursion: `too_deep` once an object or an array is nested more than
 * `maxDepth` levels (an object or an array is one level deeper than the deepest object or array in it, and one
 * that holds neither is one level), `not_json` for a value JSON cannot carry (a number that is not finite,
 * `undefined`, a function).
 */
function jsonShape(value: unknown, maxDepth: number): "json" | "not_json" | "too_deep" {
  const stack: Array<readonly [unknown, number]> = [[value, 1]];
  for (let next = stack.pop(); next !== undefined; next = stack.pop()) {
    const [item, depth] = next;
    const children = Array.isArray(item)
      ? item
      : isPlainObject(item)
        ? Object.values(item)
        : undefined;
    if (children === undefined) {
      const scalar =
        item === null ||
        typeof item === "string" ||
        typeof item === "boolean" ||
        (typeof item === "number" && Number.isFinite(item));
      if (!scalar) {
        return "not_json";
      }
      continue;
    }
    if (depth > maxDepth) {
      return "too_deep";
    }
    for (const child of children) {
      stack.push([child, depth + 1]);
    }
  }
  return "json";
}

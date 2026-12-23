// OpenAI's decision route (`spec/v0.3.md` §7.6, OpenAI): `POST {base}/v1/decisions`. The `openai` provider gives out
// the decider; this module writes its body and reads its answer, with System One's readers for what the two share.

import {
  ALL_QUESTION_TYPES,
  type Answer,
  type DecisionCapabilities,
  type DecisionRequest,
  type DecisionResponse,
  type DecisionState,
  type Question,
  type StatePart,
} from "../decision.js";
import type { ErrorResponse } from "../egress.js";
import { LlmClientError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { isPlainObject, type JsonValue } from "../types.js";
import { openAiDialectError, openAiErrorFields, refuseUpstreamError } from "./errors.js";
import { withOptions } from "./provider_options.js";
import { answerInString, mediaUrl } from "./shared.js";
import {
  Fields,
  isProbability,
  readAnswer,
  readDecisionBody,
  readEnvelope,
  requireSumOfOne,
  type AnswerWire,
} from "./system_one.js";

/** OpenAI's message for a state longer than the model reads, lowercased: a `400` with no code. */
const OVER_CONTEXT_PHRASE = "decision input exceeds the token limit";

const OPENAI_ANSWER: AnswerWire = {
  yesNoType: "predicate",
  yesNoField: "probability",
  probabilities: listed,
};

/**
 * Every question type, a JSON state, a state made of parts and refusals, and no definitions of yes and no, for which
 * OpenAI's `predicate` has no field.
 */
export function openAiDecisionCapabilities(): DecisionCapabilities {
  return {
    question_types: new Set(ALL_QUESTION_TYPES),
    yes_no_definitions: false,
    state_json: true,
    state_parts: true,
    refusal: true,
  };
}

/**
 * Step 5 of the pre-flight: OpenAI takes JSON as an object or an array of objects, so a JSON array that holds
 * anything else is `configuration`, as the whole state or as a part of it.
 */
export function checkOpenAiState(state: DecisionState): void {
  switch (state.kind) {
    case "text":
      return;
    case "json":
      return checkJson(state.value);
    case "parts":
      return state.parts.forEach(checkPart);
    default:
      assertNever(state, "unhandled DecisionState");
  }
}

function checkPart(part: StatePart): void {
  switch (part.kind) {
    case "json":
      return checkJson(part.value);
    case "text":
    case "image":
      return;
    default:
      assertNever(part, "unhandled StatePart");
  }
}

function checkJson(value: JsonValue): void {
  if (Array.isArray(value) && !value.every(isPlainObject)) {
    throw LlmClientError.configuration(
      "openai takes JSON in a state as an object or an array of objects",
    );
  }
}

/** The body of `POST /v1/decisions`: the questions as a list in the order asked, each named by its id. */
export function openAiDecisionBody(request: DecisionRequest): Record<string, unknown> {
  return withOptions(
    {
      model: request.model,
      input: wireInput(request.state),
      questions: request.questions.map(wireQuestion),
    },
    request,
  );
}

function wireInput(state: DecisionState): unknown {
  switch (state.kind) {
    case "text":
      return state.text;
    case "json":
      return userMessage([state]);
    case "parts":
      return userMessage(state.parts);
    default:
      return assertNever(state, "unhandled DecisionState");
  }
}

/** The `input` of one user message made of `parts`. */
function userMessage(parts: readonly StatePart[]): unknown {
  return [{ role: "user", content: parts.map(wirePart) }];
}

function wirePart(part: StatePart): Record<string, unknown> {
  switch (part.kind) {
    case "text":
      return { type: "input_text", text: part.text };
    case "json":
      return { type: "input_json", data: part.value };
    case "image":
      return { type: "input_image", image_url: mediaUrl(part.source) };
    default:
      return assertNever(part, "unhandled StatePart");
  }
}

function wireQuestion(question: Question): Record<string, unknown> {
  const { id: name, instructions } = question;
  switch (question.kind) {
    case "yes_no":
      // Definitions of yes and no are refused before the body is written: the predicate has no field for them.
      return { type: "predicate", name, instructions };
    case "choice":
      return {
        type: "choice",
        name,
        instructions,
        choices: question.options.map((option) => ({
          value: option.name,
          ...(option.description !== undefined ? { description: option.description } : {}),
        })),
      };
    case "score":
      return { type: "score", name, instructions, levels: question.levels.map((label) => ({ label })) };
    default:
      return assertNever(question, "unhandled Question");
  }
}

/** The answer to `request` in the body of a `2xx` answer (`spec/v0.3.md` §7.6, OpenAI, "Reading the answer"). */
export function parseOpenAiDecision(request: DecisionRequest, raw: Uint8Array): DecisionResponse {
  const body = readDecisionBody(raw);
  refuseUpstreamError("openai", body["error"], (resp) => openAiDecisionError(resp, request.model));
  return readEnvelope(body, (answers) => readNamedAnswers(request, answers));
}

/** The answers of a list, matched to the questions by `name`, in the order asked. */
function readNamedAnswers(request: DecisionRequest, answers: unknown): Answer[] {
  if (!Array.isArray(answers)) {
    throw LlmClientError.parse("the decision answer has no list of answers");
  }
  const asked = new Set<unknown>(request.questions.map((question) => question.id));
  const byName = new Map<unknown, Fields>();
  for (const item of answers as readonly unknown[]) {
    if (!isPlainObject(item)) {
      throw LlmClientError.parse("an answer is not an object");
    }
    const answer = new Fields(item);
    const name = answer.take("name");
    if (!asked.has(name)) {
      throw LlmClientError.parse(`an answer named ${shown(name)}, which is not the id of a question`);
    }
    if (byName.has(name)) {
      throw LlmClientError.parse(`two answers to ${shown(name)}`);
    }
    byName.set(name, answer);
  }
  return request.questions.map((question) => {
    const answer = byName.get(question.id);
    if (answer === undefined) {
      throw LlmClientError.parse(`no answer to ${shown(question.id)}`);
    }
    return readAnswer(question, answer, OPENAI_ANSWER);
  });
}

/** The probabilities of a list of `{ value, probability }`, one entry for each of `values`, in their order, adding up to 1. */
function listed(
  value: unknown,
  values: ReadonlyArray<string | number>,
  parse: (detail: string) => LlmClientError,
): number[] {
  if (!Array.isArray(value)) {
    throw parse("probabilities is not a list");
  }
  if (value.length !== values.length) {
    throw parse("probabilities does not have one entry per option or level");
  }
  const known = new Set<unknown>(values);
  const byValue = new Map<unknown, number>();
  for (const entry of value as readonly unknown[]) {
    if (!isPlainObject(entry)) {
      throw parse("an entry of probabilities is not an object");
    }
    const { value: of, probability } = entry;
    if (!known.has(of)) {
      throw parse(`an entry of probabilities has the value ${shown(of)}, which is not an option or level`);
    }
    if (byValue.has(of)) {
      throw parse(`probabilities has the value ${shown(of)} twice`);
    }
    if (!isProbability(probability)) {
      throw parse(`the probability of ${shown(of)} is not a number from 0 to 1`);
    }
    byValue.set(of, probability);
  }
  // One entry for each value and none twice, so every value has one.
  const read = values.map((v) => byValue.get(v)!);
  requireSumOfOne(read, parse);
  return read;
}

/** A value of the answer as an error names it. */
function shown(value: unknown): string {
  return value === undefined ? "nothing" : answerInString(value);
}

/** The error of OpenAI's decision route: the state that is too long, then the errors of the `openai` kind. */
export function openAiDecisionError(resp: ErrorResponse, model: string): LlmClientError {
  return overContext(resp, model) ?? openAiDialectError(resp, model);
}

/**
 * `context_exceeded` for OpenAI's `400` for a state longer than the model reads: no code, the type absent or
 * `invalid_request_error`, and its message (`spec/v0.3.md` §7.6, OpenAI, "Errors"); `undefined` otherwise.
 */
function overContext(resp: ErrorResponse, model: string): LlmClientError | undefined {
  if (resp.status !== 400) {
    return undefined;
  }
  const fields = openAiErrorFields(resp.body);
  return fields !== undefined &&
    fields.code === undefined &&
    (fields.type === undefined || fields.type === "invalid_request_error") &&
    fields.message?.toLowerCase().includes(OVER_CONTEXT_PHRASE) === true
    ? LlmClientError.contextExceeded(model)
    : undefined;
}

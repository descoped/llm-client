import { ToolCoercionError } from "./error.js";
import { compareCodePoints } from "./routing.js";
import {
  isPlainObject,
  type JsonObject,
  type JsonValue,
  type LlmResponse,
  type ToolChoice,
  type ToolDefinition,
} from "./types.js";

export const MAX_OPTIONAL_PARAMETERS = 24;
export const MAX_ANY_OF_PARAMETERS = 16;

const ALLOWED_FORMATS: ReadonlySet<string> = new Set([
  "date-time",
  "time",
  "date",
  "duration",
  "email",
  "hostname",
  "uri",
  "ipv4",
  "ipv6",
  "uuid",
]);

const OPENAI_STRICT_FORMATS: ReadonlySet<string> = new Set([
  "date-time",
  "time",
  "date",
  "duration",
  "email",
  "hostname",
  "ipv4",
  "ipv6",
  "uuid",
]);

const DISALLOWED_DIALECT_KEYWORDS: readonly string[] = [
  "oneOf",
  "minimum",
  "maximum",
  "exclusiveMinimum",
  "exclusiveMaximum",
  "multipleOf",
  "minLength",
  "maxLength",
  "pattern",
  "maxItems",
  "uniqueItems",
];

const ALLOWED_SCHEMA_TYPES: ReadonlySet<string> = new Set([
  "object",
  "array",
  "string",
  "integer",
  "number",
  "boolean",
  "null",
]);

export interface DialectViolation {
  readonly path: string;
  readonly reason: string;
}

export class SchemaDialectError extends Error {
  readonly violation: DialectViolation;

  constructor(violation: DialectViolation) {
    super(`response_format schema violation at '${violation.path}': ${violation.reason}`);
    this.name = "SchemaDialectError";
    this.violation = violation;
  }
}

function escapeJsonPointer(segment: string): string {
  return segment.replaceAll("~", "~0").replaceAll("/", "~1");
}

function childPointer(base: string, segment: string): string {
  return `${base}/${escapeJsonPointer(segment)}`;
}

function collectRefs(node: unknown, out: string[]): void {
  if (isPlainObject(node)) {
    const refVal = node["$ref"];
    if (typeof refVal === "string") {
      out.push(refVal);
    }
    for (const [k, v] of Object.entries(node)) {
      if (k !== "$defs" && k !== "definitions") {
        collectRefs(v, out);
      }
    }
  } else if (Array.isArray(node)) {
    for (const item of node) {
      collectRefs(item, out);
    }
  }
}

function checkRefCycles(defs: ReadonlyMap<string, unknown>): void {
  // 0 = unvisited, 1 = visiting, 2 = visited
  const color = new Map<string, number>();
  const sortedKeys = [...defs.keys()].sort(compareCodePoints);
  for (const start of sortedKeys) {
    if ((color.get(start) ?? 0) !== 0) {
      continue;
    }
    const stack: Array<[string, boolean]> = [[start, false]];
    while (stack.length > 0) {
      const [node, expanded] = stack.pop()!;
      if (expanded) {
        color.set(node, 2);
        continue;
      }
      const state = color.get(node) ?? 0;
      if (state === 1) {
        throw new SchemaDialectError({
          path: node.replace(/^#/, ""),
          reason: `recursive $ref cycle detected involving '${node}'`,
        });
      }
      if (state === 2) {
        continue;
      }
      color.set(node, 1);
      stack.push([node, true], ...unvisitedTargets(node, defs, color));
    }
  }
}

/**
 * The definitions that `node`'s `$ref`s lead to and the walk has not reached, in the order of the
 * refs; a ref to a definition the walk is still in is a cycle, and throws.
 */
function unvisitedTargets(
  node: string,
  defs: ReadonlyMap<string, unknown>,
  color: ReadonlyMap<string, number>,
): Array<[string, boolean]> {
  const val = defs.get(node);
  if (val === undefined) {
    return [];
  }
  const refs: string[] = [];
  collectRefs(val, refs);
  const targets: Array<[string, boolean]> = [];
  for (const target of refs) {
    const state = color.get(target) ?? 0;
    if (state === 1) {
      throw new SchemaDialectError({
        path: node.replace(/^#/, ""),
        reason: `recursive $ref cycle detected at '${target}'`,
      });
    }
    if (state === 0 && defs.has(target)) {
      targets.push([target, false]);
    }
  }
  return targets;
}

/** A schema node: a JSON object, as `isPlainObject` finds one. */
type SchemaNode = Readonly<Record<string, unknown>>;

interface DialectCounters {
  optionalCount: number;
  anyOfCount: number;
}

function walkDialect(
  node: unknown,
  path: string,
  defs: ReadonlyMap<string, unknown>,
  counters: DialectCounters,
): void {
  if (!isPlainObject(node)) {
    throw new SchemaDialectError({ path, reason: "schema node must be an object" });
  }

  for (const kw of DISALLOWED_DIALECT_KEYWORDS) {
    if (Object.hasOwn(node, kw)) {
      throw new SchemaDialectError({
        path,
        reason: `keyword '${kw}' is not allowed in cross-provider dialect`,
      });
    }
  }
  checkRef(node, path, defs);
  checkFormat(node, path);
  if (Object.hasOwn(node, "minItems") && node["minItems"] !== 0 && node["minItems"] !== 1) {
    throw new SchemaDialectError({
      path,
      reason: "minItems must be 0 or 1 in cross-provider dialect",
    });
  }
  checkType(node, path);

  walkProperties(node, path, defs, counters);
  if (Object.hasOwn(node, "items")) {
    walkDialect(node["items"], childPointer(path, "items"), defs, counters);
  }
  const anyOf = node["anyOf"];
  if (Array.isArray(anyOf)) {
    counters.anyOfCount += anyOf.length;
    for (let idx = 0; idx < anyOf.length; idx++) {
      const bPath = childPointer(childPointer(path, "anyOf"), String(idx));
      walkDialect(anyOf[idx], bPath, defs, counters);
    }
  }
  if (path === "") {
    walkDefinitions(node, defs, counters);
  }
}

/** A `$ref` is a string naming a definition of this schema (`#/...`, resolved). */
function checkRef(node: SchemaNode, path: string, defs: ReadonlyMap<string, unknown>): void {
  if (!Object.hasOwn(node, "$ref")) {
    return;
  }
  const r = node["$ref"];
  if (typeof r !== "string") {
    throw new SchemaDialectError({ path, reason: "$ref must be a string" });
  }
  if (!r.startsWith("#/")) {
    throw new SchemaDialectError({ path, reason: `external $ref '${r}' is not allowed` });
  }
  if (!defs.has(r)) {
    throw new SchemaDialectError({ path, reason: `unresolved internal $ref '${r}'` });
  }
}

/** A `format` is one of the supported string formats. */
function checkFormat(node: SchemaNode, path: string): void {
  if (!Object.hasOwn(node, "format")) {
    return;
  }
  const fmt = node["format"];
  if (typeof fmt !== "string") {
    throw new SchemaDialectError({ path, reason: "format must be a string" });
  }
  if (!ALLOWED_FORMATS.has(fmt)) {
    throw new SchemaDialectError({ path, reason: `unsupported string format '${fmt}'` });
  }
}

/** A `type` is one of the allowed types, and an object type closes with `additionalProperties: false`. */
function checkType(node: SchemaNode, path: string): void {
  if (!Object.hasOwn(node, "type")) {
    return;
  }
  const ty = node["type"];
  if (typeof ty !== "string") {
    throw new SchemaDialectError({ path, reason: "type must be a string" });
  }
  if (!ALLOWED_SCHEMA_TYPES.has(ty)) {
    throw new SchemaDialectError({ path, reason: `unsupported JSON Schema type '${ty}'` });
  }
  if (ty === "object" && node["additionalProperties"] !== false) {
    throw new SchemaDialectError({
      path,
      reason: "object schema must specify additionalProperties: false",
    });
  }
}

/**
 * Walks the schemas of `properties`, whatever the node's `type` (or its absence), counting each
 * property that `required` does not name as optional.
 */
function walkProperties(
  node: SchemaNode,
  path: string,
  defs: ReadonlyMap<string, unknown>,
  counters: DialectCounters,
): void {
  const props = node["properties"];
  if (!isPlainObject(props)) {
    return;
  }
  const rawReq = node["required"];
  const required = new Set(
    Array.isArray(rawReq) ? rawReq.filter((item) => typeof item === "string") : [],
  );
  for (const propName of Object.keys(props).sort(compareCodePoints)) {
    if (!required.has(propName)) {
      counters.optionalCount += 1;
    }
    const propPath = childPointer(childPointer(path, "properties"), propName);
    walkDialect(props[propName], propPath, defs, counters);
  }
}

/** Walks the root's `$defs` and `definitions`, in code point order of their names. */
function walkDefinitions(
  root: SchemaNode,
  defs: ReadonlyMap<string, unknown>,
  counters: DialectCounters,
): void {
  for (const container of ["$defs", "definitions"] as const) {
    const map = root[container];
    if (!isPlainObject(map)) {
      continue;
    }
    for (const name of Object.keys(map).sort(compareCodePoints)) {
      walkDialect(map[name], childPointer(childPointer("", container), name), defs, counters);
    }
  }
}

/**
 * Cross-provider JSON Schema strict-output gate (`spec/v0.1.md` §5.2).
 * Throws `SchemaDialectError` on the first violation.
 */
export function validateDialect(schema: JsonValue): void {
  if (!isPlainObject(schema)) {
    throw new SchemaDialectError({ path: "", reason: "schema must be a JSON object" });
  }

  const defs = new Map<string, unknown>();
  for (const container of ["$defs", "definitions"] as const) {
    const map = schema[container];
    if (isPlainObject(map)) {
      for (const [k, v] of Object.entries(map)) {
        defs.set(`#/${container}/${escapeJsonPointer(k)}`, v);
      }
    }
  }

  checkRefCycles(defs);

  const counters: DialectCounters = { optionalCount: 0, anyOfCount: 0 };
  walkDialect(schema, "", defs, counters);

  if (counters.optionalCount > MAX_OPTIONAL_PARAMETERS) {
    throw new SchemaDialectError({
      path: "",
      reason: `optional parameter count ${counters.optionalCount} exceeds limit ${MAX_OPTIONAL_PARAMETERS}`,
    });
  }
  if (counters.anyOfCount > MAX_ANY_OF_PARAMETERS) {
    throw new SchemaDialectError({
      path: "",
      reason: `anyOf branch count ${counters.anyOfCount} exceeds limit ${MAX_ANY_OF_PARAMETERS}`,
    });
  }
}

const OPENAI_ANY_KEYS: ReadonlySet<string> = new Set([
  "type",
  "description",
  "enum",
  "const",
  "anyOf",
  "$ref",
  "$defs",
]);
const OPENAI_OBJECT_KEYS: ReadonlySet<string> = new Set([
  "properties",
  "required",
  "additionalProperties",
]);
const OPENAI_ARRAY_KEYS: ReadonlySet<string> = new Set(["items", "minItems", "maxItems"]);
const OPENAI_STRING_KEYS: ReadonlySet<string> = new Set(["pattern", "format"]);
const OPENAI_NUMBER_KEYS: ReadonlySet<string> = new Set([
  "multipleOf",
  "maximum",
  "exclusiveMaximum",
  "minimum",
  "exclusiveMinimum",
]);

/** The keys OpenAI's strict mode takes on a node of each type, beside the ones of any type. */
const OPENAI_TYPED_KEYS: ReadonlyMap<string, ReadonlySet<string>> = new Map([
  ["object", OPENAI_OBJECT_KEYS],
  ["array", OPENAI_ARRAY_KEYS],
  ["string", OPENAI_STRING_KEYS],
  ["number", OPENAI_NUMBER_KEYS],
  ["integer", OPENAI_NUMBER_KEYS],
]);

function checkOpenAiStrictNode(node: unknown): boolean {
  if (!isPlainObject(node)) {
    return false;
  }

  const ty = typeof node["type"] === "string" ? node["type"] : undefined;
  const typedKeys = ty === undefined ? undefined : OPENAI_TYPED_KEYS.get(ty);
  for (const key of Object.keys(node)) {
    if (!OPENAI_ANY_KEYS.has(key) && typedKeys?.has(key) !== true) {
      return false;
    }
  }

  if (Object.hasOwn(node, "format")) {
    const fmt = node["format"];
    if (typeof fmt !== "string" || !OPENAI_STRICT_FORMATS.has(fmt)) {
      return false;
    }
  }

  if (ty === "object" && !isOpenAiStrictObject(node)) {
    return false;
  }

  return OPENAI_SUBSCHEMAS.every(
    ([keyword, strict]) => !Object.hasOwn(node, keyword) || strict(node[keyword]),
  );
}

/** The keywords that hold subschemas, and whether a value of each holds only strict ones. */
const OPENAI_SUBSCHEMAS: ReadonlyArray<readonly [string, (value: unknown) => boolean]> = [
  ["items", checkOpenAiStrictNode],
  ["anyOf", (value) => Array.isArray(value) && value.every(checkOpenAiStrictNode)],
  ["$defs", (value) => isPlainObject(value) && Object.values(value).every(checkOpenAiStrictNode)],
];

/** An object node in OpenAI's strict mode: closed, and every property required and strict itself. */
function isOpenAiStrictObject(node: SchemaNode): boolean {
  if (node["additionalProperties"] !== false) {
    return false;
  }
  const props = node["properties"];
  if (!isPlainObject(props)) {
    return true;
  }
  const propEntries = Object.entries(props);
  if (propEntries.length === 0) {
    return true;
  }
  const rawReq = node["required"];
  if (!Array.isArray(rawReq)) {
    return false;
  }
  const req = new Set<string>(rawReq.filter((x): x is string => typeof x === "string"));
  return propEntries.every(([k, v]) => req.has(k) && checkOpenAiStrictNode(v));
}

/** OpenAI strict function tool schema predicate (`spec/v0.1.md` §5.3). */
export function isStrictConformant(schema: JsonValue): boolean {
  if (!isPlainObject(schema)) {
    return false;
  }
  if (schema["type"] !== "object" || Object.hasOwn(schema, "anyOf")) {
    return false;
  }
  return checkOpenAiStrictNode(schema);
}

/** Explicit opt-in tool-coercion helper (`spec/v0.1.md` §5.4). Deliberately bypasses `validateDialect`. */
export function coerceViaToolUse(
  name: string,
  description: string,
  schema: JsonValue,
): readonly [ToolDefinition, ToolChoice] {
  const def: ToolDefinition = {
    name,
    description,
    input_schema: schema,
  };
  const choice: ToolChoice = { kind: "tool", name };
  return [def, choice] as const;
}

/** Extracts the JSON object input of the first `ContentBlock.tool_use` matching `expectedName`. */
export function extractCoercedResponse(response: LlmResponse, expectedName: string): JsonObject {
  let firstSeen: string | undefined;
  for (const block of response.content) {
    if (block.kind === "tool_use") {
      if (block.name === expectedName) {
        return block.input;
      }
      firstSeen ??= block.name;
    }
  }
  if (firstSeen !== undefined) {
    throw new ToolCoercionError({
      kind: "tool_name_mismatch",
      expected: expectedName,
      found: firstSeen,
    });
  }
  throw new ToolCoercionError({ kind: "no_tool_use_block" });
}

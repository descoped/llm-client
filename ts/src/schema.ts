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

/**
 * The `$ref`s of a schema node, its own first and then those below it in code-point order of its keys. A property
 * may have the name of a definition container, so names are not keywords.
 */
function collectRefs(node: unknown, out: string[]): void {
  if (isPlainObject(node)) {
    const refVal = node["$ref"];
    if (typeof refVal === "string") {
      out.push(refVal);
    }
    for (const key of Object.keys(node).sort(compareCodePoints)) {
      const value = node[key];
      if (key === "properties" && isPlainObject(value)) {
        for (const name of Object.keys(value).sort(compareCodePoints)) {
          collectRefs(value[name], out);
        }
      } else if (key !== "$defs" && key !== "definitions") {
        collectRefs(value, out);
      }
    }
  } else if (Array.isArray(node)) {
    for (const item of node) {
      collectRefs(item, out);
    }
  }
}

/** Refuses a recursive `$ref`: an iterative depth-first search over the root's definitions. */
function checkRefCycles(defs: ReadonlyMap<string, unknown>): void {
  const open = new Set<string>();
  const closed = new Set<string>();
  const enter = (node: string): { node: string; refs: string[]; next: number } => {
    open.add(node);
    const refs: string[] = [];
    collectRefs(defs.get(node), refs);
    return { node, refs, next: 0 };
  };
  for (const start of [...defs.keys()].sort(compareCodePoints)) {
    if (closed.has(start)) {
      continue;
    }
    const path = [enter(start)];
    for (let top = path.at(-1); top !== undefined; top = path.at(-1)) {
      const target = top.refs[top.next++];
      if (target === undefined) {
        path.pop();
        open.delete(top.node);
        closed.add(top.node);
      } else if (open.has(target)) {
        throw new SchemaDialectError({
          path: top.node.replace(/^#/, ""),
          reason: `recursive $ref cycle detected at '${target}'`,
        });
      } else if (defs.has(target) && !closed.has(target)) {
        path.push(enter(target));
      }
    }
  }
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
 * Cross-provider JSON Schema strict-output gate (`spec/v0.3.md` §5.2).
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
const OPENAI_STRING_KEYS: ReadonlySet<string> = new Set(["minLength", "maxLength", "pattern", "format"]);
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

/** The deepest OpenAI's strict mode takes objects nested in each other, as the schema is written. */
const OPENAI_MAX_OBJECT_LEVELS = 10;
const LOOKAROUND = /\(\?<?[=!]/;

/** The types a node names, none when it has no `type`; `undefined` for a `type` OpenAI refuses. */
function strictTypes(node: SchemaNode): readonly string[] | undefined {
  if (!Object.hasOwn(node, "type")) {
    return [];
  }
  const type = node["type"];
  const types: unknown[] = Array.isArray(type) ? type : [type];
  const known = types.every((name): name is string => typeof name === "string" && ALLOWED_SCHEMA_TYPES.has(name));
  return known && types.length > 0 && new Set(types).size === types.length ? types : undefined;
}

/** Whether a node and all below it are in OpenAI's strict subset; `level` counts the objects around it. */
function isStrictNode(node: unknown, definitions: SchemaNode, level: number): boolean {
  if (!isPlainObject(node)) {
    return false;
  }
  if (Object.hasOwn(node, "$ref")) {
    return Object.keys(node).length === 1 && isStrictRef(node["$ref"], definitions);
  }
  const types = strictTypes(node);
  if (types === undefined) {
    return false;
  }
  if (types.length === 0 && !Object.hasOwn(node, "enum") && !Object.hasOwn(node, "anyOf")) {
    return false;
  }
  if (types.includes("array") && !Object.hasOwn(node, "items")) {
    return false;
  }
  const own = types.includes("object") ? level + 1 : level;
  if (types.includes("object") && (own > OPENAI_MAX_OBJECT_LEVELS || !isStrictObject(node))) {
    return false;
  }
  return Object.entries(node).every(
    ([key, value]) =>
      (OPENAI_ANY_KEYS.has(key) || types.some((type) => OPENAI_TYPED_KEYS.get(type)?.has(key) === true)) &&
      isStrictValue(key, value, definitions, own),
  );
}

/** Whether OpenAI's strict mode takes the value of a keyword; `level` counts the objects around it. */
function isStrictValue(key: string, value: unknown, definitions: SchemaNode, level: number): boolean {
  const strictAt = (at: number) => (node: unknown) => isStrictNode(node, definitions, at);
  switch (key) {
    case "enum":
      return Array.isArray(value) && value.length > 0 && value.every((v) => v === null || typeof v !== "object");
    case "format":
      return typeof value === "string" && OPENAI_STRICT_FORMATS.has(value);
    case "pattern":
      return typeof value === "string" && !LOOKAROUND.test(value);
    case "items":
      return isStrictNode(value, definitions, level);
    case "anyOf":
      return Array.isArray(value) && value.length > 0 && value.every(strictAt(level));
    case "properties":
      return isPlainObject(value) && Object.values(value).every(strictAt(level));
    case "$defs":
      return isPlainObject(value) && Object.values(value).every(strictAt(0));
    default:
      return true;
  }
}

/** Whether an object is closed and requires exactly the properties it has. */
function isStrictObject(node: SchemaNode): boolean {
  const props = node["properties"];
  if (!isPlainObject(props) || node["additionalProperties"] !== false) {
    return false;
  }
  const names = Object.keys(props);
  if (!Object.hasOwn(node, "required")) {
    return names.length === 0;
  }
  const required = node["required"];
  if (!Array.isArray(required) || required.length !== names.length) {
    return false;
  }
  const distinct = new Set<unknown>(required);
  return distinct.size === required.length && names.every((name) => distinct.has(name));
}

/** Whether a `$ref` is the root or a definition of the root, by its name as written. */
function isStrictRef(target: unknown, definitions: SchemaNode): boolean {
  if (typeof target !== "string") {
    return false;
  }
  const name = target.startsWith("#/$defs/") ? target.slice("#/$defs/".length) : undefined;
  return target === "#" || (name !== undefined && !/[/~]/.test(name) && Object.hasOwn(definitions, name));
}

/** OpenAI strict function tool schema predicate (`spec/v0.3.md` §5.3). */
export function isStrictConformant(schema: JsonValue): boolean {
  if (!isPlainObject(schema)) {
    return false;
  }
  if (schema["type"] !== "object" || Object.hasOwn(schema, "anyOf")) {
    return false;
  }
  const definitions = schema["$defs"];
  return isStrictNode(schema, isPlainObject(definitions) ? definitions : {}, 0);
}

/** Explicit opt-in tool-coercion helper (`spec/v0.3.md` §5.4). Deliberately bypasses `validateDialect`. */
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

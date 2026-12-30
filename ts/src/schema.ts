import { ToolCoercionError, walkJson } from "./error.js";
import { compareCodePoints } from "./routing.js";
import {
  isPlainObject,
  type JsonObject,
  type JsonValue,
  type LlmResponse,
  type ToolChoice,
  type ToolDefinition,
} from "./types.js";

/** The string formats OpenAI, Anthropic and Gemini all take. */
const ALLOWED_FORMATS: ReadonlySet<string> = new Set([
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

const ANNOTATIONS: ReadonlySet<string> = new Set(["title", "description", "default", "examples"]);

/** The keywords only the root of a dialect schema has, beside those of an object. */
const DIALECT_ROOT_KEYS: ReadonlySet<string> = new Set(["$defs", "definitions", "$schema", "$id"]);

/** The keywords a dialect node of each type has, beside `type`, `enum`, `const` and the annotations. */
const DIALECT_TYPED_KEYS: ReadonlyMap<string, ReadonlySet<string>> = new Map([
  ["object", new Set(["properties", "required", "additionalProperties"])],
  ["array", new Set(["items", "minItems"])],
  ["string", new Set(["minLength", "maxLength", "pattern", "format"])],
]);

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

/** The `$ref`s of a schema node, its own first and then those below it in code-point order of its keys. */
function collectRefs(node: unknown, out: string[]): void {
  if (isPlainObject(node)) {
    const refVal = node["$ref"];
    if (typeof refVal === "string") {
      out.push(refVal);
    }
    for (const value of valuesBelow(node)) {
      collectRefs(value, out);
    }
  } else if (Array.isArray(node)) {
    for (const item of node) {
      collectRefs(item, out);
    }
  }
}

/**
 * The values of a schema node's keywords without its definitions, with each of its properties by itself, in code-point
 * order of the keys. A property may have the name of a definition container, so names are not keywords.
 */
function valuesBelow(node: SchemaNode): unknown[] {
  const values: unknown[] = [];
  for (const key of Object.keys(node).sort(compareCodePoints)) {
    const value = node[key];
    if (key === "properties" && isPlainObject(value)) {
      for (const name of Object.keys(value).sort(compareCodePoints)) {
        values.push(value[name]);
      }
    } else if (key !== "$defs" && key !== "definitions") {
      values.push(value);
    }
  }
  return values;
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

function walkDialect(
  node: unknown,
  path: string,
  defs: ReadonlyMap<string, unknown>,
): void {
  if (!isPlainObject(node)) {
    throw new SchemaDialectError({ path, reason: "schema node must be an object" });
  }

  const reason = nodeViolation(node, path === "", defs);
  if (reason !== undefined) {
    throw new SchemaDialectError({ path, reason });
  }

  walkProperties(node, path, defs);
  if (Object.hasOwn(node, "items")) {
    walkDialect(node["items"], childPointer(path, "items"), defs);
  }
  const anyOf = node["anyOf"];
  if (Array.isArray(anyOf)) {
    for (let idx = 0; idx < anyOf.length; idx++) {
      const bPath = childPointer(childPointer(path, "anyOf"), String(idx));
      walkDialect(anyOf[idx], bPath, defs);
    }
  }
  if (path === "") {
    walkDefinitions(node, defs);
  }
}

/** What the dialect refuses in a node's own keywords, without the schemas below it. */
function nodeViolation(
  node: SchemaNode,
  isRoot: boolean,
  defs: ReadonlyMap<string, unknown>,
): string | undefined {
  if (isRoot && node["type"] !== "object") {
    return "the root must be an object schema with type 'object'";
  }
  const invalid = (isRoot ? rootViolation(node) : undefined) ?? annotationViolation(node);
  if (invalid !== undefined) {
    return invalid;
  }
  const keys = Object.keys(node)
    .filter((key) => !(isRoot && DIALECT_ROOT_KEYS.has(key)))
    .sort(compareCodePoints);
  if (Object.hasOwn(node, "$ref")) {
    const beside = keys.find((key) => key !== "$ref");
    return beside === undefined
      ? refViolation(node["$ref"], defs)
      : `keyword '${beside}' is not allowed beside $ref`;
  }
  if (Object.hasOwn(node, "anyOf")) {
    return anyOfViolation(node["anyOf"], keys);
  }
  const types = nodeTypes(node);
  if (types === undefined) {
    return "type must be a JSON Schema type or a list of them without a repeat";
  }
  const other = keys.find((key) => !isDialectKeyword(types, key));
  if (other !== undefined) {
    return `keyword '${other}' is not allowed here in cross-provider dialect`;
  }
  if (types.length === 0 && !Object.hasOwn(node, "enum")) {
    return "a schema node must have a type, an enum, an anyOf or a $ref";
  }
  return valuesViolation(node, types) ?? typedViolation(node, types);
}

/** The branches of an `anyOf`, and `keys`, the keywords of its node. */
function anyOfViolation(branches: unknown, keys: readonly string[]): string | undefined {
  const beside = keys.find((key) => key !== "anyOf" && !ANNOTATIONS.has(key));
  if (beside !== undefined) {
    return `keyword '${beside}' is not allowed beside anyOf`;
  }
  return Array.isArray(branches) && branches.length > 0
    ? undefined
    : "anyOf must be a non-empty list of schemas";
}

/** The values of the keywords that only the root has. */
function rootViolation(root: SchemaNode): string | undefined {
  for (const key of ["$defs", "definitions"]) {
    if (Object.hasOwn(root, key) && !isPlainObject(root[key])) {
      return `${key} must be a JSON object of schemas`;
    }
  }
  for (const key of ["$schema", "$id"]) {
    if (Object.hasOwn(root, key) && typeof root[key] !== "string") {
      return `${key} must be a string`;
    }
  }
  return undefined;
}

/** The values of the annotations; a `default` is any value. */
function annotationViolation(node: SchemaNode): string | undefined {
  for (const key of ["title", "description"]) {
    if (Object.hasOwn(node, key) && typeof node[key] !== "string") {
      return `${key} must be a string`;
    }
  }
  return Object.hasOwn(node, "examples") && !Array.isArray(node["examples"]) ? "examples must be a list" : undefined;
}

function isDialectKeyword(types: readonly string[], key: string): boolean {
  return (
    ANNOTATIONS.has(key) ||
    key === "type" ||
    key === "enum" ||
    key === "const" ||
    types.some((type) => DIALECT_TYPED_KEYS.get(type)?.has(key) === true)
  );
}

/** A `$ref` names a definition of the root, by a name every vendor finds. */
function refViolation(target: unknown, defs: ReadonlyMap<string, unknown>): string | undefined {
  if (typeof target !== "string") {
    return "$ref must be a string";
  }
  const name = /^#\/(?:\$defs|definitions)\/(.*)$/s.exec(target)?.[1];
  if (name === undefined) {
    return `$ref '${target}' must name a definition of the root, as #/$defs/<name>`;
  }
  if (!DEFINITION_NAME.test(name)) {
    return `the name in $ref '${target}' must have only ASCII letters, digits, '.', '_' and '-'`;
  }
  return defs.has(target) ? undefined : `unresolved internal $ref '${target}'`;
}

/** The values of `enum` and `const`, and the one type they have beside them. */
function valuesViolation(node: SchemaNode, types: readonly string[]): string | undefined {
  if (!Object.hasOwn(node, "enum") && !Object.hasOwn(node, "const")) {
    return undefined;
  }
  if (Array.isArray(node["type"])) {
    return "enum and const take one type beside them, not a list; use anyOf for a value that may be null";
  }
  if (Object.hasOwn(node, "enum") && !isPlainEnum(node["enum"], types)) {
    return "enum must be a non-empty list of strings, numbers, booleans and null, each of the node's type";
  }
  if (Object.hasOwn(node, "const") && !(types.length > 0 && isPlainValue(node["const"], types))) {
    return "const must be a string, number, boolean or null of the type beside it";
  }
  return undefined;
}

/** What an object, an array and a string must have, and the values of their keywords. */
function typedViolation(node: SchemaNode, types: readonly string[]): string | undefined {
  if (types.includes("object") && types.includes("array")) {
    return "a type list must not hold both object and array";
  }
  if (types.includes("object") && !isStrictObject(node)) {
    return "object schema must have additionalProperties: false, properties, and each of them once in required";
  }
  if (types.includes("array") && !Object.hasOwn(node, "items")) {
    return "array schema must have items";
  }
  const size = sizeViolation(node);
  if (size !== undefined) {
    return size;
  }
  const format = node["format"];
  if (Object.hasOwn(node, "format") && !(typeof format === "string" && ALLOWED_FORMATS.has(format))) {
    return `unsupported string format ${JSON.stringify(format)}`;
  }
  if (Object.hasOwn(node, "pattern") && !isDialectPattern(node["pattern"])) {
    return "pattern must be a string without a word boundary, a backreference, a Unicode property and any (? but (?:";
  }
  return undefined;
}

/** The values of the keywords that bound the size of an array or a string. */
function sizeViolation(node: SchemaNode): string | undefined {
  if (Object.hasOwn(node, "minItems") && node["minItems"] !== 0 && node["minItems"] !== 1) {
    return "minItems must be 0 or 1 in cross-provider dialect";
  }
  for (const key of ["minLength", "maxLength"]) {
    const length = node[key];
    if (Object.hasOwn(node, key) && !(Number.isSafeInteger(length) && Number(length) >= 0)) {
      return `${key} must be a whole number of 0 or more`;
    }
  }
  return undefined;
}

/** The characters a `pattern` escapes, and the pattern with an `x` for each escape and character class. */
function readPattern(pattern: string): { readonly escaped: string; readonly groups: string } {
  const escaped = [...pattern.matchAll(/\\(.)/gs)].map((match) => match[1]).join("");
  return { escaped, groups: pattern.replace(/\\./gs, "x").replace(/\[[^\]]*\]?/g, "x") };
}

/** Whether OpenAI's strict mode takes a `pattern` (`spec/v0.3.md` §5.3). */
function isStrictPattern(pattern: unknown): boolean {
  if (typeof pattern !== "string") {
    return false;
  }
  const { escaped, groups } = readPattern(pattern);
  return !/[bBk1-9]/.test(escaped) && !/\(\?<?[=!]/.test(groups);
}

/** Whether OpenAI, Anthropic and Gemini all take a `pattern` (`spec/v0.3.md` §5.2). */
function isDialectPattern(pattern: unknown): boolean {
  if (typeof pattern !== "string" || !isStrictPattern(pattern)) {
    return false;
  }
  const { escaped, groups } = readPattern(pattern);
  return !/[pP]/.test(escaped) && !/\(\?(?!:)/.test(groups);
}

/** Whether a value is a string, number, boolean or `null`, and of one of `types` if there are any. */
function isPlainValue(value: unknown, types: readonly string[]): boolean {
  if (value !== null && typeof value === "object") {
    return false;
  }
  return types.length === 0 || types.some((type) => isOfType(value, type));
}

/** Whether a plain value is of a JSON Schema type. JavaScript's `typeof null` is `"object"`. */
function isOfType(value: unknown, type: string): boolean {
  if (value === null) {
    return type === "null";
  }
  return type === "integer" ? Number.isInteger(value) : typeof value === type;
}

function isPlainEnum(values: unknown, types: readonly string[]): boolean {
  return Array.isArray(values) && values.length > 0 && values.every((value) => isPlainValue(value, types));
}

/** Walks the schemas of `properties`. */
function walkProperties(
  node: SchemaNode,
  path: string,
  defs: ReadonlyMap<string, unknown>,
): void {
  const props = node["properties"];
  if (!isPlainObject(props)) {
    return;
  }
  for (const propName of Object.keys(props).sort(compareCodePoints)) {
    const propPath = childPointer(childPointer(path, "properties"), propName);
    walkDialect(props[propName], propPath, defs);
  }
}

/** Walks the root's `$defs` and `definitions`, in code point order of their names. */
function walkDefinitions(
  root: SchemaNode,
  defs: ReadonlyMap<string, unknown>,
): void {
  for (const container of ["$defs", "definitions"] as const) {
    const map = root[container];
    if (!isPlainObject(map)) {
      continue;
    }
    for (const name of Object.keys(map).sort(compareCodePoints)) {
      walkDialect(map[name], childPointer(childPointer("", container), name), defs);
    }
  }
}

/**
 * Checks a schema meant for several providers against the JSON Schema subset that OpenAI,
 * Anthropic and Gemini all take (`spec/v0.3.md` §5.2). No call runs it.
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

  walkDialect(schema, "", defs);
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
/** A definition name that OpenAI and Anthropic find as a `$ref` writes it. */
const DEFINITION_NAME = /^[A-Za-z0-9._-]+$/;

/** The types a node names, none when it has no `type`; `undefined` for a `type` that is not one. */
function nodeTypes(node: SchemaNode): readonly string[] | undefined {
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
  const types = nodeTypes(node);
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
      isStrictValue(key, value, types, definitions, own),
  );
}

/** Whether OpenAI's strict mode takes the value of a keyword; `level` counts the objects around it. */
function isStrictValue(
  key: string,
  value: unknown,
  types: readonly string[],
  definitions: SchemaNode,
  level: number,
): boolean {
  const strictAt = (at: number) => (node: unknown) => isStrictNode(node, definitions, at);
  switch (key) {
    case "enum":
      return isPlainEnum(value, types);
    case "const":
      return isPlainValue(value, types);
    case "format":
      return typeof value === "string" && ALLOWED_FORMATS.has(value);
    case "pattern":
      return isStrictPattern(value);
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
  return target === "#" || (name !== undefined && DEFINITION_NAME.test(name) && Object.hasOwn(definitions, name));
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
  return walkJson("configuration", () =>
    isStrictNode(schema, isPlainObject(definitions) ? definitions : {}, 0),
  );
}

/** Explicit opt-in tool-coercion helper (`spec/v0.3.md` §5.4). It does not check the schema. */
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
  if (response.finish_reason.kind === "malformed_output") {
    throw new ToolCoercionError({ kind: "malformed_output" });
  }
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

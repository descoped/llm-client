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
  return segment.replace(/~/g, "~0").replace(/\//g, "~1");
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
      const top = stack.pop()!;
      const [node, expanded] = top;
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
      stack.push([node, true]);
      const val = defs.get(node);
      if (val !== undefined) {
        const refs: string[] = [];
        collectRefs(val, refs);
        for (const target of refs) {
          if ((color.get(target) ?? 0) === 1) {
            throw new SchemaDialectError({
              path: node.replace(/^#/, ""),
              reason: `recursive $ref cycle detected at '${target}'`,
            });
          }
          if (defs.has(target) && (color.get(target) ?? 0) === 0) {
            stack.push([target, false]);
          }
        }
      }
    }
  }
}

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

  if (Object.hasOwn(node, "$ref")) {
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

  if (Object.hasOwn(node, "format")) {
    const fmt = node["format"];
    if (typeof fmt !== "string") {
      throw new SchemaDialectError({ path, reason: "format must be a string" });
    }
    if (!ALLOWED_FORMATS.has(fmt)) {
      throw new SchemaDialectError({ path, reason: `unsupported string format '${fmt}'` });
    }
  }

  if (Object.hasOwn(node, "minItems")) {
    const minItems = node["minItems"];
    if (minItems !== 0 && minItems !== 1) {
      throw new SchemaDialectError({
        path,
        reason: "minItems must be 0 or 1 in cross-provider dialect",
      });
    }
  }

  if (Object.hasOwn(node, "type")) {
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

  // `properties` holds schema nodes whatever the node's `type` (or its absence).
  const props = node["properties"];
  if (isPlainObject(props)) {
    const required = new Set<string>();
    const rawReq = node["required"];
    if (Array.isArray(rawReq)) {
      for (const item of rawReq) {
        if (typeof item === "string") {
          required.add(item);
        }
      }
    }
    for (const propName of Object.keys(props).sort(compareCodePoints)) {
      if (!required.has(propName)) {
        counters.optionalCount += 1;
      }
      const propPath = childPointer(childPointer(path, "properties"), propName);
      walkDialect(props[propName], propPath, defs, counters);
    }
  }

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
    for (const container of ["$defs", "definitions"] as const) {
      const map = node[container];
      if (isPlainObject(map)) {
        for (const name of Object.keys(map).sort(compareCodePoints)) {
          const dPath = childPointer(childPointer(path, container), name);
          walkDialect(map[name], dPath, defs, counters);
        }
      }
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

function checkOpenAiStrictNode(node: unknown): boolean {
  if (!isPlainObject(node)) {
    return false;
  }

  const ty = typeof node["type"] === "string" ? node["type"] : undefined;

  for (const key of Object.keys(node)) {
    let allowed = OPENAI_ANY_KEYS.has(key);
    if (!allowed) {
      if (ty === "object") {
        allowed = OPENAI_OBJECT_KEYS.has(key);
      } else if (ty === "array") {
        allowed = OPENAI_ARRAY_KEYS.has(key);
      } else if (ty === "string") {
        allowed = OPENAI_STRING_KEYS.has(key);
      } else if (ty === "number" || ty === "integer") {
        allowed = OPENAI_NUMBER_KEYS.has(key);
      }
    }
    if (!allowed) {
      return false;
    }
  }

  if (Object.hasOwn(node, "format")) {
    const fmt = node["format"];
    if (typeof fmt !== "string" || !OPENAI_STRICT_FORMATS.has(fmt)) {
      return false;
    }
  }

  if (ty === "object") {
    if (node["additionalProperties"] !== false) {
      return false;
    }
    const props = node["properties"];
    if (isPlainObject(props)) {
      const propEntries = Object.entries(props);
      if (propEntries.length > 0) {
        const rawReq = node["required"];
        if (!Array.isArray(rawReq)) {
          return false;
        }
        const req = new Set<string>(rawReq.filter((x): x is string => typeof x === "string"));
        for (const [k, v] of propEntries) {
          if (!req.has(k) || !checkOpenAiStrictNode(v)) {
            return false;
          }
        }
      }
    }
  }

  if (Object.hasOwn(node, "items")) {
    const items = node["items"];
    if (!isPlainObject(items) || !checkOpenAiStrictNode(items)) {
      return false;
    }
  }

  if (Object.hasOwn(node, "anyOf")) {
    const anyOf = node["anyOf"];
    if (!Array.isArray(anyOf) || !anyOf.every(checkOpenAiStrictNode)) {
      return false;
    }
  }

  if (Object.hasOwn(node, "$defs")) {
    const defs = node["$defs"];
    if (!isPlainObject(defs) || !Object.values(defs).every(checkOpenAiStrictNode)) {
      return false;
    }
  }

  return true;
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
      if (firstSeen === undefined) {
        firstSeen = block.name;
      }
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

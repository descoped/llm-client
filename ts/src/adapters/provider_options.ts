// Adds a request's `provider_options` to the body the adapter built (`spec/v0.3.md` §7, Provider options): an
// option adds a field and never replaces one.

import { LlmClientError } from "../error.js";
import { compareCodePoints } from "../routing.js";
import { isPlainObject, readProviderOptions, type JsonObject, type JsonValue } from "../types.js";
import { jsonInString } from "./shared.js";

interface HasOptions {
  readonly provider_options?: JsonObject;
}

/** The JSON body with the options in it. */
export function withOptions(
  body: Record<string, unknown>,
  request: HasOptions,
): Record<string, unknown> {
  return merge(body, checked(request), "");
}

/** The options as the text parts of a `multipart/form-data` body, in order. `taken` are the names it already has. */
export function optionParts(
  request: HasOptions,
  taken: readonly string[],
): ReadonlyArray<readonly [string, string]> {
  const options = Object.entries(checked(request)).sort(([a], [b]) => compareCodePoints(a, b));
  return options.flatMap(([name, value]) => {
    if (name === "" || /["\r\n]/.test(name)) {
      throw LlmClientError.configuration(
        `request.provider_options has the key ${JSON.stringify(name)}, which cannot name a part of a form`,
      );
    }
    if (taken.includes(name)) {
      throw takenByLibrary(name);
    }
    const values: readonly JsonValue[] = Array.isArray(value) ? value : [value];
    return values.map((v) => [name, typeof v === "string" ? v : jsonInString(v)] as const);
  });
}

/** The options of a caller who may have no types. The call decides how the answer is read, hence no `stream`. */
function checked(request: HasOptions): JsonObject {
  const options = readProviderOptions(request, "request") ?? {};
  if (Object.hasOwn(options, "stream")) {
    throw LlmClientError.configuration(
      "request.provider_options must not hold stream: the call decides whether it streams",
    );
  }
  return options;
}

function merge(
  body: Record<string, unknown>,
  options: JsonObject,
  path: string,
): Record<string, unknown> {
  const merged = new Map(Object.entries(body));
  for (const [key, option] of Object.entries(options)) {
    const found = merged.get(key);
    if (!merged.has(key)) {
      merged.set(key, option);
    } else if (isPlainObject(found) && isPlainObject(option)) {
      merged.set(key, merge(found, option as JsonObject, `${path}${key}.`));
    } else {
      throw takenByLibrary(`${path}${key}`);
    }
  }
  return Object.fromEntries(merged);
}

function takenByLibrary(key: string): LlmClientError {
  return LlmClientError.configuration(
    `request.provider_options holds ${key}, which the request already sets`,
  );
}

// The body of a call that may upload files (`spec/v0.1.md` §7.3, §7.4): JSON, or `multipart/form-data`.

import { randomBytes } from "node:crypto";
import type { JsonObject } from "../types.js";
import { optionParts, withOptions } from "./provider_options.js";
import { jsonBody, requireWellFormed } from "./shared.js";

export interface CallBody {
  readonly contentType: string;
  readonly body: string | Buffer;
}

export interface FilePart {
  readonly name: string;
  readonly filename: string;
  readonly mediaType: string;
  readonly bytes: Buffer;
}

interface HasOptions {
  readonly provider_options?: JsonObject;
}

export function jsonCallBody(body: Record<string, unknown>, request: HasOptions): CallBody {
  return { contentType: "application/json", body: jsonBody(withOptions(body, request)) };
}

/** A form (RFC 7578): the text parts, then the provider options, then the files. */
export function formCallBody(
  fields: ReadonlyArray<readonly [string, string]>,
  files: readonly FilePart[],
  request: HasOptions,
): CallBody {
  const taken = [...fields.map(([name]) => name), ...files.map(({ name }) => name)];
  const boundary = randomBytes(32).toString("hex");
  const part = (name: string, rest: string): Buffer =>
    Buffer.from(
      requireWellFormed(
        `--${boundary}\r\nContent-Disposition: form-data; name="${name}"${rest}\r\n`,
      ),
    );
  return {
    contentType: `multipart/form-data; boundary=${boundary}`,
    body: Buffer.concat([
      ...[...fields, ...optionParts(request, taken)].map(([name, value]) =>
        part(name, `\r\n\r\n${value}`),
      ),
      ...files.flatMap(({ name, filename, mediaType, bytes }) => [
        part(name, `; filename="${filename}"\r\nContent-Type: ${mediaType}\r\n`),
        bytes,
        Buffer.from("\r\n"),
      ]),
      Buffer.from(`--${boundary}--\r\n`),
    ]),
  };
}

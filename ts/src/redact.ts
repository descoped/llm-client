// Keeps the secrets a call sent out of its errors, when the vendor repeats them (`spec/v0.3.md` §2.6).

import { copySecretBytes, type ProviderCredential } from "./credential.js";
import { LlmClientError, type LlmProviderError } from "./error.js";
import { assertNever } from "./exhaustive.js";

interface Secret {
  /** Printable ASCII, so each byte is one UTF-16 code unit of a text that holds the secret. */
  readonly bytes: Uint8Array;
  readonly redacted: string;
}

/**
 * One call's own copies of the secrets it sends, each with the text that replaces it. The credentials may be
 * closed while the call or its stream is in flight; whoever ends the call wipes the copies.
 */
export class Secrets {
  #secrets: readonly Secret[];

  constructor(credentials: Iterable<ProviderCredential>) {
    const secrets: Secret[] = [];
    for (const credential of credentials) {
      const bytes = copySecretBytes(credential);
      if (bytes !== undefined) {
        secrets.push({ bytes, redacted: credential.redactedString() });
      }
    }
    // The longer first, so that a secret that holds another is replaced whole.
    this.#secrets = secrets.toSorted((a, b) => b.bytes.length - a.bytes.length);
  }

  /** `error` without any of the secrets in its text: itself when it has none, else a new error. */
  clean(error: LlmClientError): LlmClientError {
    const cleaned = this.#cleanError(error.error);
    return cleaned === error.error ? error : new LlmClientError(cleaned);
  }

  /** Overwrites the copies with zeros; the call has ended and has no more errors to clean. */
  wipe(): void {
    for (const { bytes } of this.#secrets) {
      bytes.fill(0);
    }
    this.#secrets = [];
  }

  #cleanError(error: LlmProviderError): LlmProviderError {
    switch (error.kind) {
      case "configuration":
      case "status": {
        const message = this.#redact(error.message);
        return message === error.message ? error : { ...error, message };
      }
      case "rate_limited": {
        const message = error.message === undefined ? undefined : this.#redact(error.message);
        return message === undefined || message === error.message ? error : { ...error, message };
      }
      case "transient":
      case "parse":
      case "http":
      case "internal": {
        const detail = this.#redact(error.detail);
        return detail === error.detail ? error : { ...error, detail };
      }
      // No text of the vendor's: a model the caller named, or a closed value.
      case "cancelled":
      case "capability_unsupported":
      case "context_exceeded":
      case "upstream_timeout":
        return error;
      case "filtered": {
        if (error.reason.kind !== "other") {
          return error;
        }
        const reason = this.#redact(error.reason.reason);
        return reason === error.reason.reason ? error : { ...error, reason: { kind: "other", reason } };
      }
      default:
        return assertNever(error, "unhandled LlmProviderError");
    }
  }

  /** `text` with every secret in it replaced. One pass from the left, so a replacement is never itself searched. */
  #redact(text: string): string {
    let out = "";
    let kept = 0;
    let at = 0;
    while (at < text.length) {
      const found = this.#secrets.find(({ bytes }) => startsWithAt(text, at, bytes));
      if (found === undefined) {
        at += 1;
      } else {
        out += text.slice(kept, at) + found.redacted;
        at += found.bytes.length;
        kept = at;
      }
    }
    return kept === 0 ? text : out + text.slice(kept);
  }
}

/** Whether `text` holds `bytes` at `at`; compared unit by unit, so that no string of the secret is made. */
function startsWithAt(text: string, at: number, bytes: Uint8Array): boolean {
  // Past the end of the text `codePointAt` gives `undefined`, which equals no byte.
  return bytes.every((byte, i) => text.codePointAt(at + i) === byte);
}

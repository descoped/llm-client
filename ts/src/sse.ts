import { LlmClientError } from "./error.js";
import { assertNever } from "./exhaustive.js";

/**
 * Caps one line in UTF-8 bytes, its terminator excluded; as large as an event, because vendors send
 * a whole event as one `data:` line (spec §3).
 */
export const MAX_SSE_LINE_BYTES = 33_554_432;

/**
 * Caps one event's data (its `data:` values joined with `\n`) in UTF-8 bytes; equal to the unary
 * body cap so a stream accepts every response that `dispatch` accepts (spec §3).
 */
export const MAX_SSE_EVENT_BYTES = 33_554_432;

export interface SseEvent {
  readonly event?: string;
  readonly data: string;
}

export type SseParseError =
  | { readonly kind: "line_too_long" }
  | { readonly kind: "event_too_large" };

function formatSseParseError(error: SseParseError): string {
  switch (error.kind) {
    case "line_too_long":
      return "SSE line exceeded maximum length of 33,554,432 bytes";
    case "event_too_large":
      return "SSE event data exceeded maximum size of 33,554,432 bytes";
    default:
      return assertNever(error, "unhandled SseParseError");
  }
}

export class SseParserError extends Error {
  readonly error: SseParseError;

  constructor(error: SseParseError) {
    super(formatSseParseError(error));
    this.name = "SseParserError";
    this.error = error;
  }

  toLlmClientError(): LlmClientError {
    return LlmClientError.parse(this.message);
  }
}

const utf8Decoder = new TextDecoder("utf-8", { fatal: false, ignoreBOM: true });

/** Incremental bounded WHATWG-subset SSE parser (`spec/v0.1.md` §3). */
export class SseParser {
  #lineChunks: Uint8Array[] = [];
  #lineLen = 0;
  #lastByte = -1;
  #started = false;
  #event: string | undefined;
  #dataLines: string[] = [];
  /** UTF-8 bytes of `#dataLines` joined with `\n`. */
  #dataBytes = 0;

  /**
   * Feed raw bytes and return any completed `SseEvent`s.
   *
   * `MAX_SSE_LINE_BYTES` caps content bytes excluding the trailing `\r\n` or `\n` terminator.
   */
  pushBytes(bytes: Uint8Array): SseEvent[] {
    const events: SseEvent[] = [];
    let segStart = 0;

    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i]!;
      if (b === 0x0a) {
        // Append bytes[segStart..i] to current line buffer
        if (i > segStart) {
          this.#appendSlice(bytes.subarray(segStart, i));
        }
        segStart = i + 1;

        const line = this.#takeLine();
        const ev = this.#processLine(line);
        if (ev !== undefined) {
          events.push(ev);
        }
      } else {
        const nextLen = this.#lineLen + (i - segStart) + 1;
        // Allow one extra byte while it could still be the `\r` of a `\r\n` terminator.
        const overLimit =
          nextLen > MAX_SSE_LINE_BYTES + 1 || (nextLen === MAX_SSE_LINE_BYTES + 1 && b !== 0x0d);
        if (overLimit) {
          throw new SseParserError({ kind: "line_too_long" });
        }
      }
    }

    if (segStart < bytes.length) {
      this.#appendSlice(bytes.subarray(segStart));
    }

    return events;
  }

  /** Flush any buffered line and unterminated event at EOF. */
  finish(): SseEvent[] {
    const events: SseEvent[] = [];
    if (this.#lineLen > 0) {
      const line = this.#takeLine();
      const ev = this.#processLine(line);
      if (ev !== undefined) {
        events.push(ev);
      }
    }
    const ev = this.#flushEvent();
    if (ev !== undefined) {
      events.push(ev);
    }
    return events;
  }

  #appendSlice(slice: Uint8Array): void {
    if (slice.length === 0) {
      return;
    }
    // Copy so caller buffer mutation cannot corrupt buffered bytes.
    this.#lineChunks.push(slice.slice());
    this.#lineLen += slice.length;
    this.#lastByte = slice[slice.length - 1]!;
  }

  #takeLine(): string {
    let effectiveLen = this.#lineLen;
    const stripCr = effectiveLen > 0 && this.#lastByte === 0x0d;
    if (stripCr) {
      effectiveLen -= 1;
    }
    if (effectiveLen > MAX_SSE_LINE_BYTES) {
      this.#lineChunks = [];
      this.#lineLen = 0;
      this.#lastByte = -1;
      throw new SseParserError({ kind: "line_too_long" });
    }

    if (effectiveLen === 0) {
      this.#lineChunks = [];
      this.#lineLen = 0;
      this.#lastByte = -1;
      return "";
    }

    let combined: Uint8Array;
    if (this.#lineChunks.length === 1) {
      const only = this.#lineChunks[0]!;
      combined = stripCr ? only.subarray(0, only.length - 1) : only;
    } else {
      combined = new Uint8Array(effectiveLen);
      let offset = 0;
      for (const ch of this.#lineChunks) {
        const remaining = effectiveLen - offset;
        if (remaining <= 0) {
          break;
        }
        const take = Math.min(ch.length, remaining);
        combined.set(ch.subarray(0, take), offset);
        offset += take;
      }
    }

    this.#lineChunks = [];
    this.#lineLen = 0;
    this.#lastByte = -1;
    return utf8Decoder.decode(combined);
  }

  #processLine(rawLine: string): SseEvent | undefined {
    // A byte order mark is discarded at the very start of the stream, nowhere else (WHATWG).
    let line = rawLine;
    if (!this.#started) {
      this.#started = true;
      line = line.startsWith("\uFEFF") ? line.slice(1) : line;
    }
    if (line.length === 0) {
      return this.#flushEvent();
    }
    if (line.startsWith(":")) {
      return undefined;
    }
    const colonIdx = line.indexOf(":");
    let field: string;
    let rawVal: string;
    if (colonIdx === -1) {
      field = line;
      rawVal = "";
    } else {
      field = line.slice(0, colonIdx);
      const after = line.slice(colonIdx + 1);
      rawVal = after.startsWith(" ") ? after.slice(1) : after;
    }
    if (field === "data") {
      this.#dataBytes += (this.#dataLines.length > 0 ? 1 : 0) + Buffer.byteLength(rawVal, "utf8");
      if (this.#dataBytes > MAX_SSE_EVENT_BYTES) {
        throw new SseParserError({ kind: "event_too_large" });
      }
      this.#dataLines.push(rawVal);
    } else if (field === "event") {
      this.#event = rawVal;
    }
    return undefined;
  }

  #flushEvent(): SseEvent | undefined {
    if (this.#dataLines.length === 0 && this.#event === undefined) {
      return undefined;
    }
    const data = this.#dataLines.join("\n");
    this.#dataLines = [];
    this.#dataBytes = 0;
    const event = this.#event;
    this.#event = undefined;
    return event !== undefined ? { event, data } : { data };
  }
}

import { isThenable } from "./observer.js";

/** The [W3C Trace Context](https://www.w3.org/TR/trace-context/) headers of one HTTP attempt (`spec/v0.3.md` §6.7). */
export interface TraceContext {
  readonly traceparent: string;
  readonly tracestate?: string;
}

/** Version, trace id, parent id and flags; the version is not `ff`, and neither id is all zeros. */
const TRACEPARENT = /^(?!ff)[0-9a-f]{2}-(?!0+-)[0-9a-f]{32}-(?!0+-)[0-9a-f]{16}-[0-9a-f]{2}$/;
/** Printable ASCII, with no space at either end. */
const TRACESTATE = /^(?! )[ -~]+(?<! )$/;

/**
 * The headers of the trace context `source` gives, those whose values pass their check. A `source` that throws, or
 * returns a promise or any other value, gives none, and the call goes on.
 */
export function traceHeaders(source: () => unknown): Record<string, string> {
  try {
    const given = source();
    if (isThenable(given)) {
      // Not an answer: the callback is synchronous. Its rejection must not go unhandled.
      Promise.resolve(given).catch(() => {});
      return {};
    }
    const { traceparent, tracestate } = (given ?? {}) as Partial<Record<keyof TraceContext, unknown>>;
    if (typeof traceparent !== "string" || !TRACEPARENT.test(traceparent)) {
      return {};
    }
    return typeof tracestate === "string" && TRACESTATE.test(tracestate)
      ? { traceparent, tracestate }
      : { traceparent };
  } catch {
    return {};
  }
}

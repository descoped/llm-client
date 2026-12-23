package llmclient

import (
	"context"
	"net/http"
	"strings"
)

// TraceContext is the W3C Trace Context (https://www.w3.org/TR/trace-context/) of one HTTP attempt, as
// ClientOptions.TraceContext gives it (spec §6.7).
type TraceContext struct {
	// Traceparent is sent when it has the form version-trace_id-parent_id-flags in lower-case hexadecimal digits.
	Traceparent string
	// Tracestate is sent next to a valid Traceparent; empty means none.
	Tracestate string
}

// addTraceContext asks the caller's callback for the trace context of the attempt that is about to be sent and
// adds the headers whose values pass their check. A callback that panics adds none. The callback runs on the
// caller's goroutine with no lock held, so it may close the provider or cancel the call: nothing is sent then, and
// the error says why.
func (e *httpEgress) addTraceContext(ctx context.Context, req *http.Request) *LlmProviderError {
	if e.options.TraceContext == nil {
		return nil
	}
	var given *TraceContext
	contain(func() { given = e.options.TraceContext(callerContext(ctx)) })
	if err := e.ended(ctx); err != nil {
		return err
	}
	if given == nil || !isTraceparent(given.Traceparent) {
		return nil
	}
	req.Header.Set("Traceparent", given.Traceparent)
	if isTracestate(given.Tracestate) {
		req.Header.Set("Tracestate", given.Tracestate)
	}
	return nil
}

func isTraceparent(value string) bool {
	parts := strings.Split(value, "-")
	if len(parts) != 4 {
		return false
	}
	version, traceID, parentID, flags := parts[0], parts[1], parts[2], parts[3]
	return isLowerHex(version, 2) && version != "ff" &&
		isLowerHex(traceID, 32) && strings.Trim(traceID, "0") != "" &&
		isLowerHex(parentID, 16) && strings.Trim(parentID, "0") != "" &&
		isLowerHex(flags, 2)
}

// isLowerHex reports whether value is length lower-case hexadecimal digits.
func isLowerHex(value string, length int) bool {
	return len(value) == length && strings.Trim(value, "0123456789abcdef") == ""
}

// isTracestate reports whether value is printable ASCII, not blank, with no space at either end.
func isTracestate(value string) bool {
	return value != "" && value == strings.TrimSpace(value) && isPrintableASCIILine(value)
}

package io.descoped.llm.client.internal.egress;

import io.descoped.llm.client.TraceContext;
import java.net.http.HttpRequest;
import java.util.regex.Pattern;

/** The headers of a {@link TraceContext} ({@code spec/v0.3.md} §6.7). */
final class TraceHeaders {
    private static final Pattern TRACEPARENT =
            Pattern.compile(
                    "(?!ff)[0-9a-f]{2}-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-[0-9a-f]{2}");

    private TraceHeaders() {}

    /** Adds the headers whose values pass their check; {@code request} itself when none does. */
    static HttpRequest add(HttpRequest request, TraceContext context) {
        if (!TRACEPARENT.matcher(context.traceparent()).matches()) {
            return request;
        }
        HttpRequest.Builder traced =
                HttpRequest.newBuilder(request, (_, _) -> true)
                        .setHeader("traceparent", context.traceparent());
        String state = context.tracestate();
        if (state != null && isTracestate(state)) {
            traced.setHeader("tracestate", state);
        }
        return traced.build();
    }

    private static boolean isTracestate(String value) {
        return !value.isEmpty()
                && !value.startsWith(" ")
                && !value.endsWith(" ")
                && value.chars().allMatch(c -> c >= 0x20 && c < 0x7f);
    }
}

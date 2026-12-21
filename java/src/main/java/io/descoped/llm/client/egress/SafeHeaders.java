package io.descoped.llm.client.egress;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Extracts only the safe diagnostic header allowlist ({@code spec/v0.1.md} §6.3), omitting
 * all credential and cookie headers.
 */
public final class SafeHeaders {
    private SafeHeaders() {}

    /**
     * Captures safe diagnostic headers from a multi-value header map. A header sent more than once
     * is reported once, its values joined with {@code ", "} in the order received.
     *
     * @param headers raw header map
     * @return sorted unmodifiable map of lowercase safe header names to ASCII-safe values
     */
    public static Map<String, String> capture(Map<String, List<String>> headers) {
        Objects.requireNonNull(headers, "headers");
        TreeMap<String, List<String>> grouped = new TreeMap<>();
        for (Map.Entry<String, List<String>> entry : headers.entrySet()) {
            String lower = entry.getKey().toLowerCase(Locale.ROOT);
            List<String> values = entry.getValue();
            if (isAllowed(lower) && values != null && !values.isEmpty()) {
                grouped.computeIfAbsent(lower, k -> new ArrayList<>()).addAll(values);
            }
        }
        TreeMap<String, String> safe = new TreeMap<>();
        for (Map.Entry<String, List<String>> entry : grouped.entrySet()) {
            String joined = String.join(", ", entry.getValue());
            safe.put(entry.getKey(), isVisibleAscii(joined) ? joined : "<non-ascii>");
        }
        return Collections.unmodifiableMap(safe);
    }

    private static boolean isAllowed(String lowerName) {
        return lowerName.equals("retry-after")
                || lowerName.equals("retry-after-ms")
                || lowerName.equals("request-id")
                || lowerName.equals("anthropic-request-id")
                || lowerName.equals("x-request-id")
                || lowerName.equals("x-typesafe-request-id")
                || lowerName.startsWith("x-ratelimit")
                || lowerName.startsWith("anthropic-ratelimit");
    }

    /** Visible ASCII ({@code 0x20..0x7E}) and HTAB only: the rule of {@code spec/v0.1.md} §6.3. */
    private static boolean isVisibleAscii(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if ((c < 0x20 && c != '\t') || c > 0x7e) {
                return false;
            }
        }
        return true;
    }
}

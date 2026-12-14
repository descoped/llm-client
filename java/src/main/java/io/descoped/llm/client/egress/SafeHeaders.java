package io.descoped.llm.client.egress;

import java.net.http.HttpHeaders;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * Extracts only the 6-item safe diagnostic header allowlist ({@code spec/v0.1.md} §6.3), omitting
 * all credential and cookie headers.
 */
public final class SafeHeaders {
    private SafeHeaders() {}

    /**
     * Captures safe diagnostic headers from an {@link HttpHeaders} instance.
     *
     * @param headers HTTP response headers
     * @return sorted unmodifiable map of lowercase safe header names to ASCII-safe values
     */
    public static Map<String, String> capture(HttpHeaders headers) {
        Objects.requireNonNull(headers, "headers");
        return capture(headers.map());
    }

    /**
     * Captures safe diagnostic headers from a multi-value header map.
     *
     * @param headers raw header map
     * @return sorted unmodifiable map of lowercase safe header names to ASCII-safe values
     */
    public static Map<String, String> capture(Map<String, List<String>> headers) {
        Objects.requireNonNull(headers, "headers");
        TreeMap<String, String> safe = new TreeMap<>();
        for (Map.Entry<String, List<String>> entry : headers.entrySet()) {
            String lower = entry.getKey().toLowerCase(Locale.ROOT);
            if (isAllowed(lower)) {
                List<String> values = entry.getValue();
                if (values != null && !values.isEmpty()) {
                    String raw = values.getLast();
                    safe.put(lower, isPrintableAscii(raw) ? raw : "<non-ascii>");
                }
            }
        }
        return Collections.unmodifiableMap(safe);
    }

    private static boolean isAllowed(String lowerName) {
        return lowerName.equals("retry-after")
                || lowerName.equals("request-id")
                || lowerName.equals("anthropic-request-id")
                || lowerName.equals("x-request-id")
                || lowerName.startsWith("x-ratelimit")
                || lowerName.startsWith("anthropic-ratelimit");
    }

    private static boolean isPrintableAscii(String s) {
        if (s == null) {
            return true;
        }
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c < 0x20 || c > 0x7e) {
                return false;
            }
        }
        return true;
    }
}

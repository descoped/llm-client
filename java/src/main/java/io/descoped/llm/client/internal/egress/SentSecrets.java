package io.descoped.llm.client.internal.egress;

import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.error.LlmProviderError;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.NavigableMap;
import java.util.TreeMap;

/**
 * A call's own copy of every secret it sent, to keep them out of its errors when the vendor repeats
 * them ({@code spec/v0.3.md} §2.6). The provider or an MCP server's credential may be closed while
 * the call is in flight; the copy lasts until the call or its stream ends, which closes it.
 */
public final class SentSecrets implements AutoCloseable {
    private final List<SentSecret> longestFirst;
    private boolean closed;

    /**
     * Takes over {@code secrets}: closing this closes each of them.
     *
     * @param secrets the secrets the call sends
     */
    public SentSecrets(List<SentSecret> secrets) {
        this.longestFirst =
                secrets.stream()
                        .sorted(Comparator.comparingInt(SentSecret::length).reversed())
                        .toList();
    }

    /**
     * {@code error} without any of the secrets in its text. Once closed there is nothing left to
     * compare with: only a stream its caller closed while another thread read it gets here then, and
     * that read ends as {@code cancelled}.
     *
     * @param error the error as it was classified, from the vendor's own text
     * @return the error the limiter, the retry policy and the caller may see
     */
    public synchronized LlmProviderError clean(LlmProviderError error) {
        if (closed) {
            return new LlmProviderError.Cancelled();
        }
        return switch (error) {
            case LlmProviderError.Configuration(var message) ->
                    new LlmProviderError.Configuration(redact(message));
            case LlmProviderError.Transient(var status, var detail) ->
                    new LlmProviderError.Transient(status, redact(detail));
            case LlmProviderError.Status(var status, var message) ->
                    new LlmProviderError.Status(status, redact(message));
            case LlmProviderError.RateLimited(var reason, var seconds, var message) ->
                    message == null
                            ? error
                            : new LlmProviderError.RateLimited(reason, seconds, redact(message));
            case LlmProviderError.Parse(var detail) -> new LlmProviderError.Parse(redact(detail));
            case LlmProviderError.Http(var detail) -> new LlmProviderError.Http(redact(detail));
            case LlmProviderError.Internal(var detail) ->
                    new LlmProviderError.Internal(redact(detail));
            case LlmProviderError.Filtered(SafetyCategory.Other(var reason)) ->
                    new LlmProviderError.Filtered(new SafetyCategory.Other(redact(reason)));
            // No text of the vendor's: a model the caller named, or a closed value.
            case LlmProviderError.Cancelled _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.UpstreamTimeout _ ->
                    error;
        };
    }

    /**
     * {@code text} with every secret in it replaced, where two start at one place the longer. One
     * pass from the left, so a replacement is never itself searched.
     */
    private String redact(String text) {
        NavigableMap<Integer, SentSecret> found = new TreeMap<>();
        for (SentSecret secret : longestFirst) {
            for (int start : secret.withBytes(bytes -> occurrences(text, bytes))) {
                found.putIfAbsent(start, secret);
            }
        }
        if (found.isEmpty()) {
            return text;
        }
        StringBuilder out = new StringBuilder(text.length());
        int end = 0;
        for (Map.Entry<Integer, SentSecret> entry : found.entrySet()) {
            int start = entry.getKey();
            // One that starts inside the secret before it is gone with that one.
            if (start >= end) {
                out.append(text, end, start).append(entry.getValue().redacted());
                end = start + entry.getValue().length();
            }
        }
        return out.append(text, end, text.length()).toString();
    }

    private static List<Integer> occurrences(String text, byte[] secret) {
        List<Integer> starts = new ArrayList<>();
        for (int start = 0; start <= text.length() - secret.length; start++) {
            if (matches(text, start, secret)) {
                starts.add(start);
            }
        }
        return starts;
    }

    private static boolean matches(String text, int start, byte[] secret) {
        for (int i = 0; i < secret.length; i++) {
            // A secret is printable ASCII, so a byte is a character.
            if (text.charAt(start + i) != secret[i]) {
                return false;
            }
        }
        return true;
    }

    /** Wipes the copies. */
    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            longestFirst.forEach(SentSecret::close);
        }
    }

    @Override
    public String toString() {
        return "<redacted>";
    }
}

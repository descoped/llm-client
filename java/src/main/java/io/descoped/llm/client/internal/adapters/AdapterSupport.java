package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.Role;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.Optional;

/** Shared internal utilities for wire protocol adapters. */
public final class AdapterSupport {
    private AdapterSupport() {}

    /** Scoped outbound auth header applier backed by provider-owned guarded off-heap secret memory. */
    public interface AuthHeaderApplier extends AutoCloseable {
        /**
         * Applies authentication header(s) to an outbound HTTP request builder.
         *
         * @param builder request builder
         */
        void apply(HttpRequest.Builder builder);

        /** Wipes and releases any provider-owned guarded secret memory held by this applier. */
        @Override
        default void close() {}

        /** No-op applier for authless loopback profiles. */
        AuthHeaderApplier NONE =
                new AuthHeaderApplier() {
                    @Override
                    public void apply(HttpRequest.Builder builder) {}
                };
    }

    /**
     * Extracts at most one text-only {@link Role#SYSTEM} message ({@code spec/v0.1.md} §7).
     *
     * @param messages conversation messages
     * @return optional concatenated system text
     */
    public static Optional<String> extractSingleSystemText(List<Message> messages) {
        String found = null;
        for (Message msg : messages) {
            if (msg.role() != Role.SYSTEM) {
                continue;
            }
            if (found != null) {
                throw new LlmProviderError.Internal("at most one system message is allowed")
                        .toException();
            }
            StringBuilder buf = new StringBuilder();
            for (ContentBlock block : msg.content()) {
                switch (block) {
                    case ContentBlock.Text(var text) -> buf.append(text);
                    case ContentBlock.ToolUse _,
                            ContentBlock.ToolResult _,
                            ContentBlock.Thinking _,
                            ContentBlock.RedactedThinking _ ->
                            throw new LlmProviderError.Internal(
                                            "system message may contain only text content blocks")
                                    .toException();
                }
            }
            found = buf.toString();
        }
        return Optional.ofNullable(found);
    }

    /**
     * Percent-encodes a single URL path segment per RFC 3986 unreserved characters so
     * caller-controlled model/deployment names cannot inject path traversal or query delimiters.
     *
     * @param segment raw path segment
     * @return encoded segment
     */
    public static String encodePathSegment(String segment) {
        if (".".equals(segment)) {
            return "%2E";
        }
        if ("..".equals(segment)) {
            return "%2E%2E";
        }
        byte[] bytes = segment.getBytes(StandardCharsets.UTF_8);
        StringBuilder out = new StringBuilder(bytes.length);
        for (byte b : bytes) {
            int u = b & 0xFF;
            if ((u >= 'a' && u <= 'z')
                    || (u >= 'A' && u <= 'Z')
                    || (u >= '0' && u <= '9')
                    || u == '-'
                    || u == '.'
                    || u == '_'
                    || u == '~') {
                out.append((char) u);
            } else {
                out.append(String.format("%%%02X", u));
            }
        }
        return out.toString();
    }

    /**
     * Percent-encodes a URL query parameter value.
     *
     * @param value raw query value
     * @return encoded value
     */
    public static String encodeQueryParam(String value) {
        return encodePathSegment(value);
    }

    /**
     * Result of parsing an OpenAI-family error body: either a specific {@link LlmProviderError}
     * (e.g. {@code context_exceeded}) or a formatted fallback message string.
     *
     * @param classified optional specific provider error
     * @param fallbackMessage fallback diagnostic message when {@code classified} is null
     */
    public record OpenAiErrorParse(LlmProviderError classified, String fallbackMessage) {}

    /**
     * Classifies OpenAI-family {@code { error: { code, type, message } }} error bodies.
     *
     * @param status HTTP status code
     * @param body raw response body bytes
     * @param model requested model ID
     * @return parsed error outcome
     */
    public static OpenAiErrorParse parseOpenAiError(int status, byte[] body, String model) {
        String raw = new String(body, StandardCharsets.UTF_8);
        JsonValue parsed;
        try {
            parsed = JsonCodec.parse(raw);
        } catch (IllegalArgumentException ex) {
            return new OpenAiErrorParse(null, raw);
        }
        Optional<JsonValue.JsonObject> errObj =
                parsed.asObject().flatMap(o -> o.getObject("error"));
        String code = errObj.flatMap(o -> o.getString("code")).orElse(null);
        String type = errObj.flatMap(o -> o.getString("type")).orElse(null);
        String message = errObj.flatMap(o -> o.getString("message")).orElse(raw);

        if (status == 400) {
            String lower = message.toLowerCase(Locale.ROOT);
            boolean isOverflow =
                    "context_length_exceeded".equals(code)
                            || "exceed_context_size_error".equals(type)
                            || (code == null
                                    && type == null
                                    && (lower.contains("exceeds the available context size")
                                            || lower.contains("maximum context length")
                                            || lower.contains("context window")
                                            || lower.contains("n_ctx")));
            if (isOverflow) {
                return new OpenAiErrorParse(LlmProviderError.ContextExceeded.of(model), null);
            }
        }

        String formatted = (code != null && !code.isEmpty()) ? code + ": " + message : message;
        return new OpenAiErrorParse(null, formatted);
    }
}

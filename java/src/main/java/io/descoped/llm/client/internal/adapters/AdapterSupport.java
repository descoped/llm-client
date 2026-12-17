package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Role;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;

/** Shared internal utilities for wire protocol adapters. */
public final class AdapterSupport {
    private AdapterSupport() {}

    /** Scoped outbound auth header applier backed by the provider-owned secret copy (heap by default, guarded native memory when opted in). */
    public interface AuthHeaderApplier extends AutoCloseable {
        /**
         * Applies authentication header(s) to an outbound HTTP request builder.
         *
         * @param builder request builder
         */
        void apply(HttpRequest.Builder builder);

        /** Wipes and releases the provider-owned secret memory held by this applier. */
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
     * The largest token count a vendor body can carry exactly in every language: 2^53 - 1, the
     * I-JSON interoperable range (RFC 7493 §2.2).
     */
    static final long MAX_TOKEN_COUNT = (1L << 53) - 1;

    /**
     * Reads a vendor token count: a non-negative integer up to {@link #MAX_TOKEN_COUNT}, or empty
     * when the value is negative, fractional, larger or not a number, which counts as unreported
     * ({@code spec/v0.1.md} §7).
     *
     * @param usage vendor usage object
     * @param key count field
     * @return the count, or empty when unreported
     */
    public static Optional<Long> tokenCount(JsonValue.JsonObject usage, String key) {
        return usage.getLong(key).filter(n -> n >= 0L && n <= MAX_TOKEN_COUNT);
    }

    /**
     * Totals vendor token counts, at most {@link #MAX_TOKEN_COUNT} ({@code spec/v0.1.md} §7).
     *
     * @param counts counts read with {@link #tokenCount}
     * @return the total
     */
    static long sumTokenCounts(long... counts) {
        long sum = 0L;
        for (long n : counts) {
            sum = Math.min(sum + n, MAX_TOKEN_COUNT);
        }
        return sum;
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
        // An empty code or type counts as absent (spec §7).
        String code =
                errObj.flatMap(o -> o.getString("code")).filter(s -> !s.isEmpty()).orElse(null);
        String type =
                errObj.flatMap(o -> o.getString("type")).filter(s -> !s.isEmpty()).orElse(null);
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

    /**
     * Parses an OpenAI-family {@code { data: [{ id, ... }] }} models list response
     * ({@code spec/v0.1.md} §7.1).
     *
     * @param provider provider supplying {@link LlmProvider#capabilitiesFor(String)}
     * @param rawBody raw JSON response bytes
     * @param includeOpenRouterFields whether to project OpenRouter {@code name} and
     *     {@code context_length} fields
     * @return immutable list of discovered models preserving wire order
     */
    public static List<ModelInfo> parseOpenAiModelsList(
            LlmProvider provider, byte[] rawBody, boolean includeOpenRouterFields) {
        JsonValue parsed;
        try {
            parsed = JsonCodec.parse(rawBody);
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Parse("invalid models list JSON: " + ex.getMessage())
                    .toException();
        }
        JsonValue.JsonObject root =
                parsed.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "models list response must be a JSON object")
                                                .toException());
        JsonValue.JsonArray data =
                root.getArray("data")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "models list response missing 'data' array")
                                                .toException());
        List<ModelInfo> models = new ArrayList<>(data.size());
        for (JsonValue item : data.elements()) {
            JsonValue.JsonObject obj =
                    item.asObject()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "models list entry must be an object")
                                                    .toException());
            String id =
                    obj.getString("id")
                            .filter(s -> !s.isEmpty())
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "models list entry missing non-empty 'id'")
                                                    .toException());
            String displayName = null;
            Long contextWindow = null;
            if (includeOpenRouterFields) {
                displayName = obj.getString("name").filter(s -> !s.isEmpty()).orElse(null);
                contextWindow = obj.getLong("context_length").filter(v -> v >= 0L).orElse(null);
            }
            models.add(
                    new ModelInfo(
                            id,
                            displayName,
                            contextWindow,
                            null,
                            provider.capabilitiesFor(id)));
        }
        return List.copyOf(models);
    }
}

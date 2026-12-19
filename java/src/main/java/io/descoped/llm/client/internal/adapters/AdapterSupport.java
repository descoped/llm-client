package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.ReasoningEffort;
import io.descoped.llm.client.Role;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/** Shared internal utilities for wire protocol adapters. */
public final class AdapterSupport {
    /** The OpenAI-family {@code error.code} values that mean the account's quota is spent. */
    private static final Set<String> OPENAI_QUOTA_CODES =
            Set.of(
                    "insufficient_quota",
                    "credit_balance_exhausted",
                    "project_spend_limit_exceeded",
                    "organization_spend_limit_exceeded",
                    "api_key_spend_limit_exceeded",
                    "organization_usage_limit_exceeded");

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
     * Writes JSON that goes into a string value of a vendor's wire (spec §7, "JSON inside a
     * string"): no whitespace, object keys sorted by code point at every level ({@link
     * String#compareTo} orders by UTF-16 unit instead), every character other than the quote, the
     * backslash and U+0000 to U+001F as itself, and a control character as {@code \b}, {@code \f},
     * {@code \n}, {@code \r}, {@code \t} or a six-character escape with lowercase hex. Numbers keep
     * the codec's form.
     *
     * @param value the JSON value
     * @return its text
     */
    public static String jsonInString(JsonValue value) {
        StringBuilder out = new StringBuilder();
        writeInString(value, out);
        return out.toString();
    }

    private static void writeInString(JsonValue value, StringBuilder out) {
        switch (value) {
            case JsonValue.JsonNull _ -> out.append("null");
            case JsonValue.JsonBool(var b) -> out.append(b);
            case JsonValue.JsonNumber n -> out.append(JsonCodec.stringify(n));
            case JsonValue.JsonString(var s) -> writeStringInString(s, out);
            case JsonValue.JsonArray(var elements) -> {
                out.append('[');
                for (int i = 0; i < elements.size(); i++) {
                    if (i > 0) {
                        out.append(',');
                    }
                    writeInString(elements.get(i), out);
                }
                out.append(']');
            }
            case JsonValue.JsonObject(var fields) -> {
                List<String> keys = new ArrayList<>(fields.keySet());
                keys.sort(AdapterSupport::compareCodePoints);
                out.append('{');
                for (int i = 0; i < keys.size(); i++) {
                    if (i > 0) {
                        out.append(',');
                    }
                    writeStringInString(keys.get(i), out);
                    out.append(':');
                    writeInString(fields.get(keys.get(i)), out);
                }
                out.append('}');
            }
        }
    }

    private static void writeStringInString(String s, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (c < 0x20) {
                        out.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
                }
            }
        }
        out.append('"');
    }

    /** Orders two strings by Unicode code point. */
    private static int compareCodePoints(String a, String b) {
        int i = 0;
        int j = 0;
        while (i < a.length() && j < b.length()) {
            int ca = a.codePointAt(i);
            int cb = b.codePointAt(j);
            if (ca != cb) {
                return Integer.compare(ca, cb);
            }
            i += Character.charCount(ca);
            j += Character.charCount(cb);
        }
        return Integer.compare(a.length() - i, b.length() - j);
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
     * Returns whether {@code text} is a sequence of Unicode scalar values: no lone surrogate (spec
     * §7, "Well-formed text").
     *
     * @param text the text
     * @return {@code true} when every surrogate is part of a pair
     */
    public static boolean isWellFormed(String text) {
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isHighSurrogate(c)
                    && i + 1 < text.length()
                    && Character.isLowSurrogate(text.charAt(i + 1))) {
                i++;
            } else if (Character.isSurrogate(c)) {
                return false;
            }
        }
        return true;
    }

    private static String requireWellFormed(String text) {
        if (!isWellFormed(text)) {
            throw new LlmProviderError.Configuration(
                            "request is not encodable: a string is not well-formed Unicode")
                    .toException();
        }
        return text;
    }

    /**
     * Serializes a request body to UTF-8 JSON; a string in it that is not well-formed Unicode is
     * {@code configuration}, never sent with {@code ?} in its place.
     *
     * @param body the request body
     * @return its UTF-8 bytes
     */
    public static byte[] jsonBody(JsonValue body) {
        return requireWellFormed(JsonCodec.stringify(body)).getBytes(StandardCharsets.UTF_8);
    }

    /**
     * Percent-encodes a single URL path segment per RFC 3986 unreserved characters so
     * caller-controlled model/deployment names cannot inject path traversal or query delimiters.
     *
     * @param segment raw path segment
     * @return encoded segment
     */
    public static String encodePathSegment(String segment) {
        requireWellFormed(segment);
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
     * Whether an OpenAI-family {@code error.code} says the account's credit or spend limit is
     * reached ({@code spec/v0.1.md} §6.2.4).
     */
    public static boolean isOpenAiQuotaCode(String code) {
        return OPENAI_QUOTA_CODES.contains(code);
    }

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
     * @param rawBody raw JSON response bytes
     * @param includeOpenRouterFields whether to read the facts OpenRouter publishes
     * @return immutable list of discovered models preserving wire order
     */
    public static List<ModelInfo> parseOpenAiModelsList(
            byte[] rawBody, boolean includeOpenRouterFields) {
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
            models.add(includeOpenRouterFields ? openRouterModel(id, obj) : new ModelInfo(id));
        }
        return List.copyOf(models);
    }

    /** The facts OpenRouter publishes about a model ({@code spec/v0.1.md} §7.1). */
    private static ModelInfo openRouterModel(String id, JsonValue.JsonObject model) {
        Optional<JsonValue.JsonObject> architecture = model.getObject("architecture");
        Optional<List<String>> parameters =
                model.getArray("supported_parameters").map(AdapterSupport::nonEmptyStrings);
        return new ModelInfo(
                id,
                model.getString("name").filter(s -> !s.isEmpty()).orElse(null),
                publishedLimit(model, "context_length"),
                model.getObject("top_provider")
                        .map(top -> publishedLimit(top, "max_completion_tokens"))
                        .orElse(null),
                architecture.map(a -> openRouterModalities(a, "input_modalities")).orElse(null),
                architecture.map(a -> openRouterModalities(a, "output_modalities")).orElse(null),
                model.getObject("reasoning")
                        .flatMap(reasoning -> reasoning.getArray("supported_efforts"))
                        .map(
                                levels ->
                                        nonEmptyStrings(levels).stream()
                                                .flatMap(AdapterSupport::reasoningEffort)
                                                .distinct()
                                                .toList())
                        .orElse(null),
                parameters.map(p -> p.contains("tools")).orElse(null),
                parameters.map(p -> p.contains("structured_outputs")).orElse(null));
    }

    /** OpenRouter's kinds of data under their standard names, each once and in its order. */
    private static @Nullable List<String> openRouterModalities(
            JsonValue.JsonObject architecture, String key) {
        return architecture
                .getArray(key)
                .map(
                        names ->
                                nonEmptyStrings(names).stream()
                                        .map(
                                                name ->
                                                        switch (name) {
                                                            case "file" -> "document";
                                                            case "speech" -> "audio";
                                                            default -> name;
                                                        })
                                        .distinct()
                                        .toList())
                .orElse(null);
    }

    private static List<String> nonEmptyStrings(JsonValue.JsonArray array) {
        return array.elements().stream()
                .flatMap(value -> value.asString().stream())
                .filter(s -> !s.isEmpty())
                .toList();
    }

    private static Stream<ReasoningEffort> reasoningEffort(String name) {
        return Arrays.stream(ReasoningEffort.values()).filter(e -> e.wireValue().equals(name));
    }

    /**
     * Reads a published token limit: {@code 0} and anything but an integer count as not published
     * ({@code spec/v0.1.md} §7.1).
     *
     * @param model listed model
     * @param key limit field
     * @return the limit, or {@code null} when not published
     */
    static @Nullable Long publishedLimit(JsonValue.JsonObject model, String key) {
        return tokenCount(model, key).filter(limit -> limit > 0L).orElse(null);
    }
}

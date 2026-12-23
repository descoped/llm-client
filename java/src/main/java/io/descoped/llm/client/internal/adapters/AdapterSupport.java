package io.descoped.llm.client.internal.adapters;

import static io.descoped.llm.client.internal.CodePointOrder.CODE_POINT_ORDER;

import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.MediaSource;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.ProviderTool;
import io.descoped.llm.client.ReasoningEffort;
import io.descoped.llm.client.Role;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.UserLocation;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.internal.egress.SentSecret;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.schema.SchemaValidator;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/** Shared internal utilities for wire protocol adapters. */
public final class AdapterSupport {
    /**
     * Empty or whitespace-only, whitespace being the Unicode White_Space property (§2.5).
     * {@link String#trim()} and {@link String#isBlank()} use other sets.
     */
    private static final Pattern BLANK = Pattern.compile("\\p{IsWhite_Space}*");

    /** The OpenAI-family {@code error.code} values that mean the account's quota is spent. */
    private static final Set<String> OPENAI_QUOTA_CODES =
            Set.of(
                    "insufficient_quota",
                    "billing_not_active",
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

        /**
         * A copy of the secret for one call to keep out of its errors ({@code spec/v0.3.md} §2.6),
         * which the call closes; {@code null} when no secret is sent. Fails with {@code
         * configuration} once the provider is closed.
         *
         * @return the copy
         */
        @Nullable SentSecret copySecret();

        /** Wipes and releases the provider-owned secret memory held by this applier. */
        @Override
        default void close() {}

        /** No-op applier for authless loopback profiles. */
        AuthHeaderApplier NONE =
                new AuthHeaderApplier() {
                    @Override
                    public void apply(HttpRequest.Builder builder) {}

                    @Override
                    public @Nullable SentSecret copySecret() {
                        return null;
                    }
                };
    }

    private static final Pattern IMAGE_TYPE = Pattern.compile("image/[A-Za-z0-9!#$&^_.+-]+");

    /**
     * The largest token count a vendor body can carry exactly in every language: 2^53 - 1, the
     * I-JSON interoperable range (RFC 7493 §2.2).
     */
    static final long MAX_TOKEN_COUNT = (1L << 53) - 1;

    /** The toolset of a {@link ContentBlock.ToolUse} for a {@code computer_call} of OpenAI. */
    public static final String OPENAI_COMPUTER_CALL = "computer_call";

    /**
     * The toolset of each earlier call that has one, by the call's id.
     *
     * @param messages conversation messages
     * @return toolsets by tool call id
     */
    public static Map<String, String> toolsetsById(List<Message> messages) {
        Map<String, String> toolsets = new HashMap<>();
        for (Message message : messages) {
            for (ContentBlock block : message.content()) {
                if (block instanceof ContentBlock.ToolUse(var id, _, _, _, var toolset, _)
                        && toolset != null) {
                    toolsets.put(id, toolset);
                }
            }
        }
        return toolsets;
    }

    /** A builder that starts with the fields of {@code data}; a later field of the same name wins. */
    static JsonValue.JsonObject.Builder startingWith(JsonValue.@Nullable JsonObject data) {
        JsonValue.JsonObject.Builder builder = JsonValue.objectBuilder();
        if (data != null) {
            data.fields().forEach((String key, JsonValue value) -> builder.put(key, value));
        }
        return builder;
    }

    /**
     * Takes the token counts of {@code next}, the later of two {@code usage} objects of one stream,
     * into {@code counts}: a count it leaves out, or that is no token count, keeps its earlier
     * value (spec §7).
     */
    static void mergeCounts(Map<String, JsonValue> counts, JsonValue.JsonObject next) {
        next.fields()
                .forEach(
                        (name, value) -> {
                            if (value instanceof JsonValue.JsonObject nested) {
                                Map<String, JsonValue> held = new LinkedHashMap<>();
                                if (counts.get(name) instanceof JsonValue.JsonObject(var earlier)) {
                                    held.putAll(earlier);
                                }
                                mergeCounts(held, nested);
                                counts.put(name, new JsonValue.JsonObject(held));
                            } else if (tokenCount(next, name).isPresent()) {
                                counts.put(name, value);
                            }
                        });
    }

    /**
     * Reads a vendor token count: a non-negative integer up to {@link #MAX_TOKEN_COUNT}, or empty
     * when the value is negative, fractional, larger or not a number, which counts as unreported
     * ({@code spec/v0.3.md} §7).
     *
     * @param usage vendor usage object
     * @param key count field
     * @return the count, or empty when unreported
     */
    public static Optional<Long> tokenCount(JsonValue.JsonObject usage, String key) {
        return usage.getLong(key).filter(n -> n >= 0L && n <= MAX_TOKEN_COUNT);
    }

    /**
     * Whether a name counts as missing.
     *
     * @param text the name
     * @return whether it is empty or only whitespace
     */
    public static boolean isBlank(String text) {
        return BLANK.matcher(text).matches();
    }

    /**
     * Totals vendor token counts, at most {@link #MAX_TOKEN_COUNT} ({@code spec/v0.3.md} §7).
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
                keys.sort(CODE_POINT_ORDER);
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

    /** The filename OpenAI is sent for a document that has none: it refuses file data without one. */
    static final String DEFAULT_DOCUMENT_NAME = "document.pdf";

    /** A source as the one string the OpenAI wires take: a data URL, or the URL itself. */
    static String mediaUrl(MediaSource source) {
        return switch (source) {
            case MediaSource.Base64(var mediaType, var data) ->
                    "data:" + mediaType + ";base64," + data;
            case MediaSource.Url(var url) -> url;
        };
    }

    /**
     * The output of a tool result in an OpenAI dialect: the text, wrapped when it is an error, and
     * the media after it (spec §7, "Images and documents in a tool result").
     */
    static JsonValue toolResultOutput(
            String output, boolean isError, String textType, List<JsonValue> media) {
        String text =
                isError
                        ? jsonInString(JsonValue.objectBuilder().put("error", output).build())
                        : output;
        return textAndMedia(text, textType, media);
    }

    /** {@code text} alone without media, otherwise a list: the text, if any, then the media. */
    static JsonValue textAndMedia(String text, String textType, List<JsonValue> media) {
        if (media.isEmpty()) {
            return new JsonValue.JsonString(text);
        }
        List<JsonValue> parts = new ArrayList<>();
        if (!text.isEmpty()) {
            parts.add(JsonValue.objectBuilder().put("type", textType).put("text", text).build());
        }
        parts.addAll(media);
        return JsonValue.array(parts);
    }

    /**
     * Adds {@code citation} to the last text block; without one it is dropped (spec §4.2).
     *
     * @param content blocks so far
     * @param citation the source to add
     */
    public static void citeLastText(List<ContentBlock> content, Citation citation) {
        for (int i = content.size() - 1; i >= 0; i--) {
            if (content.get(i) instanceof ContentBlock.Text(
                    var text, var citations, var phase, var signature)) {
                List<Citation> all = new ArrayList<>(citations);
                all.add(citation);
                content.set(i, new ContentBlock.Text(text, all, phase, signature));
                return;
            }
        }
    }

    /**
     * Tool arguments as a vendor sends them, JSON inside a string: {@code null} or nothing is
     * empty, and anything else is {@code parse} (spec §7).
     */
    static String toolArguments(@Nullable JsonValue value) {
        if (value == null || value.isNull()) {
            return "";
        }
        if (value instanceof JsonValue.JsonString(var args)) {
            return args;
        }
        throw new LlmProviderError.Parse("tool arguments must be a string").toException();
    }

    /** A piece of tool arguments for a call that has ended or never started (spec §7). */
    static LlmProviderException noOpenCall() {
        return new LlmProviderError.Parse("a piece of tool arguments for a call that is not open")
                .toException();
    }

    /** A string field that is there and not empty. */
    static Optional<String> nonEmpty(JsonValue.JsonObject object, String key) {
        return object.getString(key).filter(s -> !s.isEmpty());
    }

    /** A {@code url_citation} object of the OpenAI wires, empty without a URL (spec §7). */
    static Optional<Citation> urlCitation(JsonValue.JsonObject object) {
        Long start = tokenCount(object, "start_index").orElse(null);
        Long end = tokenCount(object, "end_index").orElse(null);
        boolean placed = start != null && end != null && start < end;
        return nonEmpty(object, "url")
                .map(
                        url ->
                                new Citation(
                                        url,
                                        null,
                                        null,
                                        nonEmpty(object, "title").orElse(null),
                                        nonEmpty(object, "content").orElse(null),
                                        null,
                                        placed ? start : null,
                                        placed ? end : null,
                                        null));
    }

    /** Every item of the array {@code key} that {@code read} finds a citation in. */
    static List<Citation> citations(
            JsonValue.JsonObject object,
            String key,
            Function<JsonValue.JsonObject, Optional<Citation>> read) {
        return object.getArray(key).map(JsonValue.JsonArray::elements).orElse(List.of()).stream()
                .flatMap(item -> item.asObject().flatMap(read).stream())
                .toList();
    }

    /**
     * Adds the options of {@code tool} that are set, as Anthropic and OpenRouter name them, with the
     * blocked domains under {@code blockedName}.
     */
    static JsonValue.JsonObject.Builder putOptions(
            JsonValue.JsonObject.Builder out, ProviderTool.WebTool tool, String blockedName) {
        Integer maxUses = tool.maxUses();
        if (maxUses != null) {
            out.put("max_uses", maxUses.longValue());
        }
        putDomains(out, "allowed_domains", tool.allowedDomains());
        putDomains(out, blockedName, tool.blockedDomains());
        switch (tool) {
            case ProviderTool.WebSearch(_, _, _, var location, _) -> putLocation(out, location);
            case ProviderTool.WebFetch(_, _, _, var maxContentTokens) -> {
                if (maxContentTokens != null) {
                    out.put("max_content_tokens", maxContentTokens.longValue());
                }
            }
        }
        return out;
    }

    static void putDomains(
            JsonValue.JsonObject.Builder out, String name, @Nullable List<String> domains) {
        if (domains != null) {
            out.put(name, JsonValue.fromJava(domains));
        }
    }

    /** A location as Anthropic, OpenAI and OpenRouter take it. */
    static void putLocation(JsonValue.JsonObject.Builder out, @Nullable UserLocation location) {
        if (location != null) {
            JsonValue.JsonObject.Builder wire =
                    JsonValue.objectBuilder().put("type", "approximate");
            location.toJson().fields().forEach(wire::put);
            out.put("user_location", wire.build());
        }
    }

    /**
     * Extracts at most one text-only {@link Role#SYSTEM} message ({@code spec/v0.3.md} §7).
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
                    case ContentBlock.Text(var text, _, _, _) -> buf.append(text);
                    case ContentBlock.Image _,
                            ContentBlock.Document _,
                            ContentBlock.ToolUse _,
                            ContentBlock.ToolResult _,
                            ContentBlock.Thinking _,
                            ContentBlock.RedactedThinking _,
                            ContentBlock.ProviderTool _ ->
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

    /**
     * Parses JSON text that the model wrote: a tool call's arguments, or an answer read as JSON. A
     * string or key that holds a lone surrogate is refused, since no UTF-8 text can carry it (spec
     * §7, "Text in vendor JSON").
     *
     * @param json the text
     * @return the parsed value
     * @throws IllegalArgumentException if the text is not valid JSON or holds a lone surrogate
     */
    public static JsonValue parseModelJson(String json) {
        // An escape of one is refused by the parser; the text itself may hold one too.
        if (!isWellFormed(json)) {
            throw new IllegalArgumentException("a JSON string holds a lone surrogate");
        }
        return JsonCodec.parse(json);
    }

    static String requireWellFormed(String text) {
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
     * The status of a server-side failure an OpenAI-family error object names by its code or its type,
     * {@code 0} for any other error ({@code spec/v0.3.md} §7).
     */
    static int openAiTransientStatus(String code, String type) {
        if ("overloaded".equals(code) || "overloaded_error".equals(type)) {
            return 529;
        }
        if ("server_is_overloaded".equals(code) || "service_unavailable_error".equals(type)) {
            return 503;
        }
        return "server_error".equals(code) || "server_error".equals(type) || "api_error".equals(type) ? 500 : 0;
    }

    /**
     * Whether an OpenAI-family {@code error.code} says the account's credit or spend limit is
     * reached ({@code spec/v0.3.md} §6.2.4).
     */
    public static boolean isOpenAiQuotaCode(String code) {
        return OPENAI_QUOTA_CODES.contains(code);
    }

    private static final List<String> OPENAI_OVERFLOW_PHRASES =
            List.of(
                    "exceeds the available context size",
                    "maximum context length",
                    "maximum model length",
                    "longer than the model's context length",
                    "context window",
                    "n_ctx");

    /**
     * The spec's context-overflow rule of OpenAI's dialect, for an error body and a stream's error
     * event. {@code BadRequestError} is vLLM's type for every {@code 400}, {@code
     * invalid_request_error} older llama.cpp's, so there the message decides.
     *
     * @param code the error's code, {@code null} or empty when absent
     * @param type the error's type, {@code null} or empty when absent
     * @param message the error's message
     * @return whether the prompt is longer than the model's context
     */
    static boolean isOpenAiContextOverflow(
            @Nullable String code, @Nullable String type, String message) {
        if ("context_length_exceeded".equals(code) || "exceed_context_size_error".equals(type)) {
            return true;
        }
        boolean unnamed =
                (code == null || code.isEmpty())
                        && (type == null
                                || type.isEmpty()
                                || "BadRequestError".equals(type)
                                || "invalid_request_error".equals(type));
        String lower = message.toLowerCase(Locale.ROOT);
        return unnamed && OPENAI_OVERFLOW_PHRASES.stream().anyMatch(lower::contains);
    }

    /** The {@code error} object of a {@code 400}, if its body has one. */
    static Optional<JsonValue.JsonObject> badRequestError(HttpEgress.ErrorResponse resp) {
        if (resp.status() != 400) {
            return Optional.empty();
        }
        try {
            return JsonCodec.parse(resp.body()).asObject().flatMap(o -> o.getObject("error"));
        } catch (IllegalArgumentException _) {
            return Optional.empty();
        }
    }

    /**
     * {@code context_exceeded} for a {@code 400} in OpenAI's dialect with no code string and a type
     * that is absent or names only a bad request, so that its message decides.
     *
     * @param resp the answer
     * @param model the model asked for
     * @param phrases what the message says when the input is too long, lowercased
     * @return the error, or empty when it is another one
     */
    static Optional<LlmProviderError> openAiInputTooLong(
            HttpEgress.ErrorResponse resp, String model, List<String> phrases) {
        return badRequestError(resp)
                .filter(error -> nonEmpty(error, "code").isEmpty())
                .filter(
                        error ->
                                nonEmpty(error, "type")
                                        .map("invalid_request_error"::equals)
                                        .orElse(true))
                .flatMap(error -> error.getString("message"))
                .map(message -> message.toLowerCase(Locale.ROOT))
                .filter(message -> phrases.stream().anyMatch(message::contains))
                .map(_ -> new LlmProviderError.ContextExceeded(model));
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
        // A body that is not a JSON object has no error message to match (spec §7).
        if (!(parsed instanceof JsonValue.JsonObject root)) {
            return new OpenAiErrorParse(null, raw);
        }
        Optional<JsonValue.JsonObject> errObj = root.getObject("error");
        // An empty code or type counts as absent (spec §7).
        String code =
                errObj.flatMap(o -> o.getString("code")).filter(s -> !s.isEmpty()).orElse(null);
        String type =
                errObj.flatMap(o -> o.getString("type")).filter(s -> !s.isEmpty()).orElse(null);
        String message = errObj.flatMap(o -> o.getString("message")).orElse(raw);

        if (status == 400 && isOpenAiContextOverflow(code, type, message)) {
            return new OpenAiErrorParse(new LlmProviderError.ContextExceeded(model), null);
        }

        String formatted = (code != null && !code.isEmpty()) ? code + ": " + message : message;
        return new OpenAiErrorParse(null, formatted);
    }

    /**
     * Parses an OpenAI-family {@code { data: [{ id, ... }] }} models list response
     * ({@code spec/v0.3.md} §7.1).
     *
     * @param rawBody raw JSON response bytes
     * @param includeOpenRouterFields whether to read the facts OpenRouter publishes
     * @return immutable list of discovered models preserving wire order
     */
    public static List<ModelInfo> parseOpenAiModelsList(
            byte[] rawBody, boolean includeOpenRouterFields) {
        JsonValue parsed = parseJson(rawBody, "models list");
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

    /** The facts OpenRouter publishes about a model ({@code spec/v0.3.md} §7.1). */
    private static ModelInfo openRouterModel(String id, JsonValue.JsonObject model) {
        Optional<JsonValue.JsonObject> architecture = model.getObject("architecture");
        Optional<List<String>> parameters =
                model.getArray("supported_parameters").map(AdapterSupport::strings);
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
                                        strings(levels).stream()
                                                .flatMap(AdapterSupport::reasoningEffort)
                                                .toList())
                        .orElse(null),
                parameters.map(p -> p.contains("tools")).orElse(null),
                parameters.map(p -> p.contains("structured_outputs")).orElse(null),
                null,
                null);
    }

    /** OpenRouter's kinds of data under their standard names, in its order. */
    private static @Nullable List<String> openRouterModalities(
            JsonValue.JsonObject architecture, String key) {
        return architecture
                .getArray(key)
                .map(
                        names ->
                                strings(names).stream()
                                        .map(name -> name.equals("file") ? "document" : name)
                                        .toList())
                .orElse(null);
    }

    private static List<String> strings(JsonValue.JsonArray array) {
        return array.elements().stream()
                .flatMap(value -> value.asString().stream())
                .toList();
    }

    private static Stream<ReasoningEffort> reasoningEffort(String name) {
        return Arrays.stream(ReasoningEffort.values()).filter(e -> e.wireValue().equals(name));
    }

    /**
     * Reads a published token limit as {@link #tokenCount} does.
     *
     * @param model listed model
     * @param key limit field
     * @return the limit, or {@code null} when not published
     */
    static @Nullable Long publishedLimit(JsonValue.JsonObject model, String key) {
        return tokenCount(model, key).orElse(null);
    }

    /** The caller's choice for an OpenAI-family tool, or what its schema allows (spec §5.3). */
    static boolean strict(ToolDefinition tool) {
        Boolean chosen = tool.strict();
        return chosen != null ? chosen : SchemaValidator.isStrictConformant(tool.inputSchema());
    }

    /**
     * Whether this is an image media type: {@code image/} and a subtype in RFC 6838's characters.
     *
     * @param mediaType the media type
     * @return whether it is one
     */
    public static boolean isImageType(String mediaType) {
        return IMAGE_TYPE.matcher(mediaType).matches();
    }

    /**
     * Refuses an image's data whose media type is not an image type ({@code spec/v0.3.md} §2.5,
     * step 8): the rule of an image in a chat and in the state of a decision.
     *
     * @param source where the image comes from
     */
    public static void checkImageSource(MediaSource source) {
        switch (source) {
            case MediaSource.Base64(var mediaType, _) -> {
                if (!isImageType(mediaType)) {
                    throw new LlmProviderError.Configuration(
                                    "an image must have an image media type, such as image/png")
                            .toException();
                }
            }
            case MediaSource.Url _ -> {}
        }
    }

    /** The bytes, or empty when there are none or the text is not base64. */
    static Optional<byte[]> decodeBase64(String data) {
        byte[] bytes;
        try {
            bytes = Base64.getDecoder().decode(data);
        } catch (IllegalArgumentException _) {
            return Optional.empty();
        }
        // The decoder takes a text without its padding or with bits left over, which no encoder writes.
        return bytes.length > 0 && Base64.getEncoder().encodeToString(bytes).equals(data)
                ? Optional.of(bytes)
                : Optional.empty();
    }

    /**
     * The JSON of an answer or of a stream's frame; text that is not JSON fails with {@code parse}.
     * {@code what} names the answer or the frame in the message.
     */
    static JsonValue parseJson(byte[] body, String what) {
        try {
            return JsonCodec.parse(body);
        } catch (IllegalArgumentException ex) {
            throw malformed("invalid " + what + " JSON: " + ex.getMessage());
        }
    }

    /** {@link #parseJson(byte[], String)} for a frame's text. */
    static JsonValue parseJson(String text, String what) {
        try {
            return JsonCodec.parse(text);
        } catch (IllegalArgumentException ex) {
            throw malformed("invalid " + what + " JSON: " + ex.getMessage());
        }
    }

    /** The JSON object of an answer; {@code what} names the answer. */
    static JsonValue.JsonObject readAnswer(byte[] body, String what) {
        return parseJson(body, what)
                .asObject()
                .orElseThrow(() -> malformed("the " + what + " answer is not a JSON object"));
    }

    /** An SSE event's data as the JSON object it must be (spec §7). */
    static JsonValue.JsonObject readEvent(String data, String what) {
        return parseJson(data, what + " SSE")
                .asObject()
                .orElseThrow(() -> malformed("a " + what + " SSE event is not a JSON object"));
    }

    /** The error of a {@code 2xx} answer that lacks the field its content is in (spec §7). */
    static LlmProviderException noAnswer(String what, String field) {
        return malformed("the " + what + " answer has no " + field);
    }

    /** One entry of an answer's content, as {@code what} calls it: the object it must be (spec §7). */
    static JsonValue.JsonObject jsonEntry(@Nullable JsonValue entry, String what) {
        if (entry instanceof JsonValue.JsonObject object) {
            return object;
        }
        throw malformed(what + " is not a JSON object");
    }

    /** The type that an entry of an answer's content must state (spec §7). */
    static String entryType(JsonValue.JsonObject entry, String what) {
        return nonEmpty(entry, "type").orElseThrow(() -> malformed(what + " has no type"));
    }

    /** The error text of an error object after a {@code 2xx} head that has no message (spec §7). */
    static final String NO_ERROR_MESSAGE = "upstream stream error";

    /** An error object after a {@code 2xx} head as the body of an error response, with a message. */
    static byte[] errorBody(JsonValue.JsonObject error) {
        Map<String, JsonValue> fields = new LinkedHashMap<>(error.fields());
        if (error.getString("message").isEmpty()) {
            fields.put("message", JsonValue.of(NO_ERROR_MESSAGE));
        }
        JsonValue body =
                JsonValue.objectBuilder().put("error", new JsonValue.JsonObject(fields)).build();
        return JsonCodec.stringify(body).getBytes(StandardCharsets.UTF_8);
    }

    /** The objects of a list; another entry is an empty object, so what it lacks is refused. */
    static List<JsonValue.JsonObject> entries(JsonValue.JsonObject object, String key) {
        return object.getArray(key).stream()
                .flatMap(array -> array.elements().stream())
                .map(entry -> entry.asObject().orElseGet(() -> JsonValue.objectBuilder().build()))
                .toList();
    }

    /** A candidate of Gemini, and whether it says that it is finished. */
    record GeminiCandidate(JsonValue.JsonObject fields, boolean finished) {}

    /**
     * The first candidate of a complete Gemini answer; one without a {@code finishReason} is not
     * finished ({@code spec/v0.3.md} §7).
     */
    static JsonValue.JsonObject finishedGeminiCandidate(
            JsonValue.JsonObject answer,
            String what,
            Function<String, FinishReason> finishReason) {
        GeminiCandidate candidate = geminiCandidate(answer, what, finishReason);
        if (!candidate.finished()) {
            throw noAnswer(what, "finishReason");
        }
        return candidate.fields();
    }

    /**
     * The first candidate of a Gemini answer or of a stream's event, or the error that says why
     * there is none.
     *
     * @param what names the answer
     * @param finishReason maps Gemini's reasons ({@code spec/v0.3.md} §7)
     */
    static GeminiCandidate geminiCandidate(
            JsonValue.JsonObject answer,
            String what,
            Function<String, FinishReason> finishReason) {
        Optional<JsonValue.JsonObject> candidate =
                entries(answer, "candidates").stream().findFirst();
        Optional<String> reason =
                candidate.isPresent()
                        ? nonEmpty(candidate.get(), "finishReason")
                        : answer.getObject("promptFeedback")
                                .flatMap(feedback -> nonEmpty(feedback, "blockReason"));
        switch (reason.map(finishReason).orElse(null)) {
            case FinishReason.Filtered(var category) ->
                    throw new LlmProviderError.Filtered(category).toException();
            case FinishReason.MaxTokens _ ->
                    throw malformed(
                            "the " + what + " answer is cut off at the model's output limit");
            case FinishReason.MalformedOutput _ ->
                    throw malformed("Gemini says that the " + what + " answer is malformed");
            case FinishReason.EndTurn _,
                    FinishReason.StopSequence _,
                    FinishReason.ToolUse _,
                    FinishReason.Paused _ -> {}
            case null -> {}
        }
        return new GeminiCandidate(
                candidate.orElseThrow(() -> noAnswer(what, "candidate")), reason.isPresent());
    }

    /** The input tokens of a Gemini answer (spec §8), or {@code null} when it reports none. */
    static @Nullable Long geminiInputTokens(JsonValue.JsonObject answer) {
        return geminiTokens(answer, "promptTokenCount", "toolUsePromptTokenCount");
    }

    /** The output tokens of a Gemini answer (spec §8), or {@code null} when it reports none. */
    static @Nullable Long geminiOutputTokens(JsonValue.JsonObject answer) {
        return geminiTokens(answer, "candidatesTokenCount", "thoughtsTokenCount");
    }

    private static @Nullable Long geminiTokens(
            JsonValue.JsonObject answer, String one, String other) {
        Optional<JsonValue.JsonObject> counts = answer.getObject("usageMetadata");
        Optional<Long> first = counts.flatMap(found -> tokenCount(found, one));
        Optional<Long> second = counts.flatMap(found -> tokenCount(found, other));
        return first.isEmpty() && second.isEmpty()
                ? null
                : sumTokenCounts(first.orElse(0L), second.orElse(0L));
    }

    /** The tokens as an observer and a limiter get them, or {@code null} when there are none. */
    static @Nullable TokenUsage countedTokens(
            @Nullable Long inputTokens, @Nullable Long outputTokens) {
        return inputTokens == null && outputTokens == null
                ? null
                : new TokenUsage(
                        Objects.requireNonNullElse(inputTokens, 0L),
                        Objects.requireNonNullElse(outputTokens, 0L),
                        0L);
    }

    private static LlmProviderException malformed(String message) {
        return new LlmProviderError.Parse(message).toException();
    }
}

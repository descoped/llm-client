package io.descoped.llm.client.internal.json;

import io.descoped.llm.client.Decisions;
import io.descoped.llm.client.json.JsonValue;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.charset.CharacterCodingException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.jspecify.annotations.Nullable;
import tools.jackson.core.JacksonException;
import tools.jackson.core.StreamReadConstraints;
import tools.jackson.core.StreamReadFeature;
import tools.jackson.core.TokenStreamLocation;
import tools.jackson.core.exc.StreamConstraintsException;
import tools.jackson.core.json.JsonFactory;
import tools.jackson.databind.DeserializationFeature;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectWriter;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ArrayNode;
import tools.jackson.databind.node.ObjectNode;

/**
 * Internal Jackson 3 bridge translating between Jackson {@link JsonNode} and public {@link JsonValue}.
 * Never exported from module {@code io.descoped.llm.client}.
 */
public final class JacksonBridge {
    private static final String INVALID_JSON = "Invalid JSON";

    /**
     * The egress bounds what it reads (spec §6.1): a string or a name of that text has no other limit,
     * such as the base64 of a large image, which Jackson's own limit for a string would refuse.
     */
    private static final JsonMapper MAPPER =
            JsonMapper.builder(
                            JsonFactory.builder()
                                    .streamReadConstraints(
                                            StreamReadConstraints.builder()
                                                    .maxStringLength(Integer.MAX_VALUE)
                                                    .maxNameLength(Integer.MAX_VALUE)
                                                    .build())
                                    .build())
                    .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                    .build();

    /**
     * As {@link #MAPPER}, refusing an object that holds a key twice, at any depth, and an object or an
     * array nested more than {@link Decisions#MAX_STATE_DEPTH} levels deep, as the parser enters it.
     */
    private static final JsonMapper DECISION_BODY_MAPPER =
            JsonMapper.builder(
                            JsonFactory.builder()
                                    .streamReadConstraints(
                                            StreamReadConstraints.builder()
                                                    .maxNestingDepth(Decisions.MAX_STATE_DEPTH)
                                                    .build())
                                    .build())
                    .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                    .enable(StreamReadFeature.STRICT_DUPLICATE_DETECTION)
                    .build();

    private JacksonBridge() {}

    /**
     * The text of JSON bytes: UTF-8, which Jackson does not insist on (it reads UTF-16 and UTF-32 too),
     * and without a lone surrogate (spec §7, "Encoding of vendor JSON", "Text in vendor JSON").
     */
    private static String vendorText(byte[] bytes) {
        String text;
        try {
            text = Utf8.decodeStrict(bytes);
        } catch (CharacterCodingException ex) {
            throw new IllegalArgumentException("Invalid JSON: the bytes are not UTF-8", ex);
        }
        if (text.startsWith("\uFEFF")) {
            throw new IllegalArgumentException("Invalid JSON: it starts with a byte order mark");
        }
        requireNoLoneSurrogate(text);
        return text;
    }

    /**
     * Refuses JSON text that writes a lone surrogate as an escape: no UTF-8 text can hold the string,
     * and Jackson reads it without a word.
     */
    private static void requireNoLoneSurrogate(String json) {
        // Almost no text holds an escape of a surrogate, and this test is much cheaper than the scan.
        if (!json.contains("\\ud") && !json.contains("\\uD")) {
            return;
        }
        boolean high = false;
        int at = 0;
        while (at < json.length()) {
            // What the escape is: a high surrogate is lone unless a low one follows it at once.
            int unit = -1;
            int length = 1;
            if (json.charAt(at) == '\\') {
                unit = escapedUnit(json, at);
                length = unit < 0 ? 2 : 6;
            }
            at += length;
            boolean low = unit >= Character.MIN_LOW_SURROGATE && unit <= Character.MAX_LOW_SURROGATE;
            if (high != low) {
                throw new IllegalArgumentException("Invalid JSON: a string holds a lone surrogate");
            }
            high = unit >= Character.MIN_HIGH_SURROGATE && unit <= Character.MAX_HIGH_SURROGATE;
        }
    }

    /** The code unit that the escape {@code \\uXXXX} at {@code at} writes, or -1 for any other escape. */
    private static int escapedUnit(String json, int at) {
        if (at + 6 > json.length() || json.charAt(at + 1) != 'u') {
            return -1;
        }
        int unit = 0;
        for (int i = at + 2; i < at + 6; i++) {
            int digit = Character.digit(json.charAt(i), 16);
            if (digit < 0) {
                return -1;
            }
            unit = unit * 16 + digit;
        }
        return unit;
    }

    /**
     * What a text that Jackson refuses ends with: where it stopped, and nothing of the text. Jackson's
     * own message, which the exception as a cause would carry too, quotes a piece of the text, and a
     * piece of a key the vendor repeats is not found by a search for the key (spec §2.6).
     */
    private static IllegalArgumentException malformed(String what, JacksonException ex) {
        String problem =
                ex instanceof StreamConstraintsException
                        ? "JSON over a limit (nesting depth, or the length of a number, name or string)"
                        : what;
        TokenStreamLocation at = ex.getLocation();
        return new IllegalArgumentException(
                at == null || at.getLineNr() < 1
                        ? problem
                        : problem + " at line " + at.getLineNr() + ", column " + at.getColumnNr());
    }

    /**
     * Parses a UTF-8 JSON string into a {@link JsonValue}.
     *
     * @param json JSON text
     * @return parsed value
     * @throws IllegalArgumentException on malformed JSON
     */
    public static JsonValue parse(String json) {
        requireNoLoneSurrogate(json);
        try {
            JsonNode node = MAPPER.readTree(json);
            if (node == null || node.isMissingNode()) {
                throw new IllegalArgumentException("Empty JSON input");
            }
            return fromNode(node);
        } catch (JacksonException ex) {
            throw malformed(INVALID_JSON, ex);
        }
    }

    /**
     * Parses UTF-8 JSON bytes into a {@link JsonValue}.
     *
     * @param bytes JSON UTF-8 bytes
     * @return parsed value
     * @throws IllegalArgumentException on malformed JSON
     */
    public static JsonValue parse(byte[] bytes) {
        String text = vendorText(bytes);
        try {
            JsonNode node = MAPPER.readTree(text);
            if (node == null || node.isMissingNode()) {
                throw new IllegalArgumentException("Empty JSON input");
            }
            return fromNode(node);
        } catch (JacksonException ex) {
            throw malformed(INVALID_JSON, ex);
        }
    }

    /**
     * Parses the UTF-8 JSON bytes of a decision answer into a {@link JsonValue}, refusing an object
     * anywhere in them that holds a key twice (an answer read with the first or the last of two
     * values could be read wrong) and nesting deeper than {@link Decisions#MAX_STATE_DEPTH} levels,
     * the body itself counted, which the parser refuses before it descends further.
     *
     * @param bytes JSON UTF-8 bytes
     * @return parsed value
     * @throws IllegalArgumentException on malformed JSON, a key given twice or nesting too deep
     */
    public static JsonValue parseDecisionBody(byte[] bytes) {
        String text = vendorText(bytes);
        try {
            JsonNode node = DECISION_BODY_MAPPER.readTree(text);
            if (node == null || node.isMissingNode()) {
                throw new IllegalArgumentException("Empty JSON input");
            }
            return fromNode(node);
        } catch (JacksonException ex) {
            throw malformed("Invalid JSON or a key given twice", ex);
        }
    }

    /**
     * A JSON object with the value of one key left as Jackson read it.
     *
     * @param rest the object without the key
     * @param taken the key's value, or {@code null} when the object has none
     */
    public record Apart(JsonValue.JsonObject rest, @Nullable JsonNode taken) {}

    /**
     * Parses a JSON object and leaves the value of {@code key} as Jackson read it: a list of millions
     * of numbers is not copied into {@link JsonValue}s.
     *
     * @param bytes JSON UTF-8 bytes
     * @param key the key to take out
     * @return the object and the value
     * @throws IllegalArgumentException on malformed JSON or anything but an object
     */
    public static Apart parseApart(byte[] bytes, String key) {
        String text = vendorText(bytes);
        try {
            if (!(MAPPER.readTree(text) instanceof ObjectNode object)) {
                throw new IllegalArgumentException("not a JSON object");
            }
            JsonNode taken = object.remove(key);
            return new Apart(toObject(object), taken);
        } catch (JacksonException ex) {
            throw malformed(INVALID_JSON, ex);
        }
    }

    /**
     * Serializes a {@link JsonValue} into compact JSON text.
     *
     * @param value JSON value
     * @return compact JSON string
     * @throws IllegalArgumentException if the value is nested too deeply to write
     */
    public static String stringify(JsonValue value) {
        return write(MAPPER.writer(), value);
    }

    /**
     * Serializes a {@link JsonValue} into pretty-printed JSON text.
     *
     * @param value JSON value
     * @return pretty JSON string
     * @throws IllegalArgumentException if the value is nested too deeply to write
     */
    public static String stringifyPretty(JsonValue value) {
        return write(MAPPER.writerWithDefaultPrettyPrinter(), value);
    }

    private static String write(ObjectWriter writer, JsonValue value) {
        try {
            return writer.writeValueAsString(toNode(value));
        } catch (JacksonException | StackOverflowError _) {
            throw new IllegalArgumentException("JSON nested too deeply to write");
        }
    }

    private static JsonValue fromNode(JsonNode node) {
        if (node == null || node.isNull() || node.isMissingNode()) {
            return JsonValue.NULL;
        }
        if (node.isBoolean()) {
            return new JsonValue.JsonBool(node.booleanValue());
        }
        if (node.isString()) {
            return new JsonValue.JsonString(node.stringValue());
        }
        if (node.isNumber()) {
            return toNumber(node);
        }
        if (node.isArray()) {
            List<JsonValue> items = new ArrayList<>(node.size());
            for (JsonNode child : node) {
                items.add(fromNode(child));
            }
            return new JsonValue.JsonArray(items);
        }
        if (node.isObject()) {
            return toObject(node);
        }
        throw new IllegalArgumentException("Unsupported JSON node type: " + node.getNodeType());
    }

    private static JsonValue.JsonNumber toNumber(JsonNode node) {
        if (node.isIntegralNumber()) {
            if (node.canConvertToLong()) {
                return JsonValue.JsonNumber.ofLong(node.longValue());
            }
            BigInteger value = node.bigIntegerValue();
            if (!Double.isFinite(value.doubleValue())) {
                throw new IllegalArgumentException("JSON number must be finite");
            }
            return JsonValue.JsonNumber.ofBigInteger(value);
        }
        if (node.isBigDecimal()) {
            return JsonValue.JsonNumber.ofBigDecimal(node.decimalValue());
        }
        return JsonValue.JsonNumber.ofDouble(node.doubleValue());
    }

    private static JsonValue.JsonObject toObject(JsonNode node) {
        LinkedHashMap<String, JsonValue> fields = LinkedHashMap.newLinkedHashMap(node.size());
        for (Map.Entry<String, JsonNode> entry : node.properties()) {
            fields.put(entry.getKey(), fromNode(entry.getValue()));
        }
        return new JsonValue.JsonObject(fields);
    }

    private static JsonNode toNode(JsonValue value) {
        return switch (value) {
            case JsonValue.JsonNull _ -> MAPPER.nullNode();
            case JsonValue.JsonBool(var b) -> MAPPER.getNodeFactory().booleanNode(b);
            case JsonValue.JsonString(var s) -> MAPPER.getNodeFactory().stringNode(s);
            case JsonValue.JsonNumber n -> {
                var exact = n.exactLong();
                if (exact.isPresent()) {
                    yield MAPPER.getNodeFactory().numberNode(exact.get());
                }
                if (n.isIntegral()) {
                    yield MAPPER.getNodeFactory().numberNode(new BigDecimal(n.decimalString()));
                }
                yield MAPPER.getNodeFactory().numberNode(n.doubleValue());
            }
            case JsonValue.JsonArray(var elements) -> {
                ArrayNode arr = MAPPER.createArrayNode();
                for (JsonValue item : elements) {
                    arr.add(toNode(item));
                }
                yield arr;
            }
            case JsonValue.JsonObject(var fields) -> {
                ObjectNode obj = MAPPER.createObjectNode();
                for (Map.Entry<String, JsonValue> entry : fields.entrySet()) {
                    obj.set(entry.getKey(), toNode(entry.getValue()));
                }
                yield obj;
            }
        };
    }
}

package io.descoped.llm.client.internal.json;

import io.descoped.llm.client.json.JsonValue;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.DeserializationFeature;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ArrayNode;
import tools.jackson.databind.node.ObjectNode;

/**
 * Internal Jackson 3 bridge translating between Jackson {@link JsonNode} and public {@link JsonValue}.
 * Never exported from module {@code io.descoped.llm.client}.
 */
public final class JacksonBridge {
    private static final JsonMapper MAPPER =
            JsonMapper.builder().enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS).build();

    private JacksonBridge() {}

    /**
     * Parses a UTF-8 JSON string into a {@link JsonValue}.
     *
     * @param json JSON text
     * @return parsed value
     * @throws IllegalArgumentException on malformed JSON
     */
    public static JsonValue parse(String json) {
        try {
            JsonNode node = MAPPER.readTree(json);
            if (node == null || node.isMissingNode()) {
                throw new IllegalArgumentException("Empty JSON input");
            }
            return fromNode(node);
        } catch (JacksonException ex) {
            throw new IllegalArgumentException("Invalid JSON: " + ex.getMessage(), ex);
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
        try {
            JsonNode node = MAPPER.readTree(bytes);
            if (node == null || node.isMissingNode()) {
                throw new IllegalArgumentException("Empty JSON input");
            }
            return fromNode(node);
        } catch (JacksonException ex) {
            throw new IllegalArgumentException("Invalid JSON: " + ex.getMessage(), ex);
        }
    }

    /**
     * Serializes a {@link JsonValue} into compact JSON text.
     *
     * @param value JSON value
     * @return compact JSON string
     */
    public static String stringify(JsonValue value) {
        return MAPPER.writeValueAsString(toNode(value));
    }

    /**
     * Serializes a {@link JsonValue} into pretty-printed JSON text.
     *
     * @param value JSON value
     * @return pretty JSON string
     */
    public static String stringifyPretty(JsonValue value) {
        return MAPPER.writerWithDefaultPrettyPrinter().writeValueAsString(toNode(value));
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
        if (node.isArray()) {
            List<JsonValue> items = new ArrayList<>(node.size());
            for (JsonNode child : node) {
                items.add(fromNode(child));
            }
            return new JsonValue.JsonArray(items);
        }
        if (node.isObject()) {
            LinkedHashMap<String, JsonValue> fields = new LinkedHashMap<>(node.size());
            for (Map.Entry<String, JsonNode> entry : node.properties()) {
                fields.put(entry.getKey(), fromNode(entry.getValue()));
            }
            return new JsonValue.JsonObject(fields);
        }
        throw new IllegalArgumentException("Unsupported JSON node type: " + node.getNodeType());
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

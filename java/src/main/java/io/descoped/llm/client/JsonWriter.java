package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.math.BigDecimal;
import java.math.MathContext;
import java.util.Base64;
import java.util.List;
import org.jspecify.annotations.Nullable;

/**
 * Writes the fields of one JSON object in the JSON form ({@code spec/v0.3.md} §1.5); {@link
 * JsonFields} reads them.
 */
final class JsonWriter {
    private static final MathContext ONE_DIGIT = new MathContext(1);

    private final JsonValue.JsonObject.Builder out = JsonValue.objectBuilder();

    /** A string, a number, a boolean, a JSON value or a list of them; {@code null} is left out. */
    JsonWriter put(String key, @Nullable Object value) {
        if (value != null) {
            out.put(key, JsonValue.fromJava(value));
        }
        return this;
    }

    /** The bytes as base64. */
    JsonWriter bytes(String key, byte[] value) {
        out.put(key, Base64.getEncoder().encodeToString(value));
        return this;
    }

    /** A list whose default is empty, which is left out. */
    JsonWriter nonEmpty(String key, List<?> values) {
        return put(key, values.isEmpty() ? null : values);
    }

    /** An object whose default is empty, which is left out. */
    JsonWriter nonEmpty(String key, JsonValue.JsonObject value) {
        return put(key, value.isEmpty() ? null : value);
    }

    /** A flag whose default is {@code false}, which is left out. */
    JsonWriter flag(String key, boolean value) {
        return put(key, value ? Boolean.TRUE : null);
    }

    JsonWriter route(@Nullable UpstreamRoute route) {
        return put("upstream_route", route == null ? null : route.toJson());
    }

    JsonValue.JsonObject build() {
        return out.build();
    }

    /** The decimal with the fewest digits that is {@code value} as binary32. */
    static JsonValue number(float value) {
        BigDecimal decimal = new BigDecimal(Float.toString(value));
        // Float.toString writes two digits where one is enough: 1.4E-45 for 1E-45.
        BigDecimal oneDigit = decimal.round(ONE_DIGIT);
        return JsonValue.JsonNumber.ofBigDecimal(
                oneDigit.floatValue() == value ? oneDigit : decimal);
    }
}

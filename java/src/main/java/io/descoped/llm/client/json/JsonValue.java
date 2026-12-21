package io.descoped.llm.client.json;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/**
 * Closed, immutable JSON value AST avoiding any third-party JSON library leakage in the public API.
 */
public sealed interface JsonValue
        permits JsonValue.JsonNull,
                JsonValue.JsonBool,
                JsonValue.JsonNumber,
                JsonValue.JsonString,
                JsonValue.JsonArray,
                JsonValue.JsonObject {

    /** Singleton JSON {@code null} value. */
    JsonNull NULL = new JsonNull();

    /**
     * Returns this value as a {@link JsonObject} if it is an object.
     *
     * @return optional JSON object
     */
    default Optional<JsonObject> asObject() {
        return this instanceof JsonObject obj ? Optional.of(obj) : Optional.empty();
    }

    /**
     * Returns this value as a {@link JsonArray} if it is an array.
     *
     * @return optional JSON array
     */
    default Optional<JsonArray> asArray() {
        return this instanceof JsonArray arr ? Optional.of(arr) : Optional.empty();
    }

    /**
     * Returns this value as a string if it is a JSON string.
     *
     * @return optional string
     */
    default Optional<String> asString() {
        return this instanceof JsonString str ? Optional.of(str.value()) : Optional.empty();
    }

    /**
     * Returns this value as a boolean if it is a JSON boolean.
     *
     * @return optional boolean
     */
    default Optional<Boolean> asBoolean() {
        return this instanceof JsonBool b ? Optional.of(b.value()) : Optional.empty();
    }

    /**
     * Returns this value as a {@link JsonNumber} if it is a JSON number.
     *
     * @return optional number
     */
    default Optional<JsonNumber> asNumber() {
        return this instanceof JsonNumber n ? Optional.of(n) : Optional.empty();
    }

    /**
     * Returns {@code true} if this value is JSON {@code null}.
     *
     * @return {@code true} for {@link JsonNull}
     */
    default boolean isNull() {
        return this instanceof JsonNull;
    }

    /**
     * Creates a {@link JsonBool} value.
     *
     * @param value boolean value
     * @return JSON boolean
     */
    static JsonBool of(boolean value) {
        return new JsonBool(value);
    }

    /**
     * Creates a {@link JsonNumber} from a {@code long}.
     *
     * @param value integral value
     * @return JSON number
     */
    static JsonNumber of(long value) {
        return JsonNumber.ofLong(value);
    }

    /**
     * Creates a {@link JsonNumber} from a finite {@code double}.
     *
     * @param value floating-point value
     * @return JSON number
     */
    static JsonNumber of(double value) {
        return JsonNumber.ofDouble(value);
    }

    /**
     * Creates a {@link JsonString} value.
     *
     * @param value string value
     * @return JSON string
     */
    static JsonString of(String value) {
        return new JsonString(value);
    }

    /**
     * Creates a {@link JsonArray} from a list of elements.
     *
     * @param elements list of elements
     * @return JSON array
     */
    static JsonArray array(List<JsonValue> elements) {
        return new JsonArray(elements);
    }

    /**
     * Creates a {@link JsonArray} from varargs elements.
     *
     * @param elements array elements
     * @return JSON array
     */
    static JsonArray array(JsonValue... elements) {
        return new JsonArray(List.of(elements));
    }

    /**
     * Creates an empty {@link JsonObject}.
     *
     * @return empty JSON object
     */
    static JsonObject emptyObject() {
        return JsonObject.EMPTY;
    }

    /**
     * Creates a {@link JsonObject.Builder}.
     *
     * @return new object builder
     */
    static JsonObject.Builder objectBuilder() {
        return new JsonObject.Builder();
    }

    /**
     * Converts a plain Java object tree ({@code null}, {@code Boolean}, {@code Number},
     * {@code String}, {@code List<?>}, {@code Map<?, ?>}, or {@code JsonValue}) into a {@link JsonValue}.
     *
     * @param value plain Java value
     * @return converted JSON value
     * @throws IllegalArgumentException if an unsupported object type (including credentials) is passed
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    static JsonValue fromJava(@Nullable Object value) {
        if (value == null) {
            return NULL;
        }
        if (value instanceof JsonValue jv) {
            return jv;
        }
        if (value instanceof Boolean b) {
            return new JsonBool(b);
        }
        if (value instanceof String s) {
            return new JsonString(s);
        }
        if (value instanceof Byte || value instanceof Short || value instanceof Integer || value instanceof Long) {
            return JsonNumber.ofLong(((Number) value).longValue());
        }
        if (value instanceof Float || value instanceof Double) {
            return JsonNumber.ofDouble(((Number) value).doubleValue());
        }
        if (value instanceof BigInteger bi) {
            return JsonNumber.ofBigInteger(bi);
        }
        if (value instanceof BigDecimal bd) {
            return JsonNumber.ofBigDecimal(bd);
        }
        if (value instanceof List<?> list) {
            List<JsonValue> out = new ArrayList<>(list.size());
            for (Object item : list) {
                out.add(fromJava(item));
            }
            return new JsonArray(out);
        }
        if (value instanceof Map<?, ?> map) {
            LinkedHashMap<String, JsonValue> out = LinkedHashMap.newLinkedHashMap(map.size());
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                if (!(entry.getKey() instanceof String key)) {
                    throw new IllegalArgumentException("JSON object keys must be strings");
                }
                out.put(key, fromJava(entry.getValue()));
            }
            return new JsonObject(out);
        }
        throw new IllegalArgumentException("Unsupported JSON value type: " + value.getClass().getName());
    }

    /** JSON {@code null}. */
    record JsonNull() implements JsonValue {}

    /**
     * JSON boolean.
     *
     * @param value boolean value
     */
    record JsonBool(boolean value) implements JsonValue {}

    /**
     * JSON number preserving exact integral vs floating-point representation for RFC 8785 JCS and
     * wire parity.
     */
    final class JsonNumber implements JsonValue {
        private final @Nullable Long longVal;
        private final @Nullable Double doubleVal;
        private final @Nullable BigDecimal bigDecimalVal;

        private JsonNumber(
                @Nullable Long longVal,
                @Nullable Double doubleVal,
                @Nullable BigDecimal bigDecimalVal) {
            this.longVal = longVal;
            this.doubleVal = doubleVal;
            this.bigDecimalVal = bigDecimalVal;
        }

        /**
         * Creates an integral JSON number.
         *
         * @param value long value
         * @return JSON number
         */
        public static JsonNumber ofLong(long value) {
            return new JsonNumber(value, null, null);
        }

        /**
         * Creates a floating-point JSON number.
         *
         * @param value finite double value
         * @return JSON number
         */
        public static JsonNumber ofDouble(double value) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("JSON number must be finite");
            }
            return new JsonNumber(null, value, null);
        }

        /**
         * Creates a JSON number from a {@link BigInteger}.
         *
         * @param value big integer
         * @return JSON number
         */
        public static JsonNumber ofBigInteger(BigInteger value) {
            Objects.requireNonNull(value, "value");
            try {
                return ofLong(value.longValueExact());
            } catch (ArithmeticException _) {
                return new JsonNumber(null, null, new BigDecimal(value));
            }
        }

        /**
         * Creates a JSON number from a {@link BigDecimal}.
         *
         * @param value big decimal
         * @return JSON number
         */
        public static JsonNumber ofBigDecimal(BigDecimal value) {
            Objects.requireNonNull(value, "value");
            return new JsonNumber(null, null, value);
        }

        /**
         * Returns whether this number is stored as an exact {@code long}.
         *
         * @return {@code true} if stored as exact {@code long}
         */
        public boolean isIntegral() {
            if (longVal != null) {
                return true;
            }
            if (bigDecimalVal != null) {
                return bigDecimalVal.stripTrailingZeros().scale() <= 0;
            }
            return false;
        }

        /**
         * Returns the exact {@code long} value if representable as an integer.
         *
         * @return optional exact long
         */
        public Optional<Long> exactLong() {
            if (longVal != null) {
                return Optional.of(longVal);
            }
            if (bigDecimalVal != null) {
                try {
                    return Optional.of(bigDecimalVal.longValueExact());
                } catch (ArithmeticException _) {
                    return Optional.empty();
                }
            }
            return Optional.empty();
        }

        /**
         * Returns the value as a {@code long}.
         *
         * @return long value
         */
        public long longValue() {
            if (longVal != null) {
                return longVal;
            }
            if (doubleVal != null) {
                return doubleVal.longValue();
            }
            return bigDecimalVal.longValue();
        }

        /**
         * Returns the value as a {@code double}.
         *
         * @return double value
         */
        public double doubleValue() {
            if (doubleVal != null) {
                return doubleVal;
            }
            if (longVal != null) {
                return longVal.doubleValue();
            }
            return bigDecimalVal.doubleValue();
        }

        /**
         * Returns the exact decimal string if backed by a {@link BigDecimal}, otherwise standard representation.
         *
         * @return decimal string
         */
        public String decimalString() {
            if (longVal != null) {
                return Long.toString(longVal);
            }
            if (bigDecimalVal != null) {
                return bigDecimalVal.toPlainString();
            }
            return BigDecimal.valueOf(doubleVal).toPlainString();
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) {
                return true;
            }
            if (!(o instanceof JsonNumber other)) {
                return false;
            }
            if (this.longVal != null && other.longVal != null) {
                return this.longVal.equals(other.longVal);
            }
            return Double.compare(this.doubleValue(), other.doubleValue()) == 0
                    || (this.bigDecimalVal != null
                            && other.bigDecimalVal != null
                            && this.bigDecimalVal.compareTo(other.bigDecimalVal) == 0);
        }

        @Override
        public int hashCode() {
            if (longVal != null) {
                return Double.hashCode(longVal.doubleValue());
            }
            return Double.hashCode(doubleValue());
        }

        @Override
        public String toString() {
            return decimalString();
        }
    }

    /**
     * JSON string.
     *
     * @param value string value
     */
    record JsonString(String value) implements JsonValue {
        /**
         * Compact constructor verifying non-null string.
         *
         * @param value string value
         */
        public JsonString {
            Objects.requireNonNull(value, "value");
        }
    }

    /**
     * Immutable JSON array.
     *
     * @param elements unmodifiable list of elements
     */
    record JsonArray(List<JsonValue> elements) implements JsonValue {
        /**
         * Compact constructor making a defensive unmodifiable copy.
         *
         * @param elements list of elements
         */
        public JsonArray {
            Objects.requireNonNull(elements, "elements");
            elements = Collections.unmodifiableList(new ArrayList<>(elements));
        }

        /**
         * Returns the number of elements in this array.
         *
         * @return array size
         */
        public int size() {
            return elements.size();
        }

        /**
         * Returns whether this array is empty.
         *
         * @return {@code true} if empty
         */
        public boolean isEmpty() {
            return elements.isEmpty();
        }

        /**
         * Returns the element at {@code index}.
         *
         * @param index element index
         * @return element
         */
        public JsonValue get(int index) {
            return elements.get(index);
        }
    }

    /**
     * Immutable JSON object preserving insertion order.
     *
     * @param fields unmodifiable map of field names to values
     */
    record JsonObject(Map<String, JsonValue> fields) implements JsonValue {
        /** Empty JSON object singleton. */
        public static final JsonObject EMPTY = new JsonObject(Map.of());

        /**
         * Compact constructor making a defensive insertion-order copy.
         *
         * @param fields field map
         */
        public JsonObject {
            Objects.requireNonNull(fields, "fields");
            LinkedHashMap<String, JsonValue> copy = LinkedHashMap.newLinkedHashMap(fields.size());
            for (Map.Entry<String, JsonValue> entry : fields.entrySet()) {
                Objects.requireNonNull(entry.getKey(), "field key");
                copy.put(entry.getKey(), entry.getValue() == null ? NULL : entry.getValue());
            }
            fields = Collections.unmodifiableMap(copy);
        }

        /**
         * Returns the field value for {@code key}, or {@code null} if absent.
         *
         * @param key field name
         * @return field value or {@code null}
         */
        @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
        public @Nullable JsonValue get(String key) {
            return fields.get(key);
        }

        /**
         * Returns an optional field value for {@code key}.
         *
         * @param key field name
         * @return optional field value
         */
        public Optional<JsonValue> optional(String key) {
            return Optional.ofNullable(fields.get(key));
        }

        /**
         * Returns whether {@code key} is present in this object.
         *
         * @param key field name
         * @return {@code true} if present
         */
        public boolean containsKey(String key) {
            return fields.containsKey(key);
        }

        /**
         * Returns whether this object has no fields.
         *
         * @return {@code true} if empty
         */
        public boolean isEmpty() {
            return fields.isEmpty();
        }

        /**
         * Returns an optional non-null string field.
         *
         * @param key field name
         * @return optional string value
         */
        public Optional<String> getString(String key) {
            JsonValue v = fields.get(key);
            return v instanceof JsonString s ? Optional.of(s.value()) : Optional.empty();
        }

        /**
         * Returns an optional non-null object field.
         *
         * @param key field name
         * @return optional object value
         */
        public Optional<JsonObject> getObject(String key) {
            JsonValue v = fields.get(key);
            return v instanceof JsonObject o ? Optional.of(o) : Optional.empty();
        }

        /**
         * Returns an optional non-null array field.
         *
         * @param key field name
         * @return optional array value
         */
        public Optional<JsonArray> getArray(String key) {
            JsonValue v = fields.get(key);
            return v instanceof JsonArray a ? Optional.of(a) : Optional.empty();
        }

        /**
         * Returns an optional non-null boolean field.
         *
         * @param key field name
         * @return optional boolean value
         */
        public Optional<Boolean> getBoolean(String key) {
            JsonValue v = fields.get(key);
            return v instanceof JsonBool b ? Optional.of(b.value()) : Optional.empty();
        }

        /**
         * Returns an optional non-null numeric field.
         *
         * @param key field name
         * @return optional number value
         */
        public Optional<JsonNumber> getNumber(String key) {
            JsonValue v = fields.get(key);
            return v instanceof JsonNumber n ? Optional.of(n) : Optional.empty();
        }

        /**
         * Returns an optional non-null {@code long} field.
         *
         * @param key field name
         * @return optional long value
         */
        public Optional<Long> getLong(String key) {
            return getNumber(key).flatMap(JsonNumber::exactLong);
        }

        /** Mutable builder for {@link JsonObject}. */
        public static final class Builder {
            private final LinkedHashMap<String, JsonValue> map = new LinkedHashMap<>();

            /** Creates an empty builder. */
            public Builder() {}

            /**
             * Puts a {@link JsonValue}.
             *
             * @param key field name
             * @param value field value (null maps to {@link JsonValue#NULL})
             * @return this builder
             */
            @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
            public Builder put(String key, @Nullable JsonValue value) {
                map.put(Objects.requireNonNull(key, "key"), value == null ? NULL : value);
                return this;
            }

            /**
             * Puts a string value.
             *
             * @param key field name
             * @param value string value (null maps to {@link JsonValue#NULL})
             * @return this builder
             */
            @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
            public Builder put(String key, @Nullable String value) {
                return put(key, value == null ? NULL : new JsonString(value));
            }

            /**
             * Puts a boolean value.
             *
             * @param key field name
             * @param value boolean value
             * @return this builder
             */
            public Builder put(String key, boolean value) {
                return put(key, new JsonBool(value));
            }

            /**
             * Puts a {@code long} value.
             *
             * @param key field name
             * @param value long value
             * @return this builder
             */
            public Builder put(String key, long value) {
                return put(key, JsonNumber.ofLong(value));
            }

            /**
             * Puts a {@code double} value.
             *
             * @param key field name
             * @param value finite double value
             * @return this builder
             */
            public Builder put(String key, double value) {
                return put(key, JsonNumber.ofDouble(value));
            }

            /**
             * Puts a null value.
             *
             * @param key field name
             * @return this builder
             */
            public Builder putNull(String key) {
                return put(key, NULL);
            }

            /**
             * Builds the immutable {@link JsonObject}.
             *
             * @return immutable JSON object
             */
            public JsonObject build() {
                return new JsonObject(map);
            }
        }
    }
}

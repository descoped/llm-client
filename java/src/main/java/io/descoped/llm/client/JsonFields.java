package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/** Strict reads of the fields of one JSON object, named {@code context} in the errors. */
record JsonFields(JsonValue.JsonObject object, String context) {

    /** The fields of {@code value}, which must be an object with no field outside {@code known}. */
    static JsonFields of(JsonValue value, String context, Set<String> known) {
        JsonValue.JsonObject object =
                value.asObject()
                        .orElseThrow(() -> refused(context + " must be a JSON object"));
        for (String key : object.fields().keySet()) {
            if (!known.contains(key)) {
                throw refused("unknown field '" + key + "' in " + context);
            }
        }
        return new JsonFields(object, context);
    }

    String string(String key) {
        return object.getString(key).orElseThrow(() -> mustBe(key, "a string"));
    }

    /** The value {@code key} of any JSON type, which must be present. */
    JsonValue value(String key) {
        JsonValue value = object.get(key);
        if (value == null) {
            throw refused(context + "." + key + " is required");
        }
        return value;
    }

    @Nullable String optionalString(String key) {
        return optional(key, JsonValue::asString, "a string");
    }

    @Nullable Boolean optionalBoolean(String key) {
        return optional(key, JsonValue::asBoolean, "a boolean");
    }

    JsonValue.JsonObject object(String key) {
        return object.getObject(key).orElseThrow(() -> mustBe(key, "a JSON object"));
    }

    JsonValue.@Nullable JsonObject optionalObject(String key) {
        return optional(key, JsonValue::asObject, "a JSON object");
    }

    ProviderKind provider() {
        try {
            return ProviderKind.fromWireValue(string("provider"));
        } catch (IllegalArgumentException ex) {
            throw refused(ex.getMessage());
        }
    }

    /** A non-negative count no larger than {@code max}. */
    @Nullable Long optionalCount(String key, long max) {
        return optional(
                key,
                value ->
                        value instanceof JsonValue.JsonNumber number
                                ? number.exactLong().filter(n -> n >= 0 && n <= max)
                                : Optional.empty(),
                "an integer from 0 to " + max);
    }

    @Nullable Double optionalNumber(String key) {
        return optional(
                key,
                value -> value.asNumber().map(JsonValue.JsonNumber::doubleValue),
                "a number");
    }

    @Nullable Integer optionalInt(String key) {
        Long count = optionalCount(key, Integer.MAX_VALUE);
        return count == null ? null : count.intValue();
    }

    <T> @Nullable List<T> optionalList(String key, Function<JsonValue, T> read) {
        JsonValue.JsonArray array = optional(key, JsonValue::asArray, "an array");
        return array == null ? null : array.elements().stream().map(read).toList();
    }

    @Nullable List<String> optionalStrings(String key) {
        return optionalList(
                key,
                value -> value.asString().orElseThrow(() -> mustBe(key, "an array of strings")));
    }

    /** The list {@code key}; empty when it is absent or null, where absent and empty mean one. */
    <T> List<T> listOrEmpty(String key, Function<JsonValue, T> read) {
        List<T> values = optionalList(key, read);
        return values == null ? List.of() : values;
    }

    /** The strings {@code key}; empty when it is absent or null. */
    List<String> stringsOrEmpty(String key) {
        List<String> values = optionalStrings(key);
        return values == null ? List.of() : values;
    }

    /** The object {@code key}; empty when it is absent or null. */
    JsonValue.JsonObject objectOrEmpty(String key) {
        JsonValue.JsonObject value = optionalObject(key);
        return value == null ? JsonValue.JsonObject.EMPTY : value;
    }

    /** The list {@code key}, which must be present. */
    <T> List<T> list(String key, Function<JsonValue, T> read) {
        List<T> values = optionalList(key, read);
        if (values == null) {
            throw mustBe(key, "an array");
        }
        return values;
    }

    List<String> strings(String key) {
        List<String> values = optionalStrings(key);
        if (values == null) {
            throw mustBe(key, "an array of strings");
        }
        return values;
    }

    private <T> @Nullable T optional(
            String key, Function<JsonValue, Optional<T>> read, String what) {
        JsonValue value = object.get(key);
        if (value == null || value.isNull()) {
            return null;
        }
        return read.apply(value).orElseThrow(() -> mustBe(key, what));
    }

    private LlmProviderException mustBe(String key, String what) {
        return refused(context + "." + key + " must be " + what);
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

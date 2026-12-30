package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonValue;
import java.util.Base64;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/** Strict reads of the fields of one JSON object, named {@code context} in the errors. */
record JsonFields(JsonValue.JsonObject object, String context) {

    /**
     * The largest value of an integer that is not a count a caller sets: the largest that every JSON
     * reader holds exactly (RFC 8259 §6, spec §1.5).
     */
    static final long MAX_INTEGER = (1L << 53) - 1;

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
            return ProviderKind.fromWireValue(string(SharedKeys.PROVIDER));
        } catch (IllegalArgumentException ex) {
            throw refused(ex.getMessage());
        }
    }

    /** A non-negative integer no larger than {@code max}. */
    private @Nullable Long optionalCount(String key, long max) {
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
                value ->
                        value.asNumber()
                                .map(JsonValue.JsonNumber::doubleValue)
                                .filter(Double::isFinite),
                "a finite number");
    }

    double number(String key) {
        Double number = optionalNumber(key);
        if (number == null) {
            throw mustBe(key, "a finite number");
        }
        return number;
    }

    /** An integer from 0 to {@link #MAX_INTEGER}, which must be present. */
    long count(String key) {
        Long count = optionalCount(key);
        if (count == null) {
            throw mustBe(key, "an integer from 0 to " + MAX_INTEGER);
        }
        return count;
    }

    @Nullable Long optionalCount(String key) {
        return optionalCount(key, MAX_INTEGER);
    }

    /** The bytes of base64 text as an encoder writes it, padding included. */
    byte[] bytes(String key) {
        String text = string(key);
        try {
            byte[] bytes = Base64.getDecoder().decode(text);
            // The decoder takes text without padding and leftover bits, so the bytes are written back.
            if (Base64.getEncoder().encodeToString(bytes).equals(text)) {
                return bytes;
            }
        } catch (IllegalArgumentException _) {
            // Refused below.
        }
        throw mustBe(key, "base64 with padding");
    }

    /** The object {@code key} as {@code read} reads it, or {@code null} when it is absent or null. */
    <T> @Nullable T optionalOf(String key, Function<JsonValue, T> read) {
        JsonValue.JsonObject value = optionalObject(key);
        return value == null ? null : read.apply(value);
    }

    @Nullable UpstreamRoute route() {
        return optionalOf("upstream_route", UpstreamRoute::fromJson);
    }

    /** The member of a closed vocabulary that the string {@code key} names. */
    <T> @Nullable T optionalMember(String key, Function<String, T> read) {
        String name = optionalString(key);
        return name == null ? null : member(name, read);
    }

    /** The members of a closed vocabulary that the strings {@code key} name. */
    <T> @Nullable List<T> optionalMembers(String key, Function<String, T> read) {
        List<String> names = optionalStrings(key);
        return names == null ? null : names.stream().map(name -> member(name, read)).toList();
    }

    /** The members of a closed vocabulary; empty when {@code key} is absent or null. */
    <T> List<T> membersOrEmpty(String key, Function<String, T> read) {
        List<T> members = optionalMembers(key, read);
        return members == null ? List.of() : members;
    }

    private static <T> T member(String name, Function<String, T> read) {
        try {
            return read.apply(name);
        } catch (IllegalArgumentException ex) {
            throw refused(ex.getMessage());
        }
    }

    /** A count that a caller sets (spec §2.4). */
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

    @Nullable List<Double> optionalNumbers(String key) {
        return optionalList(
                key,
                value ->
                        value.asNumber()
                                .map(JsonValue.JsonNumber::doubleValue)
                                .filter(Double::isFinite)
                                .orElseThrow(() -> mustBe(key, "an array of finite numbers")));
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

    static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

package io.descoped.llm.client.internal.adapters;

import static io.descoped.llm.client.internal.CodePointOrder.CODE_POINT_ORDER;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonValue;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.function.BiConsumer;

/**
 * Adds a request's {@code provider_options} to the body the adapter built ({@code spec/v0.1.md} §7,
 * Provider options): an option adds a field and never replaces one.
 */
final class ProviderOptions {
    private ProviderOptions() {}

    /** The JSON body with the options in it. */
    static JsonValue.JsonObject addTo(JsonValue.JsonObject body, JsonValue.JsonObject options) {
        refuseStream(options);
        return merge(body, options, "");
    }

    /**
     * Gives the options as the text parts of a {@code multipart/form-data} body, in order.
     *
     * @param taken the names of the parts the body already has
     * @param part takes the name and the text of each part
     */
    static void forEachPart(
            JsonValue.JsonObject options, Set<String> taken, BiConsumer<String, String> part) {
        refuseStream(options);
        Map<String, JsonValue> sorted = new TreeMap<>(CODE_POINT_ORDER);
        sorted.putAll(options.fields());
        sorted.forEach(
                (name, value) -> {
                    if (name.isEmpty() || name.chars().anyMatch(c -> "\"\r\n".indexOf(c) >= 0)) {
                        throw refused(
                                "has the key "
                                        + AdapterSupport.jsonInString(JsonValue.of(name))
                                        + ", which cannot name a part of a form");
                    }
                    if (taken.contains(name)) {
                        throw takenByLibrary(name);
                    }
                    List<JsonValue> values =
                            value instanceof JsonValue.JsonArray(var elements)
                                    ? elements
                                    : List.of(value);
                    values.forEach(
                            v ->
                                    part.accept(
                                            name,
                                            v.asString()
                                                    .orElseGet(
                                                            () -> AdapterSupport.jsonInString(v))));
                });
    }

    /** The call decides how the answer is read. */
    private static void refuseStream(JsonValue.JsonObject options) {
        if (options.containsKey("stream")) {
            throw refused("must not hold stream: the call decides whether it streams");
        }
    }

    private static JsonValue.JsonObject merge(
            JsonValue.JsonObject body, JsonValue.JsonObject options, String path) {
        Map<String, JsonValue> merged = new LinkedHashMap<>(body.fields());
        options.fields()
                .forEach(
                        (key, option) -> {
                            JsonValue found = merged.get(key);
                            if (found == null) {
                                merged.put(key, option);
                            } else if (found instanceof JsonValue.JsonObject inner
                                    && option instanceof JsonValue.JsonObject more) {
                                merged.put(key, merge(inner, more, path + key + "."));
                            } else {
                                throw takenByLibrary(path + key);
                            }
                        });
        return new JsonValue.JsonObject(merged);
    }

    private static LlmProviderException takenByLibrary(String key) {
        return refused("holds " + key + ", which the request already sets");
    }

    private static LlmProviderException refused(String why) {
        return new LlmProviderError.Configuration("request.provider_options " + why).toException();
    }
}

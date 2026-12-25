package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * How a provider's {@code usage} of a chat answer is read.
 *
 * @param counts reads the counts; {@code null} when there is none
 * @param named the fields that a count or the service tier is read from, which {@code vendor} leaves
 *     out ({@code spec/v0.3.md} §2.4): a whole field, or with names the ones of an object
 */
record UsageForm(
        Function<JsonValue.JsonObject, @Nullable TokenUsage> counts, Map<String, List<String>> named) {

    /** The usage of a unary answer, or {@code null} when it has no count. */
    @Nullable TokenUsage read(Optional<JsonValue.JsonObject> usage) {
        return usage.isEmpty() ? null : withVendor(usage.get(), usage.get());
    }

    /** The counts of {@code usage} with the {@code vendor} of {@code fields}. */
    @Nullable TokenUsage withVendor(JsonValue.JsonObject usage, JsonValue.JsonObject fields) {
        TokenUsage read = counts.apply(usage);
        if (read == null) {
            return null;
        }
        JsonValue.JsonObject.Builder vendor = JsonValue.objectBuilder();
        fields.fields().forEach((name, value) -> kept(name, value).ifPresent(v -> vendor.put(name, v)));
        return new TokenUsage(
                read.inputTokens(),
                read.outputTokens(),
                read.cachedTokens(),
                read.cacheWriteTokens(),
                read.webSearchRequests(),
                vendor.build());
    }

    private Optional<JsonValue> kept(String name, JsonValue value) {
        List<String> inner = named.get(name);
        if (inner == null) {
            return Optional.of(value);
        }
        if (inner.isEmpty() || !(value instanceof JsonValue.JsonObject object)) {
            return Optional.empty();
        }
        JsonValue.JsonObject.Builder rest = JsonValue.objectBuilder();
        object.fields().entrySet().stream()
                .filter(field -> !inner.contains(field.getKey()))
                .forEach(field -> rest.put(field.getKey(), field.getValue()));
        return Optional.<JsonValue>of(rest.build()).filter(left -> !JsonValue.emptyObject().equals(left));
    }
}

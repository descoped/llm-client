package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.json.JsonValue;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/** What the events of one chat stream have said of its usage and its service tier so far. */
final class StreamUsage {
    private final UsageForm form;
    private final Map<String, JsonValue> counts = new LinkedHashMap<>();
    private final Map<String, JsonValue> fields = new LinkedHashMap<>();
    private @Nullable String serviceTier;

    StreamUsage(UsageForm form) {
        this.form = form;
    }

    /** Reads a later {@code usage} object together with the earlier ones. */
    void add(JsonValue.JsonObject usage) {
        AdapterSupport.mergeCounts(counts, usage);
        mergeFields(fields, usage);
    }

    /** Notes the tier an event names; an event that names none leaves the earlier one. */
    void nameTier(Optional<String> tier) {
        tier.ifPresent(name -> serviceTier = name);
    }

    @Nullable String serviceTier() {
        return serviceTier;
    }

    /** The counts so far, as an observer and a limiter get them. */
    @Nullable TokenUsage counts() {
        return form.counts().apply(new JsonValue.JsonObject(counts));
    }

    @Nullable TokenUsage read() {
        return form.withVendor(new JsonValue.JsonObject(counts), new JsonValue.JsonObject(fields));
    }

    /**
     * Takes the fields of {@code next}, the later of two {@code usage} objects of one stream, into
     * {@code fields}: a value replaces the earlier one of its name, {@code null} replaces nothing, and
     * an object is read together with the earlier one (spec §7).
     */
    private static void mergeFields(Map<String, JsonValue> fields, JsonValue.JsonObject next) {
        next.fields()
                .forEach(
                        (name, value) -> {
                            if (value instanceof JsonValue.JsonObject nested) {
                                Map<String, JsonValue> held = new LinkedHashMap<>();
                                if (fields.get(name) instanceof JsonValue.JsonObject(var earlier)) {
                                    held.putAll(earlier);
                                }
                                mergeFields(held, nested);
                                fields.put(name, new JsonValue.JsonObject(held));
                            } else if (!value.isNull() || !fields.containsKey(name)) {
                                fields.put(name, value);
                            }
                        });
    }
}

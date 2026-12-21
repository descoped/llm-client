package io.descoped.llm.client.cassette;

import io.descoped.llm.client.ProviderCapability;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Cross-language deterministic VCR cassette ({@code spec/v0.1.md} §6.4).
 *
 * @param scenario human-readable scenario identifier
 * @param capabilities advertised capabilities of the recorded provider
 * @param entries ordered recorded exchanges
 */
public record LlmCassette(
        String scenario, Set<ProviderCapability> capabilities, List<CassetteEntry> entries) {

    private static final String SCENARIO_KEY = "scenario";
    private static final String CAPABILITIES_KEY = "capabilities";
    private static final String ENTRIES_KEY = "entries";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(SCENARIO_KEY, CAPABILITIES_KEY, ENTRIES_KEY);

    /** Compact constructor creating defensive immutable copies. */
    public LlmCassette {
        Objects.requireNonNull(scenario, SCENARIO_KEY);
        capabilities =
                capabilities == null || capabilities.isEmpty()
                        ? Set.of()
                        : Collections.unmodifiableSet(EnumSet.copyOf(capabilities));
        entries = entries == null ? List.of() : List.copyOf(entries);
    }

    /**
     * Serializes this cassette to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        List<JsonValue> caps = new ArrayList<>(capabilities.size());
        for (ProviderCapability c : capabilities) {
            caps.add(JsonValue.of(c.wireValue()));
        }
        List<JsonValue> entryVals = new ArrayList<>(entries.size());
        for (CassetteEntry e : entries) {
            entryVals.add(e.toJson());
        }
        return JsonValue.objectBuilder()
                .put(SCENARIO_KEY, scenario)
                .put(CAPABILITIES_KEY, JsonValue.array(caps))
                .put(ENTRIES_KEY, JsonValue.array(entryVals))
                .build();
    }

    /**
     * Strictly parses an {@link LlmCassette} from JSON.
     *
     * @param value JSON object
     * @return cassette
     */
    public static LlmCassette fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmCassette must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in LlmCassette")
                        .toException();
            }
        }
        String scenario =
                obj.getString(SCENARIO_KEY)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmCassette missing 'scenario'")
                                                .toException());
        JsonValue.JsonArray capsArr =
                obj.getArray(CAPABILITIES_KEY)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmCassette missing 'capabilities'")
                                                .toException());
        EnumSet<ProviderCapability> caps = EnumSet.noneOf(ProviderCapability.class);
        for (JsonValue item : capsArr.elements()) {
            String s =
                    item.asString()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "LlmCassette.capabilities entries must be strings")
                                                    .toException());
            try {
                caps.add(ProviderCapability.fromWireValue(s));
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Configuration(ex.getMessage()).toException();
            }
        }
        JsonValue.JsonArray entriesArr =
                obj.getArray(ENTRIES_KEY)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmCassette missing 'entries'")
                                                .toException());
        List<CassetteEntry> entries = new ArrayList<>(entriesArr.size());
        for (JsonValue item : entriesArr.elements()) {
            entries.add(CassetteEntry.fromJson(item));
        }
        return new LlmCassette(scenario, caps, entries);
    }
}

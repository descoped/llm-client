package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Gives the model the provider's own actions on a screen, which the caller carries out ({@code
 * spec/v0.1.md} §2.4).
 *
 * @param environment the screen the caller has
 * @param excludedActions actions the model may not take, by the provider's own names (default
 *     empty; omitted from the JSON form when empty)
 */
public record ComputerUse(ComputerEnvironment environment, List<String> excludedActions) {
    private static final String ENVIRONMENT = "environment";
    private static final String EXCLUDED_ACTIONS = "excluded_actions";

    /** Compact constructor checking the environment and copying the actions defensively. */
    public ComputerUse {
        Objects.requireNonNull(environment, ENVIRONMENT);
        excludedActions = excludedActions == null ? List.of() : List.copyOf(excludedActions);
    }

    /**
     * Gives the model every action of the environment.
     *
     * @param environment the screen the caller has
     */
    public ComputerUse(ComputerEnvironment environment) {
        this(environment, List.of());
    }

    /**
     * Serializes to the canonical JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder().put(ENVIRONMENT, environment.wireValue());
        if (!excludedActions.isEmpty()) {
            b.put(
                    EXCLUDED_ACTIONS,
                    JsonValue.array(
                            excludedActions.stream().<JsonValue>map(JsonValue::of).toList()));
        }
        return b.build();
    }

    /**
     * Strictly parses from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed computer use
     */
    public static ComputerUse fromJson(JsonValue value) {
        JsonFields fields =
                JsonFields.of(value, "ComputerUse", Set.of(ENVIRONMENT, EXCLUDED_ACTIONS));
        try {
            return new ComputerUse(
                    ComputerEnvironment.fromWireValue(fields.string(ENVIRONMENT)),
                    Objects.requireNonNullElse(
                            fields.optionalStrings(EXCLUDED_ACTIONS), List.of()));
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Configuration(ex.getMessage()).toException();
        }
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * What the questions of a {@link DecisionRequest} are about, a closed union of two kinds ({@code
 * spec/v0.1.md} §7.6).
 */
public sealed interface DecisionState permits DecisionState.Text, DecisionState.Json {

    /**
     * Creates a state as text.
     *
     * @param text the state
     * @return text state
     */
    static Text text(String text) {
        return new Text(text);
    }

    /**
     * Creates a state as JSON.
     *
     * @param value a JSON object or array
     * @return JSON state
     */
    static Json json(JsonValue value) {
        return new Json(value);
    }

    /**
     * Strictly parses a state from JSON, refusing unknown fields and kinds.
     *
     * @param value JSON object
     * @return the state
     */
    static DecisionState fromJson(JsonValue value) {
        String kind =
                value.asObject()
                        .flatMap(object -> object.getString("kind"))
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "DecisionState must be a JSON object with a string kind")
                                                .toException());
        return switch (kind) {
            case "text" ->
                    new Text(
                            JsonFields.of(value, "DecisionState", Set.of("kind", "text"))
                                    .string("text"));
            case "json" -> {
                JsonFields fields = JsonFields.of(value, "DecisionState", Set.of("kind", "value"));
                JsonValue state = fields.object().get("value");
                if (state == null) {
                    throw new LlmProviderError.Configuration("DecisionState.value is required")
                            .toException();
                }
                yield new Json(state);
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown DecisionState kind '" + kind + "'")
                            .toException();
        };
    }

    /**
     * The state as text.
     *
     * @param text the state
     */
    record Text(String text) implements DecisionState {
        /** Compact constructor checking the text. */
        public Text {
            Objects.requireNonNull(text, "text");
        }
    }

    /**
     * The state as a JSON object or array.
     *
     * @param value the state
     */
    record Json(JsonValue value) implements DecisionState {
        /** Compact constructor checking the value. */
        public Json {
            Objects.requireNonNull(value, "value");
        }
    }
}

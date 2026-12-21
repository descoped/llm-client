package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * What the questions of a {@link DecisionRequest} are about, a closed union of three kinds
 * ({@code spec/v0.1.md} §7.6).
 */
public sealed interface DecisionState
        permits DecisionState.Text, DecisionState.Json, DecisionState.Parts {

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
     * Creates a state of texts, JSON values and images together; an image alone is one part.
     *
     * @param parts the parts, in the order the model reads them
     * @return state of parts
     */
    static Parts parts(List<StatePart> parts) {
        return new Parts(parts);
    }

    /**
     * Creates a state of texts, JSON values and images together; an image alone is one part.
     *
     * @param parts the parts, in the order the model reads them
     * @return state of parts
     */
    static Parts parts(StatePart... parts) {
        return new Parts(List.of(parts));
    }

    /**
     * Serializes this state to its canonical {@link JsonValue.JsonObject} representation.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Text(var text) ->
                    JsonValue.objectBuilder().put("kind", "text").put("text", text).build();
            case Json(var value) ->
                    JsonValue.objectBuilder().put("kind", "json").put("value", value).build();
            case Parts(var parts) ->
                    JsonValue.objectBuilder()
                            .put("kind", "parts")
                            .put(
                                    "parts",
                                    new JsonValue.JsonArray(
                                            parts.stream()
                                                    .map(part -> (JsonValue) part.toJson())
                                                    .toList()))
                            .build();
        };
    }

    /**
     * Strictly parses a state from JSON, refusing unknown fields and kinds, in a part too.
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
            case "json" ->
                    new Json(
                            JsonFields.of(value, "DecisionState", Set.of("kind", "value"))
                                    .value("value"));
            case "parts" ->
                    new Parts(
                            JsonFields.of(value, "DecisionState", Set.of("kind", "parts"))
                                    .list("parts", StatePart::fromJson));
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

    /**
     * Texts, JSON values and images together, in the order given. Refused where {@link
     * DecisionCapabilities#stateParts()} is {@code false}.
     *
     * @param parts the parts, at least one
     */
    record Parts(List<StatePart> parts) implements DecisionState {
        /** Compact constructor taking an immutable copy of the parts. */
        public Parts {
            parts = List.copyOf(Objects.requireNonNull(parts, "parts"));
        }
    }
}

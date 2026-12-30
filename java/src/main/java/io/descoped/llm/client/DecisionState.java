package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * What the questions of a {@link DecisionRequest} are about, a closed union of three kinds
 * ({@code spec/v0.3.md} §7.6).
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
     * Serializes this state to its JSON form.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonWriter out = new JsonWriter();
        switch (this) {
            case Text(var text) -> out.put("kind", "text").put("text", text);
            case Json(var value) -> out.put("kind", "json").put(Json.VALUE_KEY, value);
            case Parts(var parts) ->
                    out.put("kind", "parts")
                            .put(Parts.PARTS_KEY, parts.stream().map(StatePart::toJson).toList());
        }
        return out.build();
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
                    new Text(read(value, Set.of("kind", "text")).string("text"));
            case "json" ->
                    new Json(
                            read(value, Set.of("kind", Json.VALUE_KEY)).value(Json.VALUE_KEY));
            case "parts" ->
                    new Parts(
                            read(value, Set.of("kind", Parts.PARTS_KEY))
                                    .list(Parts.PARTS_KEY, StatePart::fromJson));
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown DecisionState kind '" + kind + "'")
                            .toException();
        };
    }

    private static JsonFields read(JsonValue value, Set<String> known) {
        return JsonFields.of(value, "DecisionState", known);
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
        private static final String VALUE_KEY = "value";

        /** Compact constructor checking the value. */
        public Json {
            Objects.requireNonNull(value, VALUE_KEY);
        }
    }

    /**
     * Texts, JSON values and images together, in the order given. Refused where {@link
     * DecisionCapabilities#stateParts()} is {@code false}.
     *
     * @param parts the parts, at least one
     */
    record Parts(List<StatePart> parts) implements DecisionState {
        private static final String PARTS_KEY = "parts";

        /** Compact constructor taking an immutable copy of the parts. */
        public Parts {
            parts = List.copyOf(Objects.requireNonNull(parts, PARTS_KEY));
        }
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * One part of a {@link DecisionState.Parts}, a closed union of three kinds ({@code spec/v0.3.md}
 * §7.6).
 */
public sealed interface StatePart permits StatePart.Text, StatePart.Json, StatePart.Image {

    /**
     * Creates a text part.
     *
     * @param text the text
     * @return text part
     */
    static Text text(String text) {
        return new Text(text);
    }

    /**
     * Creates a JSON part.
     *
     * @param value a JSON object or array
     * @return JSON part
     */
    static Json json(JsonValue value) {
        return new Json(value);
    }

    /**
     * Creates an image part.
     *
     * @param source the image's bytes or its address
     * @return image part
     */
    static Image image(MediaSource source) {
        return new Image(source);
    }

    /**
     * Serializes this part to its JSON form.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonWriter out = new JsonWriter();
        switch (this) {
            case Text(var text) -> out.put("kind", "text").put("text", text);
            case Json(var value) -> out.put("kind", "json").put(Json.VALUE_KEY, value);
            case Image(var source) ->
                    out.put("kind", "image").put(SharedKeys.SOURCE, source.toJson());
        }
        return out.build();
    }

    /**
     * Strictly parses a part from JSON, refusing unknown fields and kinds, in an image's source
     * too.
     *
     * @param value JSON object
     * @return the part
     */
    static StatePart fromJson(JsonValue value) {
        String kind =
                value.asObject()
                        .flatMap(object -> object.getString("kind"))
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "StatePart must be a JSON object with a string kind")
                                                .toException());
        return switch (kind) {
            case "text" ->
                    new Text(read(value, Set.of("kind", "text")).string("text"));
            case "json" ->
                    new Json(
                            read(value, Set.of("kind", Json.VALUE_KEY)).value(Json.VALUE_KEY));
            case "image" ->
                    new Image(
                            MediaSource.fromJson(
                                    read(value, Set.of("kind", SharedKeys.SOURCE))
                                            .object(SharedKeys.SOURCE)));
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown StatePart kind '" + kind + "'")
                            .toException();
        };
    }

    private static JsonFields read(JsonValue value, Set<String> known) {
        return JsonFields.of(value, "StatePart", known);
    }

    /**
     * A text.
     *
     * @param text the text
     */
    record Text(String text) implements StatePart {
        /** Compact constructor checking the text. */
        public Text {
            Objects.requireNonNull(text, "text");
        }
    }

    /**
     * A JSON object or array.
     *
     * @param value the value
     */
    record Json(JsonValue value) implements StatePart {
        private static final String VALUE_KEY = "value";

        /** Compact constructor checking the value. */
        public Json {
            Objects.requireNonNull(value, VALUE_KEY);
        }
    }

    /**
     * An image, as its bytes or by its address.
     *
     * @param source where the image comes from
     */
    record Image(MediaSource source) implements StatePart {
        /** Compact constructor checking the source. */
        public Image {
            Objects.requireNonNull(source, SharedKeys.SOURCE);
        }
    }
}

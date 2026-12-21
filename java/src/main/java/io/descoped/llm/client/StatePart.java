package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * One part of a {@link DecisionState.Parts}, a closed union of three kinds ({@code spec/v0.1.md}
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
     * Serializes this part to its canonical {@link JsonValue.JsonObject} representation.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Text(var text) ->
                    JsonValue.objectBuilder().put("kind", "text").put("text", text).build();
            case Json(var value) ->
                    JsonValue.objectBuilder().put("kind", "json").put("value", value).build();
            case Image(var source) ->
                    JsonValue.objectBuilder()
                            .put("kind", "image")
                            .put("source", source.toJson())
                            .build();
        };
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
                    new Text(
                            JsonFields.of(value, "StatePart", Set.of("kind", "text"))
                                    .string("text"));
            case "json" ->
                    new Json(
                            JsonFields.of(value, "StatePart", Set.of("kind", "value"))
                                    .value("value"));
            case "image" ->
                    new Image(
                            MediaSource.fromJson(
                                    JsonFields.of(value, "StatePart", Set.of("kind", "source"))
                                            .object("source")));
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown StatePart kind '" + kind + "'")
                            .toException();
        };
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
        /** Compact constructor checking the value. */
        public Json {
            Objects.requireNonNull(value, "value");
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
            Objects.requireNonNull(source, "source");
        }
    }
}

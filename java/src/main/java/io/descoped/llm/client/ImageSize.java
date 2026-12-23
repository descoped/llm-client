package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Set;

/**
 * The size of an image in pixels ({@code spec/v0.3.md} §7.4).
 *
 * @param width pixels across
 * @param height pixels down
 */
public record ImageSize(int width, int height) {
    private static final Set<String> KNOWN_FIELDS = Set.of("width", "height");

    /**
     * Strictly parses a size from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed size
     */
    public static ImageSize fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ImageSize", KNOWN_FIELDS);
        Integer width = fields.optionalInt("width");
        Integer height = fields.optionalInt("height");
        if (width == null || height == null) {
            throw new LlmProviderError.Configuration("ImageSize needs a width and a height")
                    .toException();
        }
        return new ImageSize(width, height);
    }

    /**
     * Serializes this size to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter().put("width", width).put("height", height).build();
    }
}

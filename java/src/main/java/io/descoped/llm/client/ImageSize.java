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
    private static final String WIDTH_KEY = "width";
    private static final String HEIGHT_KEY = "height";

    private static final Set<String> KNOWN_FIELDS = Set.of(WIDTH_KEY, HEIGHT_KEY);

    /**
     * Strictly parses a size from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed size
     */
    public static ImageSize fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ImageSize", KNOWN_FIELDS);
        Integer width = fields.optionalInt(WIDTH_KEY);
        Integer height = fields.optionalInt(HEIGHT_KEY);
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
        return new JsonWriter().put(WIDTH_KEY, width).put(HEIGHT_KEY, height).build();
    }
}

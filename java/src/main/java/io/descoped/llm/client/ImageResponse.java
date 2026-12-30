package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * The images of an {@link ImageRequest} ({@code spec/v0.3.md} §7.4).
 *
 * @param images at least one
 * @param model the model the provider names in its answer, or {@code null} when it names none
 * @param usage what the provider counted, or {@code null} when it reports no count
 * @param upstreamRoute optional routing metadata (OpenRouter's settled cost and receipt)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ImageResponse(
        List<GeneratedImage> images,
        @Nullable String model,
        @Nullable ImageUsage usage,
        @Nullable UpstreamRoute upstreamRoute) {
    private static final String IMAGES_KEY = "images";
    private static final String MODEL_KEY = "model";
    private static final String USAGE_KEY = "usage";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(IMAGES_KEY, MODEL_KEY, USAGE_KEY, "upstream_route");

    /** Compact constructor taking an immutable copy of the list. */
    public ImageResponse {
        images = List.copyOf(Objects.requireNonNull(images, IMAGES_KEY));
    }

    /**
     * Serializes this response to its JSON form, the bytes of an image as base64.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(IMAGES_KEY, images.stream().map(GeneratedImage::toJson).toList())
                .put(MODEL_KEY, model)
                .put(USAGE_KEY, usage == null ? null : usage.toJson())
                .route(upstreamRoute)
                .build();
    }

    /**
     * Strictly parses a response from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed response
     */
    public static ImageResponse fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ImageResponse", KNOWN_FIELDS);
        return new ImageResponse(
                fields.list(IMAGES_KEY, GeneratedImage::fromJson),
                fields.optionalString(MODEL_KEY),
                fields.optionalOf(USAGE_KEY, ImageUsage::fromJson),
                fields.route());
    }
}

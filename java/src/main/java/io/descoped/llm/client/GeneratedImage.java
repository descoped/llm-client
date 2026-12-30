package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Arrays;
import java.util.Objects;
import java.util.Set;

/**
 * One image of an {@link ImageResponse} ({@code spec/v0.3.md} §7.4).
 *
 * @param mediaType IANA media type, such as {@code image/png}
 * @param data the file's bytes; the array is not copied
 */
public record GeneratedImage(String mediaType, byte[] data) {
    private static final String MEDIA_TYPE_KEY = "media_type";

    private static final Set<String> KNOWN_FIELDS = Set.of(MEDIA_TYPE_KEY, "data");

    /** Compact constructor checking for {@code null}. */
    public GeneratedImage {
        Objects.requireNonNull(mediaType, "mediaType");
        Objects.requireNonNull(data, "data");
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof GeneratedImage(var otherType, var otherData)
                && mediaType.equals(otherType)
                && Arrays.equals(data, otherData);
    }

    @Override
    public int hashCode() {
        return 31 * mediaType.hashCode() + Arrays.hashCode(data);
    }

    @Override
    public String toString() {
        return "GeneratedImage[mediaType=" + mediaType + ", data=<" + data.length + " bytes>]";
    }

    /**
     * Serializes this image to its JSON form, the bytes as base64.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter().put(MEDIA_TYPE_KEY, mediaType).bytes("data", data).build();
    }

    /**
     * Strictly parses an image from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed image
     */
    public static GeneratedImage fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "GeneratedImage", KNOWN_FIELDS);
        return new GeneratedImage(fields.string(MEDIA_TYPE_KEY), fields.bytes("data"));
    }
}

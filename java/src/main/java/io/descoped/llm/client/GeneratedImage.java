package io.descoped.llm.client;

import java.util.Arrays;
import java.util.Objects;

/**
 * One image of an {@link ImageResponse} ({@code spec/v0.3.md} §7.4).
 *
 * @param mediaType IANA media type, such as {@code image/png}
 * @param data the file's bytes; the array is not copied
 */
public record GeneratedImage(String mediaType, byte[] data) {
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
}

package io.descoped.llm.client;

import java.util.Objects;

/** The file format of a made image ({@code spec/v0.1.md} §7.4). */
public enum ImageFormat {
    /** PNG. */
    PNG("png"),
    /** JPEG. */
    JPEG("jpeg"),
    /** WebP. */
    WEBP("webp");

    private final String wireValue;

    ImageFormat(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }

    /**
     * Parses a normative snake_case string into an {@link ImageFormat}.
     *
     * @param raw wire string
     * @return the format
     * @throws IllegalArgumentException if unknown
     */
    public static ImageFormat fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "png" -> PNG;
            case "jpeg" -> JPEG;
            case "webp" -> WEBP;
            default -> throw new IllegalArgumentException("Unknown ImageFormat: '" + raw + "'");
        };
    }
}

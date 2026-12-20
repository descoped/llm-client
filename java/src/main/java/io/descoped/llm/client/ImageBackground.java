package io.descoped.llm.client;

import java.util.Objects;

/** What is behind the subject of a made image ({@code spec/v0.1.md} §7.4). */
public enum ImageBackground {
    /** A filled background. */
    OPAQUE("opaque"),
    /** No background. */
    TRANSPARENT("transparent");

    private final String wireValue;

    ImageBackground(String wireValue) {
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
     * Parses a normative snake_case string into an {@link ImageBackground}.
     *
     * @param raw wire string
     * @return the background
     * @throws IllegalArgumentException if unknown
     */
    public static ImageBackground fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "opaque" -> OPAQUE;
            case "transparent" -> TRANSPARENT;
            default -> throw new IllegalArgumentException("Unknown ImageBackground: '" + raw + "'");
        };
    }
}

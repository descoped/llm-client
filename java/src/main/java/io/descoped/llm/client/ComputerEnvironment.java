package io.descoped.llm.client;

import java.util.Objects;

/** The screen the caller has for the model ({@code spec/v0.3.md} §2.4). */
public enum ComputerEnvironment {
    /** A web browser. */
    BROWSER("browser"),
    /** A phone or a tablet. */
    MOBILE("mobile"),
    /** A desktop with its windows. */
    DESKTOP("desktop");

    private final String wireValue;

    ComputerEnvironment(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative wire string.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }

    /**
     * Parses a normative wire string into a {@link ComputerEnvironment}.
     *
     * @param raw wire string
     * @return environment
     * @throws IllegalArgumentException if unknown
     */
    public static ComputerEnvironment fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "browser" -> BROWSER;
            case "mobile" -> MOBILE;
            case "desktop" -> DESKTOP;
            default ->
                    throw new IllegalArgumentException(
                            "Unknown ComputerEnvironment: '" + raw + "'");
        };
    }
}

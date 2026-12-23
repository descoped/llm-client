package io.descoped.llm.client;

import java.util.Objects;

/**
 * Closed native reasoning effort vocabulary ({@code spec/v0.3.md} §2.4).
 */
public enum ReasoningEffort {
    /** Explicitly disable reasoning where supported. */
    NONE("none"),
    /** Minimal reasoning effort. */
    MINIMAL("minimal"),
    /** Low reasoning effort. */
    LOW("low"),
    /** Medium reasoning effort. */
    MEDIUM("medium"),
    /** High reasoning effort. */
    HIGH("high"),
    /** Extra high reasoning effort. */
    XHIGH("xhigh"),
    /** Maximum reasoning effort. */
    MAX("max");

    private final String wireValue;

    ReasoningEffort(String wireValue) {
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
     * Parses a normative snake_case string into a {@link ReasoningEffort}.
     *
     * @param raw wire string
     * @return reasoning effort
     * @throws IllegalArgumentException if unknown
     */
    public static ReasoningEffort fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "none" -> NONE;
            case "minimal" -> MINIMAL;
            case "low" -> LOW;
            case "medium" -> MEDIUM;
            case "high" -> HIGH;
            case "xhigh" -> XHIGH;
            case "max" -> MAX;
            default ->
                    throw new IllegalArgumentException("Unknown ReasoningEffort: '" + raw + "'");
        };
    }
}

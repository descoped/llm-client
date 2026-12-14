package io.descoped.llm.client;

import java.util.Objects;

/**
 * Closed conversation turn role vocabulary ({@code spec/v0.1.md} §2.4).
 */
public enum Role {
    /** System instruction role. */
    SYSTEM("system"),
    /** User turn role. */
    USER("user"),
    /** Assistant/model turn role. */
    ASSISTANT("assistant");

    private final String wireValue;

    Role(String wireValue) {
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
     * Parses a normative snake_case string into a {@link Role}.
     *
     * @param raw wire string
     * @return role
     * @throws IllegalArgumentException if unknown
     */
    public static Role fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "system" -> SYSTEM;
            case "user" -> USER;
            case "assistant" -> ASSISTANT;
            default -> throw new IllegalArgumentException("Unknown Role: '" + raw + "'");
        };
    }
}

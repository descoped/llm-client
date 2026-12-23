package io.descoped.llm.client;

import java.util.Objects;

/**
 * Closed vocabulary of the assistant message field in which an {@code openai_compatible} server
 * takes its reasoning text back ({@code spec/v0.3.md} §2.3). Servers differ, and some refuse a
 * field they do not know.
 */
public enum ReasoningField {
    /** The message field {@code reasoning_content}. */
    REASONING_CONTENT("reasoning_content"),
    /** The message field {@code reasoning}. */
    REASONING("reasoning"),
    /** {@code thinking} parts of the message's {@code content}, as Mistral takes it back. */
    CONTENT("content");

    private final String wireValue;

    ReasoningField(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string, which is the message field's name.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }

    /**
     * Parses a normative snake_case string into a {@link ReasoningField}.
     *
     * @param raw wire string
     * @return reasoning field
     * @throws IllegalArgumentException if unknown
     */
    public static ReasoningField fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "reasoning_content" -> REASONING_CONTENT;
            case "reasoning" -> REASONING;
            case "content" -> CONTENT;
            default -> throw new IllegalArgumentException("Unknown ReasoningField: '" + raw + "'");
        };
    }
}

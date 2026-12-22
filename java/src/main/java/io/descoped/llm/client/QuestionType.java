package io.descoped.llm.client;

import java.util.Objects;

/** The closed kinds of {@link Question} ({@code spec/v0.3.md} §7.6). */
public enum QuestionType {
    /** {@link Question.YesNo}. */
    YES_NO("yes_no"),
    /** {@link Question.Choice}. */
    CHOICE("choice"),
    /** {@link Question.Score}. */
    SCORE("score");

    private final String wireValue;

    QuestionType(String wireValue) {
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
     * Parses a normative snake_case string into a {@link QuestionType}.
     *
     * @param raw wire string
     * @return question type
     * @throws IllegalArgumentException if unknown
     */
    public static QuestionType fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        for (QuestionType type : values()) {
            if (type.wireValue.equals(raw)) {
                return type;
            }
        }
        throw new IllegalArgumentException("Unknown QuestionType: '" + raw + "'");
    }
}

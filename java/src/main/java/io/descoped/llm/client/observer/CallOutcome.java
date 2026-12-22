package io.descoped.llm.client.observer;

/** How a call ended ({@code spec/v0.3.md} §6.5). */
public enum CallOutcome {
    /** The call returned a response or its stream ran to the end. */
    OK("ok"),
    /** The call failed with an {@code LlmProviderError}. */
    ERROR("error"),
    /** A stream was closed before it ended. */
    ABANDONED("abandoned");

    private final String wireValue;

    CallOutcome(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire value.
     *
     * @return wire value
     */
    public String wireValue() {
        return wireValue;
    }
}

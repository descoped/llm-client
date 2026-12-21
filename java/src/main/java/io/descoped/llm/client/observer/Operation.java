package io.descoped.llm.client.observer;

/** The provider operation an observer event belongs to ({@code spec/v0.1.md} §6.5). */
public enum Operation {
    /** {@code dispatch}. */
    DISPATCH("dispatch"),
    /** {@code dispatch_stream}. */
    DISPATCH_STREAM("dispatch_stream"),
    /** {@code list_models}. */
    LIST_MODELS("list_models"),
    /** {@code embed}. */
    EMBED("embed"),
    /** {@code transcribe}. */
    TRANSCRIBE("transcribe"),
    /** {@code generate_image}. */
    GENERATE_IMAGE("generate_image"),
    /** {@code generate_speech}. */
    GENERATE_SPEECH("generate_speech"),
    /** {@code generate_speech_stream}. */
    GENERATE_SPEECH_STREAM("generate_speech_stream"),
    /** {@code decide}. */
    DECIDE("decide");

    private final String wireValue;

    Operation(String wireValue) {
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

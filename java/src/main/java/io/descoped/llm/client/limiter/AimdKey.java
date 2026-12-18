package io.descoped.llm.client.limiter;

/** What {@link AimdCore} keys its limits on ({@code spec/v0.1.md} §6.2.6). */
public enum AimdKey {
    /** The profile id and the model; {@code listModels} uses the profile id alone. */
    PROVIDER_MODEL("provider_model"),
    /** The profile id. */
    PROVIDER("provider");

    private final String wireValue;

    AimdKey(String wireValue) {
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
     * Parses a wire string, failing closed on anything outside the closed vocabulary.
     *
     * @param wireValue wire string
     * @return the key
     * @throws IllegalArgumentException when {@code wireValue} names no key
     */
    public static AimdKey fromWireValue(String wireValue) {
        for (AimdKey key : values()) {
            if (key.wireValue.equals(wireValue)) {
                return key;
            }
        }
        throw new IllegalArgumentException("unknown AIMD key: " + wireValue);
    }
}

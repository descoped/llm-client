package io.descoped.llm.client.error;

/**
 * Why a call ended as {@link LlmProviderError.RateLimited} ({@code spec/v0.1.md} §2.6, §6.2.4).
 */
public enum RateLimitReason {
    /** The vendor's rate limit answered {@code 429}; retrying later can succeed. */
    RATE("rate"),
    /**
     * The {@code 429} says the account's credit, spend or billing limit is reached; retrying cannot
     * succeed until the account changes.
     */
    QUOTA("quota"),
    /** The caller's {@code Limiter} refused to admit the attempt. */
    LIMITER("limiter");

    private final String wireValue;

    RateLimitReason(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string for this reason.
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
     * @return the reason
     * @throws IllegalArgumentException when {@code wireValue} names no reason
     */
    public static RateLimitReason fromWireValue(String wireValue) {
        for (RateLimitReason reason : values()) {
            if (reason.wireValue.equals(wireValue)) {
                return reason;
            }
        }
        throw new IllegalArgumentException("unknown rate limit reason: " + wireValue);
    }
}

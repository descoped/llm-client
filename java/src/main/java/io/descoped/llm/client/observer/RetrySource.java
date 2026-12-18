package io.descoped.llm.client.observer;

/** Where the wait before a retry came from ({@code spec/v0.1.md} §6.2.2, §6.5). */
public enum RetrySource {
    /** The attempt's delay hint ({@code retry-after-ms} or {@code Retry-After}), after the cap. */
    RETRY_AFTER("retry_after"),
    /** The policy's own backoff. */
    BACKOFF("backoff");

    private final String wireValue;

    RetrySource(String wireValue) {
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

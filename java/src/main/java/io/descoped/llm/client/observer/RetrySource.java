package io.descoped.llm.client.observer;

/** Where the wait before a {@code 429} retry came from ({@code spec/v0.1.md} §6.5). */
public enum RetrySource {
    /** The server's {@code Retry-After} header, after the cap. */
    RETRY_AFTER("retry_after"),
    /** The deterministic client backoff. */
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

package io.descoped.llm.client.limiter;

/**
 * An admitted attempt's place ({@code spec/v0.1.md} §6.2.5). The egress releases it exactly once, on
 * every path, cancellation and failures included. An exception {@code release} throws is contained
 * and ignored.
 */
@FunctionalInterface
public interface Permit {

    /**
     * Gives the place back with the attempt's outcome.
     *
     * @param outcome how the attempt ended
     */
    void release(AttemptOutcome outcome);
}

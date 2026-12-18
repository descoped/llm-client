package io.descoped.llm.client.egress;

import io.descoped.llm.client.observer.RetrySource;
import java.time.Duration;
import java.util.Objects;

/**
 * A {@link RetryPolicy}'s answer ({@code spec/v0.1.md} §6.2.2): {@link Stop}, or {@link Retry}
 * after a delay. A {@code Retry} whose delay is negative or not a whole number of milliseconds ends
 * the call with {@code LlmProviderError.Internal}.
 */
public sealed interface RetryDecision permits RetryDecision.Stop, RetryDecision.Retry {

    /** The shared {@link Stop} decision. */
    Stop STOP = new Stop();

    /**
     * Returns the decision to stop: the call returns the attempt's error.
     *
     * @return {@link #STOP}
     */
    static RetryDecision stop() {
        return STOP;
    }

    /**
     * Returns the decision to try again after {@code delay}.
     *
     * @param delay the wait before the next attempt, in whole milliseconds
     * @param source where the delay came from
     * @return the retry decision
     */
    static RetryDecision retry(Duration delay, RetrySource source) {
        return new Retry(delay, source);
    }

    /** The call ends with the attempt's error. */
    record Stop() implements RetryDecision {}

    /**
     * The call sleeps for {@code delay}, then makes its next attempt.
     *
     * @param delay the wait, in whole milliseconds
     * @param source where the delay came from
     */
    record Retry(Duration delay, RetrySource source) implements RetryDecision {
        /** Compact constructor checking non-null components. */
        public Retry {
            Objects.requireNonNull(delay, "delay");
            Objects.requireNonNull(source, "source");
        }
    }
}

package io.descoped.llm.client.egress;

/**
 * Never retries ({@code spec/v0.3.md} §6.2.3): for a caller that paces its own calls, gating each
 * call before it starts and reading each attempt's status and safe headers from the observer.
 */
public enum NoRetry implements RetryPolicy {
    /** The one instance. */
    INSTANCE;

    @Override
    public RetryDecision decide(RetryContext context) {
        return RetryDecision.stop();
    }
}

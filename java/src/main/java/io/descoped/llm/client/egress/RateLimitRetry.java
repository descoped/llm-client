package io.descoped.llm.client.egress;

import java.util.Objects;

/**
 * The default retry policy ({@code spec/v0.1.md} §6.2.3): retries {@code rate_limited} with reason
 * {@code rate} only, up to {@link RetryParams#maxRetries()} times, waiting the capped delay hint or
 * equal-jitter exponential backoff.
 */
public final class RateLimitRetry implements RetryPolicy {
    private final RetryParams params;

    /** Creates the policy with {@link RetryParams#DEFAULTS}. */
    public RateLimitRetry() {
        this(RetryParams.DEFAULTS);
    }

    /**
     * Creates the policy with validated parameters.
     *
     * @param params the parameters
     */
    public RateLimitRetry(RetryParams params) {
        this.params = Objects.requireNonNull(params, "params");
    }

    /**
     * Returns the parameters.
     *
     * @return parameters
     */
    public RetryParams params() {
        return params;
    }

    @Override
    public RetryDecision decide(RetryContext context) {
        if (!RetryParams.retries(context.error(), false)) {
            return RetryDecision.stop();
        }
        return params.delay(context).orElse(RetryDecision.STOP);
    }

    @Override
    public String toString() {
        return "RateLimitRetry[" + params + "]";
    }
}

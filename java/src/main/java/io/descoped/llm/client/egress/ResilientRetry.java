package io.descoped.llm.client.egress;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.limiter.CallInfo;
import java.time.Duration;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * A retry policy for transient faults ({@code spec/v0.3.md} §6.2.3): retries {@code rate_limited}
 * with reason {@code rate}, {@code transient} and {@code http}, all before any {@code 2xx} head, as
 * {@link RateLimitRetry} does, and stops when the next wait would take the call past {@link
 * #maxElapsed()}. It does not retry {@code upstream_timeout}: a timeout's length is the caller's
 * choice.
 *
 * <p>The retries of {@code transient} and {@code http} are paid from a retry budget ({@link
 * RetryBudgetParams}) that {@link #onSuccess} refills, so that a vendor's outage makes calls fail at
 * once instead of multiplying the load. The budget belongs to this instance and is shared by every
 * call that uses it, on every provider it is passed to; a retry of a {@code 429} rate limit takes
 * nothing.
 */
public final class ResilientRetry implements RetryPolicy {
    /** Default bound on the call's elapsed time with the next wait (120 s). */
    public static final Duration DEFAULT_MAX_ELAPSED = Duration.ofSeconds(120);

    private final RetryParams params;
    private final Duration maxElapsed;
    private final RetryBudgetParams budget;
    private final AtomicInteger tokens;

    /**
     * Creates the policy with {@link RetryParams#DEFAULTS}, {@link #DEFAULT_MAX_ELAPSED} and {@link
     * RetryBudgetParams#DEFAULTS}.
     */
    public ResilientRetry() {
        this(RetryParams.DEFAULTS, DEFAULT_MAX_ELAPSED, RetryBudgetParams.DEFAULTS);
    }

    /**
     * Creates the policy with validated parameters.
     *
     * @param params the shared retry parameters
     * @param maxElapsed bound on the call's elapsed time with the next wait; finite and
     *     non-negative
     * @param budget the retry budget's parameters; the budget starts full
     * @throws io.descoped.llm.client.error.LlmProviderException with {@code configuration} when
     *     {@code maxElapsed} is negative or unbounded
     */
    public ResilientRetry(RetryParams params, Duration maxElapsed, RetryBudgetParams budget) {
        this.params = Objects.requireNonNull(params, "params");
        this.maxElapsed = Objects.requireNonNull(maxElapsed, "maxElapsed");
        this.budget = Objects.requireNonNull(budget, "budget");
        RetryParams.requireFiniteNonNegative(maxElapsed, "ResilientRetry.maxElapsed");
        this.tokens = new AtomicInteger(budget.capacity());
    }

    /**
     * Returns the shared retry parameters.
     *
     * @return parameters
     */
    public RetryParams params() {
        return params;
    }

    /**
     * Returns the bound on the call's elapsed time with the next wait.
     *
     * @return max elapsed
     */
    public Duration maxElapsed() {
        return maxElapsed;
    }

    /**
     * Returns the retry budget's parameters.
     *
     * @return budget parameters
     */
    public RetryBudgetParams budget() {
        return budget;
    }

    /**
     * Returns the tokens the retry budget holds now.
     *
     * @return tokens
     */
    public int budgetTokens() {
        return tokens.get();
    }

    @Override
    public RetryDecision decide(RetryContext context) {
        if (!RetryParams.retries(context.error(), true)) {
            return RetryDecision.stop();
        }
        RetryDecision decision = params.delay(context).orElseGet(RetryDecision::stop);
        return switch (decision) {
            case RetryDecision.Stop stop -> stop;
            case RetryDecision.Retry(var delay, _) -> {
                if (saturatingMillis(context.elapsed()) + saturatingMillis(delay)
                        > saturatingMillis(maxElapsed)) {
                    yield RetryDecision.stop();
                }
                yield budgeted(context.error()) && !tryTakeBudget()
                        ? RetryDecision.stop()
                        : decision;
            }
        };
    }

    /** Adds {@link RetryBudgetParams#successCredit()} to the retry budget, up to its capacity. */
    @Override
    public void onSuccess(CallInfo info) {
        int capacity = budget.capacity();
        int credit = budget.successCredit();
        while (true) {
            int held = tokens.get();
            int next = (int) Math.min((long) held + credit, capacity);
            // A full budget is read, not written.
            if (next == held || tokens.compareAndSet(held, next)) {
                return;
            }
        }
    }

    /** Whether a retry of this error is paid from the budget: {@code transient} and {@code http}. */
    private static boolean budgeted(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Transient _, LlmProviderError.Http _ -> true;
            case LlmProviderError.RateLimited _,
                    LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.UpstreamTimeout _,
                    LlmProviderError.Status _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Internal _ ->
                    false;
        };
    }

    /**
     * Takes {@link RetryBudgetParams#retryCost()} tokens if the budget holds that many; atomic, so
     * concurrent decisions never take more than it holds. A cost of {@code 0} always succeeds.
     */
    private boolean tryTakeBudget() {
        int cost = budget.retryCost();
        if (cost == 0) {
            return true;
        }
        while (true) {
            int held = tokens.get();
            if (held < cost) {
                return false;
            }
            if (tokens.compareAndSet(held, held - cost)) {
                return true;
            }
        }
    }

    /** Whole milliseconds, saturating; a negative duration counts as zero. */
    private static long saturatingMillis(Duration d) {
        if (d.isNegative()) {
            return 0L;
        }
        try {
            return d.toMillis();
        } catch (ArithmeticException overflow) {
            return Long.MAX_VALUE / 2;
        }
    }

    @Override
    public String toString() {
        return "ResilientRetry[params="
                + params
                + ", maxElapsed="
                + maxElapsed
                + ", budget="
                + budget
                + "]";
    }
}

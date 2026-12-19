package io.descoped.llm.client.egress;

import io.descoped.llm.client.error.LlmProviderError;

/**
 * The parameters of {@link ResilientRetry}'s retry budget ({@code spec/v0.1.md} §6.2.3): a count of
 * tokens that each retry of {@code transient} or {@code http} spends and each success refills, so
 * that a vendor's outage makes calls fail at once instead of multiplying the load. Every parameter
 * is an integer {@code >= 0}; otherwise construction fails with {@link
 * LlmProviderError.Configuration}.
 *
 * @param capacity the tokens the budget starts with and never exceeds
 * @param retryCost the tokens a retry of {@code transient} or {@code http} takes; {@code 0} turns
 *     the budget off
 * @param successCredit the tokens each {@link RetryPolicy#onSuccess} adds
 */
public record RetryBudgetParams(int capacity, int retryCost, int successCredit) {

    /** Default capacity (500 tokens: 100 retries at the default cost). */
    public static final int DEFAULT_CAPACITY = 500;
    /** Default cost of one retry of {@code transient} or {@code http} (5 tokens). */
    public static final int DEFAULT_RETRY_COST = 5;
    /** Default credit of one success (1 token). */
    public static final int DEFAULT_SUCCESS_CREDIT = 1;

    /** The defaults. */
    public static final RetryBudgetParams DEFAULTS =
            new RetryBudgetParams(DEFAULT_CAPACITY, DEFAULT_RETRY_COST, DEFAULT_SUCCESS_CREDIT);

    /** Compact constructor validating every parameter fail-closed. */
    public RetryBudgetParams {
        requireNonNegative(capacity, "capacity");
        requireNonNegative(retryCost, "retryCost");
        requireNonNegative(successCredit, "successCredit");
    }

    private static void requireNonNegative(int value, String name) {
        if (value < 0) {
            throw new LlmProviderError.Configuration("RetryBudgetParams." + name + " must be >= 0")
                    .toException();
        }
    }
}

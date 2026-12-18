package io.descoped.llm.client.limiter;

import io.descoped.llm.client.CancellationToken;

/**
 * Admits each attempt of a call ({@code spec/v0.1.md} §6.2.5). The egress calls {@link #acquire}
 * before every attempt and releases the returned {@link Permit} exactly once with the attempt's
 * outcome.
 *
 * <p>{@code acquire} may block the calling (virtual) thread. It must end at once with {@code
 * LlmProviderError.Cancelled}, thrown as {@link io.descoped.llm.client.error.LlmProviderException},
 * when {@code cancel} fires or the thread is interrupted, and it may refuse with {@code
 * LlmProviderError.RateLimited} with reason {@link
 * io.descoped.llm.client.error.RateLimitReason#LIMITER}, which ends the call; the retry policy is
 * not consulted for a refusal. Any other exception it throws, or a {@code null} permit, ends the
 * call with {@code LlmProviderError.Internal}.
 *
 * <p>One limiter may be passed to several providers so that they share its state: implementations
 * must be safe for concurrent use.
 */
@FunctionalInterface
public interface Limiter {

    /**
     * Admits one attempt, waiting while it may.
     *
     * @param info the call the attempt belongs to
     * @param cancel the call's cancellation
     * @return the attempt's place, released exactly once by the egress
     * @throws io.descoped.llm.client.error.LlmProviderException with {@code Cancelled} when
     *     cancelled, or {@code RateLimited} with reason {@code limiter} when refused
     */
    Permit acquire(CallInfo info, CancellationToken cancel);
}

/**
 * The retry policy of the attempt loop ({@link io.descoped.llm.client.egress.RetryPolicy} and the
 * shipped {@link io.descoped.llm.client.egress.RateLimitRetry}, {@link
 * io.descoped.llm.client.egress.ResilientRetry} and {@link io.descoped.llm.client.egress.NoRetry}),
 * the delay hint and rate-limit reason of a failed attempt, and safe diagnostic header capture
 * ({@code spec/v0.1.md} §6.2–6.3).
 */
@NullMarked
package io.descoped.llm.client.egress;

import org.jspecify.annotations.NullMarked;

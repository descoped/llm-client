/**
 * The limiter of the attempt loop ({@code spec/v0.1.md} §6.2.5, §6.2.6): {@link
 * io.descoped.llm.client.limiter.Limiter} admits each attempt and its {@link
 * io.descoped.llm.client.limiter.Permit} is told the attempt's outcome. llm-client ships {@link
 * io.descoped.llm.client.limiter.AimdLimiter}, an additive-increase, multiplicative-decrease
 * concurrency limit per key, whose rules are the pure state machine {@link
 * io.descoped.llm.client.limiter.AimdCore}.
 */
@NullMarked
package io.descoped.llm.client.limiter;

import org.jspecify.annotations.NullMarked;

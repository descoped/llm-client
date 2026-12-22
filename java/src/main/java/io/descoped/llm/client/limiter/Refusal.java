package io.descoped.llm.client.limiter;

import org.jspecify.annotations.Nullable;

/**
 * A waiting attempt that {@link AimdCore} refused ({@code spec/v0.3.md} §6.2.6).
 *
 * @param id the attempt's id
 * @param retryAfterSeconds the key's remaining pause rounded up to whole seconds, or {@code null}
 *     when the key is not paused
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record Refusal(long id, @Nullable Long retryAfterSeconds) {}

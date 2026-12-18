package io.descoped.llm.client.limiter;

import org.jspecify.annotations.Nullable;

/**
 * One key's state as {@link AimdCore#snapshot} reports it ({@code spec/v0.1.md} §6.2.6).
 *
 * @param limit the concurrency limit, a real number
 * @param inFlight the attempts holding a place
 * @param waiting the attempts waiting for one
 * @param pausedUntilMs when the key's pause ends, on the core's clock, or {@code null}
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record AimdSnapshot(double limit, int inFlight, int waiting, @Nullable Long pausedUntilMs) {}

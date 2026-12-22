package io.descoped.llm.client.limiter;

import org.jspecify.annotations.Nullable;

/** The answer of {@link AimdCore#tryAcquire} ({@code spec/v0.3.md} §6.2.6). */
public sealed interface Admission permits Admission.Admitted, Admission.Queued, Admission.Refused {

    /** The shared {@link Admitted} answer. */
    Admitted ADMITTED = new Admitted();

    /** The shared {@link Queued} answer. */
    Queued QUEUED = new Queued();

    /** The attempt holds a place now. */
    record Admitted() implements Admission {}

    /** The attempt waits; a later {@link Step} admits or refuses it. */
    record Queued() implements Admission {}

    /**
     * The attempt is refused at once: the key's pause outlasts {@code maxQueueWait}.
     *
     * @param retryAfterSeconds the remaining pause rounded up to whole seconds, or {@code null}
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Refused(@Nullable Long retryAfterSeconds) implements Admission {}
}

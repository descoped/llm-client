package io.descoped.llm.client;

import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * A part of a transcript, as the provider divides it ({@code spec/v0.3.md} §7.3).
 *
 * @param text what is said
 * @param start optional seconds from the start of the recording
 * @param end optional seconds from the start of the recording
 * @param speaker optional label the provider gives who speaks
 * @param language optional language, as the provider names it
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptSegment(
        String text,
        @Nullable Double start,
        @Nullable Double end,
        @Nullable String speaker,
        @Nullable String language) {
    /** Compact constructor validating required components. */
    public TranscriptSegment {
        Objects.requireNonNull(text, "text");
    }
}

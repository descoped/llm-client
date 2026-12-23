package io.descoped.llm.client;

import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * One word and when it is said ({@code spec/v0.3.md} §7.3).
 *
 * @param text the word
 * @param start seconds from the start of the recording
 * @param end seconds from the start of the recording
 * @param speaker optional label the provider gives who speaks
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptWord(String text, double start, double end, @Nullable String speaker) {
    /** Compact constructor validating required components. */
    public TranscriptWord {
        Objects.requireNonNull(text, "text");
    }
}

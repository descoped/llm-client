package io.descoped.llm.client;

import java.util.List;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * The transcript of a {@link TranscriptionRequest} ({@code spec/v0.3.md} §7.3).
 *
 * @param text the whole transcript; empty when nothing is said
 * @param languages the languages the provider found, as it names them
 * @param segments the parts the provider divides the transcript into; empty when it gives none
 * @param words the words with their times; empty when none were asked for or given
 * @param model the model the provider names in its answer, or {@code null} when it names none
 * @param usage what the provider counted, or {@code null} when it reports no count
 * @param upstreamRoute optional routing metadata (OpenRouter's settled cost and receipt)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptionResponse(
        String text,
        List<String> languages,
        List<TranscriptSegment> segments,
        List<TranscriptWord> words,
        @Nullable String model,
        @Nullable TranscriptionUsage usage,
        @Nullable UpstreamRoute upstreamRoute) {
    /** Compact constructor taking immutable copies of the lists. */
    public TranscriptionResponse {
        Objects.requireNonNull(text, "text");
        languages = List.copyOf(Objects.requireNonNull(languages, "languages"));
        segments = List.copyOf(Objects.requireNonNull(segments, "segments"));
        words = List.copyOf(Objects.requireNonNull(words, "words"));
    }
}

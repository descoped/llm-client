package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;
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
    private static final String LANGUAGES_KEY = "languages";
    private static final String SEGMENTS_KEY = "segments";
    private static final String WORDS_KEY = "words";
    private static final String MODEL_KEY = "model";
    private static final String USAGE_KEY = "usage";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "text",
                    LANGUAGES_KEY,
                    SEGMENTS_KEY,
                    WORDS_KEY,
                    MODEL_KEY,
                    USAGE_KEY,
                    "upstream_route");

    /** Compact constructor taking immutable copies of the lists. */
    public TranscriptionResponse {
        Objects.requireNonNull(text, "text");
        languages = List.copyOf(Objects.requireNonNull(languages, LANGUAGES_KEY));
        segments = List.copyOf(Objects.requireNonNull(segments, SEGMENTS_KEY));
        words = List.copyOf(Objects.requireNonNull(words, WORDS_KEY));
    }

    /**
     * Serializes this response to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put("text", text)
                .put(LANGUAGES_KEY, languages)
                .put(SEGMENTS_KEY, segments.stream().map(TranscriptSegment::toJson).toList())
                .put(WORDS_KEY, words.stream().map(TranscriptWord::toJson).toList())
                .put(MODEL_KEY, model)
                .put(USAGE_KEY, usage == null ? null : usage.toJson())
                .route(upstreamRoute)
                .build();
    }

    /**
     * Strictly parses a response from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed response
     */
    public static TranscriptionResponse fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TranscriptionResponse", KNOWN_FIELDS);
        return new TranscriptionResponse(
                fields.string("text"),
                fields.stringsOrEmpty(LANGUAGES_KEY),
                fields.listOrEmpty(SEGMENTS_KEY, TranscriptSegment::fromJson),
                fields.listOrEmpty(WORDS_KEY, TranscriptWord::fromJson),
                fields.optionalString(MODEL_KEY),
                fields.optionalOf(USAGE_KEY, TranscriptionUsage::fromJson),
                fields.route());
    }
}

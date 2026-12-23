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
    private static final Set<String> KNOWN_FIELDS =
            Set.of("text", "languages", "segments", "words", "model", "usage", "upstream_route");

    /** Compact constructor taking immutable copies of the lists. */
    public TranscriptionResponse {
        Objects.requireNonNull(text, "text");
        languages = List.copyOf(Objects.requireNonNull(languages, "languages"));
        segments = List.copyOf(Objects.requireNonNull(segments, "segments"));
        words = List.copyOf(Objects.requireNonNull(words, "words"));
    }

    /**
     * Serializes this response to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put("text", text)
                .put("languages", languages)
                .put("segments", segments.stream().map(TranscriptSegment::toJson).toList())
                .put("words", words.stream().map(TranscriptWord::toJson).toList())
                .put("model", model)
                .put("usage", usage == null ? null : usage.toJson())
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
                fields.stringsOrEmpty("languages"),
                fields.listOrEmpty("segments", TranscriptSegment::fromJson),
                fields.listOrEmpty("words", TranscriptWord::fromJson),
                fields.optionalString("model"),
                fields.optionalOf("usage", TranscriptionUsage::fromJson),
                fields.route());
    }
}

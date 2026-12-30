package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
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
    private static final String START_KEY = "start";
    private static final String SPEAKER_KEY = "speaker";
    private static final String LANGUAGE_KEY = "language";

    private static final Set<String> KNOWN_FIELDS =
            Set.of("text", START_KEY, "end", SPEAKER_KEY, LANGUAGE_KEY);

    /** Compact constructor validating required components. */
    public TranscriptSegment {
        Objects.requireNonNull(text, "text");
    }

    /**
     * Serializes this segment to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put("text", text)
                .put(START_KEY, start)
                .put("end", end)
                .put(SPEAKER_KEY, speaker)
                .put(LANGUAGE_KEY, language)
                .build();
    }

    /**
     * Strictly parses a segment from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed segment
     */
    public static TranscriptSegment fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TranscriptSegment", KNOWN_FIELDS);
        return new TranscriptSegment(
                fields.string("text"),
                fields.optionalNumber(START_KEY),
                fields.optionalNumber("end"),
                fields.optionalString(SPEAKER_KEY),
                fields.optionalString(LANGUAGE_KEY));
    }
}

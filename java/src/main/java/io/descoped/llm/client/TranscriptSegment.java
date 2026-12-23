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
    private static final Set<String> KNOWN_FIELDS =
            Set.of("text", "start", "end", "speaker", "language");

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
                .put("start", start)
                .put("end", end)
                .put("speaker", speaker)
                .put("language", language)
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
                fields.optionalNumber("start"),
                fields.optionalNumber("end"),
                fields.optionalString("speaker"),
                fields.optionalString("language"));
    }
}

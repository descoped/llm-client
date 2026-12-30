package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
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
    private static final String START_KEY = "start";
    private static final String SPEAKER_KEY = "speaker";

    private static final Set<String> KNOWN_FIELDS = Set.of("text", START_KEY, "end", SPEAKER_KEY);

    /** Compact constructor validating required components. */
    public TranscriptWord {
        Objects.requireNonNull(text, "text");
    }

    /**
     * Serializes this word to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put("text", text)
                .put(START_KEY, start)
                .put("end", end)
                .put(SPEAKER_KEY, speaker)
                .build();
    }

    /**
     * Strictly parses a word from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed word
     */
    public static TranscriptWord fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TranscriptWord", KNOWN_FIELDS);
        return new TranscriptWord(
                fields.string("text"),
                fields.number(START_KEY),
                fields.number("end"),
                fields.optionalString(SPEAKER_KEY));
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * What the provider counted for one {@code transcribe} call, in seconds or in tokens ({@code
 * spec/v0.3.md} §7.3).
 *
 * @param audioSeconds length of the recording, or {@code null} when not reported
 * @param inputTokens input tokens, or {@code null} when not reported
 * @param outputTokens output tokens, or {@code null} when not reported
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptionUsage(
        @Nullable Double audioSeconds, @Nullable Long inputTokens, @Nullable Long outputTokens) {
    private static final String AUDIO_SECONDS_KEY = "audio_seconds";
    private static final String INPUT_TOKENS_KEY = "input_tokens";
    private static final String OUTPUT_TOKENS_KEY = "output_tokens";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(AUDIO_SECONDS_KEY, INPUT_TOKENS_KEY, OUTPUT_TOKENS_KEY);

    /**
     * Serializes this usage to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(AUDIO_SECONDS_KEY, audioSeconds)
                .put(INPUT_TOKENS_KEY, inputTokens)
                .put(OUTPUT_TOKENS_KEY, outputTokens)
                .build();
    }

    /**
     * Strictly parses a usage from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed usage
     */
    public static TranscriptionUsage fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TranscriptionUsage", KNOWN_FIELDS);
        TranscriptionUsage usage =
                new TranscriptionUsage(
                        fields.optionalNumber(AUDIO_SECONDS_KEY),
                        fields.optionalCount(INPUT_TOKENS_KEY),
                        fields.optionalCount(OUTPUT_TOKENS_KEY));
        if (usage.equals(new TranscriptionUsage(null, null, null))) {
            throw JsonFields.refused("TranscriptionUsage must have a count");
        }
        return usage;
    }
}

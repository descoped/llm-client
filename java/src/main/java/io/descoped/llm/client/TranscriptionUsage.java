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
    private static final Set<String> KNOWN_FIELDS =
            Set.of("audio_seconds", "input_tokens", "output_tokens");

    /**
     * Serializes this usage to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put("audio_seconds", audioSeconds)
                .put("input_tokens", inputTokens)
                .put("output_tokens", outputTokens)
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
                        fields.optionalNumber("audio_seconds"),
                        fields.optionalCount("input_tokens"),
                        fields.optionalCount("output_tokens"));
        if (usage.equals(new TranscriptionUsage(null, null, null))) {
            throw JsonFields.refused("TranscriptionUsage must have a count");
        }
        return usage;
    }
}

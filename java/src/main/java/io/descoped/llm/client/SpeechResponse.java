package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Arrays;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * The audio of a {@link SpeechRequest} ({@code spec/v0.3.md} §7.5).
 *
 * @param audio the audio, never empty; the array is not copied
 * @param mediaType as the provider states it, with its parameters, such as {@code
 *     audio/pcm;rate=24000}
 * @param model the model the provider names in its answer, or {@code null} when it names none
 * @param usage what the provider counted, or {@code null} when it reports no count
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record SpeechResponse(
        byte[] audio, String mediaType, @Nullable String model, @Nullable SpeechUsage usage) {
    private static final String AUDIO_KEY = "audio";
    private static final String MEDIA_TYPE_KEY = "media_type";
    private static final String MODEL_KEY = "model";
    private static final String USAGE_KEY = "usage";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(AUDIO_KEY, MEDIA_TYPE_KEY, MODEL_KEY, USAGE_KEY);

    /** Compact constructor checking for {@code null}. */
    public SpeechResponse {
        Objects.requireNonNull(audio, AUDIO_KEY);
        Objects.requireNonNull(mediaType, "mediaType");
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof SpeechResponse(
                        var otherAudio, var otherMediaType, var otherModel, var otherUsage)
                && Arrays.equals(audio, otherAudio)
                && mediaType.equals(otherMediaType)
                && Objects.equals(model, otherModel)
                && Objects.equals(usage, otherUsage);
    }

    @Override
    public int hashCode() {
        return Objects.hash(Arrays.hashCode(audio), mediaType, model, usage);
    }

    @Override
    public String toString() {
        return "SpeechResponse[audio=<"
                + audio.length
                + " bytes>, mediaType="
                + mediaType
                + ", model="
                + model
                + ", usage="
                + usage
                + "]";
    }

    /**
     * Serializes this response to its JSON form, the audio as base64.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .bytes(AUDIO_KEY, audio)
                .put(MEDIA_TYPE_KEY, mediaType)
                .put(MODEL_KEY, model)
                .put(USAGE_KEY, usage == null ? null : usage.toJson())
                .build();
    }

    /**
     * Strictly parses a response from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed response
     */
    public static SpeechResponse fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "SpeechResponse", KNOWN_FIELDS);
        return new SpeechResponse(
                fields.bytes(AUDIO_KEY),
                fields.string(MEDIA_TYPE_KEY),
                fields.optionalString(MODEL_KEY),
                fields.optionalOf(USAGE_KEY, SpeechUsage::fromJson));
    }
}

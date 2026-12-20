package io.descoped.llm.client;

import java.util.Arrays;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * The audio of a {@link SpeechRequest} ({@code spec/v0.1.md} §7.5).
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
    /** Compact constructor checking for {@code null}. */
    public SpeechResponse {
        Objects.requireNonNull(audio, "audio");
        Objects.requireNonNull(mediaType, "mediaType");
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof SpeechResponse that
                && Arrays.equals(audio, that.audio)
                && mediaType.equals(that.mediaType)
                && Objects.equals(model, that.model)
                && Objects.equals(usage, that.usage);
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
}

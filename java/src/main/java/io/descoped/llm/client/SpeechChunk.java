package io.descoped.llm.client;

import java.util.Arrays;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * A chunk of {@link SpeechGenerator#generateSpeechStream(SpeechRequest, CancellationToken)} ({@code
 * spec/v0.1.md} §7.5): pieces of the audio, then one {@link End} when the stream ended well.
 */
public sealed interface SpeechChunk permits SpeechChunk.Audio, SpeechChunk.End {

    /**
     * A piece of the audio, never empty; the pieces joined in order are the audio.
     *
     * @param data the bytes of the piece; the array is not copied
     * @param mediaType as the provider states it for this piece, with its parameters
     */
    record Audio(byte[] data, String mediaType) implements SpeechChunk {
        /** Compact constructor checking for {@code null}. */
        public Audio {
            Objects.requireNonNull(data, "data");
            Objects.requireNonNull(mediaType, "mediaType");
        }

        @Override
        public boolean equals(Object other) {
            return other instanceof Audio(var otherData, var otherMediaType)
                    && Arrays.equals(data, otherData)
                    && mediaType.equals(otherMediaType);
        }

        @Override
        public int hashCode() {
            return Objects.hash(Arrays.hashCode(data), mediaType);
        }

        @Override
        public String toString() {
            return "Audio[data=<" + data.length + " bytes>, mediaType=" + mediaType + "]";
        }
    }

    /**
     * The last chunk of a stream that ended well, once, after at least one {@link Audio}.
     *
     * @param model the model the provider names in its answer, or {@code null} when it names none
     * @param usage what the provider counted, or {@code null} when it reports no count
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record End(@Nullable String model, @Nullable SpeechUsage usage) implements SpeechChunk {}
}

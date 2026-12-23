package io.descoped.llm.client;

import java.util.Objects;

/** The audio format of a speech request ({@code spec/v0.3.md} §7.5). */
public enum SpeechFormat {
    /** WAV. */
    WAV("wav"),
    /** 16-bit samples without a header. */
    PCM("pcm"),
    /** MP3. */
    MP3("mp3"),
    /** Opus in an Ogg container. */
    OPUS("opus"),
    /** AAC. */
    AAC("aac"),
    /** FLAC. */
    FLAC("flac");

    private final String wireValue;

    SpeechFormat(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }

    /**
     * Parses a normative snake_case string into a {@link SpeechFormat}.
     *
     * @param raw wire string
     * @return the format
     * @throws IllegalArgumentException if unknown
     */
    public static SpeechFormat fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "wav" -> WAV;
            case "pcm" -> PCM;
            case "mp3" -> MP3;
            case "opus" -> OPUS;
            case "aac" -> AAC;
            case "flac" -> FLAC;
            default -> throw new IllegalArgumentException("Unknown SpeechFormat: '" + raw + "'");
        };
    }
}

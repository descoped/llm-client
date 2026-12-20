package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * A recording to turn into text with {@link Transcriber#transcribe(TranscriptionRequest,
 * CancellationToken)} ({@code spec/v0.1.md} §7.3).
 *
 * @param model model ID
 * @param audio the recording: base64 data of an {@code audio/*} type, or a URL where the provider
 *     fetches one
 * @param languages the languages that may be spoken, as the provider names them ({@code en}); most
 *     providers take one
 * @param vocabulary names and terms to expect
 * @param prompt optional text that says what the recording is about
 * @param wordTimestamps asks for the start and end of every word
 * @param speakers asks who says what
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptionRequest(
        String model,
        MediaSource audio,
        List<String> languages,
        List<String> vocabulary,
        @Nullable String prompt,
        boolean wordTimestamps,
        boolean speakers) {
    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "model",
                    "audio",
                    "languages",
                    "vocabulary",
                    "prompt",
                    "word_timestamps",
                    "speakers");

    /** Compact constructor taking immutable copies of the lists. */
    public TranscriptionRequest {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(audio, "audio");
        languages = List.copyOf(Objects.requireNonNull(languages, "languages"));
        vocabulary = List.copyOf(Objects.requireNonNull(vocabulary, "vocabulary"));
    }

    /**
     * Creates a request for the text alone.
     *
     * @param model model ID
     * @param audio the recording
     */
    public TranscriptionRequest(String model, MediaSource audio) {
        this(model, audio, List.of(), List.of(), null, false, false);
    }

    /**
     * Returns this request with the languages that may be spoken.
     *
     * @param languages language codes, as the provider names them
     * @return the new request
     */
    public TranscriptionRequest withLanguages(List<String> languages) {
        return new TranscriptionRequest(
                model, audio, languages, vocabulary, prompt, wordTimestamps, speakers);
    }

    /**
     * Returns this request with names and terms to expect.
     *
     * @param vocabulary the names and terms
     * @return the new request
     */
    public TranscriptionRequest withVocabulary(List<String> vocabulary) {
        return new TranscriptionRequest(
                model, audio, languages, vocabulary, prompt, wordTimestamps, speakers);
    }

    /**
     * Returns this request with a text that says what the recording is about.
     *
     * @param prompt the text
     * @return the new request
     */
    public TranscriptionRequest withPrompt(String prompt) {
        return new TranscriptionRequest(
                model, audio, languages, vocabulary, prompt, wordTimestamps, speakers);
    }

    /**
     * Returns this request with or without the times of every word.
     *
     * @param wordTimestamps whether to ask for them
     * @return the new request
     */
    public TranscriptionRequest withWordTimestamps(boolean wordTimestamps) {
        return new TranscriptionRequest(
                model, audio, languages, vocabulary, prompt, wordTimestamps, speakers);
    }

    /**
     * Returns this request with or without who says what.
     *
     * @param speakers whether to ask for it
     * @return the new request
     */
    public TranscriptionRequest withSpeakers(boolean speakers) {
        return new TranscriptionRequest(
                model, audio, languages, vocabulary, prompt, wordTimestamps, speakers);
    }

    /**
     * Strictly parses a request from a plain {@link Map}, refusing unknown fields.
     *
     * @param map plain parameter map
     * @return parsed request
     */
    public static TranscriptionRequest fromMap(Map<String, ? extends @Nullable Object> map) {
        return fromJson(JsonValue.fromJava(Objects.requireNonNull(map, "map")));
    }

    /**
     * Strictly parses a request from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed request
     */
    public static TranscriptionRequest fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "TranscriptionRequest", KNOWN_FIELDS);
        return new TranscriptionRequest(
                fields.string("model"),
                MediaSource.fromJson(fields.object("audio")),
                Objects.requireNonNullElse(fields.optionalStrings("languages"), List.of()),
                Objects.requireNonNullElse(fields.optionalStrings("vocabulary"), List.of()),
                fields.optionalString("prompt"),
                Boolean.TRUE.equals(fields.optionalBoolean("word_timestamps")),
                Boolean.TRUE.equals(fields.optionalBoolean("speakers")));
    }
}

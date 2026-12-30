package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * A recording to turn into text with {@link Transcriber#transcribe(TranscriptionRequest,
 * CancellationToken)} ({@code spec/v0.3.md} §7.3).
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
 * @param providerOptions settings of the provider that the request has no field for, by its own
 *     names ({@code spec/v0.3.md} §7); default empty
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptionRequest(
        String model,
        MediaSource audio,
        List<String> languages,
        List<String> vocabulary,
        @Nullable String prompt,
        boolean wordTimestamps,
        boolean speakers,
        JsonValue.JsonObject providerOptions) {
    private static final String MODEL_KEY = "model";
    private static final String AUDIO_KEY = "audio";
    private static final String LANGUAGES_KEY = "languages";
    private static final String VOCABULARY_KEY = "vocabulary";
    private static final String PROMPT_KEY = "prompt";
    private static final String WORD_TIMESTAMPS_KEY = "word_timestamps";
    private static final String SPEAKERS_KEY = "speakers";
    private static final String PROVIDER_OPTIONS_KEY = "provider_options";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    MODEL_KEY,
                    AUDIO_KEY,
                    LANGUAGES_KEY,
                    VOCABULARY_KEY,
                    PROMPT_KEY,
                    WORD_TIMESTAMPS_KEY,
                    SPEAKERS_KEY,
                    PROVIDER_OPTIONS_KEY);

    /** Compact constructor taking immutable copies of the lists. */
    public TranscriptionRequest {
        Objects.requireNonNull(model, MODEL_KEY);
        Objects.requireNonNull(audio, AUDIO_KEY);
        languages = List.copyOf(Objects.requireNonNull(languages, LANGUAGES_KEY));
        vocabulary = List.copyOf(Objects.requireNonNull(vocabulary, VOCABULARY_KEY));
        providerOptions = providerOptions == null ? JsonValue.JsonObject.EMPTY : providerOptions;
    }

    /**
     * Creates a request for the text alone.
     *
     * @param model model ID
     * @param audio the recording
     */
    public TranscriptionRequest(String model, MediaSource audio) {
        this(model, audio, List.of(), List.of(), null, false, false, JsonValue.JsonObject.EMPTY);
    }

    /**
     * Returns this request with the languages that may be spoken.
     *
     * @param languages language codes, as the provider names them
     * @return the new request
     */
    public TranscriptionRequest withLanguages(List<String> languages) {
        return new TranscriptionRequest(
                model,
                audio,
                languages,
                vocabulary,
                prompt,
                wordTimestamps,
                speakers,
                providerOptions);
    }

    /**
     * Returns this request with names and terms to expect.
     *
     * @param vocabulary the names and terms
     * @return the new request
     */
    public TranscriptionRequest withVocabulary(List<String> vocabulary) {
        return new TranscriptionRequest(
                model,
                audio,
                languages,
                vocabulary,
                prompt,
                wordTimestamps,
                speakers,
                providerOptions);
    }

    /**
     * Returns this request with a text that says what the recording is about.
     *
     * @param prompt the text
     * @return the new request
     */
    public TranscriptionRequest withPrompt(String prompt) {
        return new TranscriptionRequest(
                model,
                audio,
                languages,
                vocabulary,
                prompt,
                wordTimestamps,
                speakers,
                providerOptions);
    }

    /**
     * Returns this request with or without the times of every word.
     *
     * @param wordTimestamps whether to ask for them
     * @return the new request
     */
    public TranscriptionRequest withWordTimestamps(boolean wordTimestamps) {
        return new TranscriptionRequest(
                model,
                audio,
                languages,
                vocabulary,
                prompt,
                wordTimestamps,
                speakers,
                providerOptions);
    }

    /**
     * Returns this request with or without who says what.
     *
     * @param speakers whether to ask for it
     * @return the new request
     */
    public TranscriptionRequest withSpeakers(boolean speakers) {
        return new TranscriptionRequest(
                model,
                audio,
                languages,
                vocabulary,
                prompt,
                wordTimestamps,
                speakers,
                providerOptions);
    }

    /**
     * Returns this request with settings of the provider that it has no field for; they cannot
     * replace a field.
     *
     * @param providerOptions the settings, by the provider's own names
     * @return the new request
     */
    public TranscriptionRequest withProviderOptions(JsonValue.JsonObject providerOptions) {
        return new TranscriptionRequest(
                model, audio, languages, vocabulary, prompt, wordTimestamps, speakers, providerOptions);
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
                fields.string(MODEL_KEY),
                MediaSource.fromJson(fields.object(AUDIO_KEY)),
                fields.stringsOrEmpty(LANGUAGES_KEY),
                fields.stringsOrEmpty(VOCABULARY_KEY),
                fields.optionalString(PROMPT_KEY),
                Boolean.TRUE.equals(fields.optionalBoolean(WORD_TIMESTAMPS_KEY)),
                Boolean.TRUE.equals(fields.optionalBoolean(SPEAKERS_KEY)),
                fields.objectOrEmpty(PROVIDER_OPTIONS_KEY));
    }

    /**
     * Serializes this request to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(MODEL_KEY, model)
                .put(AUDIO_KEY, audio.toJson())
                .nonEmpty(LANGUAGES_KEY, languages)
                .nonEmpty(VOCABULARY_KEY, vocabulary)
                .put(PROMPT_KEY, prompt)
                .flag(WORD_TIMESTAMPS_KEY, wordTimestamps)
                .flag(SPEAKERS_KEY, speakers)
                .nonEmpty(PROVIDER_OPTIONS_KEY, providerOptions)
                .build();
    }
}

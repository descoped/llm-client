package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * A text to read aloud with {@link SpeechGenerator#generateSpeech(SpeechRequest,
 * CancellationToken)} ({@code spec/v0.3.md} §7.5).
 *
 * @param model model ID
 * @param input the text to read
 * @param format the audio format; required, as the providers' defaults differ
 * @param voice the provider's name for a voice
 * @param instructions how to speak: tone, pace, accent
 * @param speed how fast, {@code 1.0} being the model's own pace
 * @param providerOptions settings of the provider that the request has no field for, by its own
 *     names ({@code spec/v0.3.md} §7); default empty
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record SpeechRequest(
        String model,
        String input,
        SpeechFormat format,
        @Nullable String voice,
        @Nullable String instructions,
        @Nullable Double speed,
        JsonValue.JsonObject providerOptions) {
    private static final String MODEL_KEY = "model";
    private static final String INPUT_KEY = "input";
    private static final String FORMAT_KEY = "format";
    private static final String VOICE_KEY = "voice";
    private static final String INSTRUCTIONS_KEY = "instructions";
    private static final String SPEED_KEY = "speed";
    private static final String PROVIDER_OPTIONS_KEY = "provider_options";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    MODEL_KEY,
                    INPUT_KEY,
                    FORMAT_KEY,
                    VOICE_KEY,
                    INSTRUCTIONS_KEY,
                    SPEED_KEY,
                    PROVIDER_OPTIONS_KEY);

    /** Compact constructor checking for {@code null}. */
    public SpeechRequest {
        Objects.requireNonNull(model, MODEL_KEY);
        Objects.requireNonNull(input, INPUT_KEY);
        Objects.requireNonNull(format, FORMAT_KEY);
        providerOptions = providerOptions == null ? JsonValue.JsonObject.EMPTY : providerOptions;
    }

    /**
     * Creates a request that leaves the voice and the rest to the provider.
     *
     * @param model model ID
     * @param input the text to read
     * @param format the audio format
     */
    public SpeechRequest(String model, String input, SpeechFormat format) {
        this(model, input, format, null, null, null, JsonValue.JsonObject.EMPTY);
    }

    /**
     * Starts a request.
     *
     * @param model model ID
     * @param input the text to read
     * @param format the audio format
     * @return a new builder
     */
    public static Builder builder(String model, String input, SpeechFormat format) {
        return new Builder(model, input, format);
    }

    /** Builder of a {@link SpeechRequest}. */
    public static final class Builder {
        private final String model;
        private final String input;
        private final SpeechFormat format;
        private @Nullable String voice;
        private @Nullable String instructions;
        private @Nullable Double speed;
        private JsonValue.JsonObject providerOptions = JsonValue.JsonObject.EMPTY;

        private Builder(String model, String input, SpeechFormat format) {
            this.model = model;
            this.input = input;
            this.format = format;
        }

        /**
         * Sets the provider's name for a voice.
         *
         * @param voice the voice
         * @return this builder
         */
        public Builder voice(String voice) {
            this.voice = voice;
            return this;
        }

        /**
         * Sets how to speak: tone, pace, accent.
         *
         * @param instructions how to speak
         * @return this builder
         */
        public Builder instructions(String instructions) {
            this.instructions = instructions;
            return this;
        }

        /**
         * Sets how fast, {@code 1.0} being the model's own pace.
         *
         * @param speed above 0
         * @return this builder
         */
        public Builder speed(double speed) {
            this.speed = speed;
            return this;
        }

        /**
         * Sets settings of the provider that the request has no field for; they cannot replace a
         * field.
         *
         * @param providerOptions the settings, by the provider's own names
         * @return this builder
         */
        public Builder providerOptions(JsonValue.JsonObject providerOptions) {
            this.providerOptions = providerOptions;
            return this;
        }

        /**
         * Builds the request.
         *
         * @return the request
         */
        public SpeechRequest build() {
            return new SpeechRequest(
                    model, input, format, voice, instructions, speed, providerOptions);
        }
    }

    /**
     * Strictly parses a request from a plain {@link Map}, refusing unknown fields.
     *
     * @param map plain parameter map
     * @return parsed request
     */
    public static SpeechRequest fromMap(Map<String, ? extends @Nullable Object> map) {
        return fromJson(JsonValue.fromJava(Objects.requireNonNull(map, "map")));
    }

    /**
     * Strictly parses a request from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed request
     */
    public static SpeechRequest fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "SpeechRequest", KNOWN_FIELDS);
        SpeechFormat format;
        try {
            format = SpeechFormat.fromWireValue(fields.string(FORMAT_KEY));
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Configuration(ex.getMessage()).toException();
        }
        return new SpeechRequest(
                fields.string(MODEL_KEY),
                fields.string(INPUT_KEY),
                format,
                fields.optionalString(VOICE_KEY),
                fields.optionalString(INSTRUCTIONS_KEY),
                fields.optionalNumber(SPEED_KEY),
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
                .put(INPUT_KEY, input)
                .put(FORMAT_KEY, format.wireValue())
                .put(VOICE_KEY, voice)
                .put(INSTRUCTIONS_KEY, instructions)
                .put(SPEED_KEY, speed)
                .nonEmpty(PROVIDER_OPTIONS_KEY, providerOptions)
                .build();
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * An image to make or to change with {@link ImageGenerator#generateImage(ImageRequest,
 * CancellationToken)} ({@code spec/v0.3.md} §7.4).
 *
 * @param model model ID
 * @param prompt what the image shows, or what to change
 * @param images images to edit or to work from
 * @param size the size in pixels; Gemini takes a shape and a resolution instead
 * @param aspectRatio the shape, such as {@code 16:9}
 * @param resolution the size class that goes with a shape, such as {@code 2K}
 * @param quality in the provider's own words, such as {@code low} or {@code high}
 * @param background what is behind the subject
 * @param outputFormat the file format
 * @param count how many images to make; the provider decides when it is left out
 * @param seed asks for the same image again, where the server honours it; from 0 to 2^53 - 1
 * @param providerOptions settings of the provider that the request has no field for, by its own
 *     names ({@code spec/v0.3.md} §7); default empty
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ImageRequest(
        String model,
        String prompt,
        List<MediaSource> images,
        @Nullable ImageSize size,
        @Nullable String aspectRatio,
        @Nullable String resolution,
        @Nullable String quality,
        @Nullable ImageBackground background,
        @Nullable ImageFormat outputFormat,
        @Nullable Integer count,
        @Nullable Long seed,
        JsonValue.JsonObject providerOptions) {
    private static final String MODEL_KEY = "model";
    private static final String PROMPT_KEY = "prompt";
    private static final String IMAGES_KEY = "images";
    private static final String ASPECT_RATIO_KEY = "aspect_ratio";
    private static final String RESOLUTION_KEY = "resolution";
    private static final String QUALITY_KEY = "quality";
    private static final String BACKGROUND_KEY = "background";
    private static final String OUTPUT_FORMAT_KEY = "output_format";
    private static final String COUNT_KEY = "count";
    private static final String PROVIDER_OPTIONS_KEY = "provider_options";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    MODEL_KEY,
                    PROMPT_KEY,
                    IMAGES_KEY,
                    "size",
                    ASPECT_RATIO_KEY,
                    RESOLUTION_KEY,
                    QUALITY_KEY,
                    BACKGROUND_KEY,
                    OUTPUT_FORMAT_KEY,
                    COUNT_KEY,
                    "seed",
                    PROVIDER_OPTIONS_KEY);

    /** Compact constructor taking an immutable copy of the images. */
    public ImageRequest {
        Objects.requireNonNull(model, MODEL_KEY);
        Objects.requireNonNull(prompt, PROMPT_KEY);
        images = List.copyOf(Objects.requireNonNull(images, IMAGES_KEY));
        providerOptions = providerOptions == null ? JsonValue.JsonObject.EMPTY : providerOptions;
    }

    /**
     * Creates a request that leaves everything else to the provider.
     *
     * @param model model ID
     * @param prompt what the image shows
     */
    public ImageRequest(String model, String prompt) {
        this(model, prompt, List.of(), null, null, null, null, null, null, null, null,
                JsonValue.JsonObject.EMPTY);
    }

    /**
     * Starts a request.
     *
     * @param model model ID
     * @param prompt what the image shows, or what to change
     * @return a new builder
     */
    public static Builder builder(String model, String prompt) {
        return new Builder(model, prompt);
    }

    /** Builder of an {@link ImageRequest}. */
    public static final class Builder {
        private final String model;
        private final String prompt;
        private List<MediaSource> images = List.of();
        private @Nullable ImageSize size;
        private @Nullable String aspectRatio;
        private @Nullable String resolution;
        private @Nullable String quality;
        private @Nullable ImageBackground background;
        private @Nullable ImageFormat outputFormat;
        private @Nullable Integer count;
        private @Nullable Long seed;
        private JsonValue.JsonObject providerOptions = JsonValue.JsonObject.EMPTY;

        private Builder(String model, String prompt) {
            this.model = model;
            this.prompt = prompt;
        }

        /**
         * Sets images to edit or to work from.
         *
         * @param images images to edit or to work from
         * @return this builder
         */
        public Builder images(List<MediaSource> images) {
            this.images = images;
            return this;
        }

        /**
         * Sets the size in pixels; Gemini takes a shape and a resolution instead.
         *
         * @param width pixels across
         * @param height pixels down
         * @return this builder
         */
        public Builder size(int width, int height) {
            this.size = new ImageSize(width, height);
            return this;
        }

        /**
         * Sets the shape, such as {@code 16:9}.
         *
         * @param aspectRatio the shape, such as {@code 16:9}
         * @return this builder
         */
        public Builder aspectRatio(String aspectRatio) {
            this.aspectRatio = aspectRatio;
            return this;
        }

        /**
         * Sets the size class that goes with a shape, such as {@code 2K}.
         *
         * @param resolution the size class that goes with a shape, such as {@code 2K}
         * @return this builder
         */
        public Builder resolution(String resolution) {
            this.resolution = resolution;
            return this;
        }

        /**
         * Sets the quality, in the provider's own words, such as {@code low} or {@code high}.
         *
         * @param quality in the provider's own words, such as {@code low} or {@code high}
         * @return this builder
         */
        public Builder quality(String quality) {
            this.quality = quality;
            return this;
        }

        /**
         * Sets what is behind the subject.
         *
         * @param background what is behind the subject
         * @return this builder
         */
        public Builder background(ImageBackground background) {
            this.background = background;
            return this;
        }

        /**
         * Sets the file format.
         *
         * @param outputFormat the file format
         * @return this builder
         */
        public Builder outputFormat(ImageFormat outputFormat) {
            this.outputFormat = outputFormat;
            return this;
        }

        /**
         * Sets how many images to make; the provider decides when it is left out.
         *
         * @param count how many images to make; the provider decides when it is left out
         * @return this builder
         */
        public Builder count(int count) {
            this.count = count;
            return this;
        }

        /**
         * Asks for the same image again, where the server honours it.
         *
         * @param seed the seed, from 0 to 2^53 - 1
         * @return this builder
         */
        public Builder seed(long seed) {
            this.seed = seed;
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
        public ImageRequest build() {
            return new ImageRequest(
                    model,
                    prompt,
                    images,
                    size,
                    aspectRatio,
                    resolution,
                    quality,
                    background,
                    outputFormat,
                    count,
                    seed,
                    providerOptions);
        }
    }

    /**
     * Strictly parses a request from a plain {@link Map}, refusing unknown fields.
     *
     * @param map plain parameter map
     * @return parsed request
     */
    public static ImageRequest fromMap(Map<String, ? extends @Nullable Object> map) {
        return fromJson(JsonValue.fromJava(Objects.requireNonNull(map, "map")));
    }

    /**
     * Strictly parses a request from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return parsed request
     */
    public static ImageRequest fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ImageRequest", KNOWN_FIELDS);
        return new ImageRequest(
                fields.string(MODEL_KEY),
                fields.string(PROMPT_KEY),
                fields.listOrEmpty(IMAGES_KEY, MediaSource::fromJson),
                fields.optionalOf("size", ImageSize::fromJson),
                fields.optionalString(ASPECT_RATIO_KEY),
                fields.optionalString(RESOLUTION_KEY),
                fields.optionalString(QUALITY_KEY),
                fields.optionalMember(BACKGROUND_KEY, ImageBackground::fromWireValue),
                fields.optionalMember(OUTPUT_FORMAT_KEY, ImageFormat::fromWireValue),
                fields.optionalInt(COUNT_KEY),
                fields.optionalCount("seed"),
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
                .put(PROMPT_KEY, prompt)
                .nonEmpty(IMAGES_KEY, images.stream().map(MediaSource::toJson).toList())
                .put("size", size == null ? null : size.toJson())
                .put(ASPECT_RATIO_KEY, aspectRatio)
                .put(RESOLUTION_KEY, resolution)
                .put(QUALITY_KEY, quality)
                .put(BACKGROUND_KEY, background == null ? null : background.wireValue())
                .put(OUTPUT_FORMAT_KEY, outputFormat == null ? null : outputFormat.wireValue())
                .put(COUNT_KEY, count)
                .put("seed", seed)
                .nonEmpty(PROVIDER_OPTIONS_KEY, providerOptions)
                .build();
    }
}

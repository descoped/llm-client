package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ImageFormat;
import io.descoped.llm.client.ImageGenerator;
import io.descoped.llm.client.ImageRequest;
import io.descoped.llm.client.ImageResponse;
import io.descoped.llm.client.ImageSize;
import io.descoped.llm.client.ImageUsage;
import io.descoped.llm.client.MediaSource;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonValue;
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/** The image generator of every adapter that has one ({@code spec/v0.3.md} §7.4). */
public final class HttpImageGenerator implements ImageGenerator {
    /** The largest integer that every JSON reader holds exactly (RFC 8259 §6). */
    private static final long MAX_SEED = (1L << 53) - 1;

    /**
     * What the image generator uses of its provider, which keeps the only copy of the secret and can
     * be closed.
     */
    interface Connection {
        ProviderKind kind();

        HttpEgress egress();

        /** Throws {@code configuration} once the provider is closed. */
        void checkNotClosed();

        URI imageUri(ImageRequest request);

        CallBody imageBody(ImageRequest request);

        HttpRequest post(URI uri, CallBody body);

        LlmProviderError classifyImageError(HttpEgress.ErrorResponse resp, String model);

        ImageResponse readImages(byte[] body, String model);

        /** The tokens of an answer, as {@link #callUsage} gives them. */
        @Nullable TokenUsage readImageUsage(JsonValue.JsonObject answer);
    }

    private final Connection connection;

    HttpImageGenerator(Connection connection) {
        this.connection = connection;
    }

    @Override
    public ImageResponse generateImage(ImageRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        connection.checkNotClosed();
        checkRequest(request);
        request.images().forEach(this::checkImage);
        String model = request.model();
        CallBody payload = connection.imageBody(request);
        return connection
                .egress()
                .unary(
                        cancel,
                        HttpEgress.CallSpec.generateImage(model, connection::readImageUsage),
                        // Built at each attempt, once it is admitted (spec §6.2.1).
                        () -> connection.post(connection.imageUri(request), payload),
                        resp -> connection.classifyImageError(resp, model),
                        body -> connection.readImages(body, model),
                        HttpImageGenerator::callUsage);
    }

    /**
     * The tokens of a call as a limiter and an observer get them.
     *
     * @param response the answer
     * @return its tokens, or {@code null} when the provider reports none
     */
    public static @Nullable TokenUsage callUsage(ImageResponse response) {
        return callUsage(response.usage());
    }

    static @Nullable TokenUsage callUsage(@Nullable ImageUsage usage) {
        return usage == null
                ? null
                : AdapterSupport.countedTokens(usage.inputTokens(), usage.outputTokens());
    }

    /** The checks of everything but the images, in the spec's order. */
    private void checkRequest(ImageRequest request) {
        if (AdapterSupport.isBlank(request.model())) {
            throw refused("request.model must not be empty");
        }
        if (request.prompt().isEmpty()) {
            throw refused("request.prompt must not be empty");
        }
        ImageSize size = request.size();
        if (size != null && (size.width() < 1 || size.height() < 1)) {
            throw refused("request.size must be at least 1 pixel each way");
        }
        refuseEmpty("aspect_ratio", request.aspectRatio());
        refuseEmpty("resolution", request.resolution());
        refuseEmpty("quality", request.quality());
        if (request.count() != null && request.count() < 1) {
            throw refused("request.count must be at least 1");
        }
        Long seed = request.seed();
        if (seed != null && (seed < 0 || seed > MAX_SEED)) {
            throw refused("request.seed must be from 0 to " + MAX_SEED);
        }
        switch (connection.kind()) {
            case OPENAI -> {
                refuseShape(request);
                refuseField("seed", seed != null);
            }
            case OPENAI_COMPATIBLE -> refuseShape(request);
            case OPENROUTER -> {
                // OpenRouter takes every field (spec §7.4): nothing to refuse.
            }
            case GEMINI -> {
                refuseField("size", size != null);
                refuseField("quality", request.quality() != null);
                refuseField("count above 1", request.count() != null && request.count() > 1);
                refuseField("seed", seed != null);
                if (request.outputFormat() == ImageFormat.WEBP) {
                    throw refused("gemini makes no webp");
                }
            }
            case ANTHROPIC -> throw refused("anthropic makes no images");
            case SYSTEM_ONE -> throw refused("system_one makes no images");
        }
    }

    private static void refuseEmpty(String field, @Nullable String text) {
        if ("".equals(text)) {
            throw refused("request." + field + " must not be empty");
        }
    }

    private static void refuseShape(ImageRequest request) {
        refuseField("aspect_ratio", request.aspectRatio() != null);
        refuseField("resolution", request.resolution() != null);
    }

    private static void refuseField(String field, boolean given) {
        if (given) {
            throw refused("this provider has no field for request." + field);
        }
    }

    private void checkImage(MediaSource image) {
        switch (image) {
            case MediaSource.Url(var url) -> {
                if (connection.kind() == ProviderKind.OPENAI_COMPATIBLE) {
                    throw Images.byUrl();
                }
                if (AdapterSupport.isBlank(url)) {
                    throw refused("the url of an image must not be empty");
                }
            }
            case MediaSource.Base64(var mediaType, var data) -> {
                if (!AdapterSupport.isImageType(mediaType)) {
                    throw refused("an image must have an image media type, such as image/png");
                }
                if (AdapterSupport.decodeBase64(data).isEmpty()) {
                    throw refused("the data of an image must be base64 and not empty");
                }
            }
        }
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

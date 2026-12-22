package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.GeneratedImage;
import io.descoped.llm.client.ImageRequest;
import io.descoped.llm.client.ImageResponse;
import io.descoped.llm.client.ImageUsage;
import io.descoped.llm.client.MediaSource;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/** The request bodies and the answers of the image generators ({@code spec/v0.3.md} §7.4). */
final class Images {
    /** Gemini's field for the media type of an image, sent and received. */
    private static final String MIME_TYPE = "mimeType";

    private Images() {}

    /** The fields of OpenAI's dialect, in the order a form has them. */
    private static JsonValue.JsonObject.Builder commonBody(ImageRequest request) {
        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("prompt", request.prompt());
        if (request.size() != null) {
            body.put("size", request.size().width() + "x" + request.size().height());
        }
        if (request.quality() != null) {
            body.put("quality", request.quality());
        }
        if (request.background() != null) {
            body.put("background", request.background().wireValue());
        }
        if (request.outputFormat() != null) {
            body.put("output_format", request.outputFormat().wireValue());
        }
        if (request.count() != null) {
            body.put("n", request.count().longValue());
        }
        if (request.seed() != null) {
            body.put("seed", request.seed().longValue());
        }
        return body;
    }

    /** The body for OpenAI's own API; with images it goes to {@code images/edits}. */
    static CallBody openAiBody(ImageRequest request) {
        JsonValue.JsonObject.Builder body = commonBody(request);
        if (!request.images().isEmpty()) {
            body.put(
                    "images",
                    each(request.images(), image -> object("image_url", AdapterSupport.mediaUrl(image))));
        }
        return CallBody.json(body.build(), request.providerOptions());
    }

    /**
     * The body for another server of OpenAI's dialect: JSON, or a form when it holds images.
     *
     * @param responseFormat whether to ask for the image instead of its URL; Azure's models refuse the
     *     field
     */
    static CallBody compatBody(ImageRequest request, boolean responseFormat) {
        JsonValue.JsonObject.Builder builder = commonBody(request);
        if (responseFormat) {
            builder.put("response_format", "b64_json");
        }
        JsonValue.JsonObject body = builder.build();
        if (request.images().isEmpty()) {
            return CallBody.json(body, request.providerOptions());
        }
        List<CallBody.Field> fields = new ArrayList<>();
        body.fields()
                .forEach(
                        (name, value) ->
                                fields.add(
                                        new CallBody.Field(
                                                name, ProviderOptions.partText(value))));
        String name = request.images().size() == 1 ? "image" : "image[]";
        List<CallBody.File> files = new ArrayList<>();
        for (MediaSource image : request.images()) {
            switch (image) {
                case MediaSource.Url _ -> throw byUrl();
                case MediaSource.Base64(var mediaType, var data) -> {
                    String filename = mediaType.toLowerCase(Locale.ROOT).replace('/', '.');
                    byte[] bytes = AdapterSupport.decodeBase64(data).orElseThrow();
                    files.add(new CallBody.File(name, filename, mediaType, bytes));
                }
            }
        }
        return CallBody.form(fields, files, request.providerOptions());
    }

    static LlmProviderException byUrl() {
        return new LlmProviderError.Configuration(
                        "this provider takes an image only as base64 data, not by URL")
                .toException();
    }

    /**
     * The body of OpenRouter.
     *
     * @param preferences the {@code provider} object, or {@code null}
     */
    static CallBody openRouterBody(ImageRequest request, @Nullable JsonValue preferences) {
        JsonValue.JsonObject.Builder body = commonBody(request);
        if (request.aspectRatio() != null) {
            body.put("aspect_ratio", request.aspectRatio());
        }
        if (request.resolution() != null) {
            body.put("resolution", request.resolution());
        }
        if (!request.images().isEmpty()) {
            body.put(
                    "input_references",
                    each(
                            request.images(),
                            image ->
                                    JsonValue.objectBuilder()
                                            .put("type", "image_url")
                                            .put(
                                                    "image_url",
                                                    object("url", AdapterSupport.mediaUrl(image)))
                                            .build()));
        }
        if (preferences != null) {
            body.put("provider", preferences);
        }
        return CallBody.json(body.build(), request.providerOptions());
    }

    static CallBody geminiBody(ImageRequest request) {
        List<JsonValue> parts = new ArrayList<>();
        parts.add(object("text", request.prompt()));
        for (MediaSource image : request.images()) {
            parts.add(
                    switch (image) {
                        case MediaSource.Url(var url) ->
                                JsonValue.objectBuilder()
                                        .put("fileData", object("fileUri", url))
                                        .build();
                        case MediaSource.Base64(var mediaType, var data) ->
                                JsonValue.objectBuilder()
                                        .put(
                                                "inlineData",
                                                JsonValue.objectBuilder()
                                                        .put(MIME_TYPE, mediaType)
                                                        .put("data", data)
                                                        .build())
                                        .build();
                    });
        }
        JsonValue.JsonObject.Builder imageConfig = JsonValue.objectBuilder();
        if (request.aspectRatio() != null) {
            imageConfig.put("aspectRatio", request.aspectRatio());
        }
        if (request.resolution() != null) {
            imageConfig.put("imageSize", request.resolution());
        }
        if (request.background() != null) {
            imageConfig.put("background", upper(request.background().wireValue()));
        }
        // With TEXT beside it, a model that makes no image answers with a sentence and STOP.
        JsonValue.JsonObject.Builder config =
                JsonValue.objectBuilder()
                        .put("responseModalities", JsonValue.array(JsonValue.of("IMAGE")));
        JsonValue.JsonObject shape = imageConfig.build();
        if (!shape.fields().isEmpty()) {
            config.put("imageConfig", shape);
        }
        if (request.outputFormat() != null) {
            String type = "IMAGE_" + upper(request.outputFormat().wireValue());
            config.put(
                    "responseFormat",
                    JsonValue.objectBuilder().put("image", object(MIME_TYPE, type)).build());
        }
        JsonValue content =
                JsonValue.objectBuilder()
                        .put("role", "user")
                        .put("parts", JsonValue.array(parts))
                        .build();
        JsonValue.JsonObject body =
                JsonValue.objectBuilder()
                        .put("contents", JsonValue.array(content))
                        .put("generationConfig", config.build())
                        .build();
        return CallBody.json(body, request.providerOptions());
    }

    private static String upper(String text) {
        return text.toUpperCase(Locale.ROOT);
    }

    private static JsonValue object(String key, String value) {
        return JsonValue.objectBuilder().put(key, value).build();
    }

    private static JsonValue each(List<MediaSource> images, Function<MediaSource, JsonValue> write) {
        return JsonValue.array(images.stream().map(write).toList());
    }

    /** The error of a prompt that OpenAI or Azure refuses, whatever the HTTP status. */
    static Optional<LlmProviderError> refusedPrompt(byte[] body) {
        try {
            return JsonCodec.parse(body)
                    .asObject()
                    .flatMap(answer -> answer.getObject("error"))
                    .flatMap(Images::refusedPrompt);
        } catch (IllegalArgumentException _) {
            return Optional.empty();
        }
    }

    static Optional<LlmProviderError> refusedPrompt(JsonValue.JsonObject error) {
        return switch (error.getString("code").orElse("")) {
            case "moderation_blocked", "content_policy_violation", "contentFilter" ->
                    Optional.of(new LlmProviderError.Filtered(new SafetyCategory.Safety()));
            default -> Optional.empty();
        };
    }

    /** The images in an answer of OpenAI's dialect; the caller has handled an error object. */
    static ImageResponse readOpenAi(JsonValue.JsonObject answer, @Nullable UpstreamRoute route) {
        String stated =
                switch (answer.getString("output_format").orElse("")) {
                    case "png" -> "image/png";
                    case "jpeg" -> "image/jpeg";
                    case "webp" -> "image/webp";
                    default -> null;
                };
        List<GeneratedImage> images =
                AdapterSupport.entries(answer, "data").stream()
                        .map(
                                entry ->
                                        image(
                                                entry.getString("b64_json"),
                                                AdapterSupport.nonEmpty(entry, "media_type")
                                                        .orElse(stated)))
                        .toList();
        JsonValue.JsonObject counts =
                answer.getObject("usage").orElseGet(() -> JsonValue.objectBuilder().build());
        return response(
                images,
                AdapterSupport.nonEmpty(answer, "model").orElse(null),
                AdapterSupport.tokenCount(counts, "input_tokens")
                        .or(() -> AdapterSupport.tokenCount(counts, "prompt_tokens"))
                        .orElse(null),
                AdapterSupport.tokenCount(counts, "output_tokens")
                        .or(() -> AdapterSupport.tokenCount(counts, "completion_tokens"))
                        .orElse(null),
                route);
    }

    /**
     * The images in an answer of Gemini.
     *
     * @param finishReason maps Gemini's reasons, {@code null} included
     */
    static ImageResponse readGemini(
            byte[] body, Function<@Nullable String, FinishReason> finishReason) {
        JsonValue.JsonObject answer = AdapterSupport.readAnswer(body, "image");
        List<GeneratedImage> images =
                AdapterSupport.finishedGeminiCandidate(answer, "image", finishReason)
                        .getObject("content")
                        .map(content -> AdapterSupport.entries(content, "parts"))
                        .orElse(List.of())
                        .stream()
                        // A thought is a draft.
                        .filter(part -> !part.getBoolean("thought").orElse(false))
                        .flatMap(part -> part.getObject("inlineData").stream())
                        .map(
                                file ->
                                        image(
                                                file.getString("data"),
                                                AdapterSupport.nonEmpty(file, MIME_TYPE)
                                                        .orElse(null)))
                        .toList();
        return response(
                images,
                AdapterSupport.nonEmpty(answer, "modelVersion").orElse(null),
                AdapterSupport.geminiInputTokens(answer),
                AdapterSupport.geminiOutputTokens(answer),
                null);
    }

    private static ImageResponse response(
            List<GeneratedImage> images,
            @Nullable String model,
            @Nullable Long inputTokens,
            @Nullable Long outputTokens,
            @Nullable UpstreamRoute route) {
        if (images.isEmpty()) {
            throw malformed("the answer has no image");
        }
        ImageUsage usage =
                inputTokens == null && outputTokens == null
                        ? null
                        : new ImageUsage(inputTokens, outputTokens);
        return new ImageResponse(images, model, usage, route);
    }

    /** An image of the type the provider states, or else of the type its first bytes show. */
    private static GeneratedImage image(Optional<String> data, @Nullable String stated) {
        byte[] bytes =
                data.flatMap(AdapterSupport::decodeBase64)
                        .orElseThrow(
                                () ->
                                        malformed(
                                                "an image of the answer is missing, empty or not"
                                                        + " base64"));
        String mediaType = stated == null ? sniff(bytes) : stated;
        if (mediaType == null) {
            throw malformed("the answer does not say what type an image is");
        }
        return new GeneratedImage(mediaType, bytes);
    }

    /**
     * The image type patterns of the WHATWG MIME Sniffing Standard, for the formats a request can
     * name.
     */
    private static @Nullable String sniff(byte[] bytes) {
        String start =
                new String(bytes, 0, Math.min(bytes.length, 14), StandardCharsets.ISO_8859_1);
        if (start.startsWith("\u0089PNG\r\n\u001a\n")) {
            return "image/png";
        }
        if (start.startsWith("\u00ff\u00d8\u00ff")) {
            return "image/jpeg";
        }
        return start.startsWith("RIFF") && start.startsWith("WEBPVP", 8) ? "image/webp" : null;
    }

    private static LlmProviderException malformed(String message) {
        return new LlmProviderError.Parse(message).toException();
    }
}

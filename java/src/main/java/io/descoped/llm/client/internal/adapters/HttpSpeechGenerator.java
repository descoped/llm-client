package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.SpeechFormat;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.SpeechRequest;
import io.descoped.llm.client.SpeechResponse;
import io.descoped.llm.client.SpeechUsage;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.URI;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/** The speech generator of every adapter that has one ({@code spec/v0.1.md} §7.5). */
public final class HttpSpeechGenerator implements SpeechGenerator {

    /**
     * What the speech generator uses of its provider, which keeps the only copy of the secret and
     * can be closed.
     */
    interface Connection {
        ProviderKind kind();

        HttpEgress egress();

        /** Throws {@code configuration} once the provider is closed. */
        void checkNotClosed();

        URI speechUri(SpeechRequest request);

        CallBody speechBody(SpeechRequest request);

        HttpRequest post(URI uri, CallBody body);

        LlmProviderError classifySpeechError(HttpEgress.ErrorResponse resp, String model);

        /** Reads the answer; {@code contentType} is its header, {@code null} when it has none. */
        SpeechResponse readSpeech(@Nullable String contentType, byte[] body, SpeechRequest request);
    }

    private final Connection connection;

    HttpSpeechGenerator(Connection connection) {
        this.connection = connection;
    }

    @Override
    public SpeechResponse generateSpeech(SpeechRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        connection.checkNotClosed();
        checkRequest(request);
        String model = request.model();
        CallBody payload = connection.speechBody(request);
        URI uri = connection.speechUri(request);
        return connection
                .egress()
                .unaryTyped(
                        cancel,
                        HttpEgress.CallSpec.generateSpeech(model),
                        () -> connection.post(uri, payload),
                        resp -> connection.classifySpeechError(resp, model),
                        (type, body) -> connection.readSpeech(type, body, request),
                        HttpSpeechGenerator::callUsage);
    }

    /**
     * The tokens of a call as a limiter and an observer get them.
     *
     * @param response the answer
     * @return its tokens, or {@code null} when the provider reports none
     */
    public static @Nullable TokenUsage callUsage(SpeechResponse response) {
        SpeechUsage usage = response.usage();
        return usage == null
                ? null
                : AdapterSupport.countedTokens(usage.inputTokens(), usage.outputTokens());
    }

    /** The checks before any HTTP call, in the spec's order. */
    private void checkRequest(SpeechRequest request) {
        if (AdapterSupport.isBlank(request.model())) {
            throw refused("request.model must not be empty");
        }
        if (request.input().isEmpty()) {
            throw refused("request.input must not be empty");
        }
        if ("".equals(request.voice())) {
            throw refused("request.voice must not be empty");
        }
        if ("".equals(request.instructions())) {
            throw refused("request.instructions must not be empty");
        }
        Double speed = request.speed();
        if (speed != null && !(Double.isFinite(speed) && speed > 0)) {
            throw refused("request.speed must be a finite number above 0");
        }
        if (speed != null && connection.kind() == ProviderKind.GEMINI) {
            throw refused(
                    "this provider has no field for request.speed; ask for a pace in"
                            + " request.instructions");
        }
    }

    /**
     * The body of {@code openai_compatible} and OpenRouter.
     *
     * @param preferences OpenRouter's {@code provider} object, or {@code null}
     */
    static CallBody openAiBody(SpeechRequest request, @Nullable JsonValue preferences) {
        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("input", request.input())
                        .put("response_format", request.format().wireValue());
        if (request.voice() != null) {
            body.put("voice", request.voice());
        }
        if (request.instructions() != null) {
            body.put("instructions", request.instructions());
        }
        if (request.speed() != null) {
            body.put("speed", request.speed());
        }
        if (preferences != null) {
            body.put("provider", preferences);
        }
        return CallBody.json(body.build(), request.providerOptions());
    }

    static CallBody geminiBody(SpeechRequest request) {
        JsonValue.JsonObject.Builder part =
                JsonValue.objectBuilder().put("text", request.input());
        if (request.instructions() != null) {
            part.put("speechMetadata", object("style", request.instructions()));
        }
        JsonValue.JsonObject.Builder config =
                JsonValue.objectBuilder()
                        .put("responseModalities", JsonValue.array(JsonValue.of("AUDIO")));
        if (request.voice() != null) {
            config.put(
                    "speechConfig",
                    object(
                            "voiceConfig",
                            object("prebuiltVoiceConfig", object("voiceName", request.voice()))));
        }
        config.put(
                "responseFormat",
                object("audio", object("mimeType", geminiFormat(request.format()))));
        JsonValue content =
                JsonValue.objectBuilder()
                        .put("role", "user")
                        .put("parts", JsonValue.array(List.of(part.build())))
                        .build();
        JsonValue.JsonObject body =
                JsonValue.objectBuilder()
                        .put("contents", JsonValue.array(content))
                        .put("generationConfig", config.build())
                        .build();
        return CallBody.json(body, request.providerOptions());
    }

    private static String geminiFormat(SpeechFormat format) {
        return switch (format) {
            case WAV -> "AUDIO_WAV";
            case PCM -> "AUDIO_L16";
            case MP3 -> "AUDIO_MP3";
        };
    }

    /** The media type of a format, for an answer that does not state one. */
    private static String formatType(SpeechFormat format) {
        return switch (format) {
            case WAV -> "audio/wav";
            case PCM -> "audio/pcm";
            case MP3 -> "audio/mpeg";
        };
    }

    /**
     * Reads an answer of OpenAI's dialect: the body is the audio, and its {@code Content-Type} says
     * what it is. A body not stated as audio that is a JSON object with a top-level {@code error}
     * object is the upstream failure of spec §7, which {@code upstreamError} classifies as on every
     * other call of the dialect.
     */
    static SpeechResponse readAudio(
            @Nullable String contentType,
            byte[] body,
            SpeechFormat format,
            Function<JsonValue.JsonObject, LlmProviderError> upstreamError) {
        String stated = contentType == null ? "" : contentType.strip();
        int semicolon = stated.indexOf(';');
        String essence =
                (semicolon < 0 ? stated : stated.substring(0, semicolon))
                        .strip()
                        .toLowerCase(Locale.ROOT);
        if (!essence.startsWith("audio/")) {
            var error = jsonObject(body).flatMap(o -> o.getObject("error"));
            if (error.isPresent()) {
                throw upstreamError.apply(error.get()).toException();
            }
        }
        String mediaType;
        // RFC 9110 §8.3: what a recipient assumes without a type.
        if (essence.isEmpty() || essence.equals("application/octet-stream")) {
            mediaType = formatType(format);
        } else if (essence.startsWith("audio/")) {
            mediaType = stated;
        } else {
            throw malformed("the answer is " + essence + ", not audio");
        }
        if (body.length == 0) {
            throw malformed("the answer has no audio");
        }
        return new SpeechResponse(body, mediaType, null, null);
    }

    /** The body as a JSON object, or empty when it is not one. */
    private static Optional<JsonValue.JsonObject> jsonObject(byte[] body) {
        try {
            return JsonCodec.parse(new String(body, StandardCharsets.UTF_8)).asObject();
        } catch (IllegalArgumentException notJson) {
            return Optional.empty();
        }
    }

    /**
     * Reads an answer of Gemini.
     *
     * @param finishReason maps Gemini's reasons, {@code null} included
     */
    static SpeechResponse readGemini(
            byte[] body, Function<@Nullable String, FinishReason> finishReason) {
        JsonValue.JsonObject answer = AdapterSupport.readAnswer(body, "speech");
        List<JsonValue.JsonObject> files =
                AdapterSupport.finishedGeminiCandidate(answer, "speech", finishReason)
                        .getObject("content")
                        .map(content -> AdapterSupport.entries(content, "parts"))
                        .orElse(List.of())
                        .stream()
                        .flatMap(part -> part.getObject("inlineData").stream())
                        .toList();
        if (files.size() != 1) {
            throw malformed("the answer has " + files.size() + " parts with audio, not one");
        }
        JsonValue.JsonObject file = files.getFirst();
        String mediaType =
                AdapterSupport.nonEmpty(file, "mimeType")
                        .orElseThrow(
                                () -> malformed("the answer does not say what type the audio is"));
        byte[] audio =
                file.getString("data")
                        .flatMap(AdapterSupport::decodeBase64)
                        .orElseThrow(
                                () ->
                                        malformed(
                                                "the audio of the answer is missing, empty or not"
                                                        + " base64"));
        Long inputTokens = AdapterSupport.geminiInputTokens(answer);
        Long outputTokens = AdapterSupport.geminiOutputTokens(answer);
        return new SpeechResponse(
                audio,
                mediaType,
                AdapterSupport.nonEmpty(answer, "modelVersion").orElse(null),
                inputTokens == null && outputTokens == null
                        ? null
                        : new SpeechUsage(inputTokens, outputTokens));
    }

    private static JsonValue.JsonObject object(String key, String value) {
        return JsonValue.objectBuilder().put(key, value).build();
    }

    private static JsonValue.JsonObject object(String key, JsonValue value) {
        return JsonValue.objectBuilder().put(key, value).build();
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }

    private static LlmProviderException malformed(String message) {
        return new LlmProviderError.Parse(message).toException();
    }
}

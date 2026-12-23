package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.SpeechChunk;
import io.descoped.llm.client.SpeechFormat;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.SpeechRequest;
import io.descoped.llm.client.SpeechResponse;
import io.descoped.llm.client.SpeechStream;
import io.descoped.llm.client.SpeechUsage;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.SseParser;
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/**
 * The speech generator of every adapter that has one ({@code spec/v0.3.md} §7.5), unary and
 * streaming.
 */
public final class HttpSpeechGenerator implements SpeechGenerator {
    /** The operation, as the errors of an answer name it. */
    private static final String OPERATION = "speech";

    private static final String NO_AUDIO = "the answer has no audio";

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

        /** The tokens of a unary answer, as {@link #callUsage} gives them. */
        @Nullable TokenUsage readSpeechUsage(JsonValue.JsonObject answer);

        URI speechStreamUri(SpeechRequest request);

        HttpRequest postStream(URI uri, CallBody body);

        /**
         * Reads a streamed answer whose {@code 2xx} head arrived: its body is the audio, or the
         * provider's events.
         */
        SpeechStream readSpeechStream(
                HttpEgress.StreamHead head,
                HttpEgress.CallSpec call,
                SpeechRequest request,
                CancellationToken cancel);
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
        return connection
                .egress()
                .unaryTyped(
                        cancel,
                        HttpEgress.CallSpec.generateSpeech(model, connection::readSpeechUsage),
                        // Built at each attempt, once it is admitted (spec §6.2.1).
                        () -> connection.post(connection.speechUri(request), payload),
                        resp -> connection.classifySpeechError(resp, model),
                        (type, body) -> connection.readSpeech(type, body, request),
                        HttpSpeechGenerator::callUsage);
    }

    @Override
    public SpeechStream generateSpeechStream(SpeechRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        connection.checkNotClosed();
        checkRequest(request);
        if (connection.kind() == ProviderKind.GEMINI && request.format() == SpeechFormat.WAV) {
            throw refused(
                    "this provider cannot stream wav: the first piece of its stream is a whole WAV"
                            + " file and every later piece raw samples; ask for pcm or mp3");
        }
        String model = request.model();
        CallBody payload = connection.speechBody(request);
        HttpEgress.CallSpec call = HttpEgress.CallSpec.generateSpeechStream(model);
        HttpEgress.StreamHead head =
                connection
                        .egress()
                        .stream(
                                cancel,
                                call,
                                // Built at each attempt, once it is admitted (spec §6.2.1).
                                () ->
                                        connection.postStream(
                                                connection.speechStreamUri(request), payload),
                                resp -> connection.classifySpeechError(resp, model));
        return connection.readSpeechStream(head, call, request, cancel);
    }

    /**
     * The tokens of a call as a limiter and an observer get them.
     *
     * @param response the answer
     * @return its tokens, or {@code null} when the provider reports none
     */
    public static @Nullable TokenUsage callUsage(SpeechResponse response) {
        return callUsage(response.usage());
    }

    private static @Nullable TokenUsage callUsage(@Nullable SpeechUsage usage) {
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
        Double speed = request.speed();
        if (speed != null) {
            body.put("speed", speed);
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

    /** Gemini's name of an audio format; it has none for every format. */
    private static String geminiFormat(SpeechFormat format) {
        return switch (format) {
            case WAV -> "AUDIO_WAV";
            case PCM -> "AUDIO_L16";
            case MP3 -> "AUDIO_MP3";
            case OPUS, AAC, FLAC ->
                    throw refused(
                            "this provider cannot make "
                                    + format.wireValue()
                                    + "; ask for wav, pcm or mp3");
        };
    }

    /** The media type of a format, for an answer that does not state one. */
    private static String formatType(SpeechFormat format) {
        return switch (format) {
            case WAV -> "audio/wav";
            case PCM -> "audio/pcm";
            case MP3 -> "audio/mpeg";
            case OPUS -> "audio/ogg";
            case AAC -> "audio/aac";
            case FLAC -> "audio/flac";
        };
    }

    /**
     * Reads an answer of OpenAI's dialect: the body is the audio, and its {@code Content-Type} says
     * what it is. A body not stated as audio that is a JSON object with a top-level {@code error}
     * object is the upstream failure of spec §7, classified as on every other call of the dialect.
     */
    static SpeechResponse readAudio(
            @Nullable String contentType,
            byte[] body,
            SpeechRequest request,
            ProviderKind kind) {
        String essence = essence(contentType);
        if (!essence.startsWith("audio/")) {
            jsonObject(body)
                    .ifPresent(
                            answer ->
                                    VendorErrors.refuse(
                                            kind,
                                            answer,
                                            resp -> VendorErrors.openAiDialect(resp, request.model())));
        }
        String mediaType = audioType(contentType, request.format());
        if (mediaType == null) {
            throw malformed("the answer is " + essence + ", not audio");
        }
        if (body.length == 0) {
            throw malformed(NO_AUDIO);
        }
        return new SpeechResponse(body, mediaType, null, null);
    }

    /**
     * The media type the head of an answer of OpenAI's dialect gives the audio, or {@code null} when
     * the head says the answer is not audio.
     */
    private static @Nullable String audioType(@Nullable String contentType, SpeechFormat format) {
        String essence = essence(contentType);
        // RFC 9110 §8.3: what a recipient assumes without a type.
        if (essence.isEmpty() || essence.equals("application/octet-stream")) {
            return formatType(format);
        }
        return essence.startsWith("audio/") ? Objects.requireNonNull(contentType).strip() : null;
    }

    /** The type and subtype of a media type, in lower case (RFC 9110 §8.3.1); empty without one. */
    private static String essence(@Nullable String contentType) {
        String stated = contentType == null ? "" : contentType.strip();
        int semicolon = stated.indexOf(';');
        return (semicolon < 0 ? stated : stated.substring(0, semicolon))
                .strip()
                .toLowerCase(Locale.ROOT);
    }

    /**
     * Reads a streamed answer of OpenAI's dialect: each piece of the body is a piece of the audio,
     * typed by the head as {@link #readAudio} types it. A head that says the answer is not audio is
     * read whole and fails as {@code readWhole} fails on it.
     *
     * @param readWhole reads the whole answer as {@code generateSpeech} does
     */
    static SpeechStream audioStream(
            HttpEgress egress,
            HttpEgress.StreamHead head,
            HttpEgress.CallSpec call,
            SpeechRequest request,
            CancellationToken cancel,
            BiFunction<@Nullable String, byte[], SpeechResponse> readWhole) {
        String mediaType = audioType(head.contentType(), request.format());
        if (mediaType != null) {
            return egress.openSpeechStream(head, cancel, new AudioDecoder(mediaType));
        }
        throw egress.refuseStream(
                cancel,
                call,
                head,
                body -> {
                    try {
                        readWhole.apply(head.contentType(), body);
                    } catch (LlmProviderException ex) {
                        return ex.error();
                    }
                    return new LlmProviderError.Parse("the answer is not audio");
                });
    }

    /** Reads the body of an answer of OpenAI's dialect as audio of one media type. */
    private static final class AudioDecoder implements HttpEgress.StreamDecoder<SpeechChunk> {
        private final String mediaType;
        private boolean heard;

        AudioDecoder(String mediaType) {
            this.mediaType = mediaType;
        }

        @Override
        public void push(byte[] bytes, List<HttpEgress.Stated<SpeechChunk>> out) {
            heard = true;
            out.add(new HttpEgress.Stated<>(new SpeechChunk.Audio(bytes, mediaType), null));
        }

        @Override
        public void finish(List<HttpEgress.Stated<SpeechChunk>> out) {
            if (!heard) {
                throw malformed(NO_AUDIO);
            }
            out.add(new HttpEgress.Stated<>(new SpeechChunk.End(null, null), null));
        }

        @Override
        public @Nullable TokenUsage usage() {
            return null;
        }
    }

    /**
     * Reads Gemini's {@code streamGenerateContent} events: each {@code inlineData} part is a piece
     * of the audio, read as {@link #readGemini} reads the part, and the last {@code modelVersion}
     * and the counts of all {@code usageMetadata} are those of the end chunk.
     *
     * @param finishReason maps Gemini's reasons
     * @param classify the error of an event that carries an {@code error} object
     */
    static HttpEgress.StreamDecoder<SpeechChunk> geminiEvents(
            Function<String, FinishReason> finishReason,
            HttpEgress.ErrorClassifier classify) {
        return new GeminiSpeechDecoder(finishReason, classify);
    }

    private static final class GeminiSpeechDecoder
            implements HttpEgress.StreamDecoder<SpeechChunk> {
        private final SseParser parser = new SseParser();
        private final Function<String, FinishReason> finishReason;
        private final HttpEgress.ErrorClassifier classify;
        private @Nullable String model;
        private @Nullable SpeechUsage usage;
        private final Map<String, JsonValue> counts = new HashMap<>();
        private boolean heard;
        private boolean finished;

        GeminiSpeechDecoder(
                Function<String, FinishReason> finishReason,
                HttpEgress.ErrorClassifier classify) {
            this.finishReason = finishReason;
            this.classify = classify;
        }

        @Override
        public void push(byte[] bytes, List<HttpEgress.Stated<SpeechChunk>> out) {
            List<SseEvent> events;
            try {
                events = parser.pushBytes(bytes);
            } catch (SseParseException ex) {
                throw ex.toProviderException();
            }
            read(events, out);
        }

        @Override
        public void finish(List<HttpEgress.Stated<SpeechChunk>> out) {
            List<SseEvent> events;
            try {
                events = parser.finish();
            } catch (SseParseException ex) {
                throw ex.toProviderException();
            }
            read(events, out);
            if (!heard) {
                throw malformed(NO_AUDIO);
            }
            if (!finished) {
                throw AdapterSupport.noAnswer(OPERATION, "finishReason");
            }
            out.add(new HttpEgress.Stated<>(new SpeechChunk.End(model, usage), usage()));
        }

        @Override
        public @Nullable TokenUsage usage() {
            return callUsage(usage);
        }

        private void read(List<SseEvent> events, List<HttpEgress.Stated<SpeechChunk>> out) {
            for (SseEvent event : events) {
                String data = event.data().strip();
                if (!data.isEmpty()) {
                    readFrame(data, out);
                }
            }
        }

        /** Reads one frame of the stream: an error, the usage, the model, and the audio. */
        private void readFrame(String data, List<HttpEgress.Stated<SpeechChunk>> out) {
            JsonValue.JsonObject answer =
                    AdapterSupport.parseJson(data, "Gemini SSE")
                            .asObject()
                            .orElseThrow(() -> malformed("Gemini SSE frame must be a JSON object"));
            // Before anything that can fail: an event that fails states its usage too (spec §6.5).
            answer.getObject("usageMetadata")
                    .ifPresent(
                            next -> {
                                AdapterSupport.mergeCounts(counts, next);
                                usage =
                                        speechUsage(
                                                object(
                                                        "usageMetadata",
                                                        new JsonValue.JsonObject(counts)));
                            });
            VendorErrors.refuse(ProviderKind.GEMINI, answer, classify);
            AdapterSupport.nonEmpty(answer, "modelVersion").ifPresent(found -> model = found);
            if (!answer.containsKey("candidates") && !answer.containsKey("promptFeedback")) {
                return;
            }
            AdapterSupport.GeminiCandidate candidate =
                    AdapterSupport.geminiCandidate(answer, OPERATION, finishReason);
            // An event that fails gives none of its audio (spec §7).
            List<SpeechChunk> audio = new ArrayList<>();
            inlineData(candidate.fields())
                    .forEach(
                            file -> {
                                String mediaType = mediaTypeOf(file);
                                audio.add(new SpeechChunk.Audio(audioOf(file), mediaType));
                            });
            finished |= candidate.finished();
            heard |= !audio.isEmpty();
            audio.forEach(chunk -> out.add(new HttpEgress.Stated<>(chunk, usage())));
        }
    }

    /** The body as a JSON object, or empty when it is not one. */
    private static Optional<JsonValue.JsonObject> jsonObject(byte[] body) {
        try {
            return JsonCodec.parse(body).asObject();
        } catch (IllegalArgumentException _) {
            // Not JSON.
            return Optional.empty();
        }
    }

    /**
     * Reads an answer of Gemini.
     *
     * @param finishReason maps Gemini's reasons
     */
    static SpeechResponse readGemini(
            JsonValue.JsonObject answer, Function<String, FinishReason> finishReason) {
        List<JsonValue.JsonObject> files =
                inlineData(AdapterSupport.finishedGeminiCandidate(answer, OPERATION, finishReason))
                        .toList();
        if (files.size() != 1) {
            throw malformed("the answer has " + files.size() + " parts with audio, not one");
        }
        JsonValue.JsonObject file = files.getFirst();
        String mediaType = mediaTypeOf(file);
        byte[] audio = audioOf(file);
        return new SpeechResponse(
                audio,
                mediaType,
                AdapterSupport.nonEmpty(answer, "modelVersion").orElse(null),
                speechUsage(answer));
    }

    /** The {@code inlineData} of each part of a Gemini candidate. */
    private static Stream<JsonValue.JsonObject> inlineData(JsonValue.JsonObject candidate) {
        return candidate
                .getObject("content")
                .map(content -> AdapterSupport.entries(content, "parts"))
                .orElse(List.of())
                .stream()
                .flatMap(part -> part.getObject("inlineData").stream());
    }

    /** The media type of one Gemini {@code inlineData} part. */
    private static String mediaTypeOf(JsonValue.JsonObject file) {
        return AdapterSupport.nonEmpty(file, "mimeType")
                .orElseThrow(() -> malformed("the answer does not say what type the audio is"));
    }

    /** The bytes of one Gemini {@code inlineData} part. */
    private static byte[] audioOf(JsonValue.JsonObject file) {
        return file.getString("data")
                .flatMap(AdapterSupport::decodeBase64)
                .orElseThrow(
                        () -> malformed("the audio of the answer is missing, empty or not base64"));
    }

    /** The tokens of a Gemini answer, {@code null} when it counts none. */
    private static @Nullable SpeechUsage speechUsage(JsonValue.JsonObject answer) {
        Long inputTokens = AdapterSupport.geminiInputTokens(answer);
        Long outputTokens = AdapterSupport.geminiOutputTokens(answer);
        return inputTokens == null && outputTokens == null
                ? null
                : new SpeechUsage(inputTokens, outputTokens);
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

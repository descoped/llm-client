package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.TranscriptSegment;
import io.descoped.llm.client.TranscriptWord;
import io.descoped.llm.client.TranscriptionRequest;
import io.descoped.llm.client.TranscriptionResponse;
import io.descoped.llm.client.TranscriptionUsage;
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/** The request bodies and the answers of the transcribers ({@code spec/v0.1.md} §7.3). */
final class Transcriptions {
    private static final SecureRandom RANDOM = new SecureRandom();
    private static final Pattern PROTO_DURATION =
            Pattern.compile("[0-9]+(?:\\.[0-9]{1,9})?s");

    /** The largest protobuf {@code Duration}, in seconds. */
    private static final double MAX_PROTO_DURATION_SECONDS = 315_576_000_000.0;

    private Transcriptions() {}

    /** The recording after the pre-flight. */
    sealed interface Audio permits Recording, Address {}

    record Recording(String mediaType, String base64, byte[] bytes) implements Audio {}

    record Address(String url) implements Audio {}

    record Body(String contentType, byte[] content) {}

    /** The ending of a file of this media type, which is also OpenRouter's {@code format}. */
    static Optional<String> format(String mediaType) {
        return Optional.ofNullable(
                switch (mediaType.toLowerCase(Locale.ROOT)) {
                    case "audio/mpeg", "audio/mp3" -> "mp3";
                    case "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave" -> "wav";
                    case "audio/flac", "audio/x-flac" -> "flac";
                    case "audio/ogg" -> "ogg";
                    case "audio/webm" -> "webm";
                    case "audio/mp4", "audio/m4a", "audio/x-m4a" -> "m4a";
                    default -> null;
                });
    }

    /**
     * The {@code multipart/form-data} body (RFC 7578) of OpenAI's dialect.
     *
     * @param languageField {@code languages[]} (OpenAI) or {@code language}
     */
    static Body openAiBody(TranscriptionRequest request, Audio audio, String languageField) {
        if (!(audio instanceof Recording(var mediaType, _, var bytes))) {
            throw new LlmProviderError.Configuration(
                            "this provider takes a recording only as base64 data, not by URL")
                    .toException();
        }
        byte[] random = new byte[32];
        RANDOM.nextBytes(random);
        String boundary = HexFormat.of().formatHex(random);
        StringBuilder head = new StringBuilder();
        addField(head, boundary, "model", request.model());
        if (request.prompt() != null) {
            addField(head, boundary, "prompt", request.prompt());
        }
        request.languages().forEach(language -> addField(head, boundary, languageField, language));
        request.vocabulary().forEach(word -> addField(head, boundary, "keywords[]", word));
        if (request.wordTimestamps()) {
            addField(head, boundary, "response_format", "verbose_json");
            addField(head, boundary, "timestamp_granularities[]", "word");
        }
        head.append("--")
                .append(boundary)
                .append("\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.")
                .append(format(mediaType).orElseThrow())
                .append("\"\r\nContent-Type: ")
                .append(mediaType)
                .append("\r\n\r\n");
        ByteArrayOutputStream content = new ByteArrayOutputStream(bytes.length + 1024);
        content.writeBytes(
                AdapterSupport.requireWellFormed(head.toString()).getBytes(StandardCharsets.UTF_8));
        content.writeBytes(bytes);
        content.writeBytes(("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.US_ASCII));
        return new Body("multipart/form-data; boundary=" + boundary, content.toByteArray());
    }

    private static void addField(StringBuilder head, String boundary, String name, String value) {
        head.append("--")
                .append(boundary)
                .append("\r\nContent-Disposition: form-data; name=\"")
                .append(name)
                .append("\"\r\n\r\n")
                .append(value)
                .append("\r\n");
    }

    /**
     * The body of OpenRouter.
     *
     * @param preferences the {@code provider} object, or {@code null}
     */
    static Body openRouterBody(
            TranscriptionRequest request, Audio audio, @Nullable JsonValue preferences) {
        JsonValue.JsonObject.Builder input = JsonValue.objectBuilder();
        switch (audio) {
            case Address(var url) -> input.put("url", url);
            case Recording(var mediaType, var base64, _) ->
                    input.put("data", base64).put("format", format(mediaType).orElseThrow());
        }
        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("input_audio", input.build());
        if (!request.languages().isEmpty()) {
            body.put("language", request.languages().getFirst());
        }
        if (!request.vocabulary().isEmpty()) {
            body.put("keyterms", strings(request.vocabulary()));
        }
        if (request.prompt() != null) {
            body.put("prompt", request.prompt());
        }
        if (request.wordTimestamps() || request.speakers()) {
            body.put("response_format", "verbose_json");
        }
        if (request.wordTimestamps()) {
            body.put("timestamp_granularities", strings(List.of("word")));
        }
        if (request.speakers()) {
            body.put("diarize", true);
        }
        if (preferences != null) {
            body.put("provider", preferences);
        }
        return new Body("application/json", AdapterSupport.jsonBody(body.build()));
    }

    static Body geminiBody(TranscriptionRequest request, Audio audio) {
        JsonValue.JsonObject.Builder part = JsonValue.objectBuilder();
        switch (audio) {
            case Address(var url) ->
                    part.put("fileData", JsonValue.objectBuilder().put("fileUri", url).build());
            case Recording(var mediaType, var base64, _) ->
                    part.put(
                            "inlineData",
                            JsonValue.objectBuilder()
                                    .put("mimeType", mediaType)
                                    .put("data", base64)
                                    .build());
        }
        JsonValue.JsonObject.Builder config = JsonValue.objectBuilder();
        if (!request.languages().isEmpty()) {
            config.put("languageCodes", strings(request.languages()));
        }
        if (!request.vocabulary().isEmpty()) {
            config.put("customVocabulary", strings(request.vocabulary()));
        }
        if (request.wordTimestamps()) {
            config.put("wordTimestamp", true);
        }
        if (request.speakers()) {
            config.put("diarization", true);
        }
        JsonValue content =
                JsonValue.objectBuilder()
                        .put("role", "user")
                        .put("parts", JsonValue.array(part.build()))
                        .build();
        JsonValue body =
                JsonValue.objectBuilder()
                        .put("contents", JsonValue.array(content))
                        .put(
                                "generationConfig",
                                JsonValue.objectBuilder()
                                        .put("audioTranscriptionConfig", config.build())
                                        .build())
                        .build();
        return new Body("application/json", AdapterSupport.jsonBody(body));
    }

    private static JsonValue strings(List<String> texts) {
        return JsonValue.array(texts.stream().<JsonValue>map(JsonValue::of).toList());
    }

    static JsonValue.JsonObject readAnswer(byte[] body) {
        try {
            return JsonCodec.parse(body)
                    .asObject()
                    .orElseThrow(() -> malformed("the transcription answer is not a JSON object"));
        } catch (IllegalArgumentException ex) {
            throw malformed("invalid transcription JSON: " + ex.getMessage());
        }
    }

    /** The transcript in an answer of OpenAI's dialect; the caller has handled an error object. */
    static TranscriptionResponse readOpenAi(
            JsonValue.JsonObject answer, @Nullable UpstreamRoute route) {
        String text =
                answer.getString("text")
                        .orElseThrow(() -> malformed("the transcription answer has no text"));
        List<String> languages =
                entries(answer, "languages").stream()
                        .flatMap(entry -> AdapterSupport.nonEmpty(entry, "code").stream())
                        .toList();
        if (languages.isEmpty()) {
            languages = AdapterSupport.nonEmpty(answer, "language").stream().toList();
        }
        List<TranscriptSegment> segments =
                entries(answer, "segments").stream()
                        .map(
                                entry ->
                                        new TranscriptSegment(
                                                entry.getString("text")
                                                        .orElseThrow(
                                                                () ->
                                                                        malformed(
                                                                                "a segment has no"
                                                                                        + " text")),
                                                seconds(entry, "start"),
                                                seconds(entry, "end"),
                                                speaker(entry),
                                                null))
                        .toList();
        List<TranscriptWord> words =
                entries(answer, "words").stream()
                        .map(
                                entry ->
                                        word(
                                                entry,
                                                seconds(entry, "start"),
                                                seconds(entry, "end"),
                                                speaker(entry)))
                        .toList();
        JsonValue.JsonObject counts =
                answer.getObject("usage").orElseGet(() -> JsonValue.objectBuilder().build());
        Double length =
                counts.getNumber("seconds")
                        .map(JsonValue.JsonNumber::doubleValue)
                        .filter(Transcriptions::isTime)
                        .orElse(null);
        return new TranscriptionResponse(
                text,
                languages,
                segments,
                words,
                AdapterSupport.nonEmpty(answer, "model").orElse(null),
                usage(
                        length,
                        AdapterSupport.tokenCount(counts, "input_tokens").orElse(null),
                        AdapterSupport.tokenCount(counts, "output_tokens").orElse(null)),
                route);
    }

    /**
     * The transcript in an answer of Gemini.
     *
     * @param finishReason maps Gemini's reasons, {@code null} included
     */
    static TranscriptionResponse readGemini(
            byte[] body, Function<@Nullable String, FinishReason> finishReason) {
        JsonValue.JsonObject answer = readAnswer(body);
        List<JsonValue.JsonObject> candidates = entries(answer, "candidates");
        Optional<JsonValue.JsonObject> candidate = candidates.stream().findFirst();
        String reason =
                candidate.isPresent()
                        ? AdapterSupport.nonEmpty(candidate.get(), "finishReason").orElse(null)
                        : answer.getObject("promptFeedback")
                                .flatMap(feedback -> AdapterSupport.nonEmpty(feedback, "blockReason"))
                                .orElseThrow(
                                        () ->
                                                malformed(
                                                        "the transcription answer has no"
                                                                + " candidate"));
        switch (finishReason.apply(reason)) {
            case FinishReason.Filtered(var category) ->
                    throw new LlmProviderError.Filtered(category).toException();
            case FinishReason.MaxTokens _ ->
                    throw malformed("the transcript is cut off at the model's output limit");
            case FinishReason.EndTurn _,
                    FinishReason.StopSequence _,
                    FinishReason.ToolUse _,
                    FinishReason.Paused _ -> {}
        }
        List<TranscriptSegment> segments = new ArrayList<>();
        List<TranscriptWord> words = new ArrayList<>();
        List<JsonValue.JsonObject> parts =
                candidate
                        .flatMap(found -> found.getObject("content"))
                        .map(content -> entries(content, "parts"))
                        .orElse(List.of());
        for (JsonValue.JsonObject part : parts) {
            Optional<JsonValue.JsonObject> transcription = part.getObject("audioTranscription");
            if (transcription.isEmpty()) {
                if (AdapterSupport.nonEmpty(part, "text").isPresent()) {
                    throw malformed(
                            "the model answered with text instead of a transcript: it does not"
                                    + " transcribe");
                }
                continue;
            }
            JsonValue.JsonObject heard = transcription.get();
            String speaker = AdapterSupport.nonEmpty(heard, "speakerLabel").orElse(null);
            segments.add(
                    new TranscriptSegment(
                            heard.getString("text").orElse(""),
                            null,
                            null,
                            speaker,
                            AdapterSupport.nonEmpty(heard, "languageCode").orElse(null)));
            for (JsonValue.JsonObject entry : entries(heard, "words")) {
                words.add(
                        word(entry, offset(entry, "startOffset"), offset(entry, "endOffset"), speaker));
            }
        }
        Set<String> languages =
                segments.stream()
                        .map(TranscriptSegment::language)
                        .filter(Objects::nonNull)
                        .collect(Collectors.toCollection(LinkedHashSet::new));
        JsonValue.JsonObject counts =
                answer.getObject("usageMetadata")
                        .orElseGet(() -> JsonValue.objectBuilder().build());
        return new TranscriptionResponse(
                segments.stream()
                        .map(TranscriptSegment::text)
                        .filter(text -> !text.isEmpty())
                        .collect(Collectors.joining(" ")),
                List.copyOf(languages),
                segments,
                words,
                AdapterSupport.nonEmpty(answer, "modelVersion").orElse(null),
                usage(
                        null,
                        sumOf(counts, "promptTokenCount", "toolUsePromptTokenCount"),
                        sumOf(counts, "candidatesTokenCount", "thoughtsTokenCount")),
                null);
    }

    /** Refuses a transcript without what was asked for: a server may ignore a field it does not know. */
    static TranscriptionResponse complete(
            TranscriptionRequest request, TranscriptionResponse response) {
        boolean said = !response.text().isEmpty();
        if (said && request.wordTimestamps() && response.words().isEmpty()) {
            throw malformed("the transcript has no word times, which were asked for");
        }
        boolean namesSpeaker =
                Stream.concat(
                                response.segments().stream().map(TranscriptSegment::speaker),
                                response.words().stream().map(TranscriptWord::speaker))
                        .anyMatch(Objects::nonNull);
        if (said && request.speakers() && !namesSpeaker) {
            throw malformed("the transcript names no speaker, which was asked for");
        }
        return response;
    }

    /** The objects of a list; another entry is an empty object, so what it lacks is refused. */
    private static List<JsonValue.JsonObject> entries(JsonValue.JsonObject object, String key) {
        return object.getArray(key).stream()
                .flatMap(array -> array.elements().stream())
                .map(entry -> entry.asObject().orElseGet(() -> JsonValue.objectBuilder().build()))
                .toList();
    }

    /** Seconds as a JSON number; {@code null} when there is none. */
    private static @Nullable Double seconds(JsonValue.JsonObject entry, String key) {
        JsonValue value = entry.get(key);
        if (value == null || value.isNull()) {
            return null;
        }
        return entry.getNumber(key)
                .map(JsonValue.JsonNumber::doubleValue)
                .filter(Transcriptions::isTime)
                .orElseThrow(() -> malformed("a time of the transcript is no time"));
    }

    private static boolean isTime(double seconds) {
        return Double.isFinite(seconds) && seconds >= 0.0;
    }

    /** A protobuf JSON duration as seconds; {@code null} when there is none. */
    private static @Nullable Double offset(JsonValue.JsonObject entry, String key) {
        return entry.getString(key)
                .filter(text -> PROTO_DURATION.matcher(text).matches())
                .map(text -> Double.valueOf(text.substring(0, text.length() - 1)))
                .filter(seconds -> seconds <= MAX_PROTO_DURATION_SECONDS)
                .orElse(null);
    }

    private static TranscriptWord word(
            JsonValue.JsonObject entry,
            @Nullable Double start,
            @Nullable Double end,
            @Nullable String speaker) {
        Optional<String> text = AdapterSupport.nonEmpty(entry, "word");
        if (text.isEmpty() || start == null || end == null) {
            throw malformed("a word of the transcript lacks its text or a time");
        }
        return new TranscriptWord(text.get(), start, end, speaker);
    }

    /** The provider's label, or else its number for the speaker. */
    private static @Nullable String speaker(JsonValue.JsonObject entry) {
        return AdapterSupport.nonEmpty(entry, "speaker_label")
                .or(() -> AdapterSupport.nonEmpty(entry, "speaker"))
                .or(() -> AdapterSupport.tokenCount(entry, "speaker").map(String::valueOf))
                .orElse(null);
    }

    /** The sum of two counts, or {@code null} when there is neither. */
    private static @Nullable Long sumOf(JsonValue.JsonObject counts, String one, String other) {
        Optional<Long> first = AdapterSupport.tokenCount(counts, one);
        Optional<Long> second = AdapterSupport.tokenCount(counts, other);
        return first.isEmpty() && second.isEmpty()
                ? null
                : AdapterSupport.sumTokenCounts(first.orElse(0L), second.orElse(0L));
    }

    private static @Nullable TranscriptionUsage usage(
            @Nullable Double audioSeconds, @Nullable Long inputTokens, @Nullable Long outputTokens) {
        return audioSeconds == null && inputTokens == null && outputTokens == null
                ? null
                : new TranscriptionUsage(audioSeconds, inputTokens, outputTokens);
    }

    private static LlmProviderException malformed(String message) {
        return new LlmProviderError.Parse(message).toException();
    }
}

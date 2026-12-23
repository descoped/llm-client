package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.MediaSource;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.Transcriber;
import io.descoped.llm.client.TranscriptionRequest;
import io.descoped.llm.client.TranscriptionResponse;
import io.descoped.llm.client.TranscriptionUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonValue;
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.Objects;
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/** The transcriber of every adapter that has one ({@code spec/v0.3.md} §7.3). */
public final class HttpTranscriber implements Transcriber {
    private static final Pattern AUDIO_TYPE =
            Pattern.compile("audio/[a-z0-9!#$&\\-^_.+]+", Pattern.CASE_INSENSITIVE);

    /**
     * What the transcriber uses of its provider, which keeps the only copy of the secret and can be
     * closed.
     */
    interface Connection {
        ProviderKind kind();

        HttpEgress egress();

        /** Throws {@code configuration} once the provider is closed. */
        void checkNotClosed();

        URI transcriptionUri(String model);

        CallBody transcriptionBody(
                TranscriptionRequest request, Transcriptions.Audio audio);

        HttpRequest post(URI uri, CallBody body);

        LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model);

        TranscriptionResponse readTranscript(byte[] body, String model);

        /** The tokens of an answer, as {@link #callUsage} gives them. */
        @Nullable TokenUsage readTranscriptUsage(JsonValue.JsonObject answer);
    }

    private final Connection connection;

    HttpTranscriber(Connection connection) {
        this.connection = connection;
    }

    @Override
    public TranscriptionResponse transcribe(
            TranscriptionRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        connection.checkNotClosed();
        checkRequest(request);
        Transcriptions.Audio audio = checkAudio(request.audio());
        String model = request.model();
        CallBody payload = connection.transcriptionBody(request, audio);
        return connection
                .egress()
                .unary(
                        cancel,
                        HttpEgress.CallSpec.transcribe(model, connection::readTranscriptUsage),
                        // Built at each attempt, once it is admitted (spec §6.2.1).
                        () -> connection.post(connection.transcriptionUri(model), payload),
                        resp -> connection.classifyError(resp, model),
                        body ->
                                Transcriptions.complete(
                                        request, connection.readTranscript(body, model)),
                        HttpTranscriber::callUsage);
    }

    /**
     * The tokens of a call as a limiter and an observer get them.
     *
     * @param response the answer
     * @return its tokens, or {@code null} when the provider reports none
     */
    public static @Nullable TokenUsage callUsage(TranscriptionResponse response) {
        return callUsage(response.usage());
    }

    static @Nullable TokenUsage callUsage(@Nullable TranscriptionUsage usage) {
        return usage == null
                ? null
                : AdapterSupport.countedTokens(usage.inputTokens(), usage.outputTokens());
    }

    /** The fields a provider takes; a request with another one is refused. */
    private record Fields(
            boolean url,
            boolean oneLanguage,
            boolean vocabulary,
            boolean prompt,
            boolean speakers) {}

    private static Fields fieldsOf(ProviderKind kind) {
        return switch (kind) {
            case OPENAI -> new Fields(false, false, true, true, false);
            case OPENAI_COMPATIBLE -> new Fields(false, true, false, true, false);
            case OPENROUTER -> new Fields(true, true, true, true, true);
            case GEMINI -> new Fields(true, false, true, false, true);
            case ANTHROPIC -> throw refused("anthropic has no speech to text");
            case SYSTEM_ONE -> throw refused("system_one has no speech to text");
        };
    }

    /** The checks of everything but the recording, in the spec's order. */
    private void checkRequest(TranscriptionRequest request) {
        if (AdapterSupport.isBlank(request.model())) {
            throw refused("request.model must not be empty");
        }
        if (request.languages().contains("")) {
            throw refused("request.languages must not hold an empty code");
        }
        if (request.vocabulary().contains("")) {
            throw refused("request.vocabulary must not hold an empty word");
        }
        if ("".equals(request.prompt())) {
            throw refused("request.prompt must not be empty");
        }
        Fields fields = fieldsOf(connection.kind());
        if (fields.oneLanguage() && request.languages().size() > 1) {
            throw refused("this provider takes one language");
        }
        if (!fields.vocabulary() && !request.vocabulary().isEmpty()) {
            throw refused("this provider has no field for request.vocabulary");
        }
        if (!fields.prompt() && request.prompt() != null) {
            throw refused("this provider has no field for request.prompt");
        }
        if (!fields.speakers() && request.speakers()) {
            throw refused("this provider has no field for request.speakers");
        }
    }

    private Transcriptions.Audio checkAudio(MediaSource audio) {
        return switch (audio) {
            case MediaSource.Url(var url) -> {
                if (!fieldsOf(connection.kind()).url()) {
                    throw refused(
                            "this provider takes a recording only as base64 data, not by URL");
                }
                if (AdapterSupport.isBlank(url)) {
                    throw refused("the url of a recording must not be empty");
                }
                yield new Transcriptions.Address(url);
            }
            case MediaSource.Base64(var mediaType, var data) -> {
                if (!AUDIO_TYPE.matcher(mediaType).matches()) {
                    throw refused("a recording must have an audio media type, such as audio/wav");
                }
                if (connection.kind() != ProviderKind.GEMINI
                        && Transcriptions.format(mediaType).isEmpty()) {
                    throw refused(
                            "this provider reads the format from the file name, and the recording's"
                                    + " media type has none");
                }
                yield new Transcriptions.Recording(
                        mediaType,
                        data,
                        AdapterSupport.decodeBase64(data)
                                .orElseThrow(
                                        () ->
                                                refused(
                                                        "the data of a recording must be base64 and"
                                                                + " not empty")));
            }
        };
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

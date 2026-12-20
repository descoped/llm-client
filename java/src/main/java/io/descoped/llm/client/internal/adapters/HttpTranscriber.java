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
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.Base64;
import java.util.Objects;
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/** The transcriber of every adapter that has one ({@code spec/v0.1.md} §7.3). */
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

        Transcriptions.Body transcriptionBody(
                TranscriptionRequest request, Transcriptions.Audio audio);

        HttpRequest post(URI uri, Transcriptions.Body body);

        LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model);

        TranscriptionResponse readTranscript(byte[] body, String model);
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
        Transcriptions.Body payload = connection.transcriptionBody(request, audio);
        URI uri = connection.transcriptionUri(model);
        return connection
                .egress()
                .unary(
                        cancel,
                        HttpEgress.CallSpec.transcribe(model),
                        () -> connection.post(uri, payload),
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
        TranscriptionUsage usage = response.usage();
        if (usage == null || (usage.inputTokens() == null && usage.outputTokens() == null)) {
            return null;
        }
        return new TokenUsage(
                Objects.requireNonNullElse(usage.inputTokens(), 0L),
                Objects.requireNonNullElse(usage.outputTokens(), 0L),
                0L);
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
                yield new Transcriptions.Recording(mediaType, data, decode(data));
            }
        };
    }

    private static byte[] decode(String data) {
        byte[] bytes;
        try {
            bytes = Base64.getDecoder().decode(data);
        } catch (IllegalArgumentException _) {
            bytes = new byte[0];
        }
        // The decoder takes a text without its padding or with bits left over, which no encoder writes.
        if (bytes.length == 0 || !Base64.getEncoder().encodeToString(bytes).equals(data)) {
            throw refused("the data of a recording must be base64 and not empty");
        }
        return bytes;
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

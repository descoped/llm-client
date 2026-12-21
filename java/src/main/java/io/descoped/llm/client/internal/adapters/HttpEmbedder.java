package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Embedder;
import io.descoped.llm.client.EmbeddingRequest;
import io.descoped.llm.client.EmbeddingResponse;
import io.descoped.llm.client.EmbeddingUsage;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonValue;
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.Objects;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/** The embedder of every adapter that has one ({@code spec/v0.1.md} §7.2). */
public final class HttpEmbedder implements Embedder {

    /**
     * What the embedder uses of its provider, which keeps the only copy of the secret and can be
     * closed.
     */
    interface Connection {
        ProviderKind kind();

        HttpEgress egress();

        /** Throws {@code configuration} once the provider is closed. */
        void checkNotClosed();

        URI uri(String model);

        /** The body with the provider options in it, which the attempt encodes. */
        JsonValue.JsonObject body(EmbeddingRequest request);

        HttpRequest post(URI uri, byte[] body);

        /** The error of a refused text that is too long, or empty for every other failure. */
        Optional<LlmProviderError> textTooLong(HttpEgress.ErrorResponse resp, String model);

        LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model);

        EmbeddingResponse read(byte[] body, EmbeddingRequest request);
    }

    private final Connection connection;

    HttpEmbedder(Connection connection) {
        this.connection = connection;
    }

    @Override
    public EmbeddingResponse embed(EmbeddingRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        connection.checkNotClosed();
        checkRequest(request);
        String model = request.model();
        JsonValue.JsonObject wire = connection.body(request);
        return connection
                .egress()
                .unary(
                        cancel,
                        HttpEgress.CallSpec.embed(model),
                        // Built at each attempt, once it is admitted (spec §6.2.1).
                        () ->
                                connection.post(
                                        connection.uri(model), AdapterSupport.jsonBody(wire)),
                        resp ->
                                connection
                                        .textTooLong(resp, model)
                                        .orElseGet(() -> connection.classifyError(resp, model)),
                        body -> connection.read(body, request),
                        HttpEmbedder::callUsage);
    }

    /**
     * The tokens of a call as a limiter and an observer get them: it has no output.
     *
     * @param response the answer
     * @return its usage, or {@code null} when the provider reports no count
     */
    public static @Nullable TokenUsage callUsage(EmbeddingResponse response) {
        EmbeddingUsage usage = response.usage();
        return usage == null ? null : new TokenUsage(usage.inputTokens(), 0L, 0L);
    }

    /** The checks of the request, in the spec's order. */
    private void checkRequest(EmbeddingRequest request) {
        if (AdapterSupport.isBlank(request.model())) {
            throw refused("request.model must not be empty");
        }
        if (request.inputs().isEmpty()) {
            throw refused("request.inputs must not be empty");
        }
        if (request.inputs().contains("")) {
            throw refused("request.inputs must not hold an empty text");
        }
        if (request.dimensions() != null && request.dimensions() < 1) {
            throw refused("request.dimensions must be at least 1");
        }
        if (request.inputType() != null && !hasInputType(connection.kind())) {
            throw refused("this provider has no field for request.input_type");
        }
        if ("".equals(request.inputType())) {
            throw refused("request.input_type must not be empty");
        }
    }

    private static boolean hasInputType(ProviderKind kind) {
        return switch (kind) {
            case OPENROUTER, GEMINI -> true;
            case OPENAI, OPENAI_COMPATIBLE, ANTHROPIC, SYSTEM_ONE -> false;
        };
    }

    private static LlmProviderException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }
}

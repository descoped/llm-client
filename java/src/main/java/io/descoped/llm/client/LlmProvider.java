package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.List;
import java.util.Optional;
import java.util.Set;

/**
 * Unified provider-agnostic LLM client boundary ({@code spec/v0.1.md} §2.5).
 */
public interface LlmProvider extends AutoCloseable {

    /**
     * Maximum number of pages followed by paginated {@link #listModels(CancellationToken)} calls
     * before failing closed with {@link LlmProviderError.Parse} ({@code spec/v0.1.md} §7.1).
     */
    int MAX_MODEL_LIST_PAGES = 20;

    /**
     * Returns the profile/provider identifier for tracing.
     *
     * @return provider name
     */
    String name();

    /**
     * Returns the wire adapter {@link ProviderKind}.
     *
     * @return provider kind
     */
    ProviderKind kind();

    /**
     * Returns the secret-free {@link ProviderAuthMode} projection.
     *
     * @return auth mode
     */
    ProviderAuthMode authMode();

    /**
     * Returns the immutable set of capabilities advertised by this provider.
     *
     * @return advertised capabilities
     */
    Set<ProviderCapability> capabilities();

    /**
     * Returns the minimum allowed {@code max_tokens} for this provider (16 for OpenAI Responses,
     * 1 for all other adapters).
     *
     * @return minimum output tokens
     */
    default int minOutputTokens() {
        return 1;
    }

    /**
     * Executes a unary completion request with {@link CancellationToken#none()}
     * ({@code spec/v0.1.md} §4.3).
     *
     * @param request completion request
     * @return typed completion response
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default LlmResponse dispatch(LlmRequest request) {
        return dispatch(request, CancellationToken.none());
    }

    /**
     * Executes a unary completion request.
     *
     * @param request completion request
     * @param cancel cooperative cancellation token
     * @return typed completion response
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    LlmResponse dispatch(LlmRequest request, CancellationToken cancel);

    /**
     * Executes a streaming completion request with {@link CancellationToken#none()} returning a
     * closeable {@link ChunkStream} ({@code spec/v0.1.md} §4.3).
     *
     * @param request completion request
     * @return chunk stream
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default ChunkStream dispatchStream(LlmRequest request) {
        return dispatchStream(request, CancellationToken.none());
    }

    /**
     * Executes a streaming completion request returning a closeable {@link ChunkStream}.
     *
     * @param request completion request
     * @param cancel cooperative cancellation token
     * @return chunk stream
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        throw new LlmProviderError.CapabilityUnsupported(ProviderCapability.STREAMING)
                .toException();
    }

    /**
     * Lists models available from this provider with {@link CancellationToken#none()}
     * ({@code spec/v0.1.md} §7.1).
     *
     * @return list of discovered models
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, parse, or
     *     cancellation errors
     */
    default List<ModelInfo> listModels() {
        return listModels(CancellationToken.none());
    }

    /**
     * Lists models available from this provider ({@code spec/v0.1.md} §7.1).
     *
     * @param cancel cooperative cancellation token
     * @return list of discovered models
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, parse, or
     *     cancellation errors
     */
    List<ModelInfo> listModels(CancellationToken cancel);

    /**
     * Returns the provider's embeddings ({@code spec/v0.1.md} §7.2).
     *
     * @return the embedder, or empty when the provider has none
     */
    default Optional<Embedder> embedder() {
        return Optional.empty();
    }

    /**
     * Returns the provider's speech to text ({@code spec/v0.1.md} §7.3).
     *
     * @return the transcriber, or empty when the provider has none
     */
    default Optional<Transcriber> transcriber() {
        return Optional.empty();
    }

    /**
     * Returns the provider's image models ({@code spec/v0.1.md} §7.4).
     *
     * @return the image generator, or empty when the provider has none
     */
    default Optional<ImageGenerator> imageGenerator() {
        return Optional.empty();
    }

    /**
     * Returns the provider's text to speech ({@code spec/v0.1.md} §7.5).
     *
     * @return the speech generator, or empty when the provider has none
     */
    default Optional<SpeechGenerator> speechGenerator() {
        return Optional.empty();
    }

    /** Releases underlying transport resources if any. */
    @Override
    default void close() {}
}

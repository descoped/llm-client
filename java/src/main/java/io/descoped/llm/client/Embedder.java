package io.descoped.llm.client;

/**
 * Turns texts into vectors, with the provider's credential, limiter, retry policy and observer
 * ({@code spec/v0.1.md} §7.2). {@link LlmProvider#embedder()} gives it out; closing the provider
 * ends it.
 */
@FunctionalInterface
public interface Embedder {

    /**
     * Turns texts into vectors with {@link CancellationToken#none()}.
     *
     * @param request the model and the texts
     * @return one vector per text, in the order of the texts
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default EmbeddingResponse embed(EmbeddingRequest request) {
        return embed(request, CancellationToken.none());
    }

    /**
     * Turns texts into vectors.
     *
     * @param request the model and the texts
     * @param cancel cooperative cancellation token
     * @return one vector per text, in the order of the texts
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    EmbeddingResponse embed(EmbeddingRequest request, CancellationToken cancel);
}

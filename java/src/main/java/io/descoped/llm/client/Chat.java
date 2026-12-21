package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.Set;

/**
 * Sends a conversation and returns the model's answer, with the provider's credential, limiter,
 * retry policy and observer ({@code spec/v0.1.md} §2.5). {@link Provider#chat()} gives it out;
 * closing the provider ends it.
 */
public interface Chat {

    /**
     * Returns what the adapter can send, the same for every model. It says nothing about a model.
     *
     * @return advertised capabilities
     */
    Set<ChatCapability> capabilities();

    /**
     * Returns the smallest {@code max_tokens} a request may ask for (16 for OpenAI Responses, 1
     * for all other adapters).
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
     * Executes a streaming completion request returning a closeable {@link ChunkStream}. The
     * default refuses with {@link LlmProviderError.CapabilityUnsupported} for {@link
     * ChatCapability#STREAMING}.
     *
     * @param request completion request
     * @param cancel cooperative cancellation token
     * @return chunk stream
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        throw new LlmProviderError.CapabilityUnsupported(ChatCapability.STREAMING).toException();
    }
}

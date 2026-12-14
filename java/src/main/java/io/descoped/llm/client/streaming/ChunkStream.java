package io.descoped.llm.client.streaming;

import java.util.Optional;

/**
 * Closeable pull-based stream of {@link StreamingChunk} frames returned by
 * {@link io.descoped.llm.client.LlmProvider#dispatchStream}.
 *
 * <p>Callers should always close the stream (e.g. via {@code try-with-resources}) so underlying
 * HTTP subscriptions are torn down promptly on early exit.
 */
public interface ChunkStream extends AutoCloseable {

    /**
     * Pulls the next {@link StreamingChunk}, or {@link Optional#empty()} when the stream finishes
     * cleanly.
     *
     * @return next chunk or empty on EOF
     * @throws io.descoped.llm.client.error.LlmProviderException on transport, idle timeout,
     *     cancellation, or SSE/JSON parse failure
     */
    Optional<StreamingChunk> next();

    /** Closes and cancels the underlying stream subscription. */
    @Override
    void close();
}

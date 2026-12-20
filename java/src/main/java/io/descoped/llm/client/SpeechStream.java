package io.descoped.llm.client;

import java.util.Optional;

/**
 * Closeable pull-based stream of {@link SpeechChunk} returned by {@link
 * SpeechGenerator#generateSpeechStream(SpeechRequest, CancellationToken)} ({@code spec/v0.1.md}
 * §7.5).
 *
 * <p>Callers should always close the stream (e.g. via {@code try-with-resources}) so the
 * underlying HTTP subscription is torn down promptly on early exit; closing it before its end ends
 * the call. It ends, as {@link io.descoped.llm.client.streaming.ChunkStream} does, on cancellation
 * of its token and on an interrupt of the thread that reads it.
 */
public interface SpeechStream extends AutoCloseable {

    /**
     * Pulls the next {@link SpeechChunk}, or {@link Optional#empty()} after the {@link
     * SpeechChunk.End} chunk.
     *
     * @return next chunk or empty at the end
     * @throws io.descoped.llm.client.error.LlmProviderException on transport, idle timeout,
     *     cancellation, or an answer that is not audio; after the chunks before it
     */
    Optional<SpeechChunk> next();

    /** Closes and cancels the underlying stream subscription. */
    @Override
    void close();
}

package io.descoped.llm.client.streaming;

import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.error.AggregatorException;
import java.util.Optional;
import java.util.function.Consumer;
import org.jspecify.annotations.Nullable;

/**
 * Closeable pull-based stream of {@link StreamingChunk} frames returned by
 * {@link io.descoped.llm.client.LlmProvider#dispatchStream}.
 *
 * <p>Callers should always close the stream (e.g. via {@code try-with-resources} or
 * {@link #collect()}) so underlying HTTP subscriptions are torn down promptly on early exit.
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

    /**
     * Drains this stream through the normative {@link StreamAggregator}, closes this stream, and
     * returns the assembled {@link LlmResponse} ({@code spec/v0.1.md} §4.3).
     *
     * @return assembled completion response matching unary parity
     * @throws io.descoped.llm.client.error.LlmProviderException on transport, cancellation, or
     *     aggregator parse failure
     */
    default LlmResponse collect() {
        return collect(null);
    }

    /**
     * Drains this stream through the normative {@link StreamAggregator}, invokes {@code onChunk}
     * (when non-null) only for chunks that push cleanly into the aggregator, always closes this
     * stream even on error, and returns the finalized {@link LlmResponse} ({@code spec/v0.1.md}
     * §4.3).
     *
     * @param onChunk optional callback invoked after each chunk is accepted by the aggregator
     * @return assembled completion response matching unary parity
     * @throws io.descoped.llm.client.error.LlmProviderException on transport, cancellation, or
     *     aggregator parse failure
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    default LlmResponse collect(@Nullable Consumer<StreamingChunk> onChunk) {
        StreamAggregator aggregator = new StreamAggregator();
        try (ChunkStream self = this) {
            while (true) {
                Optional<StreamingChunk> item = self.next();
                if (item.isEmpty()) {
                    break;
                }
                StreamingChunk chunk = item.get();
                try {
                    aggregator.push(chunk);
                } catch (AggregatorException ex) {
                    throw ex.toProviderException();
                }
                if (onChunk != null) {
                    onChunk.accept(chunk);
                }
            }
        }
        try {
            return aggregator.finalizeResponse();
        } catch (AggregatorException ex) {
            throw ex.toProviderException();
        }
    }

    /** Closes and cancels the underlying stream subscription. */
    @Override
    void close();
}

package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.util.Objects;
import java.util.Optional;

/**
 * Wraps a stream so its call event is reported exactly once: {@code ok} at the end, {@code error}
 * when {@code next()} throws, {@code abandoned} when closed before the end. The first output chunk
 * stamps the time to first token, and the latest usage of a {@code message_delta} chunk is the call's
 * usage, as {@code StreamAggregator} keeps it.
 */
final class ObservedChunkStream implements ChunkStream {
    private final ChunkStream inner;
    private final CallObservation call;
    private volatile boolean finished;
    private TokenUsage usage = TokenUsage.ZERO;

    ObservedChunkStream(ChunkStream inner, CallObservation call) {
        this.inner = Objects.requireNonNull(inner, "inner");
        this.call = Objects.requireNonNull(call, "call");
    }

    @Override
    public Optional<StreamingChunk> next() {
        Optional<StreamingChunk> item;
        try {
            item = inner.next();
        } catch (RuntimeException | Error ex) {
            finished = true;
            call.endError(ex);
            throw ex;
        }
        if (item.isEmpty()) {
            finished = true;
            call.endOk(usage);
        } else if (isOutput(item.get())) {
            call.firstOutput();
        } else if (item.get() instanceof StreamingChunk.MessageDelta(_, var delta)
                && delta != null) {
            usage = delta;
        }
        return item;
    }

    @Override
    public void close() {
        try {
            inner.close();
        } finally {
            if (!finished) {
                finished = true;
                call.endAbandoned();
            }
        }
    }

    private static boolean isOutput(StreamingChunk chunk) {
        return switch (chunk) {
            case StreamingChunk.TextDelta _,
                    StreamingChunk.ThinkingDelta _,
                    StreamingChunk.ToolUseStart _,
                    StreamingChunk.RedactedThinking _,
                    StreamingChunk.ProviderTool _ -> true;
            case StreamingChunk.TextStop _,
                    StreamingChunk.CitationChunk _,
                    StreamingChunk.ThinkingSignature _,
                    StreamingChunk.ThinkingEncrypted _,
                    StreamingChunk.ToolUseDelta _,
                    StreamingChunk.ToolUseSignature _,
                    StreamingChunk.ToolUseStop _,
                    StreamingChunk.MessageDelta _,
                    StreamingChunk.ModelId _,
                    StreamingChunk.UpstreamRouteChunk _ -> false;
        };
    }
}

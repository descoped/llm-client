package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.util.Objects;
import java.util.Optional;

/** The observed stream of {@code dispatchStream}. */
final class ObservedChunkStream extends ObservedStream<StreamingChunk> implements ChunkStream {
    private final ChunkStream inner;

    ObservedChunkStream(ChunkStream inner, CallObservation call) {
        super(call);
        this.inner = Objects.requireNonNull(inner, "inner");
    }

    @Override
    Optional<StreamingChunk> pull() {
        return inner.next();
    }

    @Override
    void closeInner() {
        inner.close();
    }

    @Override
    boolean isOutput(StreamingChunk chunk) {
        return switch (chunk) {
            case StreamingChunk.TextDelta _,
                    StreamingChunk.ThinkingDelta _,
                    StreamingChunk.ToolUseStart _,
                    StreamingChunk.RedactedThinking _,
                    StreamingChunk.ProviderTool _ -> true;
            case StreamingChunk.TextSignature _,
                    StreamingChunk.TextStop _,
                    StreamingChunk.CitationChunk _,
                    StreamingChunk.ThinkingSignature _,
                    StreamingChunk.ThinkingEncrypted _,
                    StreamingChunk.ThinkingStop _,
                    StreamingChunk.ToolUseDelta _,
                    StreamingChunk.ToolUseSignature _,
                    StreamingChunk.ToolUseStop _,
                    StreamingChunk.MessageDelta _,
                    StreamingChunk.ModelId _,
                    StreamingChunk.UpstreamRouteChunk _ -> false;
        };
    }
}

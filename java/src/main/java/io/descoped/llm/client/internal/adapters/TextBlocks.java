package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.streaming.StreamingChunk;
import java.util.List;
import org.jspecify.annotations.Nullable;

/**
 * Keeps apart the text blocks of a stream that follow each other directly: it knows which block the
 * last text came from, until a block of another kind ends it (spec §7).
 *
 * @param <K> what the vendor names a block by
 */
final class TextBlocks<K> {
    private @Nullable K open;

    /** Adds text of the block {@code key}, after a {@code text_stop} when another one is open. */
    void push(List<StreamingChunk> chunks, K key, String text) {
        if (open != null && !open.equals(key)) {
            chunks.add(StreamingChunk.TEXT_STOP);
        }
        open = key;
        chunks.add(new StreamingChunk.TextDelta(text));
    }

    boolean isOpen(K key) {
        return key.equals(open);
    }

    /** Looks at the chunks of one event: one that closes the text leaves no block open. */
    void after(List<StreamingChunk> chunks) {
        for (StreamingChunk chunk : chunks) {
            switch (chunk) {
                case StreamingChunk.ThinkingDelta _,
                        StreamingChunk.ThinkingSignature _,
                        StreamingChunk.ThinkingEncrypted _,
                        StreamingChunk.RedactedThinking _,
                        StreamingChunk.ProviderTool _,
                        StreamingChunk.ToolUseStart _ ->
                        open = null;
                case StreamingChunk.TextDelta _,
                        StreamingChunk.TextStop _,
                        StreamingChunk.CitationChunk _,
                        StreamingChunk.ToolUseDelta _,
                        StreamingChunk.ToolUseSignature _,
                        StreamingChunk.ToolUseStop _,
                        StreamingChunk.MessageDelta _,
                        StreamingChunk.ModelId _,
                        StreamingChunk.UpstreamRouteChunk _ -> {}
            }
        }
    }
}

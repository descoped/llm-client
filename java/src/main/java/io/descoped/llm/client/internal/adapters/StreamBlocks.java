package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.streaming.StreamingChunk;
import java.util.List;
import org.jspecify.annotations.Nullable;

/**
 * Keeps apart the text blocks of a stream that follow each other directly, and its thinking blocks:
 * it knows which block the last text or thinking came from, until another kind ends it (spec §7).
 *
 * @param <K> what the vendor names a text block by
 */
final class StreamBlocks<K> {
    private @Nullable K text;
    private @Nullable Long thinking;

    /** Adds text of the block {@code key}, after a {@code text_stop} when another one is open. */
    void push(List<StreamingChunk> chunks, K key, String delta) {
        if (text != null && !text.equals(key)) {
            chunks.add(StreamingChunk.TEXT_STOP);
        }
        text = key;
        chunks.add(new StreamingChunk.TextDelta(delta));
    }

    boolean isOpen(K key) {
        return key.equals(text);
    }

    /**
     * Looks at the chunks of one event, whose thinking is of the block {@code block}: a {@code
     * thinking_stop} goes before it when another thinking block is still open, and a chunk of
     * another kind leaves no block open.
     */
    void after(List<StreamingChunk> chunks, long block) {
        int stopAt = -1;
        for (int at = 0; at < chunks.size(); at++) {
            switch (chunks.get(at)) {
                case StreamingChunk.ThinkingDelta _,
                        StreamingChunk.ThinkingSignature _,
                        StreamingChunk.ThinkingEncrypted _ -> {
                    text = null;
                    if (thinking != null && thinking != block) {
                        stopAt = at;
                    }
                    thinking = block;
                }
                case StreamingChunk.RedactedThinking _,
                        StreamingChunk.ProviderTool _,
                        StreamingChunk.ToolUseStart _ -> {
                    text = null;
                    thinking = null;
                }
                case StreamingChunk.TextDelta _ -> thinking = null;
                case StreamingChunk.TextStop _,
                        StreamingChunk.ThinkingStop _,
                        StreamingChunk.CitationChunk _,
                        StreamingChunk.ToolUseDelta _,
                        StreamingChunk.ToolUseSignature _,
                        StreamingChunk.ToolUseStop _,
                        StreamingChunk.MessageDelta _,
                        StreamingChunk.ModelId _,
                        StreamingChunk.UpstreamRouteChunk _ -> {}
            }
        }
        if (stopAt >= 0) {
            chunks.add(stopAt, StreamingChunk.THINKING_STOP);
        }
    }
}

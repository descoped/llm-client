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
        push(chunks, key, delta, null);
    }

    /** Adds text as the other {@code push} does, with the {@code phase} of its block. */
    void push(List<StreamingChunk> chunks, K key, String delta, @Nullable String phase) {
        closeText(chunks);
        if (text != null && !text.equals(key)) {
            chunks.add(StreamingChunk.TEXT_STOP);
        }
        text = key;
        chunks.add(new StreamingChunk.TextDelta(delta, phase));
    }

    boolean isOpen(K key) {
        return key.equals(text);
    }

    /**
     * Leaves no text open when a chunk of another kind follows the last text among the event's
     * {@code chunks}.
     */
    private void closeText(List<StreamingChunk> chunks) {
        for (StreamingChunk chunk : chunks.reversed()) {
            switch (chunk) {
                case StreamingChunk.TextDelta _ -> {
                    return;
                }
                case StreamingChunk.ThinkingDelta _,
                        StreamingChunk.ThinkingSignature _,
                        StreamingChunk.ThinkingEncrypted _,
                        StreamingChunk.RedactedThinking _,
                        StreamingChunk.ProviderTool _,
                        StreamingChunk.ToolUseStart _ -> {
                    text = null;
                    return;
                }
                case StreamingChunk.TextSignature _,
                        StreamingChunk.TextStop _,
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
    }

    /**
     * Looks at the chunks of one event, whose thinking is of the block {@code block}: a {@code
     * thinking_stop} goes before it when another thinking block is still open, and a chunk of
     * another kind leaves no block open.
     */
    void after(List<StreamingChunk> chunks, long block) {
        closeText(chunks);
        int stopAt = -1;
        for (int at = 0; at < chunks.size(); at++) {
            switch (chunks.get(at)) {
                case StreamingChunk.ThinkingDelta _,
                        StreamingChunk.ThinkingSignature _,
                        StreamingChunk.ThinkingEncrypted _ -> {
                    if (thinking != null && thinking != block) {
                        stopAt = at;
                    }
                    thinking = block;
                }
                case StreamingChunk.RedactedThinking _,
                        StreamingChunk.ProviderTool _,
                        StreamingChunk.ToolUseStart _,
                        StreamingChunk.TextDelta _ ->
                        thinking = null;
                case StreamingChunk.TextSignature _,
                        StreamingChunk.TextStop _,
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

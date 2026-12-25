package io.descoped.llm.client.streaming;

import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.error.AggregatorError;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * Normative {@code StreamAggregator} state machine ({@code spec/v0.3.md} §4.2).
 *
 * <p>Reassembles {@link StreamingChunk} frames into the exact same {@link LlmResponse} (including
 * {@link FinishReason} parity) as unary {@code dispatch()}.
 */
public final class StreamAggregator {
    private final List<ContentBlock> content = new ArrayList<>();
    private StringBuilder textBuf;
    private @Nullable String textPhaseBuf;
    private @Nullable StringBuilder textSignatureBuf;
    private final List<Citation> citationsBuf = new ArrayList<>();
    private StringBuilder thinkingBuf;
    private StringBuilder thinkingSignatureBuf;
    private StringBuilder thinkingEncryptedBuf;
    private @Nullable ProviderKind thinkingProviderBuf;
    private ToolUseInFlight toolUseBuf;
    private FinishReason finishReason;
    private TokenUsage usage;
    private @Nullable String serviceTier;
    private String modelId;
    private UpstreamRoute upstreamRoute;
    private boolean sawToolUse;

    /** Creates an empty stream aggregator. */
    public StreamAggregator() {}

    /**
     * Pushes a single {@link StreamingChunk} into the state machine.
     *
     * @param chunk streaming chunk
     * @throws io.descoped.llm.client.error.AggregatorException on structural stream violation
     */
    public void push(StreamingChunk chunk) {
        Objects.requireNonNull(chunk, "chunk");
        switch (chunk) {
            case StreamingChunk.TextDelta(var text, var phase) -> {
                flushThinking();
                // A signature closes the text before it.
                if (textSignatureBuf != null || !Objects.equals(phase, textPhaseBuf)) {
                    flushText();
                    textPhaseBuf = phase;
                }
                if (textBuf == null) {
                    textBuf = new StringBuilder();
                }
                textBuf.append(text);
            }
            case StreamingChunk.TextSignature(var signature) -> {
                flushThinking();
                if (textSignatureBuf == null) {
                    textSignatureBuf = new StringBuilder();
                }
                textSignatureBuf.append(signature);
            }
            case StreamingChunk.TextStop _ -> flushText();
            case StreamingChunk.CitationChunk(var citation) -> {
                // Of the open text block, or else of the last one in the content.
                if (textBuf != null && !textBuf.isEmpty()) {
                    citationsBuf.add(citation);
                } else {
                    AdapterSupport.citeLastText(content, citation);
                }
            }
            case StreamingChunk.ThinkingDelta(var text) -> {
                flushText();
                if (thinkingSignatureBuf != null || thinkingEncryptedBuf != null) {
                    flushThinking();
                }
                if (thinkingBuf == null) {
                    thinkingBuf = new StringBuilder();
                }
                thinkingBuf.append(text);
            }
            case StreamingChunk.ThinkingSignature(var provider, var signature) -> {
                flushText();
                thinkingProviderBuf = provider;
                if (thinkingSignatureBuf == null) {
                    thinkingSignatureBuf = new StringBuilder();
                }
                thinkingSignatureBuf.append(signature);
            }
            case StreamingChunk.ThinkingEncrypted(var provider, var encrypted) -> {
                flushText();
                thinkingProviderBuf = provider;
                if (thinkingEncryptedBuf == null) {
                    thinkingEncryptedBuf = new StringBuilder();
                }
                thinkingEncryptedBuf.append(encrypted);
            }
            case StreamingChunk.ThinkingStop _ -> flushThinking();
            case StreamingChunk.RedactedThinking(var data) -> {
                flushText();
                flushThinking();
                content.add(new ContentBlock.RedactedThinking(data));
            }
            case StreamingChunk.ProviderTool(var provider, var data) -> {
                flushText();
                flushThinking();
                content.add(new ContentBlock.ProviderTool(provider, data));
            }
            case StreamingChunk.ToolUseStart(var id, var name, var toolset, var namespace) -> {
                flushText();
                flushThinking();
                if (toolUseBuf != null) {
                    throw new AggregatorError.OverlappingToolUseStart().toException();
                }
                toolUseBuf = new ToolUseInFlight(id, name, toolset, namespace);
            }
            case StreamingChunk.ToolUseDelta(var partialArgs) -> {
                if (toolUseBuf == null) {
                    throw new AggregatorError.UnstartedToolUseDelta().toException();
                }
                toolUseBuf.args.append(partialArgs);
            }
            case StreamingChunk.ToolUseSignature(var signature) -> {
                if (toolUseBuf == null) {
                    throw new AggregatorError.UnstartedToolUseSignature().toException();
                }
                if (toolUseBuf.signature == null) {
                    toolUseBuf.signature = new StringBuilder();
                }
                toolUseBuf.signature.append(signature);
            }
            case StreamingChunk.ToolUseStop _ -> {
                if (toolUseBuf == null) {
                    throw new AggregatorError.UnstartedToolUseStop().toException();
                }
                ToolUseInFlight inFlight = toolUseBuf;
                toolUseBuf = null;
                String rawArgs = inFlight.args.toString();
                JsonValue.JsonObject input;
                if (rawArgs.isEmpty()) {
                    input = JsonValue.emptyObject();
                } else {
                    JsonValue parsed;
                    try {
                        parsed = AdapterSupport.parseModelJson(rawArgs);
                    } catch (IllegalArgumentException ex) {
                        throw new AggregatorError.InvalidToolArgs(ex.getMessage()).toException();
                    }
                    if (parsed.isNull()) { // a tool without arguments (spec §4.2)
                        parsed = JsonValue.emptyObject();
                    }
                    if (!(parsed instanceof JsonValue.JsonObject obj)) {
                        throw new AggregatorError.InvalidToolArgs(
                                        "tool input must be a JSON object, got "
                                                + parsed.getClass().getSimpleName())
                                .toException();
                    }
                    input = obj;
                }
                content.add(
                        new ContentBlock.ToolUse(
                                inFlight.id,
                                inFlight.name,
                                input,
                                inFlight.signature == null ? null : inFlight.signature.toString(),
                                inFlight.toolset,
                                inFlight.namespace));
                sawToolUse = true;
            }
            case StreamingChunk.MessageDelta(var fr, var u, var tier) -> {
                if (fr != null) {
                    finishReason = fr;
                }
                if (u != null) {
                    usage = u;
                }
                if (tier != null) {
                    serviceTier = tier;
                }
            }
            case StreamingChunk.ModelId(var model) -> modelId = model;
            case StreamingChunk.UpstreamRouteChunk(var route) -> upstreamRoute = route;
        }
    }

    /**
     * Finalizes the stream in exact §4.2 check order and returns the assembled {@link LlmResponse}.
     *
     * @return assembled response
     * @throws io.descoped.llm.client.error.AggregatorException on missing finish reason or
     *     unterminated tool call
     */
    public LlmResponse finalizeResponse() {
        flushText();
        flushThinking();

        FinishReason fr = finishReason;
        if (fr == null) {
            throw new AggregatorError.MissingFinishReason().toException();
        }

        if (toolUseBuf != null) {
            switch (fr) {
                case FinishReason.MaxTokens _,
                        FinishReason.StopSequence _,
                        FinishReason.MalformedOutput _,
                        FinishReason.Filtered _ ->
                        toolUseBuf = null;
                case FinishReason.EndTurn _, FinishReason.ToolUse _, FinishReason.Paused _ ->
                        throw new AggregatorError.UnterminatedToolUse().toException();
            }
        }

        if (sawToolUse && fr instanceof FinishReason.EndTurn) {
            fr = FinishReason.TOOL_USE;
        }

        return new LlmResponse(
                List.copyOf(content),
                fr,
                usage,
                modelId == null ? "" : modelId,
                serviceTier,
                upstreamRoute);
    }

    private void flushText() {
        String phase = textPhaseBuf;
        textPhaseBuf = null;
        String text = textBuf == null ? "" : textBuf.toString();
        textBuf = null;
        String signature = textSignatureBuf == null ? null : textSignatureBuf.toString();
        textSignatureBuf = null;
        if (!text.isEmpty() || signature != null) {
            content.add(new ContentBlock.Text(text, citationsBuf, phase, signature));
        }
        citationsBuf.clear();
    }

    private void flushThinking() {
        String text = thinkingBuf == null ? "" : thinkingBuf.toString();
        thinkingBuf = null;
        String sig = thinkingSignatureBuf == null ? null : thinkingSignatureBuf.toString();
        thinkingSignatureBuf = null;
        String enc = thinkingEncryptedBuf == null ? null : thinkingEncryptedBuf.toString();
        thinkingEncryptedBuf = null;
        ProviderKind provider = thinkingProviderBuf;
        thinkingProviderBuf = null;
        if (!text.isEmpty() || sig != null || enc != null) {
            content.add(new ContentBlock.Thinking(text, sig, enc, provider));
        }
    }

    private static final class ToolUseInFlight {
        final String id;
        final String name;
        final @Nullable String toolset;
        final @Nullable String namespace;
        final StringBuilder args = new StringBuilder();
        StringBuilder signature;

        ToolUseInFlight(
                String id, String name, @Nullable String toolset, @Nullable String namespace) {
            this.id = id;
            this.name = name;
            this.toolset = toolset;
            this.namespace = namespace;
        }
    }
}

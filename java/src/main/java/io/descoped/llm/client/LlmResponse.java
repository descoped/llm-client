package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Immutable provider-agnostic LLM completion response ({@code spec/v0.3.md} §2.4).
 *
 * @param content ordered content blocks preserving wire arrival order
 * @param finishReason completion termination reason
 * @param usage normalized token usage, or {@code null} when the provider reports no count
 * @param modelId wire-reported model ID (or requested model if absent)
 * @param serviceTier the service tier the provider says served the call, in its own word, or {@code
 *     null} when it names none
 * @param upstreamRoute optional routing aggregator metadata (e.g. OpenRouter)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record LlmResponse(
        List<ContentBlock> content,
        FinishReason finishReason,
        @Nullable TokenUsage usage,
        String modelId,
        @Nullable String serviceTier,
        @Nullable UpstreamRoute upstreamRoute) {

    private static final String SERVICE_TIER = "service_tier";
    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "content",
                    "finish_reason",
                    "usage",
                    "model_id",
                    SERVICE_TIER,
                    "upstream_route");

    /** Compact constructor checking required fields and copying content defensively. */
    public LlmResponse {
        content = List.copyOf(Objects.requireNonNull(content, "content"));
        Objects.requireNonNull(finishReason, "finishReason");
        Objects.requireNonNull(modelId, "modelId");
    }

    /**
     * Concatenates all {@link ContentBlock.Text} blocks in wire order ({@code ""} if none)
     * ({@code spec/v0.3.md} §4.3).
     *
     * @return concatenated text content
     */
    public String text() {
        StringBuilder out = new StringBuilder();
        for (ContentBlock block : content) {
            switch (block) {
                case ContentBlock.Text(var text, _, _, _) -> out.append(text);
                case ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolUse _,
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _,
                        ContentBlock.ProviderTool _ -> {}
            }
        }
        return out.toString();
    }

    /**
     * Concatenates all {@link ContentBlock.Thinking#text()} blocks in wire order ({@code ""} if
     * none; excludes {@link ContentBlock.RedactedThinking}) ({@code spec/v0.3.md} §4.3).
     *
     * @return concatenated thinking text
     */
    public String thinking() {
        StringBuilder out = new StringBuilder();
        for (ContentBlock block : content) {
            switch (block) {
                case ContentBlock.Thinking(var text, _, _, _) -> out.append(text);
                case ContentBlock.Text _,
                        ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolUse _,
                        ContentBlock.ToolResult _,
                        ContentBlock.RedactedThinking _,
                        ContentBlock.ProviderTool _ -> {}
            }
        }
        return out.toString();
    }

    /**
     * Returns all {@link ContentBlock.ToolUse} blocks in wire order as an immutable list
     * ({@code spec/v0.3.md} §4.3).
     *
     * @return immutable list of tool-use blocks
     */
    public List<ContentBlock.ToolUse> toolUses() {
        List<ContentBlock.ToolUse> out = new ArrayList<>();
        for (ContentBlock block : content) {
            switch (block) {
                case ContentBlock.ToolUse toolUse -> out.add(toolUse);
                case ContentBlock.Text _,
                        ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _,
                        ContentBlock.ProviderTool _ -> {}
            }
        }
        return List.copyOf(out);
    }

    /**
     * Returns the id of the container the provider ran code in, from the last block that names one.
     * Give it to {@link ProviderTool.CodeExecution#withContainer} to go on with the same files.
     *
     * @return container id, or {@code null} when no block names one
     */
    public @Nullable String containerId() {
        return content.reversed().stream()
                .flatMap(block -> containerId(block).stream())
                .findFirst()
                .orElse(null);
    }

    private static Optional<String> containerId(ContentBlock block) {
        if (!(block instanceof ContentBlock.ProviderTool(var provider, var data))) {
            return Optional.empty();
        }
        return switch (provider) {
            case ANTHROPIC -> data.getObject("container").flatMap(c -> c.getString("id"));
            case OPENAI -> data.getString("container_id");
            case GEMINI, OPENROUTER, OPENAI_COMPATIBLE, SYSTEM_ONE -> Optional.empty();
        };
    }

    /**
     * Wraps {@link #content()} verbatim as an assistant {@link Message}, preserving {@code
     * Thinking} signatures/encrypted payloads, {@code RedactedThinking}, and {@code
     * ToolUse.signature} for multi-turn replay ({@code spec/v0.3.md} §4.3).
     *
     * @return assistant message preserving all content blocks verbatim
     */
    public Message toAssistantMessage() {
        return new Message(Role.ASSISTANT, content);
    }

    /**
     * The text of the final answer: without what a model wrote between the calls of a provider's
     * tools before it ({@code spec/v0.3.md} §4.3).
     */
    private String finalText() {
        StringBuilder out = new StringBuilder();
        boolean afterTool = false;
        for (ContentBlock block : content) {
            switch (block) {
                case ContentBlock.Text(var text, _, var phase, _) -> {
                    if (!"commentary".equals(phase)) {
                        if (afterTool) {
                            out.setLength(0);
                            afterTool = false;
                        }
                        out.append(text);
                    }
                }
                case ContentBlock.ProviderTool _ -> afterTool = true;
                case ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolUse _,
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _ -> {}
            }
        }
        return out.toString();
    }

    /**
     * Parses the text of the final answer strictly as JSON with no markdown-fence stripping, failing closed with
     * {@link LlmProviderError.Parse} on empty, fenced, or malformed JSON, and on an answer that ended as
     * {@link FinishReason.MalformedOutput}, whatever its text is ({@code spec/v0.3.md} §4.3).
     *
     * @return parsed JSON value
     * @throws io.descoped.llm.client.error.LlmProviderException with {@link LlmProviderError.Parse}
     *     if that text is empty or not valid JSON, or the output is malformed
     */
    public JsonValue parseJson() {
        if (finishReason instanceof FinishReason.MalformedOutput) {
            throw new LlmProviderError.Parse("the provider says that the output is malformed")
                    .toException();
        }
        String raw = finalText();
        if (raw.isBlank()) {
            throw new LlmProviderError.Parse("response text is not valid JSON: empty input")
                    .toException();
        }
        try {
            return AdapterSupport.parseModelJson(raw);
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Parse(
                            "response text is not valid JSON: " + ex.getMessage())
                    .toException();
        }
    }

    /**
     * Serializes this response to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        List<JsonValue> blocks = new ArrayList<>(content.size());
        for (ContentBlock b : content) {
            blocks.add(b.toJson());
        }
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder()
                        .put("content", JsonValue.array(blocks))
                        .put("finish_reason", finishReason.toJson());
        if (usage != null) {
            b.put("usage", usage.toJson());
        }
        b.put("model_id", modelId);
        if (serviceTier != null) {
            b.put(SERVICE_TIER, serviceTier);
        }
        if (upstreamRoute != null) {
            b.put("upstream_route", upstreamRoute.toJson());
        }
        return b.build();
    }

    /**
     * Strictly parses an {@link LlmResponse} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return response
     */
    public static LlmResponse fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmResponse must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in LlmResponse")
                        .toException();
            }
        }
        JsonValue.JsonArray contentArr =
                obj.getArray("content")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmResponse missing array 'content'")
                                                .toException());
        List<ContentBlock> blocks = new ArrayList<>(contentArr.size());
        for (JsonValue item : contentArr.elements()) {
            blocks.add(ContentBlock.fromJson(item));
        }
        JsonValue frVal = obj.get("finish_reason");
        if (frVal == null || frVal.isNull()) {
            throw new LlmProviderError.Configuration("LlmResponse missing 'finish_reason'")
                    .toException();
        }
        FinishReason finishReason = FinishReason.fromJson(frVal);
        JsonValue usageVal = obj.get("usage");
        TokenUsage usage =
                usageVal == null || usageVal.isNull() ? null : TokenUsage.fromJson(usageVal);
        String modelId =
                obj.getString("model_id")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmResponse missing string 'model_id'")
                                                .toException());
        UpstreamRoute route = null;
        JsonValue routeVal = obj.get("upstream_route");
        if (routeVal != null && !routeVal.isNull()) {
            route = UpstreamRoute.fromJson(routeVal);
        }
        String serviceTier =
                JsonFields.of(value, "LlmResponse", KNOWN_FIELDS).optionalString(SERVICE_TIER);
        return new LlmResponse(blocks, finishReason, usage, modelId, serviceTier, route);
    }
}

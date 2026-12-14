package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Immutable provider-agnostic LLM completion response ({@code spec/v0.1.md} §2.4).
 *
 * @param content ordered content blocks preserving wire arrival order
 * @param finishReason completion termination reason
 * @param usage normalized token usage
 * @param modelId wire-reported model ID (or requested model if absent)
 * @param upstreamRoute optional routing aggregator metadata (e.g. OpenRouter)
 */
public record LlmResponse(
        List<ContentBlock> content,
        FinishReason finishReason,
        TokenUsage usage,
        String modelId,
        UpstreamRoute upstreamRoute) {

    private static final Set<String> KNOWN_FIELDS =
            Set.of("content", "finish_reason", "usage", "model_id", "upstream_route");

    /** Compact constructor checking required fields and copying content defensively. */
    public LlmResponse {
        content = List.copyOf(Objects.requireNonNull(content, "content"));
        Objects.requireNonNull(finishReason, "finishReason");
        Objects.requireNonNull(usage, "usage");
        Objects.requireNonNull(modelId, "modelId");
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
                        .put("finish_reason", finishReason.toJson())
                        .put("usage", usage.toJson())
                        .put("model_id", modelId);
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
        if (usageVal == null || usageVal.isNull()) {
            throw new LlmProviderError.Configuration("LlmResponse missing 'usage'").toException();
        }
        TokenUsage usage = TokenUsage.fromJson(usageVal);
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
        return new LlmResponse(blocks, finishReason, usage, modelId, route);
    }
}

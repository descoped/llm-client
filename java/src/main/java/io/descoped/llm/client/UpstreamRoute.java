package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Routing aggregator metadata (e.g. OpenRouter settled cost and provider receipt)
 * ({@code spec/v0.1.md} §2.4).
 *
 * @param settledCostUsd optional exact decimal string for vendor-reported settled USD cost
 * @param providerReceipt optional routed model or upstream receipt identifier
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record UpstreamRoute(@Nullable String settledCostUsd, @Nullable String providerReceipt) {
    private static final String SETTLED_COST_USD = "settled_cost_usd";
    private static final String PROVIDER_RECEIPT = "provider_receipt";

    private static final Set<String> KNOWN_FIELDS = Set.of(SETTLED_COST_USD, PROVIDER_RECEIPT);

    /**
     * Serializes non-null route fields to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder();
        if (settledCostUsd != null) {
            b.put(SETTLED_COST_USD, settledCostUsd);
        }
        if (providerReceipt != null) {
            b.put(PROVIDER_RECEIPT, providerReceipt);
        }
        return b.build();
    }

    /**
     * Strictly parses {@link UpstreamRoute} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return upstream route
     */
    public static UpstreamRoute fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "UpstreamRoute must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in UpstreamRoute")
                        .toException();
            }
        }
        String cost = optString(obj.get(SETTLED_COST_USD), SETTLED_COST_USD);
        String receipt = optString(obj.get(PROVIDER_RECEIPT), PROVIDER_RECEIPT);
        return new UpstreamRoute(cost, receipt);
    }

    private static @Nullable String optString(@Nullable JsonValue v, String field) {
        if (v == null || v.isNull()) {
            return null;
        }
        return v.asString()
                .orElseThrow(
                        () ->
                                new LlmProviderError.Configuration(
                                                "field '" + field + "' must be a string")
                                        .toException());
    }
}

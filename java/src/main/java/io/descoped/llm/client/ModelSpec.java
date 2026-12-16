package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Catalog model specification used by {@link io.descoped.llm.client.routing.ModelRouter}.
 *
 * @param provider catalog provider key ({@code openai}, {@code gemini}, {@code anthropic}, {@code openrouter})
 * @param id canonical model ID
 * @param aliases case-sensitive alias list
 * @param displayName optional display name
 * @param contextWindow model context window in tokens
 * @param maxOutput maximum output tokens
 * @param capabilities advertised capabilities
 * @param supportedReasoning supported reasoning effort levels
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ModelSpec(
        String provider,
        String id,
        List<String> aliases,
        @Nullable String displayName,
        long contextWindow,
        long maxOutput,
        Set<ProviderCapability> capabilities,
        List<ReasoningEffort> supportedReasoning) {

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "provider",
                    "id",
                    "aliases",
                    "display_name",
                    "context_window",
                    "max_output",
                    "capabilities",
                    "supported_reasoning");

    /** Compact constructor creating defensive immutable collections. */
    public ModelSpec {
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(id, "id");
        aliases = aliases == null ? List.of() : List.copyOf(aliases);
        capabilities =
                capabilities == null || capabilities.isEmpty()
                        ? Set.of()
                        : Collections.unmodifiableSet(EnumSet.copyOf(capabilities));
        supportedReasoning =
                supportedReasoning == null ? List.of() : List.copyOf(supportedReasoning);
    }

    /**
     * Strictly parses a {@link ModelSpec} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return model spec
     */
    public static ModelSpec fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in ModelSpec")
                        .toException();
            }
        }
        String provider =
                obj.getString("provider")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec missing string 'provider'")
                                                .toException());
        String id =
                obj.getString("id")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec missing string 'id'")
                                                .toException());

        List<String> aliases = List.of();
        JsonValue aliasVal = obj.get("aliases");
        if (aliasVal != null && !aliasVal.isNull()) {
            JsonValue.JsonArray arr =
                    aliasVal
                            .asArray()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "ModelSpec.aliases must be an array")
                                                    .toException());
            List<String> list = new ArrayList<>(arr.size());
            for (JsonValue item : arr.elements()) {
                list.add(
                        item.asString()
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ModelSpec.aliases entries must be strings")
                                                        .toException()));
            }
            aliases = list;
        }

        String displayName = null;
        JsonValue dnVal = obj.get("display_name");
        if (dnVal != null && !dnVal.isNull()) {
            displayName =
                    dnVal.asString()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "ModelSpec.display_name must be a string")
                                                    .toException());
        }

        long contextWindow =
                obj.getLong("context_window")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec missing integer 'context_window'")
                                                .toException());
        long maxOutput =
                obj.getLong("max_output")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec missing integer 'max_output'")
                                                .toException());

        JsonValue.JsonArray capsArr =
                obj.getArray("capabilities")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec missing array 'capabilities'")
                                                .toException());
        EnumSet<ProviderCapability> caps = EnumSet.noneOf(ProviderCapability.class);
        for (JsonValue item : capsArr.elements()) {
            String s =
                    item.asString()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "ModelSpec.capabilities entries must be strings")
                                                    .toException());
            try {
                caps.add(ProviderCapability.fromWireValue(s));
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Configuration(ex.getMessage()).toException();
            }
        }

        List<ReasoningEffort> reasoning = List.of();
        JsonValue rVal = obj.get("supported_reasoning");
        if (rVal != null && !rVal.isNull()) {
            JsonValue.JsonArray arr =
                    rVal.asArray()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "ModelSpec.supported_reasoning must be an array")
                                                    .toException());
            List<ReasoningEffort> list = new ArrayList<>(arr.size());
            for (JsonValue item : arr.elements()) {
                String s =
                        item.asString()
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ModelSpec.supported_reasoning entries must be strings")
                                                        .toException());
                try {
                    list.add(ReasoningEffort.fromWireValue(s));
                } catch (IllegalArgumentException ex) {
                    throw new LlmProviderError.Configuration(ex.getMessage()).toException();
                }
            }
            reasoning = list;
        }

        return new ModelSpec(
                provider, id, aliases, displayName, contextWindow, maxOutput, caps, reasoning);
    }
}

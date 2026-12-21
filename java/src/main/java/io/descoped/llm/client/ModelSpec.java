package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.function.Function;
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

    private static final String PROVIDER_KEY = "provider";

    private static final String ALIASES_KEY = "aliases";
    private static final String CAPABILITIES_KEY = "capabilities";
    private static final String SUPPORTED_REASONING_KEY = "supported_reasoning";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    PROVIDER_KEY,
                    "id",
                    ALIASES_KEY,
                    "display_name",
                    "context_window",
                    "max_output",
                    CAPABILITIES_KEY,
                    SUPPORTED_REASONING_KEY);

    /** Compact constructor creating defensive immutable collections. */
    public ModelSpec {
        Objects.requireNonNull(provider, PROVIDER_KEY);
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
                obj.getString(PROVIDER_KEY)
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

        JsonValue.JsonArray aliasArr = optionalArray(obj, ALIASES_KEY);
        List<String> aliases =
                aliasArr == null ? List.of() : stringArray(aliasArr, ALIASES_KEY, alias -> alias);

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
                obj.getArray(CAPABILITIES_KEY)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ModelSpec missing array 'capabilities'")
                                                .toException());
        EnumSet<ProviderCapability> caps = EnumSet.noneOf(ProviderCapability.class);
        caps.addAll(stringArray(capsArr, CAPABILITIES_KEY, ProviderCapability::fromWireValue));

        JsonValue.JsonArray reasoningArr = optionalArray(obj, SUPPORTED_REASONING_KEY);
        List<ReasoningEffort> reasoning =
                reasoningArr == null
                        ? List.of()
                        : stringArray(
                                reasoningArr,
                                SUPPORTED_REASONING_KEY,
                                ReasoningEffort::fromWireValue);

        return new ModelSpec(
                provider, id, aliases, displayName, contextWindow, maxOutput, caps, reasoning);
    }

    /** The array {@code field}, or {@code null} when it is absent or null. */
    private static JsonValue.@Nullable JsonArray optionalArray(
            JsonValue.JsonObject obj, String field) {
        JsonValue value = obj.get(field);
        if (value == null || value.isNull()) {
            return null;
        }
        return value.asArray()
                .orElseThrow(
                        () ->
                                new LlmProviderError.Configuration(
                                                "ModelSpec." + field + " must be an array")
                                        .toException());
    }

    /** The entries of the array {@code field}, strings each read with {@code parse}. */
    private static <T> List<T> stringArray(
            JsonValue.JsonArray arr, String field, Function<String, T> parse) {
        List<T> list = new ArrayList<>(arr.size());
        for (JsonValue item : arr.elements()) {
            String entry =
                    item.asString()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "ModelSpec."
                                                                    + field
                                                                    + " entries must be strings")
                                                    .toException());
            try {
                list.add(parse.apply(entry));
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Configuration(ex.getMessage()).toException();
            }
        }
        return list;
    }
}

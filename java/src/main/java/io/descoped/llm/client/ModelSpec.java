package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Arrays;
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
        Set<ChatCapability> capabilities,
        List<ReasoningEffort> supportedReasoning) {

    private static final String PROVIDER_KEY = "provider";

    private static final String ALIASES_KEY = "aliases";
    private static final String CAPABILITIES_KEY = "capabilities";
    private static final String SUPPORTED_REASONING_KEY = "supported_reasoning";
    private static final String DISPLAY_NAME_KEY = "display_name";
    private static final String CONTEXT_WINDOW_KEY = "context_window";
    private static final String MAX_OUTPUT_KEY = "max_output";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    PROVIDER_KEY,
                    "id",
                    ALIASES_KEY,
                    DISPLAY_NAME_KEY,
                    CONTEXT_WINDOW_KEY,
                    MAX_OUTPUT_KEY,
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
        JsonFields fields = JsonFields.of(value, "ModelSpec", KNOWN_FIELDS);
        List<ChatCapability> capabilities =
                fields.optionalMembers(CAPABILITIES_KEY, ChatCapability::fromWireValue);
        if (capabilities == null) {
            throw JsonFields.refused("ModelSpec.capabilities must be an array");
        }
        return new ModelSpec(
                fields.string(PROVIDER_KEY),
                fields.string("id"),
                fields.stringsOrEmpty(ALIASES_KEY),
                fields.optionalString(DISPLAY_NAME_KEY),
                fields.count(CONTEXT_WINDOW_KEY),
                fields.count(MAX_OUTPUT_KEY),
                Set.copyOf(capabilities),
                fields.membersOrEmpty(SUPPORTED_REASONING_KEY, ReasoningEffort::fromWireValue));
    }

    /**
     * Serializes this model specification to its JSON form, the capabilities in the order of {@link
     * ChatCapability}.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return new JsonWriter()
                .put(PROVIDER_KEY, provider)
                .put("id", id)
                .put(ALIASES_KEY, aliases)
                .put(DISPLAY_NAME_KEY, displayName)
                .put(CONTEXT_WINDOW_KEY, contextWindow)
                .put(MAX_OUTPUT_KEY, maxOutput)
                .put(
                        CAPABILITIES_KEY,
                        Arrays.stream(ChatCapability.values())
                                .filter(capabilities::contains)
                                .map(ChatCapability::wireValue)
                                .toList())
                .put(
                        SUPPORTED_REASONING_KEY,
                        supportedReasoning.stream().map(ReasoningEffort::wireValue).toList())
                .build();
    }
}

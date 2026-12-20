package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Function tool definition ({@code spec/v0.1.md} §2.4).
 *
 * @param name unique tool name
 * @param description human-readable tool description
 * @param inputSchema JSON Schema describing tool arguments
 * @param strict whether the provider must hold the arguments to the schema (spec §5.3); {@code
 *     null} leaves the choice to the adapter
 * @param deferLoading {@code true} keeps the tool out of the model's context until a {@link
 *     ProviderTool.ToolSearch} finds it; the wire carries it only when {@code true}
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ToolDefinition(
        String name,
        String description,
        JsonValue inputSchema,
        @Nullable Boolean strict,
        @Nullable Boolean deferLoading) {
    private static final Set<String> KNOWN_FIELDS =
            Set.of("name", "description", "input_schema", "strict", "defer_loading");

    /** Compact constructor checking non-null fields. */
    public ToolDefinition {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(description, "description");
        Objects.requireNonNull(inputSchema, "inputSchema");
    }

    /**
     * Creates a tool that leaves {@code strict} to the adapter.
     *
     * @param name unique tool name
     * @param description human-readable tool description
     * @param inputSchema JSON Schema describing tool arguments
     */
    public ToolDefinition(String name, String description, JsonValue inputSchema) {
        this(name, description, inputSchema, null, null);
    }

    /**
     * Creates a tool that is loaded at once.
     *
     * @param name unique tool name
     * @param description human-readable tool description
     * @param inputSchema JSON Schema describing tool arguments
     * @param strict whether the provider must hold the arguments to the schema (spec §5.3); {@code
     *     null} leaves the choice to the adapter
     */
    public ToolDefinition(
            String name, String description, JsonValue inputSchema, @Nullable Boolean strict) {
        this(name, description, inputSchema, strict, null);
    }

    /**
     * Returns a copy with {@link #deferLoading()} set.
     *
     * @param deferLoading {@code true} keeps the tool out of the model's context until a {@link
     *     ProviderTool.ToolSearch} finds it
     * @return copy
     */
    public ToolDefinition withDeferLoading(boolean deferLoading) {
        return new ToolDefinition(name, description, inputSchema, strict, deferLoading);
    }

    /**
     * Serializes this tool definition to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder()
                        .put("name", name)
                        .put("description", description)
                        .put("input_schema", inputSchema);
        if (strict != null) {
            b.put("strict", strict);
        }
        if (deferLoading != null) {
            b.put("defer_loading", deferLoading);
        }
        return b.build();
    }

    /**
     * Strictly parses a {@link ToolDefinition} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return tool definition
     */
    public static ToolDefinition fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ToolDefinition must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in ToolDefinition")
                        .toException();
            }
        }
        String name =
                obj.getString("name")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ToolDefinition missing 'name'")
                                                .toException());
        String desc =
                obj.getString("description")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ToolDefinition missing 'description'")
                                                .toException());
        JsonValue schema = obj.get("input_schema");
        if (schema == null || schema.isNull()) {
            throw new LlmProviderError.Configuration("ToolDefinition missing 'input_schema'")
                    .toException();
        }
        JsonFields fields = new JsonFields(obj, "ToolDefinition");
        return new ToolDefinition(
                name,
                desc,
                schema,
                fields.optionalBoolean("strict"),
                fields.optionalBoolean("defer_loading"));
    }
}

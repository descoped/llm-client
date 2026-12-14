package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Function tool definition ({@code spec/v0.1.md} §2.4).
 *
 * @param name unique tool name
 * @param description human-readable tool description
 * @param inputSchema JSON Schema describing tool arguments
 */
public record ToolDefinition(String name, String description, JsonValue inputSchema) {
    private static final Set<String> KNOWN_FIELDS = Set.of("name", "description", "input_schema");

    /** Compact constructor checking non-null fields. */
    public ToolDefinition {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(description, "description");
        Objects.requireNonNull(inputSchema, "inputSchema");
    }

    /**
     * Serializes this tool definition to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return JsonValue.objectBuilder()
                .put("name", name)
                .put("description", description)
                .put("input_schema", inputSchema)
                .build();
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
        return new ToolDefinition(name, desc, schema);
    }
}

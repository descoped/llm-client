package io.descoped.llm.client.schema;

import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ToolChoice;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.error.CoercionError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;

/**
 * Explicit opt-in tool-coercion structured output fallback ({@code spec/v0.3.md} §5.4).
 */
public final class ToolCoercion {
    private ToolCoercion() {}

    /**
     * Pair returned by {@link #coerceViaToolUse(String, String, JsonValue)}.
     *
     * @param tool synthetic tool definition carrying the schema
     * @param toolChoice forced named tool choice
     */
    public record CoercedTool(ToolDefinition tool, ToolChoice toolChoice) {
        /** Compact constructor checking non-null fields. */
        public CoercedTool {
            Objects.requireNonNull(tool, "tool");
            Objects.requireNonNull(toolChoice, "toolChoice");
        }
    }

    /**
     * Constructs a synthetic tool definition and forced {@link ToolChoice.Tool}. It does not check
     * the schema.
     *
     * @param name tool name
     * @param description tool description
     * @param schema JSON Schema document
     * @return pair of tool definition and forced tool choice
     */
    public static CoercedTool coerceViaToolUse(String name, String description, JsonValue schema) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(description, "description");
        Objects.requireNonNull(schema, "schema");
        return new CoercedTool(
                new ToolDefinition(name, description, schema), ToolChoice.tool(name));
    }

    /**
     * Extracts the JSON object input of the first {@link ContentBlock.ToolUse} matching
     * {@code expectedName}.
     *
     * @param response completion response
     * @param expectedName expected tool name
     * @return extracted JSON object input
     * @throws io.descoped.llm.client.error.CoercionException if no tool_use block, name mismatch or
     *     malformed output
     */
    public static JsonValue.JsonObject extractCoercedResponse(
            LlmResponse response, String expectedName) {
        Objects.requireNonNull(response, "response");
        Objects.requireNonNull(expectedName, "expectedName");

        if (response.finishReason() instanceof FinishReason.MalformedOutput) {
            throw new CoercionError.MalformedOutput().toException();
        }
        String firstSeen = null;
        for (ContentBlock block : response.content()) {
            if (block instanceof ContentBlock.ToolUse(_, var name, var input, _, _, _)) {
                if (name.equals(expectedName)) {
                    return input;
                }
                if (firstSeen == null) {
                    firstSeen = name;
                }
            }
        }
        if (firstSeen != null) {
            throw new CoercionError.ToolNameMismatch(expectedName, firstSeen).toException();
        }
        throw new CoercionError.NoToolUseBlock().toException();
    }
}

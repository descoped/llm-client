package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Closed tool choice directive ({@code spec/v0.3.md} §2.4).
 */
public sealed interface ToolChoice
        permits ToolChoice.Auto, ToolChoice.None, ToolChoice.Required, ToolChoice.Tool {

    /** Let the model decide whether to call tools. */
    Auto AUTO = new Auto();
    /** Forbid tool calling for this turn. */
    None NONE = new None();
    /** Require at least one tool call. */
    Required REQUIRED = new Required();

    /**
     * Forces invocation of a specific named tool.
     *
     * @param name tool name
     * @return named tool choice
     */
    static Tool tool(String name) {
        return new Tool(name);
    }

    /**
     * Serializes this tool choice to JSON.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Auto _ -> JsonValue.objectBuilder().put("kind", "auto").build();
            case None _ -> JsonValue.objectBuilder().put("kind", "none").build();
            case Required _ -> JsonValue.objectBuilder().put("kind", "required").build();
            case Tool(var name) ->
                    JsonValue.objectBuilder().put("kind", "tool").put("name", name).build();
        };
    }

    /**
     * Strictly parses a {@link ToolChoice} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return tool choice
     */
    static ToolChoice fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ToolChoice must be a JSON object")
                                                .toException());
        String kind =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ToolChoice missing string field 'kind'")
                                                .toException());
        return switch (kind) {
            case "auto" -> {
                rejectUnknown(obj, Set.of("kind"), "ToolChoice.auto");
                yield AUTO;
            }
            case "none" -> {
                rejectUnknown(obj, Set.of("kind"), "ToolChoice.none");
                yield NONE;
            }
            case "required" -> {
                rejectUnknown(obj, Set.of("kind"), "ToolChoice.required");
                yield REQUIRED;
            }
            case "tool" -> {
                rejectUnknown(obj, Set.of("kind", "name"), "ToolChoice.tool");
                String name =
                        obj.getString("name")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ToolChoice.tool missing 'name'")
                                                        .toException());
                yield new Tool(name);
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown ToolChoice kind '" + kind + "'")
                            .toException();
        };
    }

    private static void rejectUnknown(JsonValue.JsonObject obj, Set<String> allowed, String ctx) {
        for (String key : obj.fields().keySet()) {
            if (!allowed.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in " + ctx)
                        .toException();
            }
        }
    }

    /** Automatic tool choice. */
    record Auto() implements ToolChoice {}

    /** No tool calling permitted. */
    record None() implements ToolChoice {}

    /** Require at least one tool call. */
    record Required() implements ToolChoice {}

    /**
     * Force calling a specific tool by name.
     *
     * @param name tool name
     */
    record Tool(String name) implements ToolChoice {
        /** Compact constructor checking non-null name. */
        public Tool {
            Objects.requireNonNull(name, "name");
        }
    }
}

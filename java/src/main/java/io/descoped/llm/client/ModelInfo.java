package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * One model as its provider publishes it in the model list, returned by {@link
 * Provider#listModels(CancellationToken)} ({@code spec/v0.3.md} §2.5). A {@code null} component
 * means the provider does not publish the fact, never that the model lacks it.
 *
 * @param id model identifier
 * @param displayName human-readable name
 * @param contextWindow context window in tokens
 * @param maxOutput largest output in tokens
 * @param inputModalities kinds of data the model takes: {@code text}, {@code image}, {@code audio},
 *     {@code video}, {@code document}, or the provider's own name for anything else
 * @param outputModalities kinds of data the model gives, named as in {@code inputModalities}
 * @param reasoningEfforts published levels that {@link LlmRequest#reasoning()} can set on this model
 * @param toolUse whether the model takes tools
 * @param structuredOutputs whether the model takes a JSON schema for its answer
 * @param webSearch whether the model can use the provider's web search
 * @param codeExecution whether the model can use the provider's code execution
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ModelInfo(
        String id,
        @Nullable String displayName,
        @Nullable Long contextWindow,
        @Nullable Long maxOutput,
        @Nullable List<String> inputModalities,
        @Nullable List<String> outputModalities,
        @Nullable List<ReasoningEffort> reasoningEfforts,
        @Nullable Boolean toolUse,
        @Nullable Boolean structuredOutputs,
        @Nullable Boolean webSearch,
        @Nullable Boolean codeExecution) {
    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "id",
                    "display_name",
                    "context_window",
                    "max_output",
                    "input_modalities",
                    "output_modalities",
                    "reasoning_efforts",
                    "tool_use",
                    "structured_outputs",
                    "web_search",
                    "code_execution");

    /** Compact constructor checking non-null id and copying the lists defensively. */
    public ModelInfo {
        Objects.requireNonNull(id, "id");
        inputModalities = inputModalities == null ? null : List.copyOf(inputModalities);
        outputModalities = outputModalities == null ? null : List.copyOf(outputModalities);
        reasoningEfforts = reasoningEfforts == null ? null : List.copyOf(reasoningEfforts);
    }

    /**
     * Creates an entry of which only the identifier is published.
     *
     * @param id model identifier
     */
    public ModelInfo(String id) {
        this(id, null, null, null, null, null, null, null, null, null, null);
    }

    /**
     * Serializes this entry to its JSON form.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        List<String> efforts =
                reasoningEfforts == null
                        ? null
                        : reasoningEfforts.stream().map(ReasoningEffort::wireValue).toList();
        return new JsonWriter()
                .put("id", id)
                .put("display_name", displayName)
                .put("context_window", contextWindow)
                .put("max_output", maxOutput)
                .put("input_modalities", inputModalities)
                .put("output_modalities", outputModalities)
                .put("reasoning_efforts", efforts)
                .put("tool_use", toolUse)
                .put("structured_outputs", structuredOutputs)
                .put("web_search", webSearch)
                .put("code_execution", codeExecution)
                .build();
    }

    /**
     * Strictly parses an entry from its JSON form, refusing unknown fields.
     *
     * @param value JSON object
     * @return the parsed entry
     */
    public static ModelInfo fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ModelInfo", KNOWN_FIELDS);
        return new ModelInfo(
                fields.string("id"),
                fields.optionalString("display_name"),
                fields.optionalCount("context_window"),
                fields.optionalCount("max_output"),
                fields.optionalStrings("input_modalities"),
                fields.optionalStrings("output_modalities"),
                fields.optionalMembers("reasoning_efforts", ReasoningEffort::fromWireValue),
                fields.optionalBoolean("tool_use"),
                fields.optionalBoolean("structured_outputs"),
                fields.optionalBoolean("web_search"),
                fields.optionalBoolean("code_execution"));
    }
}

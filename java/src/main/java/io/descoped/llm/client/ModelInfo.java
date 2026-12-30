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
    private static final String DISPLAY_NAME_KEY = "display_name";
    private static final String CONTEXT_WINDOW_KEY = "context_window";
    private static final String MAX_OUTPUT_KEY = "max_output";
    private static final String INPUT_MODALITIES_KEY = "input_modalities";
    private static final String OUTPUT_MODALITIES_KEY = "output_modalities";
    private static final String REASONING_EFFORTS_KEY = "reasoning_efforts";
    private static final String TOOL_USE_KEY = "tool_use";
    private static final String STRUCTURED_OUTPUTS_KEY = "structured_outputs";
    private static final String WEB_SEARCH_KEY = "web_search";
    private static final String CODE_EXECUTION_KEY = "code_execution";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "id",
                    DISPLAY_NAME_KEY,
                    CONTEXT_WINDOW_KEY,
                    MAX_OUTPUT_KEY,
                    INPUT_MODALITIES_KEY,
                    OUTPUT_MODALITIES_KEY,
                    REASONING_EFFORTS_KEY,
                    TOOL_USE_KEY,
                    STRUCTURED_OUTPUTS_KEY,
                    WEB_SEARCH_KEY,
                    CODE_EXECUTION_KEY);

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
                .put(DISPLAY_NAME_KEY, displayName)
                .put(CONTEXT_WINDOW_KEY, contextWindow)
                .put(MAX_OUTPUT_KEY, maxOutput)
                .put(INPUT_MODALITIES_KEY, inputModalities)
                .put(OUTPUT_MODALITIES_KEY, outputModalities)
                .put(REASONING_EFFORTS_KEY, efforts)
                .put(TOOL_USE_KEY, toolUse)
                .put(STRUCTURED_OUTPUTS_KEY, structuredOutputs)
                .put(WEB_SEARCH_KEY, webSearch)
                .put(CODE_EXECUTION_KEY, codeExecution)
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
                fields.optionalString(DISPLAY_NAME_KEY),
                fields.optionalCount(CONTEXT_WINDOW_KEY),
                fields.optionalCount(MAX_OUTPUT_KEY),
                fields.optionalStrings(INPUT_MODALITIES_KEY),
                fields.optionalStrings(OUTPUT_MODALITIES_KEY),
                fields.optionalMembers(REASONING_EFFORTS_KEY, ReasoningEffort::fromWireValue),
                fields.optionalBoolean(TOOL_USE_KEY),
                fields.optionalBoolean(STRUCTURED_OUTPUTS_KEY),
                fields.optionalBoolean(WEB_SEARCH_KEY),
                fields.optionalBoolean(CODE_EXECUTION_KEY));
    }
}

package io.descoped.llm.client;

import java.util.List;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * One model as its provider publishes it in the model list, returned by {@link
 * LlmProvider#listModels(CancellationToken)} ({@code spec/v0.1.md} §2.5). A {@code null} component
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
}

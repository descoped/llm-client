package io.descoped.llm.client;

import java.util.Collections;
import java.util.EnumSet;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Provider-discovered model metadata returned by {@link LlmProvider#listModels(CancellationToken)}.
 *
 * @param id model identifier
 * @param displayName optional display name
 * @param contextWindow optional context window in tokens
 * @param maxOutput optional maximum output tokens
 * @param capabilities advertised capabilities
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ModelInfo(
        String id,
        @Nullable String displayName,
        @Nullable Long contextWindow,
        @Nullable Long maxOutput,
        Set<ProviderCapability> capabilities) {

    /** Compact constructor checking non-null id and copying capabilities defensively. */
    public ModelInfo {
        Objects.requireNonNull(id, "id");
        capabilities =
                capabilities == null || capabilities.isEmpty()
                        ? Set.of()
                        : Collections.unmodifiableSet(EnumSet.copyOf(capabilities));
    }
}

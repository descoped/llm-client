package io.descoped.llm.client;

import java.util.Collections;
import java.util.EnumSet;
import java.util.Set;

/**
 * Caller-declared model capability and context-window requirements.
 *
 * @param capabilities required capabilities
 * @param minContextWindow optional minimum context window size in tokens
 */
public record ModelRequirements(Set<ProviderCapability> capabilities, Long minContextWindow) {

    /** Empty requirements constant. */
    public static final ModelRequirements EMPTY = new ModelRequirements(Set.of(), null);

    /** Compact constructor copying capabilities defensively. */
    public ModelRequirements {
        capabilities =
                capabilities == null || capabilities.isEmpty()
                        ? Set.of()
                        : Collections.unmodifiableSet(EnumSet.copyOf(capabilities));
    }
}

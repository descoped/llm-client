package io.descoped.llm.client;

import java.util.Collections;
import java.util.EnumSet;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Diagnostic summary of capabilities missing from either a model's stated set or a provider's
 * honoured set.
 *
 * @param unstated required capabilities not advertised by the model
 * @param unhonoured required capabilities stated by the model but not honoured by the provider
 */
public record MissingCapabilities(
        Set<ProviderCapability> unstated, Set<ProviderCapability> unhonoured) {

    /** Compact constructor creating defensive immutable sets. */
    public MissingCapabilities {
        unstated =
                unstated == null || unstated.isEmpty()
                        ? Set.of()
                        : Collections.unmodifiableSet(EnumSet.copyOf(unstated));
        unhonoured =
                unhonoured == null || unhonoured.isEmpty()
                        ? Set.of()
                        : Collections.unmodifiableSet(EnumSet.copyOf(unhonoured));
    }

    /**
     * Computes missing capabilities, returning {@link Optional#empty()} when all requirements are met.
     *
     * @param required required capabilities
     * @param stated capabilities stated by the model
     * @param honoured capabilities honoured by the provider
     * @return optional missing capabilities report
     */
    public static Optional<MissingCapabilities> of(
            Set<ProviderCapability> required,
            Set<ProviderCapability> stated,
            Set<ProviderCapability> honoured) {
        Objects.requireNonNull(required, "required");
        Objects.requireNonNull(stated, "stated");
        Objects.requireNonNull(honoured, "honoured");
        EnumSet<ProviderCapability> unstated = EnumSet.noneOf(ProviderCapability.class);
        EnumSet<ProviderCapability> unhonoured = EnumSet.noneOf(ProviderCapability.class);
        for (ProviderCapability cap : required) {
            if (!stated.contains(cap)) {
                unstated.add(cap);
            } else if (!honoured.contains(cap)) {
                unhonoured.add(cap);
            }
        }
        if (unstated.isEmpty() && unhonoured.isEmpty()) {
            return Optional.empty();
        }
        return Optional.of(new MissingCapabilities(unstated, unhonoured));
    }
}

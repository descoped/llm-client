package io.descoped.llm.client.limiter;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.observer.Operation;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * The call an attempt belongs to, as a {@link Limiter} sees it ({@code spec/v0.1.md} §6.2.5).
 *
 * @param operation the provider method invoked
 * @param provider the profile id
 * @param providerKind the provider's wire kind
 * @param model the requested model, or {@code null} for {@code listModels}
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record CallInfo(
        Operation operation, String provider, ProviderKind providerKind, @Nullable String model) {

    /** Compact constructor checking the required components. */
    public CallInfo {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(providerKind, "providerKind");
    }
}

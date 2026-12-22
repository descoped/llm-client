package io.descoped.llm.client;

import java.util.List;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * The vectors of an {@link EmbeddingRequest} ({@code spec/v0.3.md} §7.2). The vectors are arrays, so
 * {@code equals} compares them by identity.
 *
 * @param embeddings one vector per text: {@code embeddings.get(i)} belongs to {@code inputs.get(i)}
 * @param model the model the provider names in its answer, or {@code null} when it names none
 * @param usage one count for the whole call, or {@code null} when the provider reports none
 * @param upstreamRoute optional routing metadata (OpenRouter's settled cost and receipt)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record EmbeddingResponse(
        List<float[]> embeddings,
        @Nullable String model,
        @Nullable EmbeddingUsage usage,
        @Nullable UpstreamRoute upstreamRoute) {
    /** Compact constructor taking an immutable copy of the list. */
    public EmbeddingResponse {
        embeddings = List.copyOf(Objects.requireNonNull(embeddings, "embeddings"));
    }
}

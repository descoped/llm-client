package io.descoped.llm.client;

import java.util.List;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * The images of an {@link ImageRequest} ({@code spec/v0.3.md} §7.4).
 *
 * @param images at least one
 * @param model the model the provider names in its answer, or {@code null} when it names none
 * @param usage what the provider counted, or {@code null} when it reports no count
 * @param upstreamRoute optional routing metadata (OpenRouter's settled cost and receipt)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ImageResponse(
        List<GeneratedImage> images,
        @Nullable String model,
        @Nullable ImageUsage usage,
        @Nullable UpstreamRoute upstreamRoute) {
    /** Compact constructor taking an immutable copy of the list. */
    public ImageResponse {
        images = List.copyOf(Objects.requireNonNull(images, "images"));
    }
}

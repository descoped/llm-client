package io.descoped.llm.client;

/**
 * Makes an image from a text, or from a text and images, with the provider's credential, limiter,
 * retry policy and observer ({@code spec/v0.1.md} §7.4). {@link LlmProvider#imageGenerator()} gives
 * it out; closing the provider ends it.
 */
@FunctionalInterface
public interface ImageGenerator {

    /**
     * Makes an image with {@link CancellationToken#none()}.
     *
     * @param request the model and what to make
     * @return at least one image
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default ImageResponse generateImage(ImageRequest request) {
        return generateImage(request, CancellationToken.none());
    }

    /**
     * Makes an image.
     *
     * @param request the model and what to make
     * @param cancel cooperative cancellation token
     * @return at least one image
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    ImageResponse generateImage(ImageRequest request, CancellationToken cancel);
}

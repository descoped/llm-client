package io.descoped.llm.client;

/**
 * Turns a recording into text, with the provider's credential, limiter, retry policy and observer
 * ({@code spec/v0.1.md} §7.3). {@link LlmProvider#transcriber()} gives it out; closing the provider
 * ends it.
 */
@FunctionalInterface
public interface Transcriber {

    /**
     * Turns a recording into text with {@link CancellationToken#none()}.
     *
     * @param request the model and the recording
     * @return the transcript
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default TranscriptionResponse transcribe(TranscriptionRequest request) {
        return transcribe(request, CancellationToken.none());
    }

    /**
     * Turns a recording into text.
     *
     * @param request the model and the recording
     * @param cancel cooperative cancellation token
     * @return the transcript
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    TranscriptionResponse transcribe(TranscriptionRequest request, CancellationToken cancel);
}

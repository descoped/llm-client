package io.descoped.llm.client;

/**
 * Reads a text aloud, with the provider's credential, limiter, retry policy and observer ({@code
 * spec/v0.1.md} §7.5). {@link LlmProvider#speechGenerator()} gives it out; closing the provider ends
 * it.
 */
public interface SpeechGenerator {

    /**
     * Reads a text aloud with {@link CancellationToken#none()}.
     *
     * @param request the model, the text and the format
     * @return the audio
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    default SpeechResponse generateSpeech(SpeechRequest request) {
        return generateSpeech(request, CancellationToken.none());
    }

    /**
     * Reads a text aloud.
     *
     * @param request the model, the text and the format
     * @param cancel cooperative cancellation token
     * @return the audio
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors
     */
    SpeechResponse generateSpeech(SpeechRequest request, CancellationToken cancel);

    /**
     * Gives the same audio as {@link #generateSpeech(SpeechRequest)} as it is made, with {@link
     * CancellationToken#none()}.
     *
     * @param request the model, the text and the format
     * @return the stream of audio chunks; close it when done
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors before the stream opens
     */
    default SpeechStream generateSpeechStream(SpeechRequest request) {
        return generateSpeechStream(request, CancellationToken.none());
    }

    /**
     * Gives the same audio as {@link #generateSpeech(SpeechRequest, CancellationToken)} as it is
     * made. Gemini refuses a {@code wav} stream as {@code configuration}: its pieces would not join
     * into one file.
     *
     * @param request the model, the text and the format
     * @param cancel cooperative cancellation token
     * @return the stream of audio chunks; close it when done
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, or
     *     cancellation errors before the stream opens
     */
    SpeechStream generateSpeechStream(SpeechRequest request, CancellationToken cancel);
}

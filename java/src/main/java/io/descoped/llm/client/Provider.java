package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import java.util.List;
import java.util.Optional;

/**
 * The connection to one provider instance: its profile, its credential and the egress ({@code
 * spec/v0.3.md} §2.5).
 *
 * <p>Apart from {@link #listModels(CancellationToken)} it makes no call of its own. Each kind of
 * call goes through a call interface it gives out ({@link #chat()}, {@link #embedder()}, {@link
 * #transcriber()}, {@link #imageGenerator()}, {@link #speechGenerator()}, {@link #decider()}),
 * which shares its credential, limiter, retry policy, timeouts and observer; an empty {@link
 * Optional} means the provider does not offer that kind of call. A call interface has no close of
 * its own: closing the provider ends it.
 */
public interface Provider extends AutoCloseable {

    /**
     * Maximum number of pages followed by paginated {@link #listModels(CancellationToken)} calls
     * before failing closed with {@link LlmProviderError.Parse} ({@code spec/v0.3.md} §7.1).
     */
    int MAX_MODEL_LIST_PAGES = 20;

    /**
     * Returns the profile/provider identifier for tracing.
     *
     * @return provider name
     */
    String name();

    /**
     * Returns the wire adapter {@link ProviderKind}.
     *
     * @return provider kind
     */
    ProviderKind kind();

    /**
     * Returns the secret-free {@link ProviderAuthMode} projection.
     *
     * @return auth mode
     */
    ProviderAuthMode authMode();

    /**
     * Lists models available from this provider with {@link CancellationToken#none()}
     * ({@code spec/v0.3.md} §7.1).
     *
     * @return list of discovered models
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, parse, or
     *     cancellation errors
     */
    default List<ModelInfo> listModels() {
        return listModels(CancellationToken.none());
    }

    /**
     * Lists models available from this provider ({@code spec/v0.3.md} §7.1).
     *
     * @param cancel cooperative cancellation token
     * @return list of discovered models
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, parse, or
     *     cancellation errors
     */
    List<ModelInfo> listModels(CancellationToken cancel);

    /**
     * Returns the provider's chat ({@code spec/v0.3.md} §2.5).
     *
     * @return the chat, or empty when the provider has none
     */
    default Optional<Chat> chat() {
        return Optional.empty();
    }

    /**
     * Returns the provider's embeddings ({@code spec/v0.3.md} §7.2).
     *
     * @return the embedder, or empty when the provider has none
     */
    default Optional<Embedder> embedder() {
        return Optional.empty();
    }

    /**
     * Returns the provider's speech to text ({@code spec/v0.3.md} §7.3).
     *
     * @return the transcriber, or empty when the provider has none
     */
    default Optional<Transcriber> transcriber() {
        return Optional.empty();
    }

    /**
     * Returns the provider's image models ({@code spec/v0.3.md} §7.4).
     *
     * @return the image generator, or empty when the provider has none
     */
    default Optional<ImageGenerator> imageGenerator() {
        return Optional.empty();
    }

    /**
     * Returns the provider's text to speech ({@code spec/v0.3.md} §7.5).
     *
     * @return the speech generator, or empty when the provider has none
     */
    default Optional<SpeechGenerator> speechGenerator() {
        return Optional.empty();
    }

    /**
     * Returns the provider's decisions: typed questions answered with probabilities ({@code
     * spec/v0.3.md} §7.6). A {@link ProviderKind#SYSTEM_ONE}, an {@link ProviderKind#OPENROUTER}
     * and an {@link ProviderKind#OPENAI} provider have one.
     *
     * @return the decider, or empty when the provider has none
     */
    default Optional<Decider> decider() {
        return Optional.empty();
    }

    /**
     * Wipes the provider's copy of the secret and releases its transport ({@code spec/v0.3.md}
     * §1.6). Every later call, those of the interfaces it gave out included, fails with {@link
     * LlmProviderError.Configuration}. The default does nothing.
     */
    @Override
    default void close() {}
}

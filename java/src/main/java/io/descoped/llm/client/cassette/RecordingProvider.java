package io.descoped.llm.client.cassette;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.Decider;
import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.Embedder;
import io.descoped.llm.client.ImageGenerator;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.Transcriber;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Wraps a {@link Provider} and records the successful unary {@link Chat#dispatch} responses of its
 * chat into an {@link LlmCassette} ({@code spec/v0.3.md} §6.4). It gives out what the inner
 * provider gives out; only the chat's calls are recorded.
 */
public final class RecordingProvider implements Provider {
    private final Provider inner;
    private final @Nullable RecordingChat chat;

    /**
     * Wraps {@code inner} to record the successful dispatches of its chat.
     *
     * @param inner delegate provider
     */
    public RecordingProvider(Provider inner) {
        this.inner = Objects.requireNonNull(inner, "inner");
        this.chat = inner.chat().map(RecordingChat::new).orElse(null);
    }

    /**
     * Snapshots all recorded exchanges into an immutable {@link LlmCassette}, with the inner chat's
     * capabilities; a provider without a chat gives an empty cassette.
     *
     * @param scenario scenario identifier
     * @return immutable cassette
     */
    public LlmCassette toCassette(String scenario) {
        return chat == null
                ? new LlmCassette(scenario, Set.of(), List.of())
                : new LlmCassette(scenario, chat.inner.capabilities(), chat.entries());
    }

    @Override
    public String name() {
        return inner.name();
    }

    @Override
    public ProviderKind kind() {
        return inner.kind();
    }

    @Override
    public ProviderAuthMode authMode() {
        return inner.authMode();
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        return inner.listModels(cancel);
    }

    /** {@inheritDoc} It is the inner provider's, and its successful unary calls are recorded. */
    @Override
    public Optional<Chat> chat() {
        return Optional.ofNullable(chat);
    }

    /** {@inheritDoc} It is the inner provider's: its calls are not recorded. */
    @Override
    public Optional<Embedder> embedder() {
        return inner.embedder();
    }

    /** {@inheritDoc} It is the inner provider's: its calls are not recorded. */
    @Override
    public Optional<Transcriber> transcriber() {
        return inner.transcriber();
    }

    /** {@inheritDoc} It is the inner provider's: its calls are not recorded. */
    @Override
    public Optional<ImageGenerator> imageGenerator() {
        return inner.imageGenerator();
    }

    /** {@inheritDoc} It is the inner provider's: its calls are not recorded. */
    @Override
    public Optional<SpeechGenerator> speechGenerator() {
        return inner.speechGenerator();
    }

    /** {@inheritDoc} It is the inner provider's: its calls are not recorded. */
    @Override
    public Optional<Decider> decider() {
        return inner.decider();
    }

    @Override
    public void close() {
        inner.close();
    }

    /** The inner chat, recording each successful unary response under its request's digest. */
    private static final class RecordingChat implements Chat {
        private final Chat inner;
        private final List<CassetteEntry> entries = new ArrayList<>();

        RecordingChat(Chat inner) {
            this.inner = inner;
        }

        synchronized List<CassetteEntry> entries() {
            return List.copyOf(entries);
        }

        @Override
        public Set<ChatCapability> capabilities() {
            return inner.capabilities();
        }

        @Override
        public int minOutputTokens() {
            return inner.minOutputTokens();
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            // First, so that a request the provider refuses fails with the provider's error.
            LlmResponse response = inner.dispatch(request, cancel);
            String digest = JcsCanonicalizer.requestDigest(request);
            synchronized (this) {
                entries.add(new CassetteEntry(digest, response));
            }
            return response;
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            return inner.dispatchStream(request, cancel);
        }
    }
}

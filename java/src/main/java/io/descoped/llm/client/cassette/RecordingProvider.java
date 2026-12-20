package io.descoped.llm.client.cassette;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Embedder;
import io.descoped.llm.client.ImageGenerator;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderCapability;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.Transcriber;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Delegating {@link LlmProvider} that records successful unary {@link #dispatch} responses into an
 * {@link LlmCassette} ({@code spec/v0.1.md} §6.4).
 */
public final class RecordingProvider implements LlmProvider {
    private final LlmProvider inner;
    private final List<CassetteEntry> entries = new ArrayList<>();

    /**
     * Wraps {@code inner} to record successful dispatches.
     *
     * @param inner delegate provider
     */
    public RecordingProvider(LlmProvider inner) {
        this.inner = Objects.requireNonNull(inner, "inner");
    }

    /**
     * Snapshots all recorded exchanges into an immutable {@link LlmCassette}.
     *
     * @param scenario scenario identifier
     * @return immutable cassette
     */
    public synchronized LlmCassette toCassette(String scenario) {
        return new LlmCassette(scenario, inner.capabilities(), List.copyOf(entries));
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
    public Set<ProviderCapability> capabilities() {
        return inner.capabilities();
    }

    @Override
    public int minOutputTokens() {
        return inner.minOutputTokens();
    }

    @Override
    public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
        String digest = JcsCanonicalizer.requestDigest(request);
        LlmResponse response = inner.dispatch(request, cancel);
        synchronized (this) {
            entries.add(new CassetteEntry(digest, response));
        }
        return response;
    }

    @Override
    public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        return inner.dispatchStream(request, cancel);
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        return inner.listModels(cancel);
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

    @Override
    public void close() {
        inner.close();
    }
}

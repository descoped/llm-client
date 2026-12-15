package io.descoped.llm.client.cassette;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderCapability;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Offline {@link LlmProvider} serving recorded {@link LlmCassette} entries from per-digest FIFO
 * queues, failing closed with {@link LlmProviderError.Internal} on miss and
 * {@link LlmProviderError.Configuration} on {@link #listModels(CancellationToken)}
 * ({@code spec/v0.1.md} §6.4).
 */
public final class ReplayProvider implements LlmProvider {
    private final ProviderKind kind;
    private final Set<ProviderCapability> capabilities;
    private final Map<String, Deque<LlmResponse>> queues = new HashMap<>();
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private ReplayProvider(ProviderKind kind, LlmCassette cassette) {
        this.kind = Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(cassette, "cassette");
        this.capabilities = cassette.capabilities();
        for (CassetteEntry entry : cassette.entries()) {
            queues.computeIfAbsent(entry.requestDigest(), _ -> new ArrayDeque<>())
                    .addLast(entry.response());
        }
    }

    /**
     * Constructs a {@link ReplayProvider} from a recorded {@link LlmCassette}.
     *
     * @param kind provider kind to report
     * @param cassette recorded cassette
     * @return replay provider
     */
    public static ReplayProvider fromCassette(ProviderKind kind, LlmCassette cassette) {
        return new ReplayProvider(kind, cassette);
    }

    @Override
    public String name() {
        return "cassette-replay";
    }

    @Override
    public ProviderKind kind() {
        return kind;
    }

    @Override
    public ProviderAuthMode authMode() {
        return ProviderAuthMode.UNSPECIFIED;
    }

    @Override
    public Set<ProviderCapability> capabilities() {
        return capabilities;
    }

    @Override
    public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        String digest = JcsCanonicalizer.requestDigest(request);
        synchronized (this) {
            Deque<LlmResponse> q = queues.get(digest);
            if (q != null && !q.isEmpty()) {
                return q.removeFirst();
            }
        }
        throw new LlmProviderError.Internal("cassette miss for request digest " + digest)
                .toException();
    }

    @Override
    public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        throw new LlmProviderError.CapabilityUnsupported(ProviderCapability.STREAMING)
                .toException();
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        throw new LlmProviderError.Configuration("ReplayProvider does not support listModels")
                .toException();
    }

    @Override
    public void close() {
        closed.set(true);
    }

    private void checkNotClosed() {
        if (closed.get()) {
            throw new LlmProviderError.Configuration("provider has been closed").toException();
        }
    }
}

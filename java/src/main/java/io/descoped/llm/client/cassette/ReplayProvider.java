package io.descoped.llm.client.cassette;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Offline {@link Provider} whose chat serves recorded {@link LlmCassette} entries from per-digest
 * FIFO queues and advertises the cassette's capabilities, failing closed with {@link
 * LlmProviderError.Internal} on a miss and with {@link LlmProviderError.Configuration} on {@link
 * #listModels(CancellationToken)} ({@code spec/v0.3.md} §6.4). It gives out no other call
 * interface: a cassette holds no decisions, so it has no {@link Provider#decider()}, whatever its
 * kind.
 */
public final class ReplayProvider implements Provider {
    private final ProviderKind kind;
    private final Set<ChatCapability> capabilities;
    private final Map<String, Deque<LlmResponse>> queues = new HashMap<>();
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final Chat chat = new ReplayChat();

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
    public List<ModelInfo> listModels(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        throw new LlmProviderError.Configuration("ReplayProvider does not support listModels")
                .toException();
    }

    /** {@inheritDoc} It replays the cassette. */
    @Override
    public Optional<Chat> chat() {
        return Optional.of(chat);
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

    /** Serves the cassette's entries; it streams nothing, since a cassette holds unary calls. */
    private final class ReplayChat implements Chat {
        @Override
        public Set<ChatCapability> capabilities() {
            return capabilities;
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            Objects.requireNonNull(request, "request");
            Objects.requireNonNull(cancel, "cancel");
            cancel.throwIfCancelled();
            checkNotClosed();
            String digest = JcsCanonicalizer.requestDigest(request);
            synchronized (queues) {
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
            throw new LlmProviderError.CapabilityUnsupported(ChatCapability.STREAMING)
                    .toException();
        }
    }
}

package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.Preflight;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.egress.HttpEgress;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * The life of a built-in provider: it owns its egress and its copy of the credential, and gives
 * both back once, on {@link #close()}. Every call after that fails with {@code configuration}
 * before any HTTP call ({@code spec/v0.1.md} §2.5, step 2).
 */
final class ProviderLifecycle {
    private final HttpEgress egress;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    ProviderLifecycle(HttpEgress egress, AdapterSupport.AuthHeaderApplier authApplier) {
        this.egress = Objects.requireNonNull(egress, "egress");
        this.authApplier = Objects.requireNonNull(authApplier, "authApplier");
    }

    /** Fails with {@code configuration} once the provider has been closed (§2.5, step 2). */
    void checkNotClosed() {
        if (closed.get()) {
            throw new LlmProviderError.Configuration("provider has been closed").toException();
        }
    }

    /** The first two steps of every call (§2.5): cancellation, then a closed provider. */
    void enter(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
    }

    /**
     * The whole pre-flight of a completion to {@code chat}, which this provider gave out, in §2.5
     * order: the first two steps here, then the request's own guards ({@link Preflight#check}).
     */
    void preflight(
            Chat chat,
            ProviderKind kind,
            ProviderAuthMode authMode,
            LlmRequest request,
            boolean streaming,
            CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        enter(cancel);
        Preflight.check(chat, kind, authMode, request, streaming, cancel);
    }

    /** Closes the egress, then wipes the credential; only the first call does anything. */
    void close() {
        if (closed.compareAndSet(false, true)) {
            try {
                egress.close();
            } finally {
                authApplier.close();
            }
        }
    }
}

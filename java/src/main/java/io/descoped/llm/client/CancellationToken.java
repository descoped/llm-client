package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import java.time.Duration;
import java.util.Objects;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Cooperative, thread-safe cancellation token ensuring cancellation wins same-poll ties and
 * surfaces exclusively as {@link LlmProviderError.Cancelled} ({@code spec/v0.3.md} §1.7).
 */
public final class CancellationToken {
    private static final CancellationToken NONE = new CancellationToken(false);

    private final boolean cancellable;
    private final AtomicBoolean cancelled = new AtomicBoolean(false);
    private final CopyOnWriteArrayList<Runnable> listeners = new CopyOnWriteArrayList<>();

    private CancellationToken(boolean cancellable) {
        this.cancellable = cancellable;
    }

    /**
     * Creates a new active cancellation token.
     *
     * @return new cancellation token
     */
    public static CancellationToken create() {
        return new CancellationToken(true);
    }

    /**
     * Returns a shared token that can never be cancelled.
     *
     * @return non-cancellable token
     */
    public static CancellationToken none() {
        return NONE;
    }

    /**
     * Signals cancellation and immediately notifies all registered listeners.
     *
     * @throws UnsupportedOperationException when called on {@link #none()}, which can never be cancelled
     */
    public void cancel() {
        if (!cancellable) {
            throw new UnsupportedOperationException("Cannot cancel CancellationToken.none()");
        }
        if (cancelled.compareAndSet(false, true)) {
            for (Runnable listener : listeners) {
                // Whoever removes a listener runs it: onCancel does so for one that comes after this snapshot.
                if (!listeners.remove(listener)) {
                    continue;
                }
                try {
                    listener.run();
                } catch (RuntimeException _) {
                    // Best-effort wakeup of all listeners.
                }
            }
        }
    }

    /**
     * Returns {@code true} if this token has been cancelled or the current thread is interrupted.
     *
     * @return {@code true} if cancelled
     */
    public boolean isCancelled() {
        return cancelled.get() || Thread.currentThread().isInterrupted();
    }

    /**
     * Throws {@link io.descoped.llm.client.error.LlmProviderException} with
     * {@link LlmProviderError.Cancelled} if this token is cancelled.
     */
    public void throwIfCancelled() {
        if (isCancelled()) {
            throw new LlmProviderError.Cancelled().toException();
        }
    }

    /**
     * Registers a cancellation listener that runs immediately if already cancelled.
     *
     * @param listener callback to execute upon cancellation
     * @return registration handle that unregisters the listener on {@link AutoCloseable#close()}
     */
    public Registration onCancel(Runnable listener) {
        Objects.requireNonNull(listener, "listener");
        if (!cancellable) {
            return Registration.NOOP;
        }
        if (cancelled.get()) {
            listener.run();
            return Registration.NOOP;
        }
        listeners.add(listener);
        if (cancelled.get() && listeners.remove(listener)) {
            listener.run();
            return Registration.NOOP;
        }
        return () -> listeners.remove(listener);
    }

    /**
     * Sleeps for {@code duration}, aborting immediately with {@link LlmProviderError.Cancelled}
     * if cancelled or interrupted while sleeping.
     *
     * @param duration sleep duration
     */
    public void sleepCancellable(Duration duration) {
        Objects.requireNonNull(duration, "duration");
        throwIfCancelled();
        if (duration.isZero() || duration.isNegative()) {
            return;
        }
        CountDownLatch latch = new CountDownLatch(1);
        try (var _ = onCancel(latch::countDown)) {
            throwIfCancelled();
            boolean woken = latch.await(duration.toNanos(), TimeUnit.NANOSECONDS);
            if (woken || isCancelled()) {
                throw new LlmProviderError.Cancelled().toException();
            }
        } catch (InterruptedException _) {
            Thread.currentThread().interrupt();
            throw new LlmProviderError.Cancelled().toException();
        }
    }

    /** Non-throwing registration handle returned by {@link #onCancel(Runnable)}. */
    @FunctionalInterface
    public interface Registration extends AutoCloseable {
        /** No-op registration. */
        Registration NOOP = () -> {};

        @Override
        void close();
    }
}

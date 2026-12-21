package io.descoped.llm.client.limiter;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.RateLimitReason;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;
import org.jspecify.annotations.Nullable;

/**
 * The shipped {@link Limiter} ({@code spec/v0.1.md} §6.2.6): {@link AimdCore} driven by the
 * monotonic clock ({@link System#nanoTime()}, counted from construction). {@link #acquire} blocks
 * the calling (virtual) thread while the attempt waits; it ends with {@code Cancelled} at once when
 * the call is cancelled or the thread is interrupted, and then withdraws the attempt from its queue
 * (or gives back a place it was granted). One instance may be shared by several providers and is
 * safe for concurrent use.
 */
public final class AimdLimiter implements Limiter {
    private final ReentrantLock lock = new ReentrantLock();
    private final AimdCore core;
    /** Waiting attempts, until their {@code acquire} picks up its decision. */
    private final Map<Long, Waiter> waiters = new HashMap<>();
    private final AtomicLong nextId = new AtomicLong(1L);
    private final long startedNanos = System.nanoTime();

    /** Creates a limiter with {@link AimdParams#DEFAULTS}. */
    public AimdLimiter() {
        this(AimdParams.DEFAULTS);
    }

    /**
     * Creates a limiter with validated parameters.
     *
     * @param params the parameters
     */
    public AimdLimiter(AimdParams params) {
        this.core = new AimdCore(Objects.requireNonNull(params, "params"));
    }

    /**
     * Returns the parameters.
     *
     * @return parameters
     */
    public AimdParams params() {
        return core.params();
    }

    /**
     * Returns the key's current state, its pause end on this limiter's clock.
     *
     * @param info a call of the key
     * @return the key's state
     */
    public AimdSnapshot snapshot(CallInfo info) {
        lock.lock();
        try {
            return core.snapshot(info);
        } finally {
            lock.unlock();
        }
    }

    @Override
    public Permit acquire(CallInfo info, CancellationToken cancel) {
        Objects.requireNonNull(info, "info");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        long id = nextId.getAndIncrement();
        lock.lock();
        try {
            long queuedAt = nowMs();
            switch (core.tryAcquire(info, id, queuedAt)) {
                case Admission.Admitted _ -> {
                    return new AimdPermit(id);
                }
                case Admission.Refused(var retryAfterSeconds) -> throw refused(retryAfterSeconds);
                case Admission.Queued _ -> {
                    // Waits below for the core to admit or refuse it.
                }
            }
            Waiter waiter = new Waiter(lock.newCondition());
            waiters.put(id, waiter);
            return awaitDecision(info, id, waiter, queuedAt, cancel);
        } finally {
            lock.unlock();
        }
    }

    /** Waits, holding the lock between waits, until the core admits or refuses {@code id}. */
    private Permit awaitDecision(
            CallInfo info, long id, Waiter waiter, long queuedAt, CancellationToken cancel) {
        boolean decided = false;
        long queueEnd = AimdCore.saturatingAdd(queuedAt, core.maxQueueWaitMs());
        try (var _ = cancel.onCancel(() -> wake(waiter))) {
            while (true) {
                cancel.throwIfCancelled();
                Delivery delivery = waiter.delivery;
                if (delivery != null) {
                    waiters.remove(id);
                    decided = true;
                    return switch (delivery) {
                        case Delivery.Admitted _ -> new AimdPermit(id);
                        case Delivery.Refused(var retryAfterSeconds) ->
                                throw refused(retryAfterSeconds);
                    };
                }
                Long paused = core.snapshot(info).pausedUntilMs();
                long wakeMs = paused == null ? queueEnd : Math.min(paused, queueEnd);
                long waitNanos = nanosAt(wakeMs) - System.nanoTime();
                if (waitNanos <= 0L) {
                    deliver(core.advance(nowMs()));
                } else {
                    waiter.wake.awaitNanos(waitNanos);
                }
            }
        } catch (InterruptedException _) {
            Thread.currentThread().interrupt();
            throw new LlmProviderError.Cancelled().toException();
        } finally {
            if (!decided) {
                giveUp(id, waiter);
            }
        }
    }

    /**
     * Withdraws a waiting attempt whose caller gave up, or gives back as cancelled a place it was
     * granted but never took. Runs under the lock.
     */
    private void giveUp(long id, Waiter waiter) {
        waiters.remove(id);
        long now = nowMs();
        Delivery delivery = waiter.delivery;
        if (delivery == null) {
            deliver(core.withdraw(id, now));
            return;
        }
        switch (delivery) {
            case Delivery.Admitted _ ->
                    deliver(
                            core.release(
                                    id,
                                    AttemptOutcome.of(null, new LlmProviderError.Cancelled(), null),
                                    now));
            case Delivery.Refused _ -> {
                // A refused attempt holds no place to give back.
            }
        }
    }

    /** Hands each decided waiting attempt its decision and wakes it. Runs under the lock. */
    private void deliver(Step step) {
        for (long id : step.admitted()) {
            Waiter waiter = waiters.get(id);
            if (waiter != null) {
                waiter.delivery = Delivery.ADMITTED;
                waiter.wake.signal();
            }
        }
        for (Refusal refusal : step.refused()) {
            Waiter waiter = waiters.get(refusal.id());
            if (waiter != null) {
                waiter.delivery = new Delivery.Refused(refusal.retryAfterSeconds());
                waiter.wake.signal();
            }
        }
    }

    private void wake(Waiter waiter) {
        lock.lock();
        try {
            waiter.wake.signal();
        } finally {
            lock.unlock();
        }
    }

    private long nowMs() {
        return (System.nanoTime() - startedNanos) / 1_000_000L;
    }

    /** The {@link System#nanoTime()} at which this limiter's clock reads {@code ms}. */
    private long nanosAt(long ms) {
        long offset = ms > Long.MAX_VALUE / 1_000_000L ? Long.MAX_VALUE / 2 : ms * 1_000_000L;
        return startedNanos + offset;
    }

    private static LlmProviderException refused(@Nullable Long retryAfterSeconds) {
        return new LlmProviderError.RateLimited(RateLimitReason.LIMITER, retryAfterSeconds)
                .toException();
    }

    @Override
    public String toString() {
        return "AimdLimiter[" + core.params() + "]";
    }

    /** How a waiting attempt was decided. */
    private sealed interface Delivery permits Delivery.Admitted, Delivery.Refused {
        Admitted ADMITTED = new Admitted();

        record Admitted() implements Delivery {}

        record Refused(@Nullable Long retryAfterSeconds) implements Delivery {}
    }

    private static final class Waiter {
        final Condition wake;
        @Nullable Delivery delivery;

        Waiter(Condition wake) {
            this.wake = wake;
        }
    }

    /** An admitted attempt's place; released once, later releases are ignored. */
    private final class AimdPermit implements Permit {
        private final long id;
        private final AtomicBoolean released = new AtomicBoolean();

        AimdPermit(long id) {
            this.id = id;
        }

        @Override
        public void release(AttemptOutcome outcome) {
            Objects.requireNonNull(outcome, "outcome");
            if (!released.compareAndSet(false, true)) {
                return;
            }
            lock.lock();
            try {
                deliver(core.release(id, outcome, nowMs()));
                // A hint may have set or extended a pause: waiting attempts re-read when to wake.
                if (outcome.retryAfter() != null) {
                    waiters.values().forEach(waiter -> waiter.wake.signal());
                }
            } finally {
                lock.unlock();
            }
        }
    }
}

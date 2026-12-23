package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.CallOutcome;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.observer.Operation;
import io.descoped.llm.client.observer.RetryWait;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.jspecify.annotations.Nullable;

/**
 * Per-call observer state ({@code spec/v0.3.md} §6.5): the call's identity, its attempt counter and
 * the one-shot call event. The egress reaches it through {@link #CURRENT}, which the observing
 * provider binds around the delegate call; the egress attempt loop runs on that same thread.
 */
public final class CallObservation {

    /** The observation of the call running on this thread, if its provider has an observer. */
    public static final ScopedValue<CallObservation> CURRENT = ScopedValue.newInstance();

    private final LlmObserver observer;
    private final long callId;
    private final Operation operation;
    private final String provider;
    private final ProviderKind providerKind;
    private final String model;
    private final long startNanos = System.nanoTime();
    private final AtomicInteger attempts = new AtomicInteger();
    private final AtomicBoolean ended = new AtomicBoolean();
    private volatile long ttftNanos = -1L;
    private volatile @Nullable TokenUsage usage;

    CallObservation(
            LlmObserver observer,
            long callId,
            Operation operation,
            String provider,
            ProviderKind providerKind,
            String model) {
        this.observer = observer;
        this.callId = callId;
        this.operation = operation;
        this.provider = provider;
        this.providerKind = providerKind;
        this.model = model;
    }

    /**
     * Reports one finished HTTP attempt to the observer, containing any observer fault.
     *
     * @param httpStatus response status, or {@code null} when no response head arrived
     * @param safeHeaders §6.3 safe headers of the response, empty without a response
     * @param duration from sending the request to the response head or the failure
     * @param retry the wait the retry policy decided on after this attempt, or {@code null}
     * @param queued the time the attempt waited for admission, or {@code null} without a limiter
     */
    public void attemptEnd(
            @Nullable Integer httpStatus,
            Map<String, String> safeHeaders,
            Duration duration,
            @Nullable RetryWait retry,
            @Nullable Duration queued) {
        int attempt = attempts.incrementAndGet();
        AttemptEndEvent event =
                new AttemptEndEvent(
                        callId,
                        operation,
                        provider,
                        providerKind,
                        model,
                        attempt,
                        httpStatus,
                        duration.toMillis(),
                        safeHeaders,
                        retry,
                        queued == null ? null : queued.toMillis());
        try {
            // A call the observer makes itself is no part of this one.
            ScopedValue.where(CURRENT, null).run(() -> observer.onAttemptEnd(event));
        } catch (Throwable t) {
            contain(t);
        }
    }

    /**
     * Notes the usage the provider's answer has stated so far, which the call event has however the
     * call ends.
     *
     * @param stated the latest usage
     */
    public void stated(TokenUsage stated) {
        usage = stated;
    }

    /** Records the first output chunk of a stream; later calls keep the first. */
    void firstOutput() {
        if (ttftNanos < 0L) {
            ttftNanos = System.nanoTime() - startNanos;
        }
    }

    /** Ends the call successfully. Only the first of the {@code end*} methods reports. */
    void endOk() {
        end(CallOutcome.OK, null, null);
    }

    /**
     * Ends a {@code transcribe} call successfully.
     *
     * @param audioSeconds the length of the recording, or {@code null}
     */
    void endOk(Double audioSeconds) {
        end(CallOutcome.OK, audioSeconds, null);
    }

    /** Ends the call as abandoned (a stream closed before its end). */
    void endAbandoned() {
        end(CallOutcome.ABANDONED, null, null);
    }

    /**
     * Ends the call with a failure.
     *
     * @param failure what the call threw
     */
    void endError(Throwable failure) {
        end(CallOutcome.ERROR, null, failure);
    }

    private void end(CallOutcome outcome, Double audioSeconds, Throwable failure) {
        if (!ended.compareAndSet(false, true)) {
            return;
        }
        String errorKind = null;
        UpstreamTimeoutPhase phase = null;
        if (failure != null) {
            LlmProviderError error =
                    failure instanceof LlmProviderException ex
                            ? ex.error()
                            : new LlmProviderError.Internal(failure.getClass().getSimpleName());
            errorKind = error.kind();
            if (error instanceof LlmProviderError.UpstreamTimeout(var p)) {
                phase = p;
            }
        }
        long ttft = ttftNanos;
        CallEndEvent event =
                new CallEndEvent(
                        callId,
                        operation,
                        provider,
                        providerKind,
                        model,
                        outcome,
                        millisSince(startNanos),
                        attempts.get(),
                        ttft < 0L ? null : Duration.ofNanos(ttft).toMillis(),
                        usage,
                        audioSeconds,
                        errorKind,
                        phase);
        try {
            observer.onCallEnd(event);
        } catch (Throwable t) {
            contain(t);
        }
    }

    private static long millisSince(long nanos) {
        return Duration.ofNanos(System.nanoTime() - nanos).toMillis();
    }

    /** An observer fault is contained; only a {@link VirtualMachineError} still propagates. */
    private static void contain(Throwable t) {
        if (t instanceof VirtualMachineError vme) {
            throw vme;
        }
    }
}

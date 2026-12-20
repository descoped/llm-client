package io.descoped.llm.client.limiter;

import io.descoped.llm.client.error.LlmProviderError;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;
import org.jspecify.annotations.Nullable;

/**
 * The additive-increase, multiplicative-decrease concurrency limit per key as a pure state machine
 * on a caller-given clock in integer milliseconds ({@code spec/v0.1.md} §6.2.6). {@link AimdLimiter}
 * drives it with the runtime's clock; a caller may drive it another way (synchronously, or across
 * processes).
 *
 * <p>Each key holds a {@code limit} (a real number, starting at {@code initialLimit}), the attempts
 * in flight, a count of good answers, a pause end, and an epoch. An attempt is admitted when the key
 * is not paused and {@code inFlight < floor(limit)}; waiting attempts are admitted in arrival order.
 * A good answer (a {@code 2xx} head and no error) counts towards growing the limit by one; a busy
 * answer ({@code rate_limited} with reason {@code rate}) cuts it once per epoch and, with a delay
 * hint, pauses the key. Any other outcome, {@code transient} included, only frees the attempt's
 * place.
 *
 * <p>Not thread-safe: a caller that shares one core between threads serializes every call.
 */
public final class AimdCore {

    /** Keys in ascending order of (profile id, model) by code point; no model sorts first. */
    private static final Comparator<KeyId> KEY_ORDER =
            Comparator.comparing(KeyId::provider, AimdCore::compareCodePoints)
                    .thenComparing(
                            KeyId::model,
                            Comparator.nullsFirst(AimdCore::compareCodePoints));

    private final AimdParams params;
    private final long maxPauseMs;
    private final long maxQueueWaitMs;
    private final TreeMap<KeyId, KeyState> keys = new TreeMap<>(KEY_ORDER);
    /** Admitted ids with their key and the epoch they were admitted in. */
    private final Map<Long, AdmittedAt> admitted = new HashMap<>();

    /**
     * Creates a core with validated parameters.
     *
     * @param params the parameters
     */
    public AimdCore(AimdParams params) {
        this.params = Objects.requireNonNull(params, "params");
        this.maxPauseMs = millis(params.maxPause());
        this.maxQueueWaitMs = millis(params.maxQueueWait());
    }

    /**
     * Returns the parameters.
     *
     * @return parameters
     */
    public AimdParams params() {
        return params;
    }

    long maxQueueWaitMs() {
        return maxQueueWaitMs;
    }

    /**
     * Admits {@code id} at once, queues it, or refuses it when the key's pause ends more than {@code
     * maxQueueWait} after {@code nowMs}. It admits when the key is not paused, no attempt waits, and
     * {@code inFlight < floor(limit)}.
     *
     * @param info the call the attempt belongs to
     * @param id the attempt's id, unique among the attempts the core holds
     * @param nowMs the current time in milliseconds
     * @return the admission
     */
    public Admission tryAcquire(CallInfo info, long id, long nowMs) {
        Objects.requireNonNull(info, "info");
        KeyId key = keyOf(info);
        KeyState state = keys.computeIfAbsent(key, _ -> new KeyState(params.initialLimit()));
        Long until = state.pausedAt(nowMs);
        if (until != null) {
            long remaining = until - nowMs;
            if (remaining > maxQueueWaitMs) {
                return new Admission.Refused(ceilSeconds(remaining));
            }
        }
        if (state.waiting.isEmpty() && state.hasRoom(nowMs)) {
            state.inFlight++;
            admitted.put(id, new AdmittedAt(key, state.epoch));
            return Admission.ADMITTED;
        }
        state.waiting.addLast(new Waiting(id, nowMs));
        return Admission.QUEUED;
    }

    /**
     * Frees {@code id}'s place and applies its outcome, then {@link #advance(long)}. An id that is
     * not admitted is ignored.
     *
     * @param id the attempt's id
     * @param outcome how the attempt ended
     * @param nowMs the current time in milliseconds
     * @return what the release decided for waiting attempts
     */
    public Step release(long id, AttemptOutcome outcome, long nowMs) {
        Objects.requireNonNull(outcome, "outcome");
        AdmittedAt at = admitted.remove(id);
        KeyState state = at == null ? null : keys.get(at.key());
        if (at != null && state != null) {
            state.inFlight = Math.max(0, state.inFlight - 1);
            switch (classify(outcome)) {
                case GOOD -> {
                    state.good++;
                    if (state.good >= state.places()) {
                        state.limit = Math.min(state.limit + 1.0, params.maxLimit());
                        state.good = 0;
                    }
                }
                case BUSY -> {
                    Duration retryAfter = outcome.retryAfter();
                    Long hint = retryAfter == null ? null : millis(retryAfter);
                    if (at.epoch() == state.epoch) {
                        double factor =
                                hint != null
                                        ? params.hintedDecreaseFactor()
                                        : params.decreaseFactor();
                        state.limit = Math.max(state.limit * factor, params.minLimit());
                        state.good = 0;
                        state.epoch++;
                    }
                    if (hint != null) {
                        long until = saturatingAdd(nowMs, Math.min(hint, maxPauseMs));
                        state.pausedUntilMs =
                                state.pausedUntilMs == null
                                        ? until
                                        : Math.max(state.pausedUntilMs, until);
                    }
                }
                case NEUTRAL -> {}
            }
        }
        return advance(nowMs);
    }

    /**
     * Ends every pause that has ended ({@code pausedUntilMs <= nowMs}), then admits waiting attempts
     * of each key in arrival order while there is room, then refuses each attempt that has waited
     * {@code maxQueueWait} or longer. Each phase takes the keys in ascending order of (profile id,
     * model) by code point, which sets the order of a {@link Step} that spans keys.
     *
     * @param nowMs the current time in milliseconds
     * @return the attempts admitted and refused, in the order it happened
     */
    public Step advance(long nowMs) {
        List<Long> admittedNow = new ArrayList<>();
        List<Refusal> refusedNow = new ArrayList<>();
        for (KeyState state : keys.values()) {
            if (state.pausedUntilMs != null && state.pausedUntilMs <= nowMs) {
                state.pausedUntilMs = null;
            }
        }
        for (Map.Entry<KeyId, KeyState> entry : keys.entrySet()) {
            KeyState state = entry.getValue();
            while (state.hasRoom(nowMs) && !state.waiting.isEmpty()) {
                Waiting next = state.waiting.removeFirst();
                state.inFlight++;
                admitted.put(next.id(), new AdmittedAt(entry.getKey(), state.epoch));
                admittedNow.add(next.id());
            }
        }
        for (KeyState state : keys.values()) {
            Long until = state.pausedAt(nowMs);
            Long retryAfterSeconds = until == null ? null : ceilSeconds(until - nowMs);
            Iterator<Waiting> it = state.waiting.iterator();
            while (it.hasNext()) {
                Waiting waiting = it.next();
                if (Math.max(0L, nowMs - waiting.queuedAtMs()) >= maxQueueWaitMs) {
                    refusedNow.add(new Refusal(waiting.id(), retryAfterSeconds));
                    it.remove();
                }
            }
        }
        return new Step(admittedNow, refusedNow);
    }

    /**
     * Removes a waiting {@code id} whose caller gave up (cancelled), then {@link #advance(long)}. An
     * id that is not waiting is ignored.
     *
     * @param id the attempt's id
     * @param nowMs the current time in milliseconds
     * @return what the withdrawal decided for waiting attempts
     */
    public Step withdraw(long id, long nowMs) {
        for (KeyState state : keys.values()) {
            state.waiting.removeIf(waiting -> waiting.id() == id);
        }
        return advance(nowMs);
    }

    /**
     * Returns the key's state; a key not seen yet reports its starting state.
     *
     * @param info a call of the key
     * @return the key's state
     */
    public AimdSnapshot snapshot(CallInfo info) {
        Objects.requireNonNull(info, "info");
        KeyState state = keys.get(keyOf(info));
        if (state == null) {
            return new AimdSnapshot(params.initialLimit(), 0, 0, null);
        }
        return new AimdSnapshot(
                state.limit, state.inFlight, state.waiting.size(), state.pausedUntilMs);
    }

    private KeyId keyOf(CallInfo info) {
        String model =
                switch (params.key()) {
                    case PROVIDER_MODEL ->
                            switch (info.operation()) {
                                case DISPATCH,
                                                DISPATCH_STREAM,
                                                EMBED,
                                                TRANSCRIBE,
                                                GENERATE_IMAGE,
                                                GENERATE_SPEECH,
                                                GENERATE_SPEECH_STREAM ->
                                        info.model();
                                case LIST_MODELS -> null;
                            };
                    case PROVIDER -> null;
                };
        return new KeyId(info.provider(), model);
    }

    /** How an outcome moves the limit. */
    private enum Answer {
        GOOD,
        BUSY,
        NEUTRAL
    }

    /**
     * A good answer is a {@code 2xx} head and no error; a busy answer is {@code rate_limited} with
     * reason {@code rate}; anything else, {@code transient} included, only frees the place ({@code
     * spec/v0.1.md} §6.2.6): a {@code 5xx} or overload answer reports the vendor's shared capacity,
     * which this caller's concurrency does not move.
     */
    private static Answer classify(AttemptOutcome outcome) {
        LlmProviderError error = outcome.error();
        if (error == null) {
            Integer status = outcome.httpStatus();
            return status != null && status >= 200 && status < 300 ? Answer.GOOD : Answer.NEUTRAL;
        }
        return switch (error) {
            case LlmProviderError.RateLimited(var reason, _) ->
                    switch (reason) {
                        case RATE -> Answer.BUSY;
                        case QUOTA, LIMITER -> Answer.NEUTRAL;
                    };
            case LlmProviderError.Transient _,
                    LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.UpstreamTimeout _,
                    LlmProviderError.Status _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Http _,
                    LlmProviderError.Internal _ ->
                    Answer.NEUTRAL;
        };
    }

    /** Whole milliseconds of a non-negative duration, saturating; a negative one counts as zero. */
    static long millis(Duration d) {
        if (d.isNegative()) {
            return 0L;
        }
        try {
            return d.toMillis();
        } catch (ArithmeticException overflow) {
            return Long.MAX_VALUE;
        }
    }

    static long saturatingAdd(long a, long b) {
        long sum = a + b;
        return ((a ^ sum) & (b ^ sum)) < 0 ? Long.MAX_VALUE : sum;
    }

    private static long ceilSeconds(long ms) {
        return Math.ceilDiv(ms, 1000L);
    }

    private static int compareCodePoints(String a, String b) {
        int i = 0;
        int j = 0;
        while (i < a.length() && j < b.length()) {
            int ca = a.codePointAt(i);
            int cb = b.codePointAt(j);
            if (ca != cb) {
                return Integer.compare(ca, cb);
            }
            i += Character.charCount(ca);
            j += Character.charCount(cb);
        }
        return Boolean.compare(i < a.length(), j < b.length());
    }

    private record KeyId(String provider, @Nullable String model) {}

    private record AdmittedAt(KeyId key, long epoch) {}

    private record Waiting(long id, long queuedAtMs) {}

    private static final class KeyState {
        double limit;
        int inFlight;
        int good;
        @Nullable Long pausedUntilMs;
        long epoch;
        /** Waiting attempts in arrival order. */
        final ArrayDeque<Waiting> waiting = new ArrayDeque<>();

        KeyState(int initialLimit) {
            this.limit = initialLimit;
        }

        @Nullable Long pausedAt(long nowMs) {
            return pausedUntilMs != null && pausedUntilMs > nowMs ? pausedUntilMs : null;
        }

        int places() {
            // limit lies between minLimit >= 1 and maxLimit, so it fits an int.
            return (int) Math.floor(limit);
        }

        boolean hasRoom(long nowMs) {
            return pausedAt(nowMs) == null && inFlight < places();
        }
    }
}

package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.TokenUsage;
import java.util.Objects;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/**
 * Wraps a stream so its call event is reported exactly once: {@code ok} at the end, {@code error}
 * when {@code next()} throws, {@code abandoned} when closed before the end. The first output chunk
 * stamps the time to first output, and the latest usage a chunk states is the call's usage.
 *
 * @param <C> the chunks of the stream
 */
abstract class ObservedStream<C> {
    private final CallObservation call;
    private volatile boolean finished;
    private volatile boolean closing;
    private @Nullable TokenUsage usage;

    /**
     * @param call the call the stream belongs to
     * @param usage the call's usage before any chunk states one
     */
    ObservedStream(CallObservation call, @Nullable TokenUsage usage) {
        this.call = Objects.requireNonNull(call, "call");
        this.usage = usage;
    }

    /** The next chunk of the inner stream. */
    abstract Optional<C> pull();

    /** Closes the inner stream. */
    abstract void closeInner();

    /** Whether the chunk is output, for the time to the first one. */
    abstract boolean isOutput(C chunk);

    /** The usage the chunk states, or {@code null}. */
    abstract @Nullable TokenUsage usageOf(C chunk);

    public Optional<C> next() {
        Optional<C> item;
        try {
            item = pull();
        } catch (RuntimeException | Error ex) {
            // A read that the close ended is no error of the call.
            if (!closing) {
                finished = true;
                call.endError(ex);
            }
            throw ex;
        }
        if (item.isEmpty()) {
            // The end a read finds because the stream is being closed is not the answer's.
            if (!closing) {
                finished = true;
                call.endOk(usage);
            }
            return item;
        }
        C chunk = item.get();
        if (isOutput(chunk)) {
            call.firstOutput();
        }
        TokenUsage stated = usageOf(chunk);
        if (stated != null) {
            usage = stated;
        }
        return item;
    }

    public void close() {
        closing = true;
        try {
            closeInner();
        } finally {
            if (!finished) {
                finished = true;
                call.endAbandoned();
            }
        }
    }
}

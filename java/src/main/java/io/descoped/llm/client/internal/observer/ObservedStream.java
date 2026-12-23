package io.descoped.llm.client.internal.observer;

import java.util.Objects;
import java.util.Optional;

/**
 * Wraps a stream so its call event is reported exactly once: {@code ok} at the end, {@code error}
 * when {@code next()} throws, {@code abandoned} when closed before the end. The first output chunk
 * stamps the time to first output.
 *
 * @param <C> the chunks of the stream
 */
abstract class ObservedStream<C> {
    private final CallObservation call;
    private volatile boolean finished;
    private volatile boolean closing;

    /**
     * @param call the call the stream belongs to
     */
    ObservedStream(CallObservation call) {
        this.call = Objects.requireNonNull(call, "call");
    }

    /** The next chunk of the inner stream. */
    abstract Optional<C> pull();

    /** Closes the inner stream. */
    abstract void closeInner();

    /** Whether the chunk is output, for the time to the first one. */
    abstract boolean isOutput(C chunk);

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
                call.endOk();
            }
            return item;
        }
        if (isOutput(item.get())) {
            call.firstOutput();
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

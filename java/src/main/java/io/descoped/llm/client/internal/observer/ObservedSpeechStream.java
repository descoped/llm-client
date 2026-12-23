package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.SpeechChunk;
import io.descoped.llm.client.SpeechStream;
import java.util.Objects;
import java.util.Optional;

/**
 * The observed stream of {@code generateSpeechStream}: the first audio chunk stamps the time to
 * first output.
 */
final class ObservedSpeechStream extends ObservedStream<SpeechChunk> implements SpeechStream {
    private final SpeechStream inner;

    ObservedSpeechStream(SpeechStream inner, CallObservation call) {
        super(call);
        this.inner = Objects.requireNonNull(inner, "inner");
    }

    @Override
    Optional<SpeechChunk> pull() {
        return inner.next();
    }

    @Override
    void closeInner() {
        inner.close();
    }

    @Override
    boolean isOutput(SpeechChunk chunk) {
        return switch (chunk) {
            case SpeechChunk.Audio _ -> true;
            case SpeechChunk.End _ -> false;
        };
    }
}

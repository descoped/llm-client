package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.SpeechChunk;
import io.descoped.llm.client.SpeechStream;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.internal.adapters.HttpSpeechGenerator;
import java.util.Objects;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/**
 * The observed stream of {@code generateSpeechStream}: the first audio chunk stamps the time to
 * first output, and the usage of the end chunk is the call's usage.
 */
final class ObservedSpeechStream extends ObservedStream<SpeechChunk> implements SpeechStream {
    private final SpeechStream inner;

    ObservedSpeechStream(SpeechStream inner, CallObservation call) {
        super(call, null);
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

    @Override
    @Nullable TokenUsage usageOf(SpeechChunk chunk) {
        return switch (chunk) {
            case SpeechChunk.Audio _ -> null;
            case SpeechChunk.End(_, var usage) -> HttpSpeechGenerator.callUsage(usage);
        };
    }
}

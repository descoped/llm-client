package io.descoped.llm.client.internal.observer;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.Decider;
import io.descoped.llm.client.DecisionCapabilities;
import io.descoped.llm.client.DecisionRequest;
import io.descoped.llm.client.DecisionResponse;
import io.descoped.llm.client.Embedder;
import io.descoped.llm.client.EmbeddingRequest;
import io.descoped.llm.client.EmbeddingResponse;
import io.descoped.llm.client.ImageGenerator;
import io.descoped.llm.client.ImageRequest;
import io.descoped.llm.client.ImageResponse;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.SpeechRequest;
import io.descoped.llm.client.SpeechResponse;
import io.descoped.llm.client.SpeechStream;
import io.descoped.llm.client.Transcriber;
import io.descoped.llm.client.TranscriptionRequest;
import io.descoped.llm.client.TranscriptionResponse;
import io.descoped.llm.client.TranscriptionUsage;
import io.descoped.llm.client.internal.adapters.HttpEmbedder;
import io.descoped.llm.client.internal.adapters.HttpImageGenerator;
import io.descoped.llm.client.internal.adapters.HttpSpeechGenerator;
import io.descoped.llm.client.internal.adapters.HttpTranscriber;
import io.descoped.llm.client.internal.adapters.SystemOneProvider;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.observer.Operation;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;

/**
 * Decorates a provider built with {@code ClientOptions.observer} so that every call, those of
 * its chat, embedder, transcriber, image generator, speech generator and decider included,
 * reports to the observer ({@code spec/v0.3.md} §6.5). Everything else delegates. A provider built without an observer is
 * never wrapped.
 */
public final class ObservedProvider implements Provider {
    private final Provider inner;
    private final LlmObserver observer;
    private final String id;
    private final ProviderKind providerKind;
    private final AtomicLong nextCallId = new AtomicLong(1L);

    /**
     * Wraps {@code inner}.
     *
     * @param inner the concrete provider
     * @param observer the observer to report to
     * @param id the profile id
     * @param providerKind the profile kind
     */
    public ObservedProvider(
            Provider inner, LlmObserver observer, String id, ProviderKind providerKind) {
        this.inner = Objects.requireNonNull(inner, "inner");
        this.observer = Objects.requireNonNull(observer, "observer");
        this.id = Objects.requireNonNull(id, "id");
        this.providerKind = Objects.requireNonNull(providerKind, "providerKind");
    }

    @Override
    public String name() {
        return inner.name();
    }

    @Override
    public ProviderKind kind() {
        return inner.kind();
    }

    @Override
    public ProviderAuthMode authMode() {
        return inner.authMode();
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        CallObservation call = begin(Operation.LIST_MODELS, null);
        List<ModelInfo> models = run(call, () -> inner.listModels(cancel));
        call.endOk(null);
        return models;
    }

    @Override
    public Optional<Chat> chat() {
        return inner.chat().map(ObservedChat::new);
    }

    /** Reports each call of the inner chat, streams included. */
    private final class ObservedChat implements Chat {
        private final Chat chat;

        ObservedChat(Chat chat) {
            this.chat = chat;
        }

        @Override
        public Set<ChatCapability> capabilities() {
            return chat.capabilities();
        }

        @Override
        public int minOutputTokens() {
            return chat.minOutputTokens();
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            CallObservation call = begin(Operation.DISPATCH, request.model());
            LlmResponse response = run(call, () -> chat.dispatch(request, cancel));
            call.endOk(response.usage());
            return response;
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            CallObservation call = begin(Operation.DISPATCH_STREAM, request.model());
            ChunkStream stream = run(call, () -> chat.dispatchStream(request, cancel));
            return new ObservedChunkStream(stream, call);
        }
    }

    @Override
    public Optional<Embedder> embedder() {
        return inner.embedder().map(embedder -> (request, cancel) -> embed(embedder, request, cancel));
    }

    private EmbeddingResponse embed(
            Embedder embedder, EmbeddingRequest request, CancellationToken cancel) {
        CallObservation call = begin(Operation.EMBED, request.model());
        EmbeddingResponse response = run(call, () -> embedder.embed(request, cancel));
        call.endOk(HttpEmbedder.callUsage(response));
        return response;
    }

    @Override
    public Optional<Transcriber> transcriber() {
        return inner.transcriber()
                .map(transcriber -> (request, cancel) -> transcribe(transcriber, request, cancel));
    }

    private TranscriptionResponse transcribe(
            Transcriber transcriber, TranscriptionRequest request, CancellationToken cancel) {
        CallObservation call = begin(Operation.TRANSCRIBE, request.model());
        TranscriptionResponse response = run(call, () -> transcriber.transcribe(request, cancel));
        TranscriptionUsage usage = response.usage();
        call.endOk(
                HttpTranscriber.callUsage(response), usage == null ? null : usage.audioSeconds());
        return response;
    }

    @Override
    public Optional<ImageGenerator> imageGenerator() {
        return inner.imageGenerator()
                .map(generator -> (request, cancel) -> generateImage(generator, request, cancel));
    }

    @Override
    public Optional<SpeechGenerator> speechGenerator() {
        return inner.speechGenerator().map(ObservedSpeechGenerator::new);
    }

    /** Reports each call of the inner speech generator, streams included. */
    private final class ObservedSpeechGenerator implements SpeechGenerator {
        private final SpeechGenerator generator;

        ObservedSpeechGenerator(SpeechGenerator generator) {
            this.generator = generator;
        }

        @Override
        public SpeechResponse generateSpeech(SpeechRequest request, CancellationToken cancel) {
            CallObservation call = begin(Operation.GENERATE_SPEECH, request.model());
            SpeechResponse response = run(call, () -> generator.generateSpeech(request, cancel));
            call.endOk(HttpSpeechGenerator.callUsage(response));
            return response;
        }

        @Override
        public SpeechStream generateSpeechStream(SpeechRequest request, CancellationToken cancel) {
            CallObservation call = begin(Operation.GENERATE_SPEECH_STREAM, request.model());
            SpeechStream stream = run(call, () -> generator.generateSpeechStream(request, cancel));
            return new ObservedSpeechStream(stream, call);
        }
    }

    private ImageResponse generateImage(
            ImageGenerator generator, ImageRequest request, CancellationToken cancel) {
        CallObservation call = begin(Operation.GENERATE_IMAGE, request.model());
        ImageResponse response = run(call, () -> generator.generateImage(request, cancel));
        call.endOk(HttpImageGenerator.callUsage(response));
        return response;
    }

    @Override
    public Optional<Decider> decider() {
        return inner.decider().map(ObservedDecider::new);
    }

    /** Reports each call of the inner decider. */
    private final class ObservedDecider implements Decider {
        private final Decider decider;

        ObservedDecider(Decider decider) {
            this.decider = decider;
        }

        @Override
        public DecisionCapabilities capabilities() {
            return decider.capabilities();
        }

        @Override
        public DecisionResponse decide(DecisionRequest request, CancellationToken cancel) {
            CallObservation call = begin(Operation.DECIDE, request.model());
            DecisionResponse response = run(call, () -> decider.decide(request, cancel));
            call.endOk(SystemOneProvider.callUsage(response));
            return response;
        }
    }

    @Override
    public void close() {
        inner.close();
    }

    private CallObservation begin(Operation operation, String model) {
        return new CallObservation(
                observer, nextCallId.getAndIncrement(), operation, id, providerKind, model);
    }

    /** Runs {@code body} with the call bound for the egress; a failure ends the call as error. */
    private static <T> T run(CallObservation call, Supplier<T> body) {
        try {
            return ScopedValue.where(CallObservation.CURRENT, call).call(body::get);
        } catch (RuntimeException | Error ex) {
            call.endError(ex);
            throw ex;
        }
    }
}

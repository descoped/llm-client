package io.descoped.llm.client.internal.egress;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.SpeechChunk;
import io.descoped.llm.client.SpeechStream;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.TraceContext;
import io.descoped.llm.client.TraceContextSource;
import io.descoped.llm.client.egress.RetryContext;
import io.descoped.llm.client.egress.RetryDecision;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.internal.json.Utf8;
import io.descoped.llm.client.internal.observer.CallObservation;
import io.descoped.llm.client.internal.tls.ProviderTls;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.AttemptOutcome;
import io.descoped.llm.client.limiter.CallInfo;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.limiter.Permit;
import io.descoped.llm.client.observer.Operation;
import io.descoped.llm.client.observer.RetryWait;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.SseParser;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.net.Proxy;
import java.net.ProxySelector;
import java.net.SocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpHeaders;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Flow;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReadWriteLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.Supplier;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLParameters;
import org.jspecify.annotations.Nullable;

/**
 * Shared internal HTTP egress engine ({@code spec/v0.3.md} §6): configurable timeouts, no automatic
 * redirects, the attempt loop with its retry policy and limiter (§6.2), cancel-biased waiting,
 * capped error-body reads, and raw-byte {@code stream_idle} SSE streaming.
 */
public final class HttpEgress implements AutoCloseable {
    /** Maximum error body bytes read on non-2xx responses (1 MiB). */
    public static final int MAX_ERROR_BODY_BYTES = 1_048_576;

    /** Largest unary response body that is buffered (spec section 6.1); a larger one fails as parse. */
    public static final int MAX_RESPONSE_BODY_BYTES = 33_554_432;

    /**
     * The limit of an {@code embed} answer, whose content is data: the vectors of one full OpenAI
     * call are 118 MiB as JSON numbers.
     */
    public static final int MAX_DATA_RESPONSE_BODY_BYTES = 268_435_456;

    /** The longest delay the egress can sleep: it counts time in {@code long} nanoseconds. */
    private static final Duration MAX_DELAY = Duration.ofNanos(Long.MAX_VALUE);

    private final HttpClient client;
    /** Cancelled once the provider is closed. */
    private final CancellationToken closing = CancellationToken.create();
    /** A request is built and sent under the read lock, and the provider closed under the write lock. */
    private final ReadWriteLock sending = new ReentrantReadWriteLock();
    private final ClientOptions options;
    private final String provider;
    private final ProviderKind kind;
    private final Supplier<@Nullable SentSecret> ownSecret;

    /**
     * Creates the egress of one provider: the retry policy and the limiter are told the profile's id
     * and kind.
     *
     * @param options client options
     * @param profile the provider's profile
     * @param ownSecret gives each call its own copy of the provider's secret, {@code null} when the
     *     provider sends none
     */
    public HttpEgress(
            ClientOptions options,
            ProviderProfile profile,
            Supplier<@Nullable SentSecret> ownSecret) {
        Objects.requireNonNull(profile, "profile");
        SSLContext tls =
                ProviderTls.context(Objects.requireNonNull(options, "options"), profile);
        this.options = withoutTls(options);
        this.ownSecret = Objects.requireNonNull(ownSecret, "ownSecret");
        this.provider = profile.id();
        this.kind = profile.kind();
        HttpClient.Builder builder =
                HttpClient.newBuilder()
                        // Over HTTP/2 the JDK opens one connection to a server and fails every call
                        // past the number of streams the server allows on it, often 100.
                        .version(HttpClient.Version.HTTP_1_1)
                        .connectTimeout(options.connectTimeout())
                        .followRedirects(HttpClient.Redirect.NEVER)
                        .proxy(new DirectForPlainHttp(ProxySelector.getDefault()));
        if (tls != null) {
            builder.sslContext(tls);
        }
        builder.sslParameters(checkingTheHostName(tls));
        this.client = builder.build();
    }

    /**
     * The parameters of {@code tls}, or of the default context, with the check of the host name: set
     * here, it also holds against the JDK property that turns it off.
     */
    private static SSLParameters checkingTheHostName(@Nullable SSLContext tls) {
        try {
            SSLParameters parameters =
                    (tls != null ? tls : SSLContext.getDefault()).getDefaultSSLParameters();
            parameters.setEndpointIdentificationAlgorithm("HTTPS");
            return parameters;
        } catch (NoSuchAlgorithmException ex) {
            throw new LlmProviderError.Configuration(
                            "the JVM has no default SSLContext: " + ex.getMessage())
                    .toException();
        }
    }

    /**
     * The options the provider keeps: without the TLS material, which is read once, here ({@code
     * spec/v0.3.md} §6.6).
     */
    private static ClientOptions withoutTls(ClientOptions options) {
        return new ClientOptions(
                options.connectTimeout(),
                options.unaryDeadline(),
                options.awaitingResponse(),
                options.streamIdle(),
                options.retryPolicy(),
                options.limiter(),
                options.chatCapabilitiesOverride(),
                options.openrouterReferer(),
                options.openrouterTitle(),
                options.openrouterProviderPreferences(),
                options.observer(),
                null,
                null,
                options.traceContext());
    }

    /**
     * Sends a plain {@code http://} request, which can only reach a loopback host (spec §2.3),
     * direct: it never goes through a proxy, whatever the default selector says (spec §6.1).
     * {@code https://} requests keep the default selector.
     */
    private static final class DirectForPlainHttp extends ProxySelector {
        private final @Nullable ProxySelector system;

        DirectForPlainHttp(@Nullable ProxySelector system) {
            this.system = system;
        }

        @Override
        public List<Proxy> select(URI uri) {
            if (system == null || "http".equalsIgnoreCase(uri.getScheme())) {
                return List.of(Proxy.NO_PROXY);
            }
            return system.select(uri);
        }

        @Override
        public void connectFailed(URI uri, SocketAddress sa, IOException ioe) {
            if (system != null) {
                system.connectFailed(uri, sa, ioe);
            }
        }
    }

    /**
     * Returns the configured {@link ClientOptions}, without the TLS material.
     *
     * @return options
     */
    public ClientOptions options() {
        return options;
    }

    /**
     * Creates an {@link HttpRequest.Builder}. Every request asks for a body as it is ({@code
     * spec/v0.3.md} §6.1).
     *
     * @param uri target URI
     * @return configured request builder
     */
    public static HttpRequest.Builder newRequestBuilder(URI uri) {
        return HttpRequest.newBuilder(uri).header("Accept-Encoding", "identity");
    }

    /** Reads the usage in the JSON object of a {@code 2xx} answer, as an event and a limiter get it. */
    @FunctionalInterface
    public interface ReadUsage {
        /**
         * Reads the usage of one answer.
         *
         * @param answer the answer
         * @return its usage, or {@code null} when it states none
         */
        @Nullable TokenUsage of(JsonValue.JsonObject answer);
    }

    /**
     * The call an egress request belongs to: what the retry policy and the limiter are told. One
     * {@code listModels} call shares one spec, and so one clock, across its page requests.
     *
     * @param operation the provider method invoked
     * @param model the requested model, or {@code null} for {@code listModels}
     * @param startedNanos {@link System#nanoTime()} when the call started
     * @param readUsage reads the usage of a unary answer that failed (spec §6.5)
     * @param moreSecrets adds a copy of each secret the call sends beside the provider's own
     */
    public record CallSpec(
            Operation operation,
            @Nullable String model,
            long startedNanos,
            ReadUsage readUsage,
            Consumer<List<SentSecret>> moreSecrets) {
        /** Compact constructor checking the operation. */
        public CallSpec {
            Objects.requireNonNull(operation, "operation");
            Objects.requireNonNull(readUsage, "readUsage");
            Objects.requireNonNull(moreSecrets, "moreSecrets");
        }

        private CallSpec(Operation operation, @Nullable String model, long startedNanos) {
            this(operation, model, startedNanos, _ -> null);
        }

        private CallSpec(
                Operation operation,
                @Nullable String model,
                long startedNanos,
                ReadUsage readUsage) {
            this(operation, model, startedNanos, readUsage, _ -> {});
        }

        /**
         * This call, which sends more secrets than the provider's own.
         *
         * @param secrets adds a copy of each, for the call to close
         * @return the call
         */
        public CallSpec with(Consumer<List<SentSecret>> secrets) {
            return new CallSpec(operation, model, startedNanos, readUsage, secrets);
        }

        /**
         * A {@code dispatch} call.
         *
         * @param model the requested model
         * @param readUsage reads the usage of an answer that failed
         * @return the call
         */
        public static CallSpec dispatch(String model, ReadUsage readUsage) {
            return new CallSpec(Operation.DISPATCH, model, System.nanoTime(), readUsage);
        }

        /**
         * A {@code dispatchStream} call.
         *
         * @param model the requested model
         * @return the call
         */
        public static CallSpec dispatchStream(String model) {
            return new CallSpec(Operation.DISPATCH_STREAM, model, System.nanoTime());
        }

        /**
         * A {@code listModels} call; every page request of it shares the call's clock.
         *
         * @return the call
         */
        public static CallSpec listModels() {
            return new CallSpec(Operation.LIST_MODELS, null, System.nanoTime());
        }

        /**
         * An {@code embed} call.
         *
         * @param model the requested model
         * @param readUsage reads the usage of an answer that failed
         * @return the call
         */
        public static CallSpec embed(String model, ReadUsage readUsage) {
            return new CallSpec(Operation.EMBED, model, System.nanoTime(), readUsage);
        }

        /**
         * A {@code transcribe} call.
         *
         * @param model the requested model
         * @param readUsage reads the usage of an answer that failed
         * @return the call
         */
        public static CallSpec transcribe(String model, ReadUsage readUsage) {
            return new CallSpec(Operation.TRANSCRIBE, model, System.nanoTime(), readUsage);
        }

        /**
         * A {@code generate_image} call.
         *
         * @param model the requested model
         * @param readUsage reads the usage of an answer that failed
         * @return the call
         */
        public static CallSpec generateImage(String model, ReadUsage readUsage) {
            return new CallSpec(Operation.GENERATE_IMAGE, model, System.nanoTime(), readUsage);
        }

        /**
         * A {@code generate_speech} call.
         *
         * @param model the requested model
         * @param readUsage reads the usage of an answer that failed
         * @return the call
         */
        public static CallSpec generateSpeech(String model, ReadUsage readUsage) {
            return new CallSpec(Operation.GENERATE_SPEECH, model, System.nanoTime(), readUsage);
        }

        /**
         * A {@code generate_speech_stream} call.
         *
         * @param model the requested model
         * @return the call
         */
        public static CallSpec generateSpeechStream(String model) {
            return new CallSpec(Operation.GENERATE_SPEECH_STREAM, model, System.nanoTime());
        }

        /**
         * A {@code decide} call.
         *
         * @param model the requested model
         * @param readUsage reads the usage of an answer that failed
         * @return the call
         */
        public static CallSpec decide(String model, ReadUsage readUsage) {
            return new CallSpec(Operation.DECIDE, model, System.nanoTime(), readUsage);
        }

        /** The most bytes a {@code 2xx} body of this call may have (spec section 6.1). */
        int bodyLimit() {
            return switch (operation) {
                case DISPATCH, DISPATCH_STREAM, LIST_MODELS, TRANSCRIBE, DECIDE ->
                        MAX_RESPONSE_BODY_BYTES;
                case EMBED, GENERATE_IMAGE, GENERATE_SPEECH, GENERATE_SPEECH_STREAM ->
                        MAX_DATA_RESPONSE_BODY_BYTES;
            };
        }
    }

    /**
     * A non-{@code 2xx} response as an adapter's classifier sees it: the adapter owns the vendor's
     * error format and the {@code 429} reason; the egress has already read the delay hint.
     *
     * @param status HTTP status code
     * @param headers response headers
     * @param body the error body, at most {@link #MAX_ERROR_BODY_BYTES}
     * @param retryAfter the delay hint (§6.2.4), or {@code null}
     * @param kind the provider's wire kind
     * @param afterHead whether it is an error object after a {@code 2xx} head, read as an answer with
     *     the status it gives
     */
    public record ErrorResponse(
            int status,
            HttpHeaders headers,
            byte[] body,
            @Nullable Duration retryAfter,
            ProviderKind kind,
            boolean afterHead) {}

    /** Turns a non-{@code 2xx} response into the call's error. */
    @FunctionalInterface
    public interface ErrorClassifier {
        /**
         * Classifies one non-{@code 2xx} response.
         *
         * @param response the response
         * @return the typed error
         */
        LlmProviderError classify(ErrorResponse response);
    }

    /**
     * A streaming response whose {@code 2xx} head arrived, with the permit its stream releases and
     * the secrets it closes when it ends.
     *
     * @param rawStream the open raw wire-byte stream
     * @param permit the attempt's permit
     * @param secrets the call's copy of the secrets it sent
     * @param contentType the {@code Content-Type} of the head, or {@code null} when it has none
     */
    public record StreamHead(
            RawByteStream rawStream,
            PermitGuard permit,
            SentSecrets secrets,
            @Nullable String contentType) {}

    /**
     * A chunk of a stream, with the usage the answer had stated by then (spec §6.5).
     *
     * @param <C> the chunks of the stream
     * @param chunk the chunk
     * @param usage the usage, or {@code null} when the answer had stated none
     */
    public record Stated<C>(C chunk, @Nullable TokenUsage usage) {}

    /**
     * Turns the bytes of a response body into chunks. Each method adds the chunks it reads to
     * {@code out} as it reads them, so that the chunks before an error reach the caller before the
     * error, which it throws as {@link LlmProviderException}.
     *
     * @param <C> the chunks of the stream
     */
    public interface StreamDecoder<C> {
        /**
         * Reads the next bytes of the body.
         *
         * @param bytes the bytes, never empty
         * @param out the chunks the bytes complete, in order
         */
        void push(byte[] bytes, List<Stated<C>> out);

        /**
         * Reads the end of the body.
         *
         * @param out the last chunks
         */
        void finish(List<Stated<C>> out);

        /**
         * The usage the body has stated so far, also in a piece that failed.
         *
         * @return the usage, or {@code null} when the body has stated none
         */
        @Nullable TokenUsage usage();
    }

    /** Turns the events of one {@code text/event-stream} into chunks. */
    public interface Translator {
        /**
         * Reads one event.
         *
         * @param event the event
         * @return its chunks, in order
         */
        List<StreamingChunk> translate(SseEvent event);

        /**
         * The usage the events have stated so far, the one that failed included.
         *
         * @return the usage, or {@code null} when they have stated none
         */
        @Nullable TokenUsage usage();
    }

    /**
     * Runs a unary request through the attempt loop ({@code spec/v0.3.md} §6.2.1) within one {@code
     * unaryDeadline}, waits and admissions included, then reads and parses the {@code 2xx} body.
     * The permit is released after the parse. The usage of the result, or the one {@code call} reads
     * in a body that the parse refuses, goes to the limiter and the observer.
     *
     * @param <T> the parsed result
     * @param cancel cooperative cancellation token
     * @param call the call the request belongs to
     * @param requestFactory invoked on every attempt to build the outbound request
     * @param classify turns a non-{@code 2xx} response into the call's error
     * @param parse turns the {@code 2xx} body into the result, throwing {@link
     *     LlmProviderException} on a malformed body
     * @param usage the result's token usage reported to the limiter and the observer, or {@code null}
     * @return the parsed result
     */
    public <T> T unary(
            CancellationToken cancel,
            CallSpec call,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify,
            Function<byte[], T> parse,
            Function<? super T, @Nullable TokenUsage> usage) {
        Objects.requireNonNull(parse, "parse");
        return unaryTyped(
                cancel, call, requestFactory, classify, (type, body) -> parse.apply(body), usage);
    }

    /**
     * As {@link #unary}, for an answer whose {@code Content-Type} says what its body is: {@code
     * parse} gets the header, {@code null} when there is none.
     *
     * @param <T> the parsed result
     * @param cancel cooperative cancellation token
     * @param call the call the request belongs to
     * @param requestFactory invoked on every attempt to build the outbound request
     * @param classify turns a non-{@code 2xx} response into the call's error
     * @param parse turns the {@code Content-Type} and the {@code 2xx} body into the result
     * @param usage the result's token usage reported to the limiter and the observer, or {@code null}
     * @return the parsed result
     */
    public <T> T unaryTyped(
            CancellationToken cancel,
            CallSpec call,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify,
            BiFunction<@Nullable String, byte[], T> parse,
            Function<? super T, @Nullable TokenUsage> usage) {
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(call, "call");
        Objects.requireNonNull(requestFactory, "requestFactory");
        Objects.requireNonNull(classify, "classify");
        Objects.requireNonNull(parse, "parse");
        Objects.requireNonNull(usage, "usage");
        cancel.throwIfCancelled();
        try (SentSecrets secrets = secretsOf(call)) {
            return unaryWith(secrets, cancel, call, requestFactory, classify, parse, usage);
        }
    }

    private <T> T unaryWith(
            SentSecrets secrets,
            CancellationToken cancel,
            CallSpec call,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify,
            BiFunction<@Nullable String, byte[], T> parse,
            Function<? super T, @Nullable TokenUsage> usage) {
        Bounds bounds =
                new Bounds(
                        System.nanoTime() + options.unaryDeadline().toNanos(),
                        UpstreamTimeoutPhase.REQUEST_DEADLINE);
        Head head = attempts(cancel, call, secrets, bounds, requestFactory, classify);
        RawByteStream rawStream = head.response().body();
        PermitGuard permit = head.permit();
        try {
            cancel.throwIfCancelled();
            remainingNanos(bounds);
            int limit = call.bodyLimit();
            byte[] body =
                    drainStream(
                            rawStream,
                            cancel,
                            bounds.deadlineNanos(),
                            bounds.phase(),
                            limit + 1,
                            null);
            if (body.length > limit) {
                throw new LlmProviderError.Parse(
                                "response body exceeds " + limit + " bytes")
                        .toException();
            }
            String contentType =
                    head.response().headers().firstValue("content-type").orElse(null);
            T value;
            try {
                value = parse.apply(contentType, body);
            } catch (LlmProviderException ex) {
                permit.stated(usageIn(body, call.readUsage()));
                throw ex;
            }
            permit.stated(usage.apply(value));
            permit.release(null, null);
            return value;
        } catch (LlmProviderException ex) {
            // A new exception: the one caught holds the vendor's own text.
            LlmProviderError error = secrets.clean(ex.error());
            permit.release(error, null);
            throw error.toException();
        } finally {
            permit.releaseCancelled();
            rawStream.cancel();
        }
    }

    /** The usage in the body of a {@code 2xx} answer that failed; none when the body is not JSON. */
    private static @Nullable TokenUsage usageIn(byte[] body, ReadUsage readUsage) {
        JsonValue answer;
        try {
            answer = JsonCodec.parse(body);
        } catch (IllegalArgumentException _) {
            // Not JSON.
            return null;
        }
        return answer instanceof JsonValue.JsonObject object ? readUsage.of(object) : null;
    }

    /**
     * Copies the secrets {@code call} sends, for the caller to close when the call ends. A provider
     * or an MCP credential that is closed by now fails with {@code configuration}: nothing is sent
     * that could not be kept out of an error.
     */
    private SentSecrets secretsOf(CallSpec call) {
        List<SentSecret> copies = new ArrayList<>();
        try {
            SentSecret own = ownSecret.get();
            if (own != null) {
                copies.add(own);
            }
            call.moreSecrets().accept(copies);
            return new SentSecrets(copies);
        } catch (RuntimeException | Error ex) {
            copies.forEach(SentSecret::close);
            throw ex;
        }
    }

    /**
     * Runs a streaming request through the attempt loop ({@code spec/v0.3.md} §6.2.1), each attempt
     * bounded by {@code awaitingResponse}, until a {@code 2xx} head arrives. A stream's admission is
     * bounded only by the limiter and cancellation.
     *
     * @param cancel cooperative cancellation token
     * @param call the call the request belongs to
     * @param requestFactory invoked on every attempt to build the outbound request
     * @param classify turns a non-{@code 2xx} response into the call's error
     * @return the open stream with its permit
     */
    public StreamHead stream(
            CancellationToken cancel,
            CallSpec call,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify) {
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(call, "call");
        Objects.requireNonNull(requestFactory, "requestFactory");
        Objects.requireNonNull(classify, "classify");
        cancel.throwIfCancelled();
        Bounds bounds = new Bounds(null, UpstreamTimeoutPhase.AWAITING_RESPONSE);
        SentSecrets secrets = secretsOf(call);
        try {
            Head head = attempts(cancel, call, secrets, bounds, requestFactory, classify);
            HttpResponse<RawByteStream> resp = head.response();
            return new StreamHead(
                    resp.body(),
                    head.permit(),
                    secrets,
                    resp.headers().firstValue("content-type").orElse(null));
        } catch (RuntimeException | Error ex) {
            secrets.close();
            throw ex;
        }
    }

    /**
     * Creates a pull-based {@link ChunkStream} driving the bounded {@link SseParser} with raw-byte
     * {@code streamIdle} liveness, cancel-biased polling, and prompt teardown on {@code close()}.
     * The head's permit is released when the stream ends, fails (before the error is thrown), or is
     * closed early (as cancelled), each with the usage stated in what the consumer took.
     *
     * @param head the open stream with its permit
     * @param initialChunks initial chunks emitted before wire frames (e.g. requested model ID)
     * @param cancel cooperative cancellation token
     * @param translator SSE-to-chunk translator
     * @return closeable chunk stream
     */
    public ChunkStream openSseStream(
            StreamHead head,
            List<StreamingChunk> initialChunks,
            CancellationToken cancel,
            Translator translator) {
        Objects.requireNonNull(head, "head");
        Objects.requireNonNull(initialChunks, "initialChunks");
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(translator, "translator");
        return new SseChunkStream(head, initialChunks, cancel, options.streamIdle(), translator);
    }

    /**
     * Creates the pull-based {@link SpeechStream} of a head whose body {@code decoder} reads, with
     * the raw-byte {@code streamIdle} liveness, cancellation and teardown of {@link #openSseStream}.
     * The head's permit is released when the stream ends, fails, or is closed early (as cancelled).
     *
     * @param head the open stream with its permit
     * @param cancel cooperative cancellation token
     * @param decoder reads the body
     * @return closeable speech stream
     */
    public SpeechStream openSpeechStream(
            StreamHead head, CancellationToken cancel, StreamDecoder<SpeechChunk> decoder) {
        Objects.requireNonNull(head, "head");
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(decoder, "decoder");
        return new DecodedSpeechStream(head, cancel, options.streamIdle(), decoder);
    }

    /**
     * Ends a call whose stream's {@code 2xx} head it refuses: reads the whole body, within the
     * call's body limit and {@code streamIdle} between its bytes, and releases the permit with the
     * error {@code refuse} makes of it.
     *
     * @param cancel cooperative cancellation token
     * @param call the call the stream belongs to
     * @param head the refused head
     * @param refuse turns the body into the call's error
     * @return the call's error, to throw
     */
    public LlmProviderException refuseStream(
            CancellationToken cancel,
            CallSpec call,
            StreamHead head,
            Function<byte[], LlmProviderError> refuse) {
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(call, "call");
        Objects.requireNonNull(head, "head");
        Objects.requireNonNull(refuse, "refuse");
        LlmProviderError error;
        try {
            int limit = call.bodyLimit();
            Duration idle = options.streamIdle();
            byte[] body =
                    drainStream(
                            head.rawStream(),
                            cancel,
                            System.nanoTime() + idle.toNanos(),
                            UpstreamTimeoutPhase.STREAM_IDLE,
                            limit + 1,
                            idle);
            error =
                    body.length > limit
                            ? new LlmProviderError.Parse("response body exceeds " + limit + " bytes")
                            : head.secrets().clean(refuse.apply(body));
            head.permit().release(error, null);
        } catch (LlmProviderException ex) {
            error = head.secrets().clean(ex.error());
            head.permit().release(error, null);
        } finally {
            head.permit().releaseCancelled();
            head.rawStream().cancel();
            head.secrets().close();
        }
        return error.toException();
    }

    /**
     * Generic non-2xx HTTP status classification after provider-specific checks ({@code
     * spec/v0.3.md} §2.6, §6.2.4): {@code 402} is spent credit and {@code 429} has the adapter-neutral
     * reason of {@link RetryPolicy#rateLimitReason}, both {@code rate_limited} with the delay hint
     * rounded up to whole seconds; {@code 408} and {@code 5xx} are {@code transient}.
     *
     * @param response the non-2xx response
     * @param message diagnostic message
     * @return classified provider error
     */
    public static LlmProviderError classifyGenericStatus(ErrorResponse response, String message) {
        int status = response.status();
        if (status == 402 || status == 429) {
            return rateLimited(
                    status == 402
                            ? RateLimitReason.QUOTA
                            : RetryPolicy.rateLimitReason(response.kind(), response.body()),
                    response.retryAfter(),
                    message);
        }
        if (status == 408 || (status >= 500 && status <= 599)) {
            return new LlmProviderError.Transient(status, message);
        }
        return new LlmProviderError.Status(status, message);
    }

    /**
     * The error of a rate limit, with the delay hint in whole seconds.
     *
     * @param reason why the vendor refused the call
     * @param retryAfter the delay hint, or {@code null}
     * @param message the vendor's error text, empty when it sent none
     * @return the error
     */
    public static LlmProviderError rateLimited(
            RateLimitReason reason, @Nullable Duration retryAfter, String message) {
        return new LlmProviderError.RateLimited(
                reason, retryAfter == null ? null : ceilSeconds(retryAfter), message);
    }

    /** A delay hint rounded up to whole seconds, as {@code rate_limited.retry_after_seconds} carries it. */
    private static long ceilSeconds(Duration hint) {
        long ms;
        try {
            ms = hint.toMillis();
        } catch (ArithmeticException _) {
            // Longer than Long.MAX_VALUE milliseconds.
            ms = Long.MAX_VALUE;
        }
        return Math.ceilDiv(ms, 1000L);
    }

    /**
     * Sends nothing from now on, and returns at once ({@code spec/v0.3.md} §1.7): a call that waits to
     * send ends as {@code configuration}, and one already sent runs on. The client goes when the last
     * of them ends.
     */
    @Override
    public void close() {
        sending.writeLock().lock();
        try {
            closing.cancel();
            client.shutdown();
        } finally {
            sending.writeLock().unlock();
        }
    }

    private void throwIfClosed() {
        if (closing.isCancelled()) {
            throw providerClosed();
        }
    }

    /**
     * The error of every call on a closed provider.
     *
     * @return the exception to throw
     */
    public static LlmProviderException providerClosed() {
        return new LlmProviderError.Configuration("provider has been closed").toException();
    }

    /**
     * Runs {@code wait}, during which nothing of the call is at the vendor, with a token that both the
     * caller's cancellation and the provider's close cancel: the wait ends at once, as {@code
     * cancelled} or as {@code configuration}.
     */
    private <T> T untilClosed(CancellationToken cancel, Function<CancellationToken, T> wait) {
        CancellationToken either = CancellationToken.create();
        try (var _ = cancel.onCancel(either::cancel);
                var _ = closing.onCancel(either::cancel)) {
            return wait.apply(either);
        } catch (LlmProviderException ex) {
            if (ex.error() instanceof LlmProviderError.Cancelled && !cancel.isCancelled()) {
                throwIfClosed();
            }
            throw ex;
        }
    }

    /**
     * How one kind of request bounds its attempts: unary calls by one deadline over the whole call,
     * waits and admissions included; streams by {@code awaitingResponse} per attempt.
     */
    private record Bounds(@Nullable Long deadlineNanos, UpstreamTimeoutPhase phase) {
        LlmProviderException timeout() {
            return new LlmProviderError.UpstreamTimeout(phase).toException();
        }
    }

    /** A response whose {@code 2xx} head arrived, with its still-held permit. */
    private record Head(HttpResponse<RawByteStream> response, PermitGuard permit) {}

    /** An attempt that failed before any {@code 2xx} response head arrived. */
    private record Failure(
            LlmProviderError error,
            @Nullable Integer status,
            @Nullable HttpHeaders headers,
            @Nullable Duration retryAfter,
            Duration duration) {
        /** Whether the vendor says that the request must not be sent again (spec §6.2.1). */
        boolean isRetryRefused() {
            return headers != null && headers.firstValue("x-should-retry").filter("false"::equals).isPresent();
        }

        /** This failure without the secrets the call sent in its error (spec §2.6). */
        Failure cleaned(SentSecrets secrets) {
            return new Failure(secrets.clean(error), status, headers, retryAfter, duration);
        }
    }

    /** An admitted attempt's permit and the time it waited for admission ({@code null} without a limiter). */
    private record Admitted(PermitGuard permit, @Nullable Duration queued) {}

    /** The time left before a unary call's deadline, or the per-attempt {@code awaitingResponse}. */
    private long remainingNanos(Bounds bounds) {
        Long deadline = bounds.deadlineNanos();
        if (deadline == null) {
            return options.awaitingResponse().toNanos();
        }
        long remaining = deadline - System.nanoTime();
        if (remaining <= 0L) {
            throw bounds.timeout();
        }
        return remaining;
    }

    /**
     * Whether a response names a content coding other than {@code identity}. The body of such a
     * response is never read: {@code identity} was requested, and a small compressed body can hold
     * any amount of data ({@code spec/v0.3.md} §6.1).
     */
    private static boolean isContentEncoded(HttpHeaders headers) {
        return headers.allValues("content-encoding").stream()
                .flatMap(value -> Arrays.stream(value.split(",")))
                .map(String::trim)
                .anyMatch(coding -> !coding.isEmpty() && !coding.equalsIgnoreCase("identity"));
    }

    /**
     * Runs the attempt loop until a {@code 2xx} head arrives. One with a content coding ends the call
     * as {@code parse}.
     */
    private Head attempts(
            CancellationToken cancel,
            CallSpec call,
            SentSecrets secrets,
            Bounds bounds,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify) {
        Head head = attemptLoop(cancel, call, secrets, bounds, requestFactory, classify);
        if (isContentEncoded(head.response().headers())) {
            LlmProviderError error =
                    new LlmProviderError.Parse(
                            "response is content-encoded although identity was requested");
            head.permit().release(error, null);
            head.response().body().cancel();
            throw error.toException();
        }
        return head;
    }

    /**
     * The attempt loop ({@code spec/v0.3.md} §6.2.1): admit, send, classify, release, decide.
     * Returns the first response with a {@code 2xx} head and its still-held permit, or throws the
     * call's error, without the secrets the call sent.
     */
    private Head attemptLoop(
            CancellationToken cancel,
            CallSpec call,
            SentSecrets secrets,
            Bounds bounds,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify) {
        CallObservation observation =
                CallObservation.CURRENT.isBound() ? CallObservation.CURRENT.get() : null;
        int attempt = 0;
        while (true) {
            attempt++;
            cancel.throwIfCancelled();
            throwIfClosed();
            Admitted admitted = untilClosed(cancel, either -> admit(either, call, bounds));
            PermitGuard permit = admitted.permit();
            boolean handedOff = false;
            try {
                long stepTimeoutNanos;
                Sent sent;
                try {
                    stepTimeoutNanos = remainingNanos(bounds);
                    sent = send(cancel, requestFactory);
                } catch (LlmProviderException ex) {
                    LlmProviderError error = secrets.clean(ex.error());
                    permit.release(error, null);
                    throw error.toException();
                }
                InFlightAttempt inFlight = new InFlightAttempt(observation, admitted.queued());
                try {
                    Failure failure;
                    try {
                        HttpResponse<RawByteStream> resp =
                                awaitHead(sent, cancel, stepTimeoutNanos, bounds.phase());
                        Duration duration = inFlight.elapsed();
                        int status = resp.statusCode();
                        permit.head(status, resp.headers());
                        if (status >= 200 && status < 300) {
                            inFlight.report(status, resp.headers(), duration, null);
                            onSuccess(call);
                            handedOff = true;
                            return new Head(resp, permit);
                        }
                        failure = readFailure(resp, duration, cancel, bounds, classify);
                    } catch (LlmProviderException ex) {
                        failure = new Failure(ex.error(), null, null, null, inFlight.elapsed());
                    }
                    // Classified from the vendor's own text; from here on nobody sees that text.
                    failure = failure.cleaned(secrets);
                    permit.release(failure.error(), failure.retryAfter());
                    retryOrStop(decide(call, attempt, failure), inFlight, failure, cancel, bounds);
                } finally {
                    inFlight.reportUnreported();
                }
            } finally {
                if (!handedOff) {
                    permit.releaseCancelled();
                }
            }
        }
    }

    /**
     * Acts on the retry policy's decision about a failed attempt ({@code spec/v0.3.md} §6.2.1, step
     * 5): {@code stop} ends the call with the attempt's error; {@code retry} reports the wait on
     * the attempt and sleeps it, and the next attempt follows; anything else ends the call as
     * {@code internal} (§6.2.2).
     */
    private void retryOrStop(
            @Nullable RetryDecision decision,
            InFlightAttempt inFlight,
            Failure failure,
            CancellationToken cancel,
            Bounds bounds) {
        switch (decision) {
            case null -> throw invalidDecision(inFlight, failure);
            case RetryDecision.Stop _ -> {
                inFlight.report(failure.status(), failure.headers(), failure.duration(), null);
                throw failure.error().toException();
            }
            case RetryDecision.Retry(var delay, var source) -> {
                if (delay == null || source == null || !isWholeMillis(delay)) {
                    throw invalidDecision(inFlight, failure);
                }
                inFlight.report(
                        failure.status(),
                        failure.headers(),
                        failure.duration(),
                        new RetryWait(delay.toMillis(), source));
                waitRetry(cancel, bounds, delay);
            }
        }
    }

    /**
     * Reads a non-{@code 2xx} response's bounded error body and classifies it. The delay hint is the
     * headers', else, for a {@code 429}, the body's ({@code spec/v0.3.md} §6.2.4); it reaches the
     * error, the retry policy and the limiter alike. A body with a content coding is not read, as if
     * there were none.
     */
    private Failure readFailure(
            HttpResponse<RawByteStream> resp,
            Duration duration,
            CancellationToken cancel,
            Bounds bounds,
            ErrorClassifier classify) {
        int status = resp.statusCode();
        HttpHeaders headers = resp.headers();
        Duration retryAfter = RetryPolicy.parseDelayHint(headers.map(), Instant.now()).orElse(null);
        Long deadline = bounds.deadlineNanos();
        // A stream attempt has what the wait for its head left of awaitingResponse.
        long bodyDeadline =
                deadline != null
                        ? deadline
                        : System.nanoTime() + options.awaitingResponse().minus(duration).toNanos();
        LlmProviderError error;
        try {
            byte[] received =
                    isContentEncoded(headers)
                            ? new byte[0]
                            : drainErrorBody(resp.body(), cancel, bodyDeadline);
            // The status decides the error: bytes that are not UTF-8 are replaced, so that the rest
            // stays readable (spec §7, "Encoding of vendor JSON").
            byte[] body =
                    Utf8.decodeReplacing(received, received.length).getBytes(StandardCharsets.UTF_8);
            // A header hint wins; a 429's body may give one (spec §6.2.4).
            if (retryAfter == null && status == 429) {
                retryAfter = RetryPolicy.bodyDelayHint(kind, body, Instant.now()).orElse(null);
            }
            error = classify.classify(new ErrorResponse(status, headers, body, retryAfter, kind, false));
        } catch (LlmProviderException ex) {
            error = ex.error();
        } finally {
            resp.body().cancel();
        }
        return new Failure(error, status, headers, retryAfter, duration);
    }

    /**
     * Reports a failed attempt whose policy decision is neither {@code Stop} nor a valid {@code
     * Retry}, and returns the {@code internal} error that ends the call ({@code spec/v0.3.md}
     * §6.2.2): never read as a stop, never as a retry without a wait.
     */
    private static LlmProviderException invalidDecision(InFlightAttempt inFlight, Failure failure) {
        inFlight.report(failure.status(), failure.headers(), failure.duration(), null);
        return new LlmProviderError.Internal(
                        "retry policy returned no decision, a retry without a source, or a delay"
                                + " that is negative, unbounded or not a whole number of"
                                + " milliseconds")
                .toException();
    }

    /**
     * Calls the retry policy for a failure retryable in kind: never for a cancellation, a refused
     * redirect, or an answer whose vendor says not to retry. A policy fault counts as {@code Stop}; a {@code null}
     * decision is returned as is, for the caller to end the call as {@code internal} ({@code spec/v0.3.md} §6.2.2).
     */
    private @Nullable RetryDecision decide(CallSpec call, int attempt, Failure failure) {
        Integer status = failure.status();
        boolean redirect = status != null && status >= 300 && status < 400;
        if (redirect || failure.isRetryRefused() || failure.error() instanceof LlmProviderError.Cancelled) {
            return RetryDecision.stop();
        }
        RetryContext context =
                new RetryContext(
                        call.operation(),
                        provider,
                        kind,
                        call.model(),
                        attempt,
                        Duration.ofNanos(System.nanoTime() - call.startedNanos()),
                        failure.error(),
                        failure.retryAfter());
        try {
            return options.retryPolicy().decide(context);
        } catch (Throwable t) {
            rethrowIfFatal(t);
            return RetryDecision.stop();
        }
    }

    /**
     * Tells the retry policy an attempt got a {@code 2xx} head; a fault inside it is contained and
     * ignored ({@code spec/v0.3.md} §6.2.2).
     */
    private void onSuccess(CallSpec call) {
        try {
            options.retryPolicy().onSuccess(callInfo(call));
        } catch (Throwable t) {
            rethrowIfFatal(t);
        }
    }

    private CallInfo callInfo(CallSpec call) {
        return new CallInfo(call.operation(), provider, kind, call.model());
    }

    private static boolean isWholeMillis(Duration delay) {
        return !delay.isNegative()
                && delay.compareTo(MAX_DELAY) <= 0
                && delay.getNano() % 1_000_000 == 0;
    }

    /**
     * Sleeps a retry's delay; a cancellation or the provider's close ends it at once. A wait that
     * would outlast a unary call's deadline ends at the deadline as {@code upstream_timeout}.
     */
    private void waitRetry(CancellationToken cancel, Bounds bounds, Duration delay) {
        if (delay.isZero()) {
            return;
        }
        untilClosed(
                cancel,
                either -> {
                    either.throwIfCancelled();
                    if (bounds.deadlineNanos() != null) {
                        long remaining = remainingNanos(bounds);
                        if (delay.toNanos() >= remaining) {
                            either.sleepCancellable(Duration.ofNanos(remaining));
                            throw bounds.timeout();
                        }
                    }
                    either.sleepCancellable(delay);
                    return null;
                });
    }

    /**
     * Asks the limiter, when one is set, to admit the attempt; returns its permit and the time spent
     * waiting. A unary call's deadline bounds the wait: the limiter sees a token that is cancelled
     * when the deadline passes, and that cancellation ends the call as {@code upstream_timeout}.
     */
    private Admitted admit(CancellationToken cancel, CallSpec call, Bounds bounds) {
        Limiter limiter = options.limiter();
        if (limiter == null) {
            return new Admitted(PermitGuard.none(), null);
        }
        CallInfo info = callInfo(call);
        long started = System.nanoTime();
        Long deadline = bounds.deadlineNanos();
        Permit permit =
                deadline == null
                        ? acquire(limiter, info, cancel)
                        : acquireBefore(limiter, info, cancel, bounds, deadline);
        return new Admitted(new PermitGuard(permit), Duration.ofNanos(System.nanoTime() - started));
    }

    private Permit acquireBefore(
            Limiter limiter,
            CallInfo info,
            CancellationToken cancel,
            Bounds bounds,
            long deadlineNanos) {
        long remaining = deadlineNanos - System.nanoTime();
        if (remaining <= 0L) {
            throw bounds.timeout();
        }
        CancellationToken bounded = CancellationToken.create();
        AtomicBoolean expired = new AtomicBoolean();
        Thread timer =
                Thread.ofVirtual()
                        .start(
                                () -> {
                                    try {
                                        Thread.sleep(Duration.ofNanos(remaining));
                                        expired.set(true);
                                        bounded.cancel();
                                    } catch (InterruptedException _) {
                                        // The admission ended first.
                                        Thread.currentThread().interrupt();
                                    }
                                });
        try (var _ = cancel.onCancel(bounded::cancel)) {
            return acquire(limiter, info, bounded);
        } catch (LlmProviderException ex) {
            if (ex.error() instanceof LlmProviderError.Cancelled
                    && expired.get()
                    && !cancel.isCancelled()) {
                throw bounds.timeout();
            }
            throw ex;
        } finally {
            timer.interrupt();
        }
    }

    /**
     * Calls {@link Limiter#acquire}: its {@link LlmProviderException} (a refusal or a cancellation)
     * ends the call as it is; any other fault, or no permit, ends it as {@code internal}.
     */
    private static Permit acquire(Limiter limiter, CallInfo info, CancellationToken cancel) {
        Permit permit;
        try {
            // A call the limiter makes itself is no part of the call it admits.
            permit =
                    ScopedValue.where(CallObservation.CURRENT, null)
                            .call(() -> limiter.acquire(info, cancel));
        } catch (LlmProviderException ex) {
            throw ex;
        } catch (Throwable t) {
            rethrowIfFatal(t);
            throw new LlmProviderError.Internal(
                            "limiter acquire failed: " + t.getClass().getSimpleName())
                    .toException();
        }
        if (permit == null) {
            throw new LlmProviderError.Internal("limiter acquire returned no permit").toException();
        }
        return permit;
    }

    /** A contained fault of caller code; only a {@link VirtualMachineError} still propagates. */
    private static void rethrowIfFatal(Throwable t) {
        if (t instanceof VirtualMachineError vme) {
            throw vme;
        }
    }

    /**
     * An HTTP attempt not yet reported to the observer. Reported exactly once: explicitly, or, when
     * the attempt ends another way first, without a status ({@code spec/v0.3.md} §6.5).
     */
    private static final class InFlightAttempt {
        private final @Nullable CallObservation observation;
        private final @Nullable Duration queued;
        private final long sentNanos = System.nanoTime();
        private boolean reported;

        InFlightAttempt(@Nullable CallObservation observation, @Nullable Duration queued) {
            this.observation = observation;
            this.queued = queued;
        }

        Duration elapsed() {
            return Duration.ofNanos(System.nanoTime() - sentNanos);
        }

        void report(
                @Nullable Integer status,
                @Nullable HttpHeaders headers,
                Duration duration,
                @Nullable RetryWait retry) {
            if (reported) {
                return;
            }
            reported = true;
            if (observation != null) {
                observation.attemptEnd(
                        status,
                        headers == null ? Map.of() : SafeHeaders.capture(headers.map()),
                        duration,
                        retry,
                        queued);
            }
        }

        void reportUnreported() {
            report(null, null, elapsed(), null);
        }
    }

    /**
     * An admitted attempt's permit ({@code spec/v0.3.md} §6.2.5). It is released exactly once:
     * explicitly with the attempt's outcome, or, when the attempt ends another way first, as
     * cancelled. A fault inside {@link Permit#release} is contained. The usage the attempt's answer
     * states goes to the permit and to the observed call alike.
     */
    public static final class PermitGuard {
        private final @Nullable CallObservation call =
                CallObservation.CURRENT.isBound() ? CallObservation.CURRENT.get() : null;
        private volatile @Nullable TokenUsage usage;
        private final AtomicReference<@Nullable Permit> permit;
        private volatile @Nullable Integer httpStatus;
        private volatile Map<String, String> safeHeaders = Map.of();

        private PermitGuard(@Nullable Permit permit) {
            this.permit = new AtomicReference<>(permit);
        }

        /**
         * The guard of an attempt made without a limiter: every release is a no-op.
         *
         * @return a guard without a permit
         */
        public static PermitGuard none() {
            return new PermitGuard(null);
        }

        /** The attempt's response head arrived. */
        void head(int status, HttpHeaders headers) {
            if (permit.get() != null) {
                httpStatus = status;
                safeHeaders = SafeHeaders.capture(headers.map());
            }
        }

        /**
         * Notes the counts the answer has stated so far, without the {@code vendor}; {@code null} when
         * it has stated none.
         */
        void stated(@Nullable TokenUsage stated) {
            if (stated == null) {
                return;
            }
            TokenUsage counts =
                    new TokenUsage(
                            stated.inputTokens(),
                            stated.outputTokens(),
                            stated.cachedTokens(),
                            stated.cacheWriteTokens(),
                            stated.webSearchRequests(),
                            JsonValue.emptyObject());
            usage = counts;
            if (call != null) {
                call.stated(counts);
            }
        }

        /** Releases the permit with the attempt's outcome, once; later calls are no-ops. */
        void release(@Nullable LlmProviderError error, @Nullable Duration retryAfter) {
            Permit held = permit.getAndSet(null);
            if (held == null) {
                return;
            }
            AttemptOutcome outcome =
                    new AttemptOutcome(httpStatus, error, retryAfter, safeHeaders, usage);
            try {
                held.release(outcome);
            } catch (Throwable t) {
                rethrowIfFatal(t);
            }
        }

        /** Releases the permit as cancelled unless it was released already. */
        void releaseCancelled() {
            release(new LlmProviderError.Cancelled(), null);
        }
    }

    /**
     * Builds the request, only once the attempt is admitted, and sends it with the caller's trace
     * context. What was closed while the call waited fails here and sends nothing. The trace context
     * is asked for between the two steps, for a request that was built and with no lock held: its
     * callback may close the provider ({@code spec/v0.3.md} §6.7).
     */
    private Sent send(CancellationToken cancel, Supplier<HttpRequest> requestFactory) {
        CompletableFuture<Void> connected = new CompletableFuture<>();
        HttpRequest request = traced(sentOnce(whileOpen(cancel, requestFactory), connected));
        CompletableFuture<HttpResponse<RawByteStream>> response =
                whileOpen(cancel, () -> client.sendAsync(request, RawByteStream.bodyHandler()));
        response.whenComplete((_, _) -> connected.complete(null));
        return new Sent(response, connected);
    }

    /**
     * A request that was sent.
     *
     * @param response its response head
     * @param connected completes when its connection is open or the request has ended, at once for a
     *     {@code GET}
     */
    private record Sent(
            CompletableFuture<HttpResponse<RawByteStream>> response,
            CompletableFuture<Void> connected) {}

    private static final Flow.Subscription NO_SUBSCRIPTION =
            new Flow.Subscription() {
                @Override
                public void request(long n) {
                    // Nothing is given out.
                }

                @Override
                public void cancel() {
                    // Nothing is held.
                }
            };

    /**
     * {@code request}, whose body can be read once if it is a {@code POST}. With its property {@code
     * jdk.httpclient.enableAllMethodRetry} the JDK sends one again whose connection closed, past the
     * retry policy, the limiter and the observer ({@code spec/v0.3.md} §6.1, "One send per attempt").
     *
     * <p>{@code connected} completes when the JDK asks for the length of the body: it does so when it
     * writes the headers, on an open connection. It gives no such sign for a {@code GET}, and an empty
     * body in its place would send {@code Content-Length: 0} on JDK 25. So a {@code GET} has the JDK's
     * own connect timeout only, which covers TCP and TLS but not the tunnel of a proxy.
     */
    private static HttpRequest sentOnce(HttpRequest request, CompletableFuture<Void> connected) {
        HttpRequest.BodyPublisher body = request.bodyPublisher().orElse(null);
        if (body == null || !"POST".equals(request.method())) {
            connected.complete(null);
            return request;
        }
        AtomicBoolean sent = new AtomicBoolean(false);
        HttpRequest.BodyPublisher once =
                new HttpRequest.BodyPublisher() {
                    @Override
                    public long contentLength() {
                        connected.complete(null);
                        return body.contentLength();
                    }

                    @Override
                    public void subscribe(Flow.Subscriber<? super ByteBuffer> subscriber) {
                        if (sent.compareAndSet(false, true)) {
                            body.subscribe(subscriber);
                        } else {
                            subscriber.onSubscribe(NO_SUBSCRIPTION);
                            subscriber.onError(
                                    new IOException(
                                            "the server closed the connection before it answered"));
                        }
                    }
                };
        return HttpRequest.newBuilder(request, (_, _) -> true).method("POST", once).build();
    }

    /** Runs {@code step} while the provider cannot be closed, unless it or the call has ended. */
    private <T> T whileOpen(CancellationToken cancel, Supplier<T> step) {
        sending.readLock().lock();
        try {
            cancel.throwIfCancelled();
            throwIfClosed();
            return step.get();
        } finally {
            sending.readLock().unlock();
        }
    }

    /**
     * {@code request} with the headers of the caller's trace context; one whose callback fails goes
     * out without them ({@code spec/v0.3.md} §6.7).
     */
    private HttpRequest traced(HttpRequest request) {
        TraceContextSource source = options.traceContext();
        if (source == null) {
            return request;
        }
        TraceContext context;
        try {
            context = source.traceContext();
        } catch (Throwable t) {
            rethrowIfFatal(t);
            return request;
        }
        return context == null ? request : TraceHeaders.add(request, context);
    }

    /**
     * Waits for the response head of a request that was sent, and for its connection at most the
     * connect timeout, a proxy's tunnel and TLS included ({@code spec/v0.3.md} §6.1). The JDK's own
     * connect timeout covers TCP and TLS, but not the tunnel.
     */
    private HttpResponse<RawByteStream> awaitHead(
            Sent sent,
            CancellationToken cancel,
            long stepTimeoutNanos,
            UpstreamTimeoutPhase timeoutPhase) {
        long startedNanos = System.nanoTime();
        CompletableFuture<HttpResponse<RawByteStream>> future = sent.response();
        AtomicBoolean aborted = new AtomicBoolean(false);
        future.whenComplete(
                (r, _) -> {
                    if (aborted.get() && r != null) {
                        r.body().cancel();
                    }
                });

        Runnable abortFuture = () -> abort(future, aborted);

        try (var _ = cancel.onCancel(abortFuture)) {
            cancel.throwIfCancelled();
            sent.connected()
                    .get(
                            Math.min(stepTimeoutNanos, options.connectTimeout().toNanos()),
                            TimeUnit.NANOSECONDS);
            long leftNanos = stepTimeoutNanos - (System.nanoTime() - startedNanos);
            HttpResponse<RawByteStream> resp = future.get(leftNanos, TimeUnit.NANOSECONDS);
            if (cancel.isCancelled()) {
                aborted.set(true);
                resp.body().cancel();
                throw new LlmProviderError.Cancelled().toException();
            }
            return resp;
        } catch (TimeoutException _) {
            abortFuture.run();
            if (cancel.isCancelled()) {
                throw new LlmProviderError.Cancelled().toException();
            }
            throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
        } catch (CancellationException _) {
            abortFuture.run();
            if (cancel.isCancelled()) {
                throw new LlmProviderError.Cancelled().toException();
            }
            throw new LlmProviderError.Http("HTTP request cancelled unexpectedly").toException();
        } catch (InterruptedException _) {
            abortFuture.run();
            Thread.currentThread().interrupt();
            throw new LlmProviderError.Cancelled().toException();
        } catch (ExecutionException ex) {
            abortFuture.run();
            Throwable cause = ex.getCause() == null ? ex : ex.getCause();
            throw ioError(cause, cancel, timeoutPhase).toException();
        } catch (RuntimeException | Error ex) {
            abortFuture.run();
            throw ex;
        }
    }

    /**
     * Aborts a request in flight: cancels it, and, when its response head has arrived already,
     * the body behind it.
     */
    private static void abort(
            CompletableFuture<HttpResponse<RawByteStream>> future, AtomicBoolean aborted) {
        aborted.set(true);
        future.cancel(true);
        if (future.isDone() && !future.isCancelled() && !future.isCompletedExceptionally()) {
            HttpResponse<RawByteStream> completed = future.join();
            if (completed != null) {
                completed.body().cancel();
            }
        }
    }

    /**
     * The error a request or a body read that failed with {@code failure} ends the call with:
     * {@code cancelled} when the call was cancelled, {@code upstream_timeout} for a timeout of the
     * HTTP client, else {@code http}.
     */
    private static LlmProviderError ioError(
            Throwable failure, CancellationToken cancel, UpstreamTimeoutPhase timeoutPhase) {
        if (cancel.isCancelled()) {
            return new LlmProviderError.Cancelled();
        }
        if (failure instanceof HttpTimeoutException) {
            return new LlmProviderError.UpstreamTimeout(timeoutPhase);
        }
        return new LlmProviderError.Http(
                failure.getMessage() == null
                        ? failure.getClass().getSimpleName()
                        : failure.getMessage());
    }

    /**
     * Reads a body whole, at most {@code maxBytes} of it, before {@code deadlineNanos}; with {@code
     * idle}, every piece of the body moves the deadline that far ahead.
     */
    private static byte[] drainStream(
            RawByteStream rawStream,
            CancellationToken cancel,
            long deadlineNanos,
            UpstreamTimeoutPhase timeoutPhase,
            int maxBytes,
            @Nullable Duration idle) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(1024);
        while (true) {
            cancel.throwIfCancelled();
            long remNanos = deadlineNanos - System.nanoTime();
            if (remNanos <= 0L) {
                throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
            }
            RawItem item = rawStream.poll(remNanos, cancel);
            if (item == null) {
                throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
            }
            switch (item) {
                case RawItem.Data(var bytes) -> {
                    if (idle != null) {
                        deadlineNanos = System.nanoTime() + idle.toNanos();
                    }
                    // Below maxBytes until now: the loop returns once the body reaches it.
                    out.write(bytes, 0, Math.min(bytes.length, maxBytes - out.size()));
                    if (out.size() >= maxBytes) {
                        return out.toByteArray();
                    }
                }
                case RawItem.Eof _ -> {
                    return out.toByteArray();
                }
                case RawItem.Cancelled _ -> throw new LlmProviderError.Cancelled().toException();
                case RawItem.Error(var t) -> throw ioError(t, cancel, timeoutPhase).toException();
            }
        }
    }

    /**
     * Reads a non-{@code 2xx} body, at most {@link #MAX_ERROR_BODY_BYTES} of it. The status has
     * already decided the error, so a body that breaks off or is not there before {@code
     * deadlineNanos} is what arrived of it; only a cancellation throws ({@code spec/v0.3.md} §6.1).
     */
    private static byte[] drainErrorBody(
            RawByteStream rawStream, CancellationToken cancel, long deadlineNanos) {
        ByteArrayOutputStream out = new ByteArrayOutputStream(1024);
        while (out.size() < MAX_ERROR_BODY_BYTES) {
            cancel.throwIfCancelled();
            long remNanos = deadlineNanos - System.nanoTime();
            RawItem item = remNanos <= 0L ? null : rawStream.poll(remNanos, cancel);
            if (item == null) {
                break;
            }
            switch (item) {
                case RawItem.Data(var bytes) ->
                        out.write(
                                bytes, 0, Math.min(bytes.length, MAX_ERROR_BODY_BYTES - out.size()));
                case RawItem.Cancelled _ -> throw new LlmProviderError.Cancelled().toException();
                case RawItem.Eof _, RawItem.Error _ -> {
                    cancel.throwIfCancelled();
                    return out.toByteArray();
                }
            }
        }
        return out.toByteArray();
    }

    private sealed interface RawItem
            permits RawItem.Data, RawItem.Eof, RawItem.Error, RawItem.Cancelled {
        Eof EOF = new Eof();
        Cancelled CANCELLED = new Cancelled();

        record Data(byte[] bytes) implements RawItem {}

        record Eof() implements RawItem {}

        record Error(Throwable error) implements RawItem {}

        record Cancelled() implements RawItem {}
    }

    /**
     * Backpressured raw wire-byte stream backed by a {@link HttpResponse.BodySubscriber}.
     * Delivers raw byte chunks as soon as they arrive on the wire so raw-byte {@code stream_idle}
     * timers reset on every chunk (including SSE keepalive comments).
     */
    public static final class RawByteStream {
        private final LinkedBlockingQueue<RawItem> queue = new LinkedBlockingQueue<>();
        private final AtomicBoolean cancelled = new AtomicBoolean(false);
        private volatile Flow.Subscription subscription;

        /** Creates an empty raw byte stream. */
        public RawByteStream() {
            // Starts with no subscription and an empty queue; onSubscribe gets the subscription.
        }

        static HttpResponse.BodyHandler<RawByteStream> bodyHandler() {
            return _ -> new RawByteSubscriber(new RawByteStream());
        }

        void onSubscribe(Flow.Subscription sub) {
            this.subscription = sub;
            if (cancelled.get()) {
                sub.cancel();
            } else {
                sub.request(1);
            }
        }

        void onNext(List<ByteBuffer> buffers) {
            if (cancelled.get()) {
                return;
            }
            int total = 0;
            for (ByteBuffer buf : buffers) {
                total += buf.remaining();
            }
            if (total == 0) {
                requestOne();
                return;
            }
            byte[] copy = new byte[total];
            int pos = 0;
            for (ByteBuffer buf : buffers) {
                int len = buf.remaining();
                buf.get(copy, pos, len);
                pos += len;
            }
            queue.add(new RawItem.Data(copy));
        }

        void onError(Throwable throwable) {
            queue.add(new RawItem.Error(throwable));
        }

        void onComplete() {
            queue.add(RawItem.EOF);
        }

        void requestOne() {
            Flow.Subscription sub = this.subscription;
            if (sub != null && !cancelled.get()) {
                sub.request(1);
            }
        }

        /** Cancels the underlying HTTP body subscription immediately. */
        public void cancel() {
            if (cancelled.compareAndSet(false, true)) {
                Flow.Subscription sub = this.subscription;
                if (sub != null) {
                    sub.cancel();
                }
                queue.add(RawItem.CANCELLED);
            }
        }

        RawItem poll(long timeoutNanos, CancellationToken cancel) {
            cancel.throwIfCancelled();
            try (var _ = cancel.onCancel(this::cancel)) {
                cancel.throwIfCancelled();
                RawItem item = queue.poll(timeoutNanos, TimeUnit.NANOSECONDS);
                if (cancel.isCancelled()) {
                    cancel();
                    throw new LlmProviderError.Cancelled().toException();
                }
                if (item instanceof RawItem.Data) {
                    requestOne();
                }
                return item;
            } catch (InterruptedException _) {
                Thread.currentThread().interrupt();
                cancel();
                throw new LlmProviderError.Cancelled().toException();
            }
        }

        private static final class RawByteSubscriber
                implements HttpResponse.BodySubscriber<RawByteStream> {
            private final RawByteStream stream;

            RawByteSubscriber(RawByteStream stream) {
                this.stream = stream;
            }

            @Override
            public CompletionStage<RawByteStream> getBody() {
                return CompletableFuture.completedFuture(stream);
            }

            @Override
            public void onSubscribe(Flow.Subscription subscription) {
                stream.onSubscribe(subscription);
            }

            @Override
            public void onNext(List<ByteBuffer> item) {
                stream.onNext(item);
            }

            @Override
            public void onError(Throwable throwable) {
                stream.onError(throwable);
            }

            @Override
            public void onComplete() {
                stream.onComplete();
            }
        }
    }

    /**
     * The consumer's side of a stream: pulls the raw body with {@code streamIdle} liveness, has
     * {@link StreamDecoder} turn it into chunks, and owns the attempt's permit, so the release
     * follows what the consumer saw: the end it read, the error it read (after the chunks before
     * it), or, when it closes the stream first, cancelled. The usage is that of the last chunk it
     * took, or all that the body stated once the consumer saw its end or its error. A read that
     * waits when another thread closes the stream fails as cancelled; one after it finds the end.
     * The call's secrets are closed once nothing is left to decode: at the end, at an error, or when
     * the consumer closes the stream. A stream that is garbage collected before that is closed then.
     *
     * @param <C> the chunks of the stream
     */
    private abstract static class DecodedStream<C> {
        private static final Cleaner CLEANER = Cleaner.create();

        private final RawByteStream rawStream;
        private final PermitGuard permit;
        private final SentSecrets secrets;
        private final Cleaner.Cleanable teardown;
        private final CancellationToken cancel;
        private final Duration idleTimeout;
        private final StreamDecoder<C> decoder;
        private final Deque<Stated<C>> pending = new ArrayDeque<>();
        /** The error the body ended the stream with, thrown once the chunks before it are out. */
        private @Nullable LlmProviderError failure;
        private boolean finished;
        private volatile boolean closed;

        DecodedStream(
                StreamHead head,
                List<C> initialChunks,
                CancellationToken cancel,
                Duration idleTimeout,
                StreamDecoder<C> decoder) {
            this.rawStream = head.rawStream();
            this.permit = head.permit();
            this.secrets = head.secrets();
            this.teardown = CLEANER.register(this, teardown(rawStream, permit, secrets));
            this.cancel = cancel;
            this.idleTimeout = idleTimeout;
            this.decoder = decoder;
            initialChunks.forEach(chunk -> pending.add(new Stated<>(chunk, null)));
        }

        /** Ends the call; it holds no reference to the stream, which would never be collected. */
        private static Runnable teardown(
                RawByteStream rawStream, PermitGuard permit, SentSecrets secrets) {
            return () -> {
                rawStream.cancel();
                permit.releaseCancelled();
                secrets.close();
            };
        }

        public Optional<C> next() {
            try {
                return take();
            } finally {
                Reference.reachabilityFence(this);
            }
        }

        private Optional<C> take() {
            boolean closedBefore = closed;
            while (true) {
                if (cancel.isCancelled()) {
                    close();
                    throw new LlmProviderError.Cancelled().toException();
                }
                if (closedBefore) {
                    return Optional.empty();
                }
                if (!pending.isEmpty()) {
                    Stated<C> next = pending.removeFirst();
                    permit.stated(next.usage());
                    return Optional.of(next.chunk());
                }
                if (failure != null) {
                    throw fail(failure);
                }
                if (finished) {
                    permit.stated(decoder.usage());
                    permit.release(null, null);
                    return Optional.empty();
                }

                RawItem item;
                try {
                    item = rawStream.poll(idleTimeout.toNanos(), cancel);
                } catch (LlmProviderException ex) {
                    close();
                    throw ex;
                }
                if (closed) {
                    // The answer was cut off, which is not its end.
                    throw new LlmProviderError.Cancelled().toException();
                }
                if (item == null) {
                    throw fail(new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.STREAM_IDLE));
                }
                read(item);
            }
        }

        /** Reads one item of the raw body: bytes to decode, its end, or how it failed. */
        private void read(RawItem item) {
            switch (item) {
                case RawItem.Data(var bytes) -> decode(out -> decoder.push(bytes, out));
                case RawItem.Eof _ -> {
                    decode(decoder::finish);
                    if (failure == null) {
                        finished = true;
                        secrets.close();
                    }
                }
                case RawItem.Cancelled _ -> {
                    close();
                    throw new LlmProviderError.Cancelled().toException();
                }
                case RawItem.Error(var t) ->
                        throw fail(
                                secrets.clean(
                                        ioError(t, cancel, UpstreamTimeoutPhase.STREAM_IDLE)));
            }
        }

        /** Queues the chunks one step of the decoder reads, and the error it ends with, if any. */
        private void decode(Consumer<List<Stated<C>>> step) {
            List<Stated<C>> out = new ArrayList<>();
            try {
                step.accept(out);
            } catch (LlmProviderException ex) {
                failure = secrets.clean(ex.error());
                secrets.close();
            }
            pending.addAll(out);
        }

        /**
         * Releases the permit with the stream's error, then tears the stream down; the caller throws
         * the returned exception, so a consumer that sees the error also sees the permit released.
         */
        private LlmProviderException fail(LlmProviderError error) {
            // What arrived but was not read when the call was cancelled does not count (spec §6.5).
            if (!(error instanceof LlmProviderError.Cancelled)) {
                permit.stated(decoder.usage());
            }
            permit.release(error, null);
            close();
            return error.toException();
        }

        public void close() {
            closed = true;
            teardown.clean();
        }
    }

    /** The chunks of {@code dispatchStream}, read from {@code text/event-stream}. */
    private static final class SseChunkStream extends DecodedStream<StreamingChunk>
            implements ChunkStream {
        SseChunkStream(
                StreamHead head,
                List<StreamingChunk> initialChunks,
                CancellationToken cancel,
                Duration idleTimeout,
                Translator translator) {
            super(head, initialChunks, cancel, idleTimeout, new SseDecoder(translator));
        }
    }

    /** The chunks of {@code generateSpeechStream}. */
    private static final class DecodedSpeechStream extends DecodedStream<SpeechChunk>
            implements SpeechStream {
        DecodedSpeechStream(
                StreamHead head,
                CancellationToken cancel,
                Duration idleTimeout,
                StreamDecoder<SpeechChunk> decoder) {
            super(head, List.of(), cancel, idleTimeout, decoder);
        }
    }

    /** Reads {@code text/event-stream}, each event through its translator. */
    private static final class SseDecoder implements StreamDecoder<StreamingChunk> {
        private final SseParser parser = new SseParser();
        private final Translator translator;

        SseDecoder(Translator translator) {
            this.translator = translator;
        }

        @Override
        public void push(byte[] bytes, List<Stated<StreamingChunk>> out) {
            List<SseEvent> events;
            try {
                events = parser.pushBytes(bytes);
            } catch (SseParseException ex) {
                throw ex.toProviderException();
            }
            translate(events, out);
        }

        @Override
        public void finish(List<Stated<StreamingChunk>> out) {
            List<SseEvent> events;
            try {
                events = parser.finish();
            } catch (SseParseException ex) {
                throw ex.toProviderException();
            }
            translate(events, out);
        }

        @Override
        public @Nullable TokenUsage usage() {
            return translator.usage();
        }

        private void translate(List<SseEvent> events, List<Stated<StreamingChunk>> out) {
            for (SseEvent ev : events) {
                List<StreamingChunk> chunks = translator.translate(ev);
                TokenUsage usage = translator.usage();
                chunks.forEach(chunk -> out.add(new Stated<>(chunk, usage)));
            }
        }
    }
}

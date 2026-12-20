package io.descoped.llm.client.internal.egress;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.egress.RetryContext;
import io.descoped.llm.client.egress.RetryDecision;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.internal.observer.CallObservation;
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
import java.net.Proxy;
import java.net.ProxySelector;
import java.net.SocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpConnectTimeoutException;
import java.net.http.HttpHeaders;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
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
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Supplier;
import org.jspecify.annotations.Nullable;

/**
 * Shared internal HTTP egress engine ({@code spec/v0.1.md} §6): configurable timeouts, no automatic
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
    private final ClientOptions options;
    private final String provider;
    private final ProviderKind kind;

    /**
     * Creates the egress of one provider: the retry policy and the limiter are told the profile's id
     * and kind.
     *
     * @param options client options
     * @param profile the provider's profile
     */
    public HttpEgress(ClientOptions options, ProviderProfile profile) {
        this.options = Objects.requireNonNull(options, "options");
        Objects.requireNonNull(profile, "profile");
        this.provider = profile.id();
        this.kind = profile.kind();
        this.client =
                HttpClient.newBuilder()
                        .connectTimeout(options.connectTimeout())
                        .followRedirects(HttpClient.Redirect.NEVER)
                        .proxy(new DirectForPlainHttp(ProxySelector.getDefault()))
                        .build();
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
     * Returns the configured {@link ClientOptions}.
     *
     * @return options
     */
    public ClientOptions options() {
        return options;
    }

    /**
     * Creates an {@link HttpRequest.Builder} with HTTP/1.1 pinned for {@code http://} loopback
     * endpoints (avoiding h2c upgrade headers) and default HTTP/2 negotiation for {@code https://}.
     *
     * @param uri target URI
     * @return configured request builder
     */
    public static HttpRequest.Builder newRequestBuilder(URI uri) {
        HttpRequest.Builder builder = HttpRequest.newBuilder(uri);
        if ("http".equalsIgnoreCase(uri.getScheme())) {
            builder.version(HttpClient.Version.HTTP_1_1);
        }
        return builder;
    }

    /**
     * The call an egress request belongs to: what the retry policy and the limiter are told. One
     * {@code listModels} call shares one spec, and so one clock, across its page requests.
     *
     * @param operation the provider method invoked
     * @param model the requested model, or {@code null} for {@code listModels}
     * @param startedNanos {@link System#nanoTime()} when the call started
     */
    public record CallSpec(Operation operation, @Nullable String model, long startedNanos) {
        /** Compact constructor checking the operation. */
        public CallSpec {
            Objects.requireNonNull(operation, "operation");
        }

        /**
         * A {@code dispatch} call.
         *
         * @param model the requested model
         * @return the call
         */
        public static CallSpec dispatch(String model) {
            return new CallSpec(Operation.DISPATCH, model, System.nanoTime());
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
         * @return the call
         */
        public static CallSpec embed(String model) {
            return new CallSpec(Operation.EMBED, model, System.nanoTime());
        }

        /**
         * A {@code transcribe} call.
         *
         * @param model the requested model
         * @return the call
         */
        public static CallSpec transcribe(String model) {
            return new CallSpec(Operation.TRANSCRIBE, model, System.nanoTime());
        }

        /**
         * A {@code generate_image} call.
         *
         * @param model the requested model
         * @return the call
         */
        public static CallSpec generateImage(String model) {
            return new CallSpec(Operation.GENERATE_IMAGE, model, System.nanoTime());
        }

        /**
         * A {@code generate_speech} call.
         *
         * @param model the requested model
         * @return the call
         */
        public static CallSpec generateSpeech(String model) {
            return new CallSpec(Operation.GENERATE_SPEECH, model, System.nanoTime());
        }

        /** The most bytes a {@code 2xx} body of this call may have (spec section 6.1). */
        int bodyLimit() {
            return switch (operation) {
                case DISPATCH, DISPATCH_STREAM, LIST_MODELS, TRANSCRIBE -> MAX_RESPONSE_BODY_BYTES;
                case EMBED, GENERATE_IMAGE, GENERATE_SPEECH -> MAX_DATA_RESPONSE_BODY_BYTES;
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
     */
    public record ErrorResponse(
            int status,
            HttpHeaders headers,
            byte[] body,
            @Nullable Duration retryAfter,
            ProviderKind kind) {}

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
     * A streaming response whose {@code 2xx} head arrived, with the permit its stream releases.
     *
     * @param rawStream the open raw wire-byte stream
     * @param permit the attempt's permit
     */
    public record StreamHead(RawByteStream rawStream, PermitGuard permit) {}

    /**
     * Runs a unary request through the attempt loop ({@code spec/v0.1.md} §6.2.1) within one {@code
     * unaryDeadline}, waits and admissions included, then reads and parses the {@code 2xx} body.
     * The permit is released after the parse, with the result's usage, or with the error.
     *
     * @param <T> the parsed result
     * @param cancel cooperative cancellation token
     * @param call the call the request belongs to
     * @param requestFactory invoked on every attempt to build the outbound request
     * @param classify turns a non-{@code 2xx} response into the call's error
     * @param parse turns the {@code 2xx} body into the result, throwing {@link
     *     LlmProviderException} on a malformed body
     * @param usage the result's token usage reported to the limiter, or {@code null}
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
     * @param usage the result's token usage reported to the limiter, or {@code null}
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
        Bounds bounds =
                new Bounds(
                        System.nanoTime() + options.unaryDeadline().toNanos(),
                        UpstreamTimeoutPhase.REQUEST_DEADLINE);
        Head head = attempts(cancel, call, bounds, requestFactory, classify);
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
                            limit + 1);
            if (body.length > limit) {
                throw new LlmProviderError.Parse(
                                "response body exceeds " + limit + " bytes")
                        .toException();
            }
            T value =
                    parse.apply(
                            head.response().headers().firstValue("content-type").orElse(null),
                            body);
            permit.release(null, null, usage.apply(value));
            return value;
        } catch (LlmProviderException ex) {
            permit.release(ex.error(), null, null);
            throw ex;
        } finally {
            permit.releaseCancelled();
            rawStream.cancel();
        }
    }

    /**
     * Runs a streaming request through the attempt loop ({@code spec/v0.1.md} §6.2.1), each attempt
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
        Bounds bounds = new Bounds(null, UpstreamTimeoutPhase.AWAITING_RESPONSE);
        // Stream idle is measured on raw wire bytes, so the body must not be content-encoded.
        Head head =
                attempts(
                        cancel,
                        call,
                        bounds,
                        () ->
                                HttpRequest.newBuilder(requestFactory.get(), (name, value) -> true)
                                        .setHeader("Accept-Encoding", "identity")
                                        .build(),
                        classify);
        HttpResponse<RawByteStream> resp = head.response();
        // A server that ignores identity would feed compressed bytes to the SSE parser: refuse.
        if (resp.headers().allValues("content-encoding").stream()
                .flatMap(value -> java.util.Arrays.stream(value.split(",")))
                .map(String::trim)
                .anyMatch(token -> !token.isEmpty() && !token.equalsIgnoreCase("identity"))) {
            LlmProviderError error =
                    new LlmProviderError.Parse(
                            "streaming response is content-encoded although identity was requested");
            head.permit().release(error, null, null);
            resp.body().cancel();
            throw error.toException();
        }
        return new StreamHead(resp.body(), head.permit());
    }

    /**
     * Creates a pull-based {@link ChunkStream} driving the bounded {@link SseParser} with raw-byte
     * {@code streamIdle} liveness, cancel-biased polling, and prompt teardown on {@code close()}.
     * The head's permit is released when the stream ends (with the latest {@code message_delta}
     * usage), fails (before the error is thrown), or is closed early (as cancelled).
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
            Function<SseEvent, List<StreamingChunk>> translator) {
        Objects.requireNonNull(head, "head");
        Objects.requireNonNull(initialChunks, "initialChunks");
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(translator, "translator");
        return new SseChunkStream(
                head.rawStream(),
                head.permit(),
                initialChunks,
                cancel,
                options.streamIdle(),
                translator);
    }

    /**
     * Generic non-2xx HTTP status classification after provider-specific checks ({@code
     * spec/v0.1.md} §2.6, §6.2.4): {@code 429} is {@code rate_limited} with the adapter-neutral
     * reason of {@link RetryPolicy#rateLimitReason} and the delay hint rounded up to whole seconds.
     *
     * @param response the non-2xx response
     * @param message diagnostic message
     * @return classified provider error
     */
    public static LlmProviderError classifyGenericStatus(ErrorResponse response, String message) {
        int status = response.status();
        if (status == 429) {
            Duration hint = response.retryAfter();
            return new LlmProviderError.RateLimited(
                    RetryPolicy.rateLimitReason(response.kind(), response.body()),
                    hint == null ? null : ceilSeconds(hint));
        }
        if (status >= 500 && status <= 599) {
            return new LlmProviderError.Transient(status, message);
        }
        return new LlmProviderError.Status(status, message);
    }

    /** A delay hint rounded up to whole seconds, as {@code rate_limited.retry_after_seconds} carries it. */
    private static long ceilSeconds(Duration hint) {
        long ms;
        try {
            ms = hint.toMillis();
        } catch (ArithmeticException overflow) {
            ms = Long.MAX_VALUE;
        }
        return Math.ceilDiv(ms, 1000L);
    }

    @Override
    public void close() {
        client.shutdownNow();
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
            Duration duration) {}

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
     * The attempt loop ({@code spec/v0.1.md} §6.2.1): admit, send, classify, release, decide.
     * Returns the first response with a {@code 2xx} head and its still-held permit, or throws the
     * call's error.
     */
    private Head attempts(
            CancellationToken cancel,
            CallSpec call,
            Bounds bounds,
            Supplier<HttpRequest> requestFactory,
            ErrorClassifier classify) {
        CallObservation observation =
                CallObservation.CURRENT.isBound() ? CallObservation.CURRENT.get() : null;
        int attempt = 0;
        while (true) {
            attempt++;
            cancel.throwIfCancelled();
            Admitted admitted = admit(cancel, call, bounds);
            PermitGuard permit = admitted.permit();
            boolean handedOff = false;
            try {
                long stepTimeoutNanos;
                HttpRequest request;
                try {
                    stepTimeoutNanos = remainingNanos(bounds);
                    // Built only once admitted: a provider closed while the call waited fails here
                    // and sends nothing.
                    request = requestFactory.get();
                } catch (LlmProviderException ex) {
                    permit.release(ex.error(), null, null);
                    throw ex;
                }
                InFlightAttempt inFlight = new InFlightAttempt(observation, admitted.queued());
                try {
                    Failure failure;
                    try {
                        HttpResponse<RawByteStream> resp =
                                sendOnce(request, cancel, stepTimeoutNanos, bounds.phase());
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
                    permit.release(failure.error(), failure.retryAfter(), null);
                    RetryDecision decision = decide(call, attempt, failure);
                    switch (decision) {
                        case null -> throw invalidDecision(inFlight, failure);
                        case RetryDecision.Stop _ -> {
                            inFlight.report(
                                    failure.status(), failure.headers(), failure.duration(), null);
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
     * Reads a non-{@code 2xx} response's bounded error body and classifies it. The delay hint is the
     * headers', else, for a {@code 429}, the body's ({@code spec/v0.1.md} §6.2.4); it reaches the
     * error, the retry policy and the limiter alike.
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
        long bodyDeadline =
                deadline != null ? deadline : System.nanoTime() + options.awaitingResponse().toNanos();
        LlmProviderError error;
        try {
            byte[] body =
                    drainStream(
                            resp.body(), cancel, bodyDeadline, bounds.phase(), MAX_ERROR_BODY_BYTES);
            // A header hint wins; a 429's body may give one (spec §6.2.4).
            if (retryAfter == null && status == 429) {
                retryAfter = RetryPolicy.bodyDelayHint(kind, body, Instant.now()).orElse(null);
            }
            error = classify.classify(new ErrorResponse(status, headers, body, retryAfter, kind));
        } catch (LlmProviderException ex) {
            error = ex.error();
        } finally {
            resp.body().cancel();
        }
        return new Failure(error, status, headers, retryAfter, duration);
    }

    /**
     * Reports a failed attempt whose policy decision is neither {@code Stop} nor a valid {@code
     * Retry}, and returns the {@code internal} error that ends the call ({@code spec/v0.1.md}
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
     * Calls the retry policy for a failure retryable in kind: never for a cancellation or a refused
     * redirect. A policy fault counts as {@code Stop}; a {@code null} decision is returned as is, for
     * the caller to end the call as {@code internal} ({@code spec/v0.1.md} §6.2.2).
     */
    private @Nullable RetryDecision decide(CallSpec call, int attempt, Failure failure) {
        Integer status = failure.status();
        boolean redirect = status != null && status >= 300 && status < 400;
        if (redirect || failure.error() instanceof LlmProviderError.Cancelled) {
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
     * ignored ({@code spec/v0.1.md} §6.2.2).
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
     * Sleeps a retry's delay, cancellably. A wait that would outlast a unary call's deadline ends at
     * the deadline as {@code upstream_timeout}.
     */
    private void waitRetry(CancellationToken cancel, Bounds bounds, Duration delay) {
        if (delay.isZero()) {
            return;
        }
        if (bounds.deadlineNanos() != null) {
            cancel.throwIfCancelled();
            long remaining = remainingNanos(bounds);
            if (delay.toNanos() >= remaining) {
                cancel.sleepCancellable(Duration.ofNanos(remaining));
                throw bounds.timeout();
            }
        }
        cancel.sleepCancellable(delay);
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
                                    } catch (InterruptedException ignored) {
                                        // The admission ended first.
                                    }
                                });
        try (CancellationToken.Registration _ = cancel.onCancel(bounded::cancel)) {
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
            permit = limiter.acquire(info, cancel);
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
     * the attempt ends another way first, without a status ({@code spec/v0.1.md} §6.5).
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
     * An admitted attempt's permit ({@code spec/v0.1.md} §6.2.5). It is released exactly once:
     * explicitly with the attempt's outcome, or, when the attempt ends another way first, as
     * cancelled. A fault inside {@link Permit#release} is contained.
     */
    public static final class PermitGuard {
        private static final PermitGuard NONE = new PermitGuard(null);

        private final AtomicReference<@Nullable Permit> permit;
        private volatile @Nullable Integer httpStatus;
        private volatile Map<String, String> safeHeaders = Map.of();

        private PermitGuard(@Nullable Permit permit) {
            this.permit = new AtomicReference<>(permit);
        }

        /**
         * The guard of an attempt made without a limiter: every release is a no-op.
         *
         * @return the shared empty guard
         */
        public static PermitGuard none() {
            return NONE;
        }

        /** The attempt's response head arrived. */
        void head(int status, HttpHeaders headers) {
            if (permit.get() != null) {
                httpStatus = status;
                safeHeaders = SafeHeaders.capture(headers.map());
            }
        }

        /** Releases the permit with the attempt's outcome, once; later calls are no-ops. */
        void release(
                @Nullable LlmProviderError error,
                @Nullable Duration retryAfter,
                @Nullable TokenUsage usage) {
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
            release(new LlmProviderError.Cancelled(), null, null);
        }
    }

    private HttpResponse<RawByteStream> sendOnce(
            HttpRequest request,
            CancellationToken cancel,
            long stepTimeoutNanos,
            UpstreamTimeoutPhase timeoutPhase) {
        cancel.throwIfCancelled();
        CompletableFuture<HttpResponse<RawByteStream>> future =
                client.sendAsync(request, RawByteStream.bodyHandler());
        AtomicBoolean aborted = new AtomicBoolean(false);
        future.whenComplete(
                (r, _) -> {
                    if (aborted.get() && r != null) {
                        r.body().cancel();
                    }
                });

        Runnable abortFuture =
                () -> {
                    aborted.set(true);
                    future.cancel(true);
                    if (future.isDone()
                            && !future.isCancelled()
                            && !future.isCompletedExceptionally()) {
                        HttpResponse<RawByteStream> completed = future.join();
                        if (completed != null) {
                            completed.body().cancel();
                        }
                    }
                };

        try (CancellationToken.Registration _ = cancel.onCancel(abortFuture)) {
            cancel.throwIfCancelled();
            HttpResponse<RawByteStream> resp = future.get(stepTimeoutNanos, TimeUnit.NANOSECONDS);
            if (cancel.isCancelled()) {
                aborted.set(true);
                resp.body().cancel();
                throw new LlmProviderError.Cancelled().toException();
            }
            return resp;
        } catch (LlmProviderException ex) {
            abortFuture.run();
            throw ex;
        } catch (TimeoutException ex) {
            abortFuture.run();
            if (cancel.isCancelled()) {
                throw new LlmProviderError.Cancelled().toException();
            }
            throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
        } catch (CancellationException ex) {
            abortFuture.run();
            if (cancel.isCancelled()) {
                throw new LlmProviderError.Cancelled().toException();
            }
            throw new LlmProviderError.Http("HTTP request cancelled unexpectedly").toException();
        } catch (InterruptedException ex) {
            abortFuture.run();
            Thread.currentThread().interrupt();
            throw new LlmProviderError.Cancelled().toException();
        } catch (ExecutionException ex) {
            abortFuture.run();
            if (cancel.isCancelled()) {
                throw new LlmProviderError.Cancelled().toException();
            }
            Throwable cause = ex.getCause() == null ? ex : ex.getCause();
            if (cause instanceof HttpConnectTimeoutException
                    || cause instanceof HttpTimeoutException) {
                throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
            }
            String detail =
                    cause.getMessage() == null
                            ? cause.getClass().getSimpleName()
                            : cause.getMessage();
            throw new LlmProviderError.Http(detail).toException();
        } catch (RuntimeException | Error ex) {
            abortFuture.run();
            throw ex;
        }
    }

    private static byte[] drainStream(
            RawByteStream rawStream,
            CancellationToken cancel,
            long deadlineNanos,
            UpstreamTimeoutPhase timeoutPhase,
            int maxBytes) {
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
                    int remaining = maxBytes - out.size();
                    if (remaining <= 0) {
                        return out.toByteArray();
                    }
                    int take = Math.min(bytes.length, remaining);
                    out.write(bytes, 0, take);
                    if (out.size() >= maxBytes) {
                        return out.toByteArray();
                    }
                }
                case RawItem.Eof _ -> {
                    return out.toByteArray();
                }
                case RawItem.Cancelled _ -> throw new LlmProviderError.Cancelled().toException();
                case RawItem.Error(var t) -> {
                    if (cancel.isCancelled()) {
                        throw new LlmProviderError.Cancelled().toException();
                    }
                    if (t instanceof HttpTimeoutException) {
                        throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
                    }
                    String detail =
                            t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage();
                    throw new LlmProviderError.Http(detail).toException();
                }
            }
        }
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
        public RawByteStream() {}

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
            queue.offer(new RawItem.Data(copy));
        }

        void onError(Throwable throwable) {
            queue.offer(new RawItem.Error(throwable));
        }

        void onComplete() {
            queue.offer(RawItem.EOF);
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
                queue.offer(RawItem.CANCELLED);
            }
        }

        RawItem poll(long timeoutNanos, CancellationToken cancel) {
            cancel.throwIfCancelled();
            try (CancellationToken.Registration _ = cancel.onCancel(this::cancel)) {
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
            } catch (InterruptedException ex) {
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

    private static final class SseChunkStream implements ChunkStream {
        private final RawByteStream rawStream;
        private final PermitGuard permit;
        private final CancellationToken cancel;
        private final Duration idleTimeout;
        private final Function<SseEvent, List<StreamingChunk>> translator;
        private final SseParser parser = new SseParser();
        private final Deque<StreamingChunk> pending = new ArrayDeque<>();
        /** The latest {@code message_delta} usage, reported to the limiter when the stream ends. */
        private TokenUsage usage = TokenUsage.ZERO;
        /** The error an event ended the stream with, thrown once the chunks before it are out. */
        private @Nullable LlmProviderError failure;
        private boolean finished;

        SseChunkStream(
                RawByteStream rawStream,
                PermitGuard permit,
                List<StreamingChunk> initialChunks,
                CancellationToken cancel,
                Duration idleTimeout,
                Function<SseEvent, List<StreamingChunk>> translator) {
            this.rawStream = rawStream;
            this.permit = permit;
            this.cancel = cancel;
            this.idleTimeout = idleTimeout;
            this.translator = translator;
            this.pending.addAll(initialChunks);
        }

        @Override
        public Optional<StreamingChunk> next() {
            while (true) {
                if (cancel.isCancelled()) {
                    close();
                    throw new LlmProviderError.Cancelled().toException();
                }
                if (!pending.isEmpty()) {
                    return Optional.of(pending.removeFirst());
                }
                if (failure != null) {
                    throw fail(failure);
                }
                if (finished) {
                    return Optional.empty();
                }

                RawItem item = rawStream.poll(idleTimeout.toNanos(), cancel);
                if (item == null) {
                    throw fail(new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.STREAM_IDLE));
                }
                switch (item) {
                    case RawItem.Data(var bytes) -> {
                        List<SseEvent> events;
                        try {
                            events = parser.pushBytes(bytes);
                        } catch (SseParseException ex) {
                            throw fail(ex.toProviderException().error());
                        }
                        translateEvents(events);
                    }
                    case RawItem.Eof _ -> {
                        List<SseEvent> events;
                        try {
                            events = parser.finish();
                        } catch (SseParseException ex) {
                            throw fail(ex.toProviderException().error());
                        }
                        translateEvents(events);
                        if (failure == null) {
                            finished = true;
                            permit.release(null, null, usage);
                        }
                    }
                    case RawItem.Cancelled _ -> {
                        close();
                        throw new LlmProviderError.Cancelled().toException();
                    }
                    case RawItem.Error(var t) -> {
                        if (cancel.isCancelled()) {
                            close();
                            throw new LlmProviderError.Cancelled().toException();
                        }
                        if (t instanceof HttpTimeoutException) {
                            throw fail(
                                    new LlmProviderError.UpstreamTimeout(
                                            UpstreamTimeoutPhase.STREAM_IDLE));
                        }
                        String detail =
                                t.getMessage() == null
                                        ? t.getClass().getSimpleName()
                                        : t.getMessage();
                        throw fail(new LlmProviderError.Http(detail));
                    }
                }
            }
        }

        private void translateEvents(List<SseEvent> events) {
            for (SseEvent ev : events) {
                List<StreamingChunk> chunks;
                try {
                    chunks = translator.apply(ev);
                } catch (LlmProviderException ex) {
                    failure = ex.error();
                    return;
                }
                for (StreamingChunk chunk : chunks) {
                    if (chunk instanceof StreamingChunk.MessageDelta(_, var delta)
                            && delta != null) {
                        usage = delta;
                    }
                    pending.addLast(chunk);
                }
            }
        }

        /**
         * Releases the permit with the stream's error, then tears the stream down; the caller throws
         * the returned exception, so a consumer that sees the error also sees the permit released.
         */
        private LlmProviderException fail(LlmProviderError error) {
            permit.release(error, null, null);
            close();
            return error.toException();
        }

        @Override
        public void close() {
            finished = true;
            failure = null;
            pending.clear();
            rawStream.cancel();
            permit.releaseCancelled();
        }
    }
}

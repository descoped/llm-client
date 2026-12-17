package io.descoped.llm.client.internal.egress;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.internal.observer.CallObservation;
import io.descoped.llm.client.observer.RetrySource;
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
import java.util.function.Function;
import java.util.function.Supplier;
import org.jspecify.annotations.Nullable;

/**
 * Shared internal HTTP egress engine implementing configurable timeouts, no automatic redirects,
 * bounded {@code 429}-only {@code RateLimitRetry}, cancel-biased waiting, capped error-body reads,
 * and raw-byte {@code stream_idle} SSE streaming ({@code spec/v0.1.md} §6).
 */
public final class HttpEgress implements AutoCloseable {
    /** Maximum error body bytes read on non-2xx streaming responses (1 MiB). */
    public static final int MAX_ERROR_BODY_BYTES = 1_048_576;

    /** Largest unary response body that is buffered (spec section 6.1); a larger one fails as parse. */
    public static final int MAX_RESPONSE_BODY_BYTES = 33_554_432;

    private final HttpClient client;
    private final ClientOptions options;

    /**
     * Creates a new HTTP egress engine with the given {@link ClientOptions}.
     *
     * @param options client options
     */
    public HttpEgress(ClientOptions options) {
        this.options = Objects.requireNonNull(options, "options");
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
     * Unary HTTP response tuple.
     *
     * @param status HTTP status code
     * @param headers response headers
     * @param body full response body bytes
     */
    public record UnaryResponse(int status, HttpHeaders headers, byte[] body) {}

    /**
     * Streaming HTTP response handle providing headers and a raw wire-byte stream.
     *
     * @param status HTTP status code
     * @param headers response headers
     * @param rawStream raw wire-byte stream
     */
    public record StreamResponse(int status, HttpHeaders headers, RawByteStream rawStream) {}

    /**
     * Executes a unary HTTP request with bounded {@code 429}-only retries, total
     * {@code unaryDeadline}, and cancel-biased waiting.
     *
     * @param cancel cooperative cancellation token
     * @param requestFactory supplier invoked on every attempt to build the outbound request
     * @return completed unary response
     */
    public UnaryResponse sendUnaryWithRetry(
            CancellationToken cancel, Supplier<HttpRequest> requestFactory) {
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(requestFactory, "requestFactory");

        long deadlineNanos = System.nanoTime() + options.unaryDeadline().toNanos();
        HttpResponse<RawByteStream> resp =
                retry429(
                        cancel,
                        deadlineNanos,
                        UpstreamTimeoutPhase.REQUEST_DEADLINE,
                        requestFactory);

        int status = resp.statusCode();
        boolean success = status >= 200 && status < 300;
        HttpHeaders headers = resp.headers();
        RawByteStream rawStream = resp.body();
        try {
            long remNanos = deadlineNanos - System.nanoTime();
            if (remNanos <= 0L) {
                rawStream.cancel();
                throw new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.REQUEST_DEADLINE)
                        .toException();
            }
            byte[] body =
                    drainStream(
                            rawStream,
                            cancel,
                            deadlineNanos,
                            UpstreamTimeoutPhase.REQUEST_DEADLINE,
                            success ? MAX_RESPONSE_BODY_BYTES + 1 : MAX_ERROR_BODY_BYTES);
            if (success && body.length > MAX_RESPONSE_BODY_BYTES) {
                throw new LlmProviderError.Parse(
                                "response body exceeds " + MAX_RESPONSE_BODY_BYTES + " bytes")
                        .toException();
            }
            return new UnaryResponse(status, headers, body);
        } finally {
            rawStream.cancel();
        }
    }

    /**
     * Executes a streaming HTTP request with bounded {@code 429}-only retries,
     * {@code awaitingResponse} header timeout, and cancel-biased waiting.
     *
     * @param cancel cooperative cancellation token
     * @param requestFactory supplier invoked on every attempt to build the outbound request
     * @return open streaming response positioned right after headers
     */
    public StreamResponse sendStreamWithRetry(
            CancellationToken cancel, Supplier<HttpRequest> requestFactory) {
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(requestFactory, "requestFactory");

        // Stream idle is measured on raw wire bytes, so the body must not be content-encoded.
        HttpResponse<RawByteStream> resp =
                retry429(
                        cancel,
                        null,
                        UpstreamTimeoutPhase.AWAITING_RESPONSE,
                        () ->
                                HttpRequest.newBuilder(requestFactory.get(), (name, value) -> true)
                                        .setHeader("Accept-Encoding", "identity")
                                        .build());
        // A server that ignores identity would feed compressed bytes to the SSE parser: refuse.
        if (resp.statusCode() >= 200
                && resp.statusCode() < 300
                && resp.headers().allValues("content-encoding").stream()
                        .flatMap(value -> java.util.Arrays.stream(value.split(",")))
                        .map(String::trim)
                        .anyMatch(token -> !token.isEmpty() && !token.equalsIgnoreCase("identity"))) {
            resp.body().cancel();
            throw new LlmProviderError.Parse(
                            "streaming response is content-encoded although identity was requested")
                    .toException();
        }
        return new StreamResponse(resp.statusCode(), resp.headers(), resp.body());
    }

    /**
     * Reads a non-2xx streaming error body bounded by {@code cancel}, {@code awaitingResponse},
     * and {@link #MAX_ERROR_BODY_BYTES}.
     *
     * @param rawStream response raw byte stream
     * @param cancel cooperative cancellation token
     * @return error body bytes (at most 1 MiB)
     */
    public byte[] readErrorBody(RawByteStream rawStream, CancellationToken cancel) {
        Objects.requireNonNull(rawStream, "rawStream");
        Objects.requireNonNull(cancel, "cancel");
        long deadlineNanos = System.nanoTime() + options.awaitingResponse().toNanos();
        try {
            return drainStream(
                    rawStream,
                    cancel,
                    deadlineNanos,
                    UpstreamTimeoutPhase.AWAITING_RESPONSE,
                    MAX_ERROR_BODY_BYTES);
        } finally {
            rawStream.cancel();
        }
    }

    /**
     * Creates a pull-based {@link ChunkStream} driving the bounded {@link SseParser} with raw-byte
     * {@code streamIdle} liveness, cancel-biased polling, and prompt teardown on {@code close()}.
     *
     * @param rawStream open raw wire-byte stream
     * @param initialChunks initial chunks emitted before wire frames (e.g. requested model ID)
     * @param cancel cooperative cancellation token
     * @param translator SSE-to-chunk translator
     * @return closeable chunk stream
     */
    public ChunkStream openSseStream(
            RawByteStream rawStream,
            List<StreamingChunk> initialChunks,
            CancellationToken cancel,
            Function<SseEvent, List<StreamingChunk>> translator) {
        Objects.requireNonNull(rawStream, "rawStream");
        Objects.requireNonNull(initialChunks, "initialChunks");
        Objects.requireNonNull(cancel, "cancel");
        Objects.requireNonNull(translator, "translator");
        return new SseChunkStream(
                rawStream, initialChunks, cancel, options.streamIdle(), translator);
    }

    /**
     * Generic non-2xx HTTP status classification after provider-specific checks
     * ({@code spec/v0.1.md} §2.6, §6.3).
     *
     * @param status HTTP status code
     * @param headers response headers
     * @param message diagnostic message
     * @param maxRetryAfter maximum Retry-After cap
     * @return classified provider error
     */
    public static LlmProviderError classifyGenericStatus(
            int status, HttpHeaders headers, String message, Duration maxRetryAfter) {
        if (status == 429) {
            Long retryAfterSeconds =
                    headers.firstValue("retry-after")
                            .flatMap(
                                    v ->
                                            RetryPolicy.parseRetryAfter(
                                                    v, Instant.now(), maxRetryAfter))
                            .map(Duration::toSeconds)
                            .orElse(null);
            return new LlmProviderError.RateLimited(retryAfterSeconds);
        }
        if (status >= 500 && status <= 599) {
            return new LlmProviderError.Transient(status, status + ": " + message);
        }
        return new LlmProviderError.Status(status, message);
    }

    @Override
    public void close() {
        client.shutdownNow();
    }

    private HttpResponse<RawByteStream> retry429(
            CancellationToken cancel,
            Long overallDeadlineNanos,
            UpstreamTimeoutPhase timeoutPhase,
            Supplier<HttpRequest> requestFactory) {
        int attempt = 0;
        while (true) {
            cancel.throwIfCancelled();

            long stepTimeoutNanos;
            if (overallDeadlineNanos != null) {
                stepTimeoutNanos = overallDeadlineNanos - System.nanoTime();
                if (stepTimeoutNanos <= 0L) {
                    throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
                }
            } else {
                stepTimeoutNanos = options.awaitingResponse().toNanos();
            }

            HttpRequest request = requestFactory.get();
            CallObservation observation =
                    CallObservation.CURRENT.isBound() ? CallObservation.CURRENT.get() : null;
            long sentNanos = System.nanoTime();
            HttpResponse<RawByteStream> resp;
            try {
                resp = sendOnce(request, cancel, stepTimeoutNanos, timeoutPhase);
            } catch (RuntimeException | Error ex) {
                if (observation != null) {
                    observation.attemptEnd(null, Map.of(), sentNanos, null, null);
                }
                throw ex;
            }

            if (resp.statusCode() != 429 || attempt >= options.maxRateLimitRetries()) {
                if (observation != null) {
                    observation.attemptEnd(
                            resp.statusCode(),
                            SafeHeaders.capture(resp.headers().map()),
                            sentNanos,
                            null,
                            null);
                }
                return resp;
            }

            // Discard 429 body stream promptly before sleeping and retrying.
            resp.body().cancel();

            int currentAttempt = attempt;
            Optional<Duration> retryAfter =
                    resp.headers()
                            .firstValue("retry-after")
                            .flatMap(
                                    v ->
                                            RetryPolicy.parseRetryAfter(
                                                    v, Instant.now(), options.maxRetryAfter()));
            Duration delay =
                    retryAfter.orElseGet(
                            () ->
                                    RetryPolicy.exponentialBackoff(
                                            currentAttempt,
                                            options.retryBackoffBase(),
                                            options.retryBackoffCeiling()));
            if (observation != null) {
                observation.attemptEnd(
                        resp.statusCode(),
                        SafeHeaders.capture(resp.headers().map()),
                        sentNanos,
                        delay,
                        retryAfter.isPresent() ? RetrySource.RETRY_AFTER : RetrySource.BACKOFF);
            }
            attempt++;

            if (!delay.isZero() && !delay.isNegative()) {
                if (overallDeadlineNanos != null) {
                    long remNanos = overallDeadlineNanos - System.nanoTime();
                    if (remNanos <= 0L) {
                        throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
                    }
                    if (delay.toNanos() >= remNanos) {
                        cancel.sleepCancellable(Duration.ofNanos(remNanos));
                        throw new LlmProviderError.UpstreamTimeout(timeoutPhase).toException();
                    }
                }
                cancel.sleepCancellable(delay);
            }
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
        private final CancellationToken cancel;
        private final Duration idleTimeout;
        private final Function<SseEvent, List<StreamingChunk>> translator;
        private final SseParser parser = new SseParser();
        private final Deque<StreamingChunk> pending = new ArrayDeque<>();
        private boolean finished;

        SseChunkStream(
                RawByteStream rawStream,
                List<StreamingChunk> initialChunks,
                CancellationToken cancel,
                Duration idleTimeout,
                Function<SseEvent, List<StreamingChunk>> translator) {
            this.rawStream = rawStream;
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
                if (finished) {
                    return Optional.empty();
                }

                RawItem item = rawStream.poll(idleTimeout.toNanos(), cancel);
                if (item == null) {
                    close();
                    throw new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.STREAM_IDLE)
                            .toException();
                }
                switch (item) {
                    case RawItem.Data(var bytes) -> {
                        List<SseEvent> events;
                        try {
                            events = parser.pushBytes(bytes);
                        } catch (SseParseException ex) {
                            close();
                            throw ex.toProviderException();
                        }
                        translateEvents(events);
                    }
                    case RawItem.Eof _ -> {
                        finished = true;
                        List<SseEvent> events;
                        try {
                            events = parser.finish();
                        } catch (SseParseException ex) {
                            close();
                            throw ex.toProviderException();
                        }
                        translateEvents(events);
                    }
                    case RawItem.Cancelled _ -> {
                        close();
                        throw new LlmProviderError.Cancelled().toException();
                    }
                    case RawItem.Error(var t) -> {
                        close();
                        if (cancel.isCancelled()) {
                            throw new LlmProviderError.Cancelled().toException();
                        }
                        if (t instanceof HttpTimeoutException) {
                            throw new LlmProviderError.UpstreamTimeout(
                                            UpstreamTimeoutPhase.STREAM_IDLE)
                                    .toException();
                        }
                        String detail =
                                t.getMessage() == null
                                        ? t.getClass().getSimpleName()
                                        : t.getMessage();
                        throw new LlmProviderError.Http(detail).toException();
                    }
                }
            }
        }

        private void translateEvents(List<SseEvent> events) {
            for (SseEvent ev : events) {
                try {
                    pending.addAll(translator.apply(ev));
                } catch (LlmProviderException ex) {
                    close();
                    throw ex;
                }
            }
        }

        @Override
        public void close() {
            finished = true;
            pending.clear();
            rawStream.cancel();
        }
    }
}

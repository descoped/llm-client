package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.egress.RateLimitRetry;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.egress.RetryBudgetParams;
import io.descoped.llm.client.egress.RetryContext;
import io.descoped.llm.client.egress.RetryDecision;
import io.descoped.llm.client.egress.RetryParams;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.limiter.AimdCore;
import io.descoped.llm.client.limiter.AimdLimiter;
import io.descoped.llm.client.limiter.AimdParams;
import io.descoped.llm.client.limiter.AimdSnapshot;
import io.descoped.llm.client.limiter.AttemptOutcome;
import io.descoped.llm.client.limiter.CallInfo;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.limiter.Permit;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.CallOutcome;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.observer.Operation;
import io.descoped.llm.client.observer.RetrySource;
import io.descoped.llm.client.streaming.ChunkStream;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

/**
 * The retry policy and limiter paths the TCK does not reach (spec section 6.2): containment of a
 * throwing policy or limiter, a missing or invalid decision, transport-error retries, the unary deadline over an
 * admission, and {@link AimdLimiter}'s queue on real threads, cancellation and interrupts included.
 */
final class RetryLimiterTest {

    private static final class Attempts implements LlmObserver {
        final List<AttemptEndEvent> events = new CopyOnWriteArrayList<>();

        @Override
        public void onAttemptEnd(AttemptEndEvent event) {
            events.add(event);
        }
    }

    private record Observed(LlmProviderError error, List<AttemptEndEvent> attempts) {}

    @Test
    void aCallOfAnObserverIsNoAttemptOfTheCallItReports() {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("p", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:1")
                                .build());
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
        AtomicInteger attempts = new AtomicInteger();
        try (Provider inner = LlmProviders.create(profile, null, ClientOptions.DEFAULTS)) {
            Chat own = inner.chat().orElseThrow();
            LlmObserver calling =
                    new LlmObserver() {
                        @Override
                        public void onAttemptEnd(AttemptEndEvent event) {
                            if (attempts.incrementAndGet() == 1) {
                                own.dispatch(request, CancellationToken.none());
                            }
                        }
                    };
            ClientOptions options = ClientOptions.builder().observer(calling).build();
            try (Provider provider = LlmProviders.create(profile, null, options)) {
                Chat chat = provider.chat().orElseThrow();
                CancellationToken none = CancellationToken.none();
                assertThrows(LlmProviderException.class, () -> chat.dispatch(request, none));
            }
        }
        assertEquals(1, attempts.get());
    }

    @Test
    void aCallOfALimiterIsNoAttemptOfTheCallItAdmits() {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("inner", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:1")
                                .build());
        try (Provider inner = LlmProviders.create(profile, null, ClientOptions.DEFAULTS)) {
            Chat chat = inner.chat().orElseThrow();
            LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
            Limiter calling =
                    (info, cancel) -> {
                        assertThrows(
                                LlmProviderException.class, () -> chat.dispatch(request, cancel));
                        return outcome -> {};
                    };
            assertEquals(
                    1, dispatchObserved(ClientOptions.builder().limiter(calling)).attempts().size());
        }
    }

    /** Dispatches to a provider whose every attempt fails as a transport error: nothing listens on port 1. */
    private static Observed dispatchObserved(ClientOptions.Builder options) {
        Attempts observer = new Attempts();
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("loopback", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:1")
                                .build());
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
        CancellationToken cancel = CancellationToken.create();
        try (Provider provider =
                LlmProviders.create(profile, null, options.observer(observer).build())) {
            Chat chat = provider.chat().orElseThrow();
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request, cancel));
            return new Observed(ex.error(), List.copyOf(observer.events));
        }
    }

    private static CallInfo call(String model) {
        return new CallInfo(Operation.DISPATCH, "p", ProviderKind.OPENAI, model);
    }

    private static AimdLimiter onePlace(Duration maxQueueWait) {
        return new AimdLimiter(
                AimdParams.builder().initialLimit(1).minLimit(1).maxQueueWait(maxQueueWait).build());
    }

    private static void awaitWaiting(AimdLimiter limiter, int waiting) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        while (limiter.snapshot(call("m")).waiting() != waiting) {
            assertTrue(System.nanoTime() < deadline, "the waiter never queued");
            Thread.sleep(5);
        }
    }

    @Test
    void closingAStreamEndsAWaitingReadAsCancelledAndTheCallAsAbandoned() throws Exception {
        List<CallOutcome> outcomes = new CopyOnWriteArrayList<>();
        LlmObserver observer =
                new LlmObserver() {
                    @Override
                    public void onCallEnd(CallEndEvent event) {
                        outcomes.add(event.outcome());
                    }
                };
        String head =
                """
                HTTP/1.1 200 OK\r
                content-type: text/event-stream\r
                connection: close\r
                \r
                data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}

                """;
        try (ServerSocket listener = new ServerSocket(0, 2, InetAddress.getLoopbackAddress());
                ExecutorService threads = Executors.newCachedThreadPool()) {
            Future<?> served =
                    threads.submit(
                            () -> {
                                try (Socket socket = listener.accept()) {
                                    readRequest(socket.getInputStream());
                                    socket.getOutputStream().write(head.getBytes(StandardCharsets.UTF_8));
                                    // Silent until the client closes the connection.
                                    return socket.getInputStream().read();
                                }
                            });
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("loopback", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl("http://127.0.0.1:" + listener.getLocalPort())
                                    .build());
            LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
            try (Provider provider =
                    LlmProviders.create(profile, null, ClientOptions.builder().observer(observer).build())) {
                ChunkStream stream = provider.chat().orElseThrow().dispatchStream(request);
                CompletableFuture<Thread> reading = new CompletableFuture<>();
                Future<?> reader =
                        threads.submit(
                                () -> {
                                    reading.complete(Thread.currentThread());
                                    while (stream.next().isPresent()) {
                                        // Reads until the stream ends.
                                    }
                                });
                RepeatedSecretTest.awaitRead(reading.get(5, TimeUnit.SECONDS));
                stream.close();
                ExecutionException ex =
                        assertThrows(ExecutionException.class, () -> reader.get(5, TimeUnit.SECONDS));
                LlmProviderException failure =
                        assertInstanceOf(LlmProviderException.class, ex.getCause());
                assertEquals("cancelled", failure.error().kind());
                assertTrue(stream.next().isEmpty());
                assertEquals(List.of(CallOutcome.ABANDONED), outcomes);
            }
            served.get(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void aReadThatStartsWhileTheStreamClosesLeavesTheCallAbandoned() throws Exception {
        List<CallOutcome> outcomes = new CopyOnWriteArrayList<>();
        LlmObserver observer =
                new LlmObserver() {
                    @Override
                    public void onCallEnd(CallEndEvent event) {
                        outcomes.add(event.outcome());
                    }
                };
        CountDownLatch closing = new CountDownLatch(1);
        CountDownLatch read = new CountDownLatch(1);
        // Holds the close open until the other thread has read.
        Limiter limiter =
                (info, cancel) ->
                        outcome -> {
                            closing.countDown();
                            try {
                                read.await(5, TimeUnit.SECONDS);
                            } catch (InterruptedException _) {
                                Thread.currentThread().interrupt();
                            }
                        };
        String head =
                """
                HTTP/1.1 200 OK\r
                content-type: text/event-stream\r
                connection: close\r
                \r
                data: {"model":"m","choices":[{"index":0,"delta":{"content":"a"}}]}

                """;
        try (ServerSocket listener = new ServerSocket(0, 2, InetAddress.getLoopbackAddress());
                ExecutorService threads = Executors.newCachedThreadPool()) {
            Future<?> served =
                    threads.submit(
                            () -> {
                                try (Socket socket = listener.accept()) {
                                    readRequest(socket.getInputStream());
                                    socket.getOutputStream().write(head.getBytes(StandardCharsets.UTF_8));
                                    return socket.getInputStream().read();
                                }
                            });
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("loopback", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl("http://127.0.0.1:" + listener.getLocalPort())
                                    .build());
            LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
            ClientOptions options = ClientOptions.builder().observer(observer).limiter(limiter).build();
            try (Provider provider = LlmProviders.create(profile, null, options)) {
                ChunkStream stream = provider.chat().orElseThrow().dispatchStream(request);
                Future<?> closed = threads.submit(stream::close);
                assertTrue(closing.await(5, TimeUnit.SECONDS));
                assertTrue(stream.next().isEmpty());
                read.countDown();
                closed.get(5, TimeUnit.SECONDS);
                assertEquals(List.of(CallOutcome.ABANDONED), outcomes);
            }
            served.get(5, TimeUnit.SECONDS);
        }
    }

    @Test
    void theObserverSeesTheCallersThreadLocals() throws Exception {
        ThreadLocal<String> requestId = new ThreadLocal<>();
        List<String> seen = new CopyOnWriteArrayList<>();
        LlmObserver observer =
                new LlmObserver() {
                    @Override
                    public void onAttemptEnd(AttemptEndEvent event) {
                        seen.add(String.valueOf(requestId.get()));
                    }

                    @Override
                    public void onCallEnd(CallEndEvent event) {
                        seen.add(String.valueOf(requestId.get()));
                    }
                };
        String limited =
                """
                HTTP/1.1 429 Too Many Requests\r
                retry-after-ms: 1\r
                content-length: 0\r
                connection: close\r
                \r
                """;
        String streamed =
                """
                HTTP/1.1 200 OK\r
                content-type: text/event-stream\r
                connection: close\r
                \r
                data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}

                data: [DONE]

                """;
        try (ServerSocket listener = new ServerSocket(0, 2, InetAddress.getLoopbackAddress());
                ExecutorService server = Executors.newSingleThreadExecutor()) {
            Future<?> served =
                    server.submit(
                            () -> {
                                answerRaw(listener, limited.getBytes(StandardCharsets.UTF_8));
                                answerRaw(listener, streamed.getBytes(StandardCharsets.UTF_8));
                                return null;
                            });
            requestId.set("req-7");
            try (Provider provider =
                            LlmProviders.openaiCompatible(
                                    "http://127.0.0.1:" + listener.getLocalPort(),
                                    ClientOptions.builder().observer(observer).build());
                    var stream =
                            provider.chat().orElseThrow().dispatchStream(
                                    LlmRequest.builder("m", List.of(Message.user("ping")), 16)
                                            .build())) {
                stream.collect(_ -> {});
            }
            served.get(5, TimeUnit.SECONDS);
        }
        assertEquals(List.of("req-7", "req-7", "req-7"), seen);
    }

    @Test
    void aThrowingPolicyStopsWithTheAttemptsError() {
        RetryPolicy throwing =
                _ -> {
                    throw new IllegalStateException("policy fails");
                };
        Observed observed = dispatchObserved(ClientOptions.builder().retryPolicy(throwing));
        assertInstanceOf(LlmProviderError.Http.class, observed.error());
        assertEquals(1, observed.attempts().size());
        assertNull(observed.attempts().getFirst().retry());
    }

    @Test
    void noDecisionEndsAsInternalNotAsAStop() {
        Observed observed = dispatchObserved(ClientOptions.builder().retryPolicy(_ -> null));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertEquals(1, observed.attempts().size());
        assertNull(observed.attempts().getFirst().retry());
    }

    @Test
    void aRetryWithoutASourceEndsAsInternal() {
        Observed observed =
                dispatchObserved(
                        ClientOptions.builder()
                                .retryPolicy(_ -> RetryDecision.retry(Duration.ZERO, null)));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertEquals(1, observed.attempts().size());
        assertNull(observed.attempts().getFirst().retry());
    }

    @Test
    void aRetryWithoutADelayEndsAsInternal() {
        Observed observed =
                dispatchObserved(
                        ClientOptions.builder()
                                .retryPolicy(_ -> RetryDecision.retry(null, RetrySource.BACKOFF)));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertEquals(1, observed.attempts().size());
    }

    @Test
    void aDelayThatIsNotWholeMillisecondsEndsAsInternal() {
        Observed observed =
                dispatchObserved(
                        ClientOptions.builder()
                                .retryPolicy(
                                        _ ->
                                                RetryDecision.retry(
                                                        Duration.ofNanos(1_500_000),
                                                        RetrySource.BACKOFF)));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertEquals(1, observed.attempts().size());
    }

    @Test
    void aNegativeDelayEndsAsInternal() {
        Observed observed =
                dispatchObserved(
                        ClientOptions.builder()
                                .retryPolicy(
                                        _ ->
                                                RetryDecision.retry(
                                                        Duration.ofMillis(-1),
                                                        RetrySource.BACKOFF)));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertEquals(1, observed.attempts().size());
    }

    @Test
    void resilientRetryRetriesATransportErrorBeforeAnyHead() {
        ResilientRetry policy =
                new ResilientRetry(
                        RetryParams.builder()
                                .maxRetries(2)
                                .backoffBase(Duration.ZERO)
                                .backoffCeiling(Duration.ZERO)
                                .build(),
                        Duration.ofSeconds(120),
                        RetryBudgetParams.DEFAULTS);
        Observed observed = dispatchObserved(ClientOptions.builder().retryPolicy(policy));
        assertInstanceOf(LlmProviderError.Http.class, observed.error());
        assertEquals(3, observed.attempts().size());
        assertNotNull(observed.attempts().get(0).retry());
        assertNotNull(observed.attempts().get(1).retry());
        assertNull(observed.attempts().get(2).retry());
    }

    @Test
    void theRetryBudgetIsSharedByEveryCallAndNeverOverspent() throws Exception {
        ResilientRetry policy =
                new ResilientRetry(
                        RetryParams.builder()
                                .backoffBase(Duration.ZERO)
                                .backoffCeiling(Duration.ZERO)
                                .build(),
                        ResilientRetry.DEFAULT_MAX_ELAPSED,
                        new RetryBudgetParams(50, 5, 1));
        RetryContext context =
                new RetryContext(
                        Operation.DISPATCH,
                        "p",
                        ProviderKind.GEMINI,
                        "m",
                        1,
                        Duration.ZERO,
                        new LlmProviderError.Transient(503, ""),
                        null);
        int threads = 8;
        int decisionsEach = 20;
        try (ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor()) {
            List<Future<Integer>> retried = new java.util.ArrayList<>();
            for (int t = 0; t < threads; t++) {
                retried.add(
                        pool.submit(
                                () -> {
                                    int n = 0;
                                    for (int i = 0; i < decisionsEach; i++) {
                                        if (policy.decide(context) instanceof RetryDecision.Retry) {
                                            n++;
                                        }
                                    }
                                    return n;
                                }));
            }
            int total = 0;
            for (Future<Integer> f : retried) {
                total += f.get(5, TimeUnit.SECONDS);
            }
            assertEquals(10, total);
        }
        assertEquals(0, policy.budgetTokens());
        for (int i = 0; i < 100; i++) {
            policy.onSuccess(call("m"));
        }
        assertEquals(50, policy.budgetTokens());
    }

    /** A fault inside {@code onSuccess} is contained and ignored: the call succeeds (spec section 6.2.2). */
    @Test
    void aThrowingOnSuccessIsIgnored() throws Exception {
        byte[] body =
                """
                {"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}"""
                        .getBytes(StandardCharsets.UTF_8);
        RetryPolicy throwing =
                new RetryPolicy() {
                    @Override
                    public RetryDecision decide(RetryContext context) {
                        return RetryDecision.stop();
                    }

                    @Override
                    public void onSuccess(CallInfo info) {
                        throw new IllegalStateException("onSuccess fails");
                    }
                };
        try (ServerSocket listener = new ServerSocket(0, 1, InetAddress.getLoopbackAddress());
                ExecutorService executor = Executors.newVirtualThreadPerTaskExecutor()) {
            Future<?> served =
                    executor.submit(
                            () -> {
                                answerOnce(listener, body);
                                return null;
                            });
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "loopback", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl("http://127.0.0.1:" + listener.getLocalPort())
                                    .build());
            try (Provider provider =
                    LlmProviders.create(
                            profile, null, ClientOptions.builder().retryPolicy(throwing).build())) {
                assertEquals(
                        "pong",
                        provider.chat().orElseThrow().dispatch(
                                        LlmRequest.builder("m", List.of(Message.user("ping")), 16)
                                                .build(),
                                        CancellationToken.create())
                                .text());
            }
            served.get(5, TimeUnit.SECONDS);
        }
    }

    /** Reads one request, its body included, and answers it with {@code 200} and {@code body}. */
    private static void answerOnce(ServerSocket listener, byte[] body) throws Exception {
        var answer = new ByteArrayOutputStream();
        answer.writeBytes(
                ("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\n"
                                    + "content-length: "
                                    + body.length
                                    + "\r\n\r\n")
                            .getBytes(StandardCharsets.US_ASCII));
        answer.writeBytes(body);
        answerRaw(listener, answer.toByteArray());
    }

    private static void readRequest(InputStream in) throws Exception {
        StringBuilder head = new StringBuilder();
        while (head.indexOf("\r\n\r\n") < 0) {
            int b = in.read();
            assertTrue(b >= 0, "the request ended early");
            head.append((char) b);
        }
        int length =
                head.toString()
                        .lines()
                        .filter(l -> l.regionMatches(true, 0, "content-length:", 0, 15))
                        .mapToInt(l -> Integer.parseInt(l.substring(15).trim()))
                        .findFirst()
                        .orElseThrow();
        assertEquals(length, in.readNBytes(length).length);
    }

    private static void answerRaw(ServerSocket listener, byte[] answer) throws Exception {
        try (Socket conn = listener.accept()) {
            readRequest(conn.getInputStream());
            OutputStream out = conn.getOutputStream();
            out.write(answer);
            out.flush();
        }
    }

    /** A pause set while an attempt waits admits it when the pause ends (spec section 6.2.6). */
    @Test
    void aWaitingAttemptIsAdmittedWhenALaterPauseEnds() throws Exception {
        AimdLimiter limiter = onePlace(Duration.ofSeconds(3));
        Permit held = limiter.acquire(call("m"), CancellationToken.create());
        try (ExecutorService executor = Executors.newVirtualThreadPerTaskExecutor()) {
            Future<Permit> waiter =
                    executor.submit(() -> limiter.acquire(call("m"), CancellationToken.create()));
            awaitWaiting(limiter, 1);
            long started = System.nanoTime();
            held.release(
                    AttemptOutcome.of(
                            429,
                            new LlmProviderError.RateLimited(RateLimitReason.RATE, 1L),
                            Duration.ofMillis(200)));
            waiter.get(5, TimeUnit.SECONDS);
            long waitedMs = (System.nanoTime() - started) / 1_000_000L;
            assertTrue(waitedMs >= 190 && waitedMs < 1_500, "waited " + waitedMs + " ms");
        }
    }

    @Test
    void theDefaultLimiterStartsAtMaxLimit() {
        assertEquals(64.0, new AimdLimiter().snapshot(call("m")).limit());
    }

    @Test
    void aLimiterRefusalEndsTheCallWithoutAnAttempt() {
        Limiter refusing =
                (_, _) -> {
                    throw new LlmProviderError.RateLimited(RateLimitReason.LIMITER, 2L)
                            .toException();
                };
        Observed observed = dispatchObserved(ClientOptions.builder().limiter(refusing));
        assertEquals(
                new LlmProviderError.RateLimited(RateLimitReason.LIMITER, 2L), observed.error());
        assertTrue(observed.attempts().isEmpty());
    }

    @Test
    void aThrowingLimiterEndsTheCallAsInternal() {
        Limiter throwing =
                (_, _) -> {
                    throw new IllegalStateException("limiter fails");
                };
        Observed observed = dispatchObserved(ClientOptions.builder().limiter(throwing));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertTrue(observed.attempts().isEmpty());
    }

    @Test
    void aLimiterWithoutAPermitEndsTheCallAsInternal() {
        Observed observed = dispatchObserved(ClientOptions.builder().limiter((_, _) -> null));
        assertInstanceOf(LlmProviderError.Internal.class, observed.error());
        assertTrue(observed.attempts().isEmpty());
    }

    @Test
    void aThrowingReleaseIsContained() {
        Limiter limiter =
                (_, _) ->
                        _ -> {
                            throw new IllegalStateException("release fails");
                        };
        Observed observed = dispatchObserved(ClientOptions.builder().limiter(limiter));
        assertInstanceOf(LlmProviderError.Http.class, observed.error());
        assertEquals(1, observed.attempts().size());
    }

    @Test
    void anAdmittedAttemptReportsItsQueueTimeAndReleasesItsPlace() {
        AimdLimiter limiter = new AimdLimiter();
        Observed observed = dispatchObserved(ClientOptions.builder().limiter(limiter));
        assertInstanceOf(LlmProviderError.Http.class, observed.error());
        assertEquals(1, observed.attempts().size());
        assertNotNull(observed.attempts().getFirst().queuedMs());
        assertEquals(0, limiter.snapshot(call("m")).inFlight());
    }

    @Test
    void theUnaryDeadlineBoundsTheAdmission() {
        AimdLimiter limiter = onePlace(Duration.ofSeconds(60));
        Permit held =
                limiter.acquire(
                        new CallInfo(
                                Operation.DISPATCH, "loopback", ProviderKind.OPENAI_COMPATIBLE, "m"),
                        CancellationToken.none());
        Observed observed =
                dispatchObserved(
                        ClientOptions.builder()
                                .limiter(limiter)
                                .unaryDeadline(Duration.ofMillis(100)));
        assertEquals(
                new LlmProviderError.UpstreamTimeout(UpstreamTimeoutPhase.REQUEST_DEADLINE),
                observed.error());
        assertTrue(observed.attempts().isEmpty());
        held.release(AttemptOutcome.of(200, null, null));
        AimdSnapshot snapshot =
                limiter.snapshot(
                        new CallInfo(
                                Operation.DISPATCH,
                                "loopback",
                                ProviderKind.OPENAI_COMPATIBLE,
                                "m"));
        assertEquals(0, snapshot.inFlight());
        assertEquals(0, snapshot.waiting());
    }

    @Test
    void aWaitingAttemptIsAdmittedWhenAPlaceIsReleased() throws Exception {
        AimdLimiter limiter = onePlace(Duration.ofSeconds(5));
        Permit first = limiter.acquire(call("m"), CancellationToken.none());
        try (ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor()) {
            Future<Permit> waiter =
                    pool.submit(() -> limiter.acquire(call("m"), CancellationToken.none()));
            awaitWaiting(limiter, 1);
            first.release(AttemptOutcome.of(200, null, null));
            Permit second = waiter.get(5, TimeUnit.SECONDS);
            assertEquals(1, limiter.snapshot(call("m")).inFlight());
            second.release(AttemptOutcome.of(200, null, null));
        }
        assertEquals(0, limiter.snapshot(call("m")).inFlight());
    }

    @Test
    void aWaitingAttemptIsRefusedAfterMaxQueueWait() {
        AimdLimiter limiter = onePlace(Duration.ofMillis(50));
        CallInfo info = call("m");
        CancellationToken none = CancellationToken.none();
        limiter.acquire(info, none);
        LlmProviderException ex =
                assertThrows(LlmProviderException.class, () -> limiter.acquire(info, none));
        assertEquals(new LlmProviderError.RateLimited(RateLimitReason.LIMITER, null), ex.error());
        assertEquals(0, limiter.snapshot(call("m")).waiting());
    }

    @Test
    void aCancelledOrInterruptedWaiterLeavesTheQueue() throws Exception {
        AimdLimiter limiter = onePlace(Duration.ofSeconds(5));
        Permit held = limiter.acquire(call("m"), CancellationToken.none());
        try (ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor()) {
            CancellationToken waitingCancel = CancellationToken.create();
            Future<Permit> cancelled =
                    pool.submit(() -> limiter.acquire(call("m"), waitingCancel));
            awaitWaiting(limiter, 1);
            waitingCancel.cancel();
            assertCancelled(cancelled);
            assertEquals(0, limiter.snapshot(call("m")).waiting());

            // Interrupting the waiting thread (Java's native cancellation) withdraws it too.
            Future<Permit> interrupted =
                    pool.submit(() -> limiter.acquire(call("m"), CancellationToken.none()));
            awaitWaiting(limiter, 1);
            interrupted.cancel(true);
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
            while (limiter.snapshot(call("m")).waiting() != 0) {
                assertTrue(System.nanoTime() < deadline, "the interrupted waiter stayed queued");
                Thread.sleep(5);
            }
        }
        held.release(AttemptOutcome.of(200, null, null));
        AimdSnapshot snapshot = limiter.snapshot(call("m"));
        assertEquals(0, snapshot.inFlight());
        assertEquals(0, snapshot.waiting());
    }

    private static void assertCancelled(Future<Permit> future) {
        ExecutionException ex =
                assertThrows(ExecutionException.class, () -> future.get(5, TimeUnit.SECONDS));
        LlmProviderException cause = assertInstanceOf(LlmProviderException.class, ex.getCause());
        assertInstanceOf(LlmProviderError.Cancelled.class, cause.error());
    }

    /** What the shared cases leave out of the HTTP-date rule, the same rows in every language. */
    @Test
    void anHttpDateIsReadByItsDateAndStrictly() {
        Instant now = Instant.ofEpochSecond(784111770);
        for (String date :
                List.of(
                        "Mon, 06 Nov 1994 08:49:37 GMT",
                        "Sunday, 06-Nov-94 08:49:37 GMT",
                        "Sun Nov  6 08:49:37 1994")) {
            assertEquals(
                    Optional.of(Duration.ofSeconds(7)),
                    RetryPolicy.parseDelayHint(Map.of("Retry-After", List.of(date)), now),
                    date);
        }
        for (String date :
                List.of(
                        "Thu, 31 Nov 1994 08:49:37 GMT",
                        "Mon, 29 Feb 2100 08:49:37 GMT",
                        "Sun, 00 Nov 1994 08:49:37 GMT",
                        "Sun, 06 Nov 1994 24:00:00 GMT",
                        "Sun, 06 Nov 1994 08:60:37 GMT",
                        "Sun, 06 Nov 1994 08:49:61 GMT",
                        "Mon, 06 Nov 1899 08:49:37 GMT",
                        "sun, 06 Nov 1994 08:49:37 GMT",
                        "Sun, 06 nov 1994 08:49:37 GMT",
                        "Sun, 06 Nov 1994 08:49:37 gmt",
                        "Sun, 06 Nov 1994 08:49:37.5 GMT",
                        "Sunday, 06 Nov 1994 08:49:37 GMT",
                        "Sun, 06-Nov-94 08:49:37 GMT",
                        "Sun Nov 6 08:49:37 1994")) {
            assertEquals(
                    Optional.empty(),
                    RetryPolicy.parseDelayHint(Map.of("Retry-After", List.of(date)), now),
                    date);
        }
    }

    /** {@code call_id} counts the calls of one provider from 1; a second one starts at 1 again (spec §6.5). */
    @Test
    void callIdsCountFromOneForEachProvider() {
        Attempts observer = new Attempts();
        ClientOptions options = ClientOptions.builder().observer(observer).build();
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
        CancellationToken none = CancellationToken.none();
        for (int i = 0; i < 2; i++) {
            try (Provider provider = LlmProviders.openaiCompatible("http://127.0.0.1:1", options)) {
                Chat chat = provider.chat().orElseThrow();
                assertThrows(LlmProviderException.class, () -> chat.dispatch(request, none));
                assertThrows(LlmProviderException.class, () -> chat.dispatch(request, none));
            }
        }
        assertEquals(List.of(1L, 2L, 1L, 2L), observer.events.stream().map(AttemptEndEvent::callId).toList());
    }

    /** The tokens of a retry that never runs, the call being cancelled in its wait, stay taken (spec §6.2.3). */
    @Test
    void aCancelledRetryKeepsTheTokensItTook() {
        Duration hour = Duration.ofHours(1);
        ResilientRetry policy =
                new ResilientRetry(
                        RetryParams.builder().backoffBase(hour).backoffCeiling(hour).build(),
                        Duration.ofHours(10),
                        new RetryBudgetParams(10, 4, 1));
        ClientOptions options =
                ClientOptions.builder().retryPolicy(policy).unaryDeadline(Duration.ofHours(10)).build();
        LlmRequest request = LlmRequest.builder("m", List.of(Message.user("ping")), 16).build();
        CancellationToken cancel = CancellationToken.create();
        Thread.ofVirtual()
                .start(
                        () -> {
                            while (policy.budgetTokens() == 10) {
                                Thread.onSpinWait();
                                Thread.yield();
                            }
                            cancel.cancel();
                        });
        try (Provider provider = LlmProviders.openaiCompatible("http://127.0.0.1:1", options)) {
            Chat chat = provider.chat().orElseThrow();
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request, cancel));
            assertInstanceOf(LlmProviderError.Cancelled.class, ex.error());
        }
        assertEquals(6, policy.budgetTokens());
    }

    /** A listener registered while another thread cancels runs once, whichever comes first: a wait ends on it. */
    @Test
    void aListenerRegisteredDuringACancelRunsOnce() throws Exception {
        int rounds = 200_000;
        CancellationToken[] tokens = new CancellationToken[rounds];
        for (int i = 0; i < rounds; i++) {
            tokens[i] = CancellationToken.create();
        }
        AtomicInteger round = new AtomicInteger(-1);
        Thread canceller =
                Thread.ofPlatform()
                        .start(
                                () -> {
                                    for (int i = 0; i < rounds; i++) {
                                        while (round.get() < i) {
                                            Thread.onSpinWait();
                                        }
                                        tokens[i].cancel();
                                    }
                                });
        AtomicInteger[] runs = new AtomicInteger[rounds];
        for (int i = 0; i < rounds; i++) {
            AtomicInteger ran = new AtomicInteger();
            round.set(i);
            tokens[i].onCancel(ran::incrementAndGet);
            runs[i] = ran;
        }
        canceller.join();
        assertEquals(0, Arrays.stream(runs).filter(ran -> ran.get() != 1).count());
    }

    @Test
    void theParametersOfAPolicyAndALimiterAreReadBack() {
        RetryParams shared =
                RetryParams.builder()
                        .maxRetries(2)
                        .backoffBase(Duration.ofMillis(100))
                        .backoffCeiling(Duration.ofSeconds(1))
                        .maxRetryAfter(Duration.ofSeconds(30))
                        .random(() -> 0.25)
                        .build();
        assertEquals(shared, new RateLimitRetry(shared).params());
        RetryBudgetParams budget = new RetryBudgetParams(50, 10, 2);
        ResilientRetry resilient = new ResilientRetry(shared, Duration.ofSeconds(20), budget);
        assertEquals(shared, resilient.params());
        assertEquals(Duration.ofSeconds(20), resilient.maxElapsed());
        assertEquals(budget, resilient.budget());
        AimdParams aimd = AimdParams.builder().initialLimit(3).build();
        assertEquals(aimd, new AimdCore(aimd).params());
        assertEquals(aimd, new AimdLimiter(aimd).params());
    }

    @Test
    void aRetrySourceIsReadFromItsWireValue() {
        for (RetrySource source : RetrySource.values()) {
            assertEquals(source, RetrySource.fromWireValue(source.wireValue()));
        }
        assertThrows(IllegalArgumentException.class, () -> RetrySource.fromWireValue("jitter"));
    }
}

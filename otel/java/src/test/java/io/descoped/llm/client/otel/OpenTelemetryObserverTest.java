package io.descoped.llm.client.otel;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.DecisionRequest;
import io.descoped.llm.client.DecisionState;
import io.descoped.llm.client.LlmProviders;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.Question;
import io.descoped.llm.client.observer.LlmObserver;
import io.opentelemetry.api.OpenTelemetry;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.api.trace.Span;
import io.opentelemetry.sdk.OpenTelemetrySdk;
import io.opentelemetry.sdk.metrics.SdkMeterProvider;
import io.opentelemetry.sdk.metrics.data.HistogramPointData;
import io.opentelemetry.sdk.metrics.data.MetricData;
import io.opentelemetry.sdk.testing.exporter.InMemoryMetricReader;
import io.opentelemetry.sdk.testing.exporter.InMemorySpanExporter;
import io.opentelemetry.sdk.trace.SdkTracerProvider;
import io.opentelemetry.sdk.trace.data.SpanData;
import io.opentelemetry.sdk.trace.export.SimpleSpanProcessor;
import java.io.File;
import java.io.InputStream;
import java.lang.reflect.InvocationTargetException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** The observer on a real provider with the OpenTelemetry SDK: what the events alone do not show. */
class OpenTelemetryObserverTest {

    private static final String RATE_LIMITED =
            """
            HTTP/1.1 429 Too Many Requests\r
            retry-after-ms: 20\r
            content-length: 0\r
            connection: close\r
            \r
            """;
    private static final String STREAMED =
            """
            HTTP/1.1 200 OK\r
            content-type: text/event-stream\r
            connection: close\r
            \r
            data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],\
            "usage":{"prompt_tokens":7,"completion_tokens":3}}

            data: [DONE]

            """;

    /**
     * The server blocks on a thread of its own: the JDK's HTTP client completes a response on the common pool, which has
     * one worker on two processors.
     */
    private static String streamAfterA429(LlmObserver observer) throws Exception {
        try (ServerSocket server = new ServerSocket(0, 2, InetAddress.getLoopbackAddress())) {
            CompletableFuture<Void> served =
                    CompletableFuture.runAsync(
                            () -> {
                                for (String answer : List.of(RATE_LIMITED, STREAMED)) {
                                    answer(server, answer);
                                }
                            },
                            Thread::startVirtualThread);
            ClientOptions options = ClientOptions.builder().observer(observer).build();
            String url = "http://127.0.0.1:" + server.getLocalPort();
            try (Provider provider = LlmProviders.openaiCompatible(url, options)) {
                LlmRequest request =
                        LlmRequest.builder("m", List.of(Message.user("a secret prompt")), 16)
                                .build();
                String text =
                        provider.chat()
                                .orElseThrow()
                                .dispatchStream(request, CancellationToken.create())
                                .collect()
                                .text();
                served.get(10, TimeUnit.SECONDS);
                return text;
            }
        }
    }

    private static void answer(ServerSocket server, String answer) {
        try (Socket socket = server.accept()) {
            InputStream in = socket.getInputStream();
            StringBuilder head = new StringBuilder();
            while (head.indexOf("\r\n\r\n") < 0) {
                head.append((char) in.read());
            }
            String length = head.toString().toLowerCase().split("content-length: ")[1];
            in.readNBytes(Integer.parseInt(length.substring(0, length.indexOf('\r'))));
            socket.getOutputStream().write(answer.getBytes(StandardCharsets.UTF_8));
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    @Test
    void theSpanIsAChildOfTheCallersAndCoversTheRetry() throws Exception {
        InMemorySpanExporter exporter = InMemorySpanExporter.create();
        InMemoryMetricReader reader = InMemoryMetricReader.create();
        try (OpenTelemetrySdk sdk =
                OpenTelemetrySdk.builder()
                        .setTracerProvider(
                                SdkTracerProvider.builder()
                                        .addSpanProcessor(SimpleSpanProcessor.create(exporter))
                                        .build())
                        .setMeterProvider(
                                SdkMeterProvider.builder().registerMetricReader(reader).build())
                        .build()) {
            Span parent = sdk.getTracer("app").spanBuilder("handle request").startSpan();
            try (var _ = parent.makeCurrent()) {
                assertEquals("hi", streamAfterA429(new OpenTelemetryObserver(sdk)));
            }

            List<SpanData> spans = exporter.getFinishedSpanItems();
            assertEquals(1, spans.size());
            SpanData call = spans.getFirst();
            assertEquals(parent.getSpanContext().getSpanId(), call.getParentSpanId());
            assertTrue(call.getEndEpochNanos() - call.getStartEpochNanos() >= 20_000_000);
            assertEquals(
                    "io.descoped.llm.client.otel", call.getInstrumentationScopeInfo().getName());
            assertTrue(
                    call.getInstrumentationScopeInfo().getVersion().matches("\\d++\\.\\d++\\.\\d++.*"),
                    call.getInstrumentationScopeInfo().getVersion());
            assertFalse(call.toString().contains("secret"));

            Map<String, MetricData> metrics =
                    reader.collectAllMetrics().stream()
                            .collect(Collectors.toMap(MetricData::getName, Function.identity()));
            var attempts =
                    metrics.get("io.descoped.llm_client.attempt.duration")
                            .getHistogramData()
                            .getPoints();
            assertEquals(
                    List.of(200L, 429L),
                    attempts.stream()
                            .map(
                                    p ->
                                            p.getAttributes()
                                                    .get(
                                                            AttributeKey.longKey(
                                                                    "http.response.status_code")))
                            .sorted()
                            .toList());
            for (HistogramPointData point : attempts) {
                assertEquals(600.0, point.getBoundaries().getLast());
            }
            for (HistogramPointData point :
                    metrics.get("gen_ai.client.inference.duration")
                            .getHistogramData()
                            .getPoints()) {
                assertEquals(60.0, point.getBoundaries().getLast());
            }
        }
    }

    @Test
    void aDecisionIsAnInferenceOnASystemOneProvider() throws Exception {
        InMemorySpanExporter exporter = InMemorySpanExporter.create();
        InMemoryMetricReader reader = InMemoryMetricReader.create();
        String body =
                "{\"model\":\"laya\",\"answers\":{\"refund\":{\"type\":\"noul\",\"noul\":0.875}},"
                        + "\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}";
        String decided =
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: "
                        + body.length()
                        + "\r\nconnection: close\r\n\r\n"
                        + body;
        try (OpenTelemetrySdk sdk =
                        OpenTelemetrySdk.builder()
                                .setTracerProvider(
                                        SdkTracerProvider.builder()
                                                .addSpanProcessor(SimpleSpanProcessor.create(exporter))
                                                .build())
                                .setMeterProvider(
                                        SdkMeterProvider.builder().registerMetricReader(reader).build())
                                .build();
                ServerSocket server = new ServerSocket(0, 2, InetAddress.getLoopbackAddress())) {
            CompletableFuture<Void> served =
                    CompletableFuture.runAsync(
                            () -> answer(server, decided), Thread::startVirtualThread);
            ClientOptions options =
                    ClientOptions.builder().observer(new OpenTelemetryObserver(sdk)).build();
            try (Provider provider =
                    LlmProviders.systemOne("http://127.0.0.1:" + server.getLocalPort(), options)) {
                DecisionRequest request =
                        new DecisionRequest(
                                "laya",
                                DecisionState.text("a secret state"),
                                List.of(Question.yesNo("refund", "Refund?")));
                provider.decider().orElseThrow().decide(request);
                served.get(10, TimeUnit.SECONDS);
            }

            SpanData call = exporter.getFinishedSpanItems().getFirst();
            assertEquals("decision laya", call.getName());
            assertEquals(
                    "decision",
                    call.getAttributes().get(AttributeKey.stringKey("gen_ai.operation.name")));
            assertEquals(
                    "system_one",
                    call.getAttributes().get(AttributeKey.stringKey("gen_ai.provider.name")));
            assertEquals(12L, call.getAttributes().get(AttributeKey.longKey("gen_ai.usage.input_tokens")));
            assertFalse(call.toString().contains("secret"));
            Map<String, MetricData> metrics =
                    reader.collectAllMetrics().stream()
                            .collect(Collectors.toMap(MetricData::getName, Function.identity()));
            assertTrue(metrics.containsKey("gen_ai.client.inference.duration"));
            assertTrue(metrics.containsKey("gen_ai.client.inference.usage.input_tokens"));
        }
    }

    @Test
    void withoutAnSdkTheCallIsUntouched() throws Exception {
        assertEquals("hi", streamAfterA429(new OpenTelemetryObserver(OpenTelemetry.noop())));
    }

    @ParameterizedTest
    @CsvSource({
        "0.4.0, 0.4.0", "0.4.0, 0.4.7", "0.4.2, 0.4.0", "0.4.0, 0.4.1-SNAPSHOT", "1.2.0, 1.9.3", "0.4.0,"
    })
    void takesAClientOfItsMinorVersion(String version, String client) {
        assertDoesNotThrow(() -> OpenTelemetryObserver.requireSameMinor(version, client));
    }

    @ParameterizedTest
    @CsvSource({"0.4.0, 0.3.2", "0.4.0, 0.5.0", "0.4.0, 0.40.0", "0.4.0, 0.5.0-SNAPSHOT", "1.2.0, 2.0.0"})
    void refusesAClientOfAnotherMinorVersion(String version, String client) {
        IllegalStateException error =
                assertThrows(
                        IllegalStateException.class,
                        () -> OpenTelemetryObserver.requireSameMinor(version, client));
        assertTrue(error.getMessage().contains("found " + client), error.getMessage());
    }

    /** The version is read where Maven writes it into the client's jar. */
    @Test
    void refusesToBeMadeWithAClientOfAnotherMinorVersion(@TempDir Path jar) throws Exception {
        Path maven =
                Files.createDirectories(jar.resolve("META-INF/maven/io.descoped.llm/llm-client"));
        Files.writeString(maven.resolve("pom.properties"), "version=99.0.0\n");
        List<URL> urls = new ArrayList<>(List.of(jar.toUri().toURL()));
        for (String property : List.of("java.class.path", "jdk.module.path")) {
            for (String entry : System.getProperty(property, "").split(File.pathSeparator)) {
                urls.add(Path.of(entry).toUri().toURL());
            }
        }
        // Without a parent: the platform's loader would give the classes of the modules this test runs in.
        try (URLClassLoader loader = new URLClassLoader(urls.toArray(URL[]::new), null)) {
            Class<?> openTelemetry = loader.loadClass(OpenTelemetry.class.getName());
            Object noop = openTelemetry.getMethod("noop").invoke(null);
            var constructor =
                    loader.loadClass(OpenTelemetryObserver.class.getName())
                            .getConstructor(openTelemetry);
            var error =
                    assertThrows(
                            InvocationTargetException.class, () -> constructor.newInstance(noop));
            assertInstanceOf(IllegalStateException.class, error.getCause());
            assertTrue(error.getCause().getMessage().contains("found 99.0.0"));
        }
    }
}

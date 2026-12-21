package io.descoped.llm.client.otel;

import static org.junit.jupiter.api.Assertions.assertEquals;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.json.JsonValue.JsonObject;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.CallOutcome;
import io.descoped.llm.client.observer.Operation;
import io.descoped.llm.client.observer.RetrySource;
import io.descoped.llm.client.observer.RetryWait;
import io.opentelemetry.api.OpenTelemetry;
import io.opentelemetry.api.common.Attributes;
import io.opentelemetry.api.metrics.MeterProvider;
import io.opentelemetry.api.trace.TracerProvider;
import io.opentelemetry.context.propagation.ContextPropagators;
import io.opentelemetry.sdk.testing.exporter.InMemorySpanExporter;
import io.opentelemetry.sdk.trace.SdkTracerProvider;
import io.opentelemetry.sdk.trace.data.SpanData;
import io.opentelemetry.sdk.trace.export.SimpleSpanProcessor;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/** Runs {@code otel/vectors.json}: observer events in, spans and measurements out. */
class VectorsTest {

    @TestFactory
    Stream<DynamicTest> vectors() throws IOException {
        JsonObject vectors = object(JsonCodec.parse(Files.readAllBytes(Path.of("../vectors.json"))));
        return list(vectors.get("cases")).stream()
                .map(VectorsTest::object)
                .map(c -> DynamicTest.dynamicTest(c.getString("id").orElseThrow(), () -> run(c)));
    }

    private static void run(JsonObject c) {
        InMemorySpanExporter exporter = InMemorySpanExporter.create();
        List<Object> measurements = new ArrayList<>();
        Map<String, String> names = new TreeMap<>();
        if (c.get("provider_names") != null) {
            object(c.get("provider_names"))
                    .fields()
                    .forEach((k, v) -> names.put(k, v.asString().orElseThrow()));
        }
        // Not closed: a closed provider empties the exporter.
        SdkTracerProvider tracers =
                SdkTracerProvider.builder()
                        .addSpanProcessor(SimpleSpanProcessor.create(exporter))
                        .build();
        var observer = new OpenTelemetryObserver(recording(tracers, measurements), names);
        for (JsonValue event : list(c.get("events"))) {
            JsonObject e = object(event);
            if (e.get("attempt_end") != null) {
                observer.onAttemptEnd(attemptEnd(object(e.get("attempt_end"))));
            } else {
                observer.onCallEnd(callEnd(object(e.get("call_end"))));
            }
        }
        List<Object> spans = new ArrayList<>();
        for (SpanData span : exporter.getFinishedSpanItems()) {
            Map<String, Object> s = new TreeMap<>();
            s.put("name", span.getName());
            s.put("kind", lower(span.getKind()));
            s.put("status", lower(span.getStatus().getStatusCode()));
            s.put("duration_seconds", (span.getEndEpochNanos() - span.getStartEpochNanos()) / 1e9);
            s.put("attributes", plain(span.getAttributes()));
            spans.add(s);
        }
        JsonObject expected = object(c.get("expected"));
        assertEquals(plain(expected.get("spans")), spans);
        assertEquals(plain(expected.get("measurements")), measurements);
    }

    /** Keeps every single measurement, in order, where the SDK would add them up. */
    private static OpenTelemetry recording(TracerProvider tracers, List<Object> log) {
        return new OpenTelemetry() {
            @Override
            public TracerProvider getTracerProvider() {
                return tracers;
            }

            @Override
            public MeterProvider getMeterProvider() {
                return name -> recorder(io.opentelemetry.api.metrics.MeterBuilder.class, log, null);
            }

            @Override
            public ContextPropagators getPropagators() {
                return ContextPropagators.noop();
            }
        };
    }

    /**
     * A builder or instrument of the metrics API: a setter returns itself, {@code build} the
     * instrument, and {@code record} and {@code add} write to the log.
     */
    private static <T> T recorder(Class<T> type, List<Object> log, Map<String, Object> instrument) {
        Map<String, Object> about = instrument == null ? new TreeMap<>() : instrument;
        return type.cast(
                Proxy.newProxyInstance(
                        type.getClassLoader(),
                        new Class<?>[] {type},
                        (self, method, args) -> {
                            switch (method.getName()) {
                                case "histogramBuilder", "counterBuilder" -> {
                                    String kind = method.getName().replace("Builder", "");
                                    return recorder(
                                            method.getReturnType(),
                                            log,
                                            new TreeMap<>(
                                                    Map.of("name", args[0], "instrument", kind)));
                                }
                                case "setUnit" -> about.put("unit", args[0]);
                                case "ofLongs", "ofDoubles", "build" -> {
                                    return recorder(method.getReturnType(), log, about);
                                }
                                case "record", "add" -> {
                                    Map<String, Object> measurement = new TreeMap<>(about);
                                    measurement.put("value", ((Number) args[0]).doubleValue());
                                    measurement.put("attributes", plain((Attributes) args[1]));
                                    log.add(measurement);
                                    return null;
                                }
                                default -> {
                                    // Any other call (setDescription, ...) only returns the
                                    // builder: nothing of it is recorded.
                                }
                            }
                            return self;
                        }));
    }

    private static AttemptEndEvent attemptEnd(JsonObject e) {
        Long status = number(e, "http_status");
        JsonValue retry = e.get("retry");
        return new AttemptEndEvent(
                number(e, "call_id"),
                wire(Operation.values(), Operation::wireValue, text(e, "operation")),
                text(e, "provider"),
                ProviderKind.fromWireValue(text(e, "provider_kind")),
                text(e, "model"),
                number(e, "attempt").intValue(),
                status == null ? null : status.intValue(),
                number(e, "duration_ms"),
                Map.of(),
                retry == null
                        ? null
                        : new RetryWait(
                                number(object(retry), "delay_ms"),
                                wire(
                                        RetrySource.values(),
                                        RetrySource::wireValue,
                                        text(object(retry), "source"))),
                number(e, "queued_ms"));
    }

    private static CallEndEvent callEnd(JsonObject e) {
        JsonValue usage = e.get("usage");
        String phase = text(e, "timeout_phase");
        return new CallEndEvent(
                number(e, "call_id"),
                wire(Operation.values(), Operation::wireValue, text(e, "operation")),
                text(e, "provider"),
                ProviderKind.fromWireValue(text(e, "provider_kind")),
                text(e, "model"),
                wire(CallOutcome.values(), CallOutcome::wireValue, text(e, "outcome")),
                number(e, "duration_ms"),
                number(e, "attempts").intValue(),
                number(e, "ttft_ms"),
                usage == null ? null : TokenUsage.fromJson(usage),
                e.getNumber("audio_seconds").map(JsonValue.JsonNumber::doubleValue).orElse(null),
                text(e, "error_kind"),
                phase == null
                        ? null
                        : wire(
                                UpstreamTimeoutPhase.values(),
                                UpstreamTimeoutPhase::wireValue,
                                phase));
    }

    private static <E> E wire(E[] values, Function<E, String> wireValue, String wanted) {
        return Arrays.stream(values)
                .filter(v -> wireValue.apply(v).equals(wanted))
                .findFirst()
                .orElseThrow();
    }

    private static String text(JsonObject e, String key) {
        return e.getString(key).orElse(null);
    }

    private static Long number(JsonObject e, String key) {
        return e.getLong(key).orElse(null);
    }

    private static JsonObject object(JsonValue value) {
        return value.asObject().orElseThrow();
    }

    private static List<JsonValue> list(JsonValue value) {
        return value.asArray().orElseThrow().elements();
    }

    private static String lower(Enum<?> value) {
        return value.name().toLowerCase(Locale.ROOT);
    }

    /** Numbers as {@code double}, so that both sides compare alike. */
    private static Map<String, Object> plain(Attributes attributes) {
        Map<String, Object> m = new TreeMap<>();
        attributes.forEach(
                (k, v) -> m.put(k.getKey(), v instanceof Number n ? (Object) n.doubleValue() : v));
        return m;
    }

    private static Object plain(JsonValue value) {
        if (value.asObject().isPresent()) {
            Map<String, Object> m = new TreeMap<>();
            object(value).fields().forEach((k, v) -> m.put(k, plain(v)));
            return m;
        }
        if (value.asArray().isPresent()) {
            return list(value).stream().map(VectorsTest::plain).toList();
        }
        if (value.asBoolean().isPresent()) {
            return value.asBoolean().get();
        }
        if (value.asString().isPresent()) {
            return value.asString().get();
        }
        return Double.valueOf(JsonCodec.stringify(value));
    }
}

package io.descoped.llm.client.otel;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.CallOutcome;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.observer.Operation;
import io.opentelemetry.api.OpenTelemetry;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.api.common.Attributes;
import io.opentelemetry.api.common.AttributesBuilder;
import io.opentelemetry.api.metrics.DoubleCounter;
import io.opentelemetry.api.metrics.DoubleHistogram;
import io.opentelemetry.api.metrics.LongCounter;
import io.opentelemetry.api.metrics.LongHistogram;
import io.opentelemetry.api.metrics.Meter;
import io.opentelemetry.api.trace.Span;
import io.opentelemetry.api.trace.SpanKind;
import io.opentelemetry.api.trace.StatusCode;
import io.opentelemetry.api.trace.Tracer;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import org.jspecify.annotations.Nullable;

/**
 * An {@link LlmObserver} that reports every call as an OpenTelemetry span and as metrics. The names
 * and rules are in {@code otel/README.md} of the repository.
 *
 * <p>One instance serves any number of providers and concurrent calls.
 */
public final class OpenTelemetryObserver implements LlmObserver {

    private static final String SCOPE = "io.descoped.llm.client.otel";
    /** The unit of a token count: a UCUM annotation, as the GenAI conventions write it. */
    private static final String TOKEN_UNIT = "{token}";
    private static final String SCHEMA_URL =
            "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev";
    // The buckets of the GenAI conventions stop at a minute; ours go on to the client's ten.
    private static final List<Double> GEN_AI_BUCKETS =
            List.of(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0);
    private static final List<Double> OWN_BUCKETS =
            List.of(
                    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
                    300.0, 600.0);

    // The buckets the conventions give the two metrics of embeddings.
    private static final List<Double> EMBEDDINGS_BUCKETS =
            List.of(
                    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48,
                    40.96, 81.92);
    private static final List<Long> TOKEN_BUCKETS =
            List.of(
                    1L, 4L, 16L, 64L, 256L, 1024L, 4096L, 16_384L, 65_536L, 262_144L, 1_048_576L,
                    4_194_304L, 16_777_216L, 67_108_864L);

    private static final AttributeKey<String> OPERATION_NAME =
            AttributeKey.stringKey("gen_ai.operation.name");
    private static final AttributeKey<String> PROVIDER_NAME =
            AttributeKey.stringKey("gen_ai.provider.name");
    private static final AttributeKey<String> REQUEST_MODEL =
            AttributeKey.stringKey("gen_ai.request.model");
    private static final AttributeKey<Boolean> REQUEST_STREAM =
            AttributeKey.booleanKey("gen_ai.request.stream");
    private static final AttributeKey<Double> TIME_TO_FIRST_CHUNK =
            AttributeKey.doubleKey("gen_ai.response.time_to_first_chunk");
    private static final AttributeKey<Long> INPUT_TOKENS =
            AttributeKey.longKey("gen_ai.usage.input_tokens");
    private static final AttributeKey<Long> OUTPUT_TOKENS =
            AttributeKey.longKey("gen_ai.usage.output_tokens");
    private static final AttributeKey<Long> CACHED_TOKENS =
            AttributeKey.longKey("gen_ai.usage.cache_read.input_tokens");
    private static final AttributeKey<Long> CACHE_WRITE_TOKENS =
            AttributeKey.longKey("gen_ai.usage.cache_write.input_tokens");
    private static final AttributeKey<String> TOKEN_MODALITY =
            AttributeKey.stringKey("gen_ai.token.modality");
    private static final AttributeKey<String> ERROR_TYPE = AttributeKey.stringKey("error.type");
    private static final AttributeKey<Long> STATUS_CODE =
            AttributeKey.longKey("http.response.status_code");
    private static final AttributeKey<String> PROFILE =
            AttributeKey.stringKey("io.descoped.llm_client.profile");
    private static final AttributeKey<String> OUTCOME =
            AttributeKey.stringKey("io.descoped.llm_client.outcome");
    private static final AttributeKey<Long> ATTEMPTS =
            AttributeKey.longKey("io.descoped.llm_client.attempts");
    private static final AttributeKey<Double> AUDIO_SECONDS =
            AttributeKey.doubleKey("io.descoped.llm_client.audio_seconds");
    private static final AttributeKey<String> TIMEOUT_PHASE =
            AttributeKey.stringKey("io.descoped.llm_client.timeout_phase");
    private static final AttributeKey<String> RETRY_SOURCE =
            AttributeKey.stringKey("io.descoped.llm_client.retry.source");

    private final Map<String, String> providerNames;
    private final Tracer tracer;
    private final DoubleHistogram duration;
    private final DoubleHistogram firstChunk;
    private final LongCounter inputTokens;
    private final LongCounter outputTokens;
    private final LongCounter cachedTokens;
    private final LongCounter cacheWriteTokens;
    private final LongCounter webSearches;
    private final DoubleCounter audio;
    private final DoubleHistogram embeddingsDuration;
    private final LongHistogram embeddingsTokens;
    private final DoubleHistogram attemptDuration;
    private final DoubleHistogram retryDelay;
    private final DoubleHistogram limiterWait;

    /**
     * Creates an observer that reports to {@code openTelemetry}.
     *
     * @param openTelemetry the application's OpenTelemetry, such as {@code
     *     GlobalOpenTelemetry.get()}
     * @throws IllegalStateException when the {@code llm-client} is of another minor version (from 1.0
     *     on, major version) than this package
     */
    public OpenTelemetryObserver(OpenTelemetry openTelemetry) {
        this(openTelemetry, Map.of());
    }

    /**
     * Creates an observer that reports to {@code openTelemetry} and names providers.
     *
     * @param openTelemetry the application's OpenTelemetry
     * @param providerNames the {@code gen_ai.provider.name} of a profile by its id, for an endpoint
     *     the kind alone does not name, such as {@code Map.of("laptop", "ollama")}
     * @throws IllegalStateException when the {@code llm-client} is of another minor version (from 1.0
     *     on, major version) than this package
     */
    public OpenTelemetryObserver(OpenTelemetry openTelemetry, Map<String, String> providerNames) {
        this.providerNames = Map.copyOf(providerNames);
        String version =
                Objects.requireNonNull(
                        version(OpenTelemetryObserver.class, "version.properties"),
                        "version.properties");
        // Maven writes this file into the client's jar. A client that was repackaged can be without it.
        requireSameMinor(
                version,
                version(
                        CallEndEvent.class,
                        "/META-INF/maven/io.descoped.llm/llm-client/pom.properties"));
        this.tracer =
                openTelemetry
                        .tracerBuilder(SCOPE)
                        .setInstrumentationVersion(version)
                        .setSchemaUrl(SCHEMA_URL)
                        .build();
        Meter meter =
                openTelemetry
                        .meterBuilder(SCOPE)
                        .setInstrumentationVersion(version)
                        .setSchemaUrl(SCHEMA_URL)
                        .build();
        this.duration =
                secondsHistogram(
                        meter,
                        "gen_ai.client.inference.duration",
                        GEN_AI_BUCKETS,
                        "Duration of a call, retries and the whole stream included.");
        this.firstChunk =
                secondsHistogram(
                        meter,
                        "gen_ai.client.inference.time_to_first_chunk",
                        GEN_AI_BUCKETS,
                        "Time from the start of a streaming call to its first output.");
        this.inputTokens =
                counter(
                        meter,
                        "gen_ai.client.inference.usage.input_tokens",
                        TOKEN_UNIT,
                        "Input tokens used, cached tokens included.");
        this.outputTokens =
                counter(
                        meter,
                        "gen_ai.client.inference.usage.output_tokens",
                        TOKEN_UNIT,
                        "Output tokens used, reasoning tokens included.");
        this.cachedTokens =
                counter(
                        meter,
                        "gen_ai.client.inference.usage.cache_read.input_tokens",
                        TOKEN_UNIT,
                        "Input tokens served from the provider's cache.");
        this.cacheWriteTokens =
                counter(
                        meter,
                        "gen_ai.client.inference.usage.cache_write.input_tokens",
                        TOKEN_UNIT,
                        "Input tokens written to the provider's cache.");
        this.webSearches =
                counter(
                        meter,
                        "io.descoped.llm_client.web_searches",
                        "{search}",
                        "Web searches the provider ran.");
        this.audio =
                meter.counterBuilder("io.descoped.llm_client.transcription.audio")
                        .ofDoubles()
                        .setUnit("s")
                        .setDescription("Length of the recordings transcribed.")
                        .build();
        this.embeddingsDuration =
                secondsHistogram(
                        meter,
                        "gen_ai.client.embeddings.duration",
                        EMBEDDINGS_BUCKETS,
                        "Duration of an embeddings call, retries included.");
        this.embeddingsTokens =
                meter.histogramBuilder("gen_ai.client.embeddings.operation.input_tokens")
                        .ofLongs()
                        .setUnit(TOKEN_UNIT)
                        .setDescription("Input tokens of an embeddings call.")
                        .setExplicitBucketBoundariesAdvice(TOKEN_BUCKETS)
                        .build();
        this.attemptDuration =
                secondsHistogram(
                        meter,
                        "io.descoped.llm_client.attempt.duration",
                        OWN_BUCKETS,
                        "Duration of one HTTP attempt, until the response head or the failure.");
        this.retryDelay =
                secondsHistogram(
                        meter,
                        "io.descoped.llm_client.retry.delay",
                        OWN_BUCKETS,
                        "Wait before the next attempt, when an attempt is retried.");
        this.limiterWait =
                secondsHistogram(
                        meter,
                        "io.descoped.llm_client.limiter.wait",
                        OWN_BUCKETS,
                        "Time an attempt waited for the limiter.");
    }

    @Override
    public void onAttemptEnd(AttemptEndEvent event) {
        Attributes attributes =
                common(event.operation(), event.provider(), event.providerKind(), event.model());
        Integer status = event.httpStatus();
        attemptDuration.record(
                seconds(event.durationMs()),
                status == null
                        ? attributes
                        : attributes.toBuilder().put(STATUS_CODE, status.longValue()).build());
        if (event.retry() != null) {
            retryDelay.record(
                    seconds(event.retry().delayMs()),
                    attributes.toBuilder()
                            .put(RETRY_SOURCE, event.retry().source().wireValue())
                            .build());
        }
        if (event.queuedMs() != null) {
            limiterWait.record(seconds(event.queuedMs()), attributes);
        }
    }

    @Override
    public void onCallEnd(CallEndEvent event) {
        Instant end = Instant.now();
        Attributes attributes =
                common(event.operation(), event.provider(), event.providerKind(), event.model());
        span(event, attributes, end);
        switch (event.operation()) {
            case DISPATCH,
                    DISPATCH_STREAM,
                    TRANSCRIBE,
                    GENERATE_IMAGE,
                    GENERATE_SPEECH,
                    GENERATE_SPEECH_STREAM,
                    DECIDE ->
                    measure(event, attributes);
            case EMBED -> measureEmbeddings(event, attributes);
            case LIST_MODELS -> {
                // Listing models uses no tokens: it has a span and no metric.
            }
        }
    }

    private Attributes common(
            Operation operation, String profile, ProviderKind kind, @Nullable String model) {
        String named = providerNames.get(profile);
        AttributesBuilder attributes =
                Attributes.builder()
                        .put(OPERATION_NAME, operationName(operation, kind))
                        .put(PROVIDER_NAME, named != null ? named : providerName(profile, kind))
                        .put(PROFILE, profile);
        if (model != null) {
            attributes.put(REQUEST_MODEL, model);
        }
        return attributes.build();
    }

    private void span(CallEndEvent event, Attributes common, Instant end) {
        AttributesBuilder attributes =
                common.toBuilder()
                        .put(OUTCOME, event.outcome().wireValue())
                        .put(ATTEMPTS, (long) event.attempts());
        if (event.operation() == Operation.DISPATCH_STREAM) {
            attributes.put(REQUEST_STREAM, true);
        }
        if (event.ttftMs() != null) {
            attributes.put(TIME_TO_FIRST_CHUNK, seconds(event.ttftMs()));
        }
        TokenUsage usage = event.usage();
        if (usage != null) {
            putTokens(attributes, usage);
        }
        if (event.audioSeconds() != null) {
            attributes.put(AUDIO_SECONDS, event.audioSeconds());
        }
        if (event.errorKind() != null) {
            attributes.put(ERROR_TYPE, event.errorKind());
        }
        if (event.timeoutPhase() != null) {
            attributes.put(TIMEOUT_PHASE, event.timeoutPhase().wireValue());
        }
        String operation = operationName(event.operation(), event.providerKind());
        Span span =
                tracer.spanBuilder(
                                event.model() == null ? operation : operation + " " + event.model())
                        .setSpanKind(SpanKind.CLIENT)
                        .setStartTimestamp(end.minus(Duration.ofMillis(event.durationMs())))
                        .setAllAttributes(attributes.build())
                        .startSpan();
        if (event.outcome() == CallOutcome.ERROR) {
            span.setStatus(StatusCode.ERROR);
        }
        span.end(end);
    }

    /** The token counts of a span, without those the provider did not report. */
    private static void putTokens(AttributesBuilder attributes, TokenUsage usage) {
        if (usage.inputTokens() != null) {
            attributes.put(INPUT_TOKENS, usage.inputTokens());
        }
        if (usage.outputTokens() != null) {
            attributes.put(OUTPUT_TOKENS, usage.outputTokens());
        }
        // The conventions want these two only above 0.
        if (usage.cachedTokens() != null && usage.cachedTokens() > 0) {
            attributes.put(CACHED_TOKENS, usage.cachedTokens());
        }
        if (usage.cacheWriteTokens() != null && usage.cacheWriteTokens() > 0) {
            attributes.put(CACHE_WRITE_TOKENS, usage.cacheWriteTokens());
        }
    }

    private void measureEmbeddings(CallEndEvent event, Attributes common) {
        Attributes attributes =
                event.errorKind() == null
                        ? common
                        : common.toBuilder().put(ERROR_TYPE, event.errorKind()).build();
        embeddingsDuration.record(seconds(event.durationMs()), attributes);
        TokenUsage usage = event.usage();
        embeddingsTokens.record(
                usage == null || usage.inputTokens() == null ? 0L : usage.inputTokens(), attributes);
    }

    private void measure(CallEndEvent event, Attributes attributes) {
        duration.record(
                seconds(event.durationMs()),
                event.errorKind() == null
                        ? attributes
                        : attributes.toBuilder().put(ERROR_TYPE, event.errorKind()).build());
        if (event.ttftMs() != null) {
            firstChunk.record(seconds(event.ttftMs()), attributes);
        }
        Double audioSeconds = event.audioSeconds();
        if (audioSeconds != null && audioSeconds > 0.0) {
            audio.add(audioSeconds, attributes);
        }
        TokenUsage usage = event.usage();
        if (usage == null) {
            return;
        }
        // A provider's count may hold image or audio tokens, and the events do not split them.
        Attributes tokens = attributes.toBuilder().put(TOKEN_MODALITY, "unknown").build();
        add(inputTokens, usage.inputTokens(), tokens);
        add(outputTokens, usage.outputTokens(), tokens);
        add(cachedTokens, usage.cachedTokens(), tokens);
        add(cacheWriteTokens, usage.cacheWriteTokens(), tokens);
        add(webSearches, usage.webSearchRequests(), attributes);
    }

    private static void add(LongCounter counter, Long count, Attributes attributes) {
        if (count != null && count > 0) {
            counter.add(count, attributes);
        }
    }

    private static String operationName(Operation operation, ProviderKind kind) {
        return switch (operation) {
            case DISPATCH, DISPATCH_STREAM -> generating(kind, "chat");
            case EMBED -> "embeddings";
            case TRANSCRIBE -> generating(kind, "transcription");
            case GENERATE_IMAGE -> generating(kind, "image_generation");
            case GENERATE_SPEECH, GENERATE_SPEECH_STREAM -> generating(kind, "speech_generation");
            case DECIDE -> "decision";
            case LIST_MODELS -> "list_models";
        };
    }

    /** Gemini answers every operation that generates through its one generateContent method. */
    private static String generating(ProviderKind kind, String operationName) {
        return kind == ProviderKind.GEMINI ? "generate_content" : operationName;
    }

    private static String providerName(String profile, ProviderKind kind) {
        return switch (kind) {
            case OPENAI -> "openai";
            case OPENAI_COMPATIBLE ->
                    profile.equals("azure-openai") ? "azure.ai.openai" : "openai_compatible";
            case GEMINI -> profile.equals("gemini-vertex") ? "gcp.vertex_ai" : "gcp.gemini";
            case ANTHROPIC -> "anthropic";
            case OPENROUTER -> "openrouter";
            case SYSTEM_ONE -> "system_one";
        };
    }

    private static @Nullable String version(Class<?> owner, String resource) {
        Properties properties = new Properties();
        try (InputStream in = owner.getResourceAsStream(resource)) {
            if (in == null) {
                return null;
            }
            properties.load(in);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return properties.getProperty("version");
    }

    /**
     * Refuses a client whose events this observer does not read. The client contains what an observer
     * throws, so the telemetry of every call would be missing without a sign.
     */
    static void requireSameMinor(String version, @Nullable String client) {
        if (client != null && !minor(client).equals(minor(version))) {
            throw new IllegalStateException(
                    "llm-client-otel "
                            + version
                            + " works with llm-client "
                            + minor(version)
                            + ".x and found "
                            + client
                            + ": use the same version of both");
        }
    }

    /** The part of a version that changes when the events can: {@code 0.4}, and from 1.0 on {@code 1}. */
    private static String minor(String version) {
        String[] parts = version.split("[.-]", 3);
        return parts[0].equals("0") ? "0." + parts[1] : parts[0];
    }

    private static double seconds(long ms) {
        return ms / 1000.0;
    }

    private static DoubleHistogram secondsHistogram(
            Meter meter, String name, List<Double> buckets, String description) {
        return meter.histogramBuilder(name)
                .setUnit("s")
                .setDescription(description)
                .setExplicitBucketBoundariesAdvice(buckets)
                .build();
    }

    private static LongCounter counter(Meter meter, String name, String unit, String description) {
        return meter.counterBuilder(name).setUnit(unit).setDescription(description).build();
    }
}

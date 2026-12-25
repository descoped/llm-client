package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.error.AggregatorException;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.observer.RetryWait;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamAggregator;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

/**
 * Opt-in live vendor smoke harness ({@code LLM_CLIENT_LIVE_SMOKE=1}) plus an always-on loopback
 * self-test verifying every provider wire dialect through the exact same smoke assertions.
 */
final class LiveSmokeTest {

    private static final String NAMED_TOOL_PROMPT =
            "What time is it on the tracker? My ticket is number 1.";
    private static final int MAX_LOOP_ROUNDS = 6;
    private static final String SYSTEM_PROMPT = "You are a concise test assistant.";
    private static final String TOOL_OUTPUT_OSLO =
            "{\"city\":\"Oslo\",\"temp_c\":2,\"condition\":\"clear\"}";

    /** Non-ASCII text in several scripts, an emoji, and characters JSON escapes. */
    private static final String UNICODE_PROMPT =
            "Repeat this line exactly and write nothing else: Ærø Ωμέγα 日本語 مرحبا 🙂 \"quoted\""
                    + " back\\slash";

    private static final List<String> UNICODE_NEEDLES = List.of("Ærø", "日本語", "🙂");

    /**
     * What differs between the vendors that run the edge checks.
     *
     * @param kind the provider kind
     * @param badKeyProfile the profile id of the provider that holds the refused key
     * @param baseUrlEnv the base URL variable of that provider
     * @param badKey a credential the vendor refuses, for the {@code error_bad_key} check
     * @param unknownModel a model the vendor does not have, for {@code error_unknown_model}
     * @param minTokens the adapter's {@code min_output_tokens}: the smallest {@code max_tokens} a
     *     request may carry
     * @param samplingPreflight the sampling values refused before the network (the API has no such
     *     parameter), not sent
     * @param nonePreflight reasoning {@code none} is refused before the network (Gemini: no level
     *     turns thinking off)
     * @param thinkingProof what proves that a reply's reasoning can be replayed
     * @param badKeyStatus the status the vendor answers a refused key with
     * @param unknownModelStatus the status the vendor answers a model it does not have with
     * @param promptCache the adapter offers prompt caching (OpenRouter: no)
     * @param webFetch the provider has a web fetch of its own (OpenAI: no)
     * @param providerToolBlocks the provider says what its tools did in blocks of their own
     *     (OpenRouter: no)
     * @param cacheGuaranteed the prompt is cached on request (Anthropic), so a second call that
     *     reads nothing from the cache fails; OpenAI and Gemini cache on their own as best effort,
     *     so it is reported as {@code not_cached}
     * @param reasoningOptional the model decides whether to reason (OpenAI, OpenRouter): one without
     *     reasoning may refuse {@code structured_reasoning} and {@code thinking_replay} with a 400
     *     (reported as refused), and a {@code thinking_replay} turn 1 without reasoning is reported
     *     as {@code not_reasoned} and replayed without it; where it is false (Anthropic, Gemini),
     *     both fail
     * @param embeddingModel the model of the {@code embeddings} check; null where the provider has no
     *     embeddings (Anthropic)
     * @param transcriptionModel the model of the {@code transcription} check; null where the provider
     *     has no speech to text (Anthropic)
     * @param imageModel the model of the {@code image} check; null where the provider makes no images
     *     (Anthropic)
     * @param speechModel the model of the {@code speech} check; null where the provider has no text to
     *     speech (OpenAI, Anthropic)
     * @param speechVoice the voice of the {@code speech} check
     * @param decisionModel the model of the {@code decisions} check; null where the provider has no
     *     decisions (Anthropic, Gemini)
     */
    private record EdgeVendor(
            ProviderKind kind,
            String badKeyProfile,
            String baseUrlEnv,
            String badKey,
            String unknownModel,
            int minTokens,
            Set<String> samplingPreflight,
            boolean nonePreflight,
            ThinkingProof thinkingProof,
            int badKeyStatus,
            int unknownModelStatus,
            boolean promptCache,
            boolean webFetch,
            boolean providerToolBlocks,
            boolean cacheGuaranteed,
            boolean reasoningOptional,
            @Nullable String embeddingModel,
            @Nullable String transcriptionModel,
            @Nullable String imageModel,
            @Nullable String speechModel,
            @Nullable String speechVoice,
            @Nullable String decisionModel) {}

    /** What a vendor returns with its reasoning that it checks again when the reply is replayed. */
    private enum ThinkingProof {
        /** A thinking block's signature (Anthropic). */
        SIGNATURE,
        /** A thinking block's encrypted content (OpenAI, and OpenRouter's reasoning_details). */
        ENCRYPTED,
        /**
         * A tool call's signature (Gemini's {@code thoughtSignature} on the {@code functionCall}
         * part).
         */
        TOOL_SIGNATURE
    }

    private static final EdgeVendor ANTHROPIC_EDGES =
            new EdgeVendor(
                    ProviderKind.ANTHROPIC,
                    "smoke-anthropic-bad-key",
                    "SMOKE_ANTHROPIC_BASE_URL",
                    "sk-ant-api03-not-a-real-key",
                    "claude-no-such-model",
                    1,
                    Set.of("temperature", "top_p", "top_k"),
                    false,
                    ThinkingProof.SIGNATURE,
                    401,
                    404,
                    true,
                    true,
                    true,
                    true,
                    false,
                    null,
                    null,
                    null,
                    null,
                    null,
                    null);

    private static final EdgeVendor OPENAI_EDGES =
            new EdgeVendor(
                    ProviderKind.OPENAI,
                    "smoke-openai-bad-key",
                    "SMOKE_OPENAI_BASE_URL",
                    "sk-proj-not-a-real-key",
                    "gpt-no-such-model",
                    16,
                    Set.of("top_k"),
                    false,
                    ThinkingProof.ENCRYPTED,
                    401,
                    404,
                    true,
                    false,
                    true,
                    false,
                    true,
                    "text-embedding-3-small",
                    "gpt-transcribe",
                    "gpt-image-2.5-flare",
                    null,
                    null,
                    "gpt-6-luna");

    private static final EdgeVendor GEMINI_EDGES =
            new EdgeVendor(
                    ProviderKind.GEMINI,
                    "smoke-gemini-bad-key",
                    "SMOKE_GEMINI_BASE_URL",
                    "AIza-not-a-real-key",
                    "gemini-no-such-model",
                    1,
                    Set.of(),
                    true,
                    ThinkingProof.TOOL_SIGNATURE,
                    // Gemini answers a key it does not know with 400 INVALID_ARGUMENT, not 401.
                    400,
                    404,
                    true,
                    true,
                    true,
                    false,
                    false,
                    "gemini-embedding-2",
                    "gemini-transcribe-1",
                    "gemini-3.1-flash-lite-image",
                    "gemini-3.8-flash-lite-tts",
                    "Kore",
                    null);

    private static final EdgeVendor OPENROUTER_EDGES =
            new EdgeVendor(
                    ProviderKind.OPENROUTER,
                    "smoke-openrouter-bad-key",
                    "SMOKE_OPENROUTER_BASE_URL",
                    "sk-or-v1-not-a-real-key",
                    "openai/no-such-model",
                    16,
                    Set.of(),
                    false,
                    ThinkingProof.ENCRYPTED,
                    401,
                    // OpenRouter answers a model id it does not know with 400, not 404.
                    400,
                    false,
                    true,
                    false,
                    false,
                    true,
                    "openai/text-embedding-3-small",
                    "elevenlabs/scribe-v2",
                    "openai/gpt-image-2.5-flare",
                    "google/gemini-3.8-flash-lite-tts",
                    "Kore",
                    // OpenRouter's alias for the newest release of the family.
                    "~typesafe/jev-latest");

    /** The edge checks the loopback self-test runs for a provider kind, if it has them. */
    private static Optional<EdgeVendor> edgeVendor(ProviderKind kind) {
        return switch (kind) {
            case ANTHROPIC -> Optional.of(ANTHROPIC_EDGES);
            case OPENAI -> Optional.of(OPENAI_EDGES);
            case GEMINI -> Optional.of(GEMINI_EDGES);
            case OPENAI_COMPATIBLE, OPENROUTER, SYSTEM_ONE -> Optional.empty();
        };
    }

    private record ReasoningLevel(String name, ReasoningEffort effort) {}

    private static final List<ReasoningLevel> REASONING_LEVELS =
            List.of(
                    new ReasoningLevel("none", ReasoningEffort.NONE),
                    new ReasoningLevel("minimal", ReasoningEffort.MINIMAL),
                    new ReasoningLevel("low", ReasoningEffort.LOW),
                    new ReasoningLevel("medium", ReasoningEffort.MEDIUM),
                    new ReasoningLevel("high", ReasoningEffort.HIGH));

    private static final String PONG_PROMPT = "Reply with exactly the single word PONG.";

    private static final JsonValue WEATHER_SCHEMA =
            JsonCodec.parse(
                    """
                    {
                      "type": "object",
                      "properties": {
                        "city": {
                          "type": "string",
                          "description": "City name"
                        }
                      },
                      "required": ["city"],
                      "additionalProperties": false
                    }
                    """);

    private static final JsonValue SMOKE_ANSWER_SCHEMA =
            JsonCodec.parse(
                    """
                    {
                      "type": "object",
                      "properties": {
                        "ok": { "type": "boolean" },
                        "answer": { "type": "integer" }
                      },
                      "required": ["ok", "answer"],
                      "additionalProperties": false
                    }
                    """);

    private static final ToolDefinition GET_WEATHER_TOOL =
            new ToolDefinition(
                    "get_weather", "Return the current weather for a city.", WEATHER_SCHEMA);

    private record SmokeTarget(
            String name,
            String model,
            ProviderProfile profile,
            Supplier<ProviderCredential> credentialFactory) {
        ProviderCredential openCredential() {
            return credentialFactory.get();
        }
    }

    private record LoopbackScenario(
            String scenarioId,
            ProviderKind kind,
            String model,
            String apiKey,
            String apiVersion,
            String deployment) {}

    /**
     * The prompt of the {@code prompt_cache} check: the same text in every language, longer than the
     * vendor's minimum cacheable prompt.
     */
    private static String cachePrompt() {
        StringBuilder text = new StringBuilder("Reference list for the prompt cache check.\n");
        for (int i = 1; i <= 80; i++) {
            text.append("Entry ")
                    .append(i)
                    .append(": alpha bravo charlie delta echo foxtrot golf hotel india juliet")
                    .append(" kilo lima mike.\n");
        }
        return text.append("Reply with exactly the single word OK.").toString();
    }

    /**
     * Runs the smoke checks in order against {@code provider}: {@code unary_text}, {@code
     * stream_text}, {@code tool_roundtrip}, {@code structured_output}, {@code prompt_cache} when
     * {@code promptCache} holds a vendor whose adapter offers it, and {@code list_models}.
     */
    static void runSmokeTarget(
            Provider provider,
            String targetName,
            String model,
            Optional<EdgeVendor> promptCache) {
        Chat chat = provider.chat().orElseThrow();
        // 1. unary_text
        LlmRequest textRequest =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.system(SYSTEM_PROMPT),
                                        Message.user("Reply with exactly the single word PONG.")),
                                1024)
                        .build();

        LlmResponse unaryResp = chat.dispatch(textRequest, CancellationToken.none());
        assertFalse(
                unaryResp.modelId().isEmpty(),
                () -> targetName + " [unary_text]: expected non-empty modelId");
        String unaryText = concatText(unaryResp.content()).trim();
        assertFalse(
                unaryText.isEmpty(),
                () -> targetName + " [unary_text]: expected non-empty assistant text");
        assertTrue(
                total(TokenUsage::inputTokens, unaryResp.usage()) > 0
                        && total(TokenUsage::outputTokens, unaryResp.usage()) > 0,
                () ->
                        targetName
                                + " [unary_text]: expected positive token usage, got "
                                + unaryResp.usage());
        assertNormalFinishReason(unaryResp.finishReason(), targetName + " [unary_text]");
        reportOk(targetName, model, "unary_text", unaryResp.usage());

        // 2. stream_text
        StreamAggregator aggregator = new StreamAggregator();
        int textDeltaCount = 0;
        try (ChunkStream stream = chat.dispatchStream(textRequest, CancellationToken.none())) {
            for (Optional<StreamingChunk> item = stream.next();
                    item.isPresent();
                    item = stream.next()) {
                StreamingChunk chunk = item.get();
                switch (chunk) {
                    case StreamingChunk.TextDelta _ -> textDeltaCount++;
                    case StreamingChunk.TextSignature _,
                                    StreamingChunk.TextStop _,
                            StreamingChunk.CitationChunk _,
                            StreamingChunk.ProviderTool _,
                            StreamingChunk.ThinkingDelta _,
                            StreamingChunk.ThinkingSignature _,
                            StreamingChunk.ThinkingEncrypted _,
                            StreamingChunk.ThinkingStop _,
                            StreamingChunk.RedactedThinking _,
                            StreamingChunk.ToolUseStart _,
                            StreamingChunk.ToolUseDelta _,
                            StreamingChunk.ToolUseSignature _,
                            StreamingChunk.ToolUseStop _,
                            StreamingChunk.MessageDelta _,
                            StreamingChunk.ModelId _,
                            StreamingChunk.UpstreamRouteChunk _ -> {}
                }
                aggregator.push(chunk);
            }
        }
        int finalTextDeltaCount = textDeltaCount;
        assertTrue(
                finalTextDeltaCount >= 1,
                () ->
                        targetName
                                + " [stream_text]: expected at least 1 TextDelta chunk, got "
                                + finalTextDeltaCount);
        LlmResponse streamResp = aggregator.finalizeResponse();
        assertFalse(
                streamResp.modelId().isEmpty(),
                () -> targetName + " [stream_text]: expected non-empty modelId");
        String streamText = concatText(streamResp.content()).trim();
        assertFalse(
                streamText.isEmpty(),
                () -> targetName + " [stream_text]: expected non-empty assistant text");
        assertNormalFinishReason(streamResp.finishReason(), targetName + " [stream_text]");
        reportOk(targetName, model, "stream_text", streamResp.usage());

        // 3. tool_roundtrip (Turn 1 -> Turn 2)
        Message systemMsg = Message.system(SYSTEM_PROMPT);
        Message toolUserMsg =
                Message.user("Use the get_weather tool to check the weather in Oslo.");
        LlmRequest turn1Req =
                LlmRequest.builder(model, List.of(systemMsg, toolUserMsg), 1024)
                        .tools(List.of(GET_WEATHER_TOOL))
                        // Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a
                        // forced tool choice, and the prompt asks for the tool.
                        .toolChoice(new ToolChoice.Auto())
                        .build();

        LlmResponse turn1Resp = chat.dispatch(turn1Req, CancellationToken.none());
        List<ContentBlock.ToolUse> toolUses = extractToolUses(turn1Resp.content());
        assertFalse(
                toolUses.isEmpty(),
                () -> targetName + " [tool_roundtrip/turn1]: expected at least one ToolUse block");

        boolean hasValidWeatherCall = false;
        List<ContentBlock> toolResultBlocks = new ArrayList<>(toolUses.size());
        for (ContentBlock.ToolUse tu : toolUses) {
            if (!tu.id().isEmpty() && "get_weather".equals(tu.name()) && tu.input() != null) {
                hasValidWeatherCall = true;
            }
            toolResultBlocks.add(new ContentBlock.ToolResult(tu.id(), TOOL_OUTPUT_OSLO, false));
        }
        assertTrue(
                hasValidWeatherCall,
                () ->
                        targetName
                                + " [tool_roundtrip/turn1]: expected ToolUse for 'get_weather'"
                                + " with non-empty id and JSON object input, got "
                                + toolUses);

        LlmRequest turn2Req =
                LlmRequest.builder(
                                model,
                                List.of(
                                        systemMsg,
                                        toolUserMsg,
                                        new Message(Role.ASSISTANT, turn1Resp.content()),
                                        new Message(Role.USER, toolResultBlocks)),
                                1024)
                        .tools(List.of(GET_WEATHER_TOOL))
                        .toolChoice(new ToolChoice.None())
                        .build();

        LlmResponse turn2Resp = chat.dispatch(turn2Req, CancellationToken.none());
        String turn2Text = concatText(turn2Resp.content()).trim();
        assertFalse(
                turn2Text.isEmpty(),
                () -> targetName + " [tool_roundtrip/turn2]: expected non-empty assistant text");
        assertNormalFinishReason(turn2Resp.finishReason(), targetName + " [tool_roundtrip/turn2]");
        reportOk(targetName, model, "tool_roundtrip", turn1Resp.usage(), turn2Resp.usage());

        // 4. structured_output
        LlmRequest structuredReq =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.system(SYSTEM_PROMPT),
                                        Message.user(
                                                "Return JSON with ok set to true and answer set to 42.")),
                                1024)
                        .responseFormat(
                                new ResponseFormat.JsonSchema("smoke_answer", SMOKE_ANSWER_SCHEMA))
                        .build();

        LlmResponse structuredResp = chat.dispatch(structuredReq, CancellationToken.none());
        String structuredText = concatText(structuredResp.content()).trim();
        assertFalse(
                structuredText.isEmpty(),
                () -> targetName + " [structured_output]: expected non-empty JSON text");
        JsonValue parsed = JsonCodec.parse(structuredText);
        JsonValue.JsonObject obj =
                parsed.asObject()
                        .orElseThrow(
                                () ->
                                        new AssertionError(
                                                targetName
                                                        + " [structured_output]: expected JSON"
                                                        + " object, got: "
                                                        + structuredText));
        assertNotNull(obj);
        assertEquals(
                Optional.of(Boolean.TRUE),
                obj.getBoolean("ok"),
                () ->
                        targetName
                                + " [structured_output]: expected ok=true, got: "
                                + structuredText);
        assertEquals(
                Optional.of(42L),
                obj.getLong("answer"),
                () ->
                        targetName
                                + " [structured_output]: expected answer=42, got: "
                                + structuredText);
        reportOk(targetName, model, "structured_output", structuredResp.usage());

        // prompt_cache, for anthropic (whose wire the flag changes), openai and gemini (which cache
        // a long prompt on their own). The same request twice; the second reads what the first
        // cached. OpenAI and Gemini cache as best effort, so a second call that reads nothing is
        // reported as not_cached there.
        if (promptCache.filter(EdgeVendor::promptCache).isPresent()) {
            boolean guaranteed = promptCache.get().cacheGuaranteed();
            LlmRequest cacheRequest =
                    LlmRequest.builder(
                                    model,
                                    List.of(
                                            Message.system(SYSTEM_PROMPT),
                                            Message.user(cachePrompt())),
                                    16)
                            .promptCaching(true)
                            .build();
            LlmResponse first = chat.dispatch(cacheRequest, CancellationToken.none());
            LlmResponse second = chat.dispatch(cacheRequest, CancellationToken.none());
            // A run just before this one may have written the cache that call 1 then reads.
            long written = total(TokenUsage::cacheWriteTokens, first.usage());
            assertTrue(
                    written + total(TokenUsage::cachedTokens, first.usage()) > 0 || !guaranteed,
                    () ->
                            targetName
                                    + " [prompt_cache]: expected cache_write_tokens or cached_tokens > 0"
                                    + " on call 1, got "
                                    + first.usage());
            long cached = total(TokenUsage::cachedTokens, second.usage());
            assertTrue(
                    (cached > 0 || !guaranteed) && cached <= total(TokenUsage::inputTokens, second.usage()),
                    () ->
                            targetName
                                    + " [prompt_cache]: expected 0 < cached_tokens <= input_tokens"
                                    + " on call 2, got "
                                    + second.usage());
            System.out.println(
                    "[smoke] target="
                            + targetName
                            + " model="
                            + model
                            + " check=prompt_cache ok input_tokens="
                            + total(TokenUsage::inputTokens, first.usage(), second.usage())
                            + " output_tokens="
                            + total(TokenUsage::outputTokens, first.usage(), second.usage())
                            + " cached_tokens="
                            + total(TokenUsage::cachedTokens, first.usage(), second.usage())
                            + (cached == 0 ? " not_cached" : ""));
        }

        // list_models
        List<ModelInfo> models = provider.listModels();
        assertFalse(models.isEmpty(), () -> targetName + " [list_models]: expected at least one model");
        for (ModelInfo info : models) {
            assertFalse(
                    info.id().isBlank(), () -> targetName + " [list_models]: expected a non-empty id");
        }
        if (Set.of("anthropic", "gemini", "openrouter").contains(targetName)) {
            assertTrue(
                    models.stream().anyMatch(info -> info.contextWindow() != null),
                    () -> targetName + " [list_models]: expected a published context window");
        }
        System.out.println(
                "[smoke] target="
                        + targetName
                        + " model="
                        + model
                        + " check=list_models ok models="
                        + models.size());
    }

    /** The total of one count over the usages that report it. */
    private static long total(Function<TokenUsage, Long> count, TokenUsage... usages) {
        return Stream.of(usages)
                .filter(Objects::nonNull)
                .map(count)
                .filter(Objects::nonNull)
                .mapToLong(Long::longValue)
                .sum();
    }

    /** Reports a passed check with the tokens of its calls, in the line every runner prints. */
    private static void reportOk(
            String targetName, String model, String check, TokenUsage... usages) {
        long in = total(TokenUsage::inputTokens, usages);
        long out = total(TokenUsage::outputTokens, usages);
        System.out.println(
                "[smoke] target="
                        + targetName
                        + " model="
                        + model
                        + " check="
                        + check
                        + " ok input_tokens="
                        + in
                        + " output_tokens="
                        + out);
    }

    /**
     * Prints one line per attempt the retry policy retried, so a run shows how it rode out a busy
     * vendor.
     */
    private record RetryReporter(String target) implements LlmObserver {
        @Override
        public void onAttemptEnd(AttemptEndEvent event) {
            RetryWait retry = event.retry();
            Integer status = event.httpStatus();
            System.out.println(
                    "[smoke] attempt target="
                            + target
                            + " attempt="
                            + event.attempt()
                            + " status="
                            + (status == null ? "none" : status.toString())
                            + " duration_ms="
                            + event.durationMs()
                            + (retry == null
                                    ? ""
                                    : " delay_ms=" + retry.delayMs() + " source=" + retry.source().wireValue()));
        }

        @Override
        public void onCallEnd(CallEndEvent event) {
            System.out.println(
                    "[smoke] call target="
                            + target
                            + " operation="
                            + event.operation().wireValue()
                            + " outcome="
                            + event.outcome().wireValue()
                            + " attempts="
                            + event.attempts()
                            + " duration_ms="
                            + event.durationMs());
        }
    }

    /**
     * The options a smoke target runs with: {@link ResilientRetry}, as a caller that wants to ride
     * out a busy vendor would choose, and an observer that reports each retry.
     */
    private static ClientOptions smokeOptions(String target) {
        return ClientOptions.builder()
                .retryPolicy(new ResilientRetry())
                .observer(new RetryReporter(target))
                .build();
    }

    // -----------------------------------------------------------------------------------------
    // Edge checks (Anthropic, OpenAI, Gemini and OpenRouter): every request feature the adapter
    // maps, run live once per language after the shared checks. `recorded` keeps the replies of
    // requests built from fixed inputs; `direct` serves the calls whose request carries an earlier
    // reply (or a stream), and `badKey` holds a credential the vendor refuses.

    /** A provider for {@code vendor} at {@code baseUrl} (its own when null) with a refused key. */
    private static Provider badKeyProvider(EdgeVendor vendor, String baseUrl) {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder(vendor.badKeyProfile(), vendor.kind())
                                .baseUrl(baseUrl)
                                .build());
        try (ProviderCredential credential = ProviderCredential.apiKey(vendor.badKey())) {
            return LlmProviders.create(profile, credential);
        }
    }

    /**
     * A {@code 400} saying the model does not accept a request feature: the vendor's choice per
     * model, reported as {@code refused_by_model} rather than failed.
     */
    private static boolean refusedByModel(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Status(var stated, var message) -> {
                int status = stated == null ? 0 : stated;
                String m = message.toLowerCase(Locale.ROOT);
                yield status == 400
                                && (m.contains("not supported")
                                        || m.contains("does not support")
                                        || m.contains("deprecated")
                                        || m.contains("cannot be disabled"))
                        // OpenRouter, for a model none of whose hosts takes the input.
                        || status == 404 && m.contains("no endpoints found that support");
            }
            case LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.RateLimited _,
                    LlmProviderError.Transient _,
                    LlmProviderError.UpstreamTimeout _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Http _,
                    LlmProviderError.Internal _ -> false;
        };
    }

    /** The HTTP status of a {@link LlmProviderError.Status}, or 0 for every other error. */
    private static int statusOf(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Status(var status, _) -> status == null ? 0 : status;
            case LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.RateLimited _,
                    LlmProviderError.Transient _,
                    LlmProviderError.UpstreamTimeout _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Http _,
                    LlmProviderError.Internal _ -> 0;
        };
    }

    private static boolean isCancelled(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Cancelled _ -> true;
            case LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.RateLimited _,
                    LlmProviderError.Transient _,
                    LlmProviderError.UpstreamTimeout _,
                    LlmProviderError.Status _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Http _,
                    LlmProviderError.Internal _ -> false;
        };
    }

    private static void reportRefused(
            String targetName, String model, String check, LlmProviderException e) {
        System.out.println(
                "[smoke] target="
                        + targetName
                        + " model="
                        + model
                        + " check="
                        + check
                        + " ok refused_by_model ("
                        + e.getMessage()
                        + ")");
    }

    /**
     * One line for a check that sends one request per parameter value: which were accepted
     * ({@code :ok}), refused by the model ({@code :refused}) or refused before the network ({@code
     * :preflight}).
     */
    private static void reportParams(
            String targetName,
            String model,
            String check,
            List<TokenUsage> usages,
            List<String> seen) {
        TokenUsage[] counted = usages.toArray(TokenUsage[]::new);
        long in = total(TokenUsage::inputTokens, counted);
        long out = total(TokenUsage::outputTokens, counted);
        System.out.println(
                "[smoke] target="
                        + targetName
                        + " model="
                        + model
                        + " check="
                        + check
                        + " ok input_tokens="
                        + in
                        + " output_tokens="
                        + out
                        + " "
                        + String.join(",", seen));
    }

    private static AssertionError edgeFailure(String targetName, String check, String message) {
        return new AssertionError(targetName + " [" + check + "]: " + message);
    }

    private static AssertionError edgeFailure(
            String targetName, String check, String message, Throwable cause) {
        return new AssertionError(targetName + " [" + check + "]: " + message, cause);
    }

    /**
     * {@code tck/smoke-tools.json}: a tool list as an MCP server returns it, a task, and the
     * results.
     */
    private static JsonValue.JsonObject smokeTools() {
        return smokeDoc("tck/smoke-tools.json");
    }

    /**
     * {@code tck/smoke-media.json}: a question about an image and a PDF, and what the answer
     * names.
     */
    private static JsonValue.JsonObject smokeMedia() {
        return smokeDoc("tck/smoke-media.json");
    }

    private static JsonValue.JsonObject smokeDoc(String file) {
        try {
            return JsonCodec.parse(
                            Files.readString(TckServerGuard.repoRoot().resolve(file)))
                    .asObject()
                    .orElseThrow();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static MediaSource base64Source(JsonValue.JsonObject part) {
        return MediaSource.base64(
                part.getString("media_type").orElseThrow(), part.getString("data").orElseThrow());
    }

    private static void mediaInput(
            Provider direct, String targetName, String model, CancellationToken cancel) {
        JsonValue.JsonObject media = smokeMedia();
        JsonValue.JsonObject document = media.getObject("document").orElseThrow();
        Message question =
                new Message(
                        Role.USER,
                        List.of(
                                ContentBlock.image(
                                        base64Source(media.getObject("image").orElseThrow())),
                                ContentBlock.document(
                                        base64Source(document),
                                        document.getString("filename").orElseThrow()),
                                ContentBlock.text(media.getString("question").orElseThrow())));
        LlmResponse resp;
        try {
            resp =
                    direct.chat().orElseThrow().dispatch(
                            LlmRequest.builder(model, List.of(question), 1024).build(), cancel);
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "media_input", "dispatch failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "media_input", e);
            return;
        }
        String text = resp.text().toLowerCase(Locale.ROOT);
        for (JsonValue word : media.getArray("answer_contains").orElseThrow().elements()) {
            if (!text.contains(word.asString().orElseThrow())) {
                throw edgeFailure(targetName, "media_input", "unexpected answer " + text);
            }
        }
        reportOk(targetName, model, "media_input", resp.usage());
    }

    private static void toolMedia(
            Provider direct, String targetName, String model, CancellationToken cancel) {
        Chat directChat = direct.chat().orElseThrow();
        JsonValue.JsonObject media = smokeMedia();
        JsonValue.JsonObject tool = media.getObject("tool").orElseThrow();
        ToolDefinition look =
                new ToolDefinition(
                        tool.getString("name").orElseThrow(),
                        tool.getString("description").orElseThrow(),
                        tool.getObject("input_schema").orElseThrow());
        List<Message> messages = new ArrayList<>();
        messages.add(Message.user(media.getString("tool_question").orElseThrow()));
        LlmResponse turn1;
        try {
            turn1 =
                    directChat.dispatch(
                            LlmRequest.builder(model, List.copyOf(messages), 1024)
                                    .tools(List.of(look))
                                    .build(),
                            cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "tool_media", "turn 1 dispatch failed: " + e.getMessage(), e);
        }
        ContentBlock.Image picture =
                ContentBlock.image(base64Source(media.getObject("image").orElseThrow()));
        List<ContentBlock.ToolResult> results =
                turn1.toolUses().stream()
                        .map(call -> ContentBlock.toolResult(call.id(), "", List.of(picture)))
                        .toList();
        if (results.isEmpty()) {
            throw edgeFailure(targetName, "tool_media", "turn 1 called no tool");
        }
        messages.add(turn1.toAssistantMessage());
        messages.add(Message.toolResults(results));
        LlmResponse turn2;
        try {
            turn2 =
                    directChat.dispatch(
                            LlmRequest.builder(model, List.copyOf(messages), 1024)
                                    .tools(List.of(look))
                                    .build(),
                            cancel);
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "tool_media", "turn 2 dispatch failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "tool_media", e);
            return;
        }
        String text = turn2.text().toLowerCase(Locale.ROOT);
        for (JsonValue word : media.getArray("tool_answer_contains").orElseThrow().elements()) {
            if (!text.contains(word.asString().orElseThrow())) {
                throw edgeFailure(targetName, "tool_media", "unexpected answer " + text);
            }
        }
        reportOk(targetName, model, "tool_media", turn1.usage(), turn2.usage());
    }

    /** A public MCP server that takes no token, which every provider with MCP servers can reach. */
    private static final String MCP_SERVER_URL = "https://developers.openai.com/mcp";

    /** The server's name: Gemini takes no {@code -} in it. */
    private static final String MCP_SERVER_NAME = "openai_docs";

    /**
     * The provider lists a public MCP server's tools and calls them itself; the answer then goes
     * back whole for a second turn, which the vendor must take.
     */
    private static void mcp(
            Provider direct, String targetName, String model, CancellationToken cancel) {
        Chat directChat = direct.chat().orElseThrow();
        List<Message> messages = new ArrayList<>();
        messages.add(
                Message.user(
                        "Use the docs server to find what the Responses API is. Answer in one"
                                + " sentence."));
        LlmResponse turn1;
        try {
            turn1 = directChat.dispatch(mcpRequest(model, messages), cancel);
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "mcp", "turn 1 dispatch failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "mcp", e);
            return;
        }
        if (!hasProviderTool(turn1)) {
            throw edgeFailure(targetName, "mcp", "turn 1 has no provider_tool block");
        }
        if (turn1.text().isBlank()) {
            throw edgeFailure(targetName, "mcp", "turn 1 has no text");
        }
        messages.add(turn1.toAssistantMessage());
        messages.add(Message.user("Now name one built-in tool of that API, in a few words."));
        LlmResponse turn2;
        try {
            turn2 = directChat.dispatch(mcpRequest(model, messages), cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "mcp", "turn 2 dispatch failed: " + e.getMessage(), e);
        }
        if (turn2.text().isBlank()) {
            throw edgeFailure(targetName, "mcp", "turn 2 has no text");
        }
        reportOk(targetName, model, "mcp", turn1.usage(), turn2.usage());
    }

    private static LlmRequest mcpRequest(String model, List<Message> messages) {
        return LlmRequest.builder(model, messages, 4096)
                .providerTools(
                        List.of(
                                ProviderTool.mcp(
                                        List.of(new McpServer(MCP_SERVER_NAME, MCP_SERVER_URL)))))
                .build();
    }

    /** The schema of the deferred tools beside the weather tool. */
    private static final JsonValue CITY_SCHEMA =
            JsonCodec.parse(
                    """
                    {
                      "type": "object",
                      "properties": { "city": { "type": "string" } },
                      "required": ["city"],
                      "additionalProperties": false
                    }
                    """);

    /**
     * Three deferred tools behind the provider's tool search; the model must find and call the
     * weather tool, and the answer goes back whole with the result. OpenAI takes the call back only
     * with its namespace.
     */
    private static void toolSearch(
            Provider direct, String targetName, String model, CancellationToken cancel) {
        Chat directChat = direct.chat().orElseThrow();
        List<ToolDefinition> tools =
                List.of(
                        GET_WEATHER_TOOL.withDeferLoading(true),
                        new ToolDefinition(
                                        "get_stock_price",
                                        "Return the price of a stock.",
                                        CITY_SCHEMA)
                                .withDeferLoading(true),
                        new ToolDefinition("send_email", "Send an email.", CITY_SCHEMA)
                                .withDeferLoading(true));
        List<Message> messages = new ArrayList<>();
        messages.add(Message.user("What is the weather in Oslo? Use your tools."));
        LlmResponse turn1;
        try {
            turn1 = directChat.dispatch(toolSearchRequest(model, messages, tools), cancel);
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "tool_search", "turn 1 dispatch failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "tool_search", e);
            return;
        }
        if (!hasProviderTool(turn1)) {
            throw edgeFailure(targetName, "tool_search", "turn 1 has no provider_tool block");
        }
        ContentBlock.ToolUse call =
                turn1.toolUses().stream()
                        .filter(tu -> "get_weather".equals(tu.name()))
                        .findFirst()
                        .orElseThrow(
                                () ->
                                        edgeFailure(
                                                targetName,
                                                "tool_search",
                                                "turn 1 did not call get_weather"));
        messages.add(turn1.toAssistantMessage());
        messages.add(
                Message.toolResults(List.of(ContentBlock.toolResult(call.id(), "Sunny, 3 C"))));
        LlmResponse turn2;
        try {
            turn2 = directChat.dispatch(toolSearchRequest(model, messages, tools), cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "tool_search", "turn 2 dispatch failed: " + e.getMessage(), e);
        }
        if (turn2.text().isBlank()) {
            throw edgeFailure(targetName, "tool_search", "turn 2 has no text");
        }
        reportOk(targetName, model, "tool_search", turn1.usage(), turn2.usage());
    }

    private static LlmRequest toolSearchRequest(
            String model, List<Message> messages, List<ToolDefinition> tools) {
        return LlmRequest.builder(model, messages, 1024)
                .tools(tools)
                .providerTools(List.of(ProviderTool.toolSearch()))
                .build();
    }

    private static boolean hasProviderTool(LlmResponse resp) {
        return resp.content().stream().anyMatch(ContentBlock.ProviderTool.class::isInstance);
    }

    /** Whether the answer names a source; one without a web address or outside its text fails. */
    private static boolean checkCitations(LlmResponse resp, String targetName) {
        boolean cited = false;
        for (ContentBlock block : resp.content()) {
            if (!(block instanceof ContentBlock.Text(var text, var citations, _, _))) {
                continue;
            }
            long length = text.codePoints().count();
            for (Citation citation : citations) {
                cited = true;
                Long end = citation.end();
                String url = citation.url();
                if (url == null || !url.startsWith("http") || (end != null && end > length)) {
                    throw edgeFailure(
                            targetName,
                            "web_search",
                            citation + " does not fit a text of " + length);
                }
            }
        }
        return cited;
    }

    /**
     * The provider searches by itself, with a tool of the caller in the same request; the streamed
     * answer then goes back whole, so the vendor checks its own blocks.
     */
    private static void webSearch(
            EdgeVendor vendor,
            Provider direct,
            String targetName,
            String model,
            CancellationToken cancel) {
        Message question =
                Message.user(
                        "Search the web for the newest stable version of the Rust programming"
                                + " language. Answer in one sentence.");
        ProviderTool.WebSearch search = ProviderTool.webSearch();
        if (targetName.equals("gemini")) {
            search =
                    search.withTimeRange(
                            new TimeRange("2026-10-01T00:00:00Z", "2026-12-01T00:00:00Z"));
        }
        LlmResponse turn1;
        try {
            turn1 =
                    streamCollect(direct, searchRequest(model, List.of(question), search), cancel)
                            .response();
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "web_search", "turn 1 stream failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "web_search", e);
            return;
        }
        boolean cited = checkCitations(turn1, targetName);
        if (cited && vendor.providerToolBlocks() && !hasProviderTool(turn1)) {
            throw edgeFailure(targetName, "web_search", "sources without a provider_tool block");
        }
        if (turn1.text().isBlank()) {
            throw edgeFailure(targetName, "web_search", "turn 1 returned empty text");
        }
        List<Message> again =
                List.of(
                        question,
                        turn1.toAssistantMessage(),
                        Message.user("Say that again in Norwegian."));
        LlmResponse turn2;
        try {
            turn2 = direct.chat().orElseThrow().dispatch(
                                    searchRequest(model, again, ProviderTool.webSearch()), cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "web_search", "turn 2 dispatch failed: " + e.getMessage(), e);
        }
        if (turn2.text().isBlank()) {
            throw edgeFailure(targetName, "web_search", "turn 2 returned empty text");
        }
        if (cited) {
            reportOk(targetName, model, "web_search", turn1.usage(), turn2.usage());
        } else {
            reportParams(
                    targetName,
                    model,
                    "web_search",
                    Arrays.asList(turn1.usage(), turn2.usage()),
                    List.of("not_cited"));
        }
    }

    private static LlmRequest searchRequest(
            String model, List<Message> messages, ProviderTool.WebSearch search) {
        return LlmRequest.builder(model, messages, 4096)
                .tools(List.of(GET_WEATHER_TOOL))
                .providerTools(List.of(search))
                .build();
    }

    /** The provider reads a page by its address. */
    private static void webFetch(
            EdgeVendor vendor,
            Provider direct,
            String targetName,
            String model,
            CancellationToken cancel) {
        LlmRequest request =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.user(
                                                "Fetch https://example.com and quote the heading of"
                                                        + " the page.")),
                                4096)
                        .providerTools(List.of(ProviderTool.webFetch()))
                        .build();
        LlmResponse resp;
        try {
            resp = direct.chat().orElseThrow().dispatch(request, cancel);
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(targetName, "web_fetch", "dispatch failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "web_fetch", e);
            return;
        }
        if (!resp.text().toLowerCase(Locale.ROOT).contains("example domain")) {
            throw edgeFailure(targetName, "web_fetch", "unexpected answer " + resp.text());
        }
        if (vendor.providerToolBlocks() && !hasProviderTool(resp)) {
            throw edgeFailure(targetName, "web_fetch", "no provider_tool block");
        }
        reportOk(targetName, model, "web_fetch", resp.usage());
    }

    /**
     * The provider runs code the model writes; the streamed answer then goes back whole, with its
     * container where the provider names one.
     */
    private static void codeExecution(
            EdgeVendor vendor,
            Provider direct,
            String targetName,
            String model,
            CancellationToken cancel) {
        Message question =
                Message.user(
                        "Use code execution to add up the first 20 prime numbers. Reply with only"
                                + " the number.");
        LlmResponse turn1;
        try {
            turn1 =
                    streamCollect(
                                    direct,
                                    codeRequest(
                                            model,
                                            List.of(question),
                                            ProviderTool.codeExecution()),
                                    cancel)
                            .response();
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "code_execution", "turn 1 stream failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "code_execution", e);
            return;
        }
        if (!turn1.text().contains("639") || !hasProviderTool(turn1)) {
            throw edgeFailure(
                    targetName,
                    "code_execution",
                    "expected 639 and a provider_tool block, got " + turn1.text());
        }
        String container = turn1.containerId();
        if (container == null && vendor.kind() != ProviderKind.GEMINI) {
            throw edgeFailure(targetName, "code_execution", "no container id");
        }
        List<Message> again =
                List.of(
                        question,
                        turn1.toAssistantMessage(),
                        Message.user(
                                "Now use code execution to subtract 39 from it. Reply with only the"
                                        + " number."));
        LlmResponse turn2;
        try {
            turn2 =
                    direct.chat().orElseThrow().dispatch(
                            codeRequest(model, again, new ProviderTool.CodeExecution(container)),
                            cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "code_execution", "turn 2 dispatch failed: " + e.getMessage(), e);
        }
        if (!turn2.text().contains("600")) {
            throw edgeFailure(
                    targetName, "code_execution", "expected 600, got " + turn2.text());
        }
        reportOk(targetName, model, "code_execution", turn1.usage(), turn2.usage());
    }

    /**
     * The model asks for a screenshot by its provider's own tool, streamed; the call then goes back
     * whole with a picture as the answer. Gemini wants the page's address beside it.
     */
    private static void computerUse(
            EdgeVendor vendor,
            Provider direct,
            String targetName,
            String model,
            CancellationToken cancel) {
        JsonValue.JsonObject media = smokeMedia();
        Message question = Message.user(media.getString("screen_question").orElseThrow());
        LlmResponse turn1;
        try {
            turn1 =
                    streamCollect(direct, screenRequest(model, List.of(question)), cancel)
                            .response();
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "computer_use", "turn 1 stream failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "computer_use", e);
            return;
        }
        List<ContentBlock.ToolUse> calls = turn1.toolUses();
        boolean gemini = vendor.kind() == ProviderKind.GEMINI;
        if (calls.isEmpty()
                || calls.stream().anyMatch(call -> (call.toolset() == null) != gemini)) {
            throw edgeFailure(
                    targetName, "computer_use", "turn 1 made no marked call: " + turn1.content());
        }
        ContentBlock.Image picture =
                ContentBlock.image(base64Source(media.getObject("image").orElseThrow()));
        JsonValue.JsonObject page =
                gemini ? JsonValue.objectBuilder().put("url", "https://example.com/").build() : null;
        List<ContentBlock.ToolResult> results =
                calls.stream()
                        .map(
                                call ->
                                        new ContentBlock.ToolResult(
                                                call.id(), "", false, List.of(picture), page))
                        .toList();
        LlmResponse turn2;
        try {
            turn2 =
                    direct.chat().orElseThrow().dispatch(
                            screenRequest(
                                    model,
                                    List.of(
                                            question,
                                            turn1.toAssistantMessage(),
                                            Message.toolResults(results))),
                            cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "computer_use", "turn 2 dispatch failed: " + e.getMessage(), e);
        }
        String text = turn2.text().toLowerCase(Locale.ROOT);
        for (JsonValue word : media.getArray("tool_answer_contains").orElseThrow().elements()) {
            if (!text.contains(word.asString().orElseThrow())) {
                throw edgeFailure(targetName, "computer_use", "unexpected answer " + text);
            }
        }
        reportOk(targetName, model, "computer_use", turn1.usage(), turn2.usage());
    }

    private static LlmRequest screenRequest(String model, List<Message> messages) {
        return LlmRequest.builder(model, messages, 2048)
                .computerUse(new ComputerUse(ComputerEnvironment.BROWSER))
                .build();
    }

    private static LlmRequest codeRequest(
            String model, List<Message> messages, ProviderTool.CodeExecution tool) {
        return LlmRequest.builder(model, messages, 4096).providerTools(List.of(tool)).build();
    }

    private static List<JsonValue.JsonObject> objects(JsonValue.JsonObject doc, String key) {
        return doc.getArray(key).orElseThrow().elements().stream()
                .map(item -> item.asObject().orElseThrow())
                .toList();
    }

    private static List<ToolDefinition> toolDefinitions(JsonValue.JsonObject doc) {
        return objects(doc, "tools").stream()
                .map(
                        tool ->
                                new ToolDefinition(
                                        tool.getString("name").orElseThrow(),
                                        tool.getString("description").orElseThrow(),
                                        tool.getObject("inputSchema").orElseThrow()))
                .toList();
    }

    /** The first scripted result for the tool, with the id the call asks for if it names one. */
    private static ContentBlock.ToolResult scriptedResult(
            JsonValue.JsonObject doc, ContentBlock.ToolUse call) {
        for (JsonValue.JsonObject result : objects(doc, "results")) {
            Optional<Long> id = result.getLong("id");
            if (result.getString("name").orElseThrow().equals(call.name())
                    && (id.isEmpty() || id.equals(call.input().getLong("id")))) {
                return new ContentBlock.ToolResult(
                        call.id(),
                        result.getString("text").orElseThrow(),
                        result.getBoolean("isError").orElseThrow());
            }
        }
        return ContentBlock.toolError(call.id(), "Unknown tool");
    }

    private static LlmRequest.Builder weatherRequest(String model, String prompt, int maxTokens) {
        return LlmRequest.builder(
                        model, List.of(Message.system(SYSTEM_PROMPT), Message.user(prompt)), maxTokens)
                .tools(List.of(GET_WEATHER_TOOL));
    }

    /** The sampling checks' request; a thinking model spends output tokens on thoughts before it answers. */
    private static LlmRequest.Builder pongRequest(String model) {
        return LlmRequest.builder(
                model, List.of(Message.system(SYSTEM_PROMPT), Message.user(PONG_PROMPT)), 1024);
    }

    /** A streamed reply, assembled, and the kinds of the notable chunks it carried in order. */
    private record Streamed(LlmResponse response, List<String> seen) {}

    private static Streamed streamCollect(
            Provider provider, LlmRequest request, CancellationToken cancel) {
        StreamAggregator aggregator = new StreamAggregator();
        List<String> seen = new ArrayList<>();
        try (ChunkStream stream = provider.chat().orElseThrow().dispatchStream(request, cancel)) {
            for (Optional<StreamingChunk> item = stream.next();
                    item.isPresent();
                    item = stream.next()) {
                StreamingChunk chunk = item.get();
                String kind =
                        switch (chunk) {
                            case StreamingChunk.ThinkingDelta _ -> "thinking_delta";
                            case StreamingChunk.ThinkingSignature _ -> "thinking_signature";
                            case StreamingChunk.ThinkingEncrypted _ -> "thinking_encrypted";
                            case StreamingChunk.ToolUseStart _ -> "tool_use_start";
                            case StreamingChunk.ToolUseDelta _ -> "tool_use_delta";
                            case StreamingChunk.ToolUseSignature _ -> "tool_use_signature";
                            case StreamingChunk.TextDelta _,
                                    StreamingChunk.TextSignature _,
                                    StreamingChunk.TextStop _,
                                    StreamingChunk.ThinkingStop _,
                                    StreamingChunk.CitationChunk _,
                                    StreamingChunk.ProviderTool _,
                                    StreamingChunk.RedactedThinking _,
                                    StreamingChunk.ToolUseStop _,
                                    StreamingChunk.MessageDelta _,
                                    StreamingChunk.ModelId _,
                                    StreamingChunk.UpstreamRouteChunk _ -> "";
                        };
                if (!kind.isEmpty()) {
                    seen.add(kind);
                }
                aggregator.push(chunk);
            }
            return new Streamed(aggregator.finalizeResponse(), seen);
        } catch (AggregatorException e) {
            throw new LlmProviderError.Parse("aggregator: " + e.getMessage()).toException();
        }
    }

    /** The {@code structured_reasoning} reply: JSON with {@code ok} true and {@code answer} 42. */
    private static void checkStructuredReasoning(
            LlmResponse structuredResp, String targetName, String model) {
        String structuredText = concatText(structuredResp.content()).trim();
        JsonValue.JsonObject structured;
        try {
            structured =
                    JsonCodec.parse(structuredText)
                            .asObject()
                            .orElseThrow(
                                    () ->
                                            edgeFailure(
                                                    targetName,
                                                    "structured_reasoning",
                                                    "unexpected JSON " + structuredText));
        } catch (RuntimeException e) {
            throw edgeFailure(
                    targetName,
                    "structured_reasoning",
                    "reply is not JSON: " + e.getMessage(),
                    e);
        }
        if (!structured.getBoolean("ok").equals(Optional.of(Boolean.TRUE))
                || !structured.getLong("answer").equals(Optional.of(42L))) {
            throw edgeFailure(
                    targetName, "structured_reasoning", "unexpected JSON " + structuredText);
        }
        reportOk(targetName, model, "structured_reasoning", structuredResp.usage());
    }

    /**
     * Turn 2 of {@code thinking_replay}: checks that turn 1 carried replayable thinking and a tool
     * call, then replays it verbatim with the tool result.
     */
    private static void thinkingReplay(
            EdgeVendor vendor,
            Provider direct,
            LlmRequest replayTurn1,
            Streamed replay1,
            String targetName,
            String model) {
        List<ContentBlock> turn1Content = replay1.response().content();
        boolean proof =
                switch (vendor.thinkingProof()) {
                    case SIGNATURE ->
                            turn1Content.stream()
                                    .anyMatch(
                                            b ->
                                                    b instanceof ContentBlock.Thinking t
                                                            && !Objects.requireNonNullElse(
                                                                            t.signature(), "")
                                                                    .isEmpty());
                    case ENCRYPTED ->
                            turn1Content.stream()
                                    .anyMatch(
                                            b ->
                                                    b instanceof ContentBlock.Thinking t
                                                            && !Objects.requireNonNullElse(
                                                                            t.encrypted(), "")
                                                                    .isEmpty());
                    case TOOL_SIGNATURE ->
                            turn1Content.stream()
                                    .anyMatch(
                                            b ->
                                                    b instanceof ContentBlock.ToolUse u
                                                            && !Objects.requireNonNullElse(
                                                                            u.signature(), "")
                                                                    .isEmpty());
                };
        String chunk =
                switch (vendor.thinkingProof()) {
                    case SIGNATURE -> "thinking_signature";
                    case ENCRYPTED -> "thinking_encrypted";
                    case TOOL_SIGNATURE -> "tool_use_signature";
                };
        List<ContentBlock.ToolUse> replayCalls = replay1.response().toolUses();
        boolean notReasoned =
                vendor.reasoningOptional()
                        && replay1.response().content().stream()
                                .noneMatch(b -> b instanceof ContentBlock.Thinking);
        if ((!notReasoned && (!proof || !replay1.seen().contains(chunk)))
                || replayCalls.isEmpty()) {
            throw edgeFailure(
                    targetName,
                    "thinking_replay",
                    "expected replayable thinking ("
                            + chunk
                            + ") and a tool call, saw "
                            + replay1.seen()
                            + " and "
                            + replayCalls.size()
                            + " calls");
        }
        List<ContentBlock.ToolResult> replayResults = new ArrayList<>();
        for (ContentBlock.ToolUse call : replayCalls) {
            replayResults.add(ContentBlock.toolResult(call.id(), TOOL_OUTPUT_OSLO));
        }
        List<Message> replayMessages = new ArrayList<>(replayTurn1.messages());
        replayMessages.add(replay1.response().toAssistantMessage());
        replayMessages.add(Message.toolResults(replayResults));
        LlmRequest replayTurn2 =
                LlmRequest.builder(model, replayMessages, 4096)
                        .tools(List.of(GET_WEATHER_TOOL))
                        .toolChoice(new ToolChoice.Auto())
                        .reasoning(ReasoningEffort.HIGH)
                        .build();
        LlmResponse replayResp2;
        try {
            replayResp2 = direct.chat().orElseThrow().dispatch(replayTurn2, CancellationToken.none());
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "thinking_replay", "turn 2 failed: " + e.getMessage(), e);
        }
        if (concatText(replayResp2.content()).isBlank()) {
            throw edgeFailure(targetName, "thinking_replay", "turn 2 returned no text");
        }
        if (notReasoned) {
            reportParams(
                    targetName,
                    model,
                    "thinking_replay",
                    Arrays.asList(replay1.response().usage(), replayResp2.usage()),
                    List.of("not_reasoned"));
        } else {
            reportOk(
                    targetName,
                    model,
                    "thinking_replay",
                    replay1.response().usage(),
                    replayResp2.usage());
        }
    }

    /**
     * Runs the edge checks of {@code vendor} in order: {@code unicode}, {@code reasoning}, {@code
     * max_tokens}, {@code sampling}, {@code structured_reasoning}, {@code tool_choice_required},
     * {@code parallel_tools}, {@code stream_tool}, {@code thinking_replay}, {@code cancel_stream},
     * {@code embeddings}, {@code transcription}, {@code image}, {@code speech}, {@code
     * speech_stream}, {@code decisions}, {@code error_unknown_model} and {@code error_bad_key}.
     */
    private static void runEdges(
            EdgeVendor vendor,
            Provider recorded,
            Provider direct,
            Provider badKey,
            String targetName,
            String model) {
        Chat recordedChat = recorded.chat().orElseThrow();
        CancellationToken cancel = CancellationToken.none();

        // unicode: non-ASCII and escaped characters out and back.
        LlmRequest unicodeReq =
                LlmRequest.builder(
                                model,
                                List.of(Message.system(SYSTEM_PROMPT), Message.user(UNICODE_PROMPT)),
                                // Room for a model that reasons by default before it answers.
                                1024)
                        .build();
        LlmResponse unicodeResp;
        try {
            unicodeResp = recordedChat.dispatch(unicodeReq, cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "unicode", "dispatch failed: " + e.getMessage(), e);
        }
        String unicodeText = concatText(unicodeResp.content());
        for (String needle : UNICODE_NEEDLES) {
            if (!unicodeText.contains(needle)) {
                throw edgeFailure(
                        targetName, "unicode", "reply lacks " + needle + ": " + unicodeText);
            }
        }
        reportOk(targetName, model, "unicode", unicodeResp.usage());

        // reasoning: every level, one call each; `none` sends thinking disabled, so its reply
        // holds no thinking (Gemini refuses `none` before the network). A model may refuse any
        // level.
        List<TokenUsage> reasoningUsage = new ArrayList<>();
        List<String> reasoningSeen = new ArrayList<>();
        for (ReasoningLevel level : REASONING_LEVELS) {
            LlmRequest req =
                    LlmRequest.builder(
                                    model,
                                    List.of(
                                            Message.system(SYSTEM_PROMPT),
                                            Message.user(PONG_PROMPT)),
                                    256)
                            .reasoning(level.effort())
                            .build();
            boolean preflight = level.effort() == ReasoningEffort.NONE && vendor.nonePreflight();
            LlmResponse resp;
            try {
                resp = recordedChat.dispatch(req, cancel);
            } catch (LlmProviderException e) {
                if (preflight) {
                    if (!(e.error() instanceof LlmProviderError.Configuration)) {
                        throw edgeFailure(
                                targetName,
                                "reasoning",
                                level.name()
                                        + " expected a configuration refusal, got "
                                        + e.error(),
                                e);
                    }
                    reasoningSeen.add(level.name() + ":preflight");
                    continue;
                }
                if (!refusedByModel(e.error())) {
                    throw edgeFailure(
                            targetName,
                            "reasoning",
                            level.name() + " dispatch failed: " + e.getMessage(),
                            e);
                }
                reasoningSeen.add(level.name() + ":refused");
                continue;
            }
            if (preflight) {
                throw edgeFailure(
                        targetName,
                        "reasoning",
                        level.name() + " expected a configuration refusal, got a reply");
            }
            if (level.effort() == ReasoningEffort.NONE
                    && resp.content().stream().anyMatch(b -> b instanceof ContentBlock.Thinking)) {
                throw edgeFailure(targetName, "reasoning", "none returned thinking");
            }
            reasoningSeen.add(level.name() + ":ok");
            reasoningUsage.add(resp.usage());
        }
        reportParams(targetName, model, "reasoning", reasoningUsage, reasoningSeen);

        // max_tokens: a reply cut at the caller's limit finishes as max_tokens.
        LlmRequest maxTokensReq =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.system(SYSTEM_PROMPT),
                                        Message.user("Count from 1 to 50, separated by spaces.")),
                                vendor.minTokens())
                        .build();
        LlmResponse maxTokensResp;
        try {
            maxTokensResp = recordedChat.dispatch(maxTokensReq, cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "max_tokens", "dispatch failed: " + e.getMessage(), e);
        }
        if (!(maxTokensResp.finishReason() instanceof FinishReason.MaxTokens)) {
            throw edgeFailure(
                    targetName,
                    "max_tokens",
                    "expected finish_reason max_tokens, got " + maxTokensResp.finishReason());
        }
        reportOk(targetName, model, "max_tokens", maxTokensResp.usage());

        // sampling: temperature, top_p and top_k, one call each; a model may refuse any of them.
        record SamplingCase(String name, Sampling sampling) {}
        List<SamplingCase> samplingCases =
                List.of(
                        new SamplingCase("temperature", new Sampling(0.5, null, null)),
                        new SamplingCase("top_p", new Sampling(null, 0.9, null)),
                        new SamplingCase("top_k", new Sampling(null, null, 1)));
        List<TokenUsage> samplingUsage = new ArrayList<>();
        List<String> samplingSeen = new ArrayList<>();
        for (SamplingCase sc : samplingCases) {
            boolean preflight = vendor.samplingPreflight().contains(sc.name());
            LlmResponse resp;
            try {
                resp = recordedChat.dispatch(pongRequest(model).sampling(sc.sampling()).build(), cancel);
            } catch (LlmProviderException e) {
                if (preflight) {
                    if (!(e.error() instanceof LlmProviderError.Configuration)) {
                        throw edgeFailure(
                                targetName,
                                "sampling",
                                sc.name() + " expected a configuration refusal, got " + e.error(),
                                e);
                    }
                    samplingSeen.add(sc.name() + ":preflight");
                    continue;
                }
                if (!refusedByModel(e.error())) {
                    throw edgeFailure(
                            targetName,
                            "sampling",
                            sc.name() + " dispatch failed: " + e.getMessage(),
                            e);
                }
                samplingSeen.add(sc.name() + ":refused");
                continue;
            }
            if (preflight) {
                throw edgeFailure(
                        targetName,
                        "sampling",
                        sc.name() + " expected a configuration refusal, got a reply");
            }
            if (concatText(resp.content()).isBlank()) {
                throw edgeFailure(targetName, "sampling", sc.name() + " returned empty text");
            }
            samplingSeen.add(sc.name() + ":ok");
            samplingUsage.add(resp.usage());
        }
        reportParams(targetName, model, "sampling", samplingUsage, samplingSeen);

        // structured_reasoning: a JSON schema together with adaptive thinking, one output_config.
        LlmRequest structuredReq =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.system(SYSTEM_PROMPT),
                                        Message.user(
                                                "Return JSON with ok set to true and answer set to 42.")),
                                2048)
                        .reasoning(ReasoningEffort.LOW)
                        .responseFormat(
                                new ResponseFormat.JsonSchema("smoke_answer", SMOKE_ANSWER_SCHEMA))
                        .build();
        LlmResponse structuredResp = null;
        try {
            structuredResp = recordedChat.dispatch(structuredReq, cancel);
        } catch (LlmProviderException e) {
            if (!vendor.reasoningOptional() || !refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName,
                        "structured_reasoning",
                        "dispatch failed: " + e.getMessage(),
                        e);
            }
            reportRefused(targetName, model, "structured_reasoning", e);
        }
        if (structuredResp != null) {
            checkStructuredReasoning(structuredResp, targetName, model);
        }

        // tool_choice_required: the model must call a tool.
        try {
            LlmResponse resp =
                    recordedChat.dispatch(
                            weatherRequest(model, "What is the weather in Oslo right now?", 256)
                                    .toolChoice(new ToolChoice.Required())
                                    .build(),
                            cancel);
            if (resp.toolUses().isEmpty()
                    || !(resp.finishReason() instanceof FinishReason.ToolUse)) {
                throw edgeFailure(targetName, "tool_choice_required", "returned no tool call");
            }
            reportOk(targetName, model, "tool_choice_required", resp.usage());
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName,
                        "tool_choice_required",
                        "dispatch failed: " + e.getMessage(),
                        e);
            }
            reportRefused(targetName, model, "tool_choice_required", e);
        }

        // tool_choice_named: the model must call the named tool, though the question asks for another.
        JsonValue.JsonObject toolDoc = smokeTools();
        List<ToolDefinition> smokeTools = toolDefinitions(toolDoc);
        try {
            LlmResponse resp =
                    recordedChat.dispatch(
                            LlmRequest.builder(
                                            model,
                                            List.of(
                                                    Message.system(SYSTEM_PROMPT),
                                                    Message.user(NAMED_TOOL_PROMPT)),
                                            1024)
                                    .tools(smokeTools)
                                    .toolChoice(new ToolChoice.Tool("get-ticket"))
                                    .build(),
                            cancel);
            List<String> names = resp.toolUses().stream().map(ContentBlock.ToolUse::name).toList();
            if (!names.contains("get-ticket")
                    || !(resp.finishReason() instanceof FinishReason.ToolUse)) {
                throw edgeFailure(
                        targetName,
                        "tool_choice_named",
                        "expected a get-ticket call, got " + names);
            }
            reportOk(targetName, model, "tool_choice_named", resp.usage());
        } catch (LlmProviderException e) {
            if (!refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName, "tool_choice_named", "dispatch failed: " + e.getMessage(), e);
            }
            reportRefused(targetName, model, "tool_choice_named", e);
        }

        // parallel_tools: two tool calls in one reply, answered in one message with one result and
        // one error result.
        LlmRequest parallelTurn1 =
                weatherRequest(
                                model,
                                "Get the current weather for Oslo and for Bergen. Call get_weather"
                                        + " once for each city, both calls in this one reply.",
                                512)
                        .toolChoice(new ToolChoice.Auto())
                        .build();
        LlmResponse parallelResp1;
        try {
            parallelResp1 = recordedChat.dispatch(parallelTurn1, cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "parallel_tools", "turn 1 failed: " + e.getMessage(), e);
        }
        List<ContentBlock.ToolUse> parallelCalls = parallelResp1.toolUses();
        if (parallelCalls.size() < 2
                || parallelCalls.get(0).id().equals(parallelCalls.get(1).id())) {
            throw edgeFailure(
                    targetName,
                    "parallel_tools",
                    "expected two tool calls with distinct ids, got " + parallelCalls.size());
        }
        List<ContentBlock.ToolResult> parallelResults = new ArrayList<>();
        parallelResults.add(ContentBlock.toolResult(parallelCalls.get(0).id(), TOOL_OUTPUT_OSLO));
        for (ContentBlock.ToolUse call : parallelCalls.subList(1, parallelCalls.size())) {
            parallelResults.add(ContentBlock.toolError(call.id(), "weather service unavailable"));
        }
        List<Message> parallelMessages = new ArrayList<>(parallelTurn1.messages());
        parallelMessages.add(parallelResp1.toAssistantMessage());
        parallelMessages.add(Message.toolResults(parallelResults));
        LlmRequest parallelTurn2 =
                // Room for a model that reasons by default before it answers.
                LlmRequest.builder(model, parallelMessages, 1024)
                        .tools(List.of(GET_WEATHER_TOOL))
                        .toolChoice(new ToolChoice.None())
                        .build();
        LlmResponse parallelResp2;
        try {
            parallelResp2 = direct.chat().orElseThrow().dispatch(parallelTurn2, cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "parallel_tools", "turn 2 failed: " + e.getMessage(), e);
        }
        if (concatText(parallelResp2.content()).isBlank()
                || !isTextFinishReason(parallelResp2.finishReason())) {
            throw edgeFailure(targetName, "parallel_tools", "turn 2 returned no final text");
        }
        reportOk(
                targetName, model, "parallel_tools", parallelResp1.usage(), parallelResp2.usage());

        // stream_tool: a tool call whose arguments arrive as deltas.
        LlmRequest streamToolReq =
                weatherRequest(model, "What is the weather in Oslo right now? Use the tool.", 256)
                        .toolChoice(new ToolChoice.Auto())
                        .build();
        Streamed streamTool;
        try {
            streamTool = streamCollect(direct, streamToolReq, cancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "stream_tool", "stream failed: " + e.getMessage(), e);
        }
        List<ContentBlock.ToolUse> streamCalls = streamTool.response().toolUses();
        String city =
                streamCalls.isEmpty()
                        ? ""
                        : streamCalls.getFirst().input().getString("city").orElse("");
        if (!streamTool.seen().contains("tool_use_start")
                || !streamTool.seen().contains("tool_use_delta")
                || city.isEmpty()) {
            throw edgeFailure(
                    targetName,
                    "stream_tool",
                    "expected a streamed get_weather call with a city, saw " + streamTool.seen());
        }
        if (!(streamTool.response().finishReason() instanceof FinishReason.ToolUse)) {
            throw edgeFailure(
                    targetName,
                    "stream_tool",
                    "unexpected finish_reason " + streamTool.response().finishReason());
        }
        reportOk(targetName, model, "stream_tool", streamTool.response().usage());

        // tool_loop: streamed rounds over several tools, one of them without arguments, with a
        // failed result among them, until the model answers.
        List<Message> loopMessages = new ArrayList<>();
        loopMessages.add(Message.system(SYSTEM_PROMPT));
        loopMessages.add(Message.user(toolDoc.getString("task").orElseThrow()));
        Set<String> called = new TreeSet<>();
        List<TokenUsage> loopUsages = new ArrayList<>();
        int failedResults = 0;
        LlmResponse answer;
        while (true) {
            if (loopUsages.size() == MAX_LOOP_ROUNDS) {
                throw edgeFailure(
                        targetName, "tool_loop", "no answer after " + MAX_LOOP_ROUNDS + " rounds");
            }
            try {
                answer =
                        streamCollect(
                                        direct,
                                        LlmRequest.builder(model, loopMessages, 4096)
                                                .tools(smokeTools)
                                                .toolChoice(new ToolChoice.Auto())
                                                .build(),
                                        cancel)
                                .response();
            } catch (LlmProviderException e) {
                throw edgeFailure(
                        targetName,
                        "tool_loop",
                        "round " + (loopUsages.size() + 1) + " failed: " + e.getMessage(),
                        e);
            }
            loopUsages.add(answer.usage());
            if (answer.toolUses().isEmpty()) {
                break;
            }
            List<ContentBlock.ToolResult> results = new ArrayList<>();
            for (ContentBlock.ToolUse call : answer.toolUses()) {
                ContentBlock.ToolResult result = scriptedResult(toolDoc, call);
                called.add(call.name());
                failedResults += result.isError() ? 1 : 0;
                results.add(result);
            }
            loopMessages.add(answer.toAssistantMessage());
            loopMessages.add(Message.toolResults(results));
        }
        Set<String> advertised = new TreeSet<>();
        smokeTools.forEach(tool -> advertised.add(tool.name()));
        if (!called.equals(advertised) || failedResults == 0) {
            throw edgeFailure(
                    targetName,
                    "tool_loop",
                    "called only " + called + ", with " + failedResults + " failed results");
        }
        if (!answer.text().contains("4101")
                || !(answer.finishReason() instanceof FinishReason.EndTurn)) {
            throw edgeFailure(
                    targetName,
                    "tool_loop",
                    "unexpected answer " + answer.text() + " (" + answer.finishReason() + ")");
        }
        reportOk(targetName, model, "tool_loop", loopUsages.toArray(TokenUsage[]::new));

        // media_input: an image and a PDF as data, in one message with a question about both. A
        // model that takes no images refuses it.
        mediaInput(direct, targetName, model, cancel);

        // tool_media: a tool gives an image and no text. A model that takes no images refuses it.
        toolMedia(direct, targetName, model, cancel);

        webSearch(vendor, direct, targetName, model, cancel);
        if (vendor.webFetch()) {
            webFetch(vendor, direct, targetName, model, cancel);
        }
        if (vendor.kind() != ProviderKind.OPENROUTER) {
            codeExecution(vendor, direct, targetName, model, cancel);
            computerUse(vendor, direct, targetName, model, cancel);
            mcp(direct, targetName, model, cancel);
        }
        if (vendor.kind() == ProviderKind.ANTHROPIC || vendor.kind() == ProviderKind.OPENAI) {
            toolSearch(direct, targetName, model, cancel);
        }

        // thinking_replay: streamed reasoning with its signature (Anthropic) or encrypted content
        // (OpenAI, OpenRouter), then the reply replayed verbatim with the tool result; the vendor
        // checks it. A model without reasoning refuses the level.
        LlmRequest replayTurn1 =
                weatherRequest(
                                model,
                                "First count the prime numbers below 200, then call get_weather for"
                                        + " Oslo.",
                                4096)
                        .toolChoice(new ToolChoice.Auto())
                        .reasoning(ReasoningEffort.HIGH)
                        .build();
        Streamed replay1 = null;
        try {
            replay1 = streamCollect(direct, replayTurn1, cancel);
        } catch (LlmProviderException e) {
            if (!vendor.reasoningOptional() || !refusedByModel(e.error())) {
                throw edgeFailure(
                        targetName,
                        "thinking_replay",
                        "turn 1 stream failed: " + e.getMessage(),
                        e);
            }
            reportRefused(targetName, model, "thinking_replay", e);
        }
        if (replay1 != null) {
            thinkingReplay(vendor, direct, replayTurn1, replay1, targetName, model);
        }

        // cancel_stream: cancelling after the first text delta ends the stream as cancelled.
        LlmRequest cancelReq =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.system(SYSTEM_PROMPT),
                                        Message.user(
                                                "Write the numbers from 1 to 300, one per line.")),
                                1024)
                        .build();
        cancelStream(direct, cancelReq, targetName);
        reportOk(targetName, model, "cancel_stream");

        // embeddings: texts that mean the same lie closer, and a text that is too long is refused.
        if (vendor.embeddingModel() != null) {
            embeddings(recorded, vendor.embeddingModel(), targetName, model);
        }

        // transcription: the recording comes back as text, with word times and a speaker where the
        // provider has them.
        if (vendor.transcriptionModel() != null) {
            transcription(recorded, vendor.transcriptionModel(), targetName, model);
        }

        // image: one image from a text, and that image changed.
        if (vendor.imageModel() != null) {
            image(recorded, vendor.imageModel(), targetName, model);
        }

        // speech: a sentence read aloud as WAV; speech_stream: the same as PCM while it is made.
        if (vendor.speechModel() != null) {
            speak(recorded, vendor.speechModel(), vendor.speechVoice(), targetName, model);
            speakStream(recorded, vendor.speechModel(), vendor.speechVoice(), targetName, model);
        }

        // decisions: a yes/no, a choice and a score about one text, a model the vendor does not have
        // refused, and on OpenAI the same questions about a JSON object.
        if (vendor.decisionModel() != null) {
            decisions(recorded, vendor, vendor.decisionModel(), targetName, model);
        }

        // error_unknown_model and error_bad_key: vendor refusals surface as status errors.
        LlmRequest unknownModelReq =
                LlmRequest.builder(vendor.unknownModel(), List.of(Message.user(PONG_PROMPT)), 16)
                        .build();
        expectStatus(
                direct,
                unknownModelReq,
                vendor.unknownModelStatus(),
                targetName,
                "error_unknown_model");
        reportOk(targetName, model, "error_unknown_model");
        LlmRequest badKeyReq =
                LlmRequest.builder(model, List.of(Message.user(PONG_PROMPT)), 16).build();
        expectStatus(badKey, badKeyReq, vendor.badKeyStatus(), targetName, "error_bad_key");
        reportOk(targetName, model, "error_bad_key");
    }

    /** Two texts that mean the same and one that does not. */
    private static final List<String> EMBEDDING_TEXTS =
            List.of(
                    "The cat sleeps on the sofa.",
                    "A kitten is napping on the couch.",
                    "The central bank raised interest rates.");

    private static void embeddings(
            Provider provider, String embeddingModel, String targetName, String model) {
        Embedder embedder =
                provider.embedder()
                        .orElseThrow(
                                () ->
                                        edgeFailure(
                                                targetName,
                                                "embeddings",
                                                "the provider gives out no embedder"));
        EmbeddingResponse resp;
        try {
            resp =
                    embedder.embed(
                            new EmbeddingRequest(embeddingModel, EMBEDDING_TEXTS)
                                    .withDimensions(128));
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "embeddings", "embed failed: " + e.getMessage(), e);
        }
        List<float[]> vectors = resp.embeddings();
        assertEquals(
                List.of(128, 128, 128),
                vectors.stream().map(v -> v.length).toList(),
                targetName + "/embeddings: the lengths of the vectors");
        double near = cosine(vectors.get(0), vectors.get(1));
        double far = cosine(vectors.get(0), vectors.get(2));
        assertTrue(
                near > far,
                () ->
                        targetName
                                + "/embeddings: texts that mean the same are not closer: "
                                + near
                                + " and "
                                + far);
        EmbeddingUsage usage = resp.usage();
        assertNotNull(usage, targetName + "/embeddings: no token count");
        assertTrue(usage.inputTokens() > 0, targetName + "/embeddings: no token count");
        EmbeddingRequest tooLong =
                new EmbeddingRequest(embeddingModel, List.of("word ".repeat(10_000)));
        LlmProviderException refused =
                assertThrows(
                        LlmProviderException.class,
                        () -> embedder.embed(tooLong),
                        targetName + "/embeddings: a long text was not refused");
        assertInstanceOf(
                LlmProviderError.ContextExceeded.class,
                refused.error(),
                targetName + "/embeddings: the refusal of a long text");
        reportOk(targetName, model, "embeddings", new TokenUsage(usage.inputTokens(), null, null));
    }

    /** The message the {@code decisions} check asks about. */
    private static final String DECISION_TEXT =
            "My parcel arrived today and the screen is cracked. I want to send it back and get my"
                    + " money back.";

    private static final List<String> DECISION_TEAMS = List.of("billing", "shipping", "returns");

    /**
     * The three questions of the {@code decisions} check about a state, one of each kind. The yes/no
     * question carries no definitions: OpenAI refuses them.
     */
    private static DecisionRequest decisionRequest(String model, DecisionState state) {
        return new DecisionRequest(
                model,
                state,
                List.of(
                        Question.yesNo("complaint", "The customer is complaining."),
                        Question.choice(
                                "team",
                                "Which team should handle this message?",
                                DECISION_TEAMS.stream().map(ChoiceOption::of).toList()),
                        Question.score(
                                "urgency",
                                "How urgent is this message?",
                                "low",
                                "medium",
                                "high")));
    }

    private static Decider decider(Provider provider, String targetName) {
        return provider.decider()
                .orElseThrow(
                        () ->
                                edgeFailure(
                                        targetName,
                                        "decisions",
                                        "the provider gives out no decider"));
    }

    /**
     * One call of the {@code decisions} check: the three questions about {@code state}, and what
     * their answers must hold. The confidence, and the probabilities of a choice, may be absent.
     *
     * @return the usage, null when the provider counts no tokens
     */
    private static @Nullable DecisionUsage decide(
            Provider provider, String decisionModel, DecisionState state, String targetName) {
        DecisionResponse resp;
        try {
            resp = decider(provider, targetName).decide(decisionRequest(decisionModel, state));
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "decisions", "decide failed: " + e.getMessage(), e);
        }
        List<Answer> answers = resp.answers();
        assertEquals(
                List.of("complaint", "team", "urgency"),
                answers.stream().map(Answer::id).toList(),
                targetName + "/decisions: the ids of the answers");
        if (!(answers.get(0) instanceof Answer.YesNo complaint
                && answers.get(1) instanceof Answer.Choice team
                && answers.get(2) instanceof Answer.Score urgency)) {
            throw edgeFailure(
                    targetName,
                    "decisions",
                    "not a yes/no, a choice and a score, each answered: " + answers);
        }
        Double yes = complaint.probability();
        assertTrue(
                yes != null && yes > 0.5,
                () -> targetName + "/decisions: the complaint is not seen: yes " + yes);
        String pick = team.choice();
        assertTrue(
                pick != null && DECISION_TEAMS.contains(pick),
                () -> targetName + "/decisions: the pick is no option: " + pick);
        List<ChoiceProbability> probabilities = team.probabilities();
        if (probabilities != null) {
            assertEquals(
                    DECISION_TEAMS,
                    probabilities.stream().map(ChoiceProbability::name).toList(),
                    targetName + "/decisions: the order of the probabilities");
            double picked = probabilities.get(DECISION_TEAMS.indexOf(pick)).probability();
            assertTrue(
                    probabilities.stream().allMatch(p -> p.probability() <= picked),
                    () ->
                            targetName
                                    + "/decisions: the pick "
                                    + pick
                                    + " is not the most probable: "
                                    + probabilities);
        }
        Double score = urgency.score();
        assertTrue(
                score != null && score >= 0 && score <= 2,
                () -> targetName + "/decisions: the score is not from 0 to 2: " + score);
        return resp.usage();
    }

    private static TokenUsage countedDecision(
            Provider provider, String decisionModel, DecisionState state, String targetName) {
        DecisionUsage usage = decide(provider, decisionModel, state, targetName);
        assertNotNull(usage, targetName + "/decisions: no token count");
        assertTrue(usage.inputTokens() > 0, targetName + "/decisions: no token count");
        return usage.toTokenUsage();
    }

    private static void decisions(
            Provider provider,
            EdgeVendor vendor,
            String decisionModel,
            String targetName,
            String model) {
        DecisionState text = DecisionState.text(DECISION_TEXT);
        List<TokenUsage> usages = new ArrayList<>();
        usages.add(countedDecision(provider, decisionModel, text, targetName));

        Decider decider = decider(provider, targetName);
        LlmProviderException refused =
                assertThrows(
                        LlmProviderException.class,
                        () -> decider.decide(decisionRequest(vendor.unknownModel(), text)),
                        targetName + "/decisions: an unknown model was not refused");
        assertInstanceOf(
                LlmProviderError.Status.class,
                refused.error(),
                targetName + "/decisions: the refusal of an unknown model");

        if (vendor.kind() == ProviderKind.OPENAI) {
            DecisionState json =
                    DecisionState.json(
                            JsonValue.objectBuilder()
                                    .put("order", 4471)
                                    .put("channel", "email")
                                    .put("message", DECISION_TEXT)
                                    .build());
            usages.add(countedDecision(provider, decisionModel, json, targetName));
        }
        reportOk(targetName, model, "decisions", usages.toArray(TokenUsage[]::new));
    }

    /**
     * The {@code decisions} check of a System One server of one's own, its only check: it has no
     * chat, and may count no tokens.
     */
    private static void runSystemOne(Provider provider, String targetName, String model) {
        DecisionUsage usage =
                decide(provider, model, DecisionState.text(DECISION_TEXT), targetName);
        reportOk(
                targetName,
                model,
                "decisions",
                usage == null ? null : usage.toTokenUsage());
    }

    /**
     * What a server of one's own does beside chat, when its model is named. Such a server may count
     * no tokens, and give no word times.
     */
    private static void runCompatExtras(Provider provider, String targetName, String model) {
        String embeddingModel = envOrNull("SMOKE_COMPAT_EMBEDDING_MODEL");
        if (embeddingModel != null) {
            List<float[]> vectors;
            try {
                vectors =
                        provider.embedder()
                                .orElseThrow(
                                        () ->
                                                edgeFailure(
                                                        targetName,
                                                        "embeddings",
                                                        "the provider gives out no embedder"))
                                .embed(new EmbeddingRequest(embeddingModel, EMBEDDING_TEXTS))
                                .embeddings();
            } catch (LlmProviderException e) {
                throw edgeFailure(targetName, "embeddings", "embed failed: " + e.getMessage(), e);
            }
            double near = cosine(vectors.get(0), vectors.get(1));
            double far = cosine(vectors.get(0), vectors.get(2));
            assertTrue(
                    near > far,
                    () ->
                            targetName
                                    + "/embeddings: texts that mean the same are not closer: "
                                    + near
                                    + " and "
                                    + far);
            reportOk(targetName, model, "embeddings");
        }
        String transcriptionModel = envOrNull("SMOKE_COMPAT_TRANSCRIPTION_MODEL");
        if (transcriptionModel != null) {
            JsonValue.JsonObject recording = smokeMedia().getObject("recording").orElseThrow();
            String text;
            try {
                text =
                        provider.transcriber()
                                .orElseThrow(
                                        () ->
                                                edgeFailure(
                                                        targetName,
                                                        "transcription",
                                                        "the provider gives out no transcriber"))
                                .transcribe(
                                        new TranscriptionRequest(
                                                        transcriptionModel, base64Source(recording))
                                                .withLanguages(
                                                        List.of(
                                                                recording
                                                                        .getString("language")
                                                                        .orElseThrow())))
                                .text();
            } catch (LlmProviderException e) {
                throw edgeFailure(
                        targetName, "transcription", "transcribe failed: " + e.getMessage(), e);
            }
            assertTrue(
                    text.toLowerCase(Locale.ROOT)
                            .contains(recording.getString("says").orElseThrow()),
                    () -> targetName + "/transcription: unexpected transcript " + text);
            reportOk(targetName, model, "transcription");
        }
        String speechModel = envOrNull("SMOKE_COMPAT_SPEECH_MODEL");
        if (speechModel != null) {
            speak(provider, speechModel, null, targetName, model);
            speakStream(provider, speechModel, null, targetName, model);
        }
    }

    /** The {@code speech} check: {@code smoke-media.json}'s sentence read aloud, as WAV. */
    private static void speak(
            Provider provider,
            String speechModel,
            @Nullable String voice,
            String targetName,
            String model) {
        SpeechGenerator generator =
                provider.speechGenerator()
                        .orElseThrow(
                                () ->
                                        edgeFailure(
                                                targetName,
                                                "speech",
                                                "the provider gives out no speech generator"));
        SpeechRequest.Builder request =
                SpeechRequest.builder(
                        speechModel,
                        smokeMedia().getString("speech_input").orElseThrow(),
                        SpeechFormat.WAV);
        if (voice != null) {
            request.voice(voice);
        }
        SpeechResponse resp;
        try {
            resp = generator.generateSpeech(request.build());
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, "speech", "generate_speech failed: " + e.getMessage(), e);
        }
        byte[] audio = resp.audio();
        String head =
                new String(audio, 0, Math.min(audio.length, 12), StandardCharsets.ISO_8859_1);
        assertTrue(
                resp.mediaType().toLowerCase(Locale.ROOT).startsWith("audio/")
                        && head.startsWith("RIFF")
                        && head.length() == 12
                        && head.endsWith("WAVE"),
                () -> targetName + "/speech: not WAV: " + resp);
        SpeechUsage usage = resp.usage();
        reportOk(
                targetName,
                model,
                "speech",
                usage == null
                        ? null
                        : new TokenUsage(usage.inputTokens(), usage.outputTokens(), null));
    }

    /**
     * The {@code speech_stream} check: the same sentence streamed as PCM, which must come as audio
     * chunks and then one end chunk.
     */
    private static void speakStream(
            Provider provider,
            String speechModel,
            @Nullable String voice,
            String targetName,
            String model) {
        SpeechGenerator generator =
                provider.speechGenerator()
                        .orElseThrow(
                                () ->
                                        edgeFailure(
                                                targetName,
                                                "speech_stream",
                                                "the provider gives out no speech generator"));
        SpeechRequest.Builder request =
                SpeechRequest.builder(
                        speechModel,
                        smokeMedia().getString("speech_input").orElseThrow(),
                        SpeechFormat.PCM);
        if (voice != null) {
            request.voice(voice);
        }
        long audioBytes = 0;
        SpeechChunk.End end = null;
        try (SpeechStream stream = generator.generateSpeechStream(request.build())) {
            for (Optional<SpeechChunk> next = stream.next();
                    next.isPresent();
                    next = stream.next()) {
                switch (next.get()) {
                    case SpeechChunk.Audio audio -> {
                        if (end != null) {
                            throw edgeFailure(
                                    targetName, "speech_stream", "audio after the end chunk");
                        }
                        if (!audio.mediaType().toLowerCase(Locale.ROOT).startsWith("audio/")) {
                            throw edgeFailure(
                                    targetName, "speech_stream", "not audio: " + audio.mediaType());
                        }
                        audioBytes += audio.data().length;
                    }
                    case SpeechChunk.End last -> end = last;
                }
            }
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "speech_stream", "the speech stream failed: " + e.getMessage(), e);
        }
        if (end == null) {
            throw edgeFailure(targetName, "speech_stream", "the stream has no end chunk");
        }
        if (audioBytes == 0) {
            throw edgeFailure(targetName, "speech_stream", "the stream has no audio");
        }
        SpeechUsage usage = end.usage();
        reportOk(
                targetName,
                model,
                "speech_stream",
                usage == null
                        ? null
                        : new TokenUsage(usage.inputTokens(), usage.outputTokens(), null));
    }

    private static void transcription(
            Provider provider, String transcriptionModel, String targetName, String model) {
        Transcriber transcriber =
                provider.transcriber()
                        .orElseThrow(
                                () ->
                                        edgeFailure(
                                                targetName,
                                                "transcription",
                                                "the provider gives out no transcriber"));
        JsonValue.JsonObject recording = smokeMedia().getObject("recording").orElseThrow();
        boolean detailed = provider.kind() != ProviderKind.OPENAI;
        TranscriptionResponse resp;
        try {
            resp =
                    transcriber.transcribe(
                            new TranscriptionRequest(transcriptionModel, base64Source(recording))
                                    .withLanguages(
                                            List.of(recording.getString("language").orElseThrow()))
                                    .withVocabulary(
                                            List.of(recording.getString("term").orElseThrow()))
                                    .withWordTimestamps(detailed)
                                    .withSpeakers(detailed));
        } catch (LlmProviderException e) {
            throw edgeFailure(
                    targetName, "transcription", "transcribe failed: " + e.getMessage(), e);
        }
        assertTrue(
                resp.text()
                        .toLowerCase(Locale.ROOT)
                        .contains(recording.getString("says").orElseThrow()),
                () -> targetName + "/transcription: unexpected transcript " + resp.text());
        if (detailed) {
            assertTrue(
                    resp.words().getFirst().start() < resp.words().getLast().end(),
                    () ->
                            targetName
                                    + "/transcription: the words are not in order: "
                                    + resp.words());
        }
        TranscriptionUsage usage = resp.usage();
        assertNotNull(usage, targetName + "/transcription: no usage");
        reportOk(
                targetName,
                model,
                "transcription",
                new TokenUsage(usage.inputTokens(), usage.outputTokens(), null));
    }

    private static void image(
            Provider provider, String imageModel, String targetName, String model) {
        ImageGenerator generator =
                provider.imageGenerator()
                        .orElseThrow(
                                () ->
                                        edgeFailure(
                                                targetName,
                                                "image",
                                                "the provider gives out no image generator"));
        List<MediaSource> made = List.of();
        List<TokenUsage> usages = new ArrayList<>();
        for (String field : List.of("image_prompt", "image_edit_prompt")) {
            ImageRequest.Builder request =
                    ImageRequest.builder(imageModel, smokeMedia().getString(field).orElseThrow())
                            .images(made)
                            .outputFormat(ImageFormat.JPEG);
            if (provider.kind() != ProviderKind.GEMINI) {
                request.quality("low");
            }
            ImageResponse resp;
            try {
                resp = generator.generateImage(request.build());
            } catch (LlmProviderException e) {
                throw edgeFailure(targetName, "image", field + " failed: " + e.getMessage(), e);
            }
            GeneratedImage image = resp.images().getFirst();
            assertTrue(
                    "image/jpeg".equals(image.mediaType())
                            && HexFormat.of().formatHex(image.data()).startsWith("ffd8ff"),
                    () -> targetName + "/image: " + field + ": not a JPEG: " + image);
            made =
                    List.of(
                            MediaSource.base64(
                                    image.mediaType(),
                                    Base64.getEncoder().encodeToString(image.data())));
            ImageUsage usage = resp.usage();
            assertNotNull(usage, targetName + "/image: no usage");
            usages.add(new TokenUsage(usage.inputTokens(), usage.outputTokens(), null));
        }
        reportOk(targetName, model, "image", usages.toArray(TokenUsage[]::new));
    }

    private static double cosine(float[] a, float[] b) {
        return dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
    }

    private static double dot(float[] a, float[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return sum;
    }

    /**
     * Streams {@code request}, cancels after the first text delta, and requires the stream to end
     * with {@link LlmProviderError.Cancelled} within 30 s.
     */
    private static void cancelStream(Provider provider, LlmRequest request, String targetName) {
        String check = "cancel_stream";
        CancellationToken callCancel = CancellationToken.create();
        ChunkStream stream;
        try {
            stream = provider.chat().orElseThrow().dispatchStream(request, callCancel);
        } catch (LlmProviderException e) {
            throw edgeFailure(targetName, check, "dispatch_stream failed: " + e.getMessage(), e);
        }
        // Empty when the stream ended as cancelled, else the reason it did not.
        CompletableFuture<Optional<String>> outcome = new CompletableFuture<>();
        Thread reader =
                Thread.ofVirtual()
                        .start(
                                () -> {
                                    try {
                                        for (Optional<StreamingChunk> item = stream.next();
                                                item.isPresent();
                                                item = stream.next()) {
                                            if (item.get() instanceof StreamingChunk.TextDelta
                                                    && !callCancel.isCancelled()) {
                                                callCancel.cancel();
                                            }
                                        }
                                        outcome.complete(
                                                Optional.of("stream ended without cancelled"));
                                    } catch (LlmProviderException e) {
                                        outcome.complete(
                                                isCancelled(e.error())
                                                        ? Optional.empty()
                                                        : Optional.of(
                                                                "unexpected error "
                                                                        + e.getMessage()));
                                    } catch (RuntimeException e) {
                                        outcome.complete(Optional.of("unexpected error " + e));
                                    }
                                });
        Optional<String> problem;
        try {
            problem = outcome.get(30, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            reader.interrupt();
            throw edgeFailure(targetName, check, "no cancelled within 30 s", e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw edgeFailure(targetName, check, "interrupted", e);
        } catch (ExecutionException e) {
            throw edgeFailure(targetName, check, "unexpected error " + e.getCause(), e);
        } finally {
            stream.close();
        }
        if (problem.isPresent()) {
            throw edgeFailure(targetName, check, problem.get());
        }
    }

    /** Dispatches {@code request} and requires it to fail as a status error with {@code status}. */
    private static void expectStatus(
            Provider provider,
            LlmRequest request,
            int status,
            String targetName,
            String check) {
        LlmResponse resp;
        try {
            resp = provider.chat().orElseThrow().dispatch(request, CancellationToken.none());
        } catch (LlmProviderException e) {
            if (statusOf(e.error()) != status) {
                throw edgeFailure(
                        targetName, check, "expected status " + status + ", got " + e.error(), e);
            }
            return;
        }
        throw edgeFailure(targetName, check, "expected status " + status + ", got a reply " + resp);
    }

    /** Writes the cassette to {@code SMOKE_CASSETTE_DIR/java-<target>.json} when that is set. */
    private static void writeCassette(RecordingProvider recorder, String targetName) {
        String dir = System.getenv("SMOKE_CASSETTE_DIR");
        if (dir == null || dir.isBlank()) {
            return;
        }
        Path path = Path.of(dir.strip(), "java-" + targetName + ".json");
        String json = JsonCodec.stringifyPretty(recorder.toCassette("smoke/" + targetName).toJson());
        try {
            Files.writeString(path, json + "\n");
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        System.out.println("[smoke] target=" + targetName + " cassette=" + path);
    }

    /** The smoke harness runs only on a developer machine: this self-test is skipped in CI. */
    @Test
    @DisabledIfEnvironmentVariable(named = "CI", matches = ".*")
    void smokeHarnessLoopbackSelfTest() throws Exception {
        Path root = TckServerGuard.repoRoot();
        Path smokeWireDir = root.resolve("tck/smoke-selftest");

        List<LoopbackScenario> scenarios =
                List.of(
                        new LoopbackScenario(
                                "smoke/openai",
                                ProviderKind.OPENAI,
                                "gpt-6-luna",
                                "sk-smoke-openai",
                                null,
                                null),
                        new LoopbackScenario(
                                "smoke/gemini",
                                ProviderKind.GEMINI,
                                "gemini-3.5-flash-lite",
                                "AIza-smoke-gemini",
                                null,
                                null),
                        new LoopbackScenario(
                                "smoke/anthropic",
                                ProviderKind.ANTHROPIC,
                                "claude-sonnet-4-6",
                                "sk-ant-smoke",
                                null,
                                null),
                        new LoopbackScenario(
                                "smoke/openrouter",
                                ProviderKind.OPENROUTER,
                                "openai/gpt-6-luna",
                                "sk-or-smoke",
                                null,
                                null),
                        new LoopbackScenario(
                                "smoke/azure",
                                ProviderKind.OPENAI_COMPATIBLE,
                                "gpt-6-luna",
                                "az-smoke-key",
                                "2025-04-01-preview",
                                "gpt-6-luna"),
                        new LoopbackScenario(
                                "smoke/compat",
                                ProviderKind.OPENAI_COMPATIBLE,
                                "llama3.3",
                                null,
                                null,
                                null),
                        new LoopbackScenario(
                                "smoke/system_one",
                                ProviderKind.SYSTEM_ONE,
                                "laya",
                                null,
                                null,
                                null));

        try (TckServerGuard server = TckServerGuard.start(root, smokeWireDir);
                HttpClient controlHttp =
                        HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()) {
            for (LoopbackScenario scenario : scenarios) {
                HttpRequest beginReq =
                        HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__tck/session"))
                                .header("content-type", "application/json")
                                .POST(
                                        HttpRequest.BodyPublishers.ofString(
                                                JsonCodec.stringify(
                                                        JsonValue.objectBuilder()
                                                                .put(
                                                                        "scenario_id",
                                                                        scenario.scenarioId())
                                                                .build())))
                                .build();
                HttpResponse<String> beginResp =
                        controlHttp.send(beginReq, HttpResponse.BodyHandlers.ofString());
                assertEquals(
                        200,
                        beginResp.statusCode(),
                        () ->
                                scenario.scenarioId()
                                        + ": /__tck/session failed: "
                                        + beginResp.body());
                JsonValue.JsonObject begin =
                        JsonCodec.parse(beginResp.body()).asObject().orElseThrow();
                String sid = begin.getString("session_id").orElseThrow();
                String baseUrl = begin.getString("base_url").orElseThrow();

                String profileId = scenario.scenarioId().replace('/', '-').replace('_', '-');
                ProviderProfile profile =
                        ProviderProfile.of(
                                ProviderProfileParams.builder(profileId, scenario.kind())
                                        .baseUrl(baseUrl)
                                        .apiVersion(scenario.apiVersion())
                                        .deployment(scenario.deployment())
                                        .build());

                ProviderCredential credential =
                        scenario.apiKey() != null
                                ? ProviderCredential.apiKey(scenario.apiKey())
                                : null;

                Optional<EdgeVendor> edges = edgeVendor(scenario.kind());
                try (ProviderCredential _ = credential;
                        Provider provider =
                                LlmProviders.create(
                                        profile, credential, smokeOptions(scenario.scenarioId()))) {
                    if (scenario.kind() == ProviderKind.SYSTEM_ONE) {
                        runSystemOne(provider, scenario.scenarioId(), scenario.model());
                    } else {
                        runSmokeTarget(provider, scenario.scenarioId(), scenario.model(), edges);
                    }
                    if (edges.isPresent()) {
                        EdgeVendor vendor = edges.get();
                        try (Provider badKey = badKeyProvider(vendor, baseUrl)) {
                            runEdges(
                                    vendor,
                                    provider,
                                    provider,
                                    badKey,
                                    scenario.scenarioId(),
                                    scenario.model());
                        }
                    }
                }

                HttpRequest verifyReq =
                        HttpRequest.newBuilder(
                                        URI.create(
                                                server.baseUrl()
                                                        + "/__tck/session/"
                                                        + sid
                                                        + "/verify"))
                                .POST(HttpRequest.BodyPublishers.noBody())
                                .build();
                HttpResponse<String> verifyResp =
                        controlHttp.send(verifyReq, HttpResponse.BodyHandlers.ofString());
                assertEquals(
                        200,
                        verifyResp.statusCode(),
                        () ->
                                scenario.scenarioId()
                                        + ": /__tck/session/verify failed: "
                                        + verifyResp.body());
                JsonValue.JsonObject verify =
                        JsonCodec.parse(verifyResp.body()).asObject().orElseThrow();
                assertTrue(
                        Boolean.TRUE.equals(verify.getBoolean("ok").orElse(null))
                                && verify.getArray("errors")
                                        .map(errors -> errors.elements().isEmpty())
                                        .orElse(true),
                        () ->
                                scenario.scenarioId()
                                        + ": tck/server verification failed: "
                                        + verifyResp.body());
            }
        }
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "LLM_CLIENT_LIVE_SMOKE", matches = "1")
    void liveVendorSmoke() {
        List<SmokeTarget> targets = buildLiveTargetsFromEnv();
        if (targets.isEmpty()) {
            String hint =
                    """
                    No live smoke targets configured. Set LLM_CLIENT_LIVE_SMOKE=1 together with one or more vendor env sets:
                      openai:     OPENAI_API_KEY [SMOKE_OPENAI_MODEL=gpt-6-luna] [SMOKE_OPENAI_BASE_URL]
                      gemini:     GEMINI_API_KEY or GOOGLE_API_KEY [SMOKE_GEMINI_MODEL=gemini-3.5-flash-lite] [SMOKE_GEMINI_BASE_URL]
                      anthropic:  ANTHROPIC_API_KEY [SMOKE_ANTHROPIC_MODEL=claude-haiku-5-5] [SMOKE_ANTHROPIC_BASE_URL]
                      openrouter: OPENROUTER_API_KEY [SMOKE_OPENROUTER_MODEL=openai/gpt-6-luna] [SMOKE_OPENROUTER_BASE_URL]
                      azure:      AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT [SMOKE_AZURE_API_VERSION=2025-04-01-preview] [SMOKE_AZURE_MODEL=<deployment>]
                      compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL [SMOKE_COMPAT_API_KEY, SMOKE_COMPAT_EMBEDDING_MODEL, SMOKE_COMPAT_TRANSCRIPTION_MODEL, SMOKE_COMPAT_SPEECH_MODEL]
                      system_one: SMOKE_SYSTEM_ONE_BASE_URL + SMOKE_SYSTEM_ONE_MODEL [SMOKE_SYSTEM_ONE_API_KEY]
                    """;
            System.out.println(hint);
            String requireAny = envOrNull("SMOKE_REQUIRE_ANY");
            if (requireAny != null
                    && ("1".equals(requireAny) || "true".equalsIgnoreCase(requireAny))) {
                fail("SMOKE_REQUIRE_ANY is set, but no live smoke targets were configured.");
            }
            return;
        }

        List<String> failures = new ArrayList<>();
        for (SmokeTarget target : targets) {
            // The recorder passes every call through and keeps the unary replies, so a passing
            // target leaves a cassette at no extra cost. Closing `direct` closes the recorder's
            // provider too.
            try (ProviderCredential credential = target.openCredential();
                    Provider direct =
                            LlmProviders.create(
                                    target.profile(), credential, smokeOptions(target.name()))) {
                if (target.name().equals("system_one")) {
                    // Decisions are not recorded, so this target leaves no cassette.
                    runSystemOne(direct, target.name(), target.model());
                    continue;
                }
                RecordingProvider recorder = new RecordingProvider(direct);
                // azure and compat (both openai_compatible) have no edge checks.
                Optional<EdgeVendor> edges =
                        switch (target.name()) {
                            case "anthropic" -> Optional.of(ANTHROPIC_EDGES);
                            case "openai" -> Optional.of(OPENAI_EDGES);
                            case "gemini" -> Optional.of(GEMINI_EDGES);
                            case "openrouter" -> Optional.of(OPENROUTER_EDGES);
                            default -> Optional.empty();
                        };
                runSmokeTarget(recorder, target.name(), target.model(), edges);
                if (edges.isPresent()) {
                    EdgeVendor vendor = edges.get();
                    try (Provider badKey =
                            badKeyProvider(vendor, envOrNull(vendor.baseUrlEnv()))) {
                        runEdges(
                                vendor, recorder, direct, badKey, target.name(), target.model());
                    }
                }
                if (target.name().equals("compat")) {
                    runCompatExtras(recorder, target.name(), target.model());
                }
                writeCassette(recorder, target.name());
            } catch (RuntimeException | AssertionError e) {
                String msg =
                        target.name()
                                + " (model="
                                + target.model()
                                + "): "
                                + (e.getMessage() != null ? e.getMessage() : e.toString());
                System.out.println("[smoke] FAIL " + msg);
                failures.add(msg);
            }
        }
        if (!failures.isEmpty()) {
            fail("live vendor smoke failures:\n" + String.join("\n", failures));
        }
    }

    private static List<SmokeTarget> buildLiveTargetsFromEnv() {
        List<SmokeTarget> targets = new ArrayList<>();

        // 1. openai
        if (envOrNull("OPENAI_API_KEY") != null) {
            String model = envOrDefault("SMOKE_OPENAI_MODEL", "gpt-6-luna");
            String baseUrl = envOrNull("SMOKE_OPENAI_BASE_URL");
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("smoke-openai", ProviderKind.OPENAI)
                                    .baseUrl(baseUrl)
                                    .build());
            targets.add(
                    new SmokeTarget(
                            "openai",
                            model,
                            profile,
                            () -> ProviderCredential.apiKey(requireEnv("OPENAI_API_KEY"))));
        }

        // 2. gemini
        String geminiKeyVar =
                envOrNull("GEMINI_API_KEY") != null
                        ? "GEMINI_API_KEY"
                        : (envOrNull("GOOGLE_API_KEY") != null ? "GOOGLE_API_KEY" : null);
        if (geminiKeyVar != null) {
            String model = envOrDefault("SMOKE_GEMINI_MODEL", "gemini-3.5-flash-lite");
            String baseUrl = envOrNull("SMOKE_GEMINI_BASE_URL");
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("smoke-gemini", ProviderKind.GEMINI)
                                    .baseUrl(baseUrl)
                                    .build());
            String selectedKeyVar = geminiKeyVar;
            targets.add(
                    new SmokeTarget(
                            "gemini",
                            model,
                            profile,
                            () -> ProviderCredential.apiKey(requireEnv(selectedKeyVar))));
        }

        // 3. anthropic
        if (envOrNull("ANTHROPIC_API_KEY") != null) {
            String model = envOrDefault("SMOKE_ANTHROPIC_MODEL", "claude-haiku-5-5");
            String baseUrl = envOrNull("SMOKE_ANTHROPIC_BASE_URL");
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("smoke-anthropic", ProviderKind.ANTHROPIC)
                                    .baseUrl(baseUrl)
                                    .build());
            targets.add(
                    new SmokeTarget(
                            "anthropic",
                            model,
                            profile,
                            () -> ProviderCredential.apiKey(requireEnv("ANTHROPIC_API_KEY"))));
        }

        // 4. openrouter
        if (envOrNull("OPENROUTER_API_KEY") != null) {
            String model = envOrDefault("SMOKE_OPENROUTER_MODEL", "openai/gpt-6-luna");
            String baseUrl = envOrNull("SMOKE_OPENROUTER_BASE_URL");
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "smoke-openrouter", ProviderKind.OPENROUTER)
                                    .baseUrl(baseUrl)
                                    .build());
            targets.add(
                    new SmokeTarget(
                            "openrouter",
                            model,
                            profile,
                            () -> ProviderCredential.apiKey(requireEnv("OPENROUTER_API_KEY"))));
        }

        // 5. azure
        String azureEndpoint = envOrNull("AZURE_OPENAI_ENDPOINT");
        String azureDeployment = envOrNull("AZURE_OPENAI_DEPLOYMENT");
        if (envOrNull("AZURE_OPENAI_API_KEY") != null
                && azureEndpoint != null
                && azureDeployment != null) {
            String apiVersion = envOrDefault("SMOKE_AZURE_API_VERSION", "2025-04-01-preview");
            String model = envOrDefault("SMOKE_AZURE_MODEL", azureDeployment);
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "smoke-azure", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(azureEndpoint)
                                    .apiVersion(apiVersion)
                                    .deployment(azureDeployment)
                                    .build());
            targets.add(
                    new SmokeTarget(
                            "azure",
                            model,
                            profile,
                            () -> ProviderCredential.apiKey(requireEnv("AZURE_OPENAI_API_KEY"))));
        }

        // 6. compat
        String compatBaseUrl = envOrNull("SMOKE_COMPAT_BASE_URL");
        String compatModel = envOrNull("SMOKE_COMPAT_MODEL");
        if (compatBaseUrl != null && compatModel != null) {
            boolean hasCompatKey = envOrNull("SMOKE_COMPAT_API_KEY") != null;
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "smoke-compat", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(compatBaseUrl)
                                    .build());
            targets.add(
                    new SmokeTarget(
                            "compat",
                            compatModel,
                            profile,
                            hasCompatKey
                                    ? () ->
                                            ProviderCredential.apiKey(
                                                    requireEnv("SMOKE_COMPAT_API_KEY"))
                                    : () -> null));
        }

        // 7. system_one
        String systemOneBaseUrl = envOrNull("SMOKE_SYSTEM_ONE_BASE_URL");
        String systemOneModel = envOrNull("SMOKE_SYSTEM_ONE_MODEL");
        if (systemOneBaseUrl != null && systemOneModel != null) {
            boolean hasSystemOneKey = envOrNull("SMOKE_SYSTEM_ONE_API_KEY") != null;
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "smoke-system-one", ProviderKind.SYSTEM_ONE)
                                    .baseUrl(systemOneBaseUrl)
                                    .build());
            targets.add(
                    new SmokeTarget(
                            "system_one",
                            systemOneModel,
                            profile,
                            hasSystemOneKey
                                    ? () ->
                                            ProviderCredential.apiKey(
                                                    requireEnv("SMOKE_SYSTEM_ONE_API_KEY"))
                                    : () -> null));
        }

        return targets;
    }

    private static String envOrNull(String name) {
        String value = System.getenv(name);
        if (value == null) {
            return null;
        }
        String trimmed = value.trim();
        return trimmed.isEmpty() ? null : trimmed;
    }

    private static String envOrDefault(String name, String defaultValue) {
        String value = envOrNull(name);
        return value != null ? value : defaultValue;
    }

    private static String requireEnv(String name) {
        String value = envOrNull(name);
        if (value == null) {
            throw new IllegalStateException("Expected environment variable to be set: " + name);
        }
        return value;
    }

    private static String concatText(List<ContentBlock> blocks) {
        StringBuilder sb = new StringBuilder();
        for (ContentBlock block : blocks) {
            switch (block) {
                case ContentBlock.Text(var text, _, _, _) -> sb.append(text);
                case ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolUse _,
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _,
                        ContentBlock.ProviderTool _ -> {}
            }
        }
        return sb.toString();
    }

    private static List<ContentBlock.ToolUse> extractToolUses(List<ContentBlock> blocks) {
        List<ContentBlock.ToolUse> out = new ArrayList<>();
        for (ContentBlock block : blocks) {
            switch (block) {
                case ContentBlock.ToolUse tu -> out.add(tu);
                case ContentBlock.Text _,
                        ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _,
                        ContentBlock.ProviderTool _ -> {}
            }
        }
        return out;
    }

    private static boolean isTextFinishReason(FinishReason reason) {
        return switch (reason) {
            case FinishReason.EndTurn _, FinishReason.MaxTokens _, FinishReason.StopSequence _ ->
                    true;
            case FinishReason.ToolUse _,
                    FinishReason.Paused _,
                    FinishReason.MalformedOutput _,
                    FinishReason.Filtered _ ->
                    false;
        };
    }

    private static void assertNormalFinishReason(FinishReason reason, String context) {
        assertTrue(
                isTextFinishReason(reason), () -> context + ": unexpected finishReason " + reason);
    }
}

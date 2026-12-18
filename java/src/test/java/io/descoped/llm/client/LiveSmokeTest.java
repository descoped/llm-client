package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamAggregator;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledIfEnvironmentVariable;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

/**
 * Opt-in live vendor smoke harness ({@code LLM_CLIENT_LIVE_SMOKE=1}) plus an always-on loopback
 * self-test verifying all six provider wire dialects through the exact same smoke assertions.
 */
final class LiveSmokeTest {

    private static final String SYSTEM_PROMPT = "You are a concise test assistant.";
    private static final String TOOL_OUTPUT_OSLO =
            "{\"city\":\"Oslo\",\"temp_c\":2,\"condition\":\"clear\"}";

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
        for (int i = 1; i <= 40; i++) {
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
     * {@code promptCache} is set, and {@code list_models}.
     */
    static void runSmokeTarget(
            LlmProvider provider, String targetName, String model, boolean promptCache) {
        // 1. unary_text
        LlmRequest textRequest =
                LlmRequest.builder(
                                model,
                                List.of(
                                        Message.system(SYSTEM_PROMPT),
                                        Message.user("Reply with exactly the single word PONG.")),
                                64)
                        .build();

        LlmResponse unaryResp = provider.dispatch(textRequest, CancellationToken.none());
        assertFalse(
                unaryResp.modelId().isEmpty(),
                () -> targetName + " [unary_text]: expected non-empty modelId");
        String unaryText = concatText(unaryResp.content()).trim();
        assertFalse(
                unaryText.isEmpty(),
                () -> targetName + " [unary_text]: expected non-empty assistant text");
        assertTrue(
                unaryResp.usage().inputTokens() > 0 && unaryResp.usage().outputTokens() > 0,
                () ->
                        targetName
                                + " [unary_text]: expected positive token usage, got "
                                + unaryResp.usage());
        assertNormalFinishReason(unaryResp.finishReason(), targetName + " [unary_text]");
        reportOk(targetName, model, "unary_text", unaryResp.usage());

        // 2. stream_text
        StreamAggregator aggregator = new StreamAggregator();
        int textDeltaCount = 0;
        try (ChunkStream stream = provider.dispatchStream(textRequest, CancellationToken.none())) {
            for (Optional<StreamingChunk> item = stream.next();
                    item.isPresent();
                    item = stream.next()) {
                StreamingChunk chunk = item.get();
                switch (chunk) {
                    case StreamingChunk.TextDelta _ -> textDeltaCount++;
                    case StreamingChunk.ThinkingDelta _,
                            StreamingChunk.ThinkingSignature _,
                            StreamingChunk.ThinkingEncrypted _,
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
                LlmRequest.builder(model, List.of(systemMsg, toolUserMsg), 256)
                        .tools(List.of(GET_WEATHER_TOOL))
                        // Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a
                        // forced tool choice, and the prompt asks for the tool.
                        .toolChoice(new ToolChoice.Auto())
                        .build();

        LlmResponse turn1Resp = provider.dispatch(turn1Req, CancellationToken.none());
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
                                128)
                        .tools(List.of(GET_WEATHER_TOOL))
                        .toolChoice(new ToolChoice.None())
                        .build();

        LlmResponse turn2Resp = provider.dispatch(turn2Req, CancellationToken.none());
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
                                128)
                        .responseFormat(
                                new ResponseFormat.JsonSchema("smoke_answer", SMOKE_ANSWER_SCHEMA))
                        .build();

        LlmResponse structuredResp = provider.dispatch(structuredReq, CancellationToken.none());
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

        // prompt_cache, for anthropic only: the one vendor whose wire the flag changes. The same
        // request twice; the second reads the prompt the first wrote to the cache.
        if (promptCache) {
            LlmRequest cacheRequest =
                    LlmRequest.builder(
                                    model,
                                    List.of(
                                            Message.system(SYSTEM_PROMPT),
                                            Message.user(cachePrompt())),
                                    16)
                            .promptCaching(true)
                            .build();
            LlmResponse first = provider.dispatch(cacheRequest, CancellationToken.none());
            LlmResponse second = provider.dispatch(cacheRequest, CancellationToken.none());
            long cached = second.usage().cachedTokens();
            assertTrue(
                    cached > 0 && cached <= second.usage().inputTokens(),
                    () ->
                            targetName
                                    + " [prompt_cache]: expected 0 < cached_tokens <= input_tokens"
                                    + " on call 2, got cached="
                                    + cached
                                    + " input="
                                    + second.usage().inputTokens());
            reportOk(targetName, model, "prompt_cache", first.usage(), second.usage());
        }

        // list_models
        List<ModelInfo> models = provider.listModels();
        assertFalse(models.isEmpty(), () -> targetName + " [list_models]: expected at least one model");
        for (ModelInfo info : models) {
            assertFalse(
                    info.id().isBlank(), () -> targetName + " [list_models]: expected a non-empty id");
            assertFalse(
                    info.capabilities().isEmpty(),
                    () -> targetName + " [list_models]: " + info.id() + " has no capabilities");
        }
        System.out.println(
                "[smoke] target="
                        + targetName
                        + " model="
                        + model
                        + " check=list_models ok models="
                        + models.size());
    }

    /** Reports a passed check with the tokens of its calls, in the line every runner prints. */
    private static void reportOk(
            String targetName, String model, String check, TokenUsage... usages) {
        long in = 0;
        long out = 0;
        long cached = 0;
        for (TokenUsage usage : usages) {
            in += usage.inputTokens();
            out += usage.outputTokens();
            cached += usage.cachedTokens();
        }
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
                        + (check.equals("prompt_cache") ? " cached_tokens=" + cached : ""));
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

                String profileId = scenario.scenarioId().replace('/', '-');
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

                try (ProviderCredential _ = credential;
                        LlmProvider provider = LlmProviders.create(profile, credential)) {
                    runSmokeTarget(
                            provider,
                            scenario.scenarioId(),
                            scenario.model(),
                            scenario.kind() == ProviderKind.ANTHROPIC);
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
                        Boolean.TRUE.equals(verify.getBoolean("ok").orElse(null)),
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
                      compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL [SMOKE_COMPAT_API_KEY]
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
            // target leaves a cassette at no extra cost.
            try (ProviderCredential credential = target.openCredential();
                    RecordingProvider recorder =
                            new RecordingProvider(LlmProviders.create(target.profile(), credential))) {
                runSmokeTarget(
                        recorder, target.name(), target.model(), target.name().equals("anthropic"));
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
                case ContentBlock.Text(var text) -> sb.append(text);
                case ContentBlock.ToolUse _,
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _ -> {}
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
                        ContentBlock.ToolResult _,
                        ContentBlock.Thinking _,
                        ContentBlock.RedactedThinking _ -> {}
            }
        }
        return out;
    }

    private static void assertNormalFinishReason(FinishReason reason, String context) {
        boolean ok =
                switch (reason) {
                    case FinishReason.EndTurn _,
                            FinishReason.MaxTokens _,
                            FinishReason.StopSequence _ -> true;
                    case FinishReason.ToolUse _, FinishReason.Filtered _ -> false;
                };
        assertTrue(ok, () -> context + ": unexpected finishReason " + reason);
    }
}

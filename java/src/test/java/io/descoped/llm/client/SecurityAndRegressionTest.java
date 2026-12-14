package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.cassette.RecordingProvider;
import io.descoped.llm.client.cassette.ReplayProvider;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.AggregatorError;
import io.descoped.llm.client.error.CoercionError;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ModelRouteError;
import io.descoped.llm.client.error.ModelRouteException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.error.SseParseError;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.routing.ModelRouter;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.SseParser;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * Canary tests for {@code safe-buffers} secret safety/wiping, closed-vocabulary exhaustive switch
 * checks, cassette recording/replay roundtrip, and fail-closed review regressions.
 */
final class SecurityAndRegressionTest {

    @Test
    void credentialSecretCanaryNeverLeaksAndWipesOnClose() {
        String apiCanary = "sk-canary-never-leak-774411";
        String oauthCanary = "oauth-canary-never-leak-885522";
        String adcCanary = "ya29.adc-canary-never-leak-996633";

        ProviderCredential.ApiKey apiCred = ProviderCredential.apiKey(apiCanary);
        ProviderCredential.OauthBearer oauthCred = ProviderCredential.oauthBearer(oauthCanary);
        ProviderCredential.GcpAdc adcCred =
                ProviderCredential.gcpAdc("my-proj-1", "us-central1", adcCanary);

        // 1. toString() and redactedString() always emit <redacted:kind>, never secrets.
        assertEquals("<redacted:api_key>", apiCred.toString());
        assertEquals("<redacted:oauth_bearer>", oauthCred.toString());
        assertEquals("<redacted:gcp_adc>", adcCred.toString());
        assertFalse(apiCred.toString().contains(apiCanary));
        assertFalse(oauthCred.toString().contains(oauthCanary));
        assertFalse(adcCred.toString().contains(adcCanary));

        // 2. Serialization via JsonCodec or JsonValue.fromJava is refused fail-closed without leaking secrets.
        for (ProviderCredential cred : List.of(apiCred, oauthCred, adcCred)) {
            UnsupportedOperationException ex =
                    assertThrows(
                            UnsupportedOperationException.class, () -> JsonCodec.stringify(cred));
            assertFalse(ex.getMessage().contains(apiCanary));
            assertFalse(ex.getMessage().contains(oauthCanary));
            assertFalse(ex.getMessage().contains(adcCanary));

            IllegalArgumentException ex2 =
                    assertThrows(IllegalArgumentException.class, () -> JsonValue.fromJava(cred));
            assertFalse(ex2.getMessage().contains(apiCanary));
            assertFalse(ex2.getMessage().contains(oauthCanary));
            assertFalse(ex2.getMessage().contains(adcCanary));
        }

        // 3. Incompatible provider construction error never leaks secret bytes.
        ProviderProfile openaiProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("openai-main", ProviderKind.OPENAI)
                                .credentialRef("ref-1")
                                .build());
        LlmProviderException incompat =
                assertThrows(
                        LlmProviderException.class,
                        () -> LlmProviders.create(openaiProfile, oauthCred));
        assertInstanceOf(LlmProviderError.Configuration.class, incompat.error());
        assertFalse(incompat.getMessage().contains(oauthCanary));

        // 4. Closing wipes guarded native secret memory and invalidates subsequent secret access.
        assertFalse(apiCred.isClosed());
        apiCred.close();
        assertTrue(apiCred.isClosed());
        apiCred.close(); // idempotent

        IllegalStateException afterClose =
                assertThrows(
                        IllegalStateException.class, () -> apiCred.withSecretBytes(b -> b.length));
        assertFalse(afterClose.getMessage().contains(apiCanary));

        oauthCred.close();
        assertTrue(oauthCred.isClosed());
        adcCred.close();
        assertTrue(adcCred.isClosed());

        // 5. Validation error on CR/LF injection never echoes secret canary.
        LlmProviderException crlfErr =
                assertThrows(
                        LlmProviderException.class,
                        () -> ProviderCredential.apiKey("sk-secret-canary\r\nX-Evil: 1"));
        assertInstanceOf(LlmProviderError.Configuration.class, crlfErr.error());
        assertFalse(crlfErr.getMessage().contains("sk-secret-canary"));
    }

    @Test
    void safeHeadersAllowlistAndNonAscii() {
        Map<String, List<String>> raw =
                Map.of(
                        "Authorization", List.of("Bearer sk-secret"),
                        "X-API-Key", List.of("sk-secret"),
                        "X-Goog-Api-Key", List.of("sk-secret"),
                        "Cookie", List.of("session=secret"),
                        "Retry-After", List.of("5"),
                        "X-Request-Id", List.of("req_123"),
                        "Anthropic-Request-Id", List.of("areq_456"),
                        "X-RateLimit-Remaining", List.of("9"),
                        "Anthropic-RateLimit-Tokens-Reset", List.of("2026-12-14T23:00:00Z"),
                        "Request-Id", List.of("bad-\u00E9-val"));
        Map<String, String> safe = SafeHeaders.capture(raw);
        assertEquals(6, safe.size());
        assertEquals("5", safe.get("retry-after"));
        assertEquals("req_123", safe.get("x-request-id"));
        assertEquals("areq_456", safe.get("anthropic-request-id"));
        assertEquals("9", safe.get("x-ratelimit-remaining"));
        assertEquals("2026-12-14T23:00:00Z", safe.get("anthropic-ratelimit-tokens-reset"));
        assertEquals("<non-ascii>", safe.get("request-id"));
        assertFalse(safe.containsKey("authorization"));
        assertFalse(safe.containsKey("x-api-key"));
        assertFalse(safe.containsKey("x-goog-api-key"));
        assertFalse(safe.containsKey("cookie"));
    }

    @Test
    void cassetteRecordingAndReplayRoundtrip() throws Exception {
        Path root = TckServerGuard.repoRoot();
        try (TckServerGuard server = TckServerGuard.start(root);
                HttpClient http =
                        HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()) {
            HttpRequest beginReq =
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__tck/session"))
                            .header("content-type", "application/json")
                            .POST(
                                    HttpRequest.BodyPublishers.ofString(
                                            JsonCodec.stringify(
                                                    JsonValue.objectBuilder()
                                                            .put(
                                                                    "scenario_id",
                                                                    "wire/openai-chat/loopback-authless-unary")
                                                            .build())))
                            .build();
            HttpResponse<String> beginResp =
                    http.send(beginReq, HttpResponse.BodyHandlers.ofString());
            String baseUrl =
                    JsonCodec.parse(beginResp.body())
                            .asObject()
                            .orElseThrow()
                            .getString("base_url")
                            .orElseThrow();

            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder(
                                            "ollama-local", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(baseUrl)
                                    .build());

            LlmRequest req =
                    LlmRequest.builder(
                                    "qwen3-coder",
                                    List.of(Message.user("Hello local")),
                                    64)
                            .sampling(new Sampling(0.2, null, null))
                            .build();

            CancellationToken cancel = CancellationToken.create();
            LlmResponse liveResp;
            LlmCassette cassette;
            try (RecordingProvider recorder =
                    new RecordingProvider(LlmProviders.create(profile, null))) {
                liveResp = recorder.dispatch(req, cancel);
                cassette = recorder.toCassette("local-echo");
            }

            // Round-trip cassette through JSON.
            LlmCassette reparsed = LlmCassette.fromJson(JsonCodec.parse(JsonCodec.stringify(cassette.toJson())));
            assertEquals(cassette, reparsed);

            try (ReplayProvider replayer =
                    ReplayProvider.fromCassette(ProviderKind.OPENAI_COMPATIBLE, reparsed)) {
                LlmResponse replayResp = replayer.dispatch(req, cancel);
                assertEquals(liveResp, replayResp);

                // Exhausted FIFO queue fails closed with internal error.
                LlmProviderException miss =
                        assertThrows(
                                LlmProviderException.class, () -> replayer.dispatch(req, cancel));
                assertEquals("internal", miss.error().kind());
            }
        }
    }

    @Test
    void reviewRegressionsFailClosed() {
        // 1. Unknown fields on core request/sampling/profile structs fail closed.
        LlmProviderException unknownSampling =
                assertThrows(
                        LlmProviderException.class,
                        () ->
                                LlmRequest.fromJson(
                                        JsonCodec.parse(
                                                """
                                                {
                                                  "model": "gpt-6.2-sol",
                                                  "messages": [{"role": "user", "content": [{"kind": "text", "text": "hi"}]}],
                                                  "max_tokens": 64,
                                                  "sampling": {"temprature": 0.2}
                                                }
                                                """)));
        assertTrue(unknownSampling.getMessage().contains("unknown field"));

        ProfileException unknownProfile =
                assertThrows(
                        ProfileException.class,
                        () ->
                                ProviderProfile.fromMap(
                                        Map.of(
                                                "id", "p1",
                                                "kind", "openai",
                                                "credential_ref", "k1",
                                                "extra", "bad")));
        assertInstanceOf(ProfileError.UnknownField.class, unknownProfile.error());

        // 2. Hostile Vertex project/location values must be rejected.
        assertThrows(
                LlmProviderException.class,
                () -> ProviderCredential.gcpAdc("my-proj", "attacker.example/x", "tok"));
        assertThrows(
                LlmProviderException.class,
                () -> ProviderCredential.gcpAdc("../evil", "us-central1", "tok"));
        assertThrows(
                LlmProviderException.class,
                () -> ProviderCredential.gcpAdc("UpperCase", "us-central1", "tok"));
        try (ProviderCredential.GcpAdc okAdc =
                ProviderCredential.gcpAdc("my-proj-1", "us-central1", "tok")) {
            assertEquals("my-proj-1", okAdc.project());
            assertEquals("us-central1", okAdc.location());
        }

        // 3. Exact 1 MiB SSE line ending with CRLF passes; 1 MiB + 1 byte fails.
        SseParser parser = new SseParser();
        byte[] exact = new byte[SseParser.MAX_SSE_LINE_BYTES + 4];
        byte[] prefix = "data: ".getBytes(StandardCharsets.UTF_8);
        System.arraycopy(prefix, 0, exact, 0, prefix.length);
        Arrays.fill(exact, prefix.length, SseParser.MAX_SSE_LINE_BYTES, (byte) 'a');
        exact[SseParser.MAX_SSE_LINE_BYTES] = '\r';
        exact[SseParser.MAX_SSE_LINE_BYTES + 1] = '\n';
        exact[SseParser.MAX_SSE_LINE_BYTES + 2] = '\r';
        exact[SseParser.MAX_SSE_LINE_BYTES + 3] = '\n';
        List<SseEvent> events = parser.pushBytes(exact);
        assertEquals(1, events.size());
        assertEquals(SseParser.MAX_SSE_LINE_BYTES - 6, events.getFirst().data().length());

        SseParser parser2 = new SseParser();
        byte[] over = new byte[SseParser.MAX_SSE_LINE_BYTES + 3];
        System.arraycopy(prefix, 0, over, 0, prefix.length);
        Arrays.fill(over, prefix.length, SseParser.MAX_SSE_LINE_BYTES + 1, (byte) 'a');
        over[SseParser.MAX_SSE_LINE_BYTES + 1] = '\r';
        over[SseParser.MAX_SSE_LINE_BYTES + 2] = '\n';
        SseParseException sseErr =
                assertThrows(SseParseException.class, () -> parser2.pushBytes(over));
        assertEquals(SseParseError.LINE_TOO_LONG, sseErr.error());

        // 4. Conflicting canonical_model aliases on the same profile fail closed as AmbiguousProvider.
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("dup", ProviderKind.OPENAI)
                                .credentialRef("ref")
                                .build());
        List<ModelSpec> catalog =
                List.of(
                        ModelSpec.fromJson(
                                JsonCodec.parse(
                                        """
                                        {
                                          "id": "m-one",
                                          "aliases": ["shared"],
                                          "provider": "openai",
                                          "display_name": "One",
                                          "context_window": 128000,
                                          "max_output": 4096,
                                          "capabilities": ["basic_completion"]
                                        }
                                        """)),
                        ModelSpec.fromJson(
                                JsonCodec.parse(
                                        """
                                        {
                                          "id": "m-two",
                                          "aliases": ["shared"],
                                          "provider": "openai",
                                          "display_name": "Two",
                                          "context_window": 128000,
                                          "max_output": 4096,
                                          "capabilities": ["basic_completion"]
                                        }
                                        """)));
        ModelRouteException routeErr =
                assertThrows(
                        ModelRouteException.class,
                        () -> ModelRouter.resolveModelRoute("shared", catalog, List.of(profile)));
        assertInstanceOf(ModelRouteError.AmbiguousProvider.class, routeErr.error());

        // 5. Chat Completions fails closed on invalid block placement (e.g. tool_result in assistant).
        ProviderProfile localProfile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("local", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:11434")
                                .build());
        try (LlmProvider compat = LlmProviders.create(localProfile, null)) {
            LlmRequest badReq =
                    LlmRequest.builder(
                                    "qwen",
                                    List.of(
                                            new Message(
                                                    Role.ASSISTANT,
                                                    List.of(
                                                            new ContentBlock.ToolResult(
                                                                    "c1", "out", false)))),
                                    32)
                            .build();
            LlmProviderException badBlock =
                    assertThrows(
                            LlmProviderException.class,
                            () -> compat.dispatch(badReq, CancellationToken.none()));
            assertInstanceOf(LlmProviderError.Internal.class, badBlock.error());
        }

        // 6. IPv4-mapped IPv6 loopback [::ffff:127.0.0.1] must fail closed as InsecureBaseUrl.
        ProfileException mappedLoopback =
                assertThrows(
                        ProfileException.class,
                        () ->
                                ProviderProfile.of(
                                        ProviderProfileParams.builder(
                                                        "v4mapped", ProviderKind.OPENAI_COMPATIBLE)
                                                .baseUrl("http://[::ffff:127.0.0.1]:8080")
                                                .build()));
        assertInstanceOf(ProfileError.InsecureBaseUrl.class, mappedLoopback.error());
    }

    @Test
    void closedVocabularyExhaustiveCanaries() {
        for (ProviderKind k : ProviderKind.values()) {
            int tag =
                    switch (k) {
                        case OPENAI -> 1;
                        case OPENAI_COMPATIBLE -> 2;
                        case GEMINI -> 3;
                        case ANTHROPIC -> 4;
                        case OPENROUTER -> 5;
                    };
            assertTrue(tag > 0);
        }
        for (ProviderAuthMode m : ProviderAuthMode.values()) {
            int tag =
                    switch (m) {
                        case UNSPECIFIED -> 1;
                        case API_KEY -> 2;
                        case OAUTH_BEARER -> 3;
                        case GCP_ADC -> 4;
                    };
            assertTrue(tag > 0);
        }
        for (UpstreamTimeoutPhase p : UpstreamTimeoutPhase.values()) {
            int tag =
                    switch (p) {
                        case REQUEST_DEADLINE -> 1;
                        case AWAITING_RESPONSE -> 2;
                        case STREAM_IDLE -> 3;
                    };
            assertTrue(tag > 0);
        }
        for (ReasoningEffort e : ReasoningEffort.values()) {
            int tag =
                    switch (e) {
                        case NONE -> 1;
                        case MINIMAL -> 2;
                        case LOW -> 3;
                        case MEDIUM -> 4;
                        case HIGH -> 5;
                    };
            assertTrue(tag > 0);
        }
        List<SafetyCategory> safety =
                List.of(
                        SafetyCategory.SAFETY,
                        SafetyCategory.RECITATION,
                        SafetyCategory.BLOCKLIST,
                        SafetyCategory.PROHIBITED_CONTENT,
                        SafetyCategory.SENSITIVE_PII,
                        SafetyCategory.MALFORMED_TOOL_CALL,
                        SafetyCategory.CYBER,
                        SafetyCategory.BIO,
                        SafetyCategory.FRONTIER_LLM,
                        SafetyCategory.GENERAL_HARMS,
                        SafetyCategory.other("x"));
        for (SafetyCategory s : safety) {
            int tag =
                    switch (s) {
                        case SafetyCategory.Safety _ -> 1;
                        case SafetyCategory.Recitation _ -> 2;
                        case SafetyCategory.Blocklist _ -> 3;
                        case SafetyCategory.ProhibitedContent _ -> 4;
                        case SafetyCategory.SensitivePii _ -> 5;
                        case SafetyCategory.MalformedToolCall _ -> 6;
                        case SafetyCategory.Cyber _ -> 7;
                        case SafetyCategory.Bio _ -> 8;
                        case SafetyCategory.FrontierLlm _ -> 9;
                        case SafetyCategory.GeneralHarms _ -> 10;
                        case SafetyCategory.Other _ -> 11;
                    };
            assertTrue(tag > 0);
        }
        List<FinishReason> reasons =
                List.of(
                        FinishReason.END_TURN,
                        FinishReason.MAX_TOKENS,
                        FinishReason.STOP_SEQUENCE,
                        FinishReason.TOOL_USE,
                        FinishReason.filtered(SafetyCategory.SAFETY));
        for (FinishReason fr : reasons) {
            int tag =
                    switch (fr) {
                        case FinishReason.EndTurn _ -> 1;
                        case FinishReason.MaxTokens _ -> 2;
                        case FinishReason.StopSequence _ -> 3;
                        case FinishReason.ToolUse _ -> 4;
                        case FinishReason.Filtered _ -> 5;
                    };
            assertTrue(tag > 0);
        }
        List<ContentBlock> blocks =
                List.of(
                        ContentBlock.text("a"),
                        new ContentBlock.ToolUse("1", "n", JsonValue.emptyObject(), null),
                        new ContentBlock.ToolResult("1", "ok", false),
                        new ContentBlock.Thinking("t", null, null),
                        new ContentBlock.RedactedThinking("d"));
        for (ContentBlock b : blocks) {
            int tag =
                    switch (b) {
                        case ContentBlock.Text _ -> 1;
                        case ContentBlock.ToolUse _ -> 2;
                        case ContentBlock.ToolResult _ -> 3;
                        case ContentBlock.Thinking _ -> 4;
                        case ContentBlock.RedactedThinking _ -> 5;
                    };
            assertTrue(tag > 0);
        }
        List<AggregatorError> aggErrors =
                List.of(
                        new AggregatorError.OverlappingToolUseStart(),
                        new AggregatorError.UnstartedToolUseDelta(),
                        new AggregatorError.UnstartedToolUseSignature(),
                        new AggregatorError.UnstartedToolUseStop(),
                        new AggregatorError.InvalidToolArgs("x"),
                        new AggregatorError.MissingFinishReason(),
                        new AggregatorError.UnterminatedToolUse());
        for (AggregatorError ae : aggErrors) {
            assertFalse(ae.kind().isEmpty());
        }
        List<CoercionError> coercionErrors =
                List.of(
                        new CoercionError.NoToolUseBlock(),
                        new CoercionError.ToolNameMismatch("a", "b"));
        for (CoercionError ce : coercionErrors) {
            assertFalse(ce.message().isEmpty());
        }
        List<StreamingChunk> chunks =
                List.of(
                        new StreamingChunk.TextDelta("a"),
                        new StreamingChunk.ThinkingDelta("b"),
                        new StreamingChunk.ThinkingSignature("s"),
                        new StreamingChunk.ThinkingEncrypted("e"),
                        new StreamingChunk.RedactedThinking("r"),
                        new StreamingChunk.ToolUseStart("1", "n"),
                        new StreamingChunk.ToolUseDelta("{}"),
                        new StreamingChunk.ToolUseSignature("sig"),
                        StreamingChunk.TOOL_USE_STOP,
                        new StreamingChunk.MessageDelta(FinishReason.END_TURN, TokenUsage.ZERO),
                        new StreamingChunk.ModelId("m"),
                        new StreamingChunk.UpstreamRouteChunk(new UpstreamRoute("0.01", "id")));
        assertEquals(12, chunks.size());
    }
}

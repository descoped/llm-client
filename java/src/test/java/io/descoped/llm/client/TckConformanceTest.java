package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.cassette.ReplayProvider;
import io.descoped.llm.client.egress.NoRetry;
import io.descoped.llm.client.egress.RateLimitRetry;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.egress.RetryBudgetParams;
import io.descoped.llm.client.egress.RetryContext;
import io.descoped.llm.client.egress.RetryDecision;
import io.descoped.llm.client.egress.RetryParams;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.AggregatorException;
import io.descoped.llm.client.error.CoercionError;
import io.descoped.llm.client.error.CoercionException;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ModelRouteError;
import io.descoped.llm.client.error.ModelRouteException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.Admission;
import io.descoped.llm.client.limiter.AimdCore;
import io.descoped.llm.client.limiter.AimdKey;
import io.descoped.llm.client.limiter.AimdLimiter;
import io.descoped.llm.client.limiter.AimdParams;
import io.descoped.llm.client.limiter.AimdSnapshot;
import io.descoped.llm.client.limiter.AttemptOutcome;
import io.descoped.llm.client.limiter.CallInfo;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.limiter.Permit;
import io.descoped.llm.client.limiter.Refusal;
import io.descoped.llm.client.limiter.Step;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.observer.Operation;
import io.descoped.llm.client.observer.RetrySource;
import io.descoped.llm.client.routing.CatalogReconciliation;
import io.descoped.llm.client.routing.ModelRouter;
import io.descoped.llm.client.routing.ResolvedModelRoute;
import io.descoped.llm.client.schema.DialectViolation;
import io.descoped.llm.client.schema.SchemaValidator;
import io.descoped.llm.client.schema.ToolCoercion;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.SseParser;
import io.descoped.llm.client.streaming.StreamAggregator;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiConsumer;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * Full executable TCK conformance runner ({@code tck/manifest.json}) verifying 100% parity against
 * Layer 1 pure vectors and Layer 2 HTTP+SSE wire scenarios via {@code tck/server}.
 */
final class TckConformanceTest {

    private static int countManifestCases(Path root) throws IOException {
        JsonValue.JsonObject manifest = loadJsonObject(root.resolve("tck/manifest.json"));
        int total = 0;
        for (JsonValue suiteVal : manifest.getArray("suites").orElseThrow().elements()) {
            total += suiteVal.asObject().orElseThrow().getArray("cases").orElseThrow().size();
        }
        return total;
    }

    private static JsonValue.JsonObject loadJsonObject(Path path) throws IOException {
        String raw = Files.readString(path, StandardCharsets.UTF_8);
        return JsonCodec.parse(raw).asObject().orElseThrow();
    }

    private static ProviderCredential parseCredential(JsonValue.JsonObject obj) {
        String kind = obj.getString("kind").orElse("");
        return switch (kind) {
            case "api_key" -> ProviderCredential.apiKey(obj.getString("key").orElse(""));
            case "oauth_bearer" -> ProviderCredential.oauthBearer(obj.getString("token").orElse(""));
            case "gcp_adc" ->
                    ProviderCredential.gcpAdc(
                            obj.getString("project").orElse(""),
                            obj.getString("location").orElse(""),
                            obj.getString("access_token").orElse(null));
            default ->
                    throw new LlmProviderError.Configuration("unknown credential kind: " + kind)
                            .toException();
        };
    }

    /**
     * Gives the request's MCP servers the credentials the scenario names ({@code
     * mcp_authorization}), which the JSON form of a request cannot hold. An entry with {@code
     * closed: true} is closed once set; one with {@code close_after_ms} is closed that long after
     * the call starts, which is now, by a thread added to {@code closers} for the caller to
     * interrupt when the call ends.
     */
    private static LlmRequest withMcpAuthorization(
            LlmRequest request,
            JsonValue.@Nullable JsonObject auth,
            List<ProviderCredential> created,
            List<Thread> closers) {
        if (auth == null) {
            return request;
        }
        Map<String, JsonValue> pending = new LinkedHashMap<>(auth.fields());
        List<ProviderTool> tools = new ArrayList<>(request.providerTools().size());
        for (ProviderTool tool : request.providerTools()) {
            if (tool instanceof ProviderTool.Mcp(var servers)) {
                List<McpServer> updated = new ArrayList<>(servers.size());
                for (McpServer server : servers) {
                    JsonValue value = pending.remove(server.name());
                    if (value == null) {
                        updated.add(server);
                    } else {
                        JsonValue.JsonObject entry = value.asObject().orElseThrow();
                        ProviderCredential credential = parseCredential(entry);
                        created.add(credential);
                        if (entry.getBoolean("closed").orElse(false)) {
                            credential.close();
                        }
                        Long delayMs = entry.getLong("close_after_ms").orElse(null);
                        if (delayMs != null) {
                            Runnable close = () -> closeCredentialAfter(credential, delayMs);
                            closers.add(Thread.ofVirtual().start(close));
                        }
                        updated.add(server.withAuthorization(credential));
                    }
                }
                tools.add(ProviderTool.mcp(updated));
            } else {
                tools.add(tool);
            }
        }
        if (!pending.isEmpty()) {
            throw new IllegalStateException(
                    "mcp_authorization names no server " + pending.keySet());
        }
        return new LlmRequest(
                request.model(),
                request.messages(),
                request.maxTokens(),
                request.tools(),
                request.toolChoice(),
                request.responseFormat(),
                request.sampling(),
                request.reasoning(),
                request.promptCaching(),
                tools,
                request.computerUse(),
                request.providerOptions());
    }

    @Test
    void tckConformance100Percent() throws Exception {
        Path root = TckServerGuard.repoRoot();
        List<String> passed = new ArrayList<>();
        List<String> failed = new ArrayList<>();

        try (TckServerGuard server = TckServerGuard.start(root);
                HttpClient controlHttp =
                        HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()) {
            runProfileVectors(root, passed, failed);
            runCredentialVectors(root, passed, failed);
            runClientTlsVectors(root, passed, failed);
            runRoutingVectors(root, passed, failed);
            runReconcileVectors(root, passed, failed);
            runSseVectors(root, passed, failed);
            runAggregatorVectors(root, passed, failed);
            runSchemaVectors(root, passed, failed);
            runRetryVectors(root, passed, failed);
            runLimiterVectors(root, passed, failed);
            runSafeHeaderVectors(root, passed, failed);
            runCassetteVectors(root, passed, failed);
            runRequestDecodingVectors(root, passed, failed);
            runDecisionVectors(root, passed, failed);
            runCassetteReplayVectors(root, passed, failed);
            runResponseHelperVectors(root, passed, failed);
            runMessageHelperVectors(root, passed, failed);
            runWireSuites(root, controlHttp, server.baseUrl(), passed, failed);
        }

        List<JsonValue> passedJson = passed.stream().map(s -> (JsonValue) JsonValue.of(s)).toList();
        List<JsonValue> failedJson = failed.stream().map(s -> (JsonValue) JsonValue.of(s)).toList();
        JsonValue.JsonObject report =
                JsonValue.objectBuilder()
                        .put("spec_version", "0.3")
                        .put("language", "java")
                        .put("passed", JsonValue.array(passedJson))
                        .put("failed", JsonValue.array(failedJson))
                        .put("not_applicable", JsonValue.array())
                        .build();
        Path reportPath = root.resolve("tck-report-java.json");
        Files.writeString(
                reportPath, JsonCodec.stringifyPretty(report) + "\n", StandardCharsets.UTF_8);

        int expectedCases = countManifestCases(root);
        assertTrue(failed.isEmpty(), () -> "TCK failed " + failed.size() + " case(s): " + failed);
        assertEquals(
                expectedCases,
                passed.size(),
                () -> "Expected all " + expectedCases + " TCK cases to pass");

        Process parity =
                new ProcessBuilder(
                                "python3",
                                root.resolve("tck/verify_parity.py").toString(),
                                "--manifest",
                                root.resolve("tck/manifest.json").toString(),
                                "--repo-root",
                                root.toString(),
                                "--reports",
                                reportPath.toString())
                        .redirectErrorStream(true)
                        .start();
        String output = new String(parity.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        int exit = parity.waitFor();
        assertEquals(0, exit, () -> "verify_parity.py failed:\n" + output);
        assertTrue(
                output.contains(expectedCases + " required cases verified")
                        && output.contains("1 language report(s) at 100% parity"),
                () -> "Unexpected verify_parity.py output:\n" + output);
    }

    private static void runProfileVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/profile-validation.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean expectOk = exp.getBoolean("ok").orElseThrow();
            boolean ok;
            try {
                ProviderProfile profile = ProviderProfile.fromJson(c.get("input"));
                if (expectOk) {
                    ok = profile.toJson().equals(exp.get("normalized"));
                    if (!ok) {
                        System.err.println(
                                id + ": normalized mismatch\ngot: " + profile.toJson() + "\nexp: " + exp.get("normalized"));
                    }
                } else {
                    System.err.println(id + ": expected error, got ok " + profile);
                    ok = false;
                }
            } catch (ProfileException ex) {
                if (expectOk) {
                    System.err.println(id + ": expected ok, got " + ex.error());
                    ok = false;
                } else {
                    ProfileError err = ex.error();
                    boolean kindOk = err.kind().equals(exp.getString("error_kind").orElseThrow());
                    boolean fieldOk = true;
                    Optional<String> expField = exp.getString("field");
                    if (expField.isPresent()) {
                        fieldOk =
                                switch (err) {
                                    case ProfileError.UnknownField(var f) -> f.equals(expField.get());
                                    case ProfileError.FieldNotHonoured(var f, _) ->
                                            f.equals(expField.get());
                                    default -> false;
                                };
                    }
                    ok = kindOk && fieldOk;
                    if (!ok) {
                        System.err.println(id + ": error mismatch: got " + err + ", exp " + exp);
                    }
                }
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static void runCredentialVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc =
                loadJsonObject(root.resolve("tck/vectors/credential-redaction.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean ok;
            if (c.containsKey("provider_kind")) {
                boolean expectOk = exp.getBoolean("ok").orElseThrow();
                ProviderKind kind =
                        ProviderKind.fromWireValue(c.getString("provider_kind").orElseThrow());
                String baseUrl =
                        c.getString("base_url")
                                .orElse(
                                        kind == ProviderKind.OPENAI_COMPATIBLE
                                                ? "https://example.com"
                                                : null);
                ProviderCredential cred =
                        c.getObject("credential").map(TckConformanceTest::parseCredential).orElse(null);
                try {
                    ProviderProfile profile =
                            ProviderProfile.of(
                                    ProviderProfileParams.builder("tck-cred-check", kind)
                                            .baseUrl(baseUrl)
                                            .apiVersion(c.getString("api_version").orElse(null))
                                            .deployment(c.getString("deployment").orElse(null))
                                            .build());
                    try {
                        ClientOptions.Builder options = ClientOptions.builder();
                        c.getObject("client_options")
                                .ifPresent(
                                        co -> {
                                            co.getString("openrouter_referer")
                                                    .ifPresent(options::openrouterReferer);
                                            co.getString("openrouter_title")
                                                    .ifPresent(options::openrouterTitle);
                                        });
                        try (Provider _ = LlmProviders.create(profile, cred, options.build())) {
                            ok = expectOk;
                        }
                    } catch (LlmProviderException ex) {
                        ok =
                                !expectOk
                                        && ex.error()
                                                .kind()
                                                .equals(exp.getString("error_kind").orElseThrow())
                                        && refusalHidesSecret(ex, exp);
                    }
                } finally {
                    if (cred != null) {
                        cred.close();
                    }
                }
            } else if (exp.getBoolean("ok").orElseThrow()) {
                try (ProviderCredential cred =
                        parseCredential(c.getObject("credential").orElseThrow())) {
                    String str = cred.toString();
                    String redacted = cred.redactedString();
                    String secret = exp.getString("must_not_contain").orElseThrow();
                    String expectedRedacted = exp.getString("redacted_string").orElseThrow();
                    ok =
                            cred.authMode()
                                            .wireValue()
                                            .equals(exp.getString("auth_mode").orElseThrow())
                                    && str.equals(expectedRedacted)
                                    && redacted.equals(expectedRedacted)
                                    && !str.contains(secret)
                                    && !redacted.contains(secret);
                } catch (LlmProviderException ex) {
                    ok = false;
                }
            } else {
                try (ProviderCredential _ =
                        parseCredential(c.getObject("credential").orElseThrow())) {
                    ok = false;
                } catch (LlmProviderException ex) {
                    ok =
                            ex.error().kind().equals(exp.getString("error_kind").orElseThrow())
                                    && refusalHidesSecret(ex, exp);
                }
            }
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    /** Trust anchors and client identity (spec section 6.6): what builds, and what is refused. */
    private static void runClientTlsVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/client-tls.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean expectOk = exp.getBoolean("ok").orElseThrow();
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("gateway", ProviderKind.OPENAI_COMPATIBLE)
                                    .baseUrl(c.getString("base_url").orElseThrow())
                                    .build());
            boolean ok;
            try (ProviderCredential cred = ProviderCredential.apiKey("key");
                    ClientIdentity identity =
                            c.getObject("client_identity")
                                    .map(
                                            pem ->
                                                    ClientIdentity.of(
                                                            pem.getString("certificate_chain_pem")
                                                                    .orElseThrow(),
                                                            pem.getString("private_key_pem")
                                                                    .orElseThrow()))
                                    .orElse(null)) {
                ClientOptions options =
                        ClientOptions.builder()
                                .trustAnchorsPem(c.getString("trust_anchors_pem").orElse(null))
                                .clientIdentity(identity)
                                .build();
                try (Provider _ = LlmProviders.create(profile, cred, options)) {
                    ok = expectOk;
                }
                Optional<String> redacted = exp.getString("redacted_string");
                if (redacted.isPresent()) {
                    ok &=
                            redacted.get().equals(identity.toString())
                                    && redacted.get().equals(identity.redactedString());
                }
                String printed = identity + " " + options;
                ok &= exp.getString("must_not_contain").filter(printed::contains).isEmpty();
            } catch (LlmProviderException ex) {
                ok =
                        !expectOk
                                && ex.error().kind().equals(exp.getString("error_kind").orElseThrow())
                                && refusalHidesSecret(ex, exp);
                if (!ok) {
                    System.err.println(id + ": " + ex.error());
                }
            }
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    /** The text of a file of {@code tck/tls}. */
    static String tlsFile(String name) throws IOException {
        return Files.readString(TckServerGuard.repoRoot().resolve("tck/tls").resolve(name));
    }

    /** A refused credential's error must not echo the secret in its message or string form. */
    private static boolean refusalHidesSecret(LlmProviderException ex, JsonValue.JsonObject exp) {
        return exp.getString("must_not_contain")
                .map(
                        secret ->
                                !String.valueOf(ex.getMessage()).contains(secret)
                                        && !ex.toString().contains(secret)
                                        && !ex.error().toString().contains(secret))
                .orElse(true);
    }

    private static void runReconcileVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc =
                loadJsonObject(root.resolve("tck/vectors/catalog-reconciliation.json"));
        List<ModelSpec> catalog = new ArrayList<>();
        for (JsonValue item : doc.getArray("catalog").orElseThrow().elements()) {
            catalog.add(ModelSpec.fromJson(item));
        }
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            List<ModelInfo> listed =
                    strings(c.getArray("listed").orElseThrow()).stream()
                            .map(ModelInfo::new)
                            .toList();
            CatalogReconciliation got =
                    ModelRouter.reconcileCatalog(
                            ProviderKind.fromWireValue(c.getString("kind").orElseThrow()),
                            catalog,
                            listed);
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean ok =
                    got.uncataloged().equals(strings(exp.getArray("uncataloged").orElseThrow()))
                            && got.unlisted().equals(strings(exp.getArray("unlisted").orElseThrow()));
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static List<String> strings(JsonValue.JsonArray array) {
        return array.elements().stream().map(v -> v.asString().orElseThrow()).toList();
    }

    private static void runRoutingVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/model-routing.json"));
        List<ModelSpec> catalog = new ArrayList<>();
        for (JsonValue item : doc.getArray("catalog").orElseThrow().elements()) {
            catalog.add(ModelSpec.fromJson(item));
        }
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            List<ProviderProfile> profiles = new ArrayList<>();
            for (JsonValue p : c.getArray("profiles").orElseThrow().elements()) {
                profiles.add(ProviderProfile.fromJson(p));
            }
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean expectOk = exp.getBoolean("ok").orElseThrow();
            boolean ok;
            String operation = c.getString("operation").orElse("resolve_model_route");
            try {
                ok =
                        switch (operation) {
                            case "resolve_model_route" -> {
                                ResolvedModelRoute route =
                                        ModelRouter.resolveModelRoute(
                                                c.getString("model").orElseThrow(),
                                                catalog,
                                                profiles);
                                yield expectOk
                                        && route.profileId()
                                                .equals(exp.getString("profile_id").orElseThrow())
                                        && route.canonicalModel()
                                                .equals(
                                                        exp.getString("canonical_model")
                                                                .orElseThrow());
                            }
                            case "refuse_ambiguous_routes" -> {
                                ModelRouter.refuseAmbiguousRoutes(catalog, profiles);
                                yield expectOk && !exp.containsKey("profile_id");
                            }
                            default ->
                                    throw new IllegalStateException(
                                            "unknown model-routing operation '"
                                                    + operation
                                                    + "' in "
                                                    + id);
                        };
            } catch (ModelRouteException ex) {
                if (expectOk) {
                    ok = false;
                } else {
                    ModelRouteError err = ex.error();
                    boolean kindOk = err.kind().equals(exp.getString("error_kind").orElseThrow());
                    boolean detailOk =
                            switch (err) {
                                case ModelRouteError.NotInCatalog(var model) ->
                                        model.equals(exp.getString("model").orElseThrow());
                                case ModelRouteError.NoConfiguredProvider(
                                                var model, var providers) -> {
                                    List<String> expP =
                                            exp.getArray("providers").orElseThrow().elements().stream()
                                                    .map(v -> v.asString().orElseThrow())
                                                    .toList();
                                    yield model.equals(exp.getString("model").orElseThrow())
                                            && providers.equals(expP);
                                }
                                case ModelRouteError.AmbiguousProvider(var model, var profs) -> {
                                    List<String> expP =
                                            exp.getArray("profiles").orElseThrow().elements().stream()
                                                    .map(v -> v.asString().orElseThrow())
                                                    .toList();
                                    yield model.equals(exp.getString("model").orElseThrow())
                                            && profs.equals(expP);
                                }
                            };
                    ok = kindOk && detailOk;
                }
            }
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    /** Push size for a generated SSE case (spec §8.1). */
    private static final int SSE_GENERATED_PUSH_BYTES = 65_536;

    /**
     * Builds a generated SSE case: {@code lines} lines of {@code data: } padded with {@code a} to
     * {@code line_bytes} bytes, each followed by {@code \n} except the last when {@code
     * terminated} is false.
     */
    private static byte[] generatedSseInput(JsonValue.JsonObject generated) {
        int lineBytes = generated.getLong("line_bytes").orElseThrow().intValue();
        int lines = generated.getLong("lines").orElseThrow().intValue();
        boolean terminated = generated.getBoolean("terminated").orElseThrow();
        byte[] prefix = "data: ".getBytes(StandardCharsets.UTF_8);
        byte[] input = new byte[(lineBytes + 1) * lines - (terminated ? 0 : 1)];
        int offset = 0;
        for (int i = 0; i < lines; i++) {
            System.arraycopy(prefix, 0, input, offset, prefix.length);
            Arrays.fill(input, offset + prefix.length, offset + lineBytes, (byte) 'a');
            offset += lineBytes;
            if (terminated || i + 1 < lines) {
                input[offset++] = '\n';
            }
        }
        return input;
    }

    private static void runSseVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/sse-parser.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean expectOk = exp.getBoolean("ok").orElseThrow();
            SseParser parser = new SseParser();
            boolean ok;
            try {
                List<SseEvent> events = new ArrayList<>();
                Optional<JsonValue.JsonObject> generated = c.getObject("generated");
                if (generated.isPresent()) {
                    byte[] input = generatedSseInput(generated.get());
                    for (int start = 0; start < input.length; start += SSE_GENERATED_PUSH_BYTES) {
                        int length = Math.min(SSE_GENERATED_PUSH_BYTES, input.length - start);
                        events.addAll(parser.pushBytes(input, start, length));
                    }
                    // A generated case that expects an error must fail in a push, so finish is
                    // not called.
                    if (expectOk) {
                        events.addAll(parser.finish());
                    }
                } else {
                    List<byte[]> pushes = new ArrayList<>();
                    for (JsonValue ch : c.getArray("chunks").orElseThrow().elements()) {
                        pushes.add(ch.asString().orElseThrow().getBytes(StandardCharsets.UTF_8));
                    }
                    Optional<JsonValue.JsonNumber> pushBytes = c.getNumber("push_bytes");
                    if (pushBytes.isPresent()) {
                        int size = Math.toIntExact(pushBytes.get().exactLong().orElseThrow());
                        ByteArrayOutputStream joined = new ByteArrayOutputStream();
                        pushes.forEach(joined::writeBytes);
                        byte[] input = joined.toByteArray();
                        for (int start = 0; start < input.length; start += size) {
                            int length = Math.min(size, input.length - start);
                            events.addAll(parser.pushBytes(input, start, length));
                        }
                    } else {
                        for (byte[] push : pushes) {
                            events.addAll(parser.pushBytes(push));
                        }
                    }
                    events.addAll(parser.finish());
                }
                Optional<JsonValue.JsonArray> eventDataBytes = exp.getArray("event_data_bytes");
                if (expectOk && eventDataBytes.isPresent()) {
                    List<Long> want = new ArrayList<>();
                    for (JsonValue n : eventDataBytes.get().elements()) {
                        want.add(n.asNumber().orElseThrow().exactLong().orElseThrow());
                    }
                    List<Long> got = new ArrayList<>();
                    for (SseEvent ev : events) {
                        got.add((long) ev.data().getBytes(StandardCharsets.UTF_8).length);
                    }
                    ok = got.equals(want);
                } else if (expectOk) {
                    List<SseEvent> expectedEvents = new ArrayList<>();
                    for (JsonValue evVal : exp.getArray("events").orElseThrow().elements()) {
                        JsonValue.JsonObject e = evVal.asObject().orElseThrow();
                        expectedEvents.add(
                                new SseEvent(
                                        e.getString("event").orElse(null),
                                        e.getString("data").orElseThrow()));
                    }
                    ok = events.equals(expectedEvents);
                } else {
                    ok = false;
                }
            } catch (SseParseException ex) {
                ok =
                        !expectOk
                                && ex.error()
                                        .toProviderError()
                                        .kind()
                                        .equals(exp.getString("error_kind").orElseThrow());
            }
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static void runAggregatorVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc =
                loadJsonObject(root.resolve("tck/vectors/stream-aggregator.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean expectOk = exp.getBoolean("ok").orElseThrow();
            StreamAggregator agg = new StreamAggregator();
            boolean ok;
            try {
                for (JsonValue chVal : c.getArray("chunks").orElseThrow().elements()) {
                    agg.push(StreamingChunk.fromJson(chVal));
                }
                LlmResponse resp = agg.finalizeResponse();
                if (expectOk) {
                    LlmResponse expResp = LlmResponse.fromJson(exp.get("response"));
                    ok = resp.equals(expResp);
                    if (!ok) {
                        System.err.println(id + ": response mismatch\ngot: " + resp + "\nexp: " + expResp);
                    }
                } else {
                    System.err.println(id + ": expected err, got " + resp);
                    ok = false;
                }
            } catch (AggregatorException ex) {
                ok =
                        !expectOk
                                && ex.error()
                                        .kind()
                                        .equals(exp.getString("error_kind").orElseThrow());
                if (!ok) {
                    System.err.println(id + ": unexpected aggregator error " + ex.error());
                }
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static void runSchemaVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/schema-dialect.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            String op = c.getString("operation").orElseThrow();
            boolean ok =
                    switch (op) {
                        case "validate_dialect" -> {
                            Optional<DialectViolation> violation =
                                    SchemaValidator.validateDialect(c.get("schema"));
                            if (exp.getBoolean("ok").orElseThrow()) {
                                yield violation.isEmpty();
                            }
                            if (violation.isEmpty()) {
                                yield false;
                            }
                            Optional<String> expPath = exp.getString("path");
                            yield expPath.isEmpty() || violation.get().path().equals(expPath.get());
                        }
                        case "is_strict_conformant" ->
                                SchemaValidator.isStrictConformant(c.get("schema"))
                                        == exp.getBoolean("strict").orElseThrow();
                        case "coerce_roundtrip" -> {
                            String toolName = c.getString("tool_name").orElseThrow();
                            ToolCoercion.CoercedTool coerced =
                                    ToolCoercion.coerceViaToolUse(toolName, "coerce", c.get("schema"));
                            LlmResponse resp = LlmResponse.fromJson(c.get("response"));
                            JsonValue.JsonObject.Builder outcome = JsonValue.objectBuilder();
                            try {
                                outcome.put(
                                        "extracted",
                                        ToolCoercion.extractCoercedResponse(resp, toolName));
                            } catch (CoercionException e) {
                                outcome.put("error", coercionErrorJson(e.error()));
                            }
                            yield coerced.tool().name().equals(toolName)
                                    && coerced.toolChoice().equals(ToolChoice.tool(toolName))
                                    && outcome.build().equals(exp);
                        }
                        default -> throw new IllegalStateException("Unknown schema op: " + op);
                    };
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static JsonValue.JsonObject coercionErrorJson(CoercionError error) {
        return switch (error) {
            case CoercionError.MalformedOutput _ ->
                    JsonValue.objectBuilder().put("kind", "malformed_output").build();
            case CoercionError.NoToolUseBlock _ ->
                    JsonValue.objectBuilder().put("kind", "no_tool_use_block").build();
            case CoercionError.ToolNameMismatch(var expected, var found) ->
                    JsonValue.objectBuilder()
                            .put("kind", "tool_name_mismatch")
                            .put("expected", expected)
                            .put("found", found)
                            .build();
        };
    }

    private static void runRetryVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/retry-policy.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            String op = c.getString("operation").orElseThrow();
            boolean ok =
                    switch (op) {
                        case "parse_delay_hint" -> {
                            Map<String, List<String>> headers = new LinkedHashMap<>();
                            c.getObject("headers")
                                    .orElseThrow()
                                    .fields()
                                    .forEach(
                                            (name, value) ->
                                                    headers.computeIfAbsent(
                                                                    name, _ -> new ArrayList<>())
                                                            .add(value.asString().orElseThrow()));
                            Instant now =
                                    Instant.ofEpochSecond(c.getLong("now_epoch_s").orElseThrow());
                            long cap = c.getLong("cap_ms").orElseThrow();
                            Optional<Long> got =
                                    RetryPolicy.parseDelayHint(headers, now)
                                            .map(d -> Math.min(d.toMillis(), cap));
                            yield got.equals(c.getLong("expected_ms"));
                        }
                        case "body_delay_hint" -> {
                            ProviderKind kind =
                                    ProviderKind.fromWireValue(
                                            c.getString("provider_kind").orElseThrow());
                            byte[] body =
                                    c.getString("body")
                                            .orElseThrow()
                                            .getBytes(StandardCharsets.UTF_8);
                            Optional<Long> got =
                                    RetryPolicy.bodyDelayHint(
                                                    kind,
                                                    body,
                                                    Instant.ofEpochSecond(
                                                            c.getLong("now_epoch_s").orElse(0L)))
                                            .map(Duration::toMillis);
                            yield got.equals(c.getLong("expected_ms"));
                        }
                        case "rate_limit_reason" -> {
                            ProviderKind kind =
                                    ProviderKind.fromWireValue(
                                            c.getString("provider_kind").orElseThrow());
                            byte[] body =
                                    c.getString("body")
                                            .orElseThrow()
                                            .getBytes(StandardCharsets.UTF_8);
                            yield RetryPolicy.rateLimitReason(kind, body)
                                    .wireValue()
                                    .equals(c.getString("expected").orElseThrow());
                        }
                        case "decide" -> {
                            RetryPolicy policy =
                                    buildShippedPolicy(c.getObject("policy").orElseThrow());
                            RetryContext context =
                                    retryContextFrom(c.getObject("context").orElseThrow());
                            yield decisionMatches(policy.decide(context), c.get("expected"));
                        }
                        case "decide_sequence" -> {
                            RetryPolicy policy =
                                    buildShippedPolicy(c.getObject("policy").orElseThrow());
                            yield decideSequence(id, policy, c);
                        }
                        case "construct_policy" -> {
                            String got;
                            try {
                                buildShippedPolicy(c.getObject("policy").orElseThrow());
                                got = "ok";
                            } catch (LlmProviderException ex) {
                                got =
                                        ex.error() instanceof LlmProviderError.Configuration
                                                ? "configuration"
                                                : "other";
                            }
                            yield got.equals(c.getString("expected").orElseThrow());
                        }
                        default -> throw new IllegalStateException("Unknown retry op: " + op);
                    };
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    /**
     * Runs a {@code decide_sequence} case's steps in order on one policy instance (spec section
     * 8.1): a {@code decide} step compares its decision with {@code expected}, a {@code success}
     * step calls {@code onSuccess}, and {@code repeat} runs a step that many times.
     */
    private static boolean decideSequence(String id, RetryPolicy policy, JsonValue.JsonObject c) {
        boolean ok = true;
        int n = 0;
        for (JsonValue stepVal : c.getArray("steps").orElseThrow().elements()) {
            JsonValue.JsonObject step = stepVal.asObject().orElseThrow();
            long repeat = step.getLong("repeat").orElse(1L);
            for (long i = 0; i < repeat; i++) {
                Optional<JsonValue.JsonObject> success = step.getObject("success");
                if (success.isPresent()) {
                    policy.onSuccess(callInfoFrom(success.get()));
                } else {
                    RetryContext context =
                            retryContextFrom(step.getObject("decide").orElseThrow());
                    if (!decisionMatches(policy.decide(context), step.get("expected"))) {
                        System.err.println(id + ": step " + n + " decided otherwise");
                        ok = false;
                    }
                }
            }
            n++;
        }
        return ok;
    }

    private static Optional<Duration> durationMs(JsonValue.JsonObject params, String name) {
        return params.getLong(name).map(Duration::ofMillis);
    }

    /** A shipped policy from its TCK form: {@code kind}, durations in {@code _ms}, and {@code random} fixing r. */
    private static RetryPolicy buildShippedPolicy(JsonValue.JsonObject p) {
        RetryParams.Builder params = RetryParams.builder();
        p.getLong("max_retries").ifPresent(v -> params.maxRetries(Math.toIntExact(v)));
        durationMs(p, "backoff_base_ms").ifPresent(params::backoffBase);
        durationMs(p, "backoff_ceiling_ms").ifPresent(params::backoffCeiling);
        durationMs(p, "max_retry_after_ms").ifPresent(params::maxRetryAfter);
        p.getNumber("random")
                .ifPresent(
                        r -> {
                            double fixed = r.doubleValue();
                            params.random(() -> fixed);
                        });
        String kind = p.getString("kind").orElseThrow();
        return switch (kind) {
            case "rate_limit" -> new RateLimitRetry(params.build());
            case "resilient" ->
                    new ResilientRetry(
                            params.build(),
                            durationMs(p, "max_elapsed_ms")
                                    .orElse(ResilientRetry.DEFAULT_MAX_ELAPSED),
                            new RetryBudgetParams(
                                    budgetParam(
                                            p,
                                            "budget_capacity",
                                            RetryBudgetParams.DEFAULT_CAPACITY),
                                    budgetParam(
                                            p,
                                            "budget_retry_cost",
                                            RetryBudgetParams.DEFAULT_RETRY_COST),
                                    budgetParam(
                                            p,
                                            "budget_success_credit",
                                            RetryBudgetParams.DEFAULT_SUCCESS_CREDIT)));
            case "none" -> NoRetry.INSTANCE;
            default -> throw new IllegalStateException("unknown policy kind " + kind);
        };
    }

    /**
     * A budget parameter from its TCK form, an integer; a negative one reaches {@link
     * RetryBudgetParams}, which refuses it as construction must.
     */
    private static int budgetParam(JsonValue.JsonObject p, String name, int fallback) {
        return p.getLong(name).map(Math::toIntExact).orElse(fallback);
    }

    /** The status of an error; a case that states none expects none. */
    private static void checkStatus(Integer status, JsonValue.JsonObject expected) {
        Integer want = expected.getLong("status").map(Long::intValue).orElse(null);
        if (!Objects.equals(status, want)) {
            throw new AssertionError("status mismatch: got " + status + ", exp " + want);
        }
    }

    private static void putStatus(JsonValue.JsonObject.Builder out, Integer status) {
        if (status != null) {
            out.put("status", status.longValue());
        }
    }

    /** An error from its TCK form {@code {kind, reason?, retry_after_seconds?, status?, phase?}}. */
    private static LlmProviderError errorFrom(JsonValue.JsonObject v) {
        String kind = v.getString("kind").orElseThrow();
        Integer status = v.getLong("status").map(Long::intValue).orElse(null);
        return switch (kind) {
            case "rate_limited" ->
                    new LlmProviderError.RateLimited(
                            RateLimitReason.fromWireValue(v.getString("reason").orElseThrow()),
                            v.getLong("retry_after_seconds").orElse(null));
            case "transient" -> new LlmProviderError.Transient(status, "");
            case "status" -> new LlmProviderError.Status(status, "");
            case "upstream_timeout" ->
                    new LlmProviderError.UpstreamTimeout(
                            Arrays.stream(UpstreamTimeoutPhase.values())
                                    .filter(
                                            ph ->
                                                    ph.wireValue()
                                                            .equals(
                                                                    v.getString("phase")
                                                                            .orElseThrow()))
                                    .findFirst()
                                    .orElseThrow());
            case "http" -> new LlmProviderError.Http("");
            case "cancelled" -> new LlmProviderError.Cancelled();
            default -> throw new IllegalStateException("unsupported TCK error kind " + kind);
        };
    }

    /** The TCK projection of an error: its kind and the fields a case may state. */
    private static JsonValue.JsonObject errorProjection(LlmProviderError e) {
        JsonValue.JsonObject.Builder out = JsonValue.objectBuilder().put("kind", e.kind());
        switch (e) {
            case LlmProviderError.RateLimited(var reason, var secs, _) -> {
                out.put("reason", reason.wireValue());
                if (secs != null) {
                    out.put("retry_after_seconds", (long) secs);
                }
            }
            case LlmProviderError.Transient(var status, _) -> putStatus(out, status);
            case LlmProviderError.Status(var status, _) -> putStatus(out, status);
            case LlmProviderError.UpstreamTimeout(var phase) -> out.put("phase", phase.wireValue());
            case LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.CapabilityUnsupported _,
                    LlmProviderError.ContextExceeded _,
                    LlmProviderError.Filtered _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Http _,
                    LlmProviderError.Internal _ -> {}
        }
        return out.build();
    }

    private static Operation operationFrom(String wire) {
        return Arrays.stream(Operation.values())
                .filter(op -> op.wireValue().equals(wire))
                .findFirst()
                .orElseThrow(() -> new IllegalStateException("unknown operation " + wire));
    }

    private static CallInfo callInfoFrom(JsonValue.JsonObject v) {
        return new CallInfo(
                operationFrom(v.getString("operation").orElseThrow()),
                v.getString("provider").orElseThrow(),
                ProviderKind.fromWireValue(v.getString("provider_kind").orElseThrow()),
                v.getString("model").orElse(null));
    }

    private static JsonValue.JsonObject callInfoJson(
            Operation operation, String provider, ProviderKind kind, String model) {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder()
                        .put("operation", operation.wireValue())
                        .put("provider", provider)
                        .put("provider_kind", kind.wireValue());
        if (model != null) {
            b.put("model", model);
        }
        return b.build();
    }

    private static RetryContext retryContextFrom(JsonValue.JsonObject v) {
        CallInfo info = callInfoFrom(v);
        return new RetryContext(
                info.operation(),
                info.provider(),
                info.providerKind(),
                info.model(),
                Math.toIntExact(v.getLong("attempt").orElseThrow()),
                Duration.ofMillis(v.getLong("elapsed_ms").orElseThrow()),
                errorFrom(v.getObject("error").orElseThrow()),
                durationMs(v, "retry_after_ms").orElse(null));
    }

    private static RetryDecision decisionFrom(JsonValue v) {
        if (v.asString().filter("stop"::equals).isPresent()) {
            return RetryDecision.stop();
        }
        if (v.asString().filter("invalid"::equals).isPresent()) {
            // spec section 8.2: a 1.5 ms delay, which no language may accept.
            return RetryDecision.retry(Duration.ofNanos(1_500_000), RetrySource.BACKOFF);
        }
        JsonValue.JsonObject retry = v.asObject().orElseThrow().getObject("retry").orElseThrow();
        return RetryDecision.retry(
                Duration.ofMillis(retry.getLong("delay_ms").orElseThrow()),
                sourceFrom(retry.getString("source").orElseThrow()));
    }

    private static RetrySource sourceFrom(String wire) {
        return Arrays.stream(RetrySource.values())
                .filter(s -> s.wireValue().equals(wire))
                .findFirst()
                .orElseThrow(() -> new IllegalStateException("unknown retry source " + wire));
    }

    private static boolean decisionMatches(RetryDecision got, JsonValue expected) {
        return switch (got) {
            case RetryDecision.Stop _ -> expected.asString().filter("stop"::equals).isPresent();
            case RetryDecision.Retry(var delay, var source) -> {
                Optional<JsonValue.JsonObject> exp = expected.asObject();
                yield exp.isPresent()
                        && exp.get().getLong("delay_ms").equals(Optional.of(delay.toMillis()))
                        && sourceFrom(exp.get().getString("source").orElseThrow()) == source;
            }
        };
    }

    private static AimdParams aimdParamsFrom(JsonValue.JsonObject v) {
        AimdParams.Builder params = AimdParams.builder();
        v.getString("key").map(AimdKey::fromWireValue).ifPresent(params::key);
        v.getLong("initial_limit").ifPresent(n -> params.initialLimit(Math.toIntExact(n)));
        v.getLong("min_limit").ifPresent(n -> params.minLimit(Math.toIntExact(n)));
        v.getLong("max_limit").ifPresent(n -> params.maxLimit(Math.toIntExact(n)));
        v.getNumber("decrease_factor").ifPresent(f -> params.decreaseFactor(f.doubleValue()));
        v.getNumber("hinted_decrease_factor")
                .ifPresent(f -> params.hintedDecreaseFactor(f.doubleValue()));
        durationMs(v, "max_pause_ms").ifPresent(params::maxPause);
        durationMs(v, "max_queue_wait_ms").ifPresent(params::maxQueueWait);
        return params.build();
    }

    private static AttemptOutcome outcomeFrom(JsonValue.JsonObject v) {
        return new AttemptOutcome(
                v.getLong("http_status").map(Long::intValue).orElse(null),
                v.getObject("error").map(TckConformanceTest::errorFrom).orElse(null),
                durationMs(v, "retry_after_ms").orElse(null),
                Map.of(),
                v.getBoolean("usage").orElse(false) ? new TokenUsage(0L, 0L, 0L) : null);
    }

    private static void runLimiterVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/limiter-aimd.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            String op = c.getString("operation").orElseThrow();
            String problem =
                    switch (op) {
                        case "construct_aimd" -> {
                            String got;
                            try {
                                new AimdCore(aimdParamsFrom(c.getObject("limiter").orElseThrow()));
                                got = "ok";
                            } catch (LlmProviderException ex) {
                                got =
                                        ex.error() instanceof LlmProviderError.Configuration
                                                ? "configuration"
                                                : "other";
                            }
                            yield got.equals(c.getString("expected").orElseThrow())
                                    ? null
                                    : "construct: got " + got;
                        }
                        case "aimd_sequence" -> runAimdSequence(c);
                        default -> throw new IllegalStateException("Unknown limiter op: " + op);
                    };
            if (problem != null) {
                System.err.println("FAIL " + id + ": " + problem);
            }
            (problem == null ? passed : failed).add(id);
        }
    }

    /** Runs one {@code aimd_sequence} case; returns what went wrong, or {@code null}. */
    private static String runAimdSequence(JsonValue.JsonObject c) {
        AimdCore core;
        try {
            core = new AimdCore(aimdParamsFrom(c.getObject("limiter").orElseThrow()));
        } catch (LlmProviderException ex) {
            return "construct: " + ex.getMessage();
        }
        Map<String, Long> ids = new LinkedHashMap<>();
        Map<Long, String> names = new LinkedHashMap<>();
        java.util.function.Function<String, Long> idOf =
                name -> {
                    long id = ids.computeIfAbsent(name, _ -> (long) ids.size() + 1);
                    names.put(id, name);
                    return id;
                };
        List<JsonValue> steps = c.getArray("steps").orElseThrow().elements();
        for (int i = 0; i < steps.size(); i++) {
            JsonValue.JsonObject step = steps.get(i).asObject().orElseThrow();
            long now = step.getLong("at_ms").orElseThrow();
            Step gotStep = null;
            Optional<String> acquire = step.getString("acquire");
            if (acquire.isPresent()) {
                CallInfo info = callInfoFrom(step.getObject("call").orElseThrow());
                JsonValue got =
                        switch (core.tryAcquire(info, idOf.apply(acquire.get()), now)) {
                            case Admission.Admitted _ -> JsonValue.of("admitted");
                            case Admission.Queued _ -> JsonValue.of("queued");
                            case Admission.Refused(var secs) ->
                                    JsonValue.objectBuilder()
                                            .put(
                                                    "refused",
                                                    JsonValue.objectBuilder()
                                                            .put(
                                                                    "retry_after_seconds",
                                                                    secs == null
                                                                            ? null
                                                                            : JsonValue.of(
                                                                                    (long) secs))
                                                            .build())
                                            .build();
                        };
                if (!got.equals(step.get("expect"))) {
                    return "step " + i + ": got " + got + ", exp " + step.get("expect");
                }
            }
            Optional<String> release = step.getString("release");
            if (release.isPresent()) {
                gotStep =
                        core.release(
                                idOf.apply(release.get()),
                                outcomeFrom(step.getObject("outcome").orElseThrow()),
                                now);
            }
            Optional<String> withdraw = step.getString("withdraw");
            if (withdraw.isPresent()) {
                gotStep = core.withdraw(idOf.apply(withdraw.get()), now);
            }
            if (step.getBoolean("advance").orElse(false)) {
                gotStep = core.advance(now);
            }
            if (step.containsKey("expect_step")) {
                if (gotStep == null) {
                    return "step " + i + ": no step to compare";
                }
                List<JsonValue> admitted = new ArrayList<>();
                for (long id : gotStep.admitted()) {
                    admitted.add(JsonValue.of(names.get(id)));
                }
                List<JsonValue> refused = new ArrayList<>();
                for (Refusal r : gotStep.refused()) {
                    refused.add(
                            JsonValue.objectBuilder()
                                    .put("id", names.get(r.id()))
                                    .put(
                                            "retry_after_seconds",
                                            r.retryAfterSeconds() == null
                                                    ? null
                                                    : JsonValue.of((long) r.retryAfterSeconds()))
                                    .build());
                }
                JsonValue got =
                        JsonValue.objectBuilder()
                                .put("admitted", JsonValue.array(admitted))
                                .put("refused", JsonValue.array(refused))
                                .build();
                if (!got.equals(step.get("expect_step"))) {
                    return "step " + i + ": got " + got + ", exp " + step.get("expect_step");
                }
            }
            Optional<JsonValue.JsonObject> expSnap = step.getObject("expect_snapshot");
            if (expSnap.isPresent()) {
                JsonValue.JsonObject exp = expSnap.get();
                AimdSnapshot snap =
                        core.snapshot(callInfoFrom(step.getObject("snapshot").orElseThrow()));
                boolean limitOk =
                        Math.abs(snap.limit() - exp.getNumber("limit").orElseThrow().doubleValue())
                                < 1e-9;
                boolean restOk =
                        exp.getLong("in_flight").equals(Optional.of((long) snap.inFlight()))
                                && exp.getLong("waiting")
                                        .equals(Optional.of((long) snap.waiting()))
                                && exp.getLong("paused_until_ms")
                                        .equals(Optional.ofNullable(snap.pausedUntilMs()));
                if (!(limitOk && restOk)) {
                    return "step " + i + ": snapshot " + snap + ", exp " + exp;
                }
            }
        }
        return null;
    }

    private static void runSafeHeaderVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/safe-headers.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            Map<String, List<String>> headers = new LinkedHashMap<>();
            for (JsonValue pair : c.getArray("headers").orElseThrow().elements()) {
                List<JsonValue> nameAndValue = pair.asArray().orElseThrow().elements();
                headers.computeIfAbsent(
                                nameAndValue.get(0).asString().orElseThrow(), k -> new ArrayList<>())
                        .add(nameAndValue.get(1).asString().orElseThrow());
            }
            Map<String, String> expected = new TreeMap<>();
            c.getObject("expected")
                    .orElseThrow()
                    .fields()
                    .forEach((k, v) -> expected.put(k, v.asString().orElseThrow()));
            boolean ok = SafeHeaders.capture(headers).equals(expected);
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static void runCassetteVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/cassette-digest.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            if (c.containsKey("cassette")) {
                continue;
            }
            String id = c.getString("id").orElseThrow();
            List<ProviderCredential> mcpCredentials = new ArrayList<>();
            List<Thread> mcpClosers = new ArrayList<>();
            String canon;
            String sha;
            boolean ok;
            try {
                LlmRequest req =
                        withMcpAuthorization(
                                LlmRequest.fromJson(c.get("request")),
                                c.getObject("mcp_authorization").orElse(null),
                                mcpCredentials,
                                mcpClosers);
                canon = JcsCanonicalizer.canonicalize(req.toJson());
                sha = JcsCanonicalizer.requestDigest(req);
                ok =
                        canon.equals(c.getString("expected_canonical_json").orElseThrow())
                                && sha.equals(c.getString("expected_sha256_hex").orElseThrow());
                // An MCP server's token is never in the JSON form, so neither in the digest, and
                // formatting the request shows it redacted (spec §1.6).
                var mustNotContain = c.getArray("must_not_contain");
                if (mustNotContain.isPresent()) {
                    String shown = req.toString();
                    Map<String, String> forms = new LinkedHashMap<>();
                    forms.put("JSON", JsonCodec.stringify(req.toJson()));
                    forms.put("canonical JSON", canon);
                    forms.put("toString", shown);
                    // A failure names the form and the secret's place in must_not_contain, never its
                    // text.
                    List<JsonValue> secrets = mustNotContain.get().elements();
                    for (int i = 0; i < secrets.size(); i++) {
                        String secret = secrets.get(i).asString().orElseThrow();
                        for (var form : forms.entrySet()) {
                            if (form.getValue().contains(secret)) {
                                System.err.println(
                                        "FAIL "
                                                + id
                                                + ": the "
                                                + form.getKey()
                                                + " form holds must_not_contain["
                                                + i
                                                + "]");
                                ok = false;
                            }
                        }
                    }
                    if (!shown.contains("<redacted:oauth_bearer>")) {
                        System.err.println(
                                "FAIL "
                                        + id
                                        + ": toString shows no <redacted:oauth_bearer>");
                        ok = false;
                    }
                }
            } finally {
                mcpClosers.forEach(Thread::interrupt);
                mcpCredentials.forEach(ProviderCredential::close);
            }
            if (!ok) {
                System.err.println(
                        "FAIL "
                                + id
                                + "\ncanon got: "
                                + canon
                                + "\ncanon exp: "
                                + c.getString("expected_canonical_json").orElse("")
                                + "\nsha got: "
                                + sha);
            }
            (ok ? passed : failed).add(id);
        }
    }

    private static void runRequestDecodingVectors(
            Path root, List<String> passed, List<String> failed) throws IOException {
        JsonValue.JsonObject doc =
                loadJsonObject(root.resolve("tck/vectors/request-decoding.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            boolean decoded;
            try {
                switch (c.getString("type").orElse("llm_request")) {
                    case "llm_request" -> LlmRequest.fromJson(c.get("request"));
                    case "embedding_request" -> EmbeddingRequest.fromJson(c.get("request"));
                    case "transcription_request" -> TranscriptionRequest.fromJson(c.get("request"));
                    case "image_request" -> ImageRequest.fromJson(c.get("request"));
                    case "speech_request" -> SpeechRequest.fromJson(c.get("request"));
                    case "decision_request" -> DecisionRequest.fromJson(c.get("request"));
                    case String other ->
                            throw new IllegalStateException(id + ": unknown type " + other);
                }
                decoded = true;
            } catch (LlmProviderException ex) {
                if (!(ex.error() instanceof LlmProviderError.Configuration)) {
                    throw new AssertionError(id + ": refused as " + ex.error());
                }
                decoded = false;
            }
            boolean ok =
                    decoded
                            == c.getObject("expected")
                                    .orElseThrow()
                                    .getBoolean("ok")
                                    .orElseThrow();
            if (!ok) {
                System.err.println("FAIL " + id + ": decoded=" + decoded);
            }
            (ok ? passed : failed).add(id);
        }
    }

    /**
     * {@code decisions.json} (spec §7.6, §8.1): the rules of a decision request and the reading of
     * an answer.
     */
    private static void runDecisionVectors(Path root, List<String> passed, List<String> failed)
            throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/decisions.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            try {
                runDecisionCase(c);
                passed.add(id);
            } catch (AssertionError | LlmProviderException ex) {
                System.err.println("FAIL " + id + ": " + ex);
                failed.add(id);
            }
        }
    }

    private static void runDecisionCase(JsonValue.JsonObject c) {
        DecisionRequest request = DecisionRequest.fromJson(c.get("request"));
        JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
        boolean expectOk = exp.getBoolean("ok").orElseThrow();
        DecisionResponse response = null;
        LlmProviderError error = null;
        try {
            switch (c.getString("operation").orElseThrow()) {
                case "check_decision_request" ->
                        Decisions.checkRequest(
                                request, decisionCapabilities(c.getObject("capabilities").orElseThrow()));
                case "parse_decision" -> {
                    ProviderKind kind =
                            ProviderKind.fromWireValue(c.getString("provider_kind").orElseThrow());
                    byte[] body =
                            c.getString("body_text")
                                    .orElseGet(() -> JsonCodec.stringify(c.get("body_json")))
                                    .getBytes(StandardCharsets.UTF_8);
                    response = Decisions.parse(kind, request, body);
                }
                case String other -> throw new IllegalStateException("unknown operation " + other);
            }
        } catch (LlmProviderException ex) {
            error = ex.error();
        }
        if (!expectOk) {
            if (error == null) {
                throw new AssertionError("expected an error, got " + response);
            }
            verifyExpectedError(error, exp.getObject("error").orElseThrow());
            return;
        }
        if (error != null) {
            throw new AssertionError("expected ok, got " + error);
        }
        if (response != null && !response.toJson().equals(exp.get("response"))) {
            throw new AssertionError(
                    "decision response\ngot: " + response.toJson() + "\nexp: " + exp.get("response"));
        }
    }

    private static DecisionCapabilities decisionCapabilities(JsonValue.JsonObject json) {
        return new DecisionCapabilities(
                json.getArray("question_types").orElseThrow().elements().stream()
                        .map(t -> QuestionType.fromWireValue(t.asString().orElseThrow()))
                        .collect(Collectors.toSet()),
                json.getBoolean("yes_no_definitions").orElseThrow(),
                json.getBoolean("state_json").orElseThrow(),
                json.getBoolean("state_parts").orElseThrow(),
                json.getBoolean("refusal").orElseThrow());
    }

    /**
     * Cassette replay cases (spec §6.4): the cassette is loaded through its strict JSON form, then
     * each step runs against a {@link ReplayProvider}.
     */
    private static void runCassetteReplayVectors(
            Path root, List<String> passed, List<String> failed) throws IOException {
        JsonValue.JsonObject doc = loadJsonObject(root.resolve("tck/vectors/cassette-digest.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            if (!c.containsKey("cassette")) {
                continue;
            }
            String id = c.getString("id").orElseThrow();
            try {
                runCassetteReplayCase(c);
                passed.add(id);
            } catch (AssertionError | LlmProviderException ex) {
                System.err.println("FAIL " + id + ": " + ex);
                failed.add(id);
            }
        }
    }

    private static void runCassetteReplayCase(JsonValue.JsonObject c) {
        if (c.containsKey("expected_refused")) {
            try {
                LlmCassette.fromJson(c.get("cassette"));
            } catch (LlmProviderException ex) {
                if (!(ex.error() instanceof LlmProviderError.Configuration)) {
                    throw new AssertionError("expected configuration, got " + ex.error());
                }
                return;
            }
            throw new AssertionError("cassette loaded, expected a refusal");
        }
        ProviderKind kind = ProviderKind.fromWireValue(c.getString("provider_kind").orElseThrow());
        ReplayProvider replayer =
                ReplayProvider.fromCassette(kind, LlmCassette.fromJson(c.get("cassette")));
        Chat replayChat = replayer.chat().orElseThrow();
        List<JsonValue> steps = c.getArray("steps").orElseThrow().elements();
        for (int i = 0; i < steps.size(); i++) {
            JsonValue.JsonObject step = steps.get(i).asObject().orElseThrow();
            String op = step.getString("op").orElseThrow();
            if (op.equals("close")) {
                replayer.close();
                continue;
            }
            if (op.equals("embedder")) {
                boolean absent = step.getBoolean("expected_absent").orElseThrow();
                if (replayer.embedder().isEmpty() != absent) {
                    throw new AssertionError("step " + i + ": expected " + step);
                }
                continue;
            }
            if (op.equals("decider")) {
                boolean absent = step.getBoolean("expected_absent").orElseThrow();
                if (replayer.decider().isEmpty() != absent) {
                    throw new AssertionError("step " + i + ": expected " + step);
                }
                continue;
            }
            CancellationToken cancel = CancellationToken.create();
            if (step.getBoolean("cancelled").orElse(false)) {
                cancel.cancel();
            }
            JsonValue got;
            try {
                got =
                        switch (op) {
                            case "dispatch" ->
                                    replayChat
                                            .dispatch(LlmRequest.fromJson(step.get("request")), cancel)
                                            .toJson();
                            case "dispatch_stream" -> {
                                replayChat
                                        .dispatchStream(
                                                LlmRequest.fromJson(step.get("request")), cancel)
                                        .close();
                                yield null;
                            }
                            case "list_models" -> {
                                replayer.listModels(cancel);
                                yield null;
                            }
                            default -> throw new AssertionError("step " + i + ": unknown op " + op);
                        };
            } catch (LlmProviderException ex) {
                Optional<JsonValue.JsonObject> expErr = step.getObject("expected_error");
                if (expErr.isEmpty()) {
                    throw new AssertionError(
                            "step " + i + ": failed with " + ex + ", expected " + step);
                }
                verifyExpectedError(ex.error(), expErr.get());
                continue;
            }
            if (got == null || !step.containsKey("expected_response")) {
                throw new AssertionError("step " + i + ": succeeded, expected " + step);
            }
            if (!got.equals(step.get("expected_response"))) {
                throw new AssertionError(
                        "step " + i + ": response\ngot: " + got + "\nexp: "
                                + step.get("expected_response"));
            }
        }
    }

    private static void runResponseHelperVectors(
            Path root, List<String> passed, List<String> failed) throws IOException {
        JsonValue.JsonObject doc =
                loadJsonObject(root.resolve("tck/vectors/response-helpers.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            LlmResponse resp = LlmResponse.fromJson(c.get("response"));
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            boolean ok = true;

            Optional<String> expText = exp.getString("text");
            if (expText.isPresent() && !resp.text().equals(expText.get())) {
                System.err.println(
                        id + ": text() mismatch: got '" + resp.text() + "', exp '" + expText.get() + "'");
                ok = false;
            }
            if (exp.containsKey("container_id")
                    && !Objects.equals(
                            resp.containerId(), exp.getString("container_id").orElse(null))) {
                System.err.println(id + ": containerId() mismatch: got " + resp.containerId());
                ok = false;
            }
            Optional<String> expThinking = exp.getString("thinking");
            if (expThinking.isPresent() && !resp.thinking().equals(expThinking.get())) {
                System.err.println(
                        id
                                + ": thinking() mismatch: got '"
                                + resp.thinking()
                                + "', exp '"
                                + expThinking.get()
                                + "'");
                ok = false;
            }
            Optional<JsonValue.JsonArray> expToolUses = exp.getArray("tool_uses");
            if (expToolUses.isPresent()) {
                List<ContentBlock.ToolUse> expected = new ArrayList<>();
                for (JsonValue item : expToolUses.get().elements()) {
                    expected.add((ContentBlock.ToolUse) ContentBlock.fromJson(item));
                }
                if (!resp.toolUses().equals(expected)) {
                    System.err.println(
                            id + ": toolUses() mismatch: got " + resp.toolUses() + ", exp " + expected);
                    ok = false;
                }
            }
            Optional<JsonValue.JsonObject> expAssistant = exp.getObject("assistant_message");
            if (expAssistant.isPresent()) {
                Message expected = Message.fromJson(expAssistant.get());
                if (!resp.toAssistantMessage().equals(expected)) {
                    System.err.println(
                            id
                                    + ": toAssistantMessage() mismatch: got "
                                    + resp.toAssistantMessage()
                                    + ", exp "
                                    + expected);
                    ok = false;
                }
            }
            Optional<JsonValue.JsonObject> expParseJson = exp.getObject("parse_json");
            if (expParseJson.isPresent()) {
                JsonValue.JsonObject pj = expParseJson.get();
                String outcome = pj.getString("outcome").orElseThrow();
                if ("ok".equals(outcome)) {
                    try {
                        JsonValue parsed = resp.parseJson();
                        if (!parsed.equals(pj.get("value"))) {
                            System.err.println(
                                    id
                                            + ": parseJson() mismatch: got "
                                            + parsed
                                            + ", exp "
                                            + pj.get("value"));
                            ok = false;
                        }
                    } catch (LlmProviderException ex) {
                        System.err.println(
                                id + ": parseJson() expected ok, got " + ex.error());
                        ok = false;
                    }
                } else if ("error".equals(outcome)) {
                    String expKind = pj.getString("error_kind").orElseThrow();
                    try {
                        JsonValue parsed = resp.parseJson();
                        System.err.println(
                                id + ": parseJson() expected error '" + expKind + "', got " + parsed);
                        ok = false;
                    } catch (LlmProviderException ex) {
                        if (!ex.error().kind().equals(expKind)) {
                            System.err.println(
                                    id
                                            + ": parseJson() error kind mismatch: got "
                                            + ex.error().kind()
                                            + ", exp "
                                            + expKind);
                            ok = false;
                        }
                    }
                } else {
                    throw new IllegalStateException("Unknown parse_json outcome: " + outcome);
                }
            }

            (ok ? passed : failed).add(id);
        }
    }

    private static void runMessageHelperVectors(
            Path root, List<String> passed, List<String> failed) throws IOException {
        JsonValue.JsonObject doc =
                loadJsonObject(root.resolve("tck/vectors/message-helpers.json"));
        for (JsonValue caseVal : doc.getArray("cases").orElseThrow().elements()) {
            JsonValue.JsonObject c = caseVal.asObject().orElseThrow();
            String id = c.getString("id").orElseThrow();
            String op = c.getString("op").orElseThrow();
            JsonValue.JsonObject exp = c.getObject("expected").orElseThrow();
            String outcome = exp.getString("outcome").orElseThrow();
            boolean ok;

            try {
                Message actual =
                        switch (op) {
                            case "tool_result" -> {
                                String toolUseId = c.getString("tool_use_id").orElseThrow();
                                String output = c.getString("output").orElseThrow();
                                Message byId = Message.toolResult(toolUseId, output);
                                Message byCall =
                                        Message.toolResult(
                                                new ContentBlock.ToolUse(
                                                        toolUseId,
                                                        "fn",
                                                        JsonValue.emptyObject(),
                                                        null),
                                                output);
                                if (!byId.equals(byCall)) {
                                    throw new AssertionError(
                                            "Message.toolResult(id, ...) != Message.toolResult(call, ...)");
                                }
                                yield byId;
                            }
                            case "tool_error" -> {
                                String toolUseId = c.getString("tool_use_id").orElseThrow();
                                String output = c.getString("output").orElseThrow();
                                Message byId = Message.toolError(toolUseId, output);
                                Message byCall =
                                        Message.toolError(
                                                new ContentBlock.ToolUse(
                                                        toolUseId,
                                                        "fn",
                                                        JsonValue.emptyObject(),
                                                        null),
                                                output);
                                if (!byId.equals(byCall)) {
                                    throw new AssertionError(
                                            "Message.toolError(id, ...) != Message.toolError(call, ...)");
                                }
                                yield byId;
                            }
                            case "tool_results" -> {
                                List<ContentBlock.ToolResult> blocks = new ArrayList<>();
                                for (JsonValue item :
                                        c.getArray("blocks").orElseThrow().elements()) {
                                    blocks.add((ContentBlock.ToolResult) ContentBlock.fromJson(item));
                                }
                                yield Message.toolResults(blocks);
                            }
                            default -> throw new IllegalStateException("Unknown message helper op: " + op);
                        };
                if ("ok".equals(outcome)) {
                    Message expected = Message.fromJson(exp.get("message"));
                    ok = actual.equals(expected);
                    if (!ok) {
                        System.err.println(
                                id + ": message mismatch\ngot: " + actual + "\nexp: " + expected);
                    }
                } else {
                    System.err.println(id + ": expected error, got " + actual);
                    ok = false;
                }
            } catch (LlmProviderException ex) {
                if ("error".equals(outcome)) {
                    String expKind =
                            exp.getObject("error")
                                    .flatMap(e -> e.getString("kind"))
                                    .orElse("configuration");
                    ok = expKind.equals(ex.error().kind());
                    if (!ok) {
                        System.err.println(
                                id
                                        + ": expected error kind "
                                        + expKind
                                        + ", got "
                                        + ex.error());
                    }
                } else {
                    System.err.println(id + ": expected ok, got " + ex.error());
                    ok = false;
                }
            }

            (ok ? passed : failed).add(id);
        }
    }

    /** How many of the scenarios that state a wait run side by side. */
    private static final int WAITING_SCENARIOS_AT_ONCE = 8;

    /** A wait a scenario states: a delay of the server, a cancellation, a close, a limit that passes. */
    private static final Pattern STATED_WAIT = Pattern.compile("_ms\":[1-9]");

    private static void runWireSuites(
            Path root,
            HttpClient controlHttp,
            String serverUrl,
            List<String> passed,
            List<String> failed)
            throws IOException {
        List<Path> wireFiles;
        try (Stream<Path> s = Files.list(root.resolve("tck/wire"))) {
            wireFiles =
                    s.filter(p -> p.toString().endsWith(".json"))
                            .sorted(Comparator.comparing(Path::toString))
                            .toList();
        }
        Map<String, JsonValue.JsonObject> scenarios = new LinkedHashMap<>();
        for (Path wf : wireFiles) {
            for (JsonValue sc : loadJsonObject(wf).getArray("scenarios").orElseThrow().elements()) {
                JsonValue.JsonObject scenario = sc.asObject().orElseThrow();
                scenarios.put(scenario.getString("id").orElseThrow(), scenario);
            }
        }
        Map<String, Throwable> errors = new ConcurrentHashMap<>();
        BiConsumer<String, JsonValue.JsonObject> run =
                (id, sc) -> {
                    try {
                        executeWireScenario(controlHttp, serverUrl, sc);
                    } catch (Throwable ex) {
                        errors.put(id, ex);
                    }
                };
        Map<String, JsonValue.JsonObject> waiting = new LinkedHashMap<>();
        scenarios.forEach(
                (id, sc) -> {
                    if (STATED_WAIT.matcher(JsonCodec.stringify(sc)).find()) {
                        waiting.put(id, sc);
                    } else {
                        run.accept(id, sc);
                    }
                });
        // The ones that wait run last, beside each other alone: a large body next to them would hold
        // up their timers.
        try (ExecutorService threads = Executors.newFixedThreadPool(WAITING_SCENARIOS_AT_ONCE)) {
            waiting.forEach((id, sc) -> threads.execute(() -> run.accept(id, sc)));
        }
        for (String id : scenarios.keySet()) {
            Throwable error = errors.get(id);
            if (error == null) {
                passed.add(id);
            } else {
                System.err.println("FAIL " + id + ": " + error.getMessage());
                failed.add(id);
            }
        }
    }

    /** A UUID in the text form of RFC 9562 section 4. */
    private static final Pattern UUID_TEXT =
            Pattern.compile(
                    "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}");

    /**
     * {@code exp} with each received id in the place of the {@code {"minted": prefix}} that stands
     * for it, when it is the prefix and a UUID; lists those ids in {@code minted} (spec §8.2).
     */
    private static JsonValue fillMinted(
            JsonValue exp, Optional<JsonValue> got, List<String> minted) {
        if (exp instanceof JsonValue.JsonArray list) {
            List<JsonValue> items =
                    got.flatMap(JsonValue::asArray)
                            .map(JsonValue.JsonArray::elements)
                            .orElse(List.of());
            List<JsonValue> filled = new ArrayList<>();
            for (int i = 0; i < list.elements().size(); i++) {
                Optional<JsonValue> item =
                        i < items.size() ? Optional.of(items.get(i)) : Optional.empty();
                filled.add(fillMinted(list.elements().get(i), item, minted));
            }
            return JsonValue.array(filled);
        }
        if (!(exp instanceof JsonValue.JsonObject object)) {
            return exp;
        }
        Map<String, JsonValue> filled = new LinkedHashMap<>();
        object.fields()
                .forEach(
                        (key, field) -> {
                            Optional<JsonValue> value =
                                    got.flatMap(JsonValue::asObject).flatMap(o -> o.optional(key));
                            Optional<String> prefix =
                                    "id".equals(key)
                                            ? field.asObject().flatMap(o -> o.getString("minted"))
                                            : Optional.empty();
                            if (prefix.isPresent()
                                    && value.orElse(null) instanceof JsonValue.JsonString(var id)
                                    && id.startsWith(prefix.get())
                                    && UUID_TEXT
                                            .matcher(id.substring(prefix.get().length()))
                                            .matches()) {
                                minted.add(id);
                                filled.put(key, value.get());
                            } else {
                                filled.put(key, fillMinted(field, value, minted));
                            }
                        });
        return new JsonValue.JsonObject(filled);
    }

    /** A chunk as the JSON the minted ids are read from: only a call's start has an id. */
    private static JsonValue callIdOf(StreamingChunk chunk) {
        return chunk instanceof StreamingChunk.ToolUseStart start
                ? JsonValue.objectBuilder().put("id", JsonValue.of(start.id())).build()
                : JsonValue.emptyObject();
    }

    /**
     * A chat case's expectation with its minted ids filled in: all different, and the same in the
     * chunks and the response of a stream.
     */
    private static JsonValue.JsonObject withMintedIds(
            JsonValue.JsonObject exp, List<StreamingChunk> chunks, LlmResponse response) {
        List<String> streamed = new ArrayList<>();
        List<String> answered = new ArrayList<>();
        Map<String, JsonValue> filled = new LinkedHashMap<>(exp.fields());
        exp.getArray("chunks")
                .ifPresent(
                        want -> {
                            JsonValue got =
                                    JsonValue.array(
                                            chunks.stream()
                                                    .map(TckConformanceTest::callIdOf)
                                                    .toList());
                            filled.put("chunks", fillMinted(want, Optional.of(got), streamed));
                        });
        if (response != null && exp.getObject("response").isPresent()) {
            filled.put(
                    "response",
                    fillMinted(exp.get("response"), Optional.of(response.toJson()), answered));
            if (!chunks.isEmpty() && !streamed.equals(answered)) {
                throw new AssertionError(
                        "minted ids of the chunks " + streamed + ", of the response " + answered);
            }
        }
        for (List<String> ids : List.of(streamed, answered)) {
            if (Set.copyOf(ids).size() != ids.size()) {
                throw new AssertionError("a minted id twice: " + ids);
            }
        }
        return new JsonValue.JsonObject(filled);
    }

    private static void executeWireScenario(
            HttpClient controlHttp, String serverUrl, JsonValue.JsonObject sc) throws Exception {
        String id = sc.getString("id").orElseThrow();
        HttpRequest beginReq =
                HttpRequest.newBuilder(URI.create(serverUrl + "/__tck/session"))
                        .header("content-type", "application/json")
                        .POST(
                                HttpRequest.BodyPublishers.ofString(
                                        JsonCodec.stringify(
                                                JsonValue.objectBuilder()
                                                        .put("scenario_id", id)
                                                        .build())))
                        .build();
        HttpResponse<String> beginResp =
                controlHttp.send(beginReq, HttpResponse.BodyHandlers.ofString());
        JsonValue.JsonObject begin = JsonCodec.parse(beginResp.body()).asObject().orElseThrow();
        String sid = begin.getString("session_id").orElseThrow();
        String baseUrl = begin.getString("base_url").orElseThrow();

        JsonValue.JsonObject profV = sc.getObject("profile").orElseThrow();
        if (profV.getString("base_url_suffix").isPresent()) {
            baseUrl = baseUrl + profV.getString("base_url_suffix").get();
        }

        ProviderKind kind = ProviderKind.fromWireValue(profV.getString("kind").orElseThrow());
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder(profV.getString("id").orElseThrow(), kind)
                                .baseUrl(baseUrl)
                                .apiVersion(profV.getString("api_version").orElse(null))
                                .deployment(profV.getString("deployment").orElse(null))
                                .reasoningField(
                                        profV.getString("reasoning_field")
                                                .map(ReasoningField::fromWireValue)
                                                .orElse(null))
                                .build());

        ProviderCredential credential =
                sc.getObject("credential").map(TckConformanceTest::parseCredential).orElse(null);

        ClientOptions.Builder optsBuilder = ClientOptions.builder();
        if (profV.getArray("chat_capabilities_override").isPresent()) {
            Set<ChatCapability> caps = EnumSet.noneOf(ChatCapability.class);
            for (JsonValue cv : profV.getArray("chat_capabilities_override").get().elements()) {
                caps.add(ChatCapability.fromWireValue(cv.asString().orElseThrow()));
            }
            optsBuilder.chatCapabilitiesOverride(caps);
        }

        Long cancelAfterMs = null;
        ScriptedPolicy scripted = null;
        RecordingLimiter recording = null;
        ScriptedTraceContext traceContexts = null;
        Optional<JsonValue.JsonObject> coOpt = sc.getObject("client_options");
        if (coOpt.isPresent()) {
            JsonValue.JsonObject co = coOpt.get();
            co.getLong("connect_timeout_ms")
                    .ifPresent(v -> optsBuilder.connectTimeout(Duration.ofMillis(v)));
            co.getLong("unary_deadline_ms")
                    .ifPresent(v -> optsBuilder.unaryDeadline(Duration.ofMillis(v)));
            co.getLong("awaiting_response_ms")
                    .ifPresent(v -> optsBuilder.awaitingResponse(Duration.ofMillis(v)));
            co.getLong("stream_idle_ms")
                    .ifPresent(v -> optsBuilder.streamIdle(Duration.ofMillis(v)));
            Optional<JsonValue.JsonObject> policy = co.getObject("retry_policy");
            if (policy.isPresent()) {
                if ("scripted".equals(policy.get().getString("kind").orElseThrow())) {
                    List<RetryDecision> decisions = new ArrayList<>();
                    for (JsonValue d : policy.get().getArray("decisions").orElseThrow().elements()) {
                        decisions.add(decisionFrom(d));
                    }
                    scripted = new ScriptedPolicy(decisions);
                    optsBuilder.retryPolicy(scripted);
                } else {
                    optsBuilder.retryPolicy(buildShippedPolicy(policy.get()));
                }
            }
            Optional<JsonValue.JsonObject> limiter = co.getObject("limiter");
            if (limiter.isPresent()) {
                String limiterKind = limiter.get().getString("kind").orElseThrow();
                switch (limiterKind) {
                    case "recording" -> {
                        recording =
                                new RecordingLimiter(
                                        Duration.ofMillis(
                                                limiter.get().getLong("wait_ms").orElse(0L)));
                        optsBuilder.limiter(recording);
                    }
                    case "aimd" -> optsBuilder.limiter(new AimdLimiter(aimdParamsFrom(limiter.get())));
                    default -> throw new IllegalStateException("unknown limiter kind " + limiterKind);
                }
            }
            cancelAfterMs = co.getLong("cancel_after_ms").orElse(null);
            co.getString("openrouter_referer").ifPresent(optsBuilder::openrouterReferer);
            co.getString("openrouter_title").ifPresent(optsBuilder::openrouterTitle);
            if (co.containsKey("openrouter_provider_preferences")) {
                optsBuilder.openrouterProviderPreferences(
                        co.get("openrouter_provider_preferences"));
            }
            Optional<JsonValue.JsonArray> anchors = co.getArray("trust_anchors");
            if (anchors.isPresent()) {
                StringBuilder pem = new StringBuilder();
                for (JsonValue file : anchors.get().elements()) {
                    pem.append(tlsFile(file.asString().orElseThrow()));
                }
                optsBuilder.trustAnchorsPem(pem.toString());
            }
            Optional<JsonValue.JsonObject> identity = co.getObject("client_identity");
            if (identity.isPresent()) {
                optsBuilder.clientIdentity(
                        ClientIdentity.of(
                                tlsFile(identity.get().getString("certificate_chain").orElseThrow()),
                                tlsFile(identity.get().getString("private_key").orElseThrow())));
            }
            Optional<JsonValue.JsonArray> answers = co.getArray("trace_context");
            if (answers.isPresent()) {
                traceContexts = new ScriptedTraceContext(answers.get().elements());
                optsBuilder.traceContext(traceContexts);
            }
        }

        Long closeAfterMs =
                sc.getObject("client_options").flatMap(o -> o.getLong("close_after_ms")).orElse(null);
        long closeTimes =
                sc.getObject("client_options").flatMap(o -> o.getLong("close_times")).orElse(1L);
        CancellationToken cancel = CancellationToken.create();
        Thread cancelThread = null;
        if (cancelAfterMs != null) {
            if (cancelAfterMs == 0L) {
                cancel.cancel();
            } else {
                long delayMs = cancelAfterMs;
                cancelThread =
                        Thread.ofVirtual()
                                .start(
                                        () -> {
                                            try {
                                                Thread.sleep(delayMs);
                                                cancel.cancel();
                                            } catch (InterruptedException ignored) {
                                                Thread.currentThread().interrupt();
                                            }
                                        });
            }
        }

        String mode = sc.getString("mode").orElseThrow();
        JsonValue.JsonObject exp = sc.getObject("expected").orElseThrow();
        String outcome = exp.getString("outcome").orElseThrow();

        Optional<JsonValue.JsonObject> expObserver = exp.getObject("observer");
        RecordingObserver recorder = expObserver.isPresent() ? new RecordingObserver() : null;
        if (sc.getBoolean("faulty_observer").orElse(false)) {
            optsBuilder.observer(new FaultyObserver());
        } else if (recorder != null) {
            optsBuilder.observer(recorder);
        }
        String secret =
                sc.getObject("credential")
                        .flatMap(
                                c ->
                                        Stream.of("key", "token", "access_token")
                                                .flatMap(f -> c.getString(f).stream())
                                                .findFirst())
                        .orElse(null);
        Long abandonAfterChunks = sc.getLong("abandon_after_chunks").orElse(null);

        if ("list_models".equals(mode)) {
            List<ModelInfo> actualModels = null;
            LlmProviderError actualErr = null;

            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                closeAfter(provider, closeAfterMs, closeTimes);
                actualModels = provider.listModels(cancel);
            } catch (LlmProviderException ex) {
                actualErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            if ("ok".equals(outcome)) {
                if (actualErr != null) {
                    throw new AssertionError("expected ok, got error: " + actualErr);
                }
                JsonValue.JsonArray expModels = exp.getArray("models").orElseThrow();
                if (actualModels.size() != expModels.size()) {
                    throw new AssertionError(
                            "model count mismatch: got "
                                    + actualModels.size()
                                    + ", exp "
                                    + expModels.size());
                }
                for (int i = 0; i < actualModels.size(); i++) {
                    ModelInfo actual = actualModels.get(i);
                    JsonValue.JsonObject expM = expModels.get(i).asObject().orElseThrow();
                    String expId = expM.getString("id").orElseThrow();
                    if (!actual.id().equals(expId)) {
                        throw new AssertionError(
                                "models[" + i + "].id mismatch: got '" + actual.id() + "', exp '" + expId + "'");
                    }
                    String expDisplayName = expM.getString("display_name").orElse(null);
                    if (!Objects.equals(actual.displayName(), expDisplayName)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].display_name mismatch: got "
                                        + actual.displayName()
                                        + ", exp "
                                        + expDisplayName);
                    }
                    Long expContextWindow = expM.getLong("context_window").orElse(null);
                    if (!Objects.equals(actual.contextWindow(), expContextWindow)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].context_window mismatch: got "
                                        + actual.contextWindow()
                                        + ", exp "
                                        + expContextWindow);
                    }
                    Long expMaxOutput = expM.getLong("max_output").orElse(null);
                    if (!Objects.equals(actual.maxOutput(), expMaxOutput)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].max_output mismatch: got "
                                        + actual.maxOutput()
                                        + ", exp "
                                        + expMaxOutput);
                    }
                    checkPublished(i, "input_modalities", actual.inputModalities(), expM);
                    checkPublished(i, "output_modalities", actual.outputModalities(), expM);
                    List<ReasoningEffort> efforts = actual.reasoningEfforts();
                    checkPublished(
                            i,
                            "reasoning_efforts",
                            efforts == null
                                    ? null
                                    : efforts.stream().map(ReasoningEffort::wireValue).toList(),
                            expM);
                    checkPublished(i, "tool_use", actual.toolUse(), expM);
                    checkPublished(i, "structured_outputs", actual.structuredOutputs(), expM);
                    checkPublished(i, "web_search", actual.webSearch(), expM);
                    checkPublished(i, "code_execution", actual.codeExecution(), expM);
                }
            } else if ("error".equals(outcome)) {
                if (actualErr == null) {
                    throw new AssertionError("expected error, got ok models: " + actualModels);
                }
                verifyExpectedError(actualErr, exp.getObject("error").orElseThrow());
            } else {
                throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }

            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        if ("embed".equals(mode)) {
            EmbeddingResponse embedded = null;
            LlmProviderError embedErr = null;
            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                // Taken before the provider is closed: closing must end it too.
                Optional<Embedder> embedder = provider.embedder();
                if (embedder.isEmpty() != "absent".equals(outcome)) {
                    throw new AssertionError("embedder: " + embedder);
                }
                // An absent part makes no call; what the scenario left is checked all the same.
                if (embedder.isPresent()) {
                    closeAfter(provider, closeAfterMs, closeTimes);
                    embedded =
                            embedder.get()
                                    .embed(EmbeddingRequest.fromJson(sc.get("request")), cancel);
                }
            } catch (LlmProviderException ex) {
                embedErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            switch (outcome) {
                case "ok" -> {
                    if (embedErr != null) {
                        throw new AssertionError("expected ok, got error: " + embedErr);
                    }
                    JsonValue got = embeddingJson(embedded);
                    if (!got.equals(exp.get("embedding_response"))) {
                        throw new AssertionError(
                                "embedding response\ngot: "
                                        + got
                                        + "\nexp: "
                                        + exp.get("embedding_response"));
                    }
                }
                case "error" -> {
                    if (embedErr == null) {
                        throw new AssertionError("expected error, got " + embeddingJson(embedded));
                    }
                    verifyExpectedError(embedErr, exp.getObject("error").orElseThrow());
                }
                case "absent" -> {
                    // The part is not there, checked above.
                }
                default -> throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }
            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        if ("transcribe".equals(mode)) {
            TranscriptionResponse transcript = null;
            LlmProviderError transcribeErr = null;
            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                // Taken before the provider is closed: closing must end it too.
                Optional<Transcriber> transcriber = provider.transcriber();
                if (transcriber.isEmpty() != "absent".equals(outcome)) {
                    throw new AssertionError("transcriber: " + transcriber);
                }
                // An absent part makes no call; what the scenario left is checked all the same.
                if (transcriber.isPresent()) {
                    closeAfter(provider, closeAfterMs, closeTimes);
                    transcript =
                            transcriber.get()
                                    .transcribe(TranscriptionRequest.fromJson(sc.get("request")), cancel);
                }
            } catch (LlmProviderException ex) {
                transcribeErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            switch (outcome) {
                case "ok" -> {
                    if (transcribeErr != null) {
                        throw new AssertionError("expected ok, got error: " + transcribeErr);
                    }
                    JsonValue got = transcriptJson(transcript);
                    if (!got.equals(exp.get("transcription_response"))) {
                        throw new AssertionError(
                                "transcription response\ngot: "
                                        + got
                                        + "\nexp: "
                                        + exp.get("transcription_response"));
                    }
                }
                case "error" -> {
                    if (transcribeErr == null) {
                        throw new AssertionError("expected error, got " + transcriptJson(transcript));
                    }
                    verifyExpectedError(transcribeErr, exp.getObject("error").orElseThrow());
                }
                case "absent" -> {
                    // The part is not there, checked above.
                }
                default -> throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }
            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        if ("generate_image".equals(mode)) {
            ImageResponse drawn = null;
            LlmProviderError imageErr = null;
            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                // Taken before the provider is closed: closing must end it too.
                Optional<ImageGenerator> generator = provider.imageGenerator();
                if (generator.isEmpty() != "absent".equals(outcome)) {
                    throw new AssertionError("image generator: " + generator);
                }
                // An absent part makes no call; what the scenario left is checked all the same.
                if (generator.isPresent()) {
                    closeAfter(provider, closeAfterMs, closeTimes);
                    drawn =
                            generator.get()
                                    .generateImage(ImageRequest.fromJson(sc.get("request")), cancel);
                }
            } catch (LlmProviderException ex) {
                imageErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            switch (outcome) {
                case "ok" -> {
                    if (imageErr != null) {
                        throw new AssertionError("expected ok, got error: " + imageErr);
                    }
                    JsonValue got = imagesJson(drawn);
                    if (!got.equals(exp.get("image_response"))) {
                        throw new AssertionError(
                                "image response\ngot: "
                                        + got
                                        + "\nexp: "
                                        + exp.get("image_response"));
                    }
                }
                case "error" -> {
                    if (imageErr == null) {
                        throw new AssertionError("expected error, got " + imagesJson(drawn));
                    }
                    verifyExpectedError(imageErr, exp.getObject("error").orElseThrow());
                }
                case "absent" -> {
                    // The part is not there, checked above.
                }
                default -> throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }
            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        if ("generate_speech_stream".equals(mode)) {
            List<SpeechChunk> received = new ArrayList<>();
            LlmProviderError speechErr = null;
            boolean abandoned = false;
            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                SpeechGenerator generator =
                        provider.speechGenerator()
                                .orElseThrow(() -> new AssertionError("no speech generator"));
                closeAfter(provider, closeAfterMs, closeTimes);
                try (SpeechStream stream =
                        generator.generateSpeechStream(
                                SpeechRequest.fromJson(sc.get("request")), cancel)) {
                    while (true) {
                        if (abandonAfterChunks != null && received.size() >= abandonAfterChunks) {
                            abandoned = true;
                            break;
                        }
                        Optional<SpeechChunk> chunk = stream.next();
                        if (chunk.isEmpty()) {
                            break;
                        }
                        received.add(chunk.get());
                    }
                }
            } catch (LlmProviderException ex) {
                speechErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            JsonValue got = speechChunksJson(received);
            JsonValue want = exp.get("speech_chunks");
            if (!got.equals(want == null ? JsonValue.array(List.of()) : want)) {
                throw new AssertionError("speech chunks\ngot: " + got + "\nexp: " + want);
            }
            if (abandoned != "abandoned".equals(outcome)) {
                throw new AssertionError("expected outcome " + outcome + ", abandoned: " + abandoned);
            }
            switch (outcome) {
                case "abandoned", "ok" -> {
                    if (speechErr != null) {
                        throw new AssertionError("expected " + outcome + ", got error: " + speechErr);
                    }
                }
                case "error" -> {
                    if (speechErr == null) {
                        throw new AssertionError("expected error, got a stream that ended well");
                    }
                    verifyExpectedError(speechErr, exp.getObject("error").orElseThrow());
                }
                default -> throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }
            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        if ("generate_speech".equals(mode)) {
            SpeechResponse spoken = null;
            LlmProviderError speechErr = null;
            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                // Taken before the provider is closed: closing must end it too.
                Optional<SpeechGenerator> generator = provider.speechGenerator();
                if (generator.isEmpty() != "absent".equals(outcome)) {
                    throw new AssertionError("speech generator: " + generator);
                }
                // An absent part makes no call; what the scenario left is checked all the same.
                if (generator.isPresent()) {
                    closeAfter(provider, closeAfterMs, closeTimes);
                    spoken =
                            generator.get()
                                    .generateSpeech(SpeechRequest.fromJson(sc.get("request")), cancel);
                }
            } catch (LlmProviderException ex) {
                speechErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            switch (outcome) {
                case "ok" -> {
                    if (speechErr != null) {
                        throw new AssertionError("expected ok, got error: " + speechErr);
                    }
                    JsonValue got = speechJson(spoken);
                    if (!got.equals(exp.get("speech_response"))) {
                        throw new AssertionError(
                                "speech response\ngot: "
                                        + got
                                        + "\nexp: "
                                        + exp.get("speech_response"));
                    }
                }
                case "error" -> {
                    if (speechErr == null) {
                        throw new AssertionError("expected error, got " + speechJson(spoken));
                    }
                    verifyExpectedError(speechErr, exp.getObject("error").orElseThrow());
                }
                case "absent" -> {
                    // The part is not there, checked above.
                }
                default -> throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }
            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        if ("decide".equals(mode)) {
            DecisionResponse decided = null;
            LlmProviderError decideErr = null;
            try (ProviderCredential _ = credential;
                    Provider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                // Taken before the provider is closed: closing must end it too.
                Optional<Decider> decider = provider.decider();
                if (decider.isEmpty() != "absent".equals(outcome)) {
                    throw new AssertionError("decider: " + decider);
                }
                // An absent part makes no call; what the scenario left is checked all the same.
                if (decider.isPresent()) {
                    closeAfter(provider, closeAfterMs, closeTimes);
                    decided = decider.get().decide(DecisionRequest.fromJson(sc.get("request")), cancel);
                }
            } catch (LlmProviderException ex) {
                decideErr = ex.error();
            } finally {
                if (cancelThread != null) {
                    cancelThread.interrupt();
                }
            }

            switch (outcome) {
                case "ok" -> {
                    if (decideErr != null) {
                        throw new AssertionError("expected ok, got error: " + decideErr);
                    }
                    JsonValue got = decided.toJson();
                    if (!got.equals(exp.get("decision_response"))) {
                        throw new AssertionError(
                                "decision response\ngot: "
                                        + got
                                        + "\nexp: "
                                        + exp.get("decision_response"));
                    }
                }
                case "error" -> {
                    if (decideErr == null) {
                        throw new AssertionError("expected error, got " + decided);
                    }
                    verifyExpectedError(decideErr, exp.getObject("error").orElseThrow());
                }
                case "absent" -> {
                    // The part is not there, checked above.
                }
                default -> throw new IllegalStateException("Unknown expected outcome: " + outcome);
            }
            verifyObserver(recorder, expObserver, secret);
            verifyCallerParts(exp, scripted, recording, traceContexts);
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        List<ProviderCredential> mcpCredentials = new ArrayList<>();
        List<Thread> mcpClosers = new ArrayList<>();
        LlmRequest request =
                withMcpAuthorization(
                        LlmRequest.fromJson(sc.get("request")),
                        sc.getObject("mcp_authorization").orElse(null),
                        mcpCredentials,
                        mcpClosers);
        List<StreamingChunk> received = new ArrayList<>();
        LlmResponse actualResp = null;
        LlmProviderError actualErr = null;
        // drop_after_ms: the calling thread is interrupted, Java's native task cancellation.
        Long dropAfterMs = sc.getLong("drop_after_ms").orElse(null);
        Thread interrupter = null;
        if (dropAfterMs != null) {
            Thread caller = Thread.currentThread();
            interrupter =
                    Thread.ofVirtual()
                            .start(
                                    () -> {
                                        try {
                                            Thread.sleep(dropAfterMs);
                                            caller.interrupt();
                                        } catch (InterruptedException ignored) {
                                            // The call ended first.
                                        }
                                    });
        }

        try (ProviderCredential _ = credential;
                Provider provider =
                        LlmProviders.create(profile, credential, optsBuilder.build())) {
            // Taken before the provider is closed: closing must end it too.
            Optional<Chat> maybeChat = provider.chat();
            if (maybeChat.isEmpty() != "absent".equals(outcome)) {
                throw new AssertionError("chat: " + maybeChat);
            }
            if (maybeChat.isPresent()) {
                closeAfter(provider, closeAfterMs, closeTimes);
            }
            Chat chat = maybeChat.orElse(null);
            if (chat == null) {
                // An absent chat makes no call; what the scenario left is checked all the same.
            } else if ("unary".equals(mode)) {
                actualResp = chat.dispatch(request, cancel);
            } else if ("stream".equals(mode) && abandonAfterChunks != null) {
                try (ChunkStream stream = chat.dispatchStream(request, cancel)) {
                    sc.getLong("pause_before_first_chunk_ms")
                            .ifPresent(TckConformanceTest::pause);
                    for (long i = 0; i < abandonAfterChunks; i++) {
                        received.add(
                                stream.next()
                                        .orElseThrow(
                                                () ->
                                                        new AssertionError(
                                                                "stream ended before the abandon"
                                                                        + " point")));
                    }
                }
            } else if ("stream".equals(mode)) {
                // pause_after_first_chunk_ms: the consumer stops pulling for that long after the first chunk.
                Long pauseMs = sc.getLong("pause_after_first_chunk_ms").orElse(null);
                Long cancelAfter = sc.getLong("cancel_after_chunks").orElse(null);
                ChunkStream stream = chat.dispatchStream(request, cancel);
                sc.getLong("pause_before_first_chunk_ms").ifPresent(TckConformanceTest::pause);
                actualResp =
                        stream.collect(
                                chunk -> {
                                    received.add(chunk);
                                    if (received.size() == 1 && pauseMs != null) {
                                        pause(pauseMs);
                                    }
                                    if (cancelAfter != null && received.size() == cancelAfter) {
                                        cancel.cancel();
                                    }
                                });
            } else {
                throw new IllegalStateException("Unknown mode: " + mode);
            }
        } catch (LlmProviderException ex) {
            actualErr = ex.error();
        } finally {
            mcpClosers.forEach(Thread::interrupt);
            mcpCredentials.forEach(ProviderCredential::close);
            if (cancelThread != null) {
                cancelThread.interrupt();
            }
            if (interrupter != null) {
                interrupter.interrupt();
                joinAndClearInterrupt(interrupter);
            }
        }

        // Exactly the chunks the caller received, before an error too; a case without any says so
        // by leaving `expected.chunks` out.
        JsonValue.JsonObject filled = withMintedIds(exp, received, actualResp);
        List<StreamingChunk> expChunks =
                filled.getArray("chunks").stream()
                        .flatMap(a -> a.elements().stream())
                        .map(StreamingChunk::fromJson)
                        .toList();
        if (!received.equals(expChunks)) {
            throw new AssertionError("chunks mismatch\ngot: " + received + "\nexp: " + expChunks);
        }
        if ((abandonAfterChunks != null) != "abandoned".equals(outcome)) {
            throw new AssertionError("expected outcome " + outcome + " for this scenario");
        }
        if ("abandoned".equals(outcome)) {
            if (actualErr != null) {
                throw new AssertionError("expected an abandoned stream, got error: " + actualErr);
            }
        } else if ("ok".equals(outcome)) {
            if (actualErr != null) {
                throw new AssertionError("expected ok, got error: " + actualErr);
            }
            // A case about something else (the limiter's events) may leave the response unstated.
            if (exp.containsKey("response")
                    && !LlmResponse.fromJson(filled.get("response")).equals(actualResp)) {
                throw new AssertionError(
                        "response mismatch\ngot: "
                                + JsonCodec.stringifyPretty(actualResp.toJson())
                                + "\nexp: "
                                + JsonCodec.stringifyPretty(exp.get("response")));
            }
        } else if ("absent".equals(outcome)) {
            // The provider has no chat, checked above.
        } else if ("error".equals(outcome)) {
            if (actualErr == null) {
                throw new AssertionError("expected error, got ok response: " + actualResp);
            }
            verifyExpectedError(actualErr, exp.getObject("error").orElseThrow());
        } else {
            throw new IllegalStateException("Unknown expected outcome: " + outcome);
        }

        verifyObserver(recorder, expObserver, secret);
        verifyCallerParts(exp, scripted, recording, traceContexts);
        verifyServerSession(controlHttp, serverUrl, sid);
    }

    /**
     * Waits until {@code interrupter} has ended, then clears the interrupt it gave this thread. The
     * library leaves a cancelled caller interrupted, and {@code join} throws in an interrupted
     * thread, so an interrupt during the wait is dropped and the wait goes on.
     */
    private static void joinAndClearInterrupt(Thread interrupter) {
        while (true) {
            try {
                interrupter.join();
                Thread.interrupted();
                return;
            } catch (InterruptedException ignored) {
                // The interrupt of the case itself; the exception has cleared it.
            }
        }
    }

    /**
     * A caller's own policy (spec section 8.2): returns the scripted decisions in order, then stop,
     * and records every context it receives and the call of every {@code onSuccess}.
     */
    private static final class ScriptedPolicy implements RetryPolicy {
        private final java.util.Deque<RetryDecision> decisions;
        final List<JsonValue> contexts = new CopyOnWriteArrayList<>();
        final List<JsonValue> successes = new CopyOnWriteArrayList<>();

        ScriptedPolicy(List<RetryDecision> decisions) {
            this.decisions = new java.util.concurrent.ConcurrentLinkedDeque<>(decisions);
        }

        @Override
        public RetryDecision decide(RetryContext context) {
            JsonValue.JsonObject call =
                    callInfoJson(
                            context.operation(),
                            context.provider(),
                            context.providerKind(),
                            context.model());
            JsonValue.JsonObject.Builder recorded = JsonValue.objectBuilder();
            call.fields().forEach(recorded::put);
            recorded.put("attempt", (long) context.attempt())
                    .put("error", errorProjection(context.error()));
            if (context.retryAfter() != null) {
                recorded.put("retry_after_ms", context.retryAfter().toMillis());
            }
            contexts.add(recorded.build());
            RetryDecision next = decisions.pollFirst();
            return next == null ? RetryDecision.stop() : next;
        }

        @Override
        public void onSuccess(CallInfo info) {
            successes.add(
                    callInfoJson(info.operation(), info.provider(), info.providerKind(), info.model()));
        }
    }

    /** Answers the {@code trace_context} callback from the scenario, one item for each attempt. */
    private static final class ScriptedTraceContext implements TraceContextSource {
        final List<JsonValue> answers;
        final AtomicInteger asked = new AtomicInteger();

        ScriptedTraceContext(List<JsonValue> answers) {
            this.answers = answers;
        }

        @Override
        public TraceContext traceContext() {
            int attempt = asked.getAndIncrement();
            if (attempt >= answers.size()) {
                return null;
            }
            return switch (answers.get(attempt)) {
                case JsonValue.JsonNull _ -> null;
                case JsonValue.JsonObject given ->
                        new TraceContext(
                                given.getString("traceparent").orElseThrow(),
                                given.getString("tracestate").orElse(null));
                case JsonValue _ ->
                        throw new IllegalStateException("the scenario makes the callback fail");
            };
        }
    }

    /** Admits every attempt, after a wait when it has one, and records each acquire and release (spec section 8.2). */
    private static final class RecordingLimiter implements Limiter {
        final List<JsonValue> events = new CopyOnWriteArrayList<>();
        private final Duration wait;

        RecordingLimiter(Duration wait) {
            this.wait = wait;
        }

        @Override
        public Permit acquire(CallInfo info, CancellationToken cancel) {
            events.add(
                    JsonValue.objectBuilder()
                            .put(
                                    "acquire",
                                    callInfoJson(
                                            info.operation(),
                                            info.provider(),
                                            info.providerKind(),
                                            info.model()))
                            .build());
            cancel.sleepCancellable(wait);
            return outcome -> {
                JsonValue.JsonObject.Builder release = JsonValue.objectBuilder();
                if (outcome.usage() != null) {
                    release.put("usage", outcome.usage().toJson());
                }
                if (outcome.httpStatus() != null) {
                    release.put("http_status", (long) outcome.httpStatus());
                }
                if (outcome.error() != null) {
                    JsonValue.JsonObject.Builder projected = JsonValue.objectBuilder();
                    errorProjection(outcome.error()).fields().forEach(
                            (k, v) -> {
                                if (!k.equals("retry_after_seconds") && !k.equals("phase")) {
                                    projected.put(k, v);
                                }
                            });
                    release.put("error", projected.build());
                }
                if (outcome.retryAfter() != null) {
                    release.put("retry_after_ms", outcome.retryAfter().toMillis());
                }
                events.add(JsonValue.objectBuilder().put("release", release.build()).build());
            };
        }
    }

    /**
     * {@code expected.policy_contexts}, {@code expected.policy_successes} and {@code
     * expected.limiter_events} (spec section 8.2), each compared exactly, and the {@code
     * trace_context} callback, asked exactly as often as the scenario has answers.
     */
    private static void verifyCallerParts(
            JsonValue.JsonObject exp,
            ScriptedPolicy scripted,
            RecordingLimiter recording,
            ScriptedTraceContext traceContexts) {
        if (traceContexts != null && traceContexts.asked.get() != traceContexts.answers.size()) {
            throw new AssertionError(
                    "trace_context: asked "
                            + traceContexts.asked
                            + " times, the scenario has "
                            + traceContexts.answers.size()
                            + " answers");
        }
        if (exp.containsKey("policy_contexts")) {
            if (scripted == null) {
                throw new AssertionError("policy_contexts without a scripted policy");
            }
            JsonValue got = JsonValue.array(List.copyOf(scripted.contexts));
            if (!got.equals(exp.get("policy_contexts"))) {
                throw new AssertionError(
                        "policy_contexts mismatch\ngot: " + got + "\nexp: " + exp.get("policy_contexts"));
            }
        }
        if (exp.containsKey("policy_successes")) {
            if (scripted == null) {
                throw new AssertionError("policy_successes without a scripted policy");
            }
            JsonValue got = JsonValue.array(List.copyOf(scripted.successes));
            if (!got.equals(exp.get("policy_successes"))) {
                throw new AssertionError(
                        "policy_successes mismatch\ngot: "
                                + got
                                + "\nexp: "
                                + exp.get("policy_successes"));
            }
        }
        if (exp.containsKey("limiter_events")) {
            if (recording == null) {
                throw new AssertionError("limiter_events without a recording limiter");
            }
            JsonValue got = JsonValue.array(List.copyOf(recording.events));
            if (!got.equals(exp.get("limiter_events"))) {
                throw new AssertionError(
                        "limiter_events mismatch\ngot: " + got + "\nexp: " + exp.get("limiter_events"));
            }
        }
    }

    /** Records every observer event as its JSON projection. */
    private static final class RecordingObserver implements LlmObserver {
        final List<JsonValue.JsonObject> attempts = new CopyOnWriteArrayList<>();
        final List<JsonValue.JsonObject> calls = new CopyOnWriteArrayList<>();

        @Override
        public void onAttemptEnd(AttemptEndEvent event) {
            attempts.add(event.toJson());
        }

        @Override
        public void onCallEnd(CallEndEvent event) {
            calls.add(event.toJson());
        }
    }

    /** An observer that throws from every callback (spec section 6.5 containment). */
    private static final class FaultyObserver implements LlmObserver {
        @Override
        public void onAttemptEnd(AttemptEndEvent event) {
            throw new IllegalStateException("faulty observer: attempt");
        }

        @Override
        public void onCallEnd(CallEndEvent event) {
            throw new IllegalStateException("faulty observer: call");
        }
    }

    /** Whether an event has one of the fields that its case does not state: an unexpected one fails it. */
    private static boolean hasUnstated(
            JsonValue.JsonObject expected, JsonValue.JsonObject actual, String... fields) {
        return Arrays.stream(fields)
                .anyMatch(f -> !expected.containsKey(f) && actual.containsKey(f));
    }

    private static void verifyObserver(
            RecordingObserver recorder, Optional<JsonValue.JsonObject> expected, String secret) {
        if (recorder == null) {
            return;
        }
        JsonValue.JsonObject exp = expected.orElseThrow();
        List<JsonValue> expAttempts =
                exp.getArray("attempts").map(JsonValue.JsonArray::elements).orElse(List.of());
        if (recorder.attempts.size() != expAttempts.size()) {
            throw new AssertionError(
                    "observer attempts: got "
                            + recorder.attempts.size()
                            + ", exp "
                            + expAttempts.size()
                            + " "
                            + recorder.attempts);
        }
        for (int i = 0; i < expAttempts.size(); i++) {
            JsonValue.JsonObject want = expAttempts.get(i).asObject().orElseThrow();
            JsonValue.JsonObject.Builder withQueued = JsonValue.objectBuilder();
            recorder.attempts.get(i).fields().forEach(withQueued::put);
            withQueued.put("has_queued_ms", recorder.attempts.get(i).containsKey("queued_ms"));
            JsonValue.JsonObject gotAttempt = withQueued.build();
            // safe_headers is compared exactly: a header outside the allowlist must be absent (§6.3).
            boolean headersDiffer = want.containsKey("safe_headers")
                    && !want.fields().get("safe_headers")
                            .equals(gotAttempt.fields().get("safe_headers"));
            if (headersDiffer
                    || hasUnstated(want, gotAttempt, "http_status", "retry")
                    || !isSubset(want, gotAttempt)) {
                throw new AssertionError(
                        "observer attempts[" + i + "]: got " + gotAttempt + ", exp " + want);
            }
        }
        if (recorder.calls.size() != 1) {
            throw new AssertionError("expected exactly one call event, got " + recorder.calls);
        }
        JsonValue.JsonObject call = recorder.calls.getFirst();
        for (int i = 0; i < recorder.attempts.size(); i++) {
            if (!call.fields().get("call_id").equals(recorder.attempts.get(i).fields().get("call_id"))) {
                throw new AssertionError(
                        "observer attempts[" + i + "].call_id differs from call_end.call_id: "
                                + recorder.attempts.get(i) + " vs " + call);
            }
        }
        JsonValue.JsonObject.Builder withTtft = JsonValue.objectBuilder();
        call.fields().forEach(withTtft::put);
        withTtft.put("has_ttft", call.containsKey("ttft_ms"));
        withTtft.put("has_usage", call.containsKey("usage"));
        Optional<JsonValue.JsonObject> want = exp.getObject("call_end");
        // A stated usage is compared exactly, and one that the case states in no way fails it.
        if (want.isPresent()
                && (hasUnstated(want.get(), call, "error_kind", "timeout_phase")
                        || !isSubset(want.get(), withTtft.build())
                        || (want.get().containsKey("usage")
                                ? !want.get().get("usage").equals(call.get("usage"))
                                : !want.get().containsKey("has_usage")
                                        && call.containsKey("usage")))) {
            throw new AssertionError("observer call_end: got " + call + ", exp " + want.get());
        }
        if (secret != null) {
            String all = recorder.attempts + " " + recorder.calls;
            if (all.contains(secret)) {
                throw new AssertionError("observer events carry the credential");
            }
        }
    }

    /** The answer as the cases write it; the numbers are read back as the doubles they stand for. */
    private static JsonValue embeddingJson(EmbeddingResponse response) {
        List<JsonValue> vectors = new ArrayList<>();
        for (float[] vector : response.embeddings()) {
            List<JsonValue> numbers = new ArrayList<>();
            for (float number : vector) {
                numbers.add(JsonValue.of((double) number));
            }
            vectors.add(JsonValue.array(numbers));
        }
        JsonValue.JsonObject.Builder json =
                JsonValue.objectBuilder().put("embeddings", JsonValue.array(vectors));
        if (response.model() != null) {
            json.put("model", response.model());
        }
        if (response.usage() != null) {
            json.put(
                    "usage",
                    JsonValue.objectBuilder()
                            .put("input_tokens", response.usage().inputTokens())
                            .build());
        }
        if (response.upstreamRoute() != null) {
            json.put("upstream_route", response.upstreamRoute().toJson());
        }
        return json.build();
    }

    /** The answer as the cases write it. */
    private static JsonValue transcriptJson(TranscriptionResponse response) {
        Map<String, Object> json = new LinkedHashMap<>();
        json.put("text", response.text());
        json.put("languages", response.languages());
        json.put(
                "segments",
                response.segments().stream()
                        .map(
                                s ->
                                        present(
                                                "text", s.text(), "start", s.start(), "end", s.end(),
                                                "speaker", s.speaker(), "language", s.language()))
                        .toList());
        json.put(
                "words",
                response.words().stream()
                        .map(
                                w ->
                                        present(
                                                "text", w.text(), "start", w.start(), "end", w.end(),
                                                "speaker", w.speaker()))
                        .toList());
        if (response.model() != null) {
            json.put("model", response.model());
        }
        TranscriptionUsage usage = response.usage();
        if (usage != null) {
            json.put(
                    "usage",
                    present(
                            "audio_seconds", usage.audioSeconds(),
                            "input_tokens", usage.inputTokens(),
                            "output_tokens", usage.outputTokens()));
        }
        if (response.upstreamRoute() != null) {
            json.put("upstream_route", response.upstreamRoute().toJson());
        }
        return JsonValue.fromJava(json);
    }

    /** The answer as the cases write it. */
    private static JsonValue speechJson(SpeechResponse response) {
        SpeechUsage usage = response.usage();
        return JsonValue.fromJava(
                present(
                        "audio",
                        Base64.getEncoder().encodeToString(response.audio()),
                        "media_type",
                        response.mediaType(),
                        "model",
                        response.model(),
                        "usage",
                        usage == null
                                ? null
                                : present(
                                        "input_tokens", usage.inputTokens(),
                                        "output_tokens", usage.outputTokens())));
    }

    /**
     * The chunks of a speech stream as the cases write them: adjacent audio chunks of one media type
     * joined, because the pieces a reader gets from a body depend on the transport (spec section
     * 8.2).
     */
    private static JsonValue speechChunksJson(List<SpeechChunk> chunks) {
        List<Object> out = new ArrayList<>();
        java.io.ByteArrayOutputStream audio = new java.io.ByteArrayOutputStream();
        String audioType = null;
        for (SpeechChunk chunk : chunks) {
            if (chunk instanceof SpeechChunk.Audio(var data, var mediaType)
                    && mediaType.equals(audioType)) {
                audio.writeBytes(data);
                continue;
            }
            if (audioType != null) {
                out.add(audioJson(audio.toByteArray(), audioType));
                audio.reset();
                audioType = null;
            }
            switch (chunk) {
                case SpeechChunk.Audio(var data, var mediaType) -> {
                    audio.writeBytes(data);
                    audioType = mediaType;
                }
                case SpeechChunk.End(var model, var usage) ->
                        out.add(
                                present(
                                        "type",
                                        "end",
                                        "model",
                                        model,
                                        "usage",
                                        usage == null
                                                ? null
                                                : present(
                                                        "input_tokens", usage.inputTokens(),
                                                        "output_tokens", usage.outputTokens())));
            }
        }
        if (audioType != null) {
            out.add(audioJson(audio.toByteArray(), audioType));
        }
        return JsonValue.fromJava(out);
    }

    private static Map<String, Object> audioJson(byte[] data, String mediaType) {
        return present(
                "type", "audio", "data", Base64.getEncoder().encodeToString(data), "media_type", mediaType);
    }

    /** The answer as the cases write it. */
    private static JsonValue imagesJson(ImageResponse response) {
        ImageUsage usage = response.usage();
        return JsonValue.fromJava(
                present(
                        "images",
                        response.images().stream()
                                .map(
                                        image ->
                                                present(
                                                        "media_type",
                                                        image.mediaType(),
                                                        "data",
                                                        Base64.getEncoder()
                                                                .encodeToString(image.data())))
                                .toList(),
                        "model",
                        response.model(),
                        "usage",
                        usage == null
                                ? null
                                : present(
                                        "input_tokens", usage.inputTokens(),
                                        "output_tokens", usage.outputTokens()),
                        "upstream_route",
                        response.upstreamRoute() == null
                                ? null
                                : response.upstreamRoute().toJson()));
    }

    /** The pairs of name and value whose value is not null. */
    private static Map<String, Object> present(Object... pairs) {
        Map<String, Object> map = new LinkedHashMap<>();
        for (int i = 0; i < pairs.length; i += 2) {
            if (pairs[i + 1] != null) {
                map.put((String) pairs[i], pairs[i + 1]);
            }
        }
        return map;
    }

    /** {@code close_after_ms}: closes the provider, {@code times} in a row, that long from now. */
    private static void closeAfter(Provider provider, Long delayMs, long times) {
        if (delayMs == null) {
            return;
        }
        Runnable close =
                () -> {
                    for (long i = 0; i < times; i++) {
                        provider.close();
                    }
                };
        if (delayMs == 0L) {
            close.run();
            return;
        }
        Thread.ofVirtual()
                .start(
                        () -> {
                            pause(delayMs);
                            close.run();
                        });
    }

    /** Closes the credential after the delay; an interrupt, when the call has ended, cancels it. */
    private static void closeCredentialAfter(ProviderCredential credential, long delayMs) {
        try {
            Thread.sleep(delayMs);
        } catch (InterruptedException ex) {
            return;
        }
        credential.close();
    }

    /** The consumer's pause after the first stream chunk; an interrupt ends it early and is kept. */
    private static void pause(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    /** Objects: every expected key is present in {@code actual} and a subset; else equality. */
    private static boolean isSubset(JsonValue expected, JsonValue actual) {
        if (expected instanceof JsonValue.JsonObject eo
                && actual instanceof JsonValue.JsonObject ao) {
            for (Map.Entry<String, JsonValue> e : eo.fields().entrySet()) {
                if (!ao.containsKey(e.getKey())
                        || !isSubset(e.getValue(), ao.get(e.getKey()))) {
                    return false;
                }
            }
            return true;
        }
        return expected.equals(actual);
    }

    private static void checkPublished(
            int index, String field, Object actual, JsonValue.JsonObject expected) {
        Object want =
                expected.getArray(field)
                        .<Object>map(
                                names ->
                                        names.elements().stream()
                                                .map(v -> v.asString().orElseThrow())
                                                .toList())
                        .orElseGet(() -> expected.getBoolean(field).orElse(null));
        if (!Objects.equals(actual, want)) {
            throw new AssertionError(
                    "models[" + index + "]." + field + " mismatch: got " + actual + ", exp " + want);
        }
    }

    private static void verifyExpectedError(
            LlmProviderError actualErr, JsonValue.JsonObject expErr) {
        String expKind = expErr.getString("kind").orElseThrow();
        if (!actualErr.kind().equals(expKind)) {
            throw new AssertionError(
                    "error kind mismatch: expected '" + expKind + "', got " + actualErr);
        }
        switch (actualErr) {
            case LlmProviderError.CapabilityUnsupported(var cap) -> {
                ChatCapability expCap =
                        ChatCapability.fromWireValue(
                                expErr.getString("capability").orElseThrow());
                if (cap != expCap) {
                    throw new AssertionError(
                            "capability mismatch: got " + cap + ", exp " + expCap);
                }
            }
            case LlmProviderError.ContextExceeded(var model) -> {
                Optional<String> m = expErr.getString("model");
                if (m.isPresent() && !model.equals(m.get())) {
                    throw new AssertionError("model mismatch: got " + model + ", exp " + m.get());
                }
            }
            case LlmProviderError.Filtered(var reason) -> {
                if (!reason.toJson().equals(expErr.get("reason"))) {
                    throw new AssertionError(
                            "reason mismatch: got " + reason + ", exp " + expErr.get("reason"));
                }
            }
            case LlmProviderError.Transient(var status, var detail) -> {
                checkStatus(status, expErr);
                Optional<String> d = expErr.getString("detail");
                if (d.isPresent() && !d.get().equals(detail)) {
                    throw new AssertionError("detail mismatch: got " + detail + ", exp " + d.get());
                }
            }
            case LlmProviderError.Status(var status, var message) -> {
                checkStatus(status, expErr);
                Optional<String> m = expErr.getString("message");
                if (m.isPresent() && !m.get().equals(message)) {
                    throw new AssertionError(
                            "message mismatch: got " + message + ", exp " + m.get());
                }
            }
            case LlmProviderError.Configuration(var message) -> {
                Optional<String> m = expErr.getString("message");
                if (m.isPresent() && !m.get().equals(message)) {
                    throw new AssertionError(
                            "message mismatch: got " + message + ", exp " + m.get());
                }
            }
            case LlmProviderError.UpstreamTimeout(var phase) -> {
                Optional<String> p = expErr.getString("phase");
                if (p.isPresent() && !phase.wireValue().equals(p.get())) {
                    throw new AssertionError(
                            "phase mismatch: got " + phase.wireValue() + ", exp " + p.get());
                }
            }
            case LlmProviderError.RateLimited(var reason, var secs, var message) -> {
                Optional<String> r = expErr.getString("reason");
                if (r.isPresent() && !reason.wireValue().equals(r.get())) {
                    throw new AssertionError("reason mismatch: got " + reason + ", exp " + r.get());
                }
                Long s = expErr.getLong("retry_after_seconds").orElse(null);
                if (!Objects.equals(s, secs)) {
                    throw new AssertionError(
                            "retry_after_seconds mismatch: got " + secs + ", exp " + s);
                }
                // A case with a provider text states it.
                String m = expErr.getString("message").orElse(null);
                if (!Objects.equals(m, message)) {
                    throw new AssertionError("message mismatch: got " + message + ", exp " + m);
                }
            }
            case LlmProviderError.Cancelled _,
                    LlmProviderError.Parse _,
                    LlmProviderError.Http _,
                    LlmProviderError.Internal _ -> {}
        }
    }

    private static void verifyServerSession(
            HttpClient controlHttp, String serverUrl, String sid) throws Exception {
        HttpRequest verifyReq =
                HttpRequest.newBuilder(
                                URI.create(serverUrl + "/__tck/session/" + sid + "/verify"))
                        .POST(HttpRequest.BodyPublishers.noBody())
                        .build();
        HttpResponse<String> verifyResp =
                controlHttp.send(verifyReq, HttpResponse.BodyHandlers.ofString());
        JsonValue.JsonObject verify = JsonCodec.parse(verifyResp.body()).asObject().orElseThrow();
        if (!Boolean.TRUE.equals(verify.getBoolean("ok").orElse(null))) {
            throw new AssertionError("tck/server wire verification failed: " + verifyResp.body());
        }
    }
}

package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.cassette.ReplayProvider;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.egress.SafeHeaders;
import io.descoped.llm.client.error.AggregatorException;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ModelRouteError;
import io.descoped.llm.client.error.ModelRouteException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.error.SseParseException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.LlmObserver;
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
import java.util.Comparator;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;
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
            runRoutingVectors(root, passed, failed);
            runReconcileVectors(root, passed, failed);
            runSseVectors(root, passed, failed);
            runAggregatorVectors(root, passed, failed);
            runSchemaVectors(root, passed, failed);
            runRetryVectors(root, passed, failed);
            runSafeHeaderVectors(root, passed, failed);
            runCassetteVectors(root, passed, failed);
            runRequestDecodingVectors(root, passed, failed);
            runCassetteReplayVectors(root, passed, failed);
            runResponseHelperVectors(root, passed, failed);
            runMessageHelperVectors(root, passed, failed);
            runWireSuites(root, controlHttp, server.baseUrl(), passed, failed);
        }

        List<JsonValue> passedJson = passed.stream().map(s -> (JsonValue) JsonValue.of(s)).toList();
        List<JsonValue> failedJson = failed.stream().map(s -> (JsonValue) JsonValue.of(s)).toList();
        JsonValue.JsonObject report =
                JsonValue.objectBuilder()
                        .put("spec_version", "0.1")
                        .put("language", "java")
                        .put("passed", JsonValue.array(passedJson))
                        .put("failed", JsonValue.array(failedJson))
                        .put("skipped", JsonValue.array())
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
                        try (LlmProvider _ = LlmProviders.create(profile, cred, options.build())) {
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
                            .map(i -> new ModelInfo(i, null, null, null, Set.of()))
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
                    for (JsonValue ch : c.getArray("chunks").orElseThrow().elements()) {
                        events.addAll(
                                parser.pushBytes(
                                        ch.asString().orElseThrow().getBytes(StandardCharsets.UTF_8)));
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
                            JsonValue.JsonObject extracted =
                                    ToolCoercion.extractCoercedResponse(resp, toolName);
                            yield coerced.tool().name().equals(toolName)
                                    && coerced.toolChoice().equals(ToolChoice.tool(toolName))
                                    && extracted.equals(exp.get("extracted"));
                        }
                        default -> throw new IllegalStateException("Unknown schema op: " + op);
                    };
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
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
                        case "backoff_schedule" -> {
                            Duration base = Duration.ofMillis(c.getLong("base_ms").orElseThrow());
                            Duration ceiling =
                                    Duration.ofMillis(c.getLong("ceiling_ms").orElseThrow());
                            int maxRetries = c.getLong("max_retries").orElseThrow().intValue();
                            List<Long> got = new ArrayList<>(maxRetries);
                            for (int i = 0; i < maxRetries; i++) {
                                got.add(
                                        RetryPolicy.exponentialBackoff(i, base, ceiling)
                                                .toMillis());
                            }
                            List<Long> exp =
                                    c.getArray("expected_delays_ms").orElseThrow().elements().stream()
                                            .map(v -> v.asNumber().orElseThrow().longValue())
                                            .toList();
                            yield got.equals(exp);
                        }
                        case "parse_retry_after" -> {
                            String header = c.getString("header").orElseThrow();
                            Instant now = Instant.ofEpochSecond(c.getLong("now_epoch_s").orElseThrow());
                            Duration max =
                                    Duration.ofSeconds(c.getLong("max_retry_after_s").orElseThrow());
                            Optional<Long> got =
                                    RetryPolicy.parseRetryAfter(header, now, max)
                                            .map(Duration::toMillis);
                            Optional<Long> exp = c.getLong("expected_delay_ms");
                            yield got.equals(exp);
                        }
                        default -> throw new IllegalStateException("Unknown retry op: " + op);
                    };
            if (!ok) {
                System.err.println("FAIL " + id);
            }
            (ok ? passed : failed).add(id);
        }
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
            LlmRequest req = LlmRequest.fromJson(c.get("request"));
            String canon = JcsCanonicalizer.canonicalize(req.toJson());
            String sha = JcsCanonicalizer.requestDigest(req);
            boolean ok =
                    canon.equals(c.getString("expected_canonical_json").orElseThrow())
                            && sha.equals(c.getString("expected_sha256_hex").orElseThrow());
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
                LlmRequest.fromJson(c.get("request"));
                decoded = true;
            } catch (LlmProviderException ex) {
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
                verifyExpectedError(ex.error(), c.getObject("expected_error").orElseThrow());
                return;
            }
            throw new AssertionError("cassette loaded, expected a refusal");
        }
        ProviderKind kind = ProviderKind.fromWireValue(c.getString("provider_kind").orElseThrow());
        ReplayProvider replayer =
                ReplayProvider.fromCassette(kind, LlmCassette.fromJson(c.get("cassette")));
        List<JsonValue> steps = c.getArray("steps").orElseThrow().elements();
        for (int i = 0; i < steps.size(); i++) {
            JsonValue.JsonObject step = steps.get(i).asObject().orElseThrow();
            String op = step.getString("op").orElseThrow();
            if (op.equals("close")) {
                replayer.close();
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
                                    replayer.dispatch(LlmRequest.fromJson(step.get("request")), cancel)
                                            .toJson();
                            case "dispatch_stream" -> {
                                replayer.dispatchStream(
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
        for (Path wf : wireFiles) {
            JsonValue.JsonObject doc = loadJsonObject(wf);
            for (JsonValue scVal : doc.getArray("scenarios").orElseThrow().elements()) {
                JsonValue.JsonObject sc = scVal.asObject().orElseThrow();
                String id = sc.getString("id").orElseThrow();
                try {
                    executeWireScenario(controlHttp, serverUrl, sc);
                    passed.add(id);
                } catch (Throwable ex) {
                    System.err.println("FAIL " + id + ": " + ex.getMessage());
                    failed.add(id);
                }
            }
        }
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
                                .build());

        ProviderCredential credential =
                sc.getObject("credential").map(TckConformanceTest::parseCredential).orElse(null);

        ClientOptions.Builder optsBuilder = ClientOptions.builder();
        if (profV.getArray("capabilities_override").isPresent()) {
            Set<ProviderCapability> caps = EnumSet.noneOf(ProviderCapability.class);
            for (JsonValue cv : profV.getArray("capabilities_override").get().elements()) {
                caps.add(ProviderCapability.fromWireValue(cv.asString().orElseThrow()));
            }
            optsBuilder.capabilitiesOverride(caps);
        }

        Long cancelAfterMs = null;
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
            co.getLong("retry_backoff_base_ms")
                    .ifPresent(v -> optsBuilder.retryBackoffBase(Duration.ofMillis(v)));
            co.getLong("max_rate_limit_retries")
                    .ifPresent(v -> optsBuilder.maxRateLimitRetries(Math.toIntExact(v)));
            cancelAfterMs = co.getLong("cancel_after_ms").orElse(null);
            co.getString("openrouter_referer").ifPresent(optsBuilder::openrouterReferer);
            co.getString("openrouter_title").ifPresent(optsBuilder::openrouterTitle);
            if (co.containsKey("openrouter_provider_preferences")) {
                optsBuilder.openrouterProviderPreferences(
                        co.get("openrouter_provider_preferences"));
            }
        }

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
        String secret = sc.getObject("credential").flatMap(c -> c.getString("key")).orElse(null);
        Long abandonAfterChunks = sc.getLong("abandon_after_chunks").orElse(null);

        if ("list_models".equals(mode)) {
            List<ModelInfo> actualModels = null;
            LlmProviderError actualErr = null;
            Set<ProviderCapability> defaultCaps = null;

            try (ProviderCredential _ = credential;
                    LlmProvider provider =
                            LlmProviders.create(profile, credential, optsBuilder.build())) {
                defaultCaps = provider.capabilities();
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
                    if (!java.util.Objects.equals(actual.displayName(), expDisplayName)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].display_name mismatch: got "
                                        + actual.displayName()
                                        + ", exp "
                                        + expDisplayName);
                    }
                    Long expContextWindow = expM.getLong("context_window").orElse(null);
                    if (!java.util.Objects.equals(actual.contextWindow(), expContextWindow)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].context_window mismatch: got "
                                        + actual.contextWindow()
                                        + ", exp "
                                        + expContextWindow);
                    }
                    Long expMaxOutput = expM.getLong("max_output").orElse(null);
                    if (!java.util.Objects.equals(actual.maxOutput(), expMaxOutput)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].max_output mismatch: got "
                                        + actual.maxOutput()
                                        + ", exp "
                                        + expMaxOutput);
                    }
                    Set<ProviderCapability> expectedCaps;
                    if (expM.getArray("capabilities").isPresent()) {
                        Set<ProviderCapability> parsedCaps =
                                EnumSet.noneOf(ProviderCapability.class);
                        for (JsonValue cv : expM.getArray("capabilities").get().elements()) {
                            parsedCaps.add(
                                    ProviderCapability.fromWireValue(cv.asString().orElseThrow()));
                        }
                        expectedCaps = parsedCaps;
                    } else {
                        expectedCaps = defaultCaps;
                    }
                    if (!actual.capabilities().equals(expectedCaps)) {
                        throw new AssertionError(
                                "models["
                                        + i
                                        + "].capabilities mismatch: got "
                                        + actual.capabilities()
                                        + ", exp "
                                        + expectedCaps);
                    }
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
            verifyServerSession(controlHttp, serverUrl, sid);
            return;
        }

        LlmRequest request = LlmRequest.fromJson(sc.get("request"));
        AtomicInteger chunkCount = new AtomicInteger(0);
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
                LlmProvider provider =
                        LlmProviders.create(profile, credential, optsBuilder.build())) {
            if ("unary".equals(mode)) {
                actualResp = provider.dispatch(request, cancel);
            } else if ("stream".equals(mode) && abandonAfterChunks != null) {
                try (ChunkStream stream = provider.dispatchStream(request, cancel)) {
                    for (long i = 0; i < abandonAfterChunks; i++) {
                        if (stream.next().isEmpty()) {
                            throw new AssertionError("stream ended before the abandon point");
                        }
                    }
                }
            } else if ("stream".equals(mode)) {
                // pause_after_first_chunk_ms: the consumer stops pulling for that long after the first chunk.
                Long pauseMs = sc.getLong("pause_after_first_chunk_ms").orElse(null);
                actualResp =
                        provider.dispatchStream(request, cancel)
                                .collect(
                                        _ -> {
                                            if (chunkCount.incrementAndGet() == 1 && pauseMs != null) {
                                                pause(pauseMs);
                                            }
                                        });
            } else {
                throw new IllegalStateException("Unknown mode: " + mode);
            }
        } catch (LlmProviderException ex) {
            actualErr = ex.error();
        } finally {
            if (cancelThread != null) {
                cancelThread.interrupt();
            }
            if (interrupter != null) {
                interrupter.interrupt();
                interrupter.join();
                // Clear an interrupt that arrived after the call ended.
                Thread.interrupted();
            }
        }

        Optional<Long> maxC = exp.getLong("max_chunks");
        if (maxC.isPresent() && chunkCount.get() > maxC.get()) {
            throw new AssertionError(
                    "expected at most " + maxC.get() + " stream chunks, got " + chunkCount.get());
        }
        if ("ok".equals(outcome)) {
            if (actualErr != null) {
                throw new AssertionError("expected ok, got error: " + actualErr);
            }
            if (abandonAfterChunks == null) {
                LlmResponse expResp = LlmResponse.fromJson(exp.get("response"));
                if (!expResp.equals(actualResp)) {
                    throw new AssertionError(
                            "response mismatch\ngot: "
                                    + JsonCodec.stringifyPretty(actualResp.toJson())
                                    + "\nexp: "
                                    + JsonCodec.stringifyPretty(expResp.toJson()));
                }
            }
            Optional<Long> minC = exp.getLong("min_chunks");
            if (abandonAfterChunks == null
                    && minC.isPresent() && chunkCount.get() < minC.get()) {
                throw new AssertionError(
                        "expected at least " + minC.get() + " stream chunks, got " + chunkCount.get());
            }
        } else if ("error".equals(outcome)) {
            if (actualErr == null) {
                throw new AssertionError("expected error, got ok response: " + actualResp);
            }
            verifyExpectedError(actualErr, exp.getObject("error").orElseThrow());
        } else {
            throw new IllegalStateException("Unknown expected outcome: " + outcome);
        }

        verifyObserver(recorder, expObserver, secret);
        verifyServerSession(controlHttp, serverUrl, sid);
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

    private static void verifyObserver(
            RecordingObserver recorder, Optional<JsonValue.JsonObject> expected, String secret) {
        if (recorder == null) {
            return;
        }
        JsonValue.JsonObject exp = expected.orElseThrow();
        JsonValue.JsonArray expAttempts = exp.getArray("attempts").orElseThrow();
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
            // safe_headers is compared exactly: a header outside the allowlist must be absent (§6.3).
            boolean headersDiffer = want.containsKey("safe_headers")
                    && !want.fields().get("safe_headers")
                            .equals(recorder.attempts.get(i).fields().get("safe_headers"));
            if (headersDiffer || !isSubset(want, recorder.attempts.get(i))) {
                throw new AssertionError(
                        "observer attempts[" + i + "]: got " + recorder.attempts.get(i)
                                + ", exp " + want);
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
        JsonValue.JsonObject want = exp.getObject("call_end").orElseThrow();
        if (!isSubset(want, withTtft.build())) {
            throw new AssertionError("observer call_end: got " + call + ", exp " + want);
        }
        if (secret != null) {
            String all = recorder.attempts + " " + recorder.calls;
            if (all.contains(secret)) {
                throw new AssertionError("observer events carry the credential");
            }
        }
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

    private static void verifyExpectedError(
            LlmProviderError actualErr, JsonValue.JsonObject expErr) {
        String expKind = expErr.getString("kind").orElseThrow();
        if (!actualErr.kind().equals(expKind)) {
            throw new AssertionError(
                    "error kind mismatch: expected '" + expKind + "', got " + actualErr);
        }
        switch (actualErr) {
            case LlmProviderError.CapabilityUnsupported(var cap) -> {
                ProviderCapability expCap =
                        ProviderCapability.fromWireValue(
                                expErr.getString("capability").orElseThrow());
                if (cap != expCap) {
                    throw new AssertionError(
                            "capability mismatch: got " + cap + ", exp " + expCap);
                }
            }
            case LlmProviderError.ContextExceeded(var model, _, _) -> {
                Optional<String> m = expErr.getString("model");
                if (m.isPresent() && !model.equals(m.get())) {
                    throw new AssertionError("model mismatch: got " + model + ", exp " + m.get());
                }
            }
            case LlmProviderError.Transient(var status, _) -> {
                Optional<Long> s = expErr.getLong("status");
                if (s.isPresent() && status != s.get().intValue()) {
                    throw new AssertionError("status mismatch: got " + status + ", exp " + s.get());
                }
            }
            case LlmProviderError.Status(var status, _) -> {
                Optional<Long> s = expErr.getLong("status");
                if (s.isPresent() && status != s.get().intValue()) {
                    throw new AssertionError("status mismatch: got " + status + ", exp " + s.get());
                }
            }
            case LlmProviderError.UpstreamTimeout(var phase) -> {
                Optional<String> p = expErr.getString("phase");
                if (p.isPresent() && !phase.wireValue().equals(p.get())) {
                    throw new AssertionError(
                            "phase mismatch: got " + phase.wireValue() + ", exp " + p.get());
                }
            }
            case LlmProviderError.RateLimited(var secs) -> {
                Optional<Long> s = expErr.getLong("retry_after_seconds");
                if (s.isPresent() && !s.get().equals(secs)) {
                    throw new AssertionError(
                            "retry_after_seconds mismatch: got " + secs + ", exp " + s.get());
                }
            }
            case LlmProviderError.Cancelled _,
                    LlmProviderError.Configuration _,
                    LlmProviderError.Filtered _,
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

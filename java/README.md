# Descoped LLM Client — Java 25 (`io.descoped.llm:llm-client`)

Direct, zero-framework Java 25 client library implementing the [`descoped/llm-client` v0.3 specification](../spec/v0.3.md) as a named JPMS module (`io.descoped.llm.client`).

## Requirements & Maven Coordinates

- **Java:** JDK 25+ (also Kotlin-compatible on JVM 25+ via optional JSpecify `@NullMarked` / `@Nullable` annotations)
- **JPMS module:** `io.descoped.llm.client` (`requires static org.jspecify;` — zero runtime dependency on JSpecify)
- **Maven Central:** `io.descoped.llm:llm-client:0.3.2`

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client</artifactId>
    <version>0.3.2</version>
</dependency>
```

For Gradle (Kotlin DSL):

```kotlin
dependencies {
    implementation("io.descoped.llm:llm-client:0.3.2")
}
```

Development `SNAPSHOT` builds from `main` are also published to `https://maven.descoped.io/`:

```xml
<repositories>
    <repository>
        <id>descoped-snapshots-public</id>
        <url>https://maven.descoped.io/</url>
        <releases><enabled>false</enabled></releases>
    </repository>
</repositories>
```

```kotlin
repositories {
    maven("https://maven.descoped.io/")
}
```

### Secret Storage & Optional `safe-buffers` Hardening

By default (`SecretStorage.HEAP`), outbound API keys and bearer tokens are stored in private mutable `byte[]` buffers, redacted in all string/log projections (`<redacted:kind>`), and zeroed on `close()`. **No optional dependencies or JVM launch flags are required.**

If you want off-heap guarded native memory (`mlock` / guard pages via JDK FFM), `io.descoped.safe:safe-buffers` is declared as an **optional** Maven dependency (`<optional>true</optional>`, JPMS `requires static io.descoped.safe`) and **opt-in** feature flag:

1. Add `io.descoped.safe:safe-buffers` to your application's `pom.xml`.
2. Grant JDK 25+ native access on the JVM command line:
   - **Module path:** `--enable-native-access=io.descoped.safe`, and resolve the optional module: add `requires io.descoped.safe;` to your application's `module-info.java` or pass `--add-modules io.descoped.safe` (the library's `requires static` never resolves it)
   - **Classpath:** `--enable-native-access=ALL-UNNAMED`
3. Opt in either globally via `-Dio.descoped.llm.client.safeBuffers=true` or per credential via `ProviderCredential.apiKey(key, SecretStorage.SAFE_BUFFERS)` (and the matching overloads of `oauthBearer`, `gcpAdc` and `ClientIdentity.of`).

Opting into `SecretStorage.SAFE_BUFFERS` without `io.descoped.safe:safe-buffers` on the module/classpath or without JDK native access **fails closed** immediately with `LlmProviderError.Configuration`.

## Quickstart

The snippets below are shortened from the scenarios that [ReadmeQuickstartTest.java](src/test/java/io/descoped/llm/client/ReadmeQuickstartTest.java) compiles and runs. API keys passed as a Java `String` are your copy and the library cannot wipe them; the `char[]` overloads wipe your array before they return, so pass a fresh array for each provider.

### 1. Unary Completion (Direct Vendor Factories)

Direct factories (`LlmProviders.openai`, `gemini`, `geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`, `azureOpenai`, `systemOne` — each with `String` and auto-wiping `char[]` overloads) construct a validated `ProviderProfile` and `ProviderCredential` internally and close the temporary credential immediately so only the returned `Provider` owns secret bytes. A `Provider` is the connection to the vendor; each kind of call goes through an interface it gives out — `chat()`, `embedder()`, `transcriber()`, `imageGenerator()`, `speechGenerator()` and `decider()` — as an `Optional` that is empty when the provider does not offer that call. Every built-in adapter but `systemOne`'s has a chat; closing the provider ends everything it gave out:

```java
import io.descoped.llm.client.*;
import java.util.List;

try (Provider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
    LlmRequest request = LlmRequest.builder(
                    "gpt-6-luna",
                    List.of(
                            Message.system("Be concise."),
                            Message.user("Summarize the Java Module System in one sentence.")),
                    128)
            .build();

    Chat chat = provider.chat().orElseThrow();
    LlmResponse response = chat.dispatch(request);
    System.out.println(response.text());
}
```

> **Note for `openai_compatible` profiles:** The `openai_compatible` adapter automatically appends `/v1/chat/completions` and `/v1/models` to `base_url` (except Azure profiles configured with `api_version` + `deployment`). Pass the server origin without `/v1` — for example, `LlmProviders.openaiCompatible("http://127.0.0.1:11434")`.

### 2. Streaming with `ChunkStream.collect`

`ChunkStream.collect(onChunk)` drains every chunk through the normative `StreamAggregator`, invokes `onChunk` only after `StreamAggregator.push` accepts the chunk, always closes the stream even on failure, and returns the exact same `LlmResponse` produced by unary `dispatch(...)`:

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.streaming.*;

CancellationToken cancel = CancellationToken.create();
LlmResponse assembled =
        chat.dispatchStream(request, cancel)
                .collect(
                        chunk -> {
                            if (chunk instanceof StreamingChunk.TextDelta(var delta, _)) {
                                System.out.print(delta);
                            }
                        });
TokenUsage usage = assembled.usage();
if (usage != null && usage.outputTokens() != null) {
    System.out.println("\nTokens: " + usage.outputTokens());
}
```

### 3. Multi-Turn Tool Calling

Use `response.toolUses()`, `response.toAssistantMessage()` (which preserves opaque `Thinking` / `RedactedThinking` / `ToolUse.signature` blocks verbatim), and `Message.toolResult` / `Message.toolResults` to replay tool outputs cleanly:

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.json.*;
import java.util.ArrayList;
import java.util.List;

JsonValue weatherSchema = JsonCodec.parse("""
        {
          "type": "object",
          "additionalProperties": false,
          "required": ["city"],
          "properties": {
            "city": { "type": "string" }
          }
        }
        """);

List<ToolDefinition> tools =
        List.of(new ToolDefinition("get_weather", "Lookup current weather", weatherSchema));

List<Message> history = new ArrayList<>();
history.add(Message.user("What is the weather in Oslo?"));

LlmRequest turn1 = LlmRequest.builder("claude-sonnet-4-6", history, 256)
        .tools(tools)
        .toolChoice(ToolChoice.AUTO)
        .build();

LlmResponse first = chat.dispatch(turn1);
history.add(first.toAssistantMessage());

List<ContentBlock.ToolResult> results = new ArrayList<>();
for (ContentBlock.ToolUse call : first.toolUses()) {
    String city = call.input().getString("city").orElse("unknown");
    results.add(ContentBlock.toolResult(call, "{\"city\":\"" + city + "\",\"temp_c\":4}"));
}
history.add(Message.toolResults(results));

LlmRequest turn2 = LlmRequest.builder("claude-sonnet-4-6", history, 256)
        .tools(tools)
        .build();
LlmResponse answer = chat.dispatch(turn2);
System.out.println(answer.text());
```

### 4. Structured Outputs & `response.parseJson()`

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.json.*;
import java.util.List;

JsonValue personSchema = JsonCodec.parse("""
        {
          "type": "object",
          "additionalProperties": false,
          "required": ["name", "age"],
          "properties": {
            "name": { "type": "string" },
            "age": { "type": "integer" }
          }
        }
        """);

LlmRequest request = LlmRequest.builder(
                "gemini-3.5-flash-lite",
                List.of(Message.user("Extract: Ada Lovelace, age 36.")),
                128)
        .responseFormat(ResponseFormat.jsonSchema("person", personSchema))
        .build();

LlmResponse response = chat.dispatch(request);
JsonValue extracted = response.parseJson();
System.out.println(extracted);
```

### 5. Live Model Discovery (`listModels`)

Every concrete provider queries the vendor's model listing endpoint over `HttpEgress` (with pagination capped at `Provider.MAX_MODEL_LIST_PAGES = 20`, the retry policy and limiter applied to each page request, and no redirects). Each `ModelInfo` holds what the provider publishes about the model: its limits, the kinds of data it takes and gives, its reasoning levels, and whether it takes tools and a JSON schema. A component is `null` when the provider does not publish it; OpenAI publishes only the id. Gemini on Vertex (`gcp_adc`) and `ReplayProvider` do not list models: they fail closed with a `configuration` error instead of returning an empty list.


```java
import io.descoped.llm.client.*;
import java.util.List;

try (Provider provider = LlmProviders.gemini(System.getenv("GEMINI_API_KEY"))) {
    List<ModelInfo> models = provider.listModels();
    for (ModelInfo model : models) {
        System.out.println(model.id() + " -> " + model.contextWindow()); // null: not published
    }
}
```

### Observing calls (`ClientOptions.observer`)

Implement `io.descoped.llm.client.observer.LlmObserver` (both methods default to no-ops) and pass it with `ClientOptions.builder().observer(...)`. `onAttemptEnd` fires after every HTTP attempt (status, safe headers, duration, the wait the retry policy chose, and with a limiter the time the attempt queued); `onCallEnd` fires once per call: `dispatch`, `dispatchStream`, `listModels`, and the calls of the other interfaces a provider gives out, `decide` among them (outcome, attempts, time to first output chunk, error kind). A `Throwable` thrown by a callback, other than a `VirtualMachineError`, is contained and never changes the call.

### Retry policy and limiter (`ClientOptions.retryPolicy`, `ClientOptions.limiter`)

Every `dispatch`, `dispatchStream` and `listModels` page request runs through one attempt loop. A `RetryPolicy` (`io.descoped.llm.client.egress`) decides whether a failed attempt is tried again and after how long; the default is `RateLimitRetry`, which retries a vendor's rate limit (`429` with `reason` `RATE`) up to 6 times, waiting the `retry-after-ms` or `Retry-After` hint (one over 60 s ends the call at once) or equal-jitter exponential backoff (500 ms to 8 s). `ResilientRetry` also retries `5xx` answers and transport errors within `maxElapsed` (120 s), paying each such retry from a retry budget (`RetryBudgetParams`: `capacity` 500 tokens, `retryCost` 5, `successCredit` 1) that every `2xx` head refills through `RetryPolicy.onSuccess`, so an outage makes calls fail at once; the budget belongs to the policy instance and is shared by every call that uses it. `NoRetry` never retries. A `429` that says the account's credit or spend limit is reached ends at once as `RateLimited` with `reason` `QUOTA`. Nothing is retried once a `2xx` head has arrived.

An optional `Limiter` (`io.descoped.llm.client.limiter`) admits each attempt. `AimdLimiter` keeps an additive-increase, multiplicative-decrease concurrency limit per profile id and model: `acquire` blocks the calling (virtual) thread while the attempt waits, ends with `Cancelled` when the call is cancelled or the thread is interrupted, and refuses an attempt that would wait past `maxQueueWait` with `RateLimited` and `reason` `LIMITER`. One limiter may be shared by several providers.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.egress.ResilientRetry;
import io.descoped.llm.client.limiter.AimdLimiter;

AimdLimiter limiter = new AimdLimiter();
ClientOptions options =
        ClientOptions.builder().retryPolicy(new ResilientRetry()).limiter(limiter).build();

try (Provider provider =
        LlmProviders.anthropic(System.getenv("ANTHROPIC_API_KEY"), null, options)) {
    System.out.println(provider.chat().orElseThrow().dispatch(request).text());
}
```

### TLS and trace context (`ClientOptions.trustAnchorsPem`, `clientIdentity`, `traceContext`)

`trustAnchorsPem` replaces the JDK's default roots with the PEM certificates of your own authorities, and `clientIdentity(ClientIdentity.of(certificateChainPem, privateKeyPem))` presents a client certificate to a server that asks for one; the provider reads the identity once, so it may be closed as soon as the provider is built. `traceContext` is a callback asked once for each HTTP attempt, on the thread that performs the call: it returns a `TraceContext` (`traceparent` and an optional `tracestate`) or `null`.

```java
import io.descoped.llm.client.*;

Provider provider;
try (ClientIdentity identity = ClientIdentity.of(certificateChainPem, privateKeyPem)) {
    ClientOptions options =
            ClientOptions.builder()
                    .trustAnchorsPem(authorityPem)
                    .clientIdentity(identity)
                    .traceContext(() -> new TraceContext(currentTraceparent()))
                    .build();
    provider = LlmProviders.openaiCompatible("https://gateway.example", apiKey, options);
}
```

### 6. Deterministic Cassette Recording & Replay

Record the live unary responses of a provider's chat into an RFC 8785 (JCS) SHA-256 keyed `LlmCassette` and replay them offline without network calls. `RecordingProvider` gives out what the provider it wraps gives out, and records only its chat; the chat of a `ReplayProvider` advertises the cassette's `capabilities`, and it gives out no other call interface:

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.cassette.*;
import io.descoped.llm.client.json.JsonCodec;

LlmCassette cassette;
try (RecordingProvider recorder = new RecordingProvider(liveProvider)) {
    recorder.chat().orElseThrow().dispatch(request);
    cassette = recorder.toCassette("weather-turn-1");
}

String serialized = JsonCodec.stringifyPretty(cassette.toJson());
LlmCassette loaded = LlmCassette.fromJson(JsonCodec.parse(serialized));

try (ReplayProvider replayer = ReplayProvider.fromCassette(ProviderKind.OPENAI, loaded)) {
    LlmResponse replayed = replayer.chat().orElseThrow().dispatch(request);
    System.out.println(replayed.text());
}
```

### 7. Multi-Provider Routing (Config-Driven `ProviderProfile`)

For applications managing multiple profiles and explicit model routing, keep secret-free `ProviderProfile` records separate from `ProviderCredential` and route models fail-closed via `ModelRouter.resolveModelRoute`:

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.routing.*;
import java.util.List;
import java.util.Map;
import java.util.Set;

ProviderProfile openaiProfile = ProviderProfile.of(
        ProviderProfileParams.builder("openai-main", ProviderKind.OPENAI)
                .serves(List.of("gpt-6-luna"))
                .build());
ProviderProfile geminiProfile = ProviderProfile.of(
        ProviderProfileParams.builder("gemini-main", ProviderKind.GEMINI)
                .serves(List.of("gemini-3.5-flash-lite"))
                .build());

List<ModelSpec> catalog = List.of(
        new ModelSpec(
                "openai",
                "gpt-6-luna",
                List.of("luna"),
                "GPT-6 Luna",
                200_000L,
                16_384L,
                Set.of(ChatCapability.STREAMING, ChatCapability.TOOL_USE),
                List.of(ReasoningEffort.LOW, ReasoningEffort.MEDIUM)),
        new ModelSpec(
                "gemini",
                "gemini-3.5-flash-lite",
                List.of("flash-lite"),
                "Gemini 3.5 Flash Lite",
                1_048_576L,
                65_536L,
                Set.of(ChatCapability.STREAMING, ChatCapability.STRUCTURED_OUTPUTS),
                List.of(ReasoningEffort.NONE, ReasoningEffort.LOW)));

List<ProviderProfile> profiles = List.of(openaiProfile, geminiProfile);
ModelRouter.refuseAmbiguousRoutes(catalog, profiles);

ResolvedModelRoute route = ModelRouter.resolveModelRoute("luna", catalog, profiles);
Map<String, ProviderProfile> byId = Map.of(
        openaiProfile.id(), openaiProfile,
        geminiProfile.id(), geminiProfile);

ProviderProfile selected = byId.get(route.profileId());
Provider provider;
try (ProviderCredential credential = ProviderCredential.apiKey(System.getenv("OPENAI_API_KEY"))) {
    provider = LlmProviders.create(selected, credential);
}
try (provider) {
    LlmRequest req = LlmRequest.builder(
                    route.canonicalModel(), List.of(Message.user("Hello!")), 64)
            .build();
    LlmResponse resp = provider.chat().orElseThrow().dispatch(req);
    System.out.println(resp.text());
}
```

To keep the catalog in step with a platform, compare the output of `listModels()` with it: `ModelRouter.reconcileCatalog(kind, catalog, listed)` is pure and returns `CatalogReconciliation(uncataloged, unlisted)`, the listed models your catalog lacks and the cataloged models the platform did not list.

### 8. Decisions (`Decider`)

A `system_one` provider speaks TypeSafe's System One decision protocol and gives out a `Decider` and no chat. `decide` asks typed questions about one state in one call, yes/no, choice and score, and returns one `Answer` per question in the order asked, with the probabilities, pick, score and confidence the provider sent, or `Answer.Refused`. A request that breaks a rule fails with `configuration` before any network call (`Decisions.checkRequest`); an answer that leaves out a question or whose probabilities do not add up to 1 fails with `parse`. `LlmProviders.systemOne(apiKey)` targets TypeSafe; a local server that speaks the protocol runs without a key on a loopback address. An `openrouter` provider gives out a `Decider` too, beside its chat, over OpenRouter's `/decisions` route, with its settled cost and receipt in `DecisionResponse.upstreamRoute()`, and so does an `openai` provider, over OpenAI's `/v1/decisions` route, whose yes/no questions take no definitions of yes and no. On `openai` the state may also be `DecisionState.parts`: texts, JSON values and images (`StatePart`) in the order given; an image alone is one part.

```java
import io.descoped.llm.client.*;
import java.util.List;

try (Provider provider = LlmProviders.systemOne("http://127.0.0.1:11434", null)) {
    DecisionRequest request =
            new DecisionRequest(
                    "laya",
                    DecisionState.text("My parcel never arrived and I want my money back."),
                    List.of(
                            Question.yesNo("refund", "Does the customer ask for a refund?"),
                            Question.choice("topic", "What is it about?", "delivery", "billing", "other"),
                            Question.score("urgency", "How urgent is it?", "low", "medium", "high")));
    DecisionResponse response = provider.decider().orElseThrow().decide(request);
    for (Answer answer : response.answers()) {
        switch (answer) {
            case Answer.YesNo yes -> System.out.println("refund: " + yes.probability());
            case Answer.Choice choice -> System.out.println("topic: " + choice.choice());
            case Answer.Score score -> System.out.println("urgency: " + score.score());
            case Answer.Refused refused -> System.out.println(refused.id() + ": refused");
        }
    }
}
```

## Kotlin Compatibility

The Java artifact works directly from Kotlin (Kotlin 2.3+ targeting JVM 25 with `jvmToolchain(25)` or `-jvm-target 25`) with no wrapper library or extra runtime dependency:

- **JSpecify nullability:** Every exported package is annotated `@NullMarked` with `@Nullable` on nullable parameters, return types, and record components (`org.jspecify:jspecify` is `<optional>true</optional>` and `requires static org.jspecify;`). Kotlin reads these annotations straight from the class files, so non-null methods such as `reply.text()` surface as `String` and nullable accessors such as `reply.upstreamRoute()` or `err.retryAfterSeconds()` surface as `UpstreamRoute?` / `Long?`.
- **Exhaustive `when`:** Java sealed interfaces (`LlmProviderError`, `StreamingChunk`, `ContentBlock`, `MediaSource`, `FinishReason`, `ToolChoice`, `ResponseFormat`, `JsonValue`) map to exhaustive Kotlin `when` expressions without an `else` branch.
- **`AutoCloseable.use`:** `Provider`, `ProviderCredential`, and `ChunkStream` implement `AutoCloseable` and work directly with Kotlin's `.use { ... }`.
- **Non-null collection defaults and keyless loopback:** The collections of `LlmRequest` and `ModelSpec` (such as `tools()` and `aliases()`) are non-null, so pass `emptyList()` or use the builder instead of `null`. A collection marked `@Nullable`, such as `ModelInfo.inputModalities()`, is `null` when it is not set or not published. For keyless loopback endpoints, call the 1-arg `LlmProviders.openaiCompatible("http://127.0.0.1:11434")` overload instead of passing `null`.

```kotlin
import io.descoped.llm.client.ClientOptions
import io.descoped.llm.client.LlmProviders
import io.descoped.llm.client.LlmRequest
import io.descoped.llm.client.LlmResponse
import io.descoped.llm.client.Message
import io.descoped.llm.client.UpstreamRoute
import io.descoped.llm.client.error.LlmProviderError
import io.descoped.llm.client.error.LlmProviderException
import io.descoped.llm.client.streaming.StreamingChunk

fun runExample(apiKey: CharArray, baseUrl: String? = null): LlmResponse {
    LlmProviders.openai(apiKey, baseUrl, ClientOptions.DEFAULTS).use { provider ->
        val request = LlmRequest.builder(
            "gpt-6-luna",
            listOf(
                Message.system("Be concise."),
                Message.user("Reply with PONG."),
            ),
            64,
        ).build()

        val reply: LlmResponse = provider.chat().orElseThrow().dispatchStream(request).use { stream ->
            stream.collect { chunk ->
                if (chunk is StreamingChunk.TextDelta) {
                    print(chunk.text())
                }
            }
        }

        // JSpecify @NullMarked / @Nullable maps directly to Kotlin nullability.
        val text: String = reply.text()
        val route: UpstreamRoute? = reply.upstreamRoute()
        println("\nassembled=$text route=${route?.providerReceipt() ?: "direct"}")
        return reply
    }
}

fun formatError(e: LlmProviderException): String = when (val err = e.error()) {
    is LlmProviderError.Cancelled -> "cancelled"
    is LlmProviderError.Configuration -> "configuration: ${err.message()}"
    is LlmProviderError.CapabilityUnsupported -> "unsupported: ${err.capability()}"
    is LlmProviderError.ContextExceeded -> "context exceeded: ${err.model()}"
    is LlmProviderError.Filtered -> "filtered: ${err.reason()}"
    is LlmProviderError.RateLimited -> "rate limited (${err.reason()}): ${err.providerMessage()}"
    is LlmProviderError.Transient -> "transient ${err.status() ?: "without a status"}: ${err.detail()}"
    is LlmProviderError.UpstreamTimeout -> "timeout: ${err.phase()}"
    is LlmProviderError.Status -> "status ${err.status() ?: "unknown"}: ${err.message()}"
    is LlmProviderError.Parse -> "parse: ${err.detail()}"
    is LlmProviderError.Http -> "http: ${err.detail()}"
    is LlmProviderError.Internal -> "internal: ${err.detail()}"
}
```

## Build & Verify

Run compilation (with `-Xlint:all -Werror`), Javadoc validation (`-Xdoclint:all`), unit/security/quickstart tests, the loopback smoke self-test, both default heap (`--illegal-native-access=deny`) and opt-in `-Psafe-buffers` profiles, and the full TCK conformance suite:

```bash
just tck-java
# or manually:
# The tests build tck/server with cargo and run tck/verify_parity.py with python3,
# so a Rust toolchain and Python 3 must be installed.
./java/mvnw -B -f java/pom.xml test javadoc:javadoc
./java/mvnw -B -f java/pom.xml -Psafe-buffers test
python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-java.json
```

## Live Smoke Test

`LiveSmokeTest` includes a loopback self-test (`smokeHarnessLoopbackSelfTest`, skipped in CI) against `tck/smoke-selftest` covering all six provider dialects, plus an opt-in live vendor smoke test (`liveVendorSmoke`) gated by `LLM_CLIENT_LIVE_SMOKE=1`.

For each configured vendor target, the harness runs `unary_text`, `stream_text`, `tool_roundtrip` (two turns), `structured_output` and `list_models`. `openai`, `gemini`, `anthropic` and `openrouter` then run the edge checks, one for each request feature their adapters map, among them images and web search:

```bash
LLM_CLIENT_LIVE_SMOKE=1 OPENAI_API_KEY=... \
  ./java/mvnw -B -f java/pom.xml -Dtest=LiveSmokeTest#liveVendorSmoke test
```

| Target | Required Env Vars | Optional Overrides |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (default `gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `SMOKE_GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (default `claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (default `openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (default `2025-04-01-preview`), `SMOKE_AZURE_MODEL` (default = deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` (omit for keyless loopback servers) |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail the test if no vendor environment variables are configured; `just smoke-java` sets it for you.

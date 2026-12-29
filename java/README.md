# Descoped LLM Client: Java 25 (`io.descoped.llm:llm-client`)

Direct, zero-framework Java 25 client library implementing the
[`descoped/llm-client` v0.3 specification](../spec/v0.3.md) as a named JPMS module (`io.descoped.llm.client`).

## Requirements & Maven coordinates

- **Java:** JDK 25+ (also Kotlin-compatible on JVM 25+ via optional JSpecify `@NullMarked` / `@Nullable` annotations)
- **JPMS module:** `io.descoped.llm.client` (`requires static org.jspecify;`, with no runtime dependency on JSpecify)
- **Maven Central:** `io.descoped.llm:llm-client:0.5.0`

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client</artifactId>
    <version>0.5.0</version>
</dependency>
```

For Gradle (Kotlin DSL):

```kotlin
dependencies {
    implementation("io.descoped.llm:llm-client:0.5.0")
}
```

Development `SNAPSHOT` builds from `main`, of this artifact and of `llm-client-otel`, are also published to
`https://maven.descoped.io/`:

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

### Secret storage & optional `safe-buffers` hardening

By default (`SecretStorage.HEAP`), API keys and bearer tokens are stored in private mutable `byte[]` buffers, redacted
in all string and log output (`<redacted:kind>`), and zeroed on `close()`. **No optional dependencies or JVM launch
flags are required.**

Off-heap guarded native memory (`mlock` and guard pages via the JDK Foreign Function & Memory API) is **opt-in**. It
uses `io.descoped.safe:safe-buffers`, an **optional** Maven dependency (`<optional>true</optional>`, JPMS
`requires static io.descoped.safe`):

1. Add `io.descoped.safe:safe-buffers` to your application's `pom.xml`.
2. Grant JDK 25+ native access on the JVM command line:
   - **Module path:** `--enable-native-access=io.descoped.safe`, and resolve the optional module: add
     `requires io.descoped.safe;` to your application's `module-info.java` or pass `--add-modules io.descoped.safe` (the
     library's `requires static` never resolves it)
   - **Classpath:** `--enable-native-access=ALL-UNNAMED`
3. Opt in globally via `-Dio.descoped.llm.client.safeBuffers=true` or per credential via
   `ProviderCredential.apiKey(key, SecretStorage.SAFE_BUFFERS)` (and the matching overloads of `oauthBearer`, `gcpAdc`
   and `ClientIdentity.of`).

Opting into `SecretStorage.SAFE_BUFFERS` without `io.descoped.safe:safe-buffers` on the module/classpath or without JDK
native access **fails closed** immediately with `LlmProviderError.Configuration`.

## Quickstart

The snippets below are abridged from the scenarios that
[ReadmeQuickstartTest.java](src/test/java/io/descoped/llm/client/ReadmeQuickstartTest.java) compiles and runs. An API
key passed as a Java `String` remains in caller memory, and the library cannot wipe it. The `char[]` overloads wipe the
caller's array before they return, so pass a fresh array for each provider.

### 1. Unary completion (direct vendor factories)

Direct factories (`LlmProviders.openai`, `gemini`, `geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`,
`azureOpenai`, `systemOne`) construct a validated `ProviderProfile` and `ProviderCredential` internally and close the
temporary credential immediately, so only the returned `Provider` owns secret bytes. Each factory has `String` overloads
and `char[]` overloads that wipe the array.

A `Provider` is the connection to one configured endpoint and exposes its call interfaces through `chat()`,
`embedder()`, `transcriber()`, `imageGenerator()`, `speechGenerator()` and `decider()`. Each accessor returns an
`Optional`, empty when the provider does not support the operation. Every built-in adapter except `system_one` exposes a
`Chat`. After the provider is closed, new calls through its interfaces fail with `configuration`:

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

> **Note for `openai_compatible` profiles:** The adapter appends `/v1/chat/completions` and `/v1/models` to `base_url`
> (except for Azure profiles configured with `api_version` and `deployment`). Pass the server origin without `/v1`, for
> example `LlmProviders.openaiCompatible("http://127.0.0.1:11434")`.

### 2. Streaming with `ChunkStream.collect`

`ChunkStream.collect(onChunk)` drains every chunk through the normative `StreamAggregator` and invokes `onChunk` only
after `StreamAggregator.push` accepts the chunk. It always closes the stream, even on failure, and returns the same
`LlmResponse` as unary `dispatch(...)`:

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

### 3. Multi-turn tool calling

`response.toolUses()` returns the requested tool calls. Replay the assistant turn with `response.toAssistantMessage()`,
which preserves `Thinking` and `RedactedThinking` blocks and `ToolUse.signature` values verbatim. Return the tool
outputs with `Message.toolResult` or `Message.toolResults`:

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

### 4. Structured outputs & `response.parseJson()`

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

### 5. Live model discovery (`listModels`)

`listModels()` queries the vendor's model listing endpoint. Pagination is capped at
`Provider.MAX_MODEL_LIST_PAGES = 20`, the retry policy and limiter apply to each page request, and redirects are not
followed. Each `ModelInfo` holds the metadata that the provider publishes: token limits, input and output modalities,
reasoning levels, and support for tools, structured outputs, web search and code execution. A component is `null` when
the provider does not publish it; OpenAI publishes only the id. Gemini on Vertex AI (`gcp_adc`) and `ReplayProvider` do
not support model listing and fail closed with a `configuration` error instead of returning an empty list.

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

Implement `io.descoped.llm.client.observer.LlmObserver` (both methods default to no-ops) and register it with
`ClientOptions.builder().observer(...)`:

- `onAttemptEnd` fires after every HTTP attempt and reports the status, safe headers, duration, the retry delay chosen
  by the policy, and the limiter queue time when a limiter is set.
- `onCallEnd` fires once per call, for every operation, and reports the outcome, attempts, time to first output chunk,
  and error kind.

A `Throwable` thrown by a callback, other than a `VirtualMachineError`, is contained and never affects the call.

### Retry policy and limiter (`ClientOptions.retryPolicy`, `ClientOptions.limiter`)

Every operation, including each `listModels` page request, runs through the same attempt loop. A `RetryPolicy`
(`io.descoped.llm.client.egress`) decides whether to retry a failed attempt and computes the delay:

- `RateLimitRetry` (the default) retries a vendor rate limit (`429` with `reason` `RATE`) up to 6 times. It waits for
  the `retry-after-ms` or `Retry-After` hint, or applies equal-jitter exponential backoff (500 ms to 8 s) when there is
  no hint. A hint over 60 s fails the call immediately.
- `ResilientRetry` also retries `5xx` responses and transport errors within `maxElapsed` (120 s). Each such retry
  consumes tokens from a retry budget (`RetryBudgetParams`: `capacity` 500 tokens, `retryCost` 5, `successCredit` 1), so
  calls fail immediately during an outage once the budget is exhausted. Every attempt that receives `2xx` response
  headers credits the budget through `RetryPolicy.onSuccess`. The budget belongs to the policy instance and is shared by
  every call that uses it.
- `NoRetry` never retries.

A `429` that reports an exhausted credit or spend limit is never retried and surfaces as `RateLimited` with `reason`
`QUOTA`. Nothing is retried after `2xx` response headers arrive.

An optional `Limiter` (`io.descoped.llm.client.limiter`) admits each attempt. `AimdLimiter` maintains an
additive-increase, multiplicative-decrease (AIMD) concurrency limit per profile id and model. `acquire` blocks the
calling (virtual) thread while the attempt is queued and fails with `Cancelled` when the call is cancelled or the thread
is interrupted. An attempt that would queue longer than `maxQueueWait` is rejected as `RateLimited` with `reason`
`LIMITER`. Several providers can share one limiter.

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

- `trustAnchorsPem` replaces the JDK's default trust anchors with the given CA certificates in PEM form.
- `clientIdentity(ClientIdentity.of(certificateChainPem, privateKeyPem))` configures the client certificate for mutual
  TLS (mTLS). The provider reads the identity once at construction, so the caller can close it immediately afterwards.
- `traceContext` propagates W3C Trace Context. The callback runs once per HTTP attempt on the calling thread and returns
  a `TraceContext` (`traceparent` and an optional `tracestate`), or `null` to send no trace headers.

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

### 6. Deterministic cassette recording & replay

A cassette (`LlmCassette`) maps the SHA-256 digest of each request's RFC 8785 (JCS) canonical JSON to its recorded unary
response, for replay without network access. `RecordingProvider` exposes the same call interfaces as the provider it
wraps and records only successful unary `dispatch` calls. `ReplayProvider` exposes only a `Chat`, which advertises the
cassette's `capabilities`:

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

### 7. Multi-provider routing (config-driven `ProviderProfile`)

For applications with multiple profiles and explicit model routing, keep secret-free `ProviderProfile` values separate
from `ProviderCredential`. `ModelRouter.resolveModelRoute` resolves a model to one profile and fails closed on an
unknown or ambiguous route:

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

`ModelRouter.reconcileCatalog(kind, catalog, listed)` compares the catalog with the output of `listModels()`. It is a
pure function and returns `CatalogReconciliation(uncataloged, unlisted)`: the listed models missing from the catalog,
and the cataloged models missing from the list.

### 8. Decisions (`Decider`)

`decide` evaluates typed questions (yes/no, choice and score) about one state in a single call. It returns one `Answer`
per question in request order: the probabilities, choice, score and confidence as reported by the provider, or
`Answer.Refused`. An invalid request fails preflight with `configuration` before any network call
(`Decisions.checkRequest`). A response that omits a question, or whose probabilities do not sum to 1 within 0.02, fails
with `parse`.

Three provider kinds expose a `Decider`:

- `system_one` implements TypeSafe's System One decision protocol and exposes no `Chat`.
  `LlmProviders.systemOne(apiKey)` targets TypeSafe. A local server that implements the protocol needs no key on a
  loopback address.
- `openrouter` uses OpenRouter's `/decisions` route and reports the settled cost and receipt in
  `DecisionResponse.upstreamRoute()`.
- `openai` uses OpenAI's `/v1/decisions` route. Its yes/no questions do not support definitions of yes and no. It also
  accepts a `parts` state (`DecisionState.parts`): text, JSON and image parts (`StatePart`) in the given order. To send
  a single image, use a `parts` state with one part.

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

## Kotlin compatibility

The Java artifact is callable directly from Kotlin (Kotlin 2.3+ targeting JVM 25 with `jvmToolchain(25)` or
`-jvm-target 25`), without a wrapper library or an extra runtime dependency:

- **JSpecify nullability:** Every exported package is annotated `@NullMarked` with `@Nullable` on nullable parameters,
  return types, and record components (`org.jspecify:jspecify` is `<optional>true</optional>` and
  `requires static org.jspecify;`). The Kotlin compiler reads these annotations from the class files, so non-null
  methods such as `reply.text()` surface as `String`, and nullable accessors such as `reply.upstreamRoute()` and
  `err.retryAfterSeconds()` surface as `UpstreamRoute?` and `Long?`.
- **Exhaustive `when`:** Java sealed interfaces (`LlmProviderError`, `StreamingChunk`, `ContentBlock`, `MediaSource`,
  `FinishReason`, `ToolChoice`, `ResponseFormat`, `JsonValue`) support exhaustive Kotlin `when` expressions without an
  `else` branch.
- **`AutoCloseable.use`:** `Provider`, `ProviderCredential`, and `ChunkStream` implement `AutoCloseable` and support
  Kotlin's `.use { ... }`.
- **Non-null collection defaults and keyless loopback:** The collections of `LlmRequest` and `ModelSpec` (such as
  `tools()` and `aliases()`) are non-null, so pass `emptyList()` or use the builder instead of `null`. A collection
  annotated `@Nullable`, such as `ModelInfo.inputModalities()`, is `null` when it is not set or not published. For
  keyless loopback endpoints, call the single-argument `LlmProviders.openaiCompatible("http://127.0.0.1:11434")`
  overload instead of passing `null`.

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

## Build & verify

`just tck-java` runs compilation (`-Xlint:all -Werror`), Javadoc validation (`-Xdoclint:all`), the unit, security and
quickstart tests, the loopback smoke self-test, and the full TCK conformance suite. The tests run in the default heap
configuration (`--illegal-native-access=deny`) and in the opt-in `-Psafe-buffers` profile:

```bash
just tck-java
# or manually:
# The tests build tck/server with cargo and run tck/verify_parity.py with python3,
# so a Rust toolchain and Python 3 must be installed.
./java/mvnw -B -f java/pom.xml test javadoc:javadoc
./java/mvnw -B -f java/pom.xml -Psafe-buffers test
python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-java.json
```

## Live smoke test

`LiveSmokeTest` includes a loopback self-test (`smokeHarnessLoopbackSelfTest`, skipped in CI) that runs every target in
the table below against `tck/server` with the scenarios in `tck/smoke-selftest`, and an opt-in live vendor smoke test
(`liveVendorSmoke`) gated by `LLM_CLIENT_LIVE_SMOKE=1`.

For each configured target except `system_one`, the harness runs `unary_text`, `stream_text`, `tool_roundtrip` (two
turns), `structured_output`, `prompt_cache` (`anthropic`, `openai` and `gemini` only) and `list_models`. `openai`,
`gemini`, `anthropic` and `openrouter` then run the edge checks, one per request feature that their adapters map,
including images and web search. The `system_one` target runs a decisions check only:

```bash
LLM_CLIENT_LIVE_SMOKE=1 OPENAI_API_KEY=... \
  ./java/mvnw -B -f java/pom.xml -Dtest=LiveSmokeTest#liveVendorSmoke test
```

| Target | Required environment variables | Optional overrides |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (default `gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `SMOKE_GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (default `claude-haiku-5-5`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (default `openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (default `2025-04-01-preview`), `SMOKE_AZURE_MODEL` (default = deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` (omit for keyless loopback servers), `SMOKE_COMPAT_EMBEDDING_MODEL`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL`, `SMOKE_COMPAT_SPEECH_MODEL` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL`, `SMOKE_SYSTEM_ONE_MODEL` | `SMOKE_SYSTEM_ONE_API_KEY` (omit for keyless loopback servers) |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail the test when no vendor is configured; `just smoke-java` sets it
automatically.

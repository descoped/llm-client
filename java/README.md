# Descoped LLM Client — Java 25 (`io.descoped.llm:llm-client`)

Direct, zero-framework Java 25 client library implementing the [`descoped/llm-client` v0.1 specification](../spec/v0.1.md) as a named JPMS module (`io.descoped.llm.client`).

## Requirements & Maven Coordinates

- **Java:** JDK 25+
- **JPMS module:** `io.descoped.llm.client`
- **Coordinates:** `io.descoped.llm:llm-client:0.1.0-SNAPSHOT` (SNAPSHOTs are published from `main` CI to `https://maven.descoped.io/`, or build locally with `./java/mvnw -f java/pom.xml install`)

```xml
<repositories>
    <repository>
        <id>descoped-snapshots-public</id>
        <url>https://maven.descoped.io/</url>
        <releases><enabled>false</enabled></releases>
    </repository>
</repositories>

<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client</artifactId>
    <version>0.1.0-SNAPSHOT</version>
</dependency>
```

### Secret Storage & Optional `safe-buffers` Hardening

By default (`SecretStorage.HEAP`), outbound API keys and bearer tokens are stored in private mutable `byte[]` buffers, redacted in all string/log projections (`<redacted:kind>`), and zeroed on `close()`. **No optional dependencies or JVM launch flags are required.**

If you want off-heap guarded native memory (`mlock` / guard pages via JDK FFM), `io.descoped.safe:safe-buffers` is declared as an **optional** Maven dependency (`<optional>true</optional>`, JPMS `requires static io.descoped.safe`) and **opt-in** feature flag:

1. Add `io.descoped.safe:safe-buffers` to your application's `pom.xml`.
2. Grant JDK 25+ native access on the JVM command line:
   - **Module path:** `--enable-native-access=io.descoped.safe`
   - **Classpath:** `--enable-native-access=ALL-UNNAMED`
3. Opt in either globally via `-Dio.descoped.llm.client.safeBuffers=true` or per credential via `ProviderCredential.apiKey(key, SecretStorage.SAFE_BUFFERS)` (and matching `oauthBearer` / `gcpAdc` overloads).

Opting into `SecretStorage.SAFE_BUFFERS` without `io.descoped.safe:safe-buffers` on the module/classpath or without JDK native access **fails closed** immediately with `LlmProviderError.Configuration`.

## Quickstart

### 1. Unary Completion

Each constructed `LlmProvider` copies secret bytes into its own provider-owned secret box (matching the credential's `SecretStorage`), so you can close your `ProviderCredential` immediately after construction and close the provider when done.

```java
import io.descoped.llm.client.*;
import java.util.List;

ProviderProfile profile = ProviderProfile.of(
        ProviderProfileParams.builder("openai-main", ProviderKind.OPENAI)
                .credentialRef("openai-key")
                .build());

LlmProvider provider;
try (ProviderCredential credential = ProviderCredential.apiKey(System.getenv("OPENAI_API_KEY"))) {
    provider = LlmProviders.create(profile, credential);
}

try (provider) {
    LlmRequest request = LlmRequest.builder(
                    "gpt-4o-mini",
                    List.of(
                            Message.system("Be concise."),
                            Message.user("Summarize the Java Module System in one sentence.")),
                    128)
            .build();

    LlmResponse response = provider.dispatch(request, CancellationToken.none());
    for (ContentBlock block : response.content()) {
        if (block instanceof ContentBlock.Text(var text)) {
            System.out.println(text);
        }
    }
}
```

> **Note for `openai_compatible` profiles:** The `openai_compatible` adapter automatically appends `/v1/chat/completions` to `base_url` (except Azure profiles configured with `api_version` + `deployment`). Pass the server origin without `/v1` — for example, `http://127.0.0.1:11434`.

### 2. Streaming + `StreamAggregator`

`dispatchStream(...)` returns a closeable `ChunkStream`, and `StreamAggregator` reassembles chunks into the exact same `LlmResponse` produced by unary `dispatch(...)`:

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.streaming.*;
import java.util.Optional;

StreamAggregator aggregator = new StreamAggregator();
CancellationToken cancel = CancellationToken.create();

try (ChunkStream stream = provider.dispatchStream(request, cancel)) {
    for (Optional<StreamingChunk> item = stream.next(); item.isPresent(); item = stream.next()) {
        StreamingChunk chunk = item.get();
        if (chunk instanceof StreamingChunk.TextDelta(var delta)) {
            System.out.print(delta);
        }
        aggregator.push(chunk);
    }
}
LlmResponse assembled = aggregator.finalizeResponse();
```

### 3. Tool Calling

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.json.*;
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

LlmRequest request = LlmRequest.builder(
                "claude-sonnet-4-5",
                List.of(Message.user("What is the weather in Oslo?")),
                256)
        .tools(List.of(new ToolDefinition("get_weather", "Lookup current weather", weatherSchema)))
        .toolChoice(ToolChoice.AUTO)
        .build();

LlmResponse response = provider.dispatch(request, CancellationToken.none());
for (ContentBlock block : response.content()) {
    if (block instanceof ContentBlock.ToolUse(var id, var name, var input, _)) {
        System.out.println("Tool call " + id + ": " + name + " " + JsonCodec.stringify(input));
    }
}
```

### 4. Structured Outputs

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
                "gpt-4o-mini",
                List.of(Message.user("Extract: Ada Lovelace, age 36.")),
                128)
        .responseFormat(ResponseFormat.jsonSchema("person", personSchema))
        .build();

LlmResponse response = provider.dispatch(request, CancellationToken.none());
for (ContentBlock block : response.content()) {
    if (block instanceof ContentBlock.Text(var jsonText)) {
        JsonValue extracted = JsonCodec.parse(jsonText);
        System.out.println(extracted);
    }
}
```

### 5. Deterministic Cassette Recording & Replay

Record live unary responses into an RFC 8785 (JCS) SHA-256 keyed `LlmCassette` and replay them offline without network calls:

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.cassette.*;
import io.descoped.llm.client.json.JsonCodec;

LlmCassette cassette;
try (RecordingProvider recorder = new RecordingProvider(liveProvider)) {
    recorder.dispatch(request, CancellationToken.none());
    cassette = recorder.toCassette("weather-turn-1");
}

String serialized = JsonCodec.stringifyPretty(cassette.toJson());
LlmCassette loaded = LlmCassette.fromJson(JsonCodec.parse(serialized));

try (ReplayProvider replayer = ReplayProvider.fromCassette(ProviderKind.OPENAI, loaded)) {
    LlmResponse replayed = replayer.dispatch(request, CancellationToken.none());
}
```

## Build & Verify

Run compilation (with `-Xlint:all -Werror`), Javadoc validation (`-Xdoclint:all`), unit/security tests, the loopback smoke self-test, and the full 111-case TCK conformance suite:

```bash
./java/mvnw -B -f java/pom.xml clean package javadoc:javadoc
python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-java.json
```

## Live Smoke Test

`LiveSmokeTest` includes an always-on loopback self-test (`smokeHarnessLoopbackSelfTest`) against `tck/smoke-selftest` covering all six provider dialects, plus an opt-in live vendor smoke test (`liveVendorSmoke`) gated by `LLM_CLIENT_LIVE_SMOKE=1`.

For each configured vendor target, the harness runs `unary_text`, `stream_text`, `tool_roundtrip` (two turns), and `structured_output`:

```bash
LLM_CLIENT_LIVE_SMOKE=1 OPENAI_API_KEY=... \
  ./java/mvnw -B -f java/pom.xml -Dtest=LiveSmokeTest#liveVendorSmoke test
```

| Target | Required Env Vars | Optional Overrides |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (default `gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `SMOKE_GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (default `claude-sonnet-4-6`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (default `openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_API_VERSION` (default `2025-04-01-preview`), `SMOKE_AZURE_MODEL` (default = deployment) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` (omit for keyless loopback servers) |

Set `SMOKE_REQUIRE_ANY=1` (or `true`) to fail the test if no vendor environment variables are configured.

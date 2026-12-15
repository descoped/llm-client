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

### Required JVM Flag (`safe-buffers` Native Access)

Outbound API keys and bearer tokens are stored off-heap in guarded native memory via `io.descoped.safe:safe-buffers` and wiped on `close()`. On JDK 25+, launching the JVM with native access enabled is **required**:

- **Module path:** `--enable-native-access=io.descoped.safe`
- **Classpath:** `--enable-native-access=ALL-UNNAMED`

## Quickstart

### 1. Unary Completion

Each constructed `LlmProvider` copies secret bytes into its own guarded native `Secret`, so you can close your `ProviderCredential` immediately after construction and close the provider when done.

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

Run compilation (with `-Xlint:all -Werror`), Javadoc validation (`-Xdoclint:all`), unit/security tests, and the full 111-case TCK conformance suite:

```bash
./java/mvnw -B -f java/pom.xml clean package javadoc:javadoc
python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-java.json
```

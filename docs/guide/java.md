---
title: Java and Kotlin
description: >-
  Java 25 JPMS and Kotlin JVM 25 idioms with runnable examples for providers, requests, streaming, errors, cancellation
  and observers.
order: 28
section: Languages
---

# Java and Kotlin

The Java implementation targets Java 25 as the named JPMS module `io.descoped.llm.client`. Core types live in
`io.descoped.llm.client`, with subpackages for JSON, errors, streaming, routing, schema, cassettes, egress, limiters,
and observer hooks.

## Installation and module setup

`io.descoped.llm:llm-client` is published to
[Maven Central](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) and requires Java 25 or newer. Replace
`<version>` with the latest release shown on Maven Central.

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client</artifactId>
    <version>LATEST_VERSION</version>
</dependency>
```

For Gradle (Kotlin DSL):

```kotlin
dependencies {
    implementation("io.descoped.llm:llm-client:LATEST_VERSION")
}
```

Development `-SNAPSHOT` builds from `main` are also published to `https://maven.descoped.io/` (use the current
`-SNAPSHOT` version from `java/pom.xml`):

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

Require the module in `module-info.java`.

```java
module com.example.app {
    requires io.descoped.llm.client;
}
```

The library requires `tools.jackson.core:jackson-databind` 3.x at runtime, pulled transitively by Maven, and does not
expose Jackson types in its public API. Secret bytes rest in private heap `byte[]` buffers by default with no optional
dependencies or JVM flags. For opt-in off-heap guarded memory via optional `io.descoped.safe:safe-buffers`
(`requires static io.descoped.safe;`), see [Java optional off-heap storage](secrets.md#java-optional-off-heap-storage).

Every exported package carries optional JSpecify `@NullMarked` / `@Nullable` annotations (`requires static
org.jspecify;`, zero runtime dependency) for static null checkers and Kotlin JVM 25 callers; see
[Kotlin compatibility](#kotlin-compatibility) for a complete example.

## Providers and closing

See [Providers](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for wire kinds, credential
compatibility, and secret handling rules.

`LlmProvider` and `ProviderCredential` implement `AutoCloseable`. Static factories on `LlmProviders` (`openai`,
`gemini`, `geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`, and `azureOpenai`) accept either `String` or
`char[]` secrets. Every `char[]` overload wipes the caller array in place with `'\0'` before returning, including on
error.

```java
import io.descoped.llm.client.*;
import java.util.List;

char[] key = System.getenv("OPENAI_API_KEY").toCharArray();
try (var provider = LlmProviders.openai(key)) {
    var request = LlmRequest.builder(
                    "gpt-6-luna",
                    List.of(Message.user("Reply with PONG.")),
                    64)
            .build();
    var reply = provider.dispatch(request);
    System.out.println(reply.text());
}
```

For explicit profiles and transport settings, build `ProviderProfile` and `ClientOptions.builder()` separately and pass
them to `LlmProviders.create(...)`. Close the credential right after construction because the provider owns an
independent copy of the secret bytes.

```java
import java.time.Duration;

var profile = ProviderProfile.of(
        ProviderProfileParams.builder("openai-main", ProviderKind.OPENAI)
                .baseUrl(baseUrl)
                .build());
var options = ClientOptions.builder()
        .connectTimeout(Duration.ofSeconds(10))
        .unaryDeadline(Duration.ofSeconds(60))
        .build();

LlmProvider provider;
try (var cred = ProviderCredential.apiKey(keyChars)) {
    provider = LlmProviders.create(profile, cred, options);
}
try (provider) {
    System.out.println("provider=" + provider.name()
            + " auth=" + provider.authMode().wireValue());
}
```

## Requests and responses

See [Requests](requests.md), [Responses](responses.md), and [Structured output](structured-output.md) for request
fields, response projections, and strict JSON rules.

Build immutable `LlmRequest` records with `LlmRequest.builder(model, messages, maxTokens)`. Every `LlmProvider`
operation has an overload without a token, which uses `CancellationToken.none()`, and one that takes a
`CancellationToken` as its last argument. `LlmResponse` exposes `text()`, `thinking()`, `toolUses()`, `parseJson()`, and
`toAssistantMessage()`.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.json.JsonCodec;
import java.util.List;

var schema = JsonCodec.parse("""
        {
          "type": "object",
          "additionalProperties": false,
          "required": ["ok", "answer"],
          "properties": {
            "ok": { "type": "boolean" },
            "answer": { "type": "integer" }
          }
        }
        """);

var request = LlmRequest.builder(
                "gpt-6-luna",
                List.of(
                        Message.system("Be concise."),
                        Message.user("Return ok=true and answer=42.")),
                128)
        .responseFormat(ResponseFormat.jsonSchema("smoke_answer", schema))
        .build();

var reply = provider.dispatch(request);
var parsed = reply.parseJson().asObject().orElseThrow();
System.out.println("text=" + reply.text());
System.out.println("answer=" + parsed.getLong("answer").orElseThrow());

Message replayTurn = reply.toAssistantMessage();
System.out.println("assistantRole=" + replayTurn.role()
        + " blocks=" + replayTurn.content().size());
```

Running against a recorded `ReplayProvider` prints the following output.

```text
text={"ok":true,"answer":42}
answer=42
assistantRole=ASSISTANT blocks=1
```

## Embeddings

See [Embeddings](embeddings.md) for the request, long texts and comparing vectors.

`embedder()` returns an `Optional<Embedder>`, empty when the provider has no embeddings. Each vector is a `float[]`.

```java
import io.descoped.llm.client.*;
import java.util.List;

try (LlmProvider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
    Embedder embedder = provider.embedder().orElseThrow();
    EmbeddingRequest request =
            new EmbeddingRequest("text-embedding-3-small", List.of("red", "crimson", "a lake"));
    List<float[]> vectors = embedder.embed(request).embeddings();
    System.out.println("vectors: " + vectors.size() + " of " + vectors.getFirst().length + " numbers");
}
```

```text
vectors: 3 of 1536 numbers
```

## Transcription

See [Transcription](transcription.md) for the request, the media types and what each provider takes.

`transcriber()` returns an `Optional<Transcriber>`, empty when the provider has no speech to text.

```java
import io.descoped.llm.client.*;
import java.nio.file.*;
import java.util.*;

try (LlmProvider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
    Transcriber transcriber = provider.transcriber().orElseThrow();
    String data = Base64.getEncoder().encodeToString(Files.readAllBytes(Path.of("fox.wav")));
    TranscriptionRequest request =
            new TranscriptionRequest("gpt-transcribe", MediaSource.base64("audio/wav", data))
                    .withLanguages(List.of("en"));
    System.out.println(transcriber.transcribe(request).text());
}
```

```text
The quick brown fox jumps.
```

## Images

See [Images](images.md) for the request, what each provider takes, changing an image, and refusals.

`imageGenerator()` returns an `Optional<ImageGenerator>`, empty when the provider makes no images.

```java
import io.descoped.llm.client.*;
import java.nio.file.*;

try (LlmProvider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
    ImageGenerator generator = provider.imageGenerator().orElseThrow();
    ImageRequest request =
            ImageRequest.builder("gpt-image-2.5-flare", "A red bicycle against a white wall")
                    .quality("low")
                    .outputFormat(ImageFormat.JPEG)
                    .build();
    GeneratedImage image = generator.generateImage(request).images().getFirst();
    Files.write(Path.of("bicycle.jpg"), image.data());
    System.out.println(image.mediaType());
}
```

```text
image/jpeg
```

## Text to speech

See [Text to speech](speech.md) for the request, what each provider takes, and the audio that comes back.

`speechGenerator()` returns an `Optional<SpeechGenerator>`, empty when the provider has no text to speech.

```java
import io.descoped.llm.client.*;
import java.nio.file.*;

try (LlmProvider provider = LlmProviders.gemini(System.getenv("GEMINI_API_KEY"))) {
    SpeechGenerator generator = provider.speechGenerator().orElseThrow();
    SpeechRequest request =
            SpeechRequest.builder("gemini-3.8-flash-lite-tts", "Your order has shipped.", SpeechFormat.WAV)
                    .voice("Kore")
                    .build();
    SpeechResponse speech = generator.generateSpeech(request);
    Files.write(Path.of("shipped.wav"), speech.audio());
    System.out.println(speech.mediaType());
}
```

```text
audio/wav
```

`generateSpeechStream` gives the same audio as it is made, as a `SpeechStream` of `SpeechChunk.Audio` and
`SpeechChunk.End`. Closing it ends the call early.

```java
import io.descoped.llm.client.*;
import java.io.ByteArrayOutputStream;
import java.nio.file.*;

try (LlmProvider provider = LlmProviders.gemini(System.getenv("GEMINI_API_KEY"))) {
    SpeechGenerator generator = provider.speechGenerator().orElseThrow();
    SpeechRequest request =
            SpeechRequest.builder("gemini-3.8-flash-lite-tts", "Your order has shipped.", SpeechFormat.PCM)
                    .build();
    var audio = new ByteArrayOutputStream();
    try (SpeechStream stream = generator.generateSpeechStream(request)) {
        for (var chunk = stream.next(); chunk.isPresent(); chunk = stream.next()) {
            switch (chunk.get()) {
                case SpeechChunk.Audio(var data, var _) -> audio.write(data);
                case SpeechChunk.End end -> System.out.println(audio.size() + " bytes, " + end.usage());
            }
        }
    }
    Files.write(Path.of("shipped.pcm"), audio.toByteArray());
}
```

```text
63840 bytes, SpeechUsage[inputTokens=6, outputTokens=34]
```

## Streaming

See [Streaming](streaming.md) for chunk kinds and unary parity rules.

Streaming types live in `io.descoped.llm.client.streaming`. Wrap `dispatchStream` in `try-with-resources` and call
`stream.collect(chunk -> ...)` to process chunks as they arrive and receive the assembled `LlmResponse`.

```java
import io.descoped.llm.client.streaming.*;

try (var stream = provider.dispatchStream(request)) {
    var reply = stream.collect(chunk -> {
        if (chunk instanceof StreamingChunk.TextDelta(var delta)) {
            System.out.print(delta);
        }
    });
    System.out.println();
    System.out.println("assembled=" + reply.text()
            + " out=" + reply.usage().outputTokens());
}
```

Output recorded against the local loopback test server (`tck/server`).

```text
PONG
assembled=PONG out=2
```

When pulling frames manually with `stream.next()`, feed each frame into `StreamAggregator` and finish with
`finalizeResponse()`. Java uses `finalizeResponse()` so the method does not collide with `Object.finalize()`.

```java
import java.util.Optional;

var aggregator = new StreamAggregator();
try (var stream = provider.dispatchStream(request)) {
    Optional<StreamingChunk> next;
    while ((next = stream.next()).isPresent()) {
        aggregator.push(next.get());
    }
}
LlmResponse reply = aggregator.finalizeResponse();
```

## Errors

See [Errors](errors.md) for the closed error variants and retry classification.

Error types live in `io.descoped.llm.client.error`. Provider operations throw unchecked `LlmProviderException`, which
wraps the sealed interface `LlmProviderError`. Switch on `e.error()` without a `default` branch so the compiler checks
every variant.

```java
import io.descoped.llm.client.error.*;

try {
    provider.dispatch(request);
} catch (LlmProviderException e) {
    String summary = switch (e.error()) {
        case LlmProviderError.Cancelled _ -> "cancelled";
        case LlmProviderError.Configuration(var msg) -> "configuration: " + msg;
        case LlmProviderError.CapabilityUnsupported(var cap) -> "unsupported: " + cap;
        case LlmProviderError.ContextExceeded(var model, _, _) -> "context exceeded: " + model;
        case LlmProviderError.Filtered(var reason) -> "filtered: " + reason;
        case LlmProviderError.RateLimited(var reason, var after) -> "rate limited " + reason + ": " + after;
        case LlmProviderError.Transient(var status, var detail) ->
                "transient " + status + ": " + detail;
        case LlmProviderError.UpstreamTimeout(var phase) -> "timeout: " + phase;
        case LlmProviderError.Status(var status, var msg) -> "status " + status + ": " + msg;
        case LlmProviderError.Parse(var detail) -> "parse: " + detail;
        case LlmProviderError.Http(var detail) -> "http: " + detail;
        case LlmProviderError.Internal(var detail) -> "internal: " + detail;
    };
    System.out.println(summary);
}
```

## Cancellation

See [Cancellation](cancellation.md) for cancellation semantics across connect, stream, and retry sleep phases.

Create a cooperative handle with `CancellationToken.create()` and pass it as the last argument of `dispatch`,
`dispatchStream`, or `listModels`. The overloads without a token pass `CancellationToken.none()`.

`CancellationToken.isCancelled()` also checks `Thread.currentThread().isInterrupted()`. Interrupting a thread inside
HTTP I/O, stream reads, or retry sleep restores the interrupt flag and throws `LlmProviderException` carrying
`LlmProviderError.Cancelled`.

```java
var cancel = CancellationToken.create();
cancel.cancel();
try {
    provider.dispatch(request, cancel);
} catch (LlmProviderException e) {
    System.out.println("token cancel -> " + e.error().kind());
}

Thread.currentThread().interrupt();
try {
    provider.dispatch(request);
} catch (LlmProviderException e) {
    boolean interrupted = Thread.interrupted();
    System.out.println("thread interrupt -> " + e.error().kind()
            + " flag=" + interrupted);
}
```

Running both paths prints the following output.

```text
token cancel -> cancelled
thread interrupt -> cancelled flag=true
```

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event schemas, fault containment, and JCS request digests.

Implement `LlmObserver` (`io.descoped.llm.client.observer`), where both `onAttemptEnd` and `onCallEnd` default to
no-ops, and attach it with `ClientOptions.builder().observer(...)`. Both `AttemptEndEvent` and `CallEndEvent` provide
`toJson()` for canonical snake_case serialization through `JsonCodec.stringify(...)`.

Wrap a live provider with `RecordingProvider` (`io.descoped.llm.client.cassette`), export recorded unary calls via
`toCassette(scenario)`, and replay offline with `ReplayProvider.fromCassette(kind, cassette)`.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.cassette.*;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.observer.*;

LlmObserver observer = new LlmObserver() {
    @Override
    public void onAttemptEnd(AttemptEndEvent event) {
        System.out.println("attempt=" + JsonCodec.stringify(event.toJson()));
    }

    @Override
    public void onCallEnd(CallEndEvent event) {
        System.out.println("call=" + JsonCodec.stringify(event.toJson()));
    }
};

var options = ClientOptions.builder().observer(observer).build();
LlmCassette cassette;
try (var live = LlmProviders.openai(apiKey, baseUrl, options);
     var recorder = new RecordingProvider(live)) {
    recorder.dispatch(request);
    cassette = recorder.toCassette("java-guide-demo");
}

String serialized = JsonCodec.stringifyPretty(cassette.toJson());
LlmCassette loaded = LlmCassette.fromJson(JsonCodec.parse(serialized));
try (var replayer = ReplayProvider.fromCassette(ProviderKind.OPENAI, loaded)) {
    System.out.println("replayed=" + replayer.dispatch(request).text());
}
```

Output recorded against the local loopback test server (`tck/server`).

```text
attempt={"call_id":1,"operation":"dispatch","attempt":1,"http_status":200,"duration_ms":1,"safe_headers":{}}
call={"call_id":1,"operation":"dispatch","provider":"openai","provider_kind":"openai","model":"gpt-6-luna","outcome":"ok","duration_ms":2,"attempts":1,"usage":{"input_tokens":3,"output_tokens":2,"cached_tokens":0}}
replayed=PONG
```

## OpenTelemetry

`io.descoped.llm:llm-client-otel` is an optional artifact with one observer, `OpenTelemetryObserver`. It reports every
call as an OpenTelemetry span and as metrics; see [Observer](observer.md#opentelemetry) for what that means. It depends
on the OpenTelemetry API only, so your application chooses the SDK and where the data goes. Without an SDK the
observer does nothing.

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client-otel</artifactId>
    <version>LATEST_VERSION</version>
</dependency>
```

Require its module, `io.descoped.llm.client.otel`, in `module-info.java`. It brings `io.descoped.llm.client` and
`io.opentelemetry.api` with it. Make one observer from your application's `OpenTelemetry` instance and pass it to every
provider you build:

```java
var observer = new OpenTelemetryObserver(openTelemetry);
var options = ClientOptions.builder().observer(observer).build();
```

The [artifact's README](../../otel/java/README.md) has a complete program with the SDK set up from the environment, and
the [contract for all languages](../../otel/README.md) names every span, metric and attribute.

## Kotlin compatibility

Kotlin callers targeting JVM 25 (Kotlin 2.3+ with `jvmToolchain(25)` or `-jvm-target 25`) can use
`io.descoped.llm:llm-client` directly with no wrapper dependency:

- **JSpecify nullability:** Every exported package carries `@NullMarked` with `@Nullable` on nullable parameters,
  return types, and record components (`org.jspecify:jspecify` is optional at compile time and not required at runtime).
  Kotlin reads those annotations directly from bytecode, so `reply.text()` is `String` while `reply.upstreamRoute()` and
  `err.retryAfterSeconds()` are nullable (`UpstreamRoute?`, `Long?`).
- **Exhaustive `when`:** Java sealed interfaces (`LlmProviderError`, `StreamingChunk`, `ContentBlock`, `MediaSource`,
  `FinishReason`, `ToolChoice`, `ResponseFormat`, `JsonValue`) work in exhaustive Kotlin `when` expressions with no
  `else` branch.
- **Idiomatic cleanup and keyless loopback:** `LlmProvider`, `ProviderCredential`, and `ChunkStream` implement
  `AutoCloseable` and work with `.use { ... }`. The collections of `LlmRequest` and `ModelSpec` are non-null, so pass
  `emptyList()` or use the builder instead of `null`. A collection marked `@Nullable`, such as
  `ModelInfo.inputModalities()`, is `null` when it is not set or not published. Use the 1-arg
  `LlmProviders.openaiCompatible(baseUrl)` overload for keyless loopback endpoints.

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

        val reply: LlmResponse = provider.dispatchStream(request).use { stream ->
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
    is LlmProviderError.RateLimited -> "rate limited ${err.reason()}: ${err.retryAfterSeconds() ?: 0}s"
    is LlmProviderError.Transient -> "transient ${err.status()}: ${err.detail()}"
    is LlmProviderError.UpstreamTimeout -> "timeout: ${err.phase()}"
    is LlmProviderError.Status -> "status ${err.status()}: ${err.message()}"
    is LlmProviderError.Parse -> "parse: ${err.detail()}"
    is LlmProviderError.Http -> "http: ${err.detail()}"
    is LlmProviderError.Internal -> "internal: ${err.detail()}"
}
```

Output recorded against the local loopback test server (`tck/server`) on JDK 25 without `org.jspecify:jspecify` on the
compile or runtime classpath:

```text
Alive
assembled=Alive route=direct
```

## Next

- [Names across languages](names.md) maps the main Java types, packages, and methods across all five implementations.
- [Getting started](getting-started.md) lists installation commands for every language.
- [Secrets](secrets.md#java-optional-off-heap-storage) covers opt-in `SecretStorage.SAFE_BUFFERS` setup on JDK 25+.

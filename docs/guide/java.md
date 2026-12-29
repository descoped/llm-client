---
title: Java and Kotlin
description: >-
  Java 25 JPMS and Kotlin JVM 25 idioms with runnable examples for providers, requests, tools, reasoning, structured
  output, streaming, errors, retries, limiters, cancellation, and observers.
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
`LATEST_VERSION` with the latest release on Maven Central.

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

Development `-SNAPSHOT` builds of `llm-client` and `llm-client-otel` from `main` are also published to
`https://maven.descoped.io/`, both at the current `-SNAPSHOT` version from `java/pom.xml`:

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

The library requires `tools.jackson.core:jackson-databind` 3.x at runtime, a transitive Maven dependency, and does not
expose Jackson types in its public API. Secret bytes are stored in private heap `byte[]` buffers by default, requiring
no optional dependencies or JVM flags. For opt-in off-heap guarded memory via optional `io.descoped.safe:safe-buffers`
(`requires static io.descoped.safe;`), see [Java optional off-heap storage](secrets.md#java-optional-off-heap-storage).

Every exported package carries optional JSpecify `@NullMarked` / `@Nullable` annotations (`requires static
org.jspecify;`, zero runtime dependency) for static null checkers and Kotlin JVM 25 callers; see
[Kotlin compatibility](#kotlin-compatibility) for a complete example.

## Provider lifecycle

See [Providers](providers.md), [Credentials](credentials.md), and [Secrets](secrets.md) for provider kinds, credential
compatibility, and secret handling rules.

`Provider` and `ProviderCredential` implement `AutoCloseable`. Static factories on `LlmProviders` (`openai`, `gemini`,
`geminiVertex`, `anthropic`, `openrouter`, `openaiCompatible`, `azureOpenai`, and `systemOne`) accept either `String` or
`char[]` secrets. Every `char[]` overload wipes the caller array in place with `'\0'` before returning, including on
error. The provider exposes its [call interfaces](providers.md) as `Optional` accessors. `provider.chat()` returns an
`Optional<Chat>`, present for every built-in adapter except `system_one`. `Chat` declares `dispatch`, `dispatchStream`,
`capabilities()` and `minOutputTokens()`.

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
    Chat chat = provider.chat().orElseThrow();
    var reply = chat.dispatch(request);
    System.out.println(reply.text());
}
```

For explicit profiles and transport settings, build a `ProviderProfile` and a `ClientOptions` separately and pass them
to `LlmProviders.create(...)`. Close the credential immediately after construction; the provider retains an independent
copy of the secret bytes.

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

Provider provider;
try (var cred = ProviderCredential.apiKey(keyChars)) {
    provider = LlmProviders.create(profile, cred, options);
}
try (provider) {
    System.out.println("provider=" + provider.name()
            + " auth=" + provider.authMode().wireValue());
}
```

The connect timeout includes the tunnel of a proxy for every call except `listModels`. If a proxy never opens the
tunnel, `listModels` ends at `unaryDeadline`.

## Requests and responses

See [Requests](requests.md), [Responses](responses.md), and [Structured output](structured-output.md) for request
fields, response projections, and strict JSON rules.

Build immutable `LlmRequest` records with `LlmRequest.builder(model, messages, maxTokens)`. Every operation has two
overloads: one accepts a `CancellationToken` as its last argument, and one omits it and uses `CancellationToken.none()`.
`LlmResponse` exposes `text()`, `thinking()`, `toolUses()`, `parseJson()`, and `toAssistantMessage()`.

`toJson()` serializes a request, a response, a chunk, a `ModelSpec` or a `ModelInfo` to its
[JSON form](responses.md#json-form) as a `JsonValue.JsonObject`, and the static `fromJson` deserializes it.
`JsonCodec.stringify` and `JsonCodec.parse` convert between that object and JSON text.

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

var reply = chat.dispatch(request);
var parsed = reply.parseJson().asObject().orElseThrow();
System.out.println("text=" + reply.text());
System.out.println("answer=" + parsed.getLong("answer").orElseThrow());

Message replayTurn = reply.toAssistantMessage();
System.out.println("assistantRole=" + replayTurn.role()
        + " blocks=" + replayTurn.content().size());
```

Output recorded against a `ReplayProvider`:

```text
text={"ok":true,"answer":42}
answer=42
assistantRole=ASSISTANT blocks=1
```

## Tool use

See [Tool use](tool-use.md) for tool choice, tool-loop mechanics, and preflight validation.

`ToolDefinition` is a record of `name`, `description`, and `inputSchema` (a `JsonValue`); the three-argument constructor
leaves `strict` and `deferLoading` unset. `ToolChoice` is sealed: `ToolChoice.AUTO`, `NONE`, `REQUIRED`, and
`ToolChoice.tool(name)`. `reply.toolUses()` returns `ContentBlock.ToolUse` records. Respond to each call with
`ContentBlock.toolResult(call, output)` or `ContentBlock.toolError(call, error)` and pass them to
`Message.toolResults(...)`. Use `ContentBlock.toolResult(id, output, media)` for results containing images or documents.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.json.JsonCodec;
import java.util.ArrayList;
import java.util.List;

var weather = new ToolDefinition(
        "get_weather",
        "Return current weather for a city.",
        JsonCodec.parse("""
                {
                  "type": "object",
                  "additionalProperties": false,
                  "required": ["city"],
                  "properties": { "city": { "type": "string" } }
                }
                """));

var messages = new ArrayList<>(List.of(Message.user("What is the weather in Oslo?")));
try (var provider = LlmProviders.openai(
        System.getenv("OPENAI_API_KEY"), System.getenv("OPENAI_BASE_URL"), ClientOptions.DEFAULTS)) {
    var chat = provider.chat().orElseThrow();
    for (int round = 0; round < 5; round++) {
        var request = LlmRequest.builder("gpt-6-luna", messages, 128)
                .tools(List.of(weather))
                .toolChoice(ToolChoice.AUTO)
                .build();
        var reply = chat.dispatch(request);
        if (reply.toolUses().isEmpty()) {
            System.out.println(reply.text());
            break;
        }
        messages.add(reply.toAssistantMessage());
        var results = new ArrayList<ContentBlock.ToolResult>();
        for (var call : reply.toolUses()) {
            System.out.println("tool_call=" + call.name() + " id=" + call.id()
                    + " input=" + JsonCodec.stringify(call.input()));
            String city = call.input().getString("city").orElseThrow();
            results.add(ContentBlock.toolResult(call, city + ": 14 C, clear"));
        }
        messages.add(Message.toolResults(results));
    }
}
```

Output recorded against the local loopback test server (`tck/server`), with `OPENAI_BASE_URL` set to the session URL.

```text
tool_call=get_weather id=call_oslo_1 input={"city":"Oslo"}
Oslo is currently 14 C and clear.
```

## Provider tools

See [Provider tools](provider-tools.md) for tool behaviour, provider support, and options.

`ProviderTool` is sealed, with a static factory per tool kind: `webSearch()`, `webFetch()`, `codeExecution()`,
`fileSearch(stores)`, `mcp(servers)`, and `toolSearch()`. Configure options with immutable `with*` methods such as
`withMaxUses`, `withAllowedDomains`, `withUserLocation(new UserLocation(city, region, country, timezone))`,
`withTimeRange(new TimeRange(start, end))`, and `codeExecution().withContainer(reply.containerId())`.
`FileSearch.withFilter` accepts a `String` for `gemini` and a `JsonValue.JsonObject` for `openai`. Configure MCP servers
via `new McpServer(name, url)` with `withAllowedTools`, `withAuthorization(ProviderCredential.oauthBearer(token))`, and
`withDeferLoading`; mark deferred function tools with `tool.withDeferLoading(true)`. Pass the list to
`providerTools(...)` on the request builder.

```java
import io.descoped.llm.client.*;
import java.util.List;

var search = ProviderTool.webSearch()
        .withMaxUses(2)
        .withAllowedDomains(List.of("rust-lang.org"))
        .withUserLocation(new UserLocation("Oslo", null, "NO", null));
var request = LlmRequest.builder(
                "claude-haiku-5-5",
                List.of(Message.user("What is the newest stable version of Rust? One sentence.")),
                1024)
        .providerTools(List.of(search))
        .build();

try (var provider = LlmProviders.anthropic(
        System.getenv("ANTHROPIC_API_KEY"), System.getenv("ANTHROPIC_BASE_URL"), ClientOptions.DEFAULTS)) {
    var reply = provider.chat().orElseThrow().dispatch(request);
    System.out.println(reply.text());
    for (ContentBlock block : reply.content()) {
        switch (block) {
            case ContentBlock.Text(var _, var citations, var _, var _) ->
                    citations.forEach(source -> System.out.println("source: " + source.url()));
            case ContentBlock.ProviderTool(var _, var data) ->
                    System.out.println("tool: " + data.getString("type").orElseThrow());
            case ContentBlock.Media _, ContentBlock.ToolUse _, ContentBlock.ToolResult _,
                    ContentBlock.Thinking _, ContentBlock.RedactedThinking _ -> {}
        }
    }
    if (reply.usage() != null) {
        System.out.println("searches=" + reply.usage().webSearchRequests());
    }
}
```

Output recorded against the local loopback test server (`tck/server`) using a scripted Anthropic response.

```text
The newest stable release is Rust 1.100.1.
tool: server_tool_use
tool: web_search_tool_result
source: https://blog.rust-lang.org/2026/11/27/Rust-1.100.1/
searches=1
```

Resume a paused turn (`FinishReason.Paused`) by appending `reply.toAssistantMessage()` and re-dispatching the request.

## Computer use

See [Computer use](computer-use.md) for environments, provider action schemas, and result payloads.

Enable computer use via `computerUse(new ComputerUse(ComputerEnvironment.BROWSER))` on the request builder, or
`new ComputerUse(environment, excludedActions)` to exclude specific actions. Computer actions arrive in
`reply.toolUses()`, distinguished from custom function calls by `call.toolset()`. Return results with
`ContentBlock.toolResult(call.id(), "", List.of(screenshot))`; the four-argument overload accepts a
`JsonValue.JsonObject` for provider-specific fields such as safety acknowledgements.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.json.JsonCodec;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/** Execute the requested action here, then return a screenshot of the result. */
static ContentBlock.Image perform(ContentBlock.ToolUse call) throws IOException {
    System.out.println(call.toolset() + " " + call.name() + ": " + JsonCodec.stringify(call.input()));
    String png = Base64.getEncoder().encodeToString(Files.readAllBytes(Path.of("screen.png")));
    return ContentBlock.image(MediaSource.base64("image/png", png));
}

void main() throws IOException {
    var messages = new ArrayList<>(List.of(Message.user("Take a screenshot and name the color of the button.")));
    try (var provider = LlmProviders.anthropic(
            System.getenv("ANTHROPIC_API_KEY"), System.getenv("ANTHROPIC_BASE_URL"), ClientOptions.DEFAULTS)) {
        var chat = provider.chat().orElseThrow();
        for (int round = 0; round < 10; round++) {
            var request = LlmRequest.builder("claude-haiku-5-5", messages, 2048)
                    .computerUse(new ComputerUse(ComputerEnvironment.DESKTOP))
                    .build();
            var reply = chat.dispatch(request);
            if (reply.toolUses().isEmpty()) {
                System.out.println(reply.text());
                break;
            }
            messages.add(reply.toAssistantMessage());
            var results = new ArrayList<ContentBlock.ToolResult>();
            for (var call : reply.toolUses()) {
                results.add(ContentBlock.toolResult(call.id(), "", List.of(perform(call))));
            }
            messages.add(Message.toolResults(results));
        }
    }
}
```

Output recorded against the local loopback test server (`tck/server`) using scripted Anthropic responses.

```text
computer screenshot: {}
The button is green.
```

## Reasoning

See [Reasoning](reasoning.md) for provider effort mappings and thinking-block replay rules.

Set reasoning effort on the request builder with `reasoning(ReasoningEffort.MEDIUM)` (`ReasoningEffort` ranges from
`NONE` to `MAX`). Responses contain `ContentBlock.Thinking(text, signature, encrypted, provider)` and
`ContentBlock.RedactedThinking(data)` blocks; `reply.thinking()` concatenates the thinking text. Replay
`reply.toAssistantMessage()` in subsequent turns to preserve opaque signatures. For `openai_compatible` servers that
accept replayed reasoning fields, set `reasoningField(ReasoningField.REASONING_CONTENT)`, `REASONING` or `CONTENT` on
`ProviderProfileParams.builder(...)` and construct the provider with `LlmProviders.create`.

```java
import io.descoped.llm.client.*;
import java.util.ArrayList;
import java.util.List;

var messages = new ArrayList<>(List.of(Message.user("Which prime follows 17?")));
try (var provider = LlmProviders.anthropic(
        System.getenv("ANTHROPIC_API_KEY"), System.getenv("ANTHROPIC_BASE_URL"), ClientOptions.DEFAULTS)) {
    var chat = provider.chat().orElseThrow();
    var first = chat.dispatch(LlmRequest.builder("claude-opus-4-8", messages, 1024)
            .reasoning(ReasoningEffort.MEDIUM)
            .build());
    for (ContentBlock block : first.content()) {
        switch (block) {
            case ContentBlock.Thinking(var text, var signature, var _, var _) ->
                    System.out.println("thinking: " + text + " (signed: " + (signature != null) + ")");
            case ContentBlock.RedactedThinking _ -> System.out.println("thinking: redacted");
            case ContentBlock.Text(var text, var _, var _, var _) -> System.out.println("answer: " + text);
            case ContentBlock.Media _, ContentBlock.ToolUse _, ContentBlock.ToolResult _,
                    ContentBlock.ProviderTool _ -> {}
        }
    }

    messages.add(first.toAssistantMessage());
    messages.add(Message.user("And the next one?"));
    var second = chat.dispatch(LlmRequest.builder("claude-opus-4-8", messages, 1024)
            .reasoning(ReasoningEffort.MEDIUM)
            .build());
    System.out.println("follow-up: " + second.text());
}
```

Output recorded against the local loopback test server (`tck/server`) using scripted Anthropic responses.

```text
thinking: Check 18 (even), then 19 (prime). (signed: true)
answer: 19
follow-up: 23
```

## Structured output

See [Structured output](structured-output.md) for the cross-provider schema dialect, strict parsing, and tool coercion.

[Requests and responses](#requests-and-responses) demonstrates `ResponseFormat.jsonSchema(name, schema)` and
`reply.parseJson()`. Schema helpers live in `io.descoped.llm.client.schema`. `SchemaValidator.validateDialect(schema)`
returns an `Optional<DialectViolation>` (`path()`, `reason()`), empty when valid, without throwing.
`ToolCoercion.coerceViaToolUse(name, description, schema)` returns a `CoercedTool` (`tool()`, `toolChoice()`), and
`ToolCoercion.extractCoercedResponse(reply, name)` extracts the tool arguments as a `JsonValue.JsonObject` or throws
`CoercionException`, whose sealed `error()` is `NoToolUseBlock`, `ToolNameMismatch(expected, found)`, or
`MalformedOutput`.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.error.*;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.schema.*;
import java.util.List;

var schema = JsonCodec.parse("""
        {
          "type": "object",
          "additionalProperties": false,
          "required": ["city", "temp_c"],
          "properties": {
            "city": { "type": "string" },
            "temp_c": { "type": "integer", "minimum": -90 }
          }
        }
        """);
SchemaValidator.validateDialect(schema)
        .ifPresent(v -> System.out.println("outside the dialect: " + v.path() + " " + v.reason()));

var coerced = ToolCoercion.coerceViaToolUse("weather", "Report the weather.", schema);
var request = LlmRequest.builder("gpt-6-luna", List.of(Message.user("Report the Oslo temperature.")), 128)
        .tools(List.of(coerced.tool()))
        .toolChoice(coerced.toolChoice())
        .build();
try (var provider = LlmProviders.openai(
        System.getenv("OPENAI_API_KEY"), System.getenv("OPENAI_BASE_URL"), ClientOptions.DEFAULTS)) {
    var data = ToolCoercion.extractCoercedResponse(provider.chat().orElseThrow().dispatch(request), "weather");
    System.out.println(JsonCodec.stringify(data));
} catch (CoercionException e) {
    System.out.println(switch (e.error()) {
        case CoercionError.NoToolUseBlock _ -> "no tool call in the answer";
        case CoercionError.ToolNameMismatch(var expected, var found) -> found + " called, not " + expected;
        case CoercionError.MalformedOutput _ -> "the provider says that the output is malformed";
    });
}
```

Output recorded against the local loopback test server (`tck/server`) using a scripted OpenAI response.

```text
outside the dialect: /properties/temp_c keyword 'minimum' is not allowed here in cross-provider dialect
{"city":"Oslo","temp_c":12}
```

## Embeddings

See [Embeddings](embeddings.md) for request fields, long inputs, and vector comparison.

`embedder()` returns `Optional<Embedder>`, empty if the provider does not support embeddings. Each embedding vector is a
`float[]`.

```java
import io.descoped.llm.client.*;
import java.util.List;

try (Provider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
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

See [Transcription](transcription.md) for request fields, supported media types, and provider options.

`transcriber()` returns `Optional<Transcriber>`, empty if the provider does not support speech-to-text.

```java
import io.descoped.llm.client.*;
import java.nio.file.*;
import java.util.*;

try (Provider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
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

See [Images](images.md) for request parameters, provider options, image editing, and refusals.

`imageGenerator()` returns `Optional<ImageGenerator>`, empty if the provider does not support image generation.

```java
import io.descoped.llm.client.*;
import java.nio.file.*;

try (Provider provider = LlmProviders.openai(System.getenv("OPENAI_API_KEY"))) {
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

## Text-to-speech

See [Text-to-speech](speech.md) for request fields, provider options, and audio output formats.

`speechGenerator()` returns `Optional<SpeechGenerator>`, empty if the provider does not support text-to-speech.

```java
import io.descoped.llm.client.*;
import java.nio.file.*;

try (Provider provider = LlmProviders.gemini(System.getenv("GEMINI_API_KEY"))) {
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

`generateSpeechStream` streams synthesized audio incrementally as a `SpeechStream` of `SpeechChunk.Audio` and
`SpeechChunk.End` chunks. Closing the stream cancels the in-flight request.

```java
import io.descoped.llm.client.*;
import java.io.ByteArrayOutputStream;
import java.nio.file.*;

try (Provider provider = LlmProviders.gemini(System.getenv("GEMINI_API_KEY"))) {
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

## Decisions

See [Decisions](decisions.md) for question kinds, answers, preflight validation, and errors.

`decider()` returns `Optional<Decider>`, empty for every provider kind except `system_one`, `openrouter`, and `openai`.
`LlmProviders.systemOne(baseUrl, options)` builds a provider for a keyless local server. `DecisionState`, `Question`,
and `Answer` are sealed interfaces implemented by records; match them with an exhaustive `switch`. An answer field that
the provider omits is `null`.

```java
import io.descoped.llm.client.*;
import java.util.List;

try (Provider provider = LlmProviders.systemOne("http://localhost:11434", null)) {
    Decider decider = provider.decider().orElseThrow();
    DecisionRequest request = new DecisionRequest(
            "hf.co/ggml-org/Laya-GGUF:latest",
            DecisionState.text("My parcel arrived with the screen cracked. I need a replacement before Friday."),
            List.of(
                    Question.yesNo("complaint", "The customer is complaining."),
                    Question.choice(
                            "team", "Which team should handle this ticket?", "billing", "shipping", "returns")));
    for (Answer answer : decider.decide(request).answers()) {
        switch (answer) {
            case Answer.YesNo yes -> System.out.println(yes.id() + ": yes " + yes.probability());
            case Answer.Choice choice -> System.out.println(choice.id() + ": " + choice.choice());
            case Answer.Score score -> System.out.println(score.id() + ": " + score.score());
            case Answer.Refused refused -> System.out.println(refused.id() + ": refused");
        }
    }
}
```

Output from a local Ollama server:

```text
complaint: yes 0.583586157210414
team: shipping
```

## Streaming

See [Streaming](streaming.md) for chunk kinds and unary parity rules.

Streaming types live in `io.descoped.llm.client.streaming`. Wrap `dispatchStream` in `try-with-resources` and call
`stream.collect(chunk -> ...)` to process chunks as they arrive and receive the assembled `LlmResponse`.

```java
import io.descoped.llm.client.streaming.*;

try (var stream = chat.dispatchStream(request)) {
    var reply = stream.collect(chunk -> {
        if (chunk instanceof StreamingChunk.TextDelta(var delta, var _)) {
            System.out.print(delta);
        }
    });
    System.out.println();
    System.out.println("assembled=" + reply.text());
    if (reply.usage() != null) {
        System.out.println("out=" + reply.usage().outputTokens());
    }
}
```

Output recorded against the local loopback test server (`tck/server`).

```text
PONG
assembled=PONG
out=2
```

When consuming chunks manually with `stream.next()`, push each chunk into a `StreamAggregator` and finish with
`finalizeResponse()`. The method is not named `finalize()` because that name collides with `Object.finalize()`.

```java
import java.util.Optional;

var aggregator = new StreamAggregator();
try (var stream = chat.dispatchStream(request)) {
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
every variant. `status()` of `Status` and `Transient` is a nullable `Integer`, `null` when the provider reports no
status.

```java
import io.descoped.llm.client.error.*;

try {
    chat.dispatch(request);
} catch (LlmProviderException e) {
    String summary = switch (e.error()) {
        case LlmProviderError.Cancelled _ -> "cancelled";
        case LlmProviderError.Configuration(var msg) -> "configuration: " + msg;
        case LlmProviderError.CapabilityUnsupported(var cap) -> "unsupported: " + cap;
        case LlmProviderError.ContextExceeded(var model) -> "context exceeded: " + model;
        case LlmProviderError.Filtered(var reason) -> "filtered: " + reason;
        case LlmProviderError.RateLimited(var reason, var after, var text) ->
                "rate limited " + reason + ", retry after " + after + ": " + text;
        case LlmProviderError.Transient(var status, var detail) ->
                "transient " + (status == null ? "without a status" : status) + ": " + detail;
        case LlmProviderError.UpstreamTimeout(var phase) -> "timeout: " + phase;
        case LlmProviderError.Status(var status, var msg) ->
                "status " + (status == null ? "unknown" : status) + ": " + msg;
        case LlmProviderError.Parse(var detail) -> "parse: " + detail;
        case LlmProviderError.Http(var detail) -> "http: " + detail;
        case LlmProviderError.Internal(var detail) -> "internal: " + detail;
    };
    System.out.println(summary);
}
```

## Retries and limiters

See [Retry policies](retries-and-timeouts.md#retry-policies) and [Limiters](limiters.md) for policy behaviour and
admission control.

Retry policies live in `io.descoped.llm.client.egress` and limiters in `io.descoped.llm.client.limiter`. Attach them via
`retryPolicy(...)` and `limiter(...)` on `ClientOptions.builder()`. The default policy is `new RateLimitRetry()`;
`new RateLimitRetry(params)` and `new ResilientRetry(params, maxElapsed, budget)` accept `RetryParams` from
`RetryParams.builder()` or `RetryParams.DEFAULTS`, while `NoRetry.INSTANCE` disables retries. Durations use
`java.time.Duration`. `params()` returns the configured parameters; `ResilientRetry` also exposes `maxElapsed()` and
`budget()`. `AimdLimiter` (`new AimdLimiter()` or `new AimdLimiter(params)` with `AimdParams.builder()`) is thread-safe
and shareable across providers; `acquire` blocks the calling thread while the attempt is queued. Implement a custom
policy via `RetryPolicy.decide` (and optional `onSuccess`, which defaults to a no-op), or a custom limiter via `Limiter`
and `Permit`.

```java
import io.descoped.llm.client.*;
import io.descoped.llm.client.egress.*;
import io.descoped.llm.client.limiter.*;
import io.descoped.llm.client.observer.Operation;
import java.time.Duration;
import java.util.List;

var aimd = new AimdLimiter();
var options = ClientOptions.builder()
        .retryPolicy(new ResilientRetry(
                RetryParams.builder().maxRetries(3).backoffBase(Duration.ofMillis(250)).build(),
                Duration.ofSeconds(20),
                RetryBudgetParams.DEFAULTS))
        .limiter(aimd)
        .build();

var request = LlmRequest.builder("gpt-6.2-sol", List.of(Message.user("Ping")), 32).build();
try (var provider = LlmProviders.openai(
        System.getenv("OPENAI_API_KEY"), System.getenv("OPENAI_BASE_URL"), options)) {
    System.out.println("text=" + provider.chat().orElseThrow().dispatch(request).text());
}
var key = new CallInfo(Operation.DISPATCH, "openai", ProviderKind.OPENAI, "gpt-6.2-sol");
System.out.println(aimd.snapshot(key));
```

Output recorded against the local loopback test server (`tck/server`) with scenario
`wire/openai-responses/retry-429-then-ok` (`429` with `Retry-After: 0`, then `200`). `ResilientRetry` retries the `429`,
and `AimdLimiter` reduces the key's concurrency limit from `64` to `32`:

```text
text=Pong
AimdSnapshot[limit=32.0, inFlight=0, waiting=0, pausedUntilMs=null]
```

## Cancellation

See [Cancellation](cancellation.md) for cancellation semantics across connect, stream, and retry sleep phases.

Create a token with `CancellationToken.create()` and pass it as the last argument of any operation.

`CancellationToken.isCancelled()` also checks `Thread.currentThread().isInterrupted()`. Interrupting a thread inside
HTTP I/O, stream reads, or retry sleep restores the interrupt flag and throws `LlmProviderException` carrying
`LlmProviderError.Cancelled`.

```java
var cancel = CancellationToken.create();
cancel.cancel();
try {
    chat.dispatch(request, cancel);
} catch (LlmProviderException e) {
    System.out.println("token cancel -> " + e.error().kind());
}

Thread.currentThread().interrupt();
try {
    chat.dispatch(request);
} catch (LlmProviderException e) {
    boolean interrupted = Thread.interrupted();
    System.out.println("thread interrupt -> " + e.error().kind()
            + " flag=" + interrupted);
}
```

Output from both cancellation paths:

```text
token cancel -> cancelled
thread interrupt -> cancelled flag=true
```

## Certificates and trace context

See [Trust anchors and mutual TLS](providers.md#certificates-of-one-provider) and
[Trace context propagation](observer.md#trace-context-propagation) for validation rules and header semantics.

`ClientIdentity.of` accepts the PEM private key as a `String` or as a `char[]`, which it wipes, and an optional
`SecretStorage`. `traceContext` is a `TraceContextSource`, invoked once per HTTP attempt on the calling thread. It
returns a `TraceContext`, or `null` to send no trace headers.

```java
import io.descoped.llm.client.*;
import java.util.function.Supplier;

static Provider gateway(
        String apiKey, String ca, String chain, char[] key, Supplier<String> traceparent) {
    try (ClientIdentity identity = ClientIdentity.of(chain, key)) {
        ClientOptions options = ClientOptions.builder()
                .trustAnchorsPem(ca)
                .clientIdentity(identity)
                .traceContext(() -> new TraceContext(traceparent.get()))
                .build();
        return LlmProviders.openaiCompatible("https://gateway.example", apiKey, options);
    }
}
```

A provider with `trustAnchorsPem` uses a dedicated `SSLContext`, so it does not present a client certificate configured
through the JVM property `javax.net.ssl.keyStore`. Set `clientIdentity` instead.

## Observer and cassettes

See [Observer](observer.md) and [Cassettes](cassettes.md) for event schemas, fault containment, and JCS request digests.

Implement `LlmObserver` (`io.descoped.llm.client.observer`), where both `onAttemptEnd` and `onCallEnd` default to
no-ops, and attach it with `ClientOptions.builder().observer(...)`. Both `AttemptEndEvent` and `CallEndEvent` provide
`toJson()` for canonical snake_case serialization through `JsonCodec.stringify(...)`.

Wrap a live provider in a `RecordingProvider` (`io.descoped.llm.client.cassette`), which records the successful unary
`dispatch` calls of its chat. Export them with `toCassette(scenario)`, and replay them offline through the chat of
`ReplayProvider.fromCassette(kind, cassette)`.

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
    recorder.chat().orElseThrow().dispatch(request);
    cassette = recorder.toCassette("java-guide-demo");
}

String serialized = JsonCodec.stringifyPretty(cassette.toJson());
LlmCassette loaded = LlmCassette.fromJson(JsonCodec.parse(serialized));
try (var replayer = ReplayProvider.fromCassette(ProviderKind.OPENAI, loaded)) {
    System.out.println("replayed=" + replayer.chat().orElseThrow().dispatch(request).text());
}
```

Output recorded against the local loopback test server (`tck/server`).

```text
attempt={"call_id":1,"operation":"dispatch","provider":"openai","provider_kind":"openai","model":"gpt-6-luna","attempt":1,"http_status":200,"duration_ms":21,"safe_headers":{}}
call={"call_id":1,"operation":"dispatch","provider":"openai","provider_kind":"openai","model":"gpt-6-luna","outcome":"ok","duration_ms":115,"attempts":1,"usage":{"input_tokens":3,"output_tokens":2}}
replayed=PONG
```

## OpenTelemetry

`io.descoped.llm:llm-client-otel` is an optional artifact providing `OpenTelemetryObserver`, which emits OpenTelemetry
spans and metrics for every call; see [Observer](observer.md#opentelemetry). It depends only on the OpenTelemetry API,
leaving SDK and exporter configuration to the application. Without a configured SDK, the observer is a no-op.

```xml
<dependency>
    <groupId>io.descoped.llm</groupId>
    <artifactId>llm-client-otel</artifactId>
    <version>LATEST_VERSION</version>
</dependency>
```

Require `io.descoped.llm.client.otel` in `module-info.java` (it transitively requires `io.descoped.llm.client` and
`io.opentelemetry.api`). Construct one observer from your application's `OpenTelemetry` instance and share it across
providers:

```java
var observer = new OpenTelemetryObserver(openTelemetry);
var options = ClientOptions.builder().observer(observer).build();
```

See the [artifact README](../../otel/java/README.md) for a complete example configured via environment variables, and
the [cross-language OpenTelemetry contract](../../otel/README.md) for all span, metric, and attribute names.

## Kotlin compatibility

Kotlin callers targeting JVM 25 (Kotlin 2.3+ with `jvmToolchain(25)` or `-jvm-target 25`) can use
`io.descoped.llm:llm-client` directly with no wrapper dependency:

- **JSpecify nullability:** Every exported package carries `@NullMarked` with `@Nullable` on nullable parameters, return
  types, and record components (`org.jspecify:jspecify` is optional at compile time and not required at runtime). The
  Kotlin compiler reads those annotations from the class files, so `reply.text()` is `String` while
  `reply.upstreamRoute()` and `err.retryAfterSeconds()` are nullable (`UpstreamRoute?`, `Long?`).
- **Exhaustive `when`:** Java sealed interfaces (`LlmProviderError`, `StreamingChunk`, `ContentBlock`, `MediaSource`,
  `FinishReason`, `ToolChoice`, `ResponseFormat`, `JsonValue`) support exhaustive Kotlin `when` expressions without an
  `else` branch.
- **Resource management and keyless loopback:** `Provider`, `ProviderCredential`, and `ChunkStream` implement
  `AutoCloseable` and support `.use { ... }`. Collection fields on `LlmRequest` and `ModelSpec` are non-null; pass
  `emptyList()` or use the builder instead of `null`. Collections annotated `@Nullable`, such as
  `ModelInfo.inputModalities()`, are `null` when omitted or unpublished. Use the single-argument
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

        val chat = provider.chat().orElseThrow()
        val reply: LlmResponse = chat.dispatchStream(request).use { stream ->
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
    is LlmProviderError.RateLimited -> "rate limited ${err.reason()}: ${err.providerMessage()}"
    is LlmProviderError.Transient -> "transient ${err.status() ?: "without a status"}: ${err.detail()}"
    is LlmProviderError.UpstreamTimeout -> "timeout: ${err.phase()}"
    is LlmProviderError.Status -> "status ${err.status() ?: "unknown"}: ${err.message()}"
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

- [Names across languages](names.md) maps Java types, packages, and methods to Rust, TypeScript, Python, and Go.
- [Getting started](getting-started.md) lists installation commands for every language.
- [Secrets](secrets.md#java-optional-off-heap-storage) covers opt-in `SecretStorage.SAFE_BUFFERS` setup on JDK 25+.

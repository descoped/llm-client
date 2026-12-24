import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.DecisionRequest;
import io.descoped.llm.client.EmbeddingRequest;
import io.descoped.llm.client.ImageRequest;
import io.descoped.llm.client.LlmProviders;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.ProviderCredential;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.ProviderProfileParams;
import io.descoped.llm.client.ReasoningField;
import io.descoped.llm.client.SpeechRequest;
import io.descoped.llm.client.TranscriptionRequest;
import io.descoped.llm.client.egress.NoRetry;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.json.JsonValue.JsonObject;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.LlmObserver;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.function.Function;

/** The comparison's client in Java. README.md says what every client does. */
final class Client {
    private Client() {}

    /** What one case reports besides its result. */
    private record Seen(List<Object> chunks, List<Object> events) implements LlmObserver {
        @Override
        public void onAttemptEnd(AttemptEndEvent event) {
            events.add(event.toJson());
        }

        @Override
        public void onCallEnd(CallEndEvent event) {
            events.add(event.toJson());
        }
    }

    private static <T> T decoded(Function<JsonValue, T> fromJson, JsonValue request) {
        try {
            return fromJson.apply(request);
        } catch (IllegalArgumentException e) {
            throw new LlmProviderError.Configuration(String.valueOf(e.getMessage())).toException();
        }
    }

    private static Object call(Provider provider, String operation, JsonValue request, Seen seen) {
        var cancel = CancellationToken.none();
        return switch (operation) {
            case "unary" -> {
                var chat = decoded(LlmRequest::fromJson, request);
                yield provider.chat().orElseThrow().dispatch(chat, cancel).toJson();
            }
            case "stream" -> {
                var chat = decoded(LlmRequest::fromJson, request);
                try (var stream = provider.chat().orElseThrow().dispatchStream(chat, cancel)) {
                    yield stream.collect(chunk -> seen.chunks().add(chunk.toJson())).toJson();
                }
            }
            case "embed" -> {
                var texts = decoded(EmbeddingRequest::fromJson, request);
                yield provider.embedder().orElseThrow().embed(texts, cancel).toJson();
            }
            case "decide" -> {
                var question = decoded(DecisionRequest::fromJson, request);
                yield provider.decider().orElseThrow().decide(question, cancel).toJson();
            }
            case "transcribe" -> {
                var audio = decoded(TranscriptionRequest::fromJson, request);
                yield provider.transcriber().orElseThrow().transcribe(audio, cancel).toJson();
            }
            case "generate_image" -> {
                var image = decoded(ImageRequest::fromJson, request);
                yield provider.imageGenerator().orElseThrow().generateImage(image, cancel).toJson();
            }
            case "generate_speech" -> {
                var speech = decoded(SpeechRequest::fromJson, request);
                yield provider.speechGenerator().orElseThrow().generateSpeech(speech, cancel).toJson();
            }
            case "generate_speech_stream" -> {
                var speech = decoded(SpeechRequest::fromJson, request);
                var generator = provider.speechGenerator().orElseThrow();
                try (var stream = generator.generateSpeechStream(speech, cancel)) {
                    for (var chunk = stream.next(); chunk.isPresent(); chunk = stream.next()) {
                        seen.chunks().add(chunk.get().toJson());
                    }
                }
                yield null;
            }
            case "list_models" -> provider.listModels(cancel).stream().map(ModelInfo::toJson).toList();
            default -> throw new IllegalStateException("unknown operation " + operation);
        };
    }

    private static JsonValue run(JsonObject item, String url) {
        var seen = new Seen(new ArrayList<>(), new ArrayList<>());
        var report = new LinkedHashMap<String, Object>();
        String id = item.getString("id").orElseThrow();
        report.put("id", id);
        try {
            var profile = item.getObject("profile").orElseThrow();
            var params =
                    ProviderProfileParams.builder(
                                    profile.getString("id").orElseThrow(),
                                    ProviderKind.fromWireValue(profile.getString("kind").orElseThrow()))
                            .baseUrl(url + "/" + id + profile.getString("base_url_suffix").orElse(""))
                            .apiVersion(profile.getString("api_version").orElse(null))
                            .deployment(profile.getString("deployment").orElse(null))
                            .reasoningField(
                                    profile.getString("reasoning_field")
                                            .map(ReasoningField::fromWireValue)
                                            .orElse(null))
                            .build();
            var credential = item.getString("key").map(ProviderCredential::apiKey).orElse(null);
            var options = ClientOptions.builder().retryPolicy(NoRetry.INSTANCE).observer(seen).build();
            try (var provider = LlmProviders.create(ProviderProfile.of(params), credential, options)) {
                String operation = item.getString("operation").orElseThrow();
                report.put("result", call(provider, operation, item.get("request"), seen));
            }
        } catch (LlmProviderException e) {
            report.put("error", e.error().toJson());
        } catch (RuntimeException | Error e) {
            report.put("crash", e + " at " + e.getStackTrace()[0]);
        }
        report.put("chunks", seen.chunks());
        report.put("events", seen.events());
        return JsonValue.fromJava(report);
    }

    public static void main(String[] args) throws Exception {
        var out = new PrintStream(System.out, false, StandardCharsets.UTF_8);
        try (var cases = Files.lines(Path.of(args[1]))) {
            cases.forEach(line -> out.println(JsonCodec.stringify(run((JsonObject) JsonCodec.parse(line), args[0]))));
        }
        out.flush();
    }
}

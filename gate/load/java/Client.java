import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.LlmProviders;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.egress.NoRetry;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.Executors;
import java.util.stream.Collectors;

/** The load check's client in Java. README.md says what every client does. */
final class Client {
    private static final LlmRequest REQUEST = LlmRequest.builder("m", List.of(Message.user("a")), 16).build();

    private Client() {}

    private static String call(Provider provider, String scenario) {
        var chat = provider.chat().orElseThrow();
        var cancel = CancellationToken.create();
        if (List.of("unary", "sequential", "refused").contains(scenario)) {
            chat.dispatch(REQUEST, cancel);
            return "ok";
        }
        try (var stream = chat.dispatchStream(REQUEST, cancel)) {
            if (scenario.equals("stream")) {
                stream.collect(chunk -> {});
                return "ok";
            }
            for (var chunk = stream.next(); chunk.isPresent(); chunk = stream.next()) {
                if (!(chunk.get() instanceof StreamingChunk.TextDelta)) {
                    continue;
                }
                if (scenario.equals("close")) {
                    return "closed";
                }
                if (scenario.equals("cancel")) {
                    cancel.cancel();
                }
            }
            return "ok";
        }
    }

    private static String outcome(Provider provider, String scenario) {
        try {
            return call(provider, scenario);
        } catch (LlmProviderException e) {
            return e.error().kind();
        } catch (RuntimeException | Error e) {
            return e.toString();
        }
    }

    private static Map<String, Integer> run(Provider provider, String scenario, int calls) {
        var outcomes = new ConcurrentSkipListMap<String, Integer>();
        Runnable one = () -> outcomes.merge(outcome(provider, scenario), 1, Integer::sum);
        one.run();
        if (scenario.equals("sequential")) {
            for (int i = 1; i < calls; i++) {
                one.run();
            }
            return outcomes;
        }
        try (var threads = Executors.newVirtualThreadPerTaskExecutor()) {
            for (int i = 1; i < calls; i++) {
                threads.submit(one);
            }
        }
        return outcomes;
    }

    private static String quote(String text) {
        return '"' + text.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ") + '"';
    }

    public static void main(String[] args) throws Exception {
        var authority = Files.readString(Path.of(args[1]));
        var providers = new ArrayList<Provider>();
        for (var item : List.of(args).subList(2, args.length)) {
            var parts = item.split(":");
            var options = ClientOptions.builder()
                    .trustAnchorsPem(authority)
                    .retryPolicy(NoRetry.INSTANCE)
                    .build();
            var provider = LlmProviders.openaiCompatible(args[0] + "/java/" + parts[0], options);
            providers.add(provider);
            var outcomes = run(provider, parts[0], Integer.parseInt(parts[1])).entrySet().stream()
                    .map(e -> quote(e.getKey()) + ": " + e.getValue())
                    .collect(Collectors.joining(", ", "{", "}"));
            System.out.println("{\"scenario\": " + quote(parts[0]) + ", \"outcomes\": " + outcomes + "}");
        }
        System.out.println("done");
        System.in.readAllBytes();
        providers.forEach(Provider::close);
    }
}

package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.streaming.ChunkStream;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * spec §2.5, step 12: {@code provider_options} that cannot be merged into the body are refused
 * pre-flight, before any attempt is admitted. A limiter that would refuse is never asked, on every
 * kind, an MCP server's token in the request included.
 */
class ProviderOptionsPreflightTest {

    private static final String CLOSED = "http://127.0.0.1:1";

    @Test
    void aCollidingOptionIsRefusedBeforeAdmissionOnEveryKind() {
        AtomicInteger acquired = new AtomicInteger();
        Limiter refusing =
                (_, _) -> {
                    acquired.incrementAndGet();
                    throw new LlmProviderError.RateLimited(RateLimitReason.LIMITER, null)
                            .toException();
                };
        ClientOptions options = ClientOptions.builder().limiter(refusing).build();
        record Kind(String name, String field, Function<ClientOptions, Provider> make) {}
        List<Kind> kinds =
                List.of(
                        new Kind("openai", "model", o -> LlmProviders.openai("sk-test", CLOSED, o)),
                        new Kind(
                                "anthropic",
                                "model",
                                o -> LlmProviders.anthropic("sk-ant-test", CLOSED, o)),
                        new Kind("gemini", "contents", o -> LlmProviders.gemini("key", CLOSED, o)),
                        new Kind(
                                "openai_compatible",
                                "model",
                                o -> LlmProviders.openaiCompatible(CLOSED, o)));
        for (Kind kind : kinds) {
            for (boolean mcp : List.of(false, true)) {
                if (mcp && kind.name().equals("openai_compatible")) {
                    continue; // It has no MCP tool.
                }
                String label = kind.name() + (mcp ? " with an MCP server" : "");
                try (ProviderCredential mcpToken = ProviderCredential.oauthBearer("mcp-token");
                        Provider provider = kind.make().apply(options)) {
                    LlmRequest request = collidingRequest(kind.field(), mcp ? mcpToken : null);
                    acquired.set(0);
                    assertInstanceOf(
                            LlmProviderError.Configuration.class,
                            errorOf(() -> provider.chat().orElseThrow().dispatch(request)),
                            label);
                    assertInstanceOf(
                            LlmProviderError.Configuration.class,
                            errorOf(
                                    () -> {
                                        try (ChunkStream stream =
                                                provider.chat().orElseThrow().dispatchStream(request)) {
                                            stream.next();
                                        }
                                    }),
                            label + ", streamed");
                    assertEquals(0, acquired.get(), label);
                }
            }
        }
    }

    private static LlmRequest collidingRequest(
            String field, @Nullable ProviderCredential mcpToken) {
        LlmRequest.Builder builder =
                LlmRequest.builder("m", List.of(Message.user("hi")), 16)
                        .providerOptions(
                                JsonValue.objectBuilder().put(field, "taken").build());
        if (mcpToken != null) {
            McpServer server =
                    new McpServer("docs", "https://mcp.example.com/mcp", mcpToken, null, null);
            builder.providerTools(List.of(new ProviderTool.Mcp(List.of(server))));
        }
        return builder.build();
    }

    private static LlmProviderError errorOf(org.junit.jupiter.api.function.Executable call) {
        return assertThrows(LlmProviderException.class, call).error();
    }
}

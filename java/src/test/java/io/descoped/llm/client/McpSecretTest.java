package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.LlmObserver;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * An MCP server's {@code authorization} is a secret inside a request ({@code spec/v0.3.md} §1.6,
 * §2.4): it prints redacted, the JSON form leaves it out, and so the {@code request_digest} does
 * not hold it. The TCK pins the same in {@code
 * vectors/cassette/jcs-mcp-request-with-authorization} and {@code
 * wire/preflight/err-mcp-authorization-closed}.
 */
final class McpSecretTest {
    private static final String TOKEN = "mcp-secret-token-0451";

    private static LlmRequest request(@Nullable ProviderCredential token) {
        McpServer server = new McpServer("docs", "https://mcp.example.com/mcp");
        if (token != null) {
            server = server.withAuthorization(token);
        }
        return LlmRequest.builder("claude-haiku-5-5", List.of(Message.user("Hi")), 64)
                .providerTools(List.of(ProviderTool.mcp(List.of(server))))
                .build();
    }

    @Test
    void formattingShowsTheTokenRedacted() {
        try (ProviderCredential token = ProviderCredential.oauthBearer(TOKEN)) {
            LlmRequest request = request(token);
            for (String shown :
                    List.of(
                            request.toString(),
                            request.providerTools().toString(),
                            ((ProviderTool.Mcp) request.providerTools().getFirst())
                                    .servers()
                                    .getFirst()
                                    .toString())) {
                assertFalse(shown.contains(TOKEN), shown);
                assertTrue(shown.contains("<redacted:oauth_bearer>"), shown);
            }
        }
    }

    @Test
    void jsonFormLeavesTheTokenOut() {
        try (ProviderCredential token = ProviderCredential.oauthBearer(TOKEN)) {
            String json = JsonCodec.stringify(request(token).toJson());
            assertFalse(json.contains(TOKEN), json);
            assertFalse(json.contains("authorization"), json);
        }
    }

    @Test
    void digestIsTheSameWithAndWithoutAToken() {
        try (ProviderCredential token = ProviderCredential.oauthBearer(TOKEN)) {
            assertEquals(
                    JcsCanonicalizer.requestDigest(request(null)),
                    JcsCanonicalizer.requestDigest(request(token)));
            assertEquals(request(null).toJson(), request(token).toJson());
        }
    }

    @Test
    void deferLoadingIsPartOfEqualityAndFormatting() {
        McpServer plain = new McpServer("docs", "https://mcp.example.com/mcp");
        McpServer deferred = plain.withDeferLoading(true);
        assertNotEquals(plain, deferred);
        assertEquals(deferred, McpServer.fromJson(deferred.toJson()));
        assertEquals(deferred.hashCode(), McpServer.fromJson(deferred.toJson()).hashCode());
        assertTrue(deferred.toString().contains("deferLoading=true"), deferred.toString());
        try (ProviderCredential token = ProviderCredential.oauthBearer(TOKEN)) {
            McpServer withToken = deferred.withAuthorization(token);
            assertEquals(Boolean.TRUE, withToken.deferLoading());
            assertEquals(Boolean.TRUE, withToken.withAllowedTools(List.of("a")).deferLoading());
        }
    }

    @Test
    void closedAuthorizationIsRefusedBeforeAnyCall() {
        AtomicInteger attempts = new AtomicInteger();
        LlmObserver observer =
                new LlmObserver() {
                    @Override
                    public void onAttemptEnd(AttemptEndEvent event) {
                        attempts.incrementAndGet();
                    }
                };
        LlmRequest request;
        try (ProviderCredential token = ProviderCredential.oauthBearer(TOKEN)) {
            request = request(token);
        }
        // A port nothing listens on: a call that went out would fail as transport, not
        // configuration.
        try (Provider provider =
                LlmProviders.anthropic(
                        "sk-ant-test",
                        "http://127.0.0.1:9",
                        ClientOptions.builder().observer(observer).build())) {
            CancellationToken none = CancellationToken.none();
            Chat chat = provider.chat().orElseThrow();
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(request, none));
            assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
            assertFalse(ex.getMessage().contains(TOKEN));
        }
        assertEquals(0, attempts.get());
    }
}

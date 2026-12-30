package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * The URL of an MCP server ({@code spec/v0.3.md} §2.5, step 9): {@code https://} in any ASCII
 * case and a host, with no whitespace or control character. A Java string compares cases in
 * Unicode, so a scheme that only folds to {@code https} outside ASCII is checked here.
 */
final class McpPreflightTest {

    private static LlmProviderError dispatch(String url) {
        LlmRequest request =
                LlmRequest.builder("claude-haiku-5-5", List.of(Message.user("Hi")), 64)
                        .providerTools(
                                List.of(ProviderTool.mcp(List.of(new McpServer("docs", url)))))
                        .build();
        // A port nothing listens on: a request that passes pre-flight fails on the network.
        try (Provider provider =
                LlmProviders.anthropic("sk-ant-test", "http://127.0.0.1:9", null)) {
            CancellationToken none = CancellationToken.none();
            Chat chat = provider.chat().orElseThrow();
            return assertThrows(LlmProviderException.class, () -> chat.dispatch(request, none))
                    .error();
        }
    }

    @Test
    void refusesAUrlThatIsNotHttpsWithAHost() {
        for (String url :
                List.of(
                        "http://mcp.example.com/mcp",
                        "ftp://mcp.example.com",
                        "mcp.example.com/mcp",
                        "https://",
                        "https:///mcp",
                        "https://?q=1",
                        "https://#top",
                        "https://mcp.example.com/a b",
                        "https://mcp.example.com\u00a0/mcp",
                        "https://mcp.example.com/\u0007",
                        "\u0068ttp\u017f://mcp.example.com/mcp",
                        "https\u212a://mcp.example.com/mcp")) {
            assertInstanceOf(LlmProviderError.Configuration.class, dispatch(url), url);
        }
    }

    @Test
    void takesHttpsInAnyAsciiCase() {
        for (String url : List.of("HTTPS://mcp.example.com/mcp", "hTTpS://h", "https://h?q#f")) {
            assertFalse(dispatch(url) instanceof LlmProviderError.Configuration, url);
        }
    }
}

package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.McpServer;
import io.descoped.llm.client.ProviderCredential;
import io.descoped.llm.client.error.LlmProviderError;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * Reads the token of an MCP server's {@code authorization} for the request body ({@code
 * spec/v0.1.md} §7). The credential keeps its bytes behind its own package, so {@link McpServer}
 * installs the reader when its class is initialized, which is before any server exists.
 */
public final class McpTokens {
    private static final AtomicReference<@Nullable Function<ProviderCredential, String>> READER =
            new AtomicReference<>();

    private McpTokens() {}

    /**
     * Installs the reader; only the first install counts.
     *
     * @param reader reads the token of an {@code oauth_bearer} credential
     */
    public static void install(Function<ProviderCredential, String> reader) {
        READER.compareAndSet(null, Objects.requireNonNull(reader, "reader"));
    }

    /** The token of the server's {@code authorization}, which pre-flight has checked. */
    static @Nullable String token(McpServer server) {
        ProviderCredential credential = server.authorization();
        if (credential == null) {
            return null;
        }
        Function<ProviderCredential, String> reader = READER.get();
        if (reader == null) {
            throw new LlmProviderError.Internal("the MCP token reader is not installed")
                    .toException();
        }
        return reader.apply(credential);
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.adapters.McpTokens;
import io.descoped.llm.client.json.JsonValue;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * One remote MCP server the provider reaches over HTTPS ({@code spec/v0.1.md} §2.4), an entry of
 * {@link ProviderTool.Mcp}.
 *
 * <p>{@code authorization} is a secret (§1.6): {@link #toString()} shows it as {@code
 * <redacted:oauth_bearer>}, and it is never part of the JSON form, so the {@code request_digest}
 * and a cassette do not hold it and {@link #fromJson} refuses the key. The credential stays the
 * caller's: the provider reads it when it writes the request, and a closed one is refused
 * pre-flight. Two servers that differ only in their token are equal, as their digests are.
 *
 * @param name the caller's name for the server, unique in the request
 * @param url the server's absolute {@code https://} URL
 * @param authorization the OAuth access token the server takes, of kind {@code oauth_bearer}
 * @param allowedTools the only tools of the server the model may call; all when {@code null}
 * @param deferLoading {@code true} keeps the server's tools out of the model's context until a
 *     {@link ProviderTool.ToolSearch} finds them; the wire carries it only when {@code true}
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record McpServer(
        String name,
        String url,
        @Nullable ProviderCredential authorization,
        @Nullable List<String> allowedTools,
        @Nullable Boolean deferLoading) {

    private static final Set<String> KNOWN_FIELDS =
            Set.of("name", "url", "allowed_tools", "defer_loading");

    static {
        McpTokens.install(McpServer::token);
    }

    /** Compact constructor checking the required fields and copying the list defensively. */
    public McpServer {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(url, "url");
        allowedTools = allowedTools == null ? null : List.copyOf(allowedTools);
    }

    /**
     * A server without a token, whose tools the model may all call.
     *
     * @param name the caller's name for the server
     * @param url the server's absolute {@code https://} URL
     */
    public McpServer(String name, String url) {
        this(name, url, null, null, null);
    }

    /**
     * A server with a token and a set of allowed tools, loaded at once.
     *
     * @param name the caller's name for the server, unique in the request
     * @param url the server's absolute {@code https://} URL
     * @param authorization the OAuth access token the server takes, of kind {@code oauth_bearer}
     * @param allowedTools the only tools of the server the model may call; all when {@code null}
     */
    public McpServer(
            String name,
            String url,
            @Nullable ProviderCredential authorization,
            @Nullable List<String> allowedTools) {
        this(name, url, authorization, allowedTools, null);
    }

    /**
     * Returns a copy with {@link #authorization()} set. The credential stays the caller's.
     *
     * @param authorization the OAuth access token the server takes, of kind {@code oauth_bearer}
     * @return copy
     */
    public McpServer withAuthorization(ProviderCredential authorization) {
        return new McpServer(name, url, authorization, allowedTools, deferLoading);
    }

    /**
     * Returns a copy with {@link #allowedTools()} set.
     *
     * @param allowedTools the only tools of the server the model may call
     * @return copy
     */
    public McpServer withAllowedTools(List<String> allowedTools) {
        return new McpServer(name, url, authorization, allowedTools, deferLoading);
    }

    /**
     * Returns a copy with {@link #deferLoading()} set.
     *
     * @param deferLoading {@code true} keeps the server's tools out of the model's context until a
     *     {@link ProviderTool.ToolSearch} finds them
     * @return copy
     */
    public McpServer withDeferLoading(boolean deferLoading) {
        return new McpServer(name, url, authorization, allowedTools, deferLoading);
    }

    /**
     * Serializes this server to JSON, without {@code authorization}, which is a secret.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder().put("name", name).put("url", url);
        if (allowedTools != null) {
            b.put("allowed_tools", JsonValue.fromJava(allowedTools));
        }
        if (deferLoading != null) {
            b.put("defer_loading", deferLoading);
        }
        return b.build();
    }

    /**
     * Strictly parses a {@link McpServer} from JSON, refusing unknown fields and {@code
     * authorization}, which the JSON form never holds.
     *
     * @param value JSON object
     * @return server
     */
    public static McpServer fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "McpServer", KNOWN_FIELDS);
        return new McpServer(
                fields.string("name"),
                fields.string("url"),
                null,
                fields.optionalStrings("allowed_tools"),
                fields.optionalBoolean("defer_loading"));
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof McpServer that
                && name.equals(that.name)
                && url.equals(that.url)
                && Objects.equals(allowedTools, that.allowedTools)
                && Objects.equals(deferLoading, that.deferLoading)
                && (authorization == null) == (that.authorization == null);
    }

    @Override
    public int hashCode() {
        return Objects.hash(name, url, allowedTools, deferLoading, authorization == null);
    }

    @Override
    public String toString() {
        return "McpServer[name="
                + name
                + ", url="
                + url
                + ", authorization="
                + (authorization == null ? "null" : authorization.redactedString())
                + ", allowedTools="
                + allowedTools
                + ", deferLoading="
                + deferLoading
                + "]";
    }

    /** The token of an {@code oauth_bearer} credential, for the request body the adapter writes. */
    private static String token(ProviderCredential credential) {
        if (!(credential instanceof ProviderCredential.OauthBearer bearer)) {
            throw new LlmProviderError.Configuration(
                            "an MCP server's authorization must be an oauth_bearer credential")
                    .toException();
        }
        try {
            return bearer.withSecretBytes(bytes -> new String(bytes, StandardCharsets.UTF_8));
        } catch (IllegalStateException ex) {
            throw new LlmProviderError.Configuration(
                            "an MCP server's authorization has been closed")
                    .toException();
        }
    }
}

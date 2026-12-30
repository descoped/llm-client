package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * A tool the provider runs itself ({@code spec/v0.3.md} §2.4), closed. A provider refuses an option
 * it has no field for before anything is sent. Give allowed or blocked domains, not both.
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public sealed interface ProviderTool
        permits ProviderTool.WebTool,
                ProviderTool.CodeExecution,
                ProviderTool.FileSearch,
                ProviderTool.Mcp,
                ProviderTool.ToolSearch {

    /**
     * Web search without options.
     *
     * @return web search tool
     */
    static WebSearch webSearch() {
        return new WebSearch(null, null, null, null, null);
    }

    /**
     * Web fetch without options.
     *
     * @return web fetch tool
     */
    static WebFetch webFetch() {
        return new WebFetch(null, null, null, null);
    }

    /**
     * Code execution in a new container.
     *
     * @return code execution tool
     */
    static CodeExecution codeExecution() {
        return new CodeExecution(null);
    }

    /**
     * File search without options.
     *
     * @param stores the provider's ids or names of the places that hold the files
     * @return file search tool
     */
    static FileSearch fileSearch(List<String> stores) {
        return new FileSearch(stores, null, null);
    }

    /**
     * Remote MCP servers whose tools the provider lists and calls itself.
     *
     * @param servers the servers, each with a name unique in the request
     * @return MCP tool
     */
    static Mcp mcp(List<McpServer> servers) {
        return new Mcp(servers);
    }

    /**
     * A search of the deferred tools and MCP servers ({@link ToolDefinition#deferLoading()}, {@link
     * McpServer#deferLoading()}), which loads the ones the model needs.
     *
     * @return tool search tool
     */
    static ToolSearch toolSearch() {
        return new ToolSearch();
    }

    /**
     * Returns the capability a provider must have for this tool.
     *
     * @return capability
     */
    default ChatCapability capability() {
        return switch (this) {
            case WebSearch _ -> ChatCapability.WEB_SEARCH;
            case WebFetch _ -> ChatCapability.WEB_FETCH;
            case CodeExecution _ -> ChatCapability.CODE_EXECUTION;
            case FileSearch _ -> ChatCapability.FILE_SEARCH;
            case Mcp _ -> ChatCapability.MCP;
            case ToolSearch _ -> ChatCapability.TOOL_SEARCH;
        };
    }

    /**
     * Serializes this tool to JSON (omitting absent options).
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder().put("kind", capability().wireValue());
        if (this instanceof WebTool web) {
            putWebLimits(b, web);
        }
        switch (this) {
            case WebSearch(_, _, _, var userLocation, var timeRange) -> {
                if (userLocation != null) {
                    b.put("user_location", userLocation.toJson());
                }
                if (timeRange != null) {
                    b.put("time_range", timeRange.toJson());
                }
            }
            case WebFetch(_, _, _, var maxContentTokens) when maxContentTokens != null ->
                    b.put("max_content_tokens", maxContentTokens.longValue());
            case CodeExecution(var container) when container != null -> b.put("container", container);
            case FileSearch(var stores, var maxResults, var filter) -> {
                b.put("stores", JsonValue.fromJava(stores));
                if (maxResults != null) {
                    b.put("max_results", maxResults.longValue());
                }
                if (filter != null) {
                    b.put("filter", filter);
                }
            }
            case Mcp(var servers) ->
                    b.put(
                            "servers",
                            JsonValue.array(
                                    servers.stream()
                                            .<JsonValue>map(McpServer::toJson)
                                            .toList()));
            case WebFetch _ -> {
                // No content limit: the kind and the web limits are all of it.
            }
            case CodeExecution _ -> {
                // No container: the kind is all of it.
            }
            case ToolSearch _ -> {
                // A tool search has no option: the kind is all of it.
            }
        }
        return b.build();
    }

    /** The limits that a web search and a web fetch share, without those that are not set. */
    private static void putWebLimits(JsonValue.JsonObject.Builder b, WebTool web) {
        Integer uses = web.maxUses();
        if (uses != null) {
            b.put(SharedKeys.MAX_USES, uses.longValue());
        }
        List<String> allowed = web.allowedDomains();
        if (allowed != null) {
            b.put(SharedKeys.ALLOWED_DOMAINS, JsonValue.fromJava(allowed));
        }
        List<String> blocked = web.blockedDomains();
        if (blocked != null) {
            b.put(SharedKeys.BLOCKED_DOMAINS, JsonValue.fromJava(blocked));
        }
    }

    /**
     * Strictly parses a {@link ProviderTool} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return provider tool
     */
    static ProviderTool fromJson(JsonValue value) {
        String kind = value.asObject().flatMap(o -> o.getString("kind")).orElse("");
        return switch (kind) {
            case "web_search" -> {
                JsonFields fields =
                        JsonFields.of(
                                value,
                                "ProviderTool.web_search",
                                Set.of(
                                        "kind",
                                        SharedKeys.MAX_USES,
                                        SharedKeys.ALLOWED_DOMAINS,
                                        SharedKeys.BLOCKED_DOMAINS,
                                        "user_location",
                                        "time_range"));
                JsonValue location = fields.object().get("user_location");
                JsonValue timeRange = fields.object().get("time_range");
                yield new WebSearch(
                        fields.optionalInt(SharedKeys.MAX_USES),
                        fields.optionalStrings(SharedKeys.ALLOWED_DOMAINS),
                        fields.optionalStrings(SharedKeys.BLOCKED_DOMAINS),
                        location == null || location.isNull()
                                ? null
                                : UserLocation.fromJson(location),
                        timeRange == null || timeRange.isNull()
                                ? null
                                : TimeRange.fromJson(timeRange));
            }
            case "web_fetch" -> {
                JsonFields fields =
                        JsonFields.of(
                                value,
                                "ProviderTool.web_fetch",
                                Set.of(
                                        "kind",
                                        SharedKeys.MAX_USES,
                                        SharedKeys.ALLOWED_DOMAINS,
                                        SharedKeys.BLOCKED_DOMAINS,
                                        "max_content_tokens"));
                yield new WebFetch(
                        fields.optionalInt(SharedKeys.MAX_USES),
                        fields.optionalStrings(SharedKeys.ALLOWED_DOMAINS),
                        fields.optionalStrings(SharedKeys.BLOCKED_DOMAINS),
                        fields.optionalInt("max_content_tokens"));
            }
            case "code_execution" ->
                    new CodeExecution(
                            JsonFields.of(
                                            value,
                                            "ProviderTool.code_execution",
                                            Set.of("kind", "container"))
                                    .optionalString("container"));
            case "file_search" -> {
                JsonFields fields =
                        JsonFields.of(
                                value,
                                "ProviderTool.file_search",
                                Set.of("kind", "stores", "max_results", "filter"));
                List<String> stores = fields.optionalStrings("stores");
                if (stores == null) {
                    throw new LlmProviderError.Configuration(
                                    "ProviderTool.file_search.stores is required")
                            .toException();
                }
                JsonValue filter = fields.object().get("filter");
                yield new FileSearch(
                        stores,
                        fields.optionalInt("max_results"),
                        filter == null || filter.isNull() ? null : filter);
            }
            case "mcp" -> {
                JsonFields fields =
                        JsonFields.of(value, "ProviderTool.mcp", Set.of("kind", "servers"));
                List<McpServer> servers = fields.optionalList("servers", McpServer::fromJson);
                if (servers == null) {
                    throw new LlmProviderError.Configuration(
                                    "ProviderTool.mcp.servers is required")
                            .toException();
                }
                yield new Mcp(servers);
            }
            case "tool_search" -> {
                JsonFields.of(value, "ProviderTool.tool_search", Set.of("kind"));
                yield new ToolSearch();
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown ProviderTool kind '" + kind + "'")
                            .toException();
        };
    }

    /** A tool that reads the web: a search, or pages by their address. */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    sealed interface WebTool extends ProviderTool permits WebSearch, WebFetch {

        /**
         * Returns the most times the model may use the tool in one request.
         *
         * @return limit, or {@code null} for the provider's own
         */
        @Nullable Integer maxUses();

        /**
         * Returns the only domains the tool may read.
         *
         * @return domains, or {@code null} for no such limit
         */
        @Nullable List<String> allowedDomains();

        /**
         * Returns the domains the tool may not read.
         *
         * @return domains, or {@code null} for no such limit
         */
        @Nullable List<String> blockedDomains();
    }

    /**
     * The provider searches the web.
     *
     * @param maxUses most searches in one request
     * @param allowedDomains only domains to search
     * @param blockedDomains domains to leave out
     * @param userLocation place to search from
     * @param timeRange time the pages are from; only the Gemini API takes it
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record WebSearch(
            @Nullable Integer maxUses,
            @Nullable List<String> allowedDomains,
            @Nullable List<String> blockedDomains,
            @Nullable UserLocation userLocation,
            @Nullable TimeRange timeRange)
            implements WebTool {
        /** Compact constructor copying the lists defensively. */
        public WebSearch {
            allowedDomains = allowedDomains == null ? null : List.copyOf(allowedDomains);
            blockedDomains = blockedDomains == null ? null : List.copyOf(blockedDomains);
        }

        /**
         * Returns a copy with {@link #maxUses()} set.
         *
         * @param maxUses most searches in one request
         * @return copy
         */
        public WebSearch withMaxUses(int maxUses) {
            return new WebSearch(
                    maxUses, allowedDomains, blockedDomains, userLocation, timeRange);
        }

        /**
         * Returns a copy with {@link #allowedDomains()} set.
         *
         * @param allowedDomains only domains to search
         * @return copy
         */
        public WebSearch withAllowedDomains(List<String> allowedDomains) {
            return new WebSearch(
                    maxUses, allowedDomains, blockedDomains, userLocation, timeRange);
        }

        /**
         * Returns a copy with {@link #blockedDomains()} set.
         *
         * @param blockedDomains domains to leave out
         * @return copy
         */
        public WebSearch withBlockedDomains(List<String> blockedDomains) {
            return new WebSearch(
                    maxUses, allowedDomains, blockedDomains, userLocation, timeRange);
        }

        /**
         * Returns a copy with {@link #userLocation()} set.
         *
         * @param userLocation place to search from
         * @return copy
         */
        public WebSearch withUserLocation(UserLocation userLocation) {
            return new WebSearch(
                    maxUses, allowedDomains, blockedDomains, userLocation, timeRange);
        }

        /**
         * Returns a copy with {@link #timeRange()} set.
         *
         * @param timeRange time the pages are from
         * @return copy
         */
        public WebSearch withTimeRange(TimeRange timeRange) {
            return new WebSearch(
                    maxUses, allowedDomains, blockedDomains, userLocation, timeRange);
        }
    }

    /**
     * The provider reads pages by their address.
     *
     * @param maxUses most fetches in one request
     * @param allowedDomains only domains to read
     * @param blockedDomains domains not to read
     * @param maxContentTokens most tokens of a page the model gets to read
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record WebFetch(
            @Nullable Integer maxUses,
            @Nullable List<String> allowedDomains,
            @Nullable List<String> blockedDomains,
            @Nullable Integer maxContentTokens)
            implements WebTool {
        /** Compact constructor copying the lists defensively. */
        public WebFetch {
            allowedDomains = allowedDomains == null ? null : List.copyOf(allowedDomains);
            blockedDomains = blockedDomains == null ? null : List.copyOf(blockedDomains);
        }

        /**
         * Returns a copy with {@link #maxUses()} set.
         *
         * @param maxUses most fetches in one request
         * @return copy
         */
        public WebFetch withMaxUses(int maxUses) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }

        /**
         * Returns a copy with {@link #allowedDomains()} set.
         *
         * @param allowedDomains only domains to read
         * @return copy
         */
        public WebFetch withAllowedDomains(List<String> allowedDomains) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }

        /**
         * Returns a copy with {@link #blockedDomains()} set.
         *
         * @param blockedDomains domains not to read
         * @return copy
         */
        public WebFetch withBlockedDomains(List<String> blockedDomains) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }

        /**
         * Returns a copy with {@link #maxContentTokens()} set.
         *
         * @param maxContentTokens most tokens of a page the model gets to read
         * @return copy
         */
        public WebFetch withMaxContentTokens(int maxContentTokens) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }
    }

    /**
     * The provider runs code the model writes.
     *
     * @param container id of an earlier container, whose files are still there ({@link
     *     LlmResponse#containerId()}); {@code null} for a new one
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record CodeExecution(@Nullable String container) implements ProviderTool {

        /**
         * Returns a copy with {@link #container()} set.
         *
         * @param container id of an earlier container
         * @return copy
         */
        public CodeExecution withContainer(String container) {
            return new CodeExecution(container);
        }
    }

    /**
     * The provider searches files the caller has given it.
     *
     * @param stores the provider's ids or names of the places that hold the files
     * @param maxResults most results of one search
     * @param filter limits the files, in the provider's own form: a JSON object on {@code openai}, a
     *     string on {@code gemini}; anything else is refused
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record FileSearch(
            List<String> stores, @Nullable Integer maxResults, @Nullable JsonValue filter)
            implements ProviderTool {
        /** Compact constructor copying the list defensively and checking the form of the filter. */
        public FileSearch {
            stores = List.copyOf(stores);
            if (filter != null
                    && !(filter instanceof JsonValue.JsonString)
                    && !(filter instanceof JsonValue.JsonObject)) {
                throw new LlmProviderError.Configuration(
                                "ProviderTool.file_search.filter must be a string or an object")
                        .toException();
            }
        }

        /**
         * Returns a copy with {@link #maxResults()} set.
         *
         * @param maxResults most results of one search
         * @return copy
         */
        public FileSearch withMaxResults(int maxResults) {
            return new FileSearch(stores, maxResults, filter);
        }

        /**
         * Returns a copy with {@link #filter()} set to an expression, as {@code gemini} takes it.
         *
         * @param filter filter expression
         * @return copy
         */
        public FileSearch withFilter(String filter) {
            return new FileSearch(stores, maxResults, JsonValue.of(filter));
        }

        /**
         * Returns a copy with {@link #filter()} set to an object, as {@code openai} takes it.
         *
         * @param filter filter object
         * @return copy
         */
        public FileSearch withFilter(JsonValue.JsonObject filter) {
            return new FileSearch(stores, maxResults, filter);
        }
    }

    /**
     * The provider connects to remote MCP servers, lists their tools and calls them itself.
     *
     * @param servers the servers, each with a name unique in the request
     */
    record Mcp(List<McpServer> servers) implements ProviderTool {
        /** Compact constructor copying the list defensively. */
        public Mcp {
            servers = List.copyOf(servers);
        }
    }

    /**
     * The model searches the caller's deferred tools and MCP servers by what they do and loads the
     * ones it needs, so a request can offer many tools while only the ones found take room in the
     * context. It has no options.
     */
    record ToolSearch() implements ProviderTool {}
}

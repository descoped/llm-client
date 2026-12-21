package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ComputerUse;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.McpServer;
import io.descoped.llm.client.MediaSource;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Preflight;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderCapability;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.ProviderTool;
import io.descoped.llm.client.ReasoningEffort;
import io.descoped.llm.client.ResponseFormat;
import io.descoped.llm.client.Role;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.ToolChoice;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.net.URI;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import org.jspecify.annotations.Nullable;

/** Anthropic Messages API adapter ({@code /v1/messages}, {@code spec/v0.1.md} §7). */
public final class AnthropicProvider implements LlmProvider {
    /** Default Anthropic API base URL. */
    public static final String DEFAULT_BASE_URL = "https://api.anthropic.com";
    /** Normative {@code anthropic-version} header value. */
    public static final String ANTHROPIC_VERSION = "2023-06-01";
    /** Normative {@code anthropic-beta} header value for {@code oauth_bearer}. */
    public static final String ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20";
    /** The {@code anthropic-beta} of the MCP connector, sent when a request has MCP servers. */
    public static final String ANTHROPIC_MCP_BETA = "mcp-client-2026-11-21";

    private static final Set<ProviderCapability> DEFAULT_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ProviderCapability.BASIC_COMPLETION,
                            ProviderCapability.STREAMING,
                            ProviderCapability.TOOL_USE,
                            ProviderCapability.STRUCTURED_OUTPUTS,
                            ProviderCapability.MULTI_TURN_REASONING,
                            ProviderCapability.PROMPT_CACHING,
                            ProviderCapability.WEB_SEARCH,
                            ProviderCapability.WEB_FETCH,
                            ProviderCapability.CODE_EXECUTION,
                            ProviderCapability.MCP,
                            ProviderCapability.TOOL_SEARCH,
                            ProviderCapability.COMPUTER_USE));

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final boolean sendOauthBeta;
    private final HttpEgress egress;
    private final Set<ProviderCapability> capabilities;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    /**
     * Constructs an Anthropic Messages API adapter.
     *
     * @param profile validated Anthropic profile
     * @param authMode projected auth mode
     * @param authApplier scoped auth header applier
     * @param sendOauthBeta whether to emit the {@code anthropic-beta} OAuth header
     * @param options client options
     */
    public AnthropicProvider(
            ProviderProfile profile,
            ProviderAuthMode authMode,
            AdapterSupport.AuthHeaderApplier authApplier,
            boolean sendOauthBeta,
            ClientOptions options) {
        this.profile = Objects.requireNonNull(profile, "profile");
        this.authMode = Objects.requireNonNull(authMode, "authMode");
        this.authApplier = Objects.requireNonNull(authApplier, "authApplier");
        this.sendOauthBeta = sendOauthBeta;
        this.egress = new HttpEgress(Objects.requireNonNull(options, "options"), profile);
        this.capabilities =
                options.capabilitiesOverride() != null
                        ? options.capabilitiesOverride()
                        : DEFAULT_CAPABILITIES;
    }

    private URI endpointUri() {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1/messages");
    }

    private URI modelsUri(String afterId) {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        if (afterId == null) {
            return URI.create(base + "/v1/models?limit=1000");
        }
        return URI.create(
                base + "/v1/models?limit=1000&after_id=" + AdapterSupport.encodeQueryParam(afterId));
    }

    private void checkNotClosed() {
        if (closed.get()) {
            throw new LlmProviderError.Configuration("provider has been closed").toException();
        }
    }

    private HttpRequest buildGetRequest(URI uri) {
        HttpRequest.Builder rb =
                HttpEgress.newRequestBuilder(uri)
                        .header("anthropic-version", ANTHROPIC_VERSION)
                        .GET();
        authApplier.apply(rb);
        if (sendOauthBeta) {
            rb.header("anthropic-beta", ANTHROPIC_OAUTH_BETA);
        }
        return rb.build();
    }

    private HttpRequest buildHttpRequest(URI uri, byte[] payload, boolean stream, boolean mcp) {
        HttpRequest.Builder rb =
                HttpEgress.newRequestBuilder(uri)
                        .header("content-type", "application/json")
                        .header("anthropic-version", ANTHROPIC_VERSION)
                        .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
        authApplier.apply(rb);
        List<String> betas = new ArrayList<>(2);
        if (sendOauthBeta) {
            betas.add(ANTHROPIC_OAUTH_BETA);
        }
        if (mcp) {
            betas.add(ANTHROPIC_MCP_BETA);
        }
        if (!betas.isEmpty()) {
            rb.header("anthropic-beta", String.join(",", betas));
        }
        if (stream) {
            rb.header("accept", "text/event-stream");
        }
        return rb.build();
    }

    @Override
    public String name() {
        return profile.id();
    }

    @Override
    public ProviderKind kind() {
        return ProviderKind.ANTHROPIC;
    }

    @Override
    public ProviderAuthMode authMode() {
        return authMode;
    }

    @Override
    public Set<ProviderCapability> capabilities() {
        return capabilities;
    }

    @Override
    public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        Preflight.check(this, request, false, cancel);
        boolean mcp = hasMcp(request);

        String model = request.model();
        return egress.unary(
                cancel,
                HttpEgress.CallSpec.dispatch(model),
                // Built at each attempt, once it is admitted: an MCP server's token is read
                // then (spec §6.2.1).
                () ->
                        buildHttpRequest(
                                endpointUri(),
                                AdapterSupport.jsonBody(buildBody(request, false)),
                                false,
                                mcp),
                resp -> classifyError(resp, model),
                body -> {
                    JsonValue val;
                    try {
                        val = JsonCodec.parse(body);
                    } catch (IllegalArgumentException ex) {
                        throw new LlmProviderError.Parse(
                                        "invalid Anthropic JSON: " + ex.getMessage())
                                .toException();
                    }
                    return parseBody(val, model);
                },
                LlmResponse::usage);
    }

    @Override
    public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        Preflight.check(this, request, true, cancel);
        boolean mcp = hasMcp(request);

        HttpEgress.StreamHead head =
                egress.stream(
                        cancel,
                        HttpEgress.CallSpec.dispatchStream(request.model()),
                        // Built at each attempt, once it is admitted: an MCP server's token is
                        // read then (spec §6.2.1).
                        () ->
                                buildHttpRequest(
                                        endpointUri(),
                                        AdapterSupport.jsonBody(buildBody(request, true)),
                                        true,
                                        mcp),
                        resp -> classifyError(resp, request.model()));

        List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
        AnthropicStreamTranslator translator = new AnthropicStreamTranslator(request.model());
        return egress.openSseStream(head, initial, cancel, translator::translate);
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();

        List<ModelInfo> models = new ArrayList<>();
        Set<String> seenCursors = new HashSet<>();
        String afterId = null;
        HttpEgress.CallSpec call = HttpEgress.CallSpec.listModels();

        for (int page = 1; page <= LlmProvider.MAX_MODEL_LIST_PAGES; page++) {
            String cursor = afterId;
            JsonValue parsed =
                    egress.unary(
                            cancel,
                            call,
                            // Built at each attempt, once it is admitted (spec §6.2.1).
                            () -> buildGetRequest(modelsUri(cursor)),
                            resp -> classifyError(resp, ""),
                            body -> {
                                try {
                                    return JsonCodec.parse(body);
                                } catch (IllegalArgumentException ex) {
                                    throw new LlmProviderError.Parse(
                                                    "invalid Anthropic models JSON: "
                                                            + ex.getMessage())
                                            .toException();
                                }
                            },
                            _ -> null);
            JsonValue.JsonObject root =
                    parsed.asObject()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Anthropic models response must be a JSON object")
                                                    .toException());
            JsonValue.JsonArray items =
                    root.getArray("data")
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Anthropic models response missing 'data' array")
                                                    .toException());

            for (JsonValue item : items.elements()) {
                JsonValue.JsonObject obj =
                        item.asObject()
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Parse(
                                                                "Anthropic models entry must be an object")
                                                        .toException());
                String id =
                        obj.getString("id")
                                .filter(s -> !s.isEmpty())
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Parse(
                                                                "Anthropic models entry missing non-empty 'id'")
                                                        .toException());
                String displayName =
                        obj.getString("display_name").filter(s -> !s.isEmpty()).orElse(null);
                JsonValue.JsonObject capabilities =
                        obj.getObject("capabilities").orElse(JsonValue.JsonObject.EMPTY);
                JsonValue.JsonObject serverTools =
                        capabilities.getObject("server_tools").orElse(JsonValue.JsonObject.EMPTY);
                models.add(
                        new ModelInfo(
                                id,
                                displayName,
                                AdapterSupport.publishedLimit(obj, "max_input_tokens"),
                                AdapterSupport.publishedLimit(obj, "max_tokens"),
                                publishedInput(capabilities),
                                null,
                                publishedEfforts(capabilities),
                                null,
                                supported(capabilities, "structured_outputs").orElse(null),
                                supported(serverTools, "web_search").orElse(null),
                                supported(serverTools, "code_execution").orElse(null)));
            }

            boolean hasMore = root.getBoolean("has_more").orElse(false);
            if (!hasMore) {
                return List.copyOf(models);
            }

            String nextCursor =
                    root.getString("last_id")
                            .filter(s -> !s.isEmpty())
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Anthropic models response set has_more=true without non-empty last_id")
                                                    .toException());
            if (!AdapterSupport.isWellFormed(nextCursor)) {
                throw new LlmProviderError.Parse(
                                "Anthropic models list last_id cursor is not well-formed Unicode")
                        .toException();
            }
            if (!seenCursors.add(nextCursor)) {
                throw new LlmProviderError.Parse("Anthropic models list repeated last_id cursor")
                        .toException();
            }
            if (page >= LlmProvider.MAX_MODEL_LIST_PAGES) {
                throw new LlmProviderError.Parse(
                                "Anthropic models list exceeded maximum of "
                                        + LlmProvider.MAX_MODEL_LIST_PAGES
                                        + " pages")
                        .toException();
            }
            afterId = nextCursor;
        }

        throw new LlmProviderError.Parse(
                        "Anthropic models list exceeded maximum of "
                                + LlmProvider.MAX_MODEL_LIST_PAGES
                                + " pages")
                .toException();
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            try {
                egress.close();
            } finally {
                authApplier.close();
            }
        }
    }

    /** An image or a document as one block. */
    private static JsonValue mediaBlock(ContentBlock.Media media) {
        return switch (media) {
            case ContentBlock.Image(var source) ->
                    JsonValue.objectBuilder()
                            .put("type", "image")
                            .put("source", mediaSource(source))
                            .build();
            case ContentBlock.Document(var source, var filename) -> {
                JsonValue.JsonObject.Builder document =
                        JsonValue.objectBuilder()
                                .put("type", "document")
                                .put("source", mediaSource(source));
                if (filename != null) {
                    document.put("title", filename);
                }
                yield document.build();
            }
        };
    }

    private static JsonValue.JsonObject mediaSource(MediaSource source) {
        return switch (source) {
            case MediaSource.Base64(var mediaType, var data) ->
                    JsonValue.objectBuilder()
                            .put("type", "base64")
                            .put("media_type", mediaType)
                            .put("data", data)
                            .build();
            case MediaSource.Url(var url) ->
                    JsonValue.objectBuilder().put("type", "url").put("url", url).build();
        };
    }

    /** An answer with a provider tool can be the last message: Anthropic goes on with it (§7). */
    private static boolean continuesPausedAnswer(Message message) {
        return message.role() == Role.ASSISTANT
                && message.content().stream()
                        .anyMatch(
                                block ->
                                        block
                                                        instanceof
                                                        ContentBlock.ProviderTool(
                                                                var provider,
                                                                var data)
                                                && provider == ProviderKind.ANTHROPIC
                                                && isMessageBlock(data));
    }

    /** The {@code container} of an answer is no block of its message, so it is not sent back (§7). */
    private static boolean isMessageBlock(JsonValue.JsonObject data) {
        return !data.containsKey("container");
    }

    /** The container that ran code, which Anthropic names beside the blocks (spec §7). */
    private static Optional<JsonValue.JsonObject> containerData(JsonValue.JsonObject object) {
        return object.getObject("container")
                .map(container -> JsonValue.objectBuilder().put("container", container).build());
    }

    /** The citations Anthropic gave, which it wants back with their text. */
    private static List<JsonValue> wireCitations(List<Citation> citations) {
        return citations.stream()
                .filter(citation -> citation.encrypted() != null)
                .<JsonValue>map(
                        citation ->
                                JsonValue.objectBuilder()
                                        .put("type", "web_search_result_location")
                                        .put(
                                                "cited_text",
                                                citation.citedText() == null
                                                        ? ""
                                                        : citation.citedText())
                                        .put("url", citation.url())
                                        .put("title", citation.title())
                                        .put("encrypted_index", citation.encrypted())
                                        .build())
                .toList();
    }

    /** Whether the request has MCP servers, which take a beta header. */
    private static boolean hasMcp(LlmRequest request) {
        return request.providerTools().stream().anyMatch(ProviderTool.Mcp.class::isInstance);
    }

    /**
     * The entries of {@code tools} for one provider tool; a container and MCP servers go to the
     * top of the body.
     */
    private static List<JsonValue> wireProviderTool(
            ProviderTool tool, JsonValue.JsonObject.Builder body) {
        return switch (tool) {
            case ProviderTool.WebSearch search ->
                    List.of(webTool("web_search_20250305", "web_search", search));
            case ProviderTool.WebFetch fetch ->
                    List.of(webTool("web_fetch_20250910", "web_fetch", fetch));
            case ProviderTool.CodeExecution(var container) -> {
                if (container != null) {
                    body.put("container", container);
                }
                yield List.of(
                        JsonValue.objectBuilder()
                                .put("type", "code_execution_20250825")
                                .put("name", "code_execution")
                                .build());
            }
            // Refused pre-flight (spec §2.5 step 5): Anthropic has no such tool.
            case ProviderTool.FileSearch _ ->
                    throw new LlmProviderError.CapabilityUnsupported(ProviderCapability.FILE_SEARCH)
                            .toException();
            case ProviderTool.Mcp(var servers) -> mcpToolsets(servers, body);
            // The BM25 variant takes a query in words, as OpenAI's search does (spec §7).
            case ProviderTool.ToolSearch _ ->
                    List.of(
                            JsonValue.objectBuilder()
                                    .put("type", "tool_search_tool_bm25_20251119")
                                    .put("name", "tool_search_tool_bm25")
                                    .build());
        };
    }

    /** One {@code mcp_toolset} per server, and the servers in the top-level {@code mcp_servers}. */
    private static List<JsonValue> mcpToolsets(
            List<McpServer> servers, JsonValue.JsonObject.Builder body) {
        List<JsonValue> wireServers = new ArrayList<>(servers.size());
        List<JsonValue> toolsets = new ArrayList<>(servers.size());
        for (McpServer server : servers) {
            JsonValue.JsonObject.Builder wire =
                    JsonValue.objectBuilder()
                            .put("type", "url")
                            .put("url", server.url())
                            .put("name", server.name());
            String token = McpTokens.token(server);
            if (token != null) {
                wire.put("authorization_token", token);
            }
            wireServers.add(wire.build());
            JsonValue.JsonObject.Builder toolset =
                    JsonValue.objectBuilder()
                            .put("type", "mcp_toolset")
                            .put("mcp_server_name", server.name());
            List<String> allowed = server.allowedTools();
            JsonValue.JsonObject.Builder defaultConfig = JsonValue.objectBuilder();
            boolean hasDefaultConfig = false;
            if (allowed != null) {
                defaultConfig.put("enabled", false);
                hasDefaultConfig = true;
            }
            // The tools of `configs` take the default's `defer_loading` (spec §7).
            if (Boolean.TRUE.equals(server.deferLoading())) {
                defaultConfig.put("defer_loading", true);
                hasDefaultConfig = true;
            }
            if (hasDefaultConfig) {
                toolset.put("default_config", defaultConfig.build());
            }
            if (allowed != null) {
                JsonValue.JsonObject.Builder configs = JsonValue.objectBuilder();
                for (String name : allowed) {
                    configs.put(name, JsonValue.objectBuilder().put("enabled", true).build());
                }
                toolset.put("configs", configs.build());
            }
            toolsets.add(toolset.build());
        }
        body.put("mcp_servers", JsonValue.array(wireServers));
        return toolsets;
    }

    private static JsonValue.JsonObject webTool(
            String type, String name, ProviderTool.WebTool tool) {
        JsonValue.JsonObject.Builder wire =
                JsonValue.objectBuilder().put("type", type).put("name", name);
        return AdapterSupport.putOptions(wire, tool, "blocked_domains").build();
    }

    /** Adds a call's toolset as Anthropic's field; another provider's mark is left out. */
    private static JsonValue.JsonObject withToolset(
            JsonValue.JsonObject.Builder block, @Nullable String toolset) {
        if ("computer".equals(toolset) || "browser".equals(toolset)) {
            block.put("toolset_name", toolset);
        }
        return block.build();
    }

    private static JsonValue.JsonObject wireComputerUse(ComputerUse computerUse) {
        String type =
                switch (computerUse.environment()) {
                    case BROWSER -> "browser_toolset_20260801";
                    case DESKTOP -> "computer_toolset_20260801";
                    // Refused pre-flight (spec §2.5 step 12).
                    case MOBILE ->
                            throw new LlmProviderError.Configuration(
                                            "Anthropic's computer use has a desktop and a browser, no mobile")
                                    .toException();
                };
        JsonValue.JsonObject.Builder wire = JsonValue.objectBuilder().put("type", type);
        if (!computerUse.excludedActions().isEmpty()) {
            JsonValue.JsonObject.Builder configs = JsonValue.objectBuilder();
            for (String action : computerUse.excludedActions()) {
                configs.put(action, JsonValue.objectBuilder().put("enabled", false).build());
            }
            wire.put("configs", configs.build());
        }
        return wire.build();
    }

    private static JsonValue.JsonObject buildBody(LlmRequest request, boolean stream) {
        Optional<String> systemText = AdapterSupport.extractSingleSystemText(request.messages());
        List<Message> nonSystem = new ArrayList<>();
        for (Message m : request.messages()) {
            if (m.role() != Role.SYSTEM) {
                nonSystem.add(m);
            }
        }
        if (nonSystem.isEmpty()
                || !(nonSystem.getLast().role() == Role.USER
                        || continuesPausedAnswer(nonSystem.getLast()))) {
            throw new LlmProviderError.Internal(
                            "Anthropic conversation must end on a user turn or a paused answer")
                    .toException();
        }

        Map<String, String> toolsets = AdapterSupport.toolsetsById(request.messages());
        List<JsonValue> messages = new ArrayList<>(nonSystem.size());
        for (Message msg : nonSystem) {
            String role =
                    switch (msg.role()) {
                        case USER -> "user";
                        case ASSISTANT -> "assistant";
                        case SYSTEM -> throw new AssertionError("unreachable");
                    };
            List<JsonValue> blocks = new ArrayList<>();
            for (ContentBlock block : msg.content()) {
                switch (block) {
                    case ContentBlock.Text(var text, var citations) -> {
                        JsonValue.JsonObject.Builder wire =
                                JsonValue.objectBuilder().put("type", "text").put("text", text);
                        List<JsonValue> wireCitations = wireCitations(citations);
                        if (!wireCitations.isEmpty()) {
                            wire.put("citations", JsonValue.array(wireCitations));
                        }
                        blocks.add(wire.build());
                    }
                    case ContentBlock.ProviderTool(var provider, var data) -> {
                        if (provider == ProviderKind.ANTHROPIC && isMessageBlock(data)) {
                            blocks.add(data);
                        }
                    }
                    case ContentBlock.Media media -> blocks.add(mediaBlock(media));
                    case ContentBlock.ToolUse(
                                    var id, var name, var input, _, var toolset, _) ->
                            blocks.add(
                                    withToolset(
                                            JsonValue.objectBuilder()
                                                    .put("type", "tool_use")
                                                    .put("id", id)
                                                    .put("name", name)
                                                    .put("input", input),
                                            toolset));
                    case ContentBlock.ToolResult(
                                    var toolUseId, var output, var isError, var media, var data) -> {
                        List<JsonValue> besidesText = new ArrayList<>();
                        for (ContentBlock.Media item : media) {
                            besidesText.add(mediaBlock(item));
                        }
                        if (data != null) {
                            besidesText.add(data);
                        }
                        blocks.add(
                                withToolset(
                                        JsonValue.objectBuilder()
                                                .put("type", "tool_result")
                                                .put("tool_use_id", toolUseId)
                                                .put(
                                                        "content",
                                                        AdapterSupport.textAndMedia(
                                                                output, "text", besidesText))
                                                .put("is_error", isError),
                                        toolsets.get(toolUseId)));
                    }
                    case ContentBlock.Thinking(var text, var signature, _) -> {
                        if (signature == null || signature.isEmpty()) {
                            throw new LlmProviderError.Configuration(
                                            "replayed Anthropic thinking block requires a non-empty signature")
                                    .toException();
                        }
                        blocks.add(
                                JsonValue.objectBuilder()
                                        .put("type", "thinking")
                                        .put("thinking", text)
                                        .put("signature", signature)
                                        .build());
                    }
                    case ContentBlock.RedactedThinking(var data) ->
                            blocks.add(
                                    JsonValue.objectBuilder()
                                            .put("type", "redacted_thinking")
                                            .put("data", data)
                                            .build());
                }
            }
            messages.add(
                    JsonValue.objectBuilder()
                            .put("role", role)
                            .put("content", JsonValue.array(blocks))
                            .build());
        }

        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("max_tokens", request.maxTokens())
                        .put("messages", JsonValue.array(messages));

        systemText.ifPresent(sys -> body.put("system", sys));
        if (stream) {
            body.put("stream", true);
        }
        if (request.promptCaching()) {
            body.put("cache_control", JsonValue.objectBuilder().put("type", "ephemeral").build());
        }
        if (!request.tools().isEmpty()
                || !request.providerTools().isEmpty()
                || request.computerUse() != null) {
            List<JsonValue> tools = new ArrayList<>();
            for (ToolDefinition t : request.tools()) {
                JsonValue.JsonObject.Builder tool =
                        JsonValue.objectBuilder()
                                .put("name", t.name())
                                .put("description", t.description())
                                .put("input_schema", t.inputSchema());
                if (t.strict() != null) {
                    tool.put("strict", t.strict());
                }
                if (Boolean.TRUE.equals(t.deferLoading())) {
                    tool.put("defer_loading", true);
                }
                tools.add(tool.build());
            }
            for (ProviderTool tool : request.providerTools()) {
                tools.addAll(wireProviderTool(tool, body));
            }
            if (request.computerUse() != null) {
                tools.add(wireComputerUse(request.computerUse()));
            }
            body.put("tools", JsonValue.array(tools));
        }
        if (request.toolChoice() != null) {
            JsonValue wireTc =
                    switch (request.toolChoice()) {
                        case ToolChoice.Auto _ ->
                                JsonValue.objectBuilder().put("type", "auto").build();
                        case ToolChoice.None _ ->
                                JsonValue.objectBuilder().put("type", "none").build();
                        case ToolChoice.Required _ ->
                                JsonValue.objectBuilder().put("type", "any").build();
                        case ToolChoice.Tool(var name) ->
                                JsonValue.objectBuilder()
                                        .put("type", "tool")
                                        .put("name", name)
                                        .build();
                    };
            body.put("tool_choice", wireTc);
        }
        var outputConfig = JsonValue.objectBuilder();
        boolean hasOutputConfig = false;
        switch (request.responseFormat()) {
            case ResponseFormat.Auto _ -> {}
            case ResponseFormat.JsonSchema(_, var schema) -> {
                outputConfig.put(
                        "format",
                        JsonValue.objectBuilder()
                                .put("type", "json_schema")
                                .put("schema", schema)
                                .build());
                hasOutputConfig = true;
            }
        }
        if (request.reasoning() != null) {
            // Budget-free controls: budget_tokens is deprecated on Claude 4.6 and rejected from 4.7.
            String effort =
                    switch (request.reasoning()) {
                        case NONE -> null;
                        case MINIMAL, LOW -> "low";
                        case MEDIUM -> "medium";
                        case HIGH -> "high";
                        case XHIGH -> "xhigh";
                        case MAX -> "max";
                    };
            body.put(
                    "thinking",
                    JsonValue.objectBuilder()
                            .put("type", effort == null ? "disabled" : "adaptive")
                            .build());
            if (effort != null) {
                outputConfig.put("effort", effort);
                hasOutputConfig = true;
            }
        }
        if (hasOutputConfig) {
            body.put("output_config", outputConfig.build());
        }
        if (request.sampling().temperature() != null) {
            body.put("temperature", request.sampling().temperature());
        }
        if (request.sampling().topP() != null) {
            body.put("top_p", request.sampling().topP());
        }
        if (request.sampling().topK() != null) {
            body.put("top_k", request.sampling().topK().longValue());
        }
        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    private static TokenUsage parseUsage(Optional<JsonValue> usageVal) {
        Optional<JsonValue.JsonObject> uOpt = usageVal.flatMap(JsonValue::asObject);
        if (uOpt.isEmpty()) {
            return TokenUsage.ZERO;
        }
        JsonValue.JsonObject u = uOpt.get();
        long baseIn = AdapterSupport.tokenCount(u, "input_tokens").orElse(0L);
        long cacheCreate = AdapterSupport.tokenCount(u, "cache_creation_input_tokens").orElse(0L);
        long cacheRead = AdapterSupport.tokenCount(u, "cache_read_input_tokens").orElse(0L);
        long outputTokens = AdapterSupport.tokenCount(u, "output_tokens").orElse(0L);
        long inputTokens = AdapterSupport.sumTokenCounts(baseIn, cacheCreate, cacheRead);
        return new TokenUsage(inputTokens, outputTokens, cacheRead, webSearches(u).orElse(null));
    }

    private static Optional<Long> webSearches(JsonValue.JsonObject usage) {
        return usage.getObject("server_tool_use")
                .flatMap(calls -> AdapterSupport.tokenCount(calls, "web_search_requests"));
    }

    /** A search result that backs a text; other kinds of location have no URL. */
    private static Optional<Citation> parseCitation(JsonValue.JsonObject location) {
        if (!"web_search_result_location".equals(location.getString("type").orElse(""))) {
            return Optional.empty();
        }
        return AdapterSupport.nonEmpty(location, "url")
                .map(
                        url ->
                                new Citation(
                                        url,
                                        null,
                                        null,
                                        AdapterSupport.nonEmpty(location, "title").orElse(null),
                                        AdapterSupport.nonEmpty(location, "cited_text")
                                                .orElse(null),
                                        null,
                                        null,
                                        null,
                                        AdapterSupport.nonEmpty(location, "encrypted_index")
                                                .orElse(null)));
    }

    /** Whether a block is a call of a tool Anthropic runs itself, which a token limit cuts off. */
    private static boolean isServerToolCall(String type) {
        return type.equals("server_tool_use") || type.equals("mcp_tool_use");
    }

    /** Whether a block is one of the tools Anthropic runs itself, which is kept whole. */
    private static boolean isProviderToolBlock(String type) {
        return switch (type) {
            case "server_tool_use",
                    "web_search_tool_result",
                    "web_fetch_tool_result",
                    "bash_code_execution_tool_result",
                    "text_editor_code_execution_tool_result",
                    "mcp_tool_listing",
                    "mcp_tool_use",
                    "mcp_tool_result",
                    "tool_search_tool_result" ->
                    true;
            default -> false;
        };
    }

    private static FinishReason mapStopReason(
            String stopReason, Optional<JsonValue.JsonObject> stopDetails) {
        if (stopReason == null || "end_turn".equals(stopReason)) {
            return FinishReason.END_TURN;
        }
        return switch (stopReason) {
            case "max_tokens", "model_context_window_exceeded" -> FinishReason.MAX_TOKENS;
            case "stop_sequence" -> FinishReason.STOP_SEQUENCE;
            case "tool_use" -> FinishReason.TOOL_USE;
            case "pause_turn" -> FinishReason.PAUSED;
            case "refusal" -> {
                String cat = stopDetails.flatMap(d -> d.getString("category")).orElse(null);
                SafetyCategory safety =
                        switch (cat) {
                            case null -> SafetyCategory.SAFETY;
                            case "cyber" -> SafetyCategory.CYBER;
                            case "bio" -> SafetyCategory.BIO;
                            case "frontier_llm" -> SafetyCategory.FRONTIER_LLM;
                            case "general_harms" -> SafetyCategory.GENERAL_HARMS;
                            default -> SafetyCategory.other(cat);
                        };
                yield FinishReason.filtered(safety);
            }
            default -> FinishReason.filtered(SafetyCategory.other(stopReason));
        };
    }

    private static LlmResponse parseBody(JsonValue val, String fallbackModel) {
        JsonValue.JsonObject obj =
                val.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "Anthropic response body must be a JSON object")
                                                .toException());
        List<ContentBlock> content = new ArrayList<>();
        Optional<JsonValue.JsonArray> blocksOpt = obj.getArray("content");
        if (blocksOpt.isPresent()) {
            for (JsonValue bVal : blocksOpt.get().elements()) {
                Optional<JsonValue.JsonObject> bOpt = bVal.asObject();
                if (bOpt.isEmpty()) {
                    continue;
                }
                JsonValue.JsonObject b = bOpt.get();
                String ty = b.getString("type").orElse("");
                switch (ty) {
                    case "text" -> {
                        String t = b.getString("text").orElse("");
                        if (!t.isEmpty()) {
                            content.add(
                                    new ContentBlock.Text(
                                            t,
                                            AdapterSupport.citations(
                                                    b,
                                                    "citations",
                                                    AnthropicProvider::parseCitation)));
                        }
                    }
                    case "thinking" -> {
                        String text = b.getString("thinking").orElse("");
                        String sig =
                                b.getString("signature").filter(s -> !s.isEmpty()).orElse(null);
                        content.add(new ContentBlock.Thinking(text, sig, null));
                    }
                    case "redacted_thinking" ->
                            b.getString("data")
                                    .ifPresent(d -> content.add(new ContentBlock.RedactedThinking(d)));
                    case "tool_use" -> {
                        String id = b.getString("id").orElse("");
                        String name = b.getString("name").orElse("");
                        JsonValue inVal = b.get("input");
                        JsonValue.JsonObject input;
                        if (inVal == null || inVal.isNull()) {
                            input = JsonValue.emptyObject();
                        } else if (inVal instanceof JsonValue.JsonObject m) {
                            input = m;
                        } else {
                            throw new LlmProviderError.Parse(
                                            "Anthropic tool_use.input must be a JSON object")
                                    .toException();
                        }
                        content.add(
                                new ContentBlock.ToolUse(
                                        id,
                                        name,
                                        input,
                                        null,
                                        AdapterSupport.nonEmpty(b, "toolset_name").orElse(null),
                                        null));
                    }
                    default -> {
                        if (isProviderToolBlock(ty)) {
                            content.add(new ContentBlock.ProviderTool(ProviderKind.ANTHROPIC, b));
                        }
                    }
                }
            }
        }

        FinishReason finishReason =
                mapStopReason(
                        obj.getString("stop_reason").orElse(null), obj.getObject("stop_details"));
        // A call cut off by the token limit: a stream never closes its block (spec §7).
        if (finishReason instanceof FinishReason.MaxTokens
                && !content.isEmpty()
                && (content.getLast() instanceof ContentBlock.ToolUse
                        || content.getLast() instanceof ContentBlock.ProviderTool(_, var data)
                                && isServerToolCall(data.getString("type").orElse("")))) {
            content.removeLast();
        }
        containerData(obj)
                .ifPresent(
                        data ->
                                content.add(
                                        new ContentBlock.ProviderTool(
                                                ProviderKind.ANTHROPIC, data)));
        String modelId = obj.getString("model").filter(s -> !s.isEmpty()).orElse(fallbackModel);
        return new LlmResponse(content, finishReason, parseUsage(obj.optional("usage")), modelId, null);
    }

    private static final class AnthropicStreamTranslator {
        private final String requestedModel;
        /** The usage so far: counts of {@code message_delta} replace those before them. */
        private final Map<String, JsonValue> usage = new HashMap<>();

        private final Map<Long, String> blockKinds = new HashMap<>();
        private final TextBlocks<Long> text = new TextBlocks<>();
        /** The citations of the open text block, which arrive before its text. */
        private final List<Citation> citations = new ArrayList<>();
        /** The open provider tool block, and the fragments of its input. */
        private JsonValue.@Nullable JsonObject providerTool;

        private final StringBuilder providerToolInput = new StringBuilder();

        AnthropicStreamTranslator(String requestedModel) {
            this.requestedModel = requestedModel;
        }

        /** Takes over the counts {@code next} reports; one that is no token count is unreported. */
        private void addUsage(JsonValue.JsonObject next) {
            for (String name : next.fields().keySet()) {
                Optional<Long> reported =
                        name.equals("server_tool_use")
                                ? webSearches(next)
                                : AdapterSupport.tokenCount(next, name);
                if (reported.isPresent()) {
                    usage.put(name, next.get(name));
                }
            }
        }

        private void closeProviderTool(List<StreamingChunk> chunks) {
            JsonValue.JsonObject data = providerTool;
            if (data == null) {
                return;
            }
            providerTool = null;
            if (!providerToolInput.isEmpty()) {
                Map<String, JsonValue> fields = new LinkedHashMap<>(data.fields());
                fields.put("input", parseInput(providerToolInput.toString()));
                data = new JsonValue.JsonObject(fields);
            }
            chunks.add(new StreamingChunk.ProviderTool(ProviderKind.ANTHROPIC, data));
        }

        private static JsonValue.JsonObject parseInput(String json) {
            Optional<JsonValue.JsonObject> input;
            try {
                input = JsonCodec.parse(json).asObject();
            } catch (IllegalArgumentException ex) {
                input = Optional.empty();
            }
            return input.orElseThrow(
                    () ->
                            new LlmProviderError.Parse(
                                            "the input of an Anthropic server tool call must be a JSON object")
                                    .toException());
        }

        List<StreamingChunk> translate(SseEvent ev) {
            List<StreamingChunk> chunks = translateEvent(ev);
            text.after(chunks);
            return chunks;
        }

        private List<StreamingChunk> translateEvent(SseEvent ev) {
            String data = ev.data().trim();
            if (data.isEmpty()) {
                return List.of();
            }
            JsonValue.JsonObject val;
            try {
                val =
                        JsonCodec.parse(data)
                                .asObject()
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Parse(
                                                                "Anthropic SSE frame must be a JSON object")
                                                        .toException());
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Parse("invalid Anthropic SSE JSON: " + ex.getMessage())
                        .toException();
            }

            String ty =
                    val.getString("type").orElse(ev.event() == null ? "" : ev.event());
            List<StreamingChunk> chunks = new ArrayList<>();
            switch (ty) {
                case "message_start" ->
                        val.getObject("message")
                                .ifPresent(
                                        msg -> {
                                            msg.getString("model")
                                                    .filter(m -> !m.isEmpty())
                                                    .ifPresent(
                                                            m ->
                                                                    chunks.add(
                                                                            new StreamingChunk
                                                                                    .ModelId(m)));
                                            msg.getObject("usage").ifPresent(this::addUsage);
                                        });
                case "content_block_start" -> {
                    long idx = val.getLong("index").orElse(0L);
                    val.getObject("content_block")
                            .ifPresent(
                                    cb -> {
                                        String kind = cb.getString("type").orElse("");
                                        blockKinds.put(idx, kind);
                                        if ("tool_use".equals(kind)) {
                                            chunks.add(
                                                    new StreamingChunk.ToolUseStart(
                                                            cb.getString("id").orElse(""),
                                                            cb.getString("name").orElse(""),
                                                            AdapterSupport.nonEmpty(
                                                                            cb, "toolset_name")
                                                                    .orElse(null),
                                                            null));
                                        } else if ("redacted_thinking".equals(kind)) {
                                            cb.getString("data")
                                                    .ifPresent(
                                                            d ->
                                                                    chunks.add(
                                                                            new StreamingChunk
                                                                                    .RedactedThinking(
                                                                                    d)));
                                        } else if (isProviderToolBlock(kind)) {
                                            providerTool = cb;
                                            providerToolInput.setLength(0);
                                        }
                                    });
                }
                case "content_block_delta" ->
                        val.getObject("delta")
                                .ifPresent(
                                        delta -> {
                                            String dty = delta.getString("type").orElse("");
                                            switch (dty) {
                                                case "text_delta" ->
                                                        delta.getString("text")
                                                                .filter(t -> !t.isEmpty())
                                                                .ifPresent(
                                                                        t ->
                                                                                text.push(
                                                                                        chunks,
                                                                                        val.getLong(
                                                                                                        "index")
                                                                                                .orElse(
                                                                                                        0L),
                                                                                        t));
                                                case "citations_delta" ->
                                                        delta.getObject("citation")
                                                                .flatMap(
                                                                        AnthropicProvider
                                                                                ::parseCitation)
                                                                .ifPresent(citations::add);
                                                case "thinking_delta" ->
                                                        delta.getString("thinking")
                                                                .filter(t -> !t.isEmpty())
                                                                .ifPresent(
                                                                        t ->
                                                                                chunks.add(
                                                                                        new StreamingChunk
                                                                                                .ThinkingDelta(
                                                                                                t)));
                                                case "signature_delta" ->
                                                        delta.getString("signature")
                                                                .filter(s -> !s.isEmpty())
                                                                .ifPresent(
                                                                        s ->
                                                                                chunks.add(
                                                                                        new StreamingChunk
                                                                                                .ThinkingSignature(
                                                                                                s)));
                                                case "input_json_delta" ->
                                                        delta.getString("partial_json")
                                                                .filter(p -> !p.isEmpty())
                                                                .ifPresent(
                                                                        p -> {
                                                                            if (providerTool
                                                                                    != null) {
                                                                                providerToolInput
                                                                                        .append(p);
                                                                            } else {
                                                                                chunks.add(
                                                                                        new StreamingChunk
                                                                                                .ToolUseDelta(
                                                                                                p));
                                                                            }
                                                                        });
                                                default -> {}
                                            }
                                        });
                case "content_block_stop" -> {
                    long idx = val.getLong("index").orElse(0L);
                    if ("tool_use".equals(blockKinds.remove(idx))) {
                        chunks.add(StreamingChunk.TOOL_USE_STOP);
                    }
                    if (text.isOpen(idx)) {
                        for (Citation citation : citations) {
                            chunks.add(new StreamingChunk.CitationChunk(citation));
                        }
                    }
                    citations.clear();
                    closeProviderTool(chunks);
                }
                case "message_delta" -> {
                    Optional<JsonValue.JsonObject> deltaOpt = val.getObject("delta");
                    deltaOpt.flatMap(AnthropicProvider::containerData)
                            .ifPresent(
                                    container ->
                                            chunks.add(
                                                    new StreamingChunk.ProviderTool(
                                                            ProviderKind.ANTHROPIC, container)));
                    Optional<String> stopReason =
                            deltaOpt.flatMap(d -> d.getString("stop_reason"));
                    Optional<JsonValue.JsonObject> stopDetails =
                            deltaOpt.flatMap(d -> d.getObject("stop_details"));
                    FinishReason fr =
                            stopReason
                                    .map(sr -> mapStopReason(sr, stopDetails))
                                    .orElse(null);
                    TokenUsage total = null;
                    Optional<JsonValue.JsonObject> latest = val.getObject("usage");
                    if (latest.isPresent()) {
                        addUsage(latest.get());
                        total = parseUsage(Optional.of(new JsonValue.JsonObject(usage)));
                    }
                    chunks.add(new StreamingChunk.MessageDelta(fr, total));
                }
                case "error" -> {
                    JsonValue.JsonObject err = val.getObject("error").orElse(val);
                    String errType = err.getString("type").orElse("");
                    String msg = err.getString("message").orElse(data);
                    String lower = msg.toLowerCase(Locale.ROOT);
                    switch (errType) {
                        case "overloaded_error" ->
                                throw new LlmProviderError.Transient(529, errType + ": " + msg)
                                        .toException();
                        case "api_error" ->
                                throw new LlmProviderError.Transient(500, errType + ": " + msg)
                                        .toException();
                        case "rate_limit_error" ->
                                throw new LlmProviderError.RateLimited(
                                                RetryPolicy.rateLimitReason(
                                                        ProviderKind.ANTHROPIC,
                                                        data.getBytes(StandardCharsets.UTF_8)),
                                                null)
                                        .toException();
                        case "invalid_request_error" -> {
                            if (isContextOverflowMessage(lower)) {
                                throw LlmProviderError.ContextExceeded.of(requestedModel)
                                        .toException();
                            }
                            throw new LlmProviderError.Status(400, errType + ": " + msg)
                                    .toException();
                        }
                        default -> {
                            String formatted = errType.isEmpty() ? msg : errType + ": " + msg;
                            throw new LlmProviderError.Status(400, formatted).toException();
                        }
                    }
                }
                default -> {}
            }
            return chunks;
        }
    }

    private static boolean isContextOverflowMessage(String lower) {
        return lower.startsWith("prompt is too long")
                || lower.startsWith("input is too long")
                || lower.startsWith("input length and `max_tokens` exceed context limit");
    }

    private static LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
        String raw = new String(resp.body(), StandardCharsets.UTF_8);
        try {
            Optional<JsonValue.JsonObject> errOpt =
                    JsonCodec.parse(raw).asObject().flatMap(v -> v.getObject("error"));
            if (errOpt.isPresent()) {
                JsonValue.JsonObject err = errOpt.get();
                String ty = err.getString("type").orElse("");
                String msg = err.getString("message").orElse(raw);
                String lower = msg.toLowerCase(Locale.ROOT);
                if (resp.status() == 400
                        && "invalid_request_error".equals(ty)
                        && isContextOverflowMessage(lower)) {
                    return LlmProviderError.ContextExceeded.of(model);
                }
                String formatted = ty.isEmpty() ? msg : ty + ": " + msg;
                return HttpEgress.classifyGenericStatus(resp, formatted);
            }
        } catch (IllegalArgumentException ignored) {
            // Non-JSON error body.
        }
        return HttpEgress.classifyGenericStatus(resp, raw);
    }

    private static Optional<Boolean> supported(JsonValue.JsonObject capabilities, String name) {
        return capabilities.getObject(name).flatMap(c -> c.getBoolean("supported"));
    }

    /** The input kinds Anthropic publishes (§7.1): text, which every model takes, and two flags. */
    private static @Nullable List<String> publishedInput(JsonValue.JsonObject capabilities) {
        Optional<Boolean> image = supported(capabilities, "image_input");
        Optional<Boolean> document = supported(capabilities, "pdf_input");
        if (image.isEmpty() || document.isEmpty()) {
            return null;
        }
        List<String> kinds = new ArrayList<>(List.of("text"));
        if (image.get()) {
            kinds.add("image");
        }
        if (document.get()) {
            kinds.add("document");
        }
        return kinds;
    }

    /** The levels a request can set (§7.1). A level goes out together with adaptive thinking. */
    private static @Nullable List<ReasoningEffort> publishedEfforts(
            JsonValue.JsonObject capabilities) {
        JsonValue.JsonObject effort = capabilities.getObject("effort").orElse(null);
        JsonValue.JsonObject types =
                capabilities.getObject("thinking").flatMap(t -> t.getObject("types")).orElse(null);
        if (effort == null || types == null) {
            return null;
        }
        List<ReasoningEffort> efforts = new ArrayList<>();
        if (supported(types, "disabled").orElse(false)) {
            efforts.add(ReasoningEffort.NONE);
        }
        if (supported(types, "adaptive").orElse(false)) {
            for (ReasoningEffort level :
                    List.of(
                            ReasoningEffort.LOW,
                            ReasoningEffort.MEDIUM,
                            ReasoningEffort.HIGH,
                            ReasoningEffort.XHIGH,
                            ReasoningEffort.MAX)) {
                if (supported(effort, level.wireValue()).orElse(false)) {
                    efforts.add(level);
                }
            }
        }
        return efforts;
    }
}

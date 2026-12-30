package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ComputerUse;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.McpServer;
import io.descoped.llm.client.MediaSource;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Provider;
import io.descoped.llm.client.ProviderAuthMode;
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
import org.jspecify.annotations.Nullable;

/** Anthropic Messages API adapter ({@code /v1/messages}, {@code spec/v0.3.md} §7). */
public final class AnthropicProvider implements Provider {
    /** Default Anthropic API base URL. */
    public static final String DEFAULT_BASE_URL = "https://api.anthropic.com";
    /** Normative {@code anthropic-version} header value. */
    public static final String ANTHROPIC_VERSION = "2026-10-21";
    /** Normative {@code anthropic-beta} header value for {@code oauth_bearer}. */
    public static final String ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20";
    /** The {@code anthropic-beta} of the MCP connector, sent when a request has MCP servers. */
    public static final String ANTHROPIC_MCP_BETA = "mcp-client-2026-11-21";

    private static final Set<ChatCapability> DEFAULT_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ChatCapability.STREAMING,
                            ChatCapability.TOOL_USE,
                            ChatCapability.STRUCTURED_OUTPUTS,
                            ChatCapability.PROMPT_CACHING,
                            ChatCapability.WEB_SEARCH,
                            ChatCapability.WEB_FETCH,
                            ChatCapability.CODE_EXECUTION,
                            ChatCapability.MCP,
                            ChatCapability.TOOL_SEARCH,
                            ChatCapability.COMPUTER_USE,
                            ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES,
                            ChatCapability.LATER_SYSTEM_MESSAGE));

    // Keys and block types of the Messages API that its requests, answers and stream share.
    private static final String MODEL = "model";
    private static final String CONTENT = "content";
    private static final String USAGE = "usage";
    private static final String SERVICE_TIER = "service_tier";
    private static final String INDEX = "index";
    // A tool call block's type, and the stop reason of an answer that ends with one.
    private static final String TOOL_USE = "tool_use";
    private static final String INPUT = "input";
    private static final String TOOLSET_NAME = "toolset_name";
    // Anthropic's word for extended thinking: a block's type and its text, the request's
    // setting and a model's capability.
    private static final String THINKING = "thinking";
    private static final String SIGNATURE = "signature";
    private static final String REDACTED_THINKING = "redacted_thinking";
    private static final String CONTAINER = "container";
    private static final String CITATIONS_KEY = "citations";
    private static final String STOP_REASON_KEY = "stop_reason";
    private static final String CACHE_CREATION_INPUT_TOKENS_KEY = "cache_creation_input_tokens";
    private static final String CACHE_READ_INPUT_TOKENS_KEY = "cache_read_input_tokens";
    /** The vendor's name in an error. */
    private static final String VENDOR = "Anthropic";
    private static final String A_BLOCK = "an Anthropic block";
    private static final String ENABLED = "enabled";

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final boolean sendOauthBeta;
    private final HttpEgress egress;
    private final Set<ChatCapability> capabilities;
    private final ProviderLifecycle lifecycle;
    private final Chat chat = new MessagesChat();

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
        this.egress =
                new HttpEgress(
                        Objects.requireNonNull(options, "options"),
                        profile,
                        authApplier::copySecret);
        this.lifecycle = new ProviderLifecycle(egress, authApplier);
        this.capabilities =
                options.chatCapabilitiesOverride() != null
                        ? options.chatCapabilitiesOverride()
                        : DEFAULT_CAPABILITIES;
    }

    private URI modelsUri(String afterId) {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        if (afterId == null) {
            return URI.create(base + "/v1/models?limit=1000");
        }
        return URI.create(
                base + "/v1/models?limit=1000&after_id=" + AdapterSupport.encodeQueryParam(afterId));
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
    public Optional<Chat> chat() {
        return Optional.of(chat);
    }

    /** The chat this provider gives out; closing the provider ends it. */
    private final class MessagesChat implements Chat {
        @Override
        public Set<ChatCapability> capabilities() {
            return capabilities;
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, false, cancel);
            boolean mcp = hasMcp(request);
            McpTokens.Slots tokens = new McpTokens.Slots();
            JsonValue.JsonObject wire = buildBody(request, false, tokens);

            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.dispatch(model, AnthropicProvider::readCounts)
                            .with(tokens::copies),
                    // Built at each attempt, once it is admitted: an MCP server's token is read
                    // then (spec §6.2.1).
                    () -> buildHttpRequest(endpointUri(), tokens.encode(wire), false, mcp),
                    resp -> classifyError(resp, model),
                    body -> parseBody(AdapterSupport.readAnswer(body, VENDOR), model),
                    LlmResponse::usage);
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, true, cancel);
            boolean mcp = hasMcp(request);
            McpTokens.Slots tokens = new McpTokens.Slots();
            JsonValue.JsonObject wire = buildBody(request, true, tokens);

            HttpEgress.StreamHead head =
                    egress.stream(
                            cancel,
                            HttpEgress.CallSpec.dispatchStream(request.model())
                                    .with(tokens::copies),
                            // Built at each attempt, once it is admitted: an MCP server's token is
                            // read then (spec §6.2.1).
                            () -> buildHttpRequest(endpointUri(), tokens.encode(wire), true, mcp),
                            resp -> classifyError(resp, request.model()));

            List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
            AnthropicStreamTranslator translator = new AnthropicStreamTranslator(request.model());
            return egress.openSseStream(head, initial, cancel, translator);
        }

        private URI endpointUri() {
            String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
            return URI.create(base + "/v1/messages");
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
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        lifecycle.enter(cancel);

        List<ModelInfo> models = new ArrayList<>();
        Set<String> seenCursors = new HashSet<>();
        String afterId = null;
        HttpEgress.CallSpec call = HttpEgress.CallSpec.listModels();

        for (int page = 1; page <= Provider.MAX_MODEL_LIST_PAGES; page++) {
            String cursor = afterId;
            JsonValue parsed =
                    egress.unary(
                            cancel,
                            call,
                            // Built at each attempt, once it is admitted (spec §6.2.1).
                            () -> buildGetRequest(modelsUri(cursor)),
                            resp -> classifyError(resp, ""),
                            body -> AdapterSupport.parseJson(body, "Anthropic models"),
                            _ -> null);
            JsonValue.JsonObject root =
                    parsed.asObject()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Anthropic models response must be a JSON object")
                                                    .toException());
            VendorErrors.refuse(ProviderKind.ANTHROPIC, root, resp -> classifyError(resp, ""));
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
                JsonValue.JsonObject published =
                        obj.getObject("capabilities").orElse(JsonValue.JsonObject.EMPTY);
                JsonValue.JsonObject serverTools =
                        published.getObject("server_tools").orElse(JsonValue.JsonObject.EMPTY);
                models.add(
                        new ModelInfo(
                                id,
                                displayName,
                                AdapterSupport.publishedLimit(obj, "max_input_tokens"),
                                AdapterSupport.publishedLimit(obj, "max_tokens"),
                                publishedInput(published),
                                null,
                                publishedEfforts(published),
                                null,
                                supported(published, "structured_outputs").orElse(null),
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
            if (!seenCursors.add(nextCursor)) {
                throw new LlmProviderError.Parse("Anthropic models list repeated last_id cursor")
                        .toException();
            }
            if (page >= Provider.MAX_MODEL_LIST_PAGES) {
                throw new LlmProviderError.Parse(
                                "Anthropic models list exceeded maximum of "
                                        + Provider.MAX_MODEL_LIST_PAGES
                                        + " pages")
                        .toException();
            }
            afterId = nextCursor;
        }

        throw new LlmProviderError.Parse(
                        "Anthropic models list exceeded maximum of "
                                + Provider.MAX_MODEL_LIST_PAGES
                                + " pages")
                .toException();
    }

    @Override
    public void close() {
        lifecycle.close();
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

    /**
     * The {@code container} of an answer is no block of its message, so it is not sent back (§7). It
     * has no {@code type}, which every block has.
     */
    private static boolean isMessageBlock(JsonValue.JsonObject data) {
        return data.containsKey("type");
    }

    /** The container that ran code, which Anthropic names beside the blocks (spec §7). */
    private static Optional<JsonValue.JsonObject> containerData(JsonValue.JsonObject object) {
        return object.getObject(CONTAINER)
                .map(container -> JsonValue.objectBuilder().put(CONTAINER, container).build());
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
            ProviderTool tool, JsonValue.JsonObject.Builder body, McpTokens.Slots tokens) {
        return switch (tool) {
            case ProviderTool.WebSearch search ->
                    List.of(webTool("web_search_20250305", "web_search", search));
            case ProviderTool.WebFetch fetch ->
                    List.of(webTool("web_fetch_20250910", "web_fetch", fetch));
            case ProviderTool.CodeExecution(var container) -> {
                if (container != null) {
                    body.put(CONTAINER, container);
                }
                yield List.of(
                        JsonValue.objectBuilder()
                                .put("type", "code_execution_20250825")
                                .put("name", "code_execution")
                                .build());
            }
            // Refused pre-flight (spec §2.5 step 5): Anthropic has no such tool.
            case ProviderTool.FileSearch _ ->
                    throw new LlmProviderError.CapabilityUnsupported(ChatCapability.FILE_SEARCH)
                            .toException();
            case ProviderTool.Mcp(var servers) -> mcpToolsets(servers, body, tokens);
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
            List<McpServer> servers, JsonValue.JsonObject.Builder body, McpTokens.Slots tokens) {
        List<JsonValue> wireServers = new ArrayList<>(servers.size());
        List<JsonValue> toolsets = new ArrayList<>(servers.size());
        for (McpServer server : servers) {
            JsonValue.JsonObject.Builder wire =
                    JsonValue.objectBuilder()
                            .put("type", "url")
                            .put("url", server.url())
                            .put("name", server.name());
            String token = tokens.slot(server, "");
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
                defaultConfig.put(ENABLED, false);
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
                    configs.put(name, JsonValue.objectBuilder().put(ENABLED, true).build());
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
            block.put(TOOLSET_NAME, toolset);
        }
        return block.build();
    }

    private static JsonValue.JsonObject wireComputerUse(ComputerUse computerUse) {
        String type =
                switch (computerUse.environment()) {
                    case BROWSER -> "browser_toolset_20260801";
                    case DESKTOP -> "computer_toolset_20260801";
                    // Refused pre-flight (spec §2.5 step 11).
                    case MOBILE ->
                            throw new LlmProviderError.Configuration(
                                            "Anthropic's computer use has a desktop and a browser, no mobile")
                                    .toException();
                };
        JsonValue.JsonObject.Builder wire = JsonValue.objectBuilder().put("type", type);
        if (!computerUse.excludedActions().isEmpty()) {
            JsonValue.JsonObject.Builder configs = JsonValue.objectBuilder();
            for (String action : computerUse.excludedActions()) {
                configs.put(action, JsonValue.objectBuilder().put(ENABLED, false).build());
            }
            wire.put("configs", configs.build());
        }
        return wire.build();
    }

    private static JsonValue.JsonObject buildBody(
            LlmRequest request, boolean stream, McpTokens.Slots tokens) {
        AdapterSupport.Conversation conversation =
                AdapterSupport.splitOpeningSystem(request.messages());
        Message last =
                conversation.messages().reversed().stream()
                        .filter(m -> m.role() != Role.SYSTEM)
                        .findFirst()
                        .orElse(null);
        if (last == null || !(last.role() == Role.USER || continuesPausedAnswer(last))) {
            throw new LlmProviderError.Configuration(
                            "Anthropic conversation must end on a user turn or a paused answer")
                    .toException();
        }

        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put(MODEL, request.model())
                        .put("max_tokens", request.maxTokens())
                        .put(
                                "messages",
                                JsonValue.array(
                                        wireMessages(
                                                conversation.messages(),
                                                AdapterSupport.toolsetsById(request.messages()))));

        List<String> opening = conversation.opening();
        if (opening.size() == 1) {
            body.put("system", opening.getFirst());
        } else if (!opening.isEmpty()) {
            body.put(
                    "system",
                    JsonValue.array(
                            opening.stream()
                                    .<JsonValue>map(
                                            text ->
                                                    JsonValue.objectBuilder()
                                                            .put("type", "text")
                                                            .put("text", text)
                                                            .build())
                                    .toList()));
        }
        if (stream) {
            body.put("stream", true);
        }
        if (request.promptCaching()) {
            body.put("cache_control", JsonValue.objectBuilder().put("type", "ephemeral").build());
        }
        if (!request.tools().isEmpty()
                || !request.providerTools().isEmpty()
                || request.computerUse() != null) {
            body.put("tools", JsonValue.array(wireTools(request, body, tokens)));
        }
        if (request.toolChoice() != null) {
            body.put("tool_choice", wireToolChoice(request.toolChoice()));
        }
        putReasoningAndFormat(body, request);
        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    /** The conversation after its opening system text, one {@code messages} entry per message. */
    private static List<JsonValue> wireMessages(
            List<Message> messages, Map<String, String> toolsets) {
        List<JsonValue> wire = new ArrayList<>(messages.size());
        for (Message msg : messages) {
            String role =
                    switch (msg.role()) {
                        case USER -> "user";
                        case ASSISTANT -> "assistant";
                        case SYSTEM -> "system";
                    };
            List<JsonValue> blocks = new ArrayList<>();
            for (ContentBlock block : msg.content()) {
                wireBlock(msg.role(), block, toolsets).ifPresent(blocks::add);
            }
            wire.add(
                    JsonValue.objectBuilder()
                            .put("role", role)
                            .put(CONTENT, JsonValue.array(blocks))
                            .build());
        }
        return wire;
    }

    /** The id of a call as Anthropic takes it: it refuses every other character (spec §7). */
    private static String wireId(String id) {
        return id.replaceAll("[^a-zA-Z0-9_-]", "_");
    }

    /**
     * One content block as Anthropic's block; empty for one that only another provider reads and
     * for the container of an answer, which are not sent back (spec §7).
     */
    private static Optional<JsonValue> wireBlock(
            Role role, ContentBlock block, Map<String, String> toolsets) {
        return switch (block) {
            case ContentBlock.Text(var text, _, _, var signature)
                    when text.isEmpty() && signature != null ->
                    Optional.empty();
            case ContentBlock.Text(var text, var citations, _, _) -> {
                JsonValue.JsonObject.Builder wire =
                        JsonValue.objectBuilder().put("type", "text").put("text", text);
                List<JsonValue> wireCitations = wireCitations(citations);
                // Anthropic refuses citations in a user message (spec §7).
                if (role == Role.ASSISTANT && !wireCitations.isEmpty()) {
                    wire.put(CITATIONS_KEY, JsonValue.array(wireCitations));
                }
                yield Optional.of(wire.build());
            }
            case ContentBlock.ProviderTool(var provider, var data)
                    when provider == ProviderKind.ANTHROPIC && isMessageBlock(data) ->
                    Optional.of(data);
            case ContentBlock.ProviderTool _ -> Optional.empty();
            case ContentBlock.Media media -> Optional.of(mediaBlock(media));
            case ContentBlock.ToolUse(var id, var name, var input, _, var toolset, _) ->
                    Optional.of(
                            withToolset(
                                    JsonValue.objectBuilder()
                                            .put("type", TOOL_USE)
                                            .put("id", wireId(id))
                                            .put("name", name)
                                            .put(INPUT, input),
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
                yield Optional.of(
                        withToolset(
                                JsonValue.objectBuilder()
                                        .put("type", "tool_result")
                                        .put("tool_use_id", wireId(toolUseId))
                                        .put(
                                                CONTENT,
                                                AdapterSupport.textAndMedia(
                                                        output, "text", besidesText))
                                        .put("is_error", isError),
                                toolsets.get(toolUseId)));
            }
            // Anthropic signs all its thinking and refuses a block without a signature.
            case ContentBlock.Thinking(var text, var signature, _, var provider)
                    when provider == ProviderKind.ANTHROPIC
                            && signature != null
                            && !signature.isEmpty() ->
                    Optional.of(
                            JsonValue.objectBuilder()
                                    .put("type", THINKING)
                                    .put(THINKING, text)
                                    .put(SIGNATURE, signature)
                                    .build());
            case ContentBlock.Thinking _ -> Optional.empty();
            case ContentBlock.RedactedThinking(var data) ->
                    Optional.of(
                            JsonValue.objectBuilder()
                                    .put("type", REDACTED_THINKING)
                                    .put("data", data)
                                    .build());
        };
    }

    /**
     * The {@code tools} of a request: the caller's own, then the provider tools, then computer use;
     * a container and MCP servers go to the top of {@code body}.
     */
    private static List<JsonValue> wireTools(
            LlmRequest request, JsonValue.JsonObject.Builder body, McpTokens.Slots tokens) {
        List<JsonValue> tools = new ArrayList<>();
        for (ToolDefinition t : request.tools()) {
            JsonValue.JsonObject.Builder tool =
                    JsonValue.objectBuilder()
                            .put("name", t.name())
                            .put("description", t.description())
                            .put("input_schema", t.inputSchema());
            Boolean strict = t.strict();
            if (strict != null) {
                tool.put("strict", strict);
            }
            if (Boolean.TRUE.equals(t.deferLoading())) {
                tool.put("defer_loading", true);
            }
            tools.add(tool.build());
        }
        for (ProviderTool tool : request.providerTools()) {
            tools.addAll(wireProviderTool(tool, body, tokens));
        }
        if (request.computerUse() != null) {
            tools.add(wireComputerUse(request.computerUse()));
        }
        return tools;
    }

    private static JsonValue wireToolChoice(ToolChoice toolChoice) {
        return switch (toolChoice) {
            case ToolChoice.Auto _ -> JsonValue.objectBuilder().put("type", "auto").build();
            case ToolChoice.None _ -> JsonValue.objectBuilder().put("type", "none").build();
            case ToolChoice.Required _ -> JsonValue.objectBuilder().put("type", "any").build();
            case ToolChoice.Tool(var name) ->
                    JsonValue.objectBuilder().put("type", "tool").put("name", name).build();
        };
    }

    /**
     * The reasoning level as {@code thinking} and the effort of {@code output_config}, which also
     * holds a JSON schema the answer follows.
     */
    private static void putReasoningAndFormat(
            JsonValue.JsonObject.Builder body, LlmRequest request) {
        var outputConfig = JsonValue.objectBuilder();
        boolean hasOutputConfig = false;
        switch (request.responseFormat()) {
            case ResponseFormat.Auto _ -> {
                // Free text: no format goes in output_config.
            }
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
                    THINKING,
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
    }

    private static final UsageForm USAGE_FORM =
            new UsageForm(
                    AnthropicProvider::usageCounts,
                    Map.of(
                            "input_tokens", List.of(),
                            "output_tokens", List.of(),
                            CACHE_CREATION_INPUT_TOKENS_KEY, List.of(),
                            CACHE_READ_INPUT_TOKENS_KEY, List.of(),
                            SERVICE_TIER, List.of(),
                            "server_tool_use", List.of("web_search_requests")));

    /** The counts of a unary answer. */
    private static @Nullable TokenUsage readCounts(JsonValue.JsonObject answer) {
        return usageCounts(answer.getObject(USAGE).orElseGet(JsonValue::emptyObject));
    }

    private static @Nullable TokenUsage usageCounts(JsonValue.JsonObject usage) {
        return AdapterSupport.reported(
                new TokenUsage(
                        AdapterSupport.sumOf(
                                usage,
                                "input_tokens",
                                CACHE_CREATION_INPUT_TOKENS_KEY,
                                CACHE_READ_INPUT_TOKENS_KEY),
                        AdapterSupport.tokenCount(usage, "output_tokens").orElse(null),
                        AdapterSupport.tokenCount(usage, CACHE_READ_INPUT_TOKENS_KEY).orElse(null),
                        AdapterSupport.tokenCount(usage, CACHE_CREATION_INPUT_TOKENS_KEY).orElse(null),
                        AdapterSupport.countIn(usage, "server_tool_use", "web_search_requests"),
                        JsonValue.emptyObject()));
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

    private static FinishReason mapStopReason(
            String stopReason, Optional<JsonValue.JsonObject> stopDetails) {
        return switch (stopReason) {
            case "end_turn" -> FinishReason.END_TURN;
            case "max_tokens", "model_context_window_exceeded" -> FinishReason.MAX_TOKENS;
            case "stop_sequence" -> FinishReason.STOP_SEQUENCE;
            case TOOL_USE -> FinishReason.TOOL_USE;
            case "pause_turn" -> FinishReason.PAUSED;
            case "schema_enforcement_failed" -> FinishReason.MALFORMED_OUTPUT;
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

    private static LlmResponse parseBody(JsonValue.JsonObject obj, String fallbackModel) {
        VendorErrors.refuse(ProviderKind.ANTHROPIC, obj, resp -> classifyError(resp, fallbackModel));
        List<ContentBlock> content = new ArrayList<>();
        List<JsonValue> blocks =
                obj.getArray(CONTENT)
                        .orElseThrow(() -> AdapterSupport.noAnswer(VENDOR, CONTENT))
                        .elements();
        for (JsonValue bVal : blocks) {
            parseBlock(AdapterSupport.jsonEntry(bVal, A_BLOCK)).ifPresent(content::add);
        }

        FinishReason finishReason =
                mapStopReason(
                        AdapterSupport.nonEmpty(obj, STOP_REASON_KEY)
                                .orElseThrow(
                                        () -> AdapterSupport.noAnswer(VENDOR, STOP_REASON_KEY)),
                        obj.getObject("stop_details"));
        // As the stream aggregator does (spec §4.2).
        if (finishReason instanceof FinishReason.EndTurn
                && content.stream().anyMatch(ContentBlock.ToolUse.class::isInstance)) {
            finishReason = FinishReason.TOOL_USE;
        }
        // A call cut off by the token limit: a stream never closes its block (spec §7).
        if (finishReason instanceof FinishReason.MaxTokens
                && !blocks.isEmpty()
                && blocks.getLast().asObject().filter(AnthropicProvider::isCall).isPresent()) {
            content.removeLast();
        }
        containerData(obj)
                .ifPresent(
                        data ->
                                content.add(
                                        new ContentBlock.ProviderTool(
                                                ProviderKind.ANTHROPIC, data)));
        String modelId = obj.getString(MODEL).filter(s -> !s.isEmpty()).orElse(fallbackModel);
        return new LlmResponse(
                content,
                finishReason,
                USAGE_FORM.read(obj.getObject(USAGE)),
                modelId,
                obj.getObject(USAGE)
                        .flatMap(usage -> AdapterSupport.nonEmpty(usage, SERVICE_TIER))
                        .orElse(null),
                null);
    }

    /** Whether a block is a call: a tool use, or one of a tool Anthropic runs, which has an input. */
    private static boolean isCall(JsonValue.JsonObject block) {
        return switch (block.getString("type").orElse("")) {
            case "text", THINKING, REDACTED_THINKING -> false;
            case TOOL_USE -> true;
            default -> block.containsKey(INPUT);
        };
    }

    /** One block of an answer as a content block; empty for one that holds nothing. */
    private static Optional<ContentBlock> parseBlock(JsonValue.JsonObject b) {
        return switch (AdapterSupport.entryType(b, A_BLOCK)) {
            case "text" -> {
                String t = AdapterSupport.stringText(b, "an Anthropic text block");
                yield t.isEmpty()
                        ? Optional.empty()
                        : Optional.of(
                                new ContentBlock.Text(
                                        t,
                                        AdapterSupport.citations(
                                                b, CITATIONS_KEY, AnthropicProvider::parseCitation),
                                        null,
                                        null));
            }
            case THINKING -> {
                String text = b.getString(THINKING).orElse("");
                String sig = b.getString(SIGNATURE).filter(s -> !s.isEmpty()).orElse(null);
                if (text.isEmpty() && sig == null) {
                    yield Optional.empty();
                }
                ProviderKind signer = sig == null ? null : ProviderKind.ANTHROPIC;
                yield Optional.of(new ContentBlock.Thinking(text, sig, null, signer));
            }
            case REDACTED_THINKING ->
                    b.getString("data").map(ContentBlock.RedactedThinking::new);
            case TOOL_USE ->
                    Optional.of(
                            new ContentBlock.ToolUse(
                                    b.getString("id").orElse(""),
                                    b.getString("name").orElse(""),
                                    toolUseInput(b.get(INPUT)),
                                    null,
                                    AdapterSupport.nonEmpty(b, TOOLSET_NAME).orElse(null),
                                    null));
            // Every other block is kept whole, whatever its type is (spec §7).
            default -> Optional.of(new ContentBlock.ProviderTool(ProviderKind.ANTHROPIC, b));
        };
    }

    /** The {@code input} of a {@code tool_use} block: an object, or none for an empty one. */
    private static JsonValue.JsonObject toolUseInput(@Nullable JsonValue inVal) {
        if (inVal == null || inVal.isNull()) {
            return JsonValue.emptyObject();
        }
        if (inVal instanceof JsonValue.JsonObject m) {
            return m;
        }
        throw new LlmProviderError.Parse("Anthropic tool_use.input must be a JSON object")
                .toException();
    }

    private static final class AnthropicStreamTranslator implements HttpEgress.Translator {
        private final String requestedModel;
        /** What {@code message_start} and {@code message_delta} have said so far. */
        private final StreamUsage usage = new StreamUsage(USAGE_FORM);

        /** The open calls and the open blocks that are kept whole, by the index of their block. */
        private final Map<Long, OpenBlock> open = new HashMap<>();

        private final StreamBlocks<Long> blocks = new StreamBlocks<>();
        /** The citations not sent yet: they arrive before the text they follow. */
        private final List<HeldCitation> citations = new ArrayList<>();

        /** A citation of the text block at {@code idx}. */
        private record HeldCitation(long idx, Citation citation) {}

        /**
         * An open {@code tool_use} block, or one that is kept whole: its fields so far, and the joined
         * pieces of its input.
         */
        private record OpenBlock(
                String type, Map<String, JsonValue> fields, StringBuilder input) {
            OpenBlock(String type, JsonValue.JsonObject block) {
                this(type, new LinkedHashMap<>(block.fields()), new StringBuilder());
            }

            boolean isToolUse() {
                return TOOL_USE.equals(type);
            }

            /**
             * Puts a delta into a block that is kept whole. One it has no place for fails the call:
             * the block would not be what {@code dispatch} gives (spec §7).
             */
            void add(JsonValue.JsonObject delta) {
                String kind = AdapterSupport.nonEmpty(delta, "type").orElse("(none)");
                if ("input_json_delta".equals(kind)) {
                    input.append(AdapterSupport.toolArguments(delta.get("partial_json")));
                } else if ("compaction_delta".equals(kind) && "compaction".equals(type)) {
                    for (String name : List.of(CONTENT, "encrypted_content")) {
                        JsonValue value = delta.get(name);
                        if (value != null && !value.isNull()) {
                            fields.put(name, value);
                        }
                    }
                } else {
                    throw new LlmProviderError.Parse(
                                    "a delta of type "
                                            + kind
                                            + " for an Anthropic block of type "
                                            + type
                                            + ", which has no place for it")
                            .toException();
                }
            }
        }

        AnthropicStreamTranslator(String requestedModel) {
            this.requestedModel = requestedModel;
        }

        /** The end of an open block: the stop of a call, or a block that is kept whole. */
        private static void closeBlock(OpenBlock block, List<StreamingChunk> chunks) {
            if (block.isToolUse()) {
                // Without a piece the input is the one the block started with.
                JsonValue.JsonObject started = toolUseInput(block.fields().get(INPUT));
                if (block.input().isEmpty() && !started.fields().isEmpty()) {
                    chunks.add(
                            new StreamingChunk.ToolUseDelta(AdapterSupport.jsonInString(started)));
                }
                chunks.add(StreamingChunk.TOOL_USE_STOP);
                return;
            }
            if (!block.input().isEmpty()) {
                block.fields().put(INPUT, parseInput(block.input().toString()));
            }
            chunks.add(
                    new StreamingChunk.ProviderTool(
                            ProviderKind.ANTHROPIC, new JsonValue.JsonObject(block.fields())));
        }

        private static JsonValue.JsonObject parseInput(String json) {
            Optional<JsonValue.JsonObject> input;
            try {
                input = JsonCodec.parse(json).asObject();
            } catch (IllegalArgumentException _) {
                input = Optional.empty();
            }
            return input.orElseThrow(
                    () ->
                            new LlmProviderError.Parse(
                                            "the input of an Anthropic block must be a JSON object")
                                    .toException());
        }

        @Override
        public @Nullable TokenUsage usage() {
            return usage.counts();
        }

        private void addUsage(JsonValue.JsonObject stated) {
            usage.add(stated);
            usage.nameTier(AdapterSupport.nonEmpty(stated, SERVICE_TIER));
        }

        @Override
        public List<StreamingChunk> translate(SseEvent ev) {
            String data = ev.data().trim();
            if (data.isEmpty()) {
                return List.of();
            }
            JsonValue.JsonObject val = AdapterSupport.readEvent(data, VENDOR);
            HttpEgress.ErrorClassifier classify = resp -> classifyError(resp, requestedModel);
            VendorErrors.refuse(ProviderKind.ANTHROPIC, val, classify);

            String ty =
                    val.getString("type").orElse(ev.event() == null ? "" : ev.event());
            List<StreamingChunk> chunks = new ArrayList<>();
            switch (ty) {
                case "message_start" ->
                        val.getObject("message").ifPresent(msg -> messageStart(msg, chunks));
                case "content_block_start" ->
                        blockStart(
                                blockIndex(val),
                                AdapterSupport.jsonEntry(val.get("content_block"), A_BLOCK),
                                chunks);
                case "content_block_delta" ->
                        blockDelta(
                                blockIndex(val),
                                val.getObject("delta").orElseGet(JsonValue::emptyObject),
                                chunks);
                case "content_block_stop" -> blockStop(blockIndex(val), chunks);
                case "message_delta" -> messageDelta(val, chunks);
                case "error" ->
                        throw VendorErrors.afterHead(
                                        ProviderKind.ANTHROPIC,
                                        JsonValue.emptyObject(),
                                        classify)
                                .toException();
                default -> {
                    // Other events (ping) carry nothing the stream reports.
                }
            }
            blocks.after(chunks, blockIndex(val));
            return chunks;
        }

        private static long blockIndex(JsonValue.JsonObject event) {
            return AdapterSupport.index(event, INDEX);
        }

        /** {@code message_start}: the model that answers, and the usage so far. */
        private void messageStart(JsonValue.JsonObject msg, List<StreamingChunk> chunks) {
            msg.getString(MODEL)
                    .filter(m -> !m.isEmpty())
                    .ifPresent(m -> chunks.add(new StreamingChunk.ModelId(m)));
            msg.getObject(USAGE).ifPresent(this::addUsage);
        }

        /** {@code content_block_start}: a block opens, with what it already has. */
        private void blockStart(long idx, JsonValue.JsonObject cb, List<StreamingChunk> chunks) {
            String kind = AdapterSupport.entryType(cb, A_BLOCK);
            sendCitations(chunks);
            // What the start already has comes before the deltas (spec §7).
            if ("text".equals(kind)) {
                AdapterSupport.citations(cb, CITATIONS_KEY, AnthropicProvider::parseCitation)
                        .forEach(c -> citations.add(new HeldCitation(idx, c)));
                AdapterSupport.nonEmpty(cb, "text")
                        .ifPresent(t -> blocks.push(chunks, idx, t));
            } else if (THINKING.equals(kind)) {
                AdapterSupport.nonEmpty(cb, THINKING)
                        .ifPresent(t -> chunks.add(new StreamingChunk.ThinkingDelta(t)));
                AdapterSupport.nonEmpty(cb, SIGNATURE)
                        .ifPresent(s -> chunks.add(new StreamingChunk.ThinkingSignature(ProviderKind.ANTHROPIC, s)));
            } else if (TOOL_USE.equals(kind)) {
                toolUseInput(cb.get(INPUT)); // refuses an input that is no object
                open.put(idx, new OpenBlock(kind, cb));
                chunks.add(
                        new StreamingChunk.ToolUseStart(
                                cb.getString("id").orElse(""),
                                cb.getString("name").orElse(""),
                                AdapterSupport.nonEmpty(cb, TOOLSET_NAME).orElse(null),
                                null));
            } else if (REDACTED_THINKING.equals(kind)) {
                cb.getString("data")
                        .ifPresent(d -> chunks.add(new StreamingChunk.RedactedThinking(d)));
            } else {
                // Every other block is kept whole, whatever its type is (spec §7).
                open.put(idx, new OpenBlock(kind, cb));
            }
        }

        /** {@code content_block_delta}: one piece of the open block, by the type of the delta. */
        private void blockDelta(
                long idx, JsonValue.JsonObject delta, List<StreamingChunk> chunks) {
            OpenBlock block = open.get(idx);
            if (block != null && !block.isToolUse()) {
                block.add(delta);
                return;
            }
            switch (delta.getString("type").orElse("")) {
                case "text_delta" ->
                        delta.getString("text")
                                .filter(t -> !t.isEmpty())
                                .ifPresent(t -> blocks.push(chunks, idx, t));
                case "citations_delta" ->
                        delta.getObject("citation")
                                .flatMap(AnthropicProvider::parseCitation)
                                .ifPresent(c -> citations.add(new HeldCitation(idx, c)));
                case "thinking_delta" ->
                        delta.getString(THINKING)
                                .filter(t -> !t.isEmpty())
                                .ifPresent(t -> chunks.add(new StreamingChunk.ThinkingDelta(t)));
                case "signature_delta" ->
                        delta.getString(SIGNATURE)
                                .filter(s -> !s.isEmpty())
                                .ifPresent(
                                        s -> chunks.add(new StreamingChunk.ThinkingSignature(ProviderKind.ANTHROPIC, s)));
                case "input_json_delta" ->
                        inputFragment(
                                idx,
                                AdapterSupport.toolArguments(delta.get("partial_json")),
                                chunks);
                default -> {
                    // Another delta fills a property that dispatch ignores too (spec §7).
                }
            }
        }

        /** A piece of the input of the open call at {@code idx}. */
        private void inputFragment(long idx, String fragment, List<StreamingChunk> chunks) {
            if (fragment.isEmpty()) {
                return;
            }
            OpenBlock call = open.get(idx);
            if (call == null) {
                throw AdapterSupport.noOpenCall();
            }
            call.input().append(fragment);
            chunks.add(new StreamingChunk.ToolUseDelta(fragment));
        }

        /** {@code content_block_stop}: the block with its index ends, or a text gets its citations. */
        private void blockStop(long idx, List<StreamingChunk> chunks) {
            sendCitations(chunks);
            citations.removeIf(held -> held.idx() == idx);
            OpenBlock block = open.remove(idx);
            if (block != null) {
                closeBlock(block, chunks);
            }
        }

        /**
         * Sends the citations of the text that is still open, before a block that starts or ends
         * closes it.
         */
        private void sendCitations(List<StreamingChunk> chunks) {
            citations.removeIf(
                    held -> {
                        boolean isOpen = blocks.isOpen(held.idx());
                        if (isOpen) {
                            chunks.add(new StreamingChunk.CitationChunk(held.citation()));
                        }
                        return isOpen;
                    });
        }

        /** {@code message_delta}: the container, the finish reason and the usage so far. */
        private void messageDelta(JsonValue.JsonObject val, List<StreamingChunk> chunks) {
            Optional<JsonValue.JsonObject> deltaOpt = val.getObject("delta");
            deltaOpt.flatMap(AnthropicProvider::containerData)
                    .ifPresent(
                            container ->
                                    chunks.add(
                                            new StreamingChunk.ProviderTool(
                                                    ProviderKind.ANTHROPIC, container)));
            Optional<String> stopReason = deltaOpt.flatMap(d -> AdapterSupport.nonEmpty(d, STOP_REASON_KEY));
            Optional<JsonValue.JsonObject> stopDetails =
                    deltaOpt.flatMap(d -> d.getObject("stop_details"));
            FinishReason fr = stopReason.map(sr -> mapStopReason(sr, stopDetails)).orElse(null);
            // Without a new count those of message_start stand (spec §7).
            val.getObject(USAGE).ifPresent(this::addUsage);
            chunks.add(new StreamingChunk.MessageDelta(fr, usage.read(), usage.serviceTier()));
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
                    return new LlmProviderError.ContextExceeded(model);
                }
                String formatted = ty.isEmpty() ? msg : ty + ": " + msg;
                return HttpEgress.classifyGenericStatus(resp, formatted);
            }
        } catch (IllegalArgumentException _) {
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
        if (Boolean.TRUE.equals(image.get())) {
            kinds.add("image");
        }
        if (Boolean.TRUE.equals(document.get())) {
            kinds.add("document");
        }
        return kinds;
    }

    /** The levels a request can set (§7.1). A level goes out together with adaptive thinking. */
    private static @Nullable List<ReasoningEffort> publishedEfforts(
            JsonValue.JsonObject capabilities) {
        JsonValue.JsonObject effort = capabilities.getObject("effort").orElse(null);
        JsonValue.JsonObject types =
                capabilities.getObject(THINKING).flatMap(t -> t.getObject("types")).orElse(null);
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

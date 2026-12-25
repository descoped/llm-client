package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.Decider;
import io.descoped.llm.client.DecisionCapabilities;
import io.descoped.llm.client.DecisionRequest;
import io.descoped.llm.client.DecisionResponse;
import io.descoped.llm.client.Decisions;
import io.descoped.llm.client.Embedder;
import io.descoped.llm.client.EmbeddingRequest;
import io.descoped.llm.client.EmbeddingResponse;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.ImageGenerator;
import io.descoped.llm.client.ImageRequest;
import io.descoped.llm.client.ImageResponse;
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
import io.descoped.llm.client.ResponseFormat;
import io.descoped.llm.client.Role;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.ToolChoice;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.Transcriber;
import io.descoped.llm.client.TranscriptionRequest;
import io.descoped.llm.client.TranscriptionResponse;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.stream.Collectors;
import org.jspecify.annotations.Nullable;

/**
 * Vendor OpenAI Responses API adapter ({@code /v1/responses}, {@code spec/v0.3.md} §7). Beside its
 * chat it gives out a {@link Decider} over OpenAI's decision route ({@code spec/v0.3.md} §7.6,
 * OpenAI).
 */
public final class OpenAiResponsesProvider implements Provider {
    /** Default OpenAI API base URL. */
    public static final String DEFAULT_BASE_URL = "https://api.openai.com";

    private static final Set<ChatCapability> DEFAULT_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ChatCapability.STREAMING,
                            ChatCapability.TOOL_USE,
                            ChatCapability.STRUCTURED_OUTPUTS,
                            ChatCapability.PROMPT_CACHING,
                            ChatCapability.WEB_SEARCH,
                            ChatCapability.CODE_EXECUTION,
                            ChatCapability.MCP,
                            ChatCapability.TOOL_SEARCH,
                            ChatCapability.COMPUTER_USE,
                            ChatCapability.FILE_SEARCH,
                            ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES,
                            ChatCapability.LATER_SYSTEM_MESSAGE));

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final HttpEgress egress;
    private final Set<ChatCapability> capabilities;
    private final ProviderLifecycle lifecycle;
    private final Chat chat = new ResponsesChat();
    private final Decider decider = new OpenAiDecider();

    /**
     * Constructs an OpenAI Responses provider adapter.
     *
     * @param profile validated OpenAI profile
     * @param authMode projected auth mode
     * @param authApplier scoped auth header applier
     * @param options client options
     */
    public OpenAiResponsesProvider(
            ProviderProfile profile,
            ProviderAuthMode authMode,
            AdapterSupport.AuthHeaderApplier authApplier,
            ClientOptions options) {
        this.profile = Objects.requireNonNull(profile, "profile");
        this.authMode = Objects.requireNonNull(authMode, "authMode");
        this.authApplier = Objects.requireNonNull(authApplier, "authApplier");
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

    private URI endpointUri() {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1/responses");
    }

    private URI decisionsUri() {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1/decisions");
    }

    private URI modelsUri() {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1/models");
    }

    @Override
    public String name() {
        return profile.id();
    }

    @Override
    public ProviderKind kind() {
        return ProviderKind.OPENAI;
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
    private final class ResponsesChat implements Chat {
        @Override
        public Set<ChatCapability> capabilities() {
            return capabilities;
        }

        @Override
        public int minOutputTokens() {
            return 16;
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, false, cancel);
            McpTokens.Slots tokens = new McpTokens.Slots();
            JsonValue.JsonObject wire = buildBody(request, false, tokens);
            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.dispatch(model, OpenAiResponsesProvider::readCounts)
                            .with(tokens::copies),
                    // Built at each attempt, once it is admitted: an MCP server's token is read
                    // then (spec §6.2.1).
                    () -> postRequest(endpointUri(), "application/json", tokens.encode(wire)),
                    resp -> VendorErrors.openAiDialect(resp, model),
                    body -> parseBody(AdapterSupport.readAnswer(body, "Responses"), model),
                    LlmResponse::usage);
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, true, cancel);
            McpTokens.Slots tokens = new McpTokens.Slots();
            JsonValue.JsonObject wire = buildBody(request, true, tokens);
            HttpEgress.StreamHead head =
                    egress.stream(
                            cancel,
                            HttpEgress.CallSpec.dispatchStream(request.model())
                                    .with(tokens::copies),
                            // Built at each attempt, once it is admitted: an MCP server's token is
                            // read then (spec §6.2.1).
                            () -> {
                                byte[] payload = tokens.encode(wire);
                                HttpRequest.Builder rb =
                                        HttpEgress.newRequestBuilder(endpointUri())
                                                .header("content-type", "application/json")
                                                .header("accept", "text/event-stream")
                                                .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
                                authApplier.apply(rb);
                                return rb.build();
                            },
                            resp -> VendorErrors.openAiDialect(resp, request.model()));

            List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
            ResponsesStreamTranslator translator = new ResponsesStreamTranslator(request.model());
            return egress.openSseStream(head, initial, cancel, translator);
        }
    }

    private HttpRequest postRequest(URI uri, String contentType, byte[] payload) {
        HttpRequest.Builder rb =
                HttpEgress.newRequestBuilder(uri)
                        .header("content-type", contentType)
                        .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
        authApplier.apply(rb);
        return rb.build();
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        lifecycle.enter(cancel);
        return egress.unary(
                cancel,
                HttpEgress.CallSpec.listModels(),
                // Built at each attempt, once it is admitted (spec §6.2.1).
                () -> {
                    HttpRequest.Builder rb = HttpEgress.newRequestBuilder(modelsUri()).GET();
                    authApplier.apply(rb);
                    return rb.build();
                },
                resp -> VendorErrors.openAiDialect(resp, ""),
                body -> AdapterSupport.parseOpenAiModelsList(ProviderKind.OPENAI, body),
                _ -> null);
    }

    @Override
    public Optional<Decider> decider() {
        return Optional.of(decider);
    }

    /** The decider this provider gives out; closing the provider ends it. */
    private final class OpenAiDecider implements Decider {
        @Override
        public DecisionCapabilities capabilities() {
            return OpenAiDecisions.CAPABILITIES;
        }

        @Override
        public DecisionResponse decide(DecisionRequest request, CancellationToken cancel) {
            Objects.requireNonNull(request, "request");
            lifecycle.enter(cancel);
            Decisions.checkRequest(request, OpenAiDecisions.CAPABILITIES);
            OpenAiDecisions.checkState(request);
            JsonValue.JsonObject body = OpenAiDecisions.requestBody(request);
            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.decide(model, SystemOneProvider::readUsage),
                    // Built at each attempt, once it is admitted (spec §6.2.1).
                    () ->
                            postRequest(
                                    decisionsUri(),
                                    "application/json",
                                    AdapterSupport.jsonBody(body)),
                    resp -> OpenAiDecisions.classifyError(resp, model),
                    raw -> parseDecisionAnswer(request, raw),
                    SystemOneProvider::callUsage);
        }
    }

    /**
     * The answer to {@code request} in the body of a {@code 2xx} answer from OpenAI's decision
     * route ({@code spec/v0.3.md} §7.6, OpenAI): {@link Decisions#parse} for {@link
     * ProviderKind#OPENAI}.
     *
     * @param request the request the body answers
     * @param raw the body
     * @return the answers, one per question in the order asked
     */
    public static DecisionResponse parseDecisionAnswer(DecisionRequest request, byte[] raw) {
        return OpenAiDecisions.parseAnswer(request, raw);
    }

    @Override
    public Optional<Embedder> embedder() {
        return Optional.of(new HttpEmbedder(new Calls()));
    }

    @Override
    public Optional<Transcriber> transcriber() {
        return Optional.of(new HttpTranscriber(new Calls()));
    }

    @Override
    public Optional<ImageGenerator> imageGenerator() {
        return Optional.of(new HttpImageGenerator(new Calls()));
    }

    @Override
    public void close() {
        lifecycle.close();
    }

    /** The provider as its embedder, its transcriber and its image generator see it. */
    private final class Calls
            implements HttpEmbedder.Connection,
                    HttpTranscriber.Connection,
                    HttpImageGenerator.Connection {
        @Override
        public ProviderKind kind() {
            return profile.kind();
        }

        @Override
        public HttpEgress egress() {
            return egress;
        }

        @Override
        public void checkNotClosed() {
            lifecycle.checkNotClosed();
        }

        @Override
        public URI uri(String model) {
            return URI.create(profile.baseUrl().orElse(DEFAULT_BASE_URL) + "/v1/embeddings");
        }

        @Override
        public JsonValue.JsonObject body(EmbeddingRequest request) {
            return Embeddings.openAiBody(request, "base64", null);
        }

        @Override
        public HttpRequest post(URI uri, byte[] body) {
            return postRequest(uri, "application/json", body);
        }

        @Override
        public LlmProviderError classifyEmbeddingError(
                HttpEgress.ErrorResponse resp, String model) {
            return Embeddings.openAiError(resp, model);
        }

        @Override
        public LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
            return VendorErrors.openAiDialect(resp, model);
        }

        @Override
        public EmbeddingResponse read(byte[] body, EmbeddingRequest request) {
            return OpenAiChatProvider.parseEmbeddings(kind(), body, request);
        }

        @Override
        public @Nullable TokenUsage readEmbeddingUsage(JsonValue.JsonObject answer) {
            return HttpEmbedder.callUsage(Embeddings.openAiUsage(answer));
        }

        @Override
        public URI transcriptionUri(String model) {
            return URI.create(
                    profile.baseUrl().orElse(DEFAULT_BASE_URL) + "/v1/audio/transcriptions");
        }

        @Override
        public CallBody transcriptionBody(
                TranscriptionRequest request, Transcriptions.Audio audio) {
            return Transcriptions.openAiBody(request, audio, "languages[]");
        }

        @Override
        public HttpRequest post(URI uri, CallBody body) {
            return postRequest(uri, body.contentType(), body.encode());
        }

        @Override
        public TranscriptionResponse readTranscript(byte[] body, String model) {
            return OpenAiChatProvider.parseTranscript(kind(), body, model);
        }

        @Override
        public @Nullable TokenUsage readTranscriptUsage(JsonValue.JsonObject answer) {
            return HttpTranscriber.callUsage(Transcriptions.openAiUsage(answer));
        }

        @Override
        public URI imageUri(ImageRequest request) {
            return URI.create(
                    profile.baseUrl().orElse(DEFAULT_BASE_URL)
                            + (request.images().isEmpty()
                                    ? "/v1/images/generations"
                                    : "/v1/images/edits"));
        }

        @Override
        public CallBody imageBody(ImageRequest request) {
            return Images.openAiBody(request);
        }

        @Override
        public LlmProviderError classifyImageError(
                HttpEgress.ErrorResponse resp, String model) {
            return classifyError(resp, model);
        }

        @Override
        public ImageResponse readImages(byte[] body, String model) {
            return OpenAiChatProvider.parseImages(kind(), body, model);
        }

        @Override
        public @Nullable TokenUsage readImageUsage(JsonValue.JsonObject answer) {
            return HttpImageGenerator.callUsage(Images.openAiUsage(answer));
        }
    }

    /** The entries of {@code tools} for a provider tool: one per MCP server, one for any other. */
    private static List<JsonValue> wireProviderTool(ProviderTool tool, McpTokens.Slots tokens) {
        return switch (tool) {
            case ProviderTool.WebSearch(_, var allowed, var blocked, var location, _) -> {
                JsonValue.JsonObject.Builder wire =
                        JsonValue.objectBuilder().put("type", "web_search");
                JsonValue.JsonObject.Builder domains = JsonValue.objectBuilder();
                AdapterSupport.putDomains(domains, "allowed_domains", allowed);
                AdapterSupport.putDomains(domains, "blocked_domains", blocked);
                JsonValue.JsonObject filters = domains.build();
                if (!filters.isEmpty()) {
                    wire.put("filters", filters);
                }
                AdapterSupport.putLocation(wire, location);
                yield List.of(wire.build());
            }
            // Refused pre-flight (spec §2.5 step 5): OpenAI has no such tool.
            case ProviderTool.WebFetch _ ->
                    throw new LlmProviderError.CapabilityUnsupported(ChatCapability.WEB_FETCH)
                            .toException();
            case ProviderTool.CodeExecution(var container) ->
                    List.of(
                            JsonValue.objectBuilder()
                                    .put("type", "code_interpreter")
                                    .put(
                                            "container",
                                            container != null
                                                    ? JsonValue.of(container)
                                                    : JsonValue.objectBuilder()
                                                            .put("type", "auto")
                                                            .build())
                                    .build());
            case ProviderTool.FileSearch(var stores, var maxResults, var filter) -> {
                JsonValue.JsonObject.Builder wire =
                        JsonValue.objectBuilder()
                                .put("type", "file_search")
                                .put("vector_store_ids", JsonValue.fromJava(stores));
                if (maxResults != null) {
                    wire.put("max_num_results", maxResults.longValue());
                }
                if (filter != null) {
                    wire.put("filters", filter);
                }
                yield List.of(wire.build());
            }
            case ProviderTool.Mcp(var servers) -> {
                List<JsonValue> entries = new ArrayList<>(servers.size());
                for (McpServer server : servers) {
                    JsonValue.JsonObject.Builder entry =
                            JsonValue.objectBuilder()
                                    .put("type", "mcp")
                                    .put("server_label", server.name())
                                    .put("server_url", server.url());
                    String token = tokens.slot(server, "");
                    if (token != null) {
                        entry.put("authorization", token);
                    }
                    List<String> allowed = server.allowedTools();
                    if (allowed != null) {
                        entry.put("allowed_tools", JsonValue.fromJava(allowed));
                    }
                    if (Boolean.TRUE.equals(server.deferLoading())) {
                        entry.put("defer_loading", true);
                    }
                    // Naming the server is the caller's consent (spec §7).
                    entries.add(entry.put("require_approval", "never").build());
                }
                yield entries;
            }
            case ProviderTool.ToolSearch _ ->
                    List.of(JsonValue.objectBuilder().put("type", "tool_search").build());
        };
    }

    /** What OpenAI adds to its answer only when asked: what the tool found. */
    private static Optional<JsonValue> includeOf(ProviderTool tool) {
        return switch (tool) {
            case ProviderTool.CodeExecution _ ->
                    Optional.of(JsonValue.of("code_interpreter_call.outputs"));
            case ProviderTool.FileSearch _ ->
                    Optional.of(JsonValue.of("file_search_call.results"));
            case ProviderTool.WebTool _, ProviderTool.Mcp _, ProviderTool.ToolSearch _ ->
                    Optional.empty();
        };
    }

    private static Optional<Citation> parseAnnotation(JsonValue.JsonObject annotation) {
        return switch (annotation.getString("type").orElse("")) {
            case "url_citation" -> AdapterSupport.urlCitation(annotation);
            case "file_citation" -> fileCitation(annotation, null, null, null);
            case "container_file_citation" -> {
                Long start = AdapterSupport.tokenCount(annotation, "start_index").orElse(null);
                Long end = AdapterSupport.tokenCount(annotation, "end_index").orElse(null);
                boolean placed = start != null && end != null && start < end;
                yield fileCitation(
                        annotation,
                        AdapterSupport.nonEmpty(annotation, "container_id").orElse(null),
                        placed ? start : null,
                        placed ? end : null);
            }
            default -> Optional.empty();
        };
    }

    /** A file OpenAI names by its id, empty without one. */
    private static Optional<Citation> fileCitation(
            JsonValue.JsonObject annotation,
            @Nullable String containerId,
            @Nullable Long start,
            @Nullable Long end) {
        String title = AdapterSupport.nonEmpty(annotation, "filename").orElse(null);
        return AdapterSupport.nonEmpty(annotation, "file_id")
                .map(
                        fileId ->
                                new Citation(
                                        null, fileId, containerId, title, null, null, start, end,
                                        null));
    }

    /** The name of a computer call, which has none on the wire. */
    private static final String COMPUTER = "computer";
    private static final String AN_ITEM = "an OpenAI output item";
    private static final String A_PART = "a part of an OpenAI message";
    private static final String FUNCTION_CALL = "function_call";
    private static final String ARGUMENTS = "arguments";
    private static final String PHASE = "phase";

    /** What a {@code computer_call} item asks for, empty when it was cut off. */
    private static Optional<JsonValue.JsonObject> computerInput(JsonValue.JsonObject item) {
        if ("incomplete".equals(item.getString("status").orElse(null))) {
            return Optional.empty();
        }
        JsonValue.JsonObject.Builder input = JsonValue.objectBuilder();
        // OpenAI sends a finished call without actions at times, and refuses it back without the
        // list.
        input.put(
                "actions",
                item.optional("actions").filter(v -> !v.isNull()).orElse(JsonValue.array()));
        item.optional("pending_safety_checks")
                .filter(checks -> !checks.isNull())
                .ifPresent(checks -> input.put("pending_safety_checks", checks));
        return Optional.of(input.build());
    }

    /** The answer to a computer call; pre-flight has checked that it is one image. */
    private static JsonValue computerScreenshot(List<ContentBlock.Media> media) {
        if (media.size() == 1 && media.getFirst() instanceof ContentBlock.Image(var source)) {
            return JsonValue.objectBuilder()
                    .put("type", "computer_screenshot")
                    .put("image_url", AdapterSupport.mediaUrl(source))
                    .build();
        }
        throw new LlmProviderError.Internal("the result of a computer call is not one image")
                .toException();
    }

    private static JsonValue.JsonObject buildBody(
            LlmRequest request, boolean stream, McpTokens.Slots tokens) {
        AdapterSupport.Conversation conversation =
                AdapterSupport.splitOpeningSystem(request.messages());
        Map<String, String> toolsets = AdapterSupport.toolsetsById(request.messages());
        List<JsonValue> inputItems = new ArrayList<>();

        // `instructions` takes one text: every further opening message starts the input.
        List<Message> inputMessages =
                request.messages()
                        .subList(
                                Math.min(1, conversation.opening().size()),
                                request.messages().size());
        for (Message msg : inputMessages) {
            String roleStr =
                    switch (msg.role()) {
                        case USER -> "user";
                        case ASSISTANT -> "assistant";
                        case SYSTEM -> "system";
                    };
            String textPartType = msg.role() == Role.ASSISTANT ? "output_text" : "input_text";
            List<JsonValue> pendingParts = new ArrayList<>();
            String pendingPhase = null;

            for (ContentBlock block : msg.content()) {
                switch (block) {
                    // Only Gemini reads a signature, and without a text nothing else is there.
                    case ContentBlock.Text(var text, _, _, var signature)
                            when text.isEmpty() && signature != null -> {}
                    case ContentBlock.Text(var text, _, var blockPhase, _) -> {
                        // OpenAI asks for the phase of every assistant message back (spec §7).
                        String phase = msg.role() == Role.ASSISTANT ? blockPhase : null;
                        if (!Objects.equals(phase, pendingPhase)) {
                            flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                            pendingPhase = phase;
                        }
                        pendingParts.add(
                                JsonValue.objectBuilder()
                                        .put("type", textPartType)
                                        .put("text", text)
                                        .build());
                    }
                    case ContentBlock.Media media -> pendingParts.add(mediaPart(media));
                    case ContentBlock.ToolUse(var id, _, var input, _, var toolset, _)
                            when AdapterSupport.OPENAI_COMPUTER_CALL.equals(toolset) -> {
                        flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                        inputItems.add(
                                AdapterSupport.startingWith(input)
                                        .put("type", AdapterSupport.OPENAI_COMPUTER_CALL)
                                        .put("call_id", id)
                                        .build());
                    }
                    case ContentBlock.ToolUse(var id, var name, var input, _, _, var namespace) -> {
                        flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                        String args = AdapterSupport.jsonInString(input);
                        JsonValue.JsonObject.Builder item =
                                JsonValue.objectBuilder()
                                        .put("type", "function_call")
                                        .put("call_id", id)
                                        .put("name", name)
                                        .put("arguments", args);
                        // OpenAI refuses a loaded tool's call without its namespace (spec §7).
                        if (namespace != null) {
                            item.put("namespace", namespace);
                        }
                        inputItems.add(item.build());
                    }
                    case ContentBlock.ToolResult(var toolUseId, _, _, var media, var data)
                            when AdapterSupport.OPENAI_COMPUTER_CALL.equals(
                                    toolsets.get(toolUseId)) -> {
                        flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                        inputItems.add(
                                AdapterSupport.startingWith(data)
                                        .put("type", "computer_call_output")
                                        .put("call_id", toolUseId)
                                        .put("output", computerScreenshot(media))
                                        .build());
                    }
                    case ContentBlock.ToolResult(
                                    var toolUseId, var output, var isError, var media, var data) -> {
                        flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                        JsonValue wireOut =
                                AdapterSupport.toolResultOutput(
                                        output,
                                        isError,
                                        "input_text",
                                        media.stream()
                                                .map(OpenAiResponsesProvider::mediaPart)
                                                .toList());
                        inputItems.add(
                                AdapterSupport.startingWith(data)
                                        .put("type", "function_call_output")
                                        .put("call_id", toolUseId)
                                        .put("output", wireOut)
                                        .build());
                    }
                    case ContentBlock.Thinking(var text, _, var encrypted, var provider) -> {
                        boolean isForeign = provider != null && provider != ProviderKind.OPENAI;
                        if (isForeign || (text.isEmpty() && encrypted == null)) {
                            continue;
                        }
                        flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                        JsonValue.JsonObject.Builder item =
                                JsonValue.objectBuilder().put("type", "reasoning");
                        if (!text.isEmpty()) {
                            item.put(
                                    "summary",
                                    JsonValue.array(
                                            JsonValue.objectBuilder()
                                                    .put("type", "summary_text")
                                                    .put("text", text)
                                                    .build()));
                        } else {
                            item.put("summary", JsonValue.array());
                        }
                        if (encrypted != null) {
                            item.put("encrypted_content", encrypted);
                        }
                        inputItems.add(item.build());
                    }
                    case ContentBlock.RedactedThinking _ -> {}
                    case ContentBlock.ProviderTool(var provider, var data) -> {
                        if (provider == ProviderKind.OPENAI) {
                            flushParts(roleStr, pendingPhase, pendingParts, inputItems);
                            inputItems.add(data);
                        }
                    }
                }
            }
            flushParts(roleStr, pendingPhase, pendingParts, inputItems);
        }

        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("input", JsonValue.array(inputItems))
                        .put("max_output_tokens", request.maxTokens())
                        .put("store", false)
                        .put("stream", stream);

        if (!conversation.opening().isEmpty()) {
            body.put("instructions", conversation.opening().getFirst());
        }

        if (!request.tools().isEmpty()
                || !request.providerTools().isEmpty()
                || request.computerUse() != null) {
            List<JsonValue> tools = new ArrayList<>();
            for (ToolDefinition t : request.tools()) {
                JsonValue.JsonObject.Builder tool =
                        JsonValue.objectBuilder()
                                .put("type", "function")
                                .put("name", t.name())
                                .put("description", t.description())
                                .put("parameters", t.inputSchema())
                                .put("strict", AdapterSupport.strict(t));
                if (Boolean.TRUE.equals(t.deferLoading())) {
                    tool.put("defer_loading", true);
                }
                tools.add(tool.build());
            }
            for (ProviderTool tool : request.providerTools()) {
                tools.addAll(wireProviderTool(tool, tokens));
                // OpenAI limits the calls of all its tools together; pre-flight keeps search the
                // only one.
                if (tool instanceof ProviderTool.WebSearch(var maxUses, _, _, _, _)
                        && maxUses != null) {
                    body.put("max_tool_calls", maxUses.longValue());
                }
            }
            if (request.computerUse() != null) {
                tools.add(JsonValue.objectBuilder().put("type", "computer").build());
            }
            body.put("tools", JsonValue.array(tools));
            List<JsonValue> include =
                    request.providerTools().stream()
                            .flatMap(tool -> includeOf(tool).stream())
                            .toList();
            if (!include.isEmpty()) {
                body.put("include", JsonValue.array(include));
            }
        }

        if (request.toolChoice() != null) {
            JsonValue wireTc =
                    switch (request.toolChoice()) {
                        case ToolChoice.Auto _ -> JsonValue.of("auto");
                        case ToolChoice.None _ -> JsonValue.of("none");
                        case ToolChoice.Required _ -> JsonValue.of("required");
                        case ToolChoice.Tool(var name) ->
                                JsonValue.objectBuilder()
                                        .put("type", "function")
                                        .put("name", name)
                                        .build();
                    };
            body.put("tool_choice", wireTc);
        }

        switch (request.responseFormat()) {
            case ResponseFormat.Auto _ -> {}
            case ResponseFormat.JsonSchema(var name, var schema) ->
                    body.put(
                            "text",
                            JsonValue.objectBuilder()
                                    .put(
                                            "format",
                                            JsonValue.objectBuilder()
                                                    .put("type", "json_schema")
                                                    .put("name", name)
                                                    .put("schema", schema)
                                                    .put("strict", true)
                                                    .build())
                                    .build());
        }

        if (request.sampling().temperature() != null) {
            body.put("temperature", request.sampling().temperature());
        }
        if (request.sampling().topP() != null) {
            body.put("top_p", request.sampling().topP());
        }
        if (request.reasoning() != null) {
            body.put(
                    "reasoning",
                    JsonValue.objectBuilder()
                            .put("effort", request.reasoning().wireValue())
                            .build());
        }

        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    /** An image or a document as one content part. */
    private static JsonValue mediaPart(ContentBlock.Media media) {
        return switch (media) {
            case ContentBlock.Image(var source) ->
                    JsonValue.objectBuilder()
                            .put("type", "input_image")
                            .put("image_url", AdapterSupport.mediaUrl(source))
                            .build();
            // The API refuses a filename next to file_url, and file data without one.
            case ContentBlock.Document(MediaSource.Url(var url), _) ->
                    JsonValue.objectBuilder()
                            .put("type", "input_file")
                            .put("file_url", url)
                            .build();
            case ContentBlock.Document(MediaSource.Base64 source, var filename) ->
                    JsonValue.objectBuilder()
                            .put("type", "input_file")
                            .put(
                                    "filename",
                                    filename != null
                                            ? filename
                                            : AdapterSupport.DEFAULT_DOCUMENT_NAME)
                            .put("file_data", AdapterSupport.mediaUrl(source))
                            .build();
        };
    }

    private static void flushParts(
            String roleStr,
            @Nullable String phase,
            List<JsonValue> parts,
            List<JsonValue> inputItems) {
        if (!parts.isEmpty()) {
            JsonValue.JsonObject.Builder item =
                    JsonValue.objectBuilder()
                            .put("type", "message")
                            .put("role", roleStr)
                            .put("content", JsonValue.array(List.copyOf(parts)));
            if (phase != null) {
                item.put(PHASE, phase);
            }
            inputItems.add(item.build());
            parts.clear();
        }
    }

    private static final UsageForm USAGE_FORM =
            new UsageForm(
                    OpenAiResponsesProvider::usageCounts,
                    Map.of(
                            "input_tokens", List.of(),
                            "output_tokens", List.of(),
                            "input_tokens_details", List.of("cached_tokens", "cache_write_tokens")));

    /** The counts of a response object. */
    private static @Nullable TokenUsage readCounts(JsonValue.JsonObject response) {
        return usageCounts(response.getObject("usage").orElseGet(JsonValue::emptyObject));
    }

    private static @Nullable TokenUsage usageCounts(JsonValue.JsonObject usage) {
        return AdapterSupport.reported(
                new TokenUsage(
                        AdapterSupport.tokenCount(usage, "input_tokens").orElse(null),
                        // OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count.
                        AdapterSupport.tokenCount(usage, "output_tokens").orElse(null),
                        AdapterSupport.countIn(usage, "input_tokens_details", "cached_tokens"),
                        AdapterSupport.countIn(usage, "input_tokens_details", "cache_write_tokens"),
                        null,
                        JsonValue.emptyObject()));
    }

    /** The id of a call's item: its {@code call_id}, else its {@code id}, else a minted one (spec §7). */
    private static String callId(JsonValue.JsonObject item) {
        return AdapterSupport.nonEmpty(item, "call_id")
                .or(() -> AdapterSupport.nonEmpty(item, "id"))
                .orElseGet(() -> "openai-call:" + UUID.randomUUID());
    }

    /**
     * Refuses a response that has not ended, such as a queued or a cancelled one; one without a
     * status has (spec §7).
     */
    private static void checkEnded(String status) {
        if (!status.isEmpty() && !"completed".equals(status) && !"incomplete".equals(status)) {
            throw new LlmProviderError.Parse(
                            "the Responses answer is not final: its status is " + status)
                    .toException();
        }
    }

    /**
     * Adds a message item's text and refusal parts, and tells whether it has a refusal. A part of
     * another type cannot go back on its own, so it fails the call (spec §7).
     */
    private static boolean addMessage(JsonValue.JsonObject item, List<ContentBlock> content) {
        boolean refused = false;
        String phase = AdapterSupport.nonEmpty(item, PHASE).orElse(null);
        for (JsonValue value : item.getArray("content").map(JsonValue.JsonArray::elements).orElse(List.of())) {
            JsonValue.JsonObject part = AdapterSupport.jsonEntry(value, A_PART);
            String type = AdapterSupport.entryType(part, A_PART);
            switch (type) {
                case "output_text" -> {
                    String text = AdapterSupport.stringText(part, "an OpenAI output_text part");
                    if (!text.isEmpty()) {
                        content.add(
                                new ContentBlock.Text(
                                        text,
                                        AdapterSupport.citations(
                                                part,
                                                "annotations",
                                                OpenAiResponsesProvider::parseAnnotation),
                                        phase,
                                        null));
                    }
                }
                case "refusal" -> {
                    refused = true;
                    addRefusal(part, phase, content);
                }
                default ->
                        throw new LlmProviderError.Parse(
                                        "an OpenAI message has a part of type "
                                                + type
                                                + ", which the client does not know")
                                .toException();
            }
        }
        return refused;
    }

    /** Adds the text of a refusal, an item or a message part, when it has one. */
    private static void addRefusal(
            JsonValue.JsonObject refusal, @Nullable String phase, List<ContentBlock> content) {
        AdapterSupport.nonEmpty(refusal, "refusal")
                .ifPresent(text -> content.add(new ContentBlock.Text(text, List.of(), phase, null)));
    }

    /** The text of an item's parts in a field, joined with a line break. */
    private static String joinedParts(JsonValue.JsonObject item, String field) {
        return item.getArray(field).map(JsonValue.JsonArray::elements).orElse(List.of()).stream()
                .flatMap(part -> part.asObject().flatMap(p -> p.getString("text")).stream())
                .collect(Collectors.joining("\n"));
    }

    /**
     * A reasoning item: its text, which is its {@code content}, or its {@code summary} when that has
     * none (spec §7), and its encrypted value; empty when it has neither.
     */
    private static Optional<ContentBlock.Thinking> reasoning(JsonValue.JsonObject item) {
        String content = joinedParts(item, "content");
        String text = content.isEmpty() ? joinedParts(item, "summary") : content;
        String encrypted = AdapterSupport.nonEmpty(item, "encrypted_content").orElse(null);
        return text.isEmpty() && encrypted == null
                ? Optional.empty()
                : Optional.of(
                        new ContentBlock.Thinking(
                                text,
                                null,
                                encrypted,
                                encrypted == null ? null : ProviderKind.OPENAI));
    }

    private static LlmResponse parseBody(JsonValue.JsonObject obj, String fallbackModel) {
        List<ContentBlock> content = new ArrayList<>();
        boolean sawRefusal = false;
        boolean sawToolCall = false;
        // A function_call cut off (incomplete, or arguments not an object): the stream leaves it
        // open.
        boolean sawCutCall = false;
        String status = obj.getString("status").orElse("");
        if ("failed".equals(status)) {
            throw failedResponseError(obj, fallbackModel).toException();
        }
        Optional<JsonValue.JsonObject> error = obj.getObject("error");
        if (error.isPresent()) {
            throw errorObject(error.get(), fallbackModel).toException();
        }
        checkEnded(status);
        boolean isIncomplete = "incomplete".equals(status);

        List<JsonValue> outputs =
                obj.getArray("output")
                        .orElseThrow(() -> AdapterSupport.noAnswer("Responses", "output"))
                        .elements();
        for (JsonValue itemVal : outputs) {
            JsonValue.JsonObject item = AdapterSupport.jsonEntry(itemVal, AN_ITEM);
            switch (AdapterSupport.entryType(item, AN_ITEM)) {
                case "message" -> sawRefusal |= addMessage(item, content);
                case "reasoning" -> reasoning(item).ifPresent(content::add);
                case "function_call" -> {
                    // A cut-off call can only be the last one: the stream fails a later start
                    // as overlapping_tool_use_start (spec §7).
                    if (sawCutCall) {
                        throw new LlmProviderError.Parse(
                                        "OpenAI function_call item after a cut-off"
                                                + " function_call")
                                .toException();
                    }
                    String id = callId(item);
                    String name = item.getString("name").orElse("");
                    String argsStr = AdapterSupport.toolArguments(item.get("arguments"));
                    Optional<JsonValue.JsonObject> parsed = toolArgsObject(argsStr);
                    if ("incomplete".equals(item.getString("status").orElse(null))
                            || parsed.isEmpty()) {
                        sawCutCall = true;
                        break;
                    }
                    JsonValue.JsonObject input = parsed.get();
                    sawToolCall = true;
                    content.add(
                            new ContentBlock.ToolUse(
                                    id,
                                    name,
                                    input,
                                    null,
                                    null,
                                    AdapterSupport.nonEmpty(item, "namespace").orElse(null)));
                }
                case AdapterSupport.OPENAI_COMPUTER_CALL -> {
                    if (sawCutCall) {
                        throw new LlmProviderError.Parse(
                                        "OpenAI computer_call item after a cut-off call")
                                .toException();
                    }
                    Optional<JsonValue.JsonObject> input = computerInput(item);
                    if (input.isEmpty()) {
                        sawCutCall = true;
                        break;
                    }
                    sawToolCall = true;
                    content.add(
                            new ContentBlock.ToolUse(
                                    callId(item),
                                    COMPUTER,
                                    input.get(),
                                    null,
                                    AdapterSupport.OPENAI_COMPUTER_CALL,
                                    null));
                }
                case "refusal" -> {
                    sawRefusal = true;
                    addRefusal(item, null, content);
                }
                // Every other item is kept whole, whatever its type is (spec §7).
                default -> content.add(new ContentBlock.ProviderTool(ProviderKind.OPENAI, item));
            }
        }

        FinishReason finishReason;
        if (sawRefusal) {
            finishReason = FinishReason.filtered(SafetyCategory.SAFETY);
        } else if (isIncomplete) {
            finishReason =
                    mapIncompleteReason(
                            obj.getObject("incomplete_details")
                                    .flatMap(d -> d.getString("reason"))
                                    .orElse(null));
        } else if (sawToolCall) {
            finishReason = FinishReason.TOOL_USE;
        } else {
            finishReason = FinishReason.END_TURN;
        }
        // As the aggregator does with a call still open: dropped under max_tokens or filtered,
        // refused otherwise, since a completed response with a cut-off call contradicts itself
        // (spec §7).
        if (sawCutCall) {
            switch (finishReason) {
                case FinishReason.MaxTokens _, FinishReason.Filtered _ -> {}
                case FinishReason.EndTurn _,
                        FinishReason.ToolUse _,
                        FinishReason.StopSequence _,
                        FinishReason.Paused _,
                        FinishReason.MalformedOutput _ ->
                        throw new LlmProviderError.Parse(
                                        "OpenAI function_call cut off in a completed response")
                                .toException();
            }
        }

        String modelId = obj.getString("model").filter(s -> !s.isEmpty()).orElse(fallbackModel);
        return new LlmResponse(
                content,
                finishReason,
                USAGE_FORM.read(obj.getObject("usage")),
                modelId,
                AdapterSupport.nonEmpty(obj, "service_tier").orElse(null),
                null);
    }

    /**
     * The error of an OpenAI error object after a {@code 2xx} head: the {@code error} of an answer or of
     * a failed response, or a stream's {@code error} event.
     */
    private static LlmProviderError errorObject(JsonValue.JsonObject error, String model) {
        return VendorErrors.afterHead(
                ProviderKind.OPENAI, error, resp -> VendorErrors.openAiDialect(resp, model));
    }

    /** An {@code error} event as the error object it is: its own type is no error type. */
    private static JsonValue.JsonObject withoutType(JsonValue.JsonObject event) {
        Map<String, JsonValue> fields = new LinkedHashMap<>(event.fields());
        fields.remove("type");
        return new JsonValue.JsonObject(fields);
    }

    /** A failed response is the error it names, never an answer (spec §7). */
    private static LlmProviderError failedResponseError(JsonValue.JsonObject response, String model) {
        return response.getObject("error")
                .map(error -> errorObject(error, model))
                .orElseGet(() -> new LlmProviderError.Transient(null, "response.failed"));
    }

    private static FinishReason mapIncompleteReason(String reason) {
        if (reason == null || reason.isEmpty()) {
            return FinishReason.MAX_TOKENS;
        }
        return switch (reason) {
            case "max_output_tokens" -> FinishReason.MAX_TOKENS;
            case "content_filter" -> FinishReason.filtered(SafetyCategory.SAFETY);
            default -> FinishReason.filtered(SafetyCategory.other(reason));
        };
    }

    /**
     * Tool arguments parsed as the aggregator parses them: empty arguments and {@code null} are an
     * empty object, and empty means they are not a JSON object.
     */
    private static Optional<JsonValue.JsonObject> toolArgsObject(String args) {
        if (args.isEmpty()) {
            return Optional.of(JsonValue.emptyObject());
        }
        try {
            JsonValue parsed = AdapterSupport.parseModelJson(args);
            return parsed.isNull() ? Optional.of(JsonValue.emptyObject()) : parsed.asObject();
        } catch (IllegalArgumentException ex) {
            return Optional.empty();
        }
    }

    private static final class ResponsesStreamTranslator implements HttpEgress.Translator {
        private final String requestedModel;
        private final Map<Long, String> openItems = new HashMap<>();
        /** The joined argument deltas of each open {@code function_call}, by output index. */
        private final Map<Long, StringBuilder> callArgs = new HashMap<>();
        /** The {@code phase} of each open message, by output index. */
        private final Map<Long, String> phases = new HashMap<>();

        /** The output indexes of the open items whose text came in deltas. */
        private final Set<Long> streamed = new HashSet<>();

        /** The two forms of a reasoning item's text: the model's own, and a summary of it. */
        private enum ThinkingForm {
            CONTENT,
            SUMMARY
        }

        /**
         * The form of each open reasoning item's first delta, by output index: the other is not
         * read.
         */
        private final Map<Long, ThinkingForm> thinkingForms = new HashMap<>();

        /**
         * How many line breaks between the parts of a reasoning text are held back, by output index:
         * they go before the next delta of the item, and are dropped when no delta came (spec §7).
         */
        private final Map<Long, Integer> heldBreaks = new HashMap<>();

        private boolean sawRefusal;
        private boolean sawToolCall;
        private final StreamBlocks<Part> blocks = new StreamBlocks<>();
        /** The counts of the event that ended the answer. */
        private @Nullable TokenUsage usage;

        /** The part an event is about. */
        private record Part(long outputIndex, long contentIndex) {
            static Part of(JsonValue.JsonObject event) {
                return new Part(
                        AdapterSupport.index(event, "output_index"),
                        AdapterSupport.index(event, "content_index"));
            }
        }

        ResponsesStreamTranslator(String requestedModel) {
            this.requestedModel = requestedModel;
        }

        @Override
        public @Nullable TokenUsage usage() {
            return usage;
        }

        @Override
        public List<StreamingChunk> translate(SseEvent ev) {
            String data = ev.data().trim();
            // OpenRouter ends a stream with [DONE], after the event that ends the answer (spec §7).
            if (data.isEmpty() || "[DONE]".equals(data)) {
                return List.of();
            }
            JsonValue.JsonObject val = AdapterSupport.readEvent(data, "Responses");
            VendorErrors.refuse(
                    ProviderKind.OPENAI, val, resp -> VendorErrors.openAiDialect(resp, requestedModel));

            String eventName =
                    (ev.event() != null && !ev.event().isEmpty())
                            ? ev.event()
                            : val.getString("type").orElse("");
            if (eventName.isEmpty()) {
                return List.of();
            }

            List<StreamingChunk> chunks = new ArrayList<>();
            switch (eventName) {
                case "response.created" ->
                        val.getObject("response")
                                .flatMap(r -> r.getString("model"))
                                .filter(m -> !m.isEmpty())
                                .ifPresent(m -> chunks.add(new StreamingChunk.ModelId(m)));
                case "response.output_item.added" ->
                        val.getObject("item")
                                .ifPresent(item -> itemAdded(outputIndex(val), item, chunks));
                case "response.output_item.done" ->
                        itemDone(
                                outputIndex(val),
                                AdapterSupport.jsonEntry(val.get("item"), AN_ITEM),
                                chunks);
                case "response.output_text.delta" -> textDelta(val, chunks);
                case "response.output_text.annotation.added" -> {
                    if (blocks.isOpen(Part.of(val))) {
                        val.getObject("annotation")
                                .flatMap(OpenAiResponsesProvider::parseAnnotation)
                                .ifPresent(c -> chunks.add(new StreamingChunk.CitationChunk(c)));
                    }
                }
                case "response.refusal.delta" -> {
                    sawRefusal = true;
                    textDelta(val, chunks);
                }
                case "response.function_call_arguments.delta" -> argumentsDelta(val, chunks);
                case "response.function_call_arguments.done" -> argumentsDone(val, chunks);
                case "response.content_part.added" -> {
                    if (val.getObject("part")
                            .flatMap(part -> part.getString("type"))
                            .filter("reasoning_text"::equals)
                            .isPresent()) {
                        thinkingPart(val, "content_index", ThinkingForm.CONTENT);
                    }
                }
                case "response.reasoning_text.delta" ->
                        thinkingDelta(val, ThinkingForm.CONTENT, chunks);
                case "response.reasoning_summary_part.added" ->
                        thinkingPart(val, "summary_index", ThinkingForm.SUMMARY);
                case "response.reasoning_summary_text.delta" ->
                        thinkingDelta(val, ThinkingForm.SUMMARY, chunks);
                case "response.completed", "response.incomplete", "response.failed" -> {
                    JsonValue.JsonObject resp = val.getObject("response").orElse(val);
                    usage = readCounts(resp);
                    String status = resp.getString("status").orElse("");
                    if ("failed".equals(status) || "response.failed".equals(eventName)) {
                        throw failedResponseError(resp, requestedModel).toException();
                    }
                    checkEnded(status);
                    resp.getString("model")
                            .filter(m -> !m.isEmpty())
                            .ifPresent(m -> chunks.add(new StreamingChunk.ModelId(m)));
                    boolean incomplete =
                            "incomplete".equals(status) || "response.incomplete".equals(eventName);
                    FinishReason finishReason;
                    if (sawRefusal) {
                        finishReason = FinishReason.filtered(SafetyCategory.SAFETY);
                    } else if (incomplete) {
                        finishReason =
                                mapIncompleteReason(
                                        resp.getObject("incomplete_details")
                                                .flatMap(d -> d.getString("reason"))
                                                .orElse(null));
                    } else if (sawToolCall) {
                        finishReason = FinishReason.TOOL_USE;
                    } else {
                        finishReason = FinishReason.END_TURN;
                    }
                    chunks.add(
                            new StreamingChunk.MessageDelta(
                                    finishReason,
                                    USAGE_FORM.read(resp.getObject("usage")),
                                    AdapterSupport.nonEmpty(resp, "service_tier").orElse(null)));
                }
                case "error" -> throw errorObject(withoutType(val), requestedModel).toException();
                default -> {}
            }
            blocks.after(chunks, outputIndex(val));
            return chunks;
        }

        private static long outputIndex(JsonValue.JsonObject event) {
            return AdapterSupport.index(event, "output_index");
        }

        /** {@code response.output_item.added}: an item opens; a function call starts here. */
        private void itemAdded(
                long idx, JsonValue.JsonObject item, List<StreamingChunk> chunks) {
            String type = item.getString("type").orElse("");
            openItems.put(idx, type);
            AdapterSupport.nonEmpty(item, PHASE).ifPresent(phase -> phases.put(idx, phase));
            if (FUNCTION_CALL.equals(type)) {
                AdapterSupport.toolArguments(item.get(ARGUMENTS));
                callArgs.put(idx, new StringBuilder());
                chunks.add(functionCallStart(item));
            }
        }

        private static StreamingChunk functionCallStart(JsonValue.JsonObject item) {
            return new StreamingChunk.ToolUseStart(
                    callId(item),
                    item.getString("name").orElse(""),
                    null,
                    AdapterSupport.nonEmpty(item, "namespace").orElse(null));
        }

        /**
         * {@code response.output_item.done}: an item ends, whole, by its type. What no delta
         * brought is read from it, also when no {@code added} came before it (spec §7).
         */
        private void itemDone(long idx, JsonValue.JsonObject item, List<StreamingChunk> chunks) {
            String opened = openItems.remove(idx);
            boolean isStreamed = streamed.remove(idx);
            thinkingForms.remove(idx);
            phases.remove(idx);
            if (isStreamed) {
                sendBreaks(idx, chunks);
            }
            heldBreaks.remove(idx);
            String type =
                    opened == null || opened.isEmpty()
                            ? item.getString("type").orElse("")
                            : opened;
            switch (type) {
                case FUNCTION_CALL -> functionCallDone(idx, item, chunks);
                case AdapterSupport.OPENAI_COMPUTER_CALL -> computerCallDone(item, chunks);
                case "reasoning" ->
                        reasoning(item)
                                .ifPresent(block -> reasoningDone(block, isStreamed, chunks));
                case "message" -> {
                    List<ContentBlock> content = new ArrayList<>();
                    sawRefusal |= addMessage(item, content);
                    textDone(idx, content, isStreamed, chunks);
                }
                case "refusal" -> {
                    List<ContentBlock> content = new ArrayList<>();
                    sawRefusal = true;
                    addRefusal(item, null, content);
                    textDone(idx, content, isStreamed, chunks);
                }
                // Every other item is kept whole, whatever its type is (spec §7).
                default -> {
                    AdapterSupport.entryType(item, AN_ITEM);
                    chunks.add(new StreamingChunk.ProviderTool(ProviderKind.OPENAI, item));
                }
            }
        }

        /**
         * A function call ends, with the arguments of its item when no delta brought any. An
         * incomplete or cut-off call stays open: the aggregator discards it under max_tokens or
         * filtered and fails closed otherwise (spec §7).
         */
        private void functionCallDone(
                long idx, JsonValue.JsonObject item, List<StreamingChunk> chunks) {
            String whole = AdapterSupport.toolArguments(item.get(ARGUMENTS));
            StringBuilder pieces = callArgs.remove(idx);
            if (pieces == null) {
                chunks.add(functionCallStart(item));
            }
            String args = pieces == null ? "" : pieces.toString();
            if (args.isEmpty() && !whole.isEmpty()) {
                args = whole;
                chunks.add(new StreamingChunk.ToolUseDelta(whole));
            }
            if (!"incomplete".equals(item.getString("status").orElse(""))
                    && toolArgsObject(args).isPresent()) {
                sawToolCall = true;
                chunks.add(StreamingChunk.TOOL_USE_STOP);
            }
        }

        /** A computer call comes whole: its start, and, unless it was cut off, its input and end. */
        private void computerCallDone(JsonValue.JsonObject item, List<StreamingChunk> chunks) {
            chunks.add(
                    new StreamingChunk.ToolUseStart(
                            callId(item), COMPUTER, AdapterSupport.OPENAI_COMPUTER_CALL, null));
            Optional<JsonValue.JsonObject> input = computerInput(item);
            if (input.isPresent()) {
                sawToolCall = true;
                chunks.add(
                        new StreamingChunk.ToolUseDelta(AdapterSupport.jsonInString(input.get())));
                chunks.add(StreamingChunk.TOOL_USE_STOP);
            }
        }

        /**
         * The next part of a reasoning text begins. Unary joins the parts with a line break; so does
         * the stream (spec §7).
         */
        private void thinkingPart(JsonValue.JsonObject val, String index, ThinkingForm form) {
            long idx = outputIndex(val);
            if (thinkingForms.getOrDefault(idx, form) == form
                    && val.getLong(index).orElse(0L) > 0) {
                heldBreaks.merge(idx, 1, Integer::sum);
            }
        }

        /** A piece of a reasoning text. */
        private void thinkingDelta(
                JsonValue.JsonObject val, ThinkingForm form, List<StreamingChunk> chunks) {
            String delta = val.getString("delta").orElse("");
            long idx = outputIndex(val);
            if (!delta.isEmpty() && thinkingForms.getOrDefault(idx, form) == form) {
                thinkingForms.put(idx, form);
                streamed.add(idx);
                sendBreaks(idx, chunks);
                chunks.add(new StreamingChunk.ThinkingDelta(delta));
            }
        }

        /** Sends the line breaks held back for an item. */
        private void sendBreaks(long idx, List<StreamingChunk> chunks) {
            Integer held = heldBreaks.remove(idx);
            if (held != null) {
                chunks.addAll(
                        Collections.nCopies(held, new StreamingChunk.ThinkingDelta("\n")));
            }
        }

        /** A reasoning item ends: its text when no delta came, and its encrypted value. */
        private static void reasoningDone(
                ContentBlock.Thinking block, boolean isStreamed, List<StreamingChunk> chunks) {
            if (!isStreamed && !block.text().isEmpty()) {
                chunks.add(new StreamingChunk.ThinkingDelta(block.text()));
            }
            if (block.encrypted() != null) {
                chunks.add(new StreamingChunk.ThinkingEncrypted(ProviderKind.OPENAI, block.encrypted()));
            }
        }

        /** The text blocks of an item for which no delta came, with their citations. */
        private void textDone(
                long idx,
                List<ContentBlock> content,
                boolean isStreamed,
                List<StreamingChunk> chunks) {
            if (isStreamed) {
                return;
            }
            for (int part = 0; part < content.size(); part++) {
                if (content.get(part) instanceof ContentBlock.Text(
                        var text, var citations, var phase, _)) {
                    blocks.push(chunks, new Part(idx, part), text, phase);
                    for (Citation citation : citations) {
                        chunks.add(new StreamingChunk.CitationChunk(citation));
                    }
                }
            }
        }

        /** A piece of output text or of a refusal, into the text block of its part. */
        private void textDelta(JsonValue.JsonObject val, List<StreamingChunk> chunks) {
            AdapterSupport.nonEmpty(val, "delta")
                    .ifPresent(
                            delta -> {
                                long idx = outputIndex(val);
                                streamed.add(idx);
                                blocks.push(chunks, Part.of(val), delta, phases.get(idx));
                            });
        }

        /** A piece of a function call's arguments. */
        private void argumentsDelta(JsonValue.JsonObject val, List<StreamingChunk> chunks) {
            String delta = AdapterSupport.toolArguments(val.get("delta"));
            if (!delta.isEmpty()) {
                openCall(val).append(delta);
                chunks.add(new StreamingChunk.ToolUseDelta(delta));
            }
        }

        /** The whole arguments of a function call, sent when no delta was. */
        private void argumentsDone(JsonValue.JsonObject val, List<StreamingChunk> chunks) {
            String whole = AdapterSupport.toolArguments(val.get(ARGUMENTS));
            if (whole.isEmpty()) {
                return;
            }
            StringBuilder pieces = openCall(val);
            if (pieces.isEmpty()) {
                pieces.append(whole);
                chunks.add(new StreamingChunk.ToolUseDelta(whole));
            }
        }

        /** The argument pieces of the open function call an event is about. */
        private StringBuilder openCall(JsonValue.JsonObject val) {
            StringBuilder pieces = callArgs.get(outputIndex(val));
            if (pieces == null) {
                throw AdapterSupport.noOpenCall();
            }
            return pieces;
        }
    }
}

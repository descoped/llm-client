package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Chat;
import io.descoped.llm.client.ChatCapability;
import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ComputerUse;
import io.descoped.llm.client.ContentBlock;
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
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.SpeechRequest;
import io.descoped.llm.client.SpeechResponse;
import io.descoped.llm.client.SpeechStream;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.ToolChoice;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.Transcriber;
import io.descoped.llm.client.TranscriptionRequest;
import io.descoped.llm.client.TranscriptionResponse;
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
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/**
 * Google Gemini Developer API and Vertex AI ({@code gcp_adc}) adapter ({@code spec/v0.3.md} §7).
 */
public final class GeminiProvider implements Provider {
    /** Default Gemini Developer API base URL. */
    public static final String DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com";

    /** Vertex AI ({@code gcp_adc}) has no MCP servers in {@code generateContent} (spec §2.5). */
    private static final Set<ChatCapability> VERTEX_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ChatCapability.STREAMING,
                            ChatCapability.TOOL_USE,
                            ChatCapability.STRUCTURED_OUTPUTS,
                            ChatCapability.PROMPT_CACHING,
                            ChatCapability.WEB_SEARCH,
                            ChatCapability.WEB_FETCH,
                            ChatCapability.CODE_EXECUTION,
                            ChatCapability.COMPUTER_USE,
                            ChatCapability.FILE_SEARCH,
                            ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES));

    private static final Set<ChatCapability> DEFAULT_CAPABILITIES = withMcp(VERTEX_CAPABILITIES);

    private static Set<ChatCapability> withMcp(Set<ChatCapability> capabilities) {
        EnumSet<ChatCapability> all = EnumSet.copyOf(capabilities);
        all.add(ChatCapability.MCP);
        return Collections.unmodifiableSet(all);
    }

    /** Optional Vertex AI coordinates when using {@code gcp_adc}. */
    public record VertexTarget(String project, String location) {
        /** Compact constructor checking non-null fields. */
        public VertexTarget {
            Objects.requireNonNull(project, "project");
            Objects.requireNonNull(location, "location");
        }
    }

    // Fields of a part, in a request and in an answer.
    private static final String PARTS = "parts";
    private static final String USAGE_METADATA = "usageMetadata";
    private static final String SERVICE_TIER = "serviceTier";
    private static final String THOUGHT_KEY = "thought";
    private static final String THOUGHT_SIGNATURE = "thoughtSignature";
    private static final String FUNCTION_CALL = "functionCall";

    // Fields of an answer and of a stream's event.
    private static final String CANDIDATES_KEY = "candidates";
    private static final String FINISH_REASON_KEY = "finishReason";
    private static final String PROMPT_FEEDBACK_KEY = "promptFeedback";

    /** The vendor's name in an error. */
    private static final String VENDOR = "Gemini";

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final VertexTarget vertexTarget;
    private final HttpEgress egress;
    private final Set<ChatCapability> capabilities;
    private final ProviderLifecycle lifecycle;
    private final Chat chat = new GenerateContentChat();

    /**
     * Constructs a Gemini adapter.
     *
     * @param profile validated Gemini profile
     * @param authMode projected auth mode
     * @param authApplier scoped auth header applier
     * @param vertexTarget optional Vertex target (non-null for {@code gcp_adc})
     * @param options client options
     */
    public GeminiProvider(
            ProviderProfile profile,
            ProviderAuthMode authMode,
            AdapterSupport.AuthHeaderApplier authApplier,
            VertexTarget vertexTarget,
            ClientOptions options) {
        this.profile = Objects.requireNonNull(profile, "profile");
        this.authMode = Objects.requireNonNull(authMode, "authMode");
        this.authApplier = Objects.requireNonNull(authApplier, "authApplier");
        this.vertexTarget = vertexTarget;
        this.egress =
                new HttpEgress(
                        Objects.requireNonNull(options, "options"),
                        profile,
                        authApplier::copySecret);
        this.lifecycle = new ProviderLifecycle(egress, authApplier);
        Set<ChatCapability> published =
                authMode == ProviderAuthMode.GCP_ADC ? VERTEX_CAPABILITIES : DEFAULT_CAPABILITIES;
        this.capabilities =
                options.chatCapabilitiesOverride() != null
                        ? options.chatCapabilitiesOverride()
                        : published;
    }

    private URI endpointUri(String model, boolean stream) {
        String action = stream ? "streamGenerateContent?alt=sse" : "generateContent";
        String encodedModel = AdapterSupport.encodePathSegment(model);
        if (vertexTarget != null) {
            String defaultVertex =
                    "global".equals(vertexTarget.location())
                            ? "https://aiplatform.googleapis.com"
                            : "https://" + vertexTarget.location() + "-aiplatform.googleapis.com";
            String base = profile.baseUrl().orElse(defaultVertex);
            return URI.create(
                    base
                            + "/v1/projects/"
                            + vertexTarget.project()
                            + "/locations/"
                            + vertexTarget.location()
                            + "/publishers/google/models/"
                            + encodedModel
                            + ":"
                            + action);
        }
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1beta/models/" + encodedModel + ":" + action);
    }

    private URI modelsUri(String pageToken) {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        if (pageToken == null) {
            return URI.create(base + "/v1beta/models?pageSize=1000");
        }
        return URI.create(
                base
                        + "/v1beta/models?pageSize=1000&pageToken="
                        + AdapterSupport.encodeQueryParam(pageToken));
    }

    private HttpRequest buildGetRequest(URI uri) {
        HttpRequest.Builder rb = HttpEgress.newRequestBuilder(uri).GET();
        authApplier.apply(rb);
        return rb.build();
    }

    private HttpRequest buildHttpRequest(URI uri, byte[] payload, boolean stream) {
        return buildHttpRequest(uri, "application/json", payload, stream);
    }

    private HttpRequest buildHttpRequest(
            URI uri, String contentType, byte[] payload, boolean stream) {
        HttpRequest.Builder rb =
                HttpEgress.newRequestBuilder(uri)
                        .header("content-type", contentType)
                        .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
        if (stream) {
            rb.header("accept", "text/event-stream");
        }
        authApplier.apply(rb);
        return rb.build();
    }

    @Override
    public String name() {
        return profile.id();
    }

    @Override
    public ProviderKind kind() {
        return ProviderKind.GEMINI;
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
    private final class GenerateContentChat implements Chat {
        @Override
        public Set<ChatCapability> capabilities() {
            return capabilities;
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, false, cancel);
            McpTokens.Slots tokens = new McpTokens.Slots();
            JsonValue.JsonObject wire = buildBody(request, tokens);
            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.dispatch(model, GeminiProvider::readCounts)
                            .with(tokens::copies),
                    // Built at each attempt, once it is admitted: an MCP server's token is read
                    // then (spec §6.2.1).
                    () -> buildHttpRequest(endpointUri(model, false), tokens.encode(wire), false),
                    resp -> classifyError(resp, model),
                    body -> parseBody(readAnswer(body, VENDOR, model), model),
                    LlmResponse::usage);
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, true, cancel);
            McpTokens.Slots tokens = new McpTokens.Slots();
            JsonValue.JsonObject wire = buildBody(request, tokens);

            HttpEgress.StreamHead head =
                    egress.stream(
                            cancel,
                            HttpEgress.CallSpec.dispatchStream(request.model())
                                    .with(tokens::copies),
                            // Built at each attempt, once it is admitted: an MCP server's token is
                            // read then (spec §6.2.1).
                            () ->
                                    buildHttpRequest(
                                            endpointUri(request.model(), true),
                                            tokens.encode(wire),
                                            true),
                            resp -> classifyError(resp, request.model()));

            List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
            GeminiStreamTranslator translator = new GeminiStreamTranslator(request.model());
            return egress.openSseStream(head, initial, cancel, translator);
        }
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        lifecycle.enter(cancel);
        if (vertexTarget != null) {
            throw new LlmProviderError.Configuration(
                            "listModels is not supported for Gemini Vertex (gcp_adc)")
                    .toException();
        }

        List<ModelInfo> models = new ArrayList<>();
        Set<String> seenTokens = new HashSet<>();
        String pageToken = null;
        HttpEgress.CallSpec call = HttpEgress.CallSpec.listModels();

        for (int page = 1; page <= Provider.MAX_MODEL_LIST_PAGES; page++) {
            String token = pageToken;
            JsonValue parsed =
                    egress.unary(
                            cancel,
                            call,
                            // Built at each attempt, once it is admitted (spec §6.2.1).
                            () -> buildGetRequest(modelsUri(token)),
                            resp -> classifyError(resp, ""),
                            body -> AdapterSupport.parseJson(body, "Gemini models"),
                            _ -> null);
            JsonValue.JsonObject root =
                    parsed.asObject()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Gemini models response must be a JSON object")
                                                    .toException());
            VendorErrors.refuse(ProviderKind.GEMINI, root, resp -> classifyError(resp, ""));
            JsonValue.JsonArray items =
                    root.getArray("models")
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Gemini models response missing 'models' array")
                                                    .toException());

            for (JsonValue item : items.elements()) {
                models.add(modelInfo(item));
            }

            String next = root.getString("nextPageToken").filter(s -> !s.isEmpty()).orElse(null);
            if (next == null) {
                return List.copyOf(models);
            }
            if (!seenTokens.add(next)) {
                throw new LlmProviderError.Parse("Gemini models list repeated nextPageToken")
                        .toException();
            }
            pageToken = next;
        }

        throw new LlmProviderError.Parse(
                        "Gemini models list exceeded maximum of "
                                + Provider.MAX_MODEL_LIST_PAGES
                                + " pages")
                .toException();
    }

    /** One entry of the models list as a model (spec §7.1). */
    private static ModelInfo modelInfo(JsonValue item) {
        JsonValue.JsonObject obj =
                item.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "Gemini models entry must be an object")
                                                .toException());
        String rawName =
                obj.getString("name")
                        .filter(s -> !s.isEmpty())
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "Gemini models entry missing non-empty 'name'")
                                                .toException());
        String id = rawName.startsWith("models/") ? rawName.substring("models/".length()) : rawName;
        if (id.isEmpty()) {
            throw new LlmProviderError.Parse("Gemini models entry 'name' resolves to empty id")
                    .toException();
        }
        String displayName = obj.getString("displayName").filter(s -> !s.isEmpty()).orElse(null);
        return new ModelInfo(
                id,
                displayName,
                AdapterSupport.publishedLimit(obj, "inputTokenLimit"),
                AdapterSupport.publishedLimit(obj, "outputTokenLimit"),
                null,
                null,
                null,
                null,
                null,
                null,
                null);
    }

    /** {@inheritDoc} Empty when the credential is {@code gcp_adc}. */
    @Override
    public Optional<Embedder> embedder() {
        return vertexTarget == null
                ? Optional.of(new HttpEmbedder(new Calls()))
                : Optional.empty();
    }

    /** {@inheritDoc} Empty when the credential is {@code gcp_adc}. */
    @Override
    public Optional<Transcriber> transcriber() {
        return vertexTarget == null
                ? Optional.of(new HttpTranscriber(new Calls()))
                : Optional.empty();
    }

    /** {@inheritDoc} Empty when the credential is {@code gcp_adc}. */
    @Override
    public Optional<ImageGenerator> imageGenerator() {
        return vertexTarget == null
                ? Optional.of(new HttpImageGenerator(new Calls()))
                : Optional.empty();
    }

    /** {@inheritDoc} Empty when the credential is {@code gcp_adc}. */
    @Override
    public Optional<SpeechGenerator> speechGenerator() {
        return vertexTarget == null
                ? Optional.of(new HttpSpeechGenerator(new Calls()))
                : Optional.empty();
    }

    @Override
    public void close() {
        lifecycle.close();
    }

    /** The provider as its embedder, transcriber, image generator and speech generator see it. */
    private final class Calls
            implements HttpEmbedder.Connection,
                    HttpTranscriber.Connection,
                    HttpImageGenerator.Connection,
                    HttpSpeechGenerator.Connection {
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
            return URI.create(
                    profile.baseUrl().orElse(DEFAULT_BASE_URL)
                            + "/v1beta/models/"
                            + AdapterSupport.encodePathSegment(model)
                            + ":batchEmbedContents");
        }

        @Override
        public JsonValue.JsonObject body(EmbeddingRequest request) {
            return Embeddings.geminiBody(request);
        }

        @Override
        public HttpRequest post(URI uri, byte[] body) {
            return buildHttpRequest(uri, body, false);
        }

        @Override
        public LlmProviderError classifyEmbeddingError(
                HttpEgress.ErrorResponse resp, String model) {
            return Embeddings.geminiTextTooLong(resp, model)
                    .orElseGet(() -> classifyError(resp, model));
        }

        @Override
        public LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
            return GeminiProvider.classifyError(resp, model);
        }

        @Override
        public EmbeddingResponse read(byte[] body, EmbeddingRequest request) {
            return Embeddings.parseGemini(
                    body, request, resp -> classifyEmbeddingError(resp, request.model()));
        }

        @Override
        public @Nullable TokenUsage readEmbeddingUsage(JsonValue.JsonObject answer) {
            return HttpEmbedder.callUsage(Embeddings.geminiUsage(answer));
        }

        @Override
        public URI transcriptionUri(String model) {
            return endpointUri(model, false);
        }

        @Override
        public CallBody transcriptionBody(
                TranscriptionRequest request, Transcriptions.Audio audio) {
            return Transcriptions.geminiBody(request, audio);
        }

        @Override
        public HttpRequest post(URI uri, CallBody body) {
            return buildHttpRequest(uri, body.contentType(), body.encode(), false);
        }

        @Override
        public TranscriptionResponse readTranscript(byte[] body, String model) {
            return Transcriptions.readGemini(
                    readAnswer(body, "transcription", model), GeminiProvider::mapFinishReason);
        }

        @Override
        public @Nullable TokenUsage readTranscriptUsage(JsonValue.JsonObject answer) {
            return AdapterSupport.geminiTokenCounts(answer);
        }

        @Override
        public URI imageUri(ImageRequest request) {
            return endpointUri(request.model(), false);
        }

        @Override
        public CallBody imageBody(ImageRequest request) {
            return Images.geminiBody(request);
        }

        @Override
        public LlmProviderError classifyImageError(
                HttpEgress.ErrorResponse resp, String model) {
            return classifyError(resp, model);
        }

        @Override
        public ImageResponse readImages(byte[] body, String model) {
            return Images.readGemini(
                    readAnswer(body, "image", model), GeminiProvider::mapFinishReason);
        }

        @Override
        public @Nullable TokenUsage readImageUsage(JsonValue.JsonObject answer) {
            return AdapterSupport.geminiTokenCounts(answer);
        }

        @Override
        public URI speechUri(SpeechRequest request) {
            return endpointUri(request.model(), false);
        }

        @Override
        public CallBody speechBody(SpeechRequest request) {
            return HttpSpeechGenerator.geminiBody(request);
        }

        @Override
        public LlmProviderError classifySpeechError(
                HttpEgress.ErrorResponse resp, String model) {
            return classifyError(resp, model);
        }

        @Override
        public SpeechResponse readSpeech(
                @Nullable String contentType, byte[] body, SpeechRequest request) {
            return HttpSpeechGenerator.readGemini(
                    readAnswer(body, "speech", request.model()), GeminiProvider::mapFinishReason);
        }

        @Override
        public @Nullable TokenUsage readSpeechUsage(JsonValue.JsonObject answer) {
            return AdapterSupport.geminiTokenCounts(answer);
        }

        @Override
        public URI speechStreamUri(SpeechRequest request) {
            return endpointUri(request.model(), true);
        }

        @Override
        public HttpRequest postStream(URI uri, CallBody body) {
            return buildHttpRequest(uri, body.contentType(), body.encode(), true);
        }

        @Override
        public SpeechStream readSpeechStream(
                HttpEgress.StreamHead head,
                HttpEgress.CallSpec call,
                SpeechRequest request,
                CancellationToken cancel) {
            return egress.openSpeechStream(
                    head,
                    cancel,
                    HttpSpeechGenerator.geminiEvents(
                            GeminiProvider::mapFinishReason,
                            resp -> classifyError(resp, request.model())));
        }
    }

    /** A UUID in the text form of RFC 9562 section 4. */
    private static final Pattern UUID_TEXT =
            Pattern.compile(
                    "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}");

    /**
     * A minted id is {@code gemini:<name>:<uuid>}. The name may itself contain colons and a UUID
     * never does, so the UUID is the text after the last colon.
     */
    private static boolean isMintedGeminiId(String id) {
        if (!id.startsWith("gemini:")) {
            return false;
        }
        int lastColon = id.lastIndexOf(':');
        return lastColon > 7 && UUID_TEXT.matcher(id.substring(lastColon + 1)).matches();
    }

    private static String outboundCallId(String id) {
        if (id == null || id.isEmpty() || isMintedGeminiId(id)) {
            return null;
        }
        return id;
    }

    /** An image or a document as one part. */
    private static JsonValue blockMedia(ContentBlock.Media media) {
        return switch (media) {
            case ContentBlock.Image(var source) -> mediaPart(source, null);
            case ContentBlock.Document(var source, _) -> mediaPart(source, "application/pdf");
        };
    }

    /** A source as one part. {@code urlType} is the media type sent with a URL, when known. */
    private static JsonValue.JsonObject mediaPart(MediaSource source, @Nullable String urlType) {
        return switch (source) {
            case MediaSource.Base64(var mediaType, var data) ->
                    JsonValue.objectBuilder()
                            .put(
                                    "inlineData",
                                    JsonValue.objectBuilder()
                                            .put("mimeType", mediaType)
                                            .put("data", data)
                                            .build())
                            .build();
            case MediaSource.Url(var url) -> {
                JsonValue.JsonObject.Builder file = JsonValue.objectBuilder();
                if (urlType != null) {
                    file.put("mimeType", urlType);
                }
                yield JsonValue.objectBuilder()
                        .put("fileData", file.put("fileUri", url).build())
                        .build();
            }
        };
    }

    private static JsonValue.JsonObject buildBody(LlmRequest request, McpTokens.Slots tokens) {
        AdapterSupport.Conversation conversation =
                AdapterSupport.splitOpeningSystem(request.messages());
        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("contents", JsonValue.array(wireContents(conversation.messages())))
                        .put("generationConfig", generationConfig(request));
        if (!conversation.opening().isEmpty()) {
            List<JsonValue> parts =
                    conversation.opening().stream()
                            .<JsonValue>map(
                                    text -> JsonValue.objectBuilder().put("text", text).build())
                            .toList();
            body.put(
                    "systemInstruction",
                    JsonValue.objectBuilder().put(PARTS, JsonValue.array(parts)).build());
        }

        List<JsonValue> tools = wireTools(request, tokens);
        if (!tools.isEmpty()) {
            body.put("tools", JsonValue.array(tools));
        }
        JsonValue.JsonObject config = toolConfig(request, tools);
        if (!config.isEmpty()) {
            body.put("toolConfig", config);
        }

        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    /**
     * The {@code thoughtSignature} that Google documents for a call Gemini did not make (spec §7).
     * Gemini refuses a conversation whose first call of an answer has none.
     */
    private static final String FOREIGN_CALL_SIGNATURE = "skip_thought_signature_validator";

    /** The conversation after its opening system text, one {@code contents} entry per message. */
    private static List<JsonValue> wireContents(List<Message> messages) {
        // A function response repeats the name of the call it answers.
        Map<String, String> callNames = new HashMap<>();
        for (Message msg : messages) {
            for (ContentBlock block : msg.content()) {
                if (block instanceof ContentBlock.ToolUse(var id, var name, _, _, _, _)) {
                    callNames.put(id, name);
                }
            }
        }
        List<JsonValue> contents = new ArrayList<>();
        for (Message msg : messages) {
            String role =
                    switch (msg.role()) {
                        case USER -> "user";
                        case ASSISTANT -> "model";
                        // Refused pre-flight (spec §2.5 step 5): `contents` has no role for a
                        // later one.
                        case SYSTEM ->
                                throw new LlmProviderError.CapabilityUnsupported(
                                                ChatCapability.LATER_SYSTEM_MESSAGE)
                                        .toException();
                    };
            List<JsonValue> parts = new ArrayList<>();
            boolean called = false;
            for (ContentBlock block : msg.content()) {
                boolean isCall = block instanceof ContentBlock.ToolUse;
                wirePart(block, callNames, isCall && !called).ifPresent(parts::add);
                called |= isCall;
            }
            contents.add(
                    JsonValue.objectBuilder()
                            .put("role", role)
                            .put(PARTS, JsonValue.array(parts))
                            .build());
        }
        return contents;
    }

    /**
     * One content block as a part; empty for what Gemini is not sent back: a redacted thinking,
     * what only another provider reads, an answer's metadata and an MCP call (spec §7).
     */
    private static Optional<JsonValue> wirePart(
            ContentBlock block, Map<String, String> callNames, boolean isFirstCall) {
        return switch (block) {
            case ContentBlock.Text(var text, _, _, var signature) ->
                    Optional.of(
                            withSignature(JsonValue.objectBuilder().put("text", text), signature)
                                    .build());
            case ContentBlock.Media media -> Optional.of(blockMedia(media));
            case ContentBlock.Thinking(var text, var signature, _, var provider)
                    when provider == null || provider == ProviderKind.GEMINI ->
                    Optional.of(
                            withSignature(
                                            JsonValue.objectBuilder()
                                                    .put(THOUGHT_KEY, true)
                                                    .put("text", text),
                                            signature)
                                    .build());
            case ContentBlock.Thinking _ -> Optional.empty();
            case ContentBlock.ToolUse(var id, var name, var input, var signature, _, _) -> {
                boolean isSigned = signature != null && !signature.isEmpty();
                JsonValue.JsonObject.Builder fc = JsonValue.objectBuilder();
                String realId = outboundCallId(id);
                if (realId != null) {
                    fc.put("id", realId);
                }
                fc.put("name", name).put("args", input);
                yield Optional.of(
                        withSignature(
                                        JsonValue.objectBuilder().put(FUNCTION_CALL, fc.build()),
                                        isFirstCall && !isSigned
                                                ? FOREIGN_CALL_SIGNATURE
                                                : signature)
                                .build());
            }
            case ContentBlock.ToolResult(
                            var toolUseId, var output, var isError, var media, var data) ->
                    Optional.of(
                            functionResponse(toolUseId, output, isError, media, data, callNames));
            case ContentBlock.RedactedThinking _ -> Optional.empty();
            // The metadata of an answer is not a part, and Gemini refuses an MCP call back
            // (spec §7), so neither is sent.
            case ContentBlock.ProviderTool(var provider, var data)
                    when provider == ProviderKind.GEMINI
                            && !isMetadata(data)
                            && !isUntypedToolPart(data) ->
                    Optional.of(data);
            case ContentBlock.ProviderTool _ -> Optional.empty();
        };
    }

    /** A part with the thought signature that goes with it, when there is one. */
    private static JsonValue.JsonObject.Builder withSignature(
            JsonValue.JsonObject.Builder part, @Nullable String signature) {
        if (signature != null && !signature.isEmpty()) {
            part.put(THOUGHT_SIGNATURE, signature);
        }
        return part;
    }

    /** A tool result as a {@code functionResponse} part, named as the call it answers. */
    private static JsonValue functionResponse(
            String toolUseId,
            String output,
            boolean isError,
            List<ContentBlock.Media> media,
            JsonValue.@Nullable JsonObject data,
            Map<String, String> callNames) {
        String name = callNames.get(toolUseId);
        if (name == null) {
            throw new LlmProviderError.Configuration(
                            "unknown tool_use_id '" + toolUseId + "' in tool_result")
                    .toException();
        }
        JsonValue.JsonObject.Builder fr = JsonValue.objectBuilder();
        String realId = outboundCallId(toolUseId);
        if (realId != null) {
            fr.put("id", realId);
        }
        fr.put("name", name);
        fr.put(
                "response",
                AdapterSupport.startingWith(data)
                        .put("name", name)
                        .put(isError ? "error" : "content", output)
                        .build());
        if (!media.isEmpty()) {
            fr.put(PARTS, JsonValue.array(media.stream().map(GeminiProvider::blockMedia).toList()));
        }
        return JsonValue.objectBuilder().put("functionResponse", fr.build()).build();
    }

    /** The sampling, the thinking level and the answer's format. */
    private static JsonValue.JsonObject generationConfig(LlmRequest request) {
        JsonValue.JsonObject.Builder genCfg =
                JsonValue.objectBuilder().put("maxOutputTokens", request.maxTokens());
        Double temperature = request.sampling().temperature();
        if (temperature != null) {
            genCfg.put("temperature", temperature);
        }
        Double topP = request.sampling().topP();
        if (topP != null) {
            genCfg.put("topP", topP);
        }
        Integer topK = request.sampling().topK();
        if (topK != null) {
            genCfg.put("topK", topK.longValue());
        }
        if (request.reasoning() != null) {
            String level =
                    switch (request.reasoning()) {
                        // Refused pre-flight (spec §2.5 step 7): no Gemini level turns thinking off.
                        case NONE ->
                                throw new LlmProviderError.Configuration(
                                                "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
                                        .toException();
                        case MINIMAL -> "MINIMAL";
                        case LOW -> "LOW";
                        case MEDIUM -> "MEDIUM";
                        case HIGH -> "HIGH";
                        case XHIGH -> "XHIGH";
                        case MAX -> "MAX";
                    };
            genCfg.put(
                    "thinkingConfig",
                    JsonValue.objectBuilder()
                            .put("includeThoughts", true)
                            .put("thinkingLevel", level)
                            .build());
        }
        switch (request.responseFormat()) {
            case ResponseFormat.Auto _ -> {
                // Free text: no MIME type or schema is set.
            }
            case ResponseFormat.JsonSchema(_, var schema) -> {
                genCfg.put("responseMimeType", "application/json");
                genCfg.put("responseJsonSchema", schema);
            }
        }
        return genCfg.build();
    }

    /** The {@code tools}: the caller's functions, then the provider tools, then computer use. */
    private static List<JsonValue> wireTools(LlmRequest request, McpTokens.Slots tokens) {
        List<JsonValue> tools = new ArrayList<>();
        if (!request.tools().isEmpty()) {
            List<JsonValue> decls = new ArrayList<>(request.tools().size());
            for (ToolDefinition t : request.tools()) {
                decls.add(
                        JsonValue.objectBuilder()
                                .put("name", t.name())
                                .put("description", t.description())
                                .put("parametersJsonSchema", t.inputSchema())
                                .build());
            }
            tools.add(
                    JsonValue.objectBuilder()
                            .put("functionDeclarations", JsonValue.array(decls))
                            .build());
        }
        for (ProviderTool tool : request.providerTools()) {
            tools.add(wireProviderTool(tool, tokens));
        }
        if (request.computerUse() != null) {
            tools.add(
                    JsonValue.objectBuilder()
                            .put("computerUse", wireComputerUse(request.computerUse()))
                            .build());
        }
        return tools;
    }

    /** The {@code toolConfig}: server-side tool invocations and the function calling mode. */
    private static JsonValue.JsonObject toolConfig(LlmRequest request, List<JsonValue> tools) {
        JsonValue.JsonObject.Builder toolConfig = JsonValue.objectBuilder();
        boolean hasMcp =
                request.providerTools().stream().anyMatch(ProviderTool.Mcp.class::isInstance);
        if (!request.providerTools().isEmpty() && tools.size() > request.providerTools().size()
                || hasMcp) {
            // Without it Gemini answers 400 to its own tools beside those the caller runs, and
            // answers an MCP server's calls with text alone, without a record of them.
            toolConfig.put("includeServerSideToolInvocations", true);
        }
        if (request.toolChoice() != null) {
            JsonValue.JsonObject cfg =
                    switch (request.toolChoice()) {
                        case ToolChoice.Auto _ ->
                                JsonValue.objectBuilder().put("mode", "AUTO").build();
                        case ToolChoice.None _ ->
                                JsonValue.objectBuilder().put("mode", "NONE").build();
                        case ToolChoice.Required _ ->
                                JsonValue.objectBuilder().put("mode", "ANY").build();
                        case ToolChoice.Tool(var name) ->
                                JsonValue.objectBuilder()
                                        .put("mode", "ANY")
                                        .put("allowedFunctionNames", JsonValue.array(JsonValue.of(name)))
                                        .build();
                    };
            toolConfig.put("functionCallingConfig", cfg);
        }
        return toolConfig.build();
    }

    private static FinishReason mapFinishReason(String raw) {
        return switch (raw) {
            case "STOP" -> FinishReason.END_TURN;
            case "MAX_TOKENS", "CONTINUATION" -> FinishReason.MAX_TOKENS;
            case "SAFETY" -> FinishReason.filtered(SafetyCategory.SAFETY);
            case "RECITATION" -> FinishReason.filtered(SafetyCategory.RECITATION);
            case "BLOCKLIST" -> FinishReason.filtered(SafetyCategory.BLOCKLIST);
            case "PROHIBITED_CONTENT" -> FinishReason.filtered(SafetyCategory.PROHIBITED_CONTENT);
            case "SPII" -> FinishReason.filtered(SafetyCategory.SENSITIVE_PII);
            case "MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "MALFORMED_RESPONSE" ->
                    FinishReason.MALFORMED_OUTPUT;
            default -> FinishReason.filtered(SafetyCategory.other(raw));
        };
    }

    /** {@code toolUsePromptTokenCount} and {@code thoughtsTokenCount} stay in {@code vendor}: the totals do not show them. */
    private static final UsageForm USAGE_FORM =
            new UsageForm(
                    GeminiProvider::usageCounts,
                    Map.of(
                            "promptTokenCount", List.of(),
                            "candidatesTokenCount", List.of(),
                            "cachedContentTokenCount", List.of(),
                            SERVICE_TIER, List.of()));

    /** The counts of a unary answer. */
    private static @Nullable TokenUsage readCounts(JsonValue.JsonObject answer) {
        return usageCounts(answer.getObject(USAGE_METADATA).orElseGet(JsonValue::emptyObject));
    }

    private static @Nullable TokenUsage usageCounts(JsonValue.JsonObject metadata) {
        return AdapterSupport.reported(
                new TokenUsage(
                        AdapterSupport.sumOf(
                                metadata, "promptTokenCount", "toolUsePromptTokenCount"),
                        AdapterSupport.sumOf(metadata, "candidatesTokenCount", "thoughtsTokenCount"),
                        AdapterSupport.tokenCount(metadata, "cachedContentTokenCount").orElse(null)));
    }

    private static JsonValue.JsonObject wireComputerUse(ComputerUse computerUse) {
        String environment =
                switch (computerUse.environment()) {
                    case BROWSER -> "ENVIRONMENT_BROWSER";
                    case MOBILE -> "ENVIRONMENT_MOBILE";
                    case DESKTOP -> "ENVIRONMENT_DESKTOP";
                };
        JsonValue.JsonObject.Builder wire =
                JsonValue.objectBuilder().put("environment", environment);
        if (!computerUse.excludedActions().isEmpty()) {
            wire.put(
                    "excludedPredefinedFunctions",
                    JsonValue.array(
                            computerUse.excludedActions().stream()
                                    .<JsonValue>map(JsonValue::of)
                                    .toList()));
        }
        return wire.build();
    }

    private static JsonValue.JsonObject wireProviderTool(
            ProviderTool tool, McpTokens.Slots tokens) {
        return switch (tool) {
            case ProviderTool.WebSearch(_, _, _, _, var timeRange) -> {
                JsonValue.JsonObject.Builder options = JsonValue.objectBuilder();
                if (timeRange != null) {
                    options.put(
                            "timeRangeFilter",
                            JsonValue.objectBuilder()
                                    .put("startTime", timeRange.start())
                                    .put("endTime", timeRange.end())
                                    .build());
                }
                yield toolEntry("googleSearch", options);
            }
            case ProviderTool.WebFetch _ -> toolEntry("urlContext", JsonValue.objectBuilder());
            case ProviderTool.CodeExecution _ ->
                    toolEntry("codeExecution", JsonValue.objectBuilder());
            case ProviderTool.FileSearch(var stores, var maxResults, var filter) -> {
                JsonValue.JsonObject.Builder options =
                        JsonValue.objectBuilder()
                                .put("fileSearchStoreNames", JsonValue.fromJava(stores));
                if (maxResults != null) {
                    options.put("topK", maxResults.longValue());
                }
                if (filter != null) {
                    options.put("metadataFilter", filter);
                }
                yield toolEntry("fileSearch", options);
            }
            case ProviderTool.Mcp(var servers) -> mcpServers(servers, tokens);
            // Refused pre-flight (spec §2.5 step 5): generateContent has no tool search.
            case ProviderTool.ToolSearch _ ->
                    throw new LlmProviderError.CapabilityUnsupported(tool.capability())
                            .toException();
        };
    }

    private static JsonValue.JsonObject toolEntry(
            String name, JsonValue.JsonObject.Builder options) {
        return JsonValue.objectBuilder().put(name, options.build()).build();
    }

    /** One {@code tools} entry with every MCP server, the token as a bearer header (spec §7). */
    private static JsonValue.JsonObject mcpServers(
            List<McpServer> servers, McpTokens.Slots tokens) {
        List<JsonValue> wire = new ArrayList<>(servers.size());
        for (McpServer server : servers) {
            JsonValue.JsonObject.Builder transport =
                    JsonValue.objectBuilder().put("url", server.url());
            String token = tokens.slot(server, "Bearer ");
            if (token != null) {
                transport.put(
                        "headers", JsonValue.objectBuilder().put("Authorization", token).build());
            }
            wire.add(
                    JsonValue.objectBuilder()
                            .put("name", server.name())
                            .put("streamableHttpTransport", transport.build())
                            .build());
        }
        return JsonValue.objectBuilder().put("mcpServers", JsonValue.array(wire)).build();
    }

    /** A {@code toolCall} or {@code toolResponse} part without a {@code toolType}: an MCP call. */
    private static boolean isUntypedToolPart(JsonValue.JsonObject part) {
        return Stream.of("toolCall", "toolResponse")
                .anyMatch(
                        name ->
                                part.containsKey(name)
                                        && part.getObject(name)
                                                .filter(call -> call.containsKey("toolType"))
                                                .isEmpty());
    }

    /**
     * Whether the data of a {@code provider_tool} block is the metadata of an answer, which is no
     * part of it (spec §7).
     */
    private static boolean isMetadata(JsonValue.JsonObject data) {
        return Set.of("groundingMetadata", "urlContextMetadata").containsAll(data.fields().keySet());
    }

    /** What a part of an answer is (spec §7). */
    private enum PartForm {
        THOUGHT,
        CALL,
        TEXT,
        /** A part that no other kind of block holds: it is kept whole. */
        WHOLE,
        EMPTY;

        /**
         * Reads what {@code part} is. A field that is {@code null} counts as absent, and a part with
         * no field but the marks of a thought holds nothing.
         */
        static PartForm of(JsonValue.JsonObject part) {
            boolean hasText = part.getString("text").isPresent();
            boolean holdsMore =
                    part.fields().entrySet().stream()
                            .anyMatch(
                                    field ->
                                            !field.getValue().isNull()
                                                    && !THOUGHT_KEY.equals(field.getKey())
                                                    && !THOUGHT_SIGNATURE.equals(field.getKey()));
            if (Boolean.TRUE.equals(part.getBoolean(THOUGHT_KEY).orElse(null))) {
                return hasText || !holdsMore ? THOUGHT : WHOLE;
            }
            if (part.getObject(FUNCTION_CALL).isPresent()) {
                return CALL;
            }
            if (hasText) {
                return TEXT;
            }
            return holdsMore ? WHOLE : EMPTY;
        }
    }

    private static LlmResponse parseBody(JsonValue.JsonObject obj, String fallbackModel) {
        if (obj.getArray(CANDIDATES_KEY).isEmpty() && obj.getObject(PROMPT_FEEDBACK_KEY).isEmpty()) {
            throw AdapterSupport.noAnswer(VENDOR, CANDIDATES_KEY);
        }
        String modelId =
                obj.getString("modelVersion").filter(s -> !s.isEmpty()).orElse(fallbackModel);
        Optional<JsonValue.JsonObject> metadata = obj.getObject(USAGE_METADATA);
        TokenUsage usage = USAGE_FORM.read(metadata);
        String serviceTier =
                metadata.flatMap(m -> AdapterSupport.nonEmpty(m, SERVICE_TIER)).orElse(null);

        Optional<JsonValue.JsonObject> candOpt =
                obj.getArray(CANDIDATES_KEY)
                        .filter(arr -> !arr.isEmpty())
                        .flatMap(arr -> arr.get(0).asObject());
        if (candOpt.isEmpty()) {
            FinishReason fr =
                    obj.getObject(PROMPT_FEEDBACK_KEY)
                            .flatMap(p -> AdapterSupport.nonEmpty(p, "blockReason"))
                            .map(GeminiProvider::mapFinishReason)
                            .orElseThrow(
                                    () ->
                                            AdapterSupport.noAnswer(
                                                    VENDOR, "candidate or blockReason"));
            return new LlmResponse(List.of(), fr, usage, modelId, serviceTier, null);
        }

        JsonValue.JsonObject cand = candOpt.get();
        List<ContentBlock> content = new ArrayList<>();
        GeminiGrounding grounding = new GeminiGrounding();
        for (JsonValue.JsonObject p : candidateParts(cand)) {
            parsePart(p, grounding).ifPresent(block -> addPiece(content, block, grounding));
        }
        grounding.add(cand);
        for (Citation citation : grounding.citations()) {
            AdapterSupport.citeLastText(content, citation);
        }
        grounding
                .takeMetadata()
                .ifPresent(
                        data ->
                                content.add(
                                        new ContentBlock.ProviderTool(ProviderKind.GEMINI, data)));

        FinishReason finishReason =
                AdapterSupport.nonEmpty(cand, FINISH_REASON_KEY)
                        .map(GeminiProvider::mapFinishReason)
                        .orElseThrow(() -> AdapterSupport.noAnswer(VENDOR, FINISH_REASON_KEY));
        boolean sawToolCall = content.stream().anyMatch(ContentBlock.ToolUse.class::isInstance);
        if (sawToolCall && finishReason instanceof FinishReason.EndTurn) {
            finishReason = FinishReason.TOOL_USE;
        }
        return new LlmResponse(content, finishReason, usage, modelId, serviceTier, null);
    }

    /**
     * Adds the block of one part: parts are pieces, so a text joins a text, and a thought a
     * thought, without a signature.
     */
    private static void addPiece(
            List<ContentBlock> content, ContentBlock block, GeminiGrounding grounding) {
        ContentBlock last = content.isEmpty() ? null : content.getLast();
        switch (block) {
            case ContentBlock.Text(var text, _, _, var signature) -> {
                if (last instanceof ContentBlock.Text(var open, _, _, var signed)
                        && signed == null) {
                    content.set(
                            content.size() - 1,
                            new ContentBlock.Text(open + text, List.of(), null, signature));
                    return;
                }
            }
            case ContentBlock.Thinking(var text, var signature, _, var provider)
                    when last instanceof ContentBlock.Thinking(var open, var signed, _, _)
                            && signed == null -> {
                content.set(
                        content.size() - 1,
                        new ContentBlock.Thinking(open + text, signature, null, provider));
                return;
            }
            case ContentBlock.Thinking _,
                    ContentBlock.RedactedThinking _,
                    ContentBlock.Media _,
                    ContentBlock.ToolUse _,
                    ContentBlock.ToolResult _,
                    ContentBlock.ProviderTool _ ->
                    grounding.closeText();
        }
        content.add(block);
    }

    /** The parts of a candidate's content, in order. */
    private static List<JsonValue.JsonObject> candidateParts(JsonValue.JsonObject cand) {
        return cand.getObject("content")
                .flatMap(c -> c.getArray(PARTS))
                .map(
                        parts ->
                                parts.elements().stream()
                                        .map(p -> AdapterSupport.jsonEntry(p, "a Gemini part"))
                                        .toList())
                .orElse(List.of());
    }

    /** One part of an answer as a content block; empty for one that holds nothing. */
    private static Optional<ContentBlock> parsePart(
            JsonValue.JsonObject p, GeminiGrounding grounding) {
        String sig = AdapterSupport.nonEmpty(p, THOUGHT_SIGNATURE).orElse(null);
        String text = p.getString("text").orElse("");
        return switch (PartForm.of(p)) {
            case THOUGHT -> {
                if (text.isEmpty() && sig == null) {
                    yield Optional.empty();
                }
                ProviderKind signer = sig == null ? null : ProviderKind.GEMINI;
                yield Optional.of(new ContentBlock.Thinking(text, sig, null, signer));
            }
            case CALL -> {
                JsonValue.JsonObject fc = p.getObject(FUNCTION_CALL).orElseThrow();
                String name = fc.getString("name").orElse("");
                yield Optional.of(
                        new ContentBlock.ToolUse(
                                callId(fc, name), name, callArgs(fc.get("args")), sig));
            }
            case TEXT -> {
                if (text.isEmpty() && sig == null) {
                    yield Optional.empty();
                }
                grounding.addText(text);
                // A signature ends the block, as in a thought.
                if (sig != null) {
                    grounding.closeText();
                }
                yield Optional.of(new ContentBlock.Text(text, List.of(), null, sig));
            }
            case WHOLE -> Optional.of(new ContentBlock.ProviderTool(ProviderKind.GEMINI, p));
            case EMPTY -> Optional.empty();
        };
    }

    /** A {@code functionCall}'s id, or {@code gemini:<name>:<uuid>} when it has none (spec §7). */
    private static String callId(JsonValue.JsonObject fc, String name) {
        return fc.getString("id")
                .filter(s -> !s.isEmpty())
                .orElseGet(() -> "gemini:" + name + ":" + UUID.randomUUID());
    }

    /** The {@code args} of a {@code functionCall}: an object, or none for an empty one. */
    private static JsonValue.JsonObject callArgs(@Nullable JsonValue argsVal) {
        if (argsVal == null || argsVal.isNull()) {
            return JsonValue.emptyObject();
        }
        if (argsVal instanceof JsonValue.JsonObject m) {
            return m;
        }
        throw new LlmProviderError.Parse("Gemini functionCall.args must be a JSON object")
                .toException();
    }

    /** The JSON object of a unary {@code 2xx} body, or the error its {@code error} object is. */
    private static JsonValue.JsonObject readAnswer(byte[] body, String what, String model) {
        JsonValue.JsonObject answer = AdapterSupport.readAnswer(body, what);
        VendorErrors.refuse(ProviderKind.GEMINI, answer, resp -> classifyError(resp, model));
        return answer;
    }

    private static final class GeminiStreamTranslator implements HttpEgress.Translator {
        private final String model;
        private final GeminiGrounding grounding = new GeminiGrounding();
        private final StreamBlocks<Long> blocks = new StreamBlocks<>();
        /** How many signatures the thoughts had: each ends a thinking block. */
        private long signatures;
        /** Whether the last block is a text that its signature ended. */
        private boolean isTextSigned;
        /** What the {@code usageMetadata} of the events have said so far. */
        private final StreamUsage usage = new StreamUsage(USAGE_FORM);

        GeminiStreamTranslator(String model) {
            this.model = model;
        }

        @Override
        public @Nullable TokenUsage usage() {
            return usage.counts();
        }

        @Override
        public List<StreamingChunk> translate(SseEvent ev) {
            String data = ev.data().trim();
            if (data.isEmpty()) {
                return List.of();
            }
            JsonValue.JsonObject val = AdapterSupport.readEvent(data, VENDOR);
            // Before anything that can fail: an event that fails states its usage too (spec §6.5).
            Optional<JsonValue.JsonObject> metadata = val.getObject(USAGE_METADATA);
            metadata.ifPresent(usage::add);
            usage.nameTier(metadata.flatMap(m -> AdapterSupport.nonEmpty(m, SERVICE_TIER)));

            VendorErrors.refuse(ProviderKind.GEMINI, val, resp -> classifyError(resp, model));

            List<StreamingChunk> chunks = new ArrayList<>();
            val.getString("modelVersion")
                    .filter(mv -> !mv.isEmpty())
                    .ifPresent(mv -> chunks.add(new StreamingChunk.ModelId(mv)));

            Optional<JsonValue.JsonObject> candOpt =
                    val.getArray(CANDIDATES_KEY)
                            .filter(arr -> !arr.isEmpty())
                            .flatMap(arr -> arr.get(0).asObject());
            FinishReason finishReason =
                    candOpt.isPresent()
                            ? translateCandidate(candOpt.get(), chunks)
                            : val.getObject(PROMPT_FEEDBACK_KEY)
                                    .flatMap(p -> AdapterSupport.nonEmpty(p, "blockReason"))
                                    .map(GeminiProvider::mapFinishReason)
                                    .orElse(null);

            TokenUsage soFar = metadata.isPresent() ? usage.read() : null;
            if (finishReason != null || soFar != null) {
                chunks.add(
                        new StreamingChunk.MessageDelta(finishReason, soFar, usage.serviceTier()));
            }

            return chunks;
        }

        /**
         * The chunks of a candidate's parts and, once it has its finish reason, of its citations
         * and grounding metadata; returns the finish reason, or {@code null} while it goes on.
         */
        private @Nullable FinishReason translateCandidate(
                JsonValue.JsonObject cand, List<StreamingChunk> chunks) {
            for (JsonValue.JsonObject p : candidateParts(cand)) {
                List<StreamingChunk> part = new ArrayList<>();
                translatePart(p, part);
                if (!part.isEmpty()) {
                    if (isTextSigned && isTextPiece(part.getFirst())) {
                        part.addFirst(StreamingChunk.TEXT_STOP);
                    }
                    isTextSigned = part.getLast() instanceof StreamingChunk.TextSignature;
                }
                blocks.after(part, signatures);
                if (!part.isEmpty()
                        && part.getLast() instanceof StreamingChunk.ThinkingSignature) {
                    signatures++;
                }
                chunks.addAll(part);
            }
            grounding.add(cand);
            Optional<String> frOpt = AdapterSupport.nonEmpty(cand, FINISH_REASON_KEY);
            if (frOpt.isEmpty()) {
                return null;
            }
            for (Citation citation : grounding.citations()) {
                chunks.add(new StreamingChunk.CitationChunk(citation));
            }
            grounding
                    .takeMetadata()
                    .ifPresent(
                            metadata ->
                                    chunks.add(
                                            new StreamingChunk.ProviderTool(
                                                    ProviderKind.GEMINI, metadata)));
            return mapFinishReason(frOpt.get());
        }

        /** Whether a chunk adds to a text block. */
        private static boolean isTextPiece(StreamingChunk chunk) {
            return chunk instanceof StreamingChunk.TextDelta
                    || chunk instanceof StreamingChunk.TextSignature;
        }

        /** The chunks of one part. */
        private void translatePart(JsonValue.JsonObject p, List<StreamingChunk> chunks) {
            String sig = AdapterSupport.nonEmpty(p, THOUGHT_SIGNATURE).orElse(null);
            String text = p.getString("text").orElse("");
            switch (PartForm.of(p)) {
                case THOUGHT -> {
                    if (!text.isEmpty()) {
                        grounding.closeText();
                        chunks.add(new StreamingChunk.ThinkingDelta(text));
                    }
                    if (sig != null) {
                        grounding.closeText();
                        chunks.add(new StreamingChunk.ThinkingSignature(ProviderKind.GEMINI, sig));
                    }
                }
                case CALL -> {
                    JsonValue.JsonObject fc = p.getObject(FUNCTION_CALL).orElseThrow();
                    String name = fc.getString("name").orElse("");
                    String argsStr = AdapterSupport.jsonInString(callArgs(fc.get("args")));
                    grounding.closeText();
                    chunks.add(new StreamingChunk.ToolUseStart(callId(fc, name), name));
                    chunks.add(new StreamingChunk.ToolUseDelta(argsStr));
                    if (sig != null) {
                        chunks.add(new StreamingChunk.ToolUseSignature(sig));
                    }
                    chunks.add(StreamingChunk.TOOL_USE_STOP);
                }
                case TEXT -> textPart(text, sig, chunks);
                case WHOLE -> {
                    grounding.closeText();
                    chunks.add(new StreamingChunk.ProviderTool(ProviderKind.GEMINI, p));
                }
                case EMPTY -> {
                    // The part holds nothing.
                }
            }
        }

        /** A text part: its text and its signature, each when present. */
        private void textPart(String text, @Nullable String sig, List<StreamingChunk> chunks) {
            if (text.isEmpty() && sig == null) {
                return;
            }
            grounding.addText(text);
            if (!text.isEmpty()) {
                chunks.add(new StreamingChunk.TextDelta(text));
            }
            if (sig != null) {
                grounding.closeText();
                chunks.add(new StreamingChunk.TextSignature(sig));
            }
        }
    }

    private static LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
        String raw = new String(resp.body(), StandardCharsets.UTF_8);
        try {
            Optional<JsonValue.JsonObject> errOpt =
                    JsonCodec.parse(raw).asObject().flatMap(v -> v.getObject("error"));
            if (errOpt.isPresent()) {
                JsonValue.JsonObject err = errOpt.get();
                String errStatus = err.getString("status").orElse("");
                String msg = err.getString("message").orElse(raw);
                String lower = msg.toLowerCase(Locale.ROOT);
                if (resp.status() == 400
                        && "INVALID_ARGUMENT".equals(errStatus)
                        && lower.contains("input token count")
                        && lower.contains("exceeds the maximum number of tokens")) {
                    return new LlmProviderError.ContextExceeded(model);
                }
                String formatted = errStatus.isEmpty() ? msg : errStatus + ": " + msg;
                return HttpEgress.classifyGenericStatus(resp, formatted);
            }
        } catch (IllegalArgumentException _) {
            // Non-JSON error body.
        }
        return HttpEgress.classifyGenericStatus(resp, raw);
    }
}

package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ComputerUse;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.Embedder;
import io.descoped.llm.client.EmbeddingRequest;
import io.descoped.llm.client.EmbeddingResponse;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.ImageGenerator;
import io.descoped.llm.client.SpeechGenerator;
import io.descoped.llm.client.SpeechRequest;
import io.descoped.llm.client.SpeechResponse;
import io.descoped.llm.client.SpeechStream;
import io.descoped.llm.client.ImageRequest;
import io.descoped.llm.client.ImageResponse;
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
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.net.URI;
import java.net.http.HttpHeaders;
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
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/**
 * Google Gemini Developer API and Vertex AI ({@code gcp_adc}) adapter ({@code spec/v0.1.md} §7).
 */
public final class GeminiProvider implements LlmProvider {
    /** Default Gemini Developer API base URL. */
    public static final String DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com";

    /** The headers of a stream's error event, which has none of its own. */
    private static final HttpHeaders NO_HEADERS = HttpHeaders.of(Map.of(), (name, value) -> true);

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
                            ProviderCapability.COMPUTER_USE,
                            ProviderCapability.FILE_SEARCH));

    /** Optional Vertex AI coordinates when using {@code gcp_adc}. */
    public record VertexTarget(String project, String location) {
        /** Compact constructor checking non-null fields. */
        public VertexTarget {
            Objects.requireNonNull(project, "project");
            Objects.requireNonNull(location, "location");
        }
    }

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final VertexTarget vertexTarget;
    private final HttpEgress egress;
    private final Set<ProviderCapability> capabilities;
    private final AtomicBoolean closed = new AtomicBoolean(false);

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
        this.egress = new HttpEgress(Objects.requireNonNull(options, "options"), profile);
        this.capabilities =
                options.capabilitiesOverride() != null
                        ? options.capabilitiesOverride()
                        : DEFAULT_CAPABILITIES;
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

    private void checkNotClosed() {
        if (closed.get()) {
            throw new LlmProviderError.Configuration("provider has been closed").toException();
        }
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
        McpTokens.Slots tokens = new McpTokens.Slots();
        JsonValue.JsonObject wire = buildBody(request, tokens);
        String model = request.model();
        return egress.unary(
                cancel,
                HttpEgress.CallSpec.dispatch(model),
                // Built at each attempt, once it is admitted: an MCP server's token is read
                // then (spec §6.2.1).
                () -> buildHttpRequest(endpointUri(model, false), tokens.encode(wire), false),
                resp -> classifyError(resp, model),
                body -> {
                    JsonValue val;
                    try {
                        val = JsonCodec.parse(body);
                    } catch (IllegalArgumentException ex) {
                        throw new LlmProviderError.Parse("invalid Gemini JSON: " + ex.getMessage())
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
        McpTokens.Slots tokens = new McpTokens.Slots();
        JsonValue.JsonObject wire = buildBody(request, tokens);

        HttpEgress.StreamHead head =
                egress.stream(
                        cancel,
                        HttpEgress.CallSpec.dispatchStream(request.model()),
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
        return egress.openSseStream(head, initial, cancel, translator::translate);
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        if (vertexTarget != null) {
            throw new LlmProviderError.Configuration(
                            "listModels is not supported for Gemini Vertex (gcp_adc)")
                    .toException();
        }

        List<ModelInfo> models = new ArrayList<>();
        Set<String> seenTokens = new HashSet<>();
        String pageToken = null;
        HttpEgress.CallSpec call = HttpEgress.CallSpec.listModels();

        for (int page = 1; page <= LlmProvider.MAX_MODEL_LIST_PAGES; page++) {
            String token = pageToken;
            JsonValue parsed =
                    egress.unary(
                            cancel,
                            call,
                            // Built at each attempt, once it is admitted (spec §6.2.1).
                            () -> buildGetRequest(modelsUri(token)),
                            resp -> classifyError(resp, ""),
                            body -> {
                                try {
                                    return JsonCodec.parse(body);
                                } catch (IllegalArgumentException ex) {
                                    throw new LlmProviderError.Parse(
                                                    "invalid Gemini models JSON: "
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
                                                            "Gemini models response must be a JSON object")
                                                    .toException());
            JsonValue.JsonArray items =
                    root.getArray("models")
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Parse(
                                                            "Gemini models response missing 'models' array")
                                                    .toException());

            for (JsonValue item : items.elements()) {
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
                String id =
                        rawName.startsWith("models/")
                                ? rawName.substring("models/".length())
                                : rawName;
                if (id.isEmpty()) {
                    throw new LlmProviderError.Parse(
                                    "Gemini models entry 'name' resolves to empty id")
                            .toException();
                }
                String displayName =
                        obj.getString("displayName").filter(s -> !s.isEmpty()).orElse(null);
                models.add(
                        new ModelInfo(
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
                                null));
            }

            String next = root.getString("nextPageToken").filter(s -> !s.isEmpty()).orElse(null);
            if (next == null) {
                return List.copyOf(models);
            }
            if (!AdapterSupport.isWellFormed(next)) {
                throw new LlmProviderError.Parse(
                                "Gemini models list nextPageToken is not well-formed Unicode")
                        .toException();
            }
            if (!seenTokens.add(next)) {
                throw new LlmProviderError.Parse("Gemini models list repeated nextPageToken")
                        .toException();
            }
            if (page >= LlmProvider.MAX_MODEL_LIST_PAGES) {
                throw new LlmProviderError.Parse(
                                "Gemini models list exceeded maximum of "
                                        + LlmProvider.MAX_MODEL_LIST_PAGES
                                        + " pages")
                        .toException();
            }
            pageToken = next;
        }

        throw new LlmProviderError.Parse(
                        "Gemini models list exceeded maximum of "
                                + LlmProvider.MAX_MODEL_LIST_PAGES
                                + " pages")
                .toException();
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
        if (closed.compareAndSet(false, true)) {
            try {
                egress.close();
            } finally {
                authApplier.close();
            }
        }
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
            GeminiProvider.this.checkNotClosed();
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
        public Optional<LlmProviderError> textTooLong(
                HttpEgress.ErrorResponse resp, String model) {
            return Embeddings.geminiTextTooLong(resp, model);
        }

        @Override
        public LlmProviderError classifyError(HttpEgress.ErrorResponse resp, String model) {
            return GeminiProvider.classifyError(resp, model);
        }

        @Override
        public EmbeddingResponse read(byte[] body, EmbeddingRequest request) {
            return Embeddings.parseGemini(body, request);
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
            return Transcriptions.readGemini(body, GeminiProvider::mapFinishReason);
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
            return Images.readGemini(body, GeminiProvider::mapFinishReason);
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
            return HttpSpeechGenerator.readGemini(body, GeminiProvider::mapFinishReason);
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
                            (error, data) -> streamError(error, data, request.model())));
        }
    }

    /**
     * A minted id is {@code gemini:<name>:<uuid>}. The name may itself contain colons and a UUID
     * never does, so the UUID is the text after the last colon.
     */
    private static boolean isMintedGeminiId(String id) {
        if (!id.startsWith("gemini:")) {
            return false;
        }
        int lastColon = id.lastIndexOf(':');
        if (lastColon <= 7) {
            return false;
        }
        String rest = id.substring(lastColon + 1);
        try {
            UUID.fromString(rest);
            return true;
        } catch (IllegalArgumentException ex) {
            return false;
        }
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
        Optional<String> systemText = AdapterSupport.extractSingleSystemText(request.messages());

        Map<String, String> idToName = new HashMap<>();
        for (Message msg : request.messages()) {
            for (ContentBlock block : msg.content()) {
                if (block instanceof ContentBlock.ToolUse(var id, var name, _, _, _, _)) {
                    idToName.put(id, name);
                }
            }
        }

        List<JsonValue> contents = new ArrayList<>();
        for (Message msg : request.messages()) {
            if (msg.role() == Role.SYSTEM) {
                continue;
            }
            String role =
                    switch (msg.role()) {
                        case USER -> "user";
                        case ASSISTANT -> "model";
                        case SYSTEM -> throw new AssertionError("unreachable");
                    };
            List<JsonValue> parts = new ArrayList<>();
            for (ContentBlock block : msg.content()) {
                switch (block) {
                    case ContentBlock.Text(var text, _) ->
                            parts.add(JsonValue.objectBuilder().put("text", text).build());
                    case ContentBlock.Media media -> parts.add(blockMedia(media));
                    case ContentBlock.Thinking(var text, var signature, _) -> {
                        JsonValue.JsonObject.Builder p =
                                JsonValue.objectBuilder()
                                        .put("thought", true)
                                        .put("text", text);
                        if (signature != null && !signature.isEmpty()) {
                            p.put("thoughtSignature", signature);
                        }
                        parts.add(p.build());
                    }
                    case ContentBlock.ToolUse(var id, var name, var input, var signature, _, _) -> {
                        JsonValue.JsonObject.Builder fc = JsonValue.objectBuilder();
                        String realId = outboundCallId(id);
                        if (realId != null) {
                            fc.put("id", realId);
                        }
                        fc.put("name", name).put("args", input);
                        JsonValue.JsonObject.Builder p =
                                JsonValue.objectBuilder().put("functionCall", fc.build());
                        if (signature != null && !signature.isEmpty()) {
                            p.put("thoughtSignature", signature);
                        }
                        parts.add(p.build());
                    }
                    case ContentBlock.ToolResult(
                                    var toolUseId, var output, var isError, var media, var data) -> {
                        String name = idToName.get(toolUseId);
                        if (name == null) {
                            throw new LlmProviderError.Internal(
                                            "unknown tool_use_id '"
                                                    + toolUseId
                                                    + "' in tool_result")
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
                            fr.put(
                                    "parts",
                                    JsonValue.array(
                                            media.stream()
                                                    .map(GeminiProvider::blockMedia)
                                                    .toList()));
                        }
                        parts.add(
                                JsonValue.objectBuilder()
                                        .put("functionResponse", fr.build())
                                        .build());
                    }
                    case ContentBlock.RedactedThinking _ -> {}
                    case ContentBlock.ProviderTool(var provider, var data) -> {
                        // The metadata of an answer is not a part, and Gemini refuses an MCP call
                        // back (spec §7), so neither is sent.
                        if (provider == ProviderKind.GEMINI
                                && isProviderToolPart(data)
                                && !isUntypedToolPart(data)) {
                            parts.add(data);
                        }
                    }
                }
            }
            contents.add(
                    JsonValue.objectBuilder()
                            .put("role", role)
                            .put("parts", JsonValue.array(parts))
                            .build());
        }

        JsonValue.JsonObject.Builder genCfg =
                JsonValue.objectBuilder().put("maxOutputTokens", request.maxTokens());
        if (request.sampling().temperature() != null) {
            genCfg.put("temperature", request.sampling().temperature());
        }
        if (request.sampling().topP() != null) {
            genCfg.put("topP", request.sampling().topP());
        }
        if (request.sampling().topK() != null) {
            genCfg.put("topK", request.sampling().topK().longValue());
        }
        if (request.reasoning() != null) {
            JsonValue.JsonObject tc =
                    switch (request.reasoning()) {
                        // Refused pre-flight (spec §2.5 step 8): no Gemini level turns thinking off.
                        case NONE ->
                                throw new LlmProviderError.Configuration(
                                                "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
                                        .toException();
                        case MINIMAL ->
                                JsonValue.objectBuilder()
                                        .put("includeThoughts", true)
                                        .put("thinkingLevel", "MINIMAL")
                                        .build();
                        case LOW ->
                                JsonValue.objectBuilder()
                                        .put("includeThoughts", true)
                                        .put("thinkingLevel", "LOW")
                                        .build();
                        case MEDIUM ->
                                JsonValue.objectBuilder()
                                        .put("includeThoughts", true)
                                        .put("thinkingLevel", "MEDIUM")
                                        .build();
                        case HIGH ->
                                JsonValue.objectBuilder()
                                        .put("includeThoughts", true)
                                        .put("thinkingLevel", "HIGH")
                                        .build();
                        case XHIGH ->
                                JsonValue.objectBuilder()
                                        .put("includeThoughts", true)
                                        .put("thinkingLevel", "XHIGH")
                                        .build();
                        case MAX ->
                                JsonValue.objectBuilder()
                                        .put("includeThoughts", true)
                                        .put("thinkingLevel", "MAX")
                                        .build();
                    };
            genCfg.put("thinkingConfig", tc);
        }
        switch (request.responseFormat()) {
            case ResponseFormat.Auto _ -> {}
            case ResponseFormat.JsonSchema(_, var schema) -> {
                genCfg.put("responseMimeType", "application/json");
                genCfg.put("responseJsonSchema", schema);
            }
        }

        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("contents", JsonValue.array(contents))
                        .put("generationConfig", genCfg.build());
        systemText.ifPresent(
                sys ->
                        body.put(
                                "systemInstruction",
                                JsonValue.objectBuilder()
                                        .put(
                                                "parts",
                                                JsonValue.array(
                                                        JsonValue.objectBuilder()
                                                                .put("text", sys)
                                                                .build()))
                                        .build()));

        List<JsonValue> tools = new ArrayList<>();
        JsonValue.JsonObject.Builder toolConfig = JsonValue.objectBuilder();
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
        boolean hasMcp =
                request.providerTools().stream().anyMatch(ProviderTool.Mcp.class::isInstance);
        if (!request.providerTools().isEmpty() && tools.size() > request.providerTools().size()
                || hasMcp) {
            // Without it Gemini answers 400 to its own tools beside those the caller runs, and
            // answers an MCP server's calls with text alone, without a record of them.
            toolConfig.put("includeServerSideToolInvocations", true);
        }
        if (!tools.isEmpty()) {
            body.put("tools", JsonValue.array(tools));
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
        JsonValue.JsonObject config = toolConfig.build();
        if (!config.isEmpty()) {
            body.put("toolConfig", config);
        }

        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    private static FinishReason mapFinishReason(String raw) {
        if (raw == null || "STOP".equals(raw)) {
            return FinishReason.END_TURN;
        }
        return switch (raw) {
            case "MAX_TOKENS", "CONTINUATION" -> FinishReason.MAX_TOKENS;
            case "SAFETY" -> FinishReason.filtered(SafetyCategory.SAFETY);
            case "RECITATION" -> FinishReason.filtered(SafetyCategory.RECITATION);
            case "BLOCKLIST" -> FinishReason.filtered(SafetyCategory.BLOCKLIST);
            case "PROHIBITED_CONTENT" -> FinishReason.filtered(SafetyCategory.PROHIBITED_CONTENT);
            case "SPII" -> FinishReason.filtered(SafetyCategory.SENSITIVE_PII);
            case "MALFORMED_FUNCTION_CALL" ->
                    FinishReason.filtered(SafetyCategory.MALFORMED_TOOL_CALL);
            default -> FinishReason.filtered(SafetyCategory.other(raw));
        };
    }

    private static TokenUsage parseUsage(Optional<JsonValue> usageVal) {
        Optional<JsonValue.JsonObject> uOpt = usageVal.flatMap(JsonValue::asObject);
        if (uOpt.isEmpty()) {
            return TokenUsage.ZERO;
        }
        JsonValue.JsonObject u = uOpt.get();
        long prompt = AdapterSupport.tokenCount(u, "promptTokenCount").orElse(0L);
        long toolUsePrompt = AdapterSupport.tokenCount(u, "toolUsePromptTokenCount").orElse(0L);
        long inputTokens = AdapterSupport.sumTokenCounts(prompt, toolUsePrompt);
        long cand = AdapterSupport.tokenCount(u, "candidatesTokenCount").orElse(0L);
        long thoughts = AdapterSupport.tokenCount(u, "thoughtsTokenCount").orElse(0L);
        long cachedTokens = AdapterSupport.tokenCount(u, "cachedContentTokenCount").orElse(0L);
        long outputTokens = AdapterSupport.sumTokenCounts(cand, thoughts);
        return new TokenUsage(inputTokens, outputTokens, cachedTokens);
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
            case ProviderTool.WebSearch _ -> toolEntry("googleSearch", JsonValue.objectBuilder());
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
                                part.getObject(name)
                                        .filter(call -> !call.containsKey("toolType"))
                                        .isPresent());
    }

    private static final List<String> PROVIDER_TOOL_PARTS =
            List.of(
                    "toolCall",
                    "toolResponse",
                    "executableCode",
                    "codeExecutionResult",
                    "inlineData");

    /**
     * A part in which Gemini reports a call of its own tools, the answer to one, or a file one made.
     */
    private static boolean isProviderToolPart(JsonValue.JsonObject part) {
        return PROVIDER_TOOL_PARTS.stream().anyMatch(part::containsKey);
    }

    private static LlmResponse parseBody(JsonValue val, String fallbackModel) {
        JsonValue.JsonObject obj =
                val.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "Gemini response body must be a JSON object")
                                                .toException());
        String modelId =
                obj.getString("modelVersion").filter(s -> !s.isEmpty()).orElse(fallbackModel);
        TokenUsage usage = parseUsage(obj.optional("usageMetadata"));

        Optional<JsonValue.JsonObject> candOpt =
                obj.getArray("candidates")
                        .filter(arr -> !arr.isEmpty())
                        .flatMap(arr -> arr.get(0).asObject());
        if (candOpt.isEmpty()) {
            FinishReason fr =
                    obj.getObject("promptFeedback")
                            .flatMap(p -> p.getString("blockReason"))
                            .map(GeminiProvider::mapFinishReason)
                            .orElse(FinishReason.END_TURN);
            return new LlmResponse(List.of(), fr, usage, modelId, null);
        }

        JsonValue.JsonObject cand = candOpt.get();
        List<ContentBlock> content = new ArrayList<>();
        GeminiGrounding grounding = new GeminiGrounding();
        boolean sawToolCall = false;

        Optional<JsonValue.JsonArray> partsOpt =
                cand.getObject("content").flatMap(c -> c.getArray("parts"));
        if (partsOpt.isPresent()) {
            for (JsonValue pVal : partsOpt.get().elements()) {
                Optional<JsonValue.JsonObject> pOpt = pVal.asObject();
                if (pOpt.isEmpty()) {
                    continue;
                }
                JsonValue.JsonObject p = pOpt.get();
                String sig = p.getString("thoughtSignature").filter(s -> !s.isEmpty()).orElse(null);
                if (Boolean.TRUE.equals(p.getBoolean("thought").orElse(null))) {
                    String text = p.getString("text").orElse("");
                    if (!text.isEmpty() || sig != null) {
                        content.add(new ContentBlock.Thinking(text, sig, null));
                    }
                } else if (p.getObject("functionCall").isPresent()) {
                    sawToolCall = true;
                    JsonValue.JsonObject fc = p.getObject("functionCall").get();
                    String name = fc.getString("name").orElse("");
                    String id =
                            fc.getString("id")
                                    .filter(s -> !s.isEmpty())
                                    .orElseGet(() -> "gemini:" + name + ":" + UUID.randomUUID());
                    JsonValue argsVal = fc.get("args");
                    JsonValue.JsonObject input;
                    if (argsVal == null || argsVal.isNull()) {
                        input = JsonValue.emptyObject();
                    } else if (argsVal instanceof JsonValue.JsonObject m) {
                        input = m;
                    } else {
                        throw new LlmProviderError.Parse(
                                        "Gemini functionCall.args must be a JSON object")
                                .toException();
                    }
                    content.add(new ContentBlock.ToolUse(id, name, input, sig));
                } else {
                    String text = p.getString("text").orElse("");
                    if (!text.isEmpty()) {
                        grounding.closeText();
                        grounding.addText(text);
                        content.add(ContentBlock.text(text));
                    } else if (isProviderToolPart(p)) {
                        content.add(new ContentBlock.ProviderTool(ProviderKind.GEMINI, p));
                    }
                }
            }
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
                mapFinishReason(cand.getString("finishReason").orElse(null));
        if (sawToolCall && finishReason instanceof FinishReason.EndTurn) {
            finishReason = FinishReason.TOOL_USE;
        }
        return new LlmResponse(content, finishReason, usage, modelId, null);
    }

    /**
     * An {@code error} event after the {@code 2xx} head: it ends the stream as that body would end
     * a non-{@code 2xx} response whose status is its code (spec §7), without a delay hint; nothing
     * is retried.
     */
    private static LlmProviderError streamError(
            JsonValue.JsonObject error, String data, String model) {
        int status =
                error.getLong("code")
                        .filter(code -> code >= 400 && code <= 599)
                        .map(Long::intValue)
                        .orElse(500);
        return classifyError(
                new HttpEgress.ErrorResponse(
                        status,
                        NO_HEADERS,
                        data.getBytes(StandardCharsets.UTF_8),
                        null,
                        ProviderKind.GEMINI),
                model);
    }

    private static final class GeminiStreamTranslator {
        private final String model;
        private final GeminiGrounding grounding = new GeminiGrounding();

        GeminiStreamTranslator(String model) {
            this.model = model;
        }

        List<StreamingChunk> translate(SseEvent ev) {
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
                                                                "Gemini SSE frame must be a JSON object")
                                                        .toException());
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Parse("invalid Gemini SSE JSON: " + ex.getMessage())
                        .toException();
            }

            Optional<JsonValue.JsonObject> error = val.getObject("error");
            if (error.isPresent()) {
                throw streamError(error.get(), data, model).toException();
            }

            List<StreamingChunk> chunks = new ArrayList<>();
            val.getString("modelVersion")
                    .filter(mv -> !mv.isEmpty())
                    .ifPresent(mv -> chunks.add(new StreamingChunk.ModelId(mv)));

            FinishReason finishReason = null;
            Optional<JsonValue.JsonObject> candOpt =
                    val.getArray("candidates")
                            .filter(arr -> !arr.isEmpty())
                            .flatMap(arr -> arr.get(0).asObject());
            if (candOpt.isPresent()) {
                JsonValue.JsonObject cand = candOpt.get();
                Optional<JsonValue.JsonArray> partsOpt =
                        cand.getObject("content").flatMap(c -> c.getArray("parts"));
                if (partsOpt.isPresent()) {
                    for (JsonValue pVal : partsOpt.get().elements()) {
                        Optional<JsonValue.JsonObject> pOpt = pVal.asObject();
                        if (pOpt.isEmpty()) {
                            continue;
                        }
                        JsonValue.JsonObject p = pOpt.get();
                        String sig =
                                p.getString("thoughtSignature").filter(s -> !s.isEmpty()).orElse(null);
                        if (Boolean.TRUE.equals(p.getBoolean("thought").orElse(null))) {
                            String t = p.getString("text").orElse("");
                            if (!t.isEmpty()) {
                                grounding.closeText();
                                chunks.add(new StreamingChunk.ThinkingDelta(t));
                            }
                            if (sig != null) {
                                grounding.closeText();
                                chunks.add(new StreamingChunk.ThinkingSignature(sig));
                            }
                        } else if (p.getObject("functionCall").isPresent()) {
                            JsonValue.JsonObject fc = p.getObject("functionCall").get();
                            String name = fc.getString("name").orElse("");
                            String id =
                                    fc.getString("id")
                                            .filter(s -> !s.isEmpty())
                                            .orElseGet(
                                                    () -> "gemini:" + name + ":" + UUID.randomUUID());
                            JsonValue argsVal = fc.get("args");
                            String argsStr =
                                    (argsVal == null || argsVal.isNull())
                                            ? "{}"
                                            : AdapterSupport.jsonInString(argsVal);
                            grounding.closeText();
                            chunks.add(new StreamingChunk.ToolUseStart(id, name));
                            chunks.add(new StreamingChunk.ToolUseDelta(argsStr));
                            if (sig != null) {
                                chunks.add(new StreamingChunk.ToolUseSignature(sig));
                            }
                            chunks.add(StreamingChunk.TOOL_USE_STOP);
                        } else {
                            String text = p.getString("text").orElse("");
                            if (!text.isEmpty()) {
                                grounding.addText(text);
                                chunks.add(new StreamingChunk.TextDelta(text));
                            } else if (isProviderToolPart(p)) {
                                grounding.closeText();
                                chunks.add(new StreamingChunk.ProviderTool(ProviderKind.GEMINI, p));
                            }
                        }
                    }
                }
                grounding.add(cand);
                Optional<String> frOpt = cand.getString("finishReason");
                if (frOpt.isPresent()) {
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
                    finishReason = mapFinishReason(frOpt.get());
                }
            } else {
                finishReason =
                        val.getObject("promptFeedback")
                                .flatMap(p -> p.getString("blockReason"))
                                .map(GeminiProvider::mapFinishReason)
                                .orElse(null);
            }

            TokenUsage usage =
                    val.optional("usageMetadata").isPresent()
                            ? parseUsage(val.optional("usageMetadata"))
                            : null;
            if (finishReason != null || usage != null) {
                chunks.add(new StreamingChunk.MessageDelta(finishReason, usage));
            }

            return chunks;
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
                    return LlmProviderError.ContextExceeded.of(model);
                }
                String formatted = errStatus.isEmpty() ? msg : errStatus + ": " + msg;
                return HttpEgress.classifyGenericStatus(resp, formatted);
            }
        } catch (IllegalArgumentException ignored) {
            // Non-JSON error body.
        }
        return HttpEgress.classifyGenericStatus(resp, raw);
    }
}

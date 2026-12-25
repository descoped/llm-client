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
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.internal.json.JacksonBridge;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.math.BigDecimal;
import java.net.URI;
import java.net.http.HttpRequest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/**
 * OpenAI Chat Completions dialect adapter covering {@code openai_compatible} (generic / loopback /
 * Azure) and {@code openrouter} ({@code spec/v0.3.md} §7). An {@code openrouter} provider also gives
 * out a {@link Decider} over OpenRouter's decision route ({@code spec/v0.3.md} §7.6, OpenRouter).
 */
public final class OpenAiChatProvider implements Provider {
    /** Default OpenRouter API base URL. */
    public static final String OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1";

    private static final Set<ChatCapability> DEFAULT_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ChatCapability.STREAMING,
                            ChatCapability.TOOL_USE,
                            ChatCapability.STRUCTURED_OUTPUTS,
                            ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES,
                            ChatCapability.LATER_SYSTEM_MESSAGE));

    private static final Set<ChatCapability> OPENROUTER_CAPABILITIES =
            Stream.concat(
                            DEFAULT_CAPABILITIES.stream(),
                            Stream.of(ChatCapability.WEB_SEARCH, ChatCapability.WEB_FETCH))
                    .collect(Collectors.toUnmodifiableSet());

    /** Chat Completions dialect specialization. */
    public enum ChatDialect {
        /** Generic OpenAI-compatible or local loopback server. */
        GENERIC_COMPAT,
        /** Azure OpenAI deployment endpoint. */
        AZURE,
        /** OpenRouter routing aggregator. */
        OPENROUTER
    }

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final ChatDialect dialect;
    private final HttpEgress egress;
    private final Set<ChatCapability> capabilities;
    private final ProviderLifecycle lifecycle;
    private final Chat chat = new CompletionsChat();
    private final Decider decider = new OpenRouterDecider();

    /**
     * Constructs a Chat Completions adapter.
     *
     * @param profile validated profile
     * @param authMode projected auth mode
     * @param authApplier scoped auth header applier
     * @param dialect dialect specialization
     * @param options client options
     */
    public OpenAiChatProvider(
            ProviderProfile profile,
            ProviderAuthMode authMode,
            AdapterSupport.AuthHeaderApplier authApplier,
            ChatDialect dialect,
            ClientOptions options) {
        this.profile = Objects.requireNonNull(profile, "profile");
        this.authMode = Objects.requireNonNull(authMode, "authMode");
        this.authApplier = Objects.requireNonNull(authApplier, "authApplier");
        this.dialect = Objects.requireNonNull(dialect, "dialect");
        this.egress =
                new HttpEgress(
                        Objects.requireNonNull(options, "options"),
                        profile,
                        authApplier::copySecret);
        this.lifecycle = new ProviderLifecycle(egress, authApplier);
        this.capabilities =
                options.chatCapabilitiesOverride() != null
                        ? options.chatCapabilitiesOverride()
                        : dialect == ChatDialect.OPENROUTER
                                ? OPENROUTER_CAPABILITIES
                                : DEFAULT_CAPABILITIES;
    }

    private URI endpointUri(String operation) {
        String url =
                switch (dialect) {
                    case AZURE -> {
                        String base =
                                profile.baseUrl()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing Azure base_url")
                                                                .toException());
                        String deployment =
                                profile.deployment()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing Azure deployment")
                                                                .toException());
                        String apiVersion =
                                profile.apiVersion()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing Azure api_version")
                                                                .toException());
                        yield base
                                + "/openai/deployments/"
                                + AdapterSupport.encodePathSegment(deployment)
                                + "/"
                                + operation
                                + "?api-version="
                                + AdapterSupport.encodeQueryParam(apiVersion);
                    }
                    case GENERIC_COMPAT -> {
                        String base =
                                profile.baseUrl()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing openai_compatible base_url")
                                                                .toException());
                        yield base + "/v1/" + operation;
                    }
                    case OPENROUTER -> {
                        String base = profile.baseUrl().orElse(OPENROUTER_DEFAULT_BASE_URL);
                        yield base + "/" + operation;
                    }
                };
        return URI.create(url);
    }

    private URI modelsUri() {
        String url =
                switch (dialect) {
                    case AZURE -> {
                        String base =
                                profile.baseUrl()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing Azure base_url")
                                                                .toException());
                        String apiVersion =
                                profile.apiVersion()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing Azure api_version")
                                                                .toException());
                        yield base
                                + "/openai/models?api-version="
                                + AdapterSupport.encodeQueryParam(apiVersion);
                    }
                    case GENERIC_COMPAT -> {
                        String base =
                                profile.baseUrl()
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing openai_compatible base_url")
                                                                .toException());
                        yield base + "/v1/models";
                    }
                    case OPENROUTER -> {
                        String base = profile.baseUrl().orElse(OPENROUTER_DEFAULT_BASE_URL);
                        yield base + "/models";
                    }
                };
        return URI.create(url);
    }

    private HttpRequest buildGetRequest(URI uri) {
        HttpRequest.Builder rb = HttpEgress.newRequestBuilder(uri).GET();
        authApplier.apply(rb);
        if (dialect == ChatDialect.OPENROUTER) {
            if (egress.options().openrouterReferer() != null) {
                rb.header("http-referer", egress.options().openrouterReferer());
            }
            if (egress.options().openrouterTitle() != null) {
                rb.header("x-title", egress.options().openrouterTitle());
            }
        }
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
        if (dialect == ChatDialect.OPENROUTER) {
            if (egress.options().openrouterReferer() != null) {
                rb.header("http-referer", egress.options().openrouterReferer());
            }
            if (egress.options().openrouterTitle() != null) {
                rb.header("x-title", egress.options().openrouterTitle());
            }
        }
        return rb.build();
    }

    @Override
    public String name() {
        return profile.id();
    }

    @Override
    public ProviderKind kind() {
        return profile.kind();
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
    private final class CompletionsChat implements Chat {
        @Override
        public Set<ChatCapability> capabilities() {
            return capabilities;
        }

        @Override
        public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, false, cancel);
            JsonValue.JsonObject wire = buildBody(request, false, dialect, profile, egress.options());
            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.dispatch(model, OpenAiChatProvider::readCounts),
                    // Built at each attempt, once it is admitted (spec §6.2.1).
                    () ->
                            buildHttpRequest(
                                    endpointUri("chat/completions"),
                                    AdapterSupport.jsonBody(wire),
                                    false),
                    resp -> VendorErrors.openAiDialect(resp, model),
                    body -> {
                        JsonValue.JsonObject val =
                                AdapterSupport.readAnswer(body, "Chat Completions");
                        HttpEgress.ErrorClassifier classify =
                                resp -> VendorErrors.openAiDialect(resp, model);
                        VendorErrors.refuse(kind(), val, classify);
                        // A provider that failed after part of the answer: OpenRouter puts the error on
                        // the choice.
                        if (dialect == ChatDialect.OPENROUTER) {
                            firstChoice(val)
                                    .ifPresent(
                                            choice -> VendorErrors.refuse(kind(), choice, classify));
                        }
                        return parseBody(val, model, kind());
                    },
                    LlmResponse::usage);
        }

        @Override
        public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
            lifecycle.preflight(this, kind(), authMode, request, true, cancel);
            JsonValue.JsonObject wire = buildBody(request, true, dialect, profile, egress.options());
            HttpEgress.StreamHead head =
                    egress.stream(
                            cancel,
                            HttpEgress.CallSpec.dispatchStream(request.model()),
                            // Built at each attempt, once it is admitted (spec §6.2.1).
                            () ->
                                    buildHttpRequest(
                                            endpointUri("chat/completions"),
                                            AdapterSupport.jsonBody(wire),
                                            true),
                            resp -> VendorErrors.openAiDialect(resp, request.model()));

            List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
            ChatStreamTranslator translator =
                    new ChatStreamTranslator(kind(), request.model());
            return egress.openSseStream(head, initial, cancel, translator);
        }
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        lifecycle.enter(cancel);
        return egress.unary(
                cancel,
                HttpEgress.CallSpec.listModels(),
                // Built at each attempt, once it is admitted (spec §6.2.1).
                () -> buildGetRequest(modelsUri()),
                resp -> VendorErrors.openAiDialect(resp, ""),
                body -> AdapterSupport.parseOpenAiModelsList(kind(), body),
                _ -> null);
    }

    /** OpenRouter's decision route; Chat Completions has none. */
    @Override
    public Optional<Decider> decider() {
        return switch (dialect) {
            case OPENROUTER -> Optional.of(decider);
            case GENERIC_COMPAT, AZURE -> Optional.empty();
        };
    }

    /**
     * OpenRouter's decision route, which speaks the System One protocol ({@code spec/v0.3.md} §7.6,
     * OpenRouter); closing the provider ends it. Only an {@code openrouter} provider gives it out.
     */
    private final class OpenRouterDecider implements Decider {
        @Override
        public DecisionCapabilities capabilities() {
            return SystemOneProvider.CAPABILITIES;
        }

        @Override
        public DecisionResponse decide(DecisionRequest request, CancellationToken cancel) {
            Objects.requireNonNull(request, "request");
            lifecycle.enter(cancel);
            Decisions.checkRequest(request, SystemOneProvider.CAPABILITIES);
            JsonValue.JsonObject body =
                    SystemOneProvider.requestBody(
                            request, egress.options().openrouterProviderPreferences());
            String model = request.model();
            return egress.unary(
                    cancel,
                    HttpEgress.CallSpec.decide(model, SystemOneProvider::readUsage),
                    // Built at each attempt, once it is admitted (spec §6.2.1).
                    () ->
                            buildHttpRequest(
                                    endpointUri("decisions"),
                                    AdapterSupport.jsonBody(body),
                                    false),
                    resp -> classifyDecisionError(resp, model),
                    raw -> parseDecisionAnswer(request, raw),
                    SystemOneProvider::callUsage);
        }
    }

    /**
     * The answer to {@code request} in the body of a {@code 2xx} answer from OpenRouter's decision
     * route ({@code spec/v0.3.md} §7.6, OpenRouter): {@link Decisions#parse} for {@link
     * ProviderKind#OPENROUTER}. It is System One's, with the cost and the receipt in {@code
     * upstream_route} as on its chat.
     *
     * @param request the request the body answers
     * @param raw the body
     * @return the answers, one per question in the order asked
     */
    public static DecisionResponse parseDecisionAnswer(DecisionRequest request, byte[] raw) {
        JsonValue.JsonObject body = SystemOneProvider.readBody(raw);
        VendorErrors.refuse(
                ProviderKind.OPENROUTER, body, resp -> classifyDecisionError(resp, request.model()));
        return SystemOneProvider.readDecision(request, body, parseOpenRouterRoute(body));
    }

    /** The error of OpenRouter's decision route: System One's phrases, then the mapping of its chat. */
    private static LlmProviderError classifyDecisionError(
            HttpEgress.ErrorResponse resp, String model) {
        return SystemOneProvider.contextExceeded(
                        resp.status(), VendorErrors.openRouterMessage(resp.body()), model)
                .orElseGet(() -> VendorErrors.openAiDialect(resp, model));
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
    public Optional<SpeechGenerator> speechGenerator() {
        return Optional.of(new HttpSpeechGenerator(new Calls()));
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
            return endpointUri("embeddings");
        }

        @Override
        public JsonValue.JsonObject body(EmbeddingRequest request) {
            return switch (dialect) {
                case OPENROUTER ->
                        Embeddings.openAiBody(
                                request,
                                "base64",
                                egress.options().openrouterProviderPreferences());
                case AZURE, GENERIC_COMPAT -> Embeddings.openAiBody(request, "float", null);
            };
        }

        @Override
        public HttpRequest post(URI uri, byte[] body) {
            return buildHttpRequest(uri, body, false);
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
            return parseEmbeddings(kind(), body, request);
        }

        @Override
        public @Nullable TokenUsage readEmbeddingUsage(JsonValue.JsonObject answer) {
            return HttpEmbedder.callUsage(Embeddings.openAiUsage(answer));
        }

        @Override
        public URI transcriptionUri(String model) {
            return endpointUri("audio/transcriptions");
        }

        @Override
        public CallBody transcriptionBody(
                TranscriptionRequest request, Transcriptions.Audio audio) {
            return switch (dialect) {
                case OPENROUTER ->
                        Transcriptions.openRouterBody(
                                request, audio, egress.options().openrouterProviderPreferences());
                case AZURE, GENERIC_COMPAT ->
                        Transcriptions.openAiBody(request, audio, "language");
            };
        }

        @Override
        public HttpRequest post(URI uri, CallBody body) {
            return buildHttpRequest(uri, body.contentType(), body.encode(), false);
        }

        @Override
        public TranscriptionResponse readTranscript(byte[] body, String model) {
            return parseTranscript(kind(), body, model);
        }

        @Override
        public @Nullable TokenUsage readTranscriptUsage(JsonValue.JsonObject answer) {
            return HttpTranscriber.callUsage(Transcriptions.openAiUsage(answer));
        }

        @Override
        public URI imageUri(ImageRequest request) {
            if (dialect == ChatDialect.OPENROUTER) {
                return endpointUri("images");
            }
            return endpointUri(
                    request.images().isEmpty() ? "images/generations" : "images/edits");
        }

        @Override
        public CallBody imageBody(ImageRequest request) {
            return switch (dialect) {
                case OPENROUTER ->
                        Images.openRouterBody(
                                request, egress.options().openrouterProviderPreferences());
                case AZURE -> Images.compatBody(request, false);
                case GENERIC_COMPAT -> Images.compatBody(request, true);
            };
        }

        @Override
        public LlmProviderError classifyImageError(
                HttpEgress.ErrorResponse resp, String model) {
            return classifyError(resp, model);
        }

        @Override
        public ImageResponse readImages(byte[] body, String model) {
            return parseImages(kind(), body, model);
        }

        @Override
        public @Nullable TokenUsage readImageUsage(JsonValue.JsonObject answer) {
            return HttpImageGenerator.callUsage(Images.openAiUsage(answer));
        }

        @Override
        public URI speechUri(SpeechRequest request) {
            return endpointUri("audio/speech");
        }

        @Override
        public CallBody speechBody(SpeechRequest request) {
            return HttpSpeechGenerator.openAiBody(
                    request,
                    dialect == ChatDialect.OPENROUTER
                            ? egress.options().openrouterProviderPreferences()
                            : null);
        }

        @Override
        public LlmProviderError classifySpeechError(
                HttpEgress.ErrorResponse resp, String model) {
            return classifyError(resp, model);
        }

        @Override
        public SpeechResponse readSpeech(
                @Nullable String contentType, byte[] body, SpeechRequest request) {
            return HttpSpeechGenerator.readAudio(contentType, body, request, kind());
        }

        /** The dialect's speech answers state no usage. */
        @Override
        public @Nullable TokenUsage readSpeechUsage(JsonValue.JsonObject answer) {
            return null;
        }

        @Override
        public URI speechStreamUri(SpeechRequest request) {
            return speechUri(request);
        }

        /** The request of {@code generate_speech}: the body of the answer is the audio. */
        @Override
        public HttpRequest postStream(URI uri, CallBody body) {
            return post(uri, body);
        }

        @Override
        public SpeechStream readSpeechStream(
                HttpEgress.StreamHead head,
                HttpEgress.CallSpec call,
                SpeechRequest request,
                CancellationToken cancel) {
            return HttpSpeechGenerator.audioStream(
                    egress,
                    head,
                    call,
                    request,
                    cancel,
                    (contentType, body) -> readSpeech(contentType, body, request));
        }
    }

    /** The first of an answer's or a chunk's {@code choices}; Chat Completions asks for one. */
    private static Optional<JsonValue.JsonObject> firstChoice(JsonValue.JsonObject answer) {
        return answer.getArray("choices")
                .filter(choices -> !choices.isEmpty())
                .flatMap(choices -> choices.get(0).asObject());
    }

    /** An image or a document as one content part. */
    private static JsonValue mediaPart(ContentBlock.Media media, ChatDialect dialect) {
        return switch (media) {
            case ContentBlock.Image(var source) ->
                    JsonValue.objectBuilder()
                            .put("type", "image_url")
                            .put(
                                    "image_url",
                                    JsonValue.objectBuilder()
                                            .put("url", AdapterSupport.mediaUrl(source))
                                            .build())
                            .build();
            case ContentBlock.Document(var source, var filename) ->
                    filePart(source, filename, dialect);
        };
    }

    private static JsonValue.JsonObject filePart(
            MediaSource source, @Nullable String filename, ChatDialect dialect) {
        JsonValue.JsonObject.Builder file =
                JsonValue.objectBuilder().put("file_data", AdapterSupport.mediaUrl(source));
        String name =
                switch (dialect) {
                    case OPENROUTER -> filename;
                    case GENERIC_COMPAT, AZURE ->
                            filename != null ? filename : AdapterSupport.DEFAULT_DOCUMENT_NAME;
                };
        if (name != null) {
            file.put("filename", name);
        }
        return JsonValue.objectBuilder().put("type", "file").put("file", file.build()).build();
    }

    /** A tool OpenRouter runs; no other Chat Completions provider advertises one (spec §7). */
    private static JsonValue.JsonObject openRouterTool(ProviderTool tool) {
        JsonValue.JsonObject.Builder options = JsonValue.objectBuilder();
        JsonValue.JsonObject parameters =
                switch (tool) {
                    // OpenRouter ignores a parameter it does not know, and names the blocked domains
                    // of its search differently.
                    case ProviderTool.WebSearch search ->
                            AdapterSupport.putOptions(options, search, "excluded_domains").build();
                    case ProviderTool.WebFetch fetch ->
                            AdapterSupport.putOptions(options, fetch, "blocked_domains").build();
                    // Refused pre-flight (spec §2.5 step 5): OpenRouter has none of these here.
                    case ProviderTool.CodeExecution _,
                            ProviderTool.FileSearch _,
                            ProviderTool.Mcp _,
                            ProviderTool.ToolSearch _ ->
                            throw new LlmProviderError.CapabilityUnsupported(tool.capability())
                                    .toException();
                };
        JsonValue.JsonObject.Builder wire =
                JsonValue.objectBuilder()
                        .put("type", "openrouter:" + tool.capability().wireValue());
        if (!parameters.isEmpty()) {
            wire.put("parameters", parameters);
        }
        return wire.build();
    }

    /** The URL citations in the {@code annotations} of a message or a delta. */
    private static List<Citation> annotationCitations(JsonValue.JsonObject obj) {
        return AdapterSupport.citations(
                obj,
                "annotations",
                annotation ->
                        "url_citation".equals(annotation.getString("type").orElse(""))
                                ? annotation
                                        .getObject("url_citation")
                                        .flatMap(AdapterSupport::urlCitation)
                                : Optional.empty());
    }

    private static JsonValue.JsonObject buildBody(
            LlmRequest request,
            boolean stream,
            ChatDialect dialect,
            ProviderProfile profile,
            ClientOptions options) {
        List<JsonValue> wireMessages = new ArrayList<>();
        for (Message msg : request.messages()) {
            switch (msg.role()) {
                case SYSTEM -> {
                    StringBuilder text = new StringBuilder();
                    for (ContentBlock block : msg.content()) {
                        switch (block) {
                            case ContentBlock.Text(var t, _, _, _) -> text.append(t);
                            case ContentBlock.Image _,
                                    ContentBlock.Document _,
                                    ContentBlock.ToolUse _,
                                    ContentBlock.ToolResult _,
                                    ContentBlock.Thinking _,
                                    ContentBlock.RedactedThinking _,
                                    ContentBlock.ProviderTool _ ->
                                    throw new LlmProviderError.Configuration(
                                                    "system message may contain only text content blocks")
                                            .toException();
                        }
                    }
                    wireMessages.add(
                            JsonValue.objectBuilder()
                                    .put("role", "system")
                                    .put("content", text.toString())
                                    .build());
                }
                case USER -> {
                    StringBuilder textParts = new StringBuilder();
                    List<JsonValue> parts = new ArrayList<>();
                    boolean hasMedia = false;
                    for (ContentBlock block : msg.content()) {
                        switch (block) {
                            case ContentBlock.ToolResult(
                                            var toolUseId,
                                            var output,
                                            var isError,
                                            var media,
                                            _) -> {
                                JsonValue content =
                                        AdapterSupport.toolResultOutput(
                                                output,
                                                isError,
                                                "text",
                                                media.stream()
                                                        .map(item -> mediaPart(item, dialect))
                                                        .toList());
                                wireMessages.add(
                                        JsonValue.objectBuilder()
                                                .put("role", "tool")
                                                .put("tool_call_id", toolUseId)
                                                .put("content", content)
                                                .build());
                            }
                            case ContentBlock.Text(var text, _, _, _) -> {
                                textParts.append(text);
                                parts.add(
                                        JsonValue.objectBuilder()
                                                .put("type", "text")
                                                .put("text", text)
                                                .build());
                            }
                            case ContentBlock.Media media -> {
                                hasMedia = true;
                                parts.add(mediaPart(media, dialect));
                            }
                            case ContentBlock.ToolUse _,
                                    ContentBlock.Thinking _,
                                    ContentBlock.RedactedThinking _,
                                    ContentBlock.ProviderTool _ ->
                                    throw new LlmProviderError.Internal(
                                                    "a user message with a block of another role passed the pre-flight")
                                            .toException();
                        }
                    }
                    if (hasMedia) {
                        wireMessages.add(
                                JsonValue.objectBuilder()
                                        .put("role", "user")
                                        .put("content", JsonValue.array(parts))
                                        .build());
                    } else if (!textParts.isEmpty()) {
                        wireMessages.add(
                                JsonValue.objectBuilder()
                                        .put("role", "user")
                                        .put("content", textParts.toString())
                                        .build());
                    }
                }
                case ASSISTANT -> {
                    StringBuilder textParts = new StringBuilder();
                    List<JsonValue> toolCalls = new ArrayList<>();
                    StringBuilder reasoning = new StringBuilder();
                    List<JsonValue> reasoningDetails = new ArrayList<>();
                    for (ContentBlock block : msg.content()) {
                        switch (block) {
                            case ContentBlock.Text(var text, _, _, _) -> textParts.append(text);
                            case ContentBlock.ToolUse(var id, var name, var input, _, _, _) -> {
                                String args = AdapterSupport.jsonInString(input);
                                toolCalls.add(
                                        JsonValue.objectBuilder()
                                                .put("id", id)
                                                .put("type", "function")
                                                .put(
                                                        "function",
                                                        JsonValue.objectBuilder()
                                                                .put("name", name)
                                                                .put("arguments", args)
                                                                .build())
                                                .build());
                            }
                            // What another provider signed or encrypted is left out.
                            case ContentBlock.Thinking(
                                            var text, var signature, var encrypted, var provider) -> {
                                if (encrypted != null && provider == ProviderKind.OPENROUTER) {
                                    reasoningDetails.addAll(parseReasoningDetails(encrypted));
                                } else if (encrypted == null && signature == null) {
                                    reasoning.append(text);
                                }
                            }
                            // Only as a part of the content, or left out of the message.
                            case ContentBlock.RedactedThinking _, ContentBlock.ProviderTool _ -> {}
                            case ContentBlock.Image _,
                                    ContentBlock.Document _,
                                    ContentBlock.ToolResult _ ->
                                    throw new LlmProviderError.Internal(
                                                    "an assistant message with a block of another role"
                                                            + " passed the pre-flight")
                                            .toException();
                        }
                    }
                    JsonValue.JsonObject.Builder obj =
                            JsonValue.objectBuilder().put("role", "assistant");
                    Optional<JsonValue> parts = ChatContentParts.write(msg.content(), profile);
                    if (parts.isPresent()) {
                        obj.put("content", parts.get());
                        // The parts hold it.
                        reasoning.setLength(0);
                    } else if (!textParts.isEmpty() || toolCalls.isEmpty()) {
                        obj.put("content", textParts.toString());
                    }
                    if (!toolCalls.isEmpty()) {
                        obj.put("tool_calls", JsonValue.array(toolCalls));
                    }
                    switch (dialect) {
                        case OPENROUTER -> {
                            if (!reasoningDetails.isEmpty()) {
                                obj.put("reasoning_details", JsonValue.array(reasoningDetails));
                            } else if (!reasoning.isEmpty()) {
                                obj.put("reasoning", reasoning.toString());
                            }
                        }
                        // Servers differ in the field they take, and some refuse an unknown one:
                        // only the field the profile names (never set on Azure) is sent.
                        case GENERIC_COMPAT, AZURE -> {
                            if (!reasoning.isEmpty()) {
                                profile.reasoningField()
                                        .ifPresent(
                                                f -> obj.put(f.wireValue(), reasoning.toString()));
                            }
                        }
                    }
                    wireMessages.add(obj.build());
                }
            }
        }

        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("messages", JsonValue.array(wireMessages));
        switch (dialect) {
            case AZURE -> body.put("max_completion_tokens", request.maxTokens());
            case GENERIC_COMPAT, OPENROUTER -> body.put("max_tokens", request.maxTokens());
        }
        body.put("stream", stream);
        if (stream) {
            body.put("stream_options", JsonValue.objectBuilder().put("include_usage", true).build());
        }

        if (!request.tools().isEmpty() || !request.providerTools().isEmpty()) {
            List<JsonValue> tools = new ArrayList<>();
            for (ToolDefinition t : request.tools()) {
                tools.add(
                        JsonValue.objectBuilder()
                                .put("type", "function")
                                .put(
                                        "function",
                                        JsonValue.objectBuilder()
                                                .put("name", t.name())
                                                .put("description", t.description())
                                                .put("parameters", t.inputSchema())
                                                .put("strict", AdapterSupport.strict(t))
                                                .build())
                                .build());
            }
            for (ProviderTool tool : request.providerTools()) {
                tools.add(openRouterTool(tool));
            }
            body.put("tools", JsonValue.array(tools));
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
                                        .put(
                                                "function",
                                                JsonValue.objectBuilder()
                                                        .put("name", name)
                                                        .build())
                                        .build();
                    };
            body.put("tool_choice", wireTc);
        }

        switch (request.responseFormat()) {
            case ResponseFormat.Auto _ -> {}
            case ResponseFormat.JsonSchema(var name, var schema) ->
                    body.put(
                            "response_format",
                            JsonValue.objectBuilder()
                                    .put("type", "json_schema")
                                    .put(
                                            "json_schema",
                                            JsonValue.objectBuilder()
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
        if (request.sampling().topK() != null) {
            body.put("top_k", request.sampling().topK().longValue());
        }
        if (request.reasoning() != null) {
            switch (dialect) {
                case OPENROUTER ->
                        body.put(
                                "reasoning",
                                JsonValue.objectBuilder()
                                        .put("effort", request.reasoning().wireValue())
                                        .build());
                case AZURE, GENERIC_COMPAT ->
                        body.put("reasoning_effort", request.reasoning().wireValue());
            }
        }
        if (dialect == ChatDialect.OPENROUTER
                && options.openrouterProviderPreferences() != null) {
            body.put("provider", options.openrouterProviderPreferences());
        }

        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    /**
     * OpenRouter's {@code reasoning_details} as this adapter returned them in a thinking block's
     * {@code encrypted} value, or no items for another vendor's value.
     */
    private static List<JsonValue> parseReasoningDetails(String encrypted) {
        JsonValue parsed;
        try {
            parsed = JsonCodec.parse(encrypted);
        } catch (IllegalArgumentException ignored) {
            return List.of();
        }
        return parsed instanceof JsonValue.JsonArray(var items)
                        && items.stream().allMatch(JsonValue.JsonObject.class::isInstance)
                ? items
                : List.of();
    }

    /**
     * The reasoning text of a message or a delta: {@code reasoning_content} (DeepSeek), or else
     * {@code reasoning} (OpenRouter, vLLM).
     */
    private static Optional<String> reasoningText(JsonValue.JsonObject obj) {
        return obj.getString("reasoning_content")
                .filter(s -> !s.isEmpty())
                .or(() -> obj.getString("reasoning").filter(s -> !s.isEmpty()));
    }

    private static final UsageForm USAGE_FORM =
            new UsageForm(
                    OpenAiChatProvider::usageCounts,
                    Map.of(
                            "prompt_tokens", List.of(),
                            "completion_tokens", List.of(),
                            "prompt_tokens_details", List.of("cached_tokens", "cache_write_tokens"),
                            "server_tool_use_details", List.of("web_search_requests")));

    /** The counts of a unary answer. */
    private static @Nullable TokenUsage readCounts(JsonValue.JsonObject answer) {
        return usageCounts(answer.getObject("usage").orElseGet(JsonValue::emptyObject));
    }

    private static @Nullable TokenUsage usageCounts(JsonValue.JsonObject usage) {
        return AdapterSupport.reported(
                new TokenUsage(
                        AdapterSupport.tokenCount(usage, "prompt_tokens").orElse(null),
                        AdapterSupport.tokenCount(usage, "completion_tokens").orElse(null),
                        AdapterSupport.countIn(usage, "prompt_tokens_details", "cached_tokens"),
                        AdapterSupport.countIn(usage, "prompt_tokens_details", "cache_write_tokens"),
                        AdapterSupport.countIn(
                                usage, "server_tool_use_details", "web_search_requests"),
                        JsonValue.emptyObject()));
    }

    /** Reads a {@code transcribe} answer of OpenAI's dialect ({@code spec/v0.3.md} §7.3). */
    static TranscriptionResponse parseTranscript(ProviderKind kind, byte[] body, String model) {
        JsonValue.JsonObject answer = AdapterSupport.readAnswer(body, "transcription");
        VendorErrors.refuse(kind, answer, resp -> VendorErrors.openAiDialect(resp, model));
        return Transcriptions.readOpenAi(
                answer, kind == ProviderKind.OPENROUTER ? parseOpenRouterRoute(answer) : null);
    }

    /** Reads a {@code generate_image} answer of OpenAI's dialect ({@code spec/v0.3.md} §7.4). */
    static ImageResponse parseImages(ProviderKind kind, byte[] body, String model) {
        JsonValue.JsonObject answer = AdapterSupport.readAnswer(body, "image");
        VendorErrors.refuse(kind, answer, resp -> VendorErrors.openAiDialect(resp, model));
        return Images.readOpenAi(
                answer, kind == ProviderKind.OPENROUTER ? parseOpenRouterRoute(answer) : null);
    }

    /** Reads an {@code embed} answer of OpenAI's dialect ({@code spec/v0.3.md} §7.2). */
    static EmbeddingResponse parseEmbeddings(
            ProviderKind kind, byte[] body, EmbeddingRequest request) {
        JacksonBridge.Apart answer = Embeddings.readAnswer(body, "data");
        JsonValue.JsonObject rest = answer.rest();
        VendorErrors.refuse(kind, rest, resp -> Embeddings.openAiError(resp, request.model()));
        return new EmbeddingResponse(
                Embeddings.vectorsInOrder(answer.taken(), "embedding", request),
                rest.getString("model").filter(name -> !name.isEmpty()).orElse(null),
                Embeddings.openAiUsage(rest),
                kind == ProviderKind.OPENROUTER ? parseOpenRouterRoute(rest) : null);
    }

    /**
     * {@code usage.cost} as the settled cost and the response {@code id} as the receipt (spec §7,
     * OpenRouter); {@code null} when the body has neither.
     */
    private static @Nullable UpstreamRoute parseOpenRouterRoute(JsonValue.JsonObject val) {
        String settledCostUsd = null;
        Optional<JsonValue> costOpt = val.getObject("usage").flatMap(u -> u.optional("cost"));
        if (costOpt.isPresent()) {
            JsonValue c = costOpt.get();
            if (c instanceof JsonValue.JsonString(var s)) {
                settledCostUsd = s.isEmpty() ? null : s;
            } else if (c instanceof JsonValue.JsonNumber n) {
                settledCostUsd =
                        new BigDecimal(n.decimalString()).stripTrailingZeros().toPlainString();
            }
        }
        String providerReceipt = val.getString("id").filter(s -> !s.isEmpty()).orElse(null);
        if (settledCostUsd != null || providerReceipt != null) {
            return new UpstreamRoute(settledCostUsd, providerReceipt);
        }
        return null;
    }

    /**
     * Whether an answer with this finish reason may stop in the middle of a tool call: at the token
     * limit, or where a content filter cut it (spec §7).
     */
    private static boolean endsMidCall(String finishReason) {
        return "length".equals(finishReason) || "content_filter".equals(finishReason);
    }

    private static FinishReason mapFinishReason(String raw) {
        if (raw == null || "stop".equals(raw)) {
            return FinishReason.END_TURN;
        }
        return switch (raw) {
            case "length" -> FinishReason.MAX_TOKENS;
            case "tool_calls", "function_call" -> FinishReason.TOOL_USE;
            case "content_filter" -> FinishReason.filtered(SafetyCategory.SAFETY);
            default -> FinishReason.filtered(SafetyCategory.other(raw));
        };
    }

    /** The id of a call the server gave none (spec §7). */
    private static String mintedCallId() {
        return "chat-call:" + UUID.randomUUID();
    }

    private static final String A_TOOL_CALL = "a Chat Completions tool call";

    /** The {@code function} of an entry of {@code tool_calls}, which must be a function call (spec §7). */
    private static Optional<JsonValue.JsonObject> calledFunction(JsonValue.JsonObject call) {
        Optional<String> type =
                AdapterSupport.nonEmpty(call, "type").filter(name -> !name.equals("function"));
        if (type.isPresent()) {
            throw AdapterSupport.malformed(
                    A_TOOL_CALL + " has the type " + type.get() + ", which the client does not know");
        }
        Optional<JsonValue> function = call.optional("function").filter(value -> !value.isNull());
        if (function.isPresent() && function.get().asObject().isEmpty()) {
            throw AdapterSupport.malformed(
                    "the function of a Chat Completions tool call is not a JSON object");
        }
        return function.flatMap(JsonValue::asObject);
    }

    /** Whether an entry of {@code tool_calls} names a tool: one that does not is no call (spec §7). */
    private static boolean isNamedCall(JsonValue tc) {
        return tc.asObject()
                .flatMap(call -> call.getObject("function"))
                .flatMap(function -> AdapterSupport.nonEmpty(function, "name"))
                .isPresent();
    }

    private static LlmResponse parseBody(
            JsonValue.JsonObject obj, String fallbackModel, ProviderKind kind) {
        boolean isOpenRouter = kind == ProviderKind.OPENROUTER;
        List<ContentBlock> content = new ArrayList<>();
        boolean sawRefusal = false;
        boolean sawToolCall = false;

        if (obj.getArray("choices").filter(choices -> !choices.isEmpty()).isEmpty()) {
            throw AdapterSupport.noAnswer("Chat Completions", "choices");
        }
        Optional<JsonValue.JsonObject> choiceOpt = firstChoice(obj);
        String rawFinish = choiceOpt
                        .flatMap(c -> c.getString("finish_reason"))
                        .filter(s -> !s.isEmpty())
                        .orElse(null);
        boolean isCutOff = endsMidCall(rawFinish);

        JsonValue.JsonObject msg =
                choiceOpt
                        .flatMap(c -> c.getObject("message"))
                        .orElseThrow(() -> AdapterSupport.noAnswer("Chat Completions", "message"));
        reasoningText(msg)
                .ifPresent(t -> content.add(new ContentBlock.Thinking(t, null, null, null)));
        String refusal = msg.getString("refusal").orElse("");
        if (!refusal.isEmpty()) {
            sawRefusal = true;
            content.add(ContentBlock.text(refusal));
        }
        ChatContentParts.join(
                content, ChatContentParts.read(msg), kind, annotationCitations(msg));
        Optional<JsonValue.JsonArray> tcsOpt = msg.getArray("tool_calls");
        if (tcsOpt.isPresent()) {
            List<JsonValue> tcs = tcsOpt.get().elements();
            for (int i = 0; i < tcs.size(); i++) {
                // Only the last call can be cut off (spec §7).
                boolean cutOff = isCutOff && i == tcs.size() - 1;
                JsonValue.JsonObject tc = AdapterSupport.jsonEntry(tcs.get(i), A_TOOL_CALL);
                JsonValue.JsonObject func =
                        calledFunction(tc)
                                .orElseThrow(
                                        () ->
                                                AdapterSupport.malformed(
                                                        A_TOOL_CALL + " has no function"));
                String name = func.getString("name").orElse("");
                String argsStr = AdapterSupport.toolArguments(func.get("arguments"));
                if (name.isEmpty()) {
                    if (argsStr.isEmpty()) {
                        continue;
                    }
                    throw AdapterSupport.noOpenCall();
                }
                JsonValue.JsonObject input;
                if (argsStr.isEmpty() && !cutOff) {
                    input = JsonValue.emptyObject();
                } else {
                    JsonValue parsed;
                    try {
                        parsed = AdapterSupport.parseModelJson(argsStr);
                    } catch (IllegalArgumentException ex) {
                        if (cutOff) {
                            continue;
                        }
                        throw new LlmProviderError.Parse(
                                        "Chat Completions tool arguments must be a JSON object")
                                .toException();
                    }
                    if (parsed.isNull() && !cutOff) { // no arguments (spec §7)
                        parsed = JsonValue.emptyObject();
                    }
                    if (!(parsed instanceof JsonValue.JsonObject m)) {
                        if (cutOff) {
                            continue;
                        }
                        throw new LlmProviderError.Parse(
                                        "Chat Completions tool arguments must be a JSON object")
                                .toException();
                    }
                    input = m;
                }
                sawToolCall = true;
                String id =
                        AdapterSupport.nonEmpty(tc, "id")
                                .orElseGet(OpenAiChatProvider::mintedCallId);
                content.add(new ContentBlock.ToolUse(id, name, input, null));
            }
        }
        if (isOpenRouter) {
            String replay = ReasoningDetails.encode(ReasoningDetails.itemsOf(msg));
            if (replay != null) {
                // As the stream aggregator does (spec §7): on the thinking block when
                // nothing follows it. A tool call ends that block even when it is dropped
                // as truncated.
                boolean called =
                        msg.getArray("tool_calls").stream()
                                .flatMap(a -> a.elements().stream())
                                .anyMatch(OpenAiChatProvider::isNamedCall);
                if (!called
                        && !content.isEmpty()
                        && content.getLast()
                                instanceof ContentBlock.Thinking(var t, var signature, _, _)) {
                    content.removeLast();
                    content.add(
                            new ContentBlock.Thinking(
                                    t, signature, replay, ProviderKind.OPENROUTER));
                } else {
                    content.add(new ContentBlock.Thinking("", null, replay, ProviderKind.OPENROUTER));
                }
            }
        }
        FinishReason finishReason =
                sawRefusal
                        ? FinishReason.filtered(SafetyCategory.SAFETY)
                        : mapFinishReason(rawFinish);
        // As the stream aggregator does (spec §4.2): only end_turn becomes tool_use.
        if (sawToolCall && finishReason instanceof FinishReason.EndTurn) {
            finishReason = FinishReason.TOOL_USE;
        }

        String modelId = obj.getString("model").filter(s -> !s.isEmpty()).orElse(fallbackModel);
        return new LlmResponse(
                content,
                finishReason,
                USAGE_FORM.read(obj.getObject("usage")),
                modelId,
                AdapterSupport.nonEmpty(obj, "service_tier").orElse(null),
                isOpenRouter ? parseOpenRouterRoute(obj) : null);
    }

    /**
     * OpenRouter's {@code reasoning_details} (spec §7). An instance collects them from a stream's
     * deltas: the pieces of one item are joined, every other item and field is kept as it came.
     */
    private static final class ReasoningDetails {
        private final List<JsonValue> items = new ArrayList<>();

        /** The last item while a later piece may continue it, else null; not yet in items. */
        private Map<String, JsonValue> open;

        /** The field of the open item whose pieces are appended. */
        private String openTextKey;

        /** The open item's text so far, or null when it has none. */
        private StringBuilder openText;

        /** The items of a message or a delta, as they came. */
        static List<JsonValue> itemsOf(JsonValue.JsonObject messageOrDelta) {
            return messageOrDelta.getArray("reasoning_details").stream()
                    .flatMap(a -> a.elements().stream())
                    .filter(JsonValue.JsonObject.class::isInstance)
                    .toList();
        }

        /** The opaque value that replays the items, or null when there are none. */
        static String encode(List<JsonValue> items) {
            return items.isEmpty() ? null : JcsCanonicalizer.canonicalize(JsonValue.array(items));
        }

        void addDelta(JsonValue.JsonObject delta) {
            for (JsonValue value : itemsOf(delta)) {
                value.asObject().ifPresent(this::addItem);
            }
        }

        private void addItem(JsonValue.JsonObject item) {
            String textKey =
                    switch (item.getString("type").orElse("")) {
                        case "reasoning.text" -> "text";
                        case "reasoning.summary" -> "summary";
                        default -> null;
                    };
            if (textKey == null) {
                closeOpenItem();
                items.add(item);
                return;
            }
            // The text key stands for the type: equal keys are equal types.
            boolean continues =
                    open != null
                            && textKey.equals(openTextKey)
                            && Objects.equals(open.get("index"), item.get("index"));
            if (!continues) {
                closeOpenItem();
                open = new LinkedHashMap<>(item.fields());
                openTextKey = textKey;
                openText = item.getString(textKey).map(StringBuilder::new).orElse(null);
                return;
            }
            item.fields()
                    .forEach(
                            (key, value) -> {
                                if (value.isNull()) {
                                    return;
                                }
                                if (!key.equals(openTextKey)) {
                                    open.put(key, value);
                                } else if (value instanceof JsonValue.JsonString(var more)) {
                                    if (openText == null) {
                                        openText = new StringBuilder();
                                    }
                                    openText.append(more);
                                } else {
                                    openText = null;
                                    open.put(key, value);
                                }
                            });
        }

        private void closeOpenItem() {
            if (open == null) {
                return;
            }
            if (openText != null) {
                open.put(openTextKey, JsonValue.of(openText.toString()));
            }
            items.add(new JsonValue.JsonObject(open));
            open = null;
            openTextKey = null;
            openText = null;
        }

        /** Ends the collection: {@link #encode} of its items, which are then cleared. */
        String take() {
            closeOpenItem();
            String replay = encode(items);
            items.clear();
            return replay;
        }
    }

    private static boolean isJsonObject(String raw) {
        try {
            return AdapterSupport.parseModelJson(raw) instanceof JsonValue.JsonObject;
        } catch (IllegalArgumentException ex) {
            return false;
        }
    }

    private static final class ChatStreamTranslator implements HttpEgress.Translator {
        private final ProviderKind kind;
        private final boolean isOpenRouter;
        private final String requestedModel;
        private final ReasoningDetails reasoningDetails = new ReasoningDetails();
        private Long openToolIndex;
        private String openToolId;
        private final StringBuilder openToolArgs = new StringBuilder();
        /** The last id of each call that has no name yet, by index. */
        private final Map<Long, String> earlyIds = new HashMap<>();
        private boolean sawRefusal;
        private boolean finishEmitted;
        private final StreamBlocks<ChatText> blocks = new StreamBlocks<>();
        /** What the events have said of the usage and the tier so far. */
        private final StreamUsage usage = new StreamUsage(USAGE_FORM);

        /** The two texts of a message, a block each. */
        private enum ChatText {
            REFUSAL,
            CONTENT
        }

        ChatStreamTranslator(ProviderKind kind, String requestedModel) {
            this.kind = kind;
            this.isOpenRouter = kind == ProviderKind.OPENROUTER;
            this.requestedModel = requestedModel;
        }

        /** Adds the collected {@code reasoning_details}, once the answer's last block has ended. */
        private void addReasoningDetails(List<StreamingChunk> chunks) {
            String replay = reasoningDetails.take();
            if (replay != null) {
                chunks.add(new StreamingChunk.ThinkingEncrypted(ProviderKind.OPENROUTER, replay));
            }
        }

        private void contentPiece(ChatContentParts.Piece piece, List<StreamingChunk> chunks) {
            switch (piece) {
                case ChatContentParts.Piece.Text(var text) ->
                        blocks.push(chunks, ChatText.CONTENT, text);
                case ChatContentParts.Piece.Thinking(var text, var signature) -> {
                    chunks.add(new StreamingChunk.ThinkingDelta(text));
                    if (signature != null) {
                        chunks.add(new StreamingChunk.ThinkingSignature(kind, signature));
                    }
                }
                case ChatContentParts.Piece.Other(var data) ->
                        chunks.add(new StreamingChunk.ProviderTool(kind, data));
            }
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
            List<StreamingChunk> chunks = new ArrayList<>();
            if ("[DONE]".equals(data)) {
                if (openToolIndex != null) {
                    openToolIndex = null;
                    openToolId = null;
                    chunks.add(StreamingChunk.TOOL_USE_STOP);
                }
                addReasoningDetails(chunks);
                if (!finishEmitted) {
                    finishEmitted = true;
                    FinishReason fr =
                            sawRefusal
                                    ? FinishReason.filtered(SafetyCategory.SAFETY)
                                    : FinishReason.END_TURN;
                    chunks.add(new StreamingChunk.MessageDelta(fr, null, usage.serviceTier()));
                }
                return chunks;
            }

            JsonValue.JsonObject val = AdapterSupport.readEvent(data, "Chat");
            // Before anything that can fail: an event that fails states its usage too (spec §6.5).
            Optional<JsonValue.JsonObject> stated = val.getObject("usage");
            stated.ifPresent(usage::add);
            usage.nameTier(AdapterSupport.nonEmpty(val, "service_tier"));

            VendorErrors.refuse(
                    kind, val, resp -> VendorErrors.openAiDialect(resp, requestedModel));

            val.getString("model")
                    .filter(m -> !m.isEmpty())
                    .ifPresent(m -> chunks.add(new StreamingChunk.ModelId(m)));
            if (isOpenRouter) {
                UpstreamRoute route = parseOpenRouterRoute(val);
                if (route != null) {
                    chunks.add(new StreamingChunk.UpstreamRouteChunk(route));
                }
            }

            Optional<JsonValue.JsonObject> choiceOpt = firstChoice(val);

            if (choiceOpt.isPresent()) {
                JsonValue.JsonObject choice = choiceOpt.get();
                Optional<JsonValue.JsonObject> deltaOpt = choice.getObject("delta");
                if (deltaOpt.isPresent()) {
                    JsonValue.JsonObject delta = deltaOpt.get();
                    reasoningText(delta)
                            .ifPresent(t -> chunks.add(new StreamingChunk.ThinkingDelta(t)));
                    if (isOpenRouter && !finishEmitted) {
                        reasoningDetails.addDelta(delta);
                    }
                    delta.getString("refusal")
                            .filter(r -> !r.isEmpty())
                            .ifPresent(
                                    r -> {
                                        sawRefusal = true;
                                        blocks.push(chunks, ChatText.REFUSAL, r);
                                    });
                    for (ChatContentParts.Piece piece : ChatContentParts.read(delta)) {
                        contentPiece(piece, chunks);
                    }
                    for (Citation citation : annotationCitations(delta)) {
                        chunks.add(new StreamingChunk.CitationChunk(citation));
                    }
                    Optional<JsonValue.JsonArray> tcsOpt = delta.getArray("tool_calls");
                    if (tcsOpt.isPresent()) {
                        for (JsonValue tcVal : tcsOpt.get().elements()) {
                            JsonValue.JsonObject tc = AdapterSupport.jsonEntry(tcVal, A_TOOL_CALL);
                            long idx = AdapterSupport.index(tc, "index");
                            Optional<JsonValue.JsonObject> func = calledFunction(tc);
                            String name = func.flatMap(f -> f.getString("name")).orElse("");
                            String rawId =
                                    tc.getString("id").filter(s -> !s.isEmpty()).orElse(null);
                            if (!name.isEmpty()) {
                                boolean sameOpenTool =
                                        openToolIndex != null
                                                && openToolIndex == idx
                                                && (rawId == null || rawId.equals(openToolId));
                                if (!sameOpenTool) {
                                    if (openToolIndex != null) {
                                        chunks.add(StreamingChunk.TOOL_USE_STOP);
                                    }
                                    String earlyId = earlyIds.remove(idx);
                                    String id = rawId != null ? rawId : earlyId;
                                    if (id == null) {
                                        id = mintedCallId();
                                    }
                                    openToolIndex = idx;
                                    openToolId = id;
                                    openToolArgs.setLength(0);
                                    chunks.add(new StreamingChunk.ToolUseStart(id, name));
                                }
                            } else if (rawId != null
                                    && (openToolIndex == null || openToolIndex != idx)) {
                                earlyIds.put(idx, rawId);
                            }
                            String args =
                                    AdapterSupport.toolArguments(
                                            func.map(f -> f.get("arguments")).orElse(null));
                            if (!args.isEmpty()) {
                                if (openToolIndex == null || openToolIndex != idx) {
                                    throw AdapterSupport.noOpenCall();
                                }
                                openToolArgs.append(args);
                                chunks.add(new StreamingChunk.ToolUseDelta(args));
                            }
                        }
                    }
                    blocks.after(chunks, 0L);
                }

                Optional<String> frOpt =
                        choice.getString("finish_reason").filter(s -> !s.isEmpty());
                if (frOpt.isPresent()) {
                    FinishReason fr =
                            sawRefusal
                                    ? FinishReason.filtered(SafetyCategory.SAFETY)
                                    : mapFinishReason(frOpt.get());
                    if (openToolIndex != null) {
                        openToolIndex = null;
                        openToolId = null;
                        if (!endsMidCall(frOpt.get())
                                || isJsonObject(openToolArgs.toString())) {
                            chunks.add(StreamingChunk.TOOL_USE_STOP);
                        }
                    }
                    addReasoningDetails(chunks);
                    finishEmitted = true;
                    chunks.add(new StreamingChunk.MessageDelta(fr, null, usage.serviceTier()));
                }
            }

            TokenUsage soFar = stated.isPresent() ? usage.read() : null;
            if (soFar != null) {
                chunks.add(new StreamingChunk.MessageDelta(null, soFar, usage.serviceTier()));
            }

            return chunks;
        }
    }
}

package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.CancellationToken;
import io.descoped.llm.client.ClientOptions;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.Message;
import io.descoped.llm.client.ModelInfo;
import io.descoped.llm.client.Preflight;
import io.descoped.llm.client.ProviderAuthMode;
import io.descoped.llm.client.ProviderCapability;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.ResponseFormat;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.ToolChoice;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.AsciiHosts;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.schema.SchemaValidator;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.math.BigDecimal;
import java.net.URI;
import java.net.http.HttpHeaders;
import java.net.http.HttpRequest;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * OpenAI Chat Completions dialect adapter covering {@code openai_compatible} (generic / loopback /
 * Azure) and {@code openrouter} ({@code spec/v0.1.md} §7).
 */
public final class OpenAiChatProvider implements LlmProvider {
    /** Default OpenRouter API base URL. */
    public static final String OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1";

    private static final Set<ProviderCapability> DEFAULT_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ProviderCapability.BASIC_COMPLETION,
                            ProviderCapability.STREAMING,
                            ProviderCapability.TOOL_USE,
                            ProviderCapability.STRUCTURED_OUTPUTS,
                            ProviderCapability.MULTI_TURN_REASONING));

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
    private final Set<ProviderCapability> capabilities;
    private final AtomicBoolean closed = new AtomicBoolean(false);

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
        this.egress = new HttpEgress(Objects.requireNonNull(options, "options"));
        this.capabilities =
                options.capabilitiesOverride() != null
                        ? options.capabilitiesOverride()
                        : DEFAULT_CAPABILITIES;
    }

    URI endpointUri() {
        String url =
                switch (dialect) {
                    case AZURE -> {
                        String base =
                                profile.baseUrl()
                                        .map(AsciiHosts::requestBase)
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
                                + "/chat/completions?api-version="
                                + AdapterSupport.encodeQueryParam(apiVersion);
                    }
                    case GENERIC_COMPAT -> {
                        String base =
                                profile.baseUrl()
                                        .map(AsciiHosts::requestBase)
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing openai_compatible base_url")
                                                                .toException());
                        yield base + "/v1/chat/completions";
                    }
                    case OPENROUTER -> {
                        String base =
                                AsciiHosts.requestBase(
                                        profile.baseUrl().orElse(OPENROUTER_DEFAULT_BASE_URL));
                        yield base + "/chat/completions";
                    }
                };
        return URI.create(url);
    }

    URI modelsUri() {
        String url =
                switch (dialect) {
                    case AZURE -> {
                        String base =
                                profile.baseUrl()
                                        .map(AsciiHosts::requestBase)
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
                                        .map(AsciiHosts::requestBase)
                                        .orElseThrow(
                                                () ->
                                                        new LlmProviderError.Configuration(
                                                                        "missing openai_compatible base_url")
                                                                .toException());
                        yield base + "/v1/models";
                    }
                    case OPENROUTER -> {
                        String base =
                                AsciiHosts.requestBase(
                                        profile.baseUrl().orElse(OPENROUTER_DEFAULT_BASE_URL));
                        yield base + "/models";
                    }
                };
        return URI.create(url);
    }

    private void checkNotClosed() {
        if (closed.get()) {
            throw new LlmProviderError.Configuration("provider has been closed").toException();
        }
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
        HttpRequest.Builder rb =
                HttpEgress.newRequestBuilder(uri)
                        .header("content-type", "application/json")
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

    private LlmProviderError classifyError(
            int status, HttpHeaders headers, byte[] rawBody, String model) {
        if (dialect == ChatDialect.OPENROUTER) {
            Optional<LlmProviderError> orErr = classifyOpenRouterError(status, rawBody);
            if (orErr.isPresent()) {
                return orErr.get();
            }
        }
        AdapterSupport.OpenAiErrorParse err =
                AdapterSupport.parseOpenAiError(status, rawBody, model);
        if (err.classified() != null) {
            return err.classified();
        }
        return HttpEgress.classifyGenericStatus(
                status, headers, err.fallbackMessage(), egress.options().maxRetryAfter());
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
        byte[] payload =
                JsonCodec.stringify(buildBody(request, false, dialect, egress.options()))
                        .getBytes(StandardCharsets.UTF_8);
        URI uri = endpointUri();

        HttpEgress.UnaryResponse resp =
                egress.sendUnaryWithRetry(cancel, () -> buildHttpRequest(uri, payload, false));

        if (resp.status() < 200 || resp.status() >= 300) {
            throw classifyError(resp.status(), resp.headers(), resp.body(), request.model())
                    .toException();
        }

        JsonValue val;
        try {
            val = JsonCodec.parse(resp.body());
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Parse("invalid Chat Completions JSON: " + ex.getMessage())
                    .toException();
        }
        Optional<JsonValue.JsonObject> errObj = val.asObject().flatMap(o -> o.getObject("error"));
        if (errObj.isPresent()) {
            throw classifyErrorObject(
                            errObj.get(),
                            resp.body(),
                            request.model(),
                            dialect == ChatDialect.OPENROUTER)
                    .toException();
        }
        return parseBody(val, request.model(), dialect == ChatDialect.OPENROUTER);
    }

    @Override
    public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        Preflight.check(this, request, true, cancel);
        byte[] payload =
                JsonCodec.stringify(buildBody(request, true, dialect, egress.options()))
                        .getBytes(StandardCharsets.UTF_8);
        URI uri = endpointUri();

        HttpEgress.StreamResponse resp =
                egress.sendStreamWithRetry(cancel, () -> buildHttpRequest(uri, payload, true));

        if (resp.status() < 200 || resp.status() >= 300) {
            byte[] rawBody = egress.readErrorBody(resp.rawStream(), cancel);
            throw classifyError(resp.status(), resp.headers(), rawBody, request.model())
                    .toException();
        }

        List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
        ChatStreamTranslator translator =
                new ChatStreamTranslator(dialect == ChatDialect.OPENROUTER, request.model());
        return egress.openSseStream(resp.rawStream(), initial, cancel, translator::translate);
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        URI uri = modelsUri();

        HttpEgress.UnaryResponse resp =
                egress.sendUnaryWithRetry(cancel, () -> buildGetRequest(uri));

        if (resp.status() < 200 || resp.status() >= 300) {
            throw classifyError(resp.status(), resp.headers(), resp.body(), "").toException();
        }

        return AdapterSupport.parseOpenAiModelsList(
                this, resp.body(), dialect == ChatDialect.OPENROUTER);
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

    private static Optional<LlmProviderError> classifyOpenRouterError(int status, byte[] rawBody) {
        String raw = new String(rawBody, StandardCharsets.UTF_8);
        JsonValue val = null;
        try {
            val = JsonCodec.parse(raw);
        } catch (IllegalArgumentException ignored) {
            // Non-JSON body; use raw text.
        }
        Optional<JsonValue.JsonObject> errObj =
                val == null ? Optional.empty() : val.asObject().flatMap(o -> o.getObject("error"));
        String msg = errObj.flatMap(e -> e.getString("message")).orElse(raw);
        Optional<JsonValue.JsonObject> meta = errObj.flatMap(e -> e.getObject("metadata"));

        return switch (status) {
            case 402 -> Optional.of(new LlmProviderError.Configuration(msg));
            case 403 ->
                    present(meta, "reasons")
                            ? Optional.of(new LlmProviderError.Filtered(SafetyCategory.SAFETY))
                            : Optional.empty();
            case 408 -> Optional.of(new LlmProviderError.Transient(status, "408: " + msg));
            case 502 -> {
                if (present(meta, "provider_name")) {
                    yield Optional.of(new LlmProviderError.Transient(status, "502: " + msg));
                }
                yield Optional.of(new LlmProviderError.Configuration(msg));
            }
            default -> Optional.empty();
        };
    }

    /** An OpenRouter metadata field counts only when present and not JSON null (spec §7). */
    private static boolean present(Optional<JsonValue.JsonObject> meta, String key) {
        return meta.flatMap(m -> m.optional(key)).filter(v -> !v.isNull()).isPresent();
    }

    private static JsonValue.JsonObject buildBody(
            LlmRequest request, boolean stream, ChatDialect dialect, ClientOptions options) {
        List<JsonValue> wireMessages = new ArrayList<>();
        for (Message msg : request.messages()) {
            switch (msg.role()) {
                case SYSTEM -> {
                    StringBuilder text = new StringBuilder();
                    for (ContentBlock block : msg.content()) {
                        switch (block) {
                            case ContentBlock.Text(var t) -> text.append(t);
                            case ContentBlock.ToolUse _,
                                    ContentBlock.ToolResult _,
                                    ContentBlock.Thinking _,
                                    ContentBlock.RedactedThinking _ ->
                                    throw new LlmProviderError.Internal(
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
                    for (ContentBlock block : msg.content()) {
                        switch (block) {
                            case ContentBlock.ToolResult(
                                            var toolUseId, var output, var isError) -> {
                                String content =
                                        isError
                                                ? JsonCodec.stringify(
                                                        JsonValue.objectBuilder()
                                                                .put("error", output)
                                                                .build())
                                                : output;
                                wireMessages.add(
                                        JsonValue.objectBuilder()
                                                .put("role", "tool")
                                                .put("tool_call_id", toolUseId)
                                                .put("content", content)
                                                .build());
                            }
                            case ContentBlock.Text(var text) -> textParts.append(text);
                            case ContentBlock.ToolUse _,
                                    ContentBlock.Thinking _,
                                    ContentBlock.RedactedThinking _ ->
                                    throw new LlmProviderError.Internal(
                                                    "user message may contain only text or tool_result blocks")
                                            .toException();
                        }
                    }
                    if (!textParts.isEmpty()) {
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
                    for (ContentBlock block : msg.content()) {
                        switch (block) {
                            case ContentBlock.Text(var text) -> textParts.append(text);
                            case ContentBlock.ToolUse(var id, var name, var input, _) -> {
                                String args = JsonCodec.stringify(input);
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
                            // Omit private reasoning blocks on Chat Completions replay rather than
                            // leaking them into visible assistant content.
                            case ContentBlock.Thinking _, ContentBlock.RedactedThinking _ -> {}
                            case ContentBlock.ToolResult _ ->
                                    throw new LlmProviderError.Internal(
                                                    "assistant message cannot contain tool_result blocks")
                                            .toException();
                        }
                    }
                    JsonValue.JsonObject.Builder obj =
                            JsonValue.objectBuilder().put("role", "assistant");
                    if (!textParts.isEmpty() || toolCalls.isEmpty()) {
                        obj.put("content", textParts.toString());
                    }
                    if (!toolCalls.isEmpty()) {
                        obj.put("tool_calls", JsonValue.array(toolCalls));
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

        if (!request.tools().isEmpty()) {
            List<JsonValue> tools = new ArrayList<>(request.tools().size());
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
                                                .put(
                                                        "strict",
                                                        SchemaValidator.isStrictConformant(
                                                                t.inputSchema()))
                                                .build())
                                .build());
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

        return body.build();
    }

    private static TokenUsage parseUsage(Optional<JsonValue> usageVal) {
        Optional<JsonValue.JsonObject> uOpt = usageVal.flatMap(JsonValue::asObject);
        if (uOpt.isEmpty()) {
            return TokenUsage.ZERO;
        }
        JsonValue.JsonObject u = uOpt.get();
        long inputTokens = AdapterSupport.tokenCount(u, "prompt_tokens").orElse(0L);
        long outputTokens = AdapterSupport.tokenCount(u, "completion_tokens").orElse(0L);
        long cachedTokens =
                u.getObject("prompt_tokens_details")
                        .flatMap(d -> AdapterSupport.tokenCount(d, "cached_tokens"))
                        .orElse(0L);
        return new TokenUsage(inputTokens, outputTokens, cachedTokens);
    }

    private static UpstreamRoute parseOpenRouterRoute(JsonValue.JsonObject val) {
        String settledCostUsd = null;
        Optional<JsonValue> costOpt = val.getObject("usage").flatMap(u -> u.optional("cost"));
        if (costOpt.isPresent()) {
            JsonValue c = costOpt.get();
            if (c instanceof JsonValue.JsonString(var s)) {
                settledCostUsd = s;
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

    private static LlmResponse parseBody(
            JsonValue val, String fallbackModel, boolean isOpenRouter) {
        JsonValue.JsonObject obj =
                val.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "Chat Completions body must be a JSON object")
                                                .toException());
        List<ContentBlock> content = new ArrayList<>();
        boolean sawRefusal = false;
        boolean sawToolCall = false;

        Optional<JsonValue.JsonObject> choiceOpt =
                obj.getArray("choices")
                        .filter(arr -> !arr.isEmpty())
                        .flatMap(arr -> arr.get(0).asObject());
        String rawFinish = choiceOpt.flatMap(c -> c.getString("finish_reason")).orElse(null);
        boolean isLength = "length".equals(rawFinish);

        if (choiceOpt.isPresent()) {
            Optional<JsonValue.JsonObject> msgOpt = choiceOpt.get().getObject("message");
            if (msgOpt.isPresent()) {
                JsonValue.JsonObject msg = msgOpt.get();
                String refusal = msg.getString("refusal").orElse("");
                if (!refusal.isEmpty()) {
                    sawRefusal = true;
                    content.add(ContentBlock.text(refusal));
                } else {
                    String text = msg.getString("content").orElse("");
                    if (!text.isEmpty()) {
                        content.add(ContentBlock.text(text));
                    }
                    Optional<JsonValue.JsonArray> tcsOpt = msg.getArray("tool_calls");
                    if (tcsOpt.isPresent()) {
                        for (JsonValue tcVal : tcsOpt.get().elements()) {
                            Optional<JsonValue.JsonObject> tcOpt = tcVal.asObject();
                            if (tcOpt.isEmpty()) {
                                continue;
                            }
                            JsonValue.JsonObject tc = tcOpt.get();
                            String id = tc.getString("id").orElse("");
                            Optional<JsonValue.JsonObject> func = tc.getObject("function");
                            String name = func.flatMap(f -> f.getString("name")).orElse("");
                            String argsStr = func.flatMap(f -> f.getString("arguments")).orElse("");
                            JsonValue.JsonObject input;
                            if (argsStr.isEmpty()) {
                                input = JsonValue.emptyObject();
                            } else {
                                JsonValue parsed;
                                try {
                                    parsed = JsonCodec.parse(argsStr);
                                } catch (IllegalArgumentException ex) {
                                    if (isLength) {
                                        continue;
                                    }
                                    throw new LlmProviderError.Parse(
                                                    "Chat Completions tool arguments must be a JSON object")
                                            .toException();
                                }
                                if (!(parsed instanceof JsonValue.JsonObject m)) {
                                    if (isLength) {
                                        continue;
                                    }
                                    throw new LlmProviderError.Parse(
                                                    "Chat Completions tool arguments must be a JSON object")
                                            .toException();
                                }
                                input = m;
                            }
                            sawToolCall = true;
                            content.add(new ContentBlock.ToolUse(id, name, input, null));
                        }
                    }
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
                parseUsage(obj.optional("usage")),
                modelId,
                isOpenRouter ? parseOpenRouterRoute(obj) : null);
    }

    /**
     * Classifies a top-level {@code error} object sent in place of a completion: a mid-stream
     * error chunk, or a unary {@code 2xx} body (OpenRouter sends one when the upstream provider
     * fails after the headers went out). Both forms of one failure get one kind (spec §7, Chat
     * Completions).
     */
    private static LlmProviderError classifyErrorObject(
            JsonValue.JsonObject err, byte[] rawBytes, String requestedModel, boolean isOpenRouter) {
        String type = err.getString("type").orElse("");
        String codeStr = err.getString("code").orElse("");
        Optional<Long> codeNum = err.getLong("code");
        if (isOpenRouter && codeNum.isPresent()) {
            Optional<LlmProviderError> orErr =
                    classifyOpenRouterError(codeNum.get().intValue(), rawBytes);
            if (orErr.isPresent()) {
                return orErr.get();
            }
        }
        int status = codeNum.map(Long::intValue).orElse(0);
        if (status == 429
                || "rate_limit_error".equals(type)
                || "rate_limit_exceeded".equals(codeStr)) {
            return new LlmProviderError.RateLimited(null);
        }
        AdapterSupport.OpenAiErrorParse parsedErr =
                AdapterSupport.parseOpenAiError(
                        status == 0 ? 400 : status, rawBytes, requestedModel);
        if (parsedErr.classified() != null) {
            return parsedErr.classified();
        }
        if ((status >= 500 && status <= 599) || "server_error".equals(type)) {
            int s = (status >= 500 && status <= 599) ? status : 500;
            return new LlmProviderError.Transient(s, s + ": " + parsedErr.fallbackMessage());
        }
        int s = (status >= 400 && status <= 499) ? status : 400;
        return new LlmProviderError.Status(s, parsedErr.fallbackMessage());
    }

    private static final class ChatStreamTranslator {
        private final boolean isOpenRouter;
        private final String requestedModel;
        private Long openToolIndex;
        private String openToolId;
        private boolean sawRefusal;
        private boolean finishEmitted;

        ChatStreamTranslator(boolean isOpenRouter, String requestedModel) {
            this.isOpenRouter = isOpenRouter;
            this.requestedModel = requestedModel;
        }

        List<StreamingChunk> translate(SseEvent ev) {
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
                if (!finishEmitted) {
                    finishEmitted = true;
                    FinishReason fr =
                            sawRefusal
                                    ? FinishReason.filtered(SafetyCategory.SAFETY)
                                    : FinishReason.END_TURN;
                    chunks.add(new StreamingChunk.MessageDelta(fr, null));
                }
                return chunks;
            }

            JsonValue.JsonObject val;
            try {
                val =
                        JsonCodec.parse(data)
                                .asObject()
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Parse(
                                                                "Chat SSE frame must be a JSON object")
                                                        .toException());
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Parse("invalid Chat SSE JSON: " + ex.getMessage())
                        .toException();
            }

            Optional<JsonValue.JsonObject> midErr = val.getObject("error");
            if (midErr.isPresent()) {
                throw classifyErrorObject(
                                midErr.get(),
                                data.getBytes(StandardCharsets.UTF_8),
                                requestedModel,
                                isOpenRouter)
                        .toException();
            }

            val.getString("model")
                    .filter(m -> !m.isEmpty())
                    .ifPresent(m -> chunks.add(new StreamingChunk.ModelId(m)));
            if (isOpenRouter) {
                UpstreamRoute route = parseOpenRouterRoute(val);
                if (route != null) {
                    chunks.add(new StreamingChunk.UpstreamRouteChunk(route));
                }
            }

            Optional<JsonValue.JsonObject> choiceOpt =
                    val.getArray("choices")
                            .filter(a -> !a.isEmpty())
                            .flatMap(a -> a.get(0).asObject());

            if (choiceOpt.isPresent()) {
                JsonValue.JsonObject choice = choiceOpt.get();
                Optional<JsonValue.JsonObject> deltaOpt = choice.getObject("delta");
                if (deltaOpt.isPresent()) {
                    JsonValue.JsonObject delta = deltaOpt.get();
                    delta.getString("refusal")
                            .filter(r -> !r.isEmpty())
                            .ifPresent(
                                    r -> {
                                        sawRefusal = true;
                                        chunks.add(new StreamingChunk.TextDelta(r));
                                    });
                    delta.getString("content")
                            .filter(t -> !t.isEmpty())
                            .ifPresent(t -> chunks.add(new StreamingChunk.TextDelta(t)));
                    Optional<JsonValue.JsonArray> tcsOpt = delta.getArray("tool_calls");
                    if (tcsOpt.isPresent()) {
                        for (JsonValue tcVal : tcsOpt.get().elements()) {
                            Optional<JsonValue.JsonObject> tcOpt = tcVal.asObject();
                            if (tcOpt.isEmpty()) {
                                continue;
                            }
                            JsonValue.JsonObject tc = tcOpt.get();
                            long idx = tc.getLong("index").orElse(0L);
                            Optional<JsonValue.JsonObject> func = tc.getObject("function");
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
                                    String id =
                                            rawId != null
                                                    ? rawId
                                                    : "chat-call:" + UUID.randomUUID();
                                    openToolIndex = idx;
                                    openToolId = id;
                                    chunks.add(new StreamingChunk.ToolUseStart(id, name));
                                }
                            }
                            if (openToolIndex != null && openToolIndex == idx) {
                                func.flatMap(f -> f.getString("arguments"))
                                        .filter(a -> !a.isEmpty())
                                        .ifPresent(
                                                a ->
                                                        chunks.add(
                                                                new StreamingChunk.ToolUseDelta(
                                                                        a)));
                            }
                        }
                    }
                }

                Optional<String> frOpt = choice.getString("finish_reason");
                if (frOpt.isPresent()) {
                    FinishReason fr =
                            sawRefusal
                                    ? FinishReason.filtered(SafetyCategory.SAFETY)
                                    : mapFinishReason(frOpt.get());
                    if (openToolIndex != null) {
                        openToolIndex = null;
                        openToolId = null;
                        if (!(fr instanceof FinishReason.MaxTokens)) {
                            chunks.add(StreamingChunk.TOOL_USE_STOP);
                        }
                    }
                    finishEmitted = true;
                    chunks.add(new StreamingChunk.MessageDelta(fr, null));
                }
            }

            JsonValue usageVal = val.get("usage");
            if (usageVal != null && !usageVal.isNull()) {
                chunks.add(new StreamingChunk.MessageDelta(null, parseUsage(Optional.of(usageVal))));
            }

            return chunks;
        }
    }
}

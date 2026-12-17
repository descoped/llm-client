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
import io.descoped.llm.client.Role;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.ToolChoice;
import io.descoped.llm.client.ToolDefinition;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.schema.SchemaValidator;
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
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;

/** Vendor OpenAI Responses API adapter ({@code /v1/responses}, {@code spec/v0.1.md} §7). */
public final class OpenAiResponsesProvider implements LlmProvider {
    /** Default OpenAI API base URL. */
    public static final String DEFAULT_BASE_URL = "https://api.openai.com";

    private static final Set<ProviderCapability> DEFAULT_CAPABILITIES =
            Collections.unmodifiableSet(
                    EnumSet.of(
                            ProviderCapability.BASIC_COMPLETION,
                            ProviderCapability.STREAMING,
                            ProviderCapability.TOOL_USE,
                            ProviderCapability.STRUCTURED_OUTPUTS,
                            ProviderCapability.MULTI_TURN_REASONING,
                            ProviderCapability.PROMPT_CACHING));

    private final ProviderProfile profile;
    private final ProviderAuthMode authMode;
    private final AdapterSupport.AuthHeaderApplier authApplier;
    private final HttpEgress egress;
    private final Set<ProviderCapability> capabilities;
    private final AtomicBoolean closed = new AtomicBoolean(false);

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
        this.egress = new HttpEgress(Objects.requireNonNull(options, "options"));
        this.capabilities =
                options.capabilitiesOverride() != null
                        ? options.capabilitiesOverride()
                        : DEFAULT_CAPABILITIES;
    }

    private URI endpointUri() {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1/responses");
    }

    private URI modelsUri() {
        String base = profile.baseUrl().orElse(DEFAULT_BASE_URL);
        return URI.create(base + "/v1/models");
    }

    private void checkNotClosed() {
        if (closed.get()) {
            throw new LlmProviderError.Configuration("provider has been closed").toException();
        }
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
    public Set<ProviderCapability> capabilities() {
        return capabilities;
    }

    @Override
    public int minOutputTokens() {
        return 16;
    }

    @Override
    public LlmResponse dispatch(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        Preflight.check(this, request, false, cancel);
        byte[] payload = JsonCodec.stringify(buildBody(request, false)).getBytes(StandardCharsets.UTF_8);
        URI uri = endpointUri();

        HttpEgress.UnaryResponse resp =
                egress.sendUnaryWithRetry(
                        cancel,
                        () -> {
                            HttpRequest.Builder rb =
                                    HttpEgress.newRequestBuilder(uri)
                                            .header("content-type", "application/json")
                                            .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
                            authApplier.apply(rb);
                            return rb.build();
                        });

        if (resp.status() < 200 || resp.status() >= 300) {
            AdapterSupport.OpenAiErrorParse err =
                    AdapterSupport.parseOpenAiError(resp.status(), resp.body(), request.model());
            if (err.classified() != null) {
                throw err.classified().toException();
            }
            throw HttpEgress.classifyGenericStatus(
                            resp.status(),
                            resp.headers(),
                            err.fallbackMessage(),
                            egress.options().maxRetryAfter())
                    .toException();
        }

        JsonValue val;
        try {
            val = JsonCodec.parse(resp.body());
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Parse("invalid Responses JSON: " + ex.getMessage())
                    .toException();
        }
        return parseBody(val, request.model());
    }

    @Override
    public ChunkStream dispatchStream(LlmRequest request, CancellationToken cancel) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        Preflight.check(this, request, true, cancel);
        byte[] payload = JsonCodec.stringify(buildBody(request, true)).getBytes(StandardCharsets.UTF_8);
        URI uri = endpointUri();

        HttpEgress.StreamResponse resp =
                egress.sendStreamWithRetry(
                        cancel,
                        () -> {
                            HttpRequest.Builder rb =
                                    HttpEgress.newRequestBuilder(uri)
                                            .header("content-type", "application/json")
                                            .header("accept", "text/event-stream")
                                            .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
                            authApplier.apply(rb);
                            return rb.build();
                        });

        if (resp.status() < 200 || resp.status() >= 300) {
            byte[] rawBody = egress.readErrorBody(resp.rawStream(), cancel);
            AdapterSupport.OpenAiErrorParse err =
                    AdapterSupport.parseOpenAiError(resp.status(), rawBody, request.model());
            if (err.classified() != null) {
                throw err.classified().toException();
            }
            throw HttpEgress.classifyGenericStatus(
                            resp.status(),
                            resp.headers(),
                            err.fallbackMessage(),
                            egress.options().maxRetryAfter())
                    .toException();
        }

        List<StreamingChunk> initial = List.of(new StreamingChunk.ModelId(request.model()));
        ResponsesStreamTranslator translator = new ResponsesStreamTranslator(request.model());
        return egress.openSseStream(resp.rawStream(), initial, cancel, translator::translate);
    }

    @Override
    public List<ModelInfo> listModels(CancellationToken cancel) {
        Objects.requireNonNull(cancel, "cancel");
        cancel.throwIfCancelled();
        checkNotClosed();
        URI uri = modelsUri();

        HttpEgress.UnaryResponse resp =
                egress.sendUnaryWithRetry(
                        cancel,
                        () -> {
                            HttpRequest.Builder rb = HttpEgress.newRequestBuilder(uri).GET();
                            authApplier.apply(rb);
                            return rb.build();
                        });

        if (resp.status() < 200 || resp.status() >= 300) {
            AdapterSupport.OpenAiErrorParse err =
                    AdapterSupport.parseOpenAiError(resp.status(), resp.body(), "");
            if (err.classified() != null) {
                throw err.classified().toException();
            }
            throw HttpEgress.classifyGenericStatus(
                            resp.status(),
                            resp.headers(),
                            err.fallbackMessage(),
                            egress.options().maxRetryAfter())
                    .toException();
        }

        return AdapterSupport.parseOpenAiModelsList(this, resp.body(), false);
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

    private static JsonValue.JsonObject buildBody(LlmRequest request, boolean stream) {
        Optional<String> instructions = AdapterSupport.extractSingleSystemText(request.messages());
        List<JsonValue> inputItems = new ArrayList<>();

        for (Message msg : request.messages()) {
            if (msg.role() == Role.SYSTEM) {
                continue;
            }
            String roleStr =
                    switch (msg.role()) {
                        case USER -> "user";
                        case ASSISTANT -> "assistant";
                        case SYSTEM -> throw new AssertionError("unreachable");
                    };
            String textPartType = msg.role() == Role.USER ? "input_text" : "output_text";
            List<JsonValue> pendingParts = new ArrayList<>();

            for (ContentBlock block : msg.content()) {
                switch (block) {
                    case ContentBlock.Text(var text) ->
                            pendingParts.add(
                                    JsonValue.objectBuilder()
                                            .put("type", textPartType)
                                            .put("text", text)
                                            .build());
                    case ContentBlock.ToolUse(var id, var name, var input, _) -> {
                        flushParts(roleStr, pendingParts, inputItems);
                        String args = JsonCodec.stringify(input);
                        inputItems.add(
                                JsonValue.objectBuilder()
                                        .put("type", "function_call")
                                        .put("call_id", id)
                                        .put("name", name)
                                        .put("arguments", args)
                                        .build());
                    }
                    case ContentBlock.ToolResult(var toolUseId, var output, var isError) -> {
                        flushParts(roleStr, pendingParts, inputItems);
                        String wireOut =
                                isError
                                        ? JsonCodec.stringify(
                                                JsonValue.objectBuilder()
                                                        .put("error", output)
                                                        .build())
                                        : output;
                        inputItems.add(
                                JsonValue.objectBuilder()
                                        .put("type", "function_call_output")
                                        .put("call_id", toolUseId)
                                        .put("output", wireOut)
                                        .build());
                    }
                    case ContentBlock.Thinking(var text, _, var encrypted) -> {
                        flushParts(roleStr, pendingParts, inputItems);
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
                }
            }
            flushParts(roleStr, pendingParts, inputItems);
        }

        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put("input", JsonValue.array(inputItems))
                        .put("max_output_tokens", request.maxTokens())
                        .put("store", false)
                        .put("stream", stream);

        instructions.ifPresent(inst -> body.put("instructions", inst));

        if (!request.tools().isEmpty()) {
            List<JsonValue> tools = new ArrayList<>(request.tools().size());
            for (ToolDefinition t : request.tools()) {
                tools.add(
                        JsonValue.objectBuilder()
                                .put("type", "function")
                                .put("name", t.name())
                                .put("description", t.description())
                                .put("parameters", t.inputSchema())
                                .put("strict", SchemaValidator.isStrictConformant(t.inputSchema()))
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

        return body.build();
    }

    private static void flushParts(
            String roleStr, List<JsonValue> parts, List<JsonValue> inputItems) {
        if (!parts.isEmpty()) {
            inputItems.add(
                    JsonValue.objectBuilder()
                            .put("type", "message")
                            .put("role", roleStr)
                            .put("content", JsonValue.array(List.copyOf(parts)))
                            .build());
            parts.clear();
        }
    }

    private static TokenUsage parseUsage(Optional<JsonValue> usageVal) {
        Optional<JsonValue.JsonObject> uOpt = usageVal.flatMap(JsonValue::asObject);
        if (uOpt.isEmpty()) {
            return TokenUsage.ZERO;
        }
        JsonValue.JsonObject u = uOpt.get();
        // OpenAI output_tokens ALREADY includes reasoning_tokens — never double-count.
        long inputTokens = AdapterSupport.tokenCount(u, "input_tokens").orElse(0L);
        long outputTokens = AdapterSupport.tokenCount(u, "output_tokens").orElse(0L);
        long cachedTokens =
                u.getObject("input_tokens_details")
                        .flatMap(d -> AdapterSupport.tokenCount(d, "cached_tokens"))
                        .orElse(0L);
        return new TokenUsage(inputTokens, outputTokens, cachedTokens);
    }

    private static LlmResponse parseBody(JsonValue val, String fallbackModel) {
        JsonValue.JsonObject obj =
                val.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Parse(
                                                        "OpenAI Responses body must be a JSON object")
                                                .toException());
        List<ContentBlock> content = new ArrayList<>();
        boolean sawRefusal = false;
        boolean sawToolCall = false;
        boolean isIncomplete = "incomplete".equals(obj.getString("status").orElse(null));

        Optional<JsonValue.JsonArray> outputsOpt = obj.getArray("output");
        if (outputsOpt.isPresent()) {
            for (JsonValue itemVal : outputsOpt.get().elements()) {
                Optional<JsonValue.JsonObject> itemOpt = itemVal.asObject();
                if (itemOpt.isEmpty()) {
                    continue;
                }
                JsonValue.JsonObject item = itemOpt.get();
                String ty = item.getString("type").orElse("");
                switch (ty) {
                    case "message" -> {
                        Optional<JsonValue.JsonArray> partsOpt = item.getArray("content");
                        if (partsOpt.isPresent()) {
                            for (JsonValue pVal : partsOpt.get().elements()) {
                                Optional<JsonValue.JsonObject> pOpt = pVal.asObject();
                                if (pOpt.isEmpty()) {
                                    continue;
                                }
                                JsonValue.JsonObject p = pOpt.get();
                                String pty = p.getString("type").orElse("");
                                if ("output_text".equals(pty)) {
                                    String t = p.getString("text").orElse("");
                                    if (!t.isEmpty()) {
                                        content.add(ContentBlock.text(t));
                                    }
                                } else if ("refusal".equals(pty)) {
                                    sawRefusal = true;
                                    String t = p.getString("refusal").orElse("");
                                    if (!t.isEmpty()) {
                                        content.add(ContentBlock.text(t));
                                    }
                                }
                            }
                        }
                    }
                    case "reasoning" -> {
                        List<String> summaryParts = new ArrayList<>();
                        item.getArray("summary")
                                .ifPresent(
                                        arr -> {
                                            for (JsonValue sVal : arr.elements()) {
                                                sVal.asObject()
                                                        .flatMap(s -> s.getString("text"))
                                                        .ifPresent(summaryParts::add);
                                            }
                                        });
                        String summaryText = String.join("\n", summaryParts);
                        String encrypted =
                                item.getString("encrypted_content")
                                        .filter(s -> !s.isEmpty())
                                        .orElse(null);
                        if (!summaryText.isEmpty() || encrypted != null) {
                            content.add(new ContentBlock.Thinking(summaryText, null, encrypted));
                        }
                    }
                    case "function_call" -> {
                        if ("incomplete".equals(item.getString("status").orElse(null))) {
                            break;
                        }
                        String id =
                                item.getString("call_id")
                                        .or(() -> item.getString("id"))
                                        .orElse("");
                        String name = item.getString("name").orElse("");
                        String argsStr = item.getString("arguments").orElse("");
                        JsonValue.JsonObject input;
                        if (argsStr.isEmpty()) {
                            input = JsonValue.emptyObject();
                        } else {
                            JsonValue parsed;
                            try {
                                parsed = JsonCodec.parse(argsStr);
                            } catch (IllegalArgumentException ex) {
                                if (isIncomplete) {
                                    break;
                                }
                                throw new LlmProviderError.Parse(
                                                "invalid OpenAI function_call arguments JSON: "
                                                        + ex.getMessage())
                                        .toException();
                            }
                            if (!(parsed instanceof JsonValue.JsonObject m)) {
                                if (isIncomplete) {
                                    break;
                                }
                                throw new LlmProviderError.Parse(
                                                "OpenAI function_call arguments must be a JSON object")
                                        .toException();
                            }
                            input = m;
                        }
                        sawToolCall = true;
                        content.add(new ContentBlock.ToolUse(id, name, input, null));
                    }
                    case "refusal" -> {
                        sawRefusal = true;
                        String t = item.getString("refusal").orElse("");
                        if (!t.isEmpty()) {
                            content.add(ContentBlock.text(t));
                        }
                    }
                    default -> {}
                }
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

        String modelId = obj.getString("model").filter(s -> !s.isEmpty()).orElse(fallbackModel);
        return new LlmResponse(content, finishReason, parseUsage(obj.optional("usage")), modelId, null);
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
     * A {@code function_call} item held until {@code response.output_item.done}, so an incomplete
     * call is dropped as unary drops it (spec §7).
     */
    private record PendingCall(String id, String name, List<String> deltas) {
        /** Whether the arguments are empty or a whole JSON object, as the aggregator requires. */
        boolean argsComplete() {
            String args = String.join("", deltas);
            if (args.isEmpty()) {
                return true;
            }
            try {
                return JsonCodec.parse(args).asObject().isPresent();
            } catch (IllegalArgumentException ex) {
                return false;
            }
        }

        /** The call's tool_use_start and argument deltas, then tool_use_stop when {@code stop}. */
        List<StreamingChunk> chunks(boolean stop) {
            List<StreamingChunk> out = new ArrayList<>();
            out.add(new StreamingChunk.ToolUseStart(id, name));
            for (String delta : deltas) {
                out.add(new StreamingChunk.ToolUseDelta(delta));
            }
            if (stop) {
                out.add(StreamingChunk.TOOL_USE_STOP);
            }
            return out;
        }
    }

    private static final class ResponsesStreamTranslator {
        private final String requestedModel;
        private final Map<Long, String> openItems = new HashMap<>();
        private final Map<Long, PendingCall> pendingCalls = new TreeMap<>();
        private boolean sawRefusal;
        private boolean sawToolCall;

        ResponsesStreamTranslator(String requestedModel) {
            this.requestedModel = requestedModel;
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
                                                                "Responses SSE event must be a JSON object")
                                                        .toException());
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Parse("invalid Responses SSE JSON: " + ex.getMessage())
                        .toException();
            }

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
                case "response.output_item.added" -> {
                    long idx = val.getLong("output_index").orElse(0L);
                    val.getObject("item")
                            .ifPresent(
                                    item -> {
                                        String ty = item.getString("type").orElse("");
                                        openItems.put(idx, ty);
                                        if ("function_call".equals(ty)) {
                                            String id =
                                                    item.getString("call_id")
                                                            .filter(s -> !s.isEmpty())
                                                            .or(
                                                                    () ->
                                                                            item.getString("id")
                                                                                    .filter(
                                                                                            s ->
                                                                                                    !s
                                                                                                            .isEmpty()))
                                                            .orElseGet(
                                                                    () ->
                                                                            "openai-call:"
                                                                                    + UUID
                                                                                            .randomUUID());
                                            String name = item.getString("name").orElse("");
                                            pendingCalls.put(
                                                    idx, new PendingCall(id, name, new ArrayList<>()));
                                        }
                                    });
                }
                case "response.output_item.done" -> {
                    long idx = val.getLong("output_index").orElse(0L);
                    String ty = openItems.remove(idx);
                    Optional<JsonValue.JsonObject> itemOpt = val.getObject("item");
                    if ("function_call".equals(ty)) {
                        String itemStatus =
                                itemOpt.flatMap(i -> i.getString("status")).orElse("");
                        PendingCall call = pendingCalls.remove(idx);
                        if (call != null && !"incomplete".equals(itemStatus)) {
                            if (call.argsComplete()) {
                                sawToolCall = true;
                                chunks.addAll(call.chunks(true));
                            } else {
                                // Truncated arguments: held to the terminal event, which drops
                                // the call on an incomplete response.
                                pendingCalls.put(idx, call);
                            }
                        }
                    } else if ("reasoning".equals(ty)) {
                        itemOpt.flatMap(i -> i.getString("encrypted_content"))
                                .filter(s -> !s.isEmpty())
                                .ifPresent(
                                        enc ->
                                                chunks.add(
                                                        new StreamingChunk.ThinkingEncrypted(enc)));
                    }
                }
                case "response.output_text.delta" ->
                        val.getString("delta")
                                .filter(s -> !s.isEmpty())
                                .ifPresent(d -> chunks.add(new StreamingChunk.TextDelta(d)));
                case "response.refusal.delta" -> {
                    sawRefusal = true;
                    val.getString("delta")
                            .filter(s -> !s.isEmpty())
                            .ifPresent(d -> chunks.add(new StreamingChunk.TextDelta(d)));
                }
                case "response.function_call_arguments.delta" -> {
                    long idx = val.getLong("output_index").orElse(0L);
                    val.getString("delta")
                            .filter(s -> !s.isEmpty())
                            .ifPresent(
                                    d -> {
                                        PendingCall call = pendingCalls.get(idx);
                                        if (call != null) {
                                            call.deltas().add(d);
                                        } else {
                                            // No open call: the aggregator refuses the stray delta.
                                            chunks.add(new StreamingChunk.ToolUseDelta(d));
                                        }
                                    });
                }
                case "response.reasoning_summary_text.delta" ->
                        val.getString("delta")
                                .filter(s -> !s.isEmpty())
                                .ifPresent(d -> chunks.add(new StreamingChunk.ThinkingDelta(d)));
                case "response.completed", "response.incomplete", "response.failed" -> {
                    JsonValue.JsonObject resp = val.getObject("response").orElse(val);
                    resp.getString("model")
                            .filter(m -> !m.isEmpty())
                            .ifPresent(m -> chunks.add(new StreamingChunk.ModelId(m)));
                    String status = resp.getString("status").orElse("");
                    boolean incomplete =
                            "incomplete".equals(status) || "response.incomplete".equals(eventName);
                    // A call never finished is dropped on an incomplete response, as unary drops
                    // it; otherwise it stays open so the aggregator fails closed.
                    for (PendingCall call : pendingCalls.values()) {
                        if (!incomplete) {
                            chunks.addAll(call.chunks(false));
                        }
                    }
                    pendingCalls.clear();
                    FinishReason finishReason;
                    if (sawRefusal) {
                        finishReason = FinishReason.filtered(SafetyCategory.SAFETY);
                    } else if (incomplete) {
                        finishReason =
                                mapIncompleteReason(
                                        resp.getObject("incomplete_details")
                                                .flatMap(d -> d.getString("reason"))
                                                .orElse(null));
                    } else if (sawToolCall && "completed".equals(status)) {
                        finishReason = FinishReason.TOOL_USE;
                    } else if ("response.failed".equals(eventName)) {
                        finishReason =
                                FinishReason.filtered(SafetyCategory.other("response.failed"));
                    } else {
                        finishReason = FinishReason.END_TURN;
                    }
                    TokenUsage usage =
                            resp.optional("usage").isPresent()
                                    ? parseUsage(resp.optional("usage"))
                                    : null;
                    chunks.add(new StreamingChunk.MessageDelta(finishReason, usage));
                }
                case "error" -> {
                    JsonValue.JsonObject errObj = val.getObject("error").orElse(val);
                    String code = errObj.getString("code").orElse("");
                    // The event's own type "error" is not an error type.
                    String type =
                            errObj.getString("type").filter(t -> !"error".equals(t)).orElse("");
                    String message = errObj.getString("message").orElse("upstream stream error");
                    String lower = message.toLowerCase(Locale.ROOT);
                    if ("context_length_exceeded".equals(code)
                            || "exceed_context_size_error".equals(type)
                            || (code.isEmpty()
                                    && type.isEmpty()
                                    && (lower.contains("exceeds the available context size")
                                            || lower.contains("maximum context length")
                                            || lower.contains("context window")
                                            || lower.contains("n_ctx")))) {
                        throw LlmProviderError.ContextExceeded.of(requestedModel).toException();
                    }
                    if ("rate_limit_exceeded".equals(code) || "rate_limit_error".equals(type)) {
                        throw new LlmProviderError.RateLimited(null).toException();
                    }
                    if ("server_error".equals(type) || "server_error".equals(code)) {
                        throw new LlmProviderError.Transient(500, "500: " + message).toException();
                    }
                    String formatted = !code.isEmpty() ? code + ": " + message : message;
                    throw new LlmProviderError.Status(400, formatted).toException();
                }
                default -> {}
            }
            return chunks;
        }
    }
}

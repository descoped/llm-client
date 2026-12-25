package io.descoped.llm.client.streaming;

import io.descoped.llm.client.Citation;
import io.descoped.llm.client.FinishReason;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.UpstreamRoute;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Closed 17-variant streaming chunk sum type ({@code spec/v0.3.md} §4.1).
 */
public sealed interface StreamingChunk
        permits StreamingChunk.TextDelta,
                StreamingChunk.TextSignature,
                StreamingChunk.TextStop,
                StreamingChunk.CitationChunk,
                StreamingChunk.ThinkingDelta,
                StreamingChunk.ThinkingSignature,
                StreamingChunk.ThinkingEncrypted,
                StreamingChunk.ThinkingStop,
                StreamingChunk.RedactedThinking,
                StreamingChunk.ProviderTool,
                StreamingChunk.ToolUseStart,
                StreamingChunk.ToolUseDelta,
                StreamingChunk.ToolUseSignature,
                StreamingChunk.ToolUseStop,
                StreamingChunk.MessageDelta,
                StreamingChunk.ModelId,
                StreamingChunk.UpstreamRouteChunk {

    /** Singleton text stop marker. */
    TextStop TEXT_STOP = new TextStop();

    /** Canonical {@code thinking_stop} singleton chunk. */
    ThinkingStop THINKING_STOP = new ThinkingStop();

    /** Singleton tool-use stop marker. */
    ToolUseStop TOOL_USE_STOP = new ToolUseStop();

    /**
     * Serializes this chunk to its JSON form.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder out = JsonValue.objectBuilder();
        switch (this) {
            case TextDelta(var text, var phase) -> {
                out.put("kind", "text_delta").put("text", text);
                putPresent(out, TextDelta.PHASE_KEY, phase);
            }
            case TextSignature(var signature) ->
                    out.put("kind", "text_signature").put(TextSignature.SIGNATURE_KEY, signature);
            case TextStop() -> out.put("kind", "text_stop");
            case CitationChunk(var citation) ->
                    out.put("kind", "citation").put(CitationChunk.CITATION_KEY, citation.toJson());
            case ThinkingDelta(var text) -> out.put("kind", "thinking_delta").put("text", text);
            case ThinkingSignature(var provider, var signature) ->
                    out.put("kind", "thinking_signature")
                            .put(ProviderTool.PROVIDER_KEY, provider.wireValue())
                            .put(ThinkingSignature.SIGNATURE_KEY, signature);
            case ThinkingEncrypted(var provider, var encrypted) ->
                    out.put("kind", "thinking_encrypted")
                            .put(ProviderTool.PROVIDER_KEY, provider.wireValue())
                            .put(ThinkingEncrypted.ENCRYPTED_KEY, encrypted);
            case ThinkingStop() -> out.put("kind", "thinking_stop");
            case RedactedThinking(var data) ->
                    out.put("kind", "redacted_thinking").put("data", data);
            case ProviderTool(var provider, var data) ->
                    out.put("kind", "provider_tool")
                            .put(ProviderTool.PROVIDER_KEY, provider.wireValue())
                            .put("data", data);
            case ToolUseStart(var id, var name, var toolset, var namespace) -> {
                out.put("kind", "tool_use_start").put("id", id).put("name", name);
                putPresent(out, ToolUseStart.TOOLSET_KEY, toolset);
                putPresent(out, ToolUseStart.NAMESPACE_KEY, namespace);
            }
            case ToolUseDelta(var partialArgs) ->
                    out.put("kind", "tool_use_delta").put("partial_args", partialArgs);
            case ToolUseSignature(var signature) ->
                    out.put("kind", "tool_use_signature")
                            .put(ToolUseSignature.SIGNATURE_KEY, signature);
            case ToolUseStop() -> out.put("kind", "tool_use_stop");
            case MessageDelta(var finishReason, var usage, var serviceTier) -> {
                out.put("kind", "message_delta");
                if (finishReason != null) {
                    out.put("finish_reason", finishReason.toJson());
                }
                if (usage != null) {
                    out.put("usage", usage.toJson());
                }
                if (serviceTier != null) {
                    out.put(MessageDelta.SERVICE_TIER_KEY, serviceTier);
                }
            }
            case ModelId(var model) -> out.put("kind", "model_id").put(ModelId.MODEL_KEY, model);
            case UpstreamRouteChunk(var route) ->
                    out.put("kind", "upstream_route")
                            .put(UpstreamRouteChunk.ROUTE_KEY, route.toJson());
        }
        return out.build();
    }

    private static void putPresent(
            JsonValue.JsonObject.Builder out, String key, @Nullable String value) {
        if (value != null) {
            out.put(key, value);
        }
    }

    /**
     * Strictly parses a {@link StreamingChunk} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return streaming chunk
     */
    static StreamingChunk fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "StreamingChunk must be a JSON object")
                                                .toException());
        String kind =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "StreamingChunk missing string 'kind'")
                                                .toException());
        return switch (kind) {
            case "text_delta" -> {
                rejectUnknown(obj, Set.of("kind", "text", TextDelta.PHASE_KEY), kind);
                yield new TextDelta(
                        reqString(obj, "text", kind), optString(obj, TextDelta.PHASE_KEY, kind));
            }
            case "text_signature" -> {
                rejectUnknown(obj, Set.of("kind", TextSignature.SIGNATURE_KEY), kind);
                yield new TextSignature(reqString(obj, TextSignature.SIGNATURE_KEY, kind));
            }
            case "text_stop" -> {
                rejectUnknown(obj, Set.of("kind"), kind);
                yield TEXT_STOP;
            }
            case "thinking_stop" -> {
                rejectUnknown(obj, Set.of("kind"), kind);
                yield THINKING_STOP;
            }
            case "citation" -> {
                rejectUnknown(obj, Set.of("kind", CitationChunk.CITATION_KEY), kind);
                yield new CitationChunk(
                        Citation.fromJson(reqObject(obj, CitationChunk.CITATION_KEY, kind)));
            }
            case "thinking_delta" -> {
                rejectUnknown(obj, Set.of("kind", "text"), kind);
                yield new ThinkingDelta(reqString(obj, "text", kind));
            }
            case "thinking_signature" -> {
                rejectUnknown(
                        obj,
                        Set.of("kind", ProviderTool.PROVIDER_KEY, ThinkingSignature.SIGNATURE_KEY),
                        kind);
                yield new ThinkingSignature(
                        reqProvider(obj, kind),
                        reqString(obj, ThinkingSignature.SIGNATURE_KEY, kind));
            }
            case "thinking_encrypted" -> {
                rejectUnknown(
                        obj,
                        Set.of("kind", ProviderTool.PROVIDER_KEY, ThinkingEncrypted.ENCRYPTED_KEY),
                        kind);
                yield new ThinkingEncrypted(
                        reqProvider(obj, kind),
                        reqString(obj, ThinkingEncrypted.ENCRYPTED_KEY, kind));
            }
            case "redacted_thinking" -> {
                rejectUnknown(obj, Set.of("kind", "data"), kind);
                yield new RedactedThinking(reqString(obj, "data", kind));
            }
            case "provider_tool" -> {
                rejectUnknown(obj, Set.of("kind", ProviderTool.PROVIDER_KEY, "data"), kind);
                yield new ProviderTool(reqProvider(obj, kind), reqObject(obj, "data", kind));
            }
            case "tool_use_start" -> {
                rejectUnknown(
                        obj,
                        Set.of(
                                "kind",
                                "id",
                                "name",
                                ToolUseStart.TOOLSET_KEY,
                                ToolUseStart.NAMESPACE_KEY),
                        kind);
                JsonValue toolset = obj.get(ToolUseStart.TOOLSET_KEY);
                JsonValue namespace = obj.get(ToolUseStart.NAMESPACE_KEY);
                yield new ToolUseStart(
                        reqString(obj, "id", kind),
                        reqString(obj, "name", kind),
                        toolset == null || toolset.isNull()
                                ? null
                                : reqString(obj, ToolUseStart.TOOLSET_KEY, kind),
                        namespace == null || namespace.isNull()
                                ? null
                                : reqString(obj, ToolUseStart.NAMESPACE_KEY, kind));
            }
            case "tool_use_delta" -> {
                rejectUnknown(obj, Set.of("kind", "partial_args"), kind);
                yield new ToolUseDelta(reqString(obj, "partial_args", kind));
            }
            case "tool_use_signature" -> {
                rejectUnknown(obj, Set.of("kind", ToolUseSignature.SIGNATURE_KEY), kind);
                yield new ToolUseSignature(reqString(obj, ToolUseSignature.SIGNATURE_KEY, kind));
            }
            case "tool_use_stop" -> {
                rejectUnknown(obj, Set.of("kind"), kind);
                yield TOOL_USE_STOP;
            }
            case "message_delta" -> {
                rejectUnknown(obj, Set.of("kind", "finish_reason", "usage", MessageDelta.SERVICE_TIER_KEY), kind);
                FinishReason fr = null;
                JsonValue frVal = obj.get("finish_reason");
                if (frVal != null && !frVal.isNull()) {
                    fr = FinishReason.fromJson(frVal);
                }
                TokenUsage usage = null;
                JsonValue uVal = obj.get("usage");
                if (uVal != null && !uVal.isNull()) {
                    usage = TokenUsage.fromJson(uVal);
                }
                yield new MessageDelta(fr, usage, optString(obj, MessageDelta.SERVICE_TIER_KEY, kind));
            }
            case "model_id" -> {
                rejectUnknown(obj, Set.of("kind", ModelId.MODEL_KEY), kind);
                yield new ModelId(reqString(obj, ModelId.MODEL_KEY, kind));
            }
            case "upstream_route" -> {
                rejectUnknown(obj, Set.of("kind", UpstreamRouteChunk.ROUTE_KEY), kind);
                JsonValue rVal = obj.get(UpstreamRouteChunk.ROUTE_KEY);
                if (rVal == null || rVal.isNull()) {
                    throw new LlmProviderError.Configuration(
                                    "StreamingChunk.upstream_route missing 'route'")
                            .toException();
                }
                yield new UpstreamRouteChunk(UpstreamRoute.fromJson(rVal));
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown StreamingChunk kind '" + kind + "'")
                            .toException();
        };
    }

    private static void rejectUnknown(JsonValue.JsonObject obj, Set<String> allowed, String ctx) {
        for (String key : obj.fields().keySet()) {
            if (!allowed.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in StreamingChunk." + ctx)
                        .toException();
            }
        }
    }

    private static ProviderKind reqProvider(JsonValue.JsonObject obj, String ctx) {
        try {
            return ProviderKind.fromWireValue(reqString(obj, ProviderTool.PROVIDER_KEY, ctx));
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Configuration(ex.getMessage()).toException();
        }
    }

    private static JsonValue.JsonObject reqObject(
            JsonValue.JsonObject obj, String field, String ctx) {
        return obj.getObject(field)
                .orElseThrow(
                        () ->
                                new LlmProviderError.Configuration(
                                                "StreamingChunk."
                                                        + ctx
                                                        + " missing object '"
                                                        + field
                                                        + "'")
                                        .toException());
    }

    private static @Nullable String optString(
            JsonValue.JsonObject obj, String field, String ctx) {
        JsonValue v = obj.get(field);
        return v == null || v.isNull() ? null : reqString(obj, field, ctx);
    }

    private static String reqString(JsonValue.JsonObject obj, String field, String ctx) {
        return obj.getString(field)
                .orElseThrow(
                        () ->
                                new LlmProviderError.Configuration(
                                                "StreamingChunk."
                                                        + ctx
                                                        + " missing string '"
                                                        + field
                                                        + "'")
                                        .toException());
    }

    /**
     * Incremental assistant text delta.
     *
     * @param text text fragment
     * @param phase the {@code phase} of the text block, or {@code null}
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record TextDelta(String text, @Nullable String phase) implements StreamingChunk {
        static final String PHASE_KEY = "phase";

        /**
         * Creates a text delta without a phase.
         *
         * @param text text fragment
         */
        public TextDelta(String text) {
            this(text, null);
        }

        /** Compact constructor checking non-null text. */
        public TextDelta {
            Objects.requireNonNull(text, "text");
        }
    }

    /**
     * The opaque signature of the current text block, which closes it (Gemini).
     *
     * @param signature opaque signature fragment
     */
    record TextSignature(String signature) implements StreamingChunk {
        private static final String SIGNATURE_KEY = "signature";

        /** Compact constructor checking non-null signature. */
        public TextSignature {
            Objects.requireNonNull(signature, TextSignature.SIGNATURE_KEY);
        }
    }

    /** Closes the current text block; sent only when another one follows directly. */
    record TextStop() implements StreamingChunk {}

    /** Closes the current reasoning block; sent only when another one follows directly. */
    record ThinkingStop() implements StreamingChunk {}

    /**
     * A source of the current text block, or of the last one when none is open.
     *
     * @param citation the source
     */
    record CitationChunk(Citation citation) implements StreamingChunk {
        private static final String CITATION_KEY = "citation";

        /** Compact constructor checking non-null citation. */
        public CitationChunk {
            Objects.requireNonNull(citation, CitationChunk.CITATION_KEY);
        }
    }

    /**
     * Incremental thinking/reasoning text delta.
     *
     * @param text thinking fragment
     */
    record ThinkingDelta(String text) implements StreamingChunk {
        /** Compact constructor checking non-null text. */
        public ThinkingDelta {
            Objects.requireNonNull(text, "text");
        }
    }

    /**
     * Opaque signature delta for the active thinking block.
     *
     * @param provider provider whose signature it is
     * @param signature opaque signature fragment
     */
    record ThinkingSignature(ProviderKind provider, String signature) implements StreamingChunk {
        private static final String SIGNATURE_KEY = "signature";

        /** Compact constructor checking required fields. */
        public ThinkingSignature {
            Objects.requireNonNull(provider, ProviderTool.PROVIDER_KEY);
            Objects.requireNonNull(signature, ThinkingSignature.SIGNATURE_KEY);
        }
    }

    /**
     * Opaque reasoning payload to replay (OpenAI Responses, OpenRouter).
     *
     * @param provider provider whose payload it is
     * @param encrypted opaque payload
     */
    record ThinkingEncrypted(ProviderKind provider, String encrypted) implements StreamingChunk {
        private static final String ENCRYPTED_KEY = "encrypted";

        /** Compact constructor checking required fields. */
        public ThinkingEncrypted {
            Objects.requireNonNull(provider, ProviderTool.PROVIDER_KEY);
            Objects.requireNonNull(encrypted, ThinkingEncrypted.ENCRYPTED_KEY);
        }
    }

    /**
     * Anthropic redacted thinking block.
     *
     * @param data opaque redacted payload
     */
    record RedactedThinking(String data) implements StreamingChunk {
        /** Compact constructor checking non-null data. */
        public RedactedThinking {
            Objects.requireNonNull(data, "data");
        }
    }

    /**
     * A whole {@link io.descoped.llm.client.ContentBlock.ProviderTool} block.
     *
     * @param provider provider whose object it is
     * @param data the provider's own object
     */
    record ProviderTool(ProviderKind provider, JsonValue.JsonObject data)
            implements StreamingChunk {
        private static final String PROVIDER_KEY = "provider";

        /** Compact constructor checking required fields. */
        public ProviderTool {
            Objects.requireNonNull(provider, ProviderTool.PROVIDER_KEY);
            Objects.requireNonNull(data, "data");
        }
    }

    /**
     * Start of a streamed tool invocation.
     *
     * @param id tool call ID
     * @param name tool name
     * @param toolset optional mark of a call that belongs to the provider's computer use
     * @param namespace optional OpenAI namespace of a call to a tool that tool search loaded
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record ToolUseStart(
            String id, String name, @Nullable String toolset, @Nullable String namespace)
            implements StreamingChunk {
        private static final String TOOLSET_KEY = "toolset";
        private static final String NAMESPACE_KEY = "namespace";

        /** Compact constructor checking non-null fields. */
        public ToolUseStart {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(name, "name");
        }

        /**
         * Starts a call of one of the request's tools.
         *
         * @param id tool call ID
         * @param name tool name
         */
        public ToolUseStart(String id, String name) {
            this(id, name, null, null);
        }

            }

    /**
     * Partial JSON arguments fragment for the open tool invocation.
     *
     * @param partialArgs JSON string fragment
     */
    record ToolUseDelta(String partialArgs) implements StreamingChunk {
        /** Compact constructor checking non-null partialArgs. */
        public ToolUseDelta {
            Objects.requireNonNull(partialArgs, "partialArgs");
        }
    }

    /**
     * Opaque signature fragment for the open tool invocation.
     *
     * @param signature opaque signature fragment
     */
    record ToolUseSignature(String signature) implements StreamingChunk {
        private static final String SIGNATURE_KEY = "signature";

        /** Compact constructor checking non-null signature. */
        public ToolUseSignature {
            Objects.requireNonNull(signature, ToolUseSignature.SIGNATURE_KEY);
        }
    }

    /** End of the currently open tool invocation. */
    record ToolUseStop() implements StreamingChunk {}

    /**
     * Incremental finish reason, token usage and service tier update (independent latest-non-null wins).
     *
     * @param finishReason optional finish reason
     * @param usage optional token usage
     * @param serviceTier optional service tier, in the provider's own word
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record MessageDelta(
            @Nullable FinishReason finishReason,
            @Nullable TokenUsage usage,
            @Nullable String serviceTier)
            implements StreamingChunk {
        private static final String SERVICE_TIER_KEY = "service_tier";
    }

    /**
     * Wire-reported model ID update (latest wins).
     *
     * @param model model identifier
     */
    record ModelId(String model) implements StreamingChunk {
        private static final String MODEL_KEY = "model";

        /** Compact constructor checking non-null model. */
        public ModelId {
            Objects.requireNonNull(model, ModelId.MODEL_KEY);
        }
    }

    /**
     * Upstream routing metadata update (latest wins).
     *
     * @param route upstream route metadata
     */
    record UpstreamRouteChunk(UpstreamRoute route) implements StreamingChunk {
        private static final String ROUTE_KEY = "route";

        /** Compact constructor checking non-null route. */
        public UpstreamRouteChunk {
            Objects.requireNonNull(route, UpstreamRouteChunk.ROUTE_KEY);
        }
    }
}

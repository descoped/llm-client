package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Closed 8-variant conversation content block sum type ({@code spec/v0.3.md} §2.4).
 */
public sealed interface ContentBlock
        permits ContentBlock.Text,
                ContentBlock.Media,
                ContentBlock.ToolUse,
                ContentBlock.ToolResult,
                ContentBlock.Thinking,
                ContentBlock.RedactedThinking,
                ContentBlock.ProviderTool {

    /**
     * A file for the model to read, in a {@link Role#USER} message or in the media of a {@link
     * ToolResult}.
     */
    sealed interface Media extends ContentBlock permits Image, Document {}

    /**
     * Creates a {@link Text} block.
     *
     * @param text text content
     * @return text block
     */
    static Text text(String text) {
        return new Text(text);
    }

    /**
     * Creates an {@link Image} block.
     *
     * @param source where the image comes from
     * @return image block
     */
    static Image image(MediaSource source) {
        return new Image(source);
    }

    /**
     * Creates a {@link Document} block without a filename.
     *
     * @param source where the PDF comes from
     * @return document block
     */
    static Document document(MediaSource source) {
        return new Document(source, null);
    }

    /**
     * Creates a {@link Document} block.
     *
     * @param source where the PDF comes from
     * @param filename the PDF's filename
     * @return document block
     */
    static Document document(MediaSource source, String filename) {
        return new Document(source, Objects.requireNonNull(filename, Document.FILENAME_KEY));
    }

    /**
     * Creates a non-error {@link ToolResult} block for {@code toolUseId}.
     *
     * @param toolUseId identifier of the matching {@link ToolUse}
     * @param output textual tool output
     * @return tool-result block with {@code isError = false}
     */
    static ToolResult toolResult(String toolUseId, String output) {
        return new ToolResult(toolUseId, output, false);
    }

    /**
     * Creates a non-error {@link ToolResult} block referencing {@code call.id()}.
     *
     * @param call tool-use call being answered
     * @param output textual tool output
     * @return tool-result block with {@code isError = false}
     */
    static ToolResult toolResult(ToolUse call, String output) {
        Objects.requireNonNull(call, "call");
        return new ToolResult(call.id(), output, false);
    }

    /**
     * Creates a non-error {@link ToolResult} block with images or documents, such as a screenshot.
     *
     * @param toolUseId identifier of the matching {@link ToolUse}
     * @param output textual tool output, empty when there is none
     * @param media images and documents the tool gave
     * @return tool-result block with {@code isError = false}
     */
    static ToolResult toolResult(String toolUseId, String output, List<? extends Media> media) {
        return new ToolResult(toolUseId, output, false, List.copyOf(media), null);
    }

    /**
     * Creates a non-error {@link ToolResult} block with what the provider takes in a form of its
     * own, such as the open tabs of a browser or a confirmed safety check.
     *
     * @param toolUseId identifier of the matching {@link ToolUse}
     * @param output textual tool output, empty when there is none
     * @param media images and documents the tool gave
     * @param data the provider's own object
     * @return tool-result block with {@code isError = false}
     */
    static ToolResult toolResult(
            String toolUseId,
            String output,
            List<? extends Media> media,
            JsonValue.JsonObject data) {
        return new ToolResult(
                toolUseId,
                output,
                false,
                List.copyOf(media),
                Objects.requireNonNull(data, "data"));
    }

    /**
     * Creates an error {@link ToolResult} block for {@code toolUseId}.
     *
     * @param toolUseId identifier of the matching {@link ToolUse}
     * @param error textual error message
     * @return tool-result block with {@code isError = true}
     */
    static ToolResult toolError(String toolUseId, String error) {
        return new ToolResult(toolUseId, error, true);
    }

    /**
     * Creates an error {@link ToolResult} block referencing {@code call.id()}.
     *
     * @param call tool-use call that failed
     * @param error textual error message
     * @return tool-result block with {@code isError = true}
     */
    static ToolResult toolError(ToolUse call, String error) {
        Objects.requireNonNull(call, "call");
        return new ToolResult(call.id(), error, true);
    }

    /**
     * Serializes this block to its canonical {@link JsonValue.JsonObject} representation.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Text(var text, var citations, var phase, var signature) -> {
                var b = JsonValue.objectBuilder().put("kind", "text").put("text", text);
                if (!citations.isEmpty()) {
                    b.put(
                            "citations",
                            JsonValue.array(
                                    citations.stream().<JsonValue>map(Citation::toJson).toList()));
                }
                if (phase != null) {
                    b.put(Text.PHASE_KEY, phase);
                }
                if (signature != null) {
                    b.put(Text.SIGNATURE_KEY, signature);
                }
                yield b.build();
            }
            case Image(var source) ->
                    JsonValue.objectBuilder()
                            .put("kind", "image")
                            .put(SharedKeys.SOURCE, source.toJson())
                            .build();
            case Document(var source, var filename) -> {
                var b =
                        JsonValue.objectBuilder()
                                .put("kind", "document")
                                .put(SharedKeys.SOURCE, source.toJson());
                if (filename != null) {
                    b.put(Document.FILENAME_KEY, filename);
                }
                yield b.build();
            }
            case ToolUse(var id, var name, var input, var signature, var toolset, var namespace) -> {
                var b =
                        JsonValue.objectBuilder()
                                .put("kind", "tool_use")
                                .put("id", id)
                                .put("name", name)
                                .put(ToolUse.INPUT_KEY, input);
                if (toolset != null) {
                    b.put(ToolUse.TOOLSET_KEY, toolset);
                }
                if (signature != null) {
                    b.put(ToolUse.SIGNATURE_KEY, signature);
                }
                if (namespace != null) {
                    b.put(ToolUse.NAMESPACE_KEY, namespace);
                }
                yield b.build();
            }
            case ToolResult(var toolUseId, var output, var isError, var media, var data) -> {
                var b =
                        JsonValue.objectBuilder()
                                .put("kind", "tool_result")
                                .put("tool_use_id", toolUseId)
                                .put(ToolResult.OUTPUT_KEY, output)
                                .put("is_error", isError);
                if (!media.isEmpty()) {
                    b.put(
                            "media",
                            JsonValue.array(
                                    media.stream().<JsonValue>map(ContentBlock::toJson).toList()));
                }
                if (data != null) {
                    b.put("data", data);
                }
                yield b.build();
            }
            case Thinking(var text, var signature, var encrypted, var provider) -> {
                var b = JsonValue.objectBuilder().put("kind", "thinking").put("text", text);
                if (signature != null) {
                    b.put(Thinking.SIGNATURE_KEY, signature);
                }
                if (encrypted != null) {
                    b.put(Thinking.ENCRYPTED_KEY, encrypted);
                }
                if (provider != null) {
                    b.put(SharedKeys.PROVIDER, provider.wireValue());
                }
                yield b.build();
            }
            case RedactedThinking(var data) ->
                    JsonValue.objectBuilder()
                            .put("kind", "redacted_thinking")
                            .put("data", data)
                            .build();
            case ProviderTool(var provider, var data) ->
                    JsonValue.objectBuilder()
                            .put("kind", "provider_tool")
                            .put(SharedKeys.PROVIDER, provider.wireValue())
                            .put("data", data)
                            .build();
        };
    }

    /**
     * Strictly parses a {@link ContentBlock} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return content block
     */
    static ContentBlock fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ContentBlock must be a JSON object")
                                                .toException());
        String kind =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ContentBlock missing string field 'kind'")
                                                .toException());
        return switch (kind) {
            case "text" -> {
                rejectUnknownFields(
                        obj,
                        Set.of("kind", "text", "citations", Text.PHASE_KEY, Text.SIGNATURE_KEY),
                        "ContentBlock.text");
                String text =
                        obj.getString("text")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.text missing 'text'")
                                                        .toException());
                yield new Text(
                        text,
                        new JsonFields(obj, "ContentBlock.text")
                                .listOrEmpty("citations", Citation::fromJson),
                        optString(obj.get(Text.PHASE_KEY), Text.PHASE_KEY),
                        optString(obj.get(Text.SIGNATURE_KEY), Text.SIGNATURE_KEY));
            }
            case "image" -> {
                rejectUnknownFields(obj, Set.of("kind", SharedKeys.SOURCE), "ContentBlock.image");
                yield new Image(mediaSource(obj, "ContentBlock.image"));
            }
            case "document" -> {
                rejectUnknownFields(
                        obj,
                        Set.of("kind", SharedKeys.SOURCE, Document.FILENAME_KEY),
                        "ContentBlock.document");
                yield new Document(
                        mediaSource(obj, "ContentBlock.document"),
                        optString(obj.get(Document.FILENAME_KEY), Document.FILENAME_KEY));
            }
            case "tool_use" -> {
                rejectUnknownFields(
                        obj,
                        Set.of(
                                "kind",
                                "id",
                                "name",
                                ToolUse.INPUT_KEY,
                                ToolUse.TOOLSET_KEY,
                                ToolUse.SIGNATURE_KEY,
                                ToolUse.NAMESPACE_KEY),
                        "ContentBlock.tool_use");
                String id =
                        obj.getString("id")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.tool_use missing 'id'")
                                                        .toException());
                String name =
                        obj.getString("name")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.tool_use missing 'name'")
                                                        .toException());
                JsonValue.JsonObject input =
                        obj.getObject(ToolUse.INPUT_KEY)
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.tool_use 'input' must be a JSON object")
                                                        .toException());
                String sig = optString(obj.get(ToolUse.SIGNATURE_KEY), ToolUse.SIGNATURE_KEY);
                String toolset = optString(obj.get(ToolUse.TOOLSET_KEY), ToolUse.TOOLSET_KEY);
                String namespace = optString(obj.get(ToolUse.NAMESPACE_KEY), ToolUse.NAMESPACE_KEY);
                yield new ToolUse(id, name, input, sig, toolset, namespace);
            }
            case "tool_result" -> {
                rejectUnknownFields(
                        obj,
                        Set.of(
                                "kind",
                                "tool_use_id",
                                ToolResult.OUTPUT_KEY,
                                "is_error",
                                "media",
                                "data"),
                        "ContentBlock.tool_result");
                String toolUseId =
                        obj.getString("tool_use_id")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.tool_result missing 'tool_use_id'")
                                                        .toException());
                String output =
                        obj.getString(ToolResult.OUTPUT_KEY)
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.tool_result missing 'output'")
                                                        .toException());
                boolean isError =
                        obj.getBoolean("is_error")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.tool_result missing boolean 'is_error'")
                                                        .toException());
                JsonFields fields = new JsonFields(obj, "ContentBlock.tool_result");
                yield new ToolResult(
                        toolUseId,
                        output,
                        isError,
                        fields.listOrEmpty("media", ContentBlock::mediaFromJson),
                        fields.optionalObject("data"));
            }
            case "thinking" -> {
                rejectUnknownFields(
                        obj,
                        Set.of(
                                "kind",
                                "text",
                                Thinking.SIGNATURE_KEY,
                                Thinking.ENCRYPTED_KEY,
                                SharedKeys.PROVIDER),
                        "ContentBlock.thinking");
                String text =
                        obj.getString("text")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.thinking missing 'text'")
                                                        .toException());
                String sig = optString(obj.get(Thinking.SIGNATURE_KEY), Thinking.SIGNATURE_KEY);
                String enc = optString(obj.get(Thinking.ENCRYPTED_KEY), Thinking.ENCRYPTED_KEY);
                JsonValue provider = obj.get(SharedKeys.PROVIDER);
                yield new Thinking(
                        text,
                        sig,
                        enc,
                        provider == null || provider.isNull()
                                ? null
                                : new JsonFields(obj, "ContentBlock.thinking").provider());
            }
            case "redacted_thinking" -> {
                rejectUnknownFields(
                        obj, Set.of("kind", "data"), "ContentBlock.redacted_thinking");
                String data =
                        obj.getString("data")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ContentBlock.redacted_thinking missing 'data'")
                                                        .toException());
                yield new RedactedThinking(data);
            }
            case "provider_tool" -> {
                JsonFields fields =
                        JsonFields.of(
                                obj,
                                "ContentBlock.provider_tool",
                                Set.of("kind", SharedKeys.PROVIDER, "data"));
                yield new ProviderTool(fields.provider(), fields.object("data"));
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown ContentBlock kind '" + kind + "'")
                            .toException();
        };
    }

    private static Media mediaFromJson(JsonValue value) {
        if (fromJson(value) instanceof Media media) {
            return media;
        }
        throw new LlmProviderError.Configuration(
                        "the media of a tool result holds only image and document blocks")
                .toException();
    }

    private static MediaSource mediaSource(JsonValue.JsonObject obj, String ctx) {
        JsonValue source = obj.get(SharedKeys.SOURCE);
        if (source == null) {
            throw new LlmProviderError.Configuration(ctx + " missing 'source'").toException();
        }
        return MediaSource.fromJson(source);
    }

    private static void rejectUnknownFields(
            JsonValue.JsonObject obj, Set<String> allowed, String ctx) {
        for (String key : obj.fields().keySet()) {
            if (!allowed.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in " + ctx)
                        .toException();
            }
        }
    }

    private static @Nullable String optString(@Nullable JsonValue v, String field) {
        if (v == null || v.isNull()) {
            return null;
        }
        return v.asString()
                .orElseThrow(
                        () ->
                                new LlmProviderError.Configuration(
                                                "field '" + field + "' must be a string")
                                        .toException());
    }

    /**
     * Text block.
     *
     * @param text text content
     * @param citations sources the provider gives for this text
     * @param phase what OpenAI says the text is, as it names it: {@code commentary}, a remark on
     *     the way to the answer, or {@code final_answer}; {@code null} when it says nothing
     * @param signature Gemini's opaque signature of the text, which Google recommends to send
     *     back, or {@code null}
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Text(
            String text,
            List<Citation> citations,
            @Nullable String phase,
            @Nullable String signature)
            implements ContentBlock {
        static final String PHASE_KEY = "phase";
        static final String SIGNATURE_KEY = "signature";

        /** Compact constructor checking non-null text and copying the citations defensively. */
        public Text {
            Objects.requireNonNull(text, "text");
            citations = citations == null ? List.of() : List.copyOf(citations);
        }

        /**
         * Creates a text block without citations, phase and signature.
         *
         * @param text text content
         */
        public Text(String text) {
            this(text, List.of(), null, null);
        }
    }

    /**
     * An image for the model to read.
     *
     * @param source where the image comes from
     */
    record Image(MediaSource source) implements Media {
        /** Compact constructor checking non-null source. */
        public Image {
            Objects.requireNonNull(source, SharedKeys.SOURCE);
        }
    }

    /**
     * A PDF for the model to read.
     *
     * @param source where the PDF comes from
     * @param filename optional filename
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Document(MediaSource source, @Nullable String filename) implements Media {
        private static final String FILENAME_KEY = "filename";

        /** Compact constructor checking non-null source. */
        public Document {
            Objects.requireNonNull(source, SharedKeys.SOURCE);
        }
    }

    /**
     * Tool invocation block.
     *
     * @param id tool call identifier
     * @param name tool name
     * @param input JSON object arguments
     * @param signature optional opaque vendor signature (round-tripped verbatim)
     * @param toolset optional mark, in the provider's own word, of a call that belongs to its
     *     computer use and not to the request's tools
     * @param namespace optional OpenAI namespace of a call to a tool that tool search loaded, which
     *     OpenAI requires back with the call (round-tripped verbatim)
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record ToolUse(
            String id,
            String name,
            JsonValue.JsonObject input,
            @Nullable String signature,
            @Nullable String toolset,
            @Nullable String namespace)
            implements ContentBlock {
        private static final String INPUT_KEY = "input";
        private static final String TOOLSET_KEY = "toolset";
        private static final String SIGNATURE_KEY = "signature";
        private static final String NAMESPACE_KEY = "namespace";

        /** Compact constructor checking required fields. */
        public ToolUse {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(input, INPUT_KEY);
        }

        /**
         * Creates a call of one of the request's tools.
         *
         * @param id tool call identifier
         * @param name tool name
         * @param input JSON object arguments
         * @param signature optional opaque vendor signature (round-tripped verbatim)
         */
        public ToolUse(
                String id, String name, JsonValue.JsonObject input, @Nullable String signature) {
            this(id, name, input, signature, null, null);
        }

            }

    /**
     * Tool execution result block.
     *
     * @param toolUseId identifier of the matching {@link ToolUse}
     * @param output textual result or error payload
     * @param isError whether the tool invocation failed
     * @param media images and documents the tool gave besides its text, such as a screenshot
     * @param data optional object with what the provider takes with a result in a form of its own,
     *     such as the open tabs of a browser or a confirmed safety check
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record ToolResult(
            String toolUseId,
            String output,
            boolean isError,
            List<Media> media,
            JsonValue.@Nullable JsonObject data)
            implements ContentBlock {
        private static final String OUTPUT_KEY = "output";

        /** Compact constructor checking required fields and copying the media defensively. */
        public ToolResult {
            Objects.requireNonNull(toolUseId, "toolUseId");
            Objects.requireNonNull(output, OUTPUT_KEY);
            media = media == null ? List.of() : List.copyOf(media);
        }

        /**
         * Creates a result that is only text.
         *
         * @param toolUseId identifier of the matching {@link ToolUse}
         * @param output textual result or error payload
         * @param isError whether the tool invocation failed
         */
        public ToolResult(String toolUseId, String output, boolean isError) {
            this(toolUseId, output, isError, List.of(), null);
        }
    }

    /**
     * Reasoning / thinking block with optional opaque signature or encrypted payload.
     *
     * @param text reasoning text (may be empty when signed or encrypted)
     * @param signature optional opaque signature (Anthropic / Gemini)
     * @param encrypted optional opaque payload to replay (OpenAI Responses encrypted
     *     content, OpenRouter {@code reasoning_details})
     * @param provider whose {@code signature} or {@code encrypted} it is; there whenever one of
     *     them is, else {@code null}
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record Thinking(
            String text,
            @Nullable String signature,
            @Nullable String encrypted,
            @Nullable ProviderKind provider)
            implements ContentBlock {
        private static final String SIGNATURE_KEY = "signature";
        private static final String ENCRYPTED_KEY = "encrypted";

        /** Compact constructor checking non-null text. */
        public Thinking {
            Objects.requireNonNull(text, "text");
        }
    }

    /**
     * Anthropic redacted thinking block carrying opaque data verbatim.
     *
     * @param data opaque redacted payload
     */
    record RedactedThinking(String data) implements ContentBlock {
        /** Compact constructor checking non-null data. */
        public RedactedThinking {
            Objects.requireNonNull(data, "data");
        }
    }

    /**
     * A piece of an answer in the provider's own JSON: what it did with a tool it runs itself, or a
     * block that has no other kind here. Send it back unchanged; only the same provider reads it.
     *
     * @param provider provider whose object it is
     * @param data the provider's own object
     */
    record ProviderTool(ProviderKind provider, JsonValue.JsonObject data) implements ContentBlock {
        /** Compact constructor checking required fields. */
        public ProviderTool {
            Objects.requireNonNull(provider, SharedKeys.PROVIDER);
            Objects.requireNonNull(data, "data");
        }
    }
}

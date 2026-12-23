package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.Citation;
import io.descoped.llm.client.ContentBlock;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.ReasoningField;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/**
 * The {@code content} of a Chat Completions message as a list of typed parts, read and sent back ({@code
 * spec/v0.3.md} §7).
 */
final class ChatContentParts {
    private static final String A_PART = "a Chat Completions content part";

    private ChatContentParts() {}

    /** A piece of the {@code content} of a message or a delta. */
    sealed interface Piece {
        /** Text, from a string or a part. */
        record Text(String text) implements Piece {}

        /** A {@code thinking} part. */
        record Thinking(String text, @Nullable String signature) implements Piece {}

        /** A part without a kind of its own. */
        record Other(JsonValue.JsonObject data) implements Piece {}
    }

    /**
     * The pieces of the {@code content} of a message or a delta, which is a string, a list of typed parts,
     * or {@code null} or absent when there is none.
     */
    static List<Piece> read(JsonValue.JsonObject message) {
        return switch (message.get("content")) {
            case null -> List.of();
            case JsonValue.JsonNull _ -> List.of();
            case JsonValue.JsonString(var text) ->
                    text.isEmpty() ? List.of() : List.of(new Piece.Text(text));
            case JsonValue.JsonArray(var parts) ->
                    parts.stream()
                            .map(ChatContentParts::readPart)
                            .filter(ChatContentParts::holdsSomething)
                            .toList();
            case JsonValue.JsonBool _, JsonValue.JsonNumber _, JsonValue.JsonObject _ ->
                    throw AdapterSupport.malformed(
                            "the content of a Chat Completions message is neither a string nor a list");
        };
    }

    private static boolean holdsSomething(Piece piece) {
        return switch (piece) {
            case Piece.Text(var text) -> !text.isEmpty();
            case Piece.Thinking(var text, var signature) -> !text.isEmpty() || signature != null;
            case Piece.Other _ -> true;
        };
    }

    private static Piece readPart(JsonValue raw) {
        JsonValue.JsonObject part = AdapterSupport.jsonEntry(raw, A_PART);
        String type = AdapterSupport.entryType(part, A_PART);
        if (type.equals("text")) {
            return new Piece.Text(
                    part.getString("text")
                            .orElseThrow(
                                    () ->
                                            AdapterSupport.malformed(
                                                    "a Chat Completions text part has no string text")));
        }
        Optional<String> thinking = type.equals("thinking") ? thinkingText(part) : Optional.empty();
        if (thinking.isEmpty()) {
            return new Piece.Other(part);
        }
        return new Piece.Thinking(
                thinking.get(), AdapterSupport.nonEmpty(part, "signature").orElse(null));
    }

    /** The joined text of a {@code thinking} part, or empty when it holds anything but text entries. */
    private static Optional<String> thinkingText(JsonValue.JsonObject part) {
        Optional<JsonValue.JsonArray> entries = part.getArray("thinking");
        if (entries.isEmpty()) {
            return Optional.empty();
        }
        StringBuilder joined = new StringBuilder();
        for (JsonValue raw : entries.get().elements()) {
            Optional<String> text =
                    raw.asObject()
                            .filter(entry -> entry.getString("type").filter("text"::equals).isPresent())
                            .flatMap(entry -> entry.getString("text"));
            if (text.isEmpty()) {
                return Optional.empty();
            }
            joined.append(text.get());
        }
        return Optional.of(joined.toString());
    }

    /**
     * Adds the {@code pieces} of a message's {@code content} to its blocks as the aggregator does (spec
     * §4.2), the {@code citations} to the last text among them.
     */
    static void join(
            List<ContentBlock> content, List<Piece> pieces, ProviderKind kind, List<Citation> citations) {
        // A refusal before the content is a text block of its own.
        int start = content.size();
        for (Piece piece : pieces) {
            ContentBlock last = content.isEmpty() ? null : content.getLast();
            switch (piece) {
                case Piece.Text(var more) -> {
                    String before = "";
                    if (content.size() > start && last instanceof ContentBlock.Text(var text, _, _, _)) {
                        before = text;
                        content.removeLast();
                    }
                    content.add(ContentBlock.text(before + more));
                }
                case Piece.Thinking(var more, var signature) -> {
                    String before = "";
                    if (last instanceof ContentBlock.Thinking(var text, var closed, _, _)
                            && closed == null) {
                        before = text;
                        content.removeLast();
                    }
                    content.add(
                            new ContentBlock.Thinking(
                                    before + more, signature, null, signature == null ? null : kind));
                }
                case Piece.Other(var data) -> content.add(new ContentBlock.ProviderTool(kind, data));
            }
        }
        for (int at = content.size() - 1; at >= start; at--) {
            if (content.get(at) instanceof ContentBlock.Text(var text, _, _, _)) {
                content.set(at, new ContentBlock.Text(text, citations, null, null));
                return;
            }
        }
    }

    /**
     * The {@code content} of an assistant message as a list of parts, or empty when nothing in it goes back
     * as a part: a block of this provider kind that has no other form, or reasoning that the profile's
     * {@code reasoning_field} sends in the {@code content}.
     */
    static Optional<JsonValue> write(List<ContentBlock> blocks, ProviderProfile profile) {
        ProviderKind kind = profile.kind();
        boolean reasoningInContent =
                profile.reasoningField().filter(f -> f == ReasoningField.CONTENT).isPresent();
        List<JsonValue> parts = new ArrayList<>();
        boolean needsParts = false;
        for (ContentBlock block : blocks) {
            switch (block) {
                case ContentBlock.Text(var text, _, _, _) -> {
                    if (!text.isEmpty()) {
                        parts.add(textPart(text));
                    }
                }
                case ContentBlock.Thinking(var text, var signature, var encrypted, var provider) -> {
                    if (signature != null && provider == kind) {
                        needsParts = true;
                        parts.add(thinkingPart(text, signature));
                    } else if (signature == null && encrypted == null && !text.isEmpty()) {
                        needsParts |= reasoningInContent;
                        parts.add(thinkingPart(text, null));
                    }
                }
                case ContentBlock.ProviderTool(var provider, var data) -> {
                    if (provider == kind) {
                        needsParts = true;
                        parts.add(data);
                    }
                }
                case ContentBlock.ToolUse _,
                        ContentBlock.RedactedThinking _,
                        ContentBlock.Image _,
                        ContentBlock.Document _,
                        ContentBlock.ToolResult _ -> {}
            }
        }
        return needsParts ? Optional.of(JsonValue.array(parts)) : Optional.empty();
    }

    private static JsonValue textPart(String text) {
        return JsonValue.objectBuilder().put("type", "text").put("text", text).build();
    }

    private static JsonValue thinkingPart(String text, @Nullable String signature) {
        JsonValue.JsonObject.Builder part =
                JsonValue.objectBuilder()
                        .put("type", "thinking")
                        .put(
                                "thinking",
                                JsonValue.array(text.isEmpty() ? List.of() : List.of(textPart(text))));
        if (signature != null) {
            part.put("signature", signature);
        }
        return part.build();
    }
}

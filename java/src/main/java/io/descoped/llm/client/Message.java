package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Immutable conversation message ({@code spec/v0.1.md} §2.4).
 *
 * @param role message role
 * @param content ordered list of content blocks
 */
public record Message(Role role, List<ContentBlock> content) {
    private static final Set<String> KNOWN_FIELDS = Set.of("role", "content");

    /** Compact constructor checking non-null role and copying content defensively. */
    public Message {
        Objects.requireNonNull(role, "role");
        content = List.copyOf(Objects.requireNonNull(content, "content"));
    }

    /**
     * Creates a system message with a single text block.
     *
     * @param text system text
     * @return system message
     */
    public static Message system(String text) {
        return new Message(Role.SYSTEM, List.of(ContentBlock.text(text)));
    }

    /**
     * Creates a user message with a single text block.
     *
     * @param text user text
     * @return user message
     */
    public static Message user(String text) {
        return new Message(Role.USER, List.of(ContentBlock.text(text)));
    }

    /**
     * Creates an assistant message with a single text block.
     *
     * @param text assistant text
     * @return assistant message
     */
    public static Message assistant(String text) {
        return new Message(Role.ASSISTANT, List.of(ContentBlock.text(text)));
    }

    /**
     * Serializes this message to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        List<JsonValue> blocks = new ArrayList<>(content.size());
        for (ContentBlock b : content) {
            blocks.add(b.toJson());
        }
        return JsonValue.objectBuilder()
                .put("role", role.wireValue())
                .put("content", JsonValue.array(blocks))
                .build();
    }

    /**
     * Strictly parses a {@link Message} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return message
     */
    public static Message fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "Message must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in Message")
                        .toException();
            }
        }
        String roleStr =
                obj.getString("role")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "Message missing string field 'role'")
                                                .toException());
        Role role;
        try {
            role = Role.fromWireValue(roleStr);
        } catch (IllegalArgumentException ex) {
            throw new LlmProviderError.Configuration(ex.getMessage()).toException();
        }
        JsonValue.JsonArray arr =
                obj.getArray("content")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "Message missing array field 'content'")
                                                .toException());
        List<ContentBlock> blocks = new ArrayList<>(arr.size());
        for (JsonValue item : arr.elements()) {
            blocks.add(ContentBlock.fromJson(item));
        }
        return new Message(role, blocks);
    }
}

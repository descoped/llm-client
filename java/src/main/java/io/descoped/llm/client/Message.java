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
    private static final String CONTENT_KEY = "content";

    private static final Set<String> KNOWN_FIELDS = Set.of("role", CONTENT_KEY);

    /** Compact constructor checking non-null role and copying content defensively. */
    public Message {
        Objects.requireNonNull(role, "role");
        content = List.copyOf(Objects.requireNonNull(content, CONTENT_KEY));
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
     * Creates a user message containing a single non-error {@link ContentBlock.ToolResult}
     * ({@code spec/v0.1.md} §4.3).
     *
     * @param toolUseId identifier of the matching {@link ContentBlock.ToolUse}
     * @param output textual tool output
     * @return user message with one tool-result block
     */
    public static Message toolResult(String toolUseId, String output) {
        return new Message(Role.USER, List.of(ContentBlock.toolResult(toolUseId, output)));
    }

    /**
     * Creates a user message containing a single non-error {@link ContentBlock.ToolResult}
     * referencing {@code call.id()} ({@code spec/v0.1.md} §4.3).
     *
     * @param call tool-use call being answered
     * @param output textual tool output
     * @return user message with one tool-result block
     */
    public static Message toolResult(ContentBlock.ToolUse call, String output) {
        return new Message(Role.USER, List.of(ContentBlock.toolResult(call, output)));
    }

    /**
     * Creates a user message containing a single error {@link ContentBlock.ToolResult}
     * ({@code spec/v0.1.md} §4.3).
     *
     * @param toolUseId identifier of the matching {@link ContentBlock.ToolUse}
     * @param error textual error message
     * @return user message with one error tool-result block
     */
    public static Message toolError(String toolUseId, String error) {
        return new Message(Role.USER, List.of(ContentBlock.toolError(toolUseId, error)));
    }

    /**
     * Creates a user message containing a single error {@link ContentBlock.ToolResult}
     * referencing {@code call.id()} ({@code spec/v0.1.md} §4.3).
     *
     * @param call tool-use call that failed
     * @param error textual error message
     * @return user message with one error tool-result block
     */
    public static Message toolError(ContentBlock.ToolUse call, String error) {
        return new Message(Role.USER, List.of(ContentBlock.toolError(call, error)));
    }

    /**
     * Creates a single user message bundling one or more {@link ContentBlock.ToolResult} blocks so
     * parallel tool results travel in one turn ({@code spec/v0.1.md} §4.3). Fails closed with
     * {@link LlmProviderError.Configuration} if {@code blocks} is null or empty.
     *
     * @param blocks non-empty list of tool-result blocks
     * @return user message containing {@code blocks} in order
     * @throws io.descoped.llm.client.error.LlmProviderException with
     *     {@link LlmProviderError.Configuration} if {@code blocks} is null, empty, or contains null
     */
    public static Message toolResults(List<ContentBlock.ToolResult> blocks) {
        if (blocks == null || blocks.isEmpty()) {
            throw new LlmProviderError.Configuration(
                            "toolResults requires at least one ToolResult block")
                    .toException();
        }
        List<ContentBlock> copy = new ArrayList<>(blocks.size());
        for (ContentBlock.ToolResult block : blocks) {
            if (block == null) {
                throw new LlmProviderError.Configuration(
                                "toolResults blocks must not contain null")
                        .toException();
            }
            copy.add(block);
        }
        return new Message(Role.USER, copy);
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
                .put(CONTENT_KEY, JsonValue.array(blocks))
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
                obj.getArray(CONTENT_KEY)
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

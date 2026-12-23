package io.descoped.llm.client;

import java.util.Objects;

/**
 * What a provider's {@link Chat} can send, the same for every model ({@code spec/v0.3.md} §2.5).
 * A plain completion needs no capability: a provider that has a {@link Provider#chat()} can do one.
 */
public enum ChatCapability {
    /** Streaming chunk delivery. */
    STREAMING("streaming"),
    /** Function/tool calling. */
    TOOL_USE("tool_use"),
    /** Schema-constrained structured JSON outputs. */
    STRUCTURED_OUTPUTS("structured_outputs"),
    /** Prompt caching support. */
    PROMPT_CACHING("prompt_caching"),
    /** Web search the provider runs itself. */
    WEB_SEARCH("web_search"),
    /** Web fetch the provider runs itself. */
    WEB_FETCH("web_fetch"),
    /** Code the provider runs itself. */
    CODE_EXECUTION("code_execution"),
    /** Search of stored files the provider runs itself. */
    FILE_SEARCH("file_search"),
    /** Remote MCP servers whose tools the provider calls itself. */
    MCP("mcp"),
    /** A search of the deferred tools and MCP servers, which loads the ones the model needs. */
    TOOL_SEARCH("tool_search"),
    /** Actions on a screen, which the caller carries out. */
    COMPUTER_USE("computer_use"),
    /** More than one {@code system} message before the first {@code user} or {@code assistant} message. */
    MULTIPLE_OPENING_SYSTEM_MESSAGES("multiple_opening_system_messages"),
    /** A {@code system} message after the first {@code user} or {@code assistant} message. */
    LATER_SYSTEM_MESSAGE("later_system_message");

    private final String wireValue;

    ChatCapability(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }

    /**
     * Parses a normative snake_case string into a {@link ChatCapability}.
     *
     * @param raw wire string
     * @return capability
     * @throws IllegalArgumentException if unknown
     */
    public static ChatCapability fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "streaming" -> STREAMING;
            case "tool_use" -> TOOL_USE;
            case "structured_outputs" -> STRUCTURED_OUTPUTS;
            case "prompt_caching" -> PROMPT_CACHING;
            case "web_search" -> WEB_SEARCH;
            case "web_fetch" -> WEB_FETCH;
            case "code_execution" -> CODE_EXECUTION;
            case "file_search" -> FILE_SEARCH;
            case "mcp" -> MCP;
            case "tool_search" -> TOOL_SEARCH;
            case "computer_use" -> COMPUTER_USE;
            case "multiple_opening_system_messages" -> MULTIPLE_OPENING_SYSTEM_MESSAGES;
            case "later_system_message" -> LATER_SYSTEM_MESSAGE;
            default ->
                    throw new IllegalArgumentException(
                            "Unknown ChatCapability: '" + raw + "'");
        };
    }
}

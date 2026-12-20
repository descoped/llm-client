package io.descoped.llm.client;

import java.util.Objects;

/**
 * Closed provider capability vocabulary ({@code spec/v0.1.md} §2.5).
 */
public enum ProviderCapability {
    /** Basic unary text completion. */
    BASIC_COMPLETION("basic_completion"),
    /** Streaming chunk delivery. */
    STREAMING("streaming"),
    /** Function/tool calling. */
    TOOL_USE("tool_use"),
    /** Schema-constrained structured JSON outputs. */
    STRUCTURED_OUTPUTS("structured_outputs"),
    /** Multi-turn reasoning / thinking blocks. */
    MULTI_TURN_REASONING("multi_turn_reasoning"),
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
    COMPUTER_USE("computer_use");

    private final String wireValue;

    ProviderCapability(String wireValue) {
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
     * Parses a normative snake_case string into a {@link ProviderCapability}.
     *
     * @param raw wire string
     * @return capability
     * @throws IllegalArgumentException if unknown
     */
    public static ProviderCapability fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "basic_completion" -> BASIC_COMPLETION;
            case "streaming" -> STREAMING;
            case "tool_use" -> TOOL_USE;
            case "structured_outputs" -> STRUCTURED_OUTPUTS;
            case "multi_turn_reasoning" -> MULTI_TURN_REASONING;
            case "prompt_caching" -> PROMPT_CACHING;
            case "web_search" -> WEB_SEARCH;
            case "web_fetch" -> WEB_FETCH;
            case "code_execution" -> CODE_EXECUTION;
            case "file_search" -> FILE_SEARCH;
            case "mcp" -> MCP;
            case "tool_search" -> TOOL_SEARCH;
            case "computer_use" -> COMPUTER_USE;
            default ->
                    throw new IllegalArgumentException(
                            "Unknown ProviderCapability: '" + raw + "'");
        };
    }
}

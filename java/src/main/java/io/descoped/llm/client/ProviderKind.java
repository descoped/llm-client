package io.descoped.llm.client;

import java.util.Objects;

/**
 * Closed provider wire protocol adapter vocabulary ({@code spec/v0.1.md} §2.1).
 */
public enum ProviderKind {
    /** Vendor OpenAI pinned to Responses API ({@code /v1/responses}). */
    OPENAI("openai"),
    /** Third-party, local loopback, or Azure OpenAI Chat Completions dialect. */
    OPENAI_COMPATIBLE("openai_compatible"),
    /** Google Gemini Generative Language API and Vertex AI. */
    GEMINI("gemini"),
    /** Anthropic Messages API ({@code /v1/messages}). */
    ANTHROPIC("anthropic"),
    /** OpenRouter Chat Completions dialect ({@code /api/v1/chat/completions}). */
    OPENROUTER("openrouter"),
    /**
     * TypeSafe's System One decision protocol ({@code /v1/systemone}): decisions and no chat
     * ({@code spec/v0.1.md} §7.6).
     */
    SYSTEM_ONE("system_one");

    private final String wireValue;

    ProviderKind(String wireValue) {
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
     * Returns the catalog provider key associated with this kind ({@code spec/v0.1.md} §5.1).
     *
     * @return catalog provider key
     */
    public String catalogProvider() {
        return switch (this) {
            case OPENAI, OPENAI_COMPATIBLE -> "openai";
            case GEMINI -> "gemini";
            case ANTHROPIC -> "anthropic";
            case OPENROUTER -> "openrouter";
            case SYSTEM_ONE -> "system_one";
        };
    }

    /**
     * Parses a normative snake_case string into a {@link ProviderKind}.
     *
     * @param raw wire string
     * @return provider kind
     * @throws IllegalArgumentException if unknown
     */
    public static ProviderKind fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        for (ProviderKind kind : values()) {
            if (kind.wireValue.equals(raw)) {
                return kind;
            }
        }
        throw new IllegalArgumentException("Unknown ProviderKind: '" + raw + "'");
    }
}

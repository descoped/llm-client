package io.descoped.llm.client;

/**
 * Tokens of one {@code embed} call, which has no output tokens ({@code spec/v0.1.md} §7.2).
 *
 * @param inputTokens tokens of all texts together
 */
public record EmbeddingUsage(long inputTokens) {}

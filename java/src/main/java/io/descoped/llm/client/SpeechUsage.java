package io.descoped.llm.client;

import org.jspecify.annotations.Nullable;

/**
 * What the provider counted for one {@code generateSpeech} call ({@code spec/v0.3.md} §7.5).
 *
 * @param inputTokens input tokens, or {@code null} when not reported
 * @param outputTokens output tokens, or {@code null} when not reported
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record SpeechUsage(@Nullable Long inputTokens, @Nullable Long outputTokens) {}

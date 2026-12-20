package io.descoped.llm.client;

import org.jspecify.annotations.Nullable;

/**
 * What the provider counted for one {@code transcribe} call, in seconds or in tokens ({@code
 * spec/v0.1.md} §7.3).
 *
 * @param audioSeconds length of the recording, or {@code null} when not reported
 * @param inputTokens input tokens, or {@code null} when not reported
 * @param outputTokens output tokens, or {@code null} when not reported
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record TranscriptionUsage(
        @Nullable Double audioSeconds, @Nullable Long inputTokens, @Nullable Long outputTokens) {}

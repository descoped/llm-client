package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.schema.DialectViolation;
import io.descoped.llm.client.schema.SchemaValidator;
import java.util.HashSet;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Normative pre-flight guards executed before any outbound HTTP call ({@code spec/v0.1.md} §2.5).
 */
public final class Preflight {
    /**
     * Empty or whitespace-only, whitespace being the Unicode White_Space property (§2.5).
     * {@link String#trim()} and {@link String#isBlank()} use other sets.
     */
    private static final Pattern BLANK = Pattern.compile("\\p{IsWhite_Space}*");

    private Preflight() {}

    /**
     * Runs all normative pre-flight guards in exact §2.5 order:
     * cancel -> model -> min_output_tokens -> duplicate tools -> tool_use capability ->
     * structured_outputs capability -> streaming capability -> dialect validation -> top_k check.
     *
     * @param provider target provider
     * @param request completion request
     * @param streaming whether this is a streaming dispatch
     * @param cancel cooperative cancellation token
     * @throws io.descoped.llm.client.error.LlmProviderException on any pre-flight failure
     */
    public static void check(
            LlmProvider provider,
            LlmRequest request,
            boolean streaming,
            CancellationToken cancel) {
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");

        if (cancel.isCancelled()) {
            throw new LlmProviderError.Cancelled().toException();
        }
        if (BLANK.matcher(request.model()).matches()) {
            throw new LlmProviderError.Configuration("request.model must not be empty")
                    .toException();
        }
        int minOut = provider.minOutputTokens();
        if (request.maxTokens() < minOut) {
            throw new LlmProviderError.Configuration(
                            "request.max_tokens ("
                                    + request.maxTokens()
                                    + ") is below min_output_tokens ("
                                    + minOut
                                    + ") for provider '"
                                    + provider.name()
                                    + "'")
                    .toException();
        }

        Set<String> seenTools = new HashSet<>(request.tools().size());
        for (ToolDefinition tool : request.tools()) {
            if (BLANK.matcher(tool.name()).matches()) {
                throw new LlmProviderError.Configuration("tool name must not be empty")
                        .toException();
            }
            if (!seenTools.add(tool.name())) {
                throw new LlmProviderError.Configuration(
                                "duplicate tool name '" + tool.name() + "'")
                        .toException();
            }
        }

        Set<ProviderCapability> caps = provider.capabilitiesFor(request.model());
        if (!request.tools().isEmpty() && !caps.contains(ProviderCapability.TOOL_USE)) {
            throw new LlmProviderError.CapabilityUnsupported(ProviderCapability.TOOL_USE)
                    .toException();
        }
        if (request.responseFormat() instanceof ResponseFormat.JsonSchema
                && !caps.contains(ProviderCapability.STRUCTURED_OUTPUTS)) {
            throw new LlmProviderError.CapabilityUnsupported(
                            ProviderCapability.STRUCTURED_OUTPUTS)
                    .toException();
        }
        if (streaming && !caps.contains(ProviderCapability.STREAMING)) {
            throw new LlmProviderError.CapabilityUnsupported(ProviderCapability.STREAMING)
                    .toException();
        }
        if (request.promptCaching() && !caps.contains(ProviderCapability.PROMPT_CACHING)) {
            throw new LlmProviderError.CapabilityUnsupported(ProviderCapability.PROMPT_CACHING)
                    .toException();
        }
        if (request.responseFormat() instanceof ResponseFormat.JsonSchema(_, var schema)) {
            Optional<DialectViolation> violation = SchemaValidator.validateDialect(schema);
            if (violation.isPresent()) {
                DialectViolation v = violation.get();
                throw new LlmProviderError.Configuration(
                                "response_format schema violation at '"
                                        + v.path()
                                        + "': "
                                        + v.reason())
                        .toException();
            }
        }
        switch (provider.kind()) {
            case OPENAI, OPENAI_COMPATIBLE, OPENROUTER -> {
                if (request.sampling().topK() != null) {
                    throw new LlmProviderError.Configuration(
                                    "sampling.top_k is not supported by OpenAI-family providers")
                            .toException();
                }
            }
            case GEMINI -> {
                if (request.reasoning() == ReasoningEffort.NONE) {
                    throw new LlmProviderError.Configuration(
                                    "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
                            .toException();
                }
            }
            case ANTHROPIC -> {}
        }
    }
}

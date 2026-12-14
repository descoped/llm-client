package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Closed 7-variant {@link io.descoped.llm.client.streaming.StreamAggregator} error sum type
 * ({@code spec/v0.1.md} §4.2). Every variant maps to {@link LlmProviderError.Parse}.
 */
public sealed interface AggregatorError
        permits AggregatorError.OverlappingToolUseStart,
                AggregatorError.UnstartedToolUseDelta,
                AggregatorError.UnstartedToolUseSignature,
                AggregatorError.UnstartedToolUseStop,
                AggregatorError.InvalidToolArgs,
                AggregatorError.MissingFinishReason,
                AggregatorError.UnterminatedToolUse {

    /**
     * Returns the normative snake_case error kind string.
     *
     * @return error kind
     */
    default String kind() {
        return switch (this) {
            case OverlappingToolUseStart _ -> "overlapping_tool_use_start";
            case UnstartedToolUseDelta _ -> "unstarted_tool_use_delta";
            case UnstartedToolUseSignature _ -> "unstarted_tool_use_signature";
            case UnstartedToolUseStop _ -> "unstarted_tool_use_stop";
            case InvalidToolArgs _ -> "invalid_tool_args";
            case MissingFinishReason _ -> "missing_finish_reason";
            case UnterminatedToolUse _ -> "unterminated_tool_use";
        };
    }

    /**
     * Returns a human-readable diagnostic message.
     *
     * @return diagnostic message
     */
    default String message() {
        return switch (this) {
            case OverlappingToolUseStart _ ->
                    "overlapping tool_use_start while previous tool_use is still open";
            case UnstartedToolUseDelta _ -> "tool_use_delta arrived without an open tool_use";
            case UnstartedToolUseSignature _ ->
                    "tool_use_signature arrived without an open tool_use";
            case UnstartedToolUseStop _ -> "tool_use_stop arrived without an open tool_use";
            case InvalidToolArgs(var detail) -> "invalid tool arguments JSON: " + detail;
            case MissingFinishReason _ -> "stream finalized without a finish_reason";
            case UnterminatedToolUse _ -> "stream finalized with an unterminated tool_use block";
        };
    }

    /**
     * Maps this aggregator error into {@link LlmProviderError.Parse}.
     *
     * @return parse provider error
     */
    default LlmProviderError toProviderError() {
        return new LlmProviderError.Parse(message());
    }

    /**
     * Wraps this error into an {@link AggregatorException}.
     *
     * @return runtime exception
     */
    default AggregatorException toException() {
        return new AggregatorException(this);
    }

    /** A second {@code tool_use_start} arrived before the prior {@code tool_use} closed. */
    record OverlappingToolUseStart() implements AggregatorError {}

    /** A {@code tool_use_delta} arrived with no open {@code tool_use}. */
    record UnstartedToolUseDelta() implements AggregatorError {}

    /** A {@code tool_use_signature} arrived with no open {@code tool_use}. */
    record UnstartedToolUseSignature() implements AggregatorError {}

    /** A {@code tool_use_stop} arrived with no open {@code tool_use}. */
    record UnstartedToolUseStop() implements AggregatorError {}

    /**
     * Tool arguments failed JSON parsing or were not a JSON object.
     *
     * @param detail parse error detail
     */
    record InvalidToolArgs(String detail) implements AggregatorError {
        /** Compact constructor checking non-null detail. */
        public InvalidToolArgs {
            Objects.requireNonNull(detail, "detail");
        }
    }

    /** Stream ended without receiving any {@code finish_reason}. */
    record MissingFinishReason() implements AggregatorError {}

    /** Stream ended with an unclosed {@code tool_use} on a non-truncation finish reason. */
    record UnterminatedToolUse() implements AggregatorError {}
}

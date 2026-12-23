package io.descoped.llm.client.error;

import java.util.Objects;

/**
 * Closed error sum type for explicit tool-coercion response extraction ({@code spec/v0.3.md} §5.4).
 */
public sealed interface CoercionError
        permits CoercionError.NoToolUseBlock,
                CoercionError.ToolNameMismatch,
                CoercionError.MalformedOutput {

    /**
     * Returns a human-readable diagnostic message.
     *
     * @return diagnostic message
     */
    default String message() {
        return switch (this) {
            case NoToolUseBlock _ -> "response contained no tool_use block";
            case ToolNameMismatch(var expected, var found) ->
                    "expected tool '" + expected + "', found '" + found + "'";
            case MalformedOutput _ -> "the provider says that the output is malformed";
        };
    }

    /**
     * Wraps this error into a {@link CoercionException}.
     *
     * @return runtime exception
     */
    default CoercionException toException() {
        return new CoercionException(this);
    }

    /** Response contained no {@code tool_use} block. */
    record NoToolUseBlock() implements CoercionError {}

    /** The provider says that the output is malformed, so its tool calls are not read. */
    record MalformedOutput() implements CoercionError {}

    /**
     * Response contained {@code tool_use} blocks, none matching the expected tool name.
     *
     * @param expected expected tool name
     * @param found first tool name observed
     */
    record ToolNameMismatch(String expected, String found) implements CoercionError {
        /** Compact constructor checking non-null arguments. */
        public ToolNameMismatch {
            Objects.requireNonNull(expected, "expected");
            Objects.requireNonNull(found, "found");
        }
    }
}

package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Closed 7-variant completion termination reason ({@code spec/v0.3.md} §2.4).
 */
public sealed interface FinishReason
        permits FinishReason.EndTurn,
                FinishReason.MaxTokens,
                FinishReason.StopSequence,
                FinishReason.ToolUse,
                FinishReason.Paused,
                FinishReason.MalformedOutput,
                FinishReason.Filtered {

    /** Natural end of turn. */
    EndTurn END_TURN = new EndTurn();
    /** Output truncated by max_tokens limit. */
    MaxTokens MAX_TOKENS = new MaxTokens();
    /** Output stopped by a stop sequence. */
    StopSequence STOP_SEQUENCE = new StopSequence();
    /** Model emitted one or more tool calls. */
    ToolUse TOOL_USE = new ToolUse();
    /**
     * The provider stopped in the middle of its own tool calls. Send the answer back as the last
     * message to continue it.
     */
    Paused PAUSED = new Paused();
    /**
     * The provider says that the output broke the form it had to have: the schema of the request, or
     * that of a tool call. Discard the answer and run none of its tool calls.
     */
    MalformedOutput MALFORMED_OUTPUT = new MalformedOutput();

    /**
     * Creates a {@link Filtered} finish reason.
     *
     * @param reason safety category
     * @return filtered finish reason
     */
    static Filtered filtered(SafetyCategory reason) {
        return new Filtered(reason);
    }

    /**
     * Serializes this finish reason to JSON.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case EndTurn _ -> JsonValue.objectBuilder().put("kind", "end_turn").build();
            case MaxTokens _ -> JsonValue.objectBuilder().put("kind", "max_tokens").build();
            case StopSequence _ -> JsonValue.objectBuilder().put("kind", "stop_sequence").build();
            case ToolUse _ -> JsonValue.objectBuilder().put("kind", "tool_use").build();
            case Paused _ -> JsonValue.objectBuilder().put("kind", "paused").build();
            case MalformedOutput _ ->
                    JsonValue.objectBuilder().put("kind", "malformed_output").build();
            case Filtered(var reason) ->
                    JsonValue.objectBuilder()
                            .put("kind", "filtered")
                            .put(Filtered.REASON_KEY, reason.toJson())
                            .build();
        };
    }

    /**
     * Strictly parses a {@link FinishReason} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return finish reason
     */
    static FinishReason fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "FinishReason must be a JSON object")
                                                .toException());
        String kind =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "FinishReason missing string field 'kind'")
                                                .toException());
        return switch (kind) {
            case "end_turn" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield END_TURN;
            }
            case "max_tokens" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield MAX_TOKENS;
            }
            case "stop_sequence" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield STOP_SEQUENCE;
            }
            case "tool_use" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield TOOL_USE;
            }
            case "paused" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield PAUSED;
            }
            case "malformed_output" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield MALFORMED_OUTPUT;
            }
            case "filtered" -> {
                rejectUnknown(obj, Set.of("kind", Filtered.REASON_KEY));
                JsonValue r = obj.get(Filtered.REASON_KEY);
                if (r == null || r.isNull()) {
                    throw new LlmProviderError.Configuration("FinishReason.filtered missing 'reason'")
                            .toException();
                }
                yield new Filtered(SafetyCategory.fromJson(r));
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown FinishReason kind '" + kind + "'")
                            .toException();
        };
    }

    private static void rejectUnknown(JsonValue.JsonObject obj, Set<String> allowed) {
        for (String key : obj.fields().keySet()) {
            if (!allowed.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in FinishReason")
                        .toException();
            }
        }
    }

    /** Natural end of turn. */
    record EndTurn() implements FinishReason {}

    /** Output truncated by max_tokens limit. */
    record MaxTokens() implements FinishReason {}

    /** Output stopped by a stop sequence. */
    record StopSequence() implements FinishReason {}

    /** Model emitted one or more tool calls. */
    record ToolUse() implements FinishReason {}

    /** The provider stopped in the middle of its own tool calls. */
    record Paused() implements FinishReason {}

    /** The provider says that the output broke the form it had to have. */
    record MalformedOutput() implements FinishReason {}

    /**
     * Output filtered or refused on safety/policy grounds.
     *
     * @param reason safety category
     */
    record Filtered(SafetyCategory reason) implements FinishReason {
        private static final String REASON_KEY = "reason";

        /** Compact constructor checking non-null reason. */
        public Filtered {
            Objects.requireNonNull(reason, REASON_KEY);
        }
    }
}
